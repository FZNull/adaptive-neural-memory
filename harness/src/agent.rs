//! Autonomous Multi-Step Agent Loop in Rust (DeepSeek Harness-style) with Real-Time SSE Streaming.
//!
//! Model-agnostic: runs against either the local managed ANM-v11 `llama-server` OR any external
//! OpenAI-compatible provider (DeepSeek API, OpenAI, OpenRouter, Ollama). Streams reasoning tokens,
//! content tokens, and tool execution events live via SSE while persisting every step to JSONL.

use crate::hf::HfManager;
use crate::plugins::{execute_tool, openai_tool_definitions};
use crate::profiles::anm_data_dir;
use crate::runtime::RuntimeManager;
use crate::sessions::{append_step, load_session, now_ms, SessionDetail, StepKind, TrajectoryStep};
use futures_util::StreamExt;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;
use std::time::{Duration, Instant};
use tokio::sync::mpsc::UnboundedSender;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ThinkingMode {
    Auto,
    Off,
    Low,
    Medium,
    High,
    Xhigh,
}

impl Default for ThinkingMode {
    fn default() -> Self {
        ThinkingMode::Auto
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ToolsMode {
    Auto,
    Off,
    On,
}

impl Default for ToolsMode {
    fn default() -> Self {
        ToolsMode::Auto
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct AgentTurnOptions {
    pub thinking_mode: ThinkingMode,
    pub tools_mode: ToolsMode,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ProviderKind {
    LocalAnm,
    ExternalOpenAi,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProviderConfig {
    pub kind: ProviderKind,
    pub base_url: String,
    pub model: String,
    #[serde(default)]
    pub api_key: String,
    #[serde(default = "default_true")]
    pub enable_tools: bool,
    #[serde(default = "default_max_steps")]
    pub max_steps: usize,
}

fn default_true() -> bool {
    true
}

fn default_max_steps() -> usize {
    6
}

impl Default for ProviderConfig {
    fn default() -> Self {
        Self {
            kind: ProviderKind::LocalAnm,
            base_url: "https://api.deepseek.com/v1".into(),
            model: "deepseek-chat".into(),
            api_key: String::new(),
            enable_tools: true,
            max_steps: 6,
        }
    }
}

pub fn load_provider_config() -> ProviderConfig {
    let p = anm_data_dir().join("provider.json");
    fs::read_to_string(p)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

pub fn save_provider_config(cfg: &ProviderConfig) -> Result<(), String> {
    let p = anm_data_dir().join("provider.json");
    let raw = serde_json::to_string_pretty(cfg)
        .map_err(|e| format!("Error serializando proveedor: {e}"))?;
    fs::write(p, raw).map_err(|e| format!("Error guardando proveedor: {e}"))
}

fn split_think_blocks(raw: &str) -> (Option<String>, String) {
    if let Some(s) = raw.find("<think>") {
        if let Some(e) = raw.find("</think>") {
            if e > s + 7 {
                let think = raw[s + 7..e].trim().to_string();
                let body = format!("{}{}", &raw[..s], &raw[e + 8..]).trim().to_string();
                return (Some(think), body);
            }
        } else {
            // Handle unclosed <think> cleanly (e.g., model hit max_tokens inside reasoning)
            let think = raw[s + 7..].trim().to_string();
            let before = raw[..s].trim().to_string();
            return (if think.is_empty() { None } else { Some(think) }, before);
        }
    }
    (None, raw.trim().to_string())
}

/// Detects degenerate repetition loops in generated text (UTF-8 safe).
/// Returns the byte offset where the repeated tail begins if a >= 48-char block repeats 3+ times.
fn find_repetition_loop(text: &str) -> Option<usize> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    if n < 160 {
        return None;
    }
    let tail_start = n.saturating_sub(700);
    let tail_byte = chars[tail_start].0;
    let tail = &text[tail_byte..];
    for win in [64usize, 48usize] {
        if n < win * 3 {
            continue;
        }
        let mut idx = tail_start;
        while idx + win <= n {
            let start_b = chars[idx].0;
            let end_b = if idx + win < n { chars[idx + win].0 } else { text.len() };
            let needle = &text[start_b..end_b];
            if needle.trim().len() >= 24 && tail.matches(needle).count() >= 3 {
                // Find the second occurrence in the full text to truncate cleanly after one copy
                if let Some(first_rel) = text.find(needle) {
                    let after_first = first_rel + needle.len();
                    if let Some(second_rel) = text[after_first..].find(needle) {
                        return Some(after_first + second_rel);
                    }
                }
                return Some(start_b);
            }
            idx += 16;
        }
    }
    None
}

/// Returns true when the prompt explicitly mentions workspace/files/shell/hardware/model actions.
fn prompt_mentions_tool_intent(prompt: &str) -> bool {
    let low = prompt.to_lowercase();
    const CUES: &[&str] = &[
        "archivo", "archivos", "carpeta", "directorio", "workspace", "repositorio", "repo",
        "lista ", "listar", "lee ", "leer ", "busca ", "buscar ", "edita", "modifica", "escribe en",
        "guarda en", "ejecuta", "comando", "terminal", "powershell", "shell", "git ",
        "hardware", "gpu", "vram", "ram", "disco", "gguf", "modelos", "hugging", "hf ",
        "anm_", "fs_", "shell_exec", "file", "folder", "directory", "run ",
    ];
    CUES.iter().any(|c| low.contains(c))
}

/// Rebuilds clean alternating OpenAI/Jinja chat messages from persisted JSONL trajectory steps.
/// Properly pairs ToolCall + ToolResult without emitting orphan `role: "user"` blocks or consecutive user turns.
fn build_history_messages(sys_prompt: &str, steps: &[TrajectoryStep]) -> Vec<Value> {
    let mut messages: Vec<Value> = vec![json!({"role": "system", "content": sys_prompt})];

    let push_user = |msgs: &mut Vec<Value>, text: &str| {
        if let Some(last) = msgs.last_mut() {
            if last.get("role").and_then(Value::as_str) == Some("user") {
                let prev = last.get("content").and_then(Value::as_str).unwrap_or("");
                let merged = if prev.is_empty() {
                    text.to_string()
                } else {
                    format!("{prev}\n\n{text}")
                };
                last["content"] = json!(merged);
                return;
            }
        }
        msgs.push(json!({"role": "user", "content": text}));
    };

    let mut i = 0;
    while i < steps.len() {
        match steps[i].kind {
            StepKind::User => {
                push_user(&mut messages, &steps[i].content);
                i += 1;
            }
            StepKind::Assistant => {
                let trimmed = steps[i].content.trim();
                if !trimmed.is_empty() && trimmed != "(sin texto generado)" {
                    messages.push(json!({"role": "assistant", "content": trimmed}));
                }
                i += 1;
            }
            StepKind::ToolCall => {
                let mut calls = Vec::new();
                let mut results = Vec::new();
                let mut j = i;
                while j < steps.len()
                    && (steps[j].kind == StepKind::ToolCall || steps[j].kind == StepKind::ToolResult)
                {
                    if steps[j].kind == StepKind::ToolCall {
                        let name = steps[j].tool_name.clone().unwrap_or_else(|| "tool".into());
                        let call_id = format!("hist_call_{}", steps[j].seq);
                        let args_str = steps[j]
                            .payload
                            .as_ref()
                            .map(|v| v.to_string())
                            .unwrap_or_else(|| steps[j].content.clone());
                        calls.push((call_id, name, args_str));
                    } else if steps[j].kind == StepKind::ToolResult {
                        results.push((
                            steps[j].tool_name.clone().unwrap_or_else(|| "tool".into()),
                            steps[j].content.clone(),
                        ));
                    }
                    j += 1;
                }
                // Only emit valid paired tool calls (skip incomplete or direct-tool calls without prior user)
                if !calls.is_empty()
                    && calls.len() == results.len()
                    && messages.len() > 1
                {
                    let tc_json: Vec<Value> = calls
                        .iter()
                        .map(|(id, name, args)| {
                            json!({
                                "id": id,
                                "type": "function",
                                "function": { "name": name, "arguments": args }
                            })
                        })
                        .collect();
                    messages.push(json!({
                        "role": "assistant",
                        "content": "",
                        "tool_calls": tc_json
                    }));
                    for ((id, name, _), (_, out)) in calls.iter().zip(results.iter()) {
                        let clipped = if out.len() > 3000 {
                            let mut end = 3000;
                            while !out.is_char_boundary(end) && end > 0 {
                                end -= 1;
                            }
                            format!("{}…", &out[..end])
                        } else {
                            out.clone()
                        };
                        messages.push(json!({
                            "role": "tool",
                            "tool_call_id": id,
                            "name": name,
                            "content": clipped
                        }));
                    }
                }
                i = j;
            }
            _ => {
                i += 1;
            }
        }
    }

    messages
}

fn parse_xml_tool_calls(text: &str) -> Vec<(String, Value)> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(s) = rest.find("<tool_call>") {
        let after = &rest[s + 11..];
        let Some(e) = after.find("</tool_call>") else {
            break;
        };
        let snippet = after[..e].trim();
        if let Ok(v) = serde_json::from_str::<Value>(snippet) {
            if let Some(name) = v.get("name").and_then(Value::as_str) {
                let args = v.get("arguments").cloned().unwrap_or_else(|| json!({}));
                out.push((name.to_string(), args));
            }
        }
        rest = &after[e + 12..];
    }
    out
}

fn emit_sse(tx: &Option<UnboundedSender<String>>, payload: Value) {
    if let Some(sender) = tx {
        if let Ok(s) = serde_json::to_string(&payload) {
            let _ = sender.send(format!("data: {s}\n\n"));
        }
    }
}

#[derive(Default)]
struct StreamToolAcc {
    id: String,
    name: String,
    args_buf: String,
}

fn apply_local_sampling_and_thinking(
    body: &mut Value,
    temperature: f64,
    thinking_mode: ThinkingMode,
    active_fragile_local: bool,
    active_loop_arch: bool,
    active_effort_arch: bool,
    supports_xhigh_effort: bool,
) {
    // Looped / shortconv architectures (inkling2_loop, glm_loop) cannot reliably restore
    // truncated multi-loop recurrent state from llama-server's prefix cache.
    if active_loop_arch {
        body["cache_prompt"] = json!(false);
    }

    // Respect the user's chosen ThinkingMode faithfully — never silently force `low` when the user
    // asked for Auto, Medium, High, or Maximum (`xhigh`).
    // Verified llama-server contract (`_llama_src/tools/server/server-common.cpp:1693-1752`):
    // - Auto: omit effort/budget overrides so the model uses its native default freely.
    // - Off on effort-map templates (muse/inkling2/gpt-oss): keep `reasoning_effort: "low"` in
    //   `chat_template_kwargs` + `reasoning_budget_tokens: 0` (top-level `"none"` gets erased back to `xhigh`).
    // - Low / Medium / High / Xhigh: send the exact matching effort level on effort-map templates,
    //   and token budgets on non-effort templates (with `-1` unlimited on Xhigh).
    match thinking_mode {
        ThinkingMode::Auto => {
            // Leave model's native reasoning_effort and budget untouched.
        }
        ThinkingMode::Off => {
            if active_effort_arch {
                // On effort-map templates (muse-glimmer/muse-spark/gpt-oss), forcing reasoning_budget_tokens=0
                // can trigger premature <|eot|> with 0 answer tokens on 2-bit quants; use low effort + enable_thinking=false.
                body["chat_template_kwargs"] = json!({
                    "reasoning_effort": "low",
                    "enable_thinking": false
                });
            } else {
                body["reasoning_budget_tokens"] = json!(0);
                body["reasoning_effort"] = json!("none");
                body["chat_template_kwargs"] = json!({"enable_thinking": false});
            }
        }
        ThinkingMode::Low => {
            if active_effort_arch {
                body["chat_template_kwargs"] = json!({"reasoning_effort": "low"});
            } else {
                body["reasoning_budget_tokens"] = json!(512);
            }
        }
        ThinkingMode::Medium => {
            if active_effort_arch {
                body["chat_template_kwargs"] = json!({"reasoning_effort": "medium"});
            } else {
                body["reasoning_budget_tokens"] = json!(1536);
            }
        }
        ThinkingMode::High => {
            if active_effort_arch {
                body["chat_template_kwargs"] = json!({"reasoning_effort": "high"});
            } else {
                body["reasoning_budget_tokens"] = json!(4096);
            }
        }
        ThinkingMode::Xhigh => {
            body["reasoning_budget_tokens"] = json!(-1);
            if active_effort_arch {
                let eff = if supports_xhigh_effort { "xhigh" } else { "high" };
                body["chat_template_kwargs"] = json!({"reasoning_effort": eff});
            }
        }
    }

    // Universal anti-loop sampler settings (repeat_last_n=256 catches paragraph-scale loops;
    // min_p=0.05 + mild presence_penalty prevents EOS-less repetition without hurting normal prose).
    if active_fragile_local {
        body["temperature"] = json!(temperature.max(0.55));
        body["top_p"] = json!(0.95);
        body["min_p"] = json!(0.05);
        body["repeat_penalty"] = json!(1.08);
        body["repeat_last_n"] = json!(256);
        body["presence_penalty"] = json!(0.20);
    } else {
        body["min_p"] = json!(0.05);
        body["repeat_penalty"] = json!(1.06);
        body["repeat_last_n"] = json!(256);
        body["presence_penalty"] = json!(0.15);
    }
}

fn tool_call_signature(tool_name: &str, args: &Value) -> String {
    let target = args
        .get("path")
        .or_else(|| args.get("command"))
        .or_else(|| args.get("query"))
        .or_else(|| args.get("subpath"))
        .or_else(|| args.get("repo_id"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    format!("{tool_name}::{target}")
}

/// Keeps at most one call per (tool_name, target) within a single model step (prefers the latest call
/// when a low-bit model emits duplicate fs_write calls to the same file in one turn).
fn dedup_step_tool_calls(calls: Vec<(String, String, Value)>) -> Vec<(String, String, Value)> {
    let mut last_idx_by_sig: HashMap<String, usize> = HashMap::new();
    for (idx, (_, name, args)) in calls.iter().enumerate() {
        last_idx_by_sig.insert(tool_call_signature(name, args), idx);
    }
    calls
        .into_iter()
        .enumerate()
        .filter(|(idx, (_, name, args))| {
            last_idx_by_sig.get(&tool_call_signature(name, args)) == Some(idx)
        })
        .map(|(_, item)| item)
        .collect()
}

fn should_attach_tools(
    tools_mode: ToolsMode,
    provider_enable_tools: bool,
    _active_fragile_local: bool,
    prompt: &str,
) -> bool {
    match tools_mode {
        ToolsMode::Off => false,
        ToolsMode::On => true,
        // In Auto mode, only inject the ~1,400-token JSON tool schemas when the prompt
        // actually mentions workspace/files/shell/hardware/models (avoids massive cold prefill
        // delays on plain chat turns like "hola" or pasted code debugging on large MoE models).
        ToolsMode::Auto => provider_enable_tools && prompt_mentions_tool_intent(prompt),
    }
}

async fn execute_agent_loop(
    session_id: &str,
    user_prompt: &str,
    temperature: f64,
    max_tokens: u32,
    options: AgentTurnOptions,
    provider: &ProviderConfig,
    runtime: &RuntimeManager,
    models_dir: &Path,
    hf: &HfManager,
    tx: Option<UnboundedSender<String>>,
) -> Result<SessionDetail, String> {
    let prompt = user_prompt.trim();
    if prompt.is_empty() {
        return Err("El mensaje no puede estar vacío.".into());
    }

    let detail = load_session(session_id)?;
    let workspace = Path::new(&detail.meta.workspace_dir);
    let workspace_root = if workspace.is_dir() {
        workspace.to_path_buf()
    } else {
        models_dir.parent().unwrap_or(models_dir).to_path_buf()
    };

    // 1. Persist & immediately emit user step
    let user_step = append_step(
        session_id,
        TrajectoryStep {
            seq: 0,
            timestamp_ms: now_ms(),
            kind: StepKind::User,
            title: "Usuario".into(),
            content: prompt.to_string(),
            tool_name: None,
            duration_ms: None,
            tokens: None,
            decode_tps: None,
            payload: None,
        },
    )?;
    emit_sse(&tx, json!({"type": "user", "step": user_step}));

    let (active_fragile_local, active_loop_arch, active_effort_arch, supports_xhigh_effort) =
        if provider.kind == ProviderKind::LocalAnm {
            let snap = runtime.snapshot().await;
            snap.active_model
                .as_ref()
                .map(|m| {
                    let a = m.architecture.to_ascii_lowercase();
                    let is_loop = a.contains("loop") || a.contains("inkling2");
                    let is_muse = a.contains("muse");
                    let is_effort = a.contains("inkling2") || a == "gpt-oss" || is_muse;
                    let is_fragile = m.estimated_bpw < 2.15 || is_loop;
                    (is_fragile, is_loop, is_effort, is_muse)
                })
                .unwrap_or((false, false, false, false))
        } else {
            (false, false, false, false)
        };
    let attach_tools = should_attach_tools(
        options.tools_mode,
        provider.enable_tools,
        active_fragile_local,
        prompt,
    );
    let tools = if attach_tools {
        openai_tool_definitions()
    } else {
        Vec::new()
    };

    // Only mention workspace tools in the system prompt when tools are actually attached
    // (avoids confusing low-bit models into overthinking about tools on plain conversation turns).
    let sys_prompt = if tools.is_empty() {
        "Eres un asistente técnico útil. Responde en español claro, directo y con Markdown limpio (usa bloques ```lenguaje para código).".to_string()
    } else {
        format!(
            "Eres el asistente técnico de ANM Harness en Windows (PowerShell), workspace: {}.\n\
             Responde en español claro, directo y con Markdown limpio (usa bloques ```lenguaje para código).\n\
             Usa las herramientas SOLO cuando el usuario pida inspeccionar/editar/ejecutar archivos del workspace o revisar hardware/modelos. \
             En shell_exec usa sintaxis de PowerShell (nunca `ls -la`). Nunca inventes salidas de herramientas.",
            workspace_root.display()
        )
    };
    let updated = load_session(session_id)?;
    let mut messages = build_history_messages(&sys_prompt, &updated.steps);
    let max_steps = provider.max_steps.clamp(2, 8);
    let mut rescued_empty_after_reasoning = false;
    let mut force_final_answer = false;
    let mut emitted_assistant = false;
    let mut tool_target_counts: HashMap<String, usize> = HashMap::new();
    let mut tool_exact_counts: HashMap<String, usize> = HashMap::new();
    let http = Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(180))
        .build()
        .map_err(|e| format!("Error creando cliente HTTP: {e}"))?;

    for step_idx in 0..max_steps {
        let is_last_step = step_idx + 1 >= max_steps;
        let allow_tools_this_step = !tools.is_empty() && !force_final_answer && !is_last_step;
        if !allow_tools_this_step && (force_final_answer || (is_last_step && !tools.is_empty())) {
            messages.push(json!({
                "role": "user",
                "content": "No invoques más herramientas. Entrega ahora tu respuesta final completa en español (incluye el código completo o el resultado final de lo ejecutado)."
            }));
        }

        emit_sse(
            &tx,
            json!({
                "type": "status",
                "label": if step_idx == 0 {
                    "Pensando…"
                } else if !allow_tools_this_step {
                    "Sintetizando respuesta final…"
                } else {
                    "Ejecutando siguiente paso…"
                }
            }),
        );

        let use_stream = tx.is_some();
        let mut body = json!({
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": use_stream
        });
        if provider.kind == ProviderKind::LocalAnm {
            let effective_thinking = if rescued_empty_after_reasoning {
                ThinkingMode::Low
            } else {
                options.thinking_mode
            };
            let effective_temp = if rescued_empty_after_reasoning {
                temperature.max(0.65)
            } else {
                temperature
            };
            body["temperature"] = json!(effective_temp);
            if rescued_empty_after_reasoning {
                body["cache_prompt"] = json!(false);
            }
            apply_local_sampling_and_thinking(
                &mut body,
                effective_temp,
                effective_thinking,
                active_fragile_local,
                active_loop_arch,
                active_effort_arch,
                supports_xhigh_effort,
            );
        }
        if allow_tools_this_step {
            body["tools"] = Value::Array(tools.clone());
            body["tool_choice"] = json!("auto");
        }

        let t0 = Instant::now();
        let upstream = match provider.kind {
            ProviderKind::LocalAnm => {
                let mut resp = runtime.proxy_chat_completion(body.clone()).await?;
                if !resp.status().is_success() {
                    let st = resp.status();
                    let txt = resp.text().await.unwrap_or_default();
                    // 2-bit reasoning quants (e.g. Muse-Glimmer AD-IQ2_V2) can occasionally emit a
                    // malformed channel header that trips llama-server's strict peg-native parser (HTTP 500).
                    // Retry once with fresh cache and clean low-effort sampling before surfacing an error.
                    if st.as_u16() == 500 && txt.to_ascii_lowercase().contains("peg-native") {
                        let mut retry_body = body.clone();
                        retry_body["cache_prompt"] = json!(false);
                        retry_body["temperature"] = json!(temperature.max(0.7));
                        retry_body["chat_template_kwargs"] = json!({
                            "reasoning_effort": "low",
                            "enable_thinking": false
                        });
                        resp = runtime.proxy_chat_completion(retry_body).await?;
                        if !resp.status().is_success() {
                            let st2 = resp.status();
                            let txt2 = resp.text().await.unwrap_or_default();
                            return Err(format!("Motor local ANM devolvió HTTP {st2}: {txt2}"));
                        }
                    } else {
                        return Err(format!("Motor local ANM devolvió HTTP {st}: {txt}"));
                    }
                }
                resp
            }
            ProviderKind::ExternalOpenAi => {
                if provider.api_key.trim().is_empty() && provider.base_url.contains("https://") {
                    return Err("Configura una API Key para el proveedor externo en Modelos.".into());
                }
                body["model"] = json!(provider.model);
                let url = format!("{}/chat/completions", provider.base_url.trim_end_matches('/'));
                let mut req = http.post(&url).json(&body);
                if !provider.api_key.trim().is_empty() {
                    req = req.header("Authorization", format!("Bearer {}", provider.api_key.trim()));
                }
                let resp = req
                    .send()
                    .await
                    .map_err(|e| format!("Error llamando proveedor externo: {e}"))?;
                if !resp.status().is_success() {
                    let st = resp.status();
                    let txt = resp.text().await.unwrap_or_default();
                    return Err(format!("Proveedor externo devolvió HTTP {st}: {txt}"));
                }
                resp
            }
        };

        let mut raw_content = String::new();
        let mut explicit_reasoning = String::new();
        let mut tool_accs: BTreeMap<usize, StreamToolAcc> = BTreeMap::new();
        let mut decode_tps: Option<f64> = None;
        let mut prompt_tps: Option<f64> = None;
        let mut tokens: Option<u64> = None;
        let mut timings_val: Option<Value> = None;

        if use_stream {
            let mut stream = upstream.bytes_stream();
            let mut buf = String::new();
            let mut in_inline_think = false;
            let mut tok_chunks: u64 = 0;

            let mut loop_broken = false;
            while let Some(chunk_res) = stream.next().await {
                if loop_broken {
                    break;
                }
                let bytes = chunk_res.map_err(|e| format!("Stream interrumpido: {e}"))?;
                buf.push_str(&String::from_utf8_lossy(&bytes));
                while let Some(nl) = buf.find('\n') {
                    let line = buf[..nl].trim().to_string();
                    buf.drain(..=nl);
                    if !line.starts_with("data:") {
                        continue;
                    }
                    let data_s = line[5..].trim();
                    if data_s.is_empty() || data_s == "[DONE]" {
                        continue;
                    }
                    let Ok(ev) = serde_json::from_str::<Value>(data_s) else {
                        continue;
                    };

                    if let Some(t) = ev.get("timings") {
                        timings_val = Some(t.clone());
                        if let Some(v) = t.get("predicted_per_second").and_then(Value::as_f64) {
                            decode_tps = Some(v);
                        }
                        if let Some(v) = t.get("prompt_per_second").and_then(Value::as_f64) {
                            prompt_tps = Some(v);
                        }
                        if let Some(v) = t.get("predicted_n").and_then(Value::as_u64) {
                            tokens = Some(v);
                        }
                    }
                    if let Some(v) = ev
                        .get("usage")
                        .and_then(|u| u.get("completion_tokens"))
                        .and_then(Value::as_u64)
                    {
                        tokens = Some(v);
                    }

                    let Some(delta) = ev
                        .get("choices")
                        .and_then(|c| c.get(0))
                        .and_then(|c| c.get("delta"))
                    else {
                        continue;
                    };

                    if let Some(r) = delta.get("reasoning_content").and_then(Value::as_str) {
                        if !r.is_empty() {
                            tok_chunks += 1;
                            explicit_reasoning.push_str(r);
                            emit_sse(&tx, json!({"type": "reasoning_delta", "text": r}));
                            if tok_chunks % 24 == 0 && find_repetition_loop(&explicit_reasoning).is_some() {
                                if let Some(cut) = find_repetition_loop(&explicit_reasoning) {
                                    explicit_reasoning.truncate(cut);
                                }
                                loop_broken = true;
                                break;
                            }
                        }
                    }

                    if let Some(c) = delta.get("content").and_then(Value::as_str) {
                        if !c.is_empty() {
                            tok_chunks += 1;
                            raw_content.push_str(c);
                            // Route inline <think>...</think> cleanly during streaming
                            if c.contains("<think>") {
                                in_inline_think = true;
                                let after = c.replace("<think>", "");
                                if !after.is_empty() {
                                    emit_sse(&tx, json!({"type": "reasoning_delta", "text": after}));
                                }
                            } else if in_inline_think && c.contains("</think>") {
                                in_inline_think = false;
                                let parts: Vec<&str> = c.splitn(2, "</think>").collect();
                                if !parts[0].is_empty() {
                                    emit_sse(&tx, json!({"type": "reasoning_delta", "text": parts[0]}));
                                }
                                if parts.len() > 1 && !parts[1].is_empty() {
                                    emit_sse(&tx, json!({"type": "content_delta", "text": parts[1]}));
                                }
                            } else if in_inline_think {
                                emit_sse(&tx, json!({"type": "reasoning_delta", "text": c}));
                            } else if !raw_content.contains("<tool_call>") {
                                emit_sse(&tx, json!({"type": "content_delta", "text": c}));
                            }
                            if tok_chunks % 24 == 0 && find_repetition_loop(&raw_content).is_some() {
                                if let Some(cut) = find_repetition_loop(&raw_content) {
                                    raw_content.truncate(cut);
                                }
                                loop_broken = true;
                                break;
                            }
                        }
                    }

                    if let Some(tc_arr) = delta.get("tool_calls").and_then(Value::as_array) {
                        for tc in tc_arr {
                            let idx = tc.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                            let entry = tool_accs.entry(idx).or_default();
                            if let Some(id) = tc.get("id").and_then(Value::as_str) {
                                if !id.is_empty() {
                                    entry.id = id.to_string();
                                }
                            }
                            if let Some(f) = tc.get("function") {
                                if let Some(n) = f.get("name").and_then(Value::as_str) {
                                    entry.name.push_str(n);
                                }
                                if let Some(a) = f.get("arguments").and_then(Value::as_str) {
                                    entry.args_buf.push_str(a);
                                }
                            }
                        }
                    }
                }
            }

            if tokens.is_none() && tok_chunks > 0 {
                tokens = Some(tok_chunks);
            }
        } else {
            let resp_json = upstream
                .json::<Value>()
                .await
                .map_err(|e| format!("Error parseando respuesta JSON: {e}"))?;
            timings_val = resp_json.get("timings").cloned();
            decode_tps = resp_json
                .get("timings")
                .and_then(|t| t.get("predicted_per_second"))
                .and_then(Value::as_f64);
            prompt_tps = resp_json
                .get("timings")
                .and_then(|t| t.get("prompt_per_second"))
                .and_then(Value::as_f64);
            tokens = resp_json
                .get("timings")
                .and_then(|t| t.get("predicted_n"))
                .and_then(Value::as_u64)
                .or_else(|| {
                    resp_json
                        .get("usage")
                        .and_then(|u| u.get("completion_tokens"))
                        .and_then(Value::as_u64)
                });
            let msg = resp_json
                .get("choices")
                .and_then(|c| c.get(0))
                .and_then(|c| c.get("message"))
                .cloned()
                .unwrap_or_else(|| json!({}));
            raw_content = msg
                .get("content")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            explicit_reasoning = msg
                .get("reasoning_content")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_string();
            if let Some(arr) = msg.get("tool_calls").and_then(Value::as_array) {
                for (i, tc) in arr.iter().enumerate() {
                    let id = tc
                        .get("id")
                        .and_then(Value::as_str)
                        .map(String::from)
                        .unwrap_or_else(|| format!("call_{step_idx}_{i}"));
                    let name = tc
                        .get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    let args_str = match tc.get("function").and_then(|f| f.get("arguments")) {
                        Some(Value::String(s)) => s.clone(),
                        Some(v) => v.to_string(),
                        None => "{}".to_string(),
                    };
                    if !name.is_empty() {
                        tool_accs.insert(
                            i,
                            StreamToolAcc {
                                id,
                                name,
                                args_buf: args_str,
                            },
                        );
                    }
                }
            }
        }

        let elapsed_ms = t0.elapsed().as_millis() as u64;
        if decode_tps.is_none() {
            if let Some(toks) = tokens {
                if elapsed_ms > 50 {
                    decode_tps = Some(((toks as f64) / (elapsed_ms as f64 / 1000.0) * 100.0).round() / 100.0);
                }
            }
        }
        if decode_tps.is_some() {
            runtime.record_measured_tps(decode_tps, prompt_tps).await;
        }

        if let Some(cut) = find_repetition_loop(&explicit_reasoning) {
            explicit_reasoning.truncate(cut);
        }
        if let Some(cut) = find_repetition_loop(&raw_content) {
            raw_content.truncate(cut);
        }

        let (parsed_think, clean_content) = split_think_blocks(&raw_content);
        let reasoning = if !explicit_reasoning.is_empty() {
            Some(explicit_reasoning)
        } else {
            parsed_think
        };

        if let Some(ref r) = reasoning {
            let step = append_step(
                session_id,
                TrajectoryStep {
                    seq: 0,
                    timestamp_ms: now_ms(),
                    kind: StepKind::Reasoning,
                    title: format!("Razonamiento (paso {})", step_idx + 1),
                    content: r.clone(),
                    tool_name: None,
                    duration_ms: Some(elapsed_ms),
                    tokens,
                    decode_tps,
                    payload: None,
                },
            )?;
            emit_sse(&tx, json!({"type": "reasoning_done", "step": step}));
        }

        let mut pending_calls: Vec<(String, String, Value)> = Vec::new();
        for (idx, acc) in tool_accs {
            if !acc.name.is_empty() {
                let id = if acc.id.is_empty() {
                    format!("call_{step_idx}_{idx}")
                } else {
                    acc.id
                };
                let args_val = serde_json::from_str::<Value>(&acc.args_buf).unwrap_or_else(|_| json!({}));
                pending_calls.push((id, acc.name, args_val));
            }
        }
        if pending_calls.is_empty() && allow_tools_this_step && clean_content.contains("<tool_call>") {
            for (i, (name, args)) in parse_xml_tool_calls(&clean_content).into_iter().enumerate() {
                pending_calls.push((format!("xml_{step_idx}_{i}"), name, args));
            }
        }
        if !allow_tools_this_step {
            pending_calls.clear();
        } else {
            pending_calls = dedup_step_tool_calls(pending_calls);
        }

        if pending_calls.is_empty() {
            // If a reasoning model emitted a thought trace and prematurely hit EOT/EOS before writing
            // the final answer (common on 2-bit reasoning quants), do ONE direct answer-only pass.
            if clean_content.is_empty()
                && reasoning.is_some()
                && !rescued_empty_after_reasoning
                && provider.kind == ProviderKind::LocalAnm
                && step_idx + 1 < max_steps
            {
                rescued_empty_after_reasoning = true;
                messages.push(json!({
                    "role": "user",
                    "content": "Responde ahora de forma directa y clara al mensaje anterior en español."
                }));
                continue;
            }

            let step = append_step(
                session_id,
                TrajectoryStep {
                    seq: 0,
                    timestamp_ms: now_ms(),
                    kind: StepKind::Assistant,
                    title: "Respuesta".into(),
                    content: if clean_content.is_empty() {
                        "(sin texto generado)".into()
                    } else {
                        clean_content
                    },
                    tool_name: None,
                    duration_ms: Some(elapsed_ms),
                    tokens,
                    decode_tps,
                    payload: timings_val,
                },
            )?;
            emit_sse(&tx, json!({"type": "assistant", "step": step}));
            emitted_assistant = true;
            break;
        }

        // Rebuild assistant tool_calls message for multi-step history
        let tc_json: Vec<Value> = pending_calls
            .iter()
            .map(|(id, name, args)| {
                json!({
                    "id": id,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": args.to_string()
                    }
                })
            })
            .collect();
        messages.push(json!({
            "role": "assistant",
            "content": "",
            "tool_calls": tc_json
        }));

        for (call_id, tool_name, args_val) in pending_calls {
            let target_sig = tool_call_signature(&tool_name, &args_val);
            let exact_sig = format!("{tool_name}::{}", args_val);
            let target_hits = {
                let c = tool_target_counts.entry(target_sig).or_insert(0);
                *c += 1;
                *c
            };
            let exact_hits = {
                let c = tool_exact_counts.entry(exact_sig).or_insert(0);
                *c += 1;
                *c
            };

            let call_step = append_step(
                session_id,
                TrajectoryStep {
                    seq: 0,
                    timestamp_ms: now_ms(),
                    kind: StepKind::ToolCall,
                    title: format!("Llamada a {tool_name}"),
                    content: serde_json::to_string_pretty(&args_val).unwrap_or_default(),
                    tool_name: Some(tool_name.clone()),
                    duration_ms: None,
                    tokens: None,
                    decode_tps: None,
                    payload: Some(args_val.clone()),
                },
            )?;
            emit_sse(&tx, json!({"type": "tool_call", "step": call_step}));

            // Allow one legitimate edit-after-test retry on the same target,
            // but break exact repeated calls (>=2) or runaway overwrites (>=3).
            if exact_hits >= 2 || target_hits >= 3 {
                force_final_answer = true;
                let guard_msg = format!(
                    "Bucle de herramienta detenido: repetiste '{tool_name}' sobre el mismo destino ({target_hits} veces). No vuelvas a llamar esta herramienta; entrega ahora la respuesta final al usuario."
                );
                let res_step = append_step(
                    session_id,
                    TrajectoryStep {
                        seq: 0,
                        timestamp_ms: now_ms(),
                        kind: StepKind::ToolResult,
                        title: format!("Guardia anti-bucle ({tool_name})"),
                        content: guard_msg.clone(),
                        tool_name: Some(tool_name.clone()),
                        duration_ms: Some(0),
                        tokens: None,
                        decode_tps: None,
                        payload: Some(json!({"ok": false, "loop_guard": true})),
                    },
                )?;
                emit_sse(&tx, json!({"type": "tool_result", "step": res_step}));
                messages.push(json!({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": tool_name,
                    "content": guard_msg
                }));
                continue;
            }

            emit_sse(
                &tx,
                json!({"type": "status", "label": format!("Ejecutando {tool_name}…")}),
            );

            let result = execute_tool(&tool_name, &args_val, &workspace_root, models_dir, hf).await;
            let res_step = append_step(
                session_id,
                TrajectoryStep {
                    seq: 0,
                    timestamp_ms: now_ms(),
                    kind: StepKind::ToolResult,
                    title: if result.ok {
                        format!("Salida de {tool_name}")
                    } else {
                        format!("Error en {tool_name}")
                    },
                    content: result.output.clone(),
                    tool_name: Some(tool_name.clone()),
                    duration_ms: Some(result.duration_ms),
                    tokens: None,
                    decode_tps: None,
                    payload: Some(json!({"ok": result.ok})),
                },
            )?;
            emit_sse(&tx, json!({"type": "tool_result", "step": res_step}));

            messages.push(json!({
                "role": "tool",
                "tool_call_id": call_id,
                "name": tool_name,
                "content": result.output
            }));
        }
    }

    if !emitted_assistant {
        let step = append_step(
            session_id,
            TrajectoryStep {
                seq: 0,
                timestamp_ms: now_ms(),
                kind: StepKind::Assistant,
                title: "Respuesta".into(),
                content: "El agente alcanzó el límite de pasos de herramientas sin cerrar una respuesta final. Revisa las salidas arriba o intenta con un modo de pensamiento más bajo / Tools en Off.".into(),
                tool_name: None,
                duration_ms: None,
                tokens: None,
                decode_tps: None,
                payload: None,
            },
        )?;
        emit_sse(&tx, json!({"type": "assistant", "step": step}));
    }

    load_session(session_id)
}

pub async fn run_agent_turn(
    session_id: &str,
    user_prompt: &str,
    temperature: f64,
    max_tokens: u32,
    options: AgentTurnOptions,
    provider: &ProviderConfig,
    runtime: &RuntimeManager,
    models_dir: &Path,
    hf: &HfManager,
) -> Result<SessionDetail, String> {
    execute_agent_loop(
        session_id,
        user_prompt,
        temperature,
        max_tokens,
        options,
        provider,
        runtime,
        models_dir,
        hf,
        None,
    )
    .await
}

pub async fn run_agent_turn_stream(
    session_id: String,
    user_prompt: String,
    temperature: f64,
    max_tokens: u32,
    options: AgentTurnOptions,
    provider: ProviderConfig,
    runtime: RuntimeManager,
    models_dir: std::path::PathBuf,
    hf: HfManager,
    tx: UnboundedSender<String>,
) {
    match execute_agent_loop(
        &session_id,
        &user_prompt,
        temperature,
        max_tokens,
        options,
        &provider,
        &runtime,
        &models_dir,
        &hf,
        Some(tx.clone()),
    )
    .await
    {
        Ok(session) => {
            emit_sse(&Some(tx), json!({"type": "done", "session": session}));
        }
        Err(msg) => {
            emit_sse(&Some(tx), json!({"type": "error", "message": msg}));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repetition_loop_detector_catches_three_copies_and_ignores_normal_prose() {
        let normal = "Aquí tienes un script en Python que genera un PIN aleatorio de 6 dígitos y calcula su hash SHA-256 con hashlib.";
        assert!(find_repetition_loop(normal).is_none());

        let chunk = "¡Hola! ¿Qué te gusta hacer? ¿Necesitas algo de mí para hoy o quieres que revise el workspace? ";
        let looped = format!("{chunk}{chunk}{chunk}{chunk}");
        let cut = find_repetition_loop(&looped);
        assert!(cut.is_some());
        assert!(cut.unwrap() <= chunk.len() + 20);
    }

    #[test]
    fn history_builder_pairs_tools_and_merges_consecutive_user_steps() {
        let mk = |seq, kind, content: &str, tool: Option<&str>| TrajectoryStep {
            seq,
            timestamp_ms: 0,
            kind,
            title: String::new(),
            content: content.into(),
            tool_name: tool.map(String::from),
            duration_ms: None,
            tokens: None,
            decode_tps: None,
            payload: Some(json!({"subpath": ""})),
        };
        let steps = vec![
            mk(1, StepKind::User, "lista archivos", None),
            mk(2, StepKind::ToolCall, "{}", Some("fs_list")),
            mk(3, StepKind::ToolResult, "README.md", Some("fs_list")),
            mk(4, StepKind::Assistant, "Hay 1 archivo.", None),
            mk(5, StepKind::User, "haz python", None),
            mk(6, StepKind::User, "con sha256", None),
        ];
        let msgs = build_history_messages("sys", &steps);
        assert_eq!(msgs[0]["role"], "system");
        assert_eq!(msgs[1]["role"], "user");
        assert_eq!(msgs[2]["role"], "assistant");
        assert_eq!(msgs[2]["content"], "");
        assert!(msgs[2]["tool_calls"].is_array());
        assert_eq!(msgs[3]["role"], "tool");
        assert_eq!(msgs[4]["role"], "assistant");
        assert_eq!(msgs[5]["role"], "user");
        assert!(msgs[5]["content"].as_str().unwrap().contains("con sha256"));
        assert_eq!(msgs.len(), 6);
    }

    #[test]
    fn thinking_and_tools_modes_emit_verified_llama_server_fields() {
        // Auto: never overrides model default effort or budget
        let mut auto_body = json!({"messages": []});
        apply_local_sampling_and_thinking(&mut auto_body, 0.2, ThinkingMode::Auto, true, false, true, true);
        assert!(auto_body.get("reasoning_effort").is_none());
        assert!(auto_body.get("reasoning_budget_tokens").is_none());
        assert!(auto_body.get("chat_template_kwargs").is_none());

        // Standard Off
        let mut off_body = json!({"messages": []});
        apply_local_sampling_and_thinking(&mut off_body, 0.2, ThinkingMode::Off, false, false, false, false);
        assert_eq!(off_body["reasoning_effort"], "none");
        assert_eq!(off_body["reasoning_budget_tokens"], 0);
        assert_eq!(off_body["chat_template_kwargs"]["enable_thinking"], false);

        // Effort-map Off (muse-glimmer, inkling2, gpt-oss): preserves reasoning_effort="low" without top-level "none"
        // or reasoning_budget_tokens=0 (which causes premature <|eot|> empty answers on 2-bit muse quants).
        let mut muse_off = json!({"messages": []});
        apply_local_sampling_and_thinking(&mut muse_off, 0.2, ThinkingMode::Off, true, false, true, true);
        assert!(muse_off.get("reasoning_effort").is_none());
        assert!(muse_off.get("reasoning_budget_tokens").is_none());
        assert_eq!(muse_off["chat_template_kwargs"]["reasoning_effort"], "low");
        assert_eq!(muse_off["chat_template_kwargs"]["enable_thinking"], false);

        // Medium, High, and Xhigh pass exact user choice on muse; Xhigh clamps safely to high on 3-level templates
        let mut muse_med = json!({"messages": []});
        apply_local_sampling_and_thinking(&mut muse_med, 0.2, ThinkingMode::Medium, true, false, true, true);
        assert_eq!(muse_med["chat_template_kwargs"]["reasoning_effort"], "medium");

        let mut muse_high = json!({"messages": []});
        apply_local_sampling_and_thinking(&mut muse_high, 0.2, ThinkingMode::High, true, false, true, true);
        assert_eq!(muse_high["chat_template_kwargs"]["reasoning_effort"], "high");

        let mut muse_xhigh = json!({"messages": []});
        apply_local_sampling_and_thinking(&mut muse_xhigh, 0.2, ThinkingMode::Xhigh, true, false, true, true);
        assert_eq!(muse_xhigh["chat_template_kwargs"]["reasoning_effort"], "xhigh");
        assert_eq!(muse_xhigh["reasoning_budget_tokens"], -1);

        let mut gpt_xhigh = json!({"messages": []});
        apply_local_sampling_and_thinking(&mut gpt_xhigh, 0.2, ThinkingMode::Xhigh, false, false, true, false);
        assert_eq!(gpt_xhigh["chat_template_kwargs"]["reasoning_effort"], "high");
        assert_eq!(gpt_xhigh["reasoning_budget_tokens"], -1);

        let mut std_med = json!({"messages": []});
        apply_local_sampling_and_thinking(&mut std_med, 0.2, ThinkingMode::Medium, false, false, false, false);
        assert_eq!(std_med["reasoning_budget_tokens"], 1536);

        assert!(!should_attach_tools(ToolsMode::Off, true, false, "lista archivos"));
        assert!(should_attach_tools(ToolsMode::On, false, true, "hola"));
        assert!(!should_attach_tools(ToolsMode::Auto, true, true, "cuanto es 2+2"));
        assert!(!should_attach_tools(ToolsMode::Auto, true, false, "hola"));
        assert!(should_attach_tools(ToolsMode::Auto, true, false, "lista archivos del repo"));
        assert!(should_attach_tools(ToolsMode::Auto, true, true, "lista archivos del repo"));
    }

    #[test]
    fn dedup_step_tool_calls_collapses_duplicate_writes_and_keeps_distinct_targets() {
        let calls = vec![
            ("c1".into(), "fs_write".into(), json!({"path": "placeholder.txt", "content": "v1"})),
            ("c2".into(), "fs_write".into(), json!({"path": "placeholder.txt", "content": "v2"})),
            ("c3".into(), "shell_exec".into(), json!({"command": "python test.py"})),
        ];
        let deduped = dedup_step_tool_calls(calls);
        assert_eq!(deduped.len(), 2);
        assert_eq!(deduped[0].0, "c2");
        assert_eq!(deduped[1].0, "c3");
    }
}
