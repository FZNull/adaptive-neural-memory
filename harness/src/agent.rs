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
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::{Duration, Instant};
use tokio::sync::mpsc::UnboundedSender;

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
        }
    }
    (None, raw.trim().to_string())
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

async fn execute_agent_loop(
    session_id: &str,
    user_prompt: &str,
    temperature: f64,
    max_tokens: u32,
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

    let sys_prompt = format!(
        "Eres el agente autónomo de ANM Harness operando en el workspace local: {}.\n\
         Responde en español claro, directo y con formato Markdown limpio (usa bloques ```lenguaje para código). \
         Cuando necesites inspeccionar archivos, buscar código, ejecutar comandos o revisar hardware/modelos ANM, \
         usa las herramientas disponibles. Nunca inventes salidas de herramientas no ejecutadas.",
        workspace_root.display()
    );
    let mut messages: Vec<Value> = vec![json!({"role": "system", "content": sys_prompt})];
    let updated = load_session(session_id)?;
    for s in &updated.steps {
        match s.kind {
            StepKind::User => messages.push(json!({"role": "user", "content": s.content})),
            StepKind::Assistant => messages.push(json!({"role": "assistant", "content": s.content})),
            StepKind::ToolResult => messages.push(json!({
                "role": "user",
                "content": format!(
                    "[Resultado herramienta {}]:\n{}",
                    s.tool_name.as_deref().unwrap_or("tool"),
                    s.content
                )
            })),
            _ => {}
        }
    }

    let tools = if provider.enable_tools {
        openai_tool_definitions()
    } else {
        Vec::new()
    };
    let max_steps = provider.max_steps.clamp(1, 8);
    let http = Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(180))
        .build()
        .map_err(|e| format!("Error creando cliente HTTP: {e}"))?;

    for step_idx in 0..max_steps {
        emit_sse(
            &tx,
            json!({
                "type": "status",
                "label": if step_idx == 0 { "Pensando…" } else { "Sintetizando respuesta…" }
            }),
        );

        let use_stream = tx.is_some();
        let mut body = json!({
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": use_stream
        });
        if !tools.is_empty() {
            body["tools"] = Value::Array(tools.clone());
            body["tool_choice"] = json!("auto");
        }

        let t0 = Instant::now();
        let upstream = match provider.kind {
            ProviderKind::LocalAnm => {
                let resp = runtime.proxy_chat_completion(body).await?;
                if !resp.status().is_success() {
                    let st = resp.status();
                    let txt = resp.text().await.unwrap_or_default();
                    return Err(format!("Motor local ANM devolvió HTTP {st}: {txt}"));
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

            while let Some(chunk_res) = stream.next().await {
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
        if pending_calls.is_empty() && clean_content.contains("<tool_call>") {
            for (i, (name, args)) in parse_xml_tool_calls(&clean_content).into_iter().enumerate() {
                pending_calls.push((format!("xml_{step_idx}_{i}"), name, args));
            }
        }

        if pending_calls.is_empty() {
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
            "content": Value::Null,
            "tool_calls": tc_json
        }));

        for (call_id, tool_name, args_val) in pending_calls {
            emit_sse(
                &tx,
                json!({"type": "status", "label": format!("Ejecutando {tool_name}…")}),
            );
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

    load_session(session_id)
}

pub async fn run_agent_turn(
    session_id: &str,
    user_prompt: &str,
    temperature: f64,
    max_tokens: u32,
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
