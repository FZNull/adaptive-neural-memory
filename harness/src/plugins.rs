//! Modular Plugin & Tool Registry ("Everything is a Plugin" + Creator Mode).
//!
//! Built-in plugins provide workspace-jailed filesystem access, bounded shell execution,
//! ANM hardware/model inspection, and Hugging Face search. Custom plugins are persisted
//! as JSON manifests under `%LOCALAPPDATA%/anm/plugins/` and can be created live in Creator Mode.

use crate::gguf::scan_models_dir;
use crate::hardware::probe_hardware;
use crate::hf::HfManager;
use crate::planner::{build_execution_plan, FidelityMode};
use crate::profiles::anm_data_dir;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use tokio::process::Command;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PluginDescriptor {
    pub id: String,
    pub name: String,
    pub description: String,
    pub builtin: bool,
    pub enabled: bool,
    pub slot: String, // "agent_tools" | "inspector" | "command"
    pub tools: Vec<ToolSpec>,
    #[serde(default)]
    pub custom_command: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct PluginStateFile {
    disabled_ids: BTreeSet<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CreatePluginRequest {
    pub id: String,
    pub name: String,
    pub description: String,
    pub tool_name: String,
    pub tool_description: String,
    pub command_template: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ToolExecutionResult {
    pub tool_name: String,
    pub ok: bool,
    pub output: String,
    pub duration_ms: u64,
}

fn plugins_dir() -> PathBuf {
    let dir = anm_data_dir().join("plugins");
    let _ = fs::create_dir_all(&dir);
    dir
}

fn state_path() -> PathBuf {
    plugins_dir().join("_state.json")
}

fn load_disabled_set() -> BTreeSet<String> {
    fs::read_to_string(state_path())
        .ok()
        .and_then(|s| serde_json::from_str::<PluginStateFile>(&s).ok())
        .map(|st| st.disabled_ids)
        .unwrap_or_default()
}

fn save_disabled_set(set: &BTreeSet<String>) -> Result<(), String> {
    let raw = serde_json::to_string_pretty(&PluginStateFile {
        disabled_ids: set.clone(),
    })
    .map_err(|e| format!("Error serializando estado de plugins: {e}"))?;
    fs::write(state_path(), raw).map_err(|e| format!("Error guardando estado de plugins: {e}"))
}

fn builtin_plugins() -> Vec<PluginDescriptor> {
    vec![
        PluginDescriptor {
            id: "core.fs".into(),
            name: "Sistema de archivos (Workspace)".into(),
            description: "Lista, lee, busca y escribe archivos estrictamente dentro de la carpeta del proyecto activo.".into(),
            builtin: true,
            enabled: true,
            slot: "agent_tools".into(),
            custom_command: None,
            tools: vec![
                ToolSpec {
                    name: "fs_list".into(),
                    description: "Lista archivos y subcarpetas dentro del workspace actual.".into(),
                    parameters: json!({
                        "type": "object",
                        "properties": {
                            "subpath": { "type": "string", "description": "Subcarpeta relativa opcional (vacío = raíz)" }
                        }
                    }),
                },
                ToolSpec {
                    name: "fs_read".into(),
                    description: "Lee un archivo de texto del workspace (hasta 24 KB).".into(),
                    parameters: json!({
                        "type": "object",
                        "required": ["path"],
                        "properties": {
                            "path": { "type": "string", "description": "Ruta relativa al workspace" }
                        }
                    }),
                },
                ToolSpec {
                    name: "fs_search".into(),
                    description: "Busca una subcadena de texto en archivos fuente del workspace.".into(),
                    parameters: json!({
                        "type": "object",
                        "required": ["query"],
                        "properties": {
                            "query": { "type": "string", "description": "Texto a buscar" }
                        }
                    }),
                },
                ToolSpec {
                    name: "fs_write".into(),
                    description: "Crea o sobrescribe un archivo dentro del workspace (crea carpetas padre si faltan). Usa siempre el nombre exacto pedido en 'path' (nunca placeholder.txt).".into(),
                    parameters: json!({
                        "type": "object",
                        "required": ["path", "content"],
                        "properties": {
                            "path": { "type": "string", "description": "Ruta relativa exacta dentro del workspace (ej. tmp/script.py)" },
                            "content": { "type": "string", "description": "Contenido completo UTF-8" }
                        }
                    }),
                },
            ],
        },
        PluginDescriptor {
            id: "core.shell".into(),
            name: "Terminal de comandos (Sandbox Workspace)".into(),
            description: "Ejecuta comandos de consola dentro del workspace con límite de 20 s y captura de salida.".into(),
            builtin: true,
            enabled: true,
            slot: "agent_tools".into(),
            custom_command: None,
            tools: vec![ToolSpec {
                name: "shell_exec".into(),
                description: "Ejecuta un comando PowerShell/shell dentro del workspace actual.".into(),
                parameters: json!({
                    "type": "object",
                    "required": ["command"],
                    "properties": {
                        "command": { "type": "string", "description": "Comando a ejecutar" }
                    }
                }),
            }],
        },
        PluginDescriptor {
            id: "anm.runtime".into(),
            name: "Motor ANM-v13.1 y Perfilador".into(),
            description: "Permite al agente inspeccionar tu GPU/RAM/NVMe, escanear GGUFs locales y calcular planes universales ANM-v13.1.".into(),
            builtin: true,
            enabled: true,
            slot: "inspector".into(),
            custom_command: None,
            tools: vec![
                ToolSpec {
                    name: "anm_probe_hardware".into(),
                    description: "Devuelve GPU, VRAM libre, RAM, CPU y disco del equipo.".into(),
                    parameters: json!({"type": "object", "properties": {}}),
                },
                ToolSpec {
                    name: "anm_scan_models".into(),
                    description: "Lista modelos GGUF locales con arquitectura, expertos y soporte ANM.".into(),
                    parameters: json!({"type": "object", "properties": {}}),
                },
                ToolSpec {
                    name: "anm_plan_model".into(),
                    description: "Calcula el plan de ejecución universal ANM-v13.1 para un modelo local y modo de fidelidad.".into(),
                    parameters: json!({
                        "type": "object",
                        "required": ["model_query"],
                        "properties": {
                            "model_query": { "type": "string", "description": "ID o fragmento del nombre del archivo GGUF" },
                            "mode": { "type": "string", "enum": ["precision", "balanced", "fast", "turbo"] }
                        }
                    }),
                },
            ],
        },
        PluginDescriptor {
            id: "anm.hf".into(),
            name: "Hugging Face Hub".into(),
            description: "Busca repositorios GGUF en Hugging Face y evalúa si caben en VRAM, RAM o NVMe.".into(),
            builtin: true,
            enabled: true,
            slot: "agent_tools".into(),
            custom_command: None,
            tools: vec![ToolSpec {
                name: "hf_search_gguf".into(),
                description: "Busca repositorios GGUF en Hugging Face Hub.".into(),
                parameters: json!({
                    "type": "object",
                    "required": ["query"],
                    "properties": {
                        "query": { "type": "string", "description": "Consulta de modelo (ej. Qwen3-30B-A3B)" }
                    }
                }),
            }],
        },
    ]
}

pub fn list_plugins() -> Vec<PluginDescriptor> {
    let disabled = load_disabled_set();
    let mut out: Vec<PluginDescriptor> = builtin_plugins()
        .into_iter()
        .map(|mut p| {
            p.enabled = !disabled.contains(&p.id);
            p
        })
        .collect();

    if let Ok(entries) = fs::read_dir(plugins_dir()) {
        for entry in entries.flatten() {
            let p = entry.path();
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if name.starts_with('_') || p.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            if let Ok(raw) = fs::read_to_string(&p) {
                if let Ok(mut desc) = serde_json::from_str::<PluginDescriptor>(&raw) {
                    desc.builtin = false;
                    desc.enabled = !disabled.contains(&desc.id);
                    out.push(desc);
                }
            }
        }
    }
    out
}

pub fn set_plugin_enabled(plugin_id: &str, enabled: bool) -> Result<Vec<PluginDescriptor>, String> {
    let mut disabled = load_disabled_set();
    if enabled {
        disabled.remove(plugin_id);
    } else {
        disabled.insert(plugin_id.to_string());
    }
    save_disabled_set(&disabled)?;
    Ok(list_plugins())
}

pub fn create_custom_plugin(req: CreatePluginRequest) -> Result<PluginDescriptor, String> {
    let safe_id = |s: &str| {
        !s.is_empty()
            && s.len() <= 48
            && s.chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
    };
    if !safe_id(&req.id) {
        return Err("ID de plugin inválido (usa solo letras, números, '.', '_' o '-').".into());
    }
    if !safe_id(&req.tool_name) {
        return Err("Nombre de herramienta inválido.".into());
    }
    if req.command_template.trim().is_empty() {
        return Err("El comando del plugin no puede estar vacío.".into());
    }

    let desc = PluginDescriptor {
        id: req.id.clone(),
        name: req.name.trim().to_string(),
        description: req.description.trim().to_string(),
        builtin: false,
        enabled: true,
        slot: "command".into(),
        custom_command: Some(req.command_template.trim().to_string()),
        tools: vec![ToolSpec {
            name: req.tool_name.clone(),
            description: req.tool_description.trim().to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "input": { "type": "string", "description": "Argumento opcional pasado como ANM_TOOL_INPUT" }
                }
            }),
        }],
    };
    let file = plugins_dir().join(format!("{}.json", req.id));
    let raw = serde_json::to_string_pretty(&desc)
        .map_err(|e| format!("Error serializando plugin: {e}"))?;
    fs::write(file, raw).map_err(|e| format!("Error guardando plugin: {e}"))?;
    Ok(desc)
}

pub fn delete_custom_plugin(plugin_id: &str) -> Result<Vec<PluginDescriptor>, String> {
    if !plugin_id
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
    {
        return Err("ID de plugin inválido.".into());
    }
    let file = plugins_dir().join(format!("{plugin_id}.json"));
    if file.exists() {
        fs::remove_file(file).map_err(|e| format!("Error eliminando plugin: {e}"))?;
    }
    Ok(list_plugins())
}

pub fn openai_tool_definitions() -> Vec<Value> {
    list_plugins()
        .into_iter()
        .filter(|p| p.enabled)
        .flat_map(|p| p.tools)
        .map(|t| {
            json!({
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters
                }
            })
        })
        .collect()
}

/// Strictly jail any relative path inside `workspace_root` (blocks `..`, drive roots, symlinks out).
/// Allows non-existent intermediate subdirectories so `fs_write` can create nested paths safely.
pub fn resolve_jailed_path(workspace_root: &Path, rel: &str) -> Result<PathBuf, String> {
    use std::path::Component;

    if rel.contains('\0') {
        return Err("Ruta con byte nulo rechazada.".into());
    }
    let base = workspace_root
        .canonicalize()
        .map_err(|e| format!("Workspace inválido: {e}"))?;
    let trimmed = rel.trim().trim_start_matches(['/', '\\']);
    if trimmed.is_empty() {
        return Ok(base);
    }

    let p = Path::new(trimmed);
    if p.is_absolute() {
        return Err("Solo se permiten rutas relativas dentro del workspace.".into());
    }

    let mut resolved = base.clone();
    let mut exists_so_far = true;
    for comp in p.components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(seg) => {
                resolved.push(seg);
                if exists_so_far && resolved.exists() {
                    resolved = resolved
                        .canonicalize()
                        .map_err(|e| format!("Error resolviendo ruta: {e}"))?;
                    if !resolved.starts_with(&base) {
                        return Err("Acceso bloqueado: la ruta sale del workspace activo.".into());
                    }
                } else {
                    exists_so_far = false;
                }
            }
            Component::ParentDir => {
                return Err("Acceso bloqueado: la ruta sale del workspace activo.".into());
            }
            Component::Prefix(_) | Component::RootDir => {
                return Err("Solo se permiten rutas relativas dentro del workspace.".into());
            }
        }
    }

    if !resolved.starts_with(&base) {
        return Err("Acceso bloqueado: la ruta sale del workspace activo.".into());
    }
    Ok(resolved)
}

/// Reject hallucinated generic `.txt` filenames when small quants forget the target path after emitting long code.
fn is_hallucinated_placeholder_code_write(rel_path: &str, content: &str) -> bool {
    let leaf = rel_path
        .trim()
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    let generic_txt = matches!(
        leaf.as_str(),
        "placeholder.txt" | "example.txt" | "file.txt" | "untitled.txt"
    );
    if !generic_txt {
        return false;
    }
    let looks_like_code = content.contains("from __future__")
        || content.contains("import ")
        || content.contains("def ")
        || content.contains("class ")
        || content.contains("fn main")
        || content.contains("function ")
        || content.contains("#!/usr/bin")
        || content.contains("#include ")
        || content.contains("package main");
    looks_like_code
}

pub async fn execute_tool(
    tool_name: &str,
    args: &Value,
    workspace_root: &Path,
    models_dir: &Path,
    hf: &HfManager,
) -> ToolExecutionResult {
    let started = Instant::now();
    let enabled_plugins: Vec<PluginDescriptor> = list_plugins()
        .into_iter()
        .filter(|p| p.enabled)
        .collect();
    let is_enabled = enabled_plugins
        .iter()
        .any(|p| p.tools.iter().any(|t| t.name == tool_name));

    if !is_enabled {
        return ToolExecutionResult {
            tool_name: tool_name.to_string(),
            ok: false,
            output: format!("La herramienta '{tool_name}' está desactivada o no existe en los plugins activos."),
            duration_ms: started.elapsed().as_millis() as u64,
        };
    }

    let res: Result<String, String> = match tool_name {
        "fs_list" => {
            let sub = args.get("subpath").and_then(Value::as_str).unwrap_or("");
            resolve_jailed_path(workspace_root, sub).and_then(|dir| {
                let mut rows = Vec::new();
                let entries = fs::read_dir(&dir).map_err(|e| format!("Error leyendo carpeta: {e}"))?;
                for e in entries.flatten().take(120) {
                    let name = e.file_name().to_string_lossy().into_owned();
                    let kind = if e.path().is_dir() { "dir" } else { "file" };
                    let sz = e.metadata().map(|m| m.len()).unwrap_or(0);
                    rows.push(format!("{kind:<4} {sz:>10}  {name}"));
                }
                rows.sort();
                Ok(rows.join("\n"))
            })
        }
        "fs_read" => {
            let p = args.get("path").and_then(Value::as_str).unwrap_or("");
            resolve_jailed_path(workspace_root, p).and_then(|full| {
                let bytes = fs::read(&full).map_err(|e| format!("No se pudo leer archivo: {e}"))?;
                let max = 24 * 1024;
                let truncated = bytes.len() > max;
                let text = String::from_utf8_lossy(&bytes[..bytes.len().min(max)]).into_owned();
                Ok(if truncated {
                    format!("{text}\n\n[... truncado a 24 KB ...]")
                } else {
                    text
                })
            })
        }
        "fs_write" => {
            let p = args.get("path").and_then(Value::as_str).unwrap_or("").trim();
            let content = args.get("content").and_then(Value::as_str).unwrap_or("");
            if p.is_empty() {
                Err("El parámetro 'path' no puede estar vacío; indica el nombre exacto del archivo a escribir.".into())
            } else if is_hallucinated_placeholder_code_write(p, content) {
                Err(format!(
                    "Nombre de archivo genérico rechazado ('{p}' con código fuente). Indica el nombre real de archivo pedido por el usuario (ej. 'tmp/scratch_sys_audit.py') o entrega el código directamente en el chat."
                ))
            } else {
                resolve_jailed_path(workspace_root, p).and_then(|full| {
                    if let Some(parent) = full.parent() {
                        fs::create_dir_all(parent)
                            .map_err(|e| format!("Error creando carpeta padre: {e}"))?;
                    }
                    fs::write(&full, content)
                        .map_err(|e| format!("Error escribiendo archivo: {e}"))?;
                    Ok(format!("Escrito {} ({} bytes).", full.display(), content.len()))
                })
            }
        }
        "fs_search" => {
            let q = args.get("query").and_then(Value::as_str).unwrap_or("").trim();
            if q.is_empty() {
                Err("query no puede estar vacío.".into())
            } else {
                let mut hits = Vec::new();
                fn search_dir(base: &Path, dir: &Path, q_low: &str, hits: &mut Vec<String>) {
                    if hits.len() >= 40 {
                        return;
                    }
                    let Ok(entries) = fs::read_dir(dir) else { return };
                    for e in entries.flatten() {
                        if hits.len() >= 40 {
                            break;
                        }
                        let p = e.path();
                        let name = e.file_name().to_string_lossy().into_owned();
                        if matches!(
                            name.as_str(),
                            ".git" | "target" | "node_modules" | "models" | "_llama_src" | "bin" | ".venv-train"
                        ) {
                            continue;
                        }
                        if p.is_dir() {
                            search_dir(base, &p, q_low, hits);
                        } else if e.metadata().map(|m| m.len() < 256 * 1024).unwrap_or(false) {
                            if let Ok(txt) = fs::read_to_string(&p) {
                                for (idx, line) in txt.lines().enumerate() {
                                    if line.to_lowercase().contains(q_low) {
                                        let rel = p.strip_prefix(base).unwrap_or(&p).to_string_lossy();
                                        hits.push(format!("{rel}:{}: {}", idx + 1, line.trim()));
                                        if hits.len() >= 40 {
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                search_dir(workspace_root, workspace_root, &q.to_lowercase(), &mut hits);
                Ok(if hits.is_empty() {
                    format!("Sin coincidencias para '{q}'.")
                } else {
                    hits.join("\n")
                })
            }
        }
        "shell_exec" => {
            let cmd_str = args.get("command").and_then(Value::as_str).unwrap_or("").trim();
            if cmd_str.is_empty() {
                Err("command no puede estar vacío.".into())
            } else {
                run_shell_bounded(cmd_str, workspace_root, None).await
            }
        }
        "anm_probe_hardware" => {
            let hw = probe_hardware(models_dir);
            serde_json::to_string_pretty(&hw).map_err(|e| e.to_string())
        }
        "anm_scan_models" => {
            let models = scan_models_dir(models_dir);
            let compact: Vec<Value> = models
                .into_iter()
                .map(|m| {
                    json!({
                        "id": m.id,
                        "file_name": m.file_name,
                        "arch": m.architecture,
                        "kind": m.model_kind,
                        "quant": m.quant_label,
                        "gb": m.file_size_gb,
                        "experts": m.expert_count,
                        "anm_capable": m.anm_capable
                    })
                })
                .collect();
            serde_json::to_string_pretty(&compact).map_err(|e| e.to_string())
        }
        "anm_plan_model" => {
            let q = args
                .get("model_query")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_lowercase();
            let mode = match args.get("mode").and_then(Value::as_str).unwrap_or("balanced") {
                "precision" => FidelityMode::Precision,
                "fast" => FidelityMode::Fast,
                "turbo" => FidelityMode::Turbo,
                _ => FidelityMode::Balanced,
            };
            let hw = probe_hardware(models_dir);
            let models = scan_models_dir(models_dir);
            if let Some(m) = models
                .into_iter()
                .find(|m| m.id == q || m.file_name.to_lowercase().contains(&q))
            {
                let plan = build_execution_plan(&m, &hw, mode, None);
                serde_json::to_string_pretty(&plan).map_err(|e| e.to_string())
            } else {
                Err(format!("Modelo '{q}' no encontrado en la biblioteca local."))
            }
        }
        "hf_search_gguf" => {
            let q = args.get("query").and_then(Value::as_str).unwrap_or("Qwen3 MoE");
            match hf.search_gguf_repos(q, 8).await {
                Ok(hits) => serde_json::to_string_pretty(&hits).map_err(|e| e.to_string()),
                Err(e) => Err(e),
            }
        }
        _ => {
            // Check custom creator plugins
            if let Some(plugin) = enabled_plugins
                .iter()
                .find(|p| !p.builtin && p.tools.iter().any(|t| t.name == tool_name))
            {
                if let Some(cmd_tpl) = &plugin.custom_command {
                    let input_val = args.get("input").and_then(Value::as_str).unwrap_or("");
                    run_shell_bounded(cmd_tpl, workspace_root, Some(input_val)).await
                } else {
                    Err("Plugin personalizado sin comando definido.".into())
                }
            } else {
                Err(format!("Herramienta '{tool_name}' no reconocida."))
            }
        }
    };

    match res {
        Ok(output) => ToolExecutionResult {
            tool_name: tool_name.to_string(),
            ok: true,
            output,
            duration_ms: started.elapsed().as_millis() as u64,
        },
        Err(err) => ToolExecutionResult {
            tool_name: tool_name.to_string(),
            ok: false,
            output: err,
            duration_ms: started.elapsed().as_millis() as u64,
        },
    }
}

async fn run_shell_bounded(
    cmd_str: &str,
    workspace_root: &Path,
    tool_input: Option<&str>,
) -> Result<String, String> {
    let mut cmd = if cfg!(windows) {
        let mut c = Command::new("powershell");
        #[cfg(windows)]
        {
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            c.creation_flags(CREATE_NO_WINDOW);
        }
        c.args(["-NoProfile", "-NonInteractive", "-Command", cmd_str]);
        c
    } else {
        let mut c = Command::new("sh");
        c.args(["-c", cmd_str]);
        c
    };
    cmd.kill_on_drop(true);
    cmd.current_dir(workspace_root);
    if let Some(inp) = tool_input {
        cmd.env("ANM_TOOL_INPUT", inp);
    }

    let out = tokio::time::timeout(Duration::from_secs(20), cmd.output())
        .await
        .map_err(|_| "Timeout: el comando superó el límite de 20 s.".to_string())?
        .map_err(|e| format!("Error ejecutando comando: {e}"))?;

    let mut combined = String::new();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    if !stdout.is_empty() {
        combined.push_str(&stdout);
    }
    if !stderr.is_empty() {
        if !combined.is_empty() {
            combined.push('\n');
        }
        combined.push_str("[stderr]\n");
        combined.push_str(&stderr);
    }
    if combined.len() > 16 * 1024 {
        combined.truncate(16 * 1024);
        combined.push_str("\n[... salida truncada a 16 KB ...]");
    }
    if out.status.success() {
        Ok(if combined.trim().is_empty() {
            "(exit 0 sin salida)".into()
        } else {
            combined
        })
    } else {
        Err(format!(
            "Código de salida {}:\n{}",
            out.status.code().unwrap_or(-1),
            combined
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jail_blocks_path_traversal_outside_workspace() {
        let root = std::env::current_dir().unwrap();
        assert!(resolve_jailed_path(&root, "Cargo.toml").is_ok());
        assert!(resolve_jailed_path(&root, "tmp_nonexistent_sub/demo.py").is_ok());
        assert!(resolve_jailed_path(&root, "../../Windows/System32").is_err());
        assert!(resolve_jailed_path(&root, "C:\\Windows\\win.ini").is_err());
    }

    #[test]
    fn placeholder_code_write_guard_blocks_hallucinated_placeholder_txt() {
        assert!(is_hallucinated_placeholder_code_write(
            "placeholder.txt",
            "from __future__ import annotations\nimport os\ndef main(): pass\n"
        ));
        assert!(is_hallucinated_placeholder_code_write(
            "tmp/example.txt",
            "fn main() { println!(\"hi\"); }"
        ));
        assert!(!is_hallucinated_placeholder_code_write(
            "tmp/scratch_sys_audit.py",
            "import os\ndef main(): pass\n"
        ));
        assert!(!is_hallucinated_placeholder_code_write(
            "placeholder.txt",
            "nota simple en texto plano"
        ));
    }
}
