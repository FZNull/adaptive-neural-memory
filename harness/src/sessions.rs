//! Append-only JSONL Session & Trajectory Store (DeepSeek Harness-style).
//!
//! Every prompt, reasoning block, tool invocation, tool output, and ANM telemetry event is
//! appended as an immutable JSONL record under `%LOCALAPPDATA%/anm/sessions/<id>.jsonl`.
//! Supports full trajectory inspection, keyword search, and exact checkpoint forking.

use crate::profiles::anm_data_dir;
use rand::RngCore;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum StepKind {
    User,
    Reasoning,
    ToolCall,
    ToolResult,
    Assistant,
    Telemetry,
    System,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrajectoryStep {
    pub seq: u64,
    pub timestamp_ms: u64,
    pub kind: StepKind,
    pub title: String,
    pub content: String,
    #[serde(default)]
    pub tool_name: Option<String>,
    #[serde(default)]
    pub duration_ms: Option<u64>,
    #[serde(default)]
    pub tokens: Option<u64>,
    #[serde(default)]
    pub decode_tps: Option<f64>,
    #[serde(default)]
    pub payload: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionMeta {
    pub id: String,
    pub title: String,
    pub workspace_dir: String,
    pub created_at_ms: u64,
    pub updated_at_ms: u64,
    pub step_count: usize,
    pub forked_from: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionDetail {
    pub meta: SessionMeta,
    pub steps: Vec<TrajectoryStep>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "record", rename_all = "snake_case")]
enum JournalLine {
    Header {
        id: String,
        title: String,
        workspace_dir: String,
        created_at_ms: u64,
        forked_from: Option<String>,
    },
    Step(TrajectoryStep),
    Rename {
        title: String,
        updated_at_ms: u64,
    },
}

pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn sessions_dir() -> PathBuf {
    let dir = anm_data_dir().join("sessions");
    let _ = fs::create_dir_all(&dir);
    dir
}

pub fn validate_session_id(id: &str) -> Result<(), String> {
    if id.is_empty()
        || id.len() > 64
        || !id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    {
        return Err("ID de sesión inválido.".into());
    }
    Ok(())
}

fn session_file(id: &str) -> Result<PathBuf, String> {
    validate_session_id(id)?;
    Ok(sessions_dir().join(format!("{id}.jsonl")))
}

fn new_session_id() -> String {
    let mut b = [0u8; 6];
    rand::rngs::OsRng.fill_bytes(&mut b);
    format!("ses_{}_{}", now_ms(), hex::encode(b))
}

fn append_line(path: &PathBuf, record: &JournalLine) -> Result<(), String> {
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("Error abriendo JSONL de sesión: {e}"))?;
    let line = serde_json::to_string(record)
        .map_err(|e| format!("Error serializando registro de sesión: {e}"))?;
    writeln!(f, "{line}").map_err(|e| format!("Error escribiendo sesión: {e}"))
}

pub fn create_session(
    title: Option<String>,
    workspace_dir: String,
    forked_from: Option<String>,
) -> Result<SessionDetail, String> {
    let id = new_session_id();
    let ts = now_ms();
    let title = title
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Nueva sesión".to_string());
    let path = session_file(&id)?;
    append_line(
        &path,
        &JournalLine::Header {
            id: id.clone(),
            title: title.clone(),
            workspace_dir: workspace_dir.clone(),
            created_at_ms: ts,
            forked_from: forked_from.clone(),
        },
    )?;

    Ok(SessionDetail {
        meta: SessionMeta {
            id,
            title,
            workspace_dir,
            created_at_ms: ts,
            updated_at_ms: ts,
            step_count: 0,
            forked_from,
        },
        steps: Vec::new(),
    })
}

pub fn load_session(id: &str) -> Result<SessionDetail, String> {
    let path = session_file(id)?;
    let f = fs::File::open(&path).map_err(|_| format!("Sesión '{id}' no encontrada."))?;
    let reader = BufReader::new(f);

    let mut title = "Sesión".to_string();
    let mut workspace_dir = String::new();
    let mut created_at_ms = 0u64;
    let mut updated_at_ms = 0u64;
    let mut forked_from = None;
    let mut steps = Vec::new();

    for line in reader.lines().map_while(Result::ok) {
        if line.trim().is_empty() {
            continue;
        }
        if let Ok(rec) = serde_json::from_str::<JournalLine>(&line) {
            match rec {
                JournalLine::Header {
                    title: t,
                    workspace_dir: w,
                    created_at_ms: c,
                    forked_from: fk,
                    ..
                } => {
                    title = t;
                    workspace_dir = w;
                    created_at_ms = c;
                    updated_at_ms = updated_at_ms.max(c);
                    forked_from = fk;
                }
                JournalLine::Step(step) => {
                    updated_at_ms = updated_at_ms.max(step.timestamp_ms);
                    steps.push(step);
                }
                JournalLine::Rename {
                    title: t,
                    updated_at_ms: u,
                } => {
                    title = t;
                    updated_at_ms = updated_at_ms.max(u);
                }
            }
        }
    }

    Ok(SessionDetail {
        meta: SessionMeta {
            id: id.to_string(),
            title,
            workspace_dir,
            created_at_ms,
            updated_at_ms,
            step_count: steps.len(),
            forked_from,
        },
        steps,
    })
}

pub fn list_sessions() -> Vec<SessionMeta> {
    let mut out = Vec::new();
    let Ok(entries) = fs::read_dir(sessions_dir()) else {
        return out;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) == Some("jsonl") {
            if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
                if let Ok(detail) = load_session(stem) {
                    out.push(detail.meta);
                }
            }
        }
    }
    out.sort_by(|a, b| b.updated_at_ms.cmp(&a.updated_at_ms));
    out
}

pub fn append_step(id: &str, mut step: TrajectoryStep) -> Result<TrajectoryStep, String> {
    let detail = load_session(id)?;
    let next_seq = detail.steps.last().map(|s| s.seq + 1).unwrap_or(1);
    step.seq = next_seq;
    if step.timestamp_ms == 0 {
        step.timestamp_ms = now_ms();
    }
    let path = session_file(id)?;
    append_line(&path, &JournalLine::Step(step.clone()))?;

    // Auto-title session on first user prompt
    if step.kind == StepKind::User && detail.meta.title == "Nueva sesión" {
        let auto_title: String = step.content.chars().take(48).collect();
        let clean = auto_title.replace('\n', " ").trim().to_string();
        if !clean.is_empty() {
            let _ = append_line(
                &path,
                &JournalLine::Rename {
                    title: clean,
                    updated_at_ms: now_ms(),
                },
            );
        }
    }
    Ok(step)
}

pub fn fork_session(source_id: &str, up_to_seq: Option<u64>) -> Result<SessionDetail, String> {
    let src = load_session(source_id)?;
    let cutoff = up_to_seq.unwrap_or_else(|| src.steps.last().map(|s| s.seq).unwrap_or(0));
    let new_title = format!("{} (fork #{cutoff})", src.meta.title);
    let mut forked = create_session(
        Some(new_title),
        src.meta.workspace_dir.clone(),
        Some(format!("{source_id}#{cutoff}")),
    )?;
    let path = session_file(&forked.meta.id)?;
    for s in src.steps.into_iter().filter(|s| s.seq <= cutoff) {
        append_line(&path, &JournalLine::Step(s.clone()))?;
        forked.steps.push(s);
    }
    forked.meta.step_count = forked.steps.len();
    Ok(forked)
}

pub fn delete_session(id: &str) -> Result<(), String> {
    let path = session_file(id)?;
    if path.exists() {
        fs::remove_file(path).map_err(|e| format!("No se pudo eliminar sesión: {e}"))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn session_append_and_fork_at_checkpoint_work() {
        let s = create_session(Some("Test Traj".into()), ".".into(), None).unwrap();
        let s1 = append_step(
            &s.meta.id,
            TrajectoryStep {
                seq: 0,
                timestamp_ms: 0,
                kind: StepKind::User,
                title: "Prompt".into(),
                content: "Hola".into(),
                tool_name: None,
                duration_ms: None,
                tokens: None,
                decode_tps: None,
                payload: None,
            },
        )
        .unwrap();
        let _s2 = append_step(
            &s.meta.id,
            TrajectoryStep {
                seq: 0,
                timestamp_ms: 0,
                kind: StepKind::Assistant,
                title: "Reply".into(),
                content: "Mundo".into(),
                tool_name: None,
                duration_ms: Some(12),
                tokens: Some(4),
                decode_tps: Some(40.0),
                payload: None,
            },
        )
        .unwrap();

        let forked = fork_session(&s.meta.id, Some(s1.seq)).unwrap();
        assert_eq!(forked.steps.len(), 1);
        assert_eq!(forked.steps[0].content, "Hola");

        let _ = delete_session(&s.meta.id);
        let _ = delete_session(&forked.meta.id);
    }
}
