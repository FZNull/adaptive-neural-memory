# ANM Universal Harness (`ANM-Harness` v0.3)

Native desktop inference harness written in **Rust (`tao` + `wry` WebView2 + `axum`)** with a **React + Tailwind + Motion** monochrome UI, powered by the local **`ANM-v12` C++/CUDA MoE engine** (`DualGraph` + `SurgicalGate` + `ColdShadow AutoQ2K`).

## Quick Start (Standby · 0% GPU until you load a model)

```powershell
# Launch the native Windows desktop app (GUI subsystem, no console window):
.\start_anm_harness.ps1

# Or launch as a headless local web server + OpenAI-compatible /v1 API:
.\start_anm_harness.ps1 -Web -Port 7860
```

Binaries built by Cargo:
- `ANM-Harness.exe` — Native desktop GUI (`PE_SUBSYSTEM=2`, zero console window).
- `anm-cli.exe` — CLI & headless web/API server (`PE_SUBSYSTEM=3`).

## Architecture

1. **Native Desktop Shell + Guaranteed GPU Release (`src/desktop.rs`, `src/runtime.rs`):**
   - Win32 WebView2 native window inside the Rust process.
   - Child `llama-server.exe` processes are bound to a **Win32 Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`)** plus `kill_on_drop(true)` and `Event::LoopDestroyed` teardown, guaranteeing zero orphaned GPU processes even on abrupt exit.
2. **Model-Agnostic Autonomous Agent (`src/agent.rs`):**
   - Works identically with the local `ANM-v12` runtime or any external OpenAI-compatible API (DeepSeek, OpenAI, OpenRouter, Ollama) without touching the local GPU.
   - Streams reasoning tokens, content tokens, and multi-step workspace tool calls over SSE.
3. **JSONL Sessions & Trajectory Forking (`src/sessions.rs`):**
   - Append-only JSONL session logs stored outside the repo in `%LOCALAPPDATA%\anm\sessions\*.jsonl` with full-text search, per-step latency/token telemetry, and one-click trajectory **Fork** from any step.
4. **Hot-Swap Model Switcher & Live Boot UX (`ui/src/components/ModelSwitcherSheet.tsx`, `AgentWorkspace.tsx`):**
   - Switch local GGUFs or external APIs directly from the main workspace, tune adaptive fidelity modes (`Precision / Balanced / Fast / Turbo`) and context length, inspect the generated ANM plan, and monitor live `llama-server` boot logs with cancellation.
5. **GGUF Header Scanner, Adaptive `ANM-v12` Planner & Multi-Shard HF Hub (`src/gguf.rs`, `src/hardware.rs`, `src/planner.rs`, `src/hf.rs`):**
   - Parses GGUF metadata in milliseconds, skips continuation shards (`-00002-of-N`), sums multi-shard footprints, and flags incomplete shard downloads.
   - Probes live GPU VRAM, system RAM, and CPU topology to automatically configure `ANM-DualGraph`, `ANM-SurgicalGate`, and 1-file `ANM-ColdShadow AutoQ2K` on NVMe-overflow MoE models (`bpw >= 3.5`).
   - Built-in Hugging Face Hub browser with automatic multi-shard grouping, resumable sequential downloads (`MB/s` + `ETA`), and hardware fit classification.
6. **Workspace Plugins + Creator Mode (`src/plugins.rs`):**
   - Built-in sandboxed plugins (`core.fs`, `core.shell`, `anm.runtime`, `anm.hf`) plus JSON Creator Mode for custom tools.

## Security Boundaries
- Localhost-only bind (`127.0.0.1`), `Origin`/`Host` validation, constant-time per-launch `X-ANM-Token` on `/api/*`, and persistent Bearer API key on `/v1/*` stored in `%LOCALAPPDATA%\anm\api_key` (never committed to git).

## Verification
```powershell
cargo test --manifest-path harness/Cargo.toml
npm --prefix harness/ui test
npm --prefix harness/ui run build
```
