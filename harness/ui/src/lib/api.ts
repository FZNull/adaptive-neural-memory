import type { FidelityMode } from './formatters';

export type ThinkingMode = 'auto' | 'off' | 'low' | 'medium' | 'high' | 'xhigh';
export type ToolsMode = 'auto' | 'off' | 'on';

export interface GpuInfo {
  detected: boolean;
  name: string;
  vram_total_mib: number;
  vram_used_mib: number;
  vram_free_mib: number;
  pcie_gen: number | null;
  pcie_width: number | null;
  est_pcie_gb_s: number;
}

export interface HardwareProfile {
  os: string;
  cpu_brand: string;
  cpu_physical_cores: number;
  cpu_logical_threads: number;
  ram_total_mib: number;
  ram_available_mib: number;
  disk_free_gb: number;
  disk_total_gb: number;
  gpu: GpuInfo;
  est_ram_gb_s: number;
  est_nvme_gb_s: number;
  recommended_threads: number;
}

export interface GgufModelInfo {
  id: string;
  path: string;
  relative_path: string;
  file_name: string;
  file_size_bytes: number;
  file_size_gb: number;
  gguf_version: number;
  tensor_count: number;
  architecture: string;
  display_name: string;
  quant_label: string;
  file_type_id: number | null;
  model_kind: 'moe' | 'dense' | 'draft' | 'lora_adapter' | 'unknown';
  attention_kind: 'standard_gqa' | 'hybrid_linear' | 'mla_compressed' | 'unknown';
  block_count: number | null;
  context_length: number | null;
  embedding_length: number | null;
  head_count: number | null;
  head_count_kv: number | null;
  expert_count: number | null;
  expert_used_count: number | null;
  expert_shared_count: number | null;
  full_attention_interval: number | null;
  kv_lora_rank: number | null;
  size_label: string | null;
  adapter_support: string;
  anm_capable: boolean;
  supported_by_engine?: boolean;
  estimated_bpw: number;
  estimated_kv_mib_per_1k_q4: number;
  tokenizer_fingerprint?: string | null;
  vocab_size?: number | null;
  tokenizer_model?: string | null;
  tokenizer_pre?: string | null;
  mtp_layers?: number | null;
}

export interface SpecPlan {
  mode: 'mtp' | 'dflash2' | 'drafter' | 'ngram' | 'off';
  family?: string | null;
  cli_args: string[];
  env_vars: Record<string, string>;
  drafter_path?: string | null;
  suggestion?: {
    family: string;
    hf_repo: string;
    file: string;
    approx_gb: number;
  } | null;
  rationale: string;
}

export interface ExecutionPlan {
  model_id: string;
  model_name: string;
  fidelity_mode: FidelityMode;
  strategy_name: string;
  memory_tier: string;
  memory_tier_label: string;
  anm_active: boolean;
  ctx_size: number;
  batch_size: number;
  ubatch_size: number;
  threads: number;
  cache_type_k: string;
  cache_type_v: string;
  moe_cache_mib: number | null;
  cache_ram_mib: number;
  ngl: number;
  cpu_moe: boolean;
  env_vars: Record<string, string>;
  cli_args_preview: string[];
  est_vram_usage_mib: number;
  est_kv_mib: number;
  est_kld_budget: string;
  rationale: string[];
  warnings: string[];
  speculation?: SpecPlan | null;
}

export interface AnmTelemetry {
  specgate_line: string | null;
  coldskip_line: string | null;
  hotset_line?: string | null;
  shadow_line?: string | null;
  pagekv_line?: string | null;
  profile_line?: string | null;
  progress_line?: string | null;
  last_decode_tps: number | null;
  last_prompt_tps: number | null;
}

export interface RuntimeSnapshot {
  phase: 'idle' | 'starting' | 'ready' | 'error';
  server_bin: string;
  server_bin_exists: boolean;
  patched_anm_engine: boolean;
  active_model: GgufModelInfo | null;
  active_plan: ExecutionPlan | null;
  internal_port: number | null;
  boot_ms: number | null;
  error: string | null;
  telemetry: AnmTelemetry;
  recent_logs: string[];
}

export interface SavedModelProfile {
  model_id: string;
  preferred_mode: FidelityMode;
  preferred_ctx: number;
  last_measured_tps: number | null;
  updated_at_unix: number;
}

export interface ProviderConfig {
  kind: 'local_anm' | 'external_open_ai';
  base_url: string;
  model: string;
  api_key: string;
  enable_tools: boolean;
  max_steps: number;
}

export interface ToolSpec {
  name: string;
  description: string;
  parameters: Record<string, unknown>;
}

export interface PluginDescriptor {
  id: string;
  name: string;
  description: string;
  builtin: boolean;
  enabled: boolean;
  slot: string;
  tools: ToolSpec[];
  custom_command?: string | null;
}

export interface ToolExecutionResult {
  tool_name: string;
  ok: boolean;
  output: string;
  duration_ms: number;
}

export type StepKind =
  | 'user'
  | 'reasoning'
  | 'tool_call'
  | 'tool_result'
  | 'assistant'
  | 'telemetry'
  | 'system';

export interface TrajectoryStep {
  seq: number;
  timestamp_ms: number;
  kind: StepKind;
  title: string;
  content: string;
  tool_name?: string | null;
  duration_ms?: number | null;
  tokens?: number | null;
  decode_tps?: number | null;
  payload?: unknown;
}

export interface SessionMeta {
  id: string;
  title: string;
  workspace_dir: string;
  created_at_ms: number;
  updated_at_ms: number;
  step_count: number;
  forked_from?: string | null;
}

export interface SessionDetail {
  meta: SessionMeta;
  steps: TrajectoryStep[];
}

export interface HumanEvalRow {
  label: string;
  passed: number;
  total: number;
  pass_pct: number;
  avg_tps: number;
  wall_s: number;
  syntax_errors: number;
  assertion_errors: number;
  runtime_errors: number;
}

export interface MultiArchRow {
  model: string;
  stock_tps: number;
  v9_tps: number;
  sg065_tps: number;
  sg080_cs_tps: number;
  best_speedup: number;
}

export interface BenchmarkEvidence {
  humaneval: HumanEvalRow[];
  multi_arch: MultiArchRow[];
  source_files: string[];
}

export interface BootstrapPayload {
  hardware: HardwareProfile;
  models: GgufModelInfo[];
  runtime: RuntimeSnapshot;
  profiles: { profiles: Record<string, SavedModelProfile> };
  provider: ProviderConfig;
  plugins: PluginDescriptor[];
  sessions: SessionMeta[];
  benchmarks: BenchmarkEvidence;
  openai_endpoint: string;
  v1_api_key_preview: string;
  v1_api_key: string;
  models_dir: string;
  default_workspace: string;
}

export interface HfRepoHit {
  id: string;
  downloads: number;
  likes: number;
  last_modified: string | null;
  tags: string[];
  gated: boolean;
}

export interface RemoteGgufProbe {
  architecture: string;
  supported_by_engine: boolean;
  model_kind: 'moe' | 'dense' | 'draft' | 'lora_adapter' | 'unknown';
  attention_kind: 'standard_gqa' | 'hybrid_linear' | 'mla_compressed' | 'unknown';
  block_count: number | null;
  context_length: number | null;
  expert_count: number | null;
  expert_used_count: number | null;
  quant_label: string;
  estimated_bpw: number;
  is_auxiliary: boolean;
  truncated: boolean;
}

export interface HfGgufFile {
  repo_id: string;
  path: string;
  file_name: string;
  shard_paths: string[];
  shard_count: number;
  is_auxiliary: boolean;
  size_bytes: number;
  size_gb: number;
  quant_label: string;
  fit: {
    memory_tier: string;
    label: string;
    anm_recommended: boolean;
    fits_disk: boolean;
    notes: string;
  };
  already_local: boolean;
  probe?: RemoteGgufProbe | null;
}

export interface DownloadJob {
  job_id: string;
  repo_id: string;
  file_path: string;
  display_name: string;
  shard_paths: string[];
  shard_count: number;
  current_shard: number;
  target_path: string;
  state: 'queued' | 'downloading' | 'completed' | 'cancelled' | 'error';
  bytes_downloaded: number;
  total_bytes: number;
  progress_pct: number;
  speed_mb_s: number;
  eta_seconds: number | null;
  error: string | null;
}

function getSessionToken(): string {
  const meta = document.querySelector('meta[name="anm-session-token"]');
  return meta?.getAttribute('content') ?? '';
}

async function apiFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers ?? {});
  const token = getSessionToken();
  if (token) {
    headers.set('X-ANM-Token', token);
  }
  if (init?.body && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json');
  }
  const resp = await fetch(url, { ...init, headers });
  if (!resp.ok) {
    let msg = `Error HTTP ${resp.status}`;
    try {
      const data = await resp.json();
      if (data?.error) msg = data.error;
    } catch {
      // ignore
    }
    throw new Error(msg);
  }
  return resp.json() as Promise<T>;
}

export const api = {
  bootstrap: () => apiFetch<BootstrapPayload>('/api/bootstrap'),
  refreshHardware: () => apiFetch<HardwareProfile>('/api/hardware'),
  listModels: () => apiFetch<GgufModelInfo[]>('/api/models'),
  planModel: (model_id: string, mode: FidelityMode, ctx_size?: number) =>
    apiFetch<ExecutionPlan>('/api/models/plan', {
      method: 'POST',
      body: JSON.stringify({ model_id, mode, ctx_size }),
    }),
  saveProfile: (model_id: string, preferred_mode: FidelityMode, preferred_ctx: number) =>
    apiFetch<SavedModelProfile>('/api/profiles', {
      method: 'POST',
      body: JSON.stringify({ model_id, preferred_mode, preferred_ctx }),
    }),
  saveProvider: (cfg: ProviderConfig) =>
    apiFetch<ProviderConfig>('/api/provider', {
      method: 'POST',
      body: JSON.stringify(cfg),
    }),

  // Sessions & Trajectories
  listSessions: () => apiFetch<SessionMeta[]>('/api/sessions'),
  createSession: (title?: string, workspace_dir?: string) =>
    apiFetch<SessionDetail>('/api/sessions', {
      method: 'POST',
      body: JSON.stringify({ title, workspace_dir }),
    }),
  getSession: (id: string) => apiFetch<SessionDetail>(`/api/sessions/${encodeURIComponent(id)}`),
  deleteSession: (id: string) =>
    apiFetch<{ ok: boolean }>(`/api/sessions/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  forkSession: (id: string, up_to_seq?: number) =>
    apiFetch<SessionDetail>(`/api/sessions/${encodeURIComponent(id)}/fork`, {
      method: 'POST',
      body: JSON.stringify({ up_to_seq }),
    }),
  runAgentTurn: (
    id: string,
    prompt: string,
    temperature = 0.2,
    max_tokens = 4096,
    thinking_mode: ThinkingMode = 'auto',
    tools_mode: ToolsMode = 'auto',
  ) =>
    apiFetch<SessionDetail>(`/api/sessions/${encodeURIComponent(id)}/run`, {
      method: 'POST',
      body: JSON.stringify({ prompt, temperature, max_tokens, thinking_mode, tools_mode }),
    }),

  async streamAgentTurn(
    id: string,
    prompt: string,
    options: {
      temperature?: number;
      max_tokens?: number;
      thinking_mode?: ThinkingMode;
      tools_mode?: ToolsMode;
      signal: AbortSignal;
    },
    handlers: {
      onUser?: (step: TrajectoryStep) => void;
      onStatus?: (label: string) => void;
      onReasoningDelta?: (text: string) => void;
      onContentDelta?: (text: string) => void;
      onToolStep?: (step: TrajectoryStep) => void;
      onDone?: (session: SessionDetail) => void;
      onError?: (message: string) => void;
    },
  ): Promise<void> {
    const token = getSessionToken();
    const resp = await fetch(`/api/sessions/${encodeURIComponent(id)}/stream`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...(token ? { 'X-ANM-Token': token } : {}),
      },
      body: JSON.stringify({
        prompt,
        temperature: options.temperature ?? 0.2,
        max_tokens: options.max_tokens ?? 4096,
        thinking_mode: options.thinking_mode ?? 'auto',
        tools_mode: options.tools_mode ?? 'auto',
      }),
      signal: options.signal,
    });

    if (!resp.ok || !resp.body) {
      let msg = `Error HTTP ${resp.status}`;
      try {
        const j = await resp.json();
        if (j?.error) msg = j.error;
      } catch {
        // ignore
      }
      throw new Error(msg);
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop() ?? '';
      for (const rawLine of lines) {
        const line = rawLine.trim();
        if (!line.startsWith('data:')) continue;
        const dataStr = line.slice(5).trim();
        if (!dataStr) continue;
        try {
          const ev = JSON.parse(dataStr);
          if (ev.type === 'user' && ev.step) handlers.onUser?.(ev.step);
          else if (ev.type === 'status' && ev.label) handlers.onStatus?.(ev.label);
          else if (ev.type === 'reasoning_delta' && ev.text) handlers.onReasoningDelta?.(ev.text);
          else if (ev.type === 'content_delta' && ev.text) handlers.onContentDelta?.(ev.text);
          else if ((ev.type === 'tool_call' || ev.type === 'tool_result') && ev.step) {
            handlers.onToolStep?.(ev.step);
          } else if (ev.type === 'done' && ev.session) handlers.onDone?.(ev.session);
          else if (ev.type === 'error' && ev.message) handlers.onError?.(ev.message);
        } catch {
          // ignore partial JSON
        }
      }
    }
  },

  // Plugins & Creator Mode
  listPlugins: () => apiFetch<PluginDescriptor[]>('/api/plugins'),
  togglePlugin: (plugin_id: string, enabled: boolean) =>
    apiFetch<PluginDescriptor[]>('/api/plugins/toggle', {
      method: 'POST',
      body: JSON.stringify({ plugin_id, enabled }),
    }),
  createPlugin: (payload: {
    id: string;
    name: string;
    description: string;
    tool_name: string;
    tool_description: string;
    command_template: string;
  }) =>
    apiFetch<PluginDescriptor>('/api/plugins/create', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  deletePlugin: (id: string) =>
    apiFetch<PluginDescriptor[]>(`/api/plugins/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  runToolDirect: (
    tool_name: string,
    args: Record<string, unknown>,
    session_id?: string,
    workspace_dir?: string,
  ) =>
    apiFetch<ToolExecutionResult>('/api/tools/run', {
      method: 'POST',
      body: JSON.stringify({ tool_name, args, session_id, workspace_dir }),
    }),

  // Hugging Face Hub
  hfSearch: (q: string) =>
    apiFetch<{ repos: HfRepoHit[] }>(`/api/hf/search?q=${encodeURIComponent(q)}&limit=16`),
  hfFiles: (repo: string) =>
    apiFetch<{ files: HfGgufFile[] }>(`/api/hf/files?repo=${encodeURIComponent(repo)}`),
  hfProbe: (repo: string, file: string, size = 0) =>
    apiFetch<{ probe: RemoteGgufProbe; fit: HfGgufFile['fit'] }>(
      `/api/hf/probe?repo=${encodeURIComponent(repo)}&file=${encodeURIComponent(file)}&size=${size}`,
    ),
  hfDownloads: () => apiFetch<DownloadJob[]>('/api/hf/downloads'),
  hfStartDownload: (
    repo_id: string,
    file_path: string,
    shard_paths?: string[],
    total_bytes?: number,
  ) =>
    apiFetch<DownloadJob>('/api/hf/download', {
      method: 'POST',
      body: JSON.stringify({ repo_id, file_path, shard_paths, total_bytes }),
    }),
  hfCancelDownload: (job_id: string) =>
    apiFetch<{ ok: boolean }>('/api/hf/cancel', {
      method: 'POST',
      body: JSON.stringify({ job_id }),
    }),
  hfClearDownloads: () =>
    apiFetch<DownloadJob[]>('/api/hf/clear', {
      method: 'POST',
    }),

  // Local ANM Runtime
  runtimeStatus: () => apiFetch<RuntimeSnapshot>('/api/runtime/status'),
  runtimeLoad: (model_id: string, mode: FidelityMode, ctx_size?: number) =>
    apiFetch<RuntimeSnapshot>('/api/runtime/load', {
      method: 'POST',
      body: JSON.stringify({ model_id, mode, ctx_size }),
    }),
  runtimeUnload: () => apiFetch<RuntimeSnapshot>('/api/runtime/unload', { method: 'POST' }),
};
