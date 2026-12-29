import { useState } from 'react';
import { motion } from 'motion/react';
import {
  Copy,
  Cpu,
  Download,
  Eraser,
  Eye,
  EyeOff,
  GitFork,
  Layers,
  Maximize2,
  Power,
  Puzzle,
  Search,
  Terminal,
  X,
} from 'lucide-react';
import { toast } from 'sonner';
import {
  api,
  type HardwareProfile,
  type PluginDescriptor,
  type RuntimeSnapshot,
  type SessionDetail,
} from '../lib/api';
import { FIDELITY_META, formatMibAsGib, type FidelityMode } from '../lib/formatters';
import { DitherEmptyArt } from './DitherSigil';

export type OpsDockTab = 'context' | 'terminal' | 'tasks' | 'modules';

interface RightOpsDockProps {
  session: SessionDetail | null;
  workspaceDir: string;
  hardware: HardwareProfile | null;
  runtime: RuntimeSnapshot | null;
  plugins: PluginDescriptor[];
  selectedMode: FidelityMode;
  openaiEndpoint: string;
  v1ApiKey: string;
  v1ApiKeyPreview: string;
  activeTab: OpsDockTab;
  onSelectTab: (tab: OpsDockTab) => void;
  terminalExpanded: boolean;
  onSetTerminalExpanded: (open: boolean) => void;
  onTogglePlugin: (plugin: PluginDescriptor) => Promise<void>;
  onForkAt: (seq: number) => Promise<void>;
  onSessionRefresh: () => Promise<void>;
  onUnloadModel: () => Promise<void>;
}

interface TermLine {
  cmd: string;
  output: string;
  ok: boolean;
  ms: number;
}

const OPS_TABS: { id: OpsDockTab; label: string; icon: typeof Cpu }[] = [
  { id: 'context', label: 'Contexto', icon: Cpu },
  { id: 'terminal', label: 'Terminal', icon: Terminal },
  { id: 'tasks', label: 'Tareas', icon: Layers },
  { id: 'modules', label: 'Módulos', icon: Puzzle },
];

function formatCtxLabel(ctx: number): string {
  if (ctx >= 1_048_576) return '1M';
  if (ctx >= 1024) return `${Math.round(ctx / 1024)}K`;
  return String(ctx);
}

/**
 * LocalMaxxer-inspired 4-tab right operations inspector in ANM dark-monochrome palette:
 * Contexto (VRAM/RAM/PageKV/API) · Terminal (full-height shell) · Tareas (JSONL/Fork) · Módulos (Plugins).
 */
export function RightOpsDock({
  session,
  workspaceDir,
  hardware,
  runtime,
  plugins,
  selectedMode,
  openaiEndpoint,
  v1ApiKey,
  v1ApiKeyPreview,
  activeTab,
  onSelectTab,
  terminalExpanded,
  onSetTerminalExpanded,
  onTogglePlugin,
  onForkAt,
  onSessionRefresh,
  onUnloadModel,
}: RightOpsDockProps) {
  const [termInput, setTermInput] = useState('');
  const [termBusy, setTermBusy] = useState(false);
  const [termLines, setTermLines] = useState<TermLine[]>([]);
  const [trajQuery, setTrajQuery] = useState('');
  const [revealKey, setRevealKey] = useState(false);

  const runShellCmd = async (rawCmd: string) => {
    const cmd = rawCmd.trim();
    if (!cmd || termBusy) return;
    setTermBusy(true);
    setTermInput('');
    try {
      const res = await api.runToolDirect(
        'shell_exec',
        { command: cmd },
        session?.meta.id,
        workspaceDir,
      );
      setTermLines((prev) => [
        ...prev.slice(-24),
        { cmd, output: res.output, ok: res.ok, ms: res.duration_ms },
      ]);
      await onSessionRefresh();
    } catch (e) {
      toast.error(e instanceof Error ? e.message : 'Error ejecutando terminal');
    } finally {
      setTermBusy(false);
    }
  };

  const exportMarkdownReport = () => {
    if (!session) return;
    const lines: string[] = [
      `# ANM Harness — Reporte de Trayectoria`,
      ``,
      `- **Sesión:** ${session.meta.title} (\`${session.meta.id}\`)`,
      `- **Workspace:** \`${session.meta.workspace_dir}\``,
      `- **Modo ANM:** ${FIDELITY_META[selectedMode].label}`,
      `- **Pasos:** ${session.steps.length}`,
      ``,
      `---`,
      ``,
    ];
    for (const s of session.steps) {
      lines.push(`## #${s.seq} · ${s.title} (${s.kind})`);
      if (s.duration_ms != null || s.decode_tps != null) {
        lines.push(
          `> ${s.duration_ms ?? 0} ms${s.decode_tps ? ` · ${s.decode_tps.toFixed(2)} tok/s` : ''}`,
        );
      }
      lines.push(``, '```', s.content, '```', ``);
    }
    const blob = new Blob([lines.join('\n')], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${session.meta.id}_report.md`;
    a.click();
    URL.revokeObjectURL(url);
    toast.success('Reporte Markdown exportado.');
  };

  const copyText = async (txt: string, label: string) => {
    try {
      await navigator.clipboard.writeText(txt);
      toast.success(`${label} copiado.`);
    } catch {
      toast.error('No se pudo copiar.');
    }
  };

  const steps = session?.steps ?? [];
  const filteredSteps = trajQuery.trim()
    ? steps.filter(
        (s) =>
          s.title.toLowerCase().includes(trajQuery.toLowerCase()) ||
          s.content.toLowerCase().includes(trajQuery.toLowerCase()) ||
          (s.tool_name ?? '').toLowerCase().includes(trajQuery.toLowerCase()),
      )
    : steps;

  // Estimate used tokens in current conversation for the Contexto meter
  const approxSessionTokens = steps.reduce(
    (sum, s) => sum + (s.tokens ?? Math.ceil(s.content.length / 4)),
    0,
  );
  const ctxLimit = runtime?.active_plan?.ctx_size ?? 16384;
  const ctxPct = Math.min(100, Math.round((approxSessionTokens / Math.max(1, ctxLimit)) * 100));

  const vramUsedMib = hardware?.gpu.vram_used_mib ?? 0;
  const vramTotMib = Math.max(1, hardware?.gpu.vram_total_mib ?? 1);
  const vramPct = hardware?.gpu.detected
    ? Math.min(100, Math.round((vramUsedMib / vramTotMib) * 100))
    : 0;

  const ramTotMib = Math.max(1, hardware?.ram_total_mib ?? 1);
  const ramUsedMib = Math.max(0, (hardware?.ram_total_mib ?? 0) - (hardware?.ram_available_mib ?? 0));
  const ramPct = hardware ? Math.min(100, Math.round((ramUsedMib / ramTotMib) * 100)) : 0;

  const telemetryLines = [
    runtime?.telemetry.profile_line,
    runtime?.telemetry.pagekv_line,
    runtime?.telemetry.hotset_line,
    runtime?.telemetry.shadow_line,
    runtime?.telemetry.specgate_line,
    runtime?.telemetry.coldskip_line,
  ].filter((l): l is string => Boolean(l));

  const isGpuReady = runtime?.phase === 'ready';

  return (
    <>
      <aside className="flex h-full min-h-0 w-[348px] shrink-0 flex-col border-l border-[var(--line)] bg-[var(--canvas)]">
        {/* Top 4-Tab Bar (LocalMaxxer panel.ts layout, pure monochrome, zero overflow) */}
        <div
          role="tablist"
          aria-label="Panel de operaciones"
          className="flex shrink-0 items-center justify-between gap-0.5 border-b border-[var(--line)] px-2 pt-2 pb-1.5"
        >
          {OPS_TABS.map((tab) => {
            const Icon = tab.icon;
            const selected = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={selected}
                onClick={() => onSelectTab(tab.id)}
                className={`relative flex flex-1 items-center justify-center gap-1 whitespace-nowrap rounded-lg border-0 py-1.5 px-1.5 text-[11.5px] font-medium cursor-pointer transition-colors duration-150 ${
                  selected
                    ? 'text-[var(--ink)]'
                    : 'bg-transparent text-[var(--muted)] hover:text-[var(--ink)]'
                }`}
              >
                {selected && (
                  <motion.span
                    layoutId="anm-ops-tab"
                    transition={{ type: 'spring', stiffness: 520, damping: 38 }}
                    className="absolute inset-0 rounded-lg bg-[var(--surface-2)]"
                  />
                )}
                <Icon className="relative z-10 h-3 w-3 shrink-0" strokeWidth={1.75} />
                <span className="relative z-10">{tab.label}</span>
              </button>
            );
          })}
        </div>

        {/* TAB 1: CONTEXTO (Memory, VRAM/RAM bars, ANM strategy, Live Telemetry & /v1 API) */}
        {activeTab === 'context' && (
          <div className="flex-1 space-y-5 overflow-y-auto p-4 text-[12.5px]">
            {/* Active Runtime Summary */}
            <div className="space-y-2.5">
              <div className="flex items-center justify-between gap-2">
                <div className="min-w-0">
                  <div className="truncate text-[13px] font-semibold text-[var(--ink)]">
                    {runtime?.active_model?.display_name ?? 'Standby · Sin modelo'}
                  </div>
                  <div className="mt-0.5 mono text-[11.5px] text-[var(--muted)] truncate">
                    {isGpuReady && runtime?.active_plan
                      ? `${runtime.active_model?.quant_label ?? ''} · ${runtime.active_plan.strategy_name}`
                      : '0 MiB VRAM reservados'}
                  </div>
                </div>
                {isGpuReady && (
                  <button
                    type="button"
                    onClick={() => void onUnloadModel()}
                    title="Liberar GPU (0 MiB)"
                    aria-label="Liberar GPU"
                    className="anm-btn anm-btn-sm shrink-0 !min-h-[28px] !px-2"
                  >
                    <Power className="h-3.5 w-3.5" strokeWidth={1.75} />
                  </button>
                )}
              </div>

              {(runtime?.telemetry.last_decode_tps != null ||
                runtime?.telemetry.last_prompt_tps != null) && (
                <div className="grid grid-cols-2 gap-2">
                  <div className="rounded-lg border border-[var(--line)] bg-[var(--surface)] px-2.5 py-2">
                    <div className="text-[11px] text-[var(--subtle)]">Decode</div>
                    <div className="mt-0.5 mono text-[13.5px] font-semibold text-[var(--ink)] tabular">
                      {runtime.telemetry.last_decode_tps != null
                        ? `${runtime.telemetry.last_decode_tps.toFixed(1)} tok/s`
                        : '—'}
                    </div>
                  </div>
                  <div className="rounded-lg border border-[var(--line)] bg-[var(--surface)] px-2.5 py-2">
                    <div className="text-[11px] text-[var(--subtle)]">Prefill</div>
                    <div className="mt-0.5 mono text-[13.5px] font-semibold text-[var(--ink)] tabular">
                      {runtime.telemetry.last_prompt_tps != null
                        ? `${runtime.telemetry.last_prompt_tps.toFixed(0)} tok/s`
                        : '—'}
                    </div>
                  </div>
                </div>
              )}
            </div>

            {/* Live Resource Bars: Context, VRAM, RAM */}
            <div className="space-y-3 border-t border-[var(--line)] pt-4">
              <div>
                <div className="flex items-center justify-between text-[12px]">
                  <span className="text-[var(--muted)]">Contexto</span>
                  <span className="mono text-[11.5px] text-[var(--ink)] tabular">
                    ~{approxSessionTokens.toLocaleString()} / {formatCtxLabel(ctxLimit)}
                  </span>
                </div>
                <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-[var(--inset)]">
                  <div
                    className="h-full rounded-full bg-[var(--track-fill)] transition-[width] duration-200"
                    style={{ width: `${Math.max(ctxPct, approxSessionTokens > 0 ? 3 : 0)}%` }}
                  />
                </div>
              </div>

              <div>
                <div className="flex items-center justify-between text-[12px]">
                  <span className="text-[var(--muted)] truncate max-w-[145px]">
                    {hardware?.gpu.detected ? hardware.gpu.name : 'GPU VRAM'}
                  </span>
                  <span className="mono text-[11.5px] text-[var(--ink)] tabular">
                    {hardware?.gpu.detected
                      ? `${formatMibAsGib(vramUsedMib)} / ${formatMibAsGib(vramTotMib)}`
                      : '—'}
                  </span>
                </div>
                <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-[var(--inset)]">
                  <div
                    className="h-full rounded-full bg-[var(--track-fill)] transition-[width] duration-200"
                    style={{ width: `${vramPct}%` }}
                  />
                </div>
              </div>

              <div>
                <div className="flex items-center justify-between text-[12px]">
                  <span className="text-[var(--muted)]">RAM del sistema</span>
                  <span className="mono text-[11.5px] text-[var(--ink)] tabular">
                    {hardware
                      ? `${formatMibAsGib(ramUsedMib)} / ${formatMibAsGib(ramTotMib)}`
                      : '—'}
                  </span>
                </div>
                <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-[var(--inset)]">
                  <div
                    className="h-full rounded-full bg-[var(--muted)] transition-[width] duration-200"
                    style={{ width: `${ramPct}%` }}
                  />
                </div>
              </div>
            </div>

            {/* Active Plan Details & Telemetry */}
            <div className="space-y-2 border-t border-[var(--line)] pt-4">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-[var(--ink)]">Motor y plan ANM</span>
                <span className="mono text-[11px] text-[var(--subtle)]">
                  {FIDELITY_META[selectedMode].label}
                </span>
              </div>

              <dl className="space-y-1.5 text-[12px]">
                <div className="flex justify-between gap-2">
                  <dt className="text-[var(--subtle)]">Runtime</dt>
                  <dd className="m-0 mono text-[var(--ink)]">
                    {runtime?.patched_anm_engine ? 'ANM C++/CUDA' : 'Stock'} ({runtime?.phase ?? 'idle'})
                  </dd>
                </div>
                {runtime?.active_plan && (
                  <>
                    <div className="flex justify-between gap-2">
                      <dt className="text-[var(--subtle)]">Nivel memoria</dt>
                      <dd className="m-0 text-right text-[var(--ink)] truncate">
                        {runtime.active_plan.memory_tier_label}
                      </dd>
                    </div>
                    <div className="flex justify-between gap-2">
                      <dt className="text-[var(--subtle)]">KV Cache</dt>
                      <dd className="m-0 mono text-[var(--ink)]">
                        {runtime.active_plan.cache_type_k}/{runtime.active_plan.cache_type_v} ·{' '}
                        {formatCtxLabel(runtime.active_plan.ctx_size)}
                      </dd>
                    </div>
                  </>
                )}
                <div className="flex justify-between gap-2">
                  <dt className="text-[var(--subtle)]">Disco libre</dt>
                  <dd className="m-0 mono tabular text-[var(--ink)]">
                    {hardware ? `${hardware.disk_free_gb.toFixed(1)} GB` : '—'}
                  </dd>
                </div>
              </dl>

              {telemetryLines.length > 0 && (
                <div className="mt-2 space-y-1 rounded-xl border border-[var(--line)] bg-[var(--inset)] p-2.5 mono text-[11px] leading-relaxed text-[var(--muted)]">
                  {telemetryLines.map((line, i) => (
                    <div key={i} className="break-all">
                      {line}
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* Local OpenAI /v1 Endpoint */}
            <div className="space-y-2 border-t border-[var(--line)] pt-4">
              <div className="font-semibold text-[var(--ink)]">API OpenAI local</div>
              <div className="flex items-center justify-between gap-2 rounded-lg border border-[var(--line)] bg-[var(--inset)] px-2.5 py-1.5 mono text-[11.5px]">
                <span className="truncate text-[var(--muted)]">{openaiEndpoint}</span>
                <button
                  type="button"
                  onClick={() => void copyText(openaiEndpoint, 'Endpoint')}
                  aria-label="Copiar endpoint"
                  className="cursor-pointer border-0 bg-transparent p-1 text-[var(--muted)] hover:text-[var(--ink)]"
                >
                  <Copy className="h-3.5 w-3.5" strokeWidth={1.75} />
                </button>
              </div>
              <div className="flex items-center justify-between gap-2 rounded-lg border border-[var(--line)] bg-[var(--inset)] px-2.5 py-1.5 mono text-[11.5px]">
                <span className="truncate text-[var(--muted)]">
                  {revealKey ? v1ApiKey : v1ApiKeyPreview}
                </span>
                <div className="flex items-center gap-0.5">
                  <button
                    type="button"
                    onClick={() => setRevealKey((v) => !v)}
                    aria-label="Mostrar clave"
                    className="cursor-pointer border-0 bg-transparent p-1 text-[var(--muted)] hover:text-[var(--ink)]"
                  >
                    {revealKey ? (
                      <EyeOff className="h-3.5 w-3.5" strokeWidth={1.75} />
                    ) : (
                      <Eye className="h-3.5 w-3.5" strokeWidth={1.75} />
                    )}
                  </button>
                  <button
                    type="button"
                    onClick={() => void copyText(v1ApiKey, 'API key')}
                    aria-label="Copiar clave"
                    className="cursor-pointer border-0 bg-transparent p-1 text-[var(--muted)] hover:text-[var(--ink)]"
                  >
                    <Copy className="h-3.5 w-3.5" strokeWidth={1.75} />
                  </button>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* TAB 2: TERMINAL (Full-height interactive workspace PowerShell) */}
        {activeTab === 'terminal' && (
          <div className="flex min-h-0 flex-1 flex-col p-3">
            <div className="anm-terminal-well flex min-h-0 flex-1 flex-col overflow-hidden border border-[var(--line)]">
              <div className="flex items-center justify-between border-b border-white/8 px-3 py-2">
                <span className="mono text-[11.5px] text-zinc-400 truncate">
                  shell · {workspaceDir.split(/[\\/]/).filter(Boolean).pop() || 'workspace'}
                </span>
                <div className="flex items-center gap-1">
                  {termLines.length > 0 && (
                    <button
                      type="button"
                      onClick={() => setTermLines([])}
                      title="Limpiar salida"
                      aria-label="Limpiar terminal"
                      className="flex h-6 w-6 items-center justify-center rounded-md border-0 bg-transparent text-zinc-400 hover:bg-white/10 hover:text-zinc-100 cursor-pointer"
                    >
                      <Eraser className="h-3.5 w-3.5" strokeWidth={1.75} />
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => onSetTerminalExpanded(true)}
                    title="Expandir terminal"
                    aria-label="Expandir terminal"
                    className="flex h-6 w-6 items-center justify-center rounded-md border-0 bg-transparent text-zinc-400 hover:bg-white/10 hover:text-zinc-100 cursor-pointer"
                  >
                    <Maximize2 className="h-3.5 w-3.5" strokeWidth={1.75} />
                  </button>
                </div>
              </div>

              <div className="flex-1 overflow-y-auto px-3 py-3 mono text-[12px] leading-relaxed text-zinc-300">
                {termLines.length === 0 ? (
                  <div className="flex h-full flex-col items-center justify-center gap-3 text-center px-4">
                    <DitherEmptyArt kind="terminal" />
                    <div className="text-[12px] text-zinc-400">
                      Ejecuta comandos directos dentro del workspace (0% GPU).
                    </div>
                    <div className="flex flex-wrap justify-center gap-1.5">
                      {['git status -s', 'python --version'].map((preset) => (
                        <button
                          key={preset}
                          type="button"
                          disabled={termBusy}
                          onClick={() => void runShellCmd(preset)}
                          className="rounded-md border border-white/12 bg-white/5 px-2 py-1 mono text-[11px] text-zinc-200 hover:bg-white/12 cursor-pointer transition-colors"
                        >
                          $ {preset}
                        </button>
                      ))}
                    </div>
                  </div>
                ) : (
                  termLines.map((l, i) => (
                    <div key={i} className="mb-3">
                      <div className="flex items-center justify-between gap-2 text-zinc-100">
                        <span className="truncate">
                          <span className="text-zinc-500">$ </span>
                          {l.cmd}
                        </span>
                        <span className="shrink-0 text-[11px] text-zinc-500 tabular">
                          {l.ms} ms
                        </span>
                      </div>
                      <pre className="mt-1 m-0 whitespace-pre-wrap break-words text-zinc-400">
                        {l.output.slice(0, 1200)}
                      </pre>
                    </div>
                  ))
                )}
              </div>

              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  void runShellCmd(termInput);
                }}
                className="flex items-center border-t border-white/8 px-3 py-2"
              >
                <span className="mono text-[12px] text-zinc-500 mr-1.5">$</span>
                <input
                  value={termInput}
                  onChange={(e) => setTermInput(e.target.value)}
                  disabled={termBusy}
                  placeholder={termBusy ? 'Ejecutando…' : 'Comando PowerShell…'}
                  aria-label="Comando en terminal"
                  className="w-full border-0 bg-transparent mono text-[12px] text-zinc-100 outline-none placeholder:text-zinc-500"
                />
              </form>
            </div>
          </div>
        )}

        {/* TAB 3: TAREAS (Live Trajectory Steps, Filter, Fork Checkpoints & Export) */}
        {activeTab === 'tasks' && (
          <div className="flex min-h-0 flex-1 flex-col p-3.5">
            <div className="flex items-center gap-2">
              <div className="relative flex-1">
                <Search
                  className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--subtle)]"
                  strokeWidth={1.75}
                />
                <input
                  value={trajQuery}
                  onChange={(e) => setTrajQuery(e.target.value)}
                  placeholder="Filtrar pasos…"
                  aria-label="Filtrar pasos de trayectoria"
                  className="anm-input w-full !min-h-[32px] !pl-8 !text-[12px]"
                />
              </div>
              <button
                type="button"
                onClick={exportMarkdownReport}
                disabled={steps.length === 0}
                title="Exportar trayectoria (.md)"
                aria-label="Exportar trayectoria en Markdown"
                className="anm-btn anm-btn-sm !min-h-[32px] !px-2.5"
              >
                <Download className="h-3.5 w-3.5" strokeWidth={1.75} />
              </button>
            </div>

            <div className="mt-3 flex-1 divide-y divide-[var(--line)] overflow-y-auto">
              {filteredSteps.length === 0 ? (
                <div className="flex h-full flex-col items-center justify-center gap-3 py-10 text-center">
                  <DitherEmptyArt kind="tasks" />
                  <p className="m-0 text-[12.5px] text-[var(--muted)]">
                    {steps.length === 0
                      ? 'Sin pasos en esta sesión todavía.'
                      : 'Ningún paso coincide con el filtro.'}
                  </p>
                </div>
              ) : (
                filteredSteps.map((s) => (
                  <div key={s.seq} className="py-3 text-[12px]">
                    <div className="flex items-center justify-between gap-2">
                      <span className="truncate font-medium text-[var(--ink)]">
                        <span className="mono text-[11px] text-[var(--subtle)] mr-1.5">
                          #{s.seq}
                        </span>
                        {s.title}
                      </span>
                      <button
                        type="button"
                        onClick={() => void onForkAt(s.seq)}
                        title="Bifurcar sesión desde este paso"
                        className="inline-flex shrink-0 items-center gap-1 cursor-pointer border-0 bg-transparent px-1 text-[11.5px] text-[var(--muted)] hover:text-[var(--ink)]"
                      >
                        <GitFork className="h-3 w-3" strokeWidth={1.75} />
                        <span>Fork</span>
                      </button>
                    </div>
                    <div className="mt-0.5 mono text-[11px] text-[var(--subtle)] tabular">
                      {s.kind}
                      {s.duration_ms != null ? ` · ${s.duration_ms} ms` : ''}
                      {s.decode_tps ? ` · ${s.decode_tps.toFixed(1)} tok/s` : ''}
                    </div>
                    <pre className="mt-1.5 m-0 max-h-24 overflow-hidden whitespace-pre-wrap rounded-lg bg-[var(--inset)] p-2 mono text-[11px] text-[var(--muted)]">
                      {s.content.slice(0, 260)}
                    </pre>
                  </div>
                ))
              )}
            </div>
          </div>
        )}

        {/* TAB 4: MÓDULOS (Live Plugin Switches) */}
        {activeTab === 'modules' && (
          <div className="flex-1 space-y-2 overflow-y-auto p-3.5">
            <div className="flex items-center justify-between px-1 pb-1 text-[12px] text-[var(--muted)]">
              <span>Plugins del agente</span>
              <span className="mono tabular">
                {plugins.filter((p) => p.enabled).length}/{plugins.length} activos
              </span>
            </div>

            {plugins.map((p) => (
              <button
                key={p.id}
                type="button"
                onClick={() => void onTogglePlugin(p)}
                className="flex w-full items-start justify-between gap-3 rounded-xl border border-[var(--line)] bg-[var(--surface)] p-3 text-left cursor-pointer transition-[border-color,background-color,transform] duration-150 hover:border-[var(--line-strong)] active:scale-[0.98]"
              >
                <div className="min-w-0">
                  <div className="flex items-center gap-2">
                    <span
                      className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                        p.enabled
                          ? 'bg-[var(--ink)]'
                          : 'border border-[var(--subtle)] bg-transparent'
                      }`}
                    />
                    <span className="text-[12.5px] font-medium leading-snug text-[var(--ink)]">
                      {p.name}
                    </span>
                  </div>
                  <p className="mt-1 mb-0 text-[11.5px] leading-snug text-[var(--muted)]">
                    {p.description}
                  </p>
                </div>
                <span className="shrink-0 rounded-md border border-[var(--line)] px-1.5 py-0.5 mono text-[10.5px] text-[var(--subtle)] tabular">
                  {p.tools.length}t
                </span>
              </button>
            ))}
          </div>
        )}
      </aside>

      {/* Expanded Fullscreen Terminal Modal */}
      {terminalExpanded && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-6 backdrop-blur-xs"
          onClick={() => onSetTerminalExpanded(false)}
          role="dialog"
          aria-modal="true"
          aria-label="Terminal expandida"
        >
          <div
            className="anm-terminal-well flex h-[78vh] w-full max-w-4xl flex-col overflow-hidden border border-white/15"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between border-b border-white/10 px-4 py-3">
              <div className="flex items-center gap-2 mono text-[12.5px] text-zinc-200">
                <Terminal className="h-4 w-4" strokeWidth={1.75} />
                <span>Terminal · {workspaceDir}</span>
              </div>
              <button
                type="button"
                onClick={() => onSetTerminalExpanded(false)}
                aria-label="Cerrar terminal"
                className="flex h-7 w-7 items-center justify-center rounded-md border-0 bg-transparent text-zinc-400 hover:bg-white/10 hover:text-white cursor-pointer"
              >
                <X className="h-4 w-4" strokeWidth={1.75} />
              </button>
            </div>

            <div className="flex-1 overflow-y-auto p-4 mono text-[12.5px] leading-relaxed text-zinc-200">
              {termLines.length === 0 ? (
                <div className="text-zinc-400">
                  Shell vinculado al workspace actual. Cada ejecución queda registrada en la
                  trayectoria JSONL (0% GPU).
                </div>
              ) : (
                termLines.map((l, i) => (
                  <div key={i} className="mb-4">
                    <div className="flex items-center justify-between text-zinc-100">
                      <span>
                        <span className="text-zinc-400">anm@workspace$ </span>
                        {l.cmd}
                      </span>
                      <span className="text-[12px] text-zinc-400 tabular">{l.ms} ms</span>
                    </div>
                    <pre className="mt-1 m-0 whitespace-pre-wrap text-zinc-300">{l.output}</pre>
                  </div>
                ))
              )}
            </div>

            <form
              onSubmit={(e) => {
                e.preventDefault();
                void runShellCmd(termInput);
              }}
              className="flex items-center gap-2 border-t border-white/10 px-4 py-3"
            >
              <span className="mono text-[12.5px] text-zinc-400">$</span>
              <input
                autoFocus
                value={termInput}
                onChange={(e) => setTermInput(e.target.value)}
                disabled={termBusy}
                placeholder="Ejecuta un comando PowerShell (ej. git status, dir, python --version)…"
                className="w-full border-0 bg-transparent mono text-[13px] text-zinc-100 outline-none placeholder:text-zinc-400"
              />
              <button
                type="submit"
                disabled={termBusy || !termInput.trim()}
                className="anm-btn anm-btn-sm anm-btn-primary"
              >
                Ejecutar
              </button>
            </form>
          </div>
        </div>
      )}
    </>
  );
}
