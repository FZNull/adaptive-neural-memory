import { useState } from 'react';
import {
  ChevronRight,
  Copy,
  Download,
  Eye,
  EyeOff,
  GitFork,
  Maximize2,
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
  terminalExpanded: boolean;
  onSetTerminalExpanded: (open: boolean) => void;
  onTogglePlugin: (plugin: PluginDescriptor) => Promise<void>;
  onForkAt: (seq: number) => Promise<void>;
  onSessionRefresh: () => Promise<void>;
}

interface TermLine {
  cmd: string;
  output: string;
  ok: boolean;
  ms: number;
}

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
  terminalExpanded,
  onSetTerminalExpanded,
  onTogglePlugin,
  onForkAt,
  onSessionRefresh,
}: RightOpsDockProps) {
  const [termInput, setTermInput] = useState('');
  const [termBusy, setTermBusy] = useState(false);
  const [termLines, setTermLines] = useState<TermLine[]>([]);
  const [drawer, setDrawer] = useState<'none' | 'trajectory' | 'system' | 'plan'>('none');
  const [trajQuery, setTrajQuery] = useState('');
  const [revealKey, setRevealKey] = useState(false);

  const runShell = async () => {
    const cmd = termInput.trim();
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
        ...prev.slice(-18),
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
          s.content.toLowerCase().includes(trajQuery.toLowerCase()),
      )
    : steps;

  const lastStep = steps[steps.length - 1];
  const activeNodeIdx =
    !lastStep
      ? 0
      : lastStep.kind === 'user'
        ? 1
        : lastStep.kind === 'tool_call' || lastStep.kind === 'tool_result'
          ? 2
          : 3;

  const pipelineNodes = [
    { label: 'Input', sub: 'Prompt' },
    { label: 'ANM', sub: FIDELITY_META[selectedMode].label },
    { label: 'Tools', sub: `${plugins.filter((p) => p.enabled).length} mod` },
    { label: 'Verify', sub: 'JSONL' },
  ];

  const vramUsed = hardware ? formatMibAsGib(hardware.gpu.vram_used_mib) : '—';
  const vramTot = hardware ? formatMibAsGib(hardware.gpu.vram_total_mib) : '—';

  return (
    <>
      <aside className="flex h-full min-h-0 w-[308px] shrink-0 flex-col border-l border-[var(--line)] p-4 gap-5 overflow-y-auto">
        {/* 1. Live Interactive Terminal Well (Decepticon-style) */}
        <div className="anm-terminal-well flex flex-col overflow-hidden">
          <div className="flex items-center justify-between border-b border-white/8 px-3 py-2">
            <div className="flex items-center gap-1.5 text-[12px] text-zinc-400">
              <Terminal className="h-3.5 w-3.5" strokeWidth={1.75} />
              <span>Terminal</span>
            </div>
            <button
              type="button"
              onClick={() => onSetTerminalExpanded(true)}
              aria-label="Expandir terminal"
              className="flex h-6 w-6 items-center justify-center rounded-md border-0 bg-transparent text-zinc-400 hover:bg-white/10 hover:text-zinc-100 cursor-pointer"
            >
              <Maximize2 className="h-3.5 w-3.5" strokeWidth={1.75} />
            </button>
          </div>

          <div className="h-[136px] overflow-y-auto px-3 py-2.5 mono text-[12px] leading-relaxed text-zinc-300">
            <div className="text-zinc-400">anm@workspace$ _</div>
            {termLines.map((l, i) => (
              <div key={i} className="mt-2">
                <div className="text-zinc-100">
                  <span className="text-zinc-400">$ </span>
                  {l.cmd}
                </div>
                <pre className="mt-0.5 m-0 whitespace-pre-wrap break-all text-zinc-400">
                  {l.output.slice(0, 360)}
                </pre>
              </div>
            ))}
          </div>

          <form
            onSubmit={(e) => {
              e.preventDefault();
              void runShell();
            }}
            className="flex items-center border-t border-white/8 px-2.5 py-1.5"
          >
            <span className="mono text-[12px] text-zinc-400 mr-1.5">$</span>
            <input
              value={termInput}
              onChange={(e) => setTermInput(e.target.value)}
              disabled={termBusy}
              placeholder={termBusy ? 'Ejecutando…' : 'Comando en workspace…'}
              aria-label="Comando rápido en terminal"
              className="w-full border-0 bg-transparent mono text-[12px] text-zinc-100 outline-none placeholder:text-zinc-400"
            />
          </form>
        </div>

        {/* 2. Live Execution Pipeline Graph (OPPLAN) */}
        <div>
          <div className="flex items-center justify-between px-0.5">
            <span className="mono text-[12px] font-medium tracking-[0.08em] uppercase text-[var(--subtle)]">
              OPPLAN
            </span>
            <button
              type="button"
              onClick={() => setDrawer('plan')}
              aria-label="Inspeccionar arquitectura de ejecución"
              className="flex h-6 w-6 items-center justify-center rounded-md border-0 bg-transparent text-[var(--subtle)] hover:bg-[var(--surface-2)] hover:text-[var(--ink)] cursor-pointer"
            >
              <Maximize2 className="h-3 w-3" strokeWidth={1.75} />
            </button>
          </div>

          <button
            type="button"
            onClick={() => setDrawer('plan')}
            className="anm-dock-well mt-2 block w-full p-3.5 text-left border-0 cursor-pointer transition-colors duration-150 hover:bg-[var(--pill-active-bg)]"
          >
            <svg viewBox="0 0 260 66" className="w-full h-auto" role="img" aria-label="Flujo de ejecución ANM">
              {/* Connecting hairlines */}
              <line x1="54" y1="30" x2="74" y2="30" stroke="currentColor" strokeOpacity="0.28" strokeWidth="1" />
              <line x1="120" y1="30" x2="140" y2="30" stroke="currentColor" strokeOpacity="0.28" strokeWidth="1" />
              <line x1="186" y1="30" x2="206" y2="30" stroke="currentColor" strokeOpacity="0.28" strokeWidth="1" />
              {pipelineNodes.map((n, i) => {
                const x = 8 + i * 66;
                const isAct = i === activeNodeIdx;
                return (
                  <g key={n.label}>
                    <rect
                      x={x}
                      y={14}
                      width="46"
                      height="32"
                      rx="7"
                      fill={isAct ? 'currentColor' : 'none'}
                      fillOpacity={isAct ? '0.14' : '0'}
                      stroke="currentColor"
                      strokeOpacity={isAct ? '0.72' : '0.26'}
                      strokeWidth="1"
                    />
                    <text
                      x={x + 23}
                      y={33}
                      textAnchor="middle"
                      fill="currentColor"
                      fillOpacity={isAct ? '0.96' : '0.68'}
                      fontSize="9.5"
                      fontFamily="IBM Plex Mono, monospace"
                    >
                      {n.label}
                    </text>
                  </g>
                );
              })}
            </svg>
            <div className="mt-1 flex items-center justify-between mono text-[12px] text-[var(--muted)]">
              <span>{FIDELITY_META[selectedMode].label}</span>
              <span>{runtime?.phase === 'ready' ? 'GPU Activa' : 'Standby · 0 MiB'}</span>
            </div>
          </button>
        </div>

        {/* 3. Active Specialists / Plugins */}
        <div>
          <div className="flex items-center justify-between px-0.5">
            <span className="mono text-[12px] font-medium tracking-[0.08em] uppercase text-[var(--subtle)]">
              SPECIALISTS
            </span>
            <span className="mono text-[12px] text-[var(--subtle)] tabular">
              {plugins.filter((p) => p.enabled).length}/{plugins.length}
            </span>
          </div>

          <div className="mt-2 space-y-1">
            {plugins.map((p) => (
              <button
                key={p.id}
                type="button"
                onClick={() => void onTogglePlugin(p)}
                className="flex w-full items-center justify-between gap-2 rounded-lg px-2 py-1.5 text-left text-[12.5px] border-0 bg-transparent text-[var(--muted)] hover:bg-[var(--surface-2)] hover:text-[var(--ink)] cursor-pointer transition-colors duration-150"
              >
                <span className="flex min-w-0 items-center gap-2">
                  <span
                    className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                      p.enabled ? 'bg-[var(--ink)]' : 'border border-[var(--subtle)] bg-transparent'
                    }`}
                  />
                  <span className="truncate">{p.name}</span>
                </span>
                <span className="mono text-[12px] text-[var(--subtle)] tabular">
                  {p.tools.length}t
                </span>
              </button>
            ))}
          </div>
        </div>

        {/* 4. Trajectory & Reports (Decepticon Findings block) */}
        <div className="mt-auto pt-2">
          <div className="flex items-center justify-between px-0.5">
            <span className="mono text-[12px] font-medium tracking-[0.08em] uppercase text-[var(--subtle)]">
              TRAJECTORY
            </span>
            <div className="flex items-center gap-2">
              <span className="mono text-[12px] text-[var(--muted)] tabular">
                {steps.length}
              </span>
              <button
                type="button"
                onClick={exportMarkdownReport}
                title="Exportar trayectoria (.md)"
                aria-label="Exportar trayectoria en Markdown"
                className="flex h-6 w-6 items-center justify-center rounded-md border-0 bg-transparent text-[var(--muted)] hover:bg-[var(--surface-2)] hover:text-[var(--ink)] cursor-pointer"
              >
                <Download className="h-3.5 w-3.5" strokeWidth={1.75} />
              </button>
            </div>
          </div>

          <div className="mt-2 space-y-2">
            <button
              type="button"
              onClick={() => setDrawer('trajectory')}
              className="anm-dock-well flex w-full items-center justify-between gap-2 px-3.5 py-3 text-left border-0 cursor-pointer transition-colors duration-150 hover:bg-[var(--pill-active-bg)]"
            >
              <div className="min-w-0">
                <div className="text-[13px] font-medium text-[var(--ink)]">
                  Trayectoria JSONL
                </div>
                <div className="mt-0.5 text-[12px] text-[var(--muted)] truncate">
                  {steps.length > 0
                    ? `${steps.length} pasos · Buscar y bifurcar`
                    : 'Sin pasos registrados aún'}
                </div>
              </div>
              <ChevronRight className="h-4 w-4 shrink-0 text-[var(--subtle)]" strokeWidth={1.75} />
            </button>

            <button
              type="button"
              onClick={() => setDrawer('system')}
              className="anm-dock-well flex w-full items-center justify-between gap-2 px-3.5 py-3 text-left border-0 cursor-pointer transition-colors duration-150 hover:bg-[var(--pill-active-bg)]"
            >
              <div className="min-w-0">
                <div className="text-[13px] font-medium text-[var(--ink)]">
                  Hardware y API /v1
                </div>
                <div className="mt-0.5 mono text-[12px] text-[var(--muted)] tabular truncate">
                  VRAM {vramUsed} / {vramTot}
                </div>
              </div>
              <ChevronRight className="h-4 w-4 shrink-0 text-[var(--subtle)]" strokeWidth={1.75} />
            </button>
          </div>
        </div>
      </aside>

      {/* Expanded Fullscreen Terminal Modal */}
      {terminalExpanded && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-6 backdrop-blur-xs"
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
                void runShell();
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
              <button type="submit" disabled={termBusy || !termInput.trim()} className="anm-btn anm-btn-sm anm-btn-primary">
                Ejecutar
              </button>
            </form>
          </div>
        </div>
      )}

      {/* Detail Drawer Modal for Trajectory / Hardware & /v1 / OPPLAN */}
      {drawer !== 'none' && (
        <div
          className="fixed inset-0 z-50 flex justify-end bg-black/55 backdrop-blur-xs"
          onClick={() => setDrawer('none')}
          role="dialog"
          aria-modal="true"
        >
          <div
            className="flex h-full w-full max-w-md flex-col border-l border-[var(--line-strong)] bg-[var(--canvas)] p-5 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between border-b border-[var(--line)] pb-3.5">
              <h3 className="m-0 text-[15px] font-semibold text-[var(--ink)]">
                {drawer === 'trajectory'
                  ? `Trayectoria JSONL (${steps.length} pasos)`
                  : drawer === 'system'
                    ? 'Hardware y API OpenAI /v1'
                    : 'Arquitectura OPPLAN · ANM-v11'}
              </h3>
              <button
                type="button"
                onClick={() => setDrawer('none')}
                aria-label="Cerrar panel"
                className="anm-btn anm-btn-sm anm-btn-ghost"
              >
                <X className="h-4 w-4" strokeWidth={1.75} />
              </button>
            </div>

            {drawer === 'trajectory' && (
              <div className="mt-4 flex min-h-0 flex-1 flex-col">
                <div className="relative">
                  <Search
                    className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--subtle)]"
                    strokeWidth={1.75}
                  />
                  <input
                    value={trajQuery}
                    onChange={(e) => setTrajQuery(e.target.value)}
                    placeholder="Filtrar pasos, herramientas o contenido…"
                    className="anm-input w-full !pl-9"
                  />
                </div>
                <div className="mt-4 flex-1 divide-y divide-[var(--line)] overflow-y-auto">
                  {filteredSteps.length === 0 ? (
                    <p className="py-10 text-center text-[13px] text-[var(--muted)]">
                      No hay pasos que coincidan.
                    </p>
                  ) : (
                    filteredSteps.map((s) => (
                      <div key={s.seq} className="py-3.5 text-[12.5px]">
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-medium text-[var(--ink)]">
                            <span className="mono text-[12px] text-[var(--subtle)] mr-1.5">
                              #{s.seq}
                            </span>
                            {s.title}
                          </span>
                          <button
                            type="button"
                            onClick={() => {
                              setDrawer('none');
                              void onForkAt(s.seq);
                            }}
                            className="inline-flex items-center gap-1 cursor-pointer border-0 bg-transparent text-[12px] text-[var(--muted)] hover:text-[var(--ink)]"
                          >
                            <GitFork className="h-3 w-3" strokeWidth={1.75} />
                            <span>Fork</span>
                          </button>
                        </div>
                        <div className="mt-1 mono text-[12px] text-[var(--subtle)] tabular">
                          {s.kind}
                          {s.duration_ms != null ? ` · ${s.duration_ms} ms` : ''}
                          {s.decode_tps ? ` · ${s.decode_tps.toFixed(1)} tok/s` : ''}
                        </div>
                        <pre className="mt-2 m-0 max-h-32 overflow-auto whitespace-pre-wrap bg-[var(--inset)] p-2.5 mono text-[12px] text-[var(--muted)]">
                          {s.content}
                        </pre>
                      </div>
                    ))
                  )}
                </div>
              </div>
            )}

            {drawer === 'system' && (
              <div className="mt-4 space-y-5 overflow-y-auto text-[13px]">
                <dl className="space-y-2.5">
                  <div className="flex justify-between">
                    <dt className="text-[var(--subtle)]">GPU</dt>
                    <dd className="m-0 font-medium text-[var(--ink)]">
                      {hardware?.gpu.name ?? '—'}
                    </dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-[var(--subtle)]">VRAM usada / total</dt>
                    <dd className="m-0 mono tabular text-[var(--ink)]">
                      {vramUsed} / {vramTot}
                    </dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-[var(--subtle)]">RAM disponible / total</dt>
                    <dd className="m-0 mono tabular text-[var(--ink)]">
                      {hardware
                        ? `${formatMibAsGib(hardware.ram_available_mib)} / ${formatMibAsGib(hardware.ram_total_mib)}`
                        : '—'}
                    </dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-[var(--subtle)]">Disco libre</dt>
                    <dd className="m-0 mono tabular text-[var(--ink)]">
                      {hardware ? `${hardware.disk_free_gb.toFixed(1)} GB` : '—'}
                    </dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-[var(--subtle)]">Motor C++</dt>
                    <dd className="m-0 mono text-[var(--ink)]">
                      {runtime?.patched_anm_engine ? 'ANM-v11 Patched' : 'Stock'} ({runtime?.phase})
                    </dd>
                  </div>
                </dl>

                <div className="border-t border-[var(--line)] pt-4 space-y-2.5">
                  <div className="text-[12.5px] font-semibold text-[var(--ink)]">
                    Endpoint OpenAI local (/v1)
                  </div>
                  <div className="flex items-center justify-between gap-2 bg-[var(--inset)] px-3 py-2 mono text-[12px]">
                    <span className="truncate">{openaiEndpoint}</span>
                    <button
                      type="button"
                      onClick={() => void copyText(openaiEndpoint, 'Endpoint')}
                      aria-label="Copiar endpoint"
                      className="cursor-pointer border-0 bg-transparent p-1 text-[var(--muted)] hover:text-[var(--ink)]"
                    >
                      <Copy className="h-3.5 w-3.5" strokeWidth={1.75} />
                    </button>
                  </div>
                  <div className="flex items-center justify-between gap-2 bg-[var(--inset)] px-3 py-2 mono text-[12px]">
                    <span className="truncate">{revealKey ? v1ApiKey : v1ApiKeyPreview}</span>
                    <div className="flex items-center gap-1">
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

            {drawer === 'plan' && (
              <div className="mt-4 space-y-4 overflow-y-auto text-[13px] text-[var(--muted)]">
                <p className="m-0 leading-relaxed">
                  Modo de fidelidad activo:{' '}
                  <strong className="text-[var(--ink)]">{FIDELITY_META[selectedMode].label}</strong>.{' '}
                  {FIDELITY_META[selectedMode].shortDesc}
                </p>
                <div className="space-y-3 border-t border-[var(--line)] pt-4">
                  {[
                    ['Nivel 1 · VRAM', `${FIDELITY_META[selectedMode].vramPct}%`, 'Expertos calientes + compuerta SpecGate v2 (+48 KB)'],
                    ['Nivel 2 · RAM', `${FIDELITY_META[selectedMode].ramPct}%`, 'Reserva de expertos fríos y rollback 0.001 ms'],
                    ['Nivel 3 · NVMe', `${FIDELITY_META[selectedMode].nvmePct}%`, 'Streaming directo con -cram 0 en modelos > RAM'],
                  ].map(([tier, pct, desc]) => (
                    <div key={tier} className="anm-dock-well p-3">
                      <div className="flex justify-between mono text-[12px] text-[var(--ink)]">
                        <span>{tier}</span>
                        <span>{pct}</span>
                      </div>
                      <div className="mt-1 text-[12px] text-[var(--muted)]">{desc}</div>
                    </div>
                  ))}
                </div>
                <div className="border-t border-[var(--line)] pt-4 mono text-[12px] space-y-1">
                  <div>HumanEval-100: {FIDELITY_META[selectedMode].humanevalPass} · {FIDELITY_META[selectedMode].humanevalSpeed}</div>
                  <div>30B Q4 NVMe: {FIDELITY_META[selectedMode].nvmeSpeed}</div>
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </>
  );
}
