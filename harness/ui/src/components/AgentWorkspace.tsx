import { useEffect, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import {
  ArrowUp,
  ChevronDown,
  ChevronRight,
  GitFork,
  Square,
  Terminal,
  X,
} from 'lucide-react';
import { toast } from 'sonner';
import {
  api,
  type ProviderConfig,
  type RuntimeSnapshot,
  type SessionDetail,
  type TrajectoryStep,
} from '../lib/api';
import { FIDELITY_META, type FidelityMode } from '../lib/formatters';
import { DotSphere } from './DotSphere';
import { DropdownMenu, type DropdownOption } from './DropdownMenu';
import { MarkdownMessage } from './MarkdownMessage';

const FIDELITY_OPTIONS: DropdownOption<FidelityMode>[] = [
  { value: 'precision', label: 'ANM · Precisión', hint: 'Top-K exacto · 95% HumanEval' },
  { value: 'balanced', label: 'ANM · Equilibrado', hint: 'SpecGate v2 Dual · 91% · 1.78×' },
  { value: 'fast', label: 'ANM · Rápido', hint: 'Adaptativo · hasta 3.14× NVMe' },
  { value: 'turbo', label: 'ANM · Turbo', hint: 'Borrador veloz · hasta 3.85×' },
];

const EASE_OUT: [number, number, number, number] = [0.23, 1, 0.32, 1];

export interface LoadingModelInfo {
  modelId: string;
  displayName: string;
  quantLabel: string;
  mode: FidelityMode;
  ctxSize: number;
  startedAt: number;
}

interface AgentWorkspaceProps {
  session: SessionDetail | null;
  workspaceDir: string;
  runtime: RuntimeSnapshot | null;
  provider: ProviderConfig | null;
  theme: 'dark' | 'light';
  selectedMode: FidelityMode;
  loadingModel: LoadingModelInfo | null;
  modelCount: number;
  moeCount: number;
  enabledToolCount: number;
  onSelectMode: (mode: FidelityMode) => void;
  onSessionUpdated: (detail: SessionDetail) => void;
  onForkAt: (seq: number) => Promise<void>;
  onOpenModelSwitcher: () => void;
  onCancelLoad: () => Promise<void>;
  onOpenFiles: () => void;
}

export function AgentWorkspace({
  session,
  workspaceDir,
  runtime,
  provider,
  theme,
  selectedMode,
  loadingModel,
  modelCount,
  moeCount,
  enabledToolCount,
  onSelectMode,
  onSessionUpdated,
  onForkAt,
  onOpenModelSwitcher,
  onCancelLoad,
  onOpenFiles,
}: AgentWorkspaceProps) {
  const [prompt, setPrompt] = useState('');
  const [running, setRunning] = useState(false);
  const [liveStatus, setLiveStatus] = useState('Pensando…');
  const [pendingUserText, setPendingUserText] = useState<string | null>(null);
  const [liveReasoning, setLiveReasoning] = useState('');
  const [liveContent, setLiveContent] = useState('');
  const [liveTools, setLiveTools] = useState<TrajectoryStep[]>([]);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [bootElapsedSec, setBootElapsedSec] = useState(0);

  const abortRef = useRef<AbortController | null>(null);
  const endRef = useRef<HTMLDivElement | null>(null);

  const isLocalReady = runtime?.phase === 'ready';
  const isModelStarting = loadingModel !== null || runtime?.phase === 'starting';
  const isExternalConfigured =
    provider?.kind === 'external_open_ai' &&
    Boolean(provider.base_url.trim()) &&
    Boolean(provider.model.trim());
  const canRunAgent = (isLocalReady && !isModelStarting) || isExternalConfigured;

  // Live elapsed timer while running agent turn
  useEffect(() => {
    if (!running) {
      setElapsedSec(0);
      return;
    }
    const start = Date.now();
    const id = window.setInterval(() => {
      setElapsedSec((Date.now() - start) / 1000);
    }, 100);
    return () => window.clearInterval(id);
  }, [running]);

  // Live elapsed timer while loading / hot-swapping model in GPU
  useEffect(() => {
    if (!isModelStarting) {
      setBootElapsedSec(0);
      return;
    }
    const start = loadingModel?.startedAt ?? Date.now();
    setBootElapsedSec(Math.max(0, (Date.now() - start) / 1000));
    const id = window.setInterval(() => {
      setBootElapsedSec(Math.max(0, (Date.now() - start) / 1000));
    }, 100);
    return () => window.clearInterval(id);
  }, [isModelStarting, loadingModel?.startedAt]);

  const scrollToEnd = () => {
    window.requestAnimationFrame(() => {
      endRef.current?.scrollIntoView({ behavior: 'smooth' });
    });
  };

  const resetLiveState = () => {
    setPendingUserText(null);
    setLiveReasoning('');
    setLiveContent('');
    setLiveTools([]);
    setLiveStatus('Pensando…');
  };

  const handleStop = () => {
    abortRef.current?.abort();
  };

  const handleSubmit = async () => {
    const text = prompt.trim();
    if (!text || running || !session) return;
    if (isModelStarting) {
      toast('El modelo está cargando en GPU; espera unos segundos.');
      return;
    }
    if (!canRunAgent) {
      toast.error(
        'Standby (0% GPU): elige un modelo local en el selector superior o activa una API externa.',
      );
      onOpenModelSwitcher();
      return;
    }

    setPrompt('');
    setRunning(true);
    setPendingUserText(text);
    setLiveReasoning('');
    setLiveContent('');
    setLiveTools([]);
    setLiveStatus('Conectando con el motor…');
    scrollToEnd();

    const ctrl = new AbortController();
    abortRef.current = ctrl;

    try {
      await api.streamAgentTurn(
        session.meta.id,
        text,
        { temperature: 0.2, max_tokens: 1024, signal: ctrl.signal },
        {
          onStatus: (label) => {
            setLiveStatus(label);
            scrollToEnd();
          },
          onReasoningDelta: (chunk) => {
            setLiveStatus('Razonando…');
            setLiveReasoning((prev) => prev + chunk);
            scrollToEnd();
          },
          onContentDelta: (chunk) => {
            setLiveStatus('Generando respuesta…');
            setLiveContent((prev) => prev + chunk);
            scrollToEnd();
          },
          onToolStep: (step) => {
            setLiveTools((prev) => [...prev, step]);
            scrollToEnd();
          },
          onDone: (updatedSession) => {
            resetLiveState();
            onSessionUpdated(updatedSession);
            scrollToEnd();
          },
          onError: (message) => {
            toast.error(message);
          },
        },
      );
    } catch (e) {
      if ((e as Error)?.name === 'AbortError') {
        toast('Generación detenida.');
        try {
          const refreshed = await api.getSession(session.meta.id);
          onSessionUpdated(refreshed);
        } catch {
          // ignore
        }
      } else {
        toast.error(e instanceof Error ? e.message : 'Error ejecutando turno del agente');
      }
    } finally {
      abortRef.current = null;
      resetLiveState();
      setRunning(false);
    }
  };

  const handleQuickTool = async (
    toolName: string,
    args: Record<string, unknown>,
    label: string,
  ) => {
    if (!session || running) return;
    setRunning(true);
    setLiveStatus(`Ejecutando ${label}…`);
    try {
      const res = await api.runToolDirect(toolName, args, session.meta.id, workspaceDir);
      const updated = await api.getSession(session.meta.id);
      onSessionUpdated(updated);
      if (res.ok) {
        toast.success(`${label} completado (${res.duration_ms} ms).`);
      } else {
        toast.error(res.output);
      }
      scrollToEnd();
    } catch (e) {
      toast.error(e instanceof Error ? e.message : 'Error ejecutando herramienta');
    } finally {
      resetLiveState();
      setRunning(false);
    }
  };

  const steps = session?.steps ?? [];
  const hasConversation = steps.length > 0 || pendingUserText !== null;

  const effectiveMode: FidelityMode =
    isLocalReady && runtime?.active_plan ? runtime.active_plan.fidelity_mode : selectedMode;

  const bootTargetName =
    loadingModel?.displayName ?? runtime?.active_model?.display_name ?? 'Modelo GGUF';
  const bootTargetQuant =
    loadingModel?.quantLabel ?? runtime?.active_model?.quant_label ?? '';
  const bootStrategy =
    runtime?.active_plan?.strategy_name ??
    `ANM · ${FIDELITY_META[loadingModel?.mode ?? selectedMode].label}`;
  const latestBootLog =
    [...(runtime?.recent_logs ?? [])].reverse().find((line) => line.trim().length > 0) ??
    'Inicializando servidor llama-server y reservando caché VRAM…';

  const statusLabel = isModelStarting
    ? `Cargando ${bootTargetName} (${bootElapsedSec.toFixed(1)} s)`
    : running
      ? `${liveStatus} (${elapsedSec.toFixed(1)} s)`
      : provider?.kind === 'external_open_ai'
        ? `API Externa · ${provider.model}`
        : isLocalReady && runtime?.active_model
          ? `${runtime.active_model.display_name} · ${FIDELITY_META[effectiveMode].label}`
          : 'Standby · 0 MiB VRAM';

  const composerModelLabel = isModelStarting
    ? `Cargando ${bootTargetName}…`
    : provider?.kind === 'external_open_ai'
      ? `API · ${provider.model || 'Externa'}`
      : isLocalReady && runtime?.active_model
        ? `${runtime.active_model.display_name} · ${runtime.active_model.quant_label}`
        : 'Seleccionar modelo';

  const loadingBanner = (
    <AnimatePresence>
      {isModelStarting && (
        <motion.div
          key="anm-loading-banner"
          initial={{ opacity: 0, y: -8, scale: 0.98 }}
          animate={{ opacity: 1, y: 0, scale: 1 }}
          exit={{ opacity: 0, y: -6, scale: 0.98 }}
          transition={{ duration: 0.18, ease: EASE_OUT }}
          role="status"
          aria-live="polite"
          className="mx-auto mb-5 w-full max-w-2xl rounded-2xl border border-[var(--line-strong)] bg-[var(--surface)] px-4 py-3.5"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex min-w-0 items-center gap-2.5">
              <span className="h-2 w-2 shrink-0 rounded-full bg-[var(--ink)] animate-pulse" />
              <div className="min-w-0">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="truncate text-[13.5px] font-semibold text-[var(--ink)]">
                    {bootTargetName}
                  </span>
                  {bootTargetQuant && (
                    <span className="rounded border border-[var(--line-strong)] px-1.5 py-0.5 mono text-[11px] text-[var(--ink)]">
                      {bootTargetQuant}
                    </span>
                  )}
                </div>
                <div className="mt-0.5 text-[12px] text-[var(--muted)]">{bootStrategy}</div>
              </div>
            </div>

            <div className="flex shrink-0 items-center gap-2.5">
              <span className="mono text-[12px] text-[var(--muted)] tabular">
                {bootElapsedSec.toFixed(1)} s
              </span>
              <button
                type="button"
                onClick={() => void onCancelLoad()}
                className="anm-btn anm-btn-sm"
              >
                <X className="h-3.5 w-3.5" strokeWidth={1.75} />
                <span>Cancelar</span>
              </button>
            </div>
          </div>

          <div className="mt-3 h-1 w-full overflow-hidden rounded-full bg-[var(--inset)]">
            <div className="anm-indeterminate-bar h-full rounded-full bg-[var(--track-fill)]" />
          </div>

          <div
            className="mt-2 truncate mono text-[11.5px] text-[var(--subtle)]"
            title={latestBootLog}
          >
            {latestBootLog}
          </div>
        </motion.div>
      )}
    </AnimatePresence>
  );

  return (
    <div className="flex h-full min-h-0 flex-col">
      {/* Main calm operator stage with soft bottom fade mask above composer */}
      <div className="relative min-h-0 flex-1 overflow-hidden">
        <div className="h-full overflow-y-auto px-6 pt-6 pb-10 sm:px-12">
          {!hasConversation ? (
            <div className="mx-auto flex min-h-full max-w-2xl flex-col justify-center pb-6">
              {loadingBanner}

              <div className="flex flex-col items-center text-center">
                <DotSphere
                  active={running || isLocalReady || isModelStarting}
                  theme={theme}
                  size={78}
                />
                <button
                  type="button"
                  onClick={onOpenModelSwitcher}
                  className="mt-4 inline-flex items-center gap-2 rounded-full border border-[var(--line-strong)] bg-[var(--surface)]/85 px-3.5 py-1 text-[12px] font-medium text-[var(--ink)] cursor-pointer transition-[border-color,background-color,transform] duration-150 hover:border-[var(--ink)] active:scale-[0.97]"
                >
                  <span
                    className={`h-1.5 w-1.5 rounded-full ${
                      isModelStarting
                        ? 'bg-[var(--ink)] animate-pulse'
                        : running || isLocalReady
                          ? 'bg-[var(--ink)]'
                          : 'border border-[var(--muted)] bg-transparent'
                    }`}
                  />
                  <span>{statusLabel}</span>
                  <ChevronDown className="h-3 w-3 text-[var(--muted)]" strokeWidth={1.75} />
                </button>
              </div>

              <div className="mt-10 space-y-3.5 text-[14.5px] leading-[1.65] text-[var(--ink)]/92">
                <p className="m-0 max-w-[68ch]">
                  Workspace local conectado en{' '}
                  <span className="mono text-[13px] text-[var(--ink)]">
                    {workspaceDir.split(/[\\/]/).filter(Boolean).pop() || workspaceDir || 'workspace'}
                  </span>
                  . Detectados <span className="mono tabular">{modelCount}</span> archivos GGUF (
                  <span className="mono tabular">{moeCount}</span> MoE compatibles con ANM-v11) y{' '}
                  <span className="mono tabular">{enabledToolCount}</span> herramientas de plugins
                  listas para operar.
                </p>

                <div className="flex flex-wrap items-center gap-x-5 gap-y-2 pt-1 text-[13px] text-[var(--muted)]">
                  <button
                    type="button"
                    onClick={onOpenModelSwitcher}
                    className="inline-flex items-center gap-1.5 cursor-pointer border-0 bg-transparent p-0 text-[13px] text-[var(--muted)] hover:text-[var(--ink)]"
                  >
                    <span className="h-1.5 w-1.5 rounded-full bg-[var(--subtle)]" />
                    <span>Cambiar modelo local o API externa</span>
                    <ChevronRight className="h-3.5 w-3.5" strokeWidth={1.75} />
                  </button>

                  <button
                    type="button"
                    onClick={onOpenFiles}
                    className="inline-flex items-center gap-1.5 cursor-pointer border-0 bg-transparent p-0 text-[13px] text-[var(--muted)] hover:text-[var(--ink)]"
                  >
                    <span className="h-1.5 w-1.5 rounded-full bg-[var(--subtle)]" />
                    <span>Explorar archivos</span>
                    <ChevronRight className="h-3.5 w-3.5" strokeWidth={1.75} />
                  </button>
                </div>

                <div className="flex flex-wrap gap-2 pt-4">
                  <button
                    type="button"
                    disabled={running}
                    onClick={() => void handleQuickTool('fs_list', { subpath: '' }, 'fs_list')}
                    className="anm-btn anm-btn-sm anm-btn-ghost"
                  >
                    Listar workspace
                  </button>
                  <button
                    type="button"
                    disabled={running}
                    onClick={() =>
                      void handleQuickTool('anm_probe_hardware', {}, 'anm_probe_hardware')
                    }
                    className="anm-btn anm-btn-sm anm-btn-ghost"
                  >
                    Perfilar GPU/RAM
                  </button>
                  <button
                    type="button"
                    disabled={running}
                    onClick={() => void handleQuickTool('anm_scan_models', {}, 'anm_scan_models')}
                    className="anm-btn anm-btn-sm anm-btn-ghost"
                  >
                    Auditar GGUFs
                  </button>
                </div>
              </div>
            </div>
          ) : (
            <div className="mx-auto max-w-2xl space-y-6 pb-8">
              {loadingBanner}

              {/* Compact live sphere header during active session */}
              <div className="flex items-center justify-between gap-3 border-b border-[var(--line)] pb-4">
                <div className="flex min-w-0 items-center gap-3">
                  <DotSphere
                    active={running || isLocalReady || isModelStarting}
                    theme={theme}
                    size={34}
                  />
                  <div className="min-w-0">
                    <div className="text-[13px] font-medium text-[var(--ink)] truncate">
                      {session?.meta.title}
                    </div>
                    <div className="mono text-[12px] text-[var(--subtle)] tabular truncate">
                      {statusLabel}
                    </div>
                  </div>
                </div>
              </div>

              {steps.map((step) => {
                if (step.kind === 'user') {
                  return (
                    <div key={step.seq} className="flex justify-end">
                      <div className="max-w-[82%] rounded-2xl bg-[var(--surface-2)] px-4 py-3 text-[14px] leading-relaxed text-[var(--ink)] whitespace-pre-wrap">
                        {step.content}
                      </div>
                    </div>
                  );
                }

                if (step.kind === 'reasoning') {
                  return (
                    <details
                      key={step.seq}
                      className="border-l border-[var(--line-strong)] pl-3.5 text-[12.5px] text-[var(--muted)]"
                    >
                      <summary className="cursor-pointer font-medium text-[var(--ink)]">
                        {step.title}
                        {step.duration_ms ? ` · ${step.duration_ms} ms` : ''}
                      </summary>
                      <pre className="mt-2 m-0 whitespace-pre-wrap mono text-[12px] leading-relaxed">
                        {step.content}
                      </pre>
                    </details>
                  );
                }

                if (step.kind === 'tool_call' || step.kind === 'tool_result') {
                  return (
                    <details
                      key={step.seq}
                      open={step.kind === 'tool_result'}
                      className="anm-dock-well px-4 py-3 text-[12.5px]"
                    >
                      <summary className="flex cursor-pointer items-center justify-between gap-2 font-medium text-[var(--ink)]">
                        <span className="flex items-center gap-2">
                          <Terminal className="h-3.5 w-3.5 opacity-75" strokeWidth={1.75} />
                          <span>{step.title}</span>
                        </span>
                        <span className="mono text-[12px] text-[var(--subtle)] tabular">
                          #{step.seq}
                          {step.duration_ms != null ? ` · ${step.duration_ms} ms` : ''}
                        </span>
                      </summary>
                      <pre className="mt-2.5 m-0 max-h-60 overflow-auto whitespace-pre-wrap mono text-[12px] leading-relaxed text-[var(--muted)]">
                        {step.content}
                      </pre>
                    </details>
                  );
                }

                return (
                  <div key={step.seq} className="space-y-2.5">
                    <MarkdownMessage content={step.content} />
                    <div className="flex items-center justify-between gap-2 pt-1 text-[12px] text-[var(--subtle)]">
                      <span className="mono tabular">
                        #{step.seq}
                        {step.decode_tps ? ` · ${step.decode_tps.toFixed(1)} tok/s` : ''}
                        {step.tokens ? ` · ${step.tokens} tok` : ''}
                      </span>
                      <button
                        type="button"
                        onClick={() => void onForkAt(step.seq)}
                        className="inline-flex items-center gap-1 cursor-pointer border-0 bg-transparent text-[12px] text-[var(--muted)] hover:text-[var(--ink)]"
                      >
                        <GitFork className="h-3 w-3" strokeWidth={1.75} />
                        <span>Bifurcar</span>
                      </button>
                    </div>
                  </div>
                );
              })}

              {/* Optimistic User Bubble + Real-Time Streaming Activity */}
              {pendingUserText && (
                <div className="space-y-4">
                  <div className="flex justify-end">
                    <div className="max-w-[82%] rounded-2xl bg-[var(--surface-2)] px-4 py-3 text-[14px] leading-relaxed text-[var(--ink)] whitespace-pre-wrap">
                      {pendingUserText}
                    </div>
                  </div>

                  <div className="flex items-center gap-2.5 text-[13px] text-[var(--muted)]">
                    <DotSphere active theme={theme} size={22} />
                    <span className="font-medium text-[var(--ink)]">{liveStatus}</span>
                    <span className="mono text-[12px] text-[var(--subtle)] tabular">
                      {elapsedSec.toFixed(1)}s
                    </span>
                  </div>

                  {liveReasoning && (
                    <details
                      open
                      className="border-l border-[var(--line-strong)] pl-3.5 text-[12.5px] text-[var(--muted)]"
                    >
                      <summary className="cursor-pointer font-medium text-[var(--ink)]">
                        Razonamiento en vivo
                      </summary>
                      <pre className="mt-2 m-0 max-h-48 overflow-auto whitespace-pre-wrap mono text-[12px] leading-relaxed">
                        {liveReasoning}
                      </pre>
                    </details>
                  )}

                  {liveTools.map((ts, idx) => (
                    <details
                      key={`lt_${idx}`}
                      open={ts.kind === 'tool_result'}
                      className="anm-dock-well px-4 py-3 text-[12.5px]"
                    >
                      <summary className="flex cursor-pointer items-center justify-between gap-2 font-medium text-[var(--ink)]">
                        <span className="flex items-center gap-2">
                          <Terminal className="h-3.5 w-3.5 opacity-75" strokeWidth={1.75} />
                          <span>{ts.title}</span>
                        </span>
                        {ts.duration_ms != null && (
                          <span className="mono text-[12px] text-[var(--subtle)] tabular">
                            {ts.duration_ms} ms
                          </span>
                        )}
                      </summary>
                      <pre className="mt-2 m-0 max-h-48 overflow-auto whitespace-pre-wrap mono text-[12px] text-[var(--muted)]">
                        {ts.content}
                      </pre>
                    </details>
                  ))}

                  {liveContent && <MarkdownMessage content={liveContent} />}
                </div>
              )}

              <div ref={endRef} />
            </div>
          )}
        </div>

        {/* Soft gradient fade mask directly above composer so scrolled text never hard-clips */}
        <div
          aria-hidden="true"
          className="pointer-events-none absolute inset-x-0 bottom-0 h-10 bg-gradient-to-t from-[var(--canvas)] via-[var(--canvas)]/80 to-transparent"
        />
      </div>

      {/* Floating Rounded Composer */}
      <div className="px-6 pb-5 pt-1 sm:px-12">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            void handleSubmit();
          }}
          className="anm-composer mx-auto max-w-2xl px-4 py-3"
        >
          <textarea
            rows={2}
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                void handleSubmit();
              }
            }}
            disabled={running}
            placeholder={
              canRunAgent
                ? 'Describe una tarea autónoma para el agente…'
                : 'Standby (0% GPU) — elige un modelo abajo o usa las acciones rápidas…'
            }
            aria-label="Instrucción del agente"
            className="w-full resize-none border-0 bg-transparent text-[14px] leading-relaxed text-[var(--ink)] outline-none placeholder:text-[var(--subtle)]"
          />

          <div className="mt-2 flex items-center justify-between gap-2">
            <div className="flex min-w-0 items-center gap-1.5">
              <button
                type="button"
                onClick={onOpenModelSwitcher}
                disabled={running}
                aria-label="Cambiar modelo activo"
                className="inline-flex max-w-[240px] min-h-[30px] items-center gap-1.5 rounded-lg border border-transparent bg-transparent px-2 text-[12.5px] font-medium text-[var(--ink)] hover:bg-[var(--pill-bg)] active:scale-[0.97] transition-[background-color,transform] duration-150 cursor-pointer disabled:opacity-50"
              >
                <span
                  className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                    isModelStarting
                      ? 'bg-[var(--ink)] animate-pulse'
                      : isLocalReady || isExternalConfigured
                        ? 'bg-[var(--ink)]'
                        : 'border border-[var(--muted)] bg-transparent'
                  }`}
                />
                <span className="truncate">{composerModelLabel}</span>
                <ChevronDown className="h-3.5 w-3.5 shrink-0 opacity-65" strokeWidth={1.75} />
              </button>

              <span className="h-3.5 w-px shrink-0 bg-[var(--line-strong)]" aria-hidden="true" />

              <DropdownMenu
                value={isModelStarting ? (loadingModel?.mode ?? selectedMode) : effectiveMode}
                options={FIDELITY_OPTIONS}
                onChange={onSelectMode}
                disabled={running || isModelStarting}
                direction="up"
                compact
                ariaLabel="Modo de fidelidad ANM"
              />
            </div>

            <div className="flex shrink-0 items-center gap-2.5">
              <span className="hidden mono text-[11.5px] text-[var(--subtle)] md:inline">
                Ctrl+K
              </span>
              {running ? (
                <button
                  type="button"
                  onClick={handleStop}
                  aria-label="Detener generación"
                  className="flex h-8 w-8 items-center justify-center rounded-lg border-0 bg-[var(--cta-bg)] text-[var(--cta-fg)] transition-transform duration-150 active:scale-[0.95] cursor-pointer"
                >
                  <Square className="h-3.5 w-3.5 fill-current" strokeWidth={1.75} />
                </button>
              ) : (
                <button
                  type="submit"
                  disabled={!prompt.trim() || isModelStarting}
                  aria-label="Enviar instrucción"
                  className="flex h-8 w-8 items-center justify-center rounded-lg border-0 bg-[var(--pill-active-bg)] text-[var(--pill-active-ink)] transition-[transform,opacity,background-color] duration-150 hover:bg-[var(--cta-bg)] hover:text-[var(--cta-fg)] active:scale-[0.95] disabled:opacity-35 cursor-pointer disabled:cursor-not-allowed"
                >
                  <ArrowUp className="h-4 w-4" strokeWidth={1.75} />
                </button>
              )}
            </div>
          </div>
        </form>
      </div>
    </div>
  );
}
