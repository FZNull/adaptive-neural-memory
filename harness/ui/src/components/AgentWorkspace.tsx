import { useEffect, useMemo, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import {
  Cpu,
  FolderOpen,
  HardDrive,
  PanelLeft,
  PanelRight,
  X,
} from 'lucide-react';
import { toast } from 'sonner';
import {
  api,
  type PluginDescriptor,
  type ProviderConfig,
  type RuntimeSnapshot,
  type SessionDetail,
  type ThinkingMode,
  type ToolsMode,
  type TrajectoryStep,
} from '../lib/api';
import { FIDELITY_META, type FidelityMode } from '../lib/formatters';
import { DitherSigil } from './DitherSigil';
import { type DropdownOption } from './DropdownMenu';
import { MarkdownMessage } from './MarkdownMessage';
import { ConversationThread } from './ai/ConversationThread';
import { ReasoningAccordion } from './ai/ReasoningAccordion';
import {
  ToolExecutionGroup,
  pairToolSteps,
  type PairedToolExecution,
} from './ai/ToolExecutionRow';
import { MessageActions } from './ai/MessageActions';
import { PromptComposer, type SlashAction } from './ai/PromptComposer';
import { WaveformOrb } from './ai/WaveformOrb';

const FIDELITY_OPTIONS_MOE: DropdownOption<FidelityMode>[] = [
  {
    value: 'precision',
    label: 'Precisión',
    badge: FIDELITY_META.precision.badge,
    hint: 'Top-K exacto + HotSet · Batch AutoQ2K+N3 en NVMe',
  },
  {
    value: 'balanced',
    label: 'Equilibrado',
    badge: FIDELITY_META.balanced.badge,
    hint: 'Batch AutoQ2K+N3 (-ub 8 + Prefetch) / Top1Miss≤2',
  },
  {
    value: 'fast',
    label: 'Rápido',
    badge: FIDELITY_META.fast.badge,
    hint: 'Batch AutoQ2K+N3 Max (1 pasada) / Dual+Surg 0.75',
  },
  {
    value: 'turbo',
    label: 'Turbo',
    badge: FIDELITY_META.turbo.badge,
    hint: 'SpecGate v1 rápido para prosa y borradores',
  },
];

const FIDELITY_OPTIONS_PAGEKV: DropdownOption<FidelityMode>[] = [
  {
    value: 'precision',
    label: 'Precisión',
    badge: '4096 KV',
    hint: 'ANM-PageKV v3 · 4096 tok activos (1024 rec) + SuffixSpec',
  },
  {
    value: 'balanced',
    label: 'Equilibrado',
    badge: '4096 KV',
    hint: 'ANM-PageKV v3 · 4096 tok activos (1024 rec) · Recomendado',
  },
  {
    value: 'fast',
    label: 'Rápido',
    badge: '2048 KV',
    hint: 'ANM-PageKV v3 · 2048 tok activos (512 rec) · menor latencia',
  },
  {
    value: 'turbo',
    label: 'Turbo',
    badge: '2048 KV',
    hint: 'ANM-PageKV v3 · 2048 tok activos (512 rec) + SuffixSpec',
  },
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
  plugins: PluginDescriptor[];
  theme: 'dark' | 'light';
  selectedMode: FidelityMode;
  selectedCtxSize: number;
  loadingModel: LoadingModelInfo | null;
  modelCount: number;
  moeCount: number;
  sidebarCollapsed: boolean;
  rightDockOpen: boolean;
  onToggleSidebar: () => void;
  onToggleRightDock: () => void;
  onOpenContextInspector: () => void;
  onTogglePlugin: (plugin: PluginDescriptor) => Promise<void>;
  onSelectMode: (mode: FidelityMode) => void;
  onSelectCtxSize: (ctx: number) => void;
  onSessionUpdated: (detail: SessionDetail) => void;
  onForkAt: (seq: number) => Promise<void>;
  onOpenModelSwitcher: () => void;
  onCancelLoad: () => Promise<void>;
  onOpenFiles: () => void;
}

type TimelineItem =
  | { kind: 'user'; step: TrajectoryStep }
  | { kind: 'reasoning'; step: TrajectoryStep }
  | { kind: 'tools'; key: string; executions: PairedToolExecution[] }
  | { kind: 'assistant'; step: TrajectoryStep; precedingUserText: string | null };

function buildTimeline(steps: TrajectoryStep[]): TimelineItem[] {
  const items: TimelineItem[] = [];
  let lastUserText: string | null = null;
  let i = 0;
  while (i < steps.length) {
    const s = steps[i];
    if (s.kind === 'user') {
      lastUserText = s.content;
      items.push({ kind: 'user', step: s });
      i += 1;
      continue;
    }
    if (s.kind === 'reasoning') {
      items.push({ kind: 'reasoning', step: s });
      i += 1;
      continue;
    }
    if (s.kind === 'tool_call' || s.kind === 'tool_result') {
      const bucket: TrajectoryStep[] = [];
      const startSeq = s.seq;
      while (
        i < steps.length &&
        (steps[i].kind === 'tool_call' || steps[i].kind === 'tool_result')
      ) {
        bucket.push(steps[i]);
        i += 1;
      }
      items.push({
        kind: 'tools',
        key: `tools_${startSeq}_${bucket.length}`,
        executions: pairToolSteps(bucket, false),
      });
      continue;
    }
    items.push({ kind: 'assistant', step: s, precedingUserText: lastUserText });
    i += 1;
  }
  return items;
}

function AnmAvatar() {
  return (
    <span
      aria-hidden="true"
      className="mt-0.5 flex h-6 w-6 shrink-0 items-center justify-center rounded-[6px] bg-[var(--cta-bg)] mono text-[9.5px] font-bold tracking-[-0.04em] text-[var(--cta-fg)] select-none"
    >
      ANM
    </span>
  );
}

export function AgentWorkspace({
  session,
  workspaceDir,
  runtime,
  provider,
  plugins,
  theme,
  selectedMode,
  selectedCtxSize,
  loadingModel,
  modelCount,
  moeCount,
  sidebarCollapsed,
  rightDockOpen,
  onToggleSidebar,
  onToggleRightDock,
  onOpenContextInspector,
  onTogglePlugin,
  onSelectMode,
  onSelectCtxSize,
  onSessionUpdated,
  onForkAt,
  onOpenModelSwitcher,
  onCancelLoad,
  onOpenFiles,
}: AgentWorkspaceProps) {
  const [prompt, setPrompt] = useState('');
  const [thinkingMode, setThinkingMode] = useState<ThinkingMode>('auto');
  const [toolsMode, setToolsMode] = useState<ToolsMode>('auto');
  const [running, setRunning] = useState(false);
  const [liveStatus, setLiveStatus] = useState('Pensando…');
  const [pendingUserText, setPendingUserText] = useState<string | null>(null);
  const [liveReasoning, setLiveReasoning] = useState('');
  const [liveContent, setLiveContent] = useState('');
  const [liveTools, setLiveTools] = useState<TrajectoryStep[]>([]);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [bootElapsedSec, setBootElapsedSec] = useState(0);

  const abortRef = useRef<AbortController | null>(null);

  const isLocalReady = runtime?.phase === 'ready';
  const isModelStarting = loadingModel !== null || runtime?.phase === 'starting';
  const isExternalConfigured =
    provider?.kind === 'external_open_ai' &&
    Boolean(provider.base_url.trim()) &&
    Boolean(provider.model.trim());
  const canRunAgent = (isLocalReady && !isModelStarting) || isExternalConfigured;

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

  const submitPromptText = async (rawText: string) => {
    const text = rawText.trim();
    if (!text || running || !session) return;
    if (isModelStarting) {
      toast('El modelo está cargando en GPU; espera unos segundos.');
      return;
    }
    if (!canRunAgent) {
      toast.error('Standby (0% GPU): elige un modelo local o configura una API externa.');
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

    const ctrl = new AbortController();
    abortRef.current = ctrl;

    try {
      await api.streamAgentTurn(
        session.meta.id,
        text,
        {
          temperature: 0.2,
          max_tokens: 4096,
          thinking_mode: thinkingMode,
          tools_mode: toolsMode,
          signal: ctrl.signal,
        },
        {
          onStatus: (label) => setLiveStatus(label),
          onReasoningDelta: (chunk) => {
            setLiveStatus('Razonando…');
            setLiveReasoning((prev) => prev + chunk);
          },
          onContentDelta: (chunk) => {
            setLiveStatus('Generando respuesta…');
            setLiveContent((prev) => prev + chunk);
          },
          onToolStep: (step) => setLiveTools((prev) => [...prev, step]),
          onDone: (updatedSession) => {
            resetLiveState();
            onSessionUpdated(updatedSession);
          },
          onError: (message) => toast.error(message),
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
    } catch (e) {
      toast.error(e instanceof Error ? e.message : 'Error ejecutando herramienta');
    } finally {
      resetLiveState();
      setRunning(false);
    }
  };

  const steps = session?.steps ?? [];
  const timeline = useMemo(() => buildTimeline(steps), [steps]);
  const livePairedTools = useMemo(() => pairToolSteps(liveTools, running), [liveTools, running]);
  const hasConversation = steps.length > 0 || pendingUserText !== null;

  const usedTokensEst = useMemo(
    () =>
      steps.reduce((acc, s) => acc + (s.tokens ?? Math.ceil(s.content.length / 4)), 0) +
      Math.ceil((liveReasoning.length + liveContent.length) / 4),
    [steps, liveReasoning, liveContent],
  );

  const effectiveMode: FidelityMode =
    isLocalReady && runtime?.active_plan ? runtime.active_plan.fidelity_mode : selectedMode;
  const activeCtxSize =
    isLocalReady && runtime?.active_plan ? runtime.active_plan.ctx_size : selectedCtxSize;
  const maxCtxSize = Math.min(1_048_576, runtime?.active_model?.context_length ?? 1_048_576);

  const bootTargetName =
    loadingModel?.displayName ?? runtime?.active_model?.display_name ?? 'Modelo GGUF';
  const bootTargetQuant =
    loadingModel?.quantLabel ?? runtime?.active_model?.quant_label ?? '';
  const bootStrategy =
    runtime?.active_plan?.strategy_name ??
    `ANM · ${FIDELITY_META[loadingModel?.mode ?? selectedMode].label}`;
  const progressLine = runtime?.telemetry?.progress_line ?? null;
  const progressPctMatch = progressLine?.match(/\((\d{1,3})%\)/);
  const determinateBootPct = progressPctMatch
    ? Math.min(100, Math.max(0, Number(progressPctMatch[1])))
    : null;
  const latestBootLog =
    progressLine ??
    [...(runtime?.recent_logs ?? [])].reverse().find((line) => line.trim().length > 0) ??
    'Inicializando llama-server y reservando caché VRAM…';

  const composerModelLabel = isModelStarting
    ? `Cargando ${bootTargetName}…`
    : provider?.kind === 'external_open_ai'
      ? `API · ${provider.model || 'Externa'}`
      : isLocalReady && runtime?.active_model
        ? `${runtime.active_model.display_name} (${runtime.active_model.quant_label})`
        : 'Elegir modelo';

  const lastAssistantStep = [...steps].reverse().find((s) => s.kind === 'assistant');
  const hudDecodeTps =
    runtime?.telemetry.last_decode_tps ?? lastAssistantStep?.decode_tps ?? null;
  const hudPromptTps = runtime?.telemetry.last_prompt_tps ?? null;
  const activeSpecMode = runtime?.active_plan?.speculation?.mode ?? null;

  const rawWorkspaceSlug = workspaceDir.split(/[\\/]/).filter(Boolean).pop() || '';
  const workspaceSlug = !rawWorkspaceSlug || rawWorkspaceSlug === '.' ? 'hipo' : rawWorkspaceSlug;

  const slashActions: SlashAction[] = [
    {
      command: 'hardware',
      label: 'Perfilar hardware',
      description: 'Medir VRAM libre, RAM y ancho de banda PCIe/NVMe',
      icon: 'hardware',
      run: () => void handleQuickTool('anm_probe_hardware', {}, 'anm_probe_hardware'),
    },
    {
      command: 'models',
      label: 'Model Studio',
      description: 'Abrir selector de modelos locales y API',
      icon: 'models',
      run: () => onOpenModelSwitcher(),
    },
    {
      command: 'scan',
      label: 'Auditar GGUFs',
      description: 'Inspeccionar arquitectura, tokenizer y soporte ANM',
      icon: 'models',
      run: () => void handleQuickTool('anm_scan_models', {}, 'anm_scan_models'),
    },
    {
      command: 'files',
      label: 'Explorar archivos',
      description: 'Abrir el árbol de archivos del workspace',
      icon: 'files',
      run: () => onOpenFiles(),
    },
    {
      command: 'workspace',
      label: 'Listar workspace',
      description: 'Ejecutar fs_list sobre la raíz del proyecto',
      icon: 'workspace',
      run: () => void handleQuickTool('fs_list', { subpath: '' }, 'fs_list'),
    },
  ];

  const loadingBanner = (
    <AnimatePresence>
      {isModelStarting && (
        <motion.div
          key="anm-loading-banner"
          initial={{ opacity: 0, y: -8, scale: 0.98 }}
          animate={{ opacity: 1, y: 0, scale: 1 }}
          exit={{ opacity: 0, y: -6, scale: 0.98 }}
          transition={{ duration: 0.16, ease: EASE_OUT }}
          role="status"
          aria-live="polite"
          className="mx-auto mb-5 w-full max-w-[780px] rounded-xl border border-[var(--line-strong)] bg-[var(--surface)] px-4 py-3"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex min-w-0 items-center gap-3">
              <WaveformOrb active className="text-[var(--ink)]" />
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

          <div className="mt-2.5 h-1 w-full overflow-hidden rounded-full bg-[var(--inset)]">
            {determinateBootPct !== null ? (
              <motion.div
                className="h-full rounded-full bg-[var(--track-fill)]"
                initial={false}
                animate={{ width: `${determinateBootPct}%` }}
                transition={{ duration: 0.2, ease: EASE_OUT }}
              />
            ) : (
              <div className="anm-indeterminate-bar h-full rounded-full bg-[var(--track-fill)]" />
            )}
          </div>

          <div className="mt-1.5 truncate mono text-[11px] text-[var(--subtle)]" title={latestBootLog}>
            {latestBootLog}
          </div>
        </motion.div>
      )}
    </AnimatePresence>
  );

  const composerEl = (
    <PromptComposer
      value={prompt}
      onChange={setPrompt}
      onSubmit={() => void submitPromptText(prompt)}
      onStop={handleStop}
      running={running}
      isModelStarting={isModelStarting}
      isModelReady={isLocalReady || isExternalConfigured}
      canRunAgent={canRunAgent}
      composerModelLabel={composerModelLabel}
      activeCtxSize={activeCtxSize}
      maxCtxSize={maxCtxSize}
      usedTokensEst={usedTokensEst}
      effectiveMode={isModelStarting ? (loadingModel?.mode ?? selectedMode) : effectiveMode}
      fidelityOptions={
        isLocalReady && runtime?.active_model && !runtime.active_model.anm_capable && runtime.active_plan?.anm_active
          ? FIDELITY_OPTIONS_PAGEKV
          : FIDELITY_OPTIONS_MOE
      }
      thinkingMode={thinkingMode}
      toolsMode={toolsMode}
      plugins={plugins}
      onTogglePlugin={onTogglePlugin}
      onSelectMode={onSelectMode}
      onSelectCtxSize={onSelectCtxSize}
      onChangeThinkingMode={setThinkingMode}
      onChangeToolsMode={setToolsMode}
      onOpenModelSwitcher={onOpenModelSwitcher}
      onOpenFiles={onOpenFiles}
      onOpenContextInspector={onOpenContextInspector}
      slashActions={slashActions}
    />
  );

  return (
    <div className={`flex h-full min-h-0 flex-col ${!hasConversation ? 'anm-halftone-bg' : 'bg-[var(--canvas)]'}`}>
      {/* Single 52px Chat Header with Live Telemetry HUD (LocalMaxxer layout, pure monochrome) */}
      <div className="flex h-[52px] shrink-0 items-center justify-between gap-4 border-b border-[var(--line)] bg-[var(--canvas)] px-4 sm:px-5">
        <div className="flex min-w-0 items-center gap-2.5">
          {sidebarCollapsed && (
            <button
              type="button"
              onClick={onToggleSidebar}
              aria-label="Mostrar barra lateral"
              title="Mostrar barra lateral"
              className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border-0 bg-transparent text-[var(--muted)] hover:bg-[var(--surface-2)] hover:text-[var(--ink)] cursor-pointer"
            >
              <PanelLeft className="h-4 w-4" strokeWidth={1.75} />
            </button>
          )}
          <h2 className="m-0 truncate text-[14.5px] font-semibold tracking-[-0.015em] text-[var(--ink)]">
            {hasConversation ? (session?.meta.title ?? 'Sesión activa') : workspaceSlug}
          </h2>
          {activeSpecMode && activeSpecMode !== 'off' && isLocalReady && (
            <span className="hidden md:inline-flex items-center rounded border border-[var(--line-strong)] bg-[var(--surface)] px-1.5 py-0.5 mono text-[10.5px] text-[var(--muted)]">
              spec:{activeSpecMode}
            </span>
          )}
        </div>

        {/* Live Telemetry HUD (Prefill · Decode tok/s · Side Panel Toggle) */}
        <div className="flex shrink-0 items-center gap-5">
          <div className="hidden sm:flex items-center gap-5">
            <div className="flex flex-col">
              <span className="text-[11px] leading-tight text-[var(--subtle)]">Prefill</span>
              <span className="mono text-[13px] font-semibold leading-tight text-[var(--ink)] tabular">
                {hudPromptTps != null ? `${Math.round(hudPromptTps)} tok/s` : '—'}
              </span>
            </div>
            <div className="flex flex-col">
              <span className="text-[11px] leading-tight text-[var(--subtle)]">Velocidad</span>
              <span className="mono text-[13px] font-semibold leading-tight text-[var(--ink)] tabular">
                {hudDecodeTps != null ? `${hudDecodeTps.toFixed(1)} tok/s` : '—'}
              </span>
            </div>
          </div>

          <button
            type="button"
            onClick={onToggleRightDock}
            aria-label={rightDockOpen ? 'Ocultar panel lateral' : 'Mostrar panel lateral'}
            title="Panel de Contexto, Terminal y Tareas (Ctrl+.)"
            className={`flex h-8 w-8 items-center justify-center rounded-lg border transition-colors cursor-pointer ${
              rightDockOpen
                ? 'border-[var(--line-strong)] bg-[var(--surface-2)] text-[var(--ink)]'
                : 'border-transparent bg-transparent text-[var(--muted)] hover:bg-[var(--surface-2)] hover:text-[var(--ink)]'
            }`}
          >
            <PanelRight className="h-4 w-4" strokeWidth={1.75} />
          </button>
        </div>
      </div>

      {/* Main Scrollable Thread or Clean Halftone Empty Opening */}
      <ConversationThread centered={!hasConversation}>
        {!hasConversation ? (
          <div className="w-full py-6">
            {loadingBanner}

            <div className="flex flex-col items-center text-center">
              <DitherSigil
                active={running || isLocalReady || isModelStarting}
                theme={theme}
                size={112}
              />

              <h1 className="mt-5 mb-0 text-[28px] sm:text-[30px] font-semibold tracking-[-0.03em] text-[var(--ink)]">
                ¿En qué trabajamos hoy?
              </h1>

              <p className="mt-2 mb-0 max-w-[52ch] text-balance text-[13.5px] leading-relaxed text-[var(--muted)]">
                Motor C++/CUDA local en{' '}
                <span className="mono text-[12.5px] text-[var(--ink)]">{workspaceSlug}</span> ·{' '}
                <span className="mono tabular text-[var(--ink)]">{modelCount}</span>{' '}
                {modelCount === 1 ? 'GGUF local' : 'GGUF locales'} (
                <span className="mono tabular text-[var(--ink)]">{moeCount}</span> MoE)
              </p>
            </div>

            <div className="mt-8">{composerEl}</div>

            <div className="mt-5 flex flex-wrap items-center justify-center gap-2">
              <button
                type="button"
                disabled={running}
                onClick={() =>
                  void handleQuickTool('anm_probe_hardware', {}, 'anm_probe_hardware')
                }
                className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-[var(--line)] bg-[var(--surface)]/80 px-3 text-[12px] text-[var(--muted)] hover:border-[var(--line-strong)] hover:text-[var(--ink)] active:scale-[0.97] transition-[border-color,color,transform] duration-140 cursor-pointer disabled:opacity-40"
              >
                <Cpu className="h-3.5 w-3.5 opacity-75" strokeWidth={1.75} />
                <span>Perfilar GPU y RAM</span>
              </button>

              <button
                type="button"
                disabled={running}
                onClick={() => void handleQuickTool('anm_scan_models', {}, 'anm_scan_models')}
                className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-[var(--line)] bg-[var(--surface)]/80 px-3 text-[12px] text-[var(--muted)] hover:border-[var(--line-strong)] hover:text-[var(--ink)] active:scale-[0.97] transition-[border-color,color,transform] duration-140 cursor-pointer disabled:opacity-40"
              >
                <HardDrive className="h-3.5 w-3.5 opacity-75" strokeWidth={1.75} />
                <span>Auditar GGUFs</span>
              </button>

              <button
                type="button"
                disabled={running}
                onClick={onOpenFiles}
                className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-[var(--line)] bg-[var(--surface)]/80 px-3 text-[12px] text-[var(--muted)] hover:border-[var(--line-strong)] hover:text-[var(--ink)] active:scale-[0.97] transition-[border-color,color,transform] duration-140 cursor-pointer disabled:opacity-40"
              >
                <FolderOpen className="h-3.5 w-3.5 opacity-75" strokeWidth={1.75} />
                <span>Explorar archivos</span>
              </button>
            </div>
          </div>
        ) : (
          <div className="space-y-5 pb-4">
            {loadingBanner}

            {timeline.map((item) => {
              if (item.kind === 'user') {
                return (
                  <div key={`u_${item.step.seq}`} className="flex justify-end">
                    <div className="max-w-[78%] rounded-[12px] bg-[var(--surface-2)] px-4 py-2.5 text-[14.5px] leading-[1.6] text-[var(--ink)] whitespace-pre-wrap break-words">
                      {item.step.content}
                    </div>
                  </div>
                );
              }

              if (item.kind === 'reasoning') {
                return (
                  <div key={`r_${item.step.seq}`} className="flex items-start gap-3">
                    <span className="w-6 shrink-0" aria-hidden="true" />
                    <div className="min-w-0 flex-1">
                      <ReasoningAccordion
                        content={item.step.content}
                        title={item.step.title}
                        durationMs={item.step.duration_ms}
                        tokens={item.step.tokens}
                        isStreaming={false}
                        hasFinalContent={true}
                      />
                    </div>
                  </div>
                );
              }

              if (item.kind === 'tools') {
                return (
                  <div key={item.key} className="flex items-start gap-3">
                    <span className="w-6 shrink-0" aria-hidden="true" />
                    <div className="min-w-0 flex-1">
                      <ToolExecutionGroup executions={item.executions} />
                    </div>
                  </div>
                );
              }

              const isEmptyFallback = item.step.content.trim() === '(sin texto generado)';
              return (
                <div key={`a_${item.step.seq}`} className="group flex items-start gap-3">
                  <AnmAvatar />
                  <div className="min-w-0 flex-1">
                    {isEmptyFallback ? (
                      <div className="rounded-xl border border-[var(--line-strong)] bg-[var(--surface)] px-4 py-3 text-[13px] text-[var(--muted)]">
                        El modelo agotó el límite de tokens en el bloque de razonamiento sin emitir
                        respuesta final. Abre la traza arriba o cambia el nivel de pensamiento.
                      </div>
                    ) : (
                      <MarkdownMessage content={item.step.content} />
                    )}

                    <MessageActions
                      content={item.step.content}
                      seq={item.step.seq}
                      decodeTps={item.step.decode_tps}
                      tokens={item.step.tokens}
                      durationMs={item.step.duration_ms}
                      canRegenerate={Boolean(item.precedingUserText) && !running && canRunAgent}
                      onRegenerate={() => {
                        if (item.precedingUserText) {
                          void submitPromptText(item.precedingUserText);
                        }
                      }}
                      onFork={() => void onForkAt(item.step.seq)}
                    />
                  </div>
                </div>
              );
            })}

            {/* Optimistic live streaming reply */}
            {pendingUserText && (
              <div className="space-y-4">
                <div className="flex justify-end">
                  <div className="max-w-[78%] rounded-[12px] bg-[var(--surface-2)] px-4 py-2.5 text-[14.5px] leading-[1.6] text-[var(--ink)] whitespace-pre-wrap break-words">
                    {pendingUserText}
                  </div>
                </div>

                {liveReasoning && (
                  <div className="flex items-start gap-3">
                    <span className="w-6 shrink-0" aria-hidden="true" />
                    <div className="min-w-0 flex-1">
                      <ReasoningAccordion
                        content={liveReasoning}
                        isStreaming={running && !liveContent}
                        hasFinalContent={liveContent.length > 0}
                      />
                    </div>
                  </div>
                )}

                {livePairedTools.length > 0 && (
                  <div className="flex items-start gap-3">
                    <span className="w-6 shrink-0" aria-hidden="true" />
                    <div className="min-w-0 flex-1">
                      <ToolExecutionGroup executions={livePairedTools} defaultOpen={true} />
                    </div>
                  </div>
                )}

                <div className="flex items-start gap-3">
                  <AnmAvatar />
                  <div className="min-w-0 flex-1">
                    {liveContent ? (
                      <MarkdownMessage content={liveContent} />
                    ) : (
                      <div className="inline-flex items-center gap-2.5 py-1 text-[13px] text-[var(--muted)]">
                        <WaveformOrb active className="text-[var(--ink)]" />
                        <span className="font-medium text-[var(--ink)]">{liveStatus}</span>
                        <span className="mono text-[12px] text-[var(--subtle)] tabular">
                          {elapsedSec.toFixed(1)} s
                        </span>
                      </div>
                    )}
                  </div>
                </div>
              </div>
            )}
          </div>
        )}
      </ConversationThread>

      {/* Pinned bottom two-tier composer once chat is active */}
      {hasConversation && (
        <div className="shrink-0 bg-[var(--canvas)] px-4 pt-2 pb-4 sm:px-6">
          {composerEl}
        </div>
      )}
    </div>
  );
}
