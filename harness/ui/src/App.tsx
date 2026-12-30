import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { MotionConfig } from 'motion/react';
import {
  BarChart3,
  ChevronDown,
  Download,
  MessageSquare,
  Minus,
  Moon,
  PanelLeft,
  Plus,
  Power,
  Puzzle,
  Search,
  Settings,
  Square,
  Sun,
  Trash2,
  X,
} from 'lucide-react';
import { Toaster, toast } from 'sonner';
import {
  api,
  type BootstrapPayload,
  type DownloadJob,
  type GgufModelInfo,
  type PluginDescriptor,
  type ProviderConfig,
  type RuntimeSnapshot,
  type SavedModelProfile,
  type SessionDetail,
  type SessionMeta,
} from './lib/api';
import { FIDELITY_META, formatMibAsGib, type FidelityMode } from './lib/formatters';
import { AgentWorkspace, type LoadingModelInfo } from './components/AgentWorkspace';
import { ModelSwitcherSheet } from './components/ModelSwitcherSheet';
import { HfHubTab } from './components/HfHubTab';
import { PluginsCreatorTab } from './components/PluginsCreatorTab';
import { EvidenceTab } from './components/EvidenceTab';
import { RightOpsDock, type OpsDockTab } from './components/RightOpsDock';
import { CommandPalette } from './components/CommandPalette';
import { WorkspaceFilesDrawer } from './components/WorkspaceFilesDrawer';

type SurfaceId = 'agent' | 'hf' | 'plugins' | 'evidence';

const SIDEBAR_MODES: { id: SurfaceId; label: string; icon: typeof MessageSquare }[] = [
  { id: 'agent', label: 'Chat', icon: MessageSquare },
  { id: 'hf', label: 'Hub', icon: Download },
  { id: 'plugins', label: 'Plugins', icon: Puzzle },
  { id: 'evidence', label: 'Bench', icon: BarChart3 },
];

function isDesktopShell(): boolean {
  const meta = document.querySelector('meta[name="anm-desktop"]');
  return meta?.getAttribute('content') === '1';
}

function sendDesktopCmd(cmd: string) {
  const w = window as unknown as { ipc?: { postMessage: (msg: string) => void } };
  w.ipc?.postMessage(cmd);
}

function groupSessionsByDate(sessions: SessionMeta[]): { label: string; items: SessionMeta[] }[] {
  const now = new Date();
  const startToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  const startYesterday = startToday - 86_400_000;
  const startWeek = startToday - 7 * 86_400_000;

  const buckets: Record<string, SessionMeta[]> = {
    Hoy: [],
    Ayer: [],
    'Últimos 7 días': [],
    Anteriores: [],
  };

  for (const s of sessions) {
    const ts = s.updated_at_ms || s.created_at_ms || 0;
    if (ts >= startToday) buckets.Hoy.push(s);
    else if (ts >= startYesterday) buckets.Ayer.push(s);
    else if (ts >= startWeek) buckets['Últimos 7 días'].push(s);
    else buckets.Anteriores.push(s);
  }

  return (['Hoy', 'Ayer', 'Últimos 7 días', 'Anteriores'] as const)
    .map((label) => ({ label, items: buckets[label] }))
    .filter((g) => g.items.length > 0);
}

export default function App() {
  const desktopMode = isDesktopShell();
  const [theme, setTheme] = useState<'dark' | 'light'>(() => {
    const saved = localStorage.getItem('anm-theme-v3');
    return saved === 'light' ? 'light' : 'dark';
  });
  const [data, setData] = useState<BootstrapPayload | null>(null);
  const [activeSurface, setActiveSurface] = useState<SurfaceId>('agent');
  const [activeSession, setActiveSession] = useState<SessionDetail | null>(null);
  const [workspaceDir, setWorkspaceDir] = useState('');
  const [selectedMode, setSelectedMode] = useState<FidelityMode>('balanced');
  const [selectedCtxSize, setSelectedCtxSize] = useState<number>(16384);
  const [loadingModel, setLoadingModel] = useState<LoadingModelInfo | null>(null);
  const [switcherOpen, setSwitcherOpen] = useState(false);
  const [downloads, setDownloads] = useState<DownloadJob[]>([]);
  const [sidebarOpen, setSidebarOpen] = useState(() =>
    typeof window !== 'undefined' ? window.innerWidth >= 860 : true,
  );
  const [searchOpen, setSearchOpen] = useState(false);
  const [sessionQuery, setSessionQuery] = useState('');
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [rightDockOpen, setRightDockOpen] = useState(false);
  const [rightDockTab, setRightDockTab] = useState<OpsDockTab>('context');
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [filesOpen, setFilesOpen] = useState(false);
  const [terminalExpanded, setTerminalExpanded] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);

  const cancelRequestedRef = useRef(false);
  const prevCompletedCountRef = useRef(0);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem('anm-theme-v3', theme);
  }, [theme]);

  useEffect(() => {
    const onResize = () => {
      if (window.innerWidth < 768) {
        setSidebarOpen(false);
      }
    };
    window.addEventListener('resize', onResize);
    return () => window.removeEventListener('resize', onResize);
  }, []);

  // Global Ctrl+K (Command Palette), Ctrl+M (Model Studio), Ctrl+. (Right Operations Panel)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setPaletteOpen((v) => !v);
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'm') {
        e.preventDefault();
        setSwitcherOpen((v) => !v);
      } else if ((e.ctrlKey || e.metaKey) && e.key === '.') {
        e.preventDefault();
        setRightDockOpen((v) => !v);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  const selectSession = useCallback(async (id: string) => {
    try {
      const detail = await api.getSession(id);
      setActiveSession(detail);
      if (detail.meta.workspace_dir) {
        setWorkspaceDir(detail.meta.workspace_dir);
      }
    } catch (e) {
      toast.error(e instanceof Error ? e.message : 'Error cargando sesión');
    }
  }, []);

  const refreshModels = useCallback(async () => {
    const models = await api.listModels();
    setData((prev) => (prev ? { ...prev, models } : prev));
    return models;
  }, []);

  const refreshHardware = useCallback(async () => {
    try {
      const hardware = await api.refreshHardware();
      setData((prev) => (prev ? { ...prev, hardware } : prev));
    } catch {
      // ignore transient telemetry failure
    }
  }, []);

  const loadBootstrap = useCallback(async () => {
    try {
      const [payload, dlList] = await Promise.all([
        api.bootstrap(),
        api.hfDownloads().catch(() => [] as DownloadJob[]),
      ]);
      setData(payload);
      setDownloads(dlList);
      prevCompletedCountRef.current = dlList.filter((j) => j.state === 'completed').length;
      setWorkspaceDir(payload.default_workspace);
      if (payload.runtime.active_plan) {
        setSelectedMode(payload.runtime.active_plan.fidelity_mode);
        setSelectedCtxSize(payload.runtime.active_plan.ctx_size);
      }
      setLoadError(null);
      if (payload.sessions.length > 0) {
        const first = await api.getSession(payload.sessions[0].id);
        setActiveSession(first);
      }
    } catch (e) {
      setLoadError(
        e instanceof Error
          ? e.message
          : 'No se pudo conectar con el runtime local anm-harness.',
      );
    }
  }, []);

  useEffect(() => {
    void loadBootstrap();
  }, [loadBootstrap]);

  const isRuntimeStarting = loadingModel !== null || data?.runtime.phase === 'starting';
  useEffect(() => {
    if (!isRuntimeStarting) return;
    let alive = true;
    const poll = async () => {
      try {
        const snap = await api.runtimeStatus();
        if (!alive) return;
        setData((prev) => (prev ? { ...prev, runtime: snap } : prev));
        if (snap.active_plan) {
          setSelectedMode(snap.active_plan.fidelity_mode);
          setSelectedCtxSize(snap.active_plan.ctx_size);
        }
      } catch {
        // ignore transient poll error
      }
    };
    void poll();
    const id = window.setInterval(poll, 400);
    return () => {
      alive = false;
      window.clearInterval(id);
    };
  }, [isRuntimeStarting]);

  const hasActiveDownloads = downloads.some(
    (d) => d.state === 'downloading' || d.state === 'queued',
  );
  useEffect(() => {
    if (!hasActiveDownloads) return;
    let alive = true;
    const poll = async () => {
      try {
        const list = await api.hfDownloads();
        if (!alive) return;
        const completedCount = list.filter((j) => j.state === 'completed').length;
        if (completedCount > prevCompletedCountRef.current) {
          prevCompletedCountRef.current = completedCount;
          void refreshModels();
          void refreshHardware();
          toast.success('Descarga GGUF completada y lista en tu biblioteca.');
        }
        setDownloads(list);
      } catch {
        // ignore transient poll error
      }
    };
    const id = window.setInterval(poll, 700);
    return () => {
      alive = false;
      window.clearInterval(id);
    };
  }, [hasActiveDownloads, refreshModels, refreshHardware]);

  const refreshSessions = useCallback(async () => {
    const sessions = await api.listSessions();
    setData((prev) => (prev ? { ...prev, sessions } : prev));
  }, []);

  const refreshActiveSession = useCallback(async () => {
    if (!activeSession) return;
    const updated = await api.getSession(activeSession.meta.id);
    setActiveSession(updated);
    await refreshSessions();
  }, [activeSession, refreshSessions]);

  const handleNewSession = async () => {
    try {
      const created = await api.createSession(
        'Nueva sesión',
        workspaceDir || data?.default_workspace,
      );
      setActiveSession(created);
      setActiveSurface('agent');
      await refreshSessions();
    } catch (e) {
      toast.error(e instanceof Error ? e.message : 'No se pudo crear sesión');
    }
  };

  const handleDeleteSession = async (id: string, e: React.MouseEvent) => {
    e.stopPropagation();
    if (confirmDeleteId !== id) {
      setConfirmDeleteId(id);
      window.setTimeout(() => {
        setConfirmDeleteId((cur) => (cur === id ? null : cur));
      }, 3000);
      return;
    }
    setConfirmDeleteId(null);
    try {
      await api.deleteSession(id);
      const list = await api.listSessions();
      setData((prev) => (prev ? { ...prev, sessions: list } : prev));
      if (activeSession?.meta.id === id) {
        if (list.length > 0) {
          await selectSession(list[0].id);
        } else {
          await handleNewSession();
        }
      }
      toast('Sesión eliminada.');
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'Error eliminando sesión');
    }
  };

  const handleForkAt = async (seq: number) => {
    if (!activeSession) return;
    try {
      const forked = await api.forkSession(activeSession.meta.id, seq);
      setActiveSession(forked);
      setActiveSurface('agent');
      await refreshSessions();
      toast.success(`Bifurcada desde paso #${seq}.`);
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'Error bifurcando');
    }
  };

  const handleTogglePlugin = async (plugin: PluginDescriptor) => {
    try {
      const next = await api.togglePlugin(plugin.id, !plugin.enabled);
      setData((prev) => (prev ? { ...prev, plugins: next } : prev));
      toast.success(`${plugin.name} ${!plugin.enabled ? 'activado' : 'desactivado'}.`);
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'Error actualizando plugin');
    }
  };

  const handleSessionUpdated = (detail: SessionDetail) => {
    setActiveSession(detail);
    void refreshSessions();
  };

  const handleRuntimeChange = (runtime: RuntimeSnapshot) => {
    setData((prev) => (prev ? { ...prev, runtime } : prev));
    if (runtime.active_plan) {
      setSelectedMode(runtime.active_plan.fidelity_mode);
      setSelectedCtxSize(runtime.active_plan.ctx_size);
    }
  };

  const modelSupportsModes = (model: GgufModelInfo, ctxSize: number, anmActive?: boolean) =>
    model.anm_capable || Boolean(anmActive) || (model.model_kind === 'dense' && ctxSize >= 65536);

  const handleLoadModel = async (
    model: GgufModelInfo,
    mode: FidelityMode,
    ctxSize: number,
  ) => {
    if (loadingModel) return;
    const effectiveMode: FidelityMode = modelSupportsModes(model, ctxSize) ? mode : 'precision';
    cancelRequestedRef.current = false;
    setSelectedMode(effectiveMode);
    setSelectedCtxSize(ctxSize);
    setActiveSurface('agent');
    setLoadingModel({
      modelId: model.id,
      displayName: model.display_name,
      quantLabel: model.quant_label,
      mode: effectiveMode,
      ctxSize,
      startedAt: Date.now(),
    });

    try {
      const snap = await api.runtimeLoad(model.id, effectiveMode, ctxSize);
      handleRuntimeChange(snap);
      void refreshHardware();
      toast.success(
        `${model.display_name} listo en ${((snap.boot_ms ?? 0) / 1000).toFixed(1)} s.`,
      );
    } catch (e) {
      if (!cancelRequestedRef.current) {
        toast.error(e instanceof Error ? e.message : 'Error cargando modelo en GPU');
      }
      try {
        const snap = await api.runtimeStatus();
        handleRuntimeChange(snap);
      } catch {
        // ignore
      }
    } finally {
      cancelRequestedRef.current = false;
      setLoadingModel(null);
    }
  };

  const handleUnloadModel = async () => {
    const wasStarting = loadingModel !== null || data?.runtime.phase === 'starting';
    if (wasStarting) {
      cancelRequestedRef.current = true;
    }
    try {
      const snap = await api.runtimeUnload();
      setLoadingModel(null);
      handleRuntimeChange(snap);
      void refreshHardware();
      toast.success(
        wasStarting ? 'Carga cancelada · GPU liberada (0 MiB).' : 'GPU liberada (0 MiB VRAM).',
      );
    } catch (e) {
      toast.error(e instanceof Error ? e.message : 'Error liberando GPU');
    }
  };

  const handleSelectMode = async (nextMode: FidelityMode) => {
    if (loadingModel) return;
    const activeModel = data?.runtime.phase === 'ready' ? data.runtime.active_model : null;
    const activePlan = data?.runtime.phase === 'ready' ? data.runtime.active_plan : null;

    if (activeModel && activePlan) {
      if (!modelSupportsModes(activeModel, activePlan.ctx_size, activePlan.anm_active) && nextMode !== 'precision') {
        toast.error('Este modelo denso sin PageKV solo usa modo Precisión (CUDA exacto).');
        setSelectedMode('precision');
        return;
      }
      if (activePlan.fidelity_mode === nextMode) {
        setSelectedMode(nextMode);
        return;
      }
      await handleLoadModel(activeModel, nextMode, activePlan.ctx_size);
      return;
    }
    setSelectedMode(nextMode);
  };

  const handleSelectCtxSize = async (nextCtx: number) => {
    if (loadingModel) return;
    const activeModel = data?.runtime.phase === 'ready' ? data.runtime.active_model : null;
    const activePlan = data?.runtime.phase === 'ready' ? data.runtime.active_plan : null;
    setSelectedCtxSize(nextCtx);
    if (activeModel && activePlan && activePlan.ctx_size !== nextCtx) {
      await handleLoadModel(activeModel, activePlan.fidelity_mode, nextCtx);
    }
  };

  const handleStartDownload = async (
    repoId: string,
    filePath: string,
    shardPaths?: string[],
    totalBytes?: number,
  ) => {
    try {
      const job = await api.hfStartDownload(repoId, filePath, shardPaths, totalBytes);
      setDownloads((prev) => [job, ...prev.filter((j) => j.job_id !== job.job_id)]);
      const partNote = job.shard_count > 1 ? ` (${job.shard_count} partes)` : '';
      toast.success(`Descargando ${job.display_name}${partNote}…`);
    } catch (e) {
      toast.error(e instanceof Error ? e.message : 'No se pudo iniciar la descarga');
    }
  };

  const handleCancelDownload = async (jobId: string) => {
    try {
      await api.hfCancelDownload(jobId);
      const list = await api.hfDownloads();
      setDownloads(list);
      toast('Descarga cancelada (archivo parcial conservado para reanudar).');
    } catch (e) {
      toast.error(e instanceof Error ? e.message : 'Error cancelando descarga');
    }
  };

  const handleClearFinishedDownloads = async () => {
    try {
      const remaining = await api.hfClearDownloads();
      prevCompletedCountRef.current = remaining.filter((j) => j.state === 'completed').length;
      setDownloads(remaining);
    } catch (e) {
      toast.error(e instanceof Error ? e.message : 'Error limpiando cola');
    }
  };

  const handleLoadDownloaded = async (targetPath: string) => {
    const freshModels = await refreshModels();
    const normTarget = targetPath.replace(/\\/g, '/').toLowerCase();
    const targetLeaf = normTarget.split('/').pop() || '';
    const match = freshModels.find(
      (m) =>
        m.path.replace(/\\/g, '/').toLowerCase() === normTarget ||
        m.file_name.toLowerCase() === targetLeaf,
    );
    if (!match) {
      toast.error('No se encontró el archivo GGUF en la biblioteca local.');
      return;
    }
    const defaultCtx =
      match.model_kind === 'dense' && (match.context_length ?? 0) >= 1_048_576
        ? 1_048_576
        : 16384;
    const mode: FidelityMode = modelSupportsModes(match, defaultCtx) ? selectedMode : 'precision';
    await handleLoadModel(match, mode, defaultCtx);
  };

  const handleProfileSaved = (prof: SavedModelProfile) => {
    setData((prev) =>
      prev
        ? {
            ...prev,
            profiles: { profiles: { ...prev.profiles.profiles, [prof.model_id]: prof } },
          }
        : prev,
    );
  };

  const handleProviderSaved = (provider: ProviderConfig) => {
    setData((prev) => (prev ? { ...prev, provider } : prev));
  };

  const handlePluginsChange = (plugins: PluginDescriptor[]) => {
    setData((prev) => (prev ? { ...prev, plugins } : prev));
  };

  const moeCount = data?.models.filter((m) => m.model_kind === 'moe').length ?? 0;
  const isGpuReady = data?.runtime.phase === 'ready';
  const activeDownloads = downloads.filter(
    (d) => d.state === 'downloading' || d.state === 'queued',
  );
  const topDownloadBadge =
    activeDownloads.length === 1
      ? `${Math.round(activeDownloads[0].progress_pct)}%`
      : activeDownloads.length > 1
        ? `${activeDownloads.length}`
        : null;

  const titlebarModelText = isRuntimeStarting
    ? `Cargando ${loadingModel?.displayName ?? 'GGUF'}…`
    : data?.provider.kind === 'external_open_ai'
      ? `API · ${data.provider.model || 'Externa'}`
      : isGpuReady && data?.runtime.active_model
        ? `${data.runtime.active_model.display_name} (${data.runtime.active_model.quant_label}) cargado`
        : 'Sin modelo cargado';

  const filteredSessions = useMemo(() => {
    const q = sessionQuery.trim().toLowerCase();
    return (data?.sessions ?? []).filter((s) => !q || s.title.toLowerCase().includes(q));
  }, [data?.sessions, sessionQuery]);

  const groupedSessions = useMemo(
    () => groupSessionsByDate(filteredSessions),
    [filteredSessions],
  );

  return (
    <MotionConfig reducedMotion="user">
      <div className="flex h-screen w-screen flex-col overflow-hidden bg-[var(--frame)] text-[var(--ink)]">
        <Toaster
          position="bottom-right"
          theme={theme}
          toastOptions={{
            style: {
              fontFamily: 'var(--font-sans)',
              background: 'var(--surface)',
              color: 'var(--ink)',
              border: '1px solid var(--line-strong)',
            },
          }}
        />

        {/* SINGLE UNIFIED 40px TITLEBAR (LocalMaxxer spatial hierarchy, pure ANM monochrome) */}
        <header className="flex h-10 shrink-0 select-none items-center justify-between border-b border-[var(--line)] bg-[var(--sidebar)] pl-3.5 pr-1.5 text-[12.5px]">
          <div
            onMouseDown={(e) => {
              if (desktopMode && e.button === 0) sendDesktopCmd('drag');
            }}
            onDoubleClick={() => {
              if (desktopMode) sendDesktopCmd('maximize');
            }}
            className="flex min-w-0 flex-1 items-center gap-2.5 cursor-default"
          >
            <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded-[5px] bg-[var(--cta-bg)] mono text-[9px] font-bold tracking-[-0.05em] text-[var(--cta-fg)]">
              ANM
            </span>
            <span className="font-semibold tracking-[-0.015em] text-[var(--ink)] whitespace-nowrap">
              ANM Harness
            </span>
          </div>

          <div className="flex shrink-0 items-center gap-1 text-[var(--muted)]">
            {/* Live Model Status Pill (right in titlebar!) */}
            <button
              type="button"
              onClick={() => setSwitcherOpen(true)}
              title="Cambiar modelo local o API (Ctrl+M)"
              className="inline-flex h-7 max-w-[300px] items-center gap-2 rounded-md border-0 bg-transparent px-2.5 text-[12px] text-[var(--ink-2)] hover:bg-[var(--surface-2)] hover:text-[var(--ink)] cursor-pointer transition-colors"
            >
              <span
                className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                  isRuntimeStarting
                    ? 'bg-[var(--ink)] animate-pulse'
                    : isGpuReady || data?.provider.kind === 'external_open_ai'
                      ? 'bg-[var(--ink)]'
                      : 'bg-[var(--subtle)]/50'
                }`}
              />
              <span className="truncate">{titlebarModelText}</span>
              <ChevronDown className="h-3 w-3 shrink-0 opacity-60" strokeWidth={1.75} />
            </button>

            {isGpuReady && (
              <button
                type="button"
                onClick={() => void handleUnloadModel()}
                title="Liberar GPU (0 MiB VRAM)"
                aria-label="Liberar GPU"
                className="inline-flex h-7 w-7 items-center justify-center rounded-md border-0 bg-transparent text-[var(--muted)] hover:bg-[var(--surface-2)] hover:text-[var(--ink)] cursor-pointer"
              >
                <Power className="h-3.5 w-3.5" strokeWidth={1.75} />
              </button>
            )}

            <button
              type="button"
              onClick={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
              aria-label={theme === 'dark' ? 'Cambiar a tema claro' : 'Cambiar a tema oscuro'}
              title="Cambiar tema claro / oscuro"
              className="inline-flex h-7 w-7 items-center justify-center rounded-md border-0 bg-transparent text-[var(--muted)] hover:bg-[var(--surface-2)] hover:text-[var(--ink)] cursor-pointer"
            >
              {theme === 'dark' ? (
                <Sun className="h-3.5 w-3.5" strokeWidth={1.75} />
              ) : (
                <Moon className="h-3.5 w-3.5" strokeWidth={1.75} />
              )}
            </button>

            {desktopMode && (
              <>
                <span className="mx-1 h-4 w-px bg-[var(--line-strong)]" aria-hidden="true" />
                <button
                  type="button"
                  onClick={() => sendDesktopCmd('minimize')}
                  aria-label="Minimizar ventana"
                  className="inline-flex h-7 w-8 items-center justify-center rounded-md border-0 bg-transparent text-[var(--muted)] hover:bg-[var(--surface-2)] hover:text-[var(--ink)] cursor-pointer"
                >
                  <Minus className="h-3.5 w-3.5" strokeWidth={1.75} />
                </button>
                <button
                  type="button"
                  onClick={() => sendDesktopCmd('maximize')}
                  aria-label="Maximizar o restaurar ventana"
                  className="inline-flex h-7 w-8 items-center justify-center rounded-md border-0 bg-transparent text-[var(--muted)] hover:bg-[var(--surface-2)] hover:text-[var(--ink)] cursor-pointer"
                >
                  <Square className="h-3 w-3" strokeWidth={1.75} />
                </button>
                <button
                  type="button"
                  onClick={() => sendDesktopCmd('close')}
                  aria-label="Cerrar aplicación"
                  className="inline-flex h-7 w-8 items-center justify-center rounded-md border-0 bg-transparent text-[var(--muted)] hover:bg-[var(--cta-bg)] hover:text-[var(--cta-fg)] cursor-pointer"
                >
                  <X className="h-3.5 w-3.5" strokeWidth={1.75} />
                </button>
              </>
            )}
          </div>
        </header>

        {/* Native borderless edge resize handles */}
        {desktopMode && (
          <>
            <div onMouseDown={() => sendDesktopCmd('resize:n')} className="fixed top-0 left-2 right-2 z-50 h-1 cursor-n-resize" />
            <div onMouseDown={() => sendDesktopCmd('resize:s')} className="fixed bottom-0 left-2 right-2 z-50 h-1 cursor-s-resize" />
            <div onMouseDown={() => sendDesktopCmd('resize:w')} className="fixed top-2 bottom-2 left-0 z-50 w-1 cursor-w-resize" />
            <div onMouseDown={() => sendDesktopCmd('resize:e')} className="fixed top-2 bottom-2 right-0 z-50 w-1 cursor-e-resize" />
            <div onMouseDown={() => sendDesktopCmd('resize:nw')} className="fixed top-0 left-0 z-50 h-2.5 w-2.5 cursor-nw-resize" />
            <div onMouseDown={() => sendDesktopCmd('resize:ne')} className="fixed top-0 right-0 z-50 h-2.5 w-2.5 cursor-ne-resize" />
            <div onMouseDown={() => sendDesktopCmd('resize:sw')} className="fixed bottom-0 left-0 z-50 h-2.5 w-2.5 cursor-sw-resize" />
            <div onMouseDown={() => sendDesktopCmd('resize:se')} className="fixed bottom-0 right-0 z-50 h-2.5 w-2.5 cursor-se-resize" />
          </>
        )}

        {/* MAIN SPLIT LAYOUT: Dedicated 264px Sidebar + Full-Bleed Workspace + Optional Right Dock */}
        <div className="relative flex min-h-0 flex-1 overflow-hidden">
          {sidebarOpen && (
            <div
              onClick={() => setSidebarOpen(false)}
              className="fixed inset-0 z-30 bg-black/55 md:hidden"
              aria-hidden="true"
            />
          )}

          {sidebarOpen && (
            <aside className="fixed inset-y-0 left-0 z-40 flex w-[272px] shrink-0 flex-col border-r border-[var(--line)] bg-[var(--sidebar)] p-3 md:static md:z-auto">
              {/* Top Actions: + Nueva sesión · Buscar · Contraer */}
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => void handleNewSession()}
                  className="anm-btn flex-1 justify-center !min-h-[34px] text-[13px]"
                >
                  <Plus className="h-3.5 w-3.5" strokeWidth={2} />
                  <span>Nueva sesión</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setSearchOpen((v) => !v);
                    if (searchOpen) setSessionQuery('');
                  }}
                  aria-label="Buscar sesiones"
                  title="Buscar sesiones"
                  className={`flex h-[34px] w-[34px] shrink-0 items-center justify-center rounded-lg border-0 cursor-pointer transition-colors ${
                    searchOpen
                      ? 'bg-[var(--surface-2)] text-[var(--ink)]'
                      : 'bg-transparent text-[var(--muted)] hover:bg-[var(--surface-2)] hover:text-[var(--ink)]'
                  }`}
                >
                  <Search className="h-4 w-4" strokeWidth={1.75} />
                </button>
                <button
                  type="button"
                  onClick={() => setSidebarOpen(false)}
                  aria-label="Ocultar barra lateral"
                  title="Ocultar barra lateral"
                  className="flex h-[34px] w-[34px] shrink-0 items-center justify-center rounded-lg border-0 bg-transparent text-[var(--muted)] hover:bg-[var(--surface-2)] hover:text-[var(--ink)] cursor-pointer"
                >
                  <PanelLeft className="h-4 w-4" strokeWidth={1.75} />
                </button>
              </div>

              {searchOpen && (
                <div className="mt-2 relative">
                  <Search
                    className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--subtle)]"
                    strokeWidth={1.75}
                  />
                  <input
                    autoFocus
                    type="text"
                    value={sessionQuery}
                    onChange={(e) => setSessionQuery(e.target.value)}
                    placeholder="Filtrar sesiones…"
                    className="anm-input w-full !min-h-[32px] !pl-8 !text-[12.5px]"
                  />
                </div>
              )}

              {/* 4-Mode Switcher directly in Sidebar (Chat · Hub · Plugins · Bench) */}
              <div
                role="tablist"
                aria-label="Modos de ANM Harness"
                className="mt-2.5 flex items-center justify-between gap-0.5 rounded-[9px] border border-[var(--line)] bg-[var(--canvas)] p-0.5"
              >
                {SIDEBAR_MODES.map((m) => {
                  const Icon = m.icon;
                  const active = activeSurface === m.id;
                  const dlBadge = m.id === 'hf' ? topDownloadBadge : null;
                  return (
                    <button
                      key={m.id}
                      type="button"
                      role="tab"
                      aria-selected={active}
                      onClick={() => setActiveSurface(m.id)}
                      className={`relative flex flex-1 items-center justify-center gap-1 whitespace-nowrap rounded-[7px] border-0 py-1.5 px-1.5 text-[11.5px] font-medium cursor-pointer transition-colors ${
                        active
                          ? 'bg-[var(--surface-2)] text-[var(--ink)]'
                          : 'bg-transparent text-[var(--muted)] hover:text-[var(--ink)]'
                      }`}
                    >
                      <Icon className="h-3 w-3 shrink-0" strokeWidth={1.75} />
                      <span>{dlBadge ?? m.label}</span>
                    </button>
                  );
                })}
              </div>

              {/* Date-Grouped Session List (Hoy / Ayer / Últimos 7 días / Anteriores) */}
              <div className="mt-3 flex-1 overflow-y-auto -mx-1 px-1 space-y-3">
                {groupedSessions.map((grp) => (
                  <div key={grp.label}>
                    <div className="px-2.5 pb-1 text-[11px] font-medium text-[var(--subtle)]">
                      {grp.label}
                    </div>
                    <div className="space-y-0.5">
                      {grp.items.map((s) => {
                        const current =
                          activeSession?.meta.id === s.id && activeSurface === 'agent';
                        const confirming = confirmDeleteId === s.id;
                        return (
                          <div
                            key={s.id}
                            role="button"
                            tabIndex={0}
                            onClick={() => {
                              void selectSession(s.id);
                              setActiveSurface('agent');
                            }}
                            onKeyDown={(e) => {
                              if (e.key === 'Enter') {
                                void selectSession(s.id);
                                setActiveSurface('agent');
                              }
                            }}
                            className={`group flex items-center justify-between gap-1 rounded-lg px-2.5 py-1.5 text-[13px] cursor-pointer transition-colors ${
                              current
                                ? 'bg-[var(--surface-2)] font-medium text-[var(--ink)]'
                                : 'text-[var(--ink-2)] hover:bg-[var(--surface)] hover:text-[var(--ink)]'
                            }`}
                          >
                            <span className="truncate">{s.title}</span>
                            <button
                              type="button"
                              onClick={(e) => void handleDeleteSession(s.id, e)}
                              aria-label={`Eliminar ${s.title}`}
                              className={`shrink-0 items-center justify-center rounded border-0 px-1.5 py-0.5 text-[11px] cursor-pointer ${
                                confirming
                                  ? 'inline-flex bg-[var(--bad)] text-white font-semibold'
                                  : 'hidden group-hover:inline-flex focus:inline-flex bg-transparent text-[var(--subtle)] hover:bg-[var(--surface-3)] hover:text-[var(--ink)]'
                              }`}
                            >
                              {confirming ? (
                                'Borrar'
                              ) : (
                                <Trash2 className="h-3.5 w-3.5" strokeWidth={1.75} />
                              )}
                            </button>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                ))}
              </div>

              {/* Sidebar Footer: Models & Hardware Studio Button */}
              <div className="mt-2 border-t border-[var(--line)] pt-2.5">
                <button
                  type="button"
                  onClick={() => setSwitcherOpen(true)}
                  className="anm-btn w-full justify-between !min-h-[36px] text-[12.5px]"
                >
                  <span className="flex items-center gap-2">
                    <Settings className="h-3.5 w-3.5 text-[var(--muted)]" strokeWidth={1.75} />
                    <span>Modelos y Motor</span>
                  </span>
                  <span className="mono text-[11px] text-[var(--subtle)] tabular">
                    {isGpuReady && data?.hardware.gpu.detected
                      ? formatMibAsGib(data.hardware.gpu.vram_used_mib)
                      : '0 MiB'}
                  </span>
                </button>
              </div>
            </aside>
          )}

          {/* MAIN WORKSPACE CONTENT */}
          <div className="flex min-w-0 flex-1 flex-col overflow-hidden bg-[var(--canvas)]">
            {loadError && (
              <div className="border-b border-[var(--line)] bg-[var(--surface)] px-5 py-2 text-[12.5px] text-[var(--ink-2)]">
                <strong>Conexión local:</strong> {loadError}
              </div>
            )}

            <main className="min-h-0 flex-1 overflow-hidden">
              {activeSurface === 'agent' ? (
                <AgentWorkspace
                  session={activeSession}
                  workspaceDir={workspaceDir}
                  runtime={data?.runtime ?? null}
                  provider={data?.provider ?? null}
                  plugins={data?.plugins ?? []}
                  theme={theme}
                  selectedMode={selectedMode}
                  selectedCtxSize={selectedCtxSize}
                  loadingModel={loadingModel}
                  modelCount={data?.models.length ?? 0}
                  moeCount={moeCount}
                  sidebarCollapsed={!sidebarOpen}
                  rightDockOpen={rightDockOpen}
                  onToggleSidebar={() => setSidebarOpen((v) => !v)}
                  onToggleRightDock={() => setRightDockOpen((v) => !v)}
                  onOpenContextInspector={() => {
                    setRightDockTab('context');
                    setRightDockOpen(true);
                  }}
                  onTogglePlugin={handleTogglePlugin}
                  onSelectMode={(m) => void handleSelectMode(m)}
                  onSelectCtxSize={(c) => void handleSelectCtxSize(c)}
                  onSessionUpdated={handleSessionUpdated}
                  onForkAt={handleForkAt}
                  onOpenModelSwitcher={() => setSwitcherOpen(true)}
                  onCancelLoad={handleUnloadModel}
                  onOpenFiles={() => setFilesOpen(true)}
                />
              ) : (
                <div className="flex h-full flex-col">
                  <div className="flex h-[52px] shrink-0 items-center justify-between border-b border-[var(--line)] px-5">
                    <div className="flex items-center gap-2.5">
                      {!sidebarOpen && (
                        <button
                          type="button"
                          onClick={() => setSidebarOpen(true)}
                          aria-label="Mostrar barra lateral"
                          className="flex h-8 w-8 items-center justify-center rounded-lg border-0 bg-transparent text-[var(--muted)] hover:bg-[var(--surface-2)] hover:text-[var(--ink)] cursor-pointer"
                        >
                          <PanelLeft className="h-4 w-4" strokeWidth={1.75} />
                        </button>
                      )}
                      <h2 className="m-0 text-[14.5px] font-semibold text-[var(--ink)]">
                        {activeSurface === 'hf'
                          ? 'Hugging Face Hub'
                          : activeSurface === 'plugins'
                            ? 'Plugins y Creator Mode'
                            : 'Benchmarks y Evidencia Real'}
                      </h2>
                    </div>
                  </div>
                  <div className="flex-1 overflow-y-auto p-6 sm:p-8">
                    {activeSurface === 'hf' && (
                      <HfHubTab
                        hardware={data?.hardware ?? null}
                        models={data?.models ?? []}
                        downloads={downloads}
                        onStartDownload={handleStartDownload}
                        onCancelDownload={handleCancelDownload}
                        onClearFinished={handleClearFinishedDownloads}
                        onLoadDownloaded={handleLoadDownloaded}
                      />
                    )}
                    {activeSurface === 'plugins' && (
                      <PluginsCreatorTab
                        plugins={data?.plugins ?? []}
                        activeSessionId={activeSession?.meta.id}
                        workspaceDir={workspaceDir}
                        onPluginsChange={handlePluginsChange}
                        onToolExecuted={refreshActiveSession}
                      />
                    )}
                    {activeSurface === 'evidence' && (
                      <EvidenceTab benchmarks={data?.benchmarks ?? null} />
                    )}
                  </div>
                </div>
              )}
            </main>
          </div>

          {/* RIGHT OPERATIONS PANEL (LocalMaxxer 4-Tab Panel: Contexto · Terminal · Tareas · Módulos) */}
          {rightDockOpen && (
            <div className="hidden lg:block">
              <RightOpsDock
                session={activeSession}
                workspaceDir={workspaceDir}
                hardware={data?.hardware ?? null}
                runtime={data?.runtime ?? null}
                plugins={data?.plugins ?? []}
                selectedMode={selectedMode}
                openaiEndpoint={data?.openai_endpoint ?? 'http://127.0.0.1:7860/v1'}
                v1ApiKey={data?.v1_api_key ?? ''}
                v1ApiKeyPreview={data?.v1_api_key_preview ?? 'anm_***'}
                activeTab={rightDockTab}
                onSelectTab={setRightDockTab}
                terminalExpanded={terminalExpanded}
                onSetTerminalExpanded={setTerminalExpanded}
                onTogglePlugin={handleTogglePlugin}
                onForkAt={handleForkAt}
                onSessionRefresh={refreshActiveSession}
                onUnloadModel={handleUnloadModel}
              />
            </div>
          )}
        </div>

        <ModelSwitcherSheet
          open={switcherOpen}
          onClose={() => setSwitcherOpen(false)}
          models={data?.models ?? []}
          profiles={data?.profiles.profiles ?? {}}
          runtime={data?.runtime ?? null}
          provider={data?.provider ?? null}
          selectedMode={selectedMode}
          isLoadingModel={loadingModel !== null}
          loadingModelId={loadingModel?.modelId ?? null}
          onModePreferenceChange={setSelectedMode}
          onLoadModel={handleLoadModel}
          onUnloadModel={handleUnloadModel}
          onModelsRefresh={async () => {
            await refreshModels();
          }}
          onProfileSaved={handleProfileSaved}
          onProviderSaved={handleProviderSaved}
        />

        <CommandPalette
          open={paletteOpen}
          onClose={() => setPaletteOpen(false)}
          theme={theme}
          onNewSession={() => void handleNewSession()}
          onNavigate={(s) => setActiveSurface(s)}
          onOpenModelSwitcher={() => {
            setActiveSurface('agent');
            setSwitcherOpen(true);
          }}
          onOpenFiles={() => setFilesOpen(true)}
          onOpenTerminal={() => {
            setRightDockTab('terminal');
            setRightDockOpen(true);
          }}
          onSelectMode={(m) => {
            void handleSelectMode(m);
            if (data?.runtime.phase !== 'ready') {
              toast.success(`Modo ANM por defecto: ${FIDELITY_META[m].label}`);
            }
          }}
          onToggleTheme={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
        />

        <WorkspaceFilesDrawer
          open={filesOpen}
          workspaceDir={workspaceDir}
          onClose={() => setFilesOpen(false)}
        />
      </div>
    </MotionConfig>
  );
}
