import { useCallback, useEffect, useRef, useState } from 'react';
import { MotionConfig, motion } from 'motion/react';
import {
  BarChart3,
  ChevronDown,
  Command,
  FolderTree,
  Minus,
  Moon,
  PanelLeft,
  Plus,
  Power,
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
} from './lib/api';
import { FIDELITY_META, formatMibAsGib, type FidelityMode } from './lib/formatters';
import { AgentWorkspace, type LoadingModelInfo } from './components/AgentWorkspace';
import { ModelSwitcherSheet } from './components/ModelSwitcherSheet';
import { HfHubTab } from './components/HfHubTab';
import { PluginsCreatorTab } from './components/PluginsCreatorTab';
import { EvidenceTab } from './components/EvidenceTab';
import { RightOpsDock } from './components/RightOpsDock';
import { CommandPalette } from './components/CommandPalette';
import { WorkspaceFilesDrawer } from './components/WorkspaceFilesDrawer';

type SurfaceId = 'agent' | 'hf' | 'plugins' | 'evidence';

const TOP_PILLS: { id: Exclude<SurfaceId, 'evidence'>; label: string }[] = [
  { id: 'agent', label: 'Agente' },
  { id: 'hf', label: 'Descargar' },
  { id: 'plugins', label: 'Plugins' },
];

function isDesktopShell(): boolean {
  const meta = document.querySelector('meta[name="anm-desktop"]');
  return meta?.getAttribute('content') === '1';
}

function sendDesktopCmd(cmd: string) {
  const w = window as unknown as { ipc?: { postMessage: (msg: string) => void } };
  w.ipc?.postMessage(cmd);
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
  const [loadingModel, setLoadingModel] = useState<LoadingModelInfo | null>(null);
  const [switcherOpen, setSwitcherOpen] = useState(false);
  const [downloads, setDownloads] = useState<DownloadJob[]>([]);
  const [sidebarOpen, setSidebarOpen] = useState(true);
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

  // Global Ctrl+K shortcut for instant Command Palette
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setPaletteOpen((v) => !v);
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
      if (payload.runtime.active_plan?.fidelity_mode) {
        setSelectedMode(payload.runtime.active_plan.fidelity_mode);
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

  // Live 400ms polling of /api/runtime/status while model is starting or hot-swapping
  const isRuntimeStarting = loadingModel !== null || data?.runtime.phase === 'starting';
  useEffect(() => {
    if (!isRuntimeStarting) return;
    let alive = true;
    const poll = async () => {
      try {
        const snap = await api.runtimeStatus();
        if (!alive) return;
        setData((prev) => (prev ? { ...prev, runtime: snap } : prev));
        if (snap.active_plan?.fidelity_mode) {
          setSelectedMode(snap.active_plan.fidelity_mode);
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

  // Live 700ms polling of HF downloads whenever any download is queued/active (global so top nav badge stays live!)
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
      toast.success('Nueva sesión iniciada.');
    } catch (e) {
      toast.error(e instanceof Error ? e.message : 'No se pudo crear sesión');
    }
  };

  const handleDeleteSession = async (id: string, e: React.MouseEvent) => {
    e.stopPropagation();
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
    if (runtime.active_plan?.fidelity_mode) {
      setSelectedMode(runtime.active_plan.fidelity_mode);
    }
  };

  const handleLoadModel = async (
    model: GgufModelInfo,
    mode: FidelityMode,
    ctxSize: number,
  ) => {
    if (loadingModel) return;
    const effectiveMode: FidelityMode = model.anm_capable ? mode : 'precision';
    cancelRequestedRef.current = false;
    setSelectedMode(effectiveMode);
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
        `${model.display_name} listo en ${((snap.boot_ms ?? 0) / 1000).toFixed(1)} s (${FIDELITY_META[effectiveMode].label}).`,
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
        wasStarting
          ? 'Carga cancelada · GPU liberada (0 MiB).'
          : 'GPU liberada (0 MiB VRAM).',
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
      if (!activeModel.anm_capable && nextMode !== 'precision') {
        toast.error('Este modelo denso solo soporta ANM · Precisión (Top-K exacto).');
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
    const mode: FidelityMode = match.anm_capable ? selectedMode : 'precision';
    await handleLoadModel(match, mode, 16384);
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
  const enabledToolCount =
    data?.plugins.filter((p) => p.enabled).reduce((acc, p) => acc + p.tools.length, 0) ?? 0;
  const workspaceSlug = workspaceDir.split(/[\\/]/).filter(Boolean).pop() || 'workspace';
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

  const activeModelPillText = isRuntimeStarting
    ? `Cargando ${loadingModel?.displayName ?? data?.runtime.active_model?.display_name ?? 'GGUF'}…`
    : data?.provider.kind === 'external_open_ai'
      ? `API · ${data.provider.model || 'Externa'}`
      : isGpuReady && data?.runtime.active_model
        ? `${data.runtime.active_model.display_name} · ${data.runtime.active_model.quant_label}`
        : 'Standby · 0 MiB';

  const activeVramSuffix =
    isGpuReady && data?.hardware.gpu.detected
      ? formatMibAsGib(data.hardware.gpu.vram_used_mib)
      : null;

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

        {/* Single Unified Native Frameless Titlebar */}
        <header className="flex h-10 shrink-0 select-none items-center justify-between pl-3.5 pr-1.5 text-[12.5px]">
          <div
            onMouseDown={(e) => {
              if (desktopMode && e.button === 0) sendDesktopCmd('drag');
            }}
            onDoubleClick={() => {
              if (desktopMode) sendDesktopCmd('maximize');
            }}
            className="flex min-w-0 flex-1 items-center gap-2.5 text-[var(--muted)] cursor-default"
          >
            <svg
              viewBox="0 0 20 20"
              className="h-[18px] w-[18px] shrink-0 text-[var(--ink)]"
              aria-hidden="true"
            >
              <rect
                x="1.25"
                y="1.25"
                width="17.5"
                height="17.5"
                rx="4.5"
                fill="none"
                stroke="currentColor"
                strokeOpacity="0.28"
                strokeWidth="1.2"
              />
              <circle
                cx="10"
                cy="10"
                r="5.2"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.35"
              />
              <circle cx="10" cy="10" r="2" fill="currentColor" />
            </svg>
            <span className="font-semibold tracking-[-0.015em] text-[var(--ink)] whitespace-nowrap">
              ANM Harness
            </span>
            <span className="opacity-35">/</span>
            <span className="truncate max-w-[240px]">
              {activeSession?.meta.title ?? 'Operación local'}
            </span>
          </div>

          <div className="flex shrink-0 items-center gap-1 text-[var(--muted)]">
            <button
              type="button"
              onClick={() => setFilesOpen(true)}
              className="inline-flex h-7 items-center gap-1.5 rounded-md cursor-pointer border-0 bg-transparent px-2 text-[12px] text-[var(--muted)] hover:bg-[var(--surface-2)] hover:text-[var(--ink)] whitespace-nowrap"
            >
              <FolderTree className="h-3.5 w-3.5" strokeWidth={1.75} />
              <span className="hidden sm:inline">Archivos</span>
            </button>
            <button
              type="button"
              onClick={() => setPaletteOpen(true)}
              className="inline-flex h-7 items-center gap-1.5 rounded-md cursor-pointer border-0 bg-transparent px-2 text-[12px] text-[var(--muted)] hover:bg-[var(--surface-2)] hover:text-[var(--ink)] whitespace-nowrap"
            >
              <Command className="h-3.5 w-3.5" strokeWidth={1.75} />
              <span className="hidden sm:inline">Ctrl+K</span>
            </button>
            <button
              type="button"
              onClick={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
              aria-label={theme === 'dark' ? 'Cambiar a tema claro' : 'Cambiar a tema oscuro'}
              className="inline-flex h-7 w-7 items-center justify-center rounded-md cursor-pointer border-0 bg-transparent text-[var(--muted)] hover:bg-[var(--surface-2)] hover:text-[var(--ink)]"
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
                  className="inline-flex h-7 w-8 items-center justify-center rounded-md cursor-pointer border-0 bg-transparent text-[var(--muted)] hover:bg-[var(--surface-2)] hover:text-[var(--ink)]"
                >
                  <Minus className="h-3.5 w-3.5" strokeWidth={1.75} />
                </button>
                <button
                  type="button"
                  onClick={() => sendDesktopCmd('maximize')}
                  aria-label="Maximizar o restaurar ventana"
                  className="inline-flex h-7 w-8 items-center justify-center rounded-md cursor-pointer border-0 bg-transparent text-[var(--muted)] hover:bg-[var(--surface-2)] hover:text-[var(--ink)]"
                >
                  <Square className="h-3 w-3" strokeWidth={1.75} />
                </button>
                <button
                  type="button"
                  onClick={() => sendDesktopCmd('close')}
                  aria-label="Cerrar aplicación"
                  className="inline-flex h-7 w-8 items-center justify-center rounded-md cursor-pointer border-0 bg-transparent text-[var(--muted)] hover:bg-zinc-200 hover:text-zinc-950 dark:hover:bg-white/20 dark:hover:text-white"
                >
                  <X className="h-3.5 w-3.5" strokeWidth={1.75} />
                </button>
              </>
            )}
          </div>
        </header>

        {/* Native borderless edge resize handles (desktop shell only) */}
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

        {/* Main Shell: Quiet Left Sidebar + Floating Obsidian Workspace */}
        <div className="flex min-h-0 flex-1 overflow-hidden pl-2.5 gap-2">
          <aside
            className={`flex shrink-0 flex-col justify-between py-1 transition-[width] duration-200 ${
              sidebarOpen ? 'w-[216px] px-1.5' : 'w-[44px] items-center'
            }`}
          >
            <div className="flex min-h-0 flex-1 flex-col">
              <div className={`flex items-center ${sidebarOpen ? 'justify-between px-2' : 'justify-center'} pb-3`}>
                {sidebarOpen && (
                  <button
                    type="button"
                    onClick={() => void handleNewSession()}
                    className="inline-flex items-center gap-1.5 cursor-pointer border-0 bg-transparent p-0 text-[12.5px] font-medium text-[var(--ink)] hover:opacity-80"
                  >
                    <Plus className="h-3.5 w-3.5" strokeWidth={1.75} />
                    <span>Nueva sesión</span>
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => setSidebarOpen((v) => !v)}
                  aria-label="Contraer barra lateral"
                  className="flex h-7 w-7 items-center justify-center rounded-lg border-0 bg-transparent text-[var(--muted)] hover:bg-[var(--surface-2)] hover:text-[var(--ink)] cursor-pointer"
                >
                  <PanelLeft className="h-4 w-4" strokeWidth={1.75} />
                </button>
              </div>

              {sidebarOpen && (
                <>
                  <button
                    type="button"
                    onClick={() => setActiveSurface('evidence')}
                    className={`flex w-full items-center justify-between rounded-xl px-2.5 py-2 text-[13px] border-0 cursor-pointer transition-colors duration-150 ${
                      activeSurface === 'evidence'
                        ? 'bg-[var(--surface-2)] font-medium text-[var(--ink)]'
                        : 'bg-transparent text-[var(--muted)] hover:bg-[var(--surface-2)]/60 hover:text-[var(--ink)]'
                    }`}
                  >
                    <span className="flex items-center gap-2">
                      <BarChart3 className="h-3.5 w-3.5 opacity-80" strokeWidth={1.75} />
                      <span>Benchmarks</span>
                    </span>
                    <span className="rounded-full bg-[var(--pill-bg)] px-2 py-0.5 mono text-[12px] text-[var(--muted)] tabular">
                      100
                    </span>
                  </button>

                  <div className="my-3 border-t border-[var(--line)]" />

                  <div className="px-2.5 pb-1.5 mono text-[12px] font-medium tracking-[0.08em] uppercase text-[var(--subtle)]">
                    SESIONES
                  </div>

                  <div className="flex-1 space-y-0.5 overflow-y-auto">
                    {(data?.sessions ?? []).map((s) => {
                      const current = activeSession?.meta.id === s.id && activeSurface === 'agent';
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
                          className={`group flex items-center justify-between gap-2 rounded-xl px-2.5 py-2 text-[13px] cursor-pointer transition-colors duration-150 ${
                            current
                              ? 'bg-[var(--surface-2)] font-medium text-[var(--ink)]'
                              : 'text-[var(--muted)] hover:bg-[var(--surface-2)]/50 hover:text-[var(--ink)]'
                          }`}
                        >
                          <span className="flex min-w-0 items-center gap-2">
                            <span
                              className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                                current ? 'bg-[var(--ink)]' : 'bg-[var(--subtle)]/50'
                              }`}
                            />
                            <span className="truncate">{s.title}</span>
                          </span>
                          <button
                            type="button"
                            onClick={(e) => void handleDeleteSession(s.id, e)}
                            aria-label={`Eliminar ${s.title}`}
                            className="opacity-0 group-hover:opacity-100 focus:opacity-100 shrink-0 cursor-pointer border-0 bg-transparent p-0.5 text-[var(--subtle)] hover:text-[var(--ink)]"
                          >
                            <Trash2 className="h-3 w-3" strokeWidth={1.75} />
                          </button>
                        </div>
                      );
                    })}
                  </div>
                </>
              )}
            </div>

            {sidebarOpen && (
              <div className="space-y-1.5 border-t border-[var(--line)] pt-3 pb-2 px-3 text-[12px] text-[var(--subtle)]">
                <div className="flex items-center gap-2">
                  <span
                    className={`h-1.5 w-1.5 rounded-full ${
                      isRuntimeStarting
                        ? 'bg-[var(--ink)] animate-pulse'
                        : isGpuReady
                          ? 'bg-[var(--ink)]'
                          : 'border border-[var(--muted)] bg-transparent'
                    }`}
                  />
                  <span className="mono text-[12px] truncate">
                    {isRuntimeStarting
                      ? 'Cargando en GPU…'
                      : isGpuReady && data?.runtime.active_model
                        ? `${data.runtime.active_model.quant_label} · Activo`
                        : 'Standby · 0 MiB'}
                  </span>
                </div>
                <div className="mono text-[12px] text-[var(--subtle)]">Rust local · 127.0.0.1</div>
              </div>
            )}
          </aside>

          {/* FLOATING OBSIDIAN WORKSPACE */}
          <div className="anm-stage-canvas flex min-w-0 flex-1 overflow-hidden">
            <div className="flex min-w-0 flex-1 flex-col">
              {/* Calm Workspace Top Bar: Context Left · 3-Pill Spring Nav Center · Hot-Swap Model Pill Right */}
              <div className="flex items-center justify-between gap-3 border-b border-[var(--line)] px-5 py-2.5">
                <div className="flex min-w-0 flex-1 items-center gap-2 text-[13px]">
                  <span className="font-medium text-[var(--ink)] truncate">
                    {activeSurface === 'agent'
                      ? activeSession?.meta.title ?? 'Sesión'
                      : activeSurface === 'hf'
                        ? 'Descargar'
                        : activeSurface === 'plugins'
                          ? 'Plugins'
                          : 'Evidencia'}
                  </span>
                  <span className="text-[var(--subtle)] hidden sm:inline">|</span>
                  <span className="mono text-[12px] text-[var(--muted)] truncate hidden sm:inline">
                    {workspaceSlug}
                  </span>
                </div>

                {/* Centered 3-pill segmented nav with motion/react layoutId spring */}
                <div className="flex shrink-0 justify-center">
                  <div
                    role="tablist"
                    aria-label="Vistas del harness"
                    className="inline-flex flex-nowrap items-center gap-0.5 rounded-full border border-[var(--line)] bg-[var(--pill-bg)] p-1"
                  >
                    {TOP_PILLS.map((p) => {
                      const active = activeSurface === p.id;
                      const showDlBadge = p.id === 'hf' && topDownloadBadge !== null;
                      return (
                        <button
                          key={p.id}
                          type="button"
                          role="tab"
                          aria-selected={active}
                          onClick={() => setActiveSurface(p.id)}
                          className={`relative inline-flex min-h-[28px] shrink-0 items-center gap-1.5 whitespace-nowrap rounded-full px-3.5 text-[12.5px] font-medium border-0 cursor-pointer transition-colors duration-150 ${
                            active
                              ? 'text-[var(--pill-active-ink)]'
                              : 'bg-transparent text-[var(--muted)] hover:text-[var(--ink)]'
                          }`}
                        >
                          {active && (
                            <motion.span
                              layoutId="anm-top-nav-pill"
                              transition={{ type: 'spring', stiffness: 520, damping: 38 }}
                              className="absolute inset-0 rounded-full bg-[var(--pill-active-bg)]"
                            />
                          )}
                          <span className="relative z-10">{p.label}</span>
                          {showDlBadge && (
                            <span className="relative z-10 inline-flex items-center gap-1 rounded-full bg-[var(--cta-bg)] px-1.5 py-0.5 mono text-[10.5px] font-semibold leading-none text-[var(--cta-fg)] tabular">
                              <span className="h-1.5 w-1.5 rounded-full bg-[var(--cta-fg)] animate-pulse" />
                              {topDownloadBadge}
                            </span>
                          )}
                        </button>
                      );
                    })}
                  </div>
                </div>

                {/* Interactive Hot-Swap Model Pill + Quick GPU Release */}
                <div className="flex min-w-0 flex-1 items-center justify-end gap-1.5">
                  <button
                    type="button"
                    onClick={() => setSwitcherOpen(true)}
                    aria-label="Abrir selector de modelos"
                    className="inline-flex max-w-[260px] min-h-[30px] items-center gap-2 rounded-full border border-[var(--line-strong)] bg-[var(--surface)]/90 px-3 text-[12px] font-medium text-[var(--ink)] cursor-pointer transition-[border-color,background-color,transform] duration-150 hover:border-[var(--ink)] active:scale-[0.97]"
                  >
                    <span
                      className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                        isRuntimeStarting
                          ? 'bg-[var(--ink)] animate-pulse'
                          : isGpuReady || data?.provider.kind === 'external_open_ai'
                            ? 'bg-[var(--ink)]'
                            : 'border border-[var(--muted)] bg-transparent'
                      }`}
                    />
                    <span className="truncate">{activeModelPillText}</span>
                    {activeVramSuffix && (
                      <span className="hidden xl:inline mono text-[11.5px] text-[var(--muted)] tabular whitespace-nowrap">
                        · {activeVramSuffix}
                      </span>
                    )}
                    <ChevronDown className="h-3 w-3 shrink-0 text-[var(--muted)]" strokeWidth={1.75} />
                  </button>

                  {isGpuReady && (
                    <button
                      type="button"
                      onClick={() => void handleUnloadModel()}
                      title="Liberar GPU (0 MiB)"
                      aria-label="Liberar GPU"
                      className="flex h-[30px] w-[30px] shrink-0 items-center justify-center rounded-full border border-[var(--line)] bg-transparent text-[var(--muted)] hover:border-[var(--line-strong)] hover:bg-[var(--surface-2)] hover:text-[var(--ink)] active:scale-[0.95] transition-[border-color,background-color,color,transform] duration-150 cursor-pointer"
                    >
                      <Power className="h-3.5 w-3.5" strokeWidth={1.75} />
                    </button>
                  )}
                </div>
              </div>

              {loadError && (
                <div className="border-b border-[var(--line)] bg-[var(--surface-2)] px-5 py-2.5 text-[13px]">
                  <strong>Conexión local:</strong> {loadError}
                </div>
              )}

              <main className="min-h-0 flex-1 overflow-hidden">
                {activeSurface === 'agent' && (
                  <AgentWorkspace
                    session={activeSession}
                    workspaceDir={workspaceDir}
                    runtime={data?.runtime ?? null}
                    provider={data?.provider ?? null}
                    theme={theme}
                    selectedMode={selectedMode}
                    loadingModel={loadingModel}
                    modelCount={data?.models.length ?? 0}
                    moeCount={moeCount}
                    enabledToolCount={enabledToolCount}
                    onSelectMode={(m) => void handleSelectMode(m)}
                    onSessionUpdated={handleSessionUpdated}
                    onForkAt={handleForkAt}
                    onOpenModelSwitcher={() => setSwitcherOpen(true)}
                    onCancelLoad={handleUnloadModel}
                    onOpenFiles={() => setFilesOpen(true)}
                  />
                )}

                {activeSurface !== 'agent' && (
                  <div className="h-full overflow-y-auto p-6 sm:p-8">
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
                )}
              </main>
            </div>

            {/* Right Operations Dock */}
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
                terminalExpanded={terminalExpanded}
                onSetTerminalExpanded={setTerminalExpanded}
                onTogglePlugin={handleTogglePlugin}
                onForkAt={handleForkAt}
                onSessionRefresh={refreshActiveSession}
              />
            </div>
          </div>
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
          onOpenTerminal={() => setTerminalExpanded(true)}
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
