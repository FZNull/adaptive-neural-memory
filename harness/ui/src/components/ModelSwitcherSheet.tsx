import { useEffect, useMemo, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import {
  AlertTriangle,
  Bookmark,
  Check,
  ChevronDown,
  Play,
  RefreshCw,
  Search,
  SlidersHorizontal,
  Square,
  Terminal,
  X,
} from 'lucide-react';
import { toast } from 'sonner';
import {
  api,
  type ExecutionPlan,
  type GgufModelInfo,
  type ProviderConfig,
  type RuntimeSnapshot,
  type SavedModelProfile,
} from '../lib/api';
import { FIDELITY_META, filterModels, type FidelityMode } from '../lib/formatters';

interface ModelSwitcherSheetProps {
  open: boolean;
  onClose: () => void;
  models: GgufModelInfo[];
  profiles: Record<string, SavedModelProfile>;
  runtime: RuntimeSnapshot | null;
  provider: ProviderConfig | null;
  selectedMode: FidelityMode;
  isLoadingModel: boolean;
  loadingModelId: string | null;
  onModePreferenceChange: (mode: FidelityMode) => void;
  onLoadModel: (model: GgufModelInfo, mode: FidelityMode, ctxSize: number) => Promise<void>;
  onUnloadModel: () => Promise<void>;
  onModelsRefresh: () => Promise<void>;
  onProfileSaved: (prof: SavedModelProfile) => void;
  onProviderSaved: (cfg: ProviderConfig) => void;
}

const MODES: FidelityMode[] = ['precision', 'balanced', 'fast', 'turbo'];
const CTX_CHOICES: { value: number; label: string }[] = [
  { value: 4096, label: '4K' },
  { value: 8192, label: '8K' },
  { value: 16384, label: '16K' },
  { value: 32768, label: '32K' },
];

const EASE_OUT: [number, number, number, number] = [0.23, 1, 0.32, 1];

export function ModelSwitcherSheet({
  open,
  onClose,
  models,
  profiles,
  runtime,
  provider,
  selectedMode,
  isLoadingModel,
  loadingModelId,
  onModePreferenceChange,
  onLoadModel,
  onUnloadModel,
  onModelsRefresh,
  onProfileSaved,
  onProviderSaved,
}: ModelSwitcherSheetProps) {
  const [provKind, setProvKind] = useState<'local_anm' | 'external_open_ai'>(
    provider?.kind ?? 'local_anm',
  );
  const [extUrl, setExtUrl] = useState(provider?.base_url ?? 'https://api.deepseek.com/v1');
  const [extModel, setExtModel] = useState(provider?.model ?? 'deepseek-chat');
  const [extKey, setExtKey] = useState(provider?.api_key ?? '');
  const [savingProv, setSavingProv] = useState(false);

  const [kindFilter, setKindFilter] = useState<'all' | 'moe' | 'dense'>('all');
  const [query, setQuery] = useState('');
  const [draftMode, setDraftMode] = useState<FidelityMode>(selectedMode);
  const [draftCtx, setDraftCtx] = useState<number>(
    () => runtime?.active_plan?.ctx_size ?? 16384,
  );
  const [inspectedId, setInspectedId] = useState<string>(
    () => runtime?.active_model?.id ?? models[0]?.id ?? '',
  );
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const [plan, setPlan] = useState<ExecutionPlan | null>(null);
  const [planLoading, setPlanLoading] = useState(false);
  const [refreshing, setRefreshing] = useState(false);

  const searchRef = useRef<HTMLInputElement | null>(null);

  // Keep synced with external state when opening or when runtime/provider updates
  useEffect(() => {
    if (provider) {
      setProvKind(provider.kind);
      setExtUrl(provider.base_url);
      setExtModel(provider.model);
      setExtKey(provider.api_key);
    }
  }, [provider]);

  useEffect(() => {
    if (!open) return;
    setDraftMode(runtime?.active_plan?.fidelity_mode ?? selectedMode);
    if (runtime?.active_plan?.ctx_size) {
      setDraftCtx(runtime.active_plan.ctx_size);
    }
    if (runtime?.active_model?.id) {
      setInspectedId(runtime.active_model.id);
    } else if (!inspectedId && models[0]?.id) {
      setInspectedId(models[0].id);
    }
    const t = window.setTimeout(() => {
      if (provKind === 'local_anm') searchRef.current?.focus();
    }, 40);
    return () => window.clearTimeout(t);
  }, [open, runtime?.active_model?.id, runtime?.active_plan?.fidelity_mode, runtime?.active_plan?.ctx_size, selectedMode, models, inspectedId, provKind]);

  // Escape to close
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.stopPropagation();
        onClose();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  const filtered = useMemo(
    () => filterModels(models, kindFilter, query),
    [models, kindFilter, query],
  );

  const inspectedModel = useMemo(
    () => models.find((m) => m.id === inspectedId) ?? filtered[0] ?? models[0] ?? null,
    [models, filtered, inspectedId],
  );

  // Fetch execution plan only when inspector is open (zero wasted API calls)
  useEffect(() => {
    if (!open || !inspectorOpen || !inspectedModel || provKind !== 'local_anm') {
      return;
    }
    let cancelled = false;
    setPlanLoading(true);
    const effectiveMode: FidelityMode = inspectedModel.anm_capable ? draftMode : 'precision';
    api
      .planModel(inspectedModel.id, effectiveMode, draftCtx)
      .then((p) => {
        if (!cancelled) setPlan(p);
      })
      .catch(() => {
        if (!cancelled) setPlan(null);
      })
      .finally(() => {
        if (!cancelled) setPlanLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [open, inspectorOpen, inspectedModel, draftMode, draftCtx, provKind]);

  const handleSaveProvider = async (nextKind: 'local_anm' | 'external_open_ai') => {
    setProvKind(nextKind);
    if (nextKind === 'external_open_ai' && !extUrl.trim()) return;
    setSavingProv(true);
    try {
      const saved = await api.saveProvider({
        kind: nextKind,
        base_url: extUrl.trim(),
        model: extModel.trim(),
        api_key: extKey.trim(),
        enable_tools: provider?.enable_tools ?? true,
        max_steps: provider?.max_steps ?? 6,
      });
      onProviderSaved(saved);
      toast.success(
        nextKind === 'local_anm'
          ? 'Proveedor: Motor Local ANM-v11.'
          : `Proveedor: API externa (${saved.model || 'OpenAI'}).`,
      );
      if (nextKind === 'external_open_ai') {
        onClose();
      }
    } catch (e) {
      toast.error(e instanceof Error ? e.message : 'Error guardando proveedor');
    } finally {
      setSavingProv(false);
    }
  };

  const handleRefresh = async () => {
    setRefreshing(true);
    try {
      await onModelsRefresh();
      toast.success('Biblioteca GGUF actualizada.');
    } catch (e) {
      toast.error(e instanceof Error ? e.message : 'Error escaneando modelos');
    } finally {
      setRefreshing(false);
    }
  };

  const handleModeClick = (m: FidelityMode) => {
    setDraftMode(m);
    if (runtime?.phase !== 'ready') {
      onModePreferenceChange(m);
    }
  };

  const handleHotSwap = async (model: GgufModelInfo) => {
    if (model.model_kind === 'lora_adapter' || model.model_kind === 'draft') {
      toast.error('Este archivo es un auxiliar (LoRA/Draft), no un modelo principal.');
      return;
    }
    const targetMode: FidelityMode = model.anm_capable ? draftMode : 'precision';
    if (!model.anm_capable && draftMode !== 'precision') {
      toast('Modelo denso: aplicado en modo Precisión (Top-K exacto).');
    }
    if (provKind !== 'local_anm') {
      try {
        const saved = await api.saveProvider({
          kind: 'local_anm',
          base_url: extUrl.trim(),
          model: extModel.trim(),
          api_key: extKey.trim(),
          enable_tools: provider?.enable_tools ?? true,
          max_steps: provider?.max_steps ?? 6,
        });
        onProviderSaved(saved);
        setProvKind('local_anm');
      } catch {
        // continue with local load
      }
    }
    onClose();
    await onLoadModel(model, targetMode, draftCtx);
  };

  const handleSaveProfile = async () => {
    if (!inspectedModel) return;
    const effectiveMode: FidelityMode = inspectedModel.anm_capable ? draftMode : 'precision';
    try {
      const saved = await api.saveProfile(inspectedModel.id, effectiveMode, draftCtx);
      onProfileSaved(saved);
      toast.success(`Perfil guardado para ${inspectedModel.display_name}.`);
    } catch (e) {
      toast.error(e instanceof Error ? e.message : 'No se pudo guardar perfil');
    }
  };

  const activeModel = runtime?.phase === 'ready' ? runtime.active_model : null;
  const activePlan = runtime?.phase === 'ready' ? runtime.active_plan : null;
  const pendingPlanChange =
    Boolean(activeModel && activePlan) &&
    ((activeModel?.anm_capable && activePlan?.fidelity_mode !== draftMode) ||
      activePlan?.ctx_size !== draftCtx);

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.16, ease: EASE_OUT }}
          onClick={onClose}
          className="fixed inset-0 z-50 flex items-start justify-center bg-black/55 px-4 pt-[7vh] backdrop-blur-xs"
          role="dialog"
          aria-modal="true"
          aria-label="Selector rápido de modelos ANM"
        >
          <motion.div
            initial={{ opacity: 0, y: -10, scale: 0.98 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: -8, scale: 0.98 }}
            transition={{ duration: 0.2, ease: EASE_OUT }}
            onClick={(e) => e.stopPropagation()}
            className="flex max-h-[84vh] w-full max-w-[740px] flex-col overflow-hidden rounded-2xl border border-[var(--line-strong)] bg-[var(--surface)] shadow-2xl"
          >
            {/* Header: Provider Toggle + Utility Actions */}
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--line)] px-5 py-3.5">
              <div className="flex items-center gap-3">
                <h2 className="m-0 text-[15px] font-semibold tracking-[-0.015em] text-[var(--ink)]">
                  Modelo activo
                </h2>
                <div
                  role="radiogroup"
                  aria-label="Proveedor del agente"
                  className="inline-flex items-center rounded-lg bg-[var(--inset)] p-0.5"
                >
                  {(
                    [
                      ['local_anm', 'Local ANM'],
                      ['external_open_ai', 'API Externa'],
                    ] as const
                  ).map(([id, label]) => {
                    const active = provKind === id;
                    return (
                      <button
                        key={id}
                        type="button"
                        role="radio"
                        aria-checked={active}
                        disabled={savingProv}
                        onClick={() => {
                          if (id === 'local_anm') {
                            void handleSaveProvider('local_anm');
                          } else {
                            setProvKind('external_open_ai');
                          }
                        }}
                        className={`relative min-h-[28px] whitespace-nowrap rounded-[6px] px-2.5 text-[12px] font-medium border-0 cursor-pointer transition-colors duration-150 ${
                          active ? 'text-[var(--cta-fg)]' : 'bg-transparent text-[var(--muted)] hover:text-[var(--ink)]'
                        }`}
                      >
                        {active && (
                          <motion.span
                            layoutId="anm-switcher-provider-pill"
                            transition={{ type: 'spring', stiffness: 520, damping: 38 }}
                            className="absolute inset-0 rounded-[6px] bg-[var(--cta-bg)]"
                          />
                        )}
                        <span className="relative z-10">{label}</span>
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="flex items-center gap-1.5">
                {provKind === 'local_anm' && (
                  <button
                    type="button"
                    onClick={() => void handleRefresh()}
                    disabled={refreshing}
                    title="Reescanear carpeta models/"
                    aria-label="Reescanear modelos locales"
                    className="anm-btn anm-btn-sm anm-btn-ghost"
                  >
                    <RefreshCw
                      className={`h-3.5 w-3.5 ${refreshing ? 'animate-spin' : ''}`}
                      strokeWidth={1.75}
                    />
                    <span className="hidden sm:inline">Reescanear</span>
                  </button>
                )}
                {(runtime?.phase === 'ready' || runtime?.phase === 'starting') && (
                  <button
                    type="button"
                    onClick={() => {
                      onClose();
                      void onUnloadModel();
                    }}
                    className="anm-btn anm-btn-sm"
                  >
                    <Square className="h-3 w-3" strokeWidth={1.75} />
                    <span>Liberar GPU</span>
                  </button>
                )}
                <button
                  type="button"
                  onClick={onClose}
                  aria-label="Cerrar selector de modelos"
                  className="flex h-8 w-8 items-center justify-center rounded-lg border-0 bg-transparent text-[var(--muted)] hover:bg-[var(--surface-2)] hover:text-[var(--ink)] cursor-pointer"
                >
                  <X className="h-4 w-4" strokeWidth={1.75} />
                </button>
              </div>
            </div>

            {provKind === 'external_open_ai' ? (
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  void handleSaveProvider('external_open_ai');
                }}
                className="space-y-4 p-5"
              >
                <p className="m-0 text-[13px] text-[var(--muted)]">
                  Conecta DeepSeek, OpenAI o cualquier endpoint compatible con <code className="mono">/v1/chat/completions</code> manteniendo tu GPU en 0 MiB.
                </p>
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                  <label className="block space-y-1.5">
                    <span className="text-[12px] font-medium text-[var(--muted)]">Base URL</span>
                    <input
                      value={extUrl}
                      onChange={(e) => setExtUrl(e.target.value)}
                      placeholder="https://api.deepseek.com/v1"
                      className="anm-input w-full mono text-[13px]"
                      required
                    />
                  </label>
                  <label className="block space-y-1.5">
                    <span className="text-[12px] font-medium text-[var(--muted)]">Modelo</span>
                    <input
                      value={extModel}
                      onChange={(e) => setExtModel(e.target.value)}
                      placeholder="deepseek-chat"
                      className="anm-input w-full mono text-[13px]"
                      required
                    />
                  </label>
                </div>
                <label className="block space-y-1.5">
                  <span className="text-[12px] font-medium text-[var(--muted)]">
                    API Key (guardada solo en local)
                  </span>
                  <input
                    type="password"
                    value={extKey}
                    onChange={(e) => setExtKey(e.target.value)}
                    placeholder="sk-…"
                    className="anm-input w-full mono text-[13px]"
                  />
                </label>
                <div className="flex items-center justify-end gap-2 pt-1">
                  <button
                    type="submit"
                    disabled={savingProv}
                    className="anm-btn anm-btn-sm anm-btn-primary"
                  >
                    <span>{savingProv ? 'Guardando…' : 'Activar API externa'}</span>
                  </button>
                </div>
              </form>
            ) : (
              <>
                {/* Controls Bar: Fidelity Mode + Context Size */}
                <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--line)] bg-[var(--canvas)]/60 px-5 py-3">
                  <div className="flex min-w-0 flex-1 flex-wrap items-center gap-2">
                    <span className="text-[12px] font-medium text-[var(--muted)]">Fidelidad</span>
                    <div
                      role="radiogroup"
                      aria-label="Modo de fidelidad ANM"
                      className="flex flex-nowrap items-center gap-0.5 rounded-[10px] bg-[var(--inset)] p-1"
                    >
                      {MODES.map((m) => {
                        const active = draftMode === m;
                        return (
                          <button
                            key={m}
                            type="button"
                            role="radio"
                            aria-checked={active}
                            onClick={() => handleModeClick(m)}
                            className={`relative min-h-[30px] flex-auto whitespace-nowrap rounded-[7px] px-2.5 text-[12px] font-medium border-0 cursor-pointer transition-colors duration-150 ${
                              active
                                ? 'text-[var(--cta-fg)]'
                                : 'bg-transparent text-[var(--muted)] hover:text-[var(--ink)]'
                            }`}
                          >
                            {active && (
                              <motion.span
                                layoutId="anm-switcher-mode-pill"
                                transition={{ type: 'spring', stiffness: 520, damping: 38 }}
                                className="absolute inset-0 rounded-[7px] bg-[var(--cta-bg)]"
                              />
                            )}
                            <span className="relative z-10">{FIDELITY_META[m].label}</span>
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  <div className="flex items-center gap-2">
                    <span className="text-[12px] font-medium text-[var(--muted)]">Contexto</span>
                    <div
                      role="radiogroup"
                      aria-label="Ventana de contexto"
                      className="flex flex-nowrap items-center gap-0.5 rounded-[10px] bg-[var(--inset)] p-1"
                    >
                      {CTX_CHOICES.map((c) => {
                        const active = draftCtx === c.value;
                        return (
                          <button
                            key={c.value}
                            type="button"
                            role="radio"
                            aria-checked={active}
                            onClick={() => setDraftCtx(c.value)}
                            className={`min-h-[30px] whitespace-nowrap rounded-[7px] px-2.5 mono text-[12px] font-medium border-0 cursor-pointer transition-[background-color,color,transform] duration-150 active:scale-[0.97] ${
                              active
                                ? 'bg-[var(--cta-bg)] text-[var(--cta-fg)]'
                                : 'bg-transparent text-[var(--muted)] hover:text-[var(--ink)]'
                            }`}
                          >
                            {c.label}
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  {pendingPlanChange && activeModel && (
                    <button
                      type="button"
                      disabled={isLoadingModel}
                      onClick={() => void handleHotSwap(activeModel)}
                      className="anm-btn anm-btn-sm anm-btn-primary"
                    >
                      <Play className="h-3 w-3" strokeWidth={1.75} />
                      <span>Aplicar al activo</span>
                    </button>
                  )}
                </div>

                {/* Search + Filter Pills */}
                <div className="flex flex-wrap items-center gap-2.5 border-b border-[var(--line)] px-5 py-2.5">
                  <div className="relative min-w-[200px] flex-1">
                    <Search
                      className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--subtle)]"
                      strokeWidth={1.75}
                    />
                    <input
                      ref={searchRef}
                      type="search"
                      value={query}
                      onChange={(e) => setQuery(e.target.value)}
                      placeholder="Buscar modelo local, arquitectura o quant…"
                      aria-label="Filtrar modelos locales"
                      className="anm-input !min-h-[34px] w-full !pl-9 text-[13px]"
                    />
                  </div>
                  <div className="flex items-center gap-1" role="group" aria-label="Tipo de modelo">
                    {(
                      [
                        ['all', 'Todos'],
                        ['moe', 'MoE'],
                        ['dense', 'Densos'],
                      ] as const
                    ).map(([id, label]) => (
                      <button
                        key={id}
                        type="button"
                        onClick={() => setKindFilter(id)}
                        className={`min-h-[32px] whitespace-nowrap rounded-lg px-2.5 text-[12px] font-medium border cursor-pointer transition-colors duration-150 ${
                          kindFilter === id
                            ? 'border-[var(--cta-bg)] bg-[var(--cta-bg)] text-[var(--cta-fg)]'
                            : 'border-[var(--line)] bg-transparent text-[var(--muted)] hover:border-[var(--line-strong)] hover:text-[var(--ink)]'
                        }`}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                </div>

                {/* Local GGUF Rows (flat hairline-separated, 1-click Hot-Swap) */}
                <div className="min-h-0 flex-1 divide-y divide-[var(--line)] overflow-y-auto">
                  {filtered.length === 0 ? (
                    <p className="py-12 text-center text-[13.5px] text-[var(--muted)]">
                      No se encontraron archivos GGUF locales con ese filtro.
                    </p>
                  ) : (
                    filtered.map((m) => {
                      const isLoaded = activeModel?.id === m.id;
                      const isLoadingThis = isLoadingModel && loadingModelId === m.id;
                      const isPlayable =
                        m.model_kind !== 'lora_adapter' && m.model_kind !== 'draft';
                      const isInspected = inspectorOpen && inspectedModel?.id === m.id;
                      const isIncomplete = m.adapter_support.includes('Incompleto');
                      const savedProf = profiles[m.id];

                      return (
                        <div
                          key={m.id}
                          className={`group flex items-center justify-between gap-3 px-5 py-3 transition-colors duration-150 ${
                            isLoaded
                              ? 'bg-[var(--surface-2)]/85'
                              : isInspected
                                ? 'bg-[var(--surface-2)]/45'
                                : 'hover:bg-[var(--surface-2)]/45'
                          }`}
                        >
                          <button
                            type="button"
                            disabled={!isPlayable || isLoadingModel}
                            onClick={() => {
                              setInspectedId(m.id);
                              if (isPlayable) void handleHotSwap(m);
                            }}
                            className={`min-w-0 flex-1 border-0 bg-transparent p-0 text-left ${
                              isPlayable && !isLoadingModel
                                ? 'cursor-pointer'
                                : 'cursor-not-allowed opacity-60'
                            }`}
                          >
                            <div className="flex flex-wrap items-center gap-2">
                              <span className="truncate text-[13.5px] font-medium text-[var(--ink)]">
                                {m.display_name}
                              </span>
                              <span className="rounded border border-[var(--line-strong)] px-1.5 py-0.5 mono text-[11px] text-[var(--ink)]">
                                {m.quant_label}
                              </span>
                              {m.anm_capable && (
                                <span className="rounded bg-[var(--pill-bg)] px-1.5 py-0.5 mono text-[11px] text-[var(--muted)]">
                                  ANM
                                </span>
                              )}
                              {isLoaded && (
                                <span className="inline-flex items-center gap-1 rounded bg-[var(--cta-bg)] px-1.5 py-0.5 text-[11px] font-medium text-[var(--cta-fg)]">
                                  <Check className="h-3 w-3" strokeWidth={2.2} />
                                  <span>Activo</span>
                                </span>
                              )}
                              {isLoadingThis && (
                                <span className="mono text-[11px] text-[var(--ink)]">
                                  Cargando…
                                </span>
                              )}
                              {isIncomplete && (
                                <span className="inline-flex items-center gap-1 text-[11px] font-medium text-[var(--ink)]">
                                  <AlertTriangle className="h-3 w-3" strokeWidth={1.75} />
                                  <span>Falta parte</span>
                                </span>
                              )}
                            </div>
                            <div className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[12px] text-[var(--muted)]">
                              <span className="mono">{m.architecture}</span>
                              {m.expert_count ? (
                                <>
                                  <span>·</span>
                                  <span className="mono tabular">
                                    {m.expert_count}E Top-{m.expert_used_count ?? 8}
                                  </span>
                                </>
                              ) : null}
                              {!isPlayable && (
                                <>
                                  <span>·</span>
                                  <span>Auxiliar ({m.model_kind})</span>
                                </>
                              )}
                              {savedProf && (
                                <>
                                  <span>·</span>
                                  <span>
                                    Perfil: {FIDELITY_META[savedProf.preferred_mode].label}{' '}
                                    {Math.round(savedProf.preferred_ctx / 1024)}K
                                  </span>
                                </>
                              )}
                            </div>
                          </button>

                          <div className="flex shrink-0 items-center gap-2.5">
                            <span className="mono text-[12.5px] font-medium text-[var(--ink)] tabular">
                              {m.file_size_gb.toFixed(2)} GB
                            </span>
                            <button
                              type="button"
                              title="Inspeccionar plan ANM y flags"
                              aria-label={`Inspeccionar plan de ${m.display_name}`}
                              onClick={() => {
                                if (inspectedId === m.id && inspectorOpen) {
                                  setInspectorOpen(false);
                                } else {
                                  setInspectedId(m.id);
                                  setInspectorOpen(true);
                                }
                              }}
                              className={`flex h-7 w-7 items-center justify-center rounded-lg border cursor-pointer transition-colors duration-150 ${
                                isInspected
                                  ? 'border-[var(--ink)] bg-[var(--surface-2)] text-[var(--ink)]'
                                  : 'border-transparent bg-transparent text-[var(--muted)] hover:border-[var(--line-strong)] hover:text-[var(--ink)]'
                              }`}
                            >
                              <SlidersHorizontal className="h-3.5 w-3.5" strokeWidth={1.75} />
                            </button>
                          </div>
                        </div>
                      );
                    })
                  )}
                </div>

                {/* Collapsible "Plan ANM y flags" Inspector */}
                <div className="border-t border-[var(--line)] bg-[var(--canvas)]/75">
                  <button
                    type="button"
                    onClick={() => setInspectorOpen((v) => !v)}
                    aria-expanded={inspectorOpen}
                    className="flex w-full items-center justify-between gap-3 border-0 bg-transparent px-5 py-2.5 text-left text-[12.5px] font-medium text-[var(--ink)] hover:bg-[var(--surface-2)]/50 cursor-pointer"
                  >
                    <span className="flex min-w-0 items-center gap-2">
                      <Terminal className="h-3.5 w-3.5 shrink-0 text-[var(--muted)]" strokeWidth={1.75} />
                      <span>Plan ANM y flags</span>
                      {inspectedModel && (
                        <span className="truncate mono text-[12px] font-normal text-[var(--muted)]">
                          · {inspectedModel.display_name}
                        </span>
                      )}
                    </span>
                    <ChevronDown
                      className={`h-3.5 w-3.5 shrink-0 text-[var(--muted)] transition-transform duration-150 ${
                        inspectorOpen ? 'rotate-180' : ''
                      }`}
                      strokeWidth={1.75}
                    />
                  </button>

                  <AnimatePresence initial={false}>
                    {inspectorOpen && inspectedModel && (
                      <motion.div
                        initial={{ opacity: 0, height: 0 }}
                        animate={{ opacity: 1, height: 'auto' }}
                        exit={{ opacity: 0, height: 0 }}
                        transition={{ duration: 0.18, ease: EASE_OUT }}
                        className="overflow-hidden border-t border-[var(--line)]"
                      >
                        <div className="max-h-[250px] space-y-3 overflow-y-auto px-5 py-3.5 text-[12.5px]">
                          {planLoading && !plan ? (
                            <p className="m-0 text-[var(--muted)]">Calculando plan ANM…</p>
                          ) : plan ? (
                            <>
                              <div className="flex flex-wrap items-baseline justify-between gap-2">
                                <span className="font-semibold text-[var(--ink)]">
                                  {plan.strategy_name}
                                </span>
                                <span className="mono text-[12px] text-[var(--muted)] tabular">
                                  {plan.memory_tier_label} · VRAM ~
                                  {(plan.est_vram_usage_mib / 1024).toFixed(1)} GiB ·{' '}
                                  {plan.est_kld_budget}
                                </span>
                              </div>

                              {plan.warnings.length > 0 && (
                                <div className="space-y-1 border-y border-[var(--line-strong)] bg-[var(--surface-2)] px-3 py-2 text-[12px] text-[var(--ink)]">
                                  {plan.warnings.map((w, i) => (
                                    <div key={i} className="flex items-start gap-2">
                                      <AlertTriangle
                                        className="mt-0.5 h-3.5 w-3.5 shrink-0"
                                        strokeWidth={1.75}
                                      />
                                      <span>{w}</span>
                                    </div>
                                  ))}
                                </div>
                              )}

                              <div className="space-y-1.5 rounded-lg bg-[var(--inset)] px-3 py-2.5 mono text-[11.5px] text-[var(--muted)]">
                                <div className="break-all">
                                  <span className="font-semibold text-[var(--ink)]">ENV:</span>{' '}
                                  {Object.keys(plan.env_vars).length > 0
                                    ? Object.entries(plan.env_vars)
                                        .map(([k, v]) => `${k}=${v}`)
                                        .join('  ')
                                    : '(ninguna — runtime estándar)'}
                                </div>
                                <div className="break-all">
                                  <span className="font-semibold text-[var(--ink)]">ARGS:</span>{' '}
                                  {plan.cli_args_preview.join(' ')}
                                </div>
                              </div>

                              <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5">
                                <button
                                  type="button"
                                  onClick={() => void handleSaveProfile()}
                                  className="anm-btn anm-btn-sm anm-btn-ghost"
                                >
                                  <Bookmark className="h-3.5 w-3.5" strokeWidth={1.75} />
                                  <span>Guardar perfil</span>
                                </button>
                                <button
                                  type="button"
                                  disabled={
                                    isLoadingModel ||
                                    inspectedModel.model_kind === 'lora_adapter' ||
                                    inspectedModel.model_kind === 'draft'
                                  }
                                  onClick={() => void handleHotSwap(inspectedModel)}
                                  className="anm-btn anm-btn-sm anm-btn-primary"
                                >
                                  <Play className="h-3.5 w-3.5" strokeWidth={1.75} />
                                  <span>
                                    {activeModel?.id === inspectedModel.id
                                      ? 'Recargar con este plan'
                                      : 'Cargar en GPU'}
                                  </span>
                                </button>
                              </div>
                            </>
                          ) : (
                            <p className="m-0 text-[var(--muted)]">
                              No se pudo calcular el plan para este archivo.
                            </p>
                          )}
                        </div>
                      </motion.div>
                    )}
                  </AnimatePresence>
                </div>
              </>
            )}
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
