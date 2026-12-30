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
import {
  FIDELITY_META,
  describeModelCompat,
  filterModels,
  type FidelityMode,
} from '../lib/formatters';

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
const KIND_TABS: { id: 'all' | 'moe' | 'dense'; label: string }[] = [
  { id: 'all', label: 'Todos' },
  { id: 'moe', label: 'MoE · ANM' },
  { id: 'dense', label: 'Densos' },
];

const EASE_OUT: [number, number, number, number] = [0.23, 1, 0.32, 1];

function formatCtxLabel(ctx: number): string {
  if (ctx >= 1_048_576) return '1M';
  return `${Math.round(ctx / 1024)}K`;
}

function ctxChoicesForModel(model: GgufModelInfo | null | undefined): { value: number; label: string }[] {
  const maxCtx = Math.min(model?.context_length ?? 32768, 1_048_576);
  const candidates =
    maxCtx >= 1_048_576
      ? [4096, 16384, 65536, 262144, 1_048_576]
      : maxCtx >= 262144
        ? [4096, 16384, 65536, 262144]
        : maxCtx >= 65536
          ? [4096, 8192, 16384, 32768, 65536]
          : [4096, 8192, 16384, 32768];
  return candidates
    .filter((v) => v <= Math.max(maxCtx, 4096))
    .map((value) => ({ value, label: formatCtxLabel(value) }));
}

function recommendedCtxForModel(
  model: GgufModelInfo | undefined,
  profiles: Record<string, SavedModelProfile>,
): number {
  if (!model) return 16384;
  const saved = profiles[model.id];
  if (saved?.preferred_ctx) return saved.preferred_ctx;
  if (model.model_kind === 'dense' && (model.context_length ?? 0) >= 1_048_576) return 1_048_576;
  if (model.model_kind === 'dense' && model.file_size_gb >= 5.5) return 4096;
  if (model.model_kind === 'moe' && model.attention_kind === 'standard_gqa') return 8192;
  return 16384;
}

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
    () => runtime?.active_plan?.ctx_size ?? recommendedCtxForModel(models[0], profiles),
  );
  const [selectedId, setSelectedId] = useState<string>(
    () => runtime?.active_model?.id ?? models[0]?.id ?? '',
  );
  const [flagsOpen, setFlagsOpen] = useState(false);
  const [plan, setPlan] = useState<ExecutionPlan | null>(null);
  const [planLoading, setPlanLoading] = useState(false);
  const [refreshing, setRefreshing] = useState(false);

  const searchRef = useRef<HTMLInputElement | null>(null);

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
    } else {
      const target = models.find((m) => m.id === selectedId) ?? models[0];
      if (target) setDraftCtx(recommendedCtxForModel(target, profiles));
    }
    if (runtime?.active_model?.id) {
      setSelectedId(runtime.active_model.id);
    } else if (!selectedId && models[0]?.id) {
      setSelectedId(models[0].id);
    }
    const t = window.setTimeout(() => {
      if (provKind === 'local_anm') searchRef.current?.focus();
    }, 30);
    return () => window.clearTimeout(t);
  }, [
    open,
    runtime?.active_model?.id,
    runtime?.active_plan?.fidelity_mode,
    runtime?.active_plan?.ctx_size,
    selectedMode,
    models,
    selectedId,
    provKind,
  ]);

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

  const selectedModel = useMemo(
    () => models.find((m) => m.id === selectedId) ?? filtered[0] ?? models[0] ?? null,
    [models, filtered, selectedId],
  );

  // Live ANM-v13.1 plan preview for the currently selected model
  useEffect(() => {
    if (!open || !selectedModel || provKind !== 'local_anm') {
      return;
    }
    let cancelled = false;
    setPlanLoading(true);
    const supportsModes =
      selectedModel.anm_capable || (selectedModel.model_kind === 'dense' && draftCtx >= 65536);
    const effectiveMode: FidelityMode = supportsModes ? draftMode : 'precision';
    api
      .planModel(selectedModel.id, effectiveMode, draftCtx)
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
  }, [open, selectedModel, draftMode, draftCtx, provKind]);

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
          ? 'Proveedor: Motor Local ANM-v13.1.'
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

  const handleSelectRow = (model: GgufModelInfo) => {
    setSelectedId(model.id);
    const saved = profiles[model.id];
    if (saved) {
      setDraftMode(saved.preferred_mode);
      setDraftCtx(saved.preferred_ctx);
    } else {
      setDraftCtx(recommendedCtxForModel(model, profiles));
    }
  };

  const handleHotSwap = async (model: GgufModelInfo) => {
    if (model.supported_by_engine === false) {
      toast.error(`Arquitectura '${model.architecture}' no soportada por este motor.`);
      return;
    }
    if (model.model_kind === 'lora_adapter' || model.model_kind === 'draft') {
      toast.error('Este archivo es un auxiliar (LoRA/Draft), no un modelo principal.');
      return;
    }
    const supportsModes =
      model.anm_capable || (model.model_kind === 'dense' && draftCtx >= 65536);
    const targetMode: FidelityMode = supportsModes ? draftMode : 'precision';
    if (!supportsModes && draftMode !== 'precision') {
      toast('Modelo denso sin PageKV: aplicado en modo Precisión (CUDA exacto).');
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
    if (!selectedModel) return;
    const supportsModes =
      selectedModel.anm_capable ||
      Boolean(plan?.anm_active) ||
      (selectedModel.model_kind === 'dense' && draftCtx >= 65536);
    const effectiveMode: FidelityMode = supportsModes ? draftMode : 'precision';
    try {
      const saved = await api.saveProfile(selectedModel.id, effectiveMode, draftCtx);
      onProfileSaved(saved);
      toast.success(`Perfil guardado para ${selectedModel.display_name}.`);
    } catch (e) {
      toast.error(e instanceof Error ? e.message : 'No se pudo guardar perfil');
    }
  };

  const activeModel = runtime?.phase === 'ready' ? runtime.active_model : null;
  const selectedPlayable =
    selectedModel != null &&
    selectedModel.model_kind !== 'lora_adapter' &&
    selectedModel.model_kind !== 'draft';
  const selectedCompat = describeModelCompat(selectedModel);

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.15, ease: EASE_OUT }}
          onClick={onClose}
          className="fixed inset-0 z-50 flex items-start justify-center bg-black/60 px-3 pt-[5vh] backdrop-blur-xs sm:px-5"
          role="dialog"
          aria-modal="true"
          aria-label="Selector de modelos y planificador ANM-v13.1"
        >
          <motion.div
            initial={{ opacity: 0, y: -8, scale: 0.98 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: -6, scale: 0.98 }}
            transition={{ duration: 0.18, ease: EASE_OUT }}
            onClick={(e) => e.stopPropagation()}
            className="flex max-h-[88vh] w-full max-w-[900px] flex-col overflow-hidden rounded-2xl border border-[var(--line-strong)] bg-[var(--surface)] shadow-2xl"
            style={{ boxShadow: 'var(--specular), 0 28px 70px rgba(0, 0, 0, 0.55)' }}
          >
            {/* Header */}
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--line)] px-5 py-3.5">
              <div className="flex items-center gap-3.5">
                <h2 className="m-0 text-[15px] font-semibold tracking-[-0.015em] text-[var(--ink)]">
                  Modelos y Motor ANM-v13.1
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
                          active
                            ? 'text-[var(--cta-fg)]'
                            : 'bg-transparent text-[var(--muted)] hover:text-[var(--ink)]'
                        }`}
                      >
                        {active && (
                          <motion.span
                            layoutId="anm-switcher-provider-pill"
                            transition={{ type: 'spring', stiffness: 540, damping: 38 }}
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
                className="space-y-4 p-6"
              >
                <p className="m-0 max-w-[62ch] text-[13.5px] leading-relaxed text-[var(--muted)]">
                  Conecta DeepSeek, OpenAI o cualquier endpoint compatible con{' '}
                  <code className="mono text-[var(--ink)]">/v1/chat/completions</code> manteniendo
                  tu GPU local en 0 MiB.
                </p>
                <div className="grid grid-cols-1 gap-3.5 sm:grid-cols-2">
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
                <div className="flex items-center justify-end gap-2 pt-2">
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
              /* Two-Pane Spotlight Studio: Model List (Left) + Live ANM-v13.1 Plan Studio (Right) */
              <div className="grid min-h-0 flex-1 grid-cols-1 overflow-y-auto md:grid-cols-12 md:overflow-hidden">
                {/* LEFT PANE: Search + Underlined Tabs + Scannable Model List */}
                <div className="flex min-h-0 flex-col border-b border-[var(--line)] md:col-span-7 md:border-r md:border-b-0">
                  <div className="space-y-3 border-b border-[var(--line)] px-5 pt-3.5 pb-0">
                    <div className="relative">
                      <Search
                        className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--subtle)]"
                        strokeWidth={1.75}
                      />
                      <input
                        ref={searchRef}
                        type="search"
                        value={query}
                        onChange={(e) => setQuery(e.target.value)}
                        placeholder="Buscar modelo GGUF, arquitectura o cuantización…"
                        aria-label="Filtrar modelos locales"
                        className="anm-input !min-h-[36px] w-full !pl-9 text-[13px]"
                      />
                    </div>

                    <div className="flex items-center justify-between gap-2">
                      <div
                        className="flex items-center gap-4"
                        role="tablist"
                        aria-label="Filtrar por tipo de modelo"
                      >
                        {KIND_TABS.map((t) => {
                          const active = kindFilter === t.id;
                          return (
                            <button
                              key={t.id}
                              type="button"
                              role="tab"
                              aria-selected={active}
                              onClick={() => setKindFilter(t.id)}
                              className={`relative pb-2.5 text-[12.5px] font-medium border-0 bg-transparent cursor-pointer transition-colors duration-150 ${
                                active
                                  ? 'text-[var(--ink)]'
                                  : 'text-[var(--muted)] hover:text-[var(--ink)]'
                              }`}
                            >
                              {t.label}
                              {active && (
                                <motion.span
                                  layoutId="anm-switcher-kind-underline"
                                  transition={{ type: 'spring', stiffness: 520, damping: 38 }}
                                  className="absolute right-0 bottom-0 left-0 h-[1.5px] bg-[var(--ink)]"
                                />
                              )}
                            </button>
                          );
                        })}
                      </div>
                      <span className="pb-2 mono text-[11.5px] text-[var(--subtle)] tabular">
                        {filtered.length} GGUF{filtered.length === 1 ? '' : 's'}
                      </span>
                    </div>
                  </div>

                  <div className="max-h-[300px] min-h-0 flex-1 divide-y divide-[var(--line)] overflow-y-auto md:max-h-none">
                    {filtered.length === 0 ? (
                      <p className="py-12 text-center text-[13.5px] text-[var(--muted)]">
                        No hay archivos GGUF locales con ese filtro.
                      </p>
                    ) : (
                      filtered.map((m) => {
                        const isLoaded = activeModel?.id === m.id;
                        const isSelected = selectedModel?.id === m.id;
                        const isLoadingThis = isLoadingModel && loadingModelId === m.id;
                        const isPlayable =
                          m.model_kind !== 'lora_adapter' && m.model_kind !== 'draft';
                        const isIncomplete = m.adapter_support.includes('Incompleto');
                        const compat = describeModelCompat(m);
                        const savedProf = profiles[m.id];

                        return (
                          <div
                            key={m.id}
                            role="button"
                            tabIndex={0}
                            onClick={() => handleSelectRow(m)}
                            onDoubleClick={() => {
                              if (isPlayable && !isLoadingModel) void handleHotSwap(m);
                            }}
                            onKeyDown={(e) => {
                              if (e.key === 'Enter') {
                                if (isSelected && isPlayable && !isLoadingModel) {
                                  void handleHotSwap(m);
                                } else {
                                  handleSelectRow(m);
                                }
                              }
                            }}
                            className={`group relative flex items-center justify-between gap-3 px-5 py-3 text-left transition-colors duration-125 cursor-pointer outline-none focus-visible:bg-[var(--surface-2)] ${
                              isSelected
                                ? 'bg-[var(--surface-2)]'
                                : 'bg-transparent hover:bg-[var(--surface-2)]/50'
                            }`}
                          >
                            {isSelected && (
                              <span
                                className="absolute top-2 bottom-2 left-0 w-[2px] rounded-r bg-[var(--ink)]"
                                aria-hidden="true"
                              />
                            )}

                            <div className="min-w-0 flex-1">
                              <div className="flex flex-wrap items-center gap-1.5">
                                <span className="truncate text-[13.5px] font-medium text-[var(--ink)]">
                                  {m.display_name}
                                </span>
                                <span className="rounded border border-[var(--line-strong)] px-1.5 py-0.5 mono text-[10.5px] font-medium text-[var(--ink)]">
                                  {m.quant_label}
                                </span>
                                <span
                                  className={`rounded px-1.5 py-0.5 mono text-[10.5px] ${
                                    compat.tone === 'strong'
                                      ? 'bg-[var(--pill-active-bg)] text-[var(--ink)] font-medium'
                                      : 'bg-[var(--pill-bg)] text-[var(--muted)]'
                                  }`}
                                >
                                  {compat.tag}
                                </span>
                                {isLoaded && (
                                  <span className="inline-flex items-center gap-1 rounded bg-[var(--cta-bg)] px-1.5 py-0.5 text-[10.5px] font-semibold text-[var(--cta-fg)]">
                                    <Check className="h-2.5 w-2.5" strokeWidth={2.4} />
                                    <span>Activo</span>
                                  </span>
                                )}
                                {isLoadingThis && (
                                  <span className="mono text-[11px] text-[var(--ink)]">
                                    Cargando…
                                  </span>
                                )}
                                {isIncomplete && (
                                  <span className="inline-flex items-center gap-1 text-[11px] text-[var(--ink)]">
                                    <AlertTriangle className="h-3 w-3" strokeWidth={1.75} />
                                    <span>Incompleto</span>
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
                                {savedProf && (
                                  <>
                                    <span>·</span>
                                    <span>
                                      {FIDELITY_META[savedProf.preferred_mode].label}{' '}
                                      {formatCtxLabel(savedProf.preferred_ctx)}
                                    </span>
                                  </>
                                )}
                              </div>
                            </div>

                            <div className="flex shrink-0 items-center gap-2.5">
                              <span className="mono text-[12.5px] font-medium text-[var(--ink)] tabular">
                                {m.file_size_gb.toFixed(2)} GB
                              </span>
                              {isPlayable && (
                                <button
                                  type="button"
                                  disabled={isLoadingModel}
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    void handleHotSwap(m);
                                  }}
                                  aria-label={`Cargar ${m.display_name}`}
                                  className={`anm-btn anm-btn-sm !min-h-[28px] !px-2.5 text-[11.5px] transition-opacity duration-125 ${
                                    isSelected
                                      ? 'anm-btn-primary opacity-100'
                                      : 'opacity-0 group-hover:opacity-100 focus:opacity-100'
                                  }`}
                                >
                                  <Play className="h-3 w-3" strokeWidth={2} />
                                  <span>{isLoaded ? 'Recargar' : 'Cargar'}</span>
                                </button>
                              )}
                            </div>
                          </div>
                        );
                      })
                    )}
                  </div>
                </div>

                {/* RIGHT PANE: Live ANM-v13.1 Execution Studio */}
                <div className="flex min-h-0 flex-col justify-between bg-[var(--canvas)]/70 md:col-span-5">
                  {!selectedModel ? (
                    <div className="flex flex-1 items-center justify-center p-6 text-center text-[13px] text-[var(--muted)]">
                      Selecciona un modelo local para revisar su plan ANM-v13.1.
                    </div>
                  ) : (
                    <>
                      <div className="min-h-0 flex-1 space-y-5 overflow-y-auto p-5">
                        {/* Model Identity */}
                        <div>
                          <div className="flex items-center justify-between gap-2">
                            <span className="mono text-[11.5px] text-[var(--muted)]">
                              {selectedModel.architecture} · {selectedModel.file_size_gb.toFixed(2)}{' '}
                              GB
                            </span>
                            <span className="rounded border border-[var(--line-strong)] px-1.5 py-0.5 mono text-[11px] font-medium text-[var(--ink)]">
                              {selectedCompat.tag}
                            </span>
                          </div>
                          <h3 className="mt-1.5 mb-0 text-[15px] font-semibold tracking-[-0.015em] text-[var(--ink)] break-words">
                            {selectedModel.display_name}
                          </h3>
                          <p className="mt-1 mb-0 text-[12px] text-[var(--muted)]">
                            {selectedModel.adapter_support}
                          </p>
                        </div>

                        {/* Fidelity 2x2 Tactile Grid — zero text clipping */}
                        <div className="space-y-2">
                          <div className="flex items-baseline justify-between">
                            <span className="text-[12px] font-medium text-[var(--muted)]">
                              Perfil ANM-v13.1
                            </span>
                            {!selectedModel.anm_capable && !(plan?.anm_active || draftCtx >= 65536) && (
                              <span className="mono text-[11px] text-[var(--subtle)]">
                                Denso: Precisión
                              </span>
                            )}
                            {!selectedModel.anm_capable && (plan?.anm_active || draftCtx >= 65536) && (
                              <span className="mono text-[11px] text-[var(--subtle)]">
                                PageKV v3: 4K / 2K
                              </span>
                            )}
                          </div>
                          <div
                            role="radiogroup"
                            aria-label="Modo de fidelidad ANM-v13.1"
                            className="grid grid-cols-2 gap-1.5"
                          >
                            {MODES.map((m) => {
                              const allowModes =
                                selectedModel.anm_capable ||
                                Boolean(plan?.anm_active) ||
                                (selectedModel.model_kind === 'dense' && draftCtx >= 65536);
                              const effectiveSelected = allowModes
                                ? draftMode === m
                                : m === 'precision';
                              const lockedOut = !allowModes && m !== 'precision';
                              const meta = FIDELITY_META[m];
                              return (
                                <button
                                  key={m}
                                  type="button"
                                  role="radio"
                                  aria-checked={effectiveSelected}
                                  disabled={lockedOut}
                                  onClick={() => handleModeClick(m)}
                                  className={`flex flex-col items-start rounded-xl border px-3 py-2 text-left transition-[background-color,border-color,color,transform] duration-150 ${
                                    lockedOut
                                      ? 'opacity-35 cursor-not-allowed border-[var(--line)] bg-transparent text-[var(--muted)]'
                                      : effectiveSelected
                                        ? 'border-[var(--cta-bg)] bg-[var(--cta-bg)] text-[var(--cta-fg)] cursor-pointer active:scale-[0.98]'
                                        : 'border-[var(--line)] bg-[var(--surface)]/80 text-[var(--ink)] hover:border-[var(--line-strong)] cursor-pointer active:scale-[0.98]'
                                  }`}
                                >
                                  <span className="text-[12.5px] font-semibold leading-tight">
                                    {meta.label}
                                  </span>
                                  <span
                                    className={`mt-0.5 mono text-[11px] tabular ${
                                      effectiveSelected ? 'opacity-80' : 'text-[var(--muted)]'
                                    }`}
                                  >
                                    {meta.badge}
                                  </span>
                                </button>
                              );
                            })}
                          </div>
                        </div>

                        {/* Context Size Selector */}
                        <div className="space-y-2">
                          <div className="flex items-baseline justify-between">
                            <span className="text-[12px] font-medium text-[var(--muted)]">
                              Ventana de contexto
                            </span>
                            {selectedModel.context_length && selectedModel.context_length >= 131072 && (
                              <span className="mono text-[11px] text-[var(--subtle)]">
                                Máx nativo {formatCtxLabel(selectedModel.context_length)}
                              </span>
                            )}
                          </div>
                          {(() => {
                            const choices = ctxChoicesForModel(selectedModel);
                            const gridCols = choices.length >= 5 ? 'grid-cols-5' : 'grid-cols-4';
                            return (
                              <div
                                role="radiogroup"
                                aria-label="Ventana de contexto"
                                className={`grid ${gridCols} gap-1 rounded-xl bg-[var(--inset)] p-1`}
                              >
                                {choices.map((c) => {
                                  const active = draftCtx === c.value;
                                  return (
                                    <button
                                      key={c.value}
                                      type="button"
                                      role="radio"
                                      aria-checked={active}
                                      onClick={() => setDraftCtx(c.value)}
                                      className={`min-h-[30px] rounded-lg mono text-[12px] font-medium border-0 cursor-pointer transition-[background-color,color,transform] duration-150 active:scale-[0.97] ${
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
                            );
                          })()}
                        </div>

                        {/* Live Execution Plan Summary */}
                        <div className="space-y-2.5 border-t border-[var(--line)] pt-4 text-[12.5px]">
                          {planLoading && !plan ? (
                            <p className="m-0 text-[var(--muted)]">Calculando plan ANM-v13.1…</p>
                          ) : plan ? (
                            <>
                              <dl className="m-0 space-y-2">
                                <div className="flex items-baseline justify-between gap-2">
                                  <dt className="text-[var(--subtle)]">Estrategia</dt>
                                  <dd className="m-0 text-right font-medium text-[var(--ink)]">
                                    {plan.strategy_name}
                                  </dd>
                                </div>
                                <div className="flex items-baseline justify-between gap-2">
                                  <dt className="text-[var(--subtle)]">Memoria</dt>
                                  <dd className="m-0 text-right mono text-[12px] text-[var(--ink)]">
                                    {plan.memory_tier_label}
                                  </dd>
                                </div>
                                <div className="flex items-baseline justify-between gap-2">
                                  <dt className="text-[var(--subtle)]">VRAM estimada</dt>
                                  <dd className="m-0 text-right mono text-[12px] text-[var(--ink)] tabular">
                                    ~{(plan.est_vram_usage_mib / 1024).toFixed(1)} GiB
                                    {plan.moe_cache_mib
                                      ? ` (caché ${(plan.moe_cache_mib / 1024).toFixed(1)} GiB)`
                                      : ''}
                                  </dd>
                                </div>
                                <div className="flex items-baseline justify-between gap-2">
                                  <dt className="text-[var(--subtle)]">Presupuesto KLD</dt>
                                  <dd className="m-0 text-right mono text-[12px] text-[var(--muted)] tabular">
                                    {plan.est_kld_budget}
                                  </dd>
                                </div>
                              </dl>

                              {plan.warnings.length > 0 && (
                                <div className="space-y-1.5 rounded-xl border border-[var(--line-strong)] bg-[var(--surface-2)] px-3 py-2.5 text-[12px] leading-snug text-[var(--ink)]">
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

                              {/* Collapsible ENV & CLI flags disclosure */}
                              <div className="pt-1">
                                <button
                                  type="button"
                                  onClick={() => setFlagsOpen((v) => !v)}
                                  aria-expanded={flagsOpen}
                                  className="inline-flex items-center gap-1.5 border-0 bg-transparent p-0 text-[12px] font-medium text-[var(--muted)] hover:text-[var(--ink)] cursor-pointer"
                                >
                                  <Terminal className="h-3.5 w-3.5" strokeWidth={1.75} />
                                  <span>Variables ENV y flags</span>
                                  <ChevronDown
                                    className={`h-3.5 w-3.5 transition-transform duration-150 ${
                                      flagsOpen ? 'rotate-180' : ''
                                    }`}
                                    strokeWidth={1.75}
                                  />
                                </button>

                                {flagsOpen && (
                                  <div className="mt-2 space-y-1.5 rounded-xl bg-[var(--inset)] p-3 mono text-[11px] leading-relaxed text-[var(--muted)]">
                                    <div className="break-all">
                                      <span className="font-semibold text-[var(--ink)]">ENV:</span>{' '}
                                      {Object.keys(plan.env_vars).length > 0
                                        ? Object.entries(plan.env_vars)
                                            .map(([k, v]) => `${k}=${v}`)
                                            .join('  ')
                                        : '(runtime estándar)'}
                                    </div>
                                    <div className="break-all">
                                      <span className="font-semibold text-[var(--ink)]">ARGS:</span>{' '}
                                      {plan.cli_args_preview.join(' ')}
                                    </div>
                                  </div>
                                )}
                              </div>
                            </>
                          ) : null}
                        </div>
                      </div>

                      {/* Sticky Footer CTA */}
                      <div className="flex items-center justify-between gap-2 border-t border-[var(--line)] bg-[var(--surface)]/80 px-5 py-3.5">
                        <button
                          type="button"
                          onClick={() => void handleSaveProfile()}
                          className="anm-btn anm-btn-sm anm-btn-ghost"
                        >
                          <Bookmark className="h-3.5 w-3.5" strokeWidth={1.75} />
                          <span>Guardar</span>
                        </button>
                        <button
                          type="button"
                          disabled={!selectedPlayable || isLoadingModel}
                          onClick={() => void handleHotSwap(selectedModel)}
                          className="anm-btn anm-btn-sm anm-btn-primary"
                        >
                          <Play className="h-3.5 w-3.5" strokeWidth={1.9} />
                          <span>
                            {activeModel?.id === selectedModel.id
                              ? 'Aplicar y recargar'
                              : 'Cargar en GPU'}
                          </span>
                        </button>
                      </div>
                    </>
                  )}
                </div>
              </div>
            )}
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
