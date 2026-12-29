import { useMemo, useState } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import {
  Check,
  ChevronDown,
  Download,
  ExternalLink,
  HardDrive,
  Heart,
  Layers,
  Lock,
  Play,
  RotateCcw,
  Search,
  Trash2,
  X,
} from 'lucide-react';
import { toast } from 'sonner';
import {
  api,
  type DownloadJob,
  type GgufModelInfo,
  type HardwareProfile,
  type HfGgufFile,
  type HfRepoHit,
} from '../lib/api';
import {
  formatBytes,
  formatCompactCount,
  formatEta,
  formatMibAsGib,
  formatShardBadge,
  groupHfFiles,
  splitRepoId,
} from '../lib/formatters';

interface HfHubTabProps {
  hardware: HardwareProfile | null;
  models: GgufModelInfo[];
  downloads: DownloadJob[];
  onStartDownload: (
    repoId: string,
    filePath: string,
    shardPaths?: string[],
    totalBytes?: number,
  ) => Promise<void>;
  onCancelDownload: (jobId: string) => Promise<void>;
  onClearFinished: () => Promise<void>;
  onLoadDownloaded: (targetPath: string) => Promise<void>;
}

const QUICK_CATEGORIES = [
  { label: 'gpt-oss-20b', q: 'gpt-oss-20b GGUF' },
  { label: 'DeepSeek-V2-Lite', q: 'DeepSeek-V2-Lite GGUF' },
  { label: 'Nemotron-3 Nano', q: 'Nemotron-3-Nano GGUF' },
  { label: 'Mixtral-8x7B', q: 'Mixtral-8x7B GGUF' },
  { label: 'LFM2-MoE', q: 'LFM2 MoE GGUF' },
  { label: 'Qwen3.5-35B-A3B', q: 'Qwen3.5-35B-A3B GGUF' },
  { label: 'GLM-4.7-Flash', q: 'GLM-4.7-Flash GGUF' },
];

const EASE_OUT: [number, number, number, number] = [0.23, 1, 0.32, 1];

export function HfHubTab({
  hardware,
  models,
  downloads,
  onStartDownload,
  onCancelDownload,
  onClearFinished,
  onLoadDownloaded,
}: HfHubTabProps) {
  const [query, setQuery] = useState('Qwen3-30B-A3B');
  const [repos, setRepos] = useState<HfRepoHit[]>([]);
  const [searching, setSearching] = useState(false);
  const [selectedRepo, setSelectedRepo] = useState<string | null>(null);
  const [files, setFiles] = useState<HfGgufFile[]>([]);
  const [loadingFiles, setLoadingFiles] = useState(false);
  const [queueCollapsed, setQueueCollapsed] = useState(false);
  const [otherOpen, setOtherOpen] = useState(false);

  const runSearch = async (q: string) => {
    setSearching(true);
    try {
      const res = await api.hfSearch(q);
      setRepos(res.repos);
      if (res.repos.length > 0) {
        void inspectRepo(res.repos[0].id);
      } else {
        setSelectedRepo(null);
        setFiles([]);
      }
    } catch (e) {
      toast.error(e instanceof Error ? e.message : 'Error buscando en Hugging Face');
    } finally {
      setSearching(false);
    }
  };

  const inspectRepo = async (repoId: string) => {
    setSelectedRepo(repoId);
    setLoadingFiles(true);
    setOtherOpen(false);
    try {
      const res = await api.hfFiles(repoId);
      setFiles(res.files);
    } catch (e) {
      setFiles([]);
      toast.error(e instanceof Error ? e.message : 'No se pudo listar los archivos GGUF');
    } finally {
      setLoadingFiles(false);
    }
  };

  const activeJobs = useMemo(
    () => downloads.filter((d) => d.state === 'downloading' || d.state === 'queued'),
    [downloads],
  );
  const finishedJobs = useMemo(
    () => downloads.filter((d) => d.state !== 'downloading' && d.state !== 'queued'),
    [downloads],
  );
  const jobsByKey = useMemo(() => {
    const map = new Map<string, DownloadJob>();
    for (const j of downloads) {
      map.set(j.job_id, j);
    }
    return map;
  }, [downloads]);

  const grouped = useMemo(() => groupHfFiles(files), [files]);

  const findLocalMatch = (file: HfGgufFile): GgufModelInfo | undefined => {
    const leaf = (file.path.split('/').pop() || file.file_name).toLowerCase();
    return models.find((m) => m.file_name.toLowerCase() === leaf);
  };

  const renderFileRow = (f: HfGgufFile) => {
    const jobKey = `${f.repo_id}::${f.path}`;
    const job = jobsByKey.get(jobKey);
    const isRunning = job?.state === 'downloading' || job?.state === 'queued';
    const isDone = f.already_local || job?.state === 'completed';
    const shardBadge = formatShardBadge(f.shard_count);
    const localMatch = isDone ? findLocalMatch(f) : undefined;
    const probe = f.probe;
    const unsupportedArch = probe ? !probe.supported_by_engine : false;
    const probeBadge = probe
      ? !probe.supported_by_engine
        ? `Arch no soportada: ${probe.architecture}`
        : probe.is_auxiliary
          ? `Auxiliar · ${probe.block_count ?? 0}L`
          : probe.model_kind === 'moe'
            ? `MoE · ${probe.architecture}${probe.expert_count ? ` · ${probe.expert_count}E` : ''}${probe.expert_used_count ? ` Top-${probe.expert_used_count}` : ''}`
            : `Denso · ${probe.architecture}${probe.block_count ? ` · ${probe.block_count}L` : ''}`
      : null;

    const slashIdx = f.path.lastIndexOf('/');
    const subdir = slashIdx > 0 ? f.path.slice(0, slashIdx) : '';
    const displaySubpath = subdir ? `${subdir}/${f.file_name}` : f.file_name;

    return (
      <div
        key={f.path}
        className="flex flex-col gap-2.5 py-3.5 sm:flex-row sm:items-center sm:justify-between"
      >
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <span className="rounded border border-[var(--line-strong)] bg-[var(--surface)] px-1.5 py-0.5 mono text-[11.5px] font-semibold text-[var(--ink)]">
              {f.quant_label}
            </span>
            <span className="mono text-[13px] font-semibold text-[var(--ink)] tabular">
              {f.size_gb.toFixed(2)} GB
            </span>
            {probeBadge && (
              <span
                className={`rounded px-1.5 py-0.5 mono text-[11px] ${
                  unsupportedArch
                    ? 'border border-[var(--line-strong)] bg-[var(--surface-2)] text-[var(--muted)] line-through'
                    : 'bg-[var(--pill-bg)] text-[var(--ink)]'
                }`}
              >
                {probeBadge}
              </span>
            )}
            {shardBadge && (
              <span className="inline-flex items-center gap-1 rounded bg-[var(--pill-bg)] px-1.5 py-0.5 mono text-[11px] text-[var(--muted)]">
                <Layers className="h-3 w-3" strokeWidth={1.75} />
                <span>{shardBadge}</span>
              </span>
            )}
            <span className="text-[12px] text-[var(--muted)]">{f.fit.label}</span>
          </div>
          <div
            className="mt-1 truncate mono text-[11.5px] text-[var(--subtle)]"
            title={displaySubpath}
          >
            {displaySubpath}
          </div>
        </div>

        <div className="flex shrink-0 items-center gap-2">
          {isRunning && job ? (
            <div className="flex items-center gap-2">
              <span className="mono text-[12px] font-medium text-[var(--ink)] tabular whitespace-nowrap">
                {job.progress_pct.toFixed(0)}%
                {job.speed_mb_s > 0 ? ` · ${job.speed_mb_s.toFixed(1)} MB/s` : ''}
              </span>
              <button
                type="button"
                onClick={() => void onCancelDownload(job.job_id)}
                aria-label={`Cancelar descarga de ${f.file_name}`}
                className="flex h-8 w-8 items-center justify-center rounded-lg border border-[var(--line-strong)] bg-transparent text-[var(--muted)] hover:bg-[var(--surface-2)] hover:text-[var(--ink)] cursor-pointer"
              >
                <X className="h-3.5 w-3.5" strokeWidth={1.75} />
              </button>
            </div>
          ) : isDone ? (
            <div className="flex items-center gap-2">
              <span className="inline-flex items-center gap-1 text-[12px] font-medium text-[var(--muted)]">
                <Check className="h-3.5 w-3.5 text-[var(--ink)]" strokeWidth={2} />
                <span>Local</span>
              </span>
              {localMatch && (
                <button
                  type="button"
                  onClick={() => void onLoadDownloaded(localMatch.path)}
                  className="anm-btn anm-btn-sm anm-btn-primary"
                >
                  <Play className="h-3 w-3" strokeWidth={2} />
                  <span>Cargar</span>
                </button>
              )}
            </div>
          ) : unsupportedArch ? (
            <span className="mono text-[11.5px] text-[var(--subtle)]">No soportado</span>
          ) : !f.fit.fits_disk ? (
            <span className="mono text-[12px] text-[var(--subtle)]">Sin espacio</span>
          ) : (
            <button
              type="button"
              onClick={() => void onStartDownload(f.repo_id, f.path, f.shard_paths, f.size_bytes)}
              className={`anm-btn anm-btn-sm ${f.is_auxiliary ? '' : 'anm-btn-primary'}`}
            >
              <Download className="h-3.5 w-3.5" strokeWidth={1.75} />
              <span>
                {job?.state === 'cancelled' || job?.state === 'error' ? 'Reanudar' : 'Descargar'}
              </span>
            </button>
          )}
        </div>
      </div>
    );
  };

  const selectedParts = selectedRepo ? splitRepoId(selectedRepo) : null;
  const showQueueBody = activeJobs.length > 0 || !queueCollapsed;

  return (
    <div className="mx-auto max-w-6xl space-y-6">
      {/* Clean Editorial Header + Inline Hardware Strip */}
      <div className="space-y-4">
        <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[var(--line)] pb-4">
          <div>
            <h1 className="m-0 text-[22px] font-semibold tracking-[-0.025em] text-[var(--ink)]">
              Descargar modelos GGUF
            </h1>
            <p className="mt-1 mb-0 text-[13.5px] text-[var(--muted)]">
              Evalúa compatibilidad ANM-v13.1 contra tu VRAM, RAM libre y disco antes de descargar.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[12.5px] text-[var(--muted)] tabular">
            <span>
              VRAM{' '}
              <strong className="mono font-medium text-[var(--ink)]">
                {hardware?.gpu.detected ? formatMibAsGib(hardware.gpu.vram_total_mib) : 'CPU'}
              </strong>
            </span>
            <span>
              RAM{' '}
              <strong className="mono font-medium text-[var(--ink)]">
                {hardware
                  ? `${formatMibAsGib(hardware.ram_available_mib)} / ${formatMibAsGib(hardware.ram_total_mib)}`
                  : '—'}
              </strong>
            </span>
            <span className="inline-flex items-center gap-1">
              <HardDrive className="h-3.5 w-3.5 text-[var(--subtle)]" strokeWidth={1.75} />
              <strong className="mono font-medium text-[var(--ink)]">
                {hardware ? `${hardware.disk_free_gb.toFixed(1)} GB` : '—'}
              </strong>
            </span>
          </div>
        </div>

        {/* Search Input + Quick Family Chips */}
        <form
          onSubmit={(e) => {
            e.preventDefault();
            void runSearch(query);
          }}
          className="flex flex-col gap-2.5 sm:flex-row"
        >
          <div className="relative flex-1">
            <Search
              className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-[var(--subtle)]"
              strokeWidth={1.75}
            />
            <input
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Buscar en Hugging Face Hub (ej. Qwen3.5, GLM-4.7, Mixtral, DeepSeek)…"
              aria-label="Buscar repositorios GGUF en Hugging Face"
              className="anm-input !min-h-[42px] w-full !pl-10 text-[14px]"
            />
          </div>
          <button
            type="submit"
            disabled={searching}
            className="anm-btn anm-btn-primary !min-h-[42px] !px-5"
          >
            <span>{searching ? 'Buscando…' : 'Buscar'}</span>
          </button>
        </form>

        <div
          className="flex flex-wrap items-center gap-1.5"
          role="group"
          aria-label="Modelos destacados"
        >
          {QUICK_CATEGORIES.map((cat) => {
            const active = query.toLowerCase() === cat.q.toLowerCase();
            return (
              <button
                key={cat.label}
                type="button"
                onClick={() => {
                  setQuery(cat.q);
                  void runSearch(cat.q);
                }}
                className={`min-h-[30px] shrink-0 whitespace-nowrap rounded-full border px-3 text-[12px] font-medium cursor-pointer transition-[border-color,color,background-color,transform] duration-150 active:scale-[0.97] ${
                  active
                    ? 'border-[var(--cta-bg)] bg-[var(--cta-bg)] text-[var(--cta-fg)]'
                    : 'border-[var(--line)] bg-transparent text-[var(--muted)] hover:border-[var(--line-strong)] hover:text-[var(--ink)]'
                }`}
              >
                {cat.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* Compact Live Transfers Bar */}
      <AnimatePresence initial={false}>
        {downloads.length > 0 && (
          <motion.section
            initial={{ opacity: 0, y: -6 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -6 }}
            transition={{ duration: 0.16, ease: EASE_OUT }}
            aria-label="Transferencias activas"
            className="rounded-2xl border border-[var(--line-strong)] bg-[var(--surface)]/80 px-4 py-3"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <button
                type="button"
                disabled={activeJobs.length > 0}
                onClick={() => setQueueCollapsed((v) => !v)}
                className={`inline-flex items-center gap-2 border-0 bg-transparent p-0 text-[13px] font-semibold text-[var(--ink)] ${
                  activeJobs.length > 0 ? 'cursor-default' : 'cursor-pointer'
                }`}
              >
                {activeJobs.length > 0 && (
                  <span className="h-2 w-2 rounded-full bg-[var(--ink)] animate-pulse" />
                )}
                <span>
                  {activeJobs.length > 0
                    ? `Descargando (${activeJobs.length})`
                    : `Descargas recientes (${downloads.length})`}
                </span>
                {activeJobs.length === 0 && (
                  <ChevronDown
                    className={`h-3.5 w-3.5 text-[var(--muted)] transition-transform duration-150 ${
                      queueCollapsed ? '-rotate-90' : ''
                    }`}
                    strokeWidth={1.75}
                  />
                )}
              </button>

              {finishedJobs.length > 0 && (
                <button
                  type="button"
                  onClick={() => void onClearFinished()}
                  className="inline-flex items-center gap-1.5 rounded-md border-0 bg-transparent px-2 py-1 text-[12px] text-[var(--muted)] hover:bg-[var(--surface-2)] hover:text-[var(--ink)] cursor-pointer"
                >
                  <Trash2 className="h-3.5 w-3.5" strokeWidth={1.75} />
                  <span>Limpiar terminadas</span>
                </button>
              )}
            </div>

            {showQueueBody && (
              <div className="mt-2.5 divide-y divide-[var(--line)]">
                {downloads.map((d) => {
                  const eta = d.state === 'downloading' ? formatEta(d.eta_seconds) : '';
                  const shardLabel = formatShardBadge(
                    d.shard_count,
                    d.state === 'downloading' || d.state === 'queued'
                      ? d.current_shard
                      : undefined,
                  );
                  const stateLabel =
                    d.state === 'downloading'
                      ? `${d.progress_pct.toFixed(1)}%`
                      : d.state === 'queued'
                        ? 'En cola'
                        : d.state === 'completed'
                          ? 'Completado'
                          : d.state === 'cancelled'
                            ? 'Cancelado'
                            : 'Error';

                  return (
                    <div key={d.job_id} className="py-3 first:pt-1 last:pb-1">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="min-w-0">
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="truncate text-[13px] font-medium text-[var(--ink)]">
                              {d.display_name || d.file_path}
                            </span>
                            {shardLabel && (
                              <span className="rounded bg-[var(--pill-bg)] px-1.5 py-0.5 mono text-[11px] text-[var(--muted)]">
                                {shardLabel}
                              </span>
                            )}
                          </div>
                          <div className="mono text-[11.5px] text-[var(--subtle)]">{d.repo_id}</div>
                        </div>

                        <div className="flex flex-wrap items-center gap-3">
                          <div className="flex items-center gap-2.5 mono text-[12px] text-[var(--muted)] tabular">
                            <span>
                              {formatBytes(d.bytes_downloaded)} / {formatBytes(d.total_bytes)}
                            </span>
                            {d.state === 'downloading' && d.speed_mb_s > 0 && (
                              <span>{d.speed_mb_s.toFixed(1)} MB/s</span>
                            )}
                            {eta && <span>ETA {eta}</span>}
                            <span className="font-semibold text-[var(--ink)]">{stateLabel}</span>
                          </div>

                          {(d.state === 'downloading' || d.state === 'queued') && (
                            <button
                              type="button"
                              onClick={() => void onCancelDownload(d.job_id)}
                              className="anm-btn anm-btn-sm"
                            >
                              <X className="h-3.5 w-3.5" strokeWidth={1.75} />
                              <span>Cancelar</span>
                            </button>
                          )}

                          {(d.state === 'cancelled' || d.state === 'error') && (
                            <button
                              type="button"
                              onClick={() =>
                                void onStartDownload(
                                  d.repo_id,
                                  d.file_path,
                                  d.shard_paths,
                                  d.total_bytes || undefined,
                                )
                              }
                              className="anm-btn anm-btn-sm"
                            >
                              <RotateCcw className="h-3.5 w-3.5" strokeWidth={1.75} />
                              <span>Reanudar</span>
                            </button>
                          )}

                          {d.state === 'completed' && (
                            <button
                              type="button"
                              onClick={() => void onLoadDownloaded(d.target_path)}
                              className="anm-btn anm-btn-sm anm-btn-primary"
                            >
                              <Play className="h-3.5 w-3.5" strokeWidth={1.9} />
                              <span>Cargar ahora</span>
                            </button>
                          )}
                        </div>
                      </div>

                      <div className="mt-2 h-1 w-full overflow-hidden rounded-full bg-[var(--inset)]">
                        <motion.div
                          className="h-full rounded-full bg-[var(--track-fill)]"
                          initial={false}
                          animate={{ width: `${Math.min(100, Math.max(0, d.progress_pct))}%` }}
                          transition={{ duration: 0.22, ease: EASE_OUT }}
                        />
                      </div>

                      {d.error && (
                        <p className="mt-1.5 mb-0 text-[12px] text-[var(--ink)]">{d.error}</p>
                      )}
                    </div>
                  );
                })}
              </div>
            )}
          </motion.section>
        )}
      </AnimatePresence>

      {/* Two-Column Editorial Split: Repos (Left) + Grouped Quantizations (Right) */}
      <div className="grid grid-cols-1 gap-8 border-t border-[var(--line)] pt-5 md:grid-cols-12">
        <div className="md:col-span-5 md:border-r md:border-[var(--line)] md:pr-6">
          <div className="flex items-baseline justify-between">
            <h2 className="m-0 text-[13.5px] font-semibold text-[var(--ink)]">
              Repositorios GGUF
            </h2>
            <span className="mono text-[12px] text-[var(--subtle)] tabular">
              {repos.length} resultados
            </span>
          </div>

          <div className="mt-3 max-h-[540px] divide-y divide-[var(--line)] overflow-y-auto border-t border-[var(--line)]">
            {repos.length === 0 ? (
              <p className="py-12 text-[13.5px] leading-relaxed text-[var(--muted)]">
                Elige una familia arriba o escribe un modelo para consultar Hugging Face Hub y ver
                qué cuantizaciones encajan en tu GPU, RAM o NVMe.
              </p>
            ) : (
              repos.map((r) => {
                const active = selectedRepo === r.id;
                const { org, name } = splitRepoId(r.id);
                return (
                  <button
                    key={r.id}
                    type="button"
                    onClick={() => void inspectRepo(r.id)}
                    className={`relative w-full border-0 px-3.5 py-3 text-left cursor-pointer transition-colors duration-125 ${
                      active
                        ? 'bg-[var(--surface-2)]'
                        : 'bg-transparent hover:bg-[var(--surface-2)]/50'
                    }`}
                  >
                    {active && (
                      <span
                        className="absolute top-2 bottom-2 left-0 w-[2px] rounded-r bg-[var(--ink)]"
                        aria-hidden="true"
                      />
                    )}
                    {org && (
                      <div className="mono text-[11px] text-[var(--subtle)] truncate">{org}</div>
                    )}
                    <div className="mt-0.5 text-[13.5px] font-medium text-[var(--ink)] break-words leading-snug">
                      {name}
                    </div>
                    <div className="mt-1.5 flex flex-wrap items-center gap-x-3 gap-y-1 text-[12px] text-[var(--muted)] tabular">
                      <span className="inline-flex items-center gap-1">
                        <Download className="h-3 w-3 text-[var(--subtle)]" strokeWidth={1.75} />
                        <span>{formatCompactCount(r.downloads)}</span>
                      </span>
                      <span className="inline-flex items-center gap-1">
                        <Heart className="h-3 w-3 text-[var(--subtle)]" strokeWidth={1.75} />
                        <span>{formatCompactCount(r.likes)}</span>
                      </span>
                      {r.gated && (
                        <span className="inline-flex items-center gap-1 rounded border border-[var(--line-strong)] px-1.5 py-0.5 mono text-[10.5px] text-[var(--ink)]">
                          <Lock className="h-2.5 w-2.5" strokeWidth={1.75} />
                          <span>Gated</span>
                        </span>
                      )}
                    </div>
                  </button>
                );
              })
            )}
          </div>
        </div>

        <div className="md:col-span-7">
          <div className="flex items-baseline justify-between gap-3">
            <div className="min-w-0">
              <h2 className="m-0 truncate text-[13.5px] font-semibold text-[var(--ink)]">
                {selectedParts ? selectedParts.name : 'Cuantizaciones y ajuste ANM-v13.1'}
              </h2>
              {selectedParts?.org && (
                <div className="mono text-[11.5px] text-[var(--subtle)]">{selectedParts.org}</div>
              )}
            </div>
            {selectedRepo && (
              <a
                href={`https://huggingface.co/${selectedRepo}`}
                target="_blank"
                rel="noreferrer"
                className="inline-flex shrink-0 items-center gap-1 text-[12px] text-[var(--muted)] hover:text-[var(--ink)] no-underline"
              >
                <span>Hugging Face</span>
                <ExternalLink className="h-3.5 w-3.5" strokeWidth={1.75} />
              </a>
            )}
          </div>

          <div className="mt-3 max-h-[540px] space-y-6 overflow-y-auto border-t border-[var(--line)] pt-4">
            {loadingFiles ? (
              <p className="py-12 text-[13.5px] text-[var(--muted)]">
                Agrupando shards GGUF y evaluando ajuste en VRAM / RAM / NVMe…
              </p>
            ) : files.length === 0 ? (
              <p className="py-12 text-[13.5px] text-[var(--muted)]">
                Selecciona un repositorio a la izquierda para inspeccionar sus cuantizaciones GGUF.
              </p>
            ) : (
              <>
                {grouped.recommended.length > 0 && (
                  <section aria-label="Recomendados para tu PC">
                    <div className="flex items-baseline justify-between pb-1.5">
                      <h3 className="m-0 text-[12.5px] font-semibold text-[var(--ink)]">
                        Recomendados para tu equipo
                      </h3>
                      <span className="mono text-[11.5px] text-[var(--subtle)] tabular">
                        {grouped.recommended.length}
                      </span>
                    </div>
                    <div className="divide-y divide-[var(--line)] border-t border-[var(--line)]">
                      {grouped.recommended.map(renderFileRow)}
                    </div>
                  </section>
                )}

                {grouped.nvme.length > 0 && (
                  <section aria-label="Streaming NVMe AutoQ2K+N3">
                    <div className="flex items-baseline justify-between pb-1.5">
                      <h3 className="m-0 text-[12.5px] font-semibold text-[var(--ink)]">
                        Streaming NVMe · AutoQ2K+N3
                      </h3>
                      <span className="mono text-[11.5px] text-[var(--subtle)] tabular">
                        {grouped.nvme.length}
                      </span>
                    </div>
                    <div className="divide-y divide-[var(--line)] border-t border-[var(--line)]">
                      {grouped.nvme.map(renderFileRow)}
                    </div>
                  </section>
                )}

                {grouped.other.length > 0 && (
                  <section aria-label="Otras cuantizaciones y auxiliares">
                    <button
                      type="button"
                      onClick={() => setOtherOpen((v) => !v)}
                      aria-expanded={
                        otherOpen || (grouped.recommended.length === 0 && grouped.nvme.length === 0)
                      }
                      className="flex w-full items-center justify-between border-0 bg-transparent p-0 pb-1.5 text-left text-[12.5px] font-semibold text-[var(--muted)] hover:text-[var(--ink)] cursor-pointer"
                    >
                      <span>Otras cuantizaciones / Auxiliares ({grouped.other.length})</span>
                      <ChevronDown
                        className={`h-3.5 w-3.5 transition-transform duration-150 ${
                          otherOpen ||
                          (grouped.recommended.length === 0 && grouped.nvme.length === 0)
                            ? 'rotate-180'
                            : ''
                        }`}
                        strokeWidth={1.75}
                      />
                    </button>
                    {(otherOpen ||
                      (grouped.recommended.length === 0 && grouped.nvme.length === 0)) && (
                      <div className="divide-y divide-[var(--line)] border-t border-[var(--line)]">
                        {grouped.other.map(renderFileRow)}
                      </div>
                    )}
                  </section>
                )}
              </>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
