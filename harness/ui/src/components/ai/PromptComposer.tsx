import { useEffect, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import {
  ArrowRight,
  Brain,
  Check,
  ChevronDown,
  Cpu,
  FolderOpen,
  HardDrive,
  Plus,
  Puzzle,
  Search,
  Sliders,
  Square,
  Wrench,
  Zap,
} from 'lucide-react';
import type { PluginDescriptor, ThinkingMode, ToolsMode } from '../../lib/api';
import { type FidelityMode } from '../../lib/formatters';
import { type DropdownOption } from '../DropdownMenu';

const THINKING_OPTIONS: DropdownOption<ThinkingMode>[] = [
  { value: 'auto', label: 'Auto', badge: 'Modelo', hint: 'Usa el nivel nativo del modelo' },
  { value: 'off', label: 'Off', badge: '0 tok', hint: 'Respuesta directa sin razonamiento' },
  { value: 'low', label: 'Bajo', badge: 'low', hint: 'Razonamiento breve y ágil' },
  { value: 'medium', label: 'Medio', badge: 'medium', hint: 'Equilibrio entre análisis y velocidad' },
  { value: 'high', label: 'Alto', badge: 'high', hint: 'Análisis profundo para código y lógica' },
  { value: 'xhigh', label: 'Máximo', badge: 'xhigh', hint: 'Máxima profundidad sin tope artificial' },
];

const CTX_PRESETS = [
  { value: 4096, label: '4K contexto' },
  { value: 16384, label: '16K contexto' },
  { value: 65536, label: '64K contexto' },
  { value: 262144, label: '256K contexto' },
  { value: 1048576, label: '1M contexto' },
];

const EASE_OUT: [number, number, number, number] = [0.23, 1, 0.32, 1];

export interface SlashAction {
  command: string;
  label: string;
  description: string;
  icon: 'hardware' | 'models' | 'files' | 'workspace';
  run: () => void;
}

interface PromptComposerProps {
  value: string;
  onChange: (next: string) => void;
  onSubmit: () => void;
  onStop: () => void;
  running: boolean;
  isModelStarting: boolean;
  isModelReady: boolean;
  canRunAgent: boolean;
  composerModelLabel: string;
  activeCtxSize: number;
  maxCtxSize: number;
  usedTokensEst: number;
  effectiveMode: FidelityMode;
  fidelityOptions: DropdownOption<FidelityMode>[];
  thinkingMode: ThinkingMode;
  toolsMode: ToolsMode;
  plugins: PluginDescriptor[];
  onTogglePlugin: (plugin: PluginDescriptor) => Promise<void>;
  onSelectMode: (mode: FidelityMode) => void;
  onSelectCtxSize: (ctx: number) => void;
  onChangeThinkingMode: (mode: ThinkingMode) => void;
  onChangeToolsMode: (mode: ToolsMode) => void;
  onOpenModelSwitcher: () => void;
  onOpenFiles: () => void;
  onOpenContextInspector: () => void;
  slashActions: SlashAction[];
}

function SlashIcon({ kind }: { kind: SlashAction['icon'] }) {
  if (kind === 'hardware') return <Cpu className="h-3.5 w-3.5" strokeWidth={1.75} />;
  if (kind === 'models') return <HardDrive className="h-3.5 w-3.5" strokeWidth={1.75} />;
  if (kind === 'files') return <FolderOpen className="h-3.5 w-3.5" strokeWidth={1.75} />;
  return <Sliders className="h-3.5 w-3.5" strokeWidth={1.75} />;
}

function formatCompactCtx(n: number): string {
  if (n >= 1_048_576) return '1M';
  if (n >= 1024) return `${Math.round(n / 1024)}K`;
  return String(n);
}

function formatCompactUsed(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
  if (n >= 1000) return `${(n / 1000).toFixed(1)}K`;
  return String(n);
}

/**
 * Ground-up Two-Tier Composer (LocalMaxxer spatial discipline in ANM pure dark monochrome):
 * Tier 1: Clean single-line input box ([ + ] · textarea · inverted Send/Stop square).
 * Tier 2: Dedicated Under-Bar Control Dock (Tools · Files · Thinking · ANM Profile · Plugins
 *         popover · Model Pill · Context Selector · Live SVG Context Ring).
 */
export function PromptComposer({
  value,
  onChange,
  onSubmit,
  onStop,
  running,
  isModelStarting,
  isModelReady,
  canRunAgent,
  composerModelLabel,
  activeCtxSize,
  maxCtxSize,
  usedTokensEst,
  effectiveMode,
  fidelityOptions,
  thinkingMode,
  toolsMode,
  plugins,
  onTogglePlugin,
  onSelectMode,
  onSelectCtxSize,
  onChangeThinkingMode,
  onChangeToolsMode,
  onOpenModelSwitcher,
  onOpenFiles,
  onOpenContextInspector,
  slashActions,
}: PromptComposerProps) {
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const dockRef = useRef<HTMLDivElement | null>(null);
  const [slashIdx, setSlashIdx] = useState(0);
  const [openPop, setOpenPop] = useState<'none' | 'thinking' | 'fidelity' | 'plugins' | 'ctx'>('none');
  const [pluginQuery, setPluginQuery] = useState('');

  const nextTools = (): ToolsMode =>
    toolsMode === 'auto' ? 'on' : toolsMode === 'on' ? 'off' : 'auto';
  const enabledPlugins = plugins.filter((p) => p.enabled);

  // Auto-resize textarea cleanly between 42px and 180px
  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = '0px';
    const next = Math.min(180, Math.max(42, el.scrollHeight));
    el.style.height = `${next}px`;
  }, [value]);

  // Close popovers on outside click or Escape
  useEffect(() => {
    if (openPop === 'none') return;
    const onDown = (e: MouseEvent) => {
      if (dockRef.current && !dockRef.current.contains(e.target as Node)) {
        setOpenPop('none');
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpenPop('none');
    };
    document.addEventListener('mousedown', onDown);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('mousedown', onDown);
      document.removeEventListener('keydown', onKey);
    };
  }, [openPop]);

  const slashQuery =
    value.startsWith('/') && !value.includes('\n') && !value.includes(' ')
      ? value.slice(1).toLowerCase()
      : null;

  const filteredSlash =
    slashQuery !== null
      ? slashActions.filter(
          (a) =>
            a.command.toLowerCase().includes(slashQuery) ||
            a.label.toLowerCase().includes(slashQuery),
        )
      : [];

  const showSlash = !running && slashQuery !== null && filteredSlash.length > 0;

  useEffect(() => {
    setSlashIdx(0);
  }, [slashQuery]);

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (showSlash) {
      if (e.key === 'ArrowDown') {
        e.preventDefault();
        setSlashIdx((i) => (i + 1) % filteredSlash.length);
        return;
      }
      if (e.key === 'ArrowUp') {
        e.preventDefault();
        setSlashIdx((i) => (i - 1 + filteredSlash.length) % filteredSlash.length);
        return;
      }
      if (e.key === 'Enter' || e.key === 'Tab') {
        e.preventDefault();
        const chosen = filteredSlash[slashIdx] ?? filteredSlash[0];
        if (chosen) {
          onChange('');
          chosen.run();
        }
        return;
      }
      if (e.key === 'Escape') {
        e.preventDefault();
        onChange('');
        return;
      }
    }

    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      onSubmit();
    }
  };

  const ctxRatio = Math.min(1, usedTokensEst / Math.max(1, activeCtxSize));
  const ringR = 6.5;
  const ringC = 2 * Math.PI * ringR;
  const ringDash = ringC * (1 - ctxRatio);

  const visibleCtxPresets = CTX_PRESETS.filter(
    (c) => c.value <= Math.max(16384, maxCtxSize) || c.value === activeCtxSize,
  );
  const filteredPlugins = plugins.filter(
    (p) =>
      !pluginQuery.trim() ||
      p.name.toLowerCase().includes(pluginQuery.toLowerCase()) ||
      p.description.toLowerCase().includes(pluginQuery.toLowerCase()),
  );

  return (
    <div ref={dockRef} className="relative mx-auto w-full max-w-[780px]">
      {/* Slash Command Popover */}
      <AnimatePresence>
        {showSlash && (
          <motion.div
            key="slash-menu"
            initial={{ opacity: 0, y: 6, scale: 0.98 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 4, scale: 0.98 }}
            transition={{ duration: 0.14, ease: EASE_OUT }}
            style={{ transformOrigin: 'bottom left' }}
            role="listbox"
            aria-label="Comandos rápidos"
            className="absolute bottom-full left-0 right-0 z-40 mb-2 overflow-hidden rounded-xl border border-[var(--line-strong)] bg-[var(--surface)] p-1.5 shadow-2xl"
          >
            {filteredSlash.map((act, idx) => {
              const active = idx === slashIdx;
              return (
                <button
                  key={act.command}
                  type="button"
                  role="option"
                  aria-selected={active}
                  onMouseEnter={() => setSlashIdx(idx)}
                  onClick={() => {
                    onChange('');
                    act.run();
                  }}
                  className={`flex w-full items-center gap-2.5 rounded-lg border-0 px-3 py-2 text-left cursor-pointer transition-colors duration-100 ${
                    active
                      ? 'bg-[var(--surface-2)] text-[var(--ink)]'
                      : 'bg-transparent text-[var(--muted)] hover:bg-[var(--surface-2)]/60'
                  }`}
                >
                  <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-md bg-[var(--pill-bg)] text-[var(--ink)]">
                    <SlashIcon kind={act.icon} />
                  </span>
                  <span className="mono text-[12.5px] font-medium text-[var(--ink)]">
                    /{act.command}
                  </span>
                  <span className="truncate text-[12.5px] text-[var(--muted)]">
                    {act.description}
                  </span>
                </button>
              );
            })}
          </motion.div>
        )}
      </AnimatePresence>

      {/* Under-Bar Popovers (Thinking, Fidelity, Plugins/Skills, Context) */}
      <AnimatePresence>
        {openPop === 'thinking' && (
          <motion.div
            key="pop-thinking"
            initial={{ opacity: 0, y: 6, scale: 0.97 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 4, scale: 0.97 }}
            transition={{ duration: 0.14, ease: EASE_OUT }}
            style={{ transformOrigin: 'bottom left' }}
            className="absolute bottom-full left-0 z-40 mb-2 w-[300px] overflow-hidden rounded-xl border border-[var(--line-strong)] bg-[var(--surface)] p-1.5 shadow-2xl"
          >
            <div className="px-2.5 py-1.5 text-[11px] font-semibold tracking-wide text-[var(--subtle)] uppercase">
              Nivel de pensamiento
            </div>
            {THINKING_OPTIONS.map((opt) => {
              const sel = thinkingMode === opt.value;
              return (
                <button
                  key={opt.value}
                  type="button"
                  onClick={() => {
                    onChangeThinkingMode(opt.value);
                    setOpenPop('none');
                  }}
                  className={`flex w-full items-start justify-between gap-2 rounded-lg border-0 px-2.5 py-2 text-left cursor-pointer transition-colors ${
                    sel
                      ? 'bg-[var(--surface-2)] text-[var(--ink)]'
                      : 'bg-transparent text-[var(--muted)] hover:bg-[var(--surface-2)]/60 hover:text-[var(--ink)]'
                  }`}
                >
                  <div className="min-w-0">
                    <div className="flex items-center gap-2 text-[13px] font-medium text-[var(--ink)]">
                      <span>{opt.label}</span>
                      {opt.badge && (
                        <span className="mono text-[11px] text-[var(--subtle)]">{opt.badge}</span>
                      )}
                    </div>
                    {opt.hint && (
                      <div className="mt-0.5 text-[11.5px] text-[var(--muted)]">{opt.hint}</div>
                    )}
                  </div>
                  {sel && <Check className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[var(--ink)]" strokeWidth={2} />}
                </button>
              );
            })}
          </motion.div>
        )}

        {openPop === 'fidelity' && (
          <motion.div
            key="pop-fidelity"
            initial={{ opacity: 0, y: 6, scale: 0.97 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 4, scale: 0.97 }}
            transition={{ duration: 0.14, ease: EASE_OUT }}
            style={{ transformOrigin: 'bottom left' }}
            className="absolute bottom-full left-0 z-40 mb-2 w-[330px] overflow-hidden rounded-xl border border-[var(--line-strong)] bg-[var(--surface)] p-1.5 shadow-2xl"
          >
            <div className="px-2.5 py-1.5 text-[11px] font-semibold tracking-wide text-[var(--subtle)] uppercase">
              Perfil del motor ANM
            </div>
            {fidelityOptions.map((opt) => {
              const sel = effectiveMode === opt.value;
              return (
                <button
                  key={opt.value}
                  type="button"
                  onClick={() => {
                    onSelectMode(opt.value);
                    setOpenPop('none');
                  }}
                  className={`flex w-full items-start justify-between gap-2 rounded-lg border-0 px-2.5 py-2 text-left cursor-pointer transition-colors ${
                    sel
                      ? 'bg-[var(--surface-2)] text-[var(--ink)]'
                      : 'bg-transparent text-[var(--muted)] hover:bg-[var(--surface-2)]/60 hover:text-[var(--ink)]'
                  }`}
                >
                  <div className="min-w-0">
                    <div className="flex items-center gap-2 text-[13px] font-medium text-[var(--ink)]">
                      <span>{opt.label}</span>
                      {opt.badge && (
                        <span className="mono text-[11px] text-[var(--subtle)]">{opt.badge}</span>
                      )}
                    </div>
                    {opt.hint && (
                      <div className="mt-0.5 text-[11.5px] text-[var(--muted)]">{opt.hint}</div>
                    )}
                  </div>
                  {sel && <Check className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[var(--ink)]" strokeWidth={2} />}
                </button>
              );
            })}
          </motion.div>
        )}

        {openPop === 'plugins' && (
          <motion.div
            key="pop-plugins"
            initial={{ opacity: 0, y: 6, scale: 0.97 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 4, scale: 0.97 }}
            transition={{ duration: 0.14, ease: EASE_OUT }}
            style={{ transformOrigin: 'bottom left' }}
            className="absolute bottom-full left-0 z-40 mb-2 w-[340px] overflow-hidden rounded-xl border border-[var(--line-strong)] bg-[var(--surface)] shadow-2xl"
          >
            <div className="p-3 pb-2">
              <div className="mb-2 text-[11px] font-semibold tracking-wide text-[var(--subtle)] uppercase">
                Plugins en esta sesión
              </div>
              <div className="relative">
                <Search
                  className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--subtle)]"
                  strokeWidth={1.75}
                />
                <input
                  value={pluginQuery}
                  onChange={(e) => setPluginQuery(e.target.value)}
                  placeholder="Buscar plugins…"
                  className="anm-input w-full !min-h-[32px] !pl-8 !text-[12.5px]"
                />
              </div>
            </div>

            <div className="max-h-[250px] overflow-y-auto px-2 pb-2 space-y-0.5">
              {filteredPlugins.map((p) => (
                <button
                  key={p.id}
                  type="button"
                  onClick={() => void onTogglePlugin(p)}
                  className="flex w-full items-start gap-2.5 rounded-lg border-0 bg-transparent px-2.5 py-2 text-left cursor-pointer hover:bg-[var(--surface-2)] transition-colors"
                >
                  <span
                    className={`mt-0.5 flex h-4 w-4 shrink-0 items-center justify-center rounded-[4px] border transition-colors ${
                      p.enabled
                        ? 'border-[var(--cta-bg)] bg-[var(--cta-bg)] text-[var(--cta-fg)]'
                        : 'border-[var(--line-strong)] bg-transparent'
                    }`}
                  >
                    {p.enabled && <Check className="h-3 w-3" strokeWidth={2.5} />}
                  </span>
                  <div className="min-w-0">
                    <div className="text-[13px] font-medium text-[var(--ink)]">{p.name}</div>
                    <div className="mt-0.5 text-[11.5px] leading-snug text-[var(--muted)]">
                      {p.description}
                    </div>
                    <div className="mt-0.5 mono text-[11px] text-[var(--subtle)] tabular">
                      {p.tools.length} herramientas
                    </div>
                  </div>
                </button>
              ))}
            </div>

            <div className="flex items-center justify-between border-t border-[var(--line)] px-3 py-2 text-[11.5px] text-[var(--muted)]">
              <span className="mono tabular">
                {enabledPlugins.length} activos ·{' '}
                {enabledPlugins.reduce((a, p) => a + p.tools.length, 0)} tools
              </span>
              <span className="text-[var(--subtle)]">Workspace local</span>
            </div>
          </motion.div>
        )}

        {openPop === 'ctx' && (
          <motion.div
            key="pop-ctx"
            initial={{ opacity: 0, y: 6, scale: 0.97 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 4, scale: 0.97 }}
            transition={{ duration: 0.14, ease: EASE_OUT }}
            style={{ transformOrigin: 'bottom left' }}
            className="absolute bottom-full left-44 z-40 mb-2 w-[210px] overflow-hidden rounded-xl border border-[var(--line-strong)] bg-[var(--surface)] p-1.5 shadow-2xl"
          >
            <div className="px-2.5 py-1.5 text-[11px] font-semibold tracking-wide text-[var(--subtle)] uppercase">
              Ventana de contexto
            </div>
            {visibleCtxPresets.map((c) => {
              const sel = c.value === activeCtxSize;
              return (
                <button
                  key={c.value}
                  type="button"
                  onClick={() => {
                    onSelectCtxSize(c.value);
                    setOpenPop('none');
                  }}
                  className={`flex w-full items-center justify-between rounded-lg border-0 px-2.5 py-1.5 text-left text-[13px] cursor-pointer transition-colors ${
                    sel
                      ? 'bg-[var(--surface-2)] font-medium text-[var(--ink)]'
                      : 'bg-transparent text-[var(--muted)] hover:bg-[var(--surface-2)]/60 hover:text-[var(--ink)]'
                  }`}
                >
                  <span>{c.label}</span>
                  {sel && <Check className="h-3.5 w-3.5 text-[var(--ink)]" strokeWidth={2} />}
                </button>
              );
            })}
          </motion.div>
        )}
      </AnimatePresence>

      {/* TIER 1: Clean Single-Row Input Box */}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          onSubmit();
        }}
        className="anm-composer-box flex items-end gap-2.5 px-2.5 py-2"
      >
        <button
          type="button"
          disabled={running}
          onClick={() => {
            onChange(value.startsWith('/') ? '' : '/');
            textareaRef.current?.focus();
          }}
          title="Comandos rápidos (/)"
          aria-label="Abrir comandos rápidos"
          className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border-0 bg-transparent text-[var(--muted)] hover:bg-[var(--surface-2)] hover:text-[var(--ink)] active:scale-[0.94] transition-[background-color,color,transform] duration-140 cursor-pointer disabled:opacity-40"
        >
          <Plus className="h-4 w-4" strokeWidth={1.75} />
        </button>

        <textarea
          ref={textareaRef}
          rows={1}
          value={value}
          onChange={(e) => onChange(e.target.value)}
          onKeyDown={handleKeyDown}
          disabled={running}
          placeholder={
            canRunAgent
              ? `Escribe a ${composerModelLabel}…`
              : 'Standby (0% GPU) — elige un modelo abajo o escribe /hardware…'
          }
          aria-label="Instrucción del agente"
          className="block w-full min-w-0 resize-none border-0 bg-transparent py-2 text-[14.5px] leading-[1.5] text-[var(--ink)] outline-none placeholder:text-[var(--subtle)]"
        />

        {running ? (
          <button
            type="button"
            onClick={onStop}
            aria-label="Detener generación"
            className="flex h-9 w-9 shrink-0 items-center justify-center rounded-[9px] border border-[var(--line-strong)] bg-[var(--surface-3)] text-[var(--ink)] transition-transform duration-140 active:scale-[0.94] cursor-pointer"
          >
            <Square className="h-3.5 w-3.5 fill-current" strokeWidth={1.75} />
          </button>
        ) : (
          <button
            type="submit"
            disabled={!value.trim() || isModelStarting}
            aria-label="Enviar mensaje"
            className="flex h-9 w-9 shrink-0 items-center justify-center rounded-[9px] border-0 bg-[var(--cta-bg)] text-[var(--cta-fg)] hover:bg-[var(--cta-hover)] transition-[background-color,transform,opacity] duration-140 active:scale-[0.94] cursor-pointer disabled:opacity-35 disabled:cursor-not-allowed"
          >
            <ArrowRight className="h-4 w-4" strokeWidth={2.2} />
          </button>
        )}
      </form>

      {/* TIER 2: Dedicated Under-Composer Control Bar (LocalMaxxer spatial rhythm, pure monochrome) */}
      <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            disabled={running}
            data-active={toolsMode !== 'off'}
            onClick={() => onChangeToolsMode(nextTools())}
            title={`Herramientas: ${toolsMode.toUpperCase()} (clic para alternar)`}
            aria-label={`Herramientas ${toolsMode}`}
            className="anm-icon-btn"
          >
            <Wrench className="h-3.5 w-3.5" strokeWidth={1.75} />
          </button>

          <button
            type="button"
            disabled={running}
            onClick={onOpenFiles}
            title="Explorar archivos del workspace"
            aria-label="Explorar archivos"
            className="anm-icon-btn"
          >
            <FolderOpen className="h-3.5 w-3.5" strokeWidth={1.75} />
          </button>

          <button
            type="button"
            disabled={running}
            data-active={thinkingMode !== 'off' && thinkingMode !== 'auto'}
            onClick={() => setOpenPop((p) => (p === 'thinking' ? 'none' : 'thinking'))}
            title={`Pensamiento: ${thinkingMode}`}
            aria-label={`Nivel de pensamiento: ${thinkingMode}`}
            className="anm-icon-btn"
          >
            <Brain className="h-3.5 w-3.5" strokeWidth={1.75} />
          </button>

          <button
            type="button"
            disabled={running || isModelStarting}
            data-active={openPop === 'fidelity'}
            onClick={() => setOpenPop((p) => (p === 'fidelity' ? 'none' : 'fidelity'))}
            title={`Perfil ANM: ${effectiveMode}`}
            aria-label={`Perfil ANM: ${effectiveMode}`}
            className="anm-icon-btn"
          >
            <Zap className="h-3.5 w-3.5" strokeWidth={1.75} />
          </button>

          <button
            type="button"
            disabled={running}
            data-active={openPop === 'plugins'}
            onClick={() => setOpenPop((p) => (p === 'plugins' ? 'none' : 'plugins'))}
            title={`Plugins activos: ${enabledPlugins.length}/${plugins.length}`}
            aria-label="Plugins activos"
            className="anm-icon-btn"
          >
            <Puzzle className="h-3.5 w-3.5" strokeWidth={1.75} />
          </button>

          <span className="mx-1 h-4 w-px bg-[var(--line-strong)]" aria-hidden="true" />

          {/* Model Pill Trigger */}
          <button
            type="button"
            disabled={running}
            onClick={onOpenModelSwitcher}
            title="Cambiar modelo local o API (Ctrl+M)"
            className="inline-flex h-8 max-w-[240px] items-center gap-2 rounded-full border border-[var(--line-strong)] bg-[var(--surface)] px-3 text-[12.5px] font-medium text-[var(--ink)] hover:border-[var(--line-focus)] active:scale-[0.97] transition-[border-color,transform] duration-140 cursor-pointer disabled:opacity-50"
          >
            <span
              className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                isModelStarting
                  ? 'bg-[var(--ink)] animate-pulse'
                  : isModelReady
                    ? 'bg-[var(--ink)]'
                    : 'border border-[var(--muted)] bg-transparent'
              }`}
            />
            <span className="truncate">{composerModelLabel}</span>
            <ChevronDown className="h-3.5 w-3.5 shrink-0 text-[var(--muted)]" strokeWidth={1.75} />
          </button>

          {/* Inline Context Size Pill */}
          <button
            type="button"
            disabled={running || isModelStarting}
            onClick={() => setOpenPop((p) => (p === 'ctx' ? 'none' : 'ctx'))}
            title="Cambiar ventana de contexto"
            className="inline-flex h-8 items-center gap-1.5 rounded-full border border-[var(--line)] bg-[var(--surface)] px-3 text-[12.5px] text-[var(--ink-2)] hover:border-[var(--line-strong)] hover:text-[var(--ink)] active:scale-[0.97] transition-[border-color,color,transform] duration-140 cursor-pointer disabled:opacity-50"
          >
            <span className="tabular">{formatCompactCtx(activeCtxSize)} contexto</span>
            <ChevronDown className="h-3 w-3 text-[var(--muted)]" strokeWidth={1.75} />
          </button>
        </div>

        {/* Far-Right Live Monochrome SVG Context Ring Pill */}
        <button
          type="button"
          onClick={onOpenContextInspector}
          title="Abrir telemetría de contexto, VRAM y PageKV (Ctrl+.)"
          className="inline-flex h-8 items-center gap-2 rounded-full border border-[var(--line)] bg-[var(--surface)] px-3 mono text-[12px] text-[var(--muted)] tabular hover:border-[var(--line-strong)] hover:text-[var(--ink)] active:scale-[0.97] transition-[border-color,color,transform] duration-140 cursor-pointer"
        >
          <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true" className="-rotate-90">
            <circle
              cx="8"
              cy="8"
              r={ringR}
              fill="none"
              stroke="var(--line-strong)"
              strokeWidth="1.75"
            />
            <circle
              cx="8"
              cy="8"
              r={ringR}
              fill="none"
              stroke="var(--ink)"
              strokeWidth="1.75"
              strokeDasharray={ringC}
              strokeDashoffset={ringDash}
              strokeLinecap="round"
            />
          </svg>
          <span>
            {formatCompactUsed(usedTokensEst)} / {formatCompactCtx(activeCtxSize)}
          </span>
        </button>
      </div>
    </div>
  );
}
