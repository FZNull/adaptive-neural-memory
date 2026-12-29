import { useEffect, useMemo, useRef, useState } from 'react';
import {
  BarChart3,
  Cpu,
  Download,
  FolderTree,
  MessageSquare,
  Moon,
  Plus,
  Puzzle,
  Search,
  Sun,
  Terminal,
} from 'lucide-react';
import type { FidelityMode } from '../lib/formatters';

export interface CommandItem {
  id: string;
  label: string;
  hint: string;
  group: string;
  icon: typeof Search;
  run: () => void;
}

interface CommandPaletteProps {
  open: boolean;
  onClose: () => void;
  theme: 'dark' | 'light';
  onNewSession: () => void;
  onNavigate: (surface: 'agent' | 'hf' | 'plugins' | 'evidence') => void;
  onOpenModelSwitcher: () => void;
  onOpenFiles: () => void;
  onOpenTerminal: () => void;
  onSelectMode: (mode: FidelityMode) => void;
  onToggleTheme: () => void;
}

export function CommandPalette({
  open,
  onClose,
  theme,
  onNewSession,
  onNavigate,
  onOpenModelSwitcher,
  onOpenFiles,
  onOpenTerminal,
  onSelectMode,
  onToggleTheme,
}: CommandPaletteProps) {
  const [query, setQuery] = useState('');
  const [idx, setIdx] = useState(0);
  const inputRef = useRef<HTMLInputElement | null>(null);

  const items = useMemo<CommandItem[]>(
    () => [
      {
        id: 'new_session',
        label: 'Nueva sesión de agente',
        hint: 'Crear trayectoria limpia',
        group: 'Acciones',
        icon: Plus,
        run: onNewSession,
      },
      {
        id: 'open_files',
        label: 'Explorar archivos del workspace',
        hint: 'Visor de código local',
        group: 'Acciones',
        icon: FolderTree,
        run: onOpenFiles,
      },
      {
        id: 'open_term',
        label: 'Abrir terminal interactiva',
        hint: 'Shell del workspace',
        group: 'Acciones',
        icon: Terminal,
        run: onOpenTerminal,
      },
      {
        id: 'nav_agent',
        label: 'Ir a Agente',
        hint: 'Operación principal',
        group: 'Vistas',
        icon: MessageSquare,
        run: () => onNavigate('agent'),
      },
      {
        id: 'nav_models',
        label: 'Cambiar modelo activo (Hot-Swap ANM-v13.1)',
        hint: 'Ctrl+M · GGUFs + API',
        group: 'Acciones',
        icon: Cpu,
        run: onOpenModelSwitcher,
      },
      {
        id: 'nav_hf',
        label: 'Descargar modelos (Hugging Face Hub)',
        hint: 'Multi-shard reanudable',
        group: 'Vistas',
        icon: Download,
        run: () => onNavigate('hf'),
      },
      {
        id: 'nav_plugins',
        label: 'Abrir Plugins y Creator Mode',
        hint: 'Activar o crear herramientas',
        group: 'Vistas',
        icon: Puzzle,
        run: () => onNavigate('plugins'),
      },
      {
        id: 'nav_evidence',
        label: 'Ver Evidencia y Benchmarks',
        hint: 'HumanEval-100 y Multi-Arch',
        group: 'Vistas',
        icon: BarChart3,
        run: () => onNavigate('evidence'),
      },
      {
        id: 'mode_precision',
        label: 'Fidelidad ANM-v13.1: Precisión (Exacto + HotSet)',
        hint: '95% HumanEval · 0% aprox.',
        group: 'Fidelidad ANM',
        icon: Cpu,
        run: () => onSelectMode('precision'),
      },
      {
        id: 'mode_balanced',
        label: 'Fidelidad ANM-v13.1: Equilibrado (Recomendado)',
        hint: '94% HE-100 · 3.34× · 5.23× Q4',
        group: 'Fidelidad ANM',
        icon: Cpu,
        run: () => onSelectMode('balanced'),
      },
      {
        id: 'mode_fast',
        label: 'Fidelidad ANM-v13.1: Rápido (AutoQ2K+N3 Max)',
        hint: '91% HE-100 · 3.89× · 5.75× Q4',
        group: 'Fidelidad ANM',
        icon: Cpu,
        run: () => onSelectMode('fast'),
      },
      {
        id: 'mode_turbo',
        label: 'Fidelidad ANM-v13.1: Turbo (Borrador veloz)',
        hint: 'Prosa rápida · hasta 51.4 tok/s',
        group: 'Fidelidad ANM',
        icon: Cpu,
        run: () => onSelectMode('turbo'),
      },
      {
        id: 'toggle_theme',
        label: theme === 'dark' ? 'Cambiar a tema claro' : 'Cambiar a tema oscuro Obsidian',
        hint: 'Monocromático B&W',
        group: 'Interfaz',
        icon: theme === 'dark' ? Sun : Moon,
        run: onToggleTheme,
      },
    ],
    [
      onNewSession,
      onNavigate,
      onOpenModelSwitcher,
      onOpenFiles,
      onOpenTerminal,
      onSelectMode,
      onToggleTheme,
      theme,
    ],
  );

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return items;
    return items.filter(
      (it) => it.label.toLowerCase().includes(q) || it.hint.toLowerCase().includes(q),
    );
  }, [items, query]);

  useEffect(() => {
    if (open) {
      setQuery('');
      setIdx(0);
      window.setTimeout(() => inputRef.current?.focus(), 0);
    }
  }, [open]);

  if (!open) return null;

  const exec = (item: CommandItem) => {
    onClose();
    item.run();
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center bg-black/60 pt-[14vh] px-4 backdrop-blur-xs"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label="Paleta de comandos"
    >
      <div
        className="w-full max-w-lg overflow-hidden rounded-2xl border border-[var(--line-strong)] bg-[var(--surface)] shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center gap-3 border-b border-[var(--line)] px-4 py-3">
          <Search className="h-4 w-4 text-[var(--subtle)]" strokeWidth={1.75} />
          <input
            ref={inputRef}
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setIdx(0);
            }}
            onKeyDown={(e) => {
              if (e.key === 'Escape') onClose();
              if (e.key === 'ArrowDown') {
                e.preventDefault();
                setIdx((i) => Math.min(filtered.length - 1, i + 1));
              }
              if (e.key === 'ArrowUp') {
                e.preventDefault();
                setIdx((i) => Math.max(0, i - 1));
              }
              if (e.key === 'Enter' && filtered[idx]) {
                e.preventDefault();
                exec(filtered[idx]);
              }
            }}
            placeholder="Escribe un comando, vista o modo ANM…"
            className="w-full border-0 bg-transparent text-[14px] text-[var(--ink)] outline-none placeholder:text-[var(--subtle)]"
          />
          <kbd className="mono text-[11.5px] text-[var(--subtle)]">ESC</kbd>
        </div>

        <div className="max-h-[340px] overflow-y-auto p-2">
          {filtered.length === 0 ? (
            <p className="py-8 text-center text-[13px] text-[var(--muted)]">
              Sin comandos para «{query}».
            </p>
          ) : (
            filtered.map((item, i) => {
              const Icon = item.icon;
              const selected = i === idx;
              return (
                <button
                  key={item.id}
                  type="button"
                  onMouseEnter={() => setIdx(i)}
                  onClick={() => exec(item)}
                  className={`flex w-full items-center justify-between gap-3 rounded-xl px-3 py-2.5 text-left border-0 cursor-pointer ${
                    selected
                      ? 'bg-[var(--pill-active-bg)] text-[var(--pill-active-ink)]'
                      : 'bg-transparent text-[var(--ink)]'
                  }`}
                >
                  <span className="flex items-center gap-2.5 text-[13.5px]">
                    <Icon className="h-4 w-4 shrink-0 opacity-80" strokeWidth={1.75} />
                    <span>{item.label}</span>
                  </span>
                  <span className="text-[12px] opacity-65 shrink-0">{item.hint}</span>
                </button>
              );
            })
          )}
        </div>
      </div>
    </div>
  );
}
