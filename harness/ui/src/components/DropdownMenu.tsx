import { useEffect, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import { Check, ChevronDown } from 'lucide-react';

const EASE_OUT: [number, number, number, number] = [0.23, 1, 0.32, 1];

export interface DropdownOption<T extends string> {
  value: T;
  label: string;
  hint?: string;
  badge?: string;
}

interface DropdownMenuProps<T extends string> {
  value: T;
  options: DropdownOption<T>[];
  onChange: (next: T) => void;
  direction?: 'up' | 'down';
  align?: 'left' | 'right';
  ariaLabel: string;
  menuTitle?: string;
  compact?: boolean;
  disabled?: boolean;
}

/**
 * Origin-aware monochrome popover menu (Emil Kowalski design-eng motion & keyboard craft).
 * Scales from trigger (`0.96 -> 1`), supports full ArrowUp/Down/Home/End/Enter/Escape navigation,
 * and shows crisp tabular metric badges per option.
 */
export function DropdownMenu<T extends string>({
  value,
  options,
  onChange,
  direction = 'up',
  align = 'left',
  ariaLabel,
  menuTitle,
  compact = false,
  disabled = false,
}: DropdownMenuProps<T>) {
  const [open, setOpen] = useState(false);
  const [activeIdx, setActiveIdx] = useState(() =>
    Math.max(0, options.findIndex((o) => o.value === value)),
  );
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const current = options.find((o) => o.value === value) ?? options[0];

  useEffect(() => {
    if (!open) return;
    setActiveIdx(Math.max(0, options.findIndex((o) => o.value === value)));
  }, [open, options, value]);

  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        setOpen(false);
        triggerRef.current?.focus();
      } else if (e.key === 'ArrowDown') {
        e.preventDefault();
        setActiveIdx((i) => (i + 1) % options.length);
      } else if (e.key === 'ArrowUp') {
        e.preventDefault();
        setActiveIdx((i) => (i - 1 + options.length) % options.length);
      } else if (e.key === 'Home') {
        e.preventDefault();
        setActiveIdx(0);
      } else if (e.key === 'End') {
        e.preventDefault();
        setActiveIdx(options.length - 1);
      } else if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        const chosen = options[activeIdx];
        if (chosen) {
          onChange(chosen.value);
          setOpen(false);
          triggerRef.current?.focus();
        }
      }
    };
    window.addEventListener('mousedown', onDown);
    window.addEventListener('keydown', onKey);
    return () => {
      window.removeEventListener('mousedown', onDown);
      window.removeEventListener('keydown', onKey);
    };
  }, [open, options, activeIdx, onChange]);

  useEffect(() => {
    if (disabled) setOpen(false);
  }, [disabled]);

  const originClass =
    direction === 'up'
      ? align === 'right'
        ? 'bottom-full right-0 mb-2 origin-bottom-right'
        : 'bottom-full left-0 mb-2 origin-bottom-left'
      : align === 'right'
        ? 'top-full right-0 mt-1.5 origin-top-right'
        : 'top-full left-0 mt-1.5 origin-top-left';

  return (
    <div ref={wrapRef} className={`relative ${compact ? 'inline-block' : 'block w-full'}`}>
      <button
        ref={triggerRef}
        type="button"
        disabled={disabled}
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-label={ariaLabel}
        onClick={() => {
          if (!disabled) setOpen((v) => !v);
        }}
        className={`inline-flex items-center justify-between gap-2 whitespace-nowrap border transition-[background-color,border-color,color,transform] duration-150 ${
          disabled ? 'opacity-50 cursor-not-allowed' : 'cursor-pointer active:scale-[0.97]'
        } ${
          compact
            ? 'min-h-[30px] rounded-lg border-transparent bg-transparent px-2.5 text-[12.5px] font-medium text-[var(--muted)] hover:bg-[var(--pill-bg)] hover:text-[var(--ink)]'
            : 'min-h-[38px] w-full rounded-[10px] border-[var(--line-strong)] bg-[var(--inset)] px-3 text-[13px] font-medium text-[var(--ink)] hover:border-[var(--muted)]'
        }`}
      >
        <span className="truncate">{current?.label}</span>
        {compact && current?.badge && (
          <span className="hidden sm:inline mono text-[11px] text-[var(--subtle)] tabular">
            {current.badge}
          </span>
        )}
        <ChevronDown
          className={`h-3.5 w-3.5 shrink-0 opacity-65 transition-transform duration-150 ${
            open ? 'rotate-180' : ''
          }`}
          strokeWidth={1.75}
        />
      </button>

      <AnimatePresence>
        {open && (
          <motion.div
            key="anm-dropdown-popover"
            role="listbox"
            aria-label={ariaLabel}
            initial={{ opacity: 0, scale: 0.96, y: direction === 'up' ? 4 : -4 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.96, y: direction === 'up' ? 3 : -3 }}
            transition={{ duration: 0.15, ease: EASE_OUT }}
            className={`absolute z-50 w-[300px] max-w-[calc(100vw-2rem)] overflow-hidden rounded-2xl border border-[var(--line-strong)] bg-[var(--surface)] p-1.5 shadow-2xl ${originClass}`}
            style={{ boxShadow: 'var(--specular), 0 18px 42px rgba(0, 0, 0, 0.36)' }}
          >
            {menuTitle && (
              <div className="flex items-center justify-between px-2.5 pt-1 pb-2 text-[11.5px] font-medium text-[var(--subtle)]">
                <span>{menuTitle}</span>
                <span className="mono text-[10.5px]">↑↓ · Enter</span>
              </div>
            )}
            <div className="space-y-0.5">
              {options.map((opt, idx) => {
                const selected = opt.value === value;
                const focused = idx === activeIdx;
                return (
                  <button
                    key={opt.value}
                    type="button"
                    role="option"
                    aria-selected={selected}
                    onMouseEnter={() => setActiveIdx(idx)}
                    onClick={() => {
                      onChange(opt.value);
                      setOpen(false);
                    }}
                    className={`flex w-full items-start justify-between gap-3 rounded-xl px-2.5 py-2 text-left border-0 cursor-pointer transition-colors duration-100 ${
                      selected
                        ? 'bg-[var(--cta-bg)] text-[var(--cta-fg)]'
                        : focused
                          ? 'bg-[var(--surface-2)] text-[var(--ink)]'
                          : 'bg-transparent text-[var(--ink)]'
                    }`}
                  >
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-[12.5px] font-semibold tracking-[-0.01em] whitespace-nowrap">
                          {opt.label}
                        </span>
                        {opt.badge && (
                          <span
                            className={`mono text-[11px] tabular whitespace-nowrap ${
                              selected ? 'opacity-80' : 'text-[var(--muted)]'
                            }`}
                          >
                            {opt.badge}
                          </span>
                        )}
                      </div>
                      {opt.hint && (
                        <div
                          className={`mt-0.5 text-[11.5px] leading-snug ${
                            selected ? 'opacity-75' : 'text-[var(--muted)]'
                          }`}
                        >
                          {opt.hint}
                        </div>
                      )}
                    </div>
                    <span className="mt-0.5 flex h-4 w-4 shrink-0 items-center justify-center">
                      {selected && <Check className="h-3.5 w-3.5" strokeWidth={2.2} />}
                    </span>
                  </button>
                );
              })}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
