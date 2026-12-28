import { useEffect, useRef, useState } from 'react';
import { Check, ChevronDown } from 'lucide-react';

export interface DropdownOption<T extends string> {
  value: T;
  label: string;
  hint?: string;
}

interface DropdownMenuProps<T extends string> {
  value: T;
  options: DropdownOption<T>[];
  onChange: (next: T) => void;
  direction?: 'up' | 'down';
  ariaLabel: string;
  compact?: boolean;
  disabled?: boolean;
}

/**
 * Custom origin-aware obsidian popover menu replacing native OS `<select>` popups.
 * Opens cleanly upward (`bottom-full`) inside bottom composers so it never clips outside the window.
 */
export function DropdownMenu<T extends string>({
  value,
  options,
  onChange,
  direction = 'up',
  ariaLabel,
  compact = false,
  disabled = false,
}: DropdownMenuProps<T>) {
  const [open, setOpen] = useState(false);
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const current = options.find((o) => o.value === value) ?? options[0];

  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false);
    };
    window.addEventListener('mousedown', onDown);
    window.addEventListener('keydown', onKey);
    return () => {
      window.removeEventListener('mousedown', onDown);
      window.removeEventListener('keydown', onKey);
    };
  }, [open]);

  useEffect(() => {
    if (disabled) setOpen(false);
  }, [disabled]);

  return (
    <div ref={wrapRef} className={`relative ${compact ? 'inline-block' : 'block w-full'}`}>
      <button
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
            ? 'min-h-[30px] rounded-lg border-transparent bg-transparent px-2 text-[12.5px] font-medium text-[var(--muted)] hover:bg-[var(--pill-bg)] hover:text-[var(--ink)]'
            : 'min-h-[38px] w-full rounded-[10px] border-[var(--line-strong)] bg-[var(--inset)] px-3 text-[13px] font-medium text-[var(--ink)] hover:border-[var(--muted)]'
        }`}
      >
        <span className="truncate">{current?.label}</span>
        <ChevronDown
          className={`h-3.5 w-3.5 shrink-0 opacity-70 transition-transform duration-150 ${
            open ? 'rotate-180' : ''
          }`}
          strokeWidth={1.75}
        />
      </button>

      {open && (
        <div
          role="listbox"
          aria-label={ariaLabel}
          className={`anm-popover absolute left-0 z-50 min-w-[230px] overflow-hidden rounded-xl border border-[var(--line-strong)] bg-[var(--surface)] p-1.5 shadow-2xl ${
            direction === 'up'
              ? 'bottom-full mb-2 origin-bottom-left'
              : 'top-full mt-1.5 origin-top-left'
          }`}
        >
          {options.map((opt) => {
            const active = opt.value === value;
            return (
              <button
                key={opt.value}
                type="button"
                role="option"
                aria-selected={active}
                onClick={() => {
                  onChange(opt.value);
                  setOpen(false);
                }}
                className={`flex w-full items-center justify-between gap-3 rounded-lg px-2.5 py-2 text-left border-0 cursor-pointer transition-colors duration-125 ${
                  active
                    ? 'bg-[var(--pill-active-bg)] text-[var(--pill-active-ink)]'
                    : 'bg-transparent text-[var(--ink)] hover:bg-[var(--surface-2)]'
                }`}
              >
                <div className="min-w-0">
                  <div className="text-[12.5px] font-medium whitespace-nowrap">{opt.label}</div>
                  {opt.hint && (
                    <div className="mt-0.5 text-[12px] text-[var(--muted)] whitespace-nowrap">
                      {opt.hint}
                    </div>
                  )}
                </div>
                {active && <Check className="h-3.5 w-3.5 shrink-0" strokeWidth={2} />}
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}
