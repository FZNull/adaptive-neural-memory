import { useEffect, useState } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import { Check, ChevronRight, Copy } from 'lucide-react';
import { WaveformOrb } from './WaveformOrb';

const EASE_OUT: [number, number, number, number] = [0.23, 1, 0.32, 1];

interface ReasoningAccordionProps {
  content: string;
  title?: string;
  durationMs?: number | null;
  tokens?: number | null;
  isStreaming?: boolean;
  hasFinalContent?: boolean;
}

/**
 * Vercel AI Elements <Reasoning> inspired collapsible chain-of-thought disclosure.
 * Auto-expands while live thinking streams, then collapses cleanly once final text starts.
 */
export function ReasoningAccordion({
  content,
  title,
  durationMs,
  tokens,
  isStreaming = false,
  hasFinalContent = false,
}: ReasoningAccordionProps) {
  const [open, setOpen] = useState(isStreaming && !hasFinalContent);
  const [userToggled, setUserToggled] = useState(false);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (userToggled) return;
    if (isStreaming && !hasFinalContent) {
      setOpen(true);
    } else if (hasFinalContent) {
      setOpen(false);
    }
  }, [isStreaming, hasFinalContent, userToggled]);

  const handleToggle = () => {
    setUserToggled(true);
    setOpen((v) => !v);
  };

  const handleCopy = async (e: React.MouseEvent) => {
    e.stopPropagation();
    try {
      await navigator.clipboard.writeText(content);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      // ignore clipboard errors
    }
  };

  const durationText =
    durationMs != null && durationMs > 0
      ? durationMs >= 1000
        ? `${(durationMs / 1000).toFixed(1)} s`
        : `${durationMs} ms`
      : null;

  const summaryLabel = isStreaming
    ? 'Razonando…'
    : durationText
      ? `Razonó durante ${durationText}`
      : title || 'Traza de razonamiento';

  return (
    <div className="my-1.5">
      <div className="flex items-center justify-between gap-2">
        <button
          type="button"
          onClick={handleToggle}
          aria-expanded={open}
          className="group inline-flex min-h-[30px] items-center gap-2 rounded-lg border-0 bg-transparent px-1.5 py-1 text-[12.5px] font-medium text-[var(--muted)] hover:bg-[var(--pill-bg)] hover:text-[var(--ink)] cursor-pointer transition-colors duration-150"
        >
          <ChevronRight
            className={`h-3.5 w-3.5 shrink-0 transition-transform duration-150 ${
              open ? 'rotate-90 text-[var(--ink)]' : 'text-[var(--subtle)]'
            }`}
            strokeWidth={1.75}
          />
          <WaveformOrb active={isStreaming} className="text-[var(--ink)]" />
          <span className={isStreaming ? 'text-[var(--ink)]' : undefined}>{summaryLabel}</span>
          {tokens != null && tokens > 0 && (
            <span className="mono text-[11.5px] font-normal text-[var(--subtle)] tabular">
              · {tokens} tok
            </span>
          )}
        </button>

        {open && content.trim().length > 0 && (
          <button
            type="button"
            onClick={(e) => void handleCopy(e)}
            aria-label="Copiar razonamiento"
            className="inline-flex h-6 items-center gap-1 rounded-md border-0 bg-transparent px-2 text-[11.5px] text-[var(--subtle)] hover:bg-[var(--pill-bg)] hover:text-[var(--ink)] cursor-pointer transition-colors duration-150"
          >
            {copied ? <Check className="h-3 w-3" strokeWidth={2} /> : <Copy className="h-3 w-3" strokeWidth={1.75} />}
            <span>{copied ? 'Copiado' : 'Copiar'}</span>
          </button>
        )}
      </div>

      <AnimatePresence initial={false}>
        {open && (
          <motion.div
            key="reasoning-body"
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.18, ease: EASE_OUT }}
            className="overflow-hidden"
          >
            <div className="mt-1.5 ml-3 border-l border-[var(--line-strong)] pl-4 py-1">
              <pre className="m-0 max-h-56 overflow-y-auto whitespace-pre-wrap break-words mono text-[12px] leading-[1.65] text-[var(--muted)]">
                {content}
              </pre>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
