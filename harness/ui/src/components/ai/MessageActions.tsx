import { useState } from 'react';
import { Check, Copy, GitFork, RotateCcw } from 'lucide-react';

interface MessageActionsProps {
  content: string;
  seq: number;
  decodeTps?: number | null;
  tokens?: number | null;
  durationMs?: number | null;
  canRegenerate?: boolean;
  onRegenerate?: () => void;
  onFork: () => void;
}

/**
 * Assistant UI / Vercel AI Elements inspired quiet action bar under assistant replies.
 */
export function MessageActions({
  content,
  seq,
  decodeTps,
  tokens,
  durationMs,
  canRegenerate = false,
  onRegenerate,
  onFork,
}: MessageActionsProps) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(content);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      // ignore clipboard errors
    }
  };

  const durLabel =
    durationMs != null && durationMs > 0
      ? durationMs >= 1000
        ? `${(durationMs / 1000).toFixed(1)}s`
        : `${durationMs}ms`
      : null;

  return (
    <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 pt-1">
      <div className="flex items-center gap-0.5">
        <button
          type="button"
          onClick={() => void handleCopy()}
          aria-label="Copiar respuesta"
          title="Copiar Markdown"
          className="inline-flex h-7 items-center gap-1.5 rounded-lg border-0 bg-transparent px-2 text-[12px] text-[var(--muted)] hover:bg-[var(--pill-bg)] hover:text-[var(--ink)] active:scale-[0.96] cursor-pointer transition-[background-color,color,transform] duration-150"
        >
          {copied ? (
            <>
              <Check className="h-3.5 w-3.5" strokeWidth={2} />
              <span>Copiado</span>
            </>
          ) : (
            <>
              <Copy className="h-3.5 w-3.5" strokeWidth={1.75} />
              <span>Copiar</span>
            </>
          )}
        </button>

        {canRegenerate && onRegenerate && (
          <button
            type="button"
            onClick={onRegenerate}
            aria-label="Reintentar respuesta"
            title="Volver a enviar última pregunta"
            className="inline-flex h-7 items-center gap-1.5 rounded-lg border-0 bg-transparent px-2 text-[12px] text-[var(--muted)] hover:bg-[var(--pill-bg)] hover:text-[var(--ink)] active:scale-[0.96] cursor-pointer transition-[background-color,color,transform] duration-150"
          >
            <RotateCcw className="h-3.5 w-3.5" strokeWidth={1.75} />
            <span>Reintentar</span>
          </button>
        )}

        <button
          type="button"
          onClick={onFork}
          aria-label="Bifurcar conversación desde este paso"
          title="Crear rama desde este punto"
          className="inline-flex h-7 items-center gap-1.5 rounded-lg border-0 bg-transparent px-2 text-[12px] text-[var(--muted)] hover:bg-[var(--pill-bg)] hover:text-[var(--ink)] active:scale-[0.96] cursor-pointer transition-[background-color,color,transform] duration-150"
        >
          <GitFork className="h-3.5 w-3.5" strokeWidth={1.75} />
          <span>Bifurcar</span>
        </button>
      </div>

      <div className="flex items-center gap-2 mono text-[11.5px] text-[var(--subtle)] tabular">
        <span>#{seq}</span>
        {decodeTps != null && decodeTps > 0 && <span>· {decodeTps.toFixed(1)} tok/s</span>}
        {tokens != null && tokens > 0 && <span>· {tokens} tok</span>}
        {durLabel && <span>· {durLabel}</span>}
      </div>
    </div>
  );
}
