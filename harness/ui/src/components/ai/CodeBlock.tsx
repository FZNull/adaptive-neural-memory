import { useState } from 'react';
import { Check, Copy, WrapText } from 'lucide-react';

interface CodeBlockProps {
  lang?: string;
  code: string;
}

/**
 * Vercel AI Elements / ChatCN inspired monochrome CodeBlock.
 * Shows language label, line count, word-wrap toggle, and tactile copy feedback.
 */
export function CodeBlock({ lang = 'text', code }: CodeBlockProps) {
  const [copied, setCopied] = useState(false);
  const [wrapped, setWrapped] = useState(false);

  const normalized = code.replace(/\n$/, '');
  const lineCount = normalized ? normalized.split('\n').length : 0;

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(normalized);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      // ignore clipboard errors inside restricted contexts
    }
  };

  return (
    <div className="anm-code-block my-3.5 overflow-hidden rounded-xl border border-[var(--line-strong)] bg-[var(--terminal)]">
      <div className="flex items-center justify-between gap-2 border-b border-white/[0.08] px-3.5 py-2">
        <div className="flex items-center gap-2.5 min-w-0">
          <span className="mono text-[11.5px] font-medium tracking-wide text-zinc-300 lowercase">
            {lang || 'text'}
          </span>
          <span className="mono text-[11px] text-zinc-400 tabular">
            {lineCount} {lineCount === 1 ? 'línea' : 'líneas'}
          </span>
        </div>

        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => setWrapped((w) => !w)}
            aria-label={wrapped ? 'Desactivar ajuste de línea' : 'Activar ajuste de línea'}
            title={wrapped ? 'Sin ajuste de línea' : 'Ajustar líneas largas'}
            className={`inline-flex h-7 items-center gap-1 rounded-md border-0 px-2 text-[11.5px] cursor-pointer transition-colors duration-150 ${
              wrapped
                ? 'bg-white/14 text-white'
                : 'bg-transparent text-zinc-400 hover:bg-white/10 hover:text-zinc-100'
            }`}
          >
            <WrapText className="h-3.5 w-3.5" strokeWidth={1.75} />
          </button>

          <button
            type="button"
            onClick={() => void handleCopy()}
            aria-label="Copiar código"
            className="inline-flex h-7 items-center gap-1.5 rounded-md border-0 bg-transparent px-2 text-[11.5px] text-zinc-300 hover:bg-white/10 hover:text-white active:scale-[0.96] cursor-pointer transition-[background-color,color,transform] duration-150"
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
        </div>
      </div>

      <pre
        className={`m-0 overflow-x-auto px-4 py-3.5 mono text-[12.8px] leading-[1.65] text-zinc-100 ${
          wrapped ? 'whitespace-pre-wrap break-words' : 'whitespace-pre'
        }`}
      >
        <code>{normalized}</code>
      </pre>
    </div>
  );
}
