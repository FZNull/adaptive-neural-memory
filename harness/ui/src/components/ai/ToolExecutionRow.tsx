import { useState } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import {
  AlertCircle,
  Check,
  ChevronRight,
  Copy,
  Loader2,
  Pencil,
  Terminal,
} from 'lucide-react';
import { pairToolSteps, type PairedToolExecution } from '../../lib/timeline';

const EASE_OUT: [number, number, number, number] = [0.23, 1, 0.32, 1];

export { pairToolSteps, type PairedToolExecution };

interface ToolExecutionRowProps {
  execution: PairedToolExecution;
  defaultOpen?: boolean;
}

function isToolError(ex: PairedToolExecution): boolean {
  const output = ex.resultStep?.content ?? '';
  return (
    !ex.running &&
    ex.resultStep != null &&
    /^(error|falló|denegado|código de salida|nombre de archivo genérico|bucle de herramienta|el parámetro)/i.test(
      output.trim(),
    )
  );
}

/**
 * Compact single-bar grouped tool summary inspired by LocalMaxxer's tools.png:
 * collapses consecutive tool calls into one sleek monochrome row that expands smoothly.
 */
export function ToolExecutionGroup({
  executions,
  defaultOpen = false,
}: {
  executions: PairedToolExecution[];
  defaultOpen?: boolean;
}) {
  const [expanded, setExpanded] = useState(defaultOpen);

  if (executions.length === 0) return null;
  if (executions.length === 1) {
    return <ToolExecutionRow execution={executions[0]} defaultOpen={defaultOpen} />;
  }

  const anyRunning = executions.some((e) => e.running);
  const anyError = executions.some((e) => isToolError(e));
  const uniqueNames = Array.from(new Set(executions.map((e) => e.toolName)));
  const summaryLabel =
    uniqueNames.length <= 3
      ? uniqueNames.join(', ')
      : `${uniqueNames.slice(0, 2).join(', ')} +${uniqueNames.length - 2}`;
  const totalMs = executions.reduce(
    (acc, e) => acc + (e.resultStep?.duration_ms ?? e.callStep?.duration_ms ?? 0),
    0,
  );

  return (
    <div className="my-2 overflow-hidden rounded-[10px] border border-[var(--line)] bg-[var(--surface)] transition-colors duration-150 hover:border-[var(--line-strong)]">
      <button
        type="button"
        onClick={() => setExpanded((v) => !v)}
        aria-expanded={expanded}
        className="flex w-full items-center justify-between gap-3 border-0 bg-transparent px-3.5 py-2 text-left cursor-pointer"
      >
        <div className="flex min-w-0 items-center gap-2.5">
          <Pencil className="h-3.5 w-3.5 shrink-0 text-[var(--muted)]" strokeWidth={1.75} />
          <span className="truncate text-[13px] text-[var(--ink-2)]">
            {anyRunning ? 'Ejecutando' : 'Ejecutó'}{' '}
            <span className="mono text-[12px] text-[var(--ink)]">{summaryLabel}</span>
          </span>
        </div>

        <div className="flex shrink-0 items-center gap-2.5 text-[12px] text-[var(--subtle)]">
          <span className="mono tabular">
            {executions.length} pasos{totalMs > 0 ? ` · ${totalMs} ms` : ''}
          </span>
          {anyRunning ? (
            <Loader2 className="h-3.5 w-3.5 animate-spin text-[var(--ink)]" strokeWidth={2} />
          ) : anyError ? (
            <AlertCircle className="h-3.5 w-3.5 text-[var(--bad)]" strokeWidth={2} />
          ) : (
            <Check className="h-3.5 w-3.5 text-[var(--ink)]" strokeWidth={2} />
          )}
          <ChevronRight
            className={`h-3.5 w-3.5 transition-transform duration-150 ${
              expanded ? 'rotate-90 text-[var(--ink)]' : ''
            }`}
            strokeWidth={1.75}
          />
        </div>
      </button>

      <AnimatePresence initial={false}>
        {expanded && (
          <motion.div
            key="tool-group-body"
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.18, ease: EASE_OUT }}
            className="overflow-hidden border-t border-[var(--line)] bg-[var(--inset)]/60 p-2 space-y-1.5"
          >
            {executions.map((ex) => (
              <ToolExecutionRow key={ex.id} execution={ex} defaultOpen={ex.running} />
            ))}
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}

export function ToolExecutionRow({ execution, defaultOpen = false }: ToolExecutionRowProps) {
  const [open, setOpen] = useState(defaultOpen);
  const [copied, setCopied] = useState(false);

  const output = execution.resultStep?.content ?? '';
  const input = execution.callStep?.content ?? '';
  const durationMs = execution.resultStep?.duration_ms ?? execution.callStep?.duration_ms;
  const errored = isToolError(execution);

  const handleCopyOutput = async (e: React.MouseEvent) => {
    e.stopPropagation();
    try {
      await navigator.clipboard.writeText(output || input);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      // ignore clipboard errors
    }
  };

  return (
    <div className="my-1.5 overflow-hidden rounded-[10px] border border-[var(--line)] bg-[var(--surface)] transition-colors duration-150 hover:border-[var(--line-strong)]">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        className="flex w-full items-center justify-between gap-3 border-0 bg-transparent px-3.5 py-2 text-left cursor-pointer"
      >
        <div className="flex min-w-0 items-center gap-2.5">
          <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded-md bg-[var(--pill-bg)] text-[var(--ink)]">
            {execution.running ? (
              <Loader2 className="h-3 w-3 animate-spin" strokeWidth={2} />
            ) : errored ? (
              <AlertCircle className="h-3 w-3 text-[var(--bad)]" strokeWidth={2} />
            ) : execution.resultStep ? (
              <Check className="h-3 w-3" strokeWidth={2} />
            ) : (
              <Terminal className="h-3 w-3" strokeWidth={1.75} />
            )}
          </span>
          <span className="mono text-[12.5px] font-medium text-[var(--ink)] truncate">
            {execution.toolName}
          </span>
          <span className="hidden sm:inline text-[12px] text-[var(--subtle)] truncate">
            {execution.running
              ? 'Ejecutando…'
              : errored
                ? 'Error en herramienta'
                : execution.resultStep
                  ? 'Completado'
                  : 'Invocado'}
          </span>
        </div>

        <div className="flex shrink-0 items-center gap-2">
          {durationMs != null && (
            <span className="mono text-[11.5px] text-[var(--subtle)] tabular">
              {durationMs} ms
            </span>
          )}
          <ChevronRight
            className={`h-3.5 w-3.5 shrink-0 text-[var(--subtle)] transition-transform duration-150 ${
              open ? 'rotate-90 text-[var(--ink)]' : ''
            }`}
            strokeWidth={1.75}
          />
        </div>
      </button>

      <AnimatePresence initial={false}>
        {open && (
          <motion.div
            key="tool-body"
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.18, ease: EASE_OUT }}
            className="overflow-hidden border-t border-[var(--line)]"
          >
            <div className="divide-y divide-[var(--line)] bg-[var(--inset)]/70">
              {input.trim() && (
                <div className="px-3.5 py-2.5">
                  <div className="mb-1 text-[11px] font-medium text-[var(--subtle)]">
                    Parámetros
                  </div>
                  <pre className="m-0 max-h-36 overflow-auto whitespace-pre-wrap break-words mono text-[11.8px] leading-relaxed text-[var(--muted)]">
                    {input}
                  </pre>
                </div>
              )}

              {output.trim() && (
                <div className="px-3.5 py-2.5">
                  <div className="mb-1 flex items-center justify-between gap-2">
                    <span className="text-[11px] font-medium text-[var(--subtle)]">Salida</span>
                    <button
                      type="button"
                      onClick={(e) => void handleCopyOutput(e)}
                      className="inline-flex items-center gap-1 rounded border-0 bg-transparent px-1.5 py-0.5 text-[11px] text-[var(--subtle)] hover:bg-[var(--pill-bg)] hover:text-[var(--ink)] cursor-pointer"
                    >
                      {copied ? (
                        <Check className="h-3 w-3" strokeWidth={2} />
                      ) : (
                        <Copy className="h-3 w-3" strokeWidth={1.75} />
                      )}
                      <span>{copied ? 'Copiado' : 'Copiar'}</span>
                    </button>
                  </div>
                  <pre className="m-0 max-h-60 overflow-auto whitespace-pre-wrap break-words mono text-[11.8px] leading-relaxed text-[var(--ink)]/90">
                    {output}
                  </pre>
                </div>
              )}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
