import type { BenchmarkEvidence } from '../lib/api';

interface EvidenceTabProps {
  benchmarks: BenchmarkEvidence | null;
}

export function EvidenceTab({ benchmarks }: EvidenceTabProps) {
  if (!benchmarks || (benchmarks.humaneval.length === 0 && benchmarks.multi_arch.length === 0)) {
    return (
      <p className="py-12 text-center text-[14px] text-[var(--muted)]">
        No se encontraron JSONs de evidencia en <code>results/phase18</code>,{' '}
        <code>results/phase19</code> o <code>results/phase21</code>.
      </p>
    );
  }

  return (
    <div className="space-y-10">
      {/* HumanEval/0..99 verified table */}
      {benchmarks.humaneval.length > 0 && (
        <div>
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <h2 className="m-0 text-[16px] font-semibold text-[var(--ink)]">
              HumanEval Oficial (ANM-v13.1 · RTX 4060 8 GB · sin DFlash)
            </h2>
            <span className="mono text-[12px] text-[var(--subtle)]">temp=0.0 · seed=42</span>
          </div>

          <div className="mt-4 overflow-x-auto">
            <table className="w-full border-collapse text-left text-[13.5px]">
              <thead>
                <tr className="border-b border-[var(--line-strong)] text-[12px] text-[var(--subtle)]">
                  <th className="py-2.5 pr-4 font-medium">Configuración</th>
                  <th className="py-2.5 px-3 font-medium text-right whitespace-nowrap">pass@1 ↑</th>
                  <th className="py-2.5 px-3 font-medium text-right whitespace-nowrap">avg tok/s ↑</th>
                  <th className="py-2.5 px-3 font-medium text-right whitespace-nowrap">Tiempo ↓</th>
                  <th className="py-2.5 pl-3 font-medium text-right whitespace-nowrap">Errores (syn / asr / rt ↓)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--line)]">
                {benchmarks.humaneval.map((row) => {
                  const highlight = row.label.includes('ANM-v13.1 Equilibrado');
                  return (
                    <tr
                      key={row.label}
                      className={highlight ? 'bg-[var(--surface-2)] font-medium' : ''}
                    >
                      <td className="py-3 pr-4 text-[var(--ink)]">{row.label}</td>
                      <td className="py-3 px-3 text-right mono tabular text-[var(--ink)] whitespace-nowrap">
                        {row.passed}/{row.total} ({row.pass_pct.toFixed(1)}%)
                      </td>
                      <td className="py-3 px-3 text-right mono tabular text-[var(--ink)] whitespace-nowrap">
                        {row.avg_tps.toFixed(2)}
                      </td>
                      <td className="py-3 px-3 text-right mono tabular text-[var(--muted)] whitespace-nowrap">
                        {row.wall_s.toFixed(1)} s
                      </td>
                      <td className="py-3 pl-3 text-right mono tabular text-[var(--muted)] whitespace-nowrap">
                        {row.syntax_errors} / {row.assertion_errors} / {row.runtime_errors}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* 5-Model Multi-Arch Live Decode */}
      {benchmarks.multi_arch.length > 0 && (
        <div className="border-t border-[var(--line)] pt-8">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <h2 className="m-0 text-[16px] font-semibold text-[var(--ink)]">
              Rendimiento Multi-Arquitectura en Vivo (3 familias MoE · RTX 4060 8 GB)
            </h2>
            <span className="mono text-[12px] text-[var(--subtle)]">avg tok/s ↑</span>
          </div>

          <div className="mt-4 overflow-x-auto">
            <table className="w-full border-collapse text-left text-[13.5px]">
              <thead>
                <tr className="border-b border-[var(--line-strong)] text-[12px] text-[var(--subtle)]">
                  <th className="py-2.5 pr-4 font-medium">Modelo / Nivel de memoria</th>
                  <th className="py-2.5 px-3 font-medium text-right">Stock Top-8</th>
                  <th className="py-2.5 px-3 font-medium text-right">ANM-v9</th>
                  <th className="py-2.5 px-3 font-medium text-right">SpecGate 0.65</th>
                  <th className="py-2.5 px-3 font-medium text-right">SpecGate 0.80+CS</th>
                  <th className="py-2.5 pl-3 font-medium text-right">Mejor ganancia ↑</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--line)]">
                {benchmarks.multi_arch.map((row) => (
                  <tr key={row.model}>
                    <td className="py-3 pr-4 font-medium text-[var(--ink)]">{row.model}</td>
                    <td className="py-3 px-3 text-right mono tabular text-[var(--muted)]">
                      {row.stock_tps.toFixed(2)}
                    </td>
                    <td className="py-3 px-3 text-right mono tabular text-[var(--ink)]">
                      {row.v9_tps.toFixed(2)}
                    </td>
                    <td className="py-3 px-3 text-right mono tabular text-[var(--ink)]">
                      {row.sg065_tps.toFixed(2)}
                    </td>
                    <td className="py-3 px-3 text-right mono tabular text-[var(--ink)]">
                      {row.sg080_cs_tps.toFixed(2)}
                    </td>
                    <td className="py-3 pl-3 text-right mono tabular font-semibold text-[var(--ink)]">
                      {row.best_speedup.toFixed(2)}×
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      <p className="m-0 border-t border-[var(--line)] pt-4 mono text-[11.5px] text-[var(--subtle)]">
        Datos leídos directamente del disco local: {benchmarks.source_files.join(' · ')}
      </p>
    </div>
  );
}
