/**
 * Pure domain helpers for ANM Harness Studio UI (tested via `node --test`).
 */

export const FIDELITY_META = {
  precision: {
    id: 'precision',
    label: 'Precisión',
    shortDesc: 'Top-K exacto sin aproximación. Máxima fidelidad.',
    vramPct: 100,
    ramPct: 68,
    nvmePct: 32,
    humanevalPass: '95 / 100',
    humanevalSpeed: '13.7 tok/s (1.00×)',
    nvmeSpeed: '6.7 tok/s (1.00×)',
    gateSummary: 'Sin omisión de expertos · ClassLRU exacto',
  },
  balanced: {
    id: 'balanced',
    label: 'Equilibrado',
    shortDesc: 'ANM-v11 SpecGate v2 Dual en GPU (masa ≥85% + confianza ≥80%).',
    vramPct: 73,
    ramPct: 27,
    nvmePct: 10,
    humanevalPass: '91 / 100',
    humanevalSpeed: '24.3 tok/s (1.78×)',
    nvmeSpeed: '16.3 tok/s (2.44×)',
    gateSummary: '72.6% en VRAM pura · Rollback 0.001 ms en especialistas fríos',
  },
  fast: {
    id: 'fast',
    label: 'Rápido',
    shortDesc: 'Política adaptativa por arquitectura (v10 Mass0.90 / SpecGate 0.65 MLA / NVMe 0.80+CS).',
    vramPct: 82,
    ramPct: 18,
    nvmePct: 6,
    humanevalPass: '92 / 100',
    humanevalSpeed: '19.5 tok/s (1.43×)',
    nvmeSpeed: '21.0 tok/s (3.14×)',
    gateSummary: 'Adapta estrategia según MoE GQA, DeltaNet, MLA o desborde NVMe',
  },
  turbo: {
    id: 'turbo',
    label: 'Turbo',
    shortDesc: 'SpecGate v1 por probabilidad (borrador veloz; mayor riesgo en sintaxis estricta).',
    vramPct: 91,
    ramPct: 9,
    nvmePct: 3,
    humanevalPass: '77 / 100',
    humanevalSpeed: '52.5 tok/s (3.85×)',
    nvmeSpeed: '24.8 tok/s peak',
    gateSummary: 'Solo compuerta de logit p₁ ≥ 0.80 · Ideal para prosa/borradores',
  },
};

export function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  let idx = 0;
  let v = bytes;
  while (v >= 1024 && idx < units.length - 1) {
    v /= 1024;
    idx += 1;
  }
  return `${v.toFixed(v >= 100 || idx === 0 ? 0 : 2)} ${units[idx]}`;
}

export function formatMibAsGib(mib) {
  if (!Number.isFinite(mib) || mib <= 0) return '0.0 GiB';
  return `${(mib / 1024).toFixed(1)} GiB`;
}

export function parseThinkingContent(raw) {
  if (!raw) return { thinking: '', content: '' };
  const startTag = '<think>';
  const endTag = '</think>';
  const sIdx = raw.indexOf(startTag);
  if (sIdx === -1) {
    return { thinking: '', content: raw };
  }
  const eIdx = raw.indexOf(endTag, sIdx + startTag.length);
  if (eIdx === -1) {
    return {
      thinking: raw.slice(sIdx + startTag.length).trimStart(),
      content: raw.slice(0, sIdx).trim(),
    };
  }
  const thinking = raw.slice(sIdx + startTag.length, eIdx).trim();
  const content = (raw.slice(0, sIdx) + raw.slice(eIdx + endTag.length)).trim();
  return { thinking, content };
}

export function filterModels(models, kindFilter, searchQuery) {
  const q = (searchQuery || '').trim().toLowerCase();
  return models.filter((m) => {
    if (kindFilter === 'moe' && m.model_kind !== 'moe') return false;
    if (kindFilter === 'dense' && m.model_kind !== 'dense') return false;
    if (kindFilter === 'aux' && m.model_kind !== 'draft' && m.model_kind !== 'lora_adapter') {
      return false;
    }
    if (!q) return true;
    const hay = `${m.display_name} ${m.file_name} ${m.architecture} ${m.quant_label}`.toLowerCase();
    return hay.includes(q);
  });
}

export function formatCompactCount(n) {
  if (!Number.isFinite(n) || n <= 0) return '0';
  if (n < 1000) return String(Math.round(n));
  if (n < 1_000_000) {
    const val = n >= 100_000 ? Math.round(n / 1000).toString() : (n / 1000).toFixed(1).replace(/\.0$/, '');
    return `${val}k`;
  }
  const val = (n / 1_000_000).toFixed(1).replace(/\.0$/, '');
  return `${val}M`;
}

export function formatEta(seconds) {
  if (seconds == null || !Number.isFinite(seconds) || seconds <= 0) return '';
  const total = Math.ceil(seconds);
  if (total < 60) return `${total} s`;
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  if (h > 0) return `${h}h ${String(m).padStart(2, '0')}m`;
  return `${m}m ${String(s).padStart(2, '0')}s`;
}

export function splitRepoId(repoId) {
  const idx = (repoId || '').indexOf('/');
  if (idx === -1) return { org: '', name: repoId || '' };
  return { org: repoId.slice(0, idx), name: repoId.slice(idx + 1) };
}

export function formatShardBadge(shardCount, currentShard) {
  if (!Number.isFinite(shardCount) || shardCount <= 1) return '';
  if (Number.isFinite(currentShard) && currentShard >= 1) {
    return `Parte ${Math.min(currentShard, shardCount)}/${shardCount}`;
  }
  return `${shardCount} partes`;
}

export function groupHfFiles(files) {
  const recommended = [];
  const nvme = [];
  const other = [];
  for (const f of files || []) {
    if (f.is_auxiliary || !f.fit?.fits_disk) {
      other.push(f);
    } else if (
      f.fit.memory_tier === 'vram_resident' ||
      f.fit.memory_tier === 'ram_to_vram_cache' ||
      f.fit.memory_tier === 'tight_ram_to_vram'
    ) {
      recommended.push(f);
    } else if (f.fit.memory_tier === 'three_tier_nvme_overflow') {
      nvme.push(f);
    } else {
      other.push(f);
    }
  }
  return { recommended, nvme, other };
}
