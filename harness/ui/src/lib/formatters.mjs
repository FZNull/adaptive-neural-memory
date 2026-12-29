/**
 * Pure domain helpers for ANM Harness Studio UI (tested via `node --test`).
 */

export const FIDELITY_META = {
  precision: {
    id: 'precision',
    label: 'Precisión',
    badge: 'Exacto',
    shortDesc: 'Top-K exacto sin aproximación + N1 HotSet (arranque sin frío).',
    vramPct: 100,
    ramPct: 68,
    nvmePct: 32,
    humanevalPass: '95 / 100',
    humanevalSpeed: '13.7 tok/s (1.00×)',
    nvmeSpeed: 'AutoQ2K+N3 · KLD 0.061',
    gateSummary: 'Top-K exacto · HotSet persistente · 0% omisión de expertos',
  },
  balanced: {
    id: 'balanced',
    label: 'Equilibrado',
    badge: '94% · 3.34×',
    shortDesc: 'ANM-v13.1 DualGraph + SurgicalGate + Top1Miss≤2 + HotSet (Recomendado).',
    vramPct: 86,
    ramPct: 14,
    nvmePct: 6,
    humanevalPass: '94 / 100',
    humanevalSpeed: '45.6 tok/s (3.34×)',
    nvmeSpeed: '33.3 tok/s · 96% Q4 (5.23×)',
    gateSummary: 'Top1Miss≤2 + H6 Bookend + AutoQ2K+N3 en desborde NVMe',
  },
  fast: {
    id: 'fast',
    label: 'Rápido',
    badge: '91% · 3.89×',
    shortDesc: 'ANM-v13.1 DualGraph + SurgicalGate 0.75 + AutoQ2K+N3 Max (45% Shadow VRAM).',
    vramPct: 91,
    ramPct: 9,
    nvmePct: 4,
    humanevalPass: '91 / 100',
    humanevalSpeed: '53.1 tok/s (3.89×)',
    nvmeSpeed: '36.6 tok/s · 92% Q4 (5.75×)',
    gateSummary: 'Máximo rendimiento útil en MoE GQA, DeltaNet, MLA y Q4 NVMe',
  },
  turbo: {
    id: 'turbo',
    label: 'Turbo',
    badge: 'Borrador',
    shortDesc: 'DualGraph + SpecGate v1 veloz para prosa y borradores (mayor riesgo en código).',
    vramPct: 94,
    ramPct: 6,
    nvmePct: 3,
    humanevalPass: '77 / 100',
    humanevalSpeed: '52.5 tok/s (3.85×)',
    nvmeSpeed: 'Hasta 51.4 tok/s pico',
    gateSummary: 'Compuerta ligera p₁ ≥ 0.80 · Ideal para exploración rápida',
  },
};

export function describeModelCompat(model) {
  if (!model) return { tag: 'Desconocido', tone: 'muted' };
  if (model.supported_by_engine === false) {
    return { tag: 'No soportado', tone: 'muted' };
  }
  if (model.model_kind === 'lora_adapter' || model.model_kind === 'draft') {
    return { tag: 'Auxiliar', tone: 'muted' };
  }
  if (model.model_kind === 'dense') {
    return { tag: 'Denso · CUDA', tone: 'subtle' };
  }
  const arch = (model.architecture || '').toLowerCase();
  const quant = (model.quant_label || '').toUpperCase();
  const bpw = Number(model.estimated_bpw);
  const fragile =
    (Number.isFinite(bpw) && bpw > 0 && bpw < 2.15) ||
    arch.includes('loop') ||
    quant.startsWith('IQ1') ||
    quant.startsWith('TQ1');
  if (model.model_kind === 'moe' && fragile) {
    return { tag: 'ANM Seguro', tone: 'subtle' };
  }
  if (model.anm_capable || model.model_kind === 'moe') {
    return { tag: 'ANM-v13.1', tone: 'strong' };
  }
  return { tag: 'Estándar', tone: 'muted' };
}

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
    if (
      f.is_auxiliary ||
      f.probe?.is_auxiliary ||
      f.probe?.supported_by_engine === false ||
      !f.fit?.fits_disk
    ) {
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
