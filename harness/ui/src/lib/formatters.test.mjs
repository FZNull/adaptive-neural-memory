import test from 'node:test';
import assert from 'node:assert/strict';
import {
  formatBytes,
  formatMibAsGib,
  parseThinkingContent,
  filterModels,
  formatCompactCount,
  formatEta,
  splitRepoId,
  formatShardBadge,
  groupHfFiles,
  describeModelCompat,
} from './formatters.mjs';

test('formatBytes and formatMibAsGib produce readable units', () => {
  assert.equal(formatBytes(0), '0 B');
  assert.equal(formatBytes(1024 * 1024 * 1024 * 17.28), '17.28 GB');
  assert.equal(formatMibAsGib(8188), '8.0 GiB');
});

test('parseThinkingContent extracts complete and streaming think blocks cleanly', () => {
  const closed = parseThinkingContent('<think>paso 1\npaso 2</think>\nRespuesta final.');
  assert.equal(closed.thinking, 'paso 1\npaso 2');
  assert.equal(closed.content, 'Respuesta final.');

  const streaming = parseThinkingContent('<think>razonando todavía...');
  assert.equal(streaming.thinking, 'razonando todavía...');
  assert.equal(streaming.content, '');

  const plain = parseThinkingContent('Sin bloque think.');
  assert.equal(plain.thinking, '');
  assert.equal(plain.content, 'Sin bloque think.');
});

test('filterModels filters by category and case-insensitive search', () => {
  const sample = [
    { display_name: 'Qwen3-30B', file_name: 'q3.gguf', architecture: 'qwen3moe', quant_label: 'IQ2_M', model_kind: 'moe' },
    { display_name: 'Qwen3.5-9B', file_name: 'q35.gguf', architecture: 'qwen35', quant_label: 'IQ4_XS', model_kind: 'dense' },
    { display_name: 'Draft', file_name: 'dflash.gguf', architecture: 'qwen3', quant_label: 'Q4_K_M', model_kind: 'draft' },
  ];
  assert.equal(filterModels(sample, 'moe', '').length, 1);
  assert.equal(filterModels(sample, 'aux', '').length, 1);
  assert.equal(filterModels(sample, 'all', 'iq4_xs').length, 1);
  assert.equal(filterModels(sample, 'all', 'nonexistent').length, 0);
});

test('formatCompactCount, formatEta, splitRepoId, and formatShardBadge handle edge cases', () => {
  assert.equal(formatCompactCount(0), '0');
  assert.equal(formatCompactCount(842), '842');
  assert.equal(formatCompactCount(12400), '12.4k');
  assert.equal(formatCompactCount(12000), '12k');
  assert.equal(formatCompactCount(1_450_000), '1.4M');

  assert.equal(formatEta(null), '');
  assert.equal(formatEta(0), '');
  assert.equal(formatEta(42), '42 s');
  assert.equal(formatEta(252), '4m 12s');
  assert.equal(formatEta(4080), '1h 08m');

  assert.deepEqual(splitRepoId('unsloth/Qwen3.5-35B-A3B-GGUF'), {
    org: 'unsloth',
    name: 'Qwen3.5-35B-A3B-GGUF',
  });
  assert.deepEqual(splitRepoId('standalone'), { org: '', name: 'standalone' });

  assert.equal(formatShardBadge(1), '');
  assert.equal(formatShardBadge(2), '2 partes');
  assert.equal(formatShardBadge(3, 2), 'Parte 2/3');
  assert.equal(formatShardBadge(2, 5), 'Parte 2/2');
});

test('groupHfFiles partitions files into recommended, nvme, and other/auxiliary', () => {
  const files = [
    { file_name: 'a.gguf', is_auxiliary: false, fit: { memory_tier: 'ram_to_vram_cache', fits_disk: true } },
    { file_name: 'b.gguf', is_auxiliary: false, fit: { memory_tier: 'vram_resident', fits_disk: true } },
    { file_name: 'c.gguf', is_auxiliary: false, fit: { memory_tier: 'three_tier_nvme_overflow', fits_disk: true } },
    { file_name: 'mmproj.gguf', is_auxiliary: true, fit: { memory_tier: 'vram_resident', fits_disk: true } },
    { file_name: 'huge.gguf', is_auxiliary: false, fit: { memory_tier: 'three_tier_nvme_overflow', fits_disk: false } },
    { file_name: 'future.gguf', is_auxiliary: false, probe: { supported_by_engine: false }, fit: { memory_tier: 'vram_resident', fits_disk: true } },
  ];
  const g = groupHfFiles(files);
  assert.equal(g.recommended.length, 2);
  assert.equal(g.nvme.length, 1);
  assert.equal(g.other.length, 3);
});

test('describeModelCompat classifies universal MoE, fragile 1-bit/looped, dense, and aux models', () => {
  assert.equal(
    describeModelCompat({ model_kind: 'moe', architecture: 'qwen3moe', quant_label: 'Q4_K_M', estimated_bpw: 4.5, anm_capable: true }).tag,
    'ANM-v13.1',
  );
  assert.equal(
    describeModelCompat({ model_kind: 'moe', architecture: 'inkling2_loop', quant_label: 'IQ1_S', estimated_bpw: 1.56, anm_capable: true }).tag,
    'ANM Seguro',
  );
  assert.equal(
    describeModelCompat({ model_kind: 'dense', architecture: 'llama', quant_label: 'Q4_K_M', estimated_bpw: 4.5, anm_capable: false }).tag,
    'Denso · CUDA',
  );
  assert.equal(
    describeModelCompat({ model_kind: 'draft', architecture: 'qwen3', quant_label: 'Q4_K_M', estimated_bpw: 4.5, anm_capable: false }).tag,
    'Auxiliar',
  );
  assert.equal(
    describeModelCompat({ model_kind: 'moe', architecture: 'future99', supported_by_engine: false }).tag,
    'No soportado',
  );
});
