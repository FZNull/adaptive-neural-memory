import test from 'node:test';
import assert from 'node:assert/strict';
import { pairToolSteps } from './timeline.mjs';

test('pairToolSteps merges matching tool_call and tool_result steps and tracks live running', () => {
  const steps = [
    { seq: 1, kind: 'tool_call', title: 'Call', tool_name: 'fs_list', content: '{"subpath":""}' },
    { seq: 2, kind: 'tool_result', title: 'Result', tool_name: 'fs_list', content: 'README.md', duration_ms: 14 },
    { seq: 3, kind: 'tool_result', title: 'Direct', tool_name: 'anm_probe_hardware', content: 'RTX 4060' },
    { seq: 4, kind: 'tool_call', title: 'Pending', tool_name: 'shell_exec', content: '{"cmd":"dir"}' },
  ];

  const paired = pairToolSteps(steps, true);
  assert.equal(paired.length, 3);
  assert.equal(paired[0].id, 'tool_1_2');
  assert.equal(paired[0].toolName, 'fs_list');
  assert.equal(paired[0].running, false);
  assert.equal(paired[0].resultStep.content, 'README.md');

  assert.equal(paired[1].id, 'tool_res_3');
  assert.equal(paired[1].toolName, 'anm_probe_hardware');

  assert.equal(paired[2].id, 'tool_4');
  assert.equal(paired[2].running, true);
});
