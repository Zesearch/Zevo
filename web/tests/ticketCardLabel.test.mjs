import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';
import { transformWithEsbuild } from 'vite';
const source = readFileSync(new URL('../src/lib/ticketCardLabel.ts', import.meta.url), 'utf8');
const { code } = await transformWithEsbuild(source, 'ticketCardLabel.ts', { loader: 'ts' });
const { ticketCardLabel: label } = await import(`data:text/javascript;base64,${Buffer.from(code).toString('base64')}`);

test('normal and replay evaluation IDs share the same card label', () => {
  for (const id of ['holdout-eval-c0db2ad3-002', 'holdout-infer-c0db2ad3-002-eval']) {
    assert.deepEqual(label({id, agent_id:'evaluation', lane:'held_out_test'}), {series:'HOLDOUT-EVAL', serial:'002'});
  }
});
test('metadata controls station and lane, and unnumbered IDs never become large text', () => {
  assert.deepEqual(label({id:'holdout-infer-abcd1234-003', agent_id:'evaluation', lane:'optimization'}), {series:'EVAL', serial:'003'});
  assert.deepEqual(label({id:'opaque-id', agent_id:'inference', lane:'held_out_test'}), {series:'HOLDOUT-INFER', serial:'—'});
  assert.deepEqual(label({id:'train-001', agent_id:'train', lane:'optimization'}), {series:'TRAIN', serial:'001'});
});
