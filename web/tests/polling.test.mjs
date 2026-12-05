import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';
import { transformWithEsbuild } from 'vite';
const source = readFileSync(new URL('../src/lib/polling.ts', import.meta.url), 'utf8');
const { code } = await transformWithEsbuild(source, 'polling.ts', { loader: 'ts' });
const { runRefreshInterval, ticketRefreshInterval } = await import(`data:text/javascript;base64,${Buffer.from(code).toString('base64')}`);
test('runs stop polling only when authoritative terminal flag is set', () => {
  assert.equal(runRefreshInterval({ is_terminal: true }), 0);
  assert.equal(runRefreshInterval({ is_terminal: false }), 10000);
  assert.equal(runRefreshInterval(), 10000);
});
test('terminal tickets stop polling; queued, running and unknown tickets keep updating', () => {
  for (const status of ['succeeded', 'failed', 'cancelled', 'skipped', 'degraded'])
    assert.equal(ticketRefreshInterval({ status }), 0);
  for (const status of ['queued', 'running', 'waiting', 'repairing'])
    assert.equal(ticketRefreshInterval({ status }), 10000);
  assert.equal(ticketRefreshInterval(), 10000);
});
