import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';
import { transformWithEsbuild } from 'vite';
const source = readFileSync(new URL('../src/lib/scoreAxis.ts', import.meta.url), 'utf8');
const { code } = await transformWithEsbuild(source, 'scoreAxis.ts', { loader: 'ts' });
const { scoreAxis } = await import(`data:text/javascript;base64,${Buffer.from(code).toString('base64')}`);

test('percentage ranges include all scores with agreed padding and outward rounding', () => {
  for (const [values, min, max] of [[[60, 67], 58, 70], [[33, 66], 25, 75], [[64, 65], 62, 67]]) {
    const axis = scoreAxis(values, true);
    assert.equal(axis.yMin, min);
    assert.equal(axis.yMax, max);
    assert.equal(axis.yTicks[0], min);
    assert.equal(axis.yTicks.at(-1), max);
  }
});

test('equal and boundary percentage scores have distinct ticks inside 0–100', () => {
  for (const values of [[0], [100], [65, 65], [0, 100], [99.99, 100]]) {
    const { yMin, yMax, yTicks } = scoreAxis(values, true);
    assert(yMax > yMin);
    assert(yMin >= 0 && yMax <= 100);
    assert(values.every(v => v >= yMin && v <= yMax));
    assert.equal(new Set(yTicks).size, yTicks.length);
    assert(yTicks.every(Number.isInteger));
  }
});

test('raw metrics keep negative, small, and greater-than-100 ranges', () => {
  for (const values of [[-8, -3], [.001, .002], [200, 260], [0], [3, 3]]) {
    const { yMin, yMax, yTicks } = scoreAxis(values, false);
    assert(yMax > yMin);
    assert(yMin < Math.min(...values) && yMax > Math.max(...values));
    assert(yTicks.every(Number.isFinite));
  }
});
