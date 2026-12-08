import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';
import { transformWithEsbuild } from 'vite';
const source = readFileSync(new URL('../src/lib/scoreAxis.ts', import.meta.url), 'utf8');
const { code } = await transformWithEsbuild(source, 'scoreAxis.ts', { loader: 'ts' });
const { scoreAxis, visibleScoreTicks } = await import(`data:text/javascript;base64,${Buffer.from(code).toString('base64')}`);

test('percentage bounds round outward after 10% padding bounded to 2–5 points', () => {
  for (const [values, min, max] of [[[60, 67], 58, 69], [[33, 66], 29, 70], [[64, 65], 62, 67], [[10, 90], 5, 95]]) {
    const axis = scoreAxis(values, true);
    assert.equal(axis.yMin, min);
    assert.equal(axis.yMax, max);
    assert(axis.yTicks.length >= 4 && axis.yTicks.length <= 6);
    assert(axis.yTicks.every(t => t >= min && t <= max));
  }
});

test('ticks stay sparse across narrow, wide, and boundary ranges', () => {
  for (let lo = 0; lo <= 100; lo += 2.5) {
    for (const span of [0, 1, 7, 20, 33, 80, 100]) {
      const values = [lo, Math.min(100, lo + span)];
      const { yMin, yMax, yTicks } = scoreAxis(values, true);
      assert(yTicks.length >= 2 && yTicks.length <= 6);
      assert(yTicks.every(t => t >= yMin && t <= yMax));
      assert(values.every(v => v >= yMin && v <= yMax));
    }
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


test('measured tick selection preserves endpoints and prevents label overlap', () => {
  for (const values of [[31.6, 69.8], [60, 70], [0, 100], [64, 65]]) {
    const {yMin,yMax,yTicks} = scoreAxis(values,true);
    assert.deepEqual(visibleScoreTicks(yTicks,yMin,yMax,0),[]);
    for (const height of [80,128,200,400]) {
      const ticks = visibleScoreTicks(yTicks,yMin,yMax,height);
      assert.equal(ticks[0],yTicks[0]);
      assert.equal(ticks.at(-1),yTicks.at(-1));
      assert(ticks.slice(1).every((v,i)=>(v-ticks[i])*height/(yMax-yMin)>=24));
    }
  }
});


test('9c4c3a01 includes the 70% tick after outward integer rounding', () => {
  const {yMin,yMax,yTicks} = scoreAxis([28.45903664479418,66.15928306659847],true);
  assert.equal(yMin,24);
  assert.equal(yMax,70);
  assert(yTicks.includes(70));
  assert.equal(visibleScoreTicks(yTicks,yMin,yMax,80).at(-1),70);
});
