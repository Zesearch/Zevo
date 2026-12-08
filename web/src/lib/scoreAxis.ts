/** Values are already in display units (percentage points for ratio metrics). */
export function scoreAxis(values: number[], percentage: boolean) {
  const finite = values.filter(Number.isFinite);
  if (!finite.length) return { yMin: 0, yMax: 1, yTicks: [0, 1] };
  const lo = Math.min(...finite);
  const hi = Math.max(...finite);
  const span = hi - lo;
  const padding = percentage
    ? Math.min(5, Math.max(2, span * 0.1))
    : span > 0 ? span * 0.1 : Math.max(Math.abs(hi) * 0.05, 0.001);
  const clean = (value: number) => Number(value.toPrecision(12));
  // Round percentage bounds outward by at most one point, independently
  // of the tick step, so near-integer ticks remain inside a compact range.
  let yMin = clean(percentage ? Math.max(0, Math.min(100, lo - padding)) : lo - padding);
  let yMax = clean(percentage ? Math.max(0, Math.min(100, hi + padding)) : hi + padding);
  if (percentage) {
    yMin = Math.floor(yMin);
    yMax = Math.ceil(yMax);
  }
  if (yMax <= yMin) {
    yMin = percentage && yMin >= 100 ? 98 : yMin;
    yMax = percentage ? Math.min(100, yMin + 2) : yMin + padding;
  }
  const roughStep = (yMax - yMin) / 4;
  const magnitude = 10 ** Math.floor(Math.log10(roughStep));
  let yTicks: number[] = [];
  let best = Infinity;
  for (const scale of [0.1, 1, 10]) {
    for (const fraction of [1, 2, 2.5, 5, 10]) {
      const step = clean(fraction * magnitude * scale);
      if (percentage && (step < 1 || !Number.isInteger(step))) continue;
      const start = Math.ceil(yMin / step - 1e-10);
      const end = Math.floor(yMax / step + 1e-10);
      const count = end - start + 1;
      if (count < 2 || count > 6) continue;
      const penalty = Math.abs(count - 5);
      if (penalty >= best) continue;
      best = penalty;
      yTicks = Array.from({ length: count }, (_, index) => clean((start + index) * step));
    }
  }
  return { yMin, yMax, yTicks };
}

/** Fit labels to measured plot height without font-dependent auto filtering. */
export function visibleScoreTicks(ticks: number[], yMin: number, yMax: number, height: number) {
  if (height <= 0) return [];
  if (ticks.length < 3 || yMax <= yMin) return ticks;
  for (let count = ticks.length; count >= 2; count--) {
    const selected = Array.from({length: count}, (_, i) => ticks[Math.round(i * (ticks.length - 1) / (count - 1))]);
    if (selected.slice(1).every((value, i) => (value - selected[i]) * height / (yMax - yMin) >= 24)) return selected;
  }
  return [ticks[0], ticks[ticks.length - 1]];
}
