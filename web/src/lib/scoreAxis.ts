/** Values are already in display units (percentage points for ratio metrics). */
export function scoreAxis(values: number[], percentage: boolean) {
  const finite = values.filter(Number.isFinite);
  if (!finite.length) return { yMin: 0, yMax: 1, yTicks: [0, 1] };
  const lo = Math.min(...finite);
  const hi = Math.max(...finite);
  const span = hi - lo;
  const padding = Math.max(span * 0.15,
    percentage ? 2 : span === 0 ? Math.max(Math.abs(hi) * 0.05, 0.001) : 0);
  const lower = percentage ? Math.max(0, Math.min(100, lo - padding)) : lo - padding;
  const upper = percentage ? Math.max(0, Math.min(100, hi + padding)) : hi + padding;
  const roughStep = (upper - lower) / 5 || 1;
  const magnitude = 10 ** Math.floor(Math.log10(roughStep));
  const fraction = roughStep / magnitude;
  // Round the interval down to a readable 1/2/5 step, yielding ~5–10 intervals.
  const niceFraction = fraction >= 5 ? 5 : fraction >= 2 ? 2 : 1;
  const step = Math.max(niceFraction * magnitude, percentage ? 1 : 0);
  const clean = (value: number) => Number(value.toPrecision(12));
  let yMin = clean(Math.floor(lower / step) * step);
  let yMax = clean(Math.ceil(upper / step) * step);
  if (percentage) {
    yMin = Math.max(0, yMin);
    yMax = Math.min(100, yMax);
  }
  if (yMax <= yMin) {
    yMin = percentage && yMin >= 100 ? 100 - step : yMin;
    yMax = percentage ? Math.min(100, yMin + step) : yMin + step;
  }
  const yTicks = Array.from(
    { length: Math.round((yMax - yMin) / step) + 1 },
    (_, index) => clean(yMin + index * step),
  );
  return { yMin, yMax, yTicks };
}
