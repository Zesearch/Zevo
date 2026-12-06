/** A revision starts before its remeasurement activation is dispatched.
 * Never use the next heartbeat as an upper bound: a new revision can be
 * registered hours after this activation ended, just before the next wake.
 */
export function generationRevision(
  attempts: { revision?: string; started_at?: string }[],
  selected?: { started_at: string; activation_phase?: string },
): string | undefined {
  if (!selected || !["remeasure", "remeasure_collect"].includes(selected.activation_phase || "")) return undefined;
  const started = Date.parse(selected.started_at);
  return [...attempts].filter(a => a.revision && a.started_at && Date.parse(a.started_at) <= started)
    .sort((a, b) => Date.parse(a.started_at!) - Date.parse(b.started_at!)).at(-1)?.revision;
}
