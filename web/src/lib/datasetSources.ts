/** Source declarations only, never infer provenance from a training prompt. */
export function datasetSources(meta: Record<string, unknown>): string[] {
  const recipe = meta.data_recipe as Record<string, unknown> | undefined;
  const name = meta.dataset_name || recipe?.dataset_name;
  if (typeof name !== "string" || !name.trim()) return [];
  if (name.includes(" + ")) return [...new Set(name.split(/\s+\+\s+/).map(s => s.trim()).filter(Boolean))];
  // Historical recipes sometimes describe a mixture as "org/name plus ... (org/other, ...)".
  if (/\bplus\b/i.test(name)) {
    const ids = name.match(/[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+/g);
    if (ids?.length) return [...new Set(ids)];
  }
  return [name.trim()];
}

export function sourceLabel(source: string): string {
  const clean = source.split("@")[0].split(/[?#]/)[0].replace(/\/+$/, "");
  const parts = clean.split("/").filter(Boolean);
  let name = parts.at(-1) || clean;
  if (/\.(csv|jsonl?|ndjson|parquet|pq)$/i.test(name) && parts.length > 1) name = parts.at(-2)!;
  return name.replace(/\.(csv|jsonl?|ndjson|parquet|pq)$/i, "") || "—";
}
