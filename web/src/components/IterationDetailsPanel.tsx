import { datasetSources, sourceLabel } from "../lib/datasetSources";
import { runRefreshInterval } from "../lib/polling";
import { useMemo, useState } from "react";
import useSWR from "swr";
import { ChevronRight, X } from "lucide-react";
import type { RunDetail } from "../lib/api";
import { assignIterations, iterationOrder } from "../lib/iterations";
import { iterationTrainingData, hasIterationEvidence } from "../lib/iterationEvidence";
import { currentPredictionArtifacts } from "../lib/predictionArtifacts";
import { fmtMetric, fmtScore, isPercentageMetric, metricScoreRange } from "../lib/format";
import { Kicker } from "./zevo/primitives";

export type Artifact = {
  id: string; ticket_id: string; role: string; path: string; local_path: string;
  exists: boolean | null; availability: string; size_bytes: number;
  meta: Record<string, unknown>; created_at: string;
};

export type ArtifactDetail = Artifact & {
  preview_kind: string;
  preview: string;
  preview_columns: string[];
  preview_rows: Array<Record<string, unknown>>;
  preview_total_rows?: number | null;
};
type DetailKind = "data" | "train" | "inference" | "evaluation";
type BenchmarkPerformance = {
  name: string;
  score: number;
  metric: string;
  direction: "min" | "max";
};
type EvaluationPerformance = {
  validation: BenchmarkPerformance[];
  test: BenchmarkPerformance[];
  validationAggregate?: number;
  testAggregate?: number;
  validationMetric: string;
  testMetric: string;
};
type Selection = {
  artifactId?: string;
  testArtifactId?: string;
  validationArtifacts?: Array<{ id: string; name: string; rows: unknown }>;
  testArtifacts?: Array<{ id: string; name: string; rows: unknown }>;
  title: string;
  kind: DetailKind;
  configuration?: unknown;
  dataRows?: unknown;
  sources?: string[];
  validationRows?: unknown;
  testRows?: unknown;
  evaluation?: EvaluationPerformance;
};

const TRAIN_PARAMETERS = [
  "num_epochs", "batch_size", "effective_batch_size", "gradient_accumulation_steps",
  "learning_rate", "max_seq_len", "optimizer", "lr_scheduler_type", "warmup_ratio",
  "weight_decay", "precision", "world_size", "lora_r", "lora_alpha", "lora_dropout",
];

function text(value: unknown): string {
  if (value == null || value === "") return "—";
  if (Array.isArray(value)) return value.map(String).join(", ") || "—";
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}

function displayKey(key: string): string {
  return key.replaceAll("_", " ");
}

function configValue(value: unknown, key: string): unknown {
  if (!value || typeof value !== "object" || Array.isArray(value)) return undefined;
  const queue: Record<string, unknown>[] = [value as Record<string, unknown>];
  const seen = new Set<Record<string, unknown>>();
  while (queue.length) {
    const current = queue.shift()!;
    if (seen.has(current)) continue;
    seen.add(current);
    if (current[key] != null && current[key] !== "") return current[key];
    for (const nested of Object.values(current)) {
      if (nested && typeof nested === "object" && !Array.isArray(nested)) {
        queue.push(nested as Record<string, unknown>);
      }
    }
  }
  return undefined;
}

function importantParameters(value: unknown) {
  return TRAIN_PARAMETERS.flatMap((key) => {
    const found = configValue(value, key);
    return found == null || found === "" ? [] : [{ key, value: text(found) }];
  });
}


function numberText(value: unknown): string {
  if (value == null || value === "") return "—";
  const numeric = Number(value);
  return Number.isFinite(numeric) && numeric >= 0 ? numeric.toLocaleString() : "—";
}

function numericScore(value: unknown): number | undefined {
  return typeof value === "number" && Number.isFinite(value) ? value : undefined;
}

function benchmarkPerformance(
  scores: Record<string, number> | undefined,
  metrics: Record<string, string> | undefined,
  directions: Record<string, "min" | "max"> | undefined,
): BenchmarkPerformance[] {
  const rows = Object.entries(scores || {}).flatMap(([name, score]) => {
    const numeric = numericScore(score);
    if (numeric == null) return [];
    return [{
      name,
      score: numeric,
      metric: metrics?.[name] || "",
      direction: directions?.[name] === "min" ? "min" as const : "max" as const,
    }];
  });
  return rows;
}

export function IterationDetailsPanel({ run }: { run: RunDetail }) {
  const { data: artifacts = [], error, isLoading } = useSWR<Artifact[]>(
    `/api/runs/${encodeURIComponent(run.id)}/artifacts?summary=true`,
    { refreshInterval: runRefreshInterval(run), revalidateOnFocus: false },
  );
  const [selection, setSelection] = useState<Selection | null>(null);
  const [collapsed, setCollapsed] = useState<Set<string>>(new Set());
  const [resultLane, setResultLane] = useState<"validation" | "test">("validation");
  const [previewPage, setPreviewPage] = useState(1);
  const [dataSource, setDataSource] = useState("");
  const [sourceCounts, setSourceCounts] = useState<Record<string, Record<string, number>>>({});
  const [validationArtifactId, setValidationArtifactId] = useState<string | null>(null);
  const [testArtifactId, setTestArtifactId] = useState<string | null>(null);
  const detailArtifactId = selection?.kind === "inference"
    ? (resultLane === "test"
        ? testArtifactId || selection.testArtifactId
        : validationArtifactId || selection.artifactId)
    : selection?.artifactId;
  const { data: detail, error: previewError } = useSWR<ArtifactDetail>(
    detailArtifactId
      ? `/api/runs/${encodeURIComponent(run.id)}/artifacts/${detailArtifactId}?preview_page=${previewPage}&preview_page_size=10${selection?.kind === "data" && dataSource ? `&source=${encodeURIComponent(dataSource)}` : ""}`
      : null,
    { keepPreviousData: false, revalidateOnFocus: false, revalidateIfStale: false, onSuccess: (result) => {
      if (selection?.kind === "data") {
        setSourceCounts((current) => ({ ...current, [result.id]: { ...current[result.id], ...(result.meta.training_source_counts as Record<string, number> || {}) } }));
      }
    } },
  );

  const groups = useMemo(() => {
    const ticketInfo = assignIterations(run.tickets);
    const ticketById = new Map(run.tickets.map((ticket) => [ticket.id, ticket]));
    const byKey = new Map<string, Artifact[]>();
    for (const artifact of artifacts) {
      const key = ticketInfo.get(artifact.ticket_id)?.key;
      if (key && !ticketById.get(artifact.ticket_id)?.mid_training_parent) byKey.set(key, [...(byKey.get(key) || []), artifact]);
    }
    let activeData: Artifact[] = [];
    return iterationOrder(run.tickets).map((entry) => {
      const artifactsForRound = byKey.get(entry.key) || [];
      const roundTickets = entry.ticketIds.map((id) => ticketById.get(id)!);
      activeData = iterationTrainingData(artifactsForRound, roundTickets, ticketById, activeData);
      const preparingData = roundTickets.some((ticket) => ticket.agent_id === "data"
        && ticket.lane === "optimization");
      return { ...entry, artifacts: artifactsForRound, activeData: [...activeData], preparingData };
    }).filter((entry) => entry.preparingData || hasIterationEvidence(entry.artifacts, entry.activeData));
  }, [artifacts, run.tickets]);

  if (error) return <div className="rounded-bezel border border-coral-500/30 p-4 text-sm text-coral-300">Failed to load iteration details.</div>;
  if (isLoading) return <div role="status" className="rounded-bezel border border-hair p-8 text-center text-sm text-dim">Loading iteration details…</div>;
  if (!groups.length) return <div className="rounded-bezel border border-dashed border-hair p-8 text-center text-sm text-dim">—</div>;

  const ticketById = new Map(run.tickets.map((ticket) => [ticket.id, ticket]));
  const selectedParameters = selection?.kind === "train"
    ? importantParameters(selection.configuration)
    : [];
  const selectedTotalRows = selection?.kind === "data"
    ? selection.dataRows
    : selection?.kind === "inference"
      ? resultLane === "test"
        ? selection.testArtifacts?.find(
            (item) => item.id === (testArtifactId || selection.testArtifactId),
          )?.rows ?? selection.testRows
        : selection.validationArtifacts?.find(
            (item) => item.id === (validationArtifactId || selection.artifactId),
          )?.rows ?? selection.validationRows
      : undefined;
  const selectedTotal = Number(detail?.preview_total_rows ?? selectedTotalRows);
  const previewPageCount = Number.isFinite(selectedTotal) && selectedTotal > 0
    ? Math.min(10, Math.ceil(selectedTotal / 10))
    : 1;

  return (
    <div className="space-y-5">
      {groups.map((group) => {
        const isCollapsed = collapsed.has(group.key);
        const data = group.activeData.find((item) => item.role === "training_dataset");
        const train = group.artifacts.find((item) => {
          const ticket = ticketById.get(item.ticket_id);
          return ticket?.agent_id === "train" && item.role === "checkpoint"
            && item.meta.checkpoint_kind !== "intermediate";
        }) || group.artifacts.find((item) => ticketById.get(item.ticket_id)?.agent_id === "train" && item.role === "checkpoint");
        const validationPredictions = currentPredictionArtifacts(group.artifacts.filter((item) => {
          const ticket = ticketById.get(item.ticket_id);
          return ticket?.agent_id === "inference" && ticket.lane === "optimization"
            && item.role === "predictions";
        }));
        const infer = validationPredictions[0];
        const testPredictions = currentPredictionArtifacts(group.artifacts.filter((item) => {
          const ticket = ticketById.get(item.ticket_id);
          return ticket?.lane === "held_out_test" && item.role === "predictions";
        }));
        const testPrediction = testPredictions[0];
        const testEvidence = testPrediction || group.artifacts.find((item) => {
          const ticket = ticketById.get(item.ticket_id);
          return ticket?.lane === "held_out_test" && item.role === "scoring_questions";
        });
        const journal = run.history.find((item) => (
          group.kind === "baseline"
            ? Number(item.iteration) === group.num && item.source === "baseline"
            : Number(item.iteration) === group.num && item.source !== "baseline"
        )) || run.history.find((item) => Number(item.iteration) === group.num);
        const dataMeta = data?.meta || {};
        const sources = datasetSources(dataMeta);
        const trainMeta = train?.meta || {};
        const inferMeta = infer?.meta || {};
        const validationArtifacts = validationPredictions.map((item, index) => ({
          id: item.id,
          name: text(item.meta.suite_member_name || `Validation ${index + 1}`),
          rows: item.meta.n_rows,
        }));
        const validationRows = validationArtifacts.reduce(
          (total, item) => total + (Number(item.rows) || 0), 0,
        );
        const testMeta = testEvidence?.meta || {};
        const model = text(trainMeta.base_model || inferMeta.base_model || journal?.base_model);
        const method = text(trainMeta.training_method || journal?.training_method);
        const trainParameters = importantParameters(trainMeta.configuration);
        const testArtifacts = testPredictions.map((item, index) => ({
          id: item.id,
          name: text(item.meta.suite_member_name || `Test ${index + 1}`),
          rows: item.meta.n_rows,
        }));
        // The held-out suite's prepared question artifacts exist before its
        // Inference ticket publishes predictions. Count every named member,
        // not just the newest scoring_questions artifact (one benchmark).
        // Artifacts are newest-first, so a repeated preparation keeps only
        // the latest count for each member.
        const preparedRowsBySet = new Map<string, number>();
        for (const item of group.artifacts) {
          const ticket = ticketById.get(item.ticket_id);
          if (ticket?.lane !== "held_out_test" || item.role !== "scoring_questions") continue;
          const name = String(item.meta.suite_member_name || item.meta.test_set_name || item.id);
          if (preparedRowsBySet.has(name)) continue;
          const rows = Number(item.meta.question_rows ?? item.meta.n_rows ?? item.meta.n_rows_out);
          if (Number.isFinite(rows) && rows > 0) preparedRowsBySet.set(name, rows);
        }
        const preparedTestRows = [...preparedRowsBySet.values()].reduce(
          (total, rows) => total + rows, 0,
        );
        const predictionRows = testArtifacts.reduce(
          (total, item) => total + (Number(item.rows) || 0), 0,
        );
        const testRows = preparedTestRows || predictionRows
          || testMeta.n_rows || testMeta.question_rows || testMeta.n_rows_out;
        const validationCount = numberText(validationRows || inferMeta.n_rows);
        const testCount = numberText(testRows);
        const validationAggregate = numericScore(journal?.score);
        const testAggregate = numericScore(journal?.test_score);
        const validationPerformance = benchmarkPerformance(
          journal?.validation_scores,
          journal?.validation_metrics,
          journal?.validation_metric_directions,
        );
        const testPerformance = benchmarkPerformance(
          journal?.test_scores,
          journal?.test_metrics,
          journal?.test_metric_directions,
        );
        const hasEvaluation = validationAggregate != null || testAggregate != null
          || validationPerformance.length > 0 || testPerformance.length > 0;

        return (
          <section key={group.key} className="overflow-hidden rounded-bezel border border-hair bg-panel/60">
            <button
              type="button"
              aria-expanded={!isCollapsed}
              onClick={() => setCollapsed((current) => {
                const next = new Set(current);
                next.has(group.key) ? next.delete(group.key) : next.add(group.key);
                return next;
              })}
              className={`flex w-full flex-wrap items-baseline gap-x-6 gap-y-2 border-l-2 border-l-brass-400/70 px-4 py-3 text-left transition hover:bg-brass-500/[0.035] ${
                isCollapsed ? "" : "border-b border-hair"
              }`}
            >
              <ChevronRight
                size={13}
                className={`self-center text-brass-400 transition-transform ${isCollapsed ? "" : "rotate-90"}`}
              />
              <span className="font-mono text-xs font-semibold uppercase tracking-[0.14em] text-brass-300">
                {group.label}
              </span>
              <span className="readout text-sm text-slate-100">
                <span className="mr-1.5 font-mono text-2xs uppercase tracking-[0.12em] text-slate-100">Val</span>
                {fmtScore(journal?.score, run.validation_metric)}
              </span>
              <span className="readout text-sm text-brass-300">
                <span className="mr-1.5 font-mono text-2xs uppercase tracking-[0.12em] text-brass-300">Test</span>
                {fmtScore(journal?.test_score, run.metric)}
              </span>
            </button>
            {!isCollapsed && (
            <div className="grid grid-cols-1 divide-y divide-hair md:grid-cols-2 xl:grid-cols-5 xl:divide-x xl:divide-y-0">
              <Fact
                label="Data"
                value={group.kind === "baseline" || !data ? "—" : `Train ${numberText(dataMeta.training_rows)} · ${sources.length === 1 ? sourceLabel(sources[0]) : `${sources.length || "—"} sources`}`}
                onClick={group.kind !== "baseline" && data ? () => {
                  setPreviewPage(1);
                  setDataSource(sources.length > 1 ? sources[0] : "");
                  setSourceCounts({});
                  setSelection({
                    artifactId: data.id,
                    title: sources.length > 1 ? "Sources" : "Dataset preview",
                    sources,
                    kind: "data",
                    dataRows: dataMeta.training_rows,
                  });
                } : undefined}
              />
              <Fact
                label="Model"
                value={model}
              />
              <Fact
                label="Train method"
                value={group.kind === "baseline" ? "—" : method}
                onClick={group.kind !== "baseline" && trainParameters.length ? () => setSelection({
                  title: "Train method",
                  kind: "train",
                  configuration: trainMeta.configuration,
                }) : undefined}
              />
              <Fact
                label="Predictions"
                value={validationCount === "—" && testCount === "—"
                  ? "—" : `Val ${validationCount} · Test ${testCount}`}
                onClick={infer || testPrediction ? () => {
                  setPreviewPage(1);
                  setResultLane(infer ? "validation" : "test");
                  setValidationArtifactId(infer?.id || null);
                  setTestArtifactId(testPrediction?.id || null);
                  setSelection({
                    artifactId: infer?.id,
                    testArtifactId: testPrediction?.id,
                    validationArtifacts,
                    testArtifacts,
                    title: "Predictions",
                    kind: "inference",
                    validationRows: validationRows || inferMeta.n_rows,
                    testRows,
                  });
                } : undefined}
              />
              <Fact
                label="Evaluation"
                value={hasEvaluation
                  ? `Val ${fmtScore(validationAggregate, run.validation_metric)} · Test ${fmtScore(testAggregate, run.metric)}`
                  : "—"}
                onClick={hasEvaluation ? () => setSelection({
                  title: "Benchmark performance",
                  kind: "evaluation",
                  evaluation: {
                    validation: validationPerformance,
                    test: testPerformance,
                    validationAggregate,
                    testAggregate,
                    validationMetric: run.validation_metric,
                    testMetric: run.metric,
                  },
                }) : undefined}
              />
            </div>
            )}
          </section>
        );
      })}

      {selection && (
        <div className="fixed inset-0 z-50 flex justify-end bg-black/45" onClick={() => setSelection(null)}>
          <aside className="h-full w-[92vw] max-w-7xl overflow-auto border-l border-hair bg-panel p-5 shadow-2xl" onClick={(event) => event.stopPropagation()}>
            <div className="mb-4 flex items-center justify-between gap-3">
              <Kicker strong>{selection.title}</Kicker>
              <button type="button" className="btn" onClick={() => setSelection(null)}><X size={14} /></button>
            </div>

            {selectedParameters.length > 0 && (
              <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-4">
                {selectedParameters.map(({ key, value }) => (
                  <div key={key}
                    className="min-w-0 rounded-md border border-brass-500/25 bg-canvas/70 p-4 shadow-[inset_0_1px_0_rgba(255,255,255,0.025)]">
                    <Kicker className="!text-brass-300">{displayKey(key)}</Kicker>
                    <p className="mt-2 break-words font-mono text-sm text-slate-200">{value}</p>
                  </div>
                ))}
              </div>
            )}
            {selection.kind === "evaluation" && selection.evaluation && (
              <EvaluationPerformancePanel value={selection.evaluation} />
            )}
            {selection.kind === "inference" && (selection.artifactId || selection.testArtifactId) && (
              <div className="mt-4 flex items-center gap-2">
                <button type="button" disabled={!selection.artifactId}
                  onClick={() => { setResultLane("validation"); setPreviewPage(1); }}
                  className={`btn ${resultLane === "validation" ? "btn-brass" : ""} disabled:cursor-not-allowed disabled:opacity-40`}>
                  Validation · {numberText(selection.validationRows)}
                </button>
                <button type="button" disabled={!selection.testArtifactId}
                  onClick={() => { setResultLane("test"); setPreviewPage(1); }}
                  className={`btn ${resultLane === "test" ? "btn-brass" : ""} disabled:cursor-not-allowed disabled:opacity-40`}>
                  Test · {numberText(selection.testRows)}
                </button>
              </div>
            )}
            {selection.kind === "inference"
              && resultLane === "validation"
              && (selection.validationArtifacts?.length || 0) > 1 && (
              <div className="mt-3 flex flex-wrap gap-2">
                {selection.validationArtifacts!.map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => { setValidationArtifactId(item.id); setPreviewPage(1); }}
                    className={`btn ${
                      item.id === (validationArtifactId || selection.artifactId)
                        ? "btn-brass" : ""
                    }`}
                  >
                    {item.name} · {numberText(item.rows)}
                  </button>
                ))}
              </div>
            )}
            {selection.kind === "inference"
              && resultLane === "test"
              && (selection.testArtifacts?.length || 0) > 1 && (
              <div className="mt-3 flex flex-wrap gap-2">
                {selection.testArtifacts!.map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => { setTestArtifactId(item.id); setPreviewPage(1); }}
                    className={`btn ${
                      item.id === (testArtifactId || selection.testArtifactId)
                        ? "btn-brass" : ""
                    }`}
                  >
                    {item.name} · {numberText(item.rows)}
                  </button>
                ))}
              </div>
            )}
            {selection.kind === "data" && (selection.sources?.length || 0) > 1 && (
              <div className="mb-3 flex flex-wrap gap-2">
                {selection.sources!.map((source) => (
                  <button key={source} type="button" title={source}
                    onClick={() => { setDataSource(source); setPreviewPage(1); }}
                    className={`btn ${dataSource === source ? "btn-brass" : ""}`}>
                    {sourceLabel(source)} · {numberText(sourceCounts[selection.artifactId || ""]?.[source] ?? (detail?.meta.training_source_counts as Record<string, number> | undefined)?.[source])}
                  </button>
                ))}
              </div>
            )}
            {(selection.kind === "data" || (selection.kind === "inference" && detailArtifactId)) && (
              detail?.preview_rows?.length
                ? <div className={selection.kind === "inference" ? "mt-3" : ""}>
                    <TablePreview columns={detail.preview_columns} rows={detail.preview_rows} page={previewPage} pageSize={10} />
                    <Pagination page={previewPage} pageCount={previewPageCount} onPage={setPreviewPage} />
                  </div>
                : <div className={`${selection.kind === "inference" ? "mt-3" : ""} rounded-md border border-dashed border-hair p-8 text-center text-sm text-dim`}>
                    {previewError ? "Unable to load preview. Please try again."
                      : detail ? (selection.kind === "data" && detail.preview
                          ? detail.preview : "—")
                        : "Loading preview…"}
                  </div>
            )}
          </aside>
        </div>
      )}
    </div>
  );
}

function EvaluationPerformancePanel({ value }: { value: EvaluationPerformance }) {
  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <PerformanceSuite
        title="Validation performance"
        rows={value.validation}
        aggregate={value.validationAggregate}
        aggregateMetric={value.validationMetric}
      />
      <PerformanceSuite
        title="Final Test performance"
        rows={value.test}
        aggregate={value.testAggregate}
        aggregateMetric={value.testMetric}
      />
    </div>
  );
}

function displayedScoreScale(metric: string): string {
  if (isPercentageMetric(metric)) return "0–100%";
  return metricScoreRange(metric) === "Task-defined" ? "Decimal · task-defined" : "0–1";
}

function PerformanceSuite({
  title, rows, aggregate, aggregateMetric,
}: {
  title: string;
  rows: BenchmarkPerformance[];
  aggregate?: number;
  aggregateMetric: string;
}) {
  const accent = "text-brass-300";
  const frame = "border-brass-500/25";
  return (
    <section className={`overflow-hidden rounded-bezel border ${frame} bg-canvas/55`}>
      <div className="flex flex-wrap items-start justify-between gap-3 border-b border-hair bg-panel/55 px-4 py-3">
        <div>
          <Kicker strong className={accent}>{title}</Kicker>
          <p className="mt-1 font-mono text-2xs text-slate-500">
            {rows.length ? `${rows.length} benchmark${rows.length === 1 ? "" : "s"} evaluated` : "—"}
          </p>
        </div>
        {aggregate != null && (
          <div className="text-right">
            <Kicker>Suite average</Kicker>
            <p className={`mt-1 font-mono text-lg tabular-nums ${accent}`}>
              {fmtScore(aggregate, aggregateMetric)}
            </p>
          </div>
        )}
      </div>
      {rows.length ? (
        <div className="overflow-x-auto">
          <table className="w-full min-w-[24rem] border-collapse text-left font-mono text-xs">
            <thead>
              <tr className="text-2xs uppercase tracking-[0.12em] text-slate-500">
                <th className="border-b border-hair px-4 py-2 font-medium">Benchmark</th>
                <th className="border-b border-hair px-4 py-2 font-medium">Metric</th>
                <th className="border-b border-hair px-4 py-2 text-right font-medium">Performance</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <tr key={row.name} className="even:bg-white/[0.015]">
                  <td className="border-b border-hair px-4 py-3 text-slate-200">{row.name}</td>
                  <td className="border-b border-hair px-4 py-3 text-slate-400">
                    {fmtMetric(row.metric)}
                    <span className="ml-1.5 text-slate-600">{row.direction === "min" ? "↓" : "↑"}</span>
                    <span className="mt-1 block font-mono text-2xs text-slate-500">
                      {displayedScoreScale(row.metric)}
                    </span>
                  </td>
                  <td className={`border-b border-hair px-4 py-3 text-right text-sm tabular-nums ${accent}`}>
                    {fmtScore(row.score, row.metric)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <div className="p-8 text-center text-sm text-dim">—</div>
      )}
    </section>
  );
}

function Fact({
  label, value, hint, onClick,
}: {
  label: string; value: string; hint?: string; onClick?: () => void;
}) {
  const content = (
    <>
      <Kicker className="!text-slate-400">{label}</Kicker>
      <p className="mt-2 break-words font-mono text-sm text-slate-200">{value}</p>
      {hint && <p className="mt-1 break-words font-mono text-2xs leading-relaxed text-slate-500">{hint}</p>}
    </>
  );
  return onClick ? (
    <button type="button" onClick={onClick}
      className="min-w-0 p-4 text-left transition hover:bg-brass-500/[0.04] focus:outline-none focus-visible:ring-1 focus-visible:ring-inset focus-visible:ring-brass-400">
      {content}
    </button>
  ) : <div className="min-w-0 p-4">{content}</div>;
}

export function TablePreview({
  columns, rows, page, pageSize,
}: {
  columns: string[];
  rows: Array<Record<string, unknown>>;
  page: number;
  pageSize: number;
}) {
  return (
    <div className="overflow-hidden rounded-md border border-hair bg-canvas">
      <div className="overflow-x-auto">
        <table className="min-w-full border-collapse text-left font-mono text-xs">
          <thead className="sticky top-0 z-10 bg-panel">
            <tr>
              <th className="border-b border-r border-hair px-3 py-2 text-2xs font-medium uppercase tracking-[0.12em] text-slate-500">#</th>
              {columns.map((column) => (
                <th key={column} className={`${tableColumnWidth(column)} border-b border-r border-hair px-3 py-2 text-2xs font-medium uppercase tracking-[0.12em] text-slate-400 last:border-r-0`}>
                  {column}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, rowIndex) => (
              <tr key={rowIndex} className="align-top even:bg-white/[0.015]">
                <td className="border-b border-r border-hair px-3 py-3 text-slate-600">{(page - 1) * pageSize + rowIndex + 1}</td>
                {columns.map((column) => (
                  <td key={column} className={`${tableColumnWidth(column)} border-b border-r border-hair px-3 py-3 text-slate-300 last:border-r-0`}>
                    <TableCell column={column} value={row[column]} />
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export function Pagination({
  page, pageCount, onPage,
}: {
  page: number;
  pageCount: number;
  onPage: (page: number) => void;
}) {
  if (pageCount <= 1) return null;
  return (
    <div className="mt-3 flex flex-wrap items-center justify-center gap-1.5">
      <button type="button" className="btn" disabled={page <= 1}
        onClick={() => onPage(Math.max(1, page - 1))}>Previous</button>
      {Array.from({ length: pageCount }, (_, index) => index + 1).map((item) => (
        <button key={item} type="button" onClick={() => onPage(item)}
          className={`btn min-w-9 ${page === item ? "btn-brass" : ""}`}>
          {item}
        </button>
      ))}
      <button type="button" className="btn" disabled={page >= pageCount}
        onClick={() => onPage(Math.min(pageCount, page + 1))}>Next</button>
    </div>
  );
}

function tableColumnWidth(column: string): string {
  const normalized = column.trim().toLowerCase();
  if (normalized === "id" || normalized.endsWith("_id")) return "w-32 min-w-32 max-w-32";
  if (normalized === "prediction" || normalized.startsWith("prediction ·")) {
    return "w-[40rem] min-w-[32rem] max-w-[48rem]";
  }
  if (normalized === "ground_truth" || normalized.startsWith("ground_truth ·")) {
    return "w-[28rem] min-w-[24rem] max-w-[36rem]";
  }
  return "min-w-32 max-w-[34rem]";
}

function TableCell({ column, value }: { column: string; value: unknown }) {
  if (value == null || value === "") return <span className="text-slate-600">—</span>;
  const normalized = column.trim().toLowerCase();
  if ((normalized === "id" || normalized.endsWith("_id")) && typeof value !== "object") {
    return <div title={String(value)} className="max-w-28 truncate">{String(value)}</div>;
  }
  if (typeof value === "object") {
    return <pre className="max-h-64 min-w-64 overflow-auto whitespace-pre-wrap break-words leading-relaxed">{JSON.stringify(value, null, 2)}</pre>;
  }
  return <div className="max-h-64 min-w-24 overflow-auto whitespace-pre-wrap break-words leading-relaxed">{String(value)}</div>;
}
