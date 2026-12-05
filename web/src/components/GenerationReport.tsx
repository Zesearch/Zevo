type Evidence = {
  fraction?: number;
  max_new_tokens?: number;
  planned_max_new_tokens?: number;
  status?: string;
  reason?: string;
  evidence_scope?: string;
  repetition?: { repetitive_fraction_of_truncated?: number };
  examples?: { beginning: string; ending: string }[];
};

const statuses: Record<string, string> = {
  waiting: "Waiting for remeasurement", running: "Remeasurement in progress",
  completed: "Remeasurement complete", retained: "Remeasurement skipped",
  paused: "Remeasurement paused", failed: "Remeasurement failed", superseded: "Remeasurement superseded",
};
const reasons: Record<string, string> = {
  unchanged_configuration: "Configuration unchanged",
  repetition_dominated_truncation: "Repetitive outputs dominate truncation",
  repetition_dominated: "Repetitive outputs dominate truncation",
  previous_length_expansion_ineffective: "A previous trial with the same configuration was ineffective",
  ineffective_length_expansion: "Length expansion was ineffective",
  token_ceiling: "Token ceiling reached", no_improvement: "Length expansion did not improve truncation",
};
const percent = (value?: number) => value == null ? "Unavailable" : `${(value * 100).toFixed(1)}%`;

export function GenerationReport({ report, expanded = false }: { report?: Record<string, unknown>; expanded?: boolean }) {
  if (!report || !Object.keys(report).length) return null;
  const benchmarks = report.benchmarks as Record<string, Evidence> || {};
  const retained = report.retained_original as Record<string, string> || {};
  const content = <>
    <p className="mt-2 text-dim">{report.lane === "held_out_test"
      ? "Held-out report · excluded from training decisions"
      : "Validation report · available to Orchestrator"}</p>
    {Object.entries(benchmarks).map(([name, item]) => <div key={name} className="mt-3">
      <div className="font-mono">{name}{item.status ? ` · ${statuses[item.status] || item.status}` : " · Previous measurement"}</div>
      {(item.reason || retained[name]) && <div className="text-sky-300">{reasons[item.reason || retained[name]] || (item.reason || retained[name]).replaceAll("_", " ")}</div>}
      {item.status && item.status !== "retained" && item.planned_max_new_tokens != null &&
        <div className="text-dim">This measurement: {item.planned_max_new_tokens} tokens</div>}
      {item.fraction != null && <>
        <div className="mt-1 text-dim">{item.evidence_scope === "current" ? "Current measurement" : "Previous measurement"}: {item.max_new_tokens ?? "?"} tokens · truncated {percent(item.fraction)}</div>
        <div className="text-dim">Repetitive among truncated responses: {percent(item.repetition?.repetitive_fraction_of_truncated)}</div>
      </>}
      {(item.status === "retained" || retained[name]) && <div className="text-sky-300">Original result retained</div>}
      <details className="mt-1"><summary className="cursor-pointer">Output examples{item.evidence_scope === "previous" || !item.status ? " · previous measurement" : ""}</summary>
        {item.examples?.length ? item.examples.map((sample, i) => <pre key={i} className="mt-2 max-h-48 overflow-auto whitespace-pre-wrap break-words">{sample.beginning}{"\n…\n"}{sample.ending}</pre>)
          : <p className="mt-2 text-dim">{item.status === "running" || item.status === "waiting" ? "Waiting for output examples." : "No output examples available."}</p>}
      </details>
    </div>)}
  </>;
  return expanded ? content : <details className="my-3 rounded-bezel border border-sky-500/20 p-3 text-xs text-slate-300">
    <summary className="cursor-pointer text-sky-300">Generation diagnostics</summary>
    {content}
  </details>;
}
