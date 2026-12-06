type Evidence = {
  previous?: Evidence;
  current?: Evidence;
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
  waiting: "Waiting", running: "Running",
  completed: "Completed", retained: "Skipped",
  paused: "Paused", failed: "Failed", superseded: "Superseded",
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
  const visible = Object.entries(benchmarks).filter(([name, item]) =>
    item.status !== "retained" && item.status !== "skipped" && !retained[name]);
  if (!visible.length) return null;
  const content = <>
    {visible.map(([name, item], index) => <details key={name} className="group/dataset mt-3 py-2">
      <summary className="flex cursor-pointer list-none items-center justify-between gap-3 font-mono [&::-webkit-details-marker]:hidden">
        <span>{index + 1}. {name}{item.status ? ` · ${statuses[item.status] || item.status}` : ""}</span>
        <span aria-hidden="true" className="w-4 shrink-0 text-center text-dim group-open/dataset:hidden">+</span>
        <span aria-hidden="true" className="hidden w-4 shrink-0 text-center text-dim group-open/dataset:inline-block">−</span>
      </summary>
      {(item.reason || retained[name]) && <div className="text-sky-300">{reasons[item.reason || retained[name]] || (item.reason || retained[name]).replaceAll("_", " ")}</div>}
      <MeasurementComparison item={item} />
    </details>)}
  </>;
  return expanded ? content : <details className="my-3 rounded-bezel border border-sky-500/20 p-3 text-xs text-slate-300">
    <summary className="cursor-pointer text-sky-300">Generation diagnostics</summary>
    {content}
  </details>;
}


function MeasurementComparison({ item }: { item: Evidence }) {
  const previous = item.previous ?? (item.evidence_scope !== "current" ? item : {});
  const current = item.current ?? (item.evidence_scope === "current" ? item : {});
  const pending = item.status === "running" || item.status === "waiting" || item.status === "paused";
  const tokens = (value?: number) => value == null ? "—" : value.toLocaleString("en-US");
  const metric = (value?: number, waiting = false) => value == null ? waiting ? "Pending" : "—" : percent(value);
  const rows = [
    ["Max output tokens", tokens(previous.max_new_tokens), tokens(current.max_new_tokens ?? item.planned_max_new_tokens)],
    ["Truncated responses", metric(previous.fraction), metric(current.fraction, pending)],
    ["Repetitive among truncated", metric(previous.repetition?.repetitive_fraction_of_truncated), metric(current.repetition?.repetitive_fraction_of_truncated, pending)],
  ];
  return <>
    <div className="mt-2 overflow-x-auto">
      <table className="w-full max-w-md table-fixed text-left text-xs tabular-nums">
        <colgroup><col className="w-1/2" /><col className="w-1/4" /><col className="w-1/4" /></colgroup>
        <thead><tr className="border-b border-sky-500/20 text-dim">
          <th scope="col" className="py-2 pr-4 font-normal">Metric</th>
          <th scope="col" className="px-3 py-2 font-normal">Previous</th>
          <th scope="col" className="px-3 py-2 font-normal">Current</th>
        </tr></thead>
        <tbody>{rows.map(([label, before, after]) => <tr key={label} className="border-b border-white/5">
          <th scope="row" className="py-2 pr-4 font-normal">{label}</th>
          <td className="px-3 py-2">{before}</td><td className="px-3 py-2">{after}</td>
        </tr>)}</tbody>
      </table>
    </div>
    <details className="group/examples mt-3 pt-2">
      <summary className="flex max-w-md cursor-pointer list-none items-center justify-between gap-3 font-mono text-dim [&::-webkit-details-marker]:hidden">
        <span>Output examples</span>
        <span aria-hidden="true" className="group-open/examples:hidden">Show</span>
        <span aria-hidden="true" className="hidden group-open/examples:inline-block">Hide</span>
      </summary>
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        <OutputExamples label="Previous" evidence={previous} />
        <OutputExamples label="Current" evidence={current} pending={pending} />
      </div>
    </details>
  </>;
}

function OutputExamples({ label, evidence, pending = false }: { label: string; evidence: Evidence; pending?: boolean }) {
  return <div className="mt-2 min-w-0"><div className="font-mono text-dim">{label}</div>
    {evidence.examples?.length ? evidence.examples.slice(0, 1).map((sample, i) => <pre key={i} className="mt-2 max-h-48 overflow-auto whitespace-pre-wrap break-words">{sample.beginning}{"\n…\n"}{sample.ending}</pre>)
      : <p className="mt-2 text-dim">{pending ? "Waiting for output examples." : "No output examples available."}</p>}
  </div>;
}
