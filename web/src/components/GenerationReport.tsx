import { useState } from "react";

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
  examples?: { text?: string; beginning?: string; ending?: string }[];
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
    {visible.map(([name, item], index) => <details key={name} open className="group/dataset mt-3 py-2">
      <summary className="flex cursor-pointer list-none flex-wrap items-center gap-x-3 gap-y-1 text-sm font-medium [&::-webkit-details-marker]:hidden">
        <span>{index + 1}. {name}{item.status ? ` · ${statuses[item.status] || item.status}` : ""}</span>
        <span aria-hidden="true" className="text-xs font-normal text-sky-300 group-open/dataset:hidden">Expand</span>
        <span aria-hidden="true" className="hidden text-xs font-normal text-sky-300 group-open/dataset:inline-block">Collapse</span>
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
  const [examplesOpen, setExamplesOpen] = useState(false);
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
  return <div className="mt-3 overflow-x-auto">
    <table className="w-full table-fixed text-left text-sm tabular-nums">
      <colgroup><col className="w-[36%]" /><col className="w-[32%]" /><col className="w-[32%]" /></colgroup>
      <thead>
        <tr className="border-b border-hair bg-panel/60 text-dim">
          <th scope="col" className="py-2 pl-2 pr-3 text-xs font-medium">Metric</th>
          <th scope="col" className="px-2 py-2 text-center text-xs font-medium">Previous</th>
          <th scope="col" className="px-2 py-2 text-center text-xs font-medium">Current</th>
        </tr>
      </thead>
      <tbody>
        {rows.map(([label, before, after]) => <tr key={label} className="border-b border-hair/50">
          <th scope="row" className="py-2 pl-2 pr-3 text-sm font-normal text-dim">{label}</th>
          <td className="px-2 py-2 text-center">{before}</td>
          <td className="bg-panel/30 px-2 py-2 text-center font-medium">{after}</td>
        </tr>)}
        <tr className="align-top">
          <th scope="row" className="py-2 pl-2 pr-3 text-sm font-normal">
            <button type="button" aria-expanded={examplesOpen} onClick={() => setExamplesOpen(!examplesOpen)}
              className="flex flex-wrap items-center gap-x-3 gap-y-1 text-left text-dim transition-colors hover:text-sky-300">
              <span>Output examples</span>
              <span className="text-sky-300">{examplesOpen ? "Hide" : "Show"}</span>
            </button>
          </th>
          <td className="px-2 py-2">{examplesOpen && <OutputExample evidence={previous} />}</td>
          <td className="bg-panel/30 px-2 py-2">{examplesOpen && <OutputExample evidence={current} pending={pending} />}</td>
        </tr>
      </tbody>
    </table>
  </div>;
}

function OutputExample({ evidence, pending = false }: { evidence: Evidence; pending?: boolean }) {
  const sample = evidence.examples?.[0];
  return sample?.text != null
    ? <div tabIndex={0} aria-label="Full model output" className="max-h-56 overflow-y-auto whitespace-pre-wrap break-words text-xs leading-relaxed">{sample.text}</div>
    : <p className="text-xs leading-relaxed text-dim">{pending ? "Waiting for output examples." : sample ? "Full output unavailable for this saved example." : "No output examples available."}</p>;
}
