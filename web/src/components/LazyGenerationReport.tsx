import { useState } from "react";
import useSWR from "swr";
import type { TicketDetail } from "../lib/api";
import { ticketRefreshInterval } from "../lib/polling";
import { GenerationReport } from "./GenerationReport";

/** Fetch diagnostic samples only after the user opens the report. */
export function LazyGenerationReport({ ticketId, status, attempts = [], heartbeatId, heartbeats = [] }: {
  ticketId: string; status: string;
  attempts?: { revision?: string; started_at?: string }[];
  heartbeatId?: string;
  heartbeats?: { id: string; started_at: string }[];
}) {
  const selected = heartbeats.find(h => h.id === heartbeatId);
  const next = selected && heartbeats.filter(h => Date.parse(h.started_at) > Date.parse(selected.started_at))
    .sort((a, b) => Date.parse(a.started_at) - Date.parse(b.started_at))[0];
  const revision = selected ? [...attempts]
    .filter(a => a.started_at && (!next || Date.parse(a.started_at) < Date.parse(next.started_at)))
    .sort((a, b) => Date.parse(a.started_at!) - Date.parse(b.started_at!)).at(-1)?.revision ?? "" : undefined;
  const scope = `${ticketId}:${revision ?? "latest"}`;
  const [openTicket, setOpenTicket] = useState<string | null>(null);
  const open = openTicket === scope;
  const { data, error, mutate } = useSWR<TicketDetail>(
    open ? `/api/tickets/${encodeURIComponent(ticketId)}?view=generation_report${revision !== undefined ? `&revision=${encodeURIComponent(revision)}` : ""}` : null,
    { refreshInterval: ticketRefreshInterval({ status }) },
  );
  return <details open={open} onToggle={(event) => setOpenTicket(event.currentTarget.open ? scope : null)}
    className="my-3 rounded-bezel border border-sky-500/20 p-3 text-xs text-slate-300">
    <summary className="cursor-pointer text-sky-300">Generation diagnostics</summary>
    {open && (!data && !error ? <p role="status" className="mt-2">Loading diagnostics…</p>
      : error ? <p role="alert" className="mt-2">Could not load diagnostics. <button onClick={() => void mutate()} className="underline">Try again</button></p>
      : Object.keys(data?.generation_report || {}).length
        ? <GenerationReport report={data?.generation_report} expanded />
        : <p className="mt-2">No generation diagnostics available.</p>)}
  </details>;
}
