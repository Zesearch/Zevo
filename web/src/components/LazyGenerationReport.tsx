import { useState } from "react";
import useSWR from "swr";
import type { TicketDetail } from "../lib/api";
import { ticketRefreshInterval } from "../lib/polling";
import { generationRevision } from "../lib/generationRevision";
import { GenerationReport } from "./GenerationReport";

/** Fetch diagnostic samples only after the user opens the report. */
export function LazyGenerationReport({ ticketId, status, attempts = [], heartbeatId, heartbeats = [] }: {
  ticketId: string; status: string;
  attempts?: { revision?: string; started_at?: string }[];
  heartbeatId?: string;
  heartbeats?: { id: string; started_at: string; activation_phase?: string }[];
}) {
  const selected = heartbeats.find(h => h.id === heartbeatId);
  const revision = generationRevision(attempts, selected);
  const scope = `${ticketId}:${revision ?? "latest"}`;
  const [openTicket, setOpenTicket] = useState<string | null>(null);
  const open = openTicket === scope;
  const { data, error, mutate } = useSWR<TicketDetail>(
    open && revision ? `/api/tickets/${encodeURIComponent(ticketId)}?view=generation_report${revision !== undefined ? `&revision=${encodeURIComponent(revision)}` : ""}` : null,
    { refreshInterval: ticketRefreshInterval({ status }) },
  );
  if (!revision) return null;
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
