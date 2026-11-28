/** Station identity comes from metadata; IDs supply only a display serial. */
export function ticketCardLabel(ticket: { id: string; agent_id: string; lane: string }) {
  const stages: Record<string, string> = {
    data: "DATA", train: "TRAIN", inference: "INFER", evaluation: "EVAL",
    infrastructure: "INFRA", orchestrator: "ORCHESTRATOR", registry: "REGISTRY",
  };
  const stage = stages[ticket.agent_id] || ticket.agent_id.toUpperCase();
  return {
    series: `${ticket.lane === "held_out_test" ? "HOLDOUT-" : ""}${stage}`,
    serial: /-(\d+)(?:-eval)?$/.exec(ticket.id)?.[1] || "—",
  };
}
