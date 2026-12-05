/** Completed records stay fresh on focus/manual refresh without background polling. */
export const RUN_POLL_MS = 10_000;
export function runRefreshInterval(run?: { is_terminal: boolean }): number {
  return run?.is_terminal ? 0 : RUN_POLL_MS;
}
export function ticketRefreshInterval(ticket?: { status: string }): number {
  return ticket && ["succeeded", "failed", "cancelled", "skipped", "degraded"].includes(ticket.status)
    ? 0 : RUN_POLL_MS;
}
