/** One page at a time. Disposing a selection cancels its outstanding request. */
export function createTranscriptPager<T extends { seq: number }>(
  fetchPage: (cursor: number, limit: number, signal: AbortSignal) => Promise<T[]>,
  publish: (state: { events: T[]; loading: boolean; hasMore: boolean; error: string | null }) => void,
  pageSize = 200,
) {
  let events: T[] = [], cursor = 0, loading = false, hasMore = true, disposed = false;
  let error: string | null = null;
  const controller = new AbortController();
  const emit = () => { if (!disposed) publish({ events, loading, hasMore, error }); };
  return {
    async next() {
      if (loading || disposed) return;
      loading = true; error = null; emit();
      try {
        const rows = await fetchPage(cursor, pageSize, controller.signal);
        if (disposed) return;
        const fresh = rows.filter(row => row.seq > cursor);
        if (fresh.length) { events = [...events, ...fresh]; cursor = fresh[fresh.length - 1].seq; }
        hasMore = rows.length === pageSize;
      } catch (e) { if (!disposed) error = String(e); }
      finally { loading = false; emit(); }
    },
    dispose() { disposed = true; controller.abort(); },
  };
}
