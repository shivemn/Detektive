// The console against a read-only API (the public demo). Everything is read
// from the API; decisions are kept here, in the visitor's browser, and laid
// over what the API returns, so the queue and the case view behave as they
// do on a writable API. Nothing a visitor does reaches the shared database.

import type { AlertView, Case, Decided, Overview, QueueRow, Source, Status, VerdictEntry } from "./types";

export function keepDecisionsHere(api: Source): Source {
  const cases = new Map<number, Case>();
  const added = new Map<number, VerdictEntry[]>();
  const now = () => Date.now() / 1000;

  const row = (r: QueueRow): QueueRow => {
    const c = cases.get(r.tx_id);
    return c ? { ...r, status: c.status, assignee: c.assignee } : r;
  };
  const view = (a: AlertView): AlertView => {
    const c = cases.get(a.tx_id);
    return c ? { ...a, case: c, history: [...a.history, ...(added.get(a.tx_id) ?? [])] } : a;
  };

  return {
    ...api,
    local: true,
    async overview(): Promise<Overview> {
      const o = await api.overview();
      const counts: Partial<Record<Status, number>> = { ...o.cases };
      for (const c of cases.values()) if (c.status !== "open") counts[c.status] = (counts[c.status] ?? 0) + 1;
      return { ...o, cases: counts };
    },
    async queue(q) {
      // ask for every alert and filter here, since only this page knows which are decided
      const rows = (await api.queue({ ...q, status: "all" })).map(row);
      return rows.filter((r) => (q.status === "open" ? r.status === "open" : q.status === "decided" ? r.status !== "open" : true));
    },
    alert: async (id) => view(await api.alert(id)),
    async verdict(id, verdict, analyst, note): Promise<Decided> {
      const a = await api.alert(id);
      const c: Case = { alert_id: id, status: verdict, assignee: cases.get(id)?.assignee ?? analyst, updated_at: now() };
      cases.set(id, c);
      added.set(id, [...(added.get(id) ?? []), { verdict, analyst, note, at: now() }]);
      return { case: c, history: view(a).history };
    },
    async assign(id, analyst): Promise<Case> {
      const c: Case = { alert_id: id, status: cases.get(id)?.status ?? "open", assignee: analyst, updated_at: now() };
      cases.set(id, c);
      return c;
    },
  };
}
