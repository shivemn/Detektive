// The console on a recorded snapshot (scripts/snapshot.mjs), with no API
// behind it. Verdicts are kept in memory for the visit, and a few alerts held
// back from the snapshot arrive one by one, as they would on the stream.

import type {
  Account,
  AlertSummary,
  AlertView,
  Case,
  Decided,
  Graph,
  Overview,
  QueueRow,
  Source,
  Status,
} from "./types";

export interface Snapshot {
  overview: Overview;
  queue: QueueRow[];
  /// Alerts that "arrive" while the demo is open.
  held: QueueRow[];
  alerts: Record<string, AlertView>;
  graphs: Record<string, Graph>;
  accounts: Record<string, Account>;
}

const files = import.meta.glob<{ default: Snapshot }>("../demo-snapshot.json");

export async function demoSource(): Promise<Source> {
  const load = Object.values(files)[0];
  if (!load) throw new Error("no demo-snapshot.json: run `npm run snapshot` against a running API first");
  const snap = structuredClone((await load()).default);
  const queue = [...snap.queue];
  const now = () => Date.now() / 1000;
  const counts = (): Overview["cases"] => {
    const c: Partial<Record<Status, number>> = {};
    for (const r of queue) if (r.status !== "open") c[r.status] = (c[r.status] ?? 0) + 1;
    return c;
  };
  const find = <T>(table: Record<string, T>, id: number, what: string): Promise<T> =>
    table[id] ? Promise.resolve(structuredClone(table[id])) : Promise.reject(new Error(`${what} ${id} is not in the demo snapshot`));

  return {
    demo: true,
    overview: async () => ({ ...snap.overview, alerts: snap.overview.alerts, cases: counts() }),
    queue: async (q) =>
      queue
        .filter((r) => (q.status === "open" ? r.status === "open" : q.status === "decided" ? r.status !== "open" : true))
        .filter((r) => q.pattern === "" || r.pattern === q.pattern)
        .sort((a, b) => b.score - a.score),
    alert: (id) => find(snap.alerts, id, "Alert"),
    graph: (id) => find(snap.graphs, id, "Alert"),
    account: (id) => find(snap.accounts, id, "Account"),
    async verdict(id, verdict, analyst, note): Promise<Decided> {
      const a = snap.alerts[id];
      const row = queue.find((r) => r.tx_id === id);
      if (!a || !row) throw new Error(`Alert ${id} is not in the demo snapshot`);
      const c: Case = { alert_id: id, status: verdict, assignee: a.case?.assignee ?? analyst, updated_at: now() };
      a.case = c;
      a.history = [...a.history, { verdict, analyst, note, at: now() }];
      row.status = verdict;
      row.assignee = c.assignee;
      return { case: c, history: a.history };
    },
    async assign(id, analyst): Promise<Case> {
      const a = snap.alerts[id];
      const row = queue.find((r) => r.tx_id === id);
      if (!a || !row) throw new Error(`Alert ${id} is not in the demo snapshot`);
      a.case = { alert_id: id, status: a.case?.status ?? "open", assignee: analyst, updated_at: now() };
      row.assignee = analyst;
      return a.case;
    },
    live(onAlert: (a: AlertSummary) => void) {
      const held = [...snap.held];
      const timer = setInterval(() => {
        const next = held.shift();
        if (!next) return clearInterval(timer);
        queue.push(next);
        onAlert(next);
      }, 20_000);
      return () => clearInterval(timer);
    },
  };
}
