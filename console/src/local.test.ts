import { describe, expect, it } from "vitest";
import { keepDecisionsHere } from "./local";
import type { AlertView, Overview, QueueRow, Source } from "./types";

function row(tx_id: number, score: number): QueueRow {
  return { tx_id, score, status: "open", assignee: null } as QueueRow;
}

/// A read-only API: it answers reads and refuses every decision.
function readOnlyApi(): Source {
  const rows = [row(1, 0.9), row(2, 0.8), row(3, 0.7)];
  return {
    demo: false,
    overview: async () => ({ alerts: 3, cases: {}, read_only: true }) as unknown as Overview,
    queue: async (q) => (q.status === "decided" ? [] : rows.map((r) => ({ ...r }))),
    alert: async (id) => ({ ...row(id, 0.5), case: null, history: [] }) as unknown as AlertView,
    graph: async () => {
      throw new Error("not used");
    },
    account: async () => {
      throw new Error("not used");
    },
    verdict: async () => {
      throw new Error("this is a read-only demo");
    },
    assign: async () => {
      throw new Error("this is a read-only demo");
    },
    live: () => () => {},
  };
}

describe("decisions kept in the browser", () => {
  it("never calls the API to decide, and the queue reflects the decision", async () => {
    const s = keepDecisionsHere(readOnlyApi());
    expect(s.local).toBe(true);
    const d = await s.verdict(2, "genuine", "Visitor", "two hops, same amount");
    expect(d.case.status).toBe("genuine");
    expect(d.history).toHaveLength(1);

    const open = await s.queue({ status: "open", pattern: "" });
    expect(open.map((r) => r.tx_id)).toEqual([1, 3]);
    const decided = await s.queue({ status: "decided", pattern: "" });
    expect(decided.map((r) => [r.tx_id, r.status])).toEqual([[2, "genuine"]]);
  });

  it("lays decisions over the alert and the overview", async () => {
    const s = keepDecisionsHere(readOnlyApi());
    await s.assign(1, "Visitor");
    await s.verdict(1, "false_alarm", "Visitor", "");
    await s.verdict(1, "needs_more", "Visitor", "ask for statements");
    const a = await s.alert(1);
    expect(a.case?.status).toBe("needs_more");
    expect(a.case?.assignee).toBe("Visitor");
    expect(a.history.map((h) => h.verdict)).toEqual(["false_alarm", "needs_more"]);
    const o = await s.overview();
    expect(o.cases).toEqual({ needs_more: 1 });
  });
});
