import { expect, test } from "vitest";
import { frame, sequence, related } from "./investigation";
import type { Graph } from "./types";
import report from "./evaluation.json";

test("a partial replay hides later payments and their endpoints even on ties", () => {
  const g = {
    nodes: [1,2,3].map((id) => ({ id })),
    edges: [
      { tx_id: 2, ts: 2, src: 2, dst: 3 },
      { tx_id: 1, ts: 2, src: 1, dst: 2 },
    ],
  } as Graph;
  const partial = frame(g, sequence(g), 1);
  expect(partial.edges.map((e) => e.tx_id)).toEqual([1]);
  expect(partial.nodes.map((n) => n.id)).toEqual([1, 2]);
  expect(g.edges).toHaveLength(2);
});

test("suggestions link both directions without removing any queue rows", () => {
  const rows = [[1,2],[2,1],[2,3],[4,1],[3,4]].map(([src,dst],tx_id) => ({src,dst,tx_id}));
  expect(related(rows[0], rows)).toEqual(rows.slice(1,4));
  expect(rows).toHaveLength(5);
});

test("calibration bins and budget comparisons reconcile", () => {
  expect(report.reliability.reduce((n, r) => n+r.count, 0)).toBe(report.transactions);
  expect(report.reliability.reduce((n, r) => n+r.hits, 0)).toBe(report.positive);
  expect(report.listedHits + report.unlistedHits).toBe(report.tp);
  for (const k of [50,100,250]) {
    const [all,skip] = report.budget.filter((r) => r.k === k);
    expect(all.reviewed).toBe(skip.reviewed);
    expect(all.excludeShared).toBe(false);
    expect(skip.excludeShared).toBe(true);
  }
});
