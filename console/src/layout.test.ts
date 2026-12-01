import { describe, expect, it } from "vitest";
import { edgesForReason, layout, patternEdges } from "./layout";
import type { AlertView, Edge, Graph } from "./types";

function edge(tx_id: number, src: number, dst: number, ts: number, flags: Partial<Edge> = {}): Edge {
  return {
    tx_id, src, dst, ts,
    amount: 100, currency: "USD", received_amount: 100, received_currency: "USD",
    format: "ach", amount_inr: 8000, alert: false, pattern: false, ...flags,
  };
}

// a ring 1 → 2 → 3 → 1, closed by the alert 3 → 1; account 9 paid 2; 2 paid 8
const g: Graph = {
  nodes: [1, 2, 3, 8, 9].map((id) => ({ id, vpa: `acct${id}`, role: "other" })),
  edges: [
    edge(10, 1, 2, 100, { pattern: true }),
    edge(11, 2, 3, 200, { pattern: true }),
    edge(12, 3, 1, 300, { pattern: true, alert: true }),
    edge(13, 9, 2, 150),
    edge(14, 2, 8, 250),
  ],
};
const alert = { src: 3, dst: 1, ring: [1, 2, 3] } as AlertView;

describe("layout", () => {
  it("puts the pattern in time order, ending at the receiver", () => {
    expect(patternEdges(g).map((e) => e.tx_id)).toEqual([10, 11, 12]);
    const pos = layout(g, alert);
    // the money went 2, then 3, and ended at 1
    expect(pos.get(2)!.x).toBeLessThan(pos.get(3)!.x);
    expect(pos.get(3)!.x).toBeLessThan(pos.get(1)!.x);
  });

  it("lays out a fan in columns, money moving right", () => {
    // 5 pays 6, 7 and 8; the alert is 5 → 8; 4 paid 5 earlier; 8 then paid 9
    const fan: Graph = {
      nodes: [4, 5, 6, 7, 8, 9].map((id) => ({ id, vpa: "", role: "other" })),
      edges: [
        edge(1, 4, 5, 10),
        edge(2, 5, 6, 20, { pattern: true }),
        edge(3, 5, 7, 30, { pattern: true }),
        edge(4, 5, 8, 40, { pattern: true, alert: true }),
        edge(5, 8, 9, 35),
      ],
    };
    const pos = layout(fan, { src: 5, dst: 8, ring: [] } as unknown as AlertView);
    const x = (id: number) => pos.get(id)!.x;
    expect(x(4)).toBeLessThan(x(5));
    expect(x(5)).toBeLessThan(x(6));
    expect(x(6)).toBe(x(7));
    expect(x(7)).toBeLessThan(x(8));
    expect(x(8)).toBeLessThan(x(9));
    expect(pos.get(6)!.y).toBeLessThan(pos.get(7)!.y); // earlier on top
  });

  it("puts payers above and payees below", () => {
    const pos = layout(g, alert);
    expect(pos.get(9)!.y).toBeLessThan(pos.get(2)!.y);
    expect(pos.get(8)!.y).toBeGreaterThan(pos.get(2)!.y);
    expect(pos.size).toBe(5);
  });
});

describe("reasons point at payments", () => {
  it("rings, fan-in and the payment itself", () => {
    expect([...edgesForReason("shortest_cycle", g, alert)].sort()).toEqual([10, 11, 12]);
    expect([...edgesForReason("dst_fan_in", g, alert)]).toEqual([12]);
    expect([...edgesForReason("src_in_degree", g, alert)]).toEqual([11]);
    expect([...edgesForReason("payment_format", g, alert)]).toEqual([12]);
  });
});
