// Where each account goes in the case view, and which payments a reason is
// about.
//
// The question an analyst asks of the picture is "how did the money move", so
// money flows left to right. For a ring, the accounts go left to right in the
// order the money reached them, ending at the receiver of the alerted payment.
// For everything else, accounts go in five columns: those who paid the
// sender, the sender, those in between (paid by the sender, or paying the
// receiver), the receiver, and those the receiver paid. Within a column the
// earliest payment is on top.

import type { AlertView, Edge, Graph } from "./types";

export interface Point {
  x: number;
  y: number;
}

export const COLUMN = 220;
export const ROW = 64;

/// Payments that make up the pattern, oldest first, ending with the alert.
export function patternEdges(g: Graph): Edge[] {
  return g.edges.filter((e) => e.pattern).sort((a, b) => a.ts - b.ts || a.tx_id - b.tx_id);
}

const byTime = (a: Edge, b: Edge) => a.ts - b.ts || a.tx_id - b.tx_id;

/// Stack the accounts of each column, centred on the middle row, in the
/// order they first appear in `edges`.
function stack(columns: Map<number, number>, edges: Edge[], pos: Map<number, Point>, x0 = 0) {
  const order: number[] = [];
  for (const e of edges) for (const id of [e.src, e.dst]) if (!order.includes(id)) order.push(id);
  for (const id of columns.keys()) if (!order.includes(id)) order.push(id);
  const per = new Map<number, number[]>();
  for (const id of order) {
    const c = columns.get(id);
    if (c === undefined || pos.has(id)) continue;
    per.set(c, [...(per.get(c) ?? []), id]);
  }
  for (const [c, ids] of per) {
    ids.forEach((id, i) => pos.set(id, { x: x0 + c * COLUMN, y: (i - (ids.length - 1) / 2) * ROW }));
  }
}

export function layout(g: Graph, alert: Pick<AlertView, "src" | "dst" | "ring">): Map<number, Point> {
  const pos = new Map<number, Point>();
  const edges = [...g.edges].sort(byTime);
  const ring = alert.ring ?? [];

  if (ring.length >= 3) {
    // the ring itself, left to right in the order money reached each account
    const spine: number[] = [];
    for (const e of patternEdges(g)) for (const id of [e.src, e.dst]) if (!spine.includes(id)) spine.push(id);
    for (const id of [...ring, alert.src]) if (!spine.includes(id)) spine.push(id);
    spine.splice(spine.indexOf(alert.dst), 1);
    spine.push(alert.dst);
    spine.forEach((id, i) => pos.set(id, { x: i * COLUMN, y: i % 2 === 0 ? 0 : ROW * 0.5 }));
    // the rest: payers above the account they paid, payees below
    const count = new Map<string, number>();
    for (const e of edges) {
      for (const [other, anchor, up] of [
        [e.src, e.dst, true],
        [e.dst, e.src, false],
      ] as const) {
        if (pos.has(other) || !pos.has(anchor)) continue;
        const key = `${anchor}${up}`;
        const n = count.get(key) ?? 0;
        count.set(key, n + 1);
        const base = pos.get(anchor)!;
        const across = ((n % 5) - 2) * COLUMN * 0.22;
        const down = (1.6 + Math.floor(n / 5)) * ROW * (up ? -1 : 1);
        pos.set(other, { x: base.x + across, y: base.y + down });
      }
    }
  } else {
    const { src, dst } = alert;
    const column = new Map<number, number>([
      [src, 1],
      [dst, 3],
    ]);
    const paidBySrc = new Set(edges.filter((e) => e.src === src).map((e) => e.dst));
    const paidDst = new Set(edges.filter((e) => e.dst === dst).map((e) => e.src));
    for (const e of edges) {
      for (const id of [e.src, e.dst]) {
        if (column.has(id)) continue;
        if (paidBySrc.has(id) || paidDst.has(id)) column.set(id, 2);
        else if (e.dst === src) column.set(id, 0);
        else if (e.src === dst) column.set(id, 4);
      }
    }
    stack(column, edges, pos);
    // the sender and receiver sit on the middle row
    pos.set(src, { x: COLUMN, y: 0 });
    pos.set(dst, { x: 3 * COLUMN, y: 0 });
  }

  // anything left (connected only through others): a row at the bottom
  let spare = 0;
  const bottom = Math.max(0, ...[...pos.values()].map((p) => p.y)) + ROW * 1.5;
  for (const n of g.nodes) if (!pos.has(n.id)) pos.set(n.id, { x: spare++ * COLUMN * 0.5, y: bottom });
  return pos;
}

/// The payments a reason is about, by the feature behind it.
export function edgesForReason(feature: string, g: Graph, a: AlertView): Set<number> {
  const ids = (pick: (e: Edge) => boolean) => new Set(g.edges.filter(pick).map((e) => e.tx_id));
  const ring = new Set(
    a.ring.map((acct, i) => `${acct}>${a.ring[(i + 1) % a.ring.length]}`),
  );
  const intoDst = new Set(g.edges.filter((e) => e.dst === a.dst).map((e) => e.src));
  switch (feature) {
    case "src_out_degree":
    case "src_fan_out":
      return ids((e) => e.src === a.src);
    case "src_in_degree":
    case "src_fan_in":
      return ids((e) => e.dst === a.src);
    case "dst_in_degree":
    case "dst_fan_in":
      return ids((e) => e.dst === a.dst);
    case "dst_out_degree":
    case "dst_fan_out":
      return ids((e) => e.src === a.dst);
    case "pair_count":
      return ids((e) => e.src === a.src && e.dst === a.dst);
    case "cycles":
    case "shortest_cycle":
    case "src_cycles":
    case "dst_cycles":
    case "ring_repeats":
    case "ring_one_format":
    case "ring_amount_ratio":
    case "shortest_loop":
    case "loop_paths":
      return ids((e) => e.alert || ring.has(`${e.src}>${e.dst}`));
    case "scatter_gather":
      // out of the sender to someone who then paid the receiver
      return ids((e) => e.alert || (e.src === a.src && intoDst.has(e.dst)) || (e.dst === a.dst && e.src !== a.src));
    case "src_gather_scatter":
      return ids((e) => e.src === a.src || e.dst === a.src);
    case "dst_gather_scatter":
      return ids((e) => e.src === a.dst || e.dst === a.dst);
    default:
      // amount, currency, format, time of day: the payment itself
      return ids((e) => e.alert);
  }
}
