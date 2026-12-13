import type { AlertSummary, Edge, Graph } from "./types";

type Link = Pick<AlertSummary, "tx_id" | "src" | "dst">;

export function related<T extends Link>(current: Link, rows: T[]) {
  const accounts = new Set([current.src, current.dst]);
  return rows.filter((r) => r.tx_id !== current.tx_id && (accounts.has(r.src) || accounts.has(r.dst)));
}

export function sequence(graph: Graph) {
  return [...graph.edges].sort((a, b) => a.ts - b.ts || a.tx_id - b.tx_id);
}

// Limit bundles and their amounts to the visible prefix, including at timestamp ties.
export function frame(graph: Graph, ordered: Edge[], count: number): Graph {
  const edges = ordered.slice(0, count);
  const accounts = new Set(edges.flatMap((e) => [e.src, e.dst]));
  return { nodes: graph.nodes.filter((n) => accounts.has(n.id)), edges };
}
