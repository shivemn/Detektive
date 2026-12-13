// What the API sends (crates/api). Times are seconds since the epoch.

export type Pattern = "ring" | "scatter-gather" | "fan-in" | "fan-out" | "back-and-forth" | "none";
export type Status = "open" | "genuine" | "false_alarm" | "needs_more";
export type Decision = Exclude<Status, "open">;

export interface AlertSummary {
  tx_id: number;
  ts: number;
  src: number;
  dst: number;
  amount: number;
  currency: string;
  amount_inr: number | null;
  format: string;
  score: number;
  threshold: number;
  network_score: number | null;
  pattern: Pattern;
  receiver_fan_in: number;
  sender_fan_out: number;
  shortest_cycle: number;
  scatter_gather: number;
}

export interface QueueRow extends AlertSummary {
  status: Status;
  assignee: string | null;
}

export interface Reason {
  feature: string;
  text: string;
  /// pushed the score up (positive) or down (negative), in log-odds
  log_odds: number;
}

export interface Case {
  alert_id: number;
  revision?: number;
  status: Status;
  assignee: string | null;
  updated_at: number;
}

export interface VerdictEntry {
  verdict: Decision;
  analyst: string;
  note: string;
  at: number;
}

export interface AlertView extends AlertSummary {
  decision?: {
    policy: { version: string; source: string; topic: string; tree_sha256: string | null; trained: string | null; order: string; window_seconds: number };
    partition: number;
    offset: string;
    cycles_truncated: boolean;
    scatter_gather_truncated: boolean;
  } | null;
  network_threshold: number | null;
  cycles: number;
  ring: number[];
  explanation: Reason[] | null;
  case: Case | null;
  history: VerdictEntry[];
}

export interface Payment {
  tx_id: number;
  ts: number;
  src: number;
  dst: number;
  amount: number;
  currency: string;
  received_amount: number;
  received_currency: string;
  format: string;
  amount_inr: number | null;
}

export interface Edge extends Payment {
  alert: boolean;
  pattern: boolean;
}

export interface GraphNode {
  id: number;
  vpa: string;
  role: "sender" | "receiver" | "ring" | "other";
}

export interface Graph {
  nodes: GraphNode[];
  edges: Edge[];
}

export interface Overview {
  payments: number;
  alerts: number;
  first_ts: number;
  last_ts: number;
  by_pattern: { pattern: Pattern; alerts: number }[];
  by_day: { day: number; alerts: number }[];
  cases: Partial<Record<Status, number>>;
  /// The API refuses decisions: a public demo.
  read_only?: boolean;
  /// A recorded demo holds only some of the alerts: how many.
  sample?: number;
}

export interface Account {
  id: number;
  vpa: string;
  from: number;
  to: number;
  payments: Payment[];
  paid_in: number;
  paid_out: number;
  inr_in: number;
  inr_out: number;
  counterparties: number;
  alerts: AlertSummary[];
}

export interface Decided {
  case: Case;
  history: VerdictEntry[];
}

export interface QueueQuery {
  status: "open" | "decided" | "all";
  pattern: Pattern | "";
}

/// Where the console gets its data: the API, or a recorded snapshot.
export interface Source {
  readonly demo: boolean;
  /// Decisions are kept in this browser, not stored (a read-only API).
  readonly local?: boolean;
  overview(): Promise<Overview>;
  queue(q: QueueQuery): Promise<QueueRow[]>;
  alert(id: number): Promise<AlertView>;
  graph(id: number): Promise<Graph>;
  account(id: number): Promise<Account>;
  verdict(id: number, verdict: Decision, analyst: string, note: string, revision?: number): Promise<Decided>;
  assign(id: number, analyst: string, revision?: number): Promise<Case>;
  /// Calls back with each new alert; returns a function that stops it.
  live(onAlert: (a: AlertSummary) => void, connected?: (up: boolean) => void): () => void;
}
