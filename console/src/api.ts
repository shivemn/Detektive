import type {
  Account,
  AlertSummary,
  AlertView,
  Case,
  Decided,
  Decision,
  Graph,
  Overview,
  QueueQuery,
  QueueRow,
  Source,
} from "./types";

async function get<T>(path: string): Promise<T> {
  const res = await fetch(path);
  if (!res.ok) throw new Error(await message(res));
  return res.json() as Promise<T>;
}

async function post<T>(path: string, body: unknown): Promise<T> {
  const res = await fetch(path, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(await message(res));
  return res.json() as Promise<T>;
}

async function message(res: Response): Promise<string> {
  try {
    const body = await res.json();
    return body.error ?? `${res.status} ${res.statusText}`;
  } catch {
    return `${res.status} ${res.statusText}`;
  }
}

/// The console against detektive-api.
export const http: Source = {
  demo: false,
  overview: () => get<Overview>("/api/overview"),
  queue: (q: QueueQuery) =>
    get<QueueRow[]>(`/api/alerts?status=${q.status}&pattern=${encodeURIComponent(q.pattern)}&limit=500`),
  alert: (id) => get<AlertView>(`/api/alerts/${id}`),
  graph: (id) => get<Graph>(`/api/alerts/${id}/graph`),
  account: (id) => get<Account>(`/api/accounts/${id}`),
  verdict: (id, verdict: Decision, analyst, note) =>
    post<Decided>(`/api/alerts/${id}/verdict`, { verdict, analyst, note }),
  assign: (id, analyst) => post<Case>(`/api/alerts/${id}/assign`, { analyst }),
  live(onAlert) {
    const source = new EventSource("/api/live");
    source.addEventListener("alert", (e) => onAlert(JSON.parse((e as MessageEvent).data) as AlertSummary));
    return () => source.close();
  },
};
