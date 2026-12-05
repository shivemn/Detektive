import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AccountDrawer } from "./components/AccountDrawer";
import { CaseView } from "./components/CaseView";
import { Queue } from "./components/Queue";
import { Side } from "./components/Side";
import { TopBar } from "./components/TopBar";
import { edgesForReason } from "./layout";
import type { Account, AlertView, Decision, Graph, Overview, QueueQuery, QueueRow, Source } from "./types";

// Light per-browser conveniences only (the analyst's name, the theme). The
// page must work when storage is unavailable.
function remembered(key: string): string | null {
  try {
    return localStorage.getItem(`detektive.${key}`);
  } catch {
    return null;
  }
}

function remember(key: string, value: string) {
  try {
    localStorage.setItem(`detektive.${key}`, value);
  } catch {
    // not kept: fine
  }
}

function initialTheme(): string {
  const saved = remembered("theme");
  if (saved === "light" || saved === "dark") return saved;
  return window.matchMedia?.("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function matches(q: QueueQuery, r: QueueRow): boolean {
  const status = q.status === "all" || (q.status === "open" ? r.status === "open" : r.status !== "open");
  return status && (q.pattern === "" || q.pattern === r.pattern);
}

const message = (e: unknown) => (e instanceof Error ? e.message : String(e));

/// The analyst's loop: pick an alert, read why it fired and how the money
/// moved, decide, next. Everything stays on one screen.
export function App({ source }: { source: Source }) {
  const visitor = source.demo || source.local === true;
  const [theme, setTheme] = useState(initialTheme);
  // on a demo nothing is stored, so a visitor can decide without a name
  const [analyst, setAnalyst] = useState(() => remembered("analyst") ?? (visitor ? "Guest" : ""));
  const [intro, setIntro] = useState(() => visitor && remembered("intro") !== "seen");
  // on a phone the queue and the alert take turns on the screen
  const [view, setView] = useState<"queue" | "alert">("queue");
  const [overview, setOverview] = useState<Overview | null>(null);
  const [query, setQuery] = useState<QueueQuery>({ status: "open", pattern: "" });
  const [rows, setRows] = useState<QueueRow[]>([]);
  const [selected, setSelected] = useState<number | null>(null);
  const [alert, setAlert] = useState<AlertView | null>(null);
  const [graph, setGraph] = useState<Graph | null>(null);
  const [hovered, setHovered] = useState<string | null>(null);
  const [accountId, setAccountId] = useState<number | null>(null);
  const [accountData, setAccountData] = useState<Account | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [fresh, setFresh] = useState<Set<number>>(new Set());
  const [live, setLive] = useState(false);
  const queryRef = useRef(query);
  queryRef.current = query;

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    remember("theme", theme);
  }, [theme]);
  useEffect(() => remember("analyst", analyst), [analyst]);

  const refreshOverview = useCallback(() => {
    source.overview().then(setOverview, (e) => setLoadError(message(e)));
  }, [source]);
  useEffect(refreshOverview, [refreshOverview]);

  // the queue, whenever the filter changes
  useEffect(() => {
    let stale = false;
    source.queue(query).then(
      (r) => {
        if (stale) return;
        setRows(r);
        setLoadError(null);
        setSelected((s) => (s != null && r.some((x) => x.tx_id === s) ? s : (r[0]?.tx_id ?? null)));
      },
      (e) => !stale && setLoadError(message(e)),
    );
    return () => {
      stale = true;
    };
  }, [source, query]);

  // the selected alert and the payments around it
  useEffect(() => {
    setAlert(null);
    setGraph(null);
    setError(null);
    setHovered(null);
    if (selected == null) return;
    let stale = false;
    source.alert(selected).then((a) => !stale && setAlert(a), (e) => !stale && setLoadError(message(e)));
    source.graph(selected).then((g) => !stale && setGraph(g), (e) => !stale && setLoadError(message(e)));
    return () => {
      stale = true;
    };
  }, [source, selected]);

  // an account, when one is opened
  useEffect(() => {
    setAccountData(null);
    if (accountId == null) return;
    let stale = false;
    source.account(accountId).then((a) => !stale && setAccountData(a), (e) => !stale && setError(message(e)));
    return () => {
      stale = true;
    };
  }, [source, accountId]);

  // new alerts as they are stored
  useEffect(() => {
    setLive(true);
    const stop = source.live((a) => {
      const row: QueueRow = { ...a, status: "open", assignee: null };
      setOverview((o) => (o ? (o.sample != null ? { ...o, sample: o.sample + 1 } : { ...o, alerts: o.alerts + 1 }) : o));
      if (!matches(queryRef.current, row)) return;
      setRows((r) => (r.some((x) => x.tx_id === row.tx_id) ? r : [...r, row].sort((x, y) => y.score - x.score)));
      setFresh((f) => new Set(f).add(row.tx_id));
      setTimeout(() => setFresh((f) => {
        const next = new Set(f);
        next.delete(row.tx_id);
        return next;
      }), 3000);
    });
    return () => {
      setLive(false);
      stop();
    };
  }, [source]);

  const move = useCallback(
    (step: number) => {
      if (rows.length === 0) return;
      const i = rows.findIndex((r) => r.tx_id === selected);
      const next = Math.min(rows.length - 1, Math.max(0, (i < 0 ? 0 : i) + step));
      setSelected(rows[next].tx_id);
    },
    [rows, selected],
  );

  const decide = useCallback(
    async (verdict: Decision, note: string) => {
      if (!alert || busy || analyst.trim() === "") return;
      setBusy(true);
      setError(null);
      try {
        const d = await source.verdict(alert.tx_id, verdict, analyst.trim(), note);
        setAlert({ ...alert, case: d.case, history: d.history });
        const id = alert.tx_id;
        const i = rows.findIndex((r) => r.tx_id === id);
        const updated = rows.map((r) => (r.tx_id === id ? { ...r, status: d.case.status, assignee: d.case.assignee } : r));
        const kept = updated.filter((r) => matches(query, r));
        setRows(kept);
        // decided: straight on to the next alert in the queue
        if (!kept.some((r) => r.tx_id === id)) setSelected(kept[Math.min(i, kept.length - 1)]?.tx_id ?? null);
        refreshOverview();
      } catch (e) {
        setError(message(e));
      } finally {
        setBusy(false);
      }
    },
    [alert, busy, analyst, source, rows, query, refreshOverview],
  );

  const take = useCallback(async () => {
    if (!alert || busy || analyst.trim() === "") return;
    setBusy(true);
    try {
      const c = await source.assign(alert.tx_id, analyst.trim());
      setAlert({ ...alert, case: c });
      setRows((r) => r.map((x) => (x.tx_id === c.alert_id ? { ...x, assignee: c.assignee } : x)));
    } catch (e) {
      setError(message(e));
    } finally {
      setBusy(false);
    }
  }, [alert, busy, analyst, source]);

  // the queue is worked from the keyboard
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (t.closest("input, textarea, select") || e.metaKey || e.ctrlKey || e.altKey) return;
      switch (e.key.toLowerCase()) {
        case "escape":
          setAccountId(null);
          break;
        case "j":
          move(1);
          break;
        case "k":
          move(-1);
          break;
        case "g":
          decide("genuine", "");
          break;
        case "f":
          decide("false_alarm", "");
          break;
        case "n":
          decide("needs_more", "");
          break;
        case "a":
          take();
          break;
        default:
          return;
      }
      e.preventDefault();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [move, decide, take]);

  const open = useCallback((id: number) => {
    setSelected(id);
    setView("alert");
  }, []);

  const closeIntro = () => {
    setIntro(false);
    remember("intro", "seen");
  };

  const highlight = useMemo(
    () => (hovered && graph && alert ? edgesForReason(hovered, graph, alert) : null),
    [hovered, graph, alert],
  );

  return (
    <div className="app">
      <div>
        <TopBar
          overview={overview}
          live={live}
          demo={source.demo}
          analyst={analyst}
          onAnalyst={setAnalyst}
          theme={theme}
          onTheme={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
        />
        {source.demo && (
          <div className="banner">
            A recorded demo: alerts from the IBM AML HI-Small dataset (synthetic, not real payments), scored by
            Detektive. Decisions are kept only while this page is open.
          </div>
        )}
        {source.local && (
          <div className="banner">
            A public demo: IBM's AML HI-Small dataset (synthetic, not real payments) replayed as a live stream and
            scored by Detektive as it arrives. Your decisions stay in this browser; nothing you do here is stored.
          </div>
        )}
        {intro && (
          <div className="banner intro">
            <span>
              <b>How to use it.</b> Each row in the queue is a payment Detektive flagged, riskiest first.{" "}
              <span className="wide-only">
                Open one: the middle shows how the money moved around it, the right says why it was flagged.
              </span>
              <span className="phone-only">
                Tap one to see how the money moved around it and why it was flagged.
              </span>{" "}
              Then decide whether it looks like laundering.
              <span className="keys-hint">
                {" "}Keys: <kbd>J</kbd> <kbd>K</kbd> next and previous, <kbd>G</kbd> genuine, <kbd>F</kbd> false
                alarm, <kbd>N</kbd> needs more.
              </span>
            </span>
            <button className="ghost" onClick={closeIntro}>
              Got it
            </button>
          </div>
        )}
        {loadError && <div className="banner error">{loadError}</div>}
      </div>
      <div className="panes" data-view={view}>
        <nav className="pane">
          <Queue rows={rows} selected={selected} fresh={fresh} query={query} onQuery={setQuery} onSelect={open} />
        </nav>
        <main className="pane case-pane">
          <button className="ghost back" onClick={() => setView("queue")}>
            ← All alerts
          </button>
          {alert ? (
            <CaseView alert={alert} graph={graph} highlight={highlight} theme={theme} onAccount={setAccountId} />
          ) : (
            <div className="empty">{selected == null ? "No alert selected." : "Loading the alert…"}</div>
          )}
        </main>
        <aside className="pane">
          {alert && (
            <Side
              alert={alert}
              analyst={analyst}
              busy={busy}
              error={error}
              hovered={hovered}
              onHover={setHovered}
              onVerdict={decide}
              onAssign={take}
            />
          )}
        </aside>
      </div>
      {accountId != null && (
        <AccountDrawer
          data={accountData}
          error={null}
          onClose={() => setAccountId(null)}
          onAlert={(id) => {
            setAccountId(null);
            setQuery((q) => ({ ...q, status: "all", pattern: "" }));
            open(id);
          }}
        />
      )}
    </div>
  );
}
