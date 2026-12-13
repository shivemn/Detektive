import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { RevisionConflict } from "./api";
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
  const [snapshot, setSnapshot] = useState(0);
  const [note, setNote] = useState("");
  const selection = useRef(selected);
  selection.current = selected;
  const generation = useRef(0);
  const overviewRequest = useRef(0);
  const refresh = useCallback(() => setSnapshot((n) => n + 1), []);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    remember("theme", theme);
  }, [theme]);
  useEffect(() => remember("analyst", analyst), [analyst]);

  const refreshOverview = useCallback(() => {
    const id = ++overviewRequest.current;
    source.overview().then(
      (o) => { if (overviewRequest.current === id) setOverview(o); },
      (e) => { if (overviewRequest.current === id) setLoadError(message(e)); },
    );
  }, [source]);
  useEffect(refreshOverview, [refreshOverview, snapshot]);

  // Periodic snapshots also reconcile late inserts and other analysts' work.
  const previousQuery = useRef<QueueQuery | null>(null);
  useEffect(() => {
    let stale = false;
    const ticket = generation.current;
    source.queue(query).then(
      (r) => {
        if (stale || ticket !== generation.current) return;
        const changed = previousQuery.current !== query;
        previousQuery.current = query;
        setRows(r);
        setLoadError(null);
        setSelected((s) => (s != null && (!changed || r.some((x) => x.tx_id === s)) ? s : (r[0]?.tx_id ?? null)));
      },
      (e) => !stale && setLoadError(message(e)),
    );
    return () => {
      stale = true;
    };
  }, [source, query, snapshot]);

  // the selected alert and the payments around it
  useEffect(() => {
    setAlert(null);
    setNote("");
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

  // Treat SSE as a change notification. A snapshot supplies canonical case
  // status and counts, even on redelivery, reconnect or a burst of alerts.
  useEffect(() => {
    let pending: number | undefined;
    let clear: number | undefined;
    const notify = () => {
      pending ??= window.setTimeout(() => {
        pending = undefined;
        refresh();
      }, 250);
    };
    const periodic = source.demo ? undefined : window.setInterval(refresh, 30000);
    const stop = source.live((a) => {
      notify();
      setFresh((prev) => new Set([...prev, a.tx_id].slice(-500)));
      window.clearTimeout(clear);
      clear = window.setTimeout(() => setFresh(new Set()), 3000);
    }, (up) => {
      setLive(up);
      if (up) notify();
    });
    return () => {
      window.clearTimeout(pending);
      window.clearTimeout(clear);
      window.clearInterval(periodic);
      stop();
    };
  }, [source, refresh]);

  const failedWrite = useCallback(async (e: unknown, id: number) => {
    if (selection.current !== id) return;
    setError(message(e));
    if (e instanceof RevisionConflict) {
      try {
        const latest = await source.alert(id);
        if (selection.current === id) setAlert(latest);
        refresh();
      } catch (err) { setError(message(err)); }
    }
  }, [source, refresh]);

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
        const d = await source.verdict(alert.tx_id, verdict, analyst.trim(), note, alert.case?.revision ?? 0);
        generation.current++;
        refresh();
        if (selection.current !== alert.tx_id) return;
        setNote("");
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
        await failedWrite(e, alert.tx_id);
      } finally {
        setBusy(false);
      }
    },
    [alert, busy, analyst, source, rows, query, refreshOverview, refresh, failedWrite],
  );

  const take = useCallback(async () => {
    if (!alert || busy || analyst.trim() === "") return;
    setBusy(true);
    try {
      const c = await source.assign(alert.tx_id, analyst.trim(), alert.case?.revision ?? 0);
      generation.current++;
      refresh();
      if (selection.current !== alert.tx_id) return;
      setError(null);
      setAlert({ ...alert, case: c });
      setRows((r) => r.map((x) => (x.tx_id === c.alert_id ? { ...x, assignee: c.assignee } : x)));
    } catch (e) {
      await failedWrite(e, alert.tx_id);
    } finally {
      setBusy(false);
    }
  }, [alert, busy, analyst, source, refresh, failedWrite]);

  // the queue is worked from the keyboard
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (t.closest("input, textarea, select, dialog") || document.querySelector("dialog[open]") || e.metaKey || e.ctrlKey || e.altKey) return;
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
          decide("genuine", note);
          break;
        case "f":
          decide("false_alarm", note);
          break;
        case "n":
          decide("needs_more", note);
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
  }, [move, decide, take, note]);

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
            Recorded demo · Selected synthetic payments scored by Detektive. The model report uses a separate test period. Decisions last only for this visit.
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
            <CaseView key={alert.tx_id} rows={rows} onSelect={open} alert={alert} graph={graph} highlight={highlight} theme={theme} onAccount={setAccountId} />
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
              note={note}
              setNote={setNote}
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
