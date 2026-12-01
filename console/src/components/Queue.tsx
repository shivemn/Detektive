import { useEffect, useRef } from "react";
import { PATTERN_LABEL, STATUS_LABEL, account, inr, short } from "../format";
import type { Pattern, QueueQuery, QueueRow } from "../types";
import { Score } from "./Score";

interface Props {
  rows: QueueRow[];
  selected: number | null;
  fresh: Set<number>;
  query: QueueQuery;
  onQuery: (q: QueueQuery) => void;
  onSelect: (id: number) => void;
}

const PATTERNS: (Pattern | "")[] = ["", "ring", "scatter-gather", "fan-in", "fan-out", "back-and-forth", "none"];

export function Queue({ rows, selected, fresh, query, onQuery, onSelect }: Props) {
  const list = useRef<HTMLUListElement>(null);

  // keep the selected alert in view as J and K move through the queue
  useEffect(() => {
    list.current?.querySelector('[aria-selected="true"]')?.scrollIntoView({ block: "nearest" });
  }, [selected]);

  return (
    <>
      <div className="filters">
        <div className="tabs" role="group" aria-label="Which alerts">
          {(["open", "decided", "all"] as const).map((s) => (
            <button key={s} aria-pressed={query.status === s} onClick={() => onQuery({ ...query, status: s })}>
              {s === "open" ? "Open" : s === "decided" ? "Decided" : "All"}
            </button>
          ))}
        </div>
        <select
          aria-label="Pattern"
          value={query.pattern}
          onChange={(e) => onQuery({ ...query, pattern: e.target.value as Pattern | "" })}
        >
          {PATTERNS.map((p) => (
            <option key={p} value={p}>
              {p === "" ? "Every pattern" : PATTERN_LABEL[p]}
            </option>
          ))}
        </select>
        <span className="count num">{rows.length.toLocaleString("en-IN")}</span>
      </div>
      <ul className="queue" ref={list} role="listbox" aria-label="Alert queue">
        {rows.map((r) => (
          <li
            key={r.tx_id}
            role="option"
            aria-selected={r.tx_id === selected}
            className={`row${fresh.has(r.tx_id) ? " fresh" : ""}`}
            onClick={() => onSelect(r.tx_id)}
          >
            <Score value={r.score} />
            <span className="who">
              {account(r.src)} → {account(r.dst)}
            </span>
            <span className="amount num">{inr(r.amount_inr)}</span>
            <span className="meta">
              <span className="chip" data-p={r.pattern}>
                {PATTERN_LABEL[r.pattern]}
              </span>
              <span className="num">{short(r.ts)}</span>
              {r.status !== "open" && (
                <span className="status" data-s={r.status}>
                  {STATUS_LABEL[r.status]}
                </span>
              )}
              {r.assignee && <span>{r.assignee}</span>}
            </span>
          </li>
        ))}
        {rows.length === 0 && <li className="empty">Nothing here.</li>}
      </ul>
    </>
  );
}
