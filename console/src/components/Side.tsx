import { STATUS_LABEL, when } from "../format";
import type { AlertView, Decision } from "../types";

interface Props {
  alert: AlertView;
  analyst: string;
  note: string;
  setNote: (text: string) => void;
  busy: boolean;
  error: string | null;
  hovered: string | null;
  onHover: (feature: string | null) => void;
  onVerdict: (v: Decision, note: string) => void;
  onAssign: () => void;
}

const VERDICTS: { v: Decision; label: string; key: string }[] = [
  { v: "genuine", label: "Genuine", key: "G" },
  { v: "false_alarm", label: "False alarm", key: "F" },
  { v: "needs_more", label: "Needs more", key: "N" },
];

/// Why it fired, what the graph shows, and the decision.
export function Side({ alert, analyst, note, setNote, busy, error, hovered, onHover, onVerdict, onAssign }: Props) {
  const reasons = alert.explanation ?? [];
  const largest = Math.max(0.01, ...reasons.map((r) => Math.abs(r.log_odds)));
  const status = alert.case?.status ?? "open";
  const noName = analyst.trim() === "";

  return (
    <div className="side">
      <section>
        <h3 className="pane-title">Why it fired</h3>
        <details className="provenance">
          <summary>Tree threshold · decision record</summary>
          {alert.decision?.policy ? <>
            <p>{alert.decision.policy.version} · {alert.decision.policy.order} order</p>
            <p>Source {alert.decision.policy.source} · partition {alert.decision.partition} · offset {alert.decision.offset}</p>
            <p>Tree bundle SHA-256<br/><code>{alert.decision.policy.tree_sha256 ?? "Unavailable"}</code></p>
            {(alert.decision.cycles_truncated || alert.decision.scatter_gather_truncated) &&
              <p className="error">A graph search reached its limit. Pattern counts may be incomplete.</p>}
          </> : <p>This recording has no saved policy fingerprint.</p>}
          <a download={`detektive-${alert.tx_id}.json`} href={`data:application/json;charset=utf-8,${encodeURIComponent(JSON.stringify(alert, null, 2))}`}>Download alert and case history</a>
        </details>
        {reasons.length === 0 && <p className="muted">The model gave no reasons for this alert.</p>}
        <ul className="reasons">
          {reasons.map((r) => (
            <li
              key={r.feature}
              className={hovered === r.feature ? "on" : ""}
              onMouseEnter={() => onHover(r.feature)}
              onMouseLeave={() => onHover(null)}
              // a tap does the same on a touch screen
              onClick={() => onHover(hovered === r.feature ? null : r.feature)}
              title={`${r.log_odds >= 0 ? "Raised" : "Lowered"} the score by ${Math.abs(r.log_odds).toFixed(2)} in log-odds`}
            >
              <span>{r.text}</span>
              <span className="push" aria-label={r.log_odds >= 0 ? "raised the score" : "lowered the score"}>
                <span
                  className={r.log_odds >= 0 ? "up" : "down"}
                  style={{ width: `${(Math.abs(r.log_odds) / largest) * 50}%` }}
                />
              </span>
            </li>
          ))}
        </ul>
        {reasons.length > 0 && <p className="faint">Point at a reason, or tap it, to see the payments it is about.</p>}
      </section>

      <section>
        <h3 className="pane-title">In the graph</h3>
        <dl className="facts">
          <dt>Accounts that paid the receiver</dt>
          <dd>{alert.receiver_fan_in}</dd>
          <dt>Accounts the sender paid</dt>
          <dd>{alert.sender_fan_out}</dd>
          <dt>Rings closed by this payment</dt>
          <dd>{alert.cycles}</dd>
          <dt>Shortest ring, accounts</dt>
          <dd>{alert.shortest_cycle || "–"}</dd>
          <dt>Scatter-gather width</dt>
          <dd>{alert.scatter_gather || "–"}</dd>
        </dl>
      </section>

      <section>
        <h3 className="pane-title">Decision</h3>
        <p className="muted" style={{ margin: "0 0 8px" }}>
          <span className="status" data-s={status}>
            {STATUS_LABEL[status]}
          </span>{" "}
          {alert.case?.assignee ? `with ${alert.case.assignee}` : "unassigned"}{" "}
          {alert.case?.assignee !== analyst && !noName && (
            <button className="ghost" onClick={onAssign} disabled={busy}>
              Take it <kbd>A</kbd>
            </button>
          )}
        </p>
        <div className="verdicts">
          {VERDICTS.map(({ v, label, key }) => (
            <button
              key={v}
              data-v={v}
              disabled={busy || noName}
              onClick={() => {
                onVerdict(v, note);
              }}
            >
              <span>{label}</span> <kbd>{key}</kbd>
            </button>
          ))}
        </div>
        <textarea
          disabled={busy}
          aria-label="Decision note"
          className="note"
          placeholder="Note for the record (optional)"
          value={note}
          onChange={(e) => setNote(e.target.value)}
          maxLength={4000}
        />
        {noName && <p className="error">Enter your name at the top to record a decision.</p>}
        {error && <p className="error">{error}</p>}
      </section>

      {alert.history.length > 0 && (
        <section>
          <h3 className="pane-title">History</h3>
          <ul className="history">
            {alert.history.map((h, i) => (
              <li key={i}>
                <span className="status" data-s={h.verdict}>
                  {STATUS_LABEL[h.verdict]}
                </span>{" "}
                by {h.analyst} <span className="faint">{when(h.at)}</span>
                {h.note && <div className="muted">{h.note}</div>}
              </li>
            ))}
          </ul>
        </section>
      )}

      <div className="keys">
        <span><kbd>J</kbd> <kbd>K</kbd> next, previous</span>
        <span><kbd>G</kbd> <kbd>F</kbd> <kbd>N</kbd> decide</span>
        <span><kbd>A</kbd> take it</span>
        <span><kbd>Esc</kbd> close</span>
      </div>
    </div>
  );
}
