import { PATTERN_LABEL, account, before, inr, money, paymentFormat, score, short, when } from "../format";
import { patternEdges } from "../layout";
import type { AlertView, Graph } from "../types";
import { CaseGraph } from "./CaseGraph";
import { Score } from "./Score";

interface Props {
  alert: AlertView;
  graph: Graph | null;
  highlight: Set<number> | null;
  theme: string;
  onAccount: (id: number) => void;
}

/// The middle pane: the alerted payment, the ring drawn in time order, and
/// the pattern's payments as a timeline.
export function CaseView({ alert, graph, highlight, theme, onAccount }: Props) {
  const steps = graph ? patternEdges(graph) : [];
  return (
    <div className="case">
      <div className="case-head">
        <Score value={alert.score} />
        <div>
          <div className="big">{inr(alert.amount_inr)}</div>
          <div className="line num">
            {money(alert.amount, alert.currency)} by {paymentFormat(alert.format)}
          </div>
        </div>
        <div>
          <div className="line">
            <button className="ghost num" onClick={() => onAccount(alert.src)}>
              {account(alert.src)}
            </button>{" "}
            →{" "}
            <button className="ghost num" onClick={() => onAccount(alert.dst)}>
              {account(alert.dst)}
            </button>
          </div>
          <div className="line num">{when(alert.ts)}</div>
        </div>
        <div>
          <span className="chip" data-p={alert.pattern}>
            {PATTERN_LABEL[alert.pattern]}
          </span>
          <div className="line faint">
            threshold <span className="num">{score(alert.threshold)}</span>
          </div>
          {alert.network_score != null && (
            <div className="line faint" title="The graph network runs in shadow: shown, never the reason for an alert">
              network <span className="num">{score(alert.network_score)}</span>
              {alert.network_threshold != null && alert.network_score >= alert.network_threshold
                ? " (would alert)"
                : " (would not alert)"}
            </div>
          )}
        </div>
      </div>

      <div className="graph-wrap">
        {graph ? (
          <CaseGraph graph={graph} alert={alert} highlight={highlight} theme={theme} onAccount={onAccount} />
        ) : (
          <div className="empty">Drawing the payments around it…</div>
        )}
        <div className="legend">
          <span style={{ ["--hue" as string]: `var(--p-${alert.pattern})` }}>
            <i />
            the pattern
          </span>
          <span style={{ ["--hue" as string]: "var(--ink)" }}>
            <i />
            this payment
          </span>
          <span>
            <i className="faded" />
            other payments in the window
          </span>
          <span className="faint">time runs left to right · click an account</span>
        </div>
      </div>

      <div className="timeline">
        <h3 className="pane-title">How the money moved</h3>
        <table>
          <thead>
            <tr>
              <th>Time (IST)</th>
              <th>From</th>
              <th>To</th>
              <th className="r">Rupees</th>
              <th className="r extra">Original</th>
              <th>Method</th>
              <th className="extra">Before this alert</th>
            </tr>
          </thead>
          <tbody>
            {steps.map((e) => (
              <tr key={e.tx_id} className={highlight?.has(e.tx_id) ? "hit" : ""}>
                <td className="num">{short(e.ts)}</td>
                <td className="num">{account(e.src)}</td>
                <td className="num">{account(e.dst)}</td>
                <td className="num r">{inr(e.amount_inr)}</td>
                <td className="num r muted extra">{money(e.amount, e.currency)}</td>
                <td>{paymentFormat(e.format)}</td>
                <td className="muted extra">{e.alert ? "this payment" : before(e.ts, alert.ts)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
