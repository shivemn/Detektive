import { useRef, useState } from "react";
import report from "../evaluation.json";

const percent = (n: number, d: number) => d ? (100 * n / d).toFixed(1) + "%" : "—";

export function Evaluation() {
  const dialog = useRef<HTMLDialogElement>(null);
  const [budget, setBudget] = useState(100);
  const results = report.budget.filter((r) => r.k === budget);
  const missed = report.positive - report.listed;
  return <>
    <button className="audit-button" onClick={() => dialog.current?.showModal()}>Model report</button>
    <dialog ref={dialog} className="audit" aria-labelledby="audit-heading">
      <header>
        <div>
          <div className="eyebrow">Offline evaluation · IBM {report.dataset} · synthetic</div>
          <h2 id="audit-heading">What reaches the queue?</h2>
        </div>
        <button className="ghost" onClick={() => dialog.current?.close()}>Close</button>
      </header>
      <p>Tree model trained {report.model.slice(0,10)} at threshold {report.threshold.toFixed(4)}.
        This fixed benchmark excludes shadow network scores and offline blends.</p>
      <div className="audit-stats">
        <div><strong>{report.alerts}</strong> alerts</div>
        <div><strong>{percent(report.tp,report.alerts)}</strong> precision</div>
        <div><strong>{percent(report.tp,report.positive)}</strong> recall</div>
        <div><strong>{report.alerts-report.tp}</strong> false alarms</div>
      </div>
      <h3>Which payments get missed?</h3>
      {[[report.listedHits, report.listed, "In listed attempts"],
        [report.unlistedHits, missed, "Outside listed attempts"]].map(([hits,total,label]) =>
        <div key={label} className="audit-bar">
          <span>{label}</span>
          <progress value={hits} max={Number(total)} />
          <b>{hits} / {total}</b>
        </div>)}
      <p>At least one payment was flagged in {report.attemptsTouched} of {report.attempts} listed attempts.
        These labels measure coverage of known synthetic scenarios.</p>
      <h3>Daily review capacity</h3>
      <div className="audit-options">
        {[50,100,250].map((k) => <button key={k} aria-pressed={budget === k} onClick={() => setBudget(k)}>{k} / day</button>)}
      </div>
      <div className="audit-scroll"><table>
        <thead><tr><th>Selection</th><th>Reviews</th><th>True hits</th><th>Precision</th><th>Recall</th><th>Attempts</th></tr></thead>
        <tbody>{results.map((r) => <tr key={String(r.excludeShared)}>
          <td>{r.excludeShared ? "Skip shared accounts" : "Highest scores"}</td>
          <td>{r.reviewed}</td><td>{r.positives}</td><td>{percent(r.positives,r.reviewed)}</td><td>{percent(r.positives,report.positive)}</td><td>{r.attemptsTouched}</td>
        </tr>)}</tbody>
      </table></div>
      <p>Ranked after each day ended, including a partial first day. Skipping payments that share an account
        with an earlier pick that day loses {results[0].positives - results[1].positives} true hits at this budget.
        This comparison leaves the live policy unchanged.</p>
      <details>
        <summary>Test period, calibration and files</summary>
        <p>{report.transactions.toLocaleString()} payments from {report.start} up to {report.end} UTC.
          The sparse tail of {report.tail.rows} payments ({report.tail.positive} positives) is excluded.</p>
        <p>Brier score {report.brier.toFixed(6)} · Mean calibration error {report.ece.toFixed(6)} across ten equal-width bins.
          Rare positives can make both averages look small.</p>
        <table><thead><tr><th>Score bin</th><th>Count</th><th>Mean score</th><th>Positive rate</th></tr></thead>
          <tbody>{report.reliability.filter((r) => r.count).map((r) => <tr key={r.lower}>
            <td>{r.lower.toFixed(1)}–{(r.lower+0.1).toFixed(1)}</td><td>{r.count}</td>
            <td>{percent(r.sum,r.count)}</td><td>{percent(r.hits,r.count)}</td>
          </tr>)}</tbody>
        </table>
        {Object.entries(report.hashes).map(([name,hash]) => <p key={name}>{name}<br/><code>SHA-256 {hash}</code></p>)}
      </details>
    </dialog>
  </>;
}
