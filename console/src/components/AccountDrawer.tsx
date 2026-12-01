import { PATTERN_LABEL, account, inr, money, paymentFormat, short, when } from "../format";
import type { Account } from "../types";
import { Score } from "./Score";

interface Props {
  data: Account | null;
  error: string | null;
  onClose: () => void;
  onAlert: (id: number) => void;
}

/// One account over the window: who it paid, who paid it, and every alert
/// it was part of.
export function AccountDrawer({ data, error, onClose, onAlert }: Props) {
  return (
    <>
      <div className="drawer-back" onClick={onClose} />
      <aside className="drawer" role="dialog" aria-label="Account">
        <div style={{ display: "flex", alignItems: "baseline", gap: 12 }}>
          <h2 className="num">{data ? account(data.id) : "Account"}</h2>
          <span className="muted num">{data?.vpa}</span>
          <span className="spacer" style={{ flex: 1 }} />
          <button className="ghost" onClick={onClose}>
            Close <kbd>Esc</kbd>
          </button>
        </div>
        {error && <p className="error">{error}</p>}
        {data && (
          <>
            <p className="muted">
              {when(data.from)} to {when(data.to)}
            </p>
            <dl className="facts" style={{ maxWidth: 360 }}>
              <dt>Paid in</dt>
              <dd>
                {data.paid_in} · {inr(data.inr_in)}
              </dd>
              <dt>Paid out</dt>
              <dd>
                {data.paid_out} · {inr(data.inr_out)}
              </dd>
              <dt>Counterparties</dt>
              <dd>{data.counterparties}</dd>
            </dl>

            <h3 className="pane-title" style={{ marginTop: 18 }}>
              Alerts it was part of
            </h3>
            {data.alerts.length === 0 && <p className="muted">None.</p>}
            <table>
              <tbody>
                {data.alerts.map((a) => (
                  <tr key={a.tx_id} onClick={() => onAlert(a.tx_id)} style={{ cursor: "pointer" }}>
                    <td style={{ width: 70 }}>
                      <Score value={a.score} />
                    </td>
                    <td className="num">
                      {account(a.src)} → {account(a.dst)}
                    </td>
                    <td>
                      <span className="chip" data-p={a.pattern}>
                        {PATTERN_LABEL[a.pattern]}
                      </span>
                    </td>
                    <td className="num r">{inr(a.amount_inr)}</td>
                    <td className="num">{short(a.ts)}</td>
                  </tr>
                ))}
              </tbody>
            </table>

            <h3 className="pane-title" style={{ marginTop: 18 }}>
              Payments in the window
            </h3>
            <table>
              <thead>
                <tr>
                  <th>Time (IST)</th>
                  <th>Direction</th>
                  <th>Counterparty</th>
                  <th className="r">Rupees</th>
                  <th className="r">Original</th>
                  <th>Method</th>
                </tr>
              </thead>
              <tbody>
                {data.payments.map((p) => {
                  const out = p.src === data.id;
                  return (
                    <tr key={p.tx_id}>
                      <td className="num">{short(p.ts)}</td>
                      <td>{out ? "out" : "in"}</td>
                      <td className="num">{account(out ? p.dst : p.src)}</td>
                      <td className="num r">{inr(p.amount_inr)}</td>
                      <td className="num r muted">{money(p.amount, p.currency)}</td>
                      <td>{paymentFormat(p.format)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </>
        )}
      </aside>
    </>
  );
}
