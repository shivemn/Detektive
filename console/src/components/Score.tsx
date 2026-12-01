import { RISK_LABEL, risk, score } from "../format";

/// A score as its number, a word and a colour bar: risk is never colour alone.
export function Score({ value }: { value: number }) {
  const r = risk(value);
  return (
    <div className="score" data-risk={r} title={`Score ${score(value)}: ${RISK_LABEL[r].toLowerCase()}`}>
      <b>{score(value)}</b>
      <span>{RISK_LABEL[r]}</span>
    </div>
  );
}
