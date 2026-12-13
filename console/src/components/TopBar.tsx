import { Evaluation } from "./Evaluation";
import { PATTERN_LABEL } from "../format";
import type { Overview } from "../types";

interface Props {
  overview: Overview | null;
  live: boolean;
  demo: boolean;
  analyst: string;
  onAnalyst: (name: string) => void;
  theme: string;
  onTheme: () => void;
}

const n = (x: number | undefined) => (x ?? 0).toLocaleString("en-IN");

export function TopBar({ overview, live, demo, analyst, onAnalyst, theme, onTheme }: Props) {
  const c = overview?.cases ?? {};
  const decided = (c.genuine ?? 0) + (c.false_alarm ?? 0) + (c.needs_more ?? 0);
  // a recording holds only some of the alerts; say so rather than count the
  // whole dataset's as open
  const sample = overview?.sample;
  const queued = sample ?? overview?.alerts ?? 0;
  return (
    <header className="topbar">
      <span className="brand">Detektive</span>
      <div className="stat minor">
        <b>{n(overview?.payments)}</b>
        <span>payments</span>
      </div>
      <div className="stat">
        <b>{sample != null ? `${n(sample)} of ${n(overview?.alerts)}` : n(overview?.alerts)}</b>
        <span>{sample != null ? "alerts in this recording" : "alerts"}</span>
      </div>
      <div className="stat wide-only">
        <b>{n(queued - decided)}</b>
        <span>open</span>
      </div>
      <div className="stat minor">
        <b>{n(c.genuine)}</b>
        <span>genuine</span>
      </div>
      <div className="stat minor">
        <b>{n(c.false_alarm)}</b>
        <span>false alarms</span>
      </div>
      <div className="mix" aria-label="Alerts by pattern">
        {overview?.by_pattern.map((p) => (
          <span key={p.pattern} className="chip" data-p={p.pattern}>
            {PATTERN_LABEL[p.pattern]} <span className="num">{n(p.alerts)}</span>
          </span>
        ))}
      </div>
      <span className="spacer" />
      <Evaluation />
      <span className={`live minor${live ? "" : " off"}`}>
        <i />
        {demo ? "Recorded demo" : live ? "Live" : "Not live"}
      </span>
      <label className="analyst">
        <span className="muted">Analyst </span>
        <input value={analyst} onChange={(e) => onAnalyst(e.target.value)} placeholder="your name" />
      </label>
      <button className="ghost" onClick={onTheme} aria-label="Switch light and dark">
        {theme === "dark" ? "Light" : "Dark"}
      </button>
    </header>
  );
}
