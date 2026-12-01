// How numbers, money and times are shown. Amounts are rupees first, grouped
// the Indian way (lakh, crore), with the original currency beside them.
// Times are shown in IST.

const inrWhole = new Intl.NumberFormat("en-IN", { maximumFractionDigits: 0 });
const plain = new Intl.NumberFormat("en-IN", { maximumFractionDigits: 2 });

/// ₹4,91,235
export function inr(amount: number | null): string {
  return amount == null ? "–" : `₹${inrWhole.format(Math.round(amount))}`;
}

/// ₹4.91 L, ₹1.20 Cr, ₹48,000: short enough for a graph label.
export function inrShort(amount: number | null): string {
  if (amount == null) return "–";
  const a = Math.abs(amount);
  if (a >= 1e7) return `₹${(amount / 1e7).toFixed(2)} Cr`;
  if (a >= 1e5) return `₹${(amount / 1e5).toFixed(2)} L`;
  return inr(amount);
}

/// 13,707.26 CAD
export function money(amount: number, currency: string): string {
  return `${plain.format(amount)} ${currency}`;
}

const IST = "Asia/Kolkata";
const dateTime = new Intl.DateTimeFormat("en-IN", {
  timeZone: IST,
  day: "numeric",
  month: "short",
  year: "numeric",
  hour: "2-digit",
  minute: "2-digit",
  hour12: false,
});
const dayMonth = new Intl.DateTimeFormat("en-IN", { timeZone: IST, day: "numeric", month: "short" });
const hourMinute = new Intl.DateTimeFormat("en-IN", {
  timeZone: IST,
  hour: "2-digit",
  minute: "2-digit",
  hour12: false,
});

/// 12 Sept 2022, 14:05 IST
export function when(ts: number): string {
  return `${dateTime.format(ts * 1000)} IST`;
}

/// 12 Sept 14:05
export function short(ts: number): string {
  return `${dayMonth.format(ts * 1000)} ${hourMinute.format(ts * 1000)}`;
}

export function day(ts: number): string {
  return dayMonth.format(ts * 1000);
}

/// How long before `now` something happened, in words: "3 h 20 min before".
export function before(ts: number, now: number): string {
  const s = Math.max(0, now - ts);
  if (s < 60) return "same minute";
  const m = Math.floor(s / 60);
  if (m < 60) return `${m} min before`;
  const h = Math.floor(m / 60);
  if (h < 48) return `${h} h ${m % 60} min before`;
  return `${Math.floor(h / 24)} days before`;
}

export function score(s: number): string {
  return s.toFixed(3);
}

export type Risk = "very-high" | "high" | "elevated";

/// A word for the score, so risk is never shown by colour alone.
export function risk(s: number): Risk {
  if (s >= 0.9) return "very-high";
  if (s >= 0.6) return "high";
  return "elevated";
}

export const RISK_LABEL: Record<Risk, string> = {
  "very-high": "Very high",
  high: "High",
  elevated: "Elevated",
};

const FORMATS: Record<string, string> = {
  ach: "ACH",
  cheque: "Cheque",
  credit_card: "Credit card",
  cash: "Cash",
  wire: "Wire",
  reinvestment: "Reinvestment",
  bitcoin: "Bitcoin",
};

export function paymentFormat(code: string): string {
  return FORMATS[code] ?? code;
}

export const PATTERN_LABEL: Record<string, string> = {
  ring: "Ring",
  "scatter-gather": "Scatter-gather",
  "fan-in": "Fan-in",
  "fan-out": "Fan-out",
  "back-and-forth": "Back and forth",
  none: "No shape",
};

export const STATUS_LABEL: Record<string, string> = {
  open: "Open",
  genuine: "Genuine",
  false_alarm: "False alarm",
  needs_more: "Needs more",
};

/// acct0253853@dkbank → 253853, for tight spaces.
export function account(id: number): string {
  return `A-${id}`;
}
