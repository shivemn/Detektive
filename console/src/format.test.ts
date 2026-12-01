import { describe, expect, it } from "vitest";
import { before, inr, inrShort, money, paymentFormat, risk, short, when } from "./format";

describe("money", () => {
  it("groups rupees in lakhs and crores", () => {
    expect(inr(491234.5)).toBe("₹4,91,235");
    expect(inr(123456789)).toBe("₹12,34,56,789");
    expect(inr(null)).toBe("–");
  });
  it("shortens for graph labels", () => {
    expect(inrShort(48000)).toBe("₹48,000");
    expect(inrShort(491234)).toBe("₹4.91 L");
    expect(inrShort(12000000)).toBe("₹1.20 Cr");
  });
  it("keeps the original currency", () => {
    expect(money(13707.26, "CAD")).toBe("13,707.26 CAD");
  });
});

describe("time", () => {
  it("shows IST", () => {
    // 2022-09-10 00:00 UTC is 05:30 in India
    expect(when(1662768000)).toMatch(/10 Sept? 2022, 05:30 IST/);
    expect(short(1662768000)).toMatch(/10 Sept? 05:30/);
  });
  it("says how long before", () => {
    expect(before(100, 130)).toBe("same minute");
    expect(before(0, 3 * 3600 + 20 * 60)).toBe("3 h 20 min before");
    expect(before(0, 5 * 86400)).toBe("5 days before");
  });
});

describe("words", () => {
  it("names risk and formats", () => {
    expect(risk(0.95)).toBe("very-high");
    expect(risk(0.7)).toBe("high");
    expect(risk(0.2)).toBe("elevated");
    expect(paymentFormat("credit_card")).toBe("Credit card");
    expect(paymentFormat("new")).toBe("new");
  });
});
