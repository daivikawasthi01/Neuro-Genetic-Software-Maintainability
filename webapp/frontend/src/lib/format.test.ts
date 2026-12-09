import { describe, expect, it } from "vitest";
import { approx, duration, featureValue, pct, relative, signed, splitCode, topPct } from "./format";

describe("approx", () => {
  it("always prefixes predictions with ≈", () => {
    expect(approx(14.4)).toBe("≈ 14");
    expect(approx(2.44)).toBe("≈ 2.4");
    expect(approx(0.01)).toBe("≈ 0");
  });
  it("shows a dash for missing values", () => {
    expect(approx(null)).toBe("–");
    expect(approx(Number.NaN)).toBe("–");
  });
});

describe("number helpers", () => {
  it("formats percentages, signs and ranks", () => {
    expect(pct(0.423)).toBe("42%");
    expect(pct(0.4235, 1)).toBe("42.4%");
    expect(signed(0.5)).toBe("+0.50");
    expect(signed(-0.5)).toBe("−0.50");
    expect(topPct(3.2)).toBe("top 3%");
    expect(topPct(0.4)).toBe("top 0.4%");
  });
  it("keeps feature values compact", () => {
    expect(featureValue(12)).toBe("12");
    expect(featureValue(0.12345)).toBe("0.123");
    expect(featureValue(25000)).toBe("25.0k");
  });
  it("formats durations", () => {
    expect(duration(0.4)).toBe("<1 s");
    expect(duration(42)).toBe("42 s");
    expect(duration(125)).toBe("2 min 5 s");
    expect(duration(3720)).toBe("1 h 2 min");
  });
  it("formats relative times", () => {
    const now = Date.parse("2026-01-10T12:00:00Z");
    expect(relative("2026-01-10T11:59:50Z", now)).toBe("just now");
    expect(relative("2026-01-10T11:30:00Z", now)).toBe("30 min ago");
    expect(relative("2026-01-08T12:00:00Z", now)).toBe("2 days ago");
  });
});

describe("splitCode", () => {
  it("splits backtick spans", () => {
    expect(splitCode("in `src/app.py` now")).toEqual([
      { code: false, text: "in " },
      { code: true, text: "src/app.py" },
      { code: false, text: " now" },
    ]);
  });
});
