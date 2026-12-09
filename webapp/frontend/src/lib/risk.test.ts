import { describe, expect, it } from "vitest";
import { bandFor, RISK_STOPS, riskColor, scaleColor, textOn } from "./risk";

describe("bandFor", () => {
  it("uses the 5 / 20 / 50 percent cut-offs", () => {
    expect(bandFor(1)).toBe("critical");
    expect(bandFor(5)).toBe("critical");
    expect(bandFor(5.01)).toBe("high");
    expect(bandFor(20)).toBe("high");
    expect(bandFor(35)).toBe("moderate");
    expect(bandFor(50)).toBe("moderate");
    expect(bandFor(80)).toBe("low");
  });
});

describe("colour scale", () => {
  it("hits the YlOrBr end stops", () => {
    expect(riskColor(0)).toBe(RISK_STOPS[0]);
    expect(riskColor(100)).toBe(RISK_STOPS[RISK_STOPS.length - 1]);
    expect(scaleColor(2)).toBe(RISK_STOPS[RISK_STOPS.length - 1]);
    expect(scaleColor(Number.NaN)).toBe(RISK_STOPS[0]);
  });
  it("picks readable text", () => {
    expect(textOn("#fff7bc")).toBe("#111827");
    expect(textOn("#8c2d04")).toBe("#ffffff");
  });
});
