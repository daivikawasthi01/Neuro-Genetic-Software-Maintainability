import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { StageInfo } from "@/api/types";
import { BandBadge, EmptyState, Stepper } from "./domain";

describe("BandBadge", () => {
  it("shows a label and an icon, not only a colour", () => {
    const { container } = render(<BandBadge band="critical" />);
    expect(screen.getByText("Critical")).toBeInTheDocument();
    expect(container.querySelector("svg")).not.toBeNull();
  });
  it("keeps the label for screen readers when compact", () => {
    render(<BandBadge band="low" compact />);
    expect(screen.getByText("Low")).toHaveClass("sr-only");
  });
});

describe("Stepper", () => {
  const stages: StageInfo[] = [
    { key: "clone", label: "Clone repository", status: "done", seconds: 12 },
    { key: "mine", label: "Mine metrics", status: "running", detail: "120 / 400 files" },
    { key: "train", label: "Train model", status: "pending" },
  ];
  it("renders every stage and marks the current one", () => {
    render(<Stepper stages={stages} />);
    expect(screen.getByRole("list", { name: "Analysis stages" })).toBeInTheDocument();
    expect(screen.getAllByRole("listitem")).toHaveLength(3);
    const current = screen.getByText("Mine metrics").closest("li");
    expect(current).toHaveAttribute("aria-current", "step");
    expect(screen.getByText("120 / 400 files")).toBeInTheDocument();
    expect(screen.getByText("12 s")).toBeInTheDocument();
  });
});

describe("EmptyState", () => {
  it("renders title, body and action", () => {
    render(<EmptyState title="Nothing here" action={<button>Go</button>}>Try again later.</EmptyState>);
    expect(screen.getByText("Nothing here")).toBeInTheDocument();
    expect(screen.getByText("Try again later.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Go" })).toBeInTheDocument();
  });
});
