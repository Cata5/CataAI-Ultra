import React from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, render, screen } from "@testing-library/react";
import { AcademyView } from "./AcademyView";

vi.mock("next/dynamic", () => ({
  default: () => {
    const MockExplainer = () => <div data-testid="classic-explainer">Classic Explainer</div>;
    return MockExplainer;
  },
}));

afterEach(() => {
  cleanup();
});

describe("AcademyView", () => {
  it("renders the focused Classic Transformer learning module without custom model selectors", () => {
    render(<AcademyView />);
    expect(screen.getByRole("heading", { name: /Classic Transformer/ })).toBeTruthy();
    expect(screen.getByTestId("classic-explainer")).toBeTruthy();
    expect(screen.queryByText(/Current architecture/)).toBeNull();
    expect(screen.queryByRole("tab", { name: /Compare/ })).toBeNull();
  });
});
