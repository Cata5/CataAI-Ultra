// @vitest-environment jsdom

import React from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { ModeSwitch } from "./ModeSwitch";

afterEach(cleanup);

describe("ModeSwitch", () => {
  it("marks Easy as the pressed position by default", () => {
    render(<ModeSwitch mode="easy" onChange={vi.fn()} />);
    expect(screen.getByLabelText("Block Library mode")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Easy" })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByRole("button", { name: "Advanced" })).toHaveAttribute("aria-pressed", "false");
  });

  it("reports the position the person picked", () => {
    const onChange = vi.fn();
    render(<ModeSwitch mode="easy" onChange={onChange} />);
    fireEvent.click(screen.getByRole("button", { name: "Advanced" }));
    expect(onChange).toHaveBeenCalledWith("advanced");

    fireEvent.click(screen.getByRole("button", { name: "Easy" }));
    expect(onChange).toHaveBeenLastCalledWith("easy");
  });

  it("shows Advanced as pressed when the library lists the whole registry", () => {
    render(<ModeSwitch mode="advanced" onChange={vi.fn()} />);
    expect(screen.getByRole("button", { name: "Advanced" })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByRole("button", { name: "Advanced" })).toHaveAttribute(
      "title",
      expect.stringContaining("every layer"),
    );
  });
});
