import React from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { NumberField } from "@/components/ui/NumberField";

function Harness({ initial = 512, min = 16, max = 16384, fallback = 512, onValueChange = vi.fn() }) {
  const [value, setValue] = React.useState(initial);
  return (
    <>
      <NumberField
        aria-label="Hidden dimension"
        value={value}
        min={min}
        max={max}
        fallback={fallback}
        onValueChange={(next) => {
          onValueChange(next);
          setValue(next);
        }}
      />
      <span data-testid="committed">{value}</span>
    </>
  );
}

afterEach(cleanup);

describe("NumberField", () => {
  it("lets the user type the full number without clamping each keystroke", () => {
    render(<Harness />);
    const input = screen.getByLabelText("Hidden dimension") as HTMLInputElement;
    fireEvent.focus(input);
    fireEvent.change(input, { target: { value: "" } });
    fireEvent.change(input, { target: { value: "1" } });
    expect(input.value).toBe("1");
    fireEvent.change(input, { target: { value: "10" } });
    expect(input.value).toBe("10");
    fireEvent.change(input, { target: { value: "1024" } });
    expect(input.value).toBe("1024");
    fireEvent.blur(input);
    expect(screen.getByTestId("committed")).toHaveTextContent("1024");
  });

  it("clamps to bounds only when the edit is committed", () => {
    render(<Harness />);
    const input = screen.getByLabelText("Hidden dimension") as HTMLInputElement;
    fireEvent.focus(input);
    fireEvent.change(input, { target: { value: "4" } });
    expect(screen.getByTestId("committed")).toHaveTextContent("512");
    fireEvent.blur(input);
    expect(screen.getByTestId("committed")).toHaveTextContent("16");
    expect(input.value).toBe("16");
  });

  it("restores the fallback when the field is cleared", () => {
    render(<Harness fallback={768} />);
    const input = screen.getByLabelText("Hidden dimension") as HTMLInputElement;
    fireEvent.focus(input);
    fireEvent.change(input, { target: { value: "" } });
    fireEvent.blur(input);
    expect(screen.getByTestId("committed")).toHaveTextContent("768");
  });

  it("commits on Enter", () => {
    render(<Harness />);
    const input = screen.getByLabelText("Hidden dimension") as HTMLInputElement;
    fireEvent.focus(input);
    fireEvent.change(input, { target: { value: "2048" } });
    fireEvent.keyDown(input, { key: "Enter" });
    expect(screen.getByTestId("committed")).toHaveTextContent("2048");
  });
});