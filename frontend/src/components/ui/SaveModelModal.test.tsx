import React from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { SaveModelModal } from "@/components/ui/SaveModelModal";
import { api } from "@/services/api";

const packageResult = {
  name: "pkg_best",
  step: 50,
  val_loss: 1.25,
  files: {
    full_weights: { file_name: "pkg_best_full.pt", size_mb: 460.2 },
    stripped_weights: { file_name: "pkg_best_stripped.pt", size_mb: 184.1 },
  },
};

function openModal() {
  return render(<SaveModelModal isOpen onClose={vi.fn()} defaultModelId="general_causal_48m" />);
}

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("SaveModelModal", () => {
  it("calls the save API with the chosen mode and renders the package", async () => {
    vi.spyOn(api, "listCheckpoints").mockResolvedValue([
      { id: "c1", filename: "best_model.pt", step: 50, size_mb: 120, path: "D:\\cp\\best_model.pt" },
    ]);
    vi.spyOn(api, "getSystemStatus").mockResolvedValue({ state: "IDLE" } as never);
    const save = vi
      .spyOn(api, "saveLocalModel")
      .mockResolvedValue({ success: true, package: packageResult });

    openModal();
    const button = screen.getByRole("button", { name: "Save Model" });
    await waitFor(() => expect(button).toBeEnabled());
    fireEvent.click(button);

    await waitFor(() => {
      expect(save).toHaveBeenCalledWith({
        model_id: "general_causal_48m",
        custom_name: "general_causal_48m",
        save_mode: "best",
      });
    });
    expect(await screen.findByText("Model Package Saved!")).toBeInTheDocument();
    expect(screen.getByText(/pkg_best_stripped\.pt/)).toBeInTheDocument();
  });

  it("sends current mode when Latest Checkpoint is selected", async () => {
    vi.spyOn(api, "listCheckpoints").mockResolvedValue([
      { id: "c1", filename: "checkpoint_step_90.pt", step: 90, size_mb: 130, path: "D:\\cp\\checkpoint_step_90.pt" },
    ]);
    vi.spyOn(api, "getSystemStatus").mockResolvedValue({ state: "RUNNING" } as never);
    const save = vi
      .spyOn(api, "saveLocalModel")
      .mockResolvedValue({ success: true, package: { ...packageResult, name: "pkg_current" } });

    openModal();
    expect(screen.getByText("Newest checkpoint on disk")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Latest Checkpoint/ }));
    const button = screen.getByRole("button", { name: "Save Model" });
    await waitFor(() => expect(button).toBeEnabled());
    fireEvent.click(button);

    await waitFor(() => expect(save).toHaveBeenCalledWith(expect.objectContaining({ save_mode: "current" })));
  });

  it("shows the backend error when packaging fails", async () => {
    vi.spyOn(api, "listCheckpoints").mockResolvedValue([]);
    vi.spyOn(api, "getSystemStatus").mockResolvedValue({ state: "RUNNING" } as never);
    vi.spyOn(api, "saveLocalModel").mockRejectedValue(
      new Error("No best checkpoint found yet. Run a training session so best_model.pt is written.")
    );

    openModal();
    const button = screen.getByRole("button", { name: "Save Model" });
    await waitFor(() => expect(button).toBeEnabled());
    fireEvent.click(button);

    expect(await screen.findByText(/No best checkpoint found yet/)).toBeInTheDocument();
    expect(screen.queryByText("Model Package Saved!")).not.toBeInTheDocument();
  });
});