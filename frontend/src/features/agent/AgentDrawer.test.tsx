import React from "react";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { describe, it, expect, vi, beforeEach } from "vitest";
import { AgentDrawer } from "./AgentDrawer";
import { agentApi } from "./agentApi";

vi.mock("./AgentContext", () => ({
  useAgentContext: () => ({
    isOpen: true,
    setIsOpen: vi.fn(),
    toggleOpen: vi.fn(),
    pathname: "/",
    getPageContext: () => ({ route: "/" }),
    setPageContextSection: vi.fn(),
    registerActionHandler: () => () => {},
    dispatchUiAction: vi.fn(),
    lastToast: null,
    showToast: vi.fn(),
    clearToast: vi.fn(),
  }),
}));

describe("AgentDrawer thread management", () => {
  const threads = [
    {
      id: "thr_1",
      workspace_id: "default",
      title: "First chat",
      created_at: 1,
      updated_at: 2,
      message_count: 2,
    },
  ];

  beforeEach(() => {
    vi.restoreAllMocks();
    vi.spyOn(agentApi, "getStatus").mockResolvedValue({
      state: "ready",
      provider: "custom",
      model_id: "qwen3.5-4b",
      loaded_model_id: null,
      runtime_installed: false,
      model_installed: false,
      ready_to_load: false,
      training_active: false,
      reload_available: false,
      port: null,
      last_load_ms: null,
      last_error: null,
      download: {
        active: false,
        phase: "idle",
        model_id: "qwen3.5-4b",
        downloaded_bytes: 0,
        total_bytes: 0,
        pct: 0,
        message: "",
        error: null,
      },
      settings: {
        provider: "custom",
        model_id: "qwen3.5-4b",
        ctx_size: 8192,
        custom_base_url: "http://127.0.0.1:11434/v1",
        custom_model: "qwen3.5:4b",
        custom_api_key: "",
        temperature: 0.2,
        max_tokens: 2048,
      },
      presets: [],
    });
    vi.spyOn(agentApi, "listThreads").mockResolvedValue([...threads]);
    vi.spyOn(agentApi, "getMessages").mockResolvedValue([
      {
        id: "m1",
        thread_id: "thr_1",
        role: "user",
        content: "Hello existing chat",
        tool_calls: [],
        pending_action: null,
        created_at: 1,
      },
    ]);
  });

  it("stays on a blank new chat when clicking New conversation", async () => {
    render(<AgentDrawer />);
    expect(await screen.findByText("Hello existing chat")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "New conversation" }));

    await waitFor(() => {
      expect(screen.queryByText("Hello existing chat")).not.toBeInTheDocument();
    });
    expect(screen.getByText(/Ask anything about ML/i)).toBeInTheDocument();
  });

  it("deletes the current conversation from the header button", async () => {
    const deleteSpy = vi.spyOn(agentApi, "deleteThread").mockResolvedValue(true);
    const listSpy = vi.spyOn(agentApi, "listThreads");
    listSpy.mockResolvedValueOnce([...threads]).mockResolvedValueOnce([]);

    render(<AgentDrawer />);
    expect(await screen.findByText("Hello existing chat")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Delete current conversation" }));

    await waitFor(() => {
      expect(deleteSpy).toHaveBeenCalledWith("thr_1");
      expect(screen.queryByText("Hello existing chat")).not.toBeInTheDocument();
    });
  });
});
