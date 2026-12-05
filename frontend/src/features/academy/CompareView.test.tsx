import React from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { CompareView } from "./components/CompareView";
import { normalizeArchitecture, type AcademyConfig } from "./architecture";

const configs: AcademyConfig[] = [
  { id: "mini_gpt_15m", name: "Mini GPT", architecture_family: "decoder_only", vocab_size: 12288, max_seq_len: 1024, d_model: 384, n_layers: 8, n_q: 6, n_kv: 6, d_h: 64, d_ff: 1152, norm_type: "layernorm", activation: "gelu", pos_encoding: "learned", use_local_conv: false, qk_norm: false, pre_norm: true, tie_word_embeddings: true, total_parameters: 16921344 },
  { id: "bert_encoder_25m", name: "BERT Encoder", architecture_family: "encoder_only", vocab_size: 12288, max_seq_len: 512, d_model: 448, n_layers: 10, n_q: 7, n_kv: 7, d_h: 64, d_ff: 1344, norm_type: "layernorm", activation: "gelu", pos_encoding: "learned", use_local_conv: false, qk_norm: false, pre_norm: false, tie_word_embeddings: true, output_head: { type: "classifier", num_classes: 2 }, total_parameters: 25824514 },
  { id: "hybrid_cnn_transformer_20m", name: "Hybrid Local", architecture_family: "hybrid", vocab_size: 12288, max_seq_len: 1024, d_model: 416, n_layers: 10, n_q: 8, n_kv: 2, d_h: 52, d_ff: 1040, norm_type: "rmsnorm", activation: "swiglu", pos_encoding: "rope", use_local_conv: true, conv_kernel_size: 5, qk_norm: true, pre_norm: true, tie_word_embeddings: true, total_parameters: 22603984 },
];

const architectures = configs.map((config) => normalizeArchitecture(config));

afterEach(() => {
  cleanup();
});

describe("CompareView", () => {
  it("shows real shapes and costs for the selected architectures", () => {
    render(<CompareView architectures={architectures} compareIds={["mini_gpt_15m", "bert_encoder_25m"]} level="advanced" onToggleCompare={vi.fn()} onOpenArchitecture={vi.fn()} />);

    expect(screen.getByText("16,921,344")).toBeInTheDocument();
    expect(screen.getByText("25,824,514")).toBeInTheDocument();
    expect(screen.getByText("6 Q / 6 KV")).toBeInTheDocument();
    expect(screen.getByText("7 Q / 7 KV")).toBeInTheDocument();
    expect(screen.getByText(/BERT Encoder has the largest parameter count/i)).toBeInTheDocument();
    expect(screen.getByText(/labeled diagrams, not your architectures/i)).toBeInTheDocument();
    expect(screen.getByText("MHA", { selector: "strong" })).toBeInTheDocument();
    expect(screen.getByText("GQA", { selector: "strong" })).toBeInTheDocument();
    expect(screen.getByText("MQA", { selector: "strong" })).toBeInTheDocument();
  });

  it("adds and removes comparison columns through callbacks", () => {
    const onToggleCompare = vi.fn();
    const onOpenArchitecture = vi.fn();
    render(<CompareView architectures={architectures} compareIds={["mini_gpt_15m", "bert_encoder_25m"]} level="beginner" onToggleCompare={onToggleCompare} onOpenArchitecture={onOpenArchitecture} />);

    const picker = screen.getByLabelText(/Architecture to add/i);
    fireEvent.change(picker, { target: { value: "hybrid_cnn_transformer_20m" } });
    fireEvent.click(screen.getByRole("button", { name: /^Add$/ }));
    expect(onToggleCompare).toHaveBeenCalledWith("hybrid_cnn_transformer_20m");

    fireEvent.click(screen.getByRole("button", { name: /Remove Mini GPT from comparison/i }));
    expect(onToggleCompare).toHaveBeenCalledWith("mini_gpt_15m");

    fireEvent.click(screen.getByRole("button", { name: "Mini GPT" }));
    expect(onOpenArchitecture).toHaveBeenCalledWith("mini_gpt_15m");
  });
});
