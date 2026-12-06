"""The Academy explainer must report real, verified forward-pass numbers."""

from __future__ import annotations

import copy

import pytest
import torch

from src.model.architecture import CausalLM, ModelConfig
from src.networks.components import GenericTransformerBlock
from src.networks.explainer import (
    ExplainerError,
    describe_model,
    explain_forward,
    summarize_config,
)
from src.networks.factory import GenericModularNetwork

BASE = {
    "name": "probe",
    "vocab_size": 96,
    "d_model": 32,
    "n_layers": 2,
    "n_q": 4,
    "n_kv": 2,
    "d_ff": 64,
    "max_seq_len": 16,
    "pos_encoding": "rope",
    "norm_type": "rmsnorm",
    "tie_word_embeddings": True,
    "architecture_family": "decoder_only",
    "supported_tasks": ["causal_lm"],
    "output_head": {"type": "lm_head"},
    "activation": "swiglu",
}


def build(**overrides):
    config = copy.deepcopy(BASE)
    config.update(overrides)
    torch.manual_seed(0)
    return GenericModularNetwork(config)


def run(model, prompt_ids, **kwargs):
    kwargs.setdefault("vector_dims", 16)
    return explain_forward(model, prompt_ids, **kwargs)


IDS = [1, 4, 7, 9, 12, 15]


def test_gqa_payload_is_verified_against_the_real_attention_output():
    payload = run(build(), IDS)
    detail = payload["layer"]
    verification = detail["verification"]
    assert verification["ok"] is True
    assert verification["attention_max_abs_diff"] <= 1e-4
    assert verification["block_max_abs_diff"] <= 1e-4
    attention = detail["attention"]
    assert attention["kind"] == "gqa"
    assert attention["n_heads"] == 4 and attention["n_kv_heads"] == 2
    assert attention["group_size"] == 2
    # Every attention stage is a prompt-length square matrix, not a fixed diagram.
    for key in ("scores", "scaled", "masked", "probabilities"):
        matrix = attention[key]
        assert len(matrix) == len(IDS)
        assert all(len(row) == len(IDS) for row in matrix)


def test_causal_mask_stops_every_token_from_seeing_the_future():
    attention = run(build(), IDS)["layer"]["attention"]
    assert attention["mask_kind"] == "causal"
    for row_index, row in enumerate(attention["probabilities"]):
        for column_index, value in enumerate(row):
            if column_index > row_index:
                assert value == pytest.approx(0.0, abs=1e-9)
            else:
                assert value is not None and value > 0.0
        assert sum(row[: row_index + 1]) == pytest.approx(1.0, abs=1e-5)
    assert all(cell is None for cell in attention["masked"][0][1:])


def test_grouped_query_attention_reports_shared_kv_heads():
    attention = run(build(), IDS, head_index=3)["layer"]["attention"]
    assert attention["head_index"] == 3
    assert attention["kv_head_index"] == 1
    assert attention["kv_shared_by_heads"] == [2, 3]
    mqa = run(build(n_kv=1), IDS, head_index=2)["layer"]["attention"]
    assert mqa["kind"] == "mqa"
    assert mqa["kv_shared_by_heads"] == [0, 1, 2, 3]
    mha = run(build(n_kv=4), IDS, head_index=2)["layer"]["attention"]
    assert mha["kind"] == "mha"
    assert mha["kv_shared_by_heads"] == [2]


def test_attention_head_index_is_clamped_not_silently_reused():
    attention = run(build(), IDS, head_index=99)["layer"]["attention"]
    assert attention["head_index"] == 3


@pytest.mark.parametrize("encoding", ["rope", "learned", "sinusoidal"])
def test_positional_encodings_are_reported_as_they_are_implemented(encoding):
    payload = run(build(pos_encoding=encoding), IDS)
    embeddings = payload["embeddings"]
    assert embeddings["position_kind"] == encoding
    additive = any(any(abs(value) > 1e-6 for value in row) for row in embeddings["position"]["rows"])
    if encoding == "rope":
        assert embeddings["position_is_additive"] is False
        assert additive is False
    else:
        assert embeddings["position_is_additive"] is True
        assert additive is True
    assert payload["layer"]["verification"]["ok"] is True


@pytest.mark.parametrize(
    "activation,expected_kind,expected_activation",
    [("swiglu", "swiglu", "SiLU"), ("geglu", "geglu", "GELU"), ("gelu", "standard", "GELU")],
)
def test_feed_forward_variants_expose_their_real_hidden_activations(
    activation, expected_kind, expected_activation
):
    payload = run(build(activation=activation), IDS)
    mlp = payload["layer"]["mlp"]
    assert mlp["kind"] == expected_kind
    assert mlp["activation_name"] == expected_activation
    assert mlp["expanded"] is not None and mlp["expanded"]["dims"] == 64
    assert len(mlp["expanded"]["rows"]) == len(IDS)
    assert payload["layer"]["verification"]["ok"] is True
    if expected_kind == "standard":
        assert mlp["up"] is None
    else:
        assert mlp["up"] is not None


def test_local_conv_variant_is_replayed_with_the_modular_conv_semantics():
    payload = run(build(use_local_conv=True), IDS)
    detail = payload["layer"]
    assert detail["verification"]["ok"] is True, detail["verification"]
    assert detail["conv"] is not None


def test_sliding_window_attention_keeps_only_the_window():
    model = build()
    model.blocks[0] = GenericTransformerBlock(
        d_model=32,
        n_q=4,
        n_kv=2,
        d_ff=64,
        activation="swiglu",
        use_rope=True,
        max_seq_len=16,
        causal=True,
        window_size=2,
    )
    attention = run(model, IDS, layer_index=0)["layer"]["attention"]
    assert attention["mask_kind"] == "sliding_window"
    assert attention["window_size"] == 2
    for row_index, row in enumerate(attention["probabilities"]):
        for column_index, value in enumerate(row):
            inside = column_index <= row_index and column_index > row_index - 2
            if inside:
                assert value > 0.0
            else:
                assert value == pytest.approx(0.0, abs=1e-9)


def test_causal_lm_48m_stack_is_replayed_with_its_own_block_semantics():
    config = ModelConfig()
    config.n_layers = 2
    config.d_model = 64
    config.n_q = 4
    config.n_kv = 1
    config.d_h = 16
    config.d_ff = 128
    config.vocab_size = 128
    torch.manual_seed(0)
    payload = run(CausalLM(config), IDS, layer_index=1, head_index=2)
    detail = payload["layer"]
    assert detail["verification"]["ok"] is True, detail["verification"]
    assert detail["verification"]["mlp_max_abs_diff"] <= 1e-4
    assert detail["attention"]["kind"] == "mqa"
    assert detail["mlp"]["kind"] == "swiglu"
    assert payload["model"]["family"] == "causal_lm"
    assert payload["model"]["local_conv"] == config.use_local_conv
    assert payload["embeddings"]["position_kind"] == "rope"


def test_replay_follows_the_model_to_its_device():
    """A CUDA model must not trip a device mismatch on the replay tensors."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build().to(device)
    payload = run(model, IDS)
    assert payload["layer"]["verification"]["ok"] is True
    assert payload["tokens"]["count"] == len(IDS)


def test_token_budget_and_vector_sampling_are_enforced():
    long_prompt = list(range(1, 20))
    payload = explain_forward(build(), long_prompt, max_tokens=5, vector_dims=8)
    assert payload["tokens"]["count"] == 5
    token = payload["embeddings"]["token"]
    assert token["dims"] == 32 and token["sampled"] is True
    assert len(token["rows"][0]) == 8
    small = explain_forward(build(), IDS, vector_dims=64)
    assert small["embeddings"]["token"]["sampled"] is False
    assert len(small["embeddings"]["token"]["rows"][0]) == 32


def test_logits_cover_the_whole_vocabulary_for_the_last_position():
    payload = run(build(), IDS)
    assert len(payload["logits"]) == BASE["vocab_size"]
    assert all(isinstance(value, float) for value in payload["logits"][:10])
    assert payload["data_source"] == "live-weights"


def test_models_without_a_token_embedding_are_rejected_explicitly():
    with pytest.raises(ExplainerError):
        explain_forward(torch.nn.Linear(4, 4), IDS)
    with pytest.raises(ExplainerError):
        explain_forward(build(), [])


def test_describe_model_matches_the_built_network():
    description = describe_model(build(n_kv=1))
    assert description["n_layers"] == 2
    assert description["d_model"] == 32
    assert description["attention_kind"] == "mqa"
    assert description["ffn_kind"] == "swiglu"
    assert description["pos_encoding"] == "rope"
    assert description["total_parameters"] > 0


def test_summarize_config_is_cheap_and_does_not_build_weights():
    summary = summarize_config({"id": "x", "name": "Demo", "d_model": 128, "n_layers": 3,
                               "n_q": 8, "n_kv": 2, "vocab_size": 96, "total_parameters": 10})
    assert summary["name"] == "Demo"
    assert summary["n_layers"] == 3
    assert summary["parameters"] == 10
    assert summary["explainable"] is True
