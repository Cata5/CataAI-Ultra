"""Composed blocks: layer primitives must be executable inside a trained model."""

from __future__ import annotations

import pytest
import torch

from src.networks.component_catalog import (
    build_composed_block,
    compose_config_errors,
    is_stage_component,
    stage_component_ids,
    stage_contract_error,
)
from src.networks.estimator import ParameterCalculator
from src.networks.factory import GenericModularNetwork, composed_stages_for


def _composed_config(blocks: list, *, d_model: int = 32, vocab: int = 128) -> dict:
    return {
        "architecture_family": "decoder_only",
        "task_type": "causal_lm",
        "vocab_size": vocab,
        "d_model": d_model,
        "n_layers": len(blocks),
        "n_q": 4,
        "n_kv": 4,
        "d_ff": 64,
        "max_seq_len": 16,
        "pos_encoding": "rope",
        "norm_type": "rmsnorm",
        "tie_word_embeddings": True,
        "layers_config": blocks,
    }


def _attention_block() -> dict:
    return {
        "components": [
            {"id": "rmsnorm", "config": {}},
            {"id": "multi_head_attention", "config": {}},
        ],
        "residual": True,
    }


def _ffn_block() -> dict:
    return {
        "components": [
            {"id": "rmsnorm", "config": {}},
            {"id": "standard_ffn", "config": {"activation": "gelu"}},
        ],
        "residual": True,
    }


def test_stage_eligibility_excludes_non_composable_components():
    ids = set(stage_component_ids())
    for component_id in ("rmsnorm", "multi_head_attention", "dropout", "activation_gelu"):
        assert component_id in ids, component_id
        assert is_stage_component(component_id)
    for component_id in ("lm_head", "sequence_pooling", "conv2d", "residual_add", "split", "token_embedding"):
        assert component_id not in ids, component_id
        assert stage_contract_error(component_id), component_id


def test_composed_block_keeps_token_shape_and_is_parameterised():
    torch.manual_seed(0)
    block = build_composed_block(
        [
            {"id": "rmsnorm", "config": {}},
            {"id": "multi_head_attention", "config": {}},
            {"id": "dropout", "config": {"p": 0.0}},
        ],
        d_model=32,
        d_ff=64,
        n_heads=4,
    )
    hidden = torch.randn(2, 8, 32)
    assert block(hidden).shape == hidden.shape
    assert block.validate_shape(32) == (1, 4, 32)
    assert sum(p.numel() for p in block.parameters()) > 0


def test_residual_flag_adds_the_block_input():
    torch.manual_seed(0)
    stages = [{"id": "identity_norm", "config": {}}, {"id": "dropout", "config": {"p": 0.0}}]
    plain = build_composed_block(stages, d_model=16, n_heads=2)
    with_residual = build_composed_block(stages, d_model=16, n_heads=2, residual=True)
    hidden = torch.randn(2, 5, 16)
    assert torch.allclose(with_residual(hidden), hidden + plain(hidden), atol=1e-6)


def test_invalid_stage_is_reported_not_built():
    errors = compose_config_errors(
        [{"id": "rmsnorm", "config": {}}, {"id": "lm_head", "config": {}}],
        d_model=32,
    )
    assert errors and "lm_head" in errors[0]
    with pytest.raises(ValueError):
        build_composed_block([{"id": "conv2d", "config": {}}], d_model=32)


def test_graph_model_with_composed_layers_trains():
    torch.manual_seed(0)
    config = _composed_config([_attention_block(), _ffn_block()])
    model = GenericModularNetwork(config)
    assert [type(block).__name__ for block in model.blocks] == ["ComposedBlock", "ComposedBlock"]
    ids = torch.randint(0, config["vocab_size"], (2, 12))
    logits, loss = model(ids, labels=ids)
    assert logits.shape == (2, 12, config["vocab_size"])
    assert torch.isfinite(loss)
    loss.backward()
    missing = [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert missing == []


def test_estimator_matches_built_composed_model():
    config = _composed_config([_attention_block(), _ffn_block()])
    estimated = ParameterCalculator.calculate(config)["total_parameters"]
    built = sum(p.numel() for p in GenericModularNetwork(config).parameters())
    assert estimated == built


def test_block_component_runs_after_attached_stages():
    spec = {
        "component_id": "standard_ffn",
        "component_config": {},
        "components": [{"id": "rmsnorm", "config": {}}],
    }
    stages = composed_stages_for(spec)
    assert [stage["id"] for stage in stages] == ["rmsnorm", "standard_ffn"]


@pytest.mark.parametrize(
    "component_id",
    [
        "depthwise_conv1d",
        "separable_conv1d",
        "low_rank_projection",
        "linear_projection",
        "activation_gelu",
        "dropout",
        "multi_query_attention",
        "sliding_window_attention",
        "standard_ffn",
        "three_layer_mlp",
        "diagonal_ssm",
        "mixture_of_experts",
        "position_encoding",
        "skip_connection",
    ],
)
def test_representative_stage_component_trains_and_matches_estimator(component_id: str):
    """Each stage must run, take gradients, and cost exactly what the estimator says."""
    config = _composed_config([{"components": [{"id": component_id, "config": {}}]}])
    model = GenericModularNetwork(config)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    tokens = torch.randint(0, 128, (2, 8))

    logits, loss = model(tokens, labels=tokens)
    assert tuple(logits.shape) == (2, 8, 128)
    assert torch.isfinite(loss)

    loss.backward()
    optimizer.step()

    built = sum(parameter.numel() for parameter in model.parameters())
    estimated = ParameterCalculator().calculate(config)["total_parameters"]
    assert built == estimated


def test_conv_stages_use_the_block_width_as_their_channel_count():
    """A 512-channel catalog default cannot be attached to a 32-wide block."""
    for component_id in ("depthwise_conv1d", "separable_conv1d"):
        block = build_composed_block(
            [{"id": component_id, "config": {}}],
            d_model=32,
            d_ff=64,
            n_heads=4,
        )
        assert block.validate_shape(32, seq_len=6) == (1, 6, 32)
        probe = torch.randn(2, 6, 32)
        assert tuple(block(probe).shape) == (2, 6, 32)


def test_low_rank_stage_rank_cannot_exceed_the_block_width():
    block = build_composed_block(
        [{"id": "low_rank_projection", "config": {}}],
        d_model=32,
        d_ff=64,
        n_heads=4,
    )
    stage = block.stages[0]
    assert stage.down.out_features == 32

