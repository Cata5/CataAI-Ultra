"""Executable contract tests for every Network Studio catalog component."""

from __future__ import annotations

import copy
import io
from typing import Any, Dict, Iterable, List, Tuple

import pytest
import torch
import torch.nn as nn

from src.networks.component_catalog import (
    ComponentConfigError,
    build_component,
    catalog_snapshot,
    component_config_errors,
    component_for_legacy_layer_type,
    component_parameter_breakdown,
    component_parameter_count,
    get_component,
    normalize_config,
    validate_component_config,
)
from src.networks.component_ops import WeightTiedLinear
from src.networks.factory import GenericModularNetwork


SNAPSHOT = catalog_snapshot()
COMPONENTS = SNAPSHOT["components"]
COMPONENT_IDS = [item["id"] for item in COMPONENTS]


def small_config(item: Dict[str, Any]) -> Dict[str, Any]:
    cfg = copy.deepcopy(item["default_config"])
    for key in list(cfg):
        if key in (
            "d_model",
            "in_features",
            "out_features",
            "d_ff",
            "hidden_size",
            "d_hidden",
            "d_state",
            "channels",
            "input_size",
            "q_dim",
            "kv_dim",
        ):
            cfg[key] = 32
        elif key in ("in_channels", "out_channels"):
            cfg[key] = 16
        elif key in ("in1_features",):
            cfg[key] = 16
        elif key in ("in2_features",):
            cfg[key] = 8
        elif key == "vocab_size":
            cfg[key] = 64
        elif key in ("n_heads",):
            cfg[key] = 4
        elif key in ("n_kv_heads",):
            cfg[key] = 2
        elif key == "rank":
            cfg[key] = 8
        elif key in ("num_classes", "num_labels", "num_segments"):
            cfg[key] = 3
        elif key in ("num_experts", "top_k"):
            cfg[key] = 2
        elif key in ("max_seq_len", "window_size"):
            cfg[key] = 16
        elif key in ("p", "dropout"):
            cfg[key] = 0.0
        elif key == "kernel_size":
            cfg[key] = 3
        elif key == "groups":
            cfg[key] = 1
        elif key == "num_layers":
            cfg[key] = 1
        elif key == "output_size":
            cfg[key] = 4
        elif key == "head_dim":
            cfg[key] = 0
        elif key == "num_groups":
            cfg[key] = 4

    cid = item["id"]
    if cid == "depthwise_conv1d":
        cfg["groups"] = 16
    elif cid == "pointwise_conv1d":
        cfg["kernel_size"] = 1
        cfg["padding"] = 0
    elif cid == "separable_conv1d":
        cfg["channels"] = 16
    return cfg


def make_inputs(cid: str, cfg: Dict[str, Any]) -> Tuple[torch.Tensor, ...]:
    d_model = int(cfg.get("d_model") or cfg.get("in_features") or cfg.get("input_size") or 32)
    batch, seq = 2, 8
    x = torch.randn(batch, seq, d_model)
    ids = torch.randint(0, int(cfg.get("vocab_size", 64)), (batch, seq))

    if cid in ("token_embedding", "factorized_embedding", "embedding_position_module"):
        return (ids,)
    if cid == "segment_embedding":
        return (x, torch.randint(0, int(cfg["num_segments"]), (batch, seq)))
    if cid == "bilinear_projection":
        return (
            torch.randn(batch, seq, int(cfg["in1_features"])),
            torch.randn(batch, seq, int(cfg["in2_features"])),
        )
    if cid in ("conv1d", "causal_conv1d", "depthwise_conv1d", "pointwise_conv1d"):
        return (torch.randn(batch, int(cfg["in_channels"]), 16),)
    if cid in ("separable_conv1d", "transposed_conv1d"):
        return (torch.randn(batch, int(cfg.get("channels", 16)), 16),)
    if cid in ("max_pool1d", "avg_pool1d", "global_avg_pool1d", "adaptive_avg_pool1d"):
        return (torch.randn(batch, 16, 16),)
    if cid in ("batchnorm2d", "instancenorm2d"):
        return (torch.randn(batch, int(cfg["d_model"]), 8, 8),)
    if cid == "max_pool2d":
        return (torch.randn(batch, 16, 8, 8),)
    if cid == "conv2d":
        return (torch.randn(batch, int(cfg["in_channels"]), 8, 8),)
    if cid == "conv3d":
        return (torch.randn(batch, int(cfg["in_channels"]), 4, 4, 4),)
    if cid in ("rnn", "lstm", "gru", "bilstm", "bigru"):
        return (torch.randn(batch, seq, int(cfg["input_size"])),)
    if cid == "recurrent_block":
        return (x,)
    if cid == "gated_activation_unit":
        return (torch.randn(batch, seq, 64),)
    if cid in ("cross_attention", "encoder_decoder_block"):
        return (x, torch.randn(batch, seq, d_model))
    if cid == "branch_merge":
        half = int(cfg["in_features"]) // 2
        return (torch.randn(batch, seq, half), torch.randn(batch, seq, half))
    if cid in ("residual_add", "gated_residual", "multiply", "concatenate", "split"):
        return (x, torch.randn_like(x)) if cid != "split" else (x,)
    if cid == "skip_connection":
        return (x,)
    return (x,)


def tensors(value: Any) -> Iterable[torch.Tensor]:
    if torch.is_tensor(value):
        yield value
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from tensors(item)


def assert_nested_close(left: Any, right: Any) -> None:
    if torch.is_tensor(left):
        torch.testing.assert_close(left, right, atol=1e-5, rtol=1e-5)
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_nested_close(a, b)
    else:
        assert left == right


@pytest.mark.parametrize("item", COMPONENTS, ids=COMPONENT_IDS)
def test_every_catalog_default_is_valid(item: Dict[str, Any]) -> None:
    normalized = validate_component_config(item["id"])
    assert normalized == item["default_config"]
    assert set(normalized) == {field["key"] for field in item["config_schema"]}


def test_manifest_is_unique_and_ordered() -> None:
    assert len(COMPONENT_IDS) == len(set(COMPONENT_IDS)) == SNAPSHOT["counts"]["total"]
    assert SNAPSHOT["counts"]["layer"] + SNAPSHOT["counts"]["module"] + SNAPSHOT["counts"]["architecture"] == SNAPSHOT["counts"]["total"]
    assert [category["id"] for category in SNAPSHOT["categories"]] == [
        "input_embeddings",
        "positional_encoding",
        "attention",
        "normalization",
        "feed_forward",
        "activation",
        "linear_projection",
        "residual",
        "regularization",
        "convolution",
        "recurrent",
        "state_space",
        "output",
    ]
    assert SNAPSHOT["levels"] == [
        {"id": "layer", "label": "Layer"},
        {"id": "module", "label": "Module"},
        {"id": "architecture", "label": "Architecture Block"},
    ]


@pytest.mark.parametrize("item", COMPONENTS, ids=COMPONENT_IDS)
def test_component_metadata_contract(item: Dict[str, Any]) -> None:
    assert item["id"] and item["name"] and item["description"]
    assert item["level"] in ("layer", "module", "architecture")
    assert item["level_label"] in ("Layer", "Module", "Architecture Block")
    assert item["input_contract"] and item["output_contract"]
    assert isinstance(item["config_schema"], list) and item["pytorch_reference"]
    assert item["available"] is True
    assert isinstance(item["children"], list)
    for child in item["children"]:
        assert get_component(child["component_id"]) is not None
        assert child["component_id"] != item["id"]


def test_legacy_layer_types_remain_resolvable() -> None:
    expected = {
        "Embedding": "token_embedding",
        "PositionalEncoding": "position_encoding",
        "Linear": "linear_projection",
        "GQAAttention": "grouped_query_attention",
        "MHAAttention": "multi_head_attention",
        "MQAAttention": "multi_query_attention",
        "causal_attn": "causal_self_attention",
        "cross_attn": "cross_attention",
        "RMSNorm": "rmsnorm",
        "LayerNorm": "layernorm",
        "SwiGLU": "gated_ffn",
        "Dropout": "dropout",
    }
    for legacy, component_id in expected.items():
        resolved = component_for_legacy_layer_type(legacy)
        assert resolved is not None, legacy
        assert resolved["id"] == component_id


@pytest.mark.parametrize("item", COMPONENTS, ids=COMPONENT_IDS)
def test_component_forward_backward_shapes_params_and_serialization(item: Dict[str, Any]) -> None:
    torch.manual_seed(0)
    cid = item["id"]
    cfg = small_config(item)
    validate_component_config(cid, cfg)
    module = build_component(cid, cfg)
    module.train()
    inputs = make_inputs(cid, cfg)

    output = module(*inputs)
    output_tensors = list(tensors(output))
    assert output_tensors, cid + " produced no tensor output"
    for tensor in output_tensors:
        assert torch.isfinite(tensor).all(), cid + " produced non-finite output"

    loss = sum(tensor.float().sum() for tensor in output_tensors)
    if loss.requires_grad:
        loss.backward()
        missing = [
            name for name, parameter in module.named_parameters()
            if parameter.requires_grad and parameter.grad is None
        ]
        assert not missing, cid + " left parameters without gradients: " + ", ".join(missing)

    actual_params = sum(parameter.numel() for parameter in module.parameters())
    assert component_parameter_count(cid, cfg) == actual_params
    breakdown = component_parameter_breakdown(cid, cfg)
    if actual_params == 0:
        assert breakdown == {}
    else:
        assert sum(breakdown.values()) == actual_params

    # A serialized state dict loads into a freshly constructed module and
    # reproduces inference exactly (dropout is disabled in eval).
    buffer = io.BytesIO()
    torch.save(module.state_dict(), buffer)
    buffer.seek(0)
    saved = torch.load(buffer, weights_only=True)
    restored = build_component(cid, cfg)
    restored.load_state_dict(saved)
    module.eval()
    restored.eval()
    with torch.no_grad():
        expected = module(*inputs)
        actual = restored(*inputs)
    assert_nested_close(expected, actual)


def cast_inputs(inputs: Tuple[torch.Tensor, ...], dtype: torch.dtype) -> Tuple[torch.Tensor, ...]:
    return tuple(
        value.to(dtype).requires_grad_(True) if value.is_floating_point() else value
        for value in inputs
    )


@pytest.mark.parametrize("item", COMPONENTS, ids=COMPONENT_IDS)
def test_every_component_runs_float64_on_cpu(item: Dict[str, Any]) -> None:
    torch.manual_seed(0)
    cid = item["id"]
    cfg = small_config(item)
    module = build_component(cid, cfg).double()
    inputs = cast_inputs(make_inputs(cid, cfg), torch.float64)
    output = module(*inputs)
    output_tensors = list(tensors(output))
    assert output_tensors
    assert all(
        tensor.dtype == torch.float64
        for tensor in output_tensors
        if tensor.is_floating_point()
    )
    loss = sum(tensor.sum() for tensor in output_tensors)
    assert loss.requires_grad
    loss.backward()
    for parameter in module.parameters():
        if parameter.requires_grad and parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16, torch.bfloat16], ids=["fp32", "fp16", "bf16"]
)
@pytest.mark.parametrize("item", COMPONENTS, ids=COMPONENT_IDS)
def test_cuda_forward_backward(item: Dict[str, Any], dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    cid = item["id"]
    cfg = small_config(item)
    module = build_component(cid, cfg).to(device="cuda", dtype=dtype)
    inputs = tuple(
        value.to(device="cuda", dtype=dtype).requires_grad_(True)
        if value.is_floating_point()
        else value.to("cuda")
        for value in make_inputs(cid, cfg)
    )
    output = module(*inputs)
    output_tensors = list(tensors(output))
    assert output_tensors
    loss = sum(tensor.float().sum() for tensor in output_tensors)
    loss.backward()
    parameters = [parameter for parameter in module.parameters() if parameter.requires_grad]
    if parameters:
        assert any(parameter.grad is not None for parameter in parameters)


@pytest.mark.parametrize(
    "cid,bad_config,fragment",
    [
        ("grouped_query_attention", {"d_model": 10, "n_heads": 3, "n_kv_heads": 2}, "divisible"),
        ("groupnorm", {"d_model": 32, "num_groups": 5}, "num_groups"),
        ("dropout", {"p": 1.5}, "at most 1"),
        ("low_rank_projection", {"in_features": 16, "out_features": 16, "rank": 32}, "rank"),
        ("conv1d", {"in_channels": 16, "out_channels": 16, "groups": 5}, "groups"),
        ("mixture_of_experts", {"d_model": 32, "d_ff": 32, "num_experts": 2, "top_k": 3}, "top_k"),
        ("encoder_decoder_block", {"d_model": 32, "n_heads": 4, "n_kv_heads": 2, "head_dim": 7}, "head_dim"),
        ("gated_residual", {"d_model": 32, "unknown_option": True}, "Unknown configuration key"),
    ],
)
def test_invalid_configs_are_rejected_without_correction(
    cid: str,
    bad_config: Dict[str, Any],
    fragment: str,
) -> None:
    errors = component_config_errors(cid, bad_config)
    assert any(fragment.lower() in error.lower() for error in errors), errors
    with pytest.raises(ComponentConfigError) as exc_info:
        build_component(cid, bad_config)
    assert fragment.lower() in str(exc_info.value).lower()


def test_normalize_config_preserves_explicit_values() -> None:
    cfg = normalize_config(
        "grouped_query_attention",
        {"d_model": 32, "n_heads": 4, "n_kv_heads": 2, "head_dim": 8, "causal": False},
    )
    assert cfg["d_model"] == 32
    assert cfg["head_dim"] == 8
    assert cfg["causal"] is False
    assert cfg["n_heads"] == 4


def test_tied_weights_are_counted_once_and_shared() -> None:
    embedding = nn.Embedding(32, 16)
    head = WeightTiedLinear(16, 32, bias=False)
    head.tie_to(embedding)
    assert head.linear.weight is embedding.weight

    wrapper = nn.ModuleDict({"embedding": embedding, "head": head})
    seen = set()
    counted = 0
    for parameter in wrapper.parameters():
        if id(parameter) not in seen:
            seen.add(id(parameter))
            counted += parameter.numel()
    assert counted == 32 * 16 == embedding.weight.numel()

    x = torch.randn(2, 3, 16)
    assert torch.allclose(head(x), torch.nn.functional.linear(x, embedding.weight))


def test_groupnorm_accepts_sequence_contract() -> None:
    module = build_component("groupnorm", {"d_model": 32, "num_groups": 4, "affine": True})
    x = torch.randn(2, 8, 32, requires_grad=True)
    y = module(x)
    assert tuple(y.shape) == (2, 8, 32)
    y.mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_catalog_components_work_inside_generic_modular_backbone() -> None:
    torch.manual_seed(1)
    config = {
        "id": "catalog_backbone_test",
        "architecture_family": "decoder_only",
        "task_type": "causal_lm",
        "vocab_size": 64,
        "d_model": 32,
        "n_layers": 2,
        "max_seq_len": 16,
        "pos_encoding": "rope",
        "norm_type": "rmsnorm",
        "tie_word_embeddings": True,
        "layers_config": [
            {
                "component_id": "gpt_block",
                "component_config": {"n_heads": 4, "n_kv_heads": 2, "d_ff": 64},
            },
            {
                "component_id": "transformer_block",
                "component_config": {"n_heads": 4, "n_kv_heads": 2, "d_ff": 64},
            },
        ],
    }
    model = GenericModularNetwork(config)
    assert all(not isinstance(block, nn.Identity) for block in model.blocks)
    input_ids = torch.randint(0, 64, (2, 12))
    labels = torch.randint(0, 64, (2, 12))
    logits, loss = model(input_ids, labels=labels)
    assert tuple(logits.shape) == (2, 12, 64)
    assert torch.isfinite(loss).all()
    loss.backward()
    assert any(parameter.grad is not None for parameter in model.blocks[0].parameters())

    before = {name: value.detach().clone() for name, value in model.state_dict().items()}
    after = GenericModularNetwork(config)
    after.load_state_dict(before)
    after.eval()
    model.eval()
    with torch.no_grad():
        assert torch.allclose(model(input_ids), after(input_ids))


@pytest.mark.parametrize(
    "component_id,family,component_config",
    [
        ("gpt_block", "decoder_only", {"n_heads": 4, "n_kv_heads": 4, "d_ff": 64}),
        (
            "llama_block",
            "decoder_only",
            {"n_heads": 4, "n_kv_heads": 2, "d_ff": 64, "use_rope": True, "max_seq_len": 16},
        ),
        ("encoder_block", "encoder_only", {"n_heads": 4, "n_kv_heads": 4, "d_ff": 64}),
        ("moe_block", "decoder_only", {"d_ff": 64, "num_experts": 2, "top_k": 2}),
        ("convolutional_block", "hybrid", {"kernel_size": 3, "causal": True}),
        (
            "recurrent_block",
            "hybrid",
            {"hidden_size": 32, "num_layers": 1, "cell": "lstm", "bidirectional": False, "dropout": 0.0},
        ),
        ("ssm_block", "hybrid", {"d_state": 8, "expand": 1, "dropout": 0.0}),
    ],
)
def test_catalog_backbones_train_and_checkpoint(
    component_id: str,
    family: str,
    component_config: Dict[str, Any],
) -> None:
    torch.manual_seed(0)
    config = {
        "architecture_family": family,
        "task_type": "causal_lm",
        "vocab_size": 64,
        "d_model": 32,
        "n_layers": 1,
        "max_seq_len": 16,
        "pos_encoding": "rope",
        "norm_type": "rmsnorm",
        "tie_word_embeddings": True,
        "layers_config": [
            {"component_id": component_id, "component_config": component_config}
        ],
    }
    model = GenericModularNetwork(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    input_ids = torch.randint(0, 64, (2, 10))
    labels = torch.randint(0, 64, (2, 10))
    before = model.blocks[0].state_dict()
    before_snapshot = {name: value.detach().clone() for name, value in before.items()}
    optimizer.zero_grad()
    _, loss = model(input_ids, labels=labels)
    loss.backward()
    optimizer.step()
    changed = any(
        not torch.equal(before_snapshot[name], value.detach())
        for name, value in model.blocks[0].state_dict().items()
    )
    assert changed, f"{component_id} did not receive a training update"

    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    buffer.seek(0)
    checkpoint = torch.load(buffer, weights_only=True)
    restored = GenericModularNetwork(config)
    restored.load_state_dict(checkpoint)
    model.eval()
    restored.eval()
    with torch.no_grad():
        assert torch.allclose(model(input_ids), restored(input_ids), atol=1e-6)


def test_catalog_backbone_rejects_incompatible_contract() -> None:
    config = {
        "architecture_family": "decoder_only",
        "vocab_size": 64,
        "d_model": 32,
        "n_layers": 1,
        "layers_config": [{"component_id": "conv1d"}],
    }
    with pytest.raises(ValueError, match="contract is"):
        GenericModularNetwork(config)


def test_catalog_backbone_rejects_mismatched_width() -> None:
    config = {
        "architecture_family": "decoder_only",
        "vocab_size": 64,
        "d_model": 32,
        "n_layers": 1,
        "layers_config": [
            {"component_id": "gpt_block", "component_config": {"d_model": 64}}
        ],
    }
    with pytest.raises(ValueError, match="d_model=64"):
        GenericModularNetwork(config)
