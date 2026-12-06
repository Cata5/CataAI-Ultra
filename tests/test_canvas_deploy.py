"""
Integration tests: Architecture Block canvas -> executable model -> training.

These cover the chain that used to be missing: Network Studio persisted only
the drawing (`nodes`/`edges`) plus stage nodes, so deploying a canvas trained
the default homogeneous transformer regardless of the blocks placed. The
registry now derives `layers_config` from Architecture Block nodes, the
estimator counts catalog blocks by instantiating them, and the factory builds
the resulting heterogeneous backbone.
"""

from __future__ import annotations

import copy
import tempfile
from pathlib import Path

import pytest
import torch

from src.networks import component_catalog as catalog
from src.networks.estimator import ParameterCalculator
from src.networks.factory import ModelFactory
from src.networks.registry import NetworkRegistry, layers_config_from_canvas


BASE_CONFIG = {
    "name": "Canvas Deploy",
    "vocab_size": 128,
    "d_model": 32,
    "n_layers": 2,
    "n_q": 2,
    "n_kv": 2,
    "d_ff": 64,
    "max_seq_len": 16,
    "pos_encoding": "rope",
    "norm_type": "rmsnorm",
    "tie_word_embeddings": True,
    "architecture_family": "decoder_only",
    "supported_tasks": ["causal_lm"],
    "output_head": {"type": "lm_head"},
}


def _node(node_id: str, component_id: str, config: dict, level: str = "architecture") -> dict:
    return {
        "id": node_id,
        "data": {
            "componentId": component_id,
            "componentLevel": level,
            "config": config,
        },
    }


def _chain(*node_ids: str) -> list[dict]:
    return [
        {"id": f"e{i}", "source": node_ids[i], "target": node_ids[i + 1]}
        for i in range(len(node_ids) - 1)
    ]


@pytest.fixture()
def registry(tmp_path: Path) -> NetworkRegistry:
    return NetworkRegistry(tmp_path / "registry")


class TestCanvasSynthesis:
    def test_stage_nodes_do_not_create_layers_config(self):
        layers = [
            _node("n1", "token_embedding", {"d_model": 32}, level="layer"),
            _node("n2", "grouped_query_attention", {"d_model": 32}, level="layer"),
            _node("n3", "lm_head", {"d_model": 32, "vocab_size": 128}, level="layer"),
        ]
        assert layers_config_from_canvas(layers, _chain("n1", "n2", "n3"), 2) == []

    def test_architecture_nodes_follow_wired_order(self):
        layers = [
            _node("b", "moe_block", {"d_model": 32, "d_ff": 64}),
            _node("a", "transformer_block", {"d_model": 32, "d_ff": 64}),
        ]
        # Edges, not list order, define the pipeline: a -> b.
        synth = layers_config_from_canvas(layers, _chain("a", "b"), 2)
        assert [item["component_id"] for item in synth] == ["transformer_block", "moe_block"]

    def test_blocks_are_cycled_to_layer_count(self):
        layers = [_node("a", "transformer_block", {"d_model": 32, "d_ff": 64})]
        synth = layers_config_from_canvas(layers, [], 5)
        assert len(synth) == 5
        assert all(item["component_id"] == "transformer_block" for item in synth)

    def test_save_derives_layers_config(self, registry: NetworkRegistry):
        payload = dict(BASE_CONFIG)
        payload["layers"] = [
            _node("n1", "transformer_block", {"d_model": 32, "d_ff": 64}),
            _node("n2", "llama_block", {"d_model": 32, "d_ff": 64}),
        ]
        payload["edges"] = _chain("n1", "n2")
        saved = registry.save_network("canvas_net", payload)
        assert [item["component_id"] for item in saved["layers_config"]] == [
            "transformer_block",
            "llama_block",
        ]
        reloaded = registry.get_network("canvas_net")
        assert reloaded is not None
        assert len(reloaded["layers_config"]) == 2

    def test_save_rejects_non_sequence_contract(self, registry: NetworkRegistry):
        # `lm_head` maps [B, S, D] -> [B, S, V]; it cannot be a backbone layer.
        payload = dict(BASE_CONFIG)
        payload["layers_config"] = [{"component_id": "lm_head", "component_config": {"d_model": 32, "vocab_size": 128}}]
        with pytest.raises(ValueError, match=r"backbone block must map \[B, S, D\]"):
            registry.save_network("bad_net", payload)

    def test_save_rejects_2d_conv_backbone(self, registry: NetworkRegistry):
        payload = dict(BASE_CONFIG)
        payload["layers_config"] = [{"component_id": "conv2d"}]
        with pytest.raises(ValueError, match="backbone block must map"):
            registry.save_network("bad_net2d", payload)

    def test_module_level_block_is_deployable(self, registry: NetworkRegistry):
        payload = dict(BASE_CONFIG)
        payload["layers_config"] = [
            {"component_id": "mixture_of_experts", "component_config": {"d_model": 32, "d_ff": 64}}
        ]
        saved = registry.save_network("moe_module_net", payload)
        assert saved["layers_config"][0]["component_id"] == "mixture_of_experts"

    def test_save_rejects_unknown_component(self, registry: NetworkRegistry):
        payload = dict(BASE_CONFIG)
        payload["layers_config"] = [{"component_id": "does_not_exist"}]
        with pytest.raises(ValueError, match="unknown component"):
            registry.save_network("bad_net2", payload)


@pytest.mark.parametrize(
    "component_id",
    [
        "transformer_block",
        "gpt_block",
        "llama_block",
        "encoder_block",
        "moe_block",
        "convolutional_block",
        "recurrent_block",
        "ssm_block",
    ],
)
def test_canvas_block_trains_end_to_end(tmp_path: Path, component_id: str):
    """Save from canvas, rebuild, train, checkpoint, and match the estimate."""
    registry = NetworkRegistry(tmp_path / "registry")
    entry = catalog.get_component(component_id)
    schema_keys = {field["key"] for field in entry["config_schema"]}
    node_config = {"d_model": 32}
    for key, value in {
        "d_ff": 64,
        "hidden_size": 32,
        "n_heads": 2,
        "n_kv_heads": 2,
        "max_seq_len": 16,
    }.items():
        if key in schema_keys:
            node_config[key] = value
    payload = copy.deepcopy(BASE_CONFIG)
    payload["layers"] = [_node("only", component_id, node_config)]
    saved = registry.save_network(f"net_{component_id}", payload)
    assert saved["layers_config"], "canvas save must produce executable layers_config"

    model = ModelFactory.create(saved)
    expected = catalog.build_component(component_id, node_config)
    assert [type(block) for block in model.blocks] == [type(expected)] * 2

    # Step 1: forward + loss + backward + optimizer step.
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    tokens = torch.randint(0, 128, (2, 8))
    optimizer.zero_grad()
    _, loss = model(tokens, tokens.clone())
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss)

    # Step 2: checkpoint round-trip produces identical logits.
    state = copy.deepcopy(model.state_dict())
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "ckpt.pt"
        torch.save(state, path)
        restored = ModelFactory.create(saved)
        restored.load_state_dict(torch.load(path))
    model.eval()
    restored.eval()
    with torch.no_grad():
        assert torch.allclose(model(tokens), restored(tokens), atol=1e-6)

    # Step 3: the Studio's parameter count matches the instantiated weights.
    estimate = ParameterCalculator.calculate(saved)["total_parameters"]
    actual = sum(parameter.numel() for parameter in model.parameters())
    assert estimate == actual


class TestCanvasReporting:
    """A canvas node that cannot become a backbone block must never disappear silently."""

    def test_save_reports_ignored_stage_nodes(self, registry: NetworkRegistry):
        payload = copy.deepcopy(BASE_CONFIG)
        payload.update({"id": "canvas_stage_nodes", "name": "Canvas With Stage Nodes", "n_layers": 1})
        payload["layers"] = [
            _node("n1", "token_embedding", {"d_model": 32}, level="layer"),
            _node("n2", "transformer_block", {"d_model": 32, "d_ff": 64}),
            _node("n3", "lm_head", {"d_model": 32, "vocab_size": 128}, level="layer"),
        ]
        payload["edges"] = _chain("n1", "n2", "n3")
        saved = registry.save_network(payload["id"], payload)
        assert [block["component_id"] for block in saved["layers_config"]] == ["transformer_block"]
        assert saved["deployable_block_count"] == 1
        reported = {node["component_id"]: node["reason"] for node in saved["unsupported_nodes"]}
        assert set(reported) == {"token_embedding", "lm_head"}
        assert all(reason in ("primitive_layer", "incompatible_contract") for reason in reported.values())
        assert all(node["message"] for node in saved["unsupported_nodes"])

    def test_primitive_only_canvas_reports_zero_blocks(self, registry: NetworkRegistry):
        payload = copy.deepcopy(BASE_CONFIG)
        payload.update({"id": "canvas_primitives_only", "name": "Primitives Only", "n_layers": 1})
        payload["layers"] = [
            _node("n1", "rmsnorm", {"d_model": 32}, level="layer"),
            _node("n2", "swiglu_ffn", {"d_model": 32, "d_ff": 64}, level="layer"),
        ]
        payload["edges"] = _chain("n1", "n2")
        saved = registry.save_network(payload["id"], payload)
        assert saved["deployable_block_count"] == 0
        assert not saved.get("layers_config")
        assert len(saved["unsupported_nodes"]) == 2

    def test_blocks_beyond_layer_count_are_reported(self, registry: NetworkRegistry):
        payload = copy.deepcopy(BASE_CONFIG)
        payload.update({"id": "canvas_truncated", "name": "Truncated Canvas", "n_layers": 1})
        payload["layers"] = [
            _node("a", "transformer_block", {"d_model": 32, "d_ff": 64}),
            _node("b", "moe_block", {"d_model": 32, "d_ff": 64}),
        ]
        payload["edges"] = _chain("a", "b")
        saved = registry.save_network(payload["id"], payload)
        assert [block["component_id"] for block in saved["layers_config"]] == ["transformer_block"]
        assert saved["unsupported_nodes"][0]["component_id"] == "moe_block"
        assert saved["unsupported_nodes"][0]["reason"] == "truncated_by_layer_count"


class TestEstimatorBuilderParity:
    """The number shown in the Studio must equal the number of built parameters."""

    @pytest.mark.parametrize(
        "layers_config, d_ff",
        [
            ([{"component_id": "transformer_block", "component_config": {}}] * 2, 64),
            ([{"component_id": "llama_block", "component_config": {}}], 128),
            ([{"component_id": "mixture_of_experts", "component_config": {}}], 64),
            ([{"component_id": "transformer_block", "component_config": {"d_ff": 96}}], None),
        ],
    )
    def test_estimated_parameters_match_built_model(self, layers_config, d_ff):
        cfg = copy.deepcopy(BASE_CONFIG)
        cfg["n_layers"] = len(layers_config)
        cfg["layers_config"] = copy.deepcopy(layers_config)
        if d_ff is None:
            cfg.pop("d_ff", None)
        else:
            cfg["d_ff"] = d_ff
        estimated = ParameterCalculator.calculate(cfg)["total_parameters"]
        model = ModelFactory.create(cfg)
        actual = sum(parameter.numel() for parameter in model.parameters())
        assert estimated == actual