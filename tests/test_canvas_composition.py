"""
Composition tests: primitives attached to a block must reach the trained model.

Before composed blocks existed, every node that was not a self-contained
[B, S, D] block was dropped when a canvas was saved, so 86 of the 103 library
entries could be inspected but never executed. These tests cover the whole
chain for attached stages: canvas -> layers_config -> validation -> estimator ->
PyTorch module -> forward/backward.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import torch

from src.networks.estimator import ParameterCalculator
from src.networks.factory import GenericModularNetwork
from src.networks.registry import NetworkRegistry, canvas_unused_nodes, layers_config_from_canvas


BASE_CONFIG = {
    "name": "Canvas Composition",
    "vocab_size": 128,
    "d_model": 32,
    "n_layers": 1,
    "n_q": 4,
    "n_kv": 4,
    "d_ff": 64,
    "max_seq_len": 16,
    "pos_encoding": "rope",
    "norm_type": "rmsnorm",
    "tie_word_embeddings": True,
    "architecture_family": "decoder_only",
    "supported_tasks": ["causal_lm"],
    "output_head": {"type": "lm_head"},
}


def _node(
    node_id: str,
    component_id: str,
    config: dict | None = None,
    *,
    level: str = "architecture",
    parent: str | None = None,
    order: int | None = None,
) -> dict:
    data = {
        "componentId": component_id,
        "componentLevel": level,
        "config": dict(config or {}),
    }
    if parent is not None:
        data["parentId"] = parent
        if order is not None:
            data["parentOrder"] = order
    return {"id": node_id, "data": data}


def _chain(*node_ids: str) -> list[dict]:
    return [
        {"id": f"e{i}", "source": node_ids[i], "target": node_ids[i + 1]}
        for i in range(len(node_ids) - 1)
    ]


@pytest.fixture()
def registry(tmp_path: Path) -> NetworkRegistry:
    return NetworkRegistry(tmp_path / "registry")


class TestCanvasComposition:
    def test_attached_stages_become_block_components(self):
        layers = [
            _node("blk", "standard_ffn", {"d_model": 32}, level="module"),
            _node("s1", "rmsnorm", {"d_model": 32}, level="layer", parent="blk", order=0),
            _node("s2", "dropout", {"p": 0.0}, level="layer", parent="blk", order=1),
        ]
        config = layers_config_from_canvas(layers, [], 1)
        assert len(config) == 1
        stages = config[0]["components"]
        assert [stage["id"] for stage in stages] == ["rmsnorm", "dropout"]
        # The block keeps its own component, which runs after the stages.
        assert config[0]["component_id"] == "standard_ffn"

    def test_attached_stages_are_not_reported_as_unused(self):
        layers = [
            _node("blk", "multi_head_attention", {"d_model": 32}, level="layer"),
            _node("s1", "rmsnorm", {"d_model": 32}, level="layer", parent="blk"),
        ]
        # multi_head_attention is a primitive, but it hosts a stage, so the pair
        # is a block and nothing is dropped.
        assert canvas_unused_nodes(layers, [], 1) == []
        config = layers_config_from_canvas(layers, [], 1)
        assert [stage["id"] for stage in config[0]["components"]] == ["rmsnorm"]
        assert config[0]["component_id"] == "multi_head_attention"

    def test_stage_attached_to_a_missing_block_is_an_orphan(self):
        layers = [
            _node("blk", "standard_ffn", {"d_model": 32}, level="module"),
            _node("s1", "dropout", {"p": 0.0}, level="layer", parent="ghost"),
        ]
        rejected = canvas_unused_nodes(layers, [], 1)
        assert [item["reason"] for item in rejected] == ["orphan_stage"]
        assert rejected[0]["node_id"] == "s1"

    def test_host_whose_own_component_cannot_compose_is_reported(self):
        layers = [
            _node("blk", "sequence_pooling", {"d_model": 32}, level="layer"),
            _node("s1", "rmsnorm", {"d_model": 32}, level="layer", parent="blk"),
        ]
        rejected = canvas_unused_nodes(layers, [], 1)
        assert [item["reason"] for item in rejected] == ["host_component_not_composable"]
        config = layers_config_from_canvas(layers, [], 1)
        assert [stage["id"] for stage in config[0]["components"]] == ["rmsnorm"]
        assert "component_id" not in config[0]

    def test_incompatible_stage_is_reported(self):
        layers = [
            _node("blk", "standard_ffn", {"d_model": 32}, level="module"),
            _node("s1", "lm_head", {"d_model": 32, "vocab_size": 128}, level="layer", parent="blk"),
        ]
        rejected = canvas_unused_nodes(layers, [], 1)
        assert [item["reason"] for item in rejected] == ["incompatible_stage_contract"]

    def test_saved_composed_network_builds_and_trains(self, registry: NetworkRegistry):
        payload = dict(BASE_CONFIG)
        payload["id"] = "composed_canvas"
        payload["layers"] = [
            _node("blk", "identity_norm", {"d_model": 32}, level="layer"),
            _node("s1", "rmsnorm", {"d_model": 32}, level="layer", parent="blk", order=0),
            _node("s2", "multi_head_attention", {"d_model": 32}, level="layer", parent="blk", order=1),
        ]
        payload["edges"] = []
        saved = registry.save_network("composed_canvas", payload)
        assert saved["deployable_block_count"] == 1
        assert "unsupported_nodes" not in saved

        reloaded = registry.get_network("composed_canvas")
        model = GenericModularNetwork(reloaded)
        ids = torch.randint(0, BASE_CONFIG["vocab_size"], (2, 8))
        logits, loss = model(ids, labels=ids)
        assert logits.shape == (2, 8, BASE_CONFIG["vocab_size"])
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is not None for p in model.parameters() if p.requires_grad)

        estimated = ParameterCalculator.calculate(reloaded)["total_parameters"]
        built = sum(p.numel() for p in model.parameters())
        assert estimated == built

    def test_residual_option_is_saved_with_the_block(self):
        layers = [
            {
                **_node("blk", "identity_norm", {"d_model": 32}, level="layer"),
                "data": {
                    **_node("blk", "identity_norm", {"d_model": 32}, level="layer")["data"],
                    "residual": True,
                    "residualScale": 0.5,
                },
            },
            _node("s1", "rmsnorm", {"d_model": 32}, level="layer", parent="blk", order=0),
        ]
        config = layers_config_from_canvas(layers, [], 1)
        assert config[0]["residual"] is True
        assert config[0]["residual_scale"] == 0.5

        off = layers_config_from_canvas(
            [
                _node("blk", "identity_norm", {"d_model": 32}, level="layer"),
                _node("s1", "rmsnorm", {"d_model": 32}, level="layer", parent="blk", order=0),
            ],
            [],
            1,
        )
        assert "residual" not in off[0]
        assert "residual_scale" not in off[0]

    def test_residual_scale_changes_what_the_block_computes(self, registry: NetworkRegistry):
        payload = dict(BASE_CONFIG)
        payload["id"] = "residual_canvas"
        block = _node("blk", "identity_norm", {"d_model": 32}, level="layer")
        block["data"]["residual"] = True
        block["data"]["residualScale"] = 0.5
        payload["layers"] = [
            block,
            _node("s1", "rmsnorm", {"d_model": 32}, level="layer", parent="blk", order=0),
        ]
        payload["edges"] = []
        registry.save_network("residual_canvas", payload)

        reloaded = registry.get_network("residual_canvas")
        model = GenericModularNetwork(reloaded).eval()
        composed = model.blocks[0]
        assert composed.residual is True
        assert composed.residual_scale == 0.5

        ids = torch.randint(0, BASE_CONFIG["vocab_size"], (1, 6))
        with torch.no_grad():
            scaled = model(ids, labels=None)[0]
            composed.residual_scale = 1.0
            unscaled = model(ids, labels=None)[0]
        assert not torch.allclose(scaled, unscaled)

