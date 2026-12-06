"""HTTP contract tests: /validate and /estimate must see the canvas, not just global config."""

from __future__ import annotations

from aiohttp.test_utils import AioHTTPTestCase

from src.dashboard.server import create_app
from src.networks.estimator import ParameterCalculator


BASE = {
    "name": "API Canvas",
    "vocab_size": 128,
    "d_model": 32,
    "n_layers": 1,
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


def _node(node_id: str, component_id: str, config: dict, level: str = "layer") -> dict:
    return {"id": node_id, "componentId": component_id, "componentLevel": level, "config": config}


class TestStudioCanvasAPI(AioHTTPTestCase):
    async def get_application(self):
        return create_app()

    async def test_validate_uses_canvas_blocks(self):
        payload = dict(BASE)
        payload["layers"] = [_node("n1", "transformer_block", {"d_model": 32, "d_ff": 64}, "architecture")]
        resp = await self.client.post("/api/networks/validate", json=payload)
        assert resp.status == 200
        data = await resp.json()
        assert data["valid"] is True, data.get("issues")
        assert data["deployable_block_count"] == 1
        assert data["warnings"] == []

    async def test_validate_flags_nodes_that_will_not_train(self):
        payload = dict(BASE)
        payload["layers"] = [
            _node("n1", "token_embedding", {"d_model": 32}),
            _node("n2", "transformer_block", {"d_model": 32, "d_ff": 64}, "architecture"),
            _node("n3", "lm_head", {"d_model": 32, "vocab_size": 128}),
        ]
        resp = await self.client.post("/api/networks/validate", json=payload)
        data = await resp.json()
        assert resp.status == 200
        assert data["valid"] is True
        assert data["deployable_block_count"] == 1
        assert len(data["warnings"]) == 2
        assert {node["component_id"] for node in data["unsupported_nodes"]} == {
            "token_embedding",
            "lm_head",
        }

    async def test_validate_rejects_canvas_without_deployable_blocks(self):
        payload = dict(BASE)
        payload["layers"] = [_node("n1", "rmsnorm", {"d_model": 32})]
        resp = await self.client.post("/api/networks/validate", json=payload)
        data = await resp.json()
        assert resp.status == 200
        assert data["valid"] is False
        assert data["deployable_block_count"] == 0
        assert any("backbone block" in issue for issue in data["issues"])

    async def test_validate_accepts_residual_blocks_from_the_canvas(self):
        payload = dict(BASE)
        block = dict(_node("n1", "identity_norm", {"d_model": 32}))
        block["residual"] = True
        block["residualScale"] = 0.25
        stage = dict(_node("n1:stage:0", "rmsnorm", {"d_model": 32}))
        stage["parentId"] = "n1"
        stage["parentOrder"] = 0
        payload["layers"] = [block, stage]
        resp = await self.client.post("/api/networks/validate", json=payload)
        data = await resp.json()
        assert resp.status == 200
        assert data["valid"] is True, data.get("issues")
        assert data["deployable_block_count"] == 1
        assert data["unsupported_nodes"] == []

    async def test_estimate_counts_canvas_blocks(self):
        payload = {
            "config": dict(BASE, layers=[_node("n1", "transformer_block", {"d_model": 32, "d_ff": 64}, "architecture")]),
            "micro_batch_size": 2,
            "seq_len": 16,
        }
        resp = await self.client.post("/api/networks/estimate", json=payload)
        data = await resp.json()
        assert resp.status == 200
        merged = dict(BASE)
        merged["layers_config"] = [
            {"component_id": "transformer_block", "component_config": {"d_model": 32, "d_ff": 64}}
        ]
        expected = ParameterCalculator.calculate(merged)["total_parameters"]
        assert data["parameters"]["total_params"] == expected
        assert data["deployable_block_count"] == 1

    async def test_validate_accepts_a_composed_block(self):
        payload = dict(BASE)
        payload["layers"] = [
            {"id": "blk", "componentId": "standard_ffn", "componentLevel": "module", "config": {"d_model": 32}},
            {
                "id": "s1",
                "componentId": "rmsnorm",
                "componentLevel": "layer",
                "config": {"d_model": 32},
                "parentId": "blk",
                "parentOrder": 0,
            },
            {
                "id": "s2",
                "componentId": "dropout",
                "componentLevel": "layer",
                "config": {"p": 0.0},
                "parentId": "blk",
                "parentOrder": 1,
            },
        ]
        resp = await self.client.post("/api/networks/validate", json=payload)
        data = await resp.json()
        assert resp.status == 200
        assert data["valid"] is True, data["issues"]
        assert data["deployable_block_count"] == 1
        assert data["warnings"] == []

    async def test_validate_reports_an_incompatible_stage(self):
        payload = dict(BASE)
        payload["layers"] = [
            {"id": "blk", "componentId": "standard_ffn", "componentLevel": "module", "config": {"d_model": 32}},
            {
                "id": "s1",
                "componentId": "lm_head",
                "componentLevel": "layer",
                "config": {"d_model": 32, "vocab_size": 128},
                "parentId": "blk",
            },
        ]
        resp = await self.client.post("/api/networks/validate", json=payload)
        data = await resp.json()
        assert resp.status == 200
        assert [node["reason"] for node in data["unsupported_nodes"]] == [
            "incompatible_stage_contract"
        ]

    async def test_estimate_counts_a_composed_block(self):
        layers = [
            {"id": "blk", "componentId": "standard_ffn", "componentLevel": "module", "config": {"d_model": 32}},
            {
                "id": "s1",
                "componentId": "rmsnorm",
                "componentLevel": "layer",
                "config": {},
                "parentId": "blk",
            },
        ]
        payload = {"config": dict(BASE, layers=layers), "micro_batch_size": 2, "seq_len": 16}
        resp = await self.client.post("/api/networks/estimate", json=payload)
        data = await resp.json()
        assert resp.status == 200
        merged = dict(BASE)
        merged["layers_config"] = [
            {
                "component_id": "standard_ffn",
                "component_config": {"d_model": 32},
                "components": [{"id": "rmsnorm", "config": {}}],
            }
        ]
        expected = ParameterCalculator.calculate(merged)["total_parameters"]
        assert data["parameters"]["total_params"] == expected
        assert data["unsupported_nodes"] == []
