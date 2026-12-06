"""HTTP contract tests for the Network Studio component catalog."""

from __future__ import annotations

from aiohttp.test_utils import AioHTTPTestCase

from src.dashboard.server import create_app
from src.networks.component_catalog import (
    catalog_snapshot,
    component_parameter_count,
)


class TestComponentCatalogAPI(AioHTTPTestCase):
    async def get_application(self):
        return create_app()

    async def test_catalog_is_registry_backed_and_complete(self):
        resp = await self.client.get("/api/networks/components")
        assert resp.status == 200
        data = await resp.json()
        snapshot = catalog_snapshot()
        assert data["version"] == snapshot["version"]
        assert data["counts"] == snapshot["counts"]
        assert len(data["components"]) == data["counts"]["total"]
        assert [category["id"] for category in data["categories"]] == [
            item["id"] for item in snapshot["categories"]
        ]
        ids = [item["id"] for item in data["components"]]
        assert len(ids) == len(set(ids))
        assert data["levels"] == snapshot["levels"]
        assert data["unavailable"] == snapshot["unavailable"]
        assert any(item["id"] == "mamba_selective_ssm" for item in data["unavailable"])

    async def test_level_and_category_filters(self):
        resp = await self.client.get("/api/networks/components?level=architecture")
        assert resp.status == 200
        data = await resp.json()
        assert data["components"]
        assert all(item["level"] == "architecture" for item in data["components"])
        assert data["counts"]["total"] == len(data["components"])
        assert data["counts"]["layer"] == 0

        resp = await self.client.get("/api/networks/components?category=attention")
        assert resp.status == 200
        data = await resp.json()
        assert data["components"]
        assert all(item["category"] == "attention" for item in data["components"])

    async def test_search_is_case_insensitive_across_metadata(self):
        resp = await self.client.get("/api/networks/components?search=RMS")
        assert resp.status == 200
        data = await resp.json()
        ids = {item["id"] for item in data["components"]}
        assert "rmsnorm" in ids
        assert data["counts"]["total"] == len(data["components"])

    async def test_legacy_lookup_preserves_saved_architecture_types(self):
        for legacy, expected in (
            ("MultiHeadAttention", "multi_head_attention"),
            ("GQAAttention", "grouped_query_attention"),
            ("SwiGLU", "gated_ffn"),
            ("RMSNorm", "rmsnorm"),
            ("Conv1D", "conv1d"),
        ):
            resp = await self.client.get("/api/networks/components", params={"legacy": legacy})
            assert resp.status == 200, legacy
            entry = await resp.json()
            assert entry["id"] == expected

    async def test_component_detail_and_unknown_id(self):
        resp = await self.client.get("/api/networks/components/gpt_block")
        assert resp.status == 200
        entry = await resp.json()
        assert entry["id"] == "gpt_block"
        assert entry["level"] == "architecture"
        assert entry["children"]
        assert entry["config_schema"]

        resp = await self.client.get("/api/networks/components/does_not_exist")
        assert resp.status == 404
        error = await resp.json()
        assert "does_not_exist" in error["error"]

    async def test_preview_returns_exact_count_and_breakdown(self):
        config = {"d_model": 32, "n_heads": 4, "n_kv_heads": 2, "d_ff": 64}
        resp = await self.client.post(
            "/api/networks/components/preview",
            json={"component_id": "gpt_block", "config": config},
        )
        assert resp.status == 200
        data = await resp.json()
        assert data["valid"] is True
        assert data["errors"] == []
        assert data["normalized_config"]["d_model"] == 32
        assert data["parameter_count"] == component_parameter_count("gpt_block", config)
        assert data["parameter_count"] == sum(data["parameter_breakdown"].values())
        assert data["children"]
        assert data["input_contract"] == "[B, S, D]"

    async def test_preview_reports_invalid_config_without_allocating(self):
        resp = await self.client.post(
            "/api/networks/components/preview",
            json={
                "component_id": "grouped_query_attention",
                "config": {"d_model": 10, "n_heads": 3, "n_kv_heads": 2},
            },
        )
        assert resp.status == 200
        data = await resp.json()
        assert data["valid"] is False
        assert data["parameter_count"] == 0
        assert data["parameter_breakdown"] == {}
        assert any("divisible" in error for error in data["errors"])

    async def test_preview_validates_request_shape(self):
        resp = await self.client.post(
            "/api/networks/components/preview",
            json={"component_id": "gpt_block", "config": []},
        )
        assert resp.status == 400

        resp = await self.client.post(
            "/api/networks/components/preview",
            json={"config": {}},
        )
        assert resp.status == 400

        resp = await self.client.post(
            "/api/networks/components/preview",
            json={"component_id": "not_a_component", "config": {}},
        )
        assert resp.status == 404
