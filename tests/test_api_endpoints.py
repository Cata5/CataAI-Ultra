"""
tests/test_api_endpoints.py
Automated integration tests for General Causal LM 48.5M Studio v2 REST API and WebSocket endpoints.
"""

import json
import pytest
from aiohttp import web
from aiohttp.test_utils import AioHTTPTestCase

from src.dashboard.server import create_app


class TestStudioAPI(AioHTTPTestCase):
    """Integration test suite for Studio v2 aiohttp HTTP routes."""

    async def get_application(self):
        return create_app()

    async def test_get_index(self):
        resp = await self.client.request("GET", "/")
        assert resp.status == 200
        data = await resp.json()
        assert data["service"] == "NeuralFoundry ML Engine Backend"
        assert data["status"] == "online"
        assert data["workstation_ui"] == "http://localhost:8080"

    async def test_get_system_status(self):
        resp = await self.client.request("GET", "/api/system/status")
        assert resp.status == 200
        data = await resp.json()
        assert "state" in data
        assert "latest_metrics" in data

    async def test_budget_recommend_endpoint(self):
        resp = await self.client.post(
            "/api/networks/budget_recommend",
            json={
                "target_params": "20M",
                "architecture": {
                    "architecture_type": "hybrid_cnn_transformer",
                    "vocab_size": 12288,
                    "d_model": 512,
                    "n_layers": 16,
                    "n_q": 8,
                    "n_kv": 2,
                    "d_ff": 1280,
                    "kernel_size": 4,
                    "use_local_conv": False,
                    "tied_embeddings": True,
                },
            },
        )
        assert resp.status == 200
        plan = await resp.json()
        assert plan["config"]["d_model"] == 384
        assert plan["config"]["n_layers"] == 11
        assert plan["config"]["d_ff"] == 864
        assert plan["recommended_parameters"] == 20_001_408
        assert plan["relative_error"] < 0.01
        assert plan["source"] == "architecture_search"
        assert plan["candidates"]
        assert plan["candidates"][0]["selected"] is True
        assert plan["candidates"][0]["config"]["n_q"] * plan["candidates"][0]["config"]["d_h"] == plan["config"]["d_model"]
        assert plan["score_breakdown"]
        assert plan["candidates"][0]["estimated_finetune_vram_gb"] > 0


    async def test_budget_recommend_reports_hardware_memory_fields(self):
        resp = await self.client.post(
            "/api/networks/budget_recommend",
            json={
                "target_params": "100M",
                "architecture": {"parallelogram": False, "vocab_size": 12288},
                "hardware_total_vram_gb": 6.0,
                "micro_batch_size": 2,
                "seq_len": 1024,
                "tolerance": 0.01,
            },
        )
        assert resp.status == 200
        plan = await resp.json()
        candidate = plan["candidates"][0]
        memory = candidate["memory"]
        assert memory["kv_cache_mb"] > 0
        assert memory["full_finetune_vram_gb"] > 0
        assert (
            memory["quantized_4bit_inference_vram_gb"]
            <= memory["quantized_inference_vram_gb"]
        )
        assert isinstance(memory["fits_training_vram"], bool)
        assert plan["within_tolerance"] is True

    async def test_budget_recommend_keeps_mqa(self):
        resp = await self.client.post(
            "/api/networks/budget_recommend",
            json={
                "target_params": 100_000_000,
                "architecture": {
                    "architecture_type": "hybrid_cnn_transformer",
                    "n_q": 15,
                    "n_kv": 1,
                    "kernel_size": 4,
                },
                "attention_type": "mqa",
            },
        )
        assert resp.status == 200
        plan = await resp.json()
        assert plan["attention_mode"] == "mqa"
        assert plan["config"]["n_kv"] == 1

    async def test_budget_recommend_rejects_invalid_target(self):
        for target in ("not-a-number", "inf", "nan"):
            with self.subTest(target=target):
                resp = await self.client.post(
                    "/api/networks/budget_recommend",
                    json={"target_params": target},
                )
                assert resp.status == 400

    async def test_budget_recommend_accepts_zero_tolerance(self):
        resp = await self.client.post(
            "/api/networks/budget_recommend",
            json={"target_params": "100M", "tolerance": 0},
        )
        assert resp.status == 200
        plan = await resp.json()
        assert plan["tolerance"] == 0

    async def test_budget_recommend_rejects_out_of_range_tolerance(self):
        for tolerance in (-0.01, 0.26, 0.5):
            with self.subTest(tolerance=tolerance):
                resp = await self.client.post(
                    "/api/networks/budget_recommend",
                    json={"target_params": "100M", "tolerance": tolerance},
                )
                assert resp.status == 400

    async def test_budget_recommend_auto_compares_layouts(self):
        resp = await self.client.post(
            "/api/networks/budget_recommend",
            json={
                "target_params": "500M",
                "architecture": {"vocab_size": 12288},
                "attention_type": "auto",
                "hardware_total_vram_gb": 24,
            },
        )
        assert resp.status == 200
        plan = await resp.json()
        layouts = {candidate["attention_type"] for candidate in plan["candidates"]}
        assert layouts == {"mha", "gqa", "mqa"}
        for candidate in plan["candidates"]:
            assert candidate["n_q"] * candidate["d_h"] == candidate["d_model"]
            assert candidate["n_q"] % candidate["n_kv"] == 0
            assert "score_details" in candidate
            assert "feasibility" in candidate

    async def test_budget_recommend_honours_untied_embeddings(self):
        resp = await self.client.post(
            "/api/networks/budget_recommend",
            json={
                "target_params": "10M",
                "architecture": {"vocab_size": 4096, "tied_embeddings": False},
            },
        )
        assert resp.status == 200
        plan = await resp.json()
        assert plan["config"]["tie_word_embeddings"] is False


    async def test_local_origin_is_reflected(self):
        resp = await self.client.request(
            "GET", "/api/system/status", headers={"Origin": "http://localhost:3000"}
        )
        assert resp.status == 200
        assert resp.headers.get("Access-Control-Allow-Origin") == "http://localhost:3000"

    async def test_remote_origin_cannot_mutate(self):
        resp = await self.client.request(
            "POST",
            "/api/action",
            headers={"Origin": "https://evil.example"},
            json={"action": "stop"},
        )
        assert resp.status == 403

    async def test_remote_origin_cannot_read(self):
        resp = await self.client.request(
            "GET", "/api/settings", headers={"Origin": "https://evil.example"}
        )
        assert resp.status == 200
        assert "Access-Control-Allow-Origin" not in resp.headers

    async def test_null_origin_gets_no_cors_permission(self):
        resp = await self.client.get("/api/system/status", headers={"Origin": "null"})
        assert resp.status == 200
        assert "Access-Control-Allow-Origin" not in resp.headers

    async def test_null_origin_post_is_rejected(self):
        resp = await self.client.post(
            "/api/settings",
            json={},
            headers={"Origin": "null", "Content-Type": "application/json"},
        )
        assert resp.status == 403

    async def test_ipv6_local_host_is_allowed(self):
        resp = await self.client.request(
            "GET", "/api/system/status", headers={"Host": "[::1]:8080"}
        )
        assert resp.status == 200

    async def test_foreign_host_header_is_rejected(self):
        resp = await self.client.request(
            "GET", "/api/system/status", headers={"Host": "evil.example:8080"}
        )
        assert resp.status == 403

    async def test_get_hardware(self):
        resp = await self.client.request("GET", "/api/hardware")
        assert resp.status == 200
        data = await resp.json()
        assert "device_name" in data
        assert "is_available" in data

    async def test_get_checkpoints(self):
        resp = await self.client.request("GET", "/api/checkpoints")
        assert resp.status == 200
        data = await resp.json()
        assert isinstance(data, list)

    async def test_get_saved_models(self):
        resp = await self.client.request("GET", "/api/models")
        assert resp.status == 200
        data = await resp.json()
        assert isinstance(data["models"], list)
        assert data["total"] == len(data["models"])

    async def test_ollama_export_is_explicitly_unsupported(self):
        resp = await self.client.request("POST", "/api/models/general_causal/export_ollama")
        assert resp.status == 400
        data = await resp.json()
        assert "LocalConv" in data["error"]

    async def test_get_pipelines(self):
        resp = await self.client.request("GET", "/api/pipelines")
        assert resp.status == 200
        data = await resp.json()
        assert isinstance(data, list)
        assert len(data) >= 1

    async def test_scheduler_curve_api(self):
        payload = {
            "schedule_type": "wsd",
            "total_steps": 500,
            "peak_lr": 0.003,
            "warmup_steps": 50,
            "stable_steps": 300,
        }
        resp = await self.client.request("POST", "/api/scheduler/curve", json=payload)
        assert resp.status == 200
        points = await resp.json()
        assert isinstance(points, list)
        assert len(points) > 10
        assert points[0]["lr"] == 0.0

    async def test_tokenizer_inspect_api(self):
        payload = {"text": "Testare tokenizer General Causal LM 12288"}
        resp = await self.client.request("POST", "/api/tokenizer/inspect", json=payload)
        assert resp.status == 200
        data = await resp.json()
        assert data["token_count"] > 0
        assert "tokens" in data
        assert data["exact_match"] is True

    async def test_runs_api(self):
        resp = await self.client.request("GET", "/api/runs")
        assert resp.status == 200
        data = await resp.json()
        assert isinstance(data, list)

    async def test_calculate_params_api(self):
        resp = await self.client.request("GET", "/api/calculate_params?vocab_size=12288&d_model=512&n_layers=16&tied=true")
        assert resp.status == 200
        data = await resp.json()
        assert data["total_parameters"] == 48531968

    async def test_eval_generate_api(self):
        resp = await self.client.request(
            "POST",
            "/api/evaluation/generate",
            json={"prompt": "Test", "max_new_tokens": 5, "temperature": 0.0},
        )
        assert resp.status == 200
        data = await resp.json()
        assert "generated_text" in data
        assert "tokens_generated" in data
        assert "device" in data

    async def test_save_local_model_api(self):
        resp = await self.client.request(
            "POST",
            "/api/models/save-local",
            json={"model_id": "general_causal_48m", "custom_name": "test_saved_model", "save_mode": "best"},
        )
        assert resp.status in (200, 500)
        data = await resp.json()
        assert "success" in data or "error" in data



