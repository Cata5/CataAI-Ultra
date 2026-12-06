"""HTTP contract tests for the Academy explainer endpoints."""

from __future__ import annotations

from unittest import mock

import torch
from aiohttp.test_utils import AioHTTPTestCase

import src.dashboard.server as server_module
from src.dashboard.server import create_app
from src.eval.inference import InferenceEngine
from src.model.architecture import CausalLM, ModelConfig


def tiny_engine() -> InferenceEngine:
    config = ModelConfig()
    config.n_layers = 2
    config.d_model = 64
    config.n_q = 4
    config.n_kv = 1
    config.d_h = 16
    config.d_ff = 128
    config.vocab_size = 12288
    torch.manual_seed(0)
    return InferenceEngine(model=CausalLM(config), device=torch.device("cpu"))


class TestExplainerAPI(AioHTTPTestCase):
    async def get_application(self):
        engine = tiny_engine()
        self.patcher = mock.patch.object(
            server_module, "get_inference_engine", lambda force_cpu=False: engine
        )
        self.patcher.start()
        return create_app()

    async def tearDownAsync(self):
        self.patcher.stop()
        await super().tearDownAsync()

    async def test_catalog_lists_architectures_checkpoints_and_the_bundled_tokenizer(self):
        resp = await self.client.get("/api/explainer/catalog")
        assert resp.status == 200
        data = await resp.json()
        assert data["tokenizer"]["vocab_size"] == 12288
        assert isinstance(data["architectures"], list) and data["architectures"]
        assert {"id", "name", "d_model"} <= set(data["architectures"][0])
        assert isinstance(data["checkpoints"], list)
        assert data["default_model"]["source"] == "default"

    async def test_forward_returns_a_real_verified_forward_pass(self):
        resp = await self.client.post(
            "/api/explainer/forward",
            json={
                "prompt": "Data visualization empowers users",
                "max_tokens": 6,
                "vector_dims": 16,
                "layer_index": 1,
                "head_index": 2,
            },
        )
        assert resp.status == 200, await resp.text()
        data = await resp.json()
        assert data["layer"]["verification"]["ok"] is True
        assert data["tokens"]["count"] == len(data["tokenizer"]["token_text"])
        assert data["tokens"]["count"] <= 6
        assert len(data["logits"]) == 12288
        assert data["layer"]["attention"]["kind"] == "mqa"
        assert data["source"]["weights"].startswith("default model")
        assert data["data_source"] == "live-weights"
        assert data["device"] == "cpu"

    async def test_forward_requires_a_prompt(self):
        resp = await self.client.post("/api/explainer/forward", json={"prompt": "   "})
        assert resp.status == 400
        assert "prompt" in (await resp.json())["error"]

    async def test_forward_reports_unknown_networks_instead_of_falling_back(self):
        resp = await self.client.post(
            "/api/explainer/forward",
            json={"prompt": "hello", "network_id": "no_such_network"},
        )
        assert resp.status == 400
        assert "no_such_network" in (await resp.json())["error"]

    async def test_forward_clamps_token_budget(self):
        resp = await self.client.post(
            "/api/explainer/forward",
            json={"prompt": " ".join(["visualisation"] * 200), "max_tokens": 500},
        )
        assert resp.status == 200
        data = await resp.json()
        assert data["tokens"]["count"] <= 64
        assert data["source"]["truncated"] is True

    async def test_vocabulary_endpoint_decodes_every_id_once(self):
        engine = server_module.get_inference_engine()
        vocab_size = int(engine.tokenizer.vocab_size)
        resp = await self.client.get("/api/explainer/vocabulary")
        assert resp.status == 200
        data = await resp.json()
        assert data["totals"] == vocab_size
        assert len(data["tokens"]) == vocab_size
        assert data["tokens"][0] == "<|bos|>" and data["tokens"][1] == "<|eos|>"
        assert all(isinstance(token, str) for token in data["tokens"][:64])
        again = await self.client.get("/api/explainer/vocabulary")
        assert (await again.json())["tokens"] == data["tokens"]

    async def test_architecture_mode_describes_the_stack_without_a_prompt(self):
        resp = await self.client.post("/api/explainer/architecture", json={})
        assert resp.status == 200
        data = await resp.json()
        assert data["model"]["n_layers"] == 2
        assert data["model"]["n_heads"] == 4 and data["model"]["n_kv_heads"] == 1
        assert len(data["model"]["blocks"]) == 2
        assert data["model"]["blocks"][0]["parameters"] > 0
