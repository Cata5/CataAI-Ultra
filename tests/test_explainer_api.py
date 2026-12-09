"""HTTP contract tests for the dedicated Academy GPT-2 Small explainer endpoints."""

from __future__ import annotations

from aiohttp.test_utils import AioHTTPTestCase

from src.academy.gpt2 import get_gpt2_runtime
from src.dashboard.server import create_app


class TestExplainerAPI(AioHTTPTestCase):
    async def get_application(self):
        return create_app()

    async def tearDownAsync(self):
        get_gpt2_runtime().unload_model()
        await super().tearDownAsync()

    async def test_catalog_returns_fixed_gpt2_small_config(self):
        resp = await self.client.get("/api/explainer/catalog")
        assert resp.status == 200
        data = await resp.json()
        assert data["tokenizer"]["vocab_size"] == 50257
        assert data["tokenizer"]["eos_token_id"] == 50256
        assert data["tokenizer"]["bos_token_id"] == 50256
        assert data["architectures"] == []
        assert data["checkpoints"] == []
        assert data["default_model"]["source"] == "pretrained"
        assert data["runtime"]["config"]["n_layers"] == 12
        assert data["runtime"]["config"]["hidden_size"] == 768

    async def test_forward_returns_a_real_verified_gpt2_forward_pass(self):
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
        assert len(data["logits"]) == 50257
        assert data["model"]["n_layers"] == 12
        assert data["model"]["d_model"] == 768
        assert data["model"]["n_heads"] == 12
        assert data["model"]["n_kv_heads"] == 12
        assert data["layer"]["attention"]["kind"] == "mha"
        assert data["layer"]["mlp"]["kind"] == "gelu_new"
        assert "openai-community/gpt2" in data["source"]["weights"]
        assert data["data_source"] == "live-weights"

    async def test_forward_requires_a_prompt(self):
        resp = await self.client.post("/api/explainer/forward", json={"prompt": "   "})
        assert resp.status == 400
        assert "prompt" in (await resp.json())["error"]

    async def test_forward_clamps_token_budget(self):
        resp = await self.client.post(
            "/api/explainer/forward",
            json={"prompt": " ".join(["visualization"] * 200), "max_tokens": 500},
        )
        assert resp.status == 200
        data = await resp.json()
        assert data["tokens"]["count"] <= 64
        assert data["source"]["truncated"] is True

    async def test_vocabulary_endpoint_decodes_50257_tokens(self):
        resp = await self.client.get("/api/explainer/vocabulary")
        assert resp.status == 200
        data = await resp.json()
        assert data["totals"] == 50257
        assert len(data["tokens"]) == 50257
        assert data["tokens"][50256] == "<|eos|>"
        assert all(isinstance(token, str) for token in data["tokens"][:64])

    async def test_architecture_mode_describes_gpt2_small(self):
        resp = await self.client.post("/api/explainer/architecture", json={})
        assert resp.status == 200
        data = await resp.json()
        assert data["model"]["n_layers"] == 12
        assert data["model"]["d_model"] == 768
        assert data["model"]["n_heads"] == 12
        assert data["model"]["n_kv_heads"] == 12
        assert data["model"]["attention_kind"] == "mha"
        assert len(data["model"]["blocks"]) == 12

    async def test_forward_does_not_append_eos_to_prompt(self):
        resp = await self.client.post("/api/explainer/forward", json={"prompt": "What is a transformer?"})
        assert resp.status == 200
        data = await resp.json()
        eos_id = data["tokenizer"]["eos_token_id"]
        assert eos_id == 50256
        assert data["tokens"]["ids"][-1] != eos_id
        assert data["tokenizer"]["token_text"][-1] != "<|eos|>"

    async def test_gpt2_lifecycle_and_generate_endpoints(self):
        resp = await self.client.post("/api/academy/gpt2/load", json={})
        assert resp.status == 200
        status = await resp.json()
        assert status["model_loaded"] is True
        assert status["state"] == "ready"

        gen_resp = await self.client.post(
            "/api/academy/gpt2/generate",
            json={"prompt": "The capital of France is", "max_new_tokens": 5, "temperature": 0.0},
        )
        assert gen_resp.status == 200
        gen = await gen_resp.json()
        assert gen["generated_tokens"] >= 1
        assert isinstance(gen["completion"], str) and len(gen["completion"].strip()) > 0
        assert gen["tokens_per_sec"] > 0
        assert gen["kv_cache_mb"] > 0

        unload_resp = await self.client.post("/api/academy/gpt2/unload", json={})
        assert unload_resp.status == 200
        unloaded = await unload_resp.json()
        assert unloaded["status"]["model_loaded"] is False
        assert unloaded["status"]["state"] == "unloaded"
