"""HTTP contract tests for the Training Playbook endpoints."""

from aiohttp.test_utils import AioHTTPTestCase

from src.dashboard.server import create_app


class TestPlaybookAPI(AioHTTPTestCase):
    async def get_application(self):
        return create_app()

    async def test_catalog_exposes_the_full_field_manual(self):
        response = await self.client.get("/api/playbook")
        assert response.status == 200
        data = await response.json()
        assert data["schema_version"] == 1
        assert len(data["categories"]) == 10
        assert len(data["knowledge"]) == 24
        assert len(data["checklist"]) == 15
        article = data["knowledge"][0]
        for field in (
            "symptoms",
            "likely_causes",
            "diagnosis",
            "fixes",
            "prevention",
            "beginner",
            "advanced",
            "references",
        ):
            assert field in article

    async def test_analysis_returns_evidence_backed_cards(self):
        response = await self.client.post(
            "/api/playbook/analyze",
            json={
                "config": {
                    "micro_batch_size": 8,
                    "grad_accum_steps": 1,
                    "seq_len": 512,
                    "peak_lr": 0.5,
                    "warmup_steps": 0,
                    "max_steps": 1000,
                    "val_interval": 100,
                },
                "dataset": {
                    "total_tokens": 1_000_000,
                    "train_tokens": 950_000,
                    "val_tokens": 50_000,
                    "sample_count": 1000,
                },
                "network": {"total_parameters": 10_000_000},
            },
        )
        assert response.status == 200
        data = await response.json()
        assert data["scope"] == "preflight"
        ids = {card["rule_id"] for card in data["recommendations"]}
        assert "learning_rate_outlier" in ids
        card = next(card for card in data["recommendations"] if card["rule_id"] == "learning_rate_outlier")
        assert card["severity"] in {"critical", "warning", "suggestion", "info"}
        assert card["confidence"] in {"low", "medium", "high"}
        assert card["evidence"]
        assert card["actions"]
        assert card["expected_effect"]
        assert card["references"]
        assert card["apply"]

    async def test_analysis_rejects_a_malformed_payload(self):
        response = await self.client.post("/api/playbook/analyze", json=[])
        assert response.status == 400
