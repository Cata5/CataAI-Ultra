"""Preflight must run the real task loss, not a logits sum."""

from __future__ import annotations

import math

from src.networks.validator import ArchitectureValidator


CAUSAL = {
    "architecture_family": "decoder_only",
    "vocab_size": 128,
    "d_model": 32,
    "n_layers": 1,
    "n_q": 4,
    "n_kv": 2,
    "d_ff": 64,
    "max_seq_len": 16,
    "pos_encoding": "rope",
    "norm_type": "rmsnorm",
    "tie_word_embeddings": True,
    "layers_config": [
        {"component_id": "transformer_block", "component_config": {"d_model": 32, "d_ff": 64}}
    ],
}


def test_preflight_reports_a_finite_task_loss():
    result = ArchitectureValidator.run_preflight_check(CAUSAL, device="cpu", batch_size=2, seq_len=16)
    assert result["valid"] is True, result.get("errors")
    loss = result["task_loss"]
    assert math.isfinite(loss)
    assert 0.0 < loss < 2.5 * math.log(CAUSAL["vocab_size"])


def test_preflight_rejects_mlp_with_lm_head():
    config = {
        "architecture_family": "mlp",
        "vocab_size": 128,
        "input_dim": 32,
        "d_model": 32,
        "n_layers": 2,
        "d_ff": 64,
        "output_head": {"type": "lm_head"},
    }
    result = ArchitectureValidator.run_preflight_check(config, device="cpu")
    assert result["valid"] is False
    assert "language-model logits" in " ".join(result["errors"])