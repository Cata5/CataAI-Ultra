"""Unit tests verifying Wave 2 Academy bridge, GradScaler, and gradient checkpointing."""

from __future__ import annotations

import json
import torch

from src.academy.gpt2 import bridge as academy_bridge
from src.model.architecture import CausalLM, ModelConfig
from src.training.trainer import Trainer, TrainingConfig


def test_causal_lm_gradient_checkpointing_backward() -> None:
    cfg = ModelConfig(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        n_q=4,
        n_kv=2,
        d_h=8,
        d_ff=64,
        max_seq_len=32,
        gradient_checkpointing=True,
    )
    model = CausalLM(cfg)
    model.train()
    x = torch.randint(0, 64, (2, 8))
    y = torch.randint(0, 64, (2, 8))
    loss, logits = model(x, labels=y)
    assert logits.shape == (2, 8, 64)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.embed_tokens.weight.grad is not None


def test_trainer_initializes_grad_scaler_for_fp16_only() -> None:
    cfg = ModelConfig(vocab_size=64, d_model=32, n_layers=1, n_q=4, n_kv=2, d_h=8, d_ff=64)
    model = CausalLM(cfg)
    trainer = Trainer(model, config=TrainingConfig(device="cpu", dtype=torch.float32))
    assert not trainer.scaler.is_enabled()


def test_academy_bridge_dispatch_catalog_and_status() -> None:
    cat = academy_bridge._dispatch("catalog", {})
    assert cat["tokenizer"]["vocab_size"] == 50257
    assert cat["tokenizer"]["eos_token_id"] == 50256
    status = academy_bridge._dispatch("status", {})
    assert "state" in status
    arch = academy_bridge._dispatch("architecture", {})
    assert len(arch["model"]["blocks"]) == 12
    # Invalid prompt raises ValueError cleanly
    try:
        academy_bridge._dispatch("forward", {"prompt": "   "})
        assert False, "Expected ValueError on empty prompt"
    except ValueError:
        pass
