"""Unit tests verifying Wave 1 P0 bugfixes."""

from __future__ import annotations

import inspect
import torch
import torch.nn as nn

from src.infer.serving import InferenceEngine
from src.training.task_adapter import (
    DPOTaskAdapter,
    GRPOTaskAdapter,
    ORPOTaskAdapter,
    SimPOTaskAdapter,
)


class _TinyLM(nn.Module):
    def __init__(self, vocab: int = 32, dim: int = 16) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.head = nn.Linear(dim, vocab)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.emb(x))


def test_preference_and_rl_adapters_handle_minus_100_labels() -> None:
    model = _TinyLM()
    chosen_in = torch.randint(0, 32, (2, 6))
    rejected_in = torch.randint(0, 32, (2, 6))
    chosen_tgt = chosen_in.clone()
    rejected_tgt = rejected_in.clone()
    # Mask prompt prefix tokens with -100 (ignore_index)
    chosen_tgt[:, :3] = -100
    rejected_tgt[:, :3] = -100

    for adapter in (SimPOTaskAdapter(), ORPOTaskAdapter(), DPOTaskAdapter()):
        loss, total_tokens, metrics = adapter.forward_loss(
            model,
            {"chosen": chosen_in, "rejected": rejected_in},
            {"chosen": chosen_tgt, "rejected": rejected_tgt},
        )
        assert torch.isfinite(loss)
        assert total_tokens == 12
        assert "loss" in metrics
        loss.backward()
        model.zero_grad()

    group_in = torch.randint(0, 32, (1, 2, 6))
    group_tgt = group_in.clone()
    group_tgt[:, :, :2] = -100
    grpo = GRPOTaskAdapter(group_size=2)
    loss, total_tokens, metrics = grpo.forward_loss(model, group_in, group_tgt)
    assert torch.isfinite(loss)
    assert total_tokens == 8
    assert "avg_reward" in metrics
    loss.backward()


def test_serving_generate_stream_is_synchronous_iterator_with_lock() -> None:
    engine = InferenceEngine()
    assert not inspect.isasyncgenfunction(engine.generate_stream)
    chunks = list(engine.generate_stream("Hello"))
    assert len(chunks) == 1
    assert "Hello" in chunks[0]


def test_eval_stream_generate_accepts_min_new_tokens() -> None:
    from src.eval.inference import InferenceEngine as EvalEngine

    sig = inspect.signature(EvalEngine.stream_generate)
    assert "min_new_tokens" in sig.parameters
