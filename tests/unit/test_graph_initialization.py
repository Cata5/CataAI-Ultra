"""Regression tests: graph models must start from a sane, GPT-style initialisation."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.networks.factory import GenericModularNetwork


def _graph_config(vocab: int = 128, blocks: int = 2) -> dict:
    return {
        "architecture_family": "decoder_only",
        "task_type": "causal_lm",
        "vocab_size": vocab,
        "d_model": 32,
        "n_layers": blocks,
        "n_q": 4,
        "n_kv": 2,
        "d_ff": 64,
        "max_seq_len": 16,
        "pos_encoding": "rope",
        "norm_type": "rmsnorm",
        "tie_word_embeddings": True,
        "layers_config": [
            {"component_id": "transformer_block", "component_config": {"d_model": 32, "d_ff": 64}}
            for _ in range(blocks)
        ],
    }


def test_initial_cross_entropy_is_near_uniform():
    torch.manual_seed(0)
    config = _graph_config()
    model = GenericModularNetwork(config).eval()
    ids = torch.randint(0, config["vocab_size"], (4, 16))
    with torch.no_grad():
        logits = model(ids)
        loss = torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, logits.shape[-1]).float(), ids[:, 1:].reshape(-1)
        )
    uniform = float(torch.log(torch.tensor(float(config["vocab_size"]))))
    assert abs(float(loss) - uniform) < 0.75, (float(loss), uniform)
    assert float(logits.std()) < 1.0, float(logits.std())


def test_embeddings_and_linears_use_the_configured_initialiser_range():
    torch.manual_seed(1)
    model = GenericModularNetwork(_graph_config())
    embeddings = [m for m in model.modules() if isinstance(m, nn.Embedding)]
    assert embeddings, "graph model must own an embedding"
    for embedding in embeddings:
        assert 0.014 < float(embedding.weight.std()) < 0.028, float(embedding.weight.std())
    linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
    assert linears
    assert all(float(linear.weight.std()) < 0.05 for linear in linears)