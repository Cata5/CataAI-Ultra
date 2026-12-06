"""Guards: token-id tasks may not be routed to feature-only (mlp/cnn) networks."""

from __future__ import annotations

import pytest
import torch

from src.networks.factory import ModelFactory


MLP_LM = {
    "architecture_family": "mlp",
    "vocab_size": 128,
    "input_dim": 32,
    "d_model": 32,
    "n_layers": 2,
    "d_ff": 64,
    "output_head": {"type": "lm_head"},
}

MLP_CLASSIFIER = {
    "architecture_family": "mlp",
    "vocab_size": 128,
    "input_dim": 32,
    "d_model": 32,
    "n_layers": 2,
    "d_ff": 64,
    "output_head": {"type": "classifier", "num_classes": 3},
}


def test_mlp_language_model_head_is_rejected_with_a_real_message():
    with pytest.raises(ValueError, match="cannot produce language-model logits"):
        ModelFactory.create(dict(MLP_LM))


def test_cnn_language_model_head_is_rejected():
    config = dict(MLP_LM, architecture_family="cnn")
    with pytest.raises(ValueError, match="cannot produce language-model logits"):
        ModelFactory.create(config)


def test_mlp_classifier_still_builds_and_forwards_features():
    model = ModelFactory.create(dict(MLP_CLASSIFIER)).eval()
    with torch.no_grad():
        logits = model(torch.randn(4, 32))
    assert logits.shape == (4, 3)


def test_feature_network_rejects_integer_token_ids():
    model = ModelFactory.create(dict(MLP_CLASSIFIER)).eval()
    with pytest.raises(TypeError, match="no token embedding"):
        model(torch.randint(0, 128, (2, 16)))