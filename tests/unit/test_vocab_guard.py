"""The tokenizer/network vocabulary guard must work for dict-configured graph models."""

from __future__ import annotations

import torch

from src.worker.training_worker import _model_vocab_size, _vocabulary_mismatch_message


class _DictConfigModel:
    def __init__(self, vocab: int) -> None:
        self.config = {"vocab_size": vocab}


class _ObjectConfigModel:
    def __init__(self, vocab: int) -> None:
        self.config = type("Cfg", (), {"vocab_size": vocab})()


def test_vocab_size_reads_both_config_styles():
    assert _model_vocab_size(_DictConfigModel(128)) == 128
    assert _model_vocab_size(_ObjectConfigModel(4096)) == 4096
    assert _model_vocab_size(object()) == 0


def test_mismatch_is_reported_for_dict_configs():
    model = _DictConfigModel(128)
    message = _vocabulary_mismatch_message(model, torch.tensor([0, 5, 200]))
    assert message is not None
    assert "200" in message and "128" in message


def test_mismatch_in_validation_split_is_reported():
    model = _DictConfigModel(128)
    message = _vocabulary_mismatch_message(
        model, torch.tensor([0, 5, 100]), torch.tensor([127, 190])
    )
    assert message is not None
    assert "190" in message


def test_matching_ids_pass():
    model = _DictConfigModel(128)
    assert _vocabulary_mismatch_message(model, torch.tensor([0, 127])) is None