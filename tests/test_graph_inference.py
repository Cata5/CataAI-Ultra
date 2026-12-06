"""Regression tests: graph checkpoints must be restored exactly, never silently rebuilt."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import torch

from src.checkpoints.manager import CheckpointManager
from src.eval.inference import InferenceEngine
from src.networks.factory import GenericModularNetwork, ModelFactory


GRAPH_CONFIG = {
    "id": "graph_inference_probe",
    "name": "Graph Inference Probe",
    "vocab_size": 128,
    "d_model": 32,
    "n_layers": 1,
    "n_q": 2,
    "n_kv": 2,
    "d_ff": 64,
    "max_seq_len": 16,
    "pos_encoding": "rope",
    "norm_type": "rmsnorm",
    "tie_word_embeddings": True,
    "architecture_family": "decoder_only",
    "supported_tasks": ["causal_lm"],
    "output_head": {"type": "lm_head"},
    "layers_config": [
        {"component_id": "transformer_block", "component_config": {"d_model": 32, "d_ff": 64}}
    ],
}


class _NoopTokenizer:
    """InferenceEngine only needs a tokenizer for generate(); loading must not touch it."""

    def encode(self, text: str) -> torch.Tensor:
        return torch.zeros(4, dtype=torch.long)

    def decode(self, ids) -> str:
        return ""


def _save_graph_checkpoint(tmp_path: Path, config: dict | None = None):
    cfg = copy.deepcopy(config or GRAPH_CONFIG)
    model = ModelFactory.create(cfg)
    assert isinstance(model, GenericModularNetwork)
    manager = CheckpointManager(checkpoint_dir=tmp_path / "checkpoints")
    path = manager.save_checkpoint(
        model=model,
        step=3,
        tokens_seen=96,
        training_config=cfg,
        phase="pretrain",
        is_final=True,
    )
    return cfg, model, path


def test_sidecar_records_the_graph_architecture(tmp_path: Path):
    _, _, path = _save_graph_checkpoint(tmp_path)
    sidecar = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert sidecar["config_arch"], "sidecar must carry config_arch for graph networks"
    assert sidecar["config_arch"]["layers_config"][0]["component_id"] == "transformer_block"


def test_inference_restores_graph_model_without_rebuilding(tmp_path: Path):
    cfg, model, path = _save_graph_checkpoint(tmp_path)
    engine = InferenceEngine(tokenizer=_NoopTokenizer(), device=torch.device("cpu"))
    result = engine.load_checkpoint_weights(path)
    assert isinstance(engine.model, GenericModularNetwork), (
        "graph checkpoint was rebuilt as %s" % type(engine.model).__name__
    )
    assert result["exact_match"] is True
    assert sum(p.numel() for p in engine.model.parameters()) == sum(
        p.numel() for p in model.parameters()
    )
    with torch.no_grad():
        ids = torch.randint(0, 128, (1, 6))
        expected = model.eval()(ids)
        restored = engine.model.eval()(ids)
    assert torch.allclose(expected, restored, atol=1e-6)


def test_inference_recovers_architecture_when_sidecar_is_missing(tmp_path: Path):
    _, model, path = _save_graph_checkpoint(tmp_path)
    path.with_suffix(".json").unlink()
    engine = InferenceEngine(tokenizer=_NoopTokenizer(), device=torch.device("cpu"))
    result = engine.load_checkpoint_weights(path)
    assert isinstance(engine.model, GenericModularNetwork)
    assert result["exact_match"] is True
    assert sum(p.numel() for p in engine.model.parameters()) == sum(
        p.numel() for p in model.parameters()
    )