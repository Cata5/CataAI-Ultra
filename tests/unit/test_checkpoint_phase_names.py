"""Per-phase checkpoint naming and retention anchors."""

from __future__ import annotations

import json

import torch
import torch.nn as nn

from src.checkpoints.manager import CheckpointManager


def _model() -> nn.Module:
    torch.manual_seed(0)
    return nn.Linear(4, 4)


def test_best_and_final_names_include_phase(tmp_path):
    manager = CheckpointManager(tmp_path, max_checkpoints=1)
    model = _model()

    best = manager.save_checkpoint(
        model=model,
        step=10,
        tokens_seen=100,
        phase="Pretrain",
        is_best=True,
        val_loss=1.25,
    )
    final = manager.save_checkpoint(
        model=model,
        step=20,
        tokens_seen=200,
        phase="Pretrain",
        is_final=True,
        val_loss=1.10,
    )

    assert best.name == "best_pretrain.pt"
    assert final.name == "final_pretrain.pt"
    assert (tmp_path / "best_model.pt").is_file()

    best_meta = json.loads((tmp_path / "best_pretrain.json").read_text(encoding="utf-8"))
    final_meta = json.loads((tmp_path / "final_pretrain.json").read_text(encoding="utf-8"))
    assert best_meta["is_best"] is True
    assert best_meta["phase_slug"] == "pretrain"
    assert final_meta["is_final"] is True
    assert final_meta["phase_slug"] == "pretrain"


def test_pruning_keeps_every_phase_anchor(tmp_path):
    manager = CheckpointManager(tmp_path, max_checkpoints=1)
    model = _model()

    manager.save_checkpoint(model=model, step=1, tokens_seen=10, phase="pretrain", is_best=True)
    manager.save_checkpoint(model=model, step=2, tokens_seen=20, phase="pretrain", is_final=True)
    manager.save_checkpoint(model=model, step=3, tokens_seen=30, phase="sft", is_best=True)
    manager.save_checkpoint(model=model, step=4, tokens_seen=40, phase="sft", is_final=True)
    manager.save_checkpoint(model=model, step=5, tokens_seen=50, phase="dpo")

    names = {path.name for path in tmp_path.glob("*.pt")}
    assert "best_pretrain.pt" in names
    assert "final_pretrain.pt" in names
    assert "best_sft.pt" in names
    assert "final_sft.pt" in names
    # The rolling window keeps only the newest non-anchor checkpoint.
    step_files = sorted(path.name for path in tmp_path.glob("checkpoint_step_*.pt"))
    assert step_files == ["checkpoint_step_5.pt"]
