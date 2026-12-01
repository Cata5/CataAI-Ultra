"""Saving one specific checkpoint as a model package (Checkpoints tab action)."""

from __future__ import annotations

import json

import pytest
import torch

from src.worker import model_ops


@pytest.fixture()
def data_root(tmp_path, monkeypatch):
    root = tmp_path / "data"
    monkeypatch.setenv("LLMMAKER_DATA_DIR", str(root))
    return root


def _write_checkpoint(path, value: float, step: int) -> None:
    torch.save(
        {
            "model_state_dict": {"weight": torch.full((2, 2), value)},
            "step": step,
            "tokens_seen": step * 10,
            "val_loss": 1.5,
            "train_loss": 1.6,
            "model_id": "tiny_test",
        },
        path,
    )


def test_save_checkpoint_packages_the_clicked_file_not_best_model(data_root, tmp_path):
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    chosen = ckpt_dir / "step_00007.pt"
    _write_checkpoint(chosen, value=7.0, step=7)
    # A different best_model.pt must not be used when a checkpoint is chosen explicitly.
    _write_checkpoint(ckpt_dir / "best_model.pt", value=99.0, step=50)

    result = model_ops.save_checkpoint_package(str(chosen), name="my_snapshot")

    folder = data_root / "models" / "my_snapshot"
    assert result["success"] is True
    assert (folder / "my_snapshot_full.pt").is_file()
    assert (folder / "my_snapshot_stripped.pt").is_file()
    assert json.loads((folder / "metadata.json").read_text(encoding="utf-8"))["model_id"] == "my_snapshot"
    stripped = torch.load(folder / "my_snapshot_stripped.pt", map_location="cpu", weights_only=True)
    assert stripped["step"] == 7
    assert torch.all(stripped["model_state_dict"]["weight"] == 7.0)


def test_save_checkpoint_defaults_name_to_checkpoint_stem(data_root, tmp_path):
    chosen = tmp_path / "run_a_step_3.pt"
    _write_checkpoint(chosen, value=3.0, step=3)

    model_ops.save_checkpoint_package(str(chosen))

    assert (data_root / "models" / "run_a_step_3" / "run_a_step_3_stripped.pt").is_file()


def test_save_checkpoint_refuses_to_overwrite_existing_package(data_root, tmp_path):
    chosen = tmp_path / "ck.pt"
    _write_checkpoint(chosen, value=1.0, step=1)
    model_ops.save_checkpoint_package(str(chosen), name="keep_me")
    original = (data_root / "models" / "keep_me" / "keep_me_stripped.pt").read_bytes()

    with pytest.raises(FileExistsError):
        model_ops.save_checkpoint_package(str(chosen), name="keep_me")

    assert (data_root / "models" / "keep_me" / "keep_me_stripped.pt").read_bytes() == original


def test_save_checkpoint_rejects_missing_or_non_checkpoint_file(data_root, tmp_path):
    with pytest.raises(FileNotFoundError):
        model_ops.save_checkpoint_package(str(tmp_path / "missing.pt"), name="x")

    notes = tmp_path / "notes.txt"
    notes.write_text("not a checkpoint", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        model_ops.save_checkpoint_package(str(notes), name="x")
