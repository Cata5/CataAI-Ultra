"""Desktop "Save Model" packaging: mode selection and real file output."""

from __future__ import annotations

import json
import os

import pytest
import torch

from src.db.database import StudioDatabase
from src.worker import model_ops


@pytest.fixture()
def data_root(tmp_path, monkeypatch):
    root = tmp_path / "data"
    monkeypatch.setenv("LLMMAKER_DATA_DIR", str(root))
    (root / "checkpoints").mkdir(parents=True)
    return root


def _write_checkpoint(path, value: float, step: int) -> None:
    torch.save(
        {
            "model_state_dict": {"weight": torch.full((2, 2), value)},
            "step": step,
            "tokens_seen": step * 10,
            "val_loss": 1.5,
            "train_loss": 1.6,
            "training_config": {"vocab_size": 64},
        },
        path,
    )


def _db(tmp_path) -> StudioDatabase:
    return StudioDatabase(db_path=tmp_path / "studio.db")


def _set_mtime(path, timestamp: float) -> None:
    os.utime(path, (timestamp, timestamp))


def _package(data_root, **kwargs):
    return model_ops.save_model_package(db=kwargs.pop("db"), **kwargs)["package"]


def test_best_mode_packages_best_model(data_root, tmp_path):
    checkpoints = data_root / "checkpoints"
    _write_checkpoint(checkpoints / "best_model.pt", value=99.0, step=50)
    _write_checkpoint(checkpoints / "checkpoint_step_60.pt", value=60.0, step=60)

    package = _package(data_root, db=_db(tmp_path), model_id="tiny", name="pkg_best", mode="best")

    folder = data_root / "models" / "pkg_best"
    assert package["step"] == 50
    assert (folder / "pkg_best_full.pt").is_file()
    assert (folder / "pkg_best_stripped.pt").is_file()
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    assert meta["step"] == 50
    assert meta["files"]["stripped_weights"]["file_name"] == "pkg_best_stripped.pt"


def test_current_mode_packages_newest_checkpoint_not_best(data_root, tmp_path):
    checkpoints = data_root / "checkpoints"
    _write_checkpoint(checkpoints / "best_model.pt", value=99.0, step=50)
    newest = checkpoints / "checkpoint_step_70.pt"
    _write_checkpoint(newest, value=70.0, step=70)
    _set_mtime(newest, 2_000_000_000.0)

    package = _package(data_root, db=_db(tmp_path), model_id="tiny", name="pkg_current", mode="current")

    folder = data_root / "models" / "pkg_current"
    assert package["step"] == 70
    stripped = torch.load(folder / "pkg_current_stripped.pt", map_location="cpu", weights_only=True)
    assert stripped["step"] == 70
    assert torch.all(stripped["model_state_dict"]["weight"] == 70.0)


def test_current_mode_falls_back_to_best_when_no_step_checkpoint(data_root, tmp_path):
    _write_checkpoint(data_root / "checkpoints" / "best_model.pt", value=99.0, step=50)

    package = _package(data_root, db=_db(tmp_path), model_id="tiny", name="pkg_fallback", mode="current")

    assert package["step"] == 50


def test_missing_weights_raise_actionable_errors(data_root, tmp_path):
    db = _db(tmp_path)
    with pytest.raises(FileNotFoundError, match="best checkpoint"):
        model_ops.save_model_package(model_id="tiny", name="nope", mode="best", db=db)
    with pytest.raises(FileNotFoundError, match="No checkpoint found"):
        model_ops.save_model_package(model_id="tiny", name="nope", mode="current", db=db)


def test_invalid_mode_is_rejected(data_root, tmp_path):
    _write_checkpoint(data_root / "checkpoints" / "best_model.pt", value=1.0, step=1)
    with pytest.raises(ValueError, match="Unsupported save mode"):
        model_ops.save_model_package(model_id="tiny", mode="latest", db=_db(tmp_path))
