"""Checkpoint path defaults stay next to the app, never in the user profile."""

from __future__ import annotations

from src.utils import paths


def test_explicit_checkpoint_env_wins(tmp_path, monkeypatch):
    target = tmp_path / "custom-checkpoints"
    monkeypatch.setenv("LLMMAKER_CHECKPOINTS_DIR", str(target))
    assert paths.checkpoints_dir() == target
    assert target.is_dir()


def test_data_root_gets_its_own_checkpoints(tmp_path, monkeypatch):
    monkeypatch.delenv("LLMMAKER_CHECKPOINTS_DIR", raising=False)
    monkeypatch.setenv("LLMMAKER_DATA_DIR", str(tmp_path / "data"))
    assert paths.checkpoints_dir() == tmp_path / "data" / "checkpoints"


def test_source_checkout_defaults_next_to_install(tmp_path, monkeypatch):
    monkeypatch.delenv("LLMMAKER_CHECKPOINTS_DIR", raising=False)
    monkeypatch.delenv("LLMMAKER_DATA_DIR", raising=False)
    monkeypatch.setenv("LLMMAKER_INSTALL_DIR", str(tmp_path / "install"))
    assert paths.checkpoints_dir() == tmp_path / "install" / "checkpoints"
