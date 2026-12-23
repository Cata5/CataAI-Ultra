"""Phase 1 tests: 007_agent.sql migration, AgentStore CRUD, and AgentRuntime lifecycle."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from src.agent.config import DEFAULT_MODEL_ID, MODEL_PRESETS, get_preset
from src.agent.runtime import AgentNotReadyError, AgentRuntime, AgentSuspendedError
from src.agent.store import AgentStore
from src.db.database import StudioDatabase


def _make_db(tmp_path: Path) -> StudioDatabase:
    return StudioDatabase(
        db_path=tmp_path / "studio.db",
        secret_key_path=tmp_path / ".secrets.key",
    )


def test_migration_007_creates_tables_and_fts5(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    with sqlite3.connect(str(db.db_path)) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'virtual table')"
            ).fetchall()
        }
        assert "agent_threads" in tables
        assert "agent_messages" in tables
        assert "agent_pending_actions" in tables
        assert "agent_kb_fts" in tables
        conn.execute(
            "INSERT INTO agent_kb_fts (doc_id, source, title, body) VALUES (?, ?, ?, ?)",
            ("doc1", "playbook", "Gradient Clipping", "Clip global grad norm at 1.0 to stop spikes."),
        )
        hits = conn.execute(
            "SELECT doc_id, title FROM agent_kb_fts WHERE agent_kb_fts MATCH 'spikes'"
        ).fetchall()
        assert hits == [("doc1", "Gradient Clipping")]


def test_agent_store_threads_messages_and_proposals(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    store = AgentStore(db)

    thread = store.create_thread(workspace_id="default", title="Loss spike debug")
    assert thread["id"].startswith("thr_")
    assert len(store.list_threads("default")) == 1

    proposal = store.create_proposal(
        thread["id"],
        action="delete_dataset",
        params={"dataset_id": "old_v1"},
        reason="User asked to delete old_v1",
    )
    assert proposal["status"] == "pending"

    msg = store.append_message(
        thread["id"],
        "assistant",
        "Please confirm deleting old_v1.",
        tool_calls=[{"name": "propose_action", "ok": True}],
        pending_action=proposal,
    )
    assert msg["pending_action"]["id"] == proposal["id"]

    resolved = store.resolve_proposal(proposal["id"], "rejected", {"cancelled": True})
    assert resolved is not None and resolved["status"] == "rejected"

    # Embedded message pending_action should stay synchronized
    msgs = store.list_messages(thread["id"])
    assert len(msgs) == 1
    assert msgs[0]["pending_action"]["status"] == "rejected"

    assert store.delete_thread(thread["id"]) is True
    assert store.list_threads("default") == []


def test_agent_runtime_presets_settings_and_training_suspend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLMMAKER_DATA_DIR", str(tmp_path))
    db = _make_db(tmp_path)
    rt = AgentRuntime(db=db)

    assert get_preset(DEFAULT_MODEL_ID).id == "qwen3.5-4b"
    assert len(MODEL_PRESETS) == 6

    saved = rt.save_settings({"provider": "custom", "custom_base_url": "http://127.0.0.1:11434/v1", "custom_model": "qwen3:8b"})
    assert saved["provider"] == "custom"
    assert rt.get_settings()["custom_model"] == "qwen3:8b"

    with pytest.raises(ValueError):
        rt.save_settings({"provider": "cloud_magic"})
    with pytest.raises(ValueError):
        rt.save_settings({"custom_base_url": "not-a-url"})

    rt.save_settings({"provider": "builtin"})
    with pytest.raises(AgentNotReadyError):
        rt.load()

    rt.suspend_for_training()
    status = rt.get_status()
    assert status["state"] == "suspended_for_training"
    assert status["training_active"] is True

    # Simulate files present to ensure suspend check fires cleanly
    bin_dir = tmp_path / "runtime" / "llama"
    bin_dir.mkdir(parents=True, exist_ok=True)
    exe_name = "llama-server.exe" if Path("C:/").exists() else "llama-server"
    (bin_dir / exe_name).write_bytes(b"fake")
    mod_dir = tmp_path / "models" / "agent"
    mod_dir.mkdir(parents=True, exist_ok=True)
    (mod_dir / get_preset(DEFAULT_MODEL_ID).filename).write_bytes(b"GGUF" + b"\x00" * (1024 * 1024))

    with pytest.raises(AgentSuspendedError):
        rt.load()

    rt.resume_from_training()
    resumed = rt.get_status()
    assert resumed["state"] == "unloaded"
    assert resumed["reload_available"] is True


def test_pick_discrete_device_prefers_nvidia_over_igpu() -> None:
    from src.agent.runtime import _pick_discrete_device

    sample = (
        "Available devices:\n"
        "  Vulkan0: AMD Radeon(TM) Graphics (20431 MiB, 19409 MiB free)\n"
        "  Vulkan1: NVIDIA GeForce RTX 3060 Laptop GPU (5994 MiB, 5226 MiB free)\n"
    )
    assert _pick_discrete_device(sample) == "Vulkan1"
    assert _pick_discrete_device("  Vulkan0: NVIDIA GeForce RTX 4070 (12288 MiB)\n") == "Vulkan0"
    assert _pick_discrete_device("No devices found\n") is None
