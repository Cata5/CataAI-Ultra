"""Unit tests for Multi-Stage Training Pipeline manager & runner."""

from __future__ import annotations

from pathlib import Path

from src.db.database import StudioDatabase
from src.pipeline.manager import PipelineManager
from src.pipeline.runner import PipelineRunner


def test_pipeline_manager_resolves_registered_dataset_and_skips_disabled(tmp_path: Path) -> None:
    db = StudioDatabase(str(tmp_path / "test.db"))
    ds_file = tmp_path / "corpus.txt"
    ds_file.write_text("hello world\n", encoding="utf-8")
    db.save_dataset(
        dataset_id="ds_local_1",
        name="corpus.txt",
        file_path=str(ds_file),
        file_size_bytes=12,
        format_type="txt",
        revision="v1",
    )

    mgr = PipelineManager(db=db)
    pid = mgr.create_pipeline(
        "Two-Stage Test",
        phases=[
            {
                "name": "Pretrain",
                "phase_type": "pretrain",
                "enabled": True,
                "dataset_source": "ds_local_1",
                "target_steps": 100,
                "learning_rate": 3e-3,
            },
            {
                "name": "Disabled Midtrain",
                "phase_type": "midtrain",
                "enabled": False,
                "dataset_source": "ds_local_1",
                "target_steps": 50,
                "learning_rate": 1e-3,
            },
            {
                "name": "SFT",
                "phase_type": "chat_sft",
                "enabled": True,
                "dataset_source": "ds_local_1",
                "target_steps": 50,
                "learning_rate": 6e-4,
            },
        ],
    )

    pipe = mgr.get_pipeline(pid)
    assert pipe is not None
    assert pipe["current_phase_index"] == 0

    readiness = mgr.verify_phase_readiness(pid, 0)
    assert readiness["ready"] is True
    assert readiness["dataset_source"] == str(ds_file)

    adv = mgr.advance_phase(pid, completed_step=100, checkpoint_path=str(tmp_path / "ckpt.pt"))
    assert adv["success"] is True
    assert adv["is_complete"] is False
    # Disabled phase 1 is skipped -> jumps directly to phase 2
    assert adv["next_phase_idx"] == 2

    assert mgr.delete_pipeline(pid) is True
    assert mgr.get_pipeline(pid) is None


def test_pipeline_runner_builds_task_family_and_network_id(tmp_path: Path) -> None:
    db = StudioDatabase(str(tmp_path / "test.db"))
    runner = PipelineRunner(pipeline_mgr=PipelineManager(db=db))
    cfg = runner._build_run_config_for_phase(
        {"name": "Pipe", "state": {"last_checkpoint": "/tmp/a.pt"}},
        {
            "name": "Stage 2",
            "phase_type": "chat_sft",
            "dataset_source": "ds_1",
            "network_id": "net_custom_1",
            "target_steps": 200,
            "learning_rate": 5e-4,
        },
        resolved_dataset="/tmp/ds.txt",
    )
    assert cfg["task_family"] == "instruction_sft"
    assert cfg["network_id"] == "net_custom_1"
    assert cfg["dataset_source"] == "/tmp/ds.txt"
    assert cfg["checkpoint_path"] == "/tmp/a.pt"


def test_pipeline_preserves_full_run_payload_and_updates_fifo(tmp_path: Path) -> None:
    db = StudioDatabase(str(tmp_path / "test.db"))
    mgr = PipelineManager(db=db)
    pid = mgr.create_pipeline(
        "Training Queue (FIFO)",
        phases=[
            {
                "name": "Stage 1 · pretrain",
                "phase_type": "pretrain",
                "dataset_source": "ds_1",
                "target_steps": 300,
                "learning_rate": 1e-3,
                "run_payload": {
                    "network_id": "net_x",
                    "dataset_source": "ds_1",
                    "precision": "bf16",
                    "optimizer": "muon_adamw",
                    "total_steps": 300,
                },
            }
        ],
    )
    updated = mgr.update_pipeline(
        pid,
        phases=[
            mgr.get_pipeline(pid)["phases"][0],
            {
                "name": "Stage 2 · chat_sft",
                "phase_type": "chat_sft",
                "dataset_source": "ds_2",
                "target_steps": 100,
                "learning_rate": 5e-4,
                "run_payload": {"network_id": "net_x", "precision": "fp16", "total_steps": 100},
            },
        ],
    )
    assert updated is not None
    assert len(updated["phases"]) == 2

    runner = PipelineRunner(pipeline_mgr=mgr)
    cfg = runner._build_run_config_for_phase(
        {"name": "Training Queue (FIFO)", "state": {"last_checkpoint": "/tmp/stage1.pt"}},
        updated["phases"][1],
        resolved_dataset="/tmp/sft.jsonl",
    )
    assert cfg["precision"] == "fp16"
    assert cfg["dataset_source"] == "/tmp/sft.jsonl"
    assert cfg["resume_checkpoint"] == "/tmp/stage1.pt"
    assert cfg["start_fresh"] is False
