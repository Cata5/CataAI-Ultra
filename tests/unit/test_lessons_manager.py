"""Training Playbook lessons: provenance, CRUD, search, and export."""

from __future__ import annotations

import json
import sqlite3

import pytest

from src.db.database import StudioDatabase
from src.lessons.manager import LessonManager


@pytest.fixture()
def db(tmp_path):
    return StudioDatabase(db_path=tmp_path / "studio.db")


@pytest.fixture()
def mgr(db):
    return LessonManager(db=db)


def _dataset(db):
    db.save_dataset(
        dataset_id="tiny-corpus",
        name="Tiny Corpus",
        file_path="does-not-exist.jsonl",
        file_size_bytes=1234,
        format_type="jsonl",
        revision="1",
        token_count=12000,
        sample_count=400,
        stats={"avg_tokens": 30, "duplicates": 0},
        workspace_id="default",
    )


def _run(db, run_id="run_lessons_1"):
    _dataset(db)
    db.create_run(
        run_id=run_id,
        name="Tiny LM run",
        dataset_source="tiny-corpus",
        config={
            "arch": {
                "id": "tiny",
                "name": "Tiny Transformer",
                "architecture_type": "transformer",
                "total_parameters": 1234567,
                "nodes": [{"id": "huge-graph"}],
            },
            "opt": {"muon_lr": 0.02, "adamw_lr": 0.003},
            "es": {"enabled": True, "patience": 3},
        },
        workspace_id="default",
    )
    db.log_metrics_batch(
        run_id,
        [
            {"step": 10, "tokens": 1000, "train_loss": 2.4, "val_loss": 2.5, "grad_norm": 4.0, "muon_lr": 0.02, "adamw_lr": 0.003, "vram_used_gb": 3.2, "timestamp": 100.0},
            {"step": 20, "tokens": 2000, "train_loss": 1.9, "val_loss": 2.0, "grad_norm": 8.0, "muon_lr": 0.018, "adamw_lr": 0.003, "vram_used_gb": 3.5, "timestamp": 200.0},
            {"step": 30, "tokens": 3000, "train_loss": 2.1, "val_loss": 2.4, "grad_norm": 180.0, "muon_lr": 0.016, "adamw_lr": 0.003, "vram_used_gb": 3.7, "timestamp": 300.0},
        ],
    )
    db.update_run_status(run_id, "FAILED", step=30, tokens=3000, best_val_loss=2.0, final_loss=2.1, error_message="gradient blow-up")


def _lesson_payload(**overrides):
    payload = {
        "title": "Gradient clipping stabilized a spiky run",
        "description": "A controlled note about a real failed run.",
        "category": "Gradient Stability",
        "status": "published",
        "outcome": "mixed",
        "model_name": "Tiny Transformer",
        "architecture": "transformer",
        "parameter_count": 1234567,
        "lesson_date": "2026-01-02",
        "tags": ["clip", "stability"],
        "issue_tags": ["high_grad_norm", "exploding_gradients"],
        "document": {
            "schema_version": 1,
            "setup": {"model_name": "Tiny Transformer", "dataset_name": "Tiny Corpus", "batch_size": "32"},
            "observations": {
                "expected": "Smooth loss",
                "actual": "Gradient norm spiked",
                "symptoms": ["grad norm spike"],
                "suspected_cause": "Peak LR too high",
                "metric_evidence": [{"label": "Max grad norm", "value": "180.0", "step": 30}],
            },
            "solution": {"changes": "Clipped at 1.0", "experiment_result": "Spikes bounded", "worked": "partly", "alternative": "Lower LR"},
            "takeaway": "Clipping bounds the symptom; check the schedule too.",
            "recommendations": [
                {"text": "Record clipping and peak LR together.", "evidence_level": "personal_observation", "issue_tags": ["high_grad_norm"]}
            ],
            "attempts": [
                {"label": "Before", "run_id": "run_lessons_1", "outcome": "failure", "setup": {"grad_clip": "off"}, "observations": "Spike"},
                {"label": "After", "outcome": "mixed", "setup": {"grad_clip": "1.0"}, "observations": "Bounded"},
            ],
            "auto_context": None,
            "field_sources": {"setup": "manual", "observations": "manual", "solution": "manual"},
        },
    }
    payload.update(overrides)
    return payload


def test_migration_creates_lesson_tables(db):
    with sqlite3.connect(db.db_path) as conn:
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
    assert "lessons" in tables
    assert "lesson_revisions" in tables


def test_create_persists_and_versions_full_document(db, mgr):
    created = mgr.create(_lesson_payload(), "default")
    assert created["id"].startswith("lesson_")
    assert created["document"]["takeaway"].startswith("Clipping")
    assert created["revision_count"] == 1

    updated = mgr.update(
        created["id"],
        _lesson_payload(title="Revised gradient lesson", status="draft"),
        "default",
    )
    assert updated["title"] == "Revised gradient lesson"
    assert updated["status"] == "draft"
    revisions = mgr.revisions(created["id"], "default")
    assert [item["version"] for item in revisions] == [2, 1]
    assert revisions[1]["document"]["takeaway"].startswith("Clipping")


def test_source_capture_uses_only_recorded_run_values(db, mgr):
    _run(db)
    source = mgr.source_draft("run_lessons_1", "default")
    draft = source["draft"]
    context = source["context"]

    assert draft["outcome"] == "unknown"
    assert draft["source_kind"] == "run"
    assert draft["parameter_count"] == 1234567
    assert draft["document"]["setup"]["dataset_name"] == "Tiny Corpus"
    assert draft["document"]["setup"]["learning_rate"] == "Muon 0.02 / AdamW 0.003"
    # It was not recorded anywhere, so it must stay blank rather than be invented.
    assert draft["document"]["setup"]["batch_size"] == ""
    assert context["metrics_summary"]["best_val_loss"] == 2.0
    assert context["metrics_summary"]["max_grad_norm"] == 180.0
    assert context["dataset"]["token_count"] == 12000
    assert context["dataset"]["file_available"] is False
    assert context["series"]
    assert any(signal["key"] == "gradient_norm_spike" for signal in context["signals"])
    assert any("log lines" in note for note in context["limitations"])
    assert "huge-graph" not in json.dumps(context["config"])
    assert source["related"]


def test_missing_source_run_degrades_without_fabricating(db, mgr):
    context = mgr.build_run_context("run_missing", "default")
    assert context["run_available"] is False
    assert context["limitations"]
    assert "config" not in context


def test_search_filters_and_dashboard_stats_exclude_examples(db, mgr):
    _run(db)
    mgr.create(_lesson_payload(), "default")
    mgr.create(
        _lesson_payload(
            title="Tiny dataset lesson",
            description="Small corpus and a huge batch.",
            category="Dataset & Data Quality",
            outcome="failure",
            model_name="Other Model",
            architecture="hybrid",
            tags=["small"],
            issue_tags=["small_dataset", "large_batch"],
        ),
        "default",
    )

    result = mgr.list("default", query="huge batch", include_examples=True)
    assert result["total"] == 1
    assert result["lessons"][0]["title"] == "Tiny dataset lesson"
    assert result["stats"]["lessons_created"] == 2
    assert result["stats"]["examples"] == 6
    assert result["stats"]["failed_experiments"] == 1
    # Both lessons cite the same first attempt, so this is one documented run.
    assert result["stats"]["documented_experiments"] == 1

    filtered = mgr.list("default", category="Dataset & Data Quality", include_examples=False)
    assert filtered["total"] == 1
    assert filtered["lessons"][0]["title"] == "Tiny dataset lesson"

    examples = mgr.list("default", examples_only=True)
    assert examples["total"] == 6
    assert all(item["is_example"] for item in examples["lessons"])
    assert any(item["title"] == "Loss Becoming NaN" for item in examples["lessons"])


def test_built_in_examples_are_read_only_but_can_be_duplicated(db, mgr):
    mgr.ensure_examples("default")
    original = mgr.get_detail("example_loss_nan", "default")
    assert original["is_example"] is True

    with pytest.raises(PermissionError):
        mgr.update("example_loss_nan", _lesson_payload(), "default")
    with pytest.raises(PermissionError):
        mgr.delete("example_loss_nan", "default")

    copy = mgr.duplicate("example_loss_nan", "default")
    assert copy["is_example"] is False
    assert copy["status"] == "draft"
    assert copy["source_run_id"] is None
    assert copy["document"]["adapted_from_example"] is True
    assert not copy["document"].get("example_note")


def test_archive_unarchive_and_delete_are_workspace_scoped(db, mgr):
    created = mgr.create(_lesson_payload(), "default")
    archived = mgr.set_archived(created["id"], "default", True)
    assert archived["status"] == "archived"
    assert archived["archived_at"] is not None
    with pytest.raises(KeyError):
        mgr.get_detail(created["id"], "other")

    restored = mgr.set_archived(created["id"], "default", False)
    assert restored["status"] == "published"
    mgr.delete(created["id"], "default")
    with pytest.raises(KeyError):
        mgr.get_detail(created["id"], "default")


def test_export_marks_examples_and_includes_real_evidence(db, mgr):
    mgr.ensure_examples("default")
    markdown = mgr.export_markdown("example_exploding_gradient_norm", "default")
    assert "Educational example" in markdown
    assert "not a record of a real training run" in markdown

    created = mgr.create(_lesson_payload(), "default")
    exported = mgr.export_json(created["id"], "default")
    assert exported["schema"] == "neuralfoundry.training_lesson"
    assert exported["lesson"]["document"]["observations"]["metric_evidence"][0]["value"] == "180.0"


def test_insights_keep_evidence_levels_and_example_provenance(db, mgr):
    mgr.create(_lesson_payload(), "default")
    result = mgr.insights("default", evidence="personal_observation", include_examples=True)
    assert result["total"] >= 1
    assert result["insights"][0]["evidence_level"] == "personal_observation"
    assert all("is_example" in item for item in result["insights"])
    assert "not automatic truth claims" in result["note"]


def test_validation_rejects_bad_categories_and_oversized_fields(db, mgr):
    with pytest.raises(ValueError, match="Category"):
        mgr.create(_lesson_payload(category="Not a category"), "default")
    with pytest.raises(ValueError, match="at most 12"):
        mgr.create(_lesson_payload(tags=[f"tag-{i}" for i in range(13)]), "default")
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        mgr.create(_lesson_payload(lesson_date="yesterday"), "default")
    with pytest.raises(ValueError, match="title"):
        mgr.create(_lesson_payload(title="", status="published"), "default")
