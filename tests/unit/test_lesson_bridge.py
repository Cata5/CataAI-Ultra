"""The Tauri lesson bridge keeps native and browser behavior on one manager."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from src.db.database import StudioDatabase
from src.lessons.manager import LessonManager
from src.lessons.bridge import _run


def _payload():
    return {
        "title": "A small corpus needs more than one pass",
        "category": "Dataset & Data Quality",
        "status": "published",
        "outcome": "mixed",
        "document": {
            "schema_version": 1,
            "setup": {"dataset_name": "Tiny Corpus", "batch_size": "128"},
            "observations": {"expected": "Loss falls", "actual": "Loss flattened"},
            "solution": {"changes": "Lowered batch size", "worked": "partly"},
            "takeaway": "The effective number of passes matters.",
            "recommendations": [
                {
                    "text": "Check epochs before increasing the batch size.",
                    "evidence_level": "personal_observation",
                    "issue_tags": ["small_dataset", "large_batch"],
                }
            ],
            "attempts": [{"label": "Before", "outcome": "failure", "setup": {"batch_size": "128"}}],
        },
    }


def test_bridge_lists_and_exports_a_lesson(tmp_path):
    db_path = tmp_path / "studio.db"
    db = StudioDatabase(db_path=db_path)
    LessonManager(db).create(_payload(), "default")

    result = _run(
        {
            "db_path": str(db_path),
            "workspace_id": "default",
            "action": "list",
            "filters": {"include_examples": True},
        }
    )

    assert result["total"] >= 1
    assert result["stats"]["documented_experiments"] == 1
    assert any(item["title"] == "A small corpus needs more than one pass" for item in result["lessons"])
    assert any(item["is_example"] for item in result["lessons"])

    lesson_id = next(item["id"] for item in result["lessons"] if not item["is_example"])
    export = _run(
        {
            "db_path": str(db_path),
            "workspace_id": "default",
            "action": "export",
            "id": lesson_id,
            "format": "markdown",
        }
    )

    assert export["filename"].endswith(".md")
    assert "A small corpus needs more than one pass" in export["content"]
    assert "Reusable insights" in export["content"]


def test_bridge_stdin_reports_json_errors(tmp_path):
    db_path = tmp_path / "studio.db"
    StudioDatabase(db_path=db_path)
    request = {
        "db_path": str(db_path),
        "workspace_id": "default",
        "action": "get",
        "id": "lesson_does_not_exist",
    }
    root = Path(__file__).resolve().parents[2]
    completed = subprocess.run(
        [sys.executable, "-m", "src.lessons.bridge"],
        input=json.dumps(request),
        capture_output=True,
        text=True,
        cwd=root,
        env={**os.environ, "PYTHONPATH": str(root), "PYTHONIOENCODING": "utf-8"},
        timeout=60,
    )

    assert completed.returncode == 0, completed.stderr
    parsed = json.loads(completed.stdout.strip().splitlines()[-1])
    assert parsed["ok"] is False
    assert parsed["code"] == "not_found"
    assert "not found" in parsed["error"].lower()
