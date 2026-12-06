"""JSON-stdin bridge for Training Playbook lessons used by the Tauri shell.

The desktop app talks to the same SQLite database as the Python backend.  This
small CLI keeps lesson validation, provenance capture, search, and export in one
place instead of reimplementing those rules in Rust.  It reads a single request
from stdin and writes one JSON object to stdout.
"""

from __future__ import annotations

import json
import os
import re
import sys
from typing import Any, Dict

from ..db.database import StudioDatabase
from ..lessons.manager import LessonManager


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _error_code(exc: Exception) -> str:
    if isinstance(exc, PermissionError):
        return "forbidden"
    if isinstance(exc, KeyError):
        return "not_found"
    if isinstance(exc, ValueError):
        return "invalid"
    return "error"


def _run(request: Dict[str, Any]) -> Any:
    db_path = str(request.get("db_path") or "").strip()
    db = StudioDatabase(db_path) if db_path else StudioDatabase()
    manager = LessonManager(db)
    workspace = str(request.get("workspace_id") or "default")
    action = str(request.get("action") or "").strip()

    if action == "list":
        filters = request.get("filters") or {}
        if not isinstance(filters, dict):
            raise ValueError("filters must be an object.")
        return manager.list(
            workspace,
            query=str(filters.get("q") or ""),
            category=str(filters.get("category") or ""),
            outcome=str(filters.get("outcome") or ""),
            model=str(filters.get("model") or ""),
            architecture=str(filters.get("architecture") or ""),
            issue=str(filters.get("issue") or ""),
            tag=str(filters.get("tag") or ""),
            status=str(filters.get("status") or ""),
            include_examples=_as_bool(filters.get("include_examples"), True),
            examples_only=_as_bool(filters.get("examples_only"), False),
            include_archived=_as_bool(filters.get("include_archived"), False),
            limit=_as_int(filters.get("limit"), 500),
            offset=_as_int(filters.get("offset"), 0),
        )
    if action == "get":
        return manager.get_detail(str(request.get("id") or ""), workspace)
    if action == "source":
        return manager.source_draft(str(request.get("run_id") or ""), workspace)
    if action == "create":
        payload = request.get("payload")
        if not isinstance(payload, dict):
            raise ValueError("payload must be an object.")
        return manager.create(payload, workspace)
    if action == "update":
        payload = request.get("payload")
        if not isinstance(payload, dict):
            raise ValueError("payload must be an object.")
        return manager.update(str(request.get("id") or ""), payload, workspace)
    if action == "delete":
        manager.delete(str(request.get("id") or ""), workspace)
        return {"deleted": True, "id": str(request.get("id") or "")}
    if action == "duplicate":
        return manager.duplicate(str(request.get("id") or ""), workspace)
    if action == "archive":
        return manager.set_archived(
            str(request.get("id") or ""),
            workspace,
            _as_bool(request.get("archived"), True),
        )
    if action == "revisions":
        return {"revisions": manager.revisions(str(request.get("id") or ""), workspace)}
    if action == "insights":
        params = request.get("params") or {}
        if not isinstance(params, dict):
            raise ValueError("params must be an object.")
        return manager.insights(
            workspace,
            query=str(params.get("q") or ""),
            evidence=str(params.get("evidence") or ""),
            issue=str(params.get("issue") or ""),
            include_examples=_as_bool(params.get("include_examples"), True),
            include_drafts=_as_bool(params.get("include_drafts"), False),
            limit=_as_int(params.get("limit"), 200),
        )
    if action == "export":
        lesson_id = str(request.get("id") or "")
        export_format = str(request.get("format") or "markdown").lower()
        if export_format not in {"json", "markdown", "md"}:
            raise ValueError("format must be 'markdown' or 'json'.")
        record = manager.get_detail(lesson_id, workspace)
        safe_title = re.sub(r"[^A-Za-z0-9._-]+", "_", str(record.get("title") or "lesson")).strip("._")[:80] or "lesson"
        if export_format == "json":
            content = json.dumps(manager.export_json(lesson_id, workspace), indent=2, ensure_ascii=False)
            filename = f"{safe_title}_{lesson_id}.json"
        else:
            content = manager.export_markdown(lesson_id, workspace)
            filename = f"{safe_title}_{lesson_id}.md"
        return {"filename": filename, "content": content}
    raise ValueError("Unknown lesson action.")


def main() -> int:
    try:
        raw = sys.stdin.read()
        request = json.loads(raw or "{}")
        if not isinstance(request, dict):
            raise ValueError("Request must be an object.")
        data = _run(request)
        print(json.dumps({"ok": True, "data": data}, ensure_ascii=False))
        return 0
    except Exception as exc:  # noqa: BLE001 - process boundary reports one JSON error
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": str(exc) or exc.__class__.__name__,
                    "code": _error_code(exc),
                },
                ensure_ascii=False,
            )
        )
        return 0


if __name__ == "__main__":
    raise SystemExit(main())