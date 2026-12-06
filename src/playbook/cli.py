"""JSON stdin/stdout bridge used by the Tauri desktop shell.

Browser mode talks to the aiohttp API. Desktop mode does not run that server,
so the same deterministic engine is called from this small CLI. Lessons use
the separate src.worker.lesson_ops bridge. This module never calls a model or
the network.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict


def _emit(payload: Dict[str, Any]) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, allow_nan=False))
    sys.stdout.flush()


def _catalog() -> Dict[str, Any]:
    from .knowledge import (
        CATEGORIES,
        CHECKLIST_ITEMS,
        EVIDENCE_GUIDE,
        KNOWLEDGE_BASE,
        SEVERITY_GUIDE,
    )

    return {
        "schema_version": 1,
        "categories": CATEGORIES,
        "checklist": CHECKLIST_ITEMS,
        "knowledge": KNOWLEDGE_BASE,
        "severity_guide": SEVERITY_GUIDE,
        "evidence_guide": EVIDENCE_GUIDE,
    }


def _analyze(config, dataset, network, run, metrics, live, hardware) -> Dict[str, Any]:
    from .engine import analyze

    result = analyze(
        config=config if isinstance(config, dict) else {},
        dataset=dataset if isinstance(dataset, dict) else None,
        network=network if isinstance(network, dict) else None,
        run=run if isinstance(run, dict) else None,
        metrics=metrics if isinstance(metrics, list) else None,
        live=live if isinstance(live, dict) else None,
        hardware=hardware if isinstance(hardware, dict) else None,
    )
    result.pop("knowledge", None)
    return result


def _analyze_from_store(payload: Dict[str, Any], db_path: str | None) -> Dict[str, Any]:
    if db_path:
        os.environ["LLMMAKER_DB_PATH"] = str(Path(db_path))
    from ..datasets.manager import DatasetManager
    from ..db.database import StudioDatabase
    from ..networks.estimator import ParameterCalculator
    from ..networks.registry import NetworkRegistry

    db = StudioDatabase(Path(db_path)) if db_path else StudioDatabase()
    workspace = str(payload.get("workspace_id") or "default")
    run_id = str(payload.get("run_id") or "").strip() or None
    run = db.get_run(run_id) if run_id else None
    if run_id and not run:
        raise ValueError(f"Run '{run_id}' was not found.")
    if run and str(run.get("workspace_id") or "default") != workspace:
        raise ValueError("Run belongs to a different workspace.")

    config = dict(payload.get("config") or {})
    stored = run.get("config") if isinstance((run or {}).get("config"), dict) else {}
    for key, value in stored.items():
        config.setdefault(key, value)
    arch = config.get("arch") if isinstance(config.get("arch"), dict) else {}
    dataset_id = (
        str(payload.get("dataset_id") or "").strip()
        or str(config.get("selectedDataset") or config.get("dataset_id") or "").strip()
        or str((run or {}).get("dataset_id") or "").strip()
        or None
    )
    network_id = (
        str(payload.get("network_id") or "").strip()
        or str(config.get("selectedNetwork") or config.get("network_id") or "").strip()
        or str(arch.get("id") or "").strip()
        or None
    )
    dataset = DatasetManager(db=db).get_dataset_details(dataset_id, workspace_id=workspace) if dataset_id else None
    network = NetworkRegistry().get_network(network_id) if network_id else None
    if isinstance(network, dict) and not network.get("total_parameters"):
        try:
            total = ParameterCalculator.calculate(network).get("total_parameters")
            if total:
                network["total_parameters"] = total
        except Exception:
            pass
    metrics = db.get_metrics(run_id, max_points=5000) if run_id else []
    result = _analyze(
        config,
        dataset,
        network,
        run,
        metrics,
        payload.get("live") if isinstance(payload.get("live"), dict) else None,
        payload.get("hardware") if isinstance(payload.get("hardware"), dict) else None,
    )
    result["context"]["workspace_id"] = workspace
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--action", required=True, choices=["analyze", "catalog"])
    parser.add_argument("--db", default="")
    args = parser.parse_args()
    try:
        if args.action == "catalog":
            _emit({"ok": True, "data": _catalog()})
            return 0
        raw = sys.stdin.read()
        payload = json.loads(raw or "{}")
        if not isinstance(payload, dict):
            raise ValueError("Input must be a JSON object.")
        if payload.get("load_from_store"):
            data = _analyze_from_store(payload, args.db or None)
        else:
            data = _analyze(
                payload.get("config"),
                payload.get("dataset"),
                payload.get("network"),
                payload.get("run"),
                payload.get("metrics"),
                payload.get("live"),
                payload.get("hardware"),
            )
        _emit({"ok": True, "data": data})
        return 0
    except Exception as exc:  # noqa: BLE001 - process boundary returns one JSON error
        _emit({"ok": False, "error": str(exc) or exc.__class__.__name__})
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
