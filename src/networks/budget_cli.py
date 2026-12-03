"""JSON stdin/stdout bridge for the architecture budget solver.

The desktop IPC command spawns this module so the parameter-budget planner
uses exactly the same formulas as the HTTP API and the live estimator.
"""

from __future__ import annotations

import json
import sys
from typing import Any, Dict

from .estimator import BudgetAssistant


def _parse_target(raw: Any) -> int:
    if isinstance(raw, str):
        cleaned = raw.strip().lower().replace(",", "").replace("_", "").replace(" ", "")
        multiplier = 1
        if cleaned.endswith("b"):
            multiplier, cleaned = 1_000_000_000, cleaned[:-1]
        elif cleaned.endswith("m"):
            multiplier, cleaned = 1_000_000, cleaned[:-1]
        elif cleaned.endswith("k"):
            multiplier, cleaned = 1_000, cleaned[:-1]
        return int(float(cleaned) * multiplier)
    return int(raw)


def recommend(payload: Dict[str, Any]) -> Dict[str, Any]:
    data = dict(payload or {})
    raw_target = data.pop("target_params", data.pop("target_parameters", None))
    if raw_target is None:
        raise ValueError("target_params is required")
    architecture = data.pop("architecture", None)
    if not isinstance(architecture, dict):
        architecture = data.pop("config", None)
    if not isinstance(architecture, dict):
        architecture = {}
    return BudgetAssistant.recommend(
        _parse_target(raw_target),
        architecture=architecture,
        **data,
    )


def main() -> int:
    try:
        payload = json.load(sys.stdin)
        result = recommend(payload)
    except Exception as exc:
        json.dump({"error": str(exc)}, sys.stdout, ensure_ascii=False)
        sys.stdout.write("\n")
        return 1
    json.dump(result, sys.stdout, ensure_ascii=False)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
