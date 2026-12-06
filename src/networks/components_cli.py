"""JSON stdin/stdout bridge for the Network Studio component registry.

The Tauri desktop shell has no Python HTTP server (the frontend is a static
export), so the Block Library cannot call `/api/networks/components`. The
desktop IPC commands spawn this module instead, reusing exactly the same
registry code and preview semantics as `src.dashboard.server` so desktop and
web studio cannot drift.

Usage::

    python -m src.networks.components_cli catalog [--level L] [--category C] [--search S] [--legacy T]
    python -m src.networks.components_cli component <component_id>
    echo '{"component_id": "...", "config": {...}}' | python -m src.networks.components_cli preview
"""

from __future__ import annotations

import json
import sys
from typing import Any, Dict, List, Optional

from .component_catalog import (
    build_component,
    catalog_snapshot,
    component_config_errors,
    component_for_legacy_layer_type,
    get_component,
    module_parameter_breakdown,
    normalize_config,
)


class CommandError(Exception):
    """A user-facing failure, reported on stdout as {"error": ...}."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


def _counts(components: List[Dict[str, Any]]) -> Dict[str, int]:
    return {
        "total": len(components),
        "layer": sum(1 for item in components if item["level"] == "layer"),
        "module": sum(1 for item in components if item["level"] == "module"),
        "architecture": sum(1 for item in components if item["level"] == "architecture"),
    }


def catalog(
    level: Optional[str] = None,
    category: Optional[str] = None,
    search: Optional[str] = None,
    legacy: Optional[str] = None,
) -> Dict[str, Any]:
    """Mirror of `handle_list_network_components`."""
    snapshot = catalog_snapshot()
    if legacy:
        entry = component_for_legacy_layer_type(legacy)
        if not entry:
            raise CommandError(f"Unknown legacy layer type: {legacy}", status=404)
        return entry

    level = (level or "").strip().lower()
    category = (category or "").strip().lower()
    search = (search or "").strip().lower()

    components = snapshot["components"]
    if level:
        components = [item for item in components if item["level"] == level]
    if category:
        components = [item for item in components if item["category"] == category]
    if search:
        needle = search
        components = [
            item
            for item in components
            if needle in item["name"].lower()
            or needle in item["description"].lower()
            or any(needle in tag.lower() for tag in item["tags"])
            or needle in item["id"].lower()
        ]
    if level or category or search:
        snapshot["components"] = components
        snapshot["counts"] = _counts(components)
    return snapshot


def component(component_id: str) -> Dict[str, Any]:
    """Mirror of `handle_get_network_component`."""
    component_id = (component_id or "").strip()
    if not component_id:
        raise CommandError("component_id is required")
    try:
        return get_component(component_id)
    except KeyError:
        raise CommandError(f"Unknown component: {component_id}", status=404) from None


def preview(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Mirror of `handle_preview_network_component`.

    Every branch returns a result object (even for invalid drawings) so the
    palette can show the reported errors instead of a generic transport error.
    """
    component_id = str(payload.get("component_id") or "").strip()
    if not component_id:
        raise CommandError("component_id is required")
    raw_config = payload.get("config")
    if raw_config is not None and not isinstance(raw_config, dict):
        raise CommandError("config must be an object")

    try:
        entry = get_component(component_id)
    except KeyError:
        raise CommandError(f"Unknown component: {component_id}", status=404) from None

    def invalid(errors: List[str], config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "component_id": component_id,
            "valid": False,
            "errors": errors,
            "parameter_count": 0,
            "parameter_breakdown": {},
        }
        if config is not None:
            result["normalized_config"] = config
        return result

    try:
        config = normalize_config(component_id, raw_config)
    except ValueError as exc:
        return invalid([str(exc)])

    errors = component_config_errors(component_id, config)
    if errors:
        return invalid(errors, config)

    try:
        module = build_component(component_id, config)
        parameter_count = sum(parameter.numel() for parameter in module.parameters())
        breakdown = module_parameter_breakdown(module)
    except Exception as exc:  # noqa: BLE001 - mirror the HTTP handler's catch-all
        return invalid([f"Could not instantiate the PyTorch module: {exc}"], config)

    return {
        "component_id": component_id,
        "valid": True,
        "errors": [],
        "normalized_config": config,
        "parameter_count": parameter_count,
        "parameter_breakdown": breakdown,
        "input_contract": entry["input_contract"],
        "output_contract": entry["output_contract"],
        "children": entry["children"],
        "pytorch_reference": entry["pytorch_reference"],
    }


def _option(argv: List[str], name: str) -> Optional[str]:
    if name in argv:
        index = argv.index(name)
        if index + 1 >= len(argv):
            raise CommandError(f"{name} requires a value")
        return argv[index + 1]
    return None


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    action = argv[0] if argv else ""
    try:
        if action == "catalog":
            result = catalog(
                level=_option(argv, "--level"),
                category=_option(argv, "--category"),
                search=_option(argv, "--search"),
                legacy=_option(argv, "--legacy"),
            )
        elif action == "component":
            if len(argv) < 2:
                raise CommandError("component id is required")
            result = component(argv[1])
        elif action == "preview":
            try:
                payload = json.load(sys.stdin)
            except Exception:
                raise CommandError("Invalid JSON") from None
            if not isinstance(payload, dict):
                raise CommandError("Expected a JSON object")
            result = preview(payload)
        else:
            raise CommandError(f"Unknown action: {action or '(missing)'}")
    except CommandError as exc:
        json.dump({"error": str(exc), "status": exc.status}, sys.stdout, ensure_ascii=False)
        sys.stdout.write("\n")
        return 1
    except Exception as exc:  # noqa: BLE001 - surface any registry error to the UI
        json.dump({"error": str(exc), "status": 500}, sys.stdout, ensure_ascii=False)
        sys.stdout.write("\n")
        return 1

    json.dump(result, sys.stdout, ensure_ascii=False)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
