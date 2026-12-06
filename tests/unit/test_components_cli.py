"""The desktop IPC bridge must mirror the HTTP component endpoints.

If these drift, the Block Library in the desktop app describes a different
registry than the web studio does.
"""

import json
import subprocess
import sys

import pytest

from src.networks import components_cli


def _run_cli(*args, stdin=None):
    return subprocess.run(
        [sys.executable, "-m", "src.networks.components_cli", *args],
        input=stdin,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def test_catalog_returns_every_component():
    snapshot = components_cli.catalog()
    assert snapshot["components"]
    assert snapshot["counts"]["total"] == len(snapshot["components"])
    assert snapshot["categories"]
    # Each component must be renderable by the palette.
    first = snapshot["components"][0]
    for key in ("id", "name", "level", "category", "input_contract", "output_contract"):
        assert key in first


def test_catalog_filters_update_counts():
    filtered = components_cli.catalog(search="attention")
    full = components_cli.catalog()
    assert filtered["counts"]["total"] == len(filtered["components"])
    assert filtered["counts"]["total"] < full["counts"]["total"]
    assert all(
        "attention" in (item["name"] + item["description"] + item["id"] + " ".join(item["tags"])).lower()
        for item in filtered["components"]
    )


def test_legacy_lookup_matches_layer_type():
    full = components_cli.catalog()
    legacy, component_id = next(iter(full["legacy_layer_types"].items()))
    assert components_cli.catalog(legacy=legacy)["id"] == component_id


def test_unknown_component_is_a_clean_error():
    with pytest.raises(components_cli.CommandError) as excinfo:
        components_cli.component("definitely_not_a_component")
    assert excinfo.value.status == 404


def test_preview_counts_parameters_like_the_api():
    result = components_cli.preview({"component_id": "rmsnorm", "config": {"d_model": 64}})
    assert result["valid"] is True
    assert result["errors"] == []
    assert result["parameter_count"] > 0
    assert result["normalized_config"]["d_model"] == 64


def test_preview_reports_config_errors_instead_of_failing():
    result = components_cli.preview({"component_id": "rmsnorm", "config": {"d_model": "wide"}})
    assert result["valid"] is False
    assert result["errors"]
    assert result["parameter_count"] == 0


def test_cli_round_trips_json_over_stdio(tmp_path):
    catalog = _run_cli("catalog")
    assert catalog.returncode == 0, catalog.stderr
    assert json.loads(catalog.stdout)["counts"]["total"] > 0

    preview = _run_cli("preview", stdin=json.dumps({"component_id": "rmsnorm"}))
    assert preview.returncode == 0, preview.stderr
    assert json.loads(preview.stdout)["valid"] is True

    missing = _run_cli("component", "nope")
    assert missing.returncode == 1
    payload = json.loads(missing.stdout)
    assert payload["status"] == 404
    assert "error" in payload
