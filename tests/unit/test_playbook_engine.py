"""Tests for the deterministic Training Playbook engine."""

from __future__ import annotations

from copy import deepcopy

import pytest

from src.playbook.engine import analyze
from src.playbook.knowledge import CHECKLIST_ITEMS, KNOWLEDGE_BASE


def base_config():
    return {
        "task": "causal_lm",
        "micro_batch_size": 4,
        "grad_accum_steps": 1,
        "seq_len": 256,
        "peak_lr": 0.0003,
        "warmup_steps": 20,
        "total_steps": 1000,
        "val_interval": 50,
        "checkpoint_interval": 100,
        "weight_decay": 0.1,
        "grad_clip": 1.0,
        "arch": {"max_seq_len": 4096, "vocab_size": 32000},
    }


def base_dataset():
    return {
        "id": "ds-1",
        "name": "Pretend corpus",
        "available": True,
        "train_tokens": 950_000,
        "val_tokens": 50_000,
        "stats": {
            "estimated_total_tokens": 1_000_000,
            "total_samples": 10_000,
            "duplicate_ratio_pct": 0.0,
            "duplicate_samples": 0,
            "empty_samples": 0,
            "sequence_lengths": {"p50": 140, "p95": 220, "p99": 250},
        },
    }


def base_network():
    return {"id": "net-1", "name": "Small LM", "total_parameters": 20_000_000}


def ids(result):
    return {card["rule_id"] for card in result["recommendations"]}


def test_clean_config_has_no_critical_findings():
    result = analyze(config=base_config(), dataset=base_dataset(), network=base_network())
    assert result["counts"]["critical"] == 0
    assert len(result["checklist"]) == len(CHECKLIST_ITEMS)
    assert all(card["evidence"] for card in result["recommendations"])
    assert result["generated_by"].startswith("deterministic rules")


def test_missing_dataset_is_confirmed_and_critical():
    result = analyze(config=base_config(), network=base_network())
    card = next(card for card in result["recommendations"] if card["rule_id"] == "dataset_missing")
    assert card["severity"] == "critical"
    assert card["confirmation"] == "confirmed"
    assert card["confidence"] == "high"


def test_small_corpus_and_few_updates_have_a_concrete_patch():
    dataset = base_dataset()
    dataset["train_tokens"] = 9_000
    dataset["val_tokens"] = 1_000
    dataset["stats"]["estimated_total_tokens"] = 10_000
    config = base_config()
    config["micro_batch_size"] = 16
    config["grad_accum_steps"] = 8
    result = analyze(config=config, dataset=dataset, network=base_network())
    found = ids(result)
    assert "dataset_small" in found
    assert "few_optimizer_updates" in found
    card = next(card for card in result["recommendations"] if card["rule_id"] == "few_optimizer_updates")
    assert card["apply"]["patch"]["grad_accum_steps"] < 8


def test_duplicate_ratio_is_surfaced_with_evidence():
    dataset = base_dataset()
    dataset["stats"]["duplicate_ratio_pct"] = 12.5
    dataset["stats"]["duplicate_samples"] = 1250
    result = analyze(config=base_config(), dataset=dataset, network=base_network())
    card = next(card for card in result["recommendations"] if card["rule_id"] == "duplicate_examples")
    assert card["severity"] == "warning"
    assert any("12.5" in item["value"] for item in card["evidence"])
    assert "duplicates-and-leakage" in card["references"]


def test_learning_rate_outlier_is_a_potential_not_a_verdict():
    config = base_config()
    config["peak_lr"] = 0.2
    result = analyze(config=config, dataset=base_dataset(), network=base_network())
    card = next(card for card in result["recommendations"] if card["rule_id"] == "learning_rate_outlier")
    assert card["confirmation"] == "potential"
    assert card["apply"]["patch"]["peak_lr"] < 0.2


def test_missing_warmup_is_only_suggested_for_long_runs():
    config = base_config()
    config["warmup_steps"] = 0
    result = analyze(config=config, dataset=base_dataset(), network=base_network())
    assert "warmup_missing" in ids(result)
    short = deepcopy(config)
    short["total_steps"] = 100
    result = analyze(config=short, dataset=base_dataset(), network=base_network())
    assert "warmup_missing" not in ids(result)


def test_context_limit_is_a_confirmed_blocker():
    config = base_config()
    config["seq_len"] = 8192
    result = analyze(config=config, dataset=base_dataset(), network=base_network())
    card = next(card for card in result["recommendations"] if card["rule_id"] == "context_too_long")
    assert card["severity"] == "critical"
    assert card["apply"]["patch"]["seq_len"] == 4096


def test_truncation_risk_uses_dataset_p95():
    dataset = base_dataset()
    dataset["stats"]["sequence_lengths"]["p95"] = 900
    result = analyze(config=base_config(), dataset=dataset, network=base_network())
    card = next(card for card in result["recommendations"] if card["rule_id"] == "truncation_risk")
    assert card["apply"]["patch"]["seq_len"] == 1024


def test_metrics_summary_matches_the_monitor_contract():
    metrics = [
        {"step": 10, "train_loss": 2.5, "val_loss": 2.6, "grad_norm": 1.0, "vram_used_gb": 8.0,
         "tok_per_sec": 1200.0, "current_epoch": 0.1, "target_epochs": 3},
        {"step": 20, "train_loss": 2.0, "val_loss": 2.4, "grad_norm": 1.4, "vram_used_gb": 8.5,
         "tok_per_sec": 1180.0, "current_epoch": 0.2, "target_epochs": 3},
        {"step": 30, "train_loss": 2.2, "val_loss": 2.3, "grad_norm": 1.2, "vram_used_gb": 8.2,
         "tok_per_sec": 1190.0, "current_epoch": 0.3, "target_epochs": 3},
    ]
    result = analyze(
        config=base_config(), dataset=base_dataset(), network=base_network(),
        metrics=metrics, live=metrics[-1],
    )
    summary = result["metrics"]
    assert summary["points"] == 3
    assert summary["last_step"] == 30
    assert summary["last_train_loss"] == 2.2
    assert summary["best_train_loss"] == 2.0
    assert summary["last_val_loss"] == 2.3
    assert summary["max_grad_norm"] == 1.4
    assert summary["peak_vram_gb"] == 8.5
    assert summary["tok_per_sec"] == 1190.0
    assert summary["current_epoch"] == 0.3
    assert summary["target_epochs"] == 3


def test_nonfinite_metric_stops_further_live_noise():
    metrics = [
        {"step": 10, "train_loss": 2.0, "val_loss": 2.2, "grad_norm": 1.0},
        {"step": 20, "train_loss": float("nan"), "val_loss": 2.1, "grad_norm": 1.1},
    ]
    result = analyze(
        config=base_config(), dataset=base_dataset(), network=base_network(),
        metrics=metrics, live=metrics[-1],
    )
    card = next(card for card in result["recommendations"] if card["rule_id"] == "nonfinite_metric")
    assert card["severity"] == "critical"
    assert "nan-loss" in card["references"]


def test_gradient_spike_is_compared_with_recent_median():
    metrics = [{"step": index * 10, "train_loss": 2.0, "grad_norm": 1.0} for index in range(1, 8)]
    metrics.append({"step": 80, "train_loss": 2.1, "grad_norm": 500.0})
    result = analyze(
        config=base_config(), dataset=base_dataset(), network=base_network(),
        metrics=metrics, live=metrics[-1],
    )
    card = next(card for card in result["recommendations"] if card["rule_id"] == "gradient_spike")
    assert card["confirmation"] == "confirmed"
    assert any("500" in item["value"] for item in card["evidence"])


def test_validation_divergence_uses_best_and_latest_points():
    metrics = [
        {"step": 50, "train_loss": 1.5, "val_loss": 1.6},
        {"step": 100, "train_loss": 1.1, "val_loss": 1.5},
        {"step": 150, "train_loss": 0.9, "val_loss": 1.7},
    ]
    result = analyze(
        config=base_config(), dataset=base_dataset(), network=base_network(),
        metrics=metrics, live=metrics[-1],
    )
    card = next(card for card in result["recommendations"] if card["rule_id"] == "validation_diverging")
    assert card["confirmation"] == "potential"
    assert "overfitting" in card["references"]


def test_vram_pressure_uses_reported_capacity():
    metrics = [{"step": 10, "train_loss": 2.0, "vram_used_gb": 31.0}]
    result = analyze(
        config=base_config(), dataset=base_dataset(), network=base_network(),
        metrics=metrics, live=metrics[-1],
        hardware={"memory_total_mb": 32768, "memory_used_mb": 31744},
    )
    card = next(card for card in result["recommendations"] if card["rule_id"] == "vram_pressure")
    assert card["severity"] in ("warning", "critical")
    assert "out-of-memory" in card["references"]


def test_perfect_accuracy_is_flagged_as_potential():
    metrics = [{"step": 10, "train_loss": 0.01, "val_loss": 0.02, "val_accuracy": 1.0}]
    result = analyze(
        config=base_config(), dataset=base_dataset(), network=base_network(),
        metrics=metrics, live=metrics[-1],
    )
    card = next(card for card in result["recommendations"] if card["rule_id"] == "perfect_accuracy")
    assert card["confirmation"] == "potential"
    assert "suspiciously-perfect-accuracy" in card["references"]


def test_absent_evidence_is_reported_not_invented():
    result = analyze(config={"task": "causal_lm"})
    assert result["metrics"] is None
    assert result["scope"] == "preflight"
    assert any("No dataset" in item for item in result["limitations"])
    assert any(item["status"] == "unknown" for item in result["checklist"])
    assert all(card["evidence"] for card in result["recommendations"])


def test_every_recommendation_reference_exists_in_the_knowledge_base():
    known = {article["id"] for article in KNOWLEDGE_BASE}
    config = base_config()
    config.update({"peak_lr": 0.2, "warmup_steps": 0, "grad_clip": 0, "checkpoint_interval": 0})
    dataset = base_dataset()
    dataset["stats"]["duplicate_ratio_pct"] = 10
    result = analyze(config=config, dataset=dataset, network=base_network())
    for card in result["recommendations"]:
        assert card["references"]
        assert set(card["references"]).issubset(known), card["rule_id"]
