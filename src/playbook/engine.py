"""Deterministic Training Playbook diagnostics.

The engine is deliberately pure: it receives configuration, dataset metadata,
network metadata, recorded metrics, and (optionally) the worker's live metric
snapshot.  It does not read files, call an LLM, or invent missing data.  Every
statement in a recommendation can be traced to one of the evidence entries the
engine emits.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .knowledge import CHECKLIST_ITEMS, KNOWLEDGE_BASE


SEVERITY_ORDER = {"critical": 0, "warning": 1, "suggestion": 2, "info": 3}
CONFIDENCE_ORDER = {"high": 0, "medium": 1, "low": 2}

# Common ranges used only to ask a question, never to declare a run wrong.
TASK_LR_RANGES: Dict[str, Tuple[float, float]] = {
    "causal_lm": (5e-5, 1e-2),
    "masked_lm": (5e-5, 1e-2),
    "instruction_sft": (1e-5, 1e-3),
    "chat_sft": (1e-5, 1e-3),
    "dpo": (5e-6, 5e-4),
    "orpo": (5e-6, 5e-4),
    "simpo": (5e-6, 5e-4),
    "grpo": (5e-6, 5e-4),
    "classification": (1e-5, 1e-3),
    "regression": (1e-5, 1e-3),
}


def _finite(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _int(value: Any) -> Optional[int]:
    number = _finite(value)
    if number is None or not number.is_integer():
        return None
    return int(number)


def _one(*values: Any) -> Any:
    for value in values:
        if value is not None and value != "":
            return value
    return None


def _cfg_num(config: Dict[str, Any], *keys: str) -> Optional[float]:
    for key in keys:
        value = _finite(config.get(key))
        if value is not None:
            return value
    return None


def _cfg_int(config: Dict[str, Any], *keys: str) -> Optional[int]:
    for key in keys:
        value = _int(config.get(key))
        if value is not None:
            return value
    return None


def _pct(part: Optional[float], whole: Optional[float]) -> Optional[float]:
    if part is None or whole is None or whole <= 0:
        return None
    return (part / whole) * 100.0


def _median(values: Sequence[float]) -> Optional[float]:
    clean = sorted(value for value in values if math.isfinite(value))
    if not clean:
        return None
    middle = len(clean) // 2
    if len(clean) % 2:
        return clean[middle]
    return (clean[middle - 1] + clean[middle]) / 2.0


def _next_power_of_two(value: float, minimum: int = 64, maximum: Optional[int] = None) -> int:
    target = max(minimum, int(math.ceil(value)))
    power = 1 << max(0, (target - 1).bit_length())
    if maximum is not None:
        power = min(power, maximum)
    return power


def _fmt_int(value: Optional[float]) -> str:
    if value is None:
        return "not available"
    return f"{int(round(value)):,}"


def _fmt_num(value: Optional[float], digits: int = 4) -> str:
    if value is None:
        return "not available"
    return f"{value:,.{digits}f}"


def _fmt_pct(value: Optional[float], digits: int = 1) -> str:
    return "not available" if value is None else f"{value:.{digits}f}%"


def _task(config: Dict[str, Any], run: Optional[Dict[str, Any]]) -> str:
    task = _one(
        config.get("task"),
        config.get("task_type"),
        config.get("phase"),
        (run or {}).get("current_phase"),
    )
    return str(task or "causal_lm").lower()


def _config_sections(config: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    arch = config.get("arch") if isinstance(config.get("arch"), dict) else {}
    opt = config.get("opt") if isinstance(config.get("opt"), dict) else {}
    es = config.get("es") if isinstance(config.get("es"), dict) else {}
    return arch, opt, es


def _world_size(config: Dict[str, Any]) -> int:
    explicit = _cfg_int(config, "world_size", "cluster_world_size")
    if explicit and explicit > 0:
        return explicit
    if config.get("is_cluster"):
        return max(1, explicit or 1)
    if config.get("use_multi_gpu") or config.get("useMultiGpu"):
        device_ids = config.get("device_ids") or config.get("selectedGpuIds")
        if isinstance(device_ids, str):
            count = len([part for part in device_ids.split(",") if part.strip()])
        elif isinstance(device_ids, list):
            count = len(device_ids)
        else:
            count = 0
        return max(1, count or 2)
    return 1


def _dataset_tokens(dataset: Optional[Dict[str, Any]]) -> Optional[int]:
    if not dataset:
        return None
    for key in ("total_tokens", "token_count", "estimated_total_tokens"):
        value = _int(dataset.get(key))
        if value and value > 0:
            return value
    stats = dataset.get("stats") if isinstance(dataset.get("stats"), dict) else {}
    for key in ("estimated_total_tokens", "total_tokens"):
        value = _int(stats.get(key))
        if value and value > 0:
            return value
    return None


def _dataset_stats(dataset: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not dataset:
        return {}
    stats = dataset.get("stats")
    if isinstance(stats, dict):
        return stats
    analysis = dataset.get("analysis")
    return analysis if isinstance(analysis, dict) else {}


def _dataset_split(dataset: Optional[Dict[str, Any]], task: str) -> Tuple[Optional[int], Optional[int], str]:
    """Returns (train_tokens, val_tokens, source). Uses loader behavior when needed."""
    if not dataset:
        return None, None, "no dataset"
    total = _dataset_tokens(dataset)
    train = _int(dataset.get("train_tokens"))
    val = _int(dataset.get("val_tokens"))
    if train and val and train > 0 and val > 0:
        return train, val, "registry metadata"
    if not total:
        return None, None, "token count unavailable"
    ratio = 0.10 if task in ("classification", "regression") else 0.05
    held_out = max(1, int(total * ratio))
    return max(0, total - held_out), held_out, f"loader {int(ratio * 100)}% holdout"


def _normalise_config(config: Optional[Dict[str, Any]], run: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    raw = dict(config or {})
    run_config = (run or {}).get("config")
    if isinstance(run_config, dict):
        # Older runs stored only arch/opt/es. Fill missing top-level keys from
        # the stored sections without overwriting a complete draft payload.
        for key, value in run_config.items():
            raw.setdefault(key, value)
        for section in ("arch", "opt", "es"):
            if isinstance(run_config.get(section), dict):
                raw[section] = {**run_config[section], **(raw.get(section) or {})}
    arch, opt, es = _config_sections(raw)
    for section in (arch, opt, es):
        for key, value in section.items():
            raw.setdefault(key, value)

    def first(*keys: str) -> Any:
        return _one(*(raw.get(key) for key in keys))

    normalised = dict(raw)
    task_name = _one(raw.get("task"), raw.get("task_type"), raw.get("selectedTask"), raw.get("phase")) or "causal_lm"
    normalised.update(
        {
            "task": str(task_name).lower(),
            "micro_batch_size": _cfg_int(raw, "micro_batch_size", "microBatchSize", "batch_size", "per_device_train_batch_size"),
            "grad_accum_steps": _cfg_int(raw, "grad_accum_steps", "gradAccumSteps", "gradient_accumulation_steps", "accumulate_grad_batches"),
            "seq_len": _cfg_int(raw, "seq_len", "seqLen", "max_seq_len", "sequence_length"),
            "peak_lr": _cfg_num(raw, "peak_lr", "peakLr", "learning_rate", "lr"),
            "muon_lr": _cfg_num(raw, "muon_lr", "muonLr"),
            "adamw_lr": _cfg_num(raw, "adamw_lr", "adamwLr"),
            "min_lr": _cfg_num(raw, "min_lr", "minLr"),
            "warmup_steps": _cfg_int(raw, "warmup_steps", "warmupSteps"),
            "stable_steps": _cfg_int(raw, "stable_steps", "stableSteps"),
            "total_steps": _cfg_int(raw, "total_steps", "totalSteps"),
            "target_epochs": _cfg_num(raw, "target_epochs", "targetEpochs"),
            "val_interval": _cfg_int(raw, "val_interval", "valInterval", "validation_interval", "eval_interval", "eval_frequency"),
            "checkpoint_interval": _cfg_int(raw, "checkpoint_interval", "chkInterval", "save_interval", "save_freq"),
            "grad_clip": _cfg_num(raw, "grad_clip", "gradClip", "max_grad_norm"),
            "weight_decay": _cfg_num(raw, "weight_decay", "weightDecay"),
            "scheduler": first("scheduler", "schedulerType", "lr_scheduler_type", "scheduler_type"),
            "optimizer": first("optimizer", "optimizerType", "optim"),
            "precision": first("precision", "dtype", "mixed_precision"),
            "early_stopping": bool(first("early_stopping", "earlyStoppingEnabled") or False),
            "patience": _cfg_int(raw, "patience") or 3,
            "world_size": _world_size(raw),
            "resume_checkpoint": first("resume_checkpoint", "resumeCheckpoint"),
            "network_id": first("network_id", "selectedNetwork", "selected_network") or arch.get("id"),
            "dataset_id": first("dataset_id", "dataset_source", "selectedDataset", "dataset"),
        }
    )
    normalised["arch"] = arch
    normalised["opt"] = opt
    normalised["es"] = es
    return normalised


def _metric_rows(metrics: Optional[Sequence[Dict[str, Any]]], live: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for raw in metrics or []:
        if not isinstance(raw, dict):
            continue
        row = dict(raw)
        step = _int(row.get("step"))
        if step is None:
            continue
        if not isinstance(row.get("train_loss"), (int, float)):
            row["train_loss"] = row.get("loss")
        if not isinstance(row.get("val_loss"), (int, float)):
            row["val_loss"] = row.get("latest_val_loss")
        rows.append(row)
    rows.sort(key=lambda row: int(row.get("step") or 0))
    if live:
        step = _int(live.get("step"))
        if step is not None:
            row = {
                "step": step,
                "train_loss": _one(live.get("train_loss"), live.get("loss")),
                "val_loss": _one(live.get("val_loss"), live.get("latest_val_loss")),
                "grad_norm": live.get("grad_norm"),
                "muon_lr": live.get("muon_lr"),
                "adamw_lr": live.get("adamw_lr"),
                "learning_rate": _one(live.get("learning_rate"), live.get("lr")),
                "vram_used_gb": _one(live.get("vram_used_gb"), live.get("memory_allocated_mb", 0) / 1024 if _finite(live.get("memory_allocated_mb")) else None),
                "tok_per_sec": _one(live.get("tok_per_sec"), live.get("tokens_per_second")),
                "step_time_ms": live.get("step_time_ms"),
                "tokens": _one(live.get("tokens"), live.get("tokens_seen")),
                "timestamp": live.get("timestamp"),
                "sched_phase": live.get("sched_phase"),
                "sched_factor": live.get("sched_factor"),
                "train_accuracy": _one(live.get("train_accuracy"), live.get("train_acc"), live.get("accuracy")),
                "val_accuracy": _one(live.get("val_accuracy"), live.get("val_acc")),
                "total_steps": live.get("total_steps"),
                "current_epoch": live.get("current_epoch"),
                "target_epochs": live.get("target_epochs"),
                "epoch_pct": live.get("epoch_pct"),
            }
            rows = [existing for existing in rows if int(existing.get("step") or 0) != step]
            rows.append(row)
            rows.sort(key=lambda item: int(item.get("step") or 0))
    return rows


def _summary(rows: Sequence[Dict[str, Any]], total_steps: Optional[int]) -> Optional[Dict[str, Any]]:
    if not rows:
        return None
    steps = [int(row.get("step") or 0) for row in rows]
    train_pairs = [(int(row["step"]), _finite(row.get("train_loss"))) for row in rows if _finite(row.get("train_loss")) is not None]
    val_pairs = [(int(row["step"]), _finite(row.get("val_loss"))) for row in rows if _finite(row.get("val_loss")) is not None]
    grad_values = [_finite(row.get("grad_norm")) for row in rows if _finite(row.get("grad_norm")) is not None]
    vram_values = [_finite(row.get("vram_used_gb")) for row in rows if _finite(row.get("vram_used_gb")) is not None]
    tok_values = [_finite(row.get("tok_per_sec")) for row in rows if _finite(row.get("tok_per_sec")) is not None]
    best_val = min(val_pairs, key=lambda pair: pair[1]) if val_pairs else None
    best_train = min(train_pairs, key=lambda pair: pair[1]) if train_pairs else None
    latest_train = train_pairs[-1] if train_pairs else None
    latest_val = val_pairs[-1] if val_pairs else None
    last = rows[-1]
    accuracy = _finite(last.get("train_accuracy"))
    val_accuracy = _finite(last.get("val_accuracy"))
    return {
        "first_step": steps[0],
        "last_step": steps[-1],
        "points": len(rows),
        "first_train_loss": train_pairs[0][1] if train_pairs else None,
        "last_train_loss": latest_train[1] if latest_train else None,
        "best_train_loss": best_train[1] if best_train else None,
        "best_val_loss": best_val[1] if best_val else None,
        "best_val_step": best_val[0] if best_val else None,
        "last_val_loss": latest_val[1] if latest_val else None,
        "last_val_step": latest_val[0] if latest_val else None,
        "train_accuracy": accuracy,
        "val_accuracy": val_accuracy,
        "grad_norm": _finite(last.get("grad_norm")),
        "max_grad_norm": max(grad_values) if grad_values else None,
        "median_grad_norm": _median(grad_values) if grad_values else None,
        "vram_used_gb": _finite(last.get("vram_used_gb")),
        "peak_vram_gb": max(vram_values) if vram_values else None,
        "tok_per_sec": _finite(last.get("tok_per_sec")),
        "steps_per_second": None,
        "last_timestamp": _finite(last.get("timestamp")),
        "learning_rate": _finite(last.get("muon_lr")) or _finite(last.get("adamw_lr")) or _finite(last.get("learning_rate")),
        "sched_phase": last.get("sched_phase"),
        "sched_factor": _finite(last.get("sched_factor")),
        "total_steps": total_steps,
        "progress_pct": _pct(latest_train[0] if latest_train else steps[-1], total_steps),
        "current_epoch": _finite(last.get("current_epoch")),
        "target_epochs": _int(last.get("target_epochs")),
        "epoch_pct": _finite(last.get("epoch_pct")),
        "train_series": train_pairs,
        "val_series": val_pairs,
        "grad_series": grad_values,
        "tok_series": tok_values,
    }


def _series(rows: Sequence[Dict[str, Any]], target: int = 140) -> List[Dict[str, Any]]:
    if not rows:
        return []
    if len(rows) <= target:
        selected = list(rows)
    else:
        indices = sorted({round(index * (len(rows) - 1) / (target - 1)) for index in range(target)})
        selected = [rows[index] for index in indices]
    result: List[Dict[str, Any]] = []
    for row in selected:
        point: Dict[str, Any] = {"step": int(row.get("step") or 0)}
        for key in ("train_loss", "val_loss", "grad_norm", "vram_used_gb", "tok_per_sec"):
            value = _finite(row.get(key))
            if value is not None:
                point[key] = value
        lr = _finite(row.get("muon_lr")) or _finite(row.get("adamw_lr")) or _finite(row.get("learning_rate"))
        if lr is not None:
            point["learning_rate"] = lr
        if point.keys() - {"step"}:
            result.append(point)
    return result


def _hardware_view(hardware: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    raw = hardware or {}
    total = _finite(raw.get("memory_total_mb")) or _finite(raw.get("total_vram_mb"))
    used = _finite(raw.get("memory_used_mb")) or _finite(raw.get("used_vram_mb"))
    return {
        "name": raw.get("device_name") or raw.get("gpu_name") or raw.get("name"),
        "total_mb": total,
        "used_mb": used,
        "free_mb": max(0.0, total - used) if total is not None and used is not None else None,
        "gpu_util_pct": _finite(raw.get("gpu_utilization_pct")) or _finite(raw.get("gpu_util_percent")),
        "cpu_threads": _int(raw.get("cpu_threads")),
        "cuda_available": raw.get("cuda_available"),
    }


def build_context(
    *,
    config: Optional[Dict[str, Any]] = None,
    dataset: Optional[Dict[str, Any]] = None,
    network: Optional[Dict[str, Any]] = None,
    run: Optional[Dict[str, Any]] = None,
    metrics: Optional[Sequence[Dict[str, Any]]] = None,
    live: Optional[Dict[str, Any]] = None,
    hardware: Optional[Dict[str, Any]] = None,
    now: Optional[float] = None,
) -> Dict[str, Any]:
    cfg = _normalise_config(config, run)
    arch = cfg.get("arch") if isinstance(cfg.get("arch"), dict) else {}
    if network:
        arch = {**arch, **network}
    params = _int(network.get("total_parameters")) if network else None
    params = params or _int(arch.get("total_parameters")) or _int(cfg.get("total_parameters"))
    target_params = _cfg_int(cfg, "target_params", "target_parameters", "desired_parameters")
    stats = _dataset_stats(dataset)
    length_stats = stats.get("sequence_lengths") if isinstance(stats.get("sequence_lengths"), dict) else {}
    train_tokens, val_tokens, split_source = _dataset_split(dataset, str(cfg.get("task") or "causal_lm"))
    micro = _cfg_int(cfg, "micro_batch_size")
    accum = _cfg_int(cfg, "grad_accum_steps")
    seq_len = _cfg_int(cfg, "seq_len")
    world = max(1, _int(cfg.get("world_size")) or 1)
    samples_per_step = micro * accum * world if micro and accum else None
    tokens_per_step = samples_per_step * seq_len if samples_per_step and seq_len else None
    updates_per_epoch = None
    if train_tokens and tokens_per_step and tokens_per_step > 0:
        updates_per_epoch = int(train_tokens // tokens_per_step)
    total_steps = _cfg_int(cfg, "total_steps")
    steps_source = "configured"
    if total_steps is None and updates_per_epoch and cfg.get("target_epochs"):
        total_steps = max(1, int(math.ceil(updates_per_epoch * float(cfg["target_epochs"]))))
        steps_source = "derived from epochs"
    max_seq = (
        _cfg_int(arch, "max_seq_len", "max_position_embeddings", "context_length", "max_context")
        or _cfg_int(cfg, "max_seq_len", "max_position_embeddings")
    )
    rows = _metric_rows(metrics, live)
    summary = _summary(rows, total_steps)
    hw = _hardware_view(hardware)
    limitations: List[str] = []
    if not run:
        limitations.append("No saved run is selected. This analysis uses the current training form and the selected dataset/network.")
    if micro is None or accum is None or seq_len is None:
        limitations.append("Batch, accumulation, or sequence length is not recorded for this run, so derived throughput checks are unavailable.")
    if not dataset:
        limitations.append("No dataset metadata is available.")
    elif not _dataset_tokens(dataset):
        limitations.append("The dataset does not expose a token estimate.")
    if not params:
        limitations.append("The model parameter count is not available.")
    if summary is None:
        limitations.append("No metric samples are available for this run.")
    if hw["total_mb"] is None:
        limitations.append("GPU capacity was not reported.")
    if not stats:
        limitations.append("Dataset quality statistics are not available.")
    return {
        "config": cfg,
        "dataset": dataset,
        "network": network,
        "run": run,
        "metrics_rows": rows,
        "metrics_summary": summary,
        "hardware": hw,
        "arch": arch,
        "params": params,
        "target_params": target_params,
        "dataset_stats": stats,
        "length_stats": length_stats,
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "split_source": split_source,
        "micro_batch_size": micro,
        "grad_accum_steps": accum,
        "seq_len": seq_len,
        "world_size": world,
        "samples_per_step": samples_per_step,
        "tokens_per_step": tokens_per_step,
        "updates_per_epoch": updates_per_epoch,
        "total_steps": total_steps,
        "steps_source": steps_source,
        "max_seq": max_seq,
        "limitations": limitations,
        "generated_at": time.time() if now is None else now,
    }


def _check(status: str, value: str, detail: str, kb_refs: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    return {"status": status, "value": value, "detail": detail, "kb_refs": list(kb_refs or [])}


def _checklist(ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    cfg = ctx["config"]
    stats = ctx["dataset_stats"]
    lengths = ctx["length_stats"]
    hw = ctx["hardware"]
    dataset = ctx["dataset"]
    params = ctx["params"]
    train_tokens = ctx["train_tokens"]
    val_tokens = ctx["val_tokens"]
    total_steps = ctx["total_steps"]
    val_interval = _cfg_int(cfg, "val_interval")
    chk_interval = _cfg_int(cfg, "checkpoint_interval")
    micro = ctx["micro_batch_size"]
    accum = ctx["grad_accum_steps"]
    seq_len = ctx["seq_len"]
    max_seq = ctx["max_seq"]
    lr = _cfg_num(cfg, "peak_lr")
    task = str(cfg.get("task") or "causal_lm")
    statuses: Dict[str, Dict[str, Any]] = {}

    if dataset is None:
        statuses["dataset_available"] = _check("unknown", "No dataset selected", "Choose a dataset to inspect availability.", ["empty-or-malformed-records"])
    elif dataset.get("available") is False:
        statuses["dataset_available"] = _check("attention", "Missing from disk", str(dataset.get("missing_reason") or "NeuralFoundry cannot resolve the dataset file or token cache."), ["empty-or-malformed-records"])
    else:
        statuses["dataset_available"] = _check("pass", "Available", "The dataset is registered and resolvable.")

    if val_tokens is None:
        statuses["train_val_split"] = _check("unknown", "Split unavailable", "Token counts are not available for this dataset.", ["split-not-representative"])
    elif val_tokens <= 0:
        statuses["train_val_split"] = _check("attention", "No held-out tokens", "Validation loss cannot measure generalization without a held-out split.", ["split-not-representative"])
    elif val_tokens < 4096:
        statuses["train_val_split"] = _check("pass", f"{_fmt_int(val_tokens)} val tokens", f"Estimated from {ctx['split_source']}. Small holdouts can be noisy.", ["split-not-representative"])
    else:
        statuses["train_val_split"] = _check("pass", f"{_fmt_int(val_tokens)} val tokens", f"Estimated from {ctx['split_source']}.")

    if train_tokens is None:
        statuses["dataset_size"] = _check("unknown", "Token count unavailable", "Use Dataset details to inspect the token estimate.", ["dataset-too-small"])
    else:
        ratio = (train_tokens / params) if params else None
        if ratio is None:
            detail = f"{_fmt_int(train_tokens)} training tokens. Parameter count is unavailable for a tokens-per-parameter check."
            statuses["dataset_size"] = _check("unknown", f"{_fmt_int(train_tokens)} tokens", detail, ["dataset-too-small"])
        elif ratio < 1:
            statuses["dataset_size"] = _check("attention", f"{ratio:.2f} tokens / param", "Very little data per parameter; the model may not see enough distinct examples.", ["dataset-too-small", "underfitting-high-loss"])
        else:
            statuses["dataset_size"] = _check("pass", f"{ratio:.1f} tokens / param", f"{_fmt_int(train_tokens)} training tokens for {_fmt_int(params)} parameters.")

    duplicate_ratio = _finite(stats.get("duplicate_ratio_pct"))
    if duplicate_ratio is None:
        statuses["duplicate_examples"] = _check("unknown", "Not measured", "Dataset statistics do not include a duplicate ratio.", ["duplicates-and-leakage"])
    elif duplicate_ratio > 5:
        statuses["duplicate_examples"] = _check("attention", _fmt_pct(duplicate_ratio), "Above 5% duplicates; check whether validation examples also leaked into training.", ["duplicates-and-leakage"])
    elif duplicate_ratio > 0:
        statuses["duplicate_examples"] = _check("pass", _fmt_pct(duplicate_ratio), "Some duplicates exist; inspect them if validation looks unusually good.", ["duplicates-and-leakage"])
    else:
        statuses["duplicate_examples"] = _check("pass", "0%", "No duplicate samples were detected in the analysed sample.")

    empty = _int(stats.get("empty_samples"))
    total_samples = _int(stats.get("total_samples"))
    empty_ratio = _pct(float(empty or 0), float(total_samples or 0)) if empty is not None and total_samples else None
    if empty is None:
        statuses["empty_sequences"] = _check("unknown", "Not measured", "Dataset statistics do not include empty-record counts.", ["empty-or-malformed-records"])
    elif empty > 0 and (empty_ratio or 0) > 0.5:
        statuses["empty_sequences"] = _check("attention", f"{empty:,} ({_fmt_pct(empty_ratio)})", "Empty records can waste batches or produce undefined loss.", ["empty-or-malformed-records"])
    elif empty > 0:
        statuses["empty_sequences"] = _check("pass", f"{empty:,} ({_fmt_pct(empty_ratio)})", "A small number of empty records was detected; inspect them before a long run.", ["empty-or-malformed-records"])
    else:
        statuses["empty_sequences"] = _check("pass", "0", "No empty records were detected in the analysed sample.")

    vocab = _int(ctx["arch"].get("vocab_size"))
    if vocab:
        statuses["tokenizer_compatibility"] = _check("unknown", f"Model vocab {_fmt_int(vocab)}", "Dataset statistics do not expose the maximum token ID. The loader validates token IDs at startup; a pass here would overstate what was measured.", ["tokenizer-mismatch"])
    else:
        statuses["tokenizer_compatibility"] = _check("unknown", "Not verified", "The model vocabulary is not available in the selected configuration.", ["tokenizer-mismatch"])

    p95 = _finite(lengths.get("p95"))
    if seq_len is None:
        statuses["sequence_length"] = _check("unknown", "Not configured", "Sequence length is missing from this configuration.", ["context-window-mismatch"])
    elif max_seq is not None and seq_len > max_seq:
        statuses["sequence_length"] = _check("attention", f"{seq_len} > {max_seq}", "The configured context exceeds the model's recorded maximum.", ["context-window-mismatch"])
    elif p95 is not None and p95 > seq_len:
        statuses["sequence_length"] = _check("attention", f"p95 {p95:.0f} > {seq_len}", "Long examples may be truncated before the model sees their useful content.", ["sequence-truncation"])
    elif p95 is not None and p95 < seq_len * 0.5 and seq_len >= 256:
        statuses["sequence_length"] = _check("pass", f"p95 {p95:.0f}; seq {seq_len}", "Within the model limit, but much of each batch may be padding.", ["sequence-length-waste"])
    else:
        statuses["sequence_length"] = _check("pass", f"seq {seq_len}", "The context is within recorded limits and the available length statistics.")

    if micro is None or accum is None:
        statuses["effective_batch"] = _check("unknown", "Not recorded", "Micro-batch or accumulation is missing from this run's stored configuration.", ["large-batch-few-updates"])
    else:
        statuses["effective_batch"] = _check("pass", f"{ctx['samples_per_step']:,} seq / {_fmt_int(ctx['tokens_per_step'])} tok", f"micro {micro} × accum {accum} × {ctx['world_size']} worker(s) × seq {seq_len or '?'}.", ["large-batch-few-updates"])

    updates = ctx["updates_per_epoch"]
    if updates is None:
        statuses["optimizer_updates"] = _check("unknown", "Not computable", "Training token count or tokens per step is unavailable.", ["large-batch-few-updates"])
    elif updates < 5:
        statuses["optimizer_updates"] = _check("attention", f"{updates} / epoch", "Very few optimizer updates per epoch; the model sees little new learning signal.", ["large-batch-few-updates"])
    elif updates < 20:
        statuses["optimizer_updates"] = _check("pass", f"{updates} / epoch", "A modest number of updates. Check whether the schedule provides enough total steps.", ["large-batch-few-updates"])
    else:
        statuses["optimizer_updates"] = _check("pass", f"{updates} / epoch", "The batch leaves a reasonable number of optimizer updates per epoch.")

    if lr is None:
        statuses["learning_rate"] = _check("unknown", "Not recorded", "Peak learning rate is missing from this configuration.", ["learning-rate-too-high"])
    elif lr <= 0:
        statuses["learning_rate"] = _check("attention", f"{lr:g}", "A non-positive learning rate cannot train the model.", ["learning-rate-too-low"])
    else:
        low, high = TASK_LR_RANGES.get(task, (5e-5, 1e-2))
        if lr > high or lr < low:
            statuses["learning_rate"] = _check("attention", f"{lr:g}", f"Outside the common {task} planning range ({low:g}–{high:g}); this is a prompt to verify, not proof of a problem.", ["learning-rate-too-high", "learning-rate-too-low"])
        else:
            statuses["learning_rate"] = _check("pass", f"{lr:g}", f"Inside the common planning range for {task}.")

    warmup = _cfg_int(cfg, "warmup_steps")
    if warmup is None:
        statuses["warmup"] = _check("unknown", "Not recorded", "Warmup steps are missing from this configuration.", ["missing-warmup"])
    elif total_steps and warmup > total_steps * 0.35:
        statuses["warmup"] = _check("attention", f"{warmup:,} / {total_steps:,}", "Warmup consumes more than 35% of the run.", ["missing-warmup"])
    elif warmup <= 0 and (total_steps or 0) >= 200:
        statuses["warmup"] = _check("attention", "0 steps", "No warmup is configured for a run long enough to benefit from a gentle start.", ["missing-warmup"])
    else:
        statuses["warmup"] = _check("pass", f"{warmup:,} steps", "A nonzero warmup is configured." if warmup else "No warmup is configured; acceptable only if the run is very short.")

    wd = _cfg_num(cfg, "weight_decay")
    if wd is None:
        statuses["weight_decay"] = _check("unknown", "Not recorded", "Weight decay is missing from this configuration.", ["weight-decay-misconfigured"])
    elif wd < 0 or wd > 1:
        statuses["weight_decay"] = _check("attention", f"{wd:g}", "Outside the usual 0–1 range; verify units.", ["weight-decay-misconfigured"])
    elif wd == 0:
        statuses["weight_decay"] = _check("pass", "0 (disabled)", "Weight decay is deliberately disabled; valid for many runs.", ["weight-decay-misconfigured"])
    else:
        statuses["weight_decay"] = _check("pass", f"{wd:g}", "A nonzero decay is configured; confirm it is intentional for this optimizer.", ["weight-decay-misconfigured"])

    clip = _cfg_num(cfg, "grad_clip")
    if clip is None:
        statuses["grad_clip"] = _check("unknown", "Not recorded", "Gradient clipping is missing from this configuration.", ["exploding-gradient-norm"])
    elif clip <= 0:
        statuses["grad_clip"] = _check("attention", "Disabled", "No global-norm clipping; watch the gradient norm curve.", ["exploding-gradient-norm"])
    elif clip > 10:
        statuses["grad_clip"] = _check("attention", f"{clip:g}", "A very high clip threshold rarely constrains unstable updates.", ["exploding-gradient-norm"])
    else:
        statuses["grad_clip"] = _check("pass", f"{clip:g}", "A global-norm clip is configured.")

    if params and params > 0:
        budget = ctx["target_params"]
        if budget:
            delta = abs(params - budget) / budget * 100
            statuses["architecture_and_params"] = _check("pass" if delta <= 10 else "attention", f"{_fmt_int(params)} ({delta:.1f}% from target)", "Parameter count is compared with the requested budget.", ["architecture-capacity"])
        else:
            statuses["architecture_and_params"] = _check("pass", _fmt_int(params), "Parameter count is available for the selected architecture.")
    else:
        statuses["architecture_and_params"] = _check("unknown", "Not available", "Select a registered network or resume from an architecture-bearing checkpoint.", ["architecture-capacity"])

    if hw["total_mb"] is None:
        statuses["gpu_memory"] = _check("unknown", "Not reported", "GPU telemetry is unavailable, so memory headroom cannot be checked.", ["out-of-memory"])
    elif hw["free_mb"] is not None and hw["total_mb"] > 0 and hw["free_mb"] / hw["total_mb"] < 0.1:
        statuses["gpu_memory"] = _check("attention", f"{_fmt_int(hw['free_mb'])} MB free", "Less than 10% of VRAM is free; another process or a previous run may be occupying it.", ["out-of-memory"])
    else:
        free_text = f"{_fmt_int(hw['free_mb'])} MB free" if hw["free_mb"] is not None else "capacity reported"
        statuses["gpu_memory"] = _check("pass", free_text, "Memory headroom is visible. Peak memory can still be higher than the idle reading.", ["out-of-memory"])

    expected_checks = None
    if total_steps and val_interval and val_interval > 0:
        expected_checks = max(0, total_steps // val_interval)
    if val_interval is None:
        statuses["evaluation_and_checkpoints"] = _check("unknown", "Validation cadence missing", "Validation interval is not recorded for this configuration.", ["validation-too-infrequent"])
    elif val_interval <= 0:
        statuses["evaluation_and_checkpoints"] = _check("attention", "Validation disabled", "No validation metrics will be produced for this run.", ["validation-too-infrequent"])
    elif expected_checks is not None and expected_checks < 2:
        statuses["evaluation_and_checkpoints"] = _check("attention", f"{expected_checks} check(s)", f"With {total_steps:,} steps and val interval {val_interval:,}, there is little chance to detect divergence.", ["validation-too-infrequent"])
    elif chk_interval is not None and chk_interval <= 0:
        statuses["evaluation_and_checkpoints"] = _check("attention", "No periodic checkpoints", "A crash would lose all progress since the last manual save.", ["optimizer-state-resume"])
    else:
        check_text = f"{expected_checks} validation check(s)" if expected_checks is not None else "cadence configured"
        statuses["evaluation_and_checkpoints"] = _check("pass", check_text, "Validation and checkpoint settings are present.")

    result: List[Dict[str, Any]] = []
    for definition in CHECKLIST_ITEMS:
        status = statuses.get(definition["id"])
        if status is None:
            status = _check("unknown", "Not checked", "No rule evaluated this item.")
        result.append({**definition, **status})
    return result


def _rec(
    *,
    rule_id: str,
    title: str,
    severity: str,
    confidence: str,
    confirmation: str,
    category: str,
    summary: str,
    evidence: Sequence[Dict[str, str]],
    why: str,
    actions: Sequence[str],
    expected_effect: str,
    references: Sequence[str],
    scope: str,
    issue_tags: Sequence[str],
    apply: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "id": rule_id,
        "rule_id": rule_id,
        "title": title,
        "severity": severity,
        "confidence": confidence,
        "confirmation": confirmation,
        "category": category,
        "summary": summary,
        "evidence": list(evidence),
        "why": why,
        "actions": list(actions),
        "expected_effect": expected_effect,
        "references": list(references),
        "scope": scope,
        "issue_tags": list(issue_tags),
        "apply": apply,
    }


def _preflight_cards(ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    cfg = ctx["config"]
    dataset = ctx["dataset"]
    stats = ctx["dataset_stats"]
    lengths = ctx["length_stats"]
    hw = ctx["hardware"]
    cards: List[Dict[str, Any]] = []
    micro = ctx["micro_batch_size"]
    accum = ctx["grad_accum_steps"]
    seq_len = ctx["seq_len"]
    world = ctx["world_size"]
    train_tokens = ctx["train_tokens"]
    updates = ctx["updates_per_epoch"]
    total_steps = ctx["total_steps"]
    val_interval = _cfg_int(cfg, "val_interval")
    chk_interval = _cfg_int(cfg, "checkpoint_interval")
    task = str(cfg.get("task") or "causal_lm")

    if dataset is None:
        cards.append(_rec(
            rule_id="dataset_missing", title="No dataset is selected", severity="critical",
            confidence="high", confirmation="confirmed", category="Dataset & Data Quality",
            summary="Training cannot start until NeuralFoundry can resolve a dataset.",
            evidence=[{"label": "Dataset", "value": "None selected", "source": "current configuration"}],
            why="The worker loads a registered dataset or preset before it builds batches. A missing selection fails before the first step.",
            actions=["Choose a dataset in Datasets.", "If the file moved, register it again or restore its token cache."],
            expected_effect="Makes the pre-flight checks meaningful and prevents a failed start.",
            references=["empty-or-malformed-records"], scope="preflight", issue_tags=["data_quality"],
        ))
    elif dataset.get("available") is False:
        cards.append(_rec(
            rule_id="dataset_unavailable", title="The selected dataset is not available on disk",
            severity="critical", confidence="high", confirmation="confirmed", category="Dataset & Data Quality",
            summary="The registry entry exists, but its file or token cache cannot be resolved.",
            evidence=[
                {"label": "Dataset", "value": str(dataset.get("name") or dataset.get("id") or "selected dataset"), "source": "dataset registry"},
                {"label": "Reason", "value": str(dataset.get("missing_reason") or "file and token cache are missing"), "source": "dataset registry"},
            ],
            why="Starting anyway produces a load failure after the run has already been created.",
            actions=["Re-upload or restore the dataset file.", "Run dataset analysis again so the token cache is rebuilt."],
            expected_effect="Avoids a guaranteed load failure.",
            references=["empty-or-malformed-records"], scope="preflight", issue_tags=["data_quality"],
        ))

    if train_tokens is not None and train_tokens < 50_000:
        evidence = [{"label": "Training tokens", "value": _fmt_int(train_tokens), "source": f"dataset ({ctx['split_source']})"}]
        if ctx["params"]:
            evidence.append({"label": "Tokens per parameter", "value": f"{train_tokens / ctx['params']:.2f}", "source": "derived"})
        cards.append(_rec(
            rule_id="dataset_small", title="The training corpus is small for this model",
            severity="warning" if train_tokens < 10_000 else "suggestion", confidence="high",
            confirmation="confirmed", category="Dataset & Data Quality",
            summary="Few tokens per parameter can limit how much the model can learn before it starts memorising.",
            evidence=evidence,
            why="Token count per parameter is a planning heuristic, not a rule. It is most useful as a warning against expecting a large model to generalize from a tiny corpus.",
            actions=["Add or curate more data.", "Prefer a smaller model or fewer epochs.", "Judge the run on held-out loss, not training loss alone."],
            expected_effect="A better match between model capacity and available information; the actual loss change is not guaranteed.",
            references=["dataset-too-small", "underfitting-high-loss"], scope="preflight",
            issue_tags=["small_dataset", "overfitting", "underfitting"],
        ))

    if updates is not None and updates < 20:
        proposed_accum = accum
        if micro and seq_len and train_tokens and accum:
            desired = max(1, int(train_tokens / max(1, 20 * micro * seq_len * world)))
            proposed_accum = min(accum, desired)
        patch = {"grad_accum_steps": proposed_accum} if proposed_accum and accum and proposed_accum < accum else None
        cards.append(_rec(
            rule_id="few_optimizer_updates", title="This batch leaves few optimizer updates per epoch",
            severity="warning" if updates < 5 else "suggestion", confidence="high", confirmation="confirmed",
            category="Training Configuration",
            summary="A large effective batch is valid in general, but on this dataset it may give the optimizer very few learning opportunities.",
            evidence=[
                {"label": "Effective batch", "value": f"{ctx['samples_per_step']:,} sequences / {_fmt_int(ctx['tokens_per_step'])} tokens", "source": "derived from configuration"},
                {"label": "Optimizer updates", "value": f"{updates} per epoch", "source": "derived from tokens and effective batch"},
            ],
            why="Effective batch determines how many distinct gradient updates one pass over the data provides. Fewer updates can slow learning even when token throughput looks healthy.",
            actions=["Reduce gradient accumulation to increase updates.", "Reduce micro-batch if memory allows.", "If the effective batch is intentional, increase total steps or add data instead."],
            expected_effect="Raises the number of optimizer steps per epoch; the change to final loss is not guaranteed.",
            references=["large-batch-few-updates"], scope="preflight", issue_tags=["large_batch", "small_dataset", "optimization"],
            apply=({"label": "Reduce gradient accumulation", "patch": patch, "rationale": "Keeps micro-batch and sequence length unchanged while increasing optimizer steps."} if patch else None),
        ))

    duplicate_ratio = _finite(stats.get("duplicate_ratio_pct"))
    if duplicate_ratio is not None and duplicate_ratio > 0:
        cards.append(_rec(
            rule_id="duplicate_examples", title="Duplicate examples may undermine the validation split",
            severity="warning" if duplicate_ratio > 5 else "info", confidence="high", confirmation="confirmed",
            category="Dataset & Data Quality",
            summary="The analysed sample contains duplicate records. Exact duplicates can also appear in both sides of a random split.",
            evidence=[
                {"label": "Duplicate ratio", "value": _fmt_pct(duplicate_ratio), "source": "dataset analysis"},
                {"label": "Duplicate samples", "value": _fmt_int(stats.get("duplicate_samples")), "source": "dataset analysis"},
            ],
            why="A validation loss computed on examples the model has already seen is not a clean generalization estimate.",
            actions=["Inspect the flagged duplicates in Dataset details.", "Deduplicate before splitting and rebuild the dataset.", "Re-evaluate on a genuinely held-out split."],
            expected_effect="A more trustworthy validation signal, not necessarily a lower loss.",
            references=["duplicates-and-leakage", "suspiciously-perfect-accuracy"], scope="preflight",
            issue_tags=["data_quality", "data_leakage", "overfitting"],
        ))

    empty = _int(stats.get("empty_samples"))
    total_samples = _int(stats.get("total_samples"))
    if empty and empty > 0:
        ratio = _pct(float(empty), float(total_samples or 0))
        cards.append(_rec(
            rule_id="empty_records", title="Empty or unusable records were found",
            severity="warning" if (ratio or 0) > 0.5 else "info", confidence="high", confirmation="confirmed",
            category="Dataset & Data Quality",
            summary="Empty examples waste batches and can make the loss average misleading.",
            evidence=[{"label": "Empty records", "value": _fmt_int(empty), "source": "dataset analysis"}, {"label": "Share", "value": _fmt_pct(ratio), "source": "dataset analysis"}],
            why="The loss is averaged over tokens or examples that survive preprocessing; empty records contribute no learning signal.",
            actions=["Repair or remove the flagged rows.", "For SFT, verify that targets survive prompt masking.", "Rebuild cached tokenized data."],
            expected_effect="Removes wasted work and makes the loss denominator easier to reason about.",
            references=["empty-or-malformed-records"], scope="preflight", issue_tags=["data_quality"],
        ))

    if val_interval is not None and val_interval <= 0:
        patch = {"val_interval": max(50, int(round(total_steps / 10 / 50) * 50))} if total_steps and total_steps > 0 else None
        cards.append(_rec(
            rule_id="validation_disabled", title="Validation is disabled", severity="warning",
            confidence="high", confirmation="confirmed", category="Evaluation & Validation",
            summary="This configuration will not produce validation loss, so divergence and checkpoint quality cannot be judged.",
            evidence=[{"label": "Validation interval", "value": str(val_interval), "source": "current configuration"}],
            why="Validation is the feedback loop for early stopping, best-checkpoint selection, and overfitting checks.",
            actions=["Enable periodic validation.", "Choose an interval that produces at least three checks."],
            expected_effect="Adds a held-out signal at the cost of some evaluation time.",
            references=["validation-too-infrequent"], scope="preflight", issue_tags=["evaluation"],
            apply=({"label": "Enable validation", "patch": patch, "rationale": "Adds roughly ten validation checks across the planned run."} if patch else None),
        ))
    elif val_interval and total_steps and total_steps // val_interval < 3:
        checks = total_steps // val_interval
        proposed = max(50, int(round(total_steps / 5 / 50) * 50))
        cards.append(_rec(
            rule_id="validation_too_infrequent", title="Validation runs too rarely for this run length",
            severity="suggestion", confidence="high", confirmation="confirmed", category="Evaluation & Validation",
            summary="Only a few validation points will fit before the run ends.",
            evidence=[{"label": "Planned steps", "value": _fmt_int(total_steps), "source": "current configuration"}, {"label": "Validation checks", "value": str(checks), "source": "derived"}],
            why="One or two points cannot show a trend or support early stopping.",
            actions=["Lower the validation interval.", "Increase total steps if the cadence is intentional."],
            expected_effect=f"Would provide about {max(1, total_steps // proposed)} checks across the run." if proposed else "More checks across the run.",
            references=["validation-too-infrequent"], scope="preflight", issue_tags=["evaluation"],
            apply=({"label": "Lower validation interval", "patch": {"val_interval": proposed}, "rationale": "Keeps evaluation cost moderate while making the trend visible."} if proposed < val_interval else None),
        ))

    lr = _cfg_num(cfg, "peak_lr")
    if lr is not None and lr > 0:
        low, high = TASK_LR_RANGES.get(task, (5e-5, 1e-2))
        if lr > high or lr < low:
            proposed = high * 0.5 if lr > high else low * 2.0
            cards.append(_rec(
                rule_id="learning_rate_outlier", title="Peak learning rate deserves a second look",
                severity="suggestion", confidence="medium", confirmation="potential",
                category="Learning Rate & Optimization",
                summary=f"The configured peak is outside the common planning range for {task}.",
                evidence=[{"label": "Configured peak", "value": f"{lr:g}", "source": "current configuration"}, {"label": "Common range", "value": f"{low:g} to {high:g}", "source": "task planning heuristic"}],
                why="This is a range check, not a verdict. Batch size, optimizer, precision, and model scale can justify values outside it.",
                actions=["Confirm the value is intentional for this optimizer.", "If not, run a short comparison at a smaller rate.", "Change one hyperparameter at a time."],
                expected_effect="May improve stability if the rate is genuinely too high; may slow learning if the current value was intentional.",
                references=["learning-rate-too-high", "learning-rate-too-low"], scope="preflight",
                issue_tags=["learning_rate", "training_instability"],
                apply={"label": "Move toward the planning range", "patch": {"peak_lr": float(f"{proposed:.6g}"), "learning_rate": float(f"{proposed:.6g}")}, "rationale": "A conservative step toward the common range, not a claim that this value is optimal."},
            ))

    warmup = _cfg_int(cfg, "warmup_steps")
    if warmup is not None and warmup <= 0 and total_steps and total_steps >= 200:
        proposed = max(1, int(round(total_steps * 0.03)))
        cards.append(_rec(
            rule_id="warmup_missing", title="No warmup is configured", severity="suggestion",
            confidence="medium", confirmation="potential", category="Learning Rate & Optimization",
            summary="The optimizer starts at the peak learning rate on step one.",
            evidence=[{"label": "Warmup", "value": "0 steps", "source": "current configuration"}, {"label": "Planned steps", "value": _fmt_int(total_steps), "source": "current configuration"}],
            why="Large early updates can destabilize a model before optimizer state settles. Many short runs survive without warmup, so this is a precaution.",
            actions=["Add a short warmup.", "Keep clipping enabled during the early phase."],
            expected_effect=f"Adds a gentle ramp over about {proposed:,} steps.",
            references=["missing-warmup", "learning-rate-too-high"], scope="preflight",
            issue_tags=["warmup", "learning_rate", "training_instability"],
            apply={"label": "Add 3% warmup", "patch": {"warmup_steps": proposed}, "rationale": "A small, conventional warmup fraction."},
        ))
    elif warmup and total_steps and warmup > total_steps * 0.35:
        cards.append(_rec(
            rule_id="warmup_excessive", title="Warmup consumes a large share of the run",
            severity="info", confidence="medium", confirmation="potential", category="Learning Rate & Optimization",
            summary="More than a third of the planned steps are spent ramping up.",
            evidence=[{"label": "Warmup", "value": f"{warmup:,} / {total_steps:,} steps", "source": "derived"}],
            why="On a short run, an extended warmup can end before the model reaches a useful learning rate.",
            actions=["Shorten warmup or extend the run.", "Check the LR curve in Training Monitor."],
            expected_effect="More steps at or near the intended peak learning rate.",
            references=["missing-warmup"], scope="preflight", issue_tags=["warmup", "learning_rate"],
        ))

    clip = _cfg_num(cfg, "grad_clip")
    if clip is not None and clip <= 0:
        cards.append(_rec(
            rule_id="gradient_clipping_disabled", title="Gradient clipping is disabled",
            severity="suggestion", confidence="low", confirmation="potential", category="Gradient Stability",
            summary="There is no global-norm guardrail on individual updates.",
            evidence=[{"label": "Gradient clip", "value": "disabled", "source": "current configuration"}],
            why="Clipping does not fix a bad learning rate, but it bounds the damage from an occasional large gradient.",
            actions=["Enable global-norm clipping at a conservative value.", "Watch the gradient norm curve before raising it."],
            expected_effect="Bounds rare large updates; no guaranteed effect on final loss.",
            references=["exploding-gradient-norm"], scope="preflight", issue_tags=["exploding_gradients", "high_grad_norm"],
            apply={"label": "Enable clipping at 1.0", "patch": {"grad_clip": 1.0}, "rationale": "A common conservative starting threshold."},
        ))

    wd = _cfg_num(cfg, "weight_decay")
    if wd is not None and (wd < 0 or wd > 1):
        cards.append(_rec(
            rule_id="weight_decay_outlier", title="Weight decay is outside its usual range",
            severity="warning", confidence="medium", confirmation="potential", category="Learning Rate & Optimization",
            summary="The configured value is negative or above 1.0.",
            evidence=[{"label": "Weight decay", "value": f"{wd:g}", "source": "current configuration"}],
            why="Values outside 0–1 can indicate a units or optimizer mismatch. Some libraries normalise decay differently, so verify the implementation.",
            actions=["Confirm the intended value and units.", "Test a short run before committing."],
            expected_effect="Reduces the chance that regularization is accidentally preventing learning.",
            references=["weight-decay-misconfigured"], scope="preflight", issue_tags=["optimization", "underfitting"],
            apply={"label": "Set decay to 0.1", "patch": {"weight_decay": 0.1}, "rationale": "A common moderate value; verify it for your optimizer."},
        ))

    max_seq = ctx["max_seq"]
    if seq_len is not None and max_seq is not None and seq_len > max_seq:
        cards.append(_rec(
            rule_id="context_too_long", title="Sequence length exceeds the model's maximum context",
            severity="critical", confidence="high", confirmation="confirmed", category="Model Architecture",
            summary="The configured context is longer than the architecture was built to represent.",
            evidence=[{"label": "Configured seq_len", "value": _fmt_int(seq_len), "source": "current configuration"}, {"label": "Model maximum", "value": _fmt_int(max_seq), "source": "network architecture"}],
            why="Positional encodings and attention shapes are based on the architecture's maximum context. Exceeding it can fail at startup or invalidate the intended model.",
            actions=["Lower sequence length to the model maximum.", "Choose an architecture with the required context."],
            expected_effect="Prevents a shape or position error and keeps the run within the architecture's contract.",
            references=["context-window-mismatch"], scope="preflight", issue_tags=["architecture", "tokenization"],
            apply={"label": "Clamp to model maximum", "patch": {"seq_len": int(max_seq)}, "rationale": "The largest context the selected architecture declares."},
        ))

    p95 = _finite(lengths.get("p95"))
    if seq_len is not None and p95 is not None and p95 > seq_len:
        proposed = _next_power_of_two(p95, minimum=max(64, seq_len), maximum=max_seq)
        cards.append(_rec(
            rule_id="truncation_risk", title="Long examples may be truncated",
            severity="warning", confidence="medium", confirmation="confirmed", category="Tokenization",
            summary="The dataset's p95 token length is above the configured sequence length.",
            evidence=[{"label": "p95 length", "value": f"{p95:.0f} tokens", "source": "dataset analysis"}, {"label": "Configured seq_len", "value": _fmt_int(seq_len), "source": "current configuration"}],
            why="Truncation can remove the answer or the most informative part of a long example.",
            actions=["Increase sequence length within the model limit.", "Inspect examples near p95.", "Use packing only when document boundaries do not matter."],
            expected_effect=f"Would cover about 95% of analysed examples at {proposed} tokens, at higher memory cost.",
            references=["sequence-truncation"], scope="preflight", issue_tags=["tokenization", "data_quality", "underfitting"],
            apply=({"label": "Raise sequence length", "patch": {"seq_len": proposed}, "rationale": "Rounds the p95 length up to a power of two without exceeding the model limit."} if proposed > seq_len else None),
        ))
    elif seq_len and p95 is not None and p95 < seq_len * 0.5 and seq_len >= 256:
        proposed = _next_power_of_two(p95, minimum=64, maximum=max_seq)
        cards.append(_rec(
            rule_id="sequence_padding", title="Sequence length is much longer than most examples",
            severity="suggestion", confidence="medium", confirmation="confirmed", category="Training Configuration",
            summary="Most batches may be mostly padding, wasting memory and compute.",
            evidence=[{"label": "p95 length", "value": f"{p95:.0f} tokens", "source": "dataset analysis"}, {"label": "Configured seq_len", "value": _fmt_int(seq_len), "source": "current configuration"}],
            why="Padding tokens consume memory and attention compute without adding learning signal. This is a throughput suggestion, not a correctness problem.",
            actions=["Lower sequence length near the measured p95.", "Enable packing or length bucketing if appropriate.", "Recompute the schedule after changing tokens per step."],
            expected_effect=f"Would cut padding for most examples at seq_len {proposed}; tokens per step and total steps change.",
            references=["sequence-length-waste"], scope="preflight", issue_tags=["slow_training", "oom", "tokenization"],
            apply=({"label": "Tighten sequence length", "patch": {"seq_len": proposed}, "rationale": "Covers the measured p95 while reducing padding. Recheck total steps afterward."} if proposed < seq_len else None),
        ))

    if ctx["target_params"] and ctx["params"]:
        delta = abs(ctx["params"] - ctx["target_params"]) / ctx["target_params"] * 100
        if delta > 10:
            cards.append(_rec(
                rule_id="parameter_budget_mismatch", title="Model size is far from the requested parameter budget",
                severity="suggestion", confidence="high", confirmation="confirmed", category="Model Architecture",
                summary="The selected network differs from the stored target by more than 10%.",
                evidence=[{"label": "Actual parameters", "value": _fmt_int(ctx["params"]), "source": "network architecture"}, {"label": "Target parameters", "value": _fmt_int(ctx["target_params"]), "source": "current configuration"}],
                why="A budget mismatch changes memory, throughput, and data requirements. It may be intentional, but it should be visible before a long run.",
                actions=["Open the parameter budget planner in Network Studio.", "Apply a candidate closer to the target, or update the target intentionally."],
                expected_effect="Aligns the model size with the budget used for planning.",
                references=["architecture-capacity"], scope="preflight", issue_tags=["architecture"],
            ))

    if chk_interval is not None and chk_interval <= 0 and total_steps and total_steps >= 500:
        proposed = max(100, int(round(total_steps / 10 / 100) * 100))
        cards.append(_rec(
            rule_id="checkpoint_cadence", title="No periodic checkpoints are configured",
            severity="suggestion", confidence="medium", confirmation="confirmed", category="Training Configuration",
            summary="A long run has no scheduled recovery point.",
            evidence=[{"label": "Checkpoint interval", "value": "disabled", "source": "current configuration"}, {"label": "Planned steps", "value": _fmt_int(total_steps), "source": "current configuration"}],
            why="A crash or forced stop can lose all progress since the last manual save. Checkpoints also make comparisons possible.",
            actions=["Set a periodic checkpoint interval.", "Keep manual saves before risky changes."],
            expected_effect=f"Adds about {max(1, total_steps // proposed)} recovery points across the run.",
            references=["optimizer-state-resume"], scope="preflight", issue_tags=["training_instability"],
            apply={"label": "Save every ~10% of the run", "patch": {"checkpoint_interval": proposed}, "rationale": "A practical recovery cadence for a long run."},
        ))

    if hw["total_mb"] is not None and hw["free_mb"] is not None and hw["total_mb"] > 0 and hw["free_mb"] / hw["total_mb"] < 0.1:
        cards.append(_rec(
            rule_id="gpu_headroom", title="Very little GPU memory is currently free",
            severity="warning", confidence="high", confirmation="confirmed", category="GPU & Memory Optimization",
            summary="Less than 10% of total VRAM is available before training starts.",
            evidence=[{"label": "Free VRAM", "value": f"{_fmt_int(hw['free_mb'])} MB", "source": "hardware telemetry"}, {"label": "Total VRAM", "value": f"{_fmt_int(hw['total_mb'])} MB", "source": "hardware telemetry"}],
            why="Weights, gradients, optimizer state, and activations need room beyond the current idle usage.",
            actions=["Close other GPU applications or stop an idle run.", "Reduce micro-batch or sequence length."],
            expected_effect="Reduces the chance of an out-of-memory failure during startup or validation.",
            references=["out-of-memory"], scope="preflight", issue_tags=["oom"],
        ))

    if not ctx["params"] and not cfg.get("resume_checkpoint"):
        cards.append(_rec(
            rule_id="architecture_unknown", title="The model architecture could not be inspected",
            severity="suggestion", confidence="high", confirmation="confirmed", category="Model Architecture",
            summary="No registered network or checkpoint architecture is available for this configuration.",
            evidence=[{"label": "Network", "value": str(cfg.get("network_id") or "not selected"), "source": "current configuration"}],
            why="Without an architecture, NeuralFoundry cannot verify parameter count, context limit, or memory fit.",
            actions=["Select a registered network in Network Studio.", "Or resume from a checkpoint with saved architecture metadata."],
            expected_effect="Unlocks architecture-dependent checks.",
            references=["architecture-capacity"], scope="preflight", issue_tags=["architecture"],
        ))

    return cards


def _nearest_before(series: Sequence[Tuple[int, float]], step: int) -> Optional[float]:
    value = None
    for point_step, point_value in series:
        if point_step <= step:
            value = point_value
        else:
            break
    return value


def _live_cards(ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = ctx["metrics_rows"]
    summary = ctx["metrics_summary"]
    hw = ctx["hardware"]
    if not rows:
        return []
    cfg = ctx["config"]
    cards: List[Dict[str, Any]] = []
    latest = rows[-1]
    live_ts = _finite(latest.get("timestamp"))
    now = ctx["generated_at"]
    total_steps = ctx["total_steps"]
    val_interval = _cfg_int(cfg, "val_interval")

    train_loss = _finite(latest.get("train_loss"))
    val_loss = _finite(latest.get("val_loss"))
    grad_norm = _finite(latest.get("grad_norm"))
    raw_values = [latest.get("train_loss"), latest.get("val_loss"), latest.get("grad_norm")]
    nonfinite = any(value is not None and _finite(value) is None for value in raw_values)
    if nonfinite:
        cards.append(_rec(
            rule_id="nonfinite_metric", title="A non-finite training value was recorded",
            severity="critical", confidence="high", confirmation="confirmed", category="Gradient Stability",
            summary="Loss or gradient norm became NaN or infinite. Continuing will usually waste the remaining run.",
            evidence=[
                {"label": "Step", "value": _fmt_int(latest.get("step")), "source": "metrics"},
                {"label": "Train loss", "value": str(latest.get("train_loss")), "source": "metrics"},
                {"label": "Gradient norm", "value": str(latest.get("grad_norm")), "source": "metrics"},
            ],
            why="Once weights or optimizer state become non-finite, nearly every following update stays non-finite. Recovery requires a checkpoint before the event.",
            actions=["Stop or pause the run.", "Resume from the last finite checkpoint with a lower learning rate or clip.", "Check the log for the first non-finite step."],
            expected_effect="Prevents further wasted steps; does not recover the current weights.",
            references=["nan-loss", "exploding-gradient-norm"], scope="live", issue_tags=["nan_loss", "numerical_instability"],
        ))
        return cards

    if grad_norm is not None and grad_norm <= 0 and len(rows) > 5:
        cards.append(_rec(
            rule_id="zero_gradient", title="Gradient norm is zero",
            severity="warning", confidence="high", confirmation="confirmed", category="Gradient Stability",
            summary="The model is receiving no gradient signal at the latest step.",
            evidence=[{"label": "Step", "value": _fmt_int(latest.get("step")), "source": "metrics"}, {"label": "Gradient norm", "value": f"{grad_norm:g}", "source": "metrics"}],
            why="Zero gradients can come from fully masked targets, frozen parameters, a disconnected loss, or a broken data path. Training cannot improve while this persists.",
            actions=["Check the loss and target-mask logic.", "Verify that trainable parameters are not frozen.", "Inspect one batch from the dataset loader."],
            expected_effect="Restores a learning signal once the cause is removed.",
            references=["vanishing-gradient-norm", "empty-or-malformed-records"], scope="live", issue_tags=["vanishing_gradients", "data_quality"],
        ))

    grad_series = list(summary.get("grad_series") or []) if summary else []
    if grad_norm is not None and grad_norm > 0:
        previous = grad_series[:-1]
        baseline = _median(previous[-30:]) if previous else None
        spike = baseline is not None and baseline > 0 and grad_norm > max(10.0, baseline * 8.0)
        if grad_norm > 1000 or spike:
            cards.append(_rec(
                rule_id="gradient_spike", title="Gradient norm shows a large spike",
                severity="warning" if grad_norm < 1000 else "critical", confidence="high",
                confirmation="confirmed", category="Gradient Stability",
                summary="One update is much larger than the recent baseline.",
                evidence=[
                    {"label": "Current grad norm", "value": f"{grad_norm:.3g}", "source": "metrics"},
                    {"label": "Recent median", "value": f"{baseline:.3g}" if baseline is not None else "not enough history", "source": "metrics"},
                ],
                why="A single large update can disrupt learned weights even when the average loss still looks acceptable. Clipping and a lower peak rate are the usual guardrails.",
                actions=["Inspect the batch and loss at this step.", "Confirm gradient clipping is active.", "Consider lowering the peak learning rate or resuming from the previous checkpoint."],
                expected_effect="Reduces the chance that one spike erases earlier progress.",
                references=["exploding-gradient-norm"], scope="live", issue_tags=["exploding_gradients", "high_grad_norm", "training_instability"],
            ))

    if summary:
        train_series = list(summary.get("train_series") or [])
        val_series = list(summary.get("val_series") or [])
        if len(val_series) >= 3:
            best_step, best_val = min(val_series, key=lambda pair: pair[1])
            last_step, last_val = val_series[-1]
            if last_step > best_step and last_val > best_val * 1.03:
                cards.append(_rec(
                    rule_id="validation_diverging", title="Validation loss is rising from its best point",
                    severity="warning", confidence="medium", confirmation="potential", category="Overfitting & Underfitting",
                    summary="Held-out loss has moved more than 3% above the best recorded value.",
                    evidence=[
                        {"label": "Best validation", "value": f"{best_val:.4f} at step {best_step:,}", "source": "metrics"},
                        {"label": "Latest validation", "value": f"{last_val:.4f} at step {last_step:,}", "source": "metrics"},
                        {"label": "Change", "value": f"{(last_val / best_val - 1) * 100:.1f}%", "source": "derived"},
                    ],
                    why="Rising validation loss while training loss keeps falling is the classic overfitting pattern. A short rise can also be normal noise, especially on a small holdout.",
                    actions=["Prefer the best checkpoint rather than the last one.", "Stop or shorten the run if the trend continues.", "Add data, reduce epochs, or increase regularization."],
                    expected_effect="Using the best checkpoint preserves the lowest observed validation loss.",
                    references=["overfitting", "suspiciously-perfect-accuracy"], scope="live", issue_tags=["overfitting"],
                ))
            elif len(train_series) >= 3:
                train_at_val = _nearest_before(train_series, last_step)
                gap = (last_val - train_at_val) if train_at_val is not None else None
                if gap is not None and gap > 0.2 and gap > max(0.1, train_at_val * 0.25):
                    cards.append(_rec(
                        rule_id="generalization_gap", title="The validation gap is widening",
                        severity="suggestion" if gap < 0.5 else "warning", confidence="medium",
                        confirmation="potential", category="Overfitting & Underfitting",
                        summary="Validation loss is materially higher than training loss at the same point.",
                        evidence=[
                            {"label": "Train loss", "value": f"{train_at_val:.4f}", "source": "metrics"},
                            {"label": "Validation loss", "value": f"{last_val:.4f}", "source": "metrics"},
                            {"label": "Gap", "value": f"{gap:.4f}", "source": "derived"},
                        ],
                        why="A gap is expected; a gap that grows faster than training loss improves suggests the model is fitting examples rather than the pattern.",
                        actions=["Compare the best and latest checkpoints on held-out data.", "Add or diversify data.", "Reduce epochs or increase regularization."],
                        expected_effect="May improve held-out loss if memorisation is the cause; a static gap may simply reflect task difficulty.",
                        references=["overfitting"], scope="live", issue_tags=["overfitting"],
                    ))

        if len(train_series) >= 20:
            last_train = train_series[-1][1]
            window_start = max(0, int(len(train_series) * 0.7))
            window = [value for _, value in train_series[window_start:]]
            oldest = window[0] if window else None
            if oldest and last_train > 0 and (oldest - last_train) / abs(oldest) < 0.01 and (summary.get("progress_pct") or 0) >= 50:
                cards.append(_rec(
                    rule_id="loss_plateau", title="Training loss has plateaued",
                    severity="suggestion", confidence="medium", confirmation="potential", category="Overfitting & Underfitting",
                    summary="Training loss improved by less than 1% over the recent window.",
                    evidence=[
                        {"label": "Recent improvement", "value": f"{((oldest - last_train) / abs(oldest) * 100):.2f}%", "source": "metrics"},
                        {"label": "Latest train loss", "value": f"{last_train:.4f}", "source": "metrics"},
                    ],
                    why="A plateau can mean the model has learned what this data and schedule support, or that the learning rate is now too low.",
                    actions=["Check the learning-rate phase.", "Continue only if validation loss is still improving.", "Change data or capacity before extending the run blindly."],
                    expected_effect="Avoids spending compute on a run that has already converged.",
                    references=["underfitting-high-loss", "learning-rate-too-low"], scope="live", issue_tags=["underfitting", "learning_rate"],
                ))

        if len(train_series) >= 30:
            earlier = _median([value for _, value in train_series[-30:-10]])
            recent = _median([value for _, value in train_series[-10:]])
            if earlier and recent and recent > earlier * 1.1:
                cards.append(_rec(
                    rule_id="training_loss_rising", title="Training loss is trending upward",
                    severity="warning", confidence="medium", confirmation="potential", category="Training Configuration",
                    summary="Recent training loss is more than 10% above the previous window.",
                    evidence=[{"label": "Previous window", "value": f"{earlier:.4f}", "source": "metrics"}, {"label": "Recent window", "value": f"{recent:.4f}", "source": "metrics"}],
                    why="Sustained train-loss growth can follow an excessive learning rate, a bad batch, or a corrupted checkpoint state.",
                    actions=["Inspect the learning-rate curve and recent spikes.", "Resume from an earlier checkpoint if the trend continues.", "Compare with validation loss before changing the schedule."],
                    expected_effect="Limits further divergence if the upward trend is real.",
                    references=["learning-rate-too-high", "training-instability"], scope="live", issue_tags=["learning_rate", "training_instability"],
                ))

    latest_lr = summary.get("learning_rate") if summary else None
    if latest_lr is not None and latest_lr <= 0:
        cards.append(_rec(
            rule_id="learning_rate_zero", title="The active learning rate is zero",
            severity="critical", confidence="high", confirmation="confirmed", category="Learning Rate & Optimization",
            summary="The scheduler has driven the active rate to zero or below.",
            evidence=[{"label": "Active learning rate", "value": f"{latest_lr:g}", "source": "metrics"}],
            why="With a zero rate, gradients no longer change the weights.",
            actions=["Check the scheduler and total-step configuration.", "Resume from a checkpoint with a valid schedule.", "Do not wait for the loss to improve."],
            expected_effect="Restores parameter updates.",
            references=["learning-rate-too-low", "optimizer-state-resume"], scope="live", issue_tags=["learning_rate", "optimization"],
        ))

    total_vram = hw.get("total_mb")
    peak_vram = summary.get("peak_vram_gb") if summary else None
    if total_vram and peak_vram:
        fraction = (peak_vram * 1024.0) / total_vram
        if fraction >= 0.9:
            cards.append(_rec(
                rule_id="vram_pressure", title="Training is using most of the GPU memory",
                severity="warning" if fraction < 0.98 else "critical", confidence="high",
                confirmation="confirmed", category="GPU & Memory Optimization",
                summary="Peak recorded VRAM is close to the device's total capacity.",
                evidence=[
                    {"label": "Peak VRAM", "value": f"{peak_vram:.2f} GB", "source": "metrics"},
                    {"label": "Total VRAM", "value": f"{_fmt_int(total_vram)} MB", "source": "hardware telemetry"},
                ],
                why="A validation pass, a longer batch, or another process can push a nearly full device into an out-of-memory failure.",
                actions=["Reduce micro-batch or sequence length.", "Enable gradient checkpointing if supported.", "Stop other GPU work before the next validation."],
                expected_effect="Creates headroom for evaluation and checkpointing.",
                references=["out-of-memory"], scope="live", issue_tags=["oom"],
            ))

    gpu_util = hw.get("gpu_util_pct")
    if gpu_util is not None and gpu_util < 15 and len(rows) > 20:
        cards.append(_rec(
            rule_id="low_gpu_utilization", title="GPU utilization is very low",
            severity="info", confidence="low", confirmation="potential", category="GPU & Memory Optimization",
            summary="The sampled GPU utilization is below 15% during an active run.",
            evidence=[{"label": "GPU utilization", "value": f"{gpu_util:.0f}%", "source": "hardware telemetry"}],
            why="A single sample can catch a validation pass or checkpoint write. Look for a sustained pattern before treating it as a bottleneck.",
            actions=["Compare with the throughput chart.", "Check whether the loader is CPU-bound.", "Increase workers or batch size only after confirming the bottleneck."],
            expected_effect="May raise throughput if the run is genuinely input-bound; no effect if the sample was transient.",
            references=["low-gpu-utilization"], scope="live", issue_tags=["slow_training"],
        ))

    if summary:
        tok_series = list(summary.get("tok_series") or [])
        if len(tok_series) >= 30:
            old = _median(tok_series[-30:-10])
            recent = _median(tok_series[-10:])
            if old and recent and recent < old * 0.6:
                cards.append(_rec(
                    rule_id="throughput_drop", title="Token throughput has dropped",
                    severity="info", confidence="low", confirmation="potential", category="GPU & Memory Optimization",
                    summary="Recent throughput is less than 60% of the previous window.",
                    evidence=[{"label": "Previous throughput", "value": f"{old:.0f} tok/s", "source": "metrics"}, {"label": "Recent throughput", "value": f"{recent:.0f} tok/s", "source": "metrics"}],
                    why="Validation, checkpoint writes, thermal limits, or another process can interrupt a steady throughput reading.",
                    actions=["Check whether the drop aligns with validation or checkpoint steps.", "Inspect GPU temperature and memory.", "Pause other GPU work."],
                    expected_effect="Identifies a real slowdown without assuming the cause.",
                    references=["slow-training", "low-gpu-utilization"], scope="live", issue_tags=["slow_training"],
                ))

    val_series = list(summary.get("val_series") or []) if summary else []
    if not val_series and val_interval and total_steps and summary:
        progress = summary.get("last_step") or 0
        if progress > val_interval * 1.5:
            cards.append(_rec(
                rule_id="missing_validation_metrics", title="Validation metrics have not appeared",
                severity="warning", confidence="medium", confirmation="potential", category="Evaluation & Validation",
                summary="The run is past its first expected validation point but no validation loss is recorded.",
                evidence=[
                    {"label": "Current step", "value": _fmt_int(progress), "source": "metrics"},
                    {"label": "Validation interval", "value": _fmt_int(val_interval), "source": "current configuration"},
                ],
                why="The validation path may not be running, or the run may be paused before its first evaluation.",
                actions=["Check the run phase and log for validation errors.", "Confirm the validation split is non-empty.", "Avoid judging generalization without a held-out number."],
                expected_effect="Makes the missing evaluation visible before the run is treated as successful.",
                references=["validation-too-infrequent", "split-not-representative"], scope="live", issue_tags=["evaluation"],
            ))

    if live_ts is not None and now - live_ts > 180:
        cards.append(_rec(
            rule_id="stale_metrics", title="Metrics have not updated recently",
            severity="warning", confidence="medium", confirmation="potential", category="Training Configuration",
            summary="The latest recorded metric is more than three minutes old.",
            evidence=[{"label": "Last metric age", "value": f"{int(now - live_ts)} seconds", "source": "metrics"}, {"label": "Step", "value": _fmt_int(latest.get("step")), "source": "metrics"}],
            why="A paused, stalled, or disconnected worker can look alive in the UI while no new steps are completing.",
            actions=["Check the worker state and log.", "Pause and resume only after the current step has settled.", "Inspect whether the process is waiting on data."],
            expected_effect="Distinguishes a slow step from a stopped run.",
            references=["low-gpu-utilization"], scope="live", issue_tags=["training_instability"],
        ))

    accuracy = summary.get("train_accuracy") if summary else None
    val_accuracy = summary.get("val_accuracy") if summary else None
    if accuracy is not None or val_accuracy is not None:
        shown = val_accuracy if val_accuracy is not None else accuracy
        if shown > 1.0:
            shown = shown / 100.0
        if shown >= 0.995:
            duplicate_ratio = _finite(ctx["dataset_stats"].get("duplicate_ratio_pct"))
            cards.append(_rec(
                rule_id="perfect_accuracy", title="Accuracy is at or near 100%",
                severity="warning" if (duplicate_ratio or 0) > 1 else "info",
                confidence="medium", confirmation="potential", category="Evaluation & Validation",
                summary="A perfect accuracy reading is unusual enough to verify before trusting it.",
                evidence=[
                    {"label": "Accuracy", "value": f"{shown * 100:.1f}%", "source": "metrics"},
                    {"label": "Duplicate ratio", "value": _fmt_pct(duplicate_ratio), "source": "dataset analysis"},
                ],
                why="Leakage, an evaluation bug, a trivial label distribution, or an easy synthetic task can all produce perfect accuracy. The metric alone does not prove a good model.",
                actions=["Inspect the held-out examples and label balance.", "Check for duplicates across the split.", "Test on a separate dataset or a manual sample."],
                expected_effect="Confirms whether the result is real; may reveal that the evaluation is too easy.",
                references=["suspiciously-perfect-accuracy", "duplicates-and-leakage"], scope="live", issue_tags=["evaluation", "data_leakage"],
            ))

    return cards


def analyze(
    *,
    config: Optional[Dict[str, Any]] = None,
    dataset: Optional[Dict[str, Any]] = None,
    network: Optional[Dict[str, Any]] = None,
    run: Optional[Dict[str, Any]] = None,
    metrics: Optional[Sequence[Dict[str, Any]]] = None,
    live: Optional[Dict[str, Any]] = None,
    hardware: Optional[Dict[str, Any]] = None,
    now: Optional[float] = None,
) -> Dict[str, Any]:
    ctx = build_context(
        config=config, dataset=dataset, network=network, run=run,
        metrics=metrics, live=live, hardware=hardware, now=now,
    )
    preflight = _preflight_cards(ctx)
    live_cards = _live_cards(ctx)
    recommendations = sorted(
        preflight + live_cards,
        key=lambda card: (SEVERITY_ORDER.get(card["severity"], 9), CONFIDENCE_ORDER.get(card["confidence"], 9), card["title"]),
    )
    confirmed = [card for card in recommendations if card["confirmation"] == "confirmed"]
    potential = [card for card in recommendations if card["confirmation"] == "potential"]
    checklist = _checklist(ctx)
    counts = {
        "critical": sum(1 for card in recommendations if card["severity"] == "critical"),
        "warning": sum(1 for card in recommendations if card["severity"] == "warning"),
        "suggestion": sum(1 for card in recommendations if card["severity"] == "suggestion"),
        "info": sum(1 for card in recommendations if card["severity"] == "info"),
        "confirmed": len(confirmed),
        "potential": len(potential),
    }
    checklist_counts = {
        "pass": sum(1 for item in checklist if item["status"] == "pass"),
        "attention": sum(1 for item in checklist if item["status"] == "attention"),
        "unknown": sum(1 for item in checklist if item["status"] == "unknown"),
    }
    summary = ctx["metrics_summary"]
    return {
        "schema_version": 1,
        "generated_at": ctx["generated_at"],
        "scope": "live" if live_cards else "preflight",
        "counts": counts,
        "checklist_counts": checklist_counts,
        "headline": _headline(counts, checklist_counts),
        "checklist": checklist,
        "recommendations": recommendations,
        "confirmed": [card["id"] for card in confirmed],
        "potential": [card["id"] for card in potential],
        "metrics": summary,
        "series": _series(ctx["metrics_rows"]),
        "limitations": ctx["limitations"],
        "context": {
            "task": ctx["config"].get("task"),
            "run_id": (ctx["run"] or {}).get("id"),
            "run_name": (ctx["run"] or {}).get("name"),
            "run_status": (ctx["run"] or {}).get("status"),
            "dataset_name": (ctx["dataset"] or {}).get("name") or (ctx["dataset"] or {}).get("id"),
            "network_name": (ctx["network"] or {}).get("name") or (ctx["network"] or {}).get("id"),
            "parameters": ctx["params"],
            "train_tokens": ctx["train_tokens"],
            "val_tokens": ctx["val_tokens"],
            "tokens_per_step": ctx["tokens_per_step"],
            "updates_per_epoch": ctx["updates_per_epoch"],
            "total_steps": ctx["total_steps"],
            "steps_source": ctx["steps_source"],
        },
        "knowledge": KNOWLEDGE_BASE,
        "generated_by": "deterministic rules; no external model or network call",
    }


def _headline(counts: Dict[str, int], checklist_counts: Dict[str, int]) -> str:
    if counts["critical"]:
        return f"{counts['critical']} critical finding(s) need attention before training continues."
    if counts["warning"]:
        return f"{counts['warning']} warning(s) found; review the evidence before changing anything."
    if counts["suggestion"]:
        return f"{counts['suggestion']} suggestion(s) to consider; the configuration has no confirmed blocking problem."
    if checklist_counts["attention"]:
        return "No recommendation fired, but some checklist items deserve a second look."
    return "No rule found a problem in the available evidence."
