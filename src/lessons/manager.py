"""Training Playbook lessons: durable experiment knowledge, not generic advice.

The knowledge base lives in the same SQLite database as runs, metrics, and
datasets.  A lesson is stored as a versioned JSON document plus indexed columns
for fast filtering.  Automatically captured run context is kept separate from
the user's observations and conclusions, so the UI can always show which parts
were recorded by NeuralFoundry and which were written by the researcher.
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from ..db.database import StudioDatabase

CATEGORIES: Tuple[str, ...] = (
    "Dataset & Data Quality",
    "Model Architecture",
    "Training Configuration",
    "Learning Rate & Optimization",
    "Gradient Stability",
    "Overfitting & Underfitting",
    "GPU & Memory Optimization",
    "Tokenization",
    "Evaluation & Validation",
    "Other",
)

OUTCOMES: Tuple[str, ...] = ("success", "failure", "mixed", "unknown")
STATUSES: Tuple[str, ...] = ("draft", "published", "archived")
EVIDENCE_LEVELS: Tuple[str, ...] = (
    "personal_observation",
    "repeated_pattern",
    "experimentally_validated",
    "best_practice",
)

# Canonical issue keys make the "training issue" filter useful across lessons.
# Free-form tags still live alongside these keys.
ISSUES: Tuple[str, ...] = (
    "small_dataset",
    "large_batch",
    "data_quality",
    "data_leakage",
    "overfitting",
    "underfitting",
    "exploding_gradients",
    "vanishing_gradients",
    "high_grad_norm",
    "nan_loss",
    "numerical_instability",
    "learning_rate",
    "warmup",
    "optimization",
    "oom",
    "slow_training",
    "tokenization",
    "evaluation",
    "training_instability",
    "other",
)

SETUP_KEYS: Tuple[Tuple[str, int], ...] = (
    ("experiment_name", 200),
    ("dataset_name", 200),
    ("dataset_size", 200),
    ("model_name", 200),
    ("parameter_count", 120),
    ("batch_size", 120),
    ("grad_accumulation", 120),
    ("effective_batch_size", 120),
    ("learning_rate", 160),
    ("optimizer", 160),
    ("scheduler", 160),
    ("weight_decay", 120),
    ("grad_clip", 120),
    ("sequence_length", 120),
    ("precision", 120),
    ("hardware", 300),
    ("notes", 5000),
)

MAX_DOCUMENT_BYTES = 512 * 1024
EXAMPLE_PATH = Path(__file__).with_name("examples.json")


def _now() -> float:
    return time.time()


def _finite(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _text(value: Any, limit: int, field: str, required: bool = False) -> str:
    if value is None:
        value = ""
    if not isinstance(value, str):
        raise ValueError(f"{field} must be text.")
    cleaned = value.strip()
    if required and not cleaned:
        raise ValueError(f"{field} is required.")
    if len(cleaned) > limit:
        raise ValueError(f"{field} must be {limit} characters or fewer.")
    return cleaned


def _string_list(value: Any, limit: int, item_limit: int, field: str) -> List[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"{field} must be a list of text values.")
    if len(value) > limit:
        raise ValueError(f"{field} can contain at most {limit} values.")
    result: List[str] = []
    seen = set()
    for item in value:
        text = _text(item, item_limit, field)
        if not text:
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        result.append(text)
    return result


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.casefold()).strip("_")[:40]


def _clean_issues(value: Any) -> List[str]:
    issues = _string_list(value, 10, 40, "Training issue")
    result: List[str] = []
    for issue in issues:
        key = _slug(issue)
        if not key:
            continue
        result.append(key)
    return list(dict.fromkeys(result))


def _as_int(value: Any, field: str) -> Optional[int]:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a whole number.")
    if isinstance(value, int):
        number = value
    elif isinstance(value, float) and value.is_integer():
        number = int(value)
    elif isinstance(value, str) and re.fullmatch(r"\d+", value.strip()):
        number = int(value.strip())
    else:
        raise ValueError(f"{field} must be a whole number.")
    if number < 0 or number > 10**15:
        raise ValueError(f"{field} is outside the supported range.")
    return number


def _clean_date(value: Any) -> Optional[str]:
    text = _text(value, 32, "Lesson date")
    if not text:
        return None
    try:
        datetime.strptime(text, "%Y-%m-%d")
    except ValueError:
        raise ValueError("Lesson date must use YYYY-MM-DD.")
    return text


def _clean_setup(value: Any) -> Dict[str, str]:
    if value is None:
        value = {}
    if not isinstance(value, dict):
        raise ValueError("Experimental setup must be an object.")
    return {key: _text(value.get(key), limit, f"Setup field '{key}'") for key, limit in SETUP_KEYS}


def _clean_metric_evidence(value: Any) -> List[Dict[str, Any]]:
    if value is None:
        return []
    if not isinstance(value, list) or len(value) > 16:
        raise ValueError("Metric evidence must be a list of at most 16 entries.")
    result: List[Dict[str, Any]] = []
    for item in value:
        if not isinstance(item, dict):
            raise ValueError("Each metric evidence entry must be an object.")
        label = _text(item.get("label"), 160, "Metric evidence label")
        if not label:
            continue
        entry: Dict[str, Any] = {
            "label": label,
            "value": _text(item.get("value"), 80, "Metric evidence value"),
        }
        step = _as_int(item.get("step"), "Metric evidence step")
        if step is not None:
            entry["step"] = step
        result.append(entry)
    return result


def _clean_observations(value: Any) -> Dict[str, Any]:
    if value is None:
        value = {}
    if not isinstance(value, dict):
        raise ValueError("Observations must be an object.")
    return {
        "expected": _text(value.get("expected"), 8000, "Expected result"),
        "actual": _text(value.get("actual"), 8000, "Actual result"),
        "symptoms": _string_list(value.get("symptoms"), 12, 200, "Symptoms"),
        "suspected_cause": _text(value.get("suspected_cause"), 5000, "Suspected cause"),
        "metric_evidence": _clean_metric_evidence(value.get("metric_evidence")),
    }


def _clean_solution(value: Any) -> Dict[str, str]:
    if value is None:
        value = {}
    if not isinstance(value, dict):
        raise ValueError("Solution must be an object.")
    worked = _text(value.get("worked") or "unknown", 20, "Outcome of the change").casefold()
    if worked not in ("yes", "no", "partly", "unknown"):
        raise ValueError("Outcome of the change must be yes, no, partly, or unknown.")
    return {
        "changes": _text(value.get("changes"), 8000, "Changes made"),
        "experiment_result": _text(value.get("experiment_result"), 8000, "Experiment result"),
        "worked": worked,
        "alternative": _text(value.get("alternative"), 8000, "What to try instead"),
    }


def _clean_attempts(value: Any) -> List[Dict[str, Any]]:
    if value is None:
        return []
    if not isinstance(value, list) or len(value) > 12:
        raise ValueError("A lesson can contain at most 12 attempts.")
    result: List[Dict[str, Any]] = []
    for index, raw in enumerate(value, start=1):
        if not isinstance(raw, dict):
            raise ValueError("Each attempt must be an object.")
        label = _text(raw.get("label"), 200, "Attempt label") or f"Attempt {index}"
        outcome = _text(raw.get("outcome") or "unknown", 20, "Attempt outcome").casefold()
        if outcome not in OUTCOMES:
            raise ValueError("Attempt outcome is not recognized.")
        summary = raw.get("metrics_summary")
        if summary is not None and not isinstance(summary, dict):
            raise ValueError("Attempt metrics summary must be an object.")
        if isinstance(summary, dict):
            summary = {str(key)[:60]: item for key, item in summary.items() if _finite(item) is not None}
        setup = raw.get("setup")
        if setup is not None and not isinstance(setup, dict):
            raise ValueError("Attempt setup must be an object.")
        setup = {
            str(key)[:60]: _text(item, 500, f"Attempt setup field '{key}'")
            for key, item in (setup or {}).items()
        }
        result.append(
            {
                "id": _text(raw.get("id"), 80, "Attempt id") or f"attempt_{uuid.uuid4().hex[:10]}",
                "label": label,
                "run_id": _text(raw.get("run_id"), 160, "Attempt run id") or None,
                "outcome": outcome,
                "illustrative": bool(raw.get("illustrative")),
                "setup": setup,
                "observations": _text(raw.get("observations"), 5000, "Attempt observations"),
                "metrics_summary": summary or None,
            }
        )
    return result


def _clean_recommendations(value: Any) -> List[Dict[str, Any]]:
    if value is None:
        return []
    if not isinstance(value, list) or len(value) > 10:
        raise ValueError("A lesson can contain at most 10 reusable insights.")
    result: List[Dict[str, Any]] = []
    for raw in value:
        if not isinstance(raw, dict):
            raise ValueError("Each reusable insight must be an object.")
        text = _text(raw.get("text"), 1500, "Reusable insight")
        if not text:
            continue
        evidence = _text(raw.get("evidence_level") or "personal_observation", 40, "Evidence level")
        if evidence not in EVIDENCE_LEVELS:
            raise ValueError("Evidence level is not recognized.")
        result.append(
            {
                "id": _text(raw.get("id"), 80, "Insight id") or f"insight_{uuid.uuid4().hex[:10]}",
                "text": text,
                "evidence_level": evidence,
                "issue_tags": _clean_issues(raw.get("issue_tags")),
            }
        )
    return result

class LessonManager:
    """CRUD, provenance capture, search, comparisons, and export for lessons."""

    def __init__(self, db: StudioDatabase):
        self.db = db
        self._examples_cache: Optional[List[Dict[str, Any]]] = None

    # ------------------------------------------------------------------
    # Examples and source capture
    # ------------------------------------------------------------------
    def _load_examples(self) -> List[Dict[str, Any]]:
        if self._examples_cache is None:
            try:
                payload = json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))
                examples = payload.get("examples", [])
                self._examples_cache = examples if isinstance(examples, list) else []
            except Exception:
                self._examples_cache = []
        return copy.deepcopy(self._examples_cache)

    def ensure_examples(self, workspace_id: str) -> None:
        for example in self._load_examples():
            key = str(example.get("example_key") or "")
            if not key:
                continue
            record = copy.deepcopy(example)
            record["workspace_id"] = workspace_id
            record["example_key"] = key
            record["is_example"] = True
            if workspace_id == "default":
                record["id"] = f"example_{key}"
            else:
                suffix = re.sub(r"[^a-zA-Z0-9_-]+", "_", workspace_id)[:32]
                record["id"] = f"example_{key}__{suffix}"
            record["created_at"] = _now()
            record["updated_at"] = record["created_at"]
            self.db.create_lesson_if_absent(record)

    def _read_log_excerpt(self, run_id: str, limit: int = 60) -> List[str]:
        """Best-effort global log filter.

        Logs are not stored per run, so this returns only lines that mention the
        exact run id and never presents an empty result as proof that no error
        happened.
        """
        candidates: List[Path] = [
            Path.cwd() / "tauri_debug.prev.log",
            Path.cwd() / "tauri_debug.log",
            Path.cwd() / "logs" / "tauri_debug.prev.log",
            Path.cwd() / "logs" / "tauri_debug.log",
        ]
        data_dir = os.environ.get("LLMMAKER_DATA_DIR", "").strip()
        if data_dir:
            candidates.extend(
                [
                    Path(data_dir) / "logs" / "tauri_debug.prev.log",
                    Path(data_dir) / "logs" / "tauri_debug.log",
                ]
            )
        local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app_data:
            candidates.extend(
                [
                    Path(local_app_data) / "NeuralFoundry" / "logs" / "tauri_debug.prev.log",
                    Path(local_app_data) / "NeuralFoundry" / "logs" / "tauri_debug.log",
                ]
            )

        seen_files = set()
        lines: List[str] = []
        for path in candidates:
            try:
                resolved = str(path.resolve())
            except Exception:
                continue
            if resolved in seen_files or not path.is_file():
                continue
            seen_files.add(resolved)
            try:
                with path.open("rb") as handle:
                    handle.seek(0, os.SEEK_END)
                    size = handle.tell()
                    handle.seek(max(0, size - 1_500_000))
                    raw = handle.read().decode("utf-8", errors="replace")
            except Exception:
                continue
            for line in raw.splitlines():
                if run_id not in line:
                    continue
                text = line.strip()
                for prefix in ("[PYTHON STDERR] ", "[PYTHON STDOUT] ", "[TRACE] "):
                    if prefix in text:
                        text = text.split(prefix, 1)[1]
                if text:
                    lines.append(text[:600])
        return lines[-limit:]

    def _compact_dataset(self, run: Dict[str, Any], workspace_id: str) -> Optional[Dict[str, Any]]:
        dataset_id = str(run.get("dataset_source") or "").strip()
        if not dataset_id:
            return None
        dataset = self.db.get_dataset(dataset_id)
        if not dataset:
            return {
                "recorded": False,
                "dataset_id": dataset_id,
                "note": "The dataset record referenced by this run is no longer present.",
            }
        if str(dataset.get("workspace_id") or "default") != workspace_id:
            return {
                "recorded": False,
                "dataset_id": dataset_id,
                "note": "The referenced dataset belongs to a different workspace.",
            }
        stats = dataset.get("stats") if isinstance(dataset.get("stats"), dict) else {}
        compact_stats: Dict[str, Any] = {}
        for key, value in stats.items():
            if len(compact_stats) >= 30:
                break
            if isinstance(value, (bool, int, float)):
                compact_stats[str(key)[:60]] = value
            elif isinstance(value, str):
                compact_stats[str(key)[:60]] = value[:500]
        return {
            "recorded": True,
            "dataset_id": dataset_id,
            "name": dataset.get("name") or dataset_id,
            "format": dataset.get("format"),
            "revision": dataset.get("revision"),
            "token_count": dataset.get("token_count") or 0,
            "sample_count": dataset.get("sample_count") or 0,
            "file_size_bytes": dataset.get("file_size_bytes") or 0,
            "file_available": bool(dataset.get("file_path") and os.path.isfile(str(dataset["file_path"]))),
            "stats": compact_stats,
        }

    @staticmethod
    def _summarize_metrics(metrics: Sequence[Dict[str, Any]], run: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not metrics:
            return None
        steps = [int(m.get("step") or 0) for m in metrics]
        train = [_finite(m.get("train_loss")) for m in metrics]
        val = [_finite(m.get("val_loss")) for m in metrics]
        grad = [_finite(m.get("grad_norm")) for m in metrics]
        lr = [
            _finite(m.get("muon_lr")) or _finite(m.get("adamw_lr")) or _finite(m.get("learning_rate"))
            for m in metrics
        ]
        vram = [_finite(m.get("vram_used_gb")) for m in metrics]
        train_values = [v for v in train if v is not None]
        val_pairs = [(int(m.get("step") or 0), v) for m, v in zip(metrics, val) if v is not None]
        grad_values = [v for v in grad if v is not None]
        vram_values = [v for v in vram if v is not None]
        timestamps = [_finite(m.get("timestamp")) for m in metrics]
        timestamps = [v for v in timestamps if v is not None and v > 0]
        best_val = min(val_pairs, key=lambda pair: pair[1]) if val_pairs else None
        duration = (max(timestamps) - min(timestamps)) if len(timestamps) >= 2 else None
        return {
            "first_step": steps[0],
            "last_step": steps[-1],
            "points": len(metrics),
            "first_timestamp": min(timestamps) if timestamps else None,
            "last_timestamp": max(timestamps) if timestamps else None,
            "duration_seconds": duration,
            "first_train_loss": train_values[0] if train_values else None,
            "last_train_loss": train_values[-1] if train_values else None,
            "min_train_loss": min(train_values) if train_values else None,
            "best_val_loss": best_val[1] if best_val else None,
            "best_val_step": best_val[0] if best_val else None,
            "last_val_loss": val_pairs[-1][1] if val_pairs else None,
            "max_grad_norm": max(grad_values) if grad_values else None,
            "last_grad_norm": grad_values[-1] if grad_values else None,
            "first_lr": next((v for v in lr if v is not None), None),
            "last_lr": next((v for v in reversed(lr) if v is not None), None),
            "peak_vram_gb": max(vram_values) if vram_values else None,
            "total_tokens": run.get("total_tokens") or (metrics[-1].get("tokens") if metrics else None),
        }

    @staticmethod
    def _series(metrics: Sequence[Dict[str, Any]], target: int = 120) -> List[Dict[str, Any]]:
        if not metrics:
            return []
        if len(metrics) <= target:
            selected = list(metrics)
        else:
            indices = sorted(
                {
                    round(index * (len(metrics) - 1) / (target - 1))
                    for index in range(target)
                }
            )
            selected = [metrics[index] for index in indices]
        series: List[Dict[str, Any]] = []
        for metric in selected:
            point: Dict[str, Any] = {"step": int(metric.get("step") or 0)}
            for key in ("train_loss", "val_loss", "grad_norm", "vram_used_gb", "tok_per_sec"):
                value = _finite(metric.get(key))
                if value is not None:
                    point[key] = value
            lr = (
                _finite(metric.get("muon_lr"))
                or _finite(metric.get("adamw_lr"))
                or _finite(metric.get("learning_rate"))
            )
            if lr is not None:
                point["learning_rate"] = lr
            if point.keys() - {"step"}:
                series.append(point)
        return series

    @staticmethod
    def _signals(summary: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Descriptive patterns from recorded metrics, never causal claims."""
        if not summary:
            return []
        signals: List[Dict[str, Any]] = []
        best = summary.get("best_val_loss")
        last = summary.get("last_val_loss")
        if (
            isinstance(best, (int, float))
            and isinstance(last, (int, float))
            and best > 0
            and last > best * 1.03
            and (summary.get("best_val_step") or 0) < (summary.get("last_step") or 0)
        ):
            signals.append(
                {
                    "key": "validation_loss_rose",
                    "label": "Validation loss rose after its best point",
                    "detail": f"Best {best:.4f} at step {summary.get('best_val_step')}; last {last:.4f} at step {summary.get('last_step')}.",
                    "issue_tags": ["overfitting", "evaluation"],
                }
            )
        first_train = summary.get("first_train_loss")
        last_train = summary.get("last_train_loss")
        if (
            isinstance(first_train, (int, float))
            and isinstance(last_train, (int, float))
            and first_train > 0
            and last_train > first_train * 1.05
        ):
            signals.append(
                {
                    "key": "training_loss_rose",
                    "label": "Training loss ended above its starting point",
                    "detail": f"First {first_train:.4f}; last {last_train:.4f}.",
                    "issue_tags": ["training_instability"],
                }
            )
        max_grad = summary.get("max_grad_norm")
        if isinstance(max_grad, (int, float)) and max_grad > 100:
            signals.append(
                {
                    "key": "gradient_norm_spike",
                    "label": "Large gradient norm was observed",
                    "detail": f"Maximum recorded gradient norm: {max_grad:.3f}. Thresholds are model-dependent; inspect the full curve.",
                    "issue_tags": ["high_grad_norm", "exploding_gradients"],
                }
            )
        return signals

    def build_run_context(self, run_id: str, workspace_id: str, include_logs: bool = True) -> Dict[str, Any]:
        captured_at = datetime.now(timezone.utc).isoformat()
        run = self.db.get_run(run_id)
        if not run or str(run.get("workspace_id") or "default") != workspace_id:
            return {
                "run_id": run_id,
                "run_available": False,
                "captured_at": captured_at,
                "limitations": [
                    "This run is no longer available in the current workspace. No configuration or metrics were reconstructed."
                ],
            }

        metrics = self.db.get_metrics(run_id=run_id, start_step=0, max_points=5000)
        summary = self._summarize_metrics(metrics, run)
        config = run.get("config") if isinstance(run.get("config"), dict) else {}
        arch = config.get("arch") if isinstance(config.get("arch"), dict) else {}
        opt = config.get("opt") if isinstance(config.get("opt"), dict) else {}
        es = config.get("es") if isinstance(config.get("es"), dict) else {}
        compact_arch = {
            key: arch.get(key)
            for key in (
                "id",
                "name",
                "task_type",
                "architecture_type",
                "vocab_size",
                "d_model",
                "n_layers",
                "n_q",
                "n_kv",
                "d_ff",
                "kernel_size",
                "tied_embeddings",
                "total_parameters",
            )
            if arch.get(key) is not None
        }
        dataset = self._compact_dataset(run, workspace_id)
        alerts = [
            {
                "level": alert.get("level"),
                "category": alert.get("category"),
                "message": str(alert.get("message") or "")[:1000],
                "step": alert.get("step"),
                "timestamp": alert.get("timestamp"),
            }
            for alert in self.db.list_alerts(run_id=run_id, limit=20)
        ]
        log_excerpt = self._read_log_excerpt(run_id) if include_logs else []
        limitations: List[str] = []
        if summary is None:
            limitations.append("No metric samples were recorded for this run.")
        if not log_excerpt:
            limitations.append(
                "No log lines mentioning this run were found. NeuralFoundry logs are global rather than stored per run."
            )
        if summary and summary.get("peak_vram_gb") is None:
            limitations.append("No VRAM observations were recorded for this run.")
        limitations.append(
            "The GPU model and some training arguments are not stored per run; only recorded fields are shown. Nothing was inferred or fabricated."
        )
        signals = self._signals(summary)
        return {
            "run_id": run_id,
            "run_available": True,
            "captured_at": captured_at,
            "run_name": run.get("name") or run_id,
            "status": run.get("status"),
            "current_phase": run.get("current_phase"),
            "dataset_source": run.get("dataset_source") or "",
            "created_at": run.get("created_at"),
            "updated_at": run.get("updated_at"),
            "started_at": run.get("started_at"),
            "completed_at": run.get("completed_at"),
            "error_message": run.get("error_message"),
            "config": {"arch": compact_arch, "opt": opt, "es": es},
            "dataset": dataset,
            "metrics_summary": summary,
            "series": self._series(metrics),
            "alerts": alerts,
            "log_excerpt": log_excerpt,
            "signals": signals,
            "limitations": limitations,
        }

    @staticmethod
    def _suggest_category(issue_tags: Sequence[str]) -> str:
        if any(tag in issue_tags for tag in ("overfitting", "underfitting")):
            return "Overfitting & Underfitting"
        if any(tag in issue_tags for tag in ("exploding_gradients", "high_grad_norm", "nan_loss", "numerical_instability")):
            return "Gradient Stability"
        if any(tag in issue_tags for tag in ("learning_rate", "warmup", "optimization")):
            return "Learning Rate & Optimization"
        if any(tag in issue_tags for tag in ("small_dataset", "large_batch", "data_quality", "data_leakage")):
            return "Dataset & Data Quality"
        if any(tag in issue_tags for tag in ("oom", "slow_training")):
            return "GPU & Memory Optimization"
        if "tokenization" in issue_tags:
            return "Tokenization"
        if "evaluation" in issue_tags:
            return "Evaluation & Validation"
        return "Other"

    @staticmethod
    def _setup_from_context(context: Dict[str, Any]) -> Dict[str, str]:
        setup = {key: "" for key, _ in SETUP_KEYS}
        if not context.get("run_available"):
            return setup
        arch = (context.get("config") or {}).get("arch") or {}
        opt = (context.get("config") or {}).get("opt") or {}
        dataset = context.get("dataset") or {}
        summary = context.get("metrics_summary") or {}
        setup["experiment_name"] = str(context.get("run_name") or context.get("run_id") or "")
        setup["model_name"] = str(arch.get("name") or arch.get("id") or "")
        parameters = arch.get("total_parameters")
        if _finite(parameters) is not None and float(parameters) > 0:
            setup["parameter_count"] = f"{int(float(parameters)):,}"
        setup["dataset_name"] = str(dataset.get("name") or context.get("dataset_source") or "")
        tokens = dataset.get("token_count") or 0
        samples = dataset.get("sample_count") or 0
        if tokens or samples:
            pieces = []
            if tokens:
                pieces.append(f"{int(tokens):,} tokens")
            if samples:
                pieces.append(f"{int(samples):,} samples")
            setup["dataset_size"] = " / ".join(pieces)
        lr_bits = []
        if _finite(opt.get("muon_lr")) is not None:
            lr_bits.append(f"Muon {float(opt['muon_lr']):g}")
        if _finite(opt.get("adamw_lr")) is not None:
            lr_bits.append(f"AdamW {float(opt['adamw_lr']):g}")
        setup["learning_rate"] = " / ".join(lr_bits)
        if opt:
            setup["optimizer"] = " + ".join(
                label for label, key in (("Muon", "muon_lr"), ("AdamW", "adamw_lr")) if key in opt
            )
        peak_vram = summary.get("peak_vram_gb")
        if _finite(peak_vram) is not None:
            setup["hardware"] = f"Peak VRAM observed: {float(peak_vram):.2f} GB (GPU model not recorded)"
        setup["notes"] = (
            "Auto-filled from the run's stored configuration. Fields NeuralFoundry did not capture are intentionally blank; "
            "they were not guessed."
        )
        return setup

    @staticmethod
    def _metric_evidence(context: Dict[str, Any]) -> List[Dict[str, Any]]:
        summary = context.get("metrics_summary") or {}
        if not context.get("run_available") or not summary:
            return []
        evidence: List[Dict[str, Any]] = []

        def add(label: str, key: str, step_key: Optional[str] = None, digits: int = 4) -> None:
            value = _finite(summary.get(key))
            if value is None:
                return
            entry: Dict[str, Any] = {"label": label, "value": f"{value:.{digits}f}"}
            if step_key:
                step = _as_int(summary.get(step_key), "Metric step")
                if step is not None:
                    entry["step"] = step
            evidence.append(entry)

        add("Best validation loss", "best_val_loss", "best_val_step")
        add("Last validation loss", "last_val_loss")
        add("Final training loss", "last_train_loss")
        add("Maximum gradient norm", "max_grad_norm", digits=3)
        add("Peak VRAM", "peak_vram_gb", digits=2)
        if summary.get("total_tokens"):
            evidence.append({"label": "Tokens seen", "value": f"{int(summary['total_tokens']):,}"})
        return evidence

    def source_draft(self, run_id: str, workspace_id: str) -> Dict[str, Any]:
        context = self.build_run_context(run_id, workspace_id, include_logs=True)
        issue_tags: List[str] = []
        for signal in context.get("signals") or []:
            for issue in signal.get("issue_tags") or []:
                if issue not in issue_tags:
                    issue_tags.append(issue)
        arch = (context.get("config") or {}).get("arch") or {}
        setup = self._setup_from_context(context)
        lesson_date = None
        if context.get("created_at"):
            try:
                lesson_date = datetime.fromtimestamp(float(context["created_at"]), tz=timezone.utc).strftime("%Y-%m-%d")
            except Exception:
                lesson_date = None
        title = f"{context.get('run_name') or run_id}: training lesson"
        draft = {
            "title": title[:200],
            "description": "",
            "category": self._suggest_category(issue_tags),
            "status": "draft",
            "outcome": "unknown",
            "model_name": str(arch.get("name") or arch.get("id") or ""),
            "architecture": str(arch.get("architecture_type") or ""),
            "parameter_count": _as_int(arch.get("total_parameters"), "Parameter count"),
            "lesson_date": lesson_date,
            "source_kind": "run",
            "source_run_id": run_id,
            "tags": [],
            "issue_tags": issue_tags,
            "document": {
                "schema_version": 1,
                "setup": setup,
                "observations": {
                    "expected": "",
                    "actual": "",
                    "symptoms": [],
                    "suspected_cause": "",
                    "metric_evidence": self._metric_evidence(context),
                },
                "solution": {"changes": "", "experiment_result": "", "worked": "unknown", "alternative": ""},
                "takeaway": "",
                "recommendations": [],
                "attempts": [],
                "auto_context": context,
                "field_sources": {"setup": "run", "observations": "manual", "solution": "manual"},
            },
        }
        return {
            "draft": draft,
            "context": context,
            "related": self.related_to_payload(draft, workspace_id),
        }

    # ------------------------------------------------------------------
    # Validation and record shaping
    # ------------------------------------------------------------------
    def _normalize(self, payload: Dict[str, Any], workspace_id: str, existing: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValueError("Lesson payload must be an object.")
        existing_doc = (existing or {}).get("document") or {}
        raw_document = payload.get("document")
        if raw_document is None:
            document = copy.deepcopy(existing_doc)
        elif isinstance(raw_document, dict):
            document = copy.deepcopy(raw_document)
        else:
            raise ValueError("Lesson document must be an object.")

        title = _text(payload.get("title", (existing or {}).get("title")), 200, "Title")
        if not title:
            title = "Untitled draft"
        description = _text(
            payload.get("description", (existing or {}).get("description")),
            4000,
            "Description",
        )
        category = _text(
            payload.get("category", (existing or {}).get("category") or "Other"),
            80,
            "Category",
            required=True,
        )
        if category not in CATEGORIES:
            raise ValueError("Category is not recognized.")
        status = _text(
            payload.get("status", (existing or {}).get("status") or "draft"),
            20,
            "Status",
        ).casefold()
        if status not in STATUSES:
            raise ValueError("Status must be draft, published, or archived.")
        if status == "published" and title == "Untitled draft":
            raise ValueError("Give the lesson a title before publishing it.")
        outcome = _text(
            payload.get("outcome", (existing or {}).get("outcome") or "unknown"),
            20,
            "Outcome",
        ).casefold()
        if outcome not in OUTCOMES:
            raise ValueError("Outcome must be success, failure, mixed, or unknown.")

        source_run_id = _text(
            payload.get("source_run_id", (existing or {}).get("source_run_id")),
            160,
            "Source run id",
        )
        supplied_kind = _text(
            payload.get("source_kind", (existing or {}).get("source_kind") or "manual"),
            20,
            "Source kind",
        ).casefold()
        is_example = bool((existing or {}).get("is_example"))
        if is_example:
            source_kind = "example"
        elif source_run_id:
            source_kind = "run"
        elif supplied_kind in ("manual", "example"):
            source_kind = supplied_kind
        else:
            source_kind = "manual"

        # Auto context is always produced by the backend from the recorded run.
        # A client cannot submit made-up "captured" values.
        if source_run_id:
            source_changed = not existing or existing.get("source_run_id") != source_run_id
            if source_changed:
                document["auto_context"] = self.build_run_context(source_run_id, workspace_id, include_logs=True)
            else:
                preserved = existing_doc.get("auto_context") if isinstance(existing_doc, dict) else None
                document["auto_context"] = preserved if isinstance(preserved, dict) else self.build_run_context(
                    source_run_id, workspace_id, include_logs=True
                )
        else:
            document["auto_context"] = None

        document["schema_version"] = 1
        document["setup"] = _clean_setup(document.get("setup"))
        document["observations"] = _clean_observations(document.get("observations"))
        document["solution"] = _clean_solution(document.get("solution"))
        document["takeaway"] = _text(document.get("takeaway"), 8000, "Key takeaway")
        document["recommendations"] = _clean_recommendations(document.get("recommendations"))
        document["attempts"] = _clean_attempts(document.get("attempts"))
        sources_raw = document.get("field_sources")
        if sources_raw is None or not isinstance(sources_raw, dict):
            sources_raw = {}
        sources: Dict[str, str] = {}
        for key in ("setup", "observations", "solution"):
            value = _text(sources_raw.get(key) or ("run" if key == "setup" and source_kind == "run" else "manual"), 20, "Field source")
            if value not in ("run", "manual", "mixed", "example"):
                value = "manual"
            sources[key] = value
        document["field_sources"] = sources
        if is_example:
            document["example_note"] = (
                "Educational example only. It is not a record of a real NeuralFoundry training run."
            )

        try:
            document_size = len(json.dumps(document, ensure_ascii=False).encode("utf-8"))
        except Exception as exc:
            raise ValueError("Lesson document could not be serialized.") from exc
        if document_size > MAX_DOCUMENT_BYTES:
            raise ValueError("Lesson document is too large. Keep captured context and notes under 512 KB.")

        tags = _string_list(payload.get("tags", (existing or {}).get("tags")), 12, 40, "Tag")
        issue_tags = _clean_issues(payload.get("issue_tags", (existing or {}).get("issue_tags")))
        lesson_date = _clean_date(payload.get("lesson_date", (existing or {}).get("lesson_date")))
        setup = document["setup"]
        model_name = _text(
            payload.get("model_name", (existing or {}).get("model_name")) or setup.get("model_name"),
            200,
            "Model name",
        )
        architecture = _text(
            payload.get("architecture", (existing or {}).get("architecture")),
            120,
            "Architecture",
        )
        if not architecture:
            auto = document.get("auto_context") or {}
            arch = (auto.get("config") or {}).get("arch") or {}
            architecture = str(arch.get("architecture_type") or "")
        parameter_count = _as_int(
            payload.get("parameter_count", (existing or {}).get("parameter_count")),
            "Parameter count",
        )
        if parameter_count is None:
            auto = document.get("auto_context") or {}
            arch = (auto.get("config") or {}).get("arch") or {}
            parameter_count = _as_int(arch.get("total_parameters"), "Parameter count")

        archived_at: Optional[float]
        if status == "archived":
            archived_at = (existing or {}).get("archived_at") or _now()
        else:
            archived_at = None

        return {
            "workspace_id": workspace_id,
            "title": title,
            "description": description,
            "category": category,
            "status": status,
            "outcome": outcome,
            "model_name": model_name or None,
            "architecture": architecture or None,
            "parameter_count": parameter_count,
            "lesson_date": lesson_date,
            "source_kind": source_kind,
            "source_run_id": source_run_id or None,
            "tags": tags,
            "issue_tags": issue_tags,
            "document": document,
            "is_example": is_example,
            "example_key": (existing or {}).get("example_key"),
            "created_at": (existing or {}).get("created_at"),
            "updated_at": _now(),
            "archived_at": archived_at,
        }

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------
    def create(self, payload: Dict[str, Any], workspace_id: str) -> Dict[str, Any]:
        record = self._normalize(payload, workspace_id)
        record["id"] = f"lesson_{uuid.uuid4().hex[:12]}"
        record["created_at"] = _now()
        created = self.db.create_lesson(record)
        return self.get_detail(created["id"], workspace_id)

    def update(self, lesson_id: str, payload: Dict[str, Any], workspace_id: str) -> Dict[str, Any]:
        existing = self.db.get_lesson(lesson_id, workspace_id)
        if not existing:
            raise KeyError("Lesson not found.")
        if existing.get("is_example"):
            raise PermissionError("Built-in educational examples are read-only. Duplicate one to make it yours.")
        record = self._normalize(payload, workspace_id, existing=existing)
        record["id"] = lesson_id
        record["created_at"] = existing.get("created_at")
        updated = self.db.update_lesson(lesson_id, workspace_id, record)
        if not updated:
            raise KeyError("Lesson not found.")
        return self.get_detail(lesson_id, workspace_id)

    def delete(self, lesson_id: str, workspace_id: str) -> None:
        existing = self.db.get_lesson(lesson_id, workspace_id)
        if not existing:
            raise KeyError("Lesson not found.")
        if existing.get("is_example"):
            raise PermissionError("Built-in educational examples cannot be deleted.")
        if not self.db.delete_lesson(lesson_id, workspace_id):
            raise KeyError("Lesson not found.")

    def set_archived(self, lesson_id: str, workspace_id: str, archived: bool) -> Dict[str, Any]:
        existing = self.db.get_lesson(lesson_id, workspace_id)
        if not existing:
            raise KeyError("Lesson not found.")
        if existing.get("is_example"):
            raise PermissionError("Built-in educational examples are read-only.")
        payload = {
            "title": existing["title"],
            "description": existing["description"],
            "category": existing["category"],
            "status": "archived" if archived else ("published" if existing["status"] == "archived" else existing["status"]),
            "outcome": existing["outcome"],
            "model_name": existing["model_name"],
            "architecture": existing["architecture"],
            "parameter_count": existing["parameter_count"],
            "lesson_date": existing["lesson_date"],
            "source_kind": existing["source_kind"],
            "source_run_id": existing["source_run_id"],
            "tags": existing["tags"],
            "issue_tags": existing["issue_tags"],
            "document": existing["document"],
        }
        return self.update(lesson_id, payload, workspace_id)

    def duplicate(self, lesson_id: str, workspace_id: str) -> Dict[str, Any]:
        existing = self.db.get_lesson(lesson_id, workspace_id)
        if not existing:
            raise KeyError("Lesson not found.")
        document = copy.deepcopy(existing.get("document") or {})
        document["copied_from"] = {
            "id": existing["id"],
            "title": existing["title"],
            "is_example": bool(existing.get("is_example")),
        }
        payload: Dict[str, Any] = {
            "title": (existing["title"][:191] + " (copy)"),
            "description": existing["description"],
            "category": existing["category"],
            "status": "draft",
            "outcome": existing["outcome"],
            "model_name": existing["model_name"],
            "architecture": existing["architecture"],
            "parameter_count": existing["parameter_count"],
            "lesson_date": existing["lesson_date"],
            "tags": existing["tags"],
            "issue_tags": existing["issue_tags"],
            "document": document,
        }
        if existing.get("is_example"):
            payload["title"] = (existing["title"][:180] + " (my copy)")
            payload["description"] = (
                "Adapted from an educational example. Replace the illustrative guidance with notes from your own experiment."
            )
            payload["source_kind"] = "manual"
            payload["source_run_id"] = None
            document.pop("example_note", None)
            document["adapted_from_example"] = True
        else:
            payload["source_kind"] = existing.get("source_kind") or "manual"
            payload["source_run_id"] = existing.get("source_run_id")
        return self.create(payload, workspace_id)

    # ------------------------------------------------------------------
    # Reading, search, related lessons
    # ------------------------------------------------------------------
    @staticmethod
    def _summary(record: Dict[str, Any]) -> Dict[str, Any]:
        document = record.get("document") or {}
        setup = document.get("setup") or {}
        observations = document.get("observations") or {}
        return {
            "id": record.get("id"),
            "title": record.get("title"),
            "description": record.get("description"),
            "category": record.get("category"),
            "status": record.get("status"),
            "outcome": record.get("outcome"),
            "model_name": record.get("model_name"),
            "architecture": record.get("architecture"),
            "parameter_count": record.get("parameter_count"),
            "lesson_date": record.get("lesson_date"),
            "source_kind": record.get("source_kind"),
            "source_run_id": record.get("source_run_id"),
            "tags": record.get("tags") or [],
            "issue_tags": record.get("issue_tags") or [],
            "is_example": bool(record.get("is_example")),
            "created_at": record.get("created_at"),
            "updated_at": record.get("updated_at"),
            "archived_at": record.get("archived_at"),
            "takeaway": document.get("takeaway") or "",
            "setup": setup,
            "symptoms": observations.get("symptoms") or [],
            "recommendation_count": len(document.get("recommendations") or []),
            "attempt_count": len(document.get("attempts") or []),
        }

    @staticmethod
    def _stats(records: Sequence[Dict[str, Any]], all_records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        real = [r for r in records if not r.get("is_example") and r.get("status") != "archived"]
        archived = [r for r in all_records if not r.get("is_example") and r.get("status") == "archived"]
        examples = [r for r in all_records if r.get("is_example")]
        outcomes: Dict[str, set] = {}
        for record in real:
            refs: List[str] = []
            if record.get("source_kind") == "run" and record.get("source_run_id"):
                refs.append(str(record["source_run_id"]))
            for attempt in (record.get("document") or {}).get("attempts") or []:
                if attempt.get("run_id"):
                    refs.append(str(attempt["run_id"]))
            if not refs:
                refs = [f"manual:{record.get('id')}"]
            for ref in refs:
                outcomes.setdefault(ref, set()).add(record.get("outcome") or "unknown")
        top_problems: Dict[str, int] = {}
        by_category: Dict[str, int] = {}
        for record in real:
            by_category[record.get("category") or "Other"] = by_category.get(record.get("category") or "Other", 0) + 1
            for issue in record.get("issue_tags") or []:
                top_problems[issue] = top_problems.get(issue, 0) + 1
        recents = sorted(real, key=lambda item: float(item.get("updated_at") or 0), reverse=True)[:6]
        return {
            "documented_experiments": len(outcomes),
            "successful_experiments": sum(1 for values in outcomes.values() if "success" in values),
            "failed_experiments": sum(1 for values in outcomes.values() if "failure" in values),
            "lessons_created": len(real),
            "published": sum(1 for r in real if r.get("status") == "published"),
            "drafts": sum(1 for r in real if r.get("status") == "draft"),
            "archived": len(archived),
            "examples": len(examples),
            "top_problems": sorted(
                ({"issue": key, "count": value} for key, value in top_problems.items()),
                key=lambda item: (-item["count"], item["issue"]),
            )[:8],
            "by_category": sorted(
                ({"category": key, "count": value} for key, value in by_category.items()),
                key=lambda item: (-item["count"], item["category"]),
            ),
            "recent": [LessonManager._summary(record) for record in recents],
        }

    @staticmethod
    def _facets(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        def counts(values: Iterable[str]) -> List[Dict[str, Any]]:
            tally: Dict[str, int] = {}
            for value in values:
                if value:
                    tally[value] = tally.get(value, 0) + 1
            return [{"value": key, "count": value} for key, value in sorted(tally.items())]

        return {
            "categories": counts(str(r.get("category") or "Other") for r in records),
            "outcomes": counts(str(r.get("outcome") or "unknown") for r in records),
            "models": counts(str(r.get("model_name") or "") for r in records),
            "architectures": counts(str(r.get("architecture") or "") for r in records),
            "issues": counts(issue for r in records for issue in (r.get("issue_tags") or [])),
            "tags": counts(tag for r in records for tag in (r.get("tags") or [])),
        }

    def _all(self, workspace_id: str, include_examples: bool = True) -> List[Dict[str, Any]]:
        if include_examples:
            self.ensure_examples(workspace_id)
        return self.db.list_lessons(workspace_id)

    def list(
        self,
        workspace_id: str,
        *,
        query: str = "",
        category: str = "",
        outcome: str = "",
        model: str = "",
        architecture: str = "",
        issue: str = "",
        tag: str = "",
        status: str = "",
        include_examples: bool = True,
        examples_only: bool = False,
        include_archived: bool = False,
        limit: int = 500,
        offset: int = 0,
    ) -> Dict[str, Any]:
        self.ensure_examples(workspace_id)
        records = self.db.list_lessons(workspace_id)
        terms = [term.casefold() for term in query.strip().split() if term.strip()]
        filtered: List[Dict[str, Any]] = []
        for record in records:
            if examples_only and not record.get("is_example"):
                continue
            if not include_examples and record.get("is_example"):
                continue
            if status:
                if status not in STATUSES or record.get("status") != status:
                    continue
            elif not include_archived and record.get("status") == "archived":
                continue
            if category and record.get("category") != category:
                continue
            if outcome and record.get("outcome") != outcome:
                continue
            if model and record.get("model_name") != model:
                continue
            if architecture and record.get("architecture") != architecture:
                continue
            if issue and issue not in (record.get("issue_tags") or []):
                continue
            if tag and tag.casefold() not in [str(t).casefold() for t in (record.get("tags") or [])]:
                continue
            if terms:
                document = record.get("document") or {}
                haystack = " ".join(
                    [
                        str(record.get("title") or ""),
                        str(record.get("description") or ""),
                        str(record.get("category") or ""),
                        str(record.get("model_name") or ""),
                        str(record.get("architecture") or ""),
                        " ".join(record.get("tags") or []),
                        " ".join(record.get("issue_tags") or []),
                        str(document.get("takeaway") or ""),
                        json.dumps(document.get("setup") or {}, ensure_ascii=False),
                        json.dumps(document.get("observations") or {}, ensure_ascii=False),
                        json.dumps(document.get("solution") or {}, ensure_ascii=False),
                    ]
                ).casefold()
                if any(term not in haystack for term in terms):
                    continue
            filtered.append(record)
        filtered.sort(key=lambda item: (bool(item.get("is_example")), -float(item.get("updated_at") or 0)))
        total = len(filtered)
        safe_limit = max(1, min(int(limit), 500))
        safe_offset = max(0, int(offset))
        page = filtered[safe_offset : safe_offset + safe_limit]
        return {
            "lessons": [self._summary(record) for record in page],
            "total": total,
            "stats": self._stats(records, records),
            "facets": self._facets([r for r in records if r.get("status") != "archived"]),
        }

    def _related(self, record: Dict[str, Any], records: Sequence[Dict[str, Any]], limit: int = 4) -> List[Dict[str, Any]]:
        own_issues = set(record.get("issue_tags") or [])
        own_tags = {str(tag).casefold() for tag in (record.get("tags") or [])}
        ranked: List[Tuple[int, str, Dict[str, Any]]] = []
        for other in records:
            if other.get("id") == record.get("id") or other.get("status") == "archived":
                continue
            score = 0
            reasons: List[str] = []
            shared_issues = own_issues.intersection(other.get("issue_tags") or [])
            if shared_issues:
                score += 3 * len(shared_issues)
                reasons.append("shares " + ", ".join(sorted(shared_issues)))
            if record.get("category") and record.get("category") == other.get("category"):
                score += 2
                reasons.append("same category")
            if record.get("model_name") and record.get("model_name") == other.get("model_name"):
                score += 2
                reasons.append("same model")
            shared_tags = own_tags.intersection({str(tag).casefold() for tag in (other.get("tags") or [])})
            if shared_tags:
                score += len(shared_tags)
                reasons.append("shared tags")
            if score >= 2:
                item = self._summary(other)
                item["relation"] = "; ".join(reasons)
                ranked.append((score, str(other.get("id")), item))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        return [item[2] for item in ranked[:limit]]

    def related_to_payload(self, payload: Dict[str, Any], workspace_id: str) -> List[Dict[str, Any]]:
        records = self._all(workspace_id)
        pseudo = {
            "id": "",
            "category": payload.get("category"),
            "model_name": payload.get("model_name"),
            "tags": payload.get("tags") or [],
            "issue_tags": payload.get("issue_tags") or [],
        }
        return self._related(pseudo, records)

    def get_detail(self, lesson_id: str, workspace_id: str) -> Dict[str, Any]:
        self.ensure_examples(workspace_id)
        record = self.db.get_lesson(lesson_id, workspace_id)
        if not record:
            raise KeyError("Lesson not found.")
        record = copy.deepcopy(record)
        document = record.get("document") or {}
        source_run = None
        source_available = False
        if record.get("source_run_id"):
            run = self.db.get_run(str(record["source_run_id"]))
            if run and str(run.get("workspace_id") or "default") == workspace_id:
                source_available = True
                source_run = {
                    "id": run.get("id"),
                    "name": run.get("name"),
                    "status": run.get("status"),
                    "error_message": run.get("error_message"),
                    "updated_at": run.get("updated_at"),
                    "dataset_source": run.get("dataset_source"),
                }
        record["source_run_available"] = source_available
        record["source_run"] = source_run
        attempts = []
        for attempt in document.get("attempts") or []:
            item = copy.deepcopy(attempt)
            run_id = item.get("run_id")
            run_available = False
            current_status = None
            if run_id:
                run = self.db.get_run(str(run_id))
                if run and str(run.get("workspace_id") or "default") == workspace_id:
                    run_available = True
                    current_status = run.get("status")
            item["run_available"] = run_available
            item["current_run_status"] = current_status
            attempts.append(item)
        document["attempts"] = attempts
        record["document"] = document
        records = self.db.list_lessons(workspace_id)
        record["related"] = self._related(record, records)
        revisions = self.db.list_lesson_revisions(lesson_id, limit=100)
        record["revision_count"] = len(revisions)
        record["latest_revision"] = revisions[0]["version"] if revisions else 0
        return record

    def revisions(self, lesson_id: str, workspace_id: str) -> List[Dict[str, Any]]:
        record = self.db.get_lesson(lesson_id, workspace_id)
        if not record:
            raise KeyError("Lesson not found.")
        return self.db.list_lesson_revisions(lesson_id, limit=30)

    # ------------------------------------------------------------------
    # Reusable insights
    # ------------------------------------------------------------------
    def insights(
        self,
        workspace_id: str,
        *,
        query: str = "",
        evidence: str = "",
        issue: str = "",
        include_examples: bool = True,
        include_drafts: bool = False,
        limit: int = 200,
    ) -> Dict[str, Any]:
        records = self._all(workspace_id, include_examples=include_examples)
        terms = [term.casefold() for term in query.strip().split() if term.strip()]
        evidence_counts: Dict[str, int] = {level: 0 for level in EVIDENCE_LEVELS}
        items: List[Dict[str, Any]] = []
        for record in records:
            if record.get("status") == "archived":
                continue
            if record.get("is_example") and not include_examples:
                continue
            if not include_drafts and record.get("status") != "published":
                continue
            for recommendation in (record.get("document") or {}).get("recommendations") or []:
                level = recommendation.get("evidence_level") or "personal_observation"
                if evidence and level != evidence:
                    continue
                rec_issues = recommendation.get("issue_tags") or record.get("issue_tags") or []
                if issue and issue not in rec_issues:
                    continue
                haystack = " ".join(
                    [
                        str(recommendation.get("text") or ""),
                        str(record.get("title") or ""),
                        str(record.get("category") or ""),
                        " ".join(rec_issues),
                    ]
                ).casefold()
                if any(term not in haystack for term in terms):
                    continue
                evidence_counts[level] = evidence_counts.get(level, 0) + 1
                items.append(
                    {
                        "id": recommendation.get("id"),
                        "text": recommendation.get("text"),
                        "evidence_level": level,
                        "issue_tags": rec_issues,
                        "lesson_id": record.get("id"),
                        "lesson_title": record.get("title"),
                        "category": record.get("category"),
                        "is_example": bool(record.get("is_example")),
                        "updated_at": record.get("updated_at"),
                    }
                )
        rank = {"experimentally_validated": 0, "repeated_pattern": 1, "best_practice": 2, "personal_observation": 3}
        items.sort(key=lambda item: (rank.get(item["evidence_level"], 9), -float(item.get("updated_at") or 0)))
        return {
            "insights": items[: max(1, min(int(limit), 500))],
            "total": len(items),
            "evidence_counts": evidence_counts,
            "note": "Evidence levels describe how an insight was established. They are not automatic truth claims; check the lesson context.",
        }

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------
    @staticmethod
    def _format_metric(value: Any, digits: int = 4) -> str:
        number = _finite(value)
        if number is None:
            return "—"
        return f"{number:,.{digits}f}"

    def export_json(self, lesson_id: str, workspace_id: str) -> Dict[str, Any]:
        record = self.get_detail(lesson_id, workspace_id)
        return {
            "schema": "neuralfoundry.training_lesson",
            "schema_version": 1,
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "lesson": record,
        }

    def export_markdown(self, lesson_id: str, workspace_id: str) -> str:
        record = self.get_detail(lesson_id, workspace_id)
        document = record.get("document") or {}
        setup = document.get("setup") or {}
        observations = document.get("observations") or {}
        solution = document.get("solution") or {}
        lines: List[str] = []
        lines.append(f"# {record.get('title') or 'Untitled lesson'}")
        lines.append("")
        if record.get("is_example"):
            lines.append("> **Educational example.** This is not a record of a real training run.")
            lines.append("")
        lines.append(f"**Category:** {record.get('category') or 'Other'}  ")
        lines.append(f"**Outcome:** {record.get('outcome') or 'unknown'}  ")
        lines.append(f"**Status:** {record.get('status') or 'draft'}  ")
        if record.get("model_name"):
            lines.append(f"**Model:** {record.get('model_name')}  ")
        if record.get("architecture"):
            lines.append(f"**Architecture:** {record.get('architecture')}  ")
        if record.get("lesson_date"):
            lines.append(f"**Lesson date:** {record.get('lesson_date')}  ")
        if record.get("tags"):
            lines.append(f"**Tags:** {', '.join(record['tags'])}  ")
        if record.get("issue_tags"):
            lines.append(f"**Training issues:** {', '.join(record['issue_tags'])}  ")
        lines.append("")
        if record.get("description"):
            lines.extend([record["description"], ""])
        lines.append("## Experimental setup")
        lines.append("")
        for key, label in (
            ("experiment_name", "Experiment"),
            ("dataset_name", "Dataset"),
            ("dataset_size", "Dataset size"),
            ("model_name", "Model"),
            ("batch_size", "Batch size"),
            ("grad_accumulation", "Gradient accumulation"),
            ("effective_batch_size", "Effective batch size"),
            ("learning_rate", "Learning rate"),
            ("optimizer", "Optimizer"),
            ("scheduler", "Scheduler"),
            ("weight_decay", "Weight decay"),
            ("grad_clip", "Gradient clipping"),
            ("sequence_length", "Sequence length"),
            ("precision", "Precision"),
            ("hardware", "Hardware observed"),
        ):
            if setup.get(key):
                lines.append(f"- **{label}:** {setup[key]}")
        if setup.get("notes"):
            lines.extend(["", setup["notes"]])
        lines.append("")
        lines.append("## What I expected")
        lines.extend([observations.get("expected") or "Not recorded.", ""])
        lines.append("## What actually happened")
        lines.extend([observations.get("actual") or "Not recorded.", ""])
        if observations.get("symptoms"):
            lines.append("### Symptoms")
            lines.extend([f"- {item}" for item in observations["symptoms"]])
            lines.append("")
        if observations.get("suspected_cause"):
            lines.extend(["### Suspected cause", observations["suspected_cause"], ""])
        if observations.get("metric_evidence"):
            lines.extend(["### Metric evidence", ""])
            for item in observations["metric_evidence"]:
                step = f" (step {item['step']})" if item.get("step") is not None else ""
                lines.append(f"- **{item.get('label')}:** {item.get('value')}{step}")
            lines.append("")
        lines.append("## What I changed")
        lines.extend([solution.get("changes") or "Not recorded.", ""])
        lines.append("## Result")
        lines.extend([solution.get("experiment_result") or "Not recorded.", ""])
        lines.append(f"**Did the change work?** {solution.get('worked') or 'unknown'}")
        lines.append("")
        if solution.get("alternative"):
            lines.extend(["**What to try instead:**", "", solution["alternative"], ""])
        lines.append("## Key takeaway")
        lines.extend([document.get("takeaway") or "Not written yet.", ""])
        if document.get("recommendations"):
            lines.append("## Reusable insights")
            lines.append("")
            for item in document["recommendations"]:
                lines.append(
                    f"- **[{item.get('evidence_level')}]** {item.get('text')}"
                )
            lines.append("")
        attempts = document.get("attempts") or []
        if attempts:
            lines.append("## Attempts")
            lines.append("")
            for attempt in attempts:
                lines.append(f"### {attempt.get('label')}")
                lines.append("")
                if attempt.get("illustrative"):
                    lines.append("*Illustrative attempt, not a real run.*")
                    lines.append("")
                lines.append(f"**Outcome:** {attempt.get('outcome') or 'unknown'}")
                if attempt.get("run_id"):
                    lines.append(f"**Run:** {attempt.get('run_id')}")
                if attempt.get("setup"):
                    for key, value in attempt["setup"].items():
                        if value:
                            lines.append(f"- **{key.replace('_', ' ').title()}:** {value}")
                if attempt.get("observations"):
                    lines.extend(["", attempt["observations"]])
                summary = attempt.get("metrics_summary") or {}
                if summary:
                    lines.extend(["", "| Metric | Value |", "| --- | --- |"])
                    for key, value in summary.items():
                        lines.append(f"| {key.replace('_', ' ')} | {value} |")
                lines.append("")
        auto = document.get("auto_context") or {}
        if auto:
            lines.append("## Captured from run")
            lines.append("")
            lines.append(f"- **Run:** {auto.get('run_id')}")
            if auto.get("run_available"):
                lines.append(f"- **Run name:** {auto.get('run_name')}")
                lines.append(f"- **Status:** {auto.get('status')}")
                summary = auto.get("metrics_summary") or {}
                if summary:
                    lines.append(f"- **Steps recorded:** {summary.get('first_step')} → {summary.get('last_step')}")
                    lines.append(f"- **Best validation loss:** {self._format_metric(summary.get('best_val_loss'))}")
                    lines.append(f"- **Final training loss:** {self._format_metric(summary.get('last_train_loss'))}")
                    lines.append(f"- **Maximum gradient norm:** {self._format_metric(summary.get('max_grad_norm'), 3)}")
                    lines.append(f"- **Peak VRAM:** {self._format_metric(summary.get('peak_vram_gb'), 2)} GB")
                dataset = auto.get("dataset") or {}
                if dataset.get("name"):
                    lines.append(f"- **Dataset:** {dataset.get('name')}")
                    lines.append(f"- **Dataset tokens:** {dataset.get('token_count') or 0:,}")
                    lines.append(f"- **Dataset samples:** {dataset.get('sample_count') or 0:,}")
                if auto.get("signals"):
                    lines.append("- **Observed signals (descriptive, not causal):**")
                    for signal in auto["signals"]:
                        lines.append(f"  - {signal.get('label')}: {signal.get('detail')}")
            else:
                lines.append("- The source run is no longer available. This lesson keeps the captured snapshot, not a reconstruction.")
            for limitation in auto.get("limitations") or []:
                lines.append(f"- *Limitation:* {limitation}")
            lines.append("")
        if record.get("related"):
            lines.append("## Related lessons")
            lines.append("")
            for related in record["related"]:
                label = " (educational example)" if related.get("is_example") else ""
                lines.append(f"- {related.get('title')}{label} — {related.get('relation')}")
            lines.append("")
        lines.append("---")
        lines.append(
            f"Exported from NeuralFoundry Training Playbook on {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}."
        )
        lines.append("")
        return "\n".join(lines)
