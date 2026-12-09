"""
src/worker/training_worker.py
Decoupled training worker process running General Causal LM 48.5M training loop.
Communicates via multiprocessing Queues using WorkerCommand and WorkerEvent.
Guarantees GPU memory safety, loss stability monitoring, and atomic checkpointing.
"""

from __future__ import annotations

import logging
import math
import os
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ..checkpoints.manager import CheckpointManager
from ..dashboard.early_stopping import EarlyStoppingConfig, OverfittingDetector
from ..data.custom_loader import CustomDatasetEngine
from ..db.database import StudioDatabase
from ..model.architecture import ModelConfig, CausalLM
from ..telemetry.hardware import HardwareMonitor
from ..telemetry.vram_guard import VRAMAlertLevel, VRAMGuard, VRAMThresholdConfig
from ..tokenizer.tokenizer import ModelTokenizer
from ..training.factory import create_model_from_dict, create_optimizers_from_dict
from ..training.loss import ChunkedCrossEntropyLoss
from ..training.scheduler import WSDScheduler
from ..training.task_adapter import BaseTaskAdapter, TaskAdapterFactory
from ..training.trainer import Trainer, TrainingConfig
from ..utils.paths import checkpoints_dir, workspaces_dir
from .protocol import CommandType, EventType, RunState, WorkerCommand, WorkerEvent
from .state_machine import RunStateMachine

logger = logging.getLogger("TrainingWorker")


def _model_vocab_size(model: Any) -> int:
    """Reads vocab_size from either a ModelConfig object or a dict config."""
    config = getattr(model, "config", None)
    if isinstance(config, dict):
        try:
            return int(config.get("vocab_size", 0) or 0)
        except (TypeError, ValueError):
            return 0
    try:
        return int(getattr(config, "vocab_size", 0) or 0)
    except (TypeError, ValueError):
        return 0


def _vocabulary_mismatch_message(
    model: Any,
    train_inputs: Any,
    val_inputs: Any = None,
) -> Optional[str]:
    """Returns an error message when dataset token ids exceed the embedding table.

    Custom graph models keep a plain dict config, so the previous
    getattr(model.config, "vocab_size") check silently returned 0 and every
    mismatch crashed later with an opaque device-side assert.
    """
    model_vocab = _model_vocab_size(model)
    if model_vocab <= 0:
        return None
    tensors = [t for t in (train_inputs, val_inputs) if t is not None and int(t.numel()) > 0]
    if not tensors:
        return None
    observed_max = max(int(t.max().item()) for t in tensors)
    if observed_max < model_vocab:
        return None
    return (
        f"Dataset token ids reach {observed_max}, but the selected network's "
        f"vocabulary is {model_vocab}. Choose a tokenizer/network pair with the same vocabulary."
    )

def _first_int(mapping: Dict[str, Any], keys: List[str], default: int) -> int:
    """Returns the first explicitly provided integer value, treating 0 as valid.

    Using ``a or b or default`` silently converts an explicit 0 (the documented way
    to disable periodic validation/checkpointing) back into the default interval.
    """
    for key in keys:
        value = mapping.get(key)
        if value is None or value == "":
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            logger.warning("Ignoring non-numeric %s=%r in run payload", key, value)
    return default


def _schedule_factor(
    schedule_type: str,
    step: int,
    total_steps: int,
    warmup_steps: int,
    stable_steps: int,
    min_lr_ratio: float,
) -> Tuple[float, str]:
    """Return the user LR schedule factor at an absolute (global) step.

    The step argument is the run step, not the number of steps executed in
    this process. Keeping this pure makes resume continuity testable.
    """
    total_steps = max(1, int(total_steps))
    step = max(0, int(step))
    warmup = min(max(1, int(warmup_steps)), max(1, total_steps // 2))
    # A stable window longer than the run would otherwise hide the decay
    # boundary beyond total_steps. Clamp it so the schedule always ends where
    # the phase ends.
    stable = max(0, min(int(stable_steps), max(0, total_steps - warmup)))
    min_ratio = max(0.0001, min(0.5, float(min_lr_ratio)))
    kind = (schedule_type or "wsd").lower()

    if kind == "wsd":
        if step < warmup:
            return max(0.01, step / float(warmup)), "warmup"
        if step <= (warmup + stable):
            return 1.0, "stable"
        decay_start = warmup + stable
        decay_span = max(1, total_steps - decay_start)
        progress = min(1.0, max(0.0, (step - decay_start) / float(decay_span)))
        cosine_mult = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine_mult, "decay"

    if kind in ("cosine", "cos"):
        if step < warmup:
            return max(0.01, step / float(warmup)), "warmup"
        decay_span = max(1, total_steps - warmup)
        progress = min(1.0, max(0.0, (step - warmup) / float(decay_span)))
        cosine_mult = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine_mult, "decay"

    if kind == "linear":
        if step < warmup:
            return max(0.01, step / float(warmup)), "warmup"
        decay_span = max(1, total_steps - warmup)
        progress = min(1.0, max(0.0, (step - warmup) / float(decay_span)))
        return min_ratio + (1.0 - min_ratio) * (1.0 - progress), "decay"

    return 1.0, "constant"


def _phase_schedule_window(target_steps: int, phase_start_step: int) -> Tuple[int, int]:
    """Return (relative_start, total_steps) for a phase-local LR schedule.

    A new phase (for example SFT after pretraining) must get its own warmup
    and decay window. Reusing the global checkpoint step would put it straight
    into the decay tail and make the LR collapse on the first step.
    """
    total = max(1, int(target_steps))
    start = max(0, min(int(phase_start_step), total - 1))
    return start, max(1, total - start)


def _fallback_phase_start(phase: str, start_step: int, start_tokens: int) -> Tuple[int, int]:
    """Choose the phase origin when an old checkpoint has no stored context.

    Pretraining always began at zero, so an old pretrain checkpoint must not
    restart its warmup/epoch budget halfway through. Other phases (SFT and
    alignment) may have begun at the loaded checkpoint, so treat that as their
    origin to give them a complete phase budget."""
    if (phase or "").lower() in ("pretrain", "causal_lm"):
        return 0, 0
    return int(start_tokens), int(start_step)


def _phase_continuation_mismatch(
    loaded_phase: Optional[str],
    loaded_dataset_name: Optional[str],
    loaded_dataset_tokens: Optional[int],
    phase: str,
    dataset_name: str,
    current_dataset_tokens: Optional[int],
) -> Optional[str]:
    """Return why a checkpoint cannot continue the current phase, if it cannot.

    A checkpoint from the same phase and dataset can continue its warmup and
    epoch budget. If the dataset was rebuilt or repaired, its token count
    changes; resuming from the old checkpoint must then start a new phase so
    the model gets a full pass over the corrected data instead of the few
    tokens left in the old phase.
    """
    if (loaded_phase or phase) != phase:
        return "phase changed"
    if loaded_dataset_name and loaded_dataset_name != str(dataset_name):
        return "dataset changed"
    if loaded_dataset_tokens is not None and current_dataset_tokens is not None:
        try:
            if int(loaded_dataset_tokens) != int(current_dataset_tokens):
                return "dataset size changed"
        except (TypeError, ValueError):
            pass
    return None


def _checkpoint_retention_limit(settings: Dict[str, Any], default: int = 4) -> int:
    """Read the checkpoint retention setting, clamped to a usable count."""
    try:
        value = int(settings.get("max_checkpoints_kept", default))
    except (TypeError, ValueError):
        value = default
    return max(1, value)


def _epoch_session_budget(
    phase_start_tokens: int,
    total_tokens: int,
    target_epochs: int,
    train_len: int,
    tokens_per_step: int,
    start_step: int,
) -> Tuple[int, int, int, int, int]:
    """Calculate an epoch budget relative to the current phase start.

    Token counters are global for the model, but epoch targets are per phase.
    Without subtracting `phase_start_tokens`, a fresh SFT phase inherits the
    pretraining token count and has "no epochs left" on its first step.
    """
    phase_start = max(0, int(phase_start_tokens))
    total = max(0, int(total_tokens))
    phase_tokens_done = max(0, total - phase_start)
    global_target_tokens = phase_start + int(target_epochs * train_len)
    session_target_tokens = max(1, global_target_tokens - total)
    session_steps = max(1, math.ceil(session_target_tokens / max(1, int(tokens_per_step))))
    target_steps = int(start_step) + session_steps
    return (
        global_target_tokens,
        session_target_tokens,
        session_steps,
        target_steps,
        phase_tokens_done,
    )


class _NonMainProcessDB:
    """Read-through database facade that drops writes on non-zero DDP ranks.

    SQLite is a single-writer store; only rank 0 may persist run state, metrics,
    checkpoints and alerts. Reads still work so every rank sees the same config.
    """

    _WRITE_PREFIXES = (
        "log_", "save_", "update_", "insert_", "delete_", "create_",
        "record_", "set_", "upsert_", "mark_", "register_", "prune_", "clear_",
    )

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._inner, name)
        if callable(attr) and name.startswith(self._WRITE_PREFIXES):
            def _skip(*args: Any, **kwargs: Any) -> None:
                logger.debug("Skipping %s on non-zero DDP rank", name)
                return None
            return _skip
        return attr


class TrainingWorkerProcess:
    """Manages the full lifecycle of training inside an isolated process."""

    def __init__(
        self,
        cmd_queue: Any,
        event_queue: Any,
        device_str: Optional[str] = None,
        db_path: Optional[str] = None,
    ) -> None:
        self.cmd_queue = cmd_queue
        self.event_queue = event_queue
        self.device_str = device_str
        self.db = StudioDatabase(db_path) if db_path else StudioDatabase()
        try:
            initial_settings = self.db.get_settings()
        except Exception:
            initial_settings = {}
        self.checkpoint_manager = CheckpointManager(
            db=self.db,
            max_checkpoints=_checkpoint_retention_limit(initial_settings),
        )
        self.hardware_monitor = HardwareMonitor()
        self.vram_guard = VRAMGuard()

        self.state_machine = RunStateMachine(
            initial_state=RunState.IDLE,
            on_transition=self._handle_state_transition,
        )

        # Set once the current session has fully finished (DB flushed, terminal event
        # emitted, GPU resources released). The standalone runner waits on this before
        # exiting so terminal events can never truncate persistence work.
        self.session_done = threading.Event()
        self.session_done.set()

        self.current_run_id: Optional[str] = None
        self.current_phase: str = "pretrain"
        # Token/step position where the current phase (and dataset) started.
        # Epoch targets are relative to this point so a fresh SFT phase does
        # not inherit the token count of an earlier pretraining phase.
        self.phase_start_tokens: Optional[int] = None
        self.phase_start_step: Optional[int] = None
        self.phase_dataset_tokens: Optional[int] = None
        self.phase_dataset_name: Optional[str] = None
        self.lr_multiplier: float = 1.0
        self.dynamic_muon_lr: Optional[float] = None
        self.dynamic_adamw_lr: Optional[float] = None
        self.auto_lr_adjust: bool = True
        self.adaptive_lr_factor: float = 1.0
        self.stop_requested: bool = False
        self.manual_val_requested: bool = False
        self.manual_chk_requested: bool = False

        # Active parameter count of the model under training, used for the FLOPs estimate.
        self.param_count: int = 0

        # Moving average of loss for spike detection
        self.loss_ema: Optional[float] = None
        self.ema_alpha: float = 0.05
        self._last_vram_alert_time: float = 0.0
        self._last_emergency_save_time: float = 0.0
        self._last_webhook_progress_time: float = 0.0

    def _handle_state_transition(self, old_state: RunState, new_state: RunState) -> None:
        event = WorkerEvent(
            event_type=EventType.STATE_CHANGED,
            run_id=self.current_run_id,
            payload={
                "old_state": old_state.value,
                "new_state": new_state.value,
                "state": new_state.value,
            },
        )
        self._send_event(event)
        if self.current_run_id:
            self.db.update_run_status(self.current_run_id, new_state.value)

    def _send_event(self, event: WorkerEvent) -> None:
        try:
            self.event_queue.put_nowait(event.to_dict())
        except Exception as e:
            logger.error("Failed to enqueue worker event: %s", e)

    def _fail_run(
        self,
        run_id: str,
        message: str,
        category: str = "TRAINING_FAILED",
        step: int = 0,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Persists and broadcasts a failure so the UI never sees a silent stop."""
        logger.error("Run %s failed: %s", run_id, message)
        try:
            self.db.log_alert(
                level="CRITICAL",
                category=category,
                message=message,
                run_id=run_id,
                step=step,
            )
        except Exception as exc:
            logger.warning("Could not log failure alert for %s: %s", run_id, exc)
        try:
            self.db.update_run_status(
                run_id,
                RunState.FAILED.value,
                step=step,
                error_message=message,
            )
        except Exception as exc:
            logger.warning("Could not persist failure for %s: %s", run_id, exc)
        payload: Dict[str, Any] = {"error": message}
        if extra:
            payload.update(extra)
        self._send_event(WorkerEvent(
            event_type=EventType.RUN_FAILED,
            run_id=run_id,
            step=step,
            payload=payload,
        ))
        try:
            self.state_machine.transition_to(RunState.FAILED)
        except Exception:
            pass

    def _save_checkpoint(self, **kwargs: Any) -> Path:
        """Save a checkpoint with the active phase/dataset progress attached."""
        kwargs.setdefault("phase_start_tokens", self.phase_start_tokens)
        kwargs.setdefault("phase_start_step", self.phase_start_step)
        kwargs.setdefault("dataset_tokens", self.phase_dataset_tokens)
        kwargs.setdefault("dataset_name", self.phase_dataset_name)
        return self.checkpoint_manager.save_checkpoint(**kwargs)

    def _poll_commands(self) -> None:
        while True:
            try:
                cmd_dict = self.cmd_queue.get_nowait()
                cmd = WorkerCommand.from_dict(cmd_dict)
                self._handle_command(cmd)
            except queue.Empty:
                break
            except Exception as e:
                logger.error("Error reading command: %s", e)
                break

    def _handle_command(self, cmd: WorkerCommand) -> None:
        logger.info("Worker received command: %s", cmd.command_type.value)
        ct = cmd.command_type

        if ct == CommandType.PAUSE_RUN:
            if self.state_machine.can_transition_to(RunState.PAUSING):
                self.state_machine.transition_to(RunState.PAUSING)
        elif ct == CommandType.RESUME_RUN:
            if self.state_machine.can_transition_to(RunState.RUNNING):
                self.state_machine.transition_to(RunState.RUNNING)
        elif ct == CommandType.STOP_RUN:
            self.stop_requested = True
            if self.state_machine.can_transition_to(RunState.STOPPING):
                self.state_machine.transition_to(RunState.STOPPING)
        elif ct == CommandType.SAVE_CHECKPOINT:
            self.manual_chk_requested = True
        elif ct == CommandType.RUN_VALIDATION:
            self.manual_val_requested = True
        elif ct == CommandType.SET_LR_MULTIPLIER:
            if "multiplier" in cmd.payload and cmd.payload["multiplier"] is not None:
                self.lr_multiplier = float(cmd.payload["multiplier"])
            if "muon_lr" in cmd.payload and cmd.payload["muon_lr"] is not None:
                self.dynamic_muon_lr = float(cmd.payload["muon_lr"])
            if "adamw_lr" in cmd.payload and cmd.payload["adamw_lr"] is not None:
                self.dynamic_adamw_lr = float(cmd.payload["adamw_lr"])
            if "auto_adjust" in cmd.payload:
                self.auto_lr_adjust = bool(cmd.payload["auto_adjust"])
            logger.info(
                "Updated dynamic LR settings: multiplier=%.3f, muon=%s, adamw=%s, auto_adjust=%s",
                self.lr_multiplier,
                self.dynamic_muon_lr,
                self.dynamic_adamw_lr,
                self.auto_lr_adjust,
            )

    def run_loop(self) -> None:
        """Main process loop listening for commands and executing training."""
        logger.info("Training worker process ready.")

        while True:
            try:
                # Check commands
                try:
                    cmd_dict = self.cmd_queue.get(timeout=0.1)
                    cmd = WorkerCommand.from_dict(cmd_dict)
                    if cmd.command_type == CommandType.START_RUN:
                        self.session_done.clear()
                        try:
                            self._execute_training_session(cmd.payload)
                        finally:
                            self.session_done.set()
                    else:
                        self._handle_command(cmd)
                except queue.Empty:
                    continue
            except KeyboardInterrupt:
                logger.info("Worker interrupted by user.")
                break
            except Exception as e:
                logger.exception("Unexpected error in worker loop: %s", e)
                time.sleep(0.5)

    def _execute_training_session(self, payload: Dict[str, Any]) -> None:
        run_id = payload.get("run_id", f"run_{int(time.time())}")
        self.current_run_id = run_id
        self.stop_requested = False
        self.manual_val_requested = False
        self.manual_chk_requested = False
        self.loss_ema = None

        config_arch = payload.get("config_arch", {})
        network_id = payload.get("network_id")
        if network_id:
            from ..networks.registry import NetworkRegistry
            net_reg = NetworkRegistry()
            net_cfg = net_reg.get_network(network_id)
            if net_cfg:
                config_arch = net_cfg

        task_name = (
            payload.get("task")
            or payload.get("task_type")
            or (config_arch.get("default_task") if isinstance(config_arch, dict) else None)
            or "causal_lm"
        )
        phase = payload.get("phase")
        if not phase:
            if task_name in ("instruction_sft", "chat_sft", "chat", "sft"):
                phase = "chat_sft"
            elif task_name in ("classification", "regression", "masked_lm"):
                phase = task_name
            else:
                phase = "pretrain"
        self.current_phase = phase
        dataset_source = (
            payload.get("dataset_id")
            or payload.get("dataset_source")
            or payload.get("dataset")
            or ""
        )
        config_opt = payload.get("config_opt", {})
        config_es = payload.get("config_early_stopping", {})
        max_samples = payload.get("max_samples")
        start_fresh = bool(payload.get("start_fresh", False))
        resume_chk = payload.get("resume_checkpoint")
        if start_fresh or not resume_chk or str(resume_chk).strip() in ("", "none", "null"):
            checkpoint_to_load = None
        else:
            checkpoint_to_load = str(resume_chk).strip()

        # A checkpoint carries its architecture (and, for newer exports, its
        # training config). When a run is resumed on another machine the
        # selected network may be missing or may not match the saved weights.
        # The checkpoint is the source of truth for every parameter-shape
        # setting so the model can be rebuilt without manual configuration.
        if checkpoint_to_load:
            # Pin the resume file to this run's workspace before detection.
            # Otherwise a bare filename could resolve against another
            # workspace's checkpoints (or the process default) and recover
            # the wrong architecture.
            resume_path = Path(checkpoint_to_load)
            if not resume_path.is_file():
                resume_workspace = str(payload.get("workspace_id") or "default")
                if resume_workspace != "default":
                    workspace_candidate = workspaces_dir() / resume_workspace / "checkpoints" / resume_path.name
                    if workspace_candidate.is_file():
                        checkpoint_to_load = str(workspace_candidate.resolve())
            try:
                detected = self.checkpoint_manager.detect_architecture(checkpoint_to_load)
                detected_cfg = detected.get("config") if isinstance(detected, dict) else None
                if isinstance(detected_cfg, dict) and detected_cfg:
                    config_arch = {**config_arch, **detected_cfg}
                    logger.info(
                        "Resume architecture detected from %s (%s): %sd x %sL, %sQ/%sKV, d_h=%s, d_ff=%s",
                        checkpoint_to_load,
                        detected.get("source"),
                        detected_cfg.get("d_model"),
                        detected_cfg.get("n_layers"),
                        detected_cfg.get("n_q"),
                        detected_cfg.get("n_kv"),
                        detected_cfg.get("d_h"),
                        detected_cfg.get("d_ff"),
                    )
            except Exception as exc:
                logger.warning(
                    "Could not auto-detect architecture from resume checkpoint %s: %s",
                    checkpoint_to_load,
                    exc,
                )

        duration_mode = str(payload.get("duration_mode", "steps")).lower()
        target_epochs = int(payload.get("target_epochs") or payload.get("epochs") or 3)
        target_steps = int(payload.get("total_steps") or payload.get("target_steps") or 1000)
        target_tokens = int(payload.get("target_tokens", 10_000_000_000_000))
        eval_freq = _first_int(
            payload,
            ["validation_interval", "val_interval", "eval_frequency", "eval_freq"],
            _first_int(config_es, ["eval_frequency"], 250),
        )
        save_freq = _first_int(
            payload,
            ["checkpoint_interval", "save_frequency", "chk_interval"],
            50,
        )
        eval_freq = max(0, eval_freq)
        save_freq = max(0, save_freq)
        auto_rollback_on_spike = bool(payload.get("auto_rollback_on_spike", False))
        max_spike_rollbacks = max(0, int(payload.get("max_spike_rollbacks", 3)))
        es_enabled = bool(payload.get("early_stopping_enabled", False))
        es_patience = int(payload.get("early_stopping_patience", 20))
        es_min_delta = float(payload.get("early_stopping_min_delta", 0.001))

        self.sched_type = str(payload.get("scheduler") or payload.get("scheduler_type") or "wsd").lower()
        # Keep the percentage form as well: the actual phase length can differ
        # from the planner's step estimate, and warmup/stable must scale to the
        # phase that is actually running.
        self.user_warmup_pct: Optional[float] = None
        if payload.get("warmup_steps_pct") is not None:
            self.user_warmup_pct = max(0.0, float(payload["warmup_steps_pct"]))
            self.user_warmup_steps = max(1, int(target_steps * (self.user_warmup_pct / 100.0)))
        else:
            self.user_warmup_steps = int(payload.get("warmup_steps") if payload.get("warmup_steps") is not None else 20)

        self.user_stable_pct: Optional[float] = None
        if payload.get("stable_steps_pct") is not None:
            self.user_stable_pct = max(0.0, float(payload["stable_steps_pct"]))
            self.user_stable_steps = max(1, int(target_steps * (self.user_stable_pct / 100.0)))
        else:
            self.user_stable_steps = int(payload.get("stable_steps") if payload.get("stable_steps") is not None else 50)
        self.min_lr = float(payload.get("min_lr") if payload.get("min_lr") is not None else 0.0001)

        base_muon = float(payload.get("muon_lr") or config_opt.get("muon_lr", 0.02))
        base_adamw = float(
            payload.get("adamw_lr")
            or payload.get("learning_rate")
            or payload.get("peak_lr")
            or config_opt.get("adamw_lr", 0.003)
        )
        config_opt["muon_lr"] = base_muon
        config_opt["adamw_lr"] = base_adamw
        self.auto_lr_adjust = bool(payload.get("auto_lr_adjust", False))
        if "micro_batch_size" in payload:
            config_opt["micro_batch_size"] = int(payload["micro_batch_size"])
        if "grad_accum_steps" in payload:
            config_opt["grad_accum_steps"] = int(payload["grad_accum_steps"])
        if "grad_clip" in payload:
            config_opt["max_grad_norm"] = float(payload["grad_clip"])
        elif "max_grad_norm" in payload:
            config_opt["max_grad_norm"] = float(payload["max_grad_norm"])

        self.latest_val_loss = None
        self.latest_val_step = None
        self.latest_val_timestamp = None
        self.cumulative_active_time = 0.0

        self.workspace_id = str(payload.get("workspace_id") or "default")
        if self.workspace_id and self.workspace_id != "default":
            ws_chk_dir = workspaces_dir() / self.workspace_id / "checkpoints"
            ws_chk_dir.mkdir(parents=True, exist_ok=True)
            self.checkpoint_manager.checkpoint_dir = ws_chk_dir
        else:
            self.checkpoint_manager.checkpoint_dir = checkpoints_dir()

        # The Settings tab is the source of truth for how many rolling step
        # checkpoints a workspace keeps. Re-read it for every run so a change
        # does not require restarting the worker process.
        try:
            retention_settings = self.db.get_settings()
        except Exception:
            retention_settings = {}
        self.checkpoint_manager.max_checkpoints = _checkpoint_retention_limit(retention_settings)

        self.state_machine.transition_to(RunState.STARTING)
        # Every DDP rank opens the same SQLite file; only rank 0 may touch the run.
        rank_hint = int(payload.get("rank") or os.environ.get("RANK", "0") or 0)
        existing_run = self.db.get_run(run_id) if rank_hint == 0 else None
        if rank_hint == 0:
            if existing_run is not None:
                # Resuming continues the originating run (same metrics, charts,
                # progress and epoch counters). Never silently replace its row.
                if not checkpoint_to_load:
                    self._fail_run(
                        run_id,
                        f"Run id '{run_id}' already exists but no resume checkpoint was supplied.",
                        category="INVALID_STATE",
                    )
                    return
                self.db.update_run_status(run_id, RunState.STARTING.value)
                logger.info(
                    "Continuing existing run %s from checkpoint %s", run_id, checkpoint_to_load
                )
            else:
                self.db.create_run(
                    run_id=run_id,
                    name=payload.get("run_name", f"General Causal LM Run {run_id}"),
                    current_phase=phase,
                    dataset_source=str(dataset_source),
                    config={"arch": config_arch, "opt": config_opt, "es": config_es},
                    workspace_id=self.workspace_id,
                )

        if not str(dataset_source).strip():
            self._fail_run(
                run_id,
                "No dataset was selected. Choose a dataset before starting training.",
                category="DATASET_MISSING",
            )
            return

        target_device_str = payload.get("device")
        # Handle 'auto', empty, 'cluster', 'multi_gpu', or unrecognised device strings safely
        if not target_device_str or str(target_device_str).strip().lower() in ("auto", "default", "cluster", "multi_gpu"):
            target_device_str = self.device_str if (self.device_str and str(self.device_str).strip().lower() not in ("auto", "default", "cluster", "multi_gpu")) else ("cuda:0" if torch.cuda.is_available() else "cpu")
        elif str(target_device_str).startswith("cuda") and not torch.cuda.is_available():
            logger.warning("CUDA requested (%s) but not available. Falling back to cpu.", target_device_str)
            target_device_str = "cpu"

        try:
            device = torch.device(target_device_str)
        except Exception as dev_err:
            logger.warning("Failed to parse device '%s' (%s). Falling back to safe default.", target_device_str, dev_err)
            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        # Cluster / Distributed Environment Setup. torchrun already exports
        # WORLD_SIZE/RANK/LOCAL_RANK; explicit payload fields support manual launches.
        distributed_active = False
        dist_world_size = 1
        dist_rank = 0
        requested_world_size = int(payload.get("world_size") or os.environ.get("WORLD_SIZE", "1"))
        if bool(payload.get("is_cluster")) or requested_world_size > 1:
            import datetime
            import socket

            raw_addr = str(payload.get("master_addr") or os.environ.get("MASTER_ADDR", "127.0.0.1")).strip()
            if raw_addr.lower() in ("localhost", ""):
                master_addr = "127.0.0.1"
            else:
                try:
                    master_addr = socket.gethostbyname(raw_addr)
                except Exception:
                    master_addr = "127.0.0.1"

            master_port = str(payload.get("master_port") or os.environ.get("MASTER_PORT", "29500"))
            world_size = int(payload.get("world_size") or os.environ.get("WORLD_SIZE", "1"))
            rank = int(payload.get("rank") or os.environ.get("RANK", "0"))
            local_rank = int(os.environ.get("LOCAL_RANK", rank))

            if world_size <= 1:
                logger.info("Cluster mode requested with world_size=%d: Running single-node standalone on %s (multi-node sync skipped).", world_size, device)
            else:
                os.environ["MASTER_ADDR"] = master_addr
                os.environ["MASTER_PORT"] = master_port
                os.environ["WORLD_SIZE"] = str(world_size)
                os.environ["RANK"] = str(rank)
                os.environ.setdefault("LOCAL_RANK", str(local_rank))
                try:
                    backend = "nccl" if torch.cuda.is_available() and device.type == "cuda" else "gloo"
                    if not torch.distributed.is_initialized():
                        logger.info("Connecting to cluster master %s:%s (rank %d/%d, backend=%s)...", master_addr, master_port, rank, world_size, backend)
                        torch.distributed.init_process_group(
                            backend=backend,
                            init_method="env://",
                            timeout=datetime.timedelta(minutes=30),
                        )
                    distributed_active = torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1
                    if distributed_active:
                        dist_world_size = torch.distributed.get_world_size()
                        dist_rank = torch.distributed.get_rank()
                        if device.type == "cuda":
                            device = torch.device(f"cuda:{local_rank % max(1, torch.cuda.device_count())}")
                            target_device_str = str(device)
                        if dist_rank != 0:
                            self.db = _NonMainProcessDB(self.db)
                            self.checkpoint_manager.db = self.db
                        logger.info("DDP initialized: rank %d/%d local_rank=%d device=%s", dist_rank, dist_world_size, local_rank, device)
                except Exception as dist_err:
                    distributed_active = False
                    logger.warning("Cluster distributed initialization failed: %s. Continuing standalone on %s.", dist_err, device)

        if device.type == "cuda":
            torch.set_float32_matmul_precision("high")
        logger.info("Worker bound to compute device: %s", device)

        # 1. Initialize Model
        try:
            model = create_model_from_dict(config_arch).to(device=device)

            # Check for PEFT / LoRA
            use_lora = bool(payload.get("use_lora", False))
            lora_r = int(payload.get("lora_r", 16))
            lora_alpha = int(payload.get("lora_alpha", 32))
            lora_dropout = float(payload.get("lora_dropout", 0.05))
            if use_lora:
                try:
                    from ..training.peft import inject_lora
                    lora_res = inject_lora(model, r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout)
                    logger.info("PEFT LoRA active: %s", lora_res)
                except Exception as lora_err:
                    logger.warning("LoRA injection failed: %s", lora_err)

            if distributed_active:
                try:
                    from ..training.distributed import wrap_model_for_ddp
                    model = wrap_model_for_ddp(model, device, local_rank=dist_rank)
                except Exception as ddp_err:
                    logger.exception("DDP wrapping failed: %s", ddp_err)
                    self._fail_run(run_id, f"Distributed model wrapping failed: {ddp_err}", category="DDP_FAILED")
                    return

            self.param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
            logger.info("Trainable parameters: %d", self.param_count)

            # Check for Multi-GPU Distributed Training
            use_multi_gpu = bool(payload.get("use_multi_gpu", False))
            device_ids = payload.get("device_ids")
            if not distributed_active and use_multi_gpu and torch.cuda.is_available() and torch.cuda.device_count() > 1:
                try:
                    from ..training.distributed import wrap_model_for_multi_gpu
                    model, bound_devices = wrap_model_for_multi_gpu(model, device_ids=device_ids)
                    logger.info("Multi-GPU training wrapped across %s", bound_devices)
                except Exception as mgpu_err:
                    logger.warning("Multi-GPU wrapping failed: %s", mgpu_err)
        except Exception as e:
            logger.exception("Failed to initialize model: %s", e)
            self._fail_run(run_id, f"Model initialization failed: {e}", category="MODEL_INIT_FAILED")
            return

        # 2. Configure Optimizers & Scheduler
        try:
            muon_opt, adamw_opt = create_optimizers_from_dict(model, config_opt)
            scheduler = WSDScheduler(
                optimizers=(muon_opt, adamw_opt),
                warmup_steps=int(config_opt.get("warmup_steps", 2000)),
                plateau_tokens=int(config_opt.get("plateau_tokens", 5_000_000_000)),
                total_tokens=int(config_opt.get("total_tokens", 6_800_000_000)),
                min_lr_ratio=float(config_opt.get("min_lr_ratio", 0.1)),
                min_lr_floor=float(config_opt.get("min_lr_floor", config_opt.get("min_lr", 0.0))),
                decay_style=str(config_opt.get("decay_style", "cosine")),
            )

            requested_precision = str(payload.get("precision") or "auto").strip().lower()
            if device.type == "cuda":
                dtype = torch.float16 if requested_precision in ("fp16", "float16") else torch.bfloat16
            else:
                dtype = torch.float32
                if requested_precision in ("bf16", "bfloat16", "fp16", "float16"):
                    logger.warning(
                        "Requested precision %s is not supported on %s; training uses float32.",
                        requested_precision, device.type,
                    )
            logger.info("Training precision: %s (requested=%s)", dtype, requested_precision)
            training_cfg = TrainingConfig(
                device=str(device),
                dtype=dtype,
                max_grad_norm=float(config_opt.get("max_grad_norm", 1.0)),
                grad_accum_steps=int(config_opt.get("grad_accum_steps", 2)),
                micro_batch_size=int(config_opt.get("micro_batch_size", 4)),
                seq_len=int(config_opt.get("seq_len", 256)),
                max_budget_gb=float(config_opt.get("max_budget_gb", 5.0)),
            )

            # Resolve Task Adapter (Causal LM, SFT, Classification, Masked LM, Regression)
            task_name = (
                payload.get("task")
                or payload.get("task_type")
                or config_arch.get("default_task")
                or ("instruction_sft" if phase == "chat_sft" else "causal_lm")
            )
            task_adapter = TaskAdapterFactory.get_adapter(task_name)
            logger.info("Configured task adapter: %s (%s)", task_adapter.task_name, task_adapter.description)

            trainer = Trainer(
                model=model,
                optimizers=(muon_opt, adamw_opt),
                scheduler=scheduler,
                config=training_cfg,
                task_adapter=task_adapter,
            )
        except Exception as e:
            logger.exception("Failed to configure trainer/optimizer: %s", e)
            self._fail_run(run_id, f"Optimizer setup failed: {e}", category="OPTIMIZER_FAILED")
            return

        # 3. Load Checkpoint (Full State Restoration: Weights + Optimizers + Scheduler + RNG)
        start_step = 0
        total_tokens = 0
        start_tokens = 0
        load_res: Dict[str, Any] = {}
        loaded_phase: Optional[str] = None
        loaded_phase_start_tokens: Optional[int] = None
        loaded_phase_start_step: Optional[int] = None
        loaded_dataset_name: Optional[str] = None
        loaded_dataset_tokens: Optional[int] = None
        if checkpoint_to_load:
            try:
                resolved_chk_p = self.checkpoint_manager.resolve_checkpoint_path(checkpoint_to_load)
                checkpoint_to_load = str(resolved_chk_p)

                load_res = self.checkpoint_manager.load_checkpoint(
                    checkpoint_path=resolved_chk_p,
                    model=model,
                    optimizers=(muon_opt, adamw_opt),
                    scheduler=scheduler,
                    device=device,
                    restore_training_state=True,
                )
                start_step = int(load_res.get("step", 0))
                total_tokens = int(load_res.get("tokens_seen", 0))
                start_tokens = total_tokens
                loaded_phase = load_res.get("phase")
                loaded_phase_start_tokens = load_res.get("phase_start_tokens")
                loaded_phase_start_step = load_res.get("phase_start_step")
                loaded_dataset_name = load_res.get("dataset_name")
                loaded_dataset_tokens = load_res.get("dataset_tokens")
                trainer.global_step = start_step
                trainer.cumulative_tokens = total_tokens
                chk_val_loss = load_res.get("val_loss")
                chk_train_loss = load_res.get("train_loss")
                if chk_val_loss is not None:
                    try:
                        self.latest_val_loss = float(chk_val_loss)
                        self.latest_val_step = start_step
                        self.latest_val_timestamp = time.time()
                    except (ValueError, TypeError):
                        pass
                self.cumulative_active_time = float(load_res.get("active_training_time_s") or load_res.get("elapsed_time") or 0.0)
                logger.info(
                    "Fully restored training state from %s (starting step: %d, tokens: %d, val_loss: %s, Muon entries: %d)",
                    checkpoint_to_load,
                    start_step,
                    total_tokens,
                    chk_val_loss,
                    len(muon_opt.state),
                )
                if existing_run is not None:
                    removed = self.db.delete_metrics_after(run_id, start_step)
                    if removed:
                        logger.info(
                            "Removed %d stale metric points after checkpoint step %d for run %s",
                            removed, start_step, run_id,
                        )
                    self.db.update_run_status(
                        run_id,
                        RunState.STARTING.value,
                        step=start_step,
                        tokens=total_tokens,
                    )
                self._send_event(WorkerEvent(
                    event_type=EventType.STATE_CHANGED,
                    run_id=run_id,
                    step=start_step,
                    payload={
                        "message": f"Checkpoint loaded: step {start_step}, tokens {total_tokens}, val_loss {chk_val_loss}",
                        "checkpoint": checkpoint_to_load,
                        "step": start_step,
                        "val_loss": chk_val_loss,
                        "loss": chk_train_loss,
                        "train_loss": chk_train_loss,
                    },
                ))
            except Exception as e:
                # Never silently continue from step 0 with freshly initialised weights:
                # the run would look like a resume while discarding all previous training.
                logger.error("Could not fully load checkpoint %s: %s", checkpoint_to_load, e)
                self._fail_run(
                    run_id,
                    f"Failed to resume from checkpoint {checkpoint_to_load}: {e}",
                    category="CHECKPOINT_LOAD_FAILED",
                    extra={"checkpoint": str(checkpoint_to_load)},
                )
                return

        # Checkpoint resume & target steps resolution:
        # If user loads a checkpoint at step 10,000 and entered 1,000 steps,
        # target_steps (1000) <= start_step (10000).
        # Set target_steps = start_step + session_steps = 11,000 so training does not stop immediately!
        if start_step > 0 and target_steps <= start_step:
            session_steps = target_steps
            target_steps = start_step + session_steps
            logger.info(
                "Checkpoint resume: target_steps (%d) <= start_step (%d). Adjusted target_steps to %d (+%d steps in this session).",
                session_steps, start_step, target_steps, session_steps,
            )
        else:
            session_steps = max(1, target_steps - start_step)

        # 4. Configure Early Stopping
        es_cfg = EarlyStoppingConfig(
            enabled=es_enabled,
            patience=es_patience,
            min_delta=es_min_delta,
            min_steps=int(payload.get("early_stopping_min_steps", config_es.get("min_steps", 500))),
            overfitting_ratio=float(config_es.get("overfitting_ratio", 1.15)),
            checkpoint_dir=str(checkpoints_dir()),
        )
        detector = OverfittingDetector(es_cfg)

        # 5. Load Dataset
        tokenizer = ModelTokenizer()
        dataset_engine = CustomDatasetEngine(tokenizer=tokenizer, db=self.db)

        def on_ds_progress(txt: str, pct: float):
            self._send_event(WorkerEvent(
                event_type=EventType.METRICS_UPDATED,
                run_id=run_id,
                payload={
                    "dataset_status": txt,
                    "dataset_progress_pct": round(pct, 1),
                    "dataset_name": dataset_source,
                },
            ))

        try:
            train_inputs, train_labels, val_inputs, val_labels = dataset_engine.load_dataset(
                dataset_source=dataset_source,
                phase=phase,
                max_samples=max_samples,
                device=device,
                progress_callback=on_ds_progress,
            )
        except Exception as e:
            logger.exception("Dataset load failed: %s", e)
            self._fail_run(run_id, f"Dataset loading failed: {e}", category="DATASET_LOAD_FAILED")
            return

        is_seq_tokens = (train_inputs.dim() == 1)
        if is_seq_tokens:
            batch_len = training_cfg.micro_batch_size * training_cfg.seq_len
            train_len = len(train_inputs)
            val_len = len(val_inputs)

            # Token ids outside the embedding table crash the GPU with an opaque
            # "device-side assert"; catch the mismatch before the first step instead.
            mismatch = _vocabulary_mismatch_message(model, train_inputs, val_inputs)
            if mismatch:
                self._fail_run(run_id, mismatch, category="TOKENIZER_MISMATCH")
                return
        else:
            batch_len = training_cfg.micro_batch_size
            train_len = train_inputs.size(0)
            val_len = val_inputs.size(0)

        val_batches = max(1, min(12, val_len // max(1, batch_len)))

        # Epoch targets belong to the current phase/dataset, not to the whole
        # model lifetime. A fresh SFT phase on a model that already trained 77M
        # pretraining tokens must still get its full SFT epoch budget.
        current_dataset_tokens = int(train_len) if is_seq_tokens else None
        if checkpoint_to_load and start_step > 0:
            mismatch = _phase_continuation_mismatch(
                loaded_phase,
                loaded_dataset_name,
                loaded_dataset_tokens,
                phase,
                str(dataset_source),
                current_dataset_tokens,
            )
            if mismatch is None and loaded_phase_start_tokens is not None:
                self.phase_start_tokens = int(loaded_phase_start_tokens)
                self.phase_start_step = int(loaded_phase_start_step if loaded_phase_start_step is not None else start_step)
                logger.info(
                    "Continuing phase '%s' from token %d (phase start step %d).",
                    phase, self.phase_start_tokens, self.phase_start_step,
                )
            else:
                # Pretraining is the base phase: without metadata an old
                # pretrain checkpoint still started at step/token 0, so do not
                # restart warmup or reset its epoch budget at the checkpoint.
                self.phase_start_tokens, self.phase_start_step = _fallback_phase_start(
                    phase, start_step, start_tokens
                )
                logger.info(
                    "Starting a new '%s' phase at step %d (token %d): %s "
                    "(checkpoint phase/dataset %s/%s, dataset tokens %s; current %s/%s, tokens %s). "
                    "The %d-epoch target and LR window are phase-relative.",
                    phase, self.phase_start_step, self.phase_start_tokens,
                    mismatch or "checkpoint has no phase progress metadata",
                    loaded_phase or "unknown", loaded_dataset_name or "unknown", loaded_dataset_tokens,
                    phase, dataset_source, current_dataset_tokens,
                    target_epochs,
                )
        else:
            self.phase_start_tokens = start_tokens
            self.phase_start_step = start_step

        self.phase_dataset_tokens = int(train_len)
        self.phase_dataset_name = str(dataset_source)

        # Resolve target tokens and session steps per dataset/session
        tokens_per_step = training_cfg.micro_batch_size * max(1, training_cfg.seq_len - 1) * max(1, training_cfg.grad_accum_steps)
        if duration_mode == "epochs":
            # The target is phase-relative: a checkpoint at epoch 1.4 of 3 must
            # train the remaining 1.6 epochs, while a new phase starts at 0.
            (
                global_target_tokens,
                session_target_tokens,
                session_steps,
                target_steps,
                phase_tokens_done,
            ) = _epoch_session_budget(
                phase_start_tokens=int(self.phase_start_tokens or 0),
                total_tokens=total_tokens,
                target_epochs=target_epochs,
                train_len=train_len,
                tokens_per_step=tokens_per_step,
                start_step=start_step,
            )
            target_tokens = total_tokens + session_target_tokens
            logger.info(
                "Epoch mode: target %d epochs for this phase (%d tokens/epoch), %.3f epochs already done, "
                "%d tokens remaining. Session targets: %d steps, %d tokens. Global target step: %d.",
                target_epochs, train_len, phase_tokens_done / max(1, train_len), session_target_tokens,
                session_steps, session_target_tokens, target_steps,
            )
        else:
            session_target_tokens = max(1, session_steps * tokens_per_step)
            target_tokens = start_tokens + session_target_tokens

        phase_sched_start, phase_sched_total = _phase_schedule_window(
            target_steps, int(self.phase_start_step or 0)
        )
        logger.info(
            "Phase '%s' LR schedule: step %d..%d (%d steps), current step %d.",
            phase, phase_sched_start, target_steps, phase_sched_total, start_step,
        )

        self.state_machine.transition_to(RunState.RUNNING)
        self._send_event(WorkerEvent(
            event_type=EventType.RUN_STARTED,
            run_id=run_id,
            payload={
                "train_tokens": train_len,
                "val_tokens": val_len,
                "dataset_tokens": train_len,
                "dataset_name": dataset_source,
                "dataset_status": f"Ready ({train_len:,} train tokens)",
                "dataset_progress_pct": 100.0,
                "target_steps": target_steps,
                "target_tokens": target_tokens,
                "phase": phase,
                "start_step": start_step,
            },
        ))

        step = start_step
        base_muon = float(payload.get("muon_lr") or config_opt.get("muon_lr", 3e-3))
        base_adamw = float(payload.get("adamw_lr") or payload.get("peak_lr") or config_opt.get("adamw_lr", 6e-4))
        eval_freq = _first_int(
            payload,
            ["validation_interval", "val_interval", "eval_frequency", "eval_freq"],
            _first_int(config_es, ["eval_frequency"], 250),
        )
        save_freq = _first_int(
            payload,
            ["checkpoint_interval", "save_frequency", "chk_interval"],
            50,
        )
        eval_freq = max(0, eval_freq)
        save_freq = max(0, save_freq)
        grad_norm: Optional[float] = None

        # Metrics write buffer for batch sqlite commits
        metrics_buffer: List[Dict[str, Any]] = []

        logger.info("Training loop started on %s (%d train tokens)", device, train_len)

        try:
            from ..notifications.webhook import get_notifier
            get_notifier(db=self.db).notify_run_started(
                run_id=run_id,
                model_name=config_arch.get("name", "General Causal LM"),
                param_count=config_arch.get("parameters", {}).get("total_parameters"),
                dataset_name=str(dataset_source),
                target_steps=target_steps,
                target_epochs=target_epochs if duration_mode == "epochs" else None,
                duration_mode=duration_mode,
                batch_size=training_cfg.micro_batch_size * max(1, training_cfg.grad_accum_steps),
                muon_lr=base_muon,
                adamw_lr=base_adamw,
                device_name=str(device),
                resumed_from=checkpoint_to_load,
            )
        except Exception as we:
            logger.debug("Run start notification error: %s", we)

        last_good_checkpoint = Path(checkpoint_to_load) if checkpoint_to_load else None
        rollback_count = 0

        try:
            while self.state_machine.current_state in {RunState.RUNNING, RunState.PAUSING, RunState.PAUSED}:
                self._poll_commands()

                # Handle PAUSE
                if self.state_machine.current_state == RunState.PAUSING:
                    self.state_machine.transition_to(RunState.PAUSED)
                    self._send_event(WorkerEvent(
                        event_type=EventType.RUN_PAUSED,
                        run_id=run_id,
                        step=step,
                    ))

                while self.state_machine.current_state == RunState.PAUSED and not self.stop_requested:
                    self._poll_commands()
                    time.sleep(0.1)

                if self.stop_requested or self.state_machine.current_state == RunState.STOPPING:
                    logger.info("Stopping requested at step %d", step)
                    break

                step += 1
                valid_tokens_in_step = 0
                t0 = time.time()

                # Dynamic Learning Rate Scheduling & Adaptation
                session_total_steps = max(1, target_steps - start_step)
                session_step = max(0, step - start_step)
                # Drive the schedule inside the current phase. A global step
                # would put a fresh SFT phase at 93% of a pretraining-length
                # schedule and decay the LR immediately. Within one phase this
                # stays continuous across resume because phase_start_step is
                # stored in the checkpoint.
                phase_schedule_start, schedule_total_steps = _phase_schedule_window(
                    target_steps, int(self.phase_start_step or 0)
                )
                schedule_step = max(0, step - phase_schedule_start)

                # 1. User-configured Learning Rate Schedule (WSD, Cosine, Linear, Constant)
                if self.user_warmup_pct is not None:
                    warmup = max(1, int(round(schedule_total_steps * (self.user_warmup_pct / 100.0))))
                else:
                    warmup = self.user_warmup_steps
                warmup = min(warmup, max(1, schedule_total_steps // 2))
                if self.user_stable_pct is not None:
                    stable = max(0, int(round(schedule_total_steps * (self.user_stable_pct / 100.0))))
                else:
                    stable = self.user_stable_steps
                min_lr_ratio = max(0.0001, min(0.5, self.min_lr / max(1e-12, base_adamw)))
                sched_factor, sched_phase = _schedule_factor(
                    self.sched_type,
                    schedule_step,
                    schedule_total_steps,
                    warmup,
                    stable,
                    min_lr_ratio,
                )

                # 2. Gradient stability protection (prevents catastrophic weight blowouts)
                if not self.auto_lr_adjust:
                    # Adaptive LR disabled by the user: never attenuate the configured schedule.
                    self.adaptive_lr_factor = 1.0
                elif grad_norm is not None and grad_norm > 15.0:
                    # Dynamically scale down LR during gradient shocks to preserve model weights
                    spike_attenuation = max(0.1, 15.0 / grad_norm)
                    self.adaptive_lr_factor = min(self.adaptive_lr_factor * 0.90, spike_attenuation)
                elif grad_norm is not None and grad_norm < 5.0 and self.adaptive_lr_factor < 1.0:
                    self.adaptive_lr_factor = min(1.0, self.adaptive_lr_factor * 1.05)

                # 3. Dynamic Base LR overrides (live adjustment from dashboard)
                active_base_muon = self.dynamic_muon_lr if self.dynamic_muon_lr is not None else base_muon
                active_base_adamw = self.dynamic_adamw_lr if self.dynamic_adamw_lr is not None else base_adamw

                curr_mult = sched_factor * self.adaptive_lr_factor * self.lr_multiplier
                eff_muon_lr = active_base_muon * curr_mult
                eff_adamw_lr = active_base_adamw * curr_mult

                for g in muon_opt.param_groups:
                    g["lr"] = eff_muon_lr
                for g in adamw_opt.param_groups:
                    g["lr"] = eff_adamw_lr

                # Manual Checkpoint requested
                if self.manual_chk_requested:
                    self.manual_chk_requested = False
                    chk_p = self._save_checkpoint(
                        model=model,
                        step=step,
                        tokens_seen=total_tokens,
                        optimizers=(muon_opt, adamw_opt),
                        scheduler=scheduler,
                        phase=phase,
                        run_id=run_id,
                        filename_prefix="manual_snapshot",
                        workspace_id=self.workspace_id,
                    )
                    last_good_checkpoint = chk_p
                    self._send_event(WorkerEvent(
                        event_type=EventType.CHECKPOINT_SAVED,
                        run_id=run_id,
                        step=step,
                        payload={"path": str(chk_p), "reason": "manual"},
                    ))

                # Step execution with micro-batch accumulation
                try:
                    trainer.zero_grad()
                    session_curr_step = max(0, step - start_step - 1)
                    # Offset the data stream by the restored step. Without this
                    # a resumed run replays the dataset from token 0 even though
                    # its model/optimizer state starts at the checkpoint.
                    global_curr_step = start_step + session_curr_step
                    for accum_idx in range(training_cfg.grad_accum_steps):
                        global_micro_step = global_curr_step * training_cfg.grad_accum_steps + accum_idx
                        # DDP shards the stream: every rank takes a distinct window,
                        # then all-reduce makes the effective batch world_size times larger.
                        start_pos = (global_micro_step * dist_world_size + dist_rank) * batch_len
                        if is_seq_tokens:
                            if start_pos + batch_len <= train_len:
                                batch_in = train_inputs[start_pos : start_pos + batch_len].view(
                                    training_cfg.micro_batch_size, training_cfg.seq_len
                                )
                                batch_lbl = (
                                    train_labels[start_pos : start_pos + batch_len].view(
                                        training_cfg.micro_batch_size, training_cfg.seq_len
                                    )
                                    if train_labels is not None
                                    else None
                                )
                            else:
                                idx = (torch.arange(batch_len, device=device) + start_pos) % train_len
                                batch_in = train_inputs[idx].view(training_cfg.micro_batch_size, training_cfg.seq_len)
                                batch_lbl = (
                                    train_labels[idx].view(training_cfg.micro_batch_size, training_cfg.seq_len)
                                    if train_labels is not None
                                    else None
                                )
                        else:
                            # Feature tensor [N, S, D] or [N, D]
                            idx = (torch.arange(batch_len, device=device) + start_pos) % train_len
                            batch_in = train_inputs[idx]
                            batch_lbl = train_labels[idx] if train_labels is not None else None

                        if distributed_active and hasattr(model, "no_sync") and accum_idx < training_cfg.grad_accum_steps - 1:
                            with model.no_sync():
                                _, micro_valid = trainer.accumulate_micro_batch(input_ids=batch_in, labels=batch_lbl)
                        else:
                            _, micro_valid = trainer.accumulate_micro_batch(input_ids=batch_in, labels=batch_lbl)
                        valid_tokens_in_step += max(0, int(micro_valid))

                        self._poll_commands()
                        if self.stop_requested or self.state_machine.current_state == RunState.STOPPING:
                            break

                    if self.stop_requested or self.state_machine.current_state == RunState.STOPPING:
                        logger.info("Stopping requested during micro-batch accumulation at step %d", step)
                        break

                    # Throughput describes hardware work (all positions); progress and
                    # scheduler tokens describe labels that actually contributed to the
                    # loss. SFT prompts are masked, so conflating the two overstates
                    # training progress (AUD-023).
                    processed_tokens_in_step = training_cfg.micro_batch_size * (training_cfg.seq_len - 1) * training_cfg.grad_accum_steps
                    tokens_in_step = valid_tokens_in_step or processed_tokens_in_step
                    total_tokens += tokens_in_step

                    grad_norm = trainer.optimizer_step(num_tokens_in_step=tokens_in_step, advance_scheduler=False)
                    scheduler.current_step = step
                    scheduler.current_tokens = total_tokens
                    train_loss = trainer.loss_accumulator.reset()
                    if distributed_active:
                        loss_tensor = torch.tensor(float(train_loss), device=device)
                        torch.distributed.all_reduce(loss_tensor, op=torch.distributed.ReduceOp.SUM)
                        train_loss = float(loss_tensor.item()) / max(1, dist_world_size)
                    dt = time.time() - t0
                    self.cumulative_active_time += dt

                except torch.cuda.OutOfMemoryError as oom_err:
                    logger.critical("CUDA Out of Memory encountered at step %d: %s", step, oom_err)
                    torch.cuda.empty_cache()
                    self.db.log_alert(
                        level="CRITICAL",
                        category="CUDA_OOM",
                        message=f"CUDA Out of Memory caught at step {step}. Training paused safely for recovery.",
                        run_id=run_id,
                        step=step,
                    )
                    self._send_event(WorkerEvent(
                        event_type=EventType.GRADIENT_WARNING,
                        run_id=run_id,
                        step=step,
                        payload={"alert": "CUDA OOM: Cache cleared. Pausing safely."},
                    ))
                    if self.state_machine.can_transition_to(RunState.PAUSING):
                        self.state_machine.transition_to(RunState.PAUSING)
                    continue

                tok_per_sec = processed_tokens_in_step / max(1e-5, dt)
                # Dense-transformer training cost is ~6 * N * T FLOPs (fwd + bwd).
                tflops = (6.0 * max(1, self.param_count) * tok_per_sec) / 1e12

                # Stability checks: NaN / Inf / Spike detection
                if math.isnan(train_loss) or math.isinf(train_loss):
                    self.db.log_alert(
                        level="CRITICAL",
                        category="LOSS_NAN_INF",
                        message=f"Invalid loss value detected at step {step}: {train_loss}",
                        run_id=run_id,
                        step=step,
                    )
                    self._send_event(WorkerEvent(
                        event_type=EventType.LOSS_SPIKE,
                        run_id=run_id,
                        step=step,
                        payload={"loss": train_loss, "level": "CRITICAL"},
                    ))

                # Loss Spike relative to EMA
                if self.loss_ema is None:
                    self.loss_ema = train_loss
                else:
                    if train_loss > (self.loss_ema * 2.5) and step > 10:
                        ema_before = self.loss_ema
                        self.db.log_alert(
                            level="WARNING",
                            category="LOSS_SPIKE",
                            message=f"Sudden loss spike: {train_loss:.4f} vs EMA {ema_before:.4f}",
                            run_id=run_id,
                            step=step,
                        )
                        rolled_back = False
                        if (
                            auto_rollback_on_spike
                            and last_good_checkpoint is not None
                            and rollback_count < max_spike_rollbacks
                            and Path(last_good_checkpoint).is_file()
                        ):
                            try:
                                self.checkpoint_manager.load_checkpoint(
                                    checkpoint_path=last_good_checkpoint,
                                    model=model,
                                    optimizers=(muon_opt, adamw_opt),
                                    scheduler=scheduler,
                                    device=device,
                                    restore_training_state=True,
                                )
                                rollback_count += 1
                                rolled_back = True
                                self.loss_ema = None
                                self.adaptive_lr_factor = 1.0
                                self.db.log_alert(
                                    level="WARNING",
                                    category="LOSS_ROLLBACK",
                                    message=f"Rolled back to {Path(last_good_checkpoint).name} after loss spike at step {step}",
                                    run_id=run_id,
                                    step=step,
                                )
                            except Exception as rollback_error:
                                logger.error("Loss-spike rollback failed: %s", rollback_error)
                        self._send_event(WorkerEvent(
                            event_type=EventType.LOSS_SPIKE,
                            run_id=run_id,
                            step=step,
                            payload={
                                "loss": train_loss,
                                "ema": ema_before,
                                "rolled_back": rolled_back,
                                "checkpoint": str(last_good_checkpoint) if rolled_back else None,
                            },
                        ))
                    if self.loss_ema is not None:
                        self.loss_ema = (1.0 - self.ema_alpha) * self.loss_ema + self.ema_alpha * train_loss

                # Gradient Norm threshold alert
                if grad_norm > 15.0:
                    self.db.log_alert(
                        level="WARNING",
                        category="HIGH_GRAD_NORM",
                        message=f"High gradient norm: {grad_norm:.2f} at step {step}",
                        run_id=run_id,
                        step=step,
                    )

                # Validation evaluation
                val_loss = None
                gen_gap = None
                is_eval_step = (eval_freq > 0 and (step - start_step) > 0 and (step - start_step) % eval_freq == 0) or self.manual_val_requested
                if is_eval_step:
                    self.manual_val_requested = False
                    model.eval()
                    val_loss_acc = 0.0
                    with torch.no_grad():
                        with torch.autocast(device_type=device.type, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32):
                            for v_idx in range(val_batches):
                                v_start = (v_idx * batch_len) % val_len
                                v_idx_tensor = (torch.arange(batch_len, device=device) + v_start) % val_len
                                if is_seq_tokens:
                                    v_in_batch = val_inputs[v_idx_tensor].view(training_cfg.micro_batch_size, training_cfg.seq_len)
                                    v_tgt_batch = (
                                        val_labels[v_idx_tensor].view(training_cfg.micro_batch_size, training_cfg.seq_len)
                                        if val_labels is not None
                                        else v_in_batch
                                    )
                                else:
                                    v_in_batch = val_inputs[v_idx_tensor]
                                    v_tgt_batch = val_labels[v_idx_tensor] if val_labels is not None else None

                                v_loss_t, _, _ = task_adapter.forward_loss(
                                    model=model,
                                    inputs=v_in_batch,
                                    targets=v_tgt_batch,
                                    loss_fn=trainer.loss_fn,
                                    autocast_dtype=training_cfg.dtype,
                                )
                                val_loss_acc += float(v_loss_t.item())

                    val_loss = val_loss_acc / val_batches
                    self.latest_val_loss = val_loss
                    self.latest_val_step = step
                    self.latest_val_timestamp = time.time()
                    model.train()

                    val_record = detector.evaluate_step(
                        step=step,
                        train_loss=train_loss,
                        val_loss=val_loss,
                        model=model,
                    )
                    gen_gap = val_record.generalization_gap

                    # Check if new best validation checkpoint
                    if detector.best_step == step:
                        self._save_checkpoint(
                            model=model,
                            step=step,
                            tokens_seen=total_tokens,
                            optimizers=(muon_opt, adamw_opt),
                            scheduler=scheduler,
                            phase=phase,
                            val_loss=val_loss,
                            train_loss=train_loss,
                            run_id=run_id,
                            is_best=True,
                            workspace_id=self.workspace_id,
                        )
                        last_good_checkpoint = self.checkpoint_manager.checkpoint_dir / "best_model.pt"
                        try:
                            from ..notifications.webhook import get_notifier
                            get_notifier(db=self.db).notify_best_checkpoint(
                                step=step,
                                val_loss=float(val_loss),
                                checkpoint_path="best_model.pt",
                                run_id=run_id,
                                train_loss=float(train_loss),
                                tokens_seen=total_tokens,
                            )
                        except Exception as n_err:
                            logger.debug("Webhook notification error: %s", n_err)

                    self._send_event(WorkerEvent(
                        event_type=EventType.VALIDATION_COMPLETED,
                        run_id=run_id,
                        step=step,
                        payload={
                            "val_loss": val_loss,
                            "gen_gap": gen_gap,
                            "best_val_loss": detector.best_val_loss,
                            "best_step": detector.best_step,
                        },
                    ))

                    if detector.stop_requested:
                        logger.warning("Early stopping triggered at step %d", step)
                        detector.restore_best(model)
                        self._save_checkpoint(
                            model=model,
                            step=step,
                            tokens_seen=total_tokens,
                            optimizers=(muon_opt, adamw_opt),
                            scheduler=scheduler,
                            phase=phase,
                            val_loss=detector.best_val_loss,
                            train_loss=train_loss,
                            run_id=run_id,
                            filename_prefix="early_stopped_best",
                            workspace_id=self.workspace_id,
                        )
                        logger.info(
                            "Early stopping triggered at step %d (patience=%d, best_val_loss=%.4f at step %d)",
                            step, es_patience, detector.best_val_loss, detector.best_step
                        )
                        self.stop_requested = True
                        break

                # Periodic checkpoint independent of validation
                if save_freq > 0 and step % save_freq == 0 and detector.best_step != step:
                    chk_p = self._save_checkpoint(
                        model=model,
                        step=step,
                        tokens_seen=total_tokens,
                        optimizers=(muon_opt, adamw_opt),
                        scheduler=scheduler,
                        phase=phase,
                        val_loss=self.latest_val_loss,
                        train_loss=train_loss,
                        run_id=run_id,
                        filename_prefix="checkpoint",
                        workspace_id=self.workspace_id,
                    )
                    last_good_checkpoint = chk_p
                    self._send_event(WorkerEvent(
                        event_type=EventType.CHECKPOINT_SAVED,
                        run_id=run_id,
                        step=step,
                        payload={"path": str(chk_p), "reason": "interval", "step": step},
                    ))

                # Telemetry & Memory
                vram_peak_gb = trainer.memory_tracker.get_peak_allocated_gb() if torch.cuda.is_available() else 0.0
                vram_gb = (
                    torch.cuda.memory_allocated(device) / (1024 ** 3)
                    if torch.cuda.is_available()
                    else 0.0
                )

                # Check Dynamic VRAM Protection
                if device.type == "cuda":
                    free_b, total_b = torch.cuda.mem_get_info(device)
                    pt_reserved = torch.cuda.memory_reserved(device)
                    pt_allocated = torch.cuda.memory_allocated(device)
                    pt_cache_free = max(0, pt_reserved - pt_allocated)
                    effective_free_mb = (free_b + pt_cache_free) / (1024 * 1024)

                    # The guard stays on peak allocation: it is the conservative
                    # number, while the UI now receives current allocation.
                    alert_lvl, alert_msg = self.vram_guard.evaluate(effective_free_mb, pytorch_allocated_mb=vram_peak_gb * 1024)
                    now_t = time.time()
                    if alert_lvl in (VRAMAlertLevel.CRITICAL, VRAMAlertLevel.EMERGENCY):
                        if (now_t - self._last_vram_alert_time) > 30.0:
                            self._last_vram_alert_time = now_t
                            self.db.log_alert(
                                level=alert_lvl.value,
                                category="VRAM_PRESSURE",
                                message=alert_msg,
                                run_id=run_id,
                                step=step,
                            )
                        if alert_lvl == VRAMAlertLevel.EMERGENCY and (now_t - self._last_emergency_save_time) > 60.0:
                            self._last_emergency_save_time = now_t
                            logger.warning("VRAM Emergency! Saving single protective snapshot...")
                            self._save_checkpoint(
                                model=model,
                                step=step,
                                tokens_seen=total_tokens,
                                optimizers=(muon_opt, adamw_opt),
                                scheduler=scheduler,
                                phase=phase,
                                val_loss=val_loss,
                                train_loss=train_loss,
                                run_id=run_id,
                                filename_prefix="emergency_vram",
                                workspace_id=self.workspace_id,
                            )
                            if self.state_machine.can_transition_to(RunState.PAUSING):
                                self.state_machine.transition_to(RunState.PAUSING)

                session_tokens = max(0, total_tokens - start_tokens)
                # Progress and epoch are cumulative properties of the run. A
                # resumed checkpoint at epoch 1.4 must keep showing 1.4, not
                # restart at 0 just because this session starts mid-epoch.
                if train_len > 0:
                    epoch_tokens = (
                        max(0, total_tokens - int(self.phase_start_tokens or 0))
                        if duration_mode == "epochs"
                        else total_tokens
                    )
                    epoch_val = round(epoch_tokens / train_len, 3)
                    current_epoch = int(epoch_tokens // train_len) + 1
                    tokens_in_curr_epoch = epoch_tokens % train_len
                    epoch_pct = round((tokens_in_curr_epoch / train_len) * 100, 2)
                else:
                    epoch_val = 0.0
                    current_epoch = 1
                    tokens_in_curr_epoch = 0
                    epoch_pct = 0.0
                session_curr_steps = max(0, step - start_step)
                step_pct = round((step / target_steps) * 100, 2) if target_steps > 0 else 0.0
                token_pct = round((total_tokens / target_tokens) * 100, 2) if target_tokens > 0 else 0.0
                rem_tokens = max(0, target_tokens - total_tokens)
                eta_s = int(rem_tokens / max(tok_per_sec, 1)) if tok_per_sec > 0 else 0

                metric_dict = {
                    "step": step,
                    "start_step": start_step,
                    "session_step": session_curr_steps,
                    "session_target_steps": session_total_steps,
                    "target_steps": target_steps,
                    "step_pct": step_pct,
                    "tokens": total_tokens,
                    "target_tokens": target_tokens,
                    "token_pct": token_pct,
                    "dataset_tokens": train_len,
                    "val_tokens": val_len,
                    "epoch": epoch_val,
                    "current_epoch": current_epoch,
                    "epoch_pct": epoch_pct,
                    "tokens_in_epoch": tokens_in_curr_epoch,
                    "eta_seconds": eta_s,
                    "dataset_name": dataset_source,
                    "dataset_status": "CUDA Streaming & Training",
                    "dataset_progress_pct": 100.0,
                    "loss": round(train_loss, 4),
                    "train_loss": round(train_loss, 4),
                    "val_loss": round(val_loss, 4) if val_loss is not None else None,
                    "latest_val_loss": round(self.latest_val_loss, 4) if self.latest_val_loss is not None else None,
                    "latest_val_step": self.latest_val_step,
                    "latest_val_timestamp": self.latest_val_timestamp,
                    "val_status": "completed" if self.latest_val_loss is not None else "awaiting",
                    "eval_interval": eval_freq,
                    "last_val_step": self.latest_val_step,
                    "next_val_step": (start_step + (((step - start_step) // eval_freq) + 1) * eval_freq) if eval_freq > 0 else None,
                    "generalization_gap": round(gen_gap, 4) if gen_gap is not None else None,
                    "grad_norm": round(grad_norm, 4) if grad_norm is not None else 0.0,
                    "learning_rate": eff_muon_lr,
                    "lr": eff_muon_lr,
                    "muon_lr": eff_muon_lr,
                    "adamw_lr": eff_adamw_lr,
                    "base_muon_lr": active_base_muon,
                    "base_adamw_lr": active_base_adamw,
                    "sched_phase": sched_phase,
                    "sched_factor": round(sched_factor, 4),
                    "lr_multiplier": round(curr_mult, 4),
                    "adaptive_lr_factor": round(self.adaptive_lr_factor, 4),
                    "step_time_ms": round(dt * 1000, 2),
                    "active_training_time_s": round(self.cumulative_active_time, 2),
                    "duration_mode": duration_mode,
                    "target_epochs": target_epochs if duration_mode == "epochs" else None,
                    "tokens_per_epoch": train_len,
                    "vram_used_gb": round(vram_gb, 2),
                    "vram_peak_gb": round(vram_peak_gb, 2),
                    "memory_allocated_mb": round(vram_gb * 1024, 1),
                    "tokens_seen": total_tokens,
                    "tok_per_sec": round(tok_per_sec, 1),
                    "tokens_per_second": round(tok_per_sec, 1),
                    "tflops": round(tflops, 3),
                    "phase": phase,
                    "early_stopping_enabled": es_enabled,
                    "early_stopping_patience": es_patience,
                    "early_stopping_counter": detector.counter,
                    "early_stopping_min_delta": es_min_delta,
                    "best_val_loss": round(detector.best_val_loss, 4) if detector.best_val_loss < float("inf") else None,
                    "best_step": detector.best_step,
                    "timestamp": time.time(),
                }

                metrics_buffer.append(metric_dict)
                # Flush every completed step. Batching five steps meant a stop or
                # crash between flushes erased already-finished work from history.
                self.db.log_metrics_batch(run_id, metrics_buffer)
                metrics_buffer.clear()

                # Dispatch step event
                self._send_event(WorkerEvent(
                    event_type=EventType.STEP_COMPLETED,
                    run_id=run_id,
                    step=step,
                    payload=metric_dict,
                ))

                # Periodic live progress webhook (rate-limited, NO PING)
                now_t = time.time()
                is_val_step = val_loss is not None
                is_chk_step = (save_freq > 0 and step % save_freq == 0)
                is_early_step = (step in (5, 10, 25))
                is_periodic_interval = (now_t - self._last_webhook_progress_time) >= 30.0

                if (is_val_step or is_chk_step or is_early_step or is_periodic_interval) and (now_t - self._last_webhook_progress_time) >= 8.0:
                    self._last_webhook_progress_time = now_t
                    try:
                        from ..notifications.webhook import get_notifier
                        get_notifier(db=self.db).notify_live_progress(
                            run_id=run_id,
                            step=step,
                            total_steps=target_steps,
                            train_loss=float(train_loss),
                            val_loss=float(self.latest_val_loss) if self.latest_val_loss is not None else None,
                            tok_per_sec=float(tok_per_sec),
                            tokens_seen=total_tokens,
                            vram_used_gb=float(vram_gb),
                            muon_lr=float(eff_muon_lr) if eff_muon_lr else None,
                            adamw_lr=float(eff_adamw_lr) if eff_adamw_lr else None,
                            grad_norm=float(grad_norm),
                            eta_s=float(eta_s) if eta_s else None,
                            elapsed_s=float(self.cumulative_active_time),
                        )
                    except Exception as we:
                        logger.debug("Live webhook progress error: %s", we)

                # Check completion targets
                is_completed = False
                if duration_mode == "epochs":
                    if session_tokens >= session_target_tokens or session_curr_steps >= session_total_steps:
                        logger.info(
                            "Target epochs reached: %d epochs (%d session tokens, %d steps) at step %d",
                            target_epochs, session_tokens, session_curr_steps, step,
                        )
                        is_completed = True
                else:
                    if step >= target_steps or session_curr_steps >= session_total_steps:
                        logger.info(
                            "Target steps reached: step %d (target %d, session %d/%d steps)",
                            step, target_steps, session_curr_steps, session_total_steps,
                        )
                        is_completed = True

                if is_completed:
                    # Ensure final validation pass runs so the run completes with true final evaluation metrics
                    if val_inputs is not None and self.latest_val_step != step:
                        logger.info("Executing final completion validation sweep at step %d...", step)
                        model.eval()
                        val_loss_acc = 0.0
                        with torch.no_grad():
                            with torch.autocast(device_type=device.type, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32):
                                for v_idx in range(val_batches):
                                    v_start = (v_idx * batch_len) % val_len
                                    v_idx_tensor = (torch.arange(batch_len, device=device) + v_start) % val_len
                                    if is_seq_tokens:
                                        v_in_batch = val_inputs[v_idx_tensor].view(training_cfg.micro_batch_size, training_cfg.seq_len)
                                        v_tgt_batch = (
                                            val_labels[v_idx_tensor].view(training_cfg.micro_batch_size, training_cfg.seq_len)
                                            if val_labels is not None
                                            else v_in_batch
                                        )
                                    else:
                                        v_in_batch = val_inputs[v_idx_tensor]
                                        v_tgt_batch = val_labels[v_idx_tensor] if val_labels is not None else None

                                    v_loss_t, _, _ = task_adapter.forward_loss(
                                        model=model,
                                        inputs=v_in_batch,
                                        targets=v_tgt_batch,
                                        loss_fn=trainer.loss_fn,
                                        autocast_dtype=training_cfg.dtype,
                                    )
                                    val_loss_acc += float(v_loss_t.item())

                        val_loss = val_loss_acc / val_batches
                        self.latest_val_loss = val_loss
                        self.latest_val_step = step
                        self.latest_val_timestamp = time.time()

                        val_record = detector.evaluate_step(
                            step=step,
                            train_loss=train_loss,
                            val_loss=val_loss,
                            model=model,
                        )
                        gen_gap = val_record.generalization_gap

                        if detector.best_step == step:
                            logger.info("Final step %d achieved new best validation loss: %.4f", step, val_loss)
                            self._save_checkpoint(
                                model=model,
                                step=step,
                                tokens_seen=total_tokens,
                                optimizers=(muon_opt, adamw_opt),
                                scheduler=scheduler,
                                phase=phase,
                                val_loss=val_loss,
                                train_loss=train_loss,
                                run_id=run_id,
                                is_best=True,
                                workspace_id=self.workspace_id,
                            )

                    # Generate training and validation charts in checkpoint folder
                    try:
                        from ..checkpoints.charts import generate_training_charts
                        run_metrics = self.db.get_metrics_history(run_id, limit=3000)
                        generate_training_charts(
                            metrics=run_metrics,
                            output_dir=self.checkpoint_manager.checkpoint_dir,
                            model_id=run_id or "run",
                            best_step=detector.best_step,
                            best_val_loss=detector.best_val_loss if detector.best_val_loss < float("inf") else self.latest_val_loss,
                        )
                    except Exception as ce:
                        logger.warning("Could not auto-generate training charts on completion: %s", ce)

                    # Always keep a phase-final checkpoint, even when the
                    # final step was also the best one: the final file is the
                    # phase hand-off point for SFT and for "resume later".
                    self._save_checkpoint(
                        model=model,
                        step=step,
                        tokens_seen=total_tokens,
                        optimizers=(muon_opt, adamw_opt),
                        scheduler=scheduler,
                        phase=phase,
                        val_loss=self.latest_val_loss,
                        train_loss=train_loss,
                        run_id=run_id,
                        is_final=True,
                        workspace_id=self.workspace_id,
                    )
                    try:
                        from ..notifications.webhook import get_notifier
                        get_notifier(db=self.db).notify_run_completed(
                            run_id=run_id,
                            step=step,
                            final_loss=float(train_loss),
                            best_val_loss=float(detector.best_val_loss) if detector.best_val_loss < float("inf") else (float(self.latest_val_loss) if self.latest_val_loss is not None else None),
                            tokens_seen=total_tokens,
                            elapsed_sec=float(self.cumulative_active_time),
                            peak_vram_gb=float(vram_gb),
                        )
                    except Exception as n_err:
                        logger.debug("Webhook notification error: %s", n_err)

                    self.state_machine.transition_to(RunState.COMPLETED)
                    self._send_event(WorkerEvent(
                        event_type=EventType.RUN_COMPLETED,
                        run_id=run_id,
                        step=step,
                        payload={
                            "final_val_loss": self.latest_val_loss,
                            "final_train_loss": train_loss,
                            "best_val_loss": detector.best_val_loss,
                            "best_step": detector.best_step,
                        },
                    ))
                    break

                # Brief yield
                time.sleep(0.01)

        except Exception as e:
            logger.exception("Fatal error in training session: %s", e)
            try:
                from ..notifications.webhook import get_notifier
                get_notifier(db=self.db).notify_run_failed(
                    run_id=run_id,
                    step=step,
                    error_message=str(e),
                )
            except Exception:
                pass
            self.db.log_alert(
                level="CRITICAL",
                category="WORKER_CRASH",
                message=str(e),
                run_id=run_id,
                step=step,
            )
            self._send_event(WorkerEvent(
                event_type=EventType.RUN_FAILED,
                run_id=run_id,
                step=step,
                payload={"error": str(e)},
            ))
            if self.state_machine.can_transition_to(RunState.FAILED):
                self.state_machine.transition_to(RunState.FAILED)
        finally:
            if self.stop_requested or self.state_machine.current_state in (RunState.STOPPING, RunState.RUNNING):
                logger.info("Finalizing run stop at step %d", step)
                try:
                    # Save the *live* training state. Restoring the best-validation
                    # weights here would pair old weights with the current optimizer
                    # moments, producing a checkpoint that cannot be resumed correctly.
                    snapshot_path = self._save_checkpoint(
                        model=model,
                        step=step,
                        tokens_seen=total_tokens,
                        optimizers=(muon_opt, adamw_opt),
                        scheduler=scheduler,
                        phase=phase,
                        val_loss=self.latest_val_loss,
                        train_loss=train_loss if 'train_loss' in locals() else None,
                        run_id=run_id,
                        filename_prefix="stopped_snapshot",
                        workspace_id=self.workspace_id,
                    )
                    try:
                        from ..checkpoints.charts import generate_training_charts
                        run_metrics = self.db.get_metrics_history(run_id, limit=3000)
                        generate_training_charts(
                            metrics=run_metrics,
                            output_dir=self.checkpoint_manager.checkpoint_dir,
                            model_id=run_id or "run",
                            best_step=detector.best_step,
                            best_val_loss=detector.best_val_loss if detector.best_val_loss < float("inf") else self.latest_val_loss,
                        )
                    except Exception as ce:
                        logger.debug("Chart generation on stop: %s", ce)

                    try:
                        from ..notifications.webhook import get_notifier
                        get_notifier(db=self.db).notify_run_stopped(
                            run_id=run_id,
                            step=step,
                            train_loss=float(train_loss) if 'train_loss' in locals() and train_loss is not None else None,
                            val_loss=float(self.latest_val_loss) if self.latest_val_loss is not None else None,
                            tokens_seen=total_tokens,
                            elapsed_sec=float(self.cumulative_active_time),
                            snapshot_path=snapshot_path.name if snapshot_path else None,
                        )
                    except Exception as stop_we:
                        logger.debug("Run stop notification error: %s", stop_we)
                except Exception as save_err:
                    logger.error("Could not save stopped snapshot: %s", save_err)
                    snapshot_path = None
                    self.db.log_alert(
                        level="ERROR",
                        category="CHECKPOINT_SAVE_FAILED",
                        message=f"Could not save the stop snapshot at step {step}: {save_err}",
                        run_id=run_id,
                        step=step,
                    )

                if self.state_machine.current_state == RunState.RUNNING:
                    if self.state_machine.can_transition_to(RunState.STOPPING):
                        self.state_machine.transition_to(RunState.STOPPING)
                if self.state_machine.can_transition_to(RunState.STOPPED):
                    self.state_machine.transition_to(RunState.STOPPED)
                else:
                    self.state_machine.force_state(RunState.STOPPED)

                self._send_event(WorkerEvent(
                    event_type=EventType.RUN_STOPPED,
                    run_id=run_id,
                    step=step,
                    payload={"status": "stopped", "step": step},
                ))

            if metrics_buffer:
                self.db.log_metrics_batch(run_id, metrics_buffer)
                metrics_buffer.clear()
            final_train_loss = train_loss if 'train_loss' in locals() and train_loss is not None else None
            best_val = None
            if 'detector' in locals():
                try:
                    if detector.best_val_loss < float("inf"):
                        best_val = float(detector.best_val_loss)
                except Exception:
                    best_val = None
            self.db.update_run_status(
                run_id,
                self.state_machine.current_state.value,
                step=step,
                tokens=total_tokens,
                best_val_loss=best_val,
                final_loss=float(final_train_loss) if final_train_loss is not None else None,
            )
            logger.info("Session %s ended with state %s at step %d", run_id, self.state_machine.current_state.value, step)

            # Comprehensive GPU & CPU resource cleanup
            try:
                del model
                del trainer
                del muon_opt
                del adamw_opt
                del scheduler
                del train_inputs
                del train_labels
                del val_inputs
                del val_labels
            except Exception:
                pass
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()


def worker_process_entrypoint(
    cmd_queue: Any,
    event_queue: Any,
    device_str: Optional[str] = None,
    db_path: Optional[str] = None,
) -> None:
    """Multiprocessing entrypoint safely initialized via spawn."""
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)s] [TrainingWorker] %(message)s",
    )
    worker = TrainingWorkerProcess(
        cmd_queue=cmd_queue,
        event_queue=event_queue,
        device_str=device_str,
        db_path=db_path,
    )
    worker.run_loop()

