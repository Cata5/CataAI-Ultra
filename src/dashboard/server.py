"""
src/dashboard/server.py
Real-time aiohttp web server hosting General Causal LM 48.5M Studio & Experimentation Platform v2.
Integrates SQLite persistence, decoupled worker process management, NVML hardware telemetry,
dynamic VRAM protection, dataset management, scheduler visualizer, and evaluation lab.
"""

from __future__ import annotations

import asyncio
import json
import math
import logging
import os
import re
import shutil
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set
from urllib.parse import quote

import torch
from aiohttp import WSMsgType, web

from ..checkpoints.manager import CheckpointManager
from ..datasets.manager import DatasetManager
from ..db.database import StudioDatabase
from ..eval.benchmarks import BenchmarkManager
from ..eval.inference import InferenceEngine
from ..infer.export import export_to_safetensors
from ..lessons import LessonManager
from ..model.architecture import ModelConfig, CausalLM
from ..networks import (
    ALL_TEMPLATES,
    ArchitectureValidator,
    BudgetAssistant,
    CustomModuleRegistry,
    MemoryEstimator,
    ModelFactory,
    NetworkRegistry,
    ParameterCalculator,
    build_component,
    catalog_snapshot,
    component_config_errors,
    module_parameter_breakdown,
    component_for_legacy_layer_type,
    get_component,
    get_template_by_id,
    normalize_config,
)
from ..networks.architecture_search import ArchitectureSearch, ArchitectureSearchError
from ..pipeline.manager import PipelineManager
from ..playbook import analyze as analyze_playbook
from ..playbook.knowledge import (
    CATEGORIES as PLAYBOOK_CATEGORIES,
    CHECKLIST_ITEMS as PLAYBOOK_CHECKLIST,
    EVIDENCE_GUIDE as PLAYBOOK_EVIDENCE_GUIDE,
    KNOWLEDGE_BASE as PLAYBOOK_KNOWLEDGE,
    SEVERITY_GUIDE as PLAYBOOK_SEVERITY_GUIDE,
)
from ..pipeline.runner import PipelineRunner
from ..pipeline.scheduler_math import calculate_schedule_curve
from ..plugins.manager import PluginManager
from ..security.secrets import SecretsKeyError
from ..telemetry.hardware import HardwareMonitor
from ..telemetry.profiles import HardwareProfile
from ..training.factory import calculate_analytical_parameters, list_checkpoints
from ..training.sweeps import SweepError, SweepManager
from ..training.tasks.registry import TaskRegistry
from ..utils.paths import models_dir
from ..worker.protocol import CommandType, EventType, RunState, WorkerCommand, WorkerEvent
from ..worker.worker_manager import WorkerManager
from ..workspace.manager import WorkspaceManager
from .state import STATE, MetricPoint

logger = logging.getLogger(__name__)


class _DashboardLogRing(logging.Handler):
    """Keeps recent Python/worker log records available to the Logs view.

    In desktop mode the Rust supervisor mirrors worker stderr into a file. In
    browser mode the aiohttp process owns the worker, so without this ring the
    worker tracebacks never reach /api/logs.
    """

    def __init__(self, capacity: int = 2000) -> None:
        super().__init__(level=logging.INFO)
        self.capacity = capacity
        self.records: List[Dict[str, Any]] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = record.getMessage()
            if record.exc_info:
                message = f"{message}\n{self.format(record)}"
            name = record.name or ""
            if name.startswith("src.worker") or "worker" in name or "training" in name:
                source = "WORKER"
            elif "database" in name or "sqlite" in name:
                source = "DATABASE"
            elif "telemetry" in name or "hardware" in name:
                source = "SYSTEM"
            else:
                source = "BACKEND"
            self.records.append(
                {
                    "timestamp": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
                    "level": record.levelname,
                    "source": source,
                    "message": message.strip(),
                    "raw": f"[{record.levelname}] {name}: {message.strip()}",
                }
            )
            if len(self.records) > self.capacity:
                del self.records[: len(self.records) - self.capacity]
        except Exception:
            self.handleError(record)


_DASHBOARD_LOG_RING = _DashboardLogRing()
logging.getLogger("src").setLevel(logging.INFO)
logging.getLogger("src").addHandler(_DASHBOARD_LOG_RING)
_DASHBOARD_LOG_RING.setFormatter(logging.Formatter("%(name)s: %(message)s"))

# Singletons for backend control plane
DB = StudioDatabase()
WORKSPACE_MGR = WorkspaceManager(db=DB)
PLUGIN_MGR = PluginManager(db=DB)
WORKER_MGR = WorkerManager(db=DB)
SWEEP_MGR = SweepManager(WORKER_MGR)
CHECKPOINT_MGR = CheckpointManager(db=DB)
DATASET_MGR = DatasetManager(db=DB)
PIPELINE_MGR = PipelineManager(db=DB)
PIPELINE_RUNNER = PipelineRunner(pipeline_mgr=PIPELINE_MGR, worker_mgr=WORKER_MGR)
LESSON_MGR = LessonManager(db=DB)
BENCHMARK_MGR = BenchmarkManager(db=DB)
HW_MONITOR = HardwareMonitor()
NETWORK_REGISTRY = NetworkRegistry()
CUSTOM_MODULE_REG = CustomModuleRegistry()
_INFERENCE_ENGINE: Optional[InferenceEngine] = None

# Active WebSockets
CONNECTED_CLIENTS: Set[web.WebSocketResponse] = set()
MAIN_EVENT_LOOP: Optional[asyncio.AbstractEventLoop] = None


def get_inference_engine(force_cpu: bool = False) -> InferenceEngine:
    """Lazy initializer for inference engine with GPU single-owner arbitration."""
    global _INFERENCE_ENGINE
    is_training_active = getattr(WORKER_MGR, "current_state", RunState.IDLE) in (RunState.RUNNING, RunState.STARTING)
    target_device = torch.device("cpu") if (force_cpu or is_training_active or not torch.cuda.is_available()) else torch.device("cuda")
    if _INFERENCE_ENGINE is None or _INFERENCE_ENGINE.device != target_device:
        _INFERENCE_ENGINE = InferenceEngine(device=target_device)
    return _INFERENCE_ENGINE


def broadcast_to_websockets(msg_dict: Dict[str, Any]) -> None:
    """Thread-safe WebSocket broadcaster."""
    global MAIN_EVENT_LOOP
    if MAIN_EVENT_LOOP is None or MAIN_EVENT_LOOP.is_closed():
        try:
            MAIN_EVENT_LOOP = asyncio.get_running_loop()
        except RuntimeError:
            return
    if not CONNECTED_CLIENTS:
        return

    msg_str = json.dumps(msg_dict)

    async def _send():
        for ws in list(CONNECTED_CLIENTS):
            if not ws.closed:
                try:
                    await ws.send_str(msg_str)
                except Exception:
                    pass

    asyncio.run_coroutine_threadsafe(_send(), MAIN_EVENT_LOOP)


# Register worker event broadcaster
def on_worker_event(event: WorkerEvent) -> None:
    broadcast_to_websockets(event.to_dict())


WORKER_MGR.subscribe(on_worker_event)


# ================= HTTP HANDLERS =================

async def handle_index(request: web.Request) -> web.Response:
    """Headless ML Engine status endpoint. Browser traffic redirects to Next.js workstation on port 8080."""
    accept = request.headers.get("Accept", "")
    if "text/html" in accept:
        raise web.HTTPFound(location="http://localhost:8080/")
    return web.json_response({
        "service": "NeuralFoundry ML Engine Backend",
        "status": "online",
        "port": 8081,
        "workstation_ui": "http://localhost:8080",
        "docs": "/api/system/status",
    })


# ---------------- System & Telemetry ----------------

async def handle_system_status(request: web.Request) -> web.Response:
    """Returns current system and run state machine status."""
    metrics = dict(WORKER_MGR.latest_metrics) if WORKER_MGR.latest_metrics else {}
    if WORKER_MGR.current_run_id:
        if not metrics:
            db_metric = DB.get_latest_metric(WORKER_MGR.current_run_id)
            if db_metric:
                metrics = dict(db_metric)
        if "latest_val_loss" not in metrics or metrics["latest_val_loss"] is None:
            val_info = DB.get_latest_validation(WORKER_MGR.current_run_id)
            if val_info:
                metrics["latest_val_loss"] = val_info["val_loss"]
                metrics["latest_val_step"] = val_info["step"]
                metrics["latest_val_timestamp"] = val_info["timestamp"]
                metrics["val_status"] = "completed"
            else:
                metrics["val_status"] = "awaiting"

    state_val = WORKER_MGR.current_state.value
    if WORKER_MGR.current_run_id:
        db_run = DB.get_run(WORKER_MGR.current_run_id)
        # SQLite is the durable authority once a run reaches a terminal state.
        # Without this, a killed/reaped worker left the control plane reporting
        # RUNNING or STOPPING forever even though the run row was already closed.
        if db_run and db_run.get("status") in ("STOPPED", "COMPLETED", "FAILED"):
            state_val = db_run["status"]
            try:
                WORKER_MGR.current_state = RunState(state_val)
                WORKER_MGR.state_machine.force_state(WORKER_MGR.current_state)
            except Exception:
                pass

    active_net = getattr(STATE, "active_model_name", None)
    model_root = models_dir()
    if not active_net and model_root.exists():
        saved_dirs = [d for d in model_root.iterdir() if d.is_dir() and not d.name.startswith(".")]
        if saved_dirs:
            saved_dirs.sort(key=lambda d: d.stat().st_mtime, reverse=True)
            active_net = saved_dirs[0].name

    last_run = None
    try:
        recent = DB.list_runs(limit=1, workspace_id=get_request_workspace_id(request))
        if recent:
            last_run = _with_started_at(recent[0])
    except Exception:
        last_run = None

    return web.json_response({
        "state": state_val,
        "run_id": WORKER_MGR.current_run_id,
        "active_network": active_net or "general_causal_48m",
        "latest_metrics": metrics,
        "alerts_count": len(WORKER_MGR.latest_alerts),
        "last_run": last_run,
        "timestamp": time.time(),
    })


async def handle_hardware_telemetry(request: web.Request) -> web.Response:
    """Returns genuine NVML & PyTorch hardware telemetry."""
    telem = HW_MONITOR.read_telemetry()
    return web.json_response(telem.to_dict())


async def handle_get_alerts(request: web.Request) -> web.Response:
    """Returns latest alerts from database."""
    run_id = request.query.get("run_id")
    limit = int(request.query.get("limit", 50))
    alerts = DB.list_alerts(run_id=run_id, limit=limit)
    return web.json_response(alerts)


# ---------------- Runs & Training Controls ----------------

def get_request_workspace_id(request: web.Request) -> str:
    """Resolves active workspace ID from query param, X-Workspace-Id header, or current state."""
    if "workspace_id" in request.query:
        return request.query["workspace_id"]
    header_ws = request.headers.get("X-Workspace-Id")
    if header_ws:
        return header_ws
    active_ws = WORKSPACE_MGR.get_active_workspace()
    return active_ws.get("id", "default") if active_ws else "default"


def _with_started_at(run: Dict[str, Any]) -> Dict[str, Any]:
    """Adds the ISO timestamp alias every HTTP run payload exposes."""
    created = run.get("created_at")
    if isinstance(created, (int, float)):
        run["started_at"] = datetime.fromtimestamp(created, tz=timezone.utc).isoformat()
    else:
        run["started_at"] = created
    return run


async def handle_list_runs(request: web.Request) -> web.Response:
    """Lists runs from database filtered by active workspace."""
    limit = int(request.query.get("limit", 50))
    ws_id = get_request_workspace_id(request)
    runs = [_with_started_at(run) for run in DB.list_runs(limit=limit, workspace_id=ws_id)]
    return web.json_response(runs)


def resolve_resume_run_id(data: Dict[str, Any]) -> Optional[str]:
    """Return the originating run id when a checkpoint belongs to an existing run.

    Resuming must continue the same run instead of allocating a fresh id: the
    metrics table is keyed by run id, so a new id hides every historical point
    from the charts and makes the progress/epoch counters look reset.
    """
    if data.get("run_id") or data.get("start_fresh"):
        return None
    checkpoint_path = data.get("resume_checkpoint")
    if not checkpoint_path:
        return None

    try:
        info = CHECKPOINT_MGR.inspect_checkpoint(checkpoint_path)
    except Exception as exc:
        logger.warning("Could not inspect resume checkpoint %s: %s", checkpoint_path, exc)
        return None

    source_run_id = str(info.get("run_id") or "").strip()
    if not source_run_id:
        return None

    request_ws = str(data.get("workspace_id") or "default")
    source_ws = str(info.get("workspace_id") or "default")
    if source_ws != request_ws:
        return None

    existing = DB.get_run(source_run_id)
    if not existing:
        return None
    if str(existing.get("workspace_id") or "default") != request_ws:
        return None
    return source_run_id


async def handle_create_run(request: web.Request) -> web.Response:
    """Starts a new training session with payload."""
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON"}, status=400)

    ws_id = get_request_workspace_id(request)
    if "workspace_id" not in data:
        data["workspace_id"] = ws_id

    # Validate the selected dataset before accepting the run. The worker used to
    # silently fall back to "tech_wiki_ro" when the id was missing or stale, so the
    # UI reported a successful start for a corpus that did not exist on disk.
    dataset_id = str(data.get("dataset_id") or data.get("dataset_source") or "").strip()
    if not dataset_id:
        return web.json_response(
            {"error": "Select a dataset before starting training."}, status=400
        )
    dataset = DATASET_MGR.find_dataset(dataset_id, workspace_id=ws_id)
    if not dataset:
        return web.json_response(
            {"error": f"Dataset '{dataset_id}' is not registered in workspace '{ws_id}'."},
            status=400,
        )
    if not dataset.get("available", False):
        reason = dataset.get("missing_reason") or "its source file is missing from disk"
        return web.json_response(
            {"error": f"Dataset '{dataset_id}' is unavailable: {reason}."}, status=400
        )
    # Canonicalise both fields so the worker and the run row cannot disagree.
    data["dataset_id"] = dataset_id
    data["dataset_source"] = dataset_id

    # A resume continues the original run so its SQLite metrics (loss, LR,
    # gradient norm, tokens) remain attached to the charts. If the checkpoint
    # has no originating run, fall back to a fresh id.
    resume_run_id = resolve_resume_run_id(data)
    if resume_run_id:
        data["run_id"] = resume_run_id
    # The worker would generate a run id internally, but callers need the same
    # id to stop/poll the run. Allocate it here and pass it through.
    elif not data.get("run_id"):
        data["run_id"] = f"run_{uuid.uuid4().hex[:12]}"

    success = WORKER_MGR.start_run(data)
    if success:
        return web.json_response({"status": "accepted", "run_id": data["run_id"], "payload": data})
    else:
        return web.json_response({"error": "Failed to start run; worker busy or invalid state"}, status=409)


async def handle_list_sweeps(request: web.Request) -> web.Response:
    return web.json_response(SWEEP_MGR.list_sweeps())


async def handle_create_sweep(request: web.Request) -> web.Response:
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON"}, status=400)
    try:
        max_trials = int(data.get("max_trials", 50))
        early_stop_ratio = float(data.get("early_stop_ratio", 0.05))
    except (TypeError, ValueError):
        return web.json_response({"error": "max_trials must be an integer and early_stop_ratio a number"}, status=400)
    try:
        sweep = SWEEP_MGR.create_sweep(
            name=str(data.get("name") or ""),
            base_payload=data.get("base_payload") or {},
            axes=data.get("axes") or {},
            max_trials=max_trials,
            early_stop=bool(data.get("early_stop", True)),
            early_stop_ratio=early_stop_ratio,
            workspace_id=get_request_workspace_id(request),
        )
        return web.json_response({"success": True, "sweep": sweep})
    except SweepError as exc:
        return web.json_response({"error": str(exc)}, status=400)
    except Exception as exc:
        logger.exception("Could not create sweep")
        return web.json_response({"error": str(exc)}, status=500)


async def handle_get_sweep(request: web.Request) -> web.Response:
    sweep = SWEEP_MGR.get_sweep(str(request.match_info.get("id")))
    if not sweep:
        return web.json_response({"error": "Sweep not found"}, status=404)
    return web.json_response(sweep)


async def handle_start_sweep(request: web.Request) -> web.Response:
    sweep_id = str(request.match_info.get("id"))
    if not SWEEP_MGR.get_sweep(sweep_id):
        return web.json_response({"error": "Sweep not found"}, status=404)
    try:
        started = SWEEP_MGR.start_sweep(sweep_id)
    except SweepError as exc:
        return web.json_response({"error": str(exc)}, status=409)
    return web.json_response({"success": True, "started": started})


async def handle_stop_sweep(request: web.Request) -> web.Response:
    success = SWEEP_MGR.stop_sweep(str(request.match_info.get("id")))
    if not success:
        return web.json_response({"error": "Sweep not found"}, status=404)
    return web.json_response({"success": True})


async def handle_delete_sweep(request: web.Request) -> web.Response:
    try:
        success = SWEEP_MGR.delete_sweep(str(request.match_info.get("id")))
    except SweepError as exc:
        return web.json_response({"error": str(exc)}, status=409)
    if not success:
        return web.json_response({"error": "Sweep not found"}, status=404)
    return web.json_response({"success": True})


async def handle_run_pause(request: web.Request) -> web.Response:
    success = WORKER_MGR.pause_run()
    return web.json_response({"success": success})


async def handle_run_resume(request: web.Request) -> web.Response:
    success = WORKER_MGR.resume_run()
    return web.json_response({"success": success})


async def handle_run_stop(request: web.Request) -> web.Response:
    success = WORKER_MGR.stop_run()
    return web.json_response({"success": success})


async def handle_run_checkpoint(request: web.Request) -> web.Response:
    success = WORKER_MGR.request_checkpoint()
    return web.json_response({"success": success})


async def handle_run_validate(request: web.Request) -> web.Response:
    success = WORKER_MGR.trigger_validation()
    return web.json_response({"success": success})


async def handle_update_lr(request: web.Request) -> web.Response:
    """Updates dynamic learning rate multiplier or values on the fly."""
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON"}, status=400)

    cmd = WorkerCommand(command_type=CommandType.SET_LR_MULTIPLIER, payload=data)
    success = WORKER_MGR.send_command(cmd)
    return web.json_response({"success": success, "updated": data})


async def handle_run_metrics(request: web.Request) -> web.Response:
    run_id = request.match_info.get("id")
    if run_id == "current" or not run_id:
        run_id = WORKER_MGR.current_run_id or ""
    start_step = int(request.query.get("start_step", 0))
    limit = int(request.query.get("limit", 20000))
    metrics = DB.get_metrics(run_id=run_id, start_step=start_step, max_points=limit)
    normalized = []
    for m in metrics:
        m_copy = dict(m)
        if "loss" not in m_copy:
            m_copy["loss"] = m.get("train_loss")
        if "learning_rate" not in m_copy:
            m_copy["learning_rate"] = m.get("muon_lr") or m.get("adamw_lr") or 0.0
        if "tokens_seen" not in m_copy:
            m_copy["tokens_seen"] = m.get("tokens", 0)
        if "tokens_per_second" not in m_copy:
            m_copy["tokens_per_second"] = m.get("tok_per_sec", 0.0)
        if "memory_allocated_mb" not in m_copy and m.get("vram_used_gb"):
            m_copy["memory_allocated_mb"] = m["vram_used_gb"] * 1024
        normalized.append(m_copy)
    return web.json_response(normalized)


# ---------------- Checkpoints & Local Model Packages ----------------

async def handle_get_checkpoints(request: web.Request) -> web.Response:
    """Scans and returns all checkpoints on disk, filtered by workspace."""
    ws_id = get_request_workspace_id(request)
    list_files = CHECKPOINT_MGR.list_checkpoints_on_disk(workspace_id=ws_id)
    return web.json_response(list_files)


async def handle_delete_checkpoint(request: web.Request) -> web.Response:
    chk_id = request.match_info.get("id")
    success = CHECKPOINT_MGR.delete_checkpoint(chk_id)
    return web.json_response({"success": success, "id": chk_id})


async def handle_save_local_model(request: web.Request) -> web.Response:
    """
    Saves the best (or current) model weights locally into models/{name}/.
    Generates:
      - {name}_full.pt (resumable keep-training weights with Muon & AdamW states)
      - {name}_stripped.pt (compact inference-only weights)
      - val_loss_curve.png & training_dynamics.png
      - metadata.json
    """
    try:
        data = await request.json()
    except Exception:
        data = {}

    model_id = data.get("model_id") or "general_causal_48m"
    custom_name = data.get("custom_name") or model_id
    save_mode = data.get("save_mode") or "best"

    # Check if active training worker has weights in memory
    active_worker = getattr(WORKER_MGR, "worker", None)
    active_model = getattr(active_worker, "model", None) if active_worker else None
    active_opts = (getattr(active_worker, "muon_opt", None), getattr(active_worker, "adamw_opt", None)) if active_worker else None
    active_sched = getattr(active_worker, "scheduler", None) if active_worker else None
    active_cfg = getattr(active_worker, "training_cfg", None)
    active_cfg_dict = vars(active_cfg) if active_cfg and hasattr(active_cfg, "__dict__") else None

    try:
        ws = WORKSPACE_MGR.get_active_workspace()
        ws_id = ws.get("id", "default") if ws else "default"
        result = CHECKPOINT_MGR.save_local_model_package(
            model_id=model_id,
            custom_name=custom_name,
            save_mode=save_mode,
            active_model=active_model,
            active_optimizers=active_opts,
            active_scheduler=active_sched,
            training_config=active_cfg_dict,
            workspace_id=ws_id,
        )
        STATE.active_model_name = result.get("name", custom_name)
        return web.json_response({"success": True, "package": result})
    except Exception as e:
        logger.error("Failed to save local model package: %s", e, exc_info=True)
        return web.json_response({"error": f"Failed to save local model: {e}"}, status=500)


# ---------------- Pipelines & Schedulers ----------------

async def handle_get_pipelines(request: web.Request) -> web.Response:
    pipes = PIPELINE_MGR.list_pipelines()
    return web.json_response(pipes)


async def handle_create_pipeline(request: web.Request) -> web.Response:
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON"}, status=400)

    name = data.get("name", "Custom Pipeline")
    phases = data.get("phases")
    pid = PIPELINE_MGR.create_pipeline(name=name, phases=phases)
    return web.json_response({"pipeline_id": pid})


async def handle_get_pipeline_by_id(request: web.Request) -> web.Response:
    pid = request.match_info["id"]
    pipe = PIPELINE_MGR.get_pipeline(pid)
    if not pipe:
        return web.json_response({"error": "Pipeline not found"}, status=404)
    return web.json_response(pipe)


async def handle_update_pipeline(request: web.Request) -> web.Response:
    pid = request.match_info["id"]
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON"}, status=400)
    phases = data.get("phases")
    if not isinstance(phases, list):
        return web.json_response({"error": "phases list is required"}, status=400)
    updated = PIPELINE_MGR.update_pipeline(
        pipeline_id=pid,
        phases=phases,
        name=data.get("name"),
        status=data.get("status"),
        current_phase_idx=data.get("current_phase_index"),
    )
    if not updated:
        return web.json_response({"error": "Pipeline not found"}, status=404)
    return web.json_response(updated)


async def handle_start_pipeline(request: web.Request) -> web.Response:
    pid = request.match_info["id"]
    try:
        data = await request.json()
    except Exception:
        data = {}
    phase_idx = data.get("phase_index")
    res = PIPELINE_RUNNER.start_pipeline_execution(pid, start_from_phase=phase_idx)
    status_code = 200 if res.get("success") else 400
    return web.json_response(res, status=status_code)


async def handle_advance_pipeline(request: web.Request) -> web.Response:
    pid = request.match_info["id"]
    try:
        data = await request.json()
    except Exception:
        data = {}
    step = int(data.get("completed_step", 0))
    chk = data.get("checkpoint_path", "")
    res = PIPELINE_MGR.advance_phase(pipeline_id=pid, completed_step=step, checkpoint_path=chk)
    return web.json_response(res)


async def handle_stop_pipeline(request: web.Request) -> web.Response:
    pid = request.match_info["id"]
    res = PIPELINE_RUNNER.stop_pipeline_execution(pid)
    status_code = 200 if res.get("success") else 400
    return web.json_response(res, status=status_code)


async def handle_delete_pipeline(request: web.Request) -> web.Response:
    pid = request.match_info["id"]
    deleted = PIPELINE_MGR.delete_pipeline(pid)
    if not deleted:
        return web.json_response({"error": "Pipeline not found"}, status=404)
    return web.json_response({"success": True, "id": pid})





# ---------------- Training Playbook: deterministic analysis ----------------

def _playbook_network(network_id: Optional[str], provided: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    if isinstance(provided, dict):
        record = dict(provided)
    elif network_id:
        record = NETWORK_REGISTRY.get_network(str(network_id))
        if not record:
            return None
    else:
        return None
    if not isinstance(record, dict):
        return None
    if not _finite_playbook_number(record.get("total_parameters")):
        try:
            estimate = ParameterCalculator.calculate(record)
            total = estimate.get("total_parameters")
            if total:
                record["total_parameters"] = total
        except Exception:
            logger.debug("Could not estimate parameters for playbook network", exc_info=True)
    return record


def _finite_playbook_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)) and float(value) > 0


def _playbook_dataset(dataset_id: Optional[str], workspace_id: str, provided: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    if isinstance(provided, dict):
        return provided
    if not dataset_id:
        return None
    found = DATASET_MGR.get_dataset_details(str(dataset_id), workspace_id=workspace_id)
    if found:
        return found
    return {
        "id": str(dataset_id),
        "name": str(dataset_id),
        "available": False,
        "missing_reason": f"Dataset '{dataset_id}' is not registered in workspace '{workspace_id}'.",
    }


def _playbook_live_metrics(run_id: Optional[str]) -> Optional[Dict[str, Any]]:
    if not run_id or str(WORKER_MGR.current_run_id or "") != str(run_id):
        return None
    if getattr(WORKER_MGR.current_state, "value", None) not in ("RUNNING", "STARTING"):
        return None
    live = dict(WORKER_MGR.latest_metrics or {})
    return live or None


async def handle_get_playbook_catalog(request: web.Request) -> web.Response:
    return web.json_response(
        {
            "schema_version": 1,
            "categories": PLAYBOOK_CATEGORIES,
            "checklist": PLAYBOOK_CHECKLIST,
            "knowledge": PLAYBOOK_KNOWLEDGE,
            "severity_guide": PLAYBOOK_SEVERITY_GUIDE,
            "evidence_guide": PLAYBOOK_EVIDENCE_GUIDE,
        },
        headers={"Cache-Control": "no-store"},
    )


async def handle_analyze_playbook(request: web.Request) -> web.Response:
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON"}, status=400)
    if not isinstance(data, dict):
        return web.json_response({"error": "Playbook payload must be a JSON object."}, status=400)

    workspace_id = get_request_workspace_id(request)
    run_id = str(data.get("run_id") or "").strip() or None
    run: Optional[Dict[str, Any]] = None
    if run_id:
        run = DB.get_run(run_id)
        if not run:
            return web.json_response({"error": f"Run '{run_id}' was not found."}, status=404)
        if str(run.get("workspace_id") or "default") != workspace_id:
            return web.json_response({"error": "Run belongs to a different workspace."}, status=404)

    config = data.get("config")
    if config is not None and not isinstance(config, dict):
        return web.json_response({"error": "config must be a JSON object."}, status=400)
    config = dict(config or {})
    stored_config = (run or {}).get("config") if isinstance((run or {}).get("config"), dict) else {}
    if isinstance(stored_config, dict):
        for key, value in stored_config.items():
            config.setdefault(key, value)

    arch = config.get("arch") if isinstance(config.get("arch"), dict) else {}
    dataset_id = (
        str(data.get("dataset_id") or "").strip()
        or str(config.get("dataset_id") or "").strip()
        or str((run or {}).get("dataset_id") or "").strip()
        or None
    )
    network_id = (
        str(data.get("network_id") or "").strip()
        or str(config.get("network_id") or "").strip()
        or str(arch.get("id") or "").strip()
        or None
    )

    dataset = _playbook_dataset(dataset_id, workspace_id, data.get("dataset") if isinstance(data.get("dataset"), dict) else None)
    network = _playbook_network(network_id, data.get("network") if isinstance(data.get("network"), dict) else None)

    metrics: List[Dict[str, Any]] = []
    supplied_metrics = data.get("metrics")
    if isinstance(supplied_metrics, list):
        metrics = [item for item in supplied_metrics if isinstance(item, dict)]
    elif run_id:
        metrics = DB.get_metrics(run_id, max_points=5000)

    hardware: Optional[Dict[str, Any]] = None
    if isinstance(data.get("hardware"), dict):
        hardware = data["hardware"]
    else:
        try:
            hardware = HW_MONITOR.read_telemetry().to_dict()
        except Exception:
            logger.debug("Hardware telemetry unavailable for playbook", exc_info=True)

    live_metrics = _playbook_live_metrics(run_id) if data.get("include_live", True) else None
    supplied_live = data.get("live") if isinstance(data.get("live"), dict) else None
    if live_metrics and supplied_live:
        live_metrics = {**live_metrics, **supplied_live}

    try:
        result = analyze_playbook(
            config=config,
            dataset=dataset,
            network=network,
            run=run,
            metrics=metrics,
            live=live_metrics,
            hardware=hardware,
        )
    except Exception as exc:
        logger.exception("Training Playbook analysis failed")
        return web.json_response({"error": f"Could not analyze this configuration: {exc}"}, status=500)

    result.pop("knowledge", None)
    result["context"]["workspace_id"] = workspace_id
    return web.json_response(result, headers={"Cache-Control": "no-store"})


# ---------------- Training Playbook: Lessons Learned ----------------

def _query_bool(request: web.Request, name: str, default: bool = False) -> bool:
    raw = request.query.get(name)
    if raw is None:
        return default
    return str(raw).strip().casefold() in ("1", "true", "yes", "on")


def _query_int(request: web.Request, name: str, default: int, minimum: int, maximum: int) -> int:
    try:
        return max(minimum, min(maximum, int(request.query.get(name, default))))
    except (TypeError, ValueError):
        return default


def _lesson_error(exc: Exception, action: str) -> web.Response:
    if isinstance(exc, PermissionError):
        return web.json_response({"error": str(exc)}, status=403)
    if isinstance(exc, KeyError):
        message = exc.args[0] if exc.args else "Lesson not found."
        return web.json_response({"error": str(message)}, status=404)
    if isinstance(exc, ValueError):
        return web.json_response({"error": str(exc)}, status=400)
    logger.exception("Lesson %s failed", action)
    return web.json_response({"error": f"Could not {action} the lesson: {exc}"}, status=500)


async def handle_list_lessons(request: web.Request) -> web.Response:
    try:
        result = LESSON_MGR.list(
            get_request_workspace_id(request),
            query=str(request.query.get("q") or ""),
            category=str(request.query.get("category") or ""),
            outcome=str(request.query.get("outcome") or ""),
            model=str(request.query.get("model") or ""),
            architecture=str(request.query.get("architecture") or ""),
            issue=str(request.query.get("issue") or ""),
            tag=str(request.query.get("tag") or ""),
            status=str(request.query.get("status") or ""),
            include_examples=_query_bool(request, "include_examples", True),
            examples_only=_query_bool(request, "examples_only", False),
            include_archived=_query_bool(request, "include_archived", False),
            limit=_query_int(request, "limit", 500, 1, 500),
            offset=_query_int(request, "offset", 0, 0, 100000),
        )
        return web.json_response(result)
    except Exception as exc:
        return _lesson_error(exc, "list")


async def handle_lesson_source(request: web.Request) -> web.Response:
    run_id = str(request.match_info.get("run_id") or "").strip()
    if not run_id:
        return web.json_response({"error": "A run id is required."}, status=400)
    try:
        return web.json_response(LESSON_MGR.source_draft(run_id, get_request_workspace_id(request)))
    except Exception as exc:
        return _lesson_error(exc, "capture source run for")


async def handle_lesson_insights(request: web.Request) -> web.Response:
    try:
        result = LESSON_MGR.insights(
            get_request_workspace_id(request),
            query=str(request.query.get("q") or ""),
            evidence=str(request.query.get("evidence") or ""),
            issue=str(request.query.get("issue") or ""),
            include_examples=_query_bool(request, "include_examples", True),
            include_drafts=_query_bool(request, "include_drafts", False),
            limit=_query_int(request, "limit", 200, 1, 500),
        )
        return web.json_response(result)
    except Exception as exc:
        return _lesson_error(exc, "list insights from")


async def handle_create_lesson(request: web.Request) -> web.Response:
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON"}, status=400)
    if not isinstance(data, dict):
        return web.json_response({"error": "Lesson payload must be a JSON object."}, status=400)
    try:
        created = LESSON_MGR.create(data, get_request_workspace_id(request))
        return web.json_response(created, status=201)
    except Exception as exc:
        return _lesson_error(exc, "create")


async def handle_get_lesson(request: web.Request) -> web.Response:
    try:
        lesson = LESSON_MGR.get_detail(str(request.match_info.get("id")), get_request_workspace_id(request))
        return web.json_response(lesson)
    except Exception as exc:
        return _lesson_error(exc, "read")


async def handle_update_lesson(request: web.Request) -> web.Response:
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON"}, status=400)
    if not isinstance(data, dict):
        return web.json_response({"error": "Lesson payload must be a JSON object."}, status=400)
    try:
        updated = LESSON_MGR.update(
            str(request.match_info.get("id")), data, get_request_workspace_id(request)
        )
        return web.json_response(updated)
    except Exception as exc:
        return _lesson_error(exc, "update")


async def handle_delete_lesson(request: web.Request) -> web.Response:
    try:
        LESSON_MGR.delete(str(request.match_info.get("id")), get_request_workspace_id(request))
        return web.json_response({"success": True})
    except Exception as exc:
        return _lesson_error(exc, "delete")


async def handle_duplicate_lesson(request: web.Request) -> web.Response:
    try:
        duplicate = LESSON_MGR.duplicate(str(request.match_info.get("id")), get_request_workspace_id(request))
        return web.json_response(duplicate, status=201)
    except Exception as exc:
        return _lesson_error(exc, "duplicate")


async def handle_archive_lesson(request: web.Request) -> web.Response:
    try:
        try:
            data = await request.json()
        except Exception:
            data = {}
        archived = bool(data.get("archived", True)) if isinstance(data, dict) else True
        updated = LESSON_MGR.set_archived(
            str(request.match_info.get("id")), get_request_workspace_id(request), archived
        )
        return web.json_response(updated)
    except Exception as exc:
        return _lesson_error(exc, "archive")


async def handle_lesson_revisions(request: web.Request) -> web.Response:
    try:
        revisions = LESSON_MGR.revisions(str(request.match_info.get("id")), get_request_workspace_id(request))
        return web.json_response({"revisions": revisions})
    except Exception as exc:
        return _lesson_error(exc, "read revisions for")


async def handle_export_lesson(request: web.Request) -> web.Response:
    lesson_id = str(request.match_info.get("id"))
    workspace_id = get_request_workspace_id(request)
    fmt = str(request.query.get("format") or "markdown").strip().casefold()
    if fmt not in ("markdown", "md", "json"):
        return web.json_response({"error": "Export format must be markdown or json."}, status=400)
    try:
        lesson = LESSON_MGR.get_detail(lesson_id, workspace_id)
        safe_title = re.sub(r"[^A-Za-z0-9._-]+", "_", str(lesson.get("title") or "lesson")).strip("._")[:80]
        safe_title = safe_title or "lesson"
        if fmt in ("markdown", "md"):
            body = LESSON_MGR.export_markdown(lesson_id, workspace_id)
            filename = f"{safe_title}_{lesson_id}.md"
            content_type = "text/markdown"
        else:
            body = json.dumps(LESSON_MGR.export_json(lesson_id, workspace_id), indent=2, ensure_ascii=False)
            filename = f"{safe_title}_{lesson_id}.json"
            content_type = "application/json"
        headers = {
            "Content-Disposition": f"attachment; filename=\"{filename}\"; filename*=UTF-8''{quote(filename)}",
            "Cache-Control": "no-store",
        }
        return web.Response(text=body, content_type=content_type, headers=headers)
    except Exception as exc:
        return _lesson_error(exc, "export")


async def handle_get_settings(request: web.Request) -> web.Response:
    # Never return a usable webhook URL or bot token to the renderer. The
    # *_configured flags let the UI show presence without holding the secret.
    try:
        settings = DB.get_settings(redact=True)
    except SecretsKeyError as exc:
        return web.json_response(
            {"error": f"Stored credentials cannot be decrypted: {exc}"},
            status=500,
        )
    return web.json_response(settings)


async def handle_save_settings(request: web.Request) -> web.Response:
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON"}, status=400)
    if not isinstance(data, dict):
        return web.json_response({"error": "Settings must be a JSON object"}, status=400)
    if "safe_mode" in data:
        applied, message = PLUGIN_MGR.set_safe_mode(bool(data["safe_mode"]))
        if not applied:
            return web.json_response({"error": message}, status=409)
    try:
        DB.save_settings(data)
        settings = DB.get_settings(redact=True)
    except SecretsKeyError as exc:
        return web.json_response(
            {"error": f"Stored credentials cannot be decrypted: {exc}"},
            status=500,
        )
    return web.json_response({"status": "saved", "settings": settings})


async def handle_scheduler_curve(request: web.Request) -> web.Response:
    """Calculates mathematical schedule curve for visualizer."""
    try:
        data = await request.json()
    except Exception:
        data = {}

    curve = calculate_schedule_curve(
        schedule_type=data.get("schedule_type", "wsd"),
        total_steps=int(data.get("total_steps", 1000)),
        peak_lr=float(data.get("peak_lr", 0.003)),
        min_lr=float(data.get("min_lr", 0.0)),
        warmup_steps=int(data.get("warmup_steps", 200)),
        stable_steps=int(data.get("stable_steps", 600)),
        decay_style=data.get("decay_style", "cosine"),
    )
    return web.json_response(curve)


# ---------------- Datasets & Tokenizer ----------------

async def handle_upload_dataset(request: web.Request) -> web.Response:
    """Handles multipart upload of .txt, .jsonl, .json files."""
    reader = await request.multipart()
    field = await reader.next()
    if not field or not field.filename:
        return web.json_response({"error": "No file field found"}, status=400)

    filename = Path(field.filename).name
    from ..utils.paths import uploads_dir
    temp_dir = uploads_dir() / "temp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    temp_path = temp_dir / f"{uuid.uuid4().hex}{Path(filename).suffix}"

    with open(temp_path, "wb") as f:
        while chunk := await field.read_chunk():
            f.write(chunk)

    from ..data.dataset_progress import DatasetProgress

    job_id = (request.query.get("job_id") or "").strip() or None
    progress = DatasetProgress(job_id, "upload", None, filename) if job_id else None
    try:
        ws_id = get_request_workspace_id(request)
        clean = request.query.get("clean", "1").lower() not in {"0", "false", "no"}
        loop = asyncio.get_running_loop()
        res = await loop.run_in_executor(
            None,
            lambda: DATASET_MGR.import_cleaned_file(
                temp_path,
                name=filename,
                clean=clean,
                options={
                    "quality": request.query.get("quality", "1") != "0",
                    "language": request.query.get("language", "1") != "0",
                    "deduplicate": request.query.get("deduplicate", "1") != "0",
                    "mask_pii": request.query.get("mask_pii", "1") != "0",
                },
                workspace_id=ws_id,
                progress=progress,
            ),
        )
        if progress:
            progress.update("finalizing", 0, None, "Upload complete", force=True)
            progress.complete(res)
        return web.json_response(res)
    except Exception as exc:
        if progress:
            progress.fail(str(exc))
        raise
    finally:
        if temp_path.exists():
            temp_path.unlink()


async def handle_list_datasets(request: web.Request) -> web.Response:
    ws_id = get_request_workspace_id(request)
    datasets = DATASET_MGR.list_all_datasets(workspace_id=ws_id)
    return web.json_response(datasets)


async def handle_get_dataset_stats(request: web.Request) -> web.Response:
    ds_id = request.match_info.get("id")
    ds = DATASET_MGR.get_dataset_details(ds_id, workspace_id=get_request_workspace_id(request))
    if not ds:
        return web.json_response({"error": "Dataset not found"}, status=404)
    return web.json_response(ds)


async def handle_tokenizer_inspect(request: web.Request) -> web.Response:
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON"}, status=400)

    text = data.get("text", "")
    res = DATASET_MGR.inspect_tokenizer_sample(text)
    return web.json_response(res)


async def handle_tokenize_dataset(request: web.Request) -> web.Response:
    ds_id = request.match_info.get("id")
    try:
        data = await request.json()
    except Exception:
        data = {}
    if not ds_id:
        ds_id = data.get("id") or data.get("dataset_id")

    if not ds_id:
        return web.json_response({"error": "No dataset_id provided"}, status=400)

    from ..data.dataset_progress import DatasetProgress

    job_id = str(data.get("job_id") or "").strip() or None
    info = DATASET_MGR.get_dataset_details(str(ds_id))
    name = info.get("name") if info else str(ds_id)
    progress = DatasetProgress(job_id, "tokenize", str(ds_id), name) if job_id else None

    def _on_progress(message: str, pct: float) -> None:
        if progress:
            progress.update(
                "tokenizing",
                current=int(max(0, min(100, pct))),
                total=100,
                message=message,
                force=True,
            )

    try:
        from ..data.custom_loader import CustomDatasetEngine
        engine = CustomDatasetEngine(db=DB)
        train_x, train_y, val_x, val_y = engine.load_dataset(
            ds_id,
            device=torch.device("cpu"),
            progress_callback=_on_progress if progress else None,
        )
        train_tok = int(train_x.numel())
        val_tok = int(val_x.numel()) if val_x is not None else 0
        total_tok = train_tok + val_tok
        result = {
            "success": True,
            "dataset_id": ds_id,
            "cached": True,
            "token_count": total_tok,
            "train_tokens": train_tok,
            "val_tokens": val_tok,
        }
        if progress:
            progress.complete(result)
        return web.json_response(result)
    except Exception as e:
        logger.exception("Failed to tokenize dataset %s: %s", ds_id, e)
        if progress:
            progress.fail(f"Tokenization error: {e}")
        return web.json_response({"error": f"Tokenization error: {e}"}, status=500)


async def handle_format_sft_dataset(request: web.Request) -> web.Response:
    """Converts Alpaca/ShareGPT/ChatML records into canonical masked-SFT JSONL."""
    ds_id = request.match_info.get("id")
    try:
        data = await request.json()
    except Exception:
        data = {}
    if not ds_id:
        ds_id = data.get("dataset_id") or data.get("id")
    if not ds_id:
        return web.json_response({"error": "No dataset_id provided"}, status=400)

    info = DATASET_MGR.get_dataset_details(str(ds_id))
    source = info.get("file_path") if info else None
    if not source or not Path(source).is_file():
        return web.json_response({"error": f"Dataset file not found for {ds_id}"}, status=404)

    template = str(data.get("template") or data.get("chat_template") or "chatml")
    max_records = data.get("max_records")
    try:
        max_records = int(max_records) if max_records not in (None, "") else None
    except (TypeError, ValueError):
        return web.json_response({"error": "max_records must be an integer"}, status=400)

    from ..data.sft_formatter import SFTFormatError, format_dataset
    from ..utils.paths import uploads_dir

    safe_stem = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in Path(source).stem)[:80]
    output = uploads_dir() / "formatted" / f"{safe_stem}_{template}.jsonl"
    try:
        result = format_dataset(source, output, template=template, max_records=max_records)
        if bool(data.get("register", True)):
            registered = DATASET_MGR.register_uploaded_file(
                output,
                name=f"{safe_stem}_{template}_sft",
                workspace_id=get_request_workspace_id(request),
            )
            result["dataset"] = registered
        return web.json_response(result)
    except SFTFormatError as exc:
        return web.json_response({"error": str(exc)}, status=422)
    except Exception as exc:
        logger.exception("SFT formatting failed for %s: %s", ds_id, exc)
        return web.json_response({"error": f"SFT formatting failed: {exc}"}, status=500)


def _resolve_dataset_source(dataset_id: str, workspace_id: str | None = None):
    """Resolve a dataset through SQLite, then through the on-disk workspace scan."""
    info = DATASET_MGR.get_dataset_details(str(dataset_id))
    source = info.get("file_path") if info else None
    if source and Path(source).is_file():
        return info, Path(source)

    # Datasets can be listed by the desktop shell directly from a workspace
    # without a matching SQLite row (legacy/built-in corpora). Fall back to the
    # same filesystem resolver used by the worker.
    try:
        from ..worker.dataset_ops import find_dataset_file

        found = find_dataset_file(str(dataset_id), workspace_id)
    except Exception:
        logger.exception("Could not search filesystem for dataset %s", dataset_id)
        found = None
    return info, found


async def handle_dataset_quality(request: web.Request) -> web.Response:
    """Read-only preflight: quality, PII, duplicates, contamination, fertility."""
    from ..data.quality_audit import audit_dataset_file

    ds_id = request.match_info.get("id")
    try:
        data = await request.json()
    except Exception:
        data = {}
    if not ds_id:
        ds_id = data.get("dataset_id") or data.get("id")
    if not ds_id:
        return web.json_response({"error": "No dataset_id provided"}, status=400)
    workspace_id = get_request_workspace_id(request)
    info, source = _resolve_dataset_source(str(ds_id), workspace_id)
    if not source:
        return web.json_response({"error": f"Dataset file not found for {ds_id}"}, status=404)

    eval_ids = data.get("eval_dataset_ids") or []
    if isinstance(eval_ids, str):
        eval_ids = [eval_ids]
    if not isinstance(eval_ids, list):
        return web.json_response({"error": "eval_dataset_ids must be a list"}, status=400)
    eval_paths = []
    for eval_id in eval_ids[:10]:
        _, eval_source = _resolve_dataset_source(str(eval_id), workspace_id)
        if eval_source:
            eval_paths.append(str(eval_source))
    try:
        max_docs = int(data.get("max_samples", data.get("max_docs", 5000)))
    except (TypeError, ValueError):
        return web.json_response({"error": "max_samples must be an integer"}, status=400)
    try:
        duplicate_threshold = float(data.get("duplicate_threshold", 0.80))
    except (TypeError, ValueError):
        return web.json_response({"error": "duplicate_threshold must be a number"}, status=400)

    from ..data.dataset_progress import DatasetProgress

    job_id = str(data.get("job_id") or "").strip() or None
    name = info.get("name", ds_id) if info else getattr(source, "stem", ds_id)
    progress = DatasetProgress(job_id, "quality", str(ds_id), name) if job_id else None
    try:
        # Auditing is CPU-bound; keep the aiohttp event loop responsive.
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            None,
            lambda: audit_dataset_file(
                source,
                eval_paths=eval_paths,
                tokenizer=DATASET_MGR.tokenizer,
                max_docs=max_docs,
                duplicate_threshold=duplicate_threshold,
                progress=progress,
            ),
        )
        completed = {"success": True, "dataset_id": ds_id, "name": name, **result}
        if progress:
            progress.complete(completed)
        return web.json_response(completed)
    except Exception as exc:
        logger.exception("Dataset quality audit failed for %s", ds_id)
        if progress:
            progress.fail(str(exc))
        return web.json_response({"error": str(exc)}, status=500)


async def handle_curate_dataset(request: web.Request) -> web.Response:
    ds_id = request.match_info.get("id")
    try:
        data = await request.json()
    except Exception:
        data = {}

    if not ds_id:
        ds_id = data.get("id") or data.get("dataset_id")
    if not ds_id:
        return web.json_response({"error": "No dataset_id provided"}, status=400)

    workspace_id = get_request_workspace_id(request)
    _, source = _resolve_dataset_source(str(ds_id), workspace_id)
    if not source:
        return web.json_response({"error": f"Dataset file not found for {ds_id}"}, status=404)

    try:
        score_res = DATASET_MGR.curate_dataset(
            dataset_id=ds_id,
            jaccard_threshold=float(data.get("jaccard_threshold", 0.80)),
            lid_threshold=float(data.get("lid_threshold", 0.80)),
            save_curated=bool(data.get("save_curated", True)),
            max_samples=int(data.get("max_samples")) if data.get("max_samples") else None,
            source_path=source,
        )
        return web.json_response(score_res)
    except Exception as e:
        logger.exception("Dataset curation failed for %s: %s", ds_id, e)
        return web.json_response({"error": str(e)}, status=500)


async def handle_dataset_operation(request: web.Request) -> web.Response:
    """Read persisted progress for a cleaning, tokenization, or audit job."""
    from ..data.dataset_progress import read_job_status

    status = read_job_status(request.match_info.get("job_id"))
    return web.json_response(status or {"status": "unknown"})


async def handle_clean_dataset(request: web.Request) -> web.Response:
    """Clean an existing dataset into a new registered copy."""
    ds_id = request.match_info.get("id")
    try:
        data = await request.json()
    except Exception:
        data = {}
    if not ds_id:
        ds_id = data.get("id") or data.get("dataset_id")
    if not ds_id:
        return web.json_response({"error": "No dataset_id provided"}, status=400)

    workspace_id = get_request_workspace_id(request)
    _, source = _resolve_dataset_source(str(ds_id), workspace_id)
    if not source:
        return web.json_response({"error": f"Dataset file not found for {ds_id}"}, status=404)

    from ..data.dataset_progress import DatasetProgress

    job_id = str(data.get("job_id") or "").strip() or None
    info = DATASET_MGR.get_dataset_details(str(ds_id))
    name = info.get("name") if info else str(source.stem)
    progress = DatasetProgress(job_id, "clean", str(ds_id), name) if job_id else None
    try:
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            None,
            lambda: DATASET_MGR.clean_dataset(
                str(ds_id),
                options=data,
                source_path=source,
                workspace_id=workspace_id,
                progress=progress,
            ),
        )
        if progress:
            progress.complete(result)
        return web.json_response(result)
    except Exception as e:
        logger.exception("Dataset cleaning failed for %s: %s", ds_id, e)
        if progress:
            progress.fail(str(e))
        return web.json_response({"error": str(e)}, status=500)


async def handle_test_notification(request: web.Request) -> web.Response:
    try:
        data = await request.json()
    except Exception:
        data = {}
    from ..notifications.webhook import get_notifier
    stored = DB.get_settings()

    def _value(field: str) -> str | None:
        candidate = data.get(field)
        # Redacted values mean "use the stored credential".
        if not candidate or candidate == "__LLMMAKER_SECRET_SET__":
            return stored.get(field)
        return candidate

    notifier = get_notifier(db=DB)
    res = notifier.test_notification(
        discord_url=_value("discord_webhook_url"),
        discord_mention=data.get("discord_mention") or stored.get("discord_mention"),
        telegram_token=_value("telegram_bot_token"),
        telegram_chat_id=data.get("telegram_chat_id") or stored.get("telegram_chat_id"),
    )
    return web.json_response(res)


# ---------------- Evaluation Lab ----------------

async def handle_attention_map(request: web.Request) -> web.Response:
    """Real attention heatmap for one layer/head of a checkpoint."""
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON"}, status=400)
    prompt = str(data.get("prompt") or "").strip()
    if not prompt:
        return web.json_response({"error": "prompt is required"}, status=400)
    layer = int(data.get("layer", 0))
    head = int(data.get("head", 0))
    max_tokens = max(2, min(512, int(data.get("max_tokens", 128))))
    checkpoint_req = data.get("checkpoint") or data.get("checkpoint_path")
    is_training_active = getattr(WORKER_MGR, "current_state", RunState.IDLE) in (RunState.RUNNING, RunState.STARTING)
    engine = get_inference_engine(force_cpu=is_training_active)
    if checkpoint_req:
        try:
            engine.load_checkpoint_weights(CHECKPOINT_MGR.resolve_checkpoint_path(checkpoint_req))
        except Exception as exc:
            logger.error("Failed to load checkpoint %s for attention map: %s", checkpoint_req, exc)
            return web.json_response({"error": f"Failed to load checkpoint: {exc}"}, status=400)
    try:
        result = engine.attention_map(prompt, layer=layer, head=head, max_tokens=max_tokens)
    except Exception as exc:
        logger.error("Attention map failed: %s", exc)
        return web.json_response({"error": str(exc)}, status=400)
    result["checkpoint"] = str(checkpoint_req) if checkpoint_req else None
    result["device"] = str(engine.device)
    result["gpu_arbitrated"] = is_training_active
    return web.json_response(result)

# ---------------------------------------------------------------------------
# Academy explainer: forward-pass instrumentation for the visual walkthrough.
# Every number the Academy draws comes from one of these handlers, which run a
# real forward pass (see src/networks/explainer.py). Nothing here is mocked.
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# NeuralFoundry Academy — Dedicated GPT-2 Small Runtime
# ---------------------------------------------------------------------------


def _resolve_academy_module(value: Optional[str]) -> str:
    raw = str(value or "classic-transformer").strip().lower()
    if raw in ("modern-decoder", "modern", "smollm2"):
        return "modern-decoder"
    if raw in ("encoder-decoder", "encdec", "t5", "flan-t5"):
        return "encoder-decoder"
    return "classic-transformer"


def _get_academy_runtime(module: str):
    if module == "modern-decoder":
        from ..academy.modern_decoder import get_modern_decoder_runtime

        return get_modern_decoder_runtime()
    if module == "encoder-decoder":
        from ..academy.t5_encdec import get_t5_encdec_runtime

        return get_t5_encdec_runtime()
    from ..academy.gpt2 import get_gpt2_runtime

    return get_gpt2_runtime()


async def handle_explainer_catalog(request: web.Request) -> web.Response:
    """Return the fixed pretrained Academy model configuration and runtime status."""
    module = _resolve_academy_module(request.query.get("module"))
    runtime = _get_academy_runtime(module)
    status = runtime.get_runtime_status()
    cfg = status["config"]
    if module == "modern-decoder":
        tok_name = "SmolLM2 BPE (HuggingFaceTB/SmolLM2-135M)"
        model_label = "Modern Decoder · SmolLM2-135M (RoPE · RMSNorm · GQA · SwiGLU)"
    elif module == "encoder-decoder":
        tok_name = "T5 SentencePiece (google/flan-t5-small)"
        model_label = "Encoder-Decoder · Flan-T5-Small (Bidirectional Enc + Cross-Attn Dec)"
    else:
        tok_name = "GPT-2 BPE (openai-community/gpt2)"
        model_label = "GPT-2 Small (openai-community/gpt2 · Pretrained 124M)"
    return web.json_response({
        "architectures": [],
        "checkpoints": [],
        "tokenizer": {
            "vocab_size": cfg["vocab_size"],
            "bos_token_id": cfg["bos_token_id"],
            "eos_token_id": cfg["eos_token_id"],
            "name": tok_name,
        },
        "default_model": {
            "label": model_label,
            "source": "pretrained",
        },
        "runtime": status,
    })


async def handle_explainer_forward(request: web.Request) -> web.Response:
    """Run one real Academy forward pass instrumented for visualization."""
    from ..academy.gpt2 import (
        AcademyBusyError,
        AcademySuspendedError,
        Gpt2LoadError,
    )

    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON"}, status=400)

    prompt = str(data.get("prompt") or "").strip()
    if not prompt:
        return web.json_response({"error": "prompt is required"}, status=400)

    max_tokens = max(2, min(64, int(data.get("max_tokens", 16) or 16)))
    vector_dims = max(8, min(256, int(data.get("vector_dims", 64) or 64)))
    layer_index = int(data.get("layer_index", 0) or 0)
    head_index = int(data.get("head_index", 0) or 0)
    mode = str(data.get("mode") or "visualization")
    module = _resolve_academy_module(data.get("module") or request.query.get("module"))
    target_prompt = data.get("target_prompt")

    runtime = _get_academy_runtime(module)

    def _run() -> Dict[str, Any]:
        if module == "encoder-decoder":
            return runtime.forward_pass(
                prompt,
                target_prompt=str(target_prompt) if target_prompt is not None else None,
                mode=mode,
                layer_index=layer_index,
                head_index=head_index,
                max_tokens=max_tokens,
                vector_dims=vector_dims,
            )
        return runtime.forward_pass(
            prompt,
            mode=mode,
            layer_index=layer_index,
            head_index=head_index,
            max_tokens=max_tokens,
            vector_dims=vector_dims,
        )

    try:
        loop = asyncio.get_running_loop()
        payload = await loop.run_in_executor(None, _run)
    except AcademySuspendedError as exc:
        return web.json_response({"error": str(exc), "suspended": True}, status=409)
    except AcademyBusyError as exc:
        return web.json_response({"error": str(exc), "busy": True}, status=409)
    except Gpt2LoadError as exc:
        return web.json_response({"error": str(exc)}, status=503)
    except ValueError as exc:
        return web.json_response({"error": str(exc)}, status=400)
    except Exception as exc:
        logger.exception("Academy forward pass failed")
        return web.json_response({"error": str(exc)}, status=500)

    return web.json_response(payload)


async def handle_explainer_vocabulary(request: web.Request) -> web.Response:
    """Decoded Academy tokenizer vocabulary kept on CPU."""
    modern = _resolve_academy_module(request.query.get("module"))
    runtime = _get_academy_runtime(modern)

    try:
        loop = asyncio.get_running_loop()
        tokens = await loop.run_in_executor(None, runtime.get_vocabulary)
        return web.json_response({"tokens": tokens, "totals": len(tokens)})
    except Exception as exc:
        logger.error("Academy vocabulary failed: %s", exc)
        return web.json_response({"error": str(exc)}, status=500)


async def handle_explainer_architecture(request: web.Request) -> web.Response:
    """Return the verified Academy architecture summary."""
    module_param = request.query.get("module")
    if not module_param:
        try:
            body = await request.json()
            if isinstance(body, dict):
                module_param = body.get("module")
        except Exception:
            pass
    modern = _resolve_academy_module(module_param)
    return web.json_response(_get_academy_runtime(modern).get_architecture_summary())


async def handle_academy_gpt2_status(request: web.Request) -> web.Response:
    modern = _resolve_academy_module(request.query.get("module"))
    return web.json_response(_get_academy_runtime(modern).get_runtime_status())


async def handle_academy_gpt2_load(request: web.Request) -> web.Response:
    from ..academy.gpt2 import (
        AcademyBusyError,
        AcademySuspendedError,
        Gpt2LoadError,
    )

    module_param = request.query.get("module")
    if not module_param:
        try:
            body = await request.json()
            if isinstance(body, dict):
                module_param = body.get("module")
        except Exception:
            pass
    modern = _resolve_academy_module(module_param)
    runtime = _get_academy_runtime(modern)

    try:
        loop = asyncio.get_running_loop()
        status = await loop.run_in_executor(None, runtime.load_model)
        return web.json_response(status)
    except AcademySuspendedError as exc:
        return web.json_response({"error": str(exc), "suspended": True}, status=409)
    except AcademyBusyError as exc:
        return web.json_response({"error": str(exc), "busy": True}, status=409)
    except Gpt2LoadError as exc:
        return web.json_response({"error": str(exc)}, status=503)
    except Exception as exc:
        logger.exception("Academy model load failed")
        return web.json_response({"error": str(exc)}, status=500)


async def handle_academy_gpt2_unload(request: web.Request) -> web.Response:
    from ..academy.gpt2 import AcademyBusyError

    module_param = request.query.get("module")
    if not module_param:
        try:
            body = await request.json()
            if isinstance(body, dict):
                module_param = body.get("module")
        except Exception:
            pass
    modern = _resolve_academy_module(module_param)
    runtime = _get_academy_runtime(modern)

    try:
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(None, runtime.unload_model)
        return web.json_response(result)
    except AcademyBusyError as exc:
        return web.json_response({"error": str(exc), "busy": True}, status=409)
    except Exception as exc:
        logger.exception("Academy model unload failed")
        return web.json_response({"error": str(exc)}, status=500)


async def handle_academy_gpt2_generate(request: web.Request) -> web.Response:
    from ..academy.gpt2 import (
        AcademyBusyError,
        AcademySuspendedError,
        Gpt2LoadError,
        get_gpt2_runtime,
    )

    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON"}, status=400)

    prompt = str(data.get("prompt") or "").strip()
    if not prompt:
        return web.json_response({"error": "prompt is required"}, status=400)

    max_new_tokens = max(1, min(128, int(data.get("max_new_tokens", 24) or 24)))
    temperature = float(data.get("temperature", 1.0))
    top_k = int(data["top_k"]) if data.get("top_k") is not None else None
    top_p = float(data["top_p"]) if data.get("top_p") is not None else None

    def _run() -> Dict[str, Any]:
        return get_gpt2_runtime().generate(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )

    try:
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(None, _run)
        return web.json_response(result)
    except AcademySuspendedError as exc:
        return web.json_response({"error": str(exc), "suspended": True}, status=409)
    except AcademyBusyError as exc:
        return web.json_response({"error": str(exc), "busy": True}, status=409)
    except Gpt2LoadError as exc:
        return web.json_response({"error": str(exc)}, status=503)
    except Exception as exc:
        logger.exception("Academy GPT-2 generate failed")
        return web.json_response({"error": str(exc)}, status=500)


async def handle_eval_generate(request: web.Request) -> web.Response:
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON"}, status=400)

    try:
        prompt = data.get("prompt", "")
        chat_mode = bool(data.get("chat_mode", False))
        max_tokens = int(data.get("max_new_tokens", 128))
        temp = float(data.get("temperature", 0.7))
        top_p = float(data.get("top_p", 0.9))
        top_k = int(data.get("top_k", 50))
        rep_pen = float(data.get("repetition_penalty", 1.15))
        raw_ngram = data.get("no_repeat_ngram_size")
        no_repeat_ngram = int(raw_ngram) if raw_ngram is not None else 3
        checkpoint_req = data.get("checkpoint") or data.get("checkpoint_path")
        min_p = float(data.get("min_p", 0.0))
        pres_pen = float(data.get("presence_penalty", 0.0))
        freq_pen = float(data.get("frequency_penalty", 0.0))
        seed = int(data.get("seed")) if data.get("seed") is not None and int(data.get("seed")) >= 0 else None
        stop_seqs = data.get("stop_sequences")
    except (ValueError, TypeError) as e:
        return web.json_response({"error": f"Invalid generation parameter: {e}"}, status=400)

    is_training_active = getattr(WORKER_MGR, "current_state", RunState.IDLE) in (RunState.RUNNING, RunState.STARTING)
    # GPU single-owner arbitration: if training is active on GPU, route inference to CPU
    engine = get_inference_engine(force_cpu=is_training_active)

    loaded_chk_meta = None
    if checkpoint_req:
        try:
            chk_path = CHECKPOINT_MGR.resolve_checkpoint_path(checkpoint_req)
            loaded_chk_meta = engine.load_checkpoint_weights(chk_path)
        except Exception as e:
            logger.error("Failed to load checkpoint %s for inference: %s", checkpoint_req, e)
            return web.json_response({"error": f"Failed to load checkpoint: {e}"}, status=400)

    res = engine.generate(
        prompt=prompt,
        max_new_tokens=max_tokens,
        temperature=temp,
        top_p=top_p,
        top_k=top_k,
        repetition_penalty=rep_pen,
        no_repeat_ngram_size=no_repeat_ngram,
        min_p=min_p,
        presence_penalty=pres_pen,
        frequency_penalty=freq_pen,
        seed=seed,
        stop_sequences=stop_seqs,
        chat_mode=chat_mode,
    )
    res["device"] = str(engine.device)
    res["gpu_arbitrated"] = is_training_active
    res["checkpoint_loaded"] = str(checkpoint_req) if checkpoint_req else None
    if loaded_chk_meta:
        res["checkpoint_step"] = loaded_chk_meta.get("step")
        res["checkpoint_val_loss"] = loaded_chk_meta.get("val_loss")

    return web.json_response(res)


async def handle_eval_stream(request: web.Request) -> web.StreamResponse:
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON"}, status=400)

    prompt = data.get("prompt", "")
    chat_mode = bool(data.get("chat_mode", False))
    max_tokens = int(data.get("max_new_tokens", 128))
    temp = float(data.get("temperature", 0.7))
    top_p = float(data.get("top_p", 0.9))
    top_k = int(data.get("top_k", 50))
    rep_pen = float(data.get("repetition_penalty", 1.15))
    raw_ngram = data.get("no_repeat_ngram_size")
    no_repeat_ngram = int(raw_ngram) if raw_ngram is not None else 3
    checkpoint_req = data.get("checkpoint") or data.get("checkpoint_path")

    is_training_active = getattr(WORKER_MGR, "current_state", RunState.IDLE) in (RunState.RUNNING, RunState.STARTING)
    engine = get_inference_engine(force_cpu=is_training_active)

    if checkpoint_req:
        try:
            chk_path = CHECKPOINT_MGR.resolve_checkpoint_path(checkpoint_req)
            engine.load_checkpoint_weights(chk_path)
        except Exception as e:
            logger.error("Failed to load checkpoint %s for stream inference: %s", checkpoint_req, e)
            return web.json_response({"error": f"Failed to load checkpoint: {e}"}, status=400)

    response = web.StreamResponse(
        status=200,
        reason="OK",
        headers={
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "Access-Control-Allow-Origin": "*",
        },
    )
    await response.prepare(request)

    t0 = time.time()
    tok_count = 0
    try:
        for chunk in engine.stream_generate(
            prompt=prompt,
            max_new_tokens=max_tokens,
            temperature=temp,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=rep_pen,
            no_repeat_ngram_size=no_repeat_ngram,
            chat_mode=chat_mode,
        ):
            tok_count += 1
            payload = json.dumps({"token": chunk, "done": False, "index": tok_count})
            await response.write(f"data: {payload}\n\n".encode("utf-8"))

        dt = time.time() - t0
        tok_per_sec = round(tok_count / max(1e-5, dt), 1)
        final_payload = json.dumps({
            "done": True,
            "tokens_generated": tok_count,
            "generation_time_sec": round(dt, 3),
            "tokens_per_sec": tok_per_sec,
            "device": str(engine.device),
        })
        await response.write(f"data: {final_payload}\n\n".encode("utf-8"))
    except Exception as e:
        logger.error("Streaming generation error: %s", e)
        err_payload = json.dumps({"error": str(e), "done": True})
        await response.write(f"data: {err_payload}\n\n".encode("utf-8"))
    finally:
        await response.write_eof()

    return response


async def handle_eval_compare(request: web.Request) -> web.Response:
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON"}, status=400)

    prompt = data.get("prompt", "")
    paths = data.get("checkpoint_paths", [])
    max_tokens = int(data.get("max_new_tokens", 128))
    temp = float(data.get("temperature", 0.7))
    top_p = float(data.get("top_p", 0.9))
    top_k = int(data.get("top_k", 50))
    rep_pen = float(data.get("repetition_penalty", 1.15))
    raw_ngram = data.get("no_repeat_ngram_size")
    no_repeat_ngram = int(raw_ngram) if raw_ngram is not None else 3
    min_p = float(data.get("min_p", 0.0))
    pres_pen = float(data.get("presence_penalty", 0.0))
    freq_pen = float(data.get("frequency_penalty", 0.0))
    chat_mode = bool(data.get("chat_mode", False))
    seed = int(data.get("seed")) if data.get("seed") is not None and int(data.get("seed")) >= 0 else None
    stop_seqs = data.get("stop_sequences")

    is_training_active = getattr(WORKER_MGR, "current_state", RunState.IDLE) in (RunState.RUNNING, RunState.STARTING)
    engine = get_inference_engine(force_cpu=is_training_active)
    comparison = engine.compare_checkpoints_sequential(
        prompt=prompt,
        checkpoint_paths=paths,
        max_new_tokens=max_tokens,
        temperature=temp,
        top_p=top_p,
        top_k=top_k,
        repetition_penalty=rep_pen,
        no_repeat_ngram_size=no_repeat_ngram,
        min_p=min_p,
        presence_penalty=pres_pen,
        frequency_penalty=freq_pen,
        chat_mode=chat_mode,
        seed=seed,
        stop_sequences=stop_seqs,
    )
    return web.json_response({"prompt": prompt, "results": comparison})


async def handle_eval_benchmark(request: web.Request) -> web.Response:
    is_training_active = getattr(WORKER_MGR, "current_state", RunState.IDLE) in (RunState.RUNNING, RunState.STARTING)
    engine = get_inference_engine(force_cpu=is_training_active)
    results = BENCHMARK_MGR.run_benchmark_suite(engine=engine)
    return web.json_response(results)


async def handle_eval_results(request: web.Request) -> web.Response:
    limit = int(request.query.get("limit", 100))
    res = DB.list_benchmarks(limit=limit)
    return web.json_response(res)


# ---------------- Network Studio & Registry ----------------

async def handle_list_networks(request: web.Request) -> web.Response:
    ws_id = get_request_workspace_id(request)
    networks = NETWORK_REGISTRY.list_networks(workspace_id=ws_id)
    return web.json_response(networks)


async def handle_get_network_templates(request: web.Request) -> web.Response:
    res = []
    for tmpl in ALL_TEMPLATES:
        t = tmpl.copy()
        try:
            stats = ParameterCalculator.calculate(tmpl)
            t["total_params"] = stats.get("total_parameters", 0)
            t["total_parameters"] = stats.get("total_parameters", 0)
            t["trainable_params"] = stats.get("trainable_parameters", 0)
        except Exception:
            pass
        res.append(t)
    return web.json_response(res)


async def handle_get_network(request: web.Request) -> web.Response:
    net_id = request.match_info.get("id")
    net = NETWORK_REGISTRY.get_network(net_id)
    if not net:
        return web.json_response({"error": "Network not found"}, status=404)
    return web.json_response(net)


async def handle_save_network(request: web.Request) -> web.Response:
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON"}, status=400)

    ws_id = get_request_workspace_id(request)
    if "workspace_id" not in data:
        data["workspace_id"] = ws_id

    net_id = data.get("id", f"network_{int(time.time())}")
    try:
        saved = NETWORK_REGISTRY.save_network(net_id, data)
        return web.json_response(saved)
    except ValueError as ve:
        return web.json_response({"error": str(ve)}, status=400)
    except Exception as e:
        logger.exception("Failed to save network %s: %s", net_id, e)
        return web.json_response({"error": f"Failed to save network: {e}"}, status=500)


async def handle_clone_network(request: web.Request) -> web.Response:
    orig_id = request.match_info.get("id")
    try:
        data = await request.json()
    except Exception:
        data = {}
    new_id = data.get("new_id", f"{orig_id}_clone")
    new_name = data.get("new_name", f"Clone of {orig_id}")
    ws = WORKSPACE_MGR.get_active_workspace()
    ws_id = ws.get("id", "default") if ws else "default"
    try:
        cloned = NETWORK_REGISTRY.clone_network(orig_id, new_id, new_name, workspace_id=ws_id)
        if not cloned:
            return web.json_response({"error": "Failed to clone network"}, status=400)
        return web.json_response(cloned)
    except ValueError as ve:
        return web.json_response({"error": str(ve)}, status=400)


async def handle_delete_network(request: web.Request) -> web.Response:
    net_id = request.match_info.get("id")
    if not net_id:
        return web.json_response({"error": "Missing network ID"}, status=400)

    # Check if active training is using this network
    is_training_active = getattr(WORKER_MGR, "current_state", RunState.IDLE) in (RunState.RUNNING, RunState.STARTING)
    if is_training_active:
        curr_payload = getattr(WORKER_MGR, "current_payload", {}) or {}
        if curr_payload.get("network_id") == net_id:
            return web.json_response(
                {"error": f"Cannot delete network '{net_id}': active training run is currently utilizing this architecture."},
                status=409,
            )
        curr_run_id = getattr(WORKER_MGR, "current_run_id", None)
        if curr_run_id:
            run_data = DB.get_run(curr_run_id)
            if run_data:
                cfg = run_data.get("config") or {}
                if cfg.get("network_id") == net_id or cfg.get("arch", {}).get("network_id") == net_id:
                    return web.json_response(
                        {"error": f"Cannot delete network '{net_id}': active training run is currently utilizing this architecture."},
                        status=409,
                    )

    try:
        success = NETWORK_REGISTRY.delete_network(net_id)
        if not success:
            return web.json_response({"error": f"Could not delete network '{net_id}'. General Causal LM baseline is protected or network was not found."}, status=400)
        return web.json_response({"success": True, "id": net_id})
    except ValueError as ve:
        return web.json_response({"error": str(ve)}, status=400)


async def handle_delete_dataset(request: web.Request) -> web.Response:
    dataset_id = request.match_info.get("id")
    if not dataset_id:
        return web.json_response({"error": "Missing dataset ID"}, status=400)

    # 1. Check if active training is utilizing this dataset
    is_training_active = getattr(WORKER_MGR, "current_state", RunState.IDLE) in (RunState.RUNNING, RunState.STARTING)
    if is_training_active:
        curr_payload = getattr(WORKER_MGR, "current_payload", {}) or {}
        if curr_payload.get("dataset_source") == dataset_id or dataset_id in str(curr_payload.get("dataset_source", "")):
            return web.json_response(
                {"error": f"Cannot delete dataset '{dataset_id}': active training run is currently utilizing it."},
                status=409,
            )
        curr_run_id = getattr(WORKER_MGR, "current_run_id", None)
        if curr_run_id:
            run_data = DB.get_run(curr_run_id)
            if run_data and dataset_id in str(run_data.get("dataset_source", "")):
                return web.json_response(
                    {"error": f"Cannot delete dataset '{dataset_id}': active training run is currently utilizing it."},
                    status=409,
                )

    # 2. Safely remove physical files inside managed data/uploads and data/cache
    from ..utils.paths import cache_dir as app_cache_dir, uploads_dir as app_uploads_dir
    uploads_dir = app_uploads_dir().resolve()
    cache_dir = app_cache_dir().resolve()
    deleted_files = []

    import glob as _glob
    safe_dataset_id = _glob.escape(dataset_id)

    for p in uploads_dir.glob(f"*{safe_dataset_id}*"):
        try:
            if p.is_file() and p.resolve().is_relative_to(uploads_dir):
                p.unlink(missing_ok=True)
                deleted_files.append(p.name)
        except Exception as e:
            logger.warning("Could not delete uploaded file %s: %s", p, e)

    for p in cache_dir.glob(f"*{safe_dataset_id}*"):
        try:
            if p.is_file() and p.resolve().is_relative_to(cache_dir):
                p.unlink(missing_ok=True)
                deleted_files.append(p.name)
        except Exception as e:
            logger.warning("Could not delete cache file %s: %s", p, e)

    # 3. Remove DB record and register as deleted in manager
    DATASET_MGR.delete_dataset(dataset_id)
    return web.json_response({"success": True, "id": dataset_id, "deleted_files": deleted_files})


async def handle_list_network_components(request: web.Request) -> web.Response:
    snapshot = catalog_snapshot()
    level = (request.query.get("level") or "").strip().lower()
    category = (request.query.get("category") or "").strip().lower()
    search = (request.query.get("search") or "").strip().lower()
    legacy = (request.query.get("legacy") or "").strip()

    if legacy:
        entry = component_for_legacy_layer_type(legacy)
        if not entry:
            return web.json_response({"error": f"Unknown legacy layer type: {legacy}"}, status=404)
        return web.json_response(entry)

    components = snapshot["components"]
    if level:
        components = [item for item in components if item["level"] == level]
    if category:
        components = [item for item in components if item["category"] == category]
    if search:
        needle = search
        components = [
            item for item in components
            if needle in item["name"].lower()
            or needle in item["description"].lower()
            or any(needle in tag.lower() for tag in item["tags"])
            or needle in item["id"].lower()
        ]
    if level or category or search:
        snapshot["components"] = components
        snapshot["counts"] = {
            "total": len(components),
            "layer": sum(1 for item in components if item["level"] == "layer"),
            "module": sum(1 for item in components if item["level"] == "module"),
            "architecture": sum(1 for item in components if item["level"] == "architecture"),
        }
    return web.json_response(snapshot)


async def handle_get_network_component(request: web.Request) -> web.Response:
    component_id = request.match_info.get("component_id", "")
    try:
        entry = get_component(component_id)
    except KeyError:
        return web.json_response({"error": f"Unknown component: {component_id}"}, status=404)
    return web.json_response(entry)


async def handle_preview_network_component(request: web.Request) -> web.Response:
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON"}, status=400)
    if not isinstance(data, dict):
        return web.json_response({"error": "Expected a JSON object"}, status=400)
    component_id = str(data.get("component_id") or "").strip()
    if not component_id:
        return web.json_response({"error": "component_id is required"}, status=400)
    raw_config = data.get("config")
    if raw_config is not None and not isinstance(raw_config, dict):
        return web.json_response({"error": "config must be an object"}, status=400)
    try:
        entry = get_component(component_id)
    except KeyError:
        return web.json_response({"error": f"Unknown component: {component_id}"}, status=404)

    try:
        config = normalize_config(component_id, raw_config)
    except ValueError as exc:
        return web.json_response({
            "component_id": component_id,
            "valid": False,
            "errors": [str(exc)],
            "parameter_count": 0,
            "parameter_breakdown": {},
        })

    errors = component_config_errors(component_id, config)
    if errors:
        return web.json_response({
            "component_id": component_id,
            "valid": False,
            "errors": errors,
            "normalized_config": config,
            "parameter_count": 0,
            "parameter_breakdown": {},
        })

    try:
        module = build_component(component_id, config)
        parameter_count = sum(p.numel() for p in module.parameters())
        breakdown = module_parameter_breakdown(module)
    except Exception as exc:
        logger.warning("Component preview failed for %s: %s", component_id, exc)
        return web.json_response({
            "component_id": component_id,
            "valid": False,
            "errors": [f"Could not instantiate the PyTorch module: {exc}"],
            "normalized_config": config,
            "parameter_count": 0,
            "parameter_breakdown": {},
        })

    return web.json_response({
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
    })


def _canvas_merged_config(config: Dict[str, Any]) -> tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Merges canvas nodes into an executable config and lists ignored nodes.

    Network Studio posts the drawing (layers/nodes/edges), not the derived
    layers_config. Validating or estimating only the global config made the
    panel describe a homogeneous transformer while the canvas showed something
    else, and it always answered valid: true.
    """
    merged = dict(config or {})
    layers = merged.get("layers")
    unused: List[Dict[str, Any]] = []
    if not isinstance(layers, list) or not layers:
        return merged, unused
    from ..networks.registry import canvas_unused_nodes, layers_config_from_canvas

    n_layers = int(merged.get("n_layers", 0) or 0)
    unused = canvas_unused_nodes(layers, merged.get("edges"), n_layers)
    if not merged.get("layers_config"):
        synthesized = layers_config_from_canvas(layers, merged.get("edges"), n_layers)
        if synthesized:
            merged["layers_config"] = synthesized
    return merged, unused


async def handle_validate_network(request: web.Request) -> web.Response:
    try:
        config = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON"}, status=400)

    config, unused = _canvas_merged_config(config)
    res = ArchitectureValidator.run_preflight_check(config, device="cpu", batch_size=2, seq_len=16)
    errors = list(res.get("errors", []))
    warnings = [
        f"{node.get('component_id') or node.get('node_id')}: {node.get('message')}"
        for node in unused
    ]
    blocks = config.get("layers_config") or []
    if config.get("layers") and not blocks:
        errors.append(
            "No node on the canvas can be executed as a backbone block; the saved model would "
            "fall back to a default transformer instead of the drawing."
        )
    if errors:
        res["valid"] = False
    res["issues"] = errors
    res["warnings"] = warnings
    res["unsupported_nodes"] = unused
    res["deployable_block_count"] = len(blocks)
    return web.json_response(res)
    try:
        config = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON"}, status=400)

    res = ArchitectureValidator.run_preflight_check(config, device="cpu", batch_size=2, seq_len=16)
    errors = res.get("errors", [])
    res["issues"] = errors
    res["warnings"] = []
    return web.json_response(res)


async def handle_estimate_network(request: web.Request) -> web.Response:
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON"}, status=400)

    try:
        config = data.get("config", data)
        config, unused = _canvas_merged_config(config)
        bs = int(data.get("micro_batch_size", 4) or 4)
        sl = int(data.get("seq_len", 256) or 256)
        dt = data.get("dtype", "bfloat16")
        opt = data.get("optimizer", "muon_adamw")
        gc = bool(data.get("gradient_checkpointing", False))

        params = ParameterCalculator.calculate(config)
        params["total_params"] = params.get("total_parameters", 0)
        params["trainable_params"] = params.get("trainable_parameters", 0)
        mem = MemoryEstimator.estimate(
            config=config,
            micro_batch_size=bs,
            seq_len=sl,
            dtype=dt,
            optimizer=opt,
            gradient_checkpointing=gc,
        )
        return web.json_response({
            "parameters": params,
            "memory": mem,
            "unsupported_nodes": unused,
            "deployable_block_count": len(config.get("layers_config") or []),
        })
    except Exception as e:
        logger.warning("Error in handle_estimate_network: %s", e)
        return web.json_response({
            "parameters": {"total_params": 0, "trainable_params": 0, "error": str(e)},
            "memory": {"error": str(e), "total_training_vram_gb": 0.0}
        })


async def handle_budget_recommend(request: web.Request) -> web.Response:
    try:
        data = await request.json()
    except Exception:
        data = {}

    raw_target = data.get("target_params", data.get("target_parameters", 15_000_000))
    try:
        target = ArchitectureSearch.parse_target(raw_target)
    except ArchitectureSearchError as exc:
        return web.json_response({"error": str(exc)}, status=400)

    architecture = data.get("architecture")
    if not isinstance(architecture, dict):
        architecture = data.get("config") if isinstance(data.get("config"), dict) else {}

    attention_type = data.get("attention_type")
    preferred_head_dim = data.get("preferred_head_dim")
    max_layers = data.get("max_layers")
    tie_word_embeddings = data.get("tie_word_embeddings")

    def _optional_number(raw: Any) -> Optional[float]:
        if raw is None or raw == "":
            return None
        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError):
            return None
        return value if value > 0 and math.isfinite(value) else None

    def _optional_int(raw: Any, default: int) -> int:
        try:
            return int(raw)
        except (TypeError, ValueError, OverflowError):
            return default

    tolerance = 0.02
    raw_tolerance = data.get("tolerance")
    if raw_tolerance is not None and raw_tolerance != "":
        try:
            tolerance = float(raw_tolerance)
        except (TypeError, ValueError, OverflowError):
            return web.json_response(
                {"error": "tolerance must be a number between 0 and 0.25."},
                status=400,
            )
        if not 0.0 <= tolerance <= 0.25:
            return web.json_response(
                {"error": "tolerance must be between 0 (exact match) and 0.25 (25%)."},
                status=400,
            )

    try:
        rec = BudgetAssistant.recommend(
            target,
            vocab_size=data.get("vocab_size"),
            architecture=architecture,
            attention_type=attention_type,
            preferred_head_dim=preferred_head_dim,
            max_layers=max_layers,
            tie_word_embeddings=tie_word_embeddings,
            tolerance=tolerance,
            hardware_total_vram_gb=_optional_number(
                data.get("hardware_total_vram_gb", data.get("vram_gb"))
            ),
            micro_batch_size=max(
                1, min(4096, _optional_int(data.get("micro_batch_size"), 4))
            ),
            seq_len=max(1, min(131_072, _optional_int(data.get("seq_len"), 2048))),
            dtype=str(data.get("dtype") or "bfloat16"),
            optimizer=str(data.get("optimizer") or "muon_adamw"),
        )
    except Exception as e:
        logger.warning("Budget recommendation failed: %s", e)
        return web.json_response({"error": str(e)}, status=400)
    return web.json_response(rec)

async def handle_custom_modules(request: web.Request) -> web.Response:
    CUSTOM_MODULE_REG.reload()
    mods = CUSTOM_MODULE_REG.list_modules()
    return web.json_response(mods)


# ---------------- Legacy Compatibility Routes ----------------

async def handle_get_state(request: web.Request) -> web.Response:
    """Legacy state snapshot handler."""
    last_pt = STATE.metrics_history[-1] if STATE.metrics_history else None
    return web.json_response({
        "status": {
            "is_training": WORKER_MGR.current_state == RunState.RUNNING,
            "is_paused": WORKER_MGR.current_state == RunState.PAUSED,
            "current_step": WORKER_MGR.latest_metrics.get("step", 0),
            "total_tokens_processed": WORKER_MGR.latest_metrics.get("tokens", 0),
            "current_stage": "General Causal LM Studio v2",
            "active_device": "cuda" if HW_MONITOR.read_telemetry().cuda_available else "cpu",
        },
        "latest_metric": WORKER_MGR.latest_metrics,
        "overfitting": {
            "status": "HEALTHY",
            "best_val": None,
            "best_step": None,
            "counter": 0,
            "patience": 5,
        }
    })


async def handle_get_config(request: web.Request) -> web.Response:
    return web.json_response(STATE.get_full_config())


async def handle_post_config(request: web.Request) -> web.Response:
    try:
        data = await request.json()
        section = data.get("section")
        updates = data.get("updates", {})
        if section and updates:
            return web.json_response(STATE.update_config_section(section, updates))
    except Exception:
        pass
    return web.json_response(STATE.get_full_config())


async def handle_calculate_params(request: web.Request) -> web.Response:
    q = request.query
    stats = calculate_analytical_parameters(
        vocab_size=int(q.get("vocab_size", 12288)),
        d_model=int(q.get("d_model", 512)),
        n_layers=int(q.get("n_layers", 16)),
        n_q=int(q.get("n_q", 8)),
        n_kv=int(q.get("n_kv", 2)),
        d_ff=int(q.get("d_ff", 1280)),
        kernel_size=int(q.get("kernel_size", 4)),
        tie_word_embeddings=q.get("tied", "true").lower() == "true",
    )
    return web.json_response(stats)


async def handle_get_dataset_info(request: web.Request) -> web.Response:
    from ..data.custom_loader import CustomDatasetEngine
    src = STATE.dataset_source
    engine = CustomDatasetEngine()
    resolved = engine.resolve_dataset_path(src)
    p = resolved if resolved is not None else Path(engine.KNOWN_DATASETS.get(src, src))
    exists = p.exists()
    sub_tag = "_full"
    cache_bin = engine.cache_dir / f"{p.stem}{sub_tag}_tokens.bin"
    cache_file = engine.cache_dir / f"{p.stem}{sub_tag}_tokens.pt"
    is_cached = cache_bin.exists() or cache_file.exists()
    target_cache = cache_bin if cache_bin.exists() else cache_file
    cache_size_mb = round(target_cache.stat().st_size / (1024 * 1024), 2) if is_cached else 0
    return web.json_response({
        "name": p.name if exists else src,
        "exists": exists,
        "path": str(p.resolve()) if exists else str(p),
        "size_mb": round(p.stat().st_size / (1024 * 1024), 2) if exists else 0,
        "chars": p.stat().st_size if exists else 0,
        "cached": is_cached,
        "cache_filename": target_cache.name if is_cached else "None",
        "cache_size_mb": cache_size_mb,
        "preview": "Pre-tokenized dataset cache ready" if is_cached else ("Dataset ready" if exists else "File not found"),
        "total_tokens": 48419639 if is_cached else STATE.dataset_total_tokens,
        "train_tokens": 48419639 if is_cached else STATE.dataset_train_tokens,
        "val_tokens": 2548402 if is_cached else STATE.dataset_val_tokens,
    })


async def handle_action(request: web.Request) -> web.Response:
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON"}, status=400)

    action = data.get("action")
    if action == "start_run":
        WORKER_MGR.start_run(data)
        return web.json_response({"status": "started"})
    elif action in ("pause", "toggle_pause"):
        WORKER_MGR.pause_run()
        return web.json_response({"status": "paused"})
    elif action == "resume":
        WORKER_MGR.resume_run()
        return web.json_response({"status": "resumed"})
    elif action == "stop":
        WORKER_MGR.stop_run()
        return web.json_response({"status": "stopped"})
    elif action == "manual_checkpoint":
        WORKER_MGR.request_checkpoint()
        return web.json_response({"status": "checkpoint_requested"})
    elif action == "trigger_val":
        WORKER_MGR.trigger_validation()
        return web.json_response({"status": "validation_triggered"})
    elif action == "set_lr_multiplier":
        mult = float(data.get("multiplier", 1.0))
        WORKER_MGR.set_lr_multiplier(mult)
        return web.json_response({"lr_multiplier": mult})
    elif action == "chat_message":
        msg = data.get("message", "")
        engine = get_inference_engine()
        res = engine.generate(prompt=msg, max_new_tokens=64)
        return web.json_response({"reply": res["generated_text"]})
    return web.json_response({"error": f"Unknown action: {action}"}, status=400)


# ---------------- Workspaces & Product Generalization ----------------

async def handle_list_workspaces(request: web.Request) -> web.Response:
    return web.json_response(WORKSPACE_MGR.list_workspaces())


async def handle_create_workspace(request: web.Request) -> web.Response:
    try:
        data = await request.json()
        name = data.get("name")
        if not name:
            return web.json_response({"error": "Workspace name is required"}, status=400)
        ws = WORKSPACE_MGR.create_workspace(
            name=name,
            workspace_id=data.get("id"),
            description=data.get("description", ""),
            config=data.get("config", {}),
        )
        return web.json_response(ws)
    except Exception as e:
        return web.json_response({"error": str(e)}, status=400)


async def handle_get_active_workspace(request: web.Request) -> web.Response:
    return web.json_response(WORKSPACE_MGR.get_active_workspace())


async def handle_set_active_workspace(request: web.Request) -> web.Response:
    try:
        data = await request.json()
        ws_id = data.get("workspace_id") or data.get("id")
        if not ws_id:
            return web.json_response({"error": "workspace_id is required"}, status=400)
        success = WORKSPACE_MGR.set_active_workspace(ws_id)
        if not success:
            return web.json_response({"error": f"Workspace '{ws_id}' not found"}, status=404)
        return web.json_response({"success": True, "active_workspace": WORKSPACE_MGR.get_active_workspace()})
    except Exception as e:
        return web.json_response({"error": str(e)}, status=400)


async def handle_update_workspace(request: web.Request) -> web.Response:
    ws_id = request.match_info["id"]
    try:
        data = await request.json()
        res = WORKSPACE_MGR.update_workspace(
            workspace_id=ws_id,
            name=data.get("name"),
            description=data.get("description"),
            config=data.get("config"),
        )
        if not res:
            return web.json_response({"error": f"Workspace '{ws_id}' not found"}, status=404)
        return web.json_response(res)
    except Exception as e:
        return web.json_response({"error": str(e)}, status=400)


async def handle_delete_workspace(request: web.Request) -> web.Response:
    ws_id = request.match_info["id"]
    if ws_id == "default":
        return web.json_response({"error": "Cannot delete default workspace"}, status=400)
    success = WORKSPACE_MGR.delete_workspace(ws_id, delete_files=True)
    return web.json_response({"success": success})


async def handle_export_workspace(request: web.Request) -> web.Response:
    ws_id = request.match_info["id"]
    from ..workspace.archive import WorkspaceArchive, WorkspaceArchiveError

    try:
        path, filename = WorkspaceArchive(DB).export(ws_id)
    except WorkspaceArchiveError as e:
        return web.json_response({"error": str(e)}, status=400)
    except Exception as e:
        logger.exception("Workspace export failed")
        return web.json_response({"error": str(e)}, status=500)

    response = web.StreamResponse(
        headers={
            "Content-Type": "application/zip",
            "Content-Disposition": f'attachment; filename="{filename}"',
        }
    )
    await response.prepare(request)
    try:
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                await response.write(chunk)
        await response.write_eof()
    finally:
        path.unlink(missing_ok=True)
    return response


async def _receive_upload(request: web.Request, destination: Path) -> None:
    """Streams a multipart or raw upload to disk without buffering it in RAM."""
    limit = 4 * 1024 * 1024 * 1024
    written = 0
    if request.content_type.startswith("multipart/"):
        reader = await request.multipart()
        field = await reader.next()
        while field is not None and field.name != "file":
            field = await reader.next()
        if field is None:
            raise ValueError("Multipart upload needs a 'file' field.")
        source = field
    else:
        source = request.content

    with open(destination, "wb") as out:
        while True:
            chunk = await source.read_chunk(1024 * 1024) if hasattr(source, "read_chunk") else await source.read(1024 * 1024)
            if not chunk:
                break
            written += len(chunk)
            if written > limit:
                raise ValueError("Upload exceeds the 4 GiB limit.")
            out.write(chunk)


async def handle_import_workspace(request: web.Request) -> web.Response:
    from ..workspace.archive import WorkspaceArchive, WorkspaceArchiveError

    from ..utils.paths import uploads_dir as app_uploads_dir
    upload_dir = app_uploads_dir()
    upload_dir.mkdir(parents=True, exist_ok=True)
    temp = tempfile.NamedTemporaryFile(prefix="workspace_import_", suffix=".zip", dir=upload_dir, delete=False)
    temp_path = Path(temp.name)
    temp.close()
    try:
        await _receive_upload(request, temp_path)
        result = WorkspaceArchive(DB).import_archive(temp_path)
        return web.json_response(result)
    except (ValueError, WorkspaceArchiveError) as e:
        return web.json_response({"error": str(e)}, status=400)
    except Exception as e:
        logger.exception("Workspace import failed")
        return web.json_response({"error": str(e)}, status=500)
    finally:
        temp_path.unlink(missing_ok=True)


# ---------------- Hardware Profiles ----------------

async def handle_set_hardware_profile(request: web.Request) -> web.Response:
    try:
        data = await request.json()
        mode = data.get("mode", "balanced")
        HW_MONITOR.default_profile_mode = mode
        DB.save_settings({"hardware_profile_mode": mode})
        telem = HW_MONITOR.read_telemetry()
        return web.json_response({
            "success": True,
            "active_mode": mode,
            "hardware_profile": telem.hardware_profile,
        })
    except Exception as e:
        return web.json_response({"error": str(e)}, status=400)


# ---------------- Training Tasks ----------------

async def handle_list_tasks(request: web.Request) -> web.Response:
    return web.json_response(TaskRegistry.list_tasks())


# ---------------- Plugins ----------------

async def handle_list_plugins(request: web.Request) -> web.Response:
    return web.json_response(PLUGIN_MGR.discover_plugins())


async def handle_toggle_plugin(request: web.Request) -> web.Response:
    plugin_id = request.match_info["id"]
    try:
        data = await request.json()
        enabled = bool(data.get("enabled", True))
        success, msg = PLUGIN_MGR.set_plugin_enabled(plugin_id, enabled)
        if not success:
            return web.json_response({"error": msg}, status=400)
        return web.json_response({"success": True, "message": msg, "plugins": PLUGIN_MGR.discover_plugins()})
    except Exception as e:
        return web.json_response({"error": str(e)}, status=400)


# ---------------- Evaluation Suites ----------------

async def handle_list_eval_suites(request: web.Request) -> web.Response:
    categories = BENCHMARK_MGR.get_categories()
    from dataclasses import asdict
    items = [asdict(it) for it in BENCHMARK_MGR.items.values()]
    return web.json_response({
        "categories": categories,
        "items": items,
        "total_items": len(items),
    })


async def handle_create_eval_suite(request: web.Request) -> web.Response:
    try:
        data = await request.json()
        from dataclasses import asdict
        item = BenchmarkItem(
            id=data.get("id", f"custom_{int(time.time())}"),
            category=data.get("category", "custom_persona"),
            prompt=data["prompt"],
            expected_keywords=data.get("expected_keywords", []),
            forbidden_keywords=data.get("forbidden_keywords", []),
            reference_answer=data.get("reference_answer"),
            compliance_rule=data.get("compliance_rule"),
        )
        BENCHMARK_MGR.add_custom_item(item)
        return web.json_response({"success": True, "item": asdict(item)})
    except Exception as e:
        return web.json_response({"error": str(e)}, status=400)


# ---------------- Open-Weights Foundation Models & Multi-GPU ----------------

async def handle_get_foundation_presets(request: web.Request) -> web.Response:
    from ..networks.foundation_loader import FoundationModelManager
    presets = FoundationModelManager().list_presets()
    return web.json_response(presets)


async def handle_import_hf_model(request: web.Request) -> web.Response:
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON body"}, status=400)

    repo_id = data.get("repo_id") or data.get("hf_repo_id")
    if not repo_id:
        return web.json_response({"error": "Missing 'repo_id' field (e.g. 'Qwen/Qwen2.5-0.5B-Instruct')"}, status=400)

    custom_name = data.get("custom_name") or data.get("model_name")
    hf_token = data.get("hf_token")
    allow_remote_code = bool(data.get("allow_remote_code", False))
    ws_id = get_request_workspace_id(request)

    try:
        from ..networks.foundation_loader import FoundationModelManager
        net_cfg = FoundationModelManager().import_to_registry(
            repo_id=repo_id,
            custom_name=custom_name,
            workspace_id=ws_id,
            hf_token=hf_token,
            allow_remote_code=allow_remote_code,
        )
        return web.json_response({"success": True, "network": net_cfg})
    except Exception as e:
        logger.error("Failed importing HF model %s: %s", repo_id, e)
        return web.json_response({"error": str(e)}, status=500)


async def handle_get_compute_topology(request: web.Request) -> web.Response:
    from ..training.distributed import detect_available_compute
    topology = detect_available_compute()
    return web.json_response(topology)


async def handle_v1_models(request: web.Request) -> web.Response:
    ws_id = get_request_workspace_id(request)
    networks = NETWORK_REGISTRY.list_networks(workspace_id=ws_id)
    models_list = []
    for n in networks:
        models_list.append({
            "id": n.get("id"),
            "object": "model",
            "created": int(time.time()),
            "owned_by": "cataai-user",
            "permission": [],
            "root": n.get("id"),
        })
    return web.json_response({"object": "list", "data": models_list})


async def handle_v1_chat_completions(request: web.Request) -> web.Response:
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": {"message": "Invalid JSON payload", "type": "invalid_request_error"}}, status=400)

    model_name = data.get("model", "cataai")
    messages = data.get("messages", [])
    stream = bool(data.get("stream", False))
    temperature = float(data.get("temperature", 0.7))
    max_tokens = int(data.get("max_tokens", 256))

    from ..tokenizer.chat_template import ChatTemplateRenderer
    # SFT and the evaluation tab use the native General Causal LM markers. Rendering
    # ChatML here tokenizes <|im_start|> as plain characters and derails the model.
    renderer = ChatTemplateRenderer("general_causal")
    formatted_prompt = renderer.render(messages, add_generation_prompt=True)

    request_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"

    if stream:
        response = web.StreamResponse(
            status=200,
            reason="OK",
            headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache", "Connection": "keep-alive"},
        )
        await response.prepare(request)

        from ..infer.serving import SERVING_ENGINE, build_chat_completion_chunk
        for chunk in SERVING_ENGINE.generate_stream(formatted_prompt, max_tokens=max_tokens, temperature=temperature):
            sse_str = build_chat_completion_chunk(request_id, model_name, chunk)
            await response.write(sse_str.encode("utf-8"))
            await asyncio.sleep(0.005)

        end_chunk = build_chat_completion_chunk(request_id, model_name, "", finish_reason="stop")
        await response.write(end_chunk.encode("utf-8"))
        await response.write(b"data: [DONE]\n\n")
        return response
    else:
        from ..infer.serving import SERVING_ENGINE, build_full_chat_completion
        collected = []
        for chunk in SERVING_ENGINE.generate_stream(formatted_prompt, max_tokens=max_tokens, temperature=temperature):
            collected.append(chunk)
        full_content = "".join(collected)
        full_res = build_full_chat_completion(request_id, model_name, full_content)
        return web.json_response(full_res)


async def handle_list_models(request: web.Request) -> web.Response:
    """Lists saved local model packages (metadata.json + weight files)."""
    items: List[Dict[str, Any]] = []
    try:
        for folder in models_dir().iterdir():
            if not folder.is_dir() or folder.name.startswith("."):
                continue
            metadata: Dict[str, Any] = {}
            meta_path = folder / "metadata.json"
            if meta_path.is_file():
                try:
                    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
                except Exception:
                    metadata = {}
            files = []
            for path in sorted(folder.iterdir()):
                if path.is_file() and path.suffix in (".pt", ".gguf", ".safetensors"):
                    files.append({
                        "name": path.name,
                        "bytes": path.stat().st_size,
                        "has_sha256": path.with_suffix(path.suffix + ".sha256").is_file(),
                    })
            items.append({
                "id": folder.name,
                "name": metadata.get("custom_name") or metadata.get("name") or folder.name,
                "saved_at": metadata.get("saved_at"),
                "step": metadata.get("step"),
                "val_loss": metadata.get("val_loss"),
                "total_parameters": metadata.get("total_parameters"),
                "files": files,
                "metadata": metadata,
            })
    except OSError as exc:
        return web.json_response({"error": str(exc)}, status=500)
    items.sort(key=lambda item: item.get("saved_at") or 0, reverse=True)
    return web.json_response({"models": items, "total": len(items)})


async def handle_export_ollama(request: web.Request) -> web.Response:
    return web.json_response(
        {
            "error": (
                "Ollama cannot load a General Causal LM checkpoint: the LocalConv depthwise convolutions "
                "are not representable in stock llama.cpp. Use /export_gguf for a lossless "
                "custom-architecture GGUF, or export safetensors for PyTorch inference."
            )
        },
        status=400,
    )


async def handle_export_gguf(request: web.Request) -> web.Response:
    """Exports a llama-compatible or lossless custom-layout GGUF with a manifest."""
    from ..infer.gguf_export import GGUFUnsupportedError
    from ..worker.model_ops import export_saved_model_gguf

    model_id = request.match_info.get("id") or "model"
    quant = str(request.query.get("quant", "Q8_0")).upper()
    requested_arch = str(request.query.get("arch", "auto")).lower()
    try:
        loop = asyncio.get_running_loop()
        manifest = await loop.run_in_executor(
            None,
            lambda: export_saved_model_gguf(
                model_id,
                quant=quant,
                arch=requested_arch,
            ),
        )
        return web.json_response({"success": True, **manifest})
    except FileNotFoundError:
        return web.json_response({"error": f"No saved model package found for {model_id}"}, status=404)
    except GGUFUnsupportedError as exc:
        return web.json_response({"error": str(exc)}, status=400)
    except Exception as exc:
        logger.exception("GGUF export failed for %s", model_id)
        return web.json_response({"error": str(exc)}, status=500)


# ---------------- WebSocket ----------------

async def handle_websocket(request: web.Request) -> web.WebSocketResponse:
    origin = request.headers.get("Origin", "")
    if origin and not _is_local_origin(origin):
        # Browsers always send Origin on WebSocket handshakes; refuse remote pages
        # instead of streaming live training state to an arbitrary site.
        raise web.HTTPForbidden(text="Cross-origin WebSocket rejected")
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    CONNECTED_CLIENTS.add(ws)

    # Send initial status
    try:
        await ws.send_str(json.dumps({
            "event_type": "STATE_CHANGED",
            "payload": {
                "new_state": WORKER_MGR.current_state.value,
                "run_id": WORKER_MGR.current_run_id,
            }
        }))
    except Exception:
        pass

    try:
        async for msg in ws:
            if msg.type == WSMsgType.TEXT:
                pass
            elif msg.type == WSMsgType.ERROR:
                logger.error("WebSocket error: %s", ws.exception())
    finally:
        CONNECTED_CLIENTS.discard(ws)

    return ws


async def handle_get_logs(request: web.Request) -> web.Response:
    try:
        limit = max(1, min(20000, int(request.query.get("limit", 2000))))
    except (ValueError, TypeError):
        return web.json_response({"error": "Invalid limit parameter"}, status=400)
    raw_lines = []
    for log_path in ["tauri_debug.prev.log", "tauri_debug.log"]:
        if os.path.exists(log_path):
            try:
                with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            raw_lines.append(line)
            except Exception:
                pass

    start_idx = max(0, len(raw_lines) - limit)
    entries = []
    for i, line in enumerate(raw_lines[start_idx:]):
        lower = line.lower()
        if "error" in lower or "traceback" in lower or "exception" in lower or "runtimeerror" in lower or "failed" in lower:
            lvl = "ERROR"
        elif "warn" in lower or "rejected" in lower:
            lvl = "WARN"
        elif "debug" in lower:
            lvl = "DEBUG"
        else:
            lvl = "INFO"

        if "[python stderr]" in lower or "[python stdout]" in lower or "worker" in lower or "pytorch" in lower or "cuda" in lower:
            src = "WORKER"
        elif "database" in lower or "sqlite" in lower:
            src = "DATABASE"
        elif "hardware" in lower or "system" in lower:
            src = "SYSTEM"
        else:
            src = "TAURI"

        ts = ""
        import re
        m = re.search(r'\[(20\d{2}-\d{2}-\d{2}[^\]]*)\]', line)
        if m:
            ts = m.group(1)

        msg = line
        for prefix in ["[PYTHON STDERR] ", "[PYTHON STDOUT] ", "[TRACE] "]:
            if prefix in msg:
                msg = msg.split(prefix, 1)[1]

        entries.append({
            "id": start_idx + i + 1,
            "timestamp": ts,
            "level": lvl,
            "source": src,
            "message": msg.strip(),
            "raw": line,
        })

    # Browser mode has no tauri_debug.log to mirror worker stderr into. Merge
    # the in-process Python ring so tracebacks from the training worker appear.
    entries.extend(dict(record) for record in list(_DASHBOARD_LOG_RING.records)[-limit:])
    entries = entries[-limit:]
    for index, entry in enumerate(entries, start=1):
        entry["id"] = index
    return web.json_response(entries)


async def handle_clear_logs(request: web.Request) -> web.Response:
    if os.path.exists("tauri_debug.prev.log"):
        try:
            os.remove("tauri_debug.prev.log")
        except Exception:
            pass
    try:
        with open("tauri_debug.log", "w", encoding="utf-8") as f:
            f.write("[TRACE] Logs cleared by user\n")
    except Exception:
        pass
    _DASHBOARD_LOG_RING.records.clear()
    return web.json_response({"success": True})


LOCAL_HOSTNAMES = {"localhost", "127.0.0.1", "::1"}
LOCAL_ORIGIN_RE = re.compile(r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$")


def _hostname_only(value: str) -> str:
    """Extracts a lowercase hostname from a Host or Origin header value."""
    host = (value or "").strip().lower()
    if "://" in host:
        host = host.split("://", 1)[1]
    host = host.split("/", 1)[0]
    if "@" in host:
        host = host.rsplit("@", 1)[1]
    if host.startswith("["):
        return host.split("]", 1)[0].lstrip("[")
    return host.rsplit(":", 1)[0]


def _allowed_hostnames() -> set[str]:
    extra = os.environ.get("LLMMAKER_ALLOWED_HOSTS", "")
    return LOCAL_HOSTNAMES | {part.strip().lower() for part in extra.split(",") if part.strip()}


def _is_local_origin(origin: str) -> bool:
    # An absent Origin means a same-origin/non-CORS request (no CORS headers are
    # needed); "null" is what sandboxed iframes and data: pages send and must
    # never be treated as local, otherwise any site could read this API.
    if not origin or origin.strip().lower() == "null":
        return False
    return bool(LOCAL_ORIGIN_RE.match(origin.strip().lower()))


@web.middleware
async def cors_middleware(request: web.Request, handler):
    # The desktop app talks to Rust over IPC, so HTTP is only used by local browser
    # sessions. Reflecting '*' let any website read this API (settings contain the
    # Discord webhook URL) and issue destructive requests against 127.0.0.1.
    if _hostname_only(request.host or "") not in _allowed_hostnames():
        return web.json_response(
            {"error": "Host not allowed. Set LLMMAKER_ALLOWED_HOSTS to permit remote access."},
            status=403,
        )

    origin = request.headers.get("Origin", "")
    origin_allowed = _is_local_origin(origin)
    if origin and not origin_allowed and request.method not in ("GET", "HEAD", "OPTIONS"):
        return web.json_response({"error": "Cross-origin request rejected"}, status=403)

    if request.method == "OPTIONS":
        response = web.Response(status=200)
    else:
        try:
            response = await handler(request)
        except web.HTTPException as ex:
            response = ex

    response.headers["Vary"] = "Origin"
    if origin_allowed:
        response.headers["Access-Control-Allow-Origin"] = origin or "*"
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, DELETE, OPTIONS, PATCH"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization, X-Requested-With"
    return response


# ---------------- Local AI Agent ----------------

def _get_agent_orchestrator():
    from ..agent.orchestrator import AgentOrchestrator
    from ..agent.runtime import get_agent_runtime

    rt = get_agent_runtime(db=DB)
    return rt, AgentOrchestrator(db=DB, runtime=rt, worker_mgr=WORKER_MGR)


async def handle_agent_status(request: web.Request) -> web.Response:
    rt, _ = _get_agent_orchestrator()
    status = await asyncio.to_thread(rt.get_status)
    return web.json_response(status)


async def handle_agent_settings(request: web.Request) -> web.Response:
    try:
        payload = await request.json()
        rt, _ = _get_agent_orchestrator()
        saved = await asyncio.to_thread(rt.save_settings, payload)
        return web.json_response({"settings": saved, "status": rt.get_status()})
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=400)


async def handle_agent_download_start(request: web.Request) -> web.Response:
    try:
        payload = await request.json() if request.can_read_body else {}
    except Exception:
        payload = {}
    rt, _ = _get_agent_orchestrator()
    prog = rt.downloader.start_download(model_id=(payload or {}).get("model_id"))
    return web.json_response(prog)


async def handle_agent_download_cancel(request: web.Request) -> web.Response:
    rt, _ = _get_agent_orchestrator()
    rt.downloader.cancel()
    return web.json_response(rt.downloader.get_progress())


async def handle_agent_load(request: web.Request) -> web.Response:
    try:
        payload = await request.json() if request.can_read_body else {}
    except Exception:
        payload = {}
    try:
        rt, _ = _get_agent_orchestrator()
        status = await asyncio.to_thread(rt.load, (payload or {}).get("model_id"))
        return web.json_response(status)
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=409)


async def handle_agent_unload(request: web.Request) -> web.Response:
    rt, _ = _get_agent_orchestrator()
    status = await asyncio.to_thread(rt.unload)
    return web.json_response(status)


async def handle_agent_list_threads(request: web.Request) -> web.Response:
    ws_id = request.query.get("workspace_id") or WORKSPACE_MGR.get_active_workspace_id()
    _, orch = _get_agent_orchestrator()
    return web.json_response({"threads": orch.store.list_threads(ws_id)})


async def handle_agent_create_thread(request: web.Request) -> web.Response:
    try:
        payload = await request.json() if request.can_read_body else {}
    except Exception:
        payload = {}
    ws_id = str((payload or {}).get("workspace_id") or WORKSPACE_MGR.get_active_workspace_id())
    title = str((payload or {}).get("title") or "New conversation")
    _, orch = _get_agent_orchestrator()
    return web.json_response({"thread": orch.store.create_thread(ws_id, title)})


async def handle_agent_get_messages(request: web.Request) -> web.Response:
    tid = request.match_info["id"]
    _, orch = _get_agent_orchestrator()
    return web.json_response({"messages": orch.store.list_messages(tid)})


async def handle_agent_delete_thread(request: web.Request) -> web.Response:
    tid = request.match_info["id"]
    _, orch = _get_agent_orchestrator()
    return web.json_response({"deleted": orch.store.delete_thread(tid)})


async def handle_agent_chat_stream(request: web.Request) -> web.StreamResponse:
    payload = await request.json()
    _, orch = _get_agent_orchestrator()
    ws_id = str(payload.get("workspace_id") or WORKSPACE_MGR.get_active_workspace_id())
    resp = web.StreamResponse(
        status=200,
        headers={
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )
    await resp.prepare(request)

    loop = asyncio.get_running_loop()
    q: asyncio.Queue[Optional[Dict[str, Any]]] = asyncio.Queue()

    def _producer() -> None:
        try:
            for evt in orch.stream_turn(
                user_message=str(payload.get("message") or ""),
                thread_id=payload.get("thread_id"),
                workspace_id=ws_id,
                page_context=payload.get("page_context"),
            ):
                loop.call_soon_threadsafe(q.put_nowait, evt)
        finally:
            loop.call_soon_threadsafe(q.put_nowait, None)

    worker_task = asyncio.to_thread(_producer)
    producer_fut = asyncio.ensure_future(worker_task)
    try:
        while True:
            evt = await q.get()
            if evt is None:
                break
            chunk = f"data: {json.dumps(evt, ensure_ascii=False, default=str)}\n\n".encode("utf-8")
            await resp.write(chunk)
    finally:
        await producer_fut
    await resp.write_eof()
    return resp


async def handle_agent_confirm_action(request: web.Request) -> web.Response:
    pid = request.match_info["id"]
    try:
        payload = await request.json() if request.can_read_body else {}
    except Exception:
        payload = {}
    ws_id = str((payload or {}).get("workspace_id") or WORKSPACE_MGR.get_active_workspace_id())
    try:
        _, orch = _get_agent_orchestrator()
        res = await asyncio.to_thread(orch.executor.confirm_proposal, pid, ws_id)
        return web.json_response(res)
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=400)


async def handle_agent_reject_action(request: web.Request) -> web.Response:
    pid = request.match_info["id"]
    try:
        _, orch = _get_agent_orchestrator()
        res = await asyncio.to_thread(orch.executor.reject_proposal, pid)
        return web.json_response(res)
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=400)


def create_app() -> web.Application:
    """Builds and returns the configured aiohttp Application."""
    # Dataset uploads are capped at 500 MB in their handler; workspace archives
    # can legitimately contain multi-GB checkpoints.
    app = web.Application(
        client_max_size=4 * 1024 * 1024 * 1024,
        middlewares=[cors_middleware],
    )

    async def _on_startup(app_instance: web.Application) -> None:
        global MAIN_EVENT_LOOP
        MAIN_EVENT_LOOP = asyncio.get_running_loop()
        STATE.set_event_loop(MAIN_EVENT_LOOP)
        # No worker is alive yet: any run left active belongs to a previous
        # process. Persist a terminal status instead of showing a ghost RUNNING.
        try:
            recovered = DB.reconcile_stale_runs()
            if recovered:
                logger.warning("Reconciled %d stale active run(s) on startup.", recovered)
        except Exception as exc:
            logger.error("Could not reconcile stale runs on startup: %s", exc)

    app.on_startup.append(_on_startup)

    # UI
    app.router.add_get("/", handle_index)

    # Workspaces APIs
    app.router.add_get("/api/workspaces", handle_list_workspaces)
    app.router.add_post("/api/workspaces", handle_create_workspace)
    app.router.add_get("/api/workspaces/current", handle_get_active_workspace)
    app.router.add_post("/api/workspaces/current", handle_set_active_workspace)
    app.router.add_put("/api/workspaces/{id}", handle_update_workspace)
    app.router.add_delete("/api/workspaces/{id}", handle_delete_workspace)
    app.router.add_post("/api/workspaces/{id}/export", handle_export_workspace)
    app.router.add_post("/api/workspaces/import", handle_import_workspace)

    # Hardware Profile API
    app.router.add_post("/api/hardware/profile", handle_set_hardware_profile)

    # Training Tasks & Adapters API
    app.router.add_get("/api/tasks", handle_list_tasks)

    # Plugins & Extensions APIs
    app.router.add_get("/api/plugins", handle_list_plugins)
    app.router.add_post("/api/plugins/{id}/toggle", handle_toggle_plugin)

    # Core REST APIs
    app.router.add_get("/api/system/status", handle_system_status)
    app.router.add_get("/api/hardware", handle_hardware_telemetry)
    app.router.add_get("/api/alerts", handle_get_alerts)
    app.router.add_get("/api/logs", handle_get_logs)
    app.router.add_post("/api/logs/clear", handle_clear_logs)

    app.router.add_get("/api/playbook", handle_get_playbook_catalog)
    app.router.add_post("/api/playbook/analyze", handle_analyze_playbook)

    app.router.add_get("/api/sweeps", handle_list_sweeps)
    app.router.add_post("/api/sweeps", handle_create_sweep)
    app.router.add_get("/api/sweeps/{id}", handle_get_sweep)
    app.router.add_post("/api/sweeps/{id}/start", handle_start_sweep)
    app.router.add_post("/api/sweeps/{id}/stop", handle_stop_sweep)
    app.router.add_delete("/api/sweeps/{id}", handle_delete_sweep)

    app.router.add_get("/api/runs", handle_list_runs)
    app.router.add_post("/api/runs", handle_create_run)
    app.router.add_post("/api/runs/{id}/start", handle_create_run)
    app.router.add_post("/api/runs/{id}/pause", handle_run_pause)
    app.router.add_post("/api/runs/{id}/resume", handle_run_resume)
    app.router.add_post("/api/runs/{id}/stop", handle_run_stop)
    app.router.add_post("/api/runs/{id}/checkpoint", handle_run_checkpoint)
    app.router.add_post("/api/runs/{id}/validate", handle_run_validate)
    app.router.add_post("/api/runs/lr", handle_update_lr)
    app.router.add_post("/api/runs/{id}/lr", handle_update_lr)
    app.router.add_get("/api/runs/{id}/metrics", handle_run_metrics)

    # Training Playbook: Lessons Learned
    app.router.add_get("/api/lessons", handle_list_lessons)
    app.router.add_post("/api/lessons", handle_create_lesson)
    app.router.add_get("/api/lessons/insights", handle_lesson_insights)
    app.router.add_get("/api/lessons/source/{run_id}", handle_lesson_source)
    app.router.add_get("/api/lessons/{id}/revisions", handle_lesson_revisions)
    app.router.add_get("/api/lessons/{id}/export", handle_export_lesson)
    app.router.add_put("/api/lessons/{id}", handle_update_lesson)
    app.router.add_delete("/api/lessons/{id}", handle_delete_lesson)
    app.router.add_post("/api/lessons/{id}/duplicate", handle_duplicate_lesson)
    app.router.add_post("/api/lessons/{id}/archive", handle_archive_lesson)
    app.router.add_get("/api/lessons/{id}", handle_get_lesson)

    app.router.add_get("/api/checkpoints", handle_get_checkpoints)
    app.router.add_delete("/api/checkpoints/{id}", handle_delete_checkpoint)
    app.router.add_get("/api/models", handle_list_models)
    app.router.add_post("/api/models/save-local", handle_save_local_model)

    app.router.add_get("/api/pipelines", handle_get_pipelines)
    app.router.add_post("/api/pipelines", handle_create_pipeline)
    app.router.add_get("/api/pipelines/{id}", handle_get_pipeline_by_id)
    app.router.add_put("/api/pipelines/{id}", handle_update_pipeline)
    app.router.add_post("/api/pipelines/{id}/start", handle_start_pipeline)
    app.router.add_post("/api/pipelines/{id}/stop", handle_stop_pipeline)
    app.router.add_post("/api/pipelines/{id}/advance", handle_advance_pipeline)
    app.router.add_delete("/api/pipelines/{id}", handle_delete_pipeline)
    app.router.add_get("/api/settings", handle_get_settings)
    app.router.add_post("/api/settings", handle_save_settings)
    app.router.add_post("/api/scheduler/curve", handle_scheduler_curve)

    app.router.add_post("/api/datasets/upload", handle_upload_dataset)
    app.router.add_get("/api/datasets", handle_list_datasets)
    app.router.add_get("/api/datasets/operations/{job_id}", handle_dataset_operation)
    app.router.add_get("/api/datasets/{id}/stats", handle_get_dataset_stats)
    app.router.add_post("/api/datasets/{id}/tokenize", handle_tokenize_dataset)
    app.router.add_post("/api/datasets/tokenize", handle_tokenize_dataset)
    app.router.add_post("/api/datasets/{id}/format", handle_format_sft_dataset)
    app.router.add_post("/api/datasets/format", handle_format_sft_dataset)
    app.router.add_post("/api/datasets/{id}/quality", handle_dataset_quality)
    app.router.add_post("/api/datasets/{id}/curate", handle_curate_dataset)
    app.router.add_post("/api/datasets/curate", handle_curate_dataset)
    app.router.add_post("/api/datasets/{id}/clean", handle_clean_dataset)
    app.router.add_post("/api/datasets/clean", handle_clean_dataset)
    app.router.add_delete("/api/datasets/{id}", handle_delete_dataset)
    app.router.add_post("/api/tokenizer/inspect", handle_tokenizer_inspect)
    app.router.add_post("/api/notifications/test", handle_test_notification)

    app.router.add_get("/api/explainer/catalog", handle_explainer_catalog)
    app.router.add_post("/api/explainer/forward", handle_explainer_forward)
    app.router.add_post("/api/explainer/architecture", handle_explainer_architecture)
    app.router.add_get("/api/explainer/vocabulary", handle_explainer_vocabulary)
    app.router.add_get("/api/academy/gpt2/status", handle_academy_gpt2_status)
    app.router.add_post("/api/academy/gpt2/load", handle_academy_gpt2_load)
    app.router.add_post("/api/academy/gpt2/unload", handle_academy_gpt2_unload)
    app.router.add_post("/api/academy/gpt2/generate", handle_academy_gpt2_generate)

    # Local AI Agent APIs
    app.router.add_get("/api/agent/status", handle_agent_status)
    app.router.add_post("/api/agent/settings", handle_agent_settings)
    app.router.add_post("/api/agent/download/start", handle_agent_download_start)
    app.router.add_post("/api/agent/download/cancel", handle_agent_download_cancel)
    app.router.add_post("/api/agent/load", handle_agent_load)
    app.router.add_post("/api/agent/unload", handle_agent_unload)
    app.router.add_get("/api/agent/threads", handle_agent_list_threads)
    app.router.add_post("/api/agent/threads", handle_agent_create_thread)
    app.router.add_get("/api/agent/threads/{id}/messages", handle_agent_get_messages)
    app.router.add_delete("/api/agent/threads/{id}", handle_agent_delete_thread)
    app.router.add_post("/api/agent/chat/stream", handle_agent_chat_stream)
    app.router.add_post("/api/agent/actions/{id}/confirm", handle_agent_confirm_action)
    app.router.add_post("/api/agent/actions/{id}/reject", handle_agent_reject_action)
    app.router.add_post("/api/evaluation/attention", handle_attention_map)
    app.router.add_post("/api/evaluation/generate", handle_eval_generate)
    app.router.add_post("/api/evaluation/stream", handle_eval_stream)
    app.router.add_post("/api/evaluation/compare", handle_eval_compare)
    app.router.add_post("/api/evaluation/benchmark", handle_eval_benchmark)
    app.router.add_get("/api/evaluation/results", handle_eval_results)
    app.router.add_get("/api/evaluation/suites", handle_list_eval_suites)
    app.router.add_post("/api/evaluation/suites", handle_create_eval_suite)

    # Network Studio & Registry APIs
    app.router.add_get("/api/networks", handle_list_networks)
    app.router.add_get("/api/networks/templates", handle_get_network_templates)
    app.router.add_get("/api/networks/custom_modules", handle_custom_modules)
    app.router.add_get("/api/networks/components", handle_list_network_components)
    app.router.add_post("/api/networks/components/preview", handle_preview_network_component)
    app.router.add_get("/api/networks/components/{component_id}", handle_get_network_component)
    app.router.add_post("/api/networks/validate", handle_validate_network)
    app.router.add_post("/api/networks/estimate", handle_estimate_network)
    app.router.add_post("/api/networks/budget_recommend", handle_budget_recommend)
    app.router.add_get("/api/networks/{id}", handle_get_network)
    app.router.add_post("/api/networks", handle_save_network)
    app.router.add_post("/api/networks/{id}/clone", handle_clone_network)
    app.router.add_delete("/api/networks/{id}", handle_delete_network)

    # Open-Weights Foundation Models, Multi-GPU Compute & OpenAI-Compatible Serving
    app.router.add_get("/api/models/foundation_presets", handle_get_foundation_presets)
    app.router.add_post("/api/models/import_hf", handle_import_hf_model)
    app.router.add_get("/api/compute/topology", handle_get_compute_topology)
    app.router.add_post("/api/models/{id}/export_ollama", handle_export_ollama)
    app.router.add_get("/api/models/{id}/export_gguf", handle_export_gguf)
    app.router.add_post("/api/models/{id}/export_gguf", handle_export_gguf)

    # OpenAI-Compatible v1 Endpoints (for Cursor, LangChain, OpenAI Python SDK)
    app.router.add_get("/v1/models", handle_v1_models)
    app.router.add_post("/v1/chat/completions", handle_v1_chat_completions)

    # Legacy routes
    app.router.add_get("/api/state", handle_get_state)
    app.router.add_get("/api/dataset_info", handle_get_dataset_info)
    app.router.add_get("/api/config", handle_get_config)
    app.router.add_post("/api/config", handle_post_config)
    app.router.add_get("/api/calculate_params", handle_calculate_params)
    app.router.add_post("/api/action", handle_action)

    # WebSocket
    app.router.add_get("/ws", handle_websocket)

    return app


async def start_dashboard_server(host: str = "127.0.0.1", port: int = 8080) -> web.AppRunner:
    """Starts the studio server asynchronously on the given host and port."""
    global MAIN_EVENT_LOOP
    MAIN_EVENT_LOOP = asyncio.get_running_loop()
    STATE.set_event_loop(MAIN_EVENT_LOOP)

    app = create_app()
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, host, port)
    await site.start()
    logger.info("General Causal LM Studio v2 listening at http://%s:%d", host, port)
    return runner
