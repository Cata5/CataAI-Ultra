"""
src/worker/worker_manager.py
Backend Control Plane manager coordinating the decoupled training worker process.
Handles process lifecycle, validates commands, dispatches events, and feeds WebSockets.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import queue as queue_module
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set

from ..db.database import StudioDatabase
from .protocol import CommandType, EventType, RunState, WorkerCommand, WorkerEvent
from .state_machine import RunStateMachine

logger = logging.getLogger(__name__)


class WorkerManager:
    """Backend controller managing the training worker process and event streaming."""

    def __init__(self, db: Optional[StudioDatabase] = None, device_str: Optional[str] = None) -> None:
        self.db = db or StudioDatabase()
        self.device_str = device_str
        self._ctx = mp.get_context("spawn")
        self._cmd_queue: Optional[Any] = None
        self._event_queue: Optional[Any] = None
        self._process: Optional[mp.Process] = None
        self._listener_thread: Optional[threading.Thread] = None
        self._running = False
        self._lock = threading.Lock()
        # Incremented whenever a new run is dispatched. A pending stop-reaper
        # only kills the process if no newer run has taken ownership of it.
        self._reap_token = 0

        # State tracking on control plane
        self.current_state: RunState = RunState.IDLE
        self.state_machine = RunStateMachine()
        self.current_run_id: Optional[str] = None
        self.latest_metrics: Dict[str, Any] = {}
        self.latest_alerts: List[Dict[str, Any]] = []

        # Event listeners (e.g. WebSocket broadcasters)
        self._subscribers: Set[Callable[[WorkerEvent], None]] = set()

    def subscribe(self, callback: Callable[[WorkerEvent], None]) -> None:
        with self._lock:
            self._subscribers.add(callback)

    def unsubscribe(self, callback: Callable[[WorkerEvent], None]) -> None:
        with self._lock:
            self._subscribers.discard(callback)

    def _broadcast(self, event: WorkerEvent) -> None:
        with self._lock:
            subs = list(self._subscribers)
        for sub in subs:
            try:
                sub(event)
            except Exception as e:
                logger.debug("Error in event subscriber: %s", e)

    def start(self) -> None:
        """Starts worker process and event listener."""
        from .training_worker import worker_process_entrypoint

        with self._lock:
            if self._process is not None and self._process.is_alive():
                logger.warning("Worker process already running.")
                return

            self._cmd_queue = self._ctx.Queue()
            self._event_queue = self._ctx.Queue()
            self._running = True

            self._process = self._ctx.Process(
                target=worker_process_entrypoint,
                args=(self._cmd_queue, self._event_queue, self.device_str, str(self.db.db_path)),
                daemon=True,
            )
            self._process.start()
            logger.info("Spawned worker process PID: %s", self._process.pid)

            self._listener_thread = threading.Thread(target=self._event_listener_loop, daemon=True)
            self._listener_thread.start()

    def stop(self) -> None:
        """Gracefully stops worker process."""
        with self._lock:
            self._running = False
            if self._cmd_queue:
                try:
                    self._cmd_queue.put(WorkerCommand(command_type=CommandType.STOP_RUN).to_dict())
                except Exception:
                    pass

        if self._process and self._process.is_alive():
            self._process.join(timeout=3.0)
            if self._process.is_alive():
                logger.warning("Worker did not exit within timeout. Terminating...")
                self._process.terminate()

    def _event_listener_loop(self) -> None:
        """Background thread reading events from worker queue and broadcasting."""
        while self._running:
            if not self._event_queue:
                time.sleep(0.1)
                continue

            try:
                event_dict = self._event_queue.get(timeout=0.1)
                event = WorkerEvent.from_dict(event_dict)
                self._process_event(event)
            except queue_module.Empty:
                # Drain the queue before declaring a dead process, otherwise a
                # queued RUN_COMPLETED/RUN_FAILED event can lose a race with the
                # exit-code check.
                self._recover_dead_worker()
            except Exception as exc:
                logger.warning("Worker event listener error: %s", exc)

    def _recover_dead_worker(self) -> bool:
        """Turns a crashed worker into a visible FAILED run instead of STARTING forever."""
        process = self._process
        if process is None or process.is_alive():
            return False
        if self.current_state not in (RunState.STARTING, RunState.RUNNING, RunState.PAUSED):
            return False
        exitcode = process.exitcode
        run_id = self.current_run_id
        self._process = None
        error = (
            "Training worker exited unexpectedly"
            + (f" with code {exitcode}" if exitcode is not None else "")
            + " before reporting a terminal state. Check the Logs view for details."
        )
        self._process_event(
            WorkerEvent(
                event_type=EventType.RUN_FAILED,
                run_id=run_id,
                payload={"error": error},
                timestamp=time.time(),
            )
        )
        self.current_run_id = None
        return True

    def _finalize_run(self, run_id: Optional[str], state: RunState, error_message: Optional[str] = None) -> None:
        """Persists a terminal state even when the worker cannot flush it itself."""
        if not run_id:
            return
        metrics = dict(self.latest_metrics or {})
        if not metrics or not metrics.get("step"):
            try:
                latest = self.db.get_latest_metric(run_id)
                if latest:
                    metrics = dict(latest)
            except Exception as exc:
                logger.debug("Could not read latest metric for %s: %s", run_id, exc)
        step = int(metrics.get("step") or 0)
        # STEP_COMPLETED payloads use tokens_seen; older rows may use tokens.
        tokens = int(metrics.get("tokens_seen") or metrics.get("tokens") or 0)
        try:
            self.db.update_run_status(
                run_id,
                state.value,
                step=step,
                tokens=tokens,
                best_val_loss=metrics.get("latest_val_loss") or metrics.get("val_loss"),
                final_loss=metrics.get("train_loss") or metrics.get("loss"),
                error_message=error_message,
            )
        except Exception as exc:
            logger.error("Could not persist terminal state for %s: %s", run_id, exc)

    def _process_event(self, event: WorkerEvent) -> None:
        et = event.event_type
        if et == EventType.STATE_CHANGED:
            new_state_str = event.payload.get("new_state", "IDLE")
            try:
                self.current_state = RunState(new_state_str)
                self.state_machine.force_state(self.current_state)
            except ValueError:
                pass
        elif et == EventType.STEP_COMPLETED:
            self.latest_metrics.update(event.payload)
        elif et == EventType.METRICS_UPDATED:
            self.latest_metrics.update(event.payload)
        elif et in (EventType.LOSS_SPIKE, EventType.GRADIENT_WARNING):
            alert = {
                "type": et.value,
                "step": event.step,
                "payload": event.payload,
                "timestamp": event.timestamp,
            }
            self.latest_alerts.append(alert)
            if len(self.latest_alerts) > 50:
                self.latest_alerts.pop(0)
        elif et == EventType.RUN_STARTED:
            self.current_run_id = event.run_id
            self.current_state = RunState.RUNNING
            self.state_machine.force_state(self.current_state)
            self.latest_metrics.update(event.payload)
        elif et in (EventType.RUN_STOPPED, EventType.RUN_COMPLETED, EventType.RUN_FAILED):
            if et == EventType.RUN_STOPPED:
                self.current_state = RunState.STOPPED
                logger.info("Run %s stopped by user", event.run_id or self.current_run_id or "?")
                self._finalize_run(event.run_id or self.current_run_id, RunState.STOPPED)
            elif et == EventType.RUN_COMPLETED:
                self.current_state = RunState.COMPLETED
                logger.info("Run %s completed", event.run_id or self.current_run_id or "?")
                self._finalize_run(event.run_id or self.current_run_id, RunState.COMPLETED)
            elif et == EventType.RUN_FAILED:
                self.current_state = RunState.FAILED
                error = str(event.payload.get("error") or "Training worker failed without an error message.")
                # The worker runs in a separate process, so mirror its failure into
                # this process log ring; otherwise /api/logs shows nothing.
                logger.error("Run %s failed: %s", event.run_id or self.current_run_id or "?", error)
                self._finalize_run(event.run_id or self.current_run_id, RunState.FAILED, error)
            self.state_machine.force_state(self.current_state)
            # The run is closed in SQLite; do not keep it as the control plane's
            # active id, or /api/system/status reports a stale run after failure.
            self.current_run_id = None
            try:
                from ..academy.gpt2 import get_gpt2_runtime

                get_gpt2_runtime().resume_from_training()
            except Exception as exc:
                logger.debug("Could not notify Academy GPT-2 runtime after run end: %s", exc)
            try:
                from ..agent.runtime import get_agent_runtime

                get_agent_runtime().resume_from_training()
            except Exception as exc:
                logger.debug("Could not notify Agent runtime after run end: %s", exc)

        # Broadcast to UI WebSockets
        self._broadcast(event)

    def send_command(self, cmd: WorkerCommand) -> bool:
        """Sends command to worker process after validation."""
        if not self._process or not self._process.is_alive():
            logger.info("Worker process not running; starting it now...")
            self.start()

        if self._cmd_queue:
            self._cmd_queue.put(cmd.to_dict())
            logger.info("Dispatched command %s to worker", cmd.command_type.value)
            return True
        return False

    def start_run(self, payload: Dict[str, Any]) -> bool:
        if self.current_state in (RunState.RUNNING, RunState.STARTING, RunState.STOPPING):
            logger.warning("Cannot start run: worker is already %s", self.current_state.value)
            return False

        # Training always has GPU priority over Academy GPT-2 and local AI Agent inference.
        # Unload both and release VRAM before spawning/starting training.
        try:
            from ..academy.gpt2 import get_gpt2_runtime

            get_gpt2_runtime().suspend_for_training()
        except Exception as exc:
            logger.error("Aborting training start because Academy GPT-2 unload failed: %s", exc)
            return False
        try:
            from ..agent.runtime import get_agent_runtime

            get_agent_runtime().suspend_for_training()
        except Exception as exc:
            logger.error("Aborting training start because Agent runtime unload failed: %s", exc)
            return False

        with self._lock:
            self._reap_token += 1
        run_id = str(payload.get("run_id") or "").strip() or None
        self.current_run_id = run_id
        self.current_state = RunState.STARTING
        self.state_machine.force_state(RunState.STARTING)
        self.latest_metrics = {}
        cmd = WorkerCommand(command_type=CommandType.START_RUN, payload=payload)
        sent = self.send_command(cmd)
        if not sent:
            self.current_state = RunState.IDLE
            self.current_run_id = None
            try:
                from ..academy.gpt2 import get_gpt2_runtime

                get_gpt2_runtime().resume_from_training()
            except Exception:
                pass
            try:
                from ..agent.runtime import get_agent_runtime

                get_agent_runtime().resume_from_training()
            except Exception:
                pass
        return sent

    def pause_run(self) -> bool:
        cmd = WorkerCommand(command_type=CommandType.PAUSE_RUN)
        return self.send_command(cmd)

    def resume_run(self) -> bool:
        cmd = WorkerCommand(command_type=CommandType.RESUME_RUN)
        return self.send_command(cmd)

    def stop_run(self) -> bool:
        # Do not spawn a worker just to stop a run that is not running.
        if not self._process or not self._process.is_alive():
            # Idempotent stop: close any run still attached to this manager, then
            # return the control plane to IDLE because nothing is executing.
            self._finalize_run(self.current_run_id, RunState.STOPPED, "Stopped: no active worker process was running.")
            self.current_run_id = None
            self.current_state = RunState.IDLE
            self.state_machine.force_state(RunState.IDLE)
            try:
                from ..academy.gpt2 import get_gpt2_runtime

                get_gpt2_runtime().resume_from_training()
            except Exception:
                pass
            try:
                from ..agent.runtime import get_agent_runtime

                get_agent_runtime().resume_from_training()
            except Exception:
                pass
            return True
        cmd = WorkerCommand(command_type=CommandType.STOP_RUN)
        sent = self.send_command(cmd)
        if sent and self.current_state in (RunState.RUNNING, RunState.PAUSED, RunState.STARTING, RunState.PAUSING):
            self.current_state = RunState.STOPPING
            try:
                if self.current_run_id:
                    self.db.update_run_status(self.current_run_id, RunState.STOPPING.value)
            except Exception as exc:
                logger.debug("Could not mark run %s as STOPPING: %s", self.current_run_id, exc)

        # Ensure worker process exits cleanly and CUDA context is completely released back to the OS
        with self._lock:
            reap_token = self._reap_token
            run_id_at_stop = self.current_run_id

        def _reap_worker_process():
            time.sleep(2.5)
            with self._lock:
                # A sweep stops one trial and immediately starts the next on the
                # same long-lived worker. Do not let the old stop's reaper kill
                # the process that now owns a newer run.
                if reap_token != self._reap_token:
                    return
                if self._process and self._process.is_alive():
                    try:
                        logger.info("Reaping worker process to guarantee 100%% CUDA context release.")
                        self._process.join(timeout=1.5)
                        if self._process and self._process.is_alive():
                            self._process.terminate()
                            self._process.join(timeout=1.0)
                    except Exception as e:
                        logger.warning("Error reaping worker process: %s", e)
                    self._process = None
                # The worker may have been killed mid-step before it could flush
                # its terminal row. Finalize here so a stopped run can never stay
                # RUNNING/STOPPING forever in SQLite.
                self._finalize_run(run_id_at_stop, RunState.STOPPED)
                if self.current_run_id == run_id_at_stop:
                    self.current_run_id = None
                    self.current_state = RunState.IDLE
                    self.state_machine.force_state(RunState.IDLE)

        threading.Thread(target=_reap_worker_process, daemon=True).start()
        return sent

    def trigger_validation(self) -> bool:
        cmd = WorkerCommand(command_type=CommandType.RUN_VALIDATION)
        return self.send_command(cmd)

    def request_checkpoint(self) -> bool:
        cmd = WorkerCommand(command_type=CommandType.SAVE_CHECKPOINT)
        return self.send_command(cmd)

    def set_lr_multiplier(self, multiplier: float) -> bool:
        cmd = WorkerCommand(command_type=CommandType.SET_LR_MULTIPLIER, payload={"multiplier": multiplier})
        return self.send_command(cmd)
