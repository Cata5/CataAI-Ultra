"""Centralized GPU memory and lifecycle manager for the Academy GPT-2 runtime."""

from __future__ import annotations

import gc
import logging
import threading
import time
from typing import Any, Callable, Dict, Optional

import torch

logger = logging.getLogger(__name__)


class AcademySuspendedError(RuntimeError):
    """Raised when Academy inference or loading is requested while training holds GPU priority."""


class AcademyBusyError(RuntimeError):
    """Raised when a concurrent state transition prevents the requested operation."""


class Gpt2MemoryManager:
    """Thread-safe resource lock and VRAM lifecycle coordinator for Academy GPT-2."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._state: str = "unloaded"
        self._training_active: bool = False
        self._loading: bool = False
        self._active_inferences: int = 0
        self._reload_available: bool = False
        self._last_error: Optional[str] = None
        self._last_unload_duration_ms: Optional[float] = None
        self._kv_cache_bytes: int = 0

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def is_training_active(self) -> bool:
        with self._lock:
            return self._training_active

    def set_kv_cache_bytes(self, nbytes: int) -> None:
        with self._lock:
            self._kv_cache_bytes = max(0, int(nbytes))

    def begin_loading(self) -> None:
        with self._lock:
            if self._training_active or self._state == "suspended_for_training":
                raise AcademySuspendedError(
                    "Academy is suspended because training is running. Wait until training finishes to reload GPT-2."
                )
            if self._loading:
                raise AcademyBusyError("GPT-2 is already loading.")
            if self._state == "unloading":
                raise AcademyBusyError("GPT-2 is currently unloading.")
            self._loading = True
            self._state = "loading"
            self._last_error = None

    def finish_loading(self, success: bool, error: Optional[str] = None) -> None:
        with self._lock:
            self._loading = False
            if success:
                self._state = "ready"
                self._reload_available = False
                self._last_error = None
            else:
                self._state = "error" if not self._training_active else "suspended_for_training"
                self._last_error = error
            self._cond.notify_all()

    def acquire_for_inference(self) -> None:
        with self._lock:
            if self._training_active or self._state == "suspended_for_training":
                raise AcademySuspendedError(
                    "Academy is suspended because training is running."
                )
            if self._state == "unloading":
                raise AcademyBusyError("GPT-2 is unloading.")
            if self._loading:
                raise AcademyBusyError("GPT-2 is currently loading.")
            self._active_inferences += 1
            if self._state == "ready":
                self._state = "inferring"

    def release_from_inference(self, model_loaded: bool) -> None:
        with self._lock:
            self._active_inferences = max(0, self._active_inferences - 1)
            if self._active_inferences == 0 and self._state == "inferring":
                self._state = "ready" if model_loaded else "unloaded"
            self._cond.notify_all()

    def release_gpu_memory(self, device: Optional[torch.device] = None) -> Dict[str, Any]:
        """Force garbage collection and CUDA allocator cache release."""
        self._kv_cache_bytes = 0
        gc.collect()
        if torch.cuda.is_available() and (device is None or device.type == "cuda"):
            try:
                torch.cuda.synchronize()
            except Exception as exc:
                logger.debug("CUDA synchronize during release failed: %s", exc)
            try:
                torch.cuda.empty_cache()
            except Exception as exc:
                logger.debug("CUDA empty_cache during release failed: %s", exc)
        return self.get_memory_stats(device=device)

    def unload_manual(self, clear_fn: Callable[[], Optional[torch.device]], timeout: float = 15.0) -> Dict[str, Any]:
        """Unload GPT-2 explicitly when requested by the user."""
        start = time.perf_counter()
        with self._lock:
            deadline = time.monotonic() + timeout
            while self._loading or self._active_inferences > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise AcademyBusyError("Timed out waiting for active GPT-2 operation before unloading.")
                self._cond.wait(timeout=remaining)
            if self._state in ("unloaded", "suspended_for_training"):
                return self.get_memory_stats()
            self._state = "unloading"

        device = clear_fn()
        stats = self.release_gpu_memory(device=device)
        elapsed = round((time.perf_counter() - start) * 1000.0, 2)
        with self._lock:
            self._last_unload_duration_ms = elapsed
            self._state = "suspended_for_training" if self._training_active else "unloaded"
            self._reload_available = not self._training_active
            self._cond.notify_all()
        return stats

    def suspend_for_training(
        self,
        clear_fn: Callable[[], Optional[torch.device]],
        timeout: float = 15.0,
    ) -> Dict[str, Any]:
        """Block new Academy work, wait for active work to finish, and release GPU memory before training."""
        start = time.perf_counter()
        with self._lock:
            self._training_active = True
            deadline = time.monotonic() + timeout
            while self._loading or self._active_inferences > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError(
                        "Cannot start training: Academy GPT-2 runtime did not finish active inference/loading in time."
                    )
                self._cond.wait(timeout=remaining)
            self._state = "unloading"

        try:
            device = clear_fn()
            stats = self.release_gpu_memory(device=device)
        except Exception:
            with self._lock:
                self._state = "error"
                self._cond.notify_all()
            raise

        elapsed = round((time.perf_counter() - start) * 1000.0, 2)
        with self._lock:
            self._last_unload_duration_ms = elapsed
            self._state = "suspended_for_training"
            self._reload_available = False
            self._cond.notify_all()
        logger.info("Academy GPT-2 suspended and GPU memory released in %.1f ms for training.", elapsed)
        return stats

    def resume_from_training(self) -> None:
        """Mark training as finished while keeping GPT-2 unloaded until user reloads it."""
        with self._lock:
            self._training_active = False
            if self._state == "suspended_for_training":
                self._state = "unloaded"
                self._reload_available = True
            self._cond.notify_all()

    def get_status(self, model_loaded: bool) -> Dict[str, Any]:
        with self._lock:
            label_map = {
                "unloaded": "Reload available" if self._reload_available else "Pretrained model unloaded",
                "loading": "Loading model",
                "ready": "Model ready",
                "inferring": "Inference running",
                "unloading": "Unloading model",
                "suspended_for_training": "Academy suspended because training is running",
                "error": self._last_error or "Model load failed",
            }
            return {
                "state": self._state,
                "label": label_map.get(self._state, self._state),
                "model_loaded": bool(model_loaded),
                "training_active": self._training_active,
                "reload_available": self._reload_available,
                "active_inferences": self._active_inferences,
                "last_error": self._last_error,
                "last_unload_duration_ms": self._last_unload_duration_ms,
            }

    def get_memory_stats(self, device: Optional[torch.device] = None) -> Dict[str, Any]:
        cuda_avail = torch.cuda.is_available() and (device is None or device.type == "cuda")
        if not cuda_avail:
            return {
                "cuda_available": torch.cuda.is_available(),
                "allocated_mb": 0.0,
                "reserved_mb": 0.0,
                "peak_allocated_mb": 0.0,
                "peak_reserved_mb": 0.0,
                "free_vram_mb": None,
                "total_vram_mb": None,
                "kv_cache_mb": round(self._kv_cache_bytes / (1024.0 * 1024.0), 4),
            }
        idx = device.index if (device is not None and device.index is not None) else torch.cuda.current_device()
        mb = 1024.0 * 1024.0
        free_b, total_b = torch.cuda.mem_get_info(idx)
        return {
            "cuda_available": True,
            "allocated_mb": round(torch.cuda.memory_allocated(idx) / mb, 2),
            "reserved_mb": round(torch.cuda.memory_reserved(idx) / mb, 2),
            "peak_allocated_mb": round(torch.cuda.max_memory_allocated(idx) / mb, 2),
            "peak_reserved_mb": round(torch.cuda.max_memory_reserved(idx) / mb, 2),
            "free_vram_mb": round(free_b / mb, 2),
            "total_vram_mb": round(total_b / mb, 2),
            "kv_cache_mb": round(self._kv_cache_bytes / mb, 4),
        }
