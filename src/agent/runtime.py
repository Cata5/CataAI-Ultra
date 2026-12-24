"""Managed llama-server sidecar + OpenAI-compatible streaming client with GPU yield."""

from __future__ import annotations

import json
import logging
import os
import re
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from ..db.database import StudioDatabase
from ..utils.paths import logs_dir
from .config import (
    DEFAULT_CTX_SIZE,
    DEFAULT_MODEL_ID,
    DEFAULT_PORT,
    MODEL_PRESETS,
    default_agent_settings,
    get_preset,
    llama_server_binary,
    model_file_path,
)
from .downloader import AgentDownloader, _is_valid_gguf, installed_models_map

logger = logging.getLogger(__name__)

_CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


class AgentSuspendedError(RuntimeError):
    """Raised when the built-in GPU agent is requested while training owns the GPU."""


class AgentNotReadyError(RuntimeError):
    """Raised when the runtime binary or selected GGUF model is not downloaded yet."""


class AgentRuntime:
    """Supervises local llama-server (Vulkan) or connects to a custom OpenAI endpoint."""

    def __init__(self, db: Optional[StudioDatabase] = None) -> None:
        self.db = db
        self.downloader = AgentDownloader()
        self._lock = threading.RLock()
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._port: int = DEFAULT_PORT
        self._loaded_model_id: Optional[str] = None
        self._state: str = "unloaded"  # unloaded | loading | ready | suspended_for_training | error
        self._training_active: bool = False
        self._reload_available: bool = False
        self._last_error: Optional[str] = None
        self._last_load_ms: Optional[float] = None
        self._log_fh: Optional[Any] = None
        self._device_cache: Dict[str, Optional[str]] = {}

    # ------------------- Settings -------------------

    def get_settings(self) -> Dict[str, Any]:
        base = default_agent_settings()
        if self.db is not None:
            saved = self.db.get_settings(redact=False).get("agent_config")
            if isinstance(saved, dict):
                base.update(saved)
        return base

    def save_settings(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        current = self.get_settings()
        allowed_keys = set(default_agent_settings().keys())
        for k, v in (patch or {}).items():
            if k not in allowed_keys:
                continue
            if k == "provider" and v not in ("builtin", "custom"):
                raise ValueError("provider must be 'builtin' or 'custom'")
            if k == "ctx_size":
                v = max(2048, min(65536, int(v)))
            if k == "temperature":
                v = max(0.0, min(1.5, float(v)))
            if k == "max_tokens":
                v = max(64, min(4096, int(v)))
            if k == "custom_base_url" and v:
                parsed = urllib.parse.urlparse(str(v).strip())
                if parsed.scheme not in ("http", "https") or not parsed.netloc:
                    raise ValueError("custom_base_url must be a valid http(s) URL")
                v = str(v).strip().rstrip("/")
            current[k] = v

        if self.db is not None:
            self.db.save_settings({"agent_config": current})

        # If model, provider, or ctx_size changed while sidecar is running, unload so next load uses new config
        with self._lock:
            if self._proc is not None and (
                current["provider"] != "builtin"
                or current["model_id"] != self._loaded_model_id
                or "ctx_size" in (patch or {})
            ):
                self.unload()
        return current

    # ------------------- Status -------------------

    def get_status(self) -> Dict[str, Any]:
        settings = self.get_settings()
        installed_models = installed_models_map()
        selected_id = settings["model_id"]
        selected_preset = get_preset(selected_id)
        binary_installed = llama_server_binary(selected_preset.runtime_flavor).is_file()
        model_installed = bool(installed_models.get(selected_id, False))

        with self._lock:
            if self._proc is not None and self._proc.poll() is not None:
                self._cleanup_proc_locked()
                if self._state == "ready":
                    self._state = "unloaded"
            proc_alive = self._proc is not None and self._proc.poll() is None
            state = self._state
            if settings["provider"] == "custom":
                effective_state = "ready" if settings.get("custom_base_url") else "unloaded"
            else:
                effective_state = state

            presets_payload = []
            for p in MODEL_PRESETS:
                item = p.to_dict()
                item["installed"] = bool(installed_models.get(p.id, False))
                presets_payload.append(item)

            return {
                "state": effective_state,
                "provider": settings["provider"],
                "model_id": selected_id,
                "loaded_model_id": self._loaded_model_id if proc_alive else None,
                "runtime_installed": binary_installed,
                "model_installed": model_installed,
                "ready_to_load": binary_installed and model_installed,
                "training_active": self._training_active,
                "reload_available": self._reload_available,
                "port": self._port if proc_alive else None,
                "last_load_ms": self._last_load_ms,
                "last_error": self._last_error,
                "download": self.downloader.get_progress(),
                "settings": settings,
                "presets": presets_payload,
            }

    # ------------------- Lifecycle -------------------

    def load(self, model_id: Optional[str] = None, timeout: float = 90.0) -> Dict[str, Any]:
        settings = self.get_settings()
        if settings["provider"] == "custom":
            return self.get_status()

        target_id = model_id or settings["model_id"] or DEFAULT_MODEL_ID
        preset = get_preset(target_id)
        binary = llama_server_binary(preset.runtime_flavor)
        gguf = model_file_path(preset.id)

        if not binary.is_file():
            raise AgentNotReadyError("Assistant runtime is not downloaded yet. Click Download Assistant to install it.")
        if not _is_valid_gguf(gguf):
            raise AgentNotReadyError(f"Model {preset.name} is not downloaded yet.")

        with self._lock:
            if self._training_active or self._state == "suspended_for_training":
                raise AgentSuspendedError("Assistant is paused while training is running so training gets full GPU VRAM.")
            if self._proc is not None and self._proc.poll() is None and self._loaded_model_id == preset.id:
                self._state = "ready"
                return self.get_status()
            if self._proc is not None:
                self._cleanup_proc_locked()

            self._state = "loading"
            self._last_error = None
            port = _pick_free_port(DEFAULT_PORT)
            ctx_size = int(settings.get("ctx_size") or DEFAULT_CTX_SIZE)
            kv_type = "q4_0" if ctx_size >= 16384 else "q8_0"

            cmd = [
                str(binary),
                "-m",
                str(gguf),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "-c",
                str(ctx_size),
                "-np",
                "1",
                "-ngl",
                "99",
                "-fa",
                "on",
                "-ctk",
                kv_type,
                "-ctv",
                kv_type,
                "-fitt",
                "512",
                "--jinja",
            ]
            best_dev = self._detect_best_device(binary)
            if best_dev:
                cmd.extend(["--device", best_dev])
                logger.info("Agent llama-server targeting discrete GPU device: %s", best_dev)
            if preset.reasoning_off_flag:
                if preset.runtime_flavor == "prism":
                    cmd.extend(["--reasoning-budget", "0"])
                else:
                    cmd.extend(["--reasoning", "off"])

            log_path = logs_dir() / "agent_llama_server.log"
            self._log_fh = open(log_path, "wb")
            kwargs: Dict[str, Any] = {
                "stdout": self._log_fh,
                "stderr": subprocess.STDOUT,
                "cwd": str(binary.parent),
            }
            if os.name == "nt":
                kwargs["creationflags"] = _CREATE_NO_WINDOW

            t0 = time.perf_counter()
            proc = subprocess.Popen(cmd, **kwargs)
            self._proc = proc
            self._port = port
            self._loaded_model_id = preset.id

        try:
            _wait_for_health(port, proc, timeout=timeout)
        except Exception as exc:
            with self._lock:
                self._cleanup_proc_locked()
                self._state = "error" if not self._training_active else "suspended_for_training"
                self._last_error = str(exc)
            raise RuntimeError(f"Failed to start local assistant runtime: {exc}") from exc

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        with self._lock:
            if self._training_active:
                # Training started while we were loading — yield immediately!
                self._cleanup_proc_locked()
                self._state = "suspended_for_training"
                raise AgentSuspendedError("Training started while Assistant was loading; GPU yielded to training.")
            self._state = "ready"
            self._reload_available = False
            self._last_load_ms = elapsed_ms
            self._last_error = None
        logger.info("Agent llama-server ready (%s) on port %d in %.0f ms", preset.id, port, elapsed_ms)
        return self.get_status()

    def unload(self) -> Dict[str, Any]:
        with self._lock:
            self._cleanup_proc_locked()
            if not self._training_active:
                self._state = "unloaded"
                self._reload_available = True
        return self.get_status()

    def suspend_for_training(self) -> None:
        """Stop built-in llama-server and free 100% of GPU VRAM before training starts."""
        with self._lock:
            self._training_active = True
            self._cleanup_proc_locked()
            self._state = "suspended_for_training"
            self._reload_available = False
        logger.info("Agent runtime suspended and GPU memory released for training.")

    def resume_from_training(self) -> None:
        """Mark training finished while keeping the model unloaded until the user uses it."""
        with self._lock:
            self._training_active = False
            if self._state == "suspended_for_training":
                self._state = "unloaded"
                self._reload_available = True

    def _detect_best_device(self, binary: Path) -> Optional[str]:
        key = str(binary)
        if key in self._device_cache:
            return self._device_cache[key]
        chosen: Optional[str] = None
        try:
            kwargs: Dict[str, Any] = {
                "capture_output": True,
                "text": True,
                "timeout": 6.0,
                "cwd": str(binary.parent),
            }
            if os.name == "nt":
                kwargs["creationflags"] = _CREATE_NO_WINDOW
            res = subprocess.run([str(binary), "--list-devices"], **kwargs)
            output = (res.stdout or "") + "\n" + (res.stderr or "")
            chosen = _pick_discrete_device(output)
        except Exception as exc:
            logger.debug("Device enumeration via --list-devices failed: %s", exc)
        self._device_cache[key] = chosen
        return chosen

    def _cleanup_proc_locked(self) -> None:
        proc = self._proc
        self._proc = None
        self._loaded_model_id = None
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=3.0)
            except Exception as exc:
                logger.debug("Error stopping llama-server: %s", exc)
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except Exception:
                pass
            self._log_fh = None

    # ------------------- OpenAI-Compatible Chat Completion -------------------

    def _endpoint_config(self) -> tuple[str, str, Optional[str]]:
        settings = self.get_settings()
        if settings["provider"] == "custom":
            base_url = str(settings.get("custom_base_url") or "").strip().rstrip("/")
            if not base_url:
                raise AgentNotReadyError("Custom endpoint URL is empty. Configure it in Assistant Settings.")
            model_name = str(settings.get("custom_model") or "local").strip() or "local"
            api_key = str(settings.get("custom_api_key") or "").strip() or None
            return base_url, model_name, api_key

        # Built-in mode: ensure llama-server is loaded
        if self._training_active or self._state == "suspended_for_training":
            raise AgentSuspendedError("Assistant is paused while training is running.")
        if self._proc is None or self._proc.poll() is not None:
            self.load()
        return f"http://127.0.0.1:{self._port}/v1", "local", None

    def stream_chat_completion(
        self,
        messages: List[Dict[str, Any]],
        *,
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        timeout: float = 120.0,
    ) -> Iterator[Dict[str, Any]]:
        """Yields parsed OpenAI SSE chunk dicts from either llama-server or custom endpoint."""
        base_url, model_name, api_key = self._endpoint_config()
        settings = self.get_settings()
        payload: Dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "temperature": float(settings["temperature"] if temperature is None else temperature),
            "max_tokens": int(settings["max_tokens"] if max_tokens is None else max_tokens),
            "stream": True,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        url = f"{base_url}/chat/completions"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        yield json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:400]
            raise RuntimeError(f"LLM endpoint HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Cannot reach LLM endpoint at {url}: {exc.reason}") from exc


_DEVICE_LINE_RE = re.compile(r"^\s*((?:Vulkan|CUDA|ROCm|HIP|SYCL|Metal)\d+)\s*:\s*(.+?)\s*$", re.IGNORECASE)


def _pick_discrete_device(list_devices_output: str) -> Optional[str]:
    """Select the discrete GPU (e.g. NVIDIA RTX) over an integrated GPU (e.g. AMD Radeon iGPU)."""
    devices: List[Tuple[str, str]] = []
    for line in (list_devices_output or "").splitlines():
        m = _DEVICE_LINE_RE.match(line)
        if m:
            devices.append((m.group(1), m.group(2)))
    if not devices:
        return None
    if len(devices) == 1:
        return devices[0][0]

    def _score(item: Tuple[str, str]) -> int:
        dev_id, desc = item
        low = desc.lower()
        score = 0
        if any(k in low for k in ("nvidia", "geforce", "rtx", "gtx", "quadro", "tesla", "titan")):
            score += 100
        elif any(k in low for k in ("radeon rx", "radeon pro", "radeon vii", "instinct", "intel arc")):
            score += 80
        if any(k in low for k in ("radeon(tm) graphics", "radeon graphics", "uhd graphics", "iris", "hd graphics", "microsoft basic")):
            score -= 80
        if dev_id.lower().startswith("cuda"):
            score += 20
        return score

    best = max(devices, key=_score)
    return best[0]


def _pick_free_port(preferred: int) -> int:
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return int(s.getsockname()[1])
            except OSError:
                continue
    raise RuntimeError("Could not bind a localhost port for llama-server.")


def _wait_for_health(port: int, proc: subprocess.Popen[bytes], timeout: float) -> None:
    deadline = time.monotonic() + timeout
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as r:
                body = json.loads(r.read().decode("utf-8"))
                if body.get("status") == "ok":
                    return
        except Exception:
            time.sleep(0.25)
    raise TimeoutError(f"llama-server did not report healthy within {timeout:.0f}s")


_SINGLETON_LOCK = threading.Lock()
_SINGLETON: Optional[AgentRuntime] = None


def get_agent_runtime(db: Optional[StudioDatabase] = None) -> AgentRuntime:
    global _SINGLETON
    with _SINGLETON_LOCK:
        if _SINGLETON is None:
            _SINGLETON = AgentRuntime(db=db)
        elif db is not None and _SINGLETON.db is None:
            _SINGLETON.db = db
        return _SINGLETON
