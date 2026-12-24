"""On-demand downloader for llama-server (Vulkan) and curated GGUF presets."""

from __future__ import annotations

import logging
import os
import tarfile
import threading
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, Optional

from .config import (
    DEFAULT_MODEL_ID,
    agent_models_dir,
    agent_runtime_dir,
    get_preset,
    llama_server_binary,
    model_file_path,
    platform_llama_archive_urls,
    preferred_gpu_backend,
)

logger = logging.getLogger(__name__)

_USER_AGENT = "NeuralFoundry-Agent/0.2"
_CHUNK_BYTES = 1024 * 1024  # 1 MiB


class DownloadCancelledError(RuntimeError):
    """Raised when the user cancels an active download."""


class AgentDownloader:
    """Thread-safe background downloader with progress reporting and safe extraction."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._progress: Dict[str, Any] = {
            "active": False,
            "phase": "idle",
            "model_id": DEFAULT_MODEL_ID,
            "downloaded_bytes": 0,
            "total_bytes": 0,
            "pct": 0.0,
            "message": "",
            "error": None,
            "started_at": None,
            "finished_at": None,
        }

    def get_progress(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._progress)

    def is_running(self) -> bool:
        with self._lock:
            return bool(self._progress["active"])

    def cancel(self) -> None:
        self._cancel.set()

    def _update(self, **kwargs: Any) -> None:
        with self._lock:
            self._progress.update(kwargs)

    def start_download(self, model_id: str = DEFAULT_MODEL_ID, *, blocking: bool = False) -> Dict[str, Any]:
        preset = get_preset(model_id)
        with self._lock:
            if self._progress["active"]:
                return dict(self._progress)
            self._cancel.clear()
            self._progress.update(
                active=True,
                phase="starting",
                model_id=preset.id,
                downloaded_bytes=0,
                total_bytes=0,
                pct=0.0,
                message=f"Preparing {preset.name}...",
                error=None,
                started_at=time.time(),
                finished_at=None,
            )

        if blocking:
            self._run_download(preset.id)
            return self.get_progress()

        self._thread = threading.Thread(target=self._run_download, args=(preset.id,), daemon=True)
        self._thread.start()
        return self.get_progress()

    def _run_download(self, model_id: str) -> None:
        preset = get_preset(model_id)
        try:
            flavor = preset.runtime_flavor
            if not llama_server_binary(flavor).is_file():
                self._download_llama_runtime(flavor)
            target_gguf = model_file_path(preset.id)
            if not _is_valid_gguf(target_gguf):
                self._download_file(
                    url=preset.download_url(),
                    dest=target_gguf,
                    phase="downloading_model",
                    label=f"Downloading {preset.name} ({preset.size_gb:.2f} GB)...",
                )
                if not _is_valid_gguf(target_gguf):
                    target_gguf.unlink(missing_ok=True)
                    raise RuntimeError("Downloaded file failed GGUF header verification.")
            self._update(
                active=False,
                phase="completed",
                pct=100.0,
                message=f"{preset.name} is ready.",
                error=None,
                finished_at=time.time(),
            )
        except DownloadCancelledError:
            self._update(
                active=False,
                phase="cancelled",
                message="Download cancelled.",
                error=None,
                finished_at=time.time(),
            )
        except Exception as exc:
            logger.error("Agent download failed for %s: %s", preset.id, exc)
            self._update(
                active=False,
                phase="error",
                message=f"Download failed: {exc}",
                error=str(exc),
                finished_at=time.time(),
            )

    def _download_llama_runtime(self, flavor: str = "upstream") -> None:
        backend = preferred_gpu_backend()
        urls = platform_llama_archive_urls(flavor, backend=backend)
        rt_dir = agent_runtime_dir(flavor, backend=backend)
        backend_label = "CUDA 12.4" if backend == "cuda" else "Vulkan"
        for idx, url in enumerate(urls, start=1):
            archive_name = url.rsplit("/", 1)[-1]
            archive_path = rt_dir / archive_name
            part_suffix = f" ({idx}/{len(urls)})" if len(urls) > 1 else ""
            label = (
                f"Downloading PrismML llama-server {backend_label} runtime{part_suffix}..."
                if flavor == "prism"
                else f"Downloading llama-server {backend_label} runtime{part_suffix}..."
            )
            self._download_file(
                url=url,
                dest=archive_path,
                phase="downloading_runtime",
                label=label,
            )
            self._update(phase="extracting_runtime", message=f"Extracting {archive_name}...")
            try:
                _safe_extract(archive_path, rt_dir)
            finally:
                archive_path.unlink(missing_ok=True)

        binary = llama_server_binary(flavor, backend=backend)
        if not binary.is_file():
            raise RuntimeError(f"llama-server executable not found in {rt_dir} after extraction.")
        if os.name != "nt":
            binary.chmod(binary.stat().st_mode | 0o755)

    def _download_file(self, *, url: str, dest: Path, phase: str, label: str) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dest.with_name(dest.name + ".part")
        existing = tmp_path.stat().st_size if tmp_path.is_file() else 0

        headers = {"User-Agent": _USER_AGENT}
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"

        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=60) as resp:
            status = getattr(resp, "status", 200)
            if status == 206:
                content_len = int(resp.headers.get("Content-Length") or 0)
                total = existing + content_len
                mode = "ab"
                downloaded = existing
            else:
                total = int(resp.headers.get("Content-Length") or 0)
                mode = "wb"
                downloaded = 0

            self._update(
                phase=phase,
                downloaded_bytes=downloaded,
                total_bytes=total,
                pct=round((downloaded / total) * 100.0, 1) if total > 0 else 0.0,
                message=label,
            )

            with open(tmp_path, mode) as out:
                while True:
                    if self._cancel.is_set():
                        raise DownloadCancelledError()
                    chunk = resp.read(_CHUNK_BYTES)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
                    pct = round((downloaded / total) * 100.0, 1) if total > 0 else 0.0
                    self._update(downloaded_bytes=downloaded, total_bytes=total, pct=pct)

        os.replace(tmp_path, dest)


def _is_valid_gguf(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 1024 * 1024:
        return False
    try:
        with open(path, "rb") as fh:
            return fh.read(4) == b"GGUF"
    except OSError:
        return False


def _safe_extract(archive_path: Path, target_dir: Path) -> None:
    resolved_root = target_dir.resolve()
    name = archive_path.name.lower()
    if name.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            for member in zf.infolist():
                out_path = (resolved_root / member.filename).resolve()
                if not str(out_path).startswith(str(resolved_root)):
                    raise RuntimeError(f"Unsafe zip member path: {member.filename}")
            zf.extractall(resolved_root)
    elif name.endswith(".tar.gz") or name.endswith(".tgz"):
        with tarfile.open(archive_path, "r:gz") as tf:
            for member in tf.getmembers():
                out_path = (resolved_root / member.name).resolve()
                if not str(out_path).startswith(str(resolved_root)):
                    raise RuntimeError(f"Unsafe tar member path: {member.name}")
            tf.extractall(resolved_root)
    else:
        raise RuntimeError(f"Unsupported runtime archive format: {archive_path.name}")


def installed_models_map() -> Dict[str, bool]:
    from .config import MODEL_PRESETS

    return {p.id: _is_valid_gguf(agent_models_dir() / p.filename) for p in MODEL_PRESETS}
