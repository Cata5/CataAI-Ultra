"""Curated 6 GB VRAM-verified local model presets and llama-server runtime config."""

from __future__ import annotations

import functools
import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..utils.paths import data_dir

LLAMA_CPP_RELEASE_TAG = "b13524"
LLAMA_CPP_WIN_CUDA_URL = (
    f"https://github.com/ggml-org/llama.cpp/releases/download/"
    f"{LLAMA_CPP_RELEASE_TAG}/llama-{LLAMA_CPP_RELEASE_TAG}-bin-win-cuda-12.4-x64.zip"
)
LLAMA_CPP_WIN_CUDART_URL = (
    f"https://github.com/ggml-org/llama.cpp/releases/download/"
    f"{LLAMA_CPP_RELEASE_TAG}/cudart-llama-bin-win-cuda-12.4-x64.zip"
)
LLAMA_CPP_WIN_VULKAN_URL = (
    f"https://github.com/ggml-org/llama.cpp/releases/download/"
    f"{LLAMA_CPP_RELEASE_TAG}/llama-{LLAMA_CPP_RELEASE_TAG}-bin-win-vulkan-x64.zip"
)
LLAMA_CPP_WIN_CPU_URL = (
    f"https://github.com/ggml-org/llama.cpp/releases/download/"
    f"{LLAMA_CPP_RELEASE_TAG}/llama-{LLAMA_CPP_RELEASE_TAG}-bin-win-cpu-x64.zip"
)
LLAMA_CPP_MAC_ARM_URL = (
    f"https://github.com/ggml-org/llama.cpp/releases/download/"
    f"{LLAMA_CPP_RELEASE_TAG}/llama-{LLAMA_CPP_RELEASE_TAG}-bin-macos-arm64.tar.gz"
)
LLAMA_CPP_LINUX_VULKAN_URL = (
    f"https://github.com/ggml-org/llama.cpp/releases/download/"
    f"{LLAMA_CPP_RELEASE_TAG}/llama-{LLAMA_CPP_RELEASE_TAG}-bin-ubuntu-vulkan-x64.tar.gz"
)

# PrismML fork of llama.cpp required for PQ2_0 / PTQ1_0 ternary kernels and MTP draft heads.
PRISM_LLAMA_RELEASE_TAG = "prism-b12389-d9963a7"
PRISM_LLAMA_WIN_CUDA_URL = (
    f"https://github.com/PrismML-Eng/llama.cpp/releases/download/"
    f"{PRISM_LLAMA_RELEASE_TAG}/llama-{PRISM_LLAMA_RELEASE_TAG}-bin-win-cuda-12.4-x64.zip"
)
PRISM_LLAMA_WIN_CUDART_URL = (
    f"https://github.com/PrismML-Eng/llama.cpp/releases/download/"
    f"{PRISM_LLAMA_RELEASE_TAG}/cudart-llama-bin-win-cuda-12.4-x64.zip"
)
PRISM_LLAMA_WIN_VULKAN_URL = (
    f"https://github.com/PrismML-Eng/llama.cpp/releases/download/"
    f"{PRISM_LLAMA_RELEASE_TAG}/llama-{PRISM_LLAMA_RELEASE_TAG}-bin-win-vulkan-x64.zip"
)
PRISM_LLAMA_MAC_ARM_URL = (
    f"https://github.com/PrismML-Eng/llama.cpp/releases/download/"
    f"{PRISM_LLAMA_RELEASE_TAG}/llama-{PRISM_LLAMA_RELEASE_TAG}-bin-macos-arm64.tar.gz"
)
PRISM_LLAMA_LINUX_VULKAN_URL = (
    f"https://github.com/PrismML-Eng/llama.cpp/releases/download/"
    f"{PRISM_LLAMA_RELEASE_TAG}/llama-{PRISM_LLAMA_RELEASE_TAG}-bin-ubuntu-vulkan-x64.tar.gz"
)

DEFAULT_MODEL_ID = "qwen3.5-4b"
DEFAULT_CTX_SIZE = 32768
DEFAULT_PORT = 18091


@dataclass(frozen=True)
class ModelPreset:
    id: str
    name: str
    badge: str
    architecture: str
    description: str
    repo_id: str
    filename: str
    size_gb: float
    est_vram_gb: float
    measured_tg_tps: float
    license: str
    reasoning_off_flag: bool = True
    runtime_flavor: str = "upstream"  # "upstream" | "prism"

    def download_url(self) -> str:
        return f"https://huggingface.co/{self.repo_id}/resolve/main/{self.filename}"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


MODEL_PRESETS: List[ModelPreset] = [
    ModelPreset(
        id="qwen3.5-4b",
        name="Qwen3.5 4B (Q4_K_M)",
        badge="Recommended",
        architecture="3:1 Gated DeltaNet + Full Attention",
        description="Best all-around balance: 8/8 tool accuracy, ~59 tok/s, ~2.9 GB VRAM (coexists with Academy on 6 GB), strong EN & RO.",
        repo_id="unsloth/Qwen3.5-4B-GGUF",
        filename="Qwen3.5-4B-Q4_K_M.gguf",
        size_gb=2.55,
        est_vram_gb=2.9,
        measured_tg_tps=59.0,
        license="Apache-2.0",
        reasoning_off_flag=True,
    ),
    ModelPreset(
        id="gemma-4-e2b",
        name="Gemma 4 E2B (Q4_K_M)",
        badge="Low VRAM / Best RO",
        architecture="Per-Layer Embeddings (5.1B total / 2.3B eff.)",
        description="8/8 tool accuracy, only ~1.6 GB dedicated VRAM (PLE stays in RAM), strongest native Romanian tutoring.",
        repo_id="unsloth/gemma-4-E2B-it-GGUF",
        filename="gemma-4-E2B-it-Q4_K_M.gguf",
        size_gb=2.89,
        est_vram_gb=1.6,
        measured_tg_tps=39.0,
        license="Apache-2.0",
        reasoning_off_flag=True,
    ),
    ModelPreset(
        id="granite-4.0-h-micro",
        name="IBM Granite 4.0-H Micro (Q4_K_M)",
        badge="Fastest / Lightest",
        architecture="Hybrid Mamba-2 SSM + Transformer (3B)",
        description="Smallest download (1.81 GB), fastest decode (~79 tok/s), ~2.1 GB VRAM. Great for quick diagnostics.",
        repo_id="ibm-granite/granite-4.0-h-micro-GGUF",
        filename="granite-4.0-h-micro-Q4_K_M.gguf",
        size_gb=1.81,
        est_vram_gb=2.1,
        measured_tg_tps=79.0,
        license="Apache-2.0",
        reasoning_off_flag=False,
    ),
    ModelPreset(
        id="ternary-bonsai-2-9b",
        name="Ternary Bonsai 2 9B (PQ2_0 · PrismML)",
        badge="9B Ternary (6 GB)",
        architecture="Qwen3.5-9B Ternary {-1, 0, +1} + PrismML llama.cpp",
        description="9B ternary model packed to 2.25 GiB (~3.1 GB VRAM at 8K ctx). Uses PrismML's llama.cpp fork (27.6 MB download).",
        repo_id="prism-ml/Ternary-Bonsai-2-9B-gguf",
        filename="Ternary-Bonsai-2-9B-PQ2_0.gguf",
        size_gb=2.25,
        est_vram_gb=3.1,
        measured_tg_tps=45.0,
        license="Apache-2.0",
        reasoning_off_flag=True,
        runtime_flavor="prism",
    ),
    ModelPreset(
        id="ternary-bonsai-2.5-27b",
        name="Ternary Bonsai 2.5 27B (PTQ1_0 · PrismML)",
        badge="27B Agentic (8 GB+)",
        architecture="Qwen3.8-27B Ternary 1.76 bpw + PrismML llama.cpp",
        description="Flagship 27B ternary agentic model (5.58 GiB). Requires 8–10 GB+ VRAM for full GPU offload; spills to RAM on 6 GB.",
        repo_id="prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
        filename="Ternary-Bonsai-2.5-27B-PTQ1_0.gguf",
        size_gb=5.58,
        est_vram_gb=8.0,
        measured_tg_tps=30.0,
        license="Apache-2.0",
        reasoning_off_flag=True,
        runtime_flavor="prism",
    ),
    ModelPreset(
        id="nanbeige-4.3-3b",
        name="Nanbeige 4.3 3B (Q4_K_M)",
        badge="Deep Reasoning",
        architecture="Looped Transformer (22×2 layers) + OPD",
        description="Deepest English ML diagnostic prose distilled from 33B teacher (~39 tok/s, ~3.1 GB VRAM; English-focused).",
        repo_id="Nanbeige/Nanbeige4.3-3B-GGUF",
        filename="Nanbeige4.3-3B-Q4_K_M.gguf",
        size_gb=2.60,
        est_vram_gb=3.1,
        measured_tg_tps=39.0,
        license="Apache-2.0",
        reasoning_off_flag=True,
    ),
]

PRESET_BY_ID: Dict[str, ModelPreset] = {p.id: p for p in MODEL_PRESETS}


def get_preset(model_id: Optional[str]) -> ModelPreset:
    return PRESET_BY_ID.get(str(model_id or DEFAULT_MODEL_ID), PRESET_BY_ID[DEFAULT_MODEL_ID])


@functools.lru_cache(maxsize=1)
def has_nvidia_gpu() -> bool:
    """Return True if an NVIDIA GPU driver (nvidia-smi) is available on this host."""
    if platform.system() not in ("Windows", "Linux"):
        return False
    smi = shutil.which("nvidia-smi")
    if not smi:
        return False
    try:
        kwargs: Dict[str, Any] = {
            "capture_output": True,
            "text": True,
            "timeout": 4.0,
        }
        if os.name == "nt":
            kwargs["creationflags"] = 0x08000000
        res = subprocess.run([smi, "--query-gpu=name", "--format=csv,noheader"], **kwargs)
        return res.returncode == 0 and bool((res.stdout or "").strip())
    except Exception:
        return False


def preferred_gpu_backend() -> str:
    """Prefer native CUDA on Windows NVIDIA GPUs (much faster for PTQ1_0/ternary), else Vulkan."""
    override = os.environ.get("LLMMAKER_AGENT_BACKEND", "").strip().lower()
    if override in ("cuda", "vulkan"):
        return override
    if platform.system() == "Windows" and has_nvidia_gpu():
        return "cuda"
    return "vulkan"


def agent_runtime_dir(flavor: str = "upstream", backend: Optional[str] = None) -> Path:
    base = "llama-prism" if flavor == "prism" else "llama"
    folder = f"{base}-cuda" if backend == "cuda" else base
    path = data_dir() / "runtime" / folder
    path.mkdir(parents=True, exist_ok=True)
    return path


def agent_models_dir() -> Path:
    path = data_dir() / "models" / "agent"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _find_llama_binary_in(rt_dir: Path, name: str) -> Optional[Path]:
    direct = rt_dir / name
    if direct.is_file():
        return direct
    if rt_dir.is_dir():
        for candidate in rt_dir.rglob(name):
            if candidate.is_file():
                return candidate
    return None


def llama_server_binary(flavor: str = "upstream", backend: Optional[str] = None) -> Path:
    name = "llama-server.exe" if platform.system() == "Windows" else "llama-server"
    if backend is not None:
        rt_dir = agent_runtime_dir(flavor, backend=backend)
        return _find_llama_binary_in(rt_dir, name) or (rt_dir / name)

    pref = preferred_gpu_backend()
    # Prefer native CUDA runtime when installed; fall back to existing Vulkan runtime if present.
    order = ["cuda", "vulkan"] if pref == "cuda" else ["vulkan"]
    for b in order:
        rt_dir = agent_runtime_dir(flavor, backend=b)
        found = _find_llama_binary_in(rt_dir, name)
        if found is not None:
            return found
    return agent_runtime_dir(flavor, backend=pref) / name


def model_file_path(model_id: str) -> Path:
    preset = get_preset(model_id)
    return agent_models_dir() / preset.filename


def platform_llama_archive_urls(flavor: str = "upstream", backend: Optional[str] = None) -> List[str]:
    sys_name = platform.system()
    use_backend = backend or preferred_gpu_backend()
    if flavor == "prism":
        if sys_name == "Windows":
            if use_backend == "cuda":
                return [PRISM_LLAMA_WIN_CUDA_URL, PRISM_LLAMA_WIN_CUDART_URL]
            return [PRISM_LLAMA_WIN_VULKAN_URL]
        if sys_name == "Darwin":
            return [PRISM_LLAMA_MAC_ARM_URL]
        return [PRISM_LLAMA_LINUX_VULKAN_URL]
    if sys_name == "Windows":
        if use_backend == "cuda":
            return [LLAMA_CPP_WIN_CUDA_URL, LLAMA_CPP_WIN_CUDART_URL]
        return [LLAMA_CPP_WIN_VULKAN_URL]
    if sys_name == "Darwin":
        return [LLAMA_CPP_MAC_ARM_URL]
    return [LLAMA_CPP_LINUX_VULKAN_URL]


def platform_llama_archive_url(flavor: str = "upstream") -> str:
    return platform_llama_archive_urls(flavor)[0]


def default_agent_settings() -> Dict[str, Any]:
    return {
        "provider": "builtin",  # "builtin" | "custom"
        "model_id": DEFAULT_MODEL_ID,
        "ctx_size": DEFAULT_CTX_SIZE,
        "custom_base_url": "http://127.0.0.1:11434/v1",
        "custom_model": "",
        "custom_api_key": "",
        "temperature": 0.2,
        "max_tokens": 2048,
    }
