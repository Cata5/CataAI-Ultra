"""Dedicated pretrained GPT-2 Small loader (openai-community/gpt2)."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
from transformers import AutoTokenizer, GPT2LMHeadModel

from .gpt2_config import DEFAULT_MODEL_ID, Gpt2Config

logger = logging.getLogger(__name__)


class Gpt2LoadError(RuntimeError):
    """Raised when pretrained GPT-2 weights or tokenizer cannot be loaded or verified."""


@dataclass
class LoadedGpt2Bundle:
    model: GPT2LMHeadModel
    tokenizer: Any
    config: Gpt2Config
    device: torch.device
    dtype: torch.dtype
    load_time_ms: float
    used_safetensors: bool
    sdpa_backends: Dict[str, bool]


def select_device_and_dtype(
    prefer_device: Optional[str] = None,
    prefer_dtype: Optional[str] = None,
) -> Tuple[torch.device, torch.dtype]:
    """Select target inference device and default precision (FP16 on CUDA, FP32 on CPU)."""
    if prefer_device:
        device = torch.device(prefer_device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    if device.type == "cuda":
        if prefer_dtype == "bf16" and torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16
        elif prefer_dtype == "fp32":
            dtype = torch.float32
        else:
            dtype = torch.float16
    else:
        dtype = torch.float32
    return device, dtype


def detect_sdpa_backends(device: torch.device) -> Dict[str, bool]:
    """Inspect PyTorch SDPA backend availability on the active hardware."""
    if device.type != "cuda":
        return {"flash": False, "mem_efficient": False, "math": True}
    return {
        "flash": bool(torch.backends.cuda.flash_sdp_enabled()),
        "mem_efficient": bool(torch.backends.cuda.mem_efficient_sdp_enabled()),
        "math": bool(torch.backends.cuda.math_sdp_enabled()),
    }


def verify_gpt2_checkpoint(model: GPT2LMHeadModel, tokenizer: Any, config: Gpt2Config) -> None:
    """Verify exact GPT-2 Small architecture, Conv1D shapes, and tied weights."""
    config.validate()

    if int(tokenizer.vocab_size) != config.vocab_size:
        raise Gpt2LoadError(
            f"Tokenizer vocab_size={tokenizer.vocab_size} does not match model vocab_size={config.vocab_size}"
        )
    if int(tokenizer.eos_token_id) != config.eos_token_id:
        raise Gpt2LoadError(
            f"Tokenizer eos_token_id={tokenizer.eos_token_id} does not match expected {config.eos_token_id}"
        )

    transformer = model.transformer
    if len(transformer.h) != config.n_layers:
        raise Gpt2LoadError(f"Expected {config.n_layers} transformer blocks, got {len(transformer.h)}")

    # Verify Conv1D projection orientation on block 0: Conv1D stores (in_features, out_features)
    block0 = transformer.h[0]
    c_attn_shape = tuple(block0.attn.c_attn.weight.shape)
    if c_attn_shape != (config.hidden_size, 3 * config.hidden_size):
        raise Gpt2LoadError(f"Unexpected Conv1D c_attn shape {c_attn_shape}, expected (768, 2304)")

    c_proj_shape = tuple(block0.attn.c_proj.weight.shape)
    if c_proj_shape != (config.hidden_size, config.hidden_size):
        raise Gpt2LoadError(f"Unexpected Conv1D attn.c_proj shape {c_proj_shape}, expected (768, 768)")

    c_fc_shape = tuple(block0.mlp.c_fc.weight.shape)
    if c_fc_shape != (config.hidden_size, config.intermediate_size):
        raise Gpt2LoadError(f"Unexpected Conv1D mlp.c_fc shape {c_fc_shape}, expected (768, 3072)")

    mlp_proj_shape = tuple(block0.mlp.c_proj.weight.shape)
    if mlp_proj_shape != (config.intermediate_size, config.hidden_size):
        raise Gpt2LoadError(f"Unexpected Conv1D mlp.c_proj shape {mlp_proj_shape}, expected (3072, 768)")

    if model.lm_head.weight.data_ptr() != transformer.wte.weight.data_ptr():
        raise Gpt2LoadError("Expected lm_head.weight to be tied to transformer.wte.weight")


def load_gpt2_tokenizer(model_id: str = DEFAULT_MODEL_ID) -> Any:
    """Load the CPU GPT-2 tokenizer, preferring local cache."""
    for local_only in (True, False):
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=local_only)
            return tokenizer
        except Exception as exc:
            if not local_only:
                raise Gpt2LoadError(f"Failed to load GPT-2 tokenizer '{model_id}': {exc}") from exc
    raise Gpt2LoadError(f"Failed to load GPT-2 tokenizer '{model_id}'")


def load_gpt2_bundle(
    model_id: str = DEFAULT_MODEL_ID,
    *,
    prefer_device: Optional[str] = None,
    prefer_dtype: Optional[str] = None,
    compile_model: bool = False,
) -> LoadedGpt2Bundle:
    """Load pretrained GPT-2 Small from Hugging Face cache/hub onto the inference device."""
    start = time.perf_counter()
    device, dtype = select_device_and_dtype(prefer_device, prefer_dtype)

    tokenizer = load_gpt2_tokenizer(model_id)

    model: Optional[GPT2LMHeadModel] = None
    used_safetensors = False
    last_exc: Optional[Exception] = None

    # Prefer local cache first, then allow hub download; prefer safetensors over pickle.
    attempts = [
        {"local_files_only": True, "use_safetensors": True},
        {"local_files_only": True, "use_safetensors": False},
        {"local_files_only": False, "use_safetensors": True},
        {"local_files_only": False, "use_safetensors": False},
    ]
    for opts in attempts:
        try:
            model = GPT2LMHeadModel.from_pretrained(
                model_id,
                torch_dtype=dtype,
                attn_implementation="sdpa",
                low_cpu_mem_usage=True,
                **opts,
            )
            used_safetensors = bool(opts["use_safetensors"])
            break
        except Exception as exc:
            last_exc = exc

    if model is None:
        raise Gpt2LoadError(
            f"Unable to load pretrained GPT-2 Small weights from '{model_id}': {last_exc}"
        ) from last_exc

    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    model.to(device)

    if compile_model and hasattr(torch, "compile") and device.type == "cuda":
        model = torch.compile(model, mode="reduce-overhead")  # type: ignore[assignment]

    total_params = sum(p.numel() for p in model.parameters())
    config = Gpt2Config.from_hf_config(model.config, model_id=model_id, total_parameters=total_params)
    verify_gpt2_checkpoint(model, tokenizer, config)

    load_time_ms = round((time.perf_counter() - start) * 1000.0, 2)
    sdpa_backends = detect_sdpa_backends(device)
    logger.info(
        "Loaded pretrained GPT-2 Small (%s) on %s [%s, safetensors=%s] in %.1f ms",
        model_id,
        device,
        dtype,
        used_safetensors,
        load_time_ms,
    )
    return LoadedGpt2Bundle(
        model=model,
        tokenizer=tokenizer,
        config=config,
        device=device,
        dtype=dtype,
        load_time_ms=load_time_ms,
        used_safetensors=used_safetensors,
        sdpa_backends=sdpa_backends,
    )
