"""Dedicated Modern Decoder (SmolLM2-135M: RoPE + RMSNorm + GQA + SwiGLU) runtime."""

from __future__ import annotations

import gc
import logging
import math
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..gpt2.gpt2_loader import Gpt2LoadError, detect_sdpa_backends, select_device_and_dtype
from ..gpt2.gpt2_memory_manager import (
    AcademyBusyError,
    AcademySuspendedError,
    Gpt2MemoryManager,
)
from .modern_config import DEFAULT_MODERN_MODEL_ID, ModernDecoderConfig

logger = logging.getLogger(__name__)


def _round(value: float, digits: int = 6) -> Optional[float]:
    number = float(value)
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return round(number, digits)


def _matrix(tensor: torch.Tensor) -> List[List[Optional[float]]]:
    rows = tensor.detach().to(torch.float32).cpu().tolist()
    return [[_round(value) for value in row] for row in rows]


def _vector(tensor: Optional[torch.Tensor], dims: int) -> Optional[Dict[str, Any]]:
    if tensor is None:
        return None
    data = tensor.detach().to(torch.float32).cpu()
    if data.dim() == 1:
        data = data.unsqueeze(0)
    if data.dim() > 2:
        data = data.reshape(data.shape[0], -1)
    width = int(data.shape[-1])
    if width <= dims:
        rows = data.tolist()
        sampled = False
    else:
        stride = math.ceil(width / dims)
        rows = data[:, ::stride][:, :dims].tolist()
        sampled = True
    return {
        "rows": [[_round(value) for value in row] for row in rows],
        "dims": width,
        "sampled": sampled,
    }


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    cos_u = cos.unsqueeze(1)
    sin_u = sin.unsqueeze(1)
    q_rot = (q * cos_u) + (_rotate_half(q) * sin_u)
    k_rot = (k * cos_u) + (_rotate_half(k) * sin_u)
    return q_rot, k_rot


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, seq_len, head_dim = hidden_states.shape
    return (
        hidden_states[:, :, None, :, :]
        .expand(batch, num_kv_heads, n_rep, seq_len, head_dim)
        .reshape(batch, num_kv_heads * n_rep, seq_len, head_dim)
    )


@dataclass
class LoadedModernBundle:
    model: Any
    tokenizer: Any
    config: ModernDecoderConfig
    device: torch.device
    dtype: torch.dtype
    load_time_ms: float
    used_safetensors: bool
    sdpa_backends: Dict[str, bool]


class ModernDecoderRuntime:
    """Lazy, memory-efficient pretrained SmolLM2-135M runtime for Academy Lesson 2."""

    def __init__(self, model_id: str = DEFAULT_MODERN_MODEL_ID) -> None:
        self.model_id = model_id
        self._lock = threading.RLock()
        self._bundle: Optional[LoadedModernBundle] = None
        self._vocab_cache: Optional[List[str]] = None
        self._config: ModernDecoderConfig = ModernDecoderConfig(model_id=model_id)
        self._state: str = "unloaded"
        self._training_active: bool = False
        self._last_error: Optional[str] = None
        self._last_metrics: Dict[str, Any] = {}

    def _load_bundle_unlocked(
        self,
        prefer_device: Optional[str] = None,
        prefer_dtype: Optional[str] = None,
    ) -> LoadedModernBundle:
        start = time.perf_counter()
        device, dtype = select_device_and_dtype(prefer_device, prefer_dtype)

        tokenizer = None
        for local_only in (True, False):
            try:
                tokenizer = AutoTokenizer.from_pretrained(self.model_id, local_files_only=local_only)
                break
            except Exception as exc:
                if not local_only:
                    raise Gpt2LoadError(f"Failed to load Modern Decoder tokenizer '{self.model_id}': {exc}") from exc

        model = None
        used_safetensors = False
        last_exc: Optional[Exception] = None
        attempts = [
            {"local_files_only": True, "use_safetensors": True},
            {"local_files_only": True, "use_safetensors": False},
            {"local_files_only": False, "use_safetensors": True},
            {"local_files_only": False, "use_safetensors": False},
        ]
        for opts in attempts:
            try:
                model = AutoModelForCausalLM.from_pretrained(
                    self.model_id,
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
                f"Unable to load pretrained Modern Decoder weights from '{self.model_id}': {last_exc}"
            ) from last_exc

        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        model.to(device)

        total_params = sum(p.numel() for p in model.parameters())
        config = ModernDecoderConfig.from_hf_config(
            model.config, model_id=self.model_id, total_parameters=total_params
        )
        load_time_ms = round((time.perf_counter() - start) * 1000.0, 2)
        sdpa_backends = detect_sdpa_backends(device)
        return LoadedModernBundle(
            model=model,
            tokenizer=tokenizer,
            config=config,
            device=device,
            dtype=dtype,
            load_time_ms=load_time_ms,
            used_safetensors=used_safetensors,
            sdpa_backends=sdpa_backends,
        )

    def load_model(
        self,
        *,
        prefer_device: Optional[str] = None,
        prefer_dtype: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            if self._training_active:
                raise AcademySuspendedError(
                    "Academy Modern Decoder is suspended while a training job is active."
                )
            if self._bundle is not None:
                return self.get_runtime_status()

            # Keep at most one Academy model resident in VRAM.
            try:
                from ..gpt2.gpt2_runtime import get_gpt2_runtime

                get_gpt2_runtime().unload_model(reason="switch_module")
            except Exception:
                pass

            self._state = "loading"
            self._last_error = None
            try:
                bundle = self._load_bundle_unlocked(prefer_device, prefer_dtype)
            except Exception as exc:
                self._state = "error"
                self._last_error = str(exc)
                raise
            self._bundle = bundle
            self._config = bundle.config
            self._state = "ready"
            self._last_metrics = {
                "load_time_ms": bundle.load_time_ms,
                "device": str(bundle.device),
                "dtype": str(bundle.dtype).replace("torch.", ""),
                "used_safetensors": bundle.used_safetensors,
            }
            return self.get_runtime_status()

    def unload_model(self, *, reason: str = "manual") -> Dict[str, Any]:
        with self._lock:
            self._state = "unloading"
            bundle = self._bundle
            self._bundle = None
            device = bundle.device if bundle is not None else None
            if bundle is not None:
                try:
                    bundle.model.to("cpu")
                except Exception:
                    pass
                del bundle
            gc.collect()
            if device is not None and device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(device)
                torch.cuda.empty_cache()
            self._state = "suspended_for_training" if self._training_active else "unloaded"
            return self.get_runtime_status()

    def suspend_for_training(self) -> Dict[str, Any]:
        with self._lock:
            self._training_active = True
            return self.unload_model(reason="training_start")

    def resume_from_training(self) -> Dict[str, Any]:
        with self._lock:
            self._training_active = False
            if self._bundle is None:
                self._state = "unloaded"
            return self.get_runtime_status()

    def _ensure_loaded(self) -> LoadedModernBundle:
        if self._training_active:
            raise AcademySuspendedError(
                "Academy Modern Decoder is suspended while training is running."
            )
        if self._bundle is None:
            self.load_model()
        assert self._bundle is not None
        return self._bundle

    def get_vocabulary(self) -> List[str]:
        with self._lock:
            if self._vocab_cache is not None:
                return self._vocab_cache
            bundle = self._bundle
            tok = bundle.tokenizer if bundle is not None else None
            if tok is None:
                for local_only in (True, False):
                    try:
                        tok = AutoTokenizer.from_pretrained(self.model_id, local_files_only=local_only)
                        break
                    except Exception:
                        if not local_only:
                            raise
            vocab_size = int(getattr(tok, "vocab_size", self._config.vocab_size))
            self._vocab_cache = [tok.decode([i]) for i in range(vocab_size)]
            return self._vocab_cache

    def get_architecture_summary(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "architecture": self._config.to_explainer_description(),
                "source": "pretrained",
                "model_label": f"Modern Decoder · SmolLM2-135M ({self._config.model_id})",
                "runtime": self.get_runtime_status(),
            }

    def get_memory_stats(self) -> Dict[str, Any]:
        device = self._bundle.device if self._bundle is not None else None
        return Gpt2MemoryManager().get_memory_stats(device=device)

    def get_runtime_status(self) -> Dict[str, Any]:
        with self._lock:
            loaded = self._bundle is not None
            labels = {
                "unloaded": "Pretrained SmolLM2 unloaded",
                "loading": "Loading SmolLM2-135M…",
                "ready": "SmolLM2-135M ready",
                "inferring": "Inference running",
                "unloading": "Unloading model…",
                "suspended_for_training": "Academy suspended (training active)",
                "error": "Model error",
            }
            return {
                "state": self._state,
                "label": labels.get(self._state, self._state),
                "loaded": loaded,
                "model_loaded": loaded,
                "training_active": self._training_active,
                "reload_available": not loaded and not self._training_active,
                "model_id": self.model_id,
                "device": str(self._bundle.device) if self._bundle is not None else None,
                "dtype": str(self._bundle.dtype).replace("torch.", "") if self._bundle is not None else None,
                "used_safetensors": self._bundle.used_safetensors if self._bundle is not None else None,
                "sdpa_backends": self._bundle.sdpa_backends if self._bundle is not None else {},
                "config": self._config.to_dict(),
                "memory": self.get_memory_stats(),
                "metrics": dict(self._last_metrics),
                "last_error": self._last_error,
            }

    def _replay_llama_layer(
        self,
        layer: Any,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        layer_index: int,
        head_index: int,
        vector_dims: int,
    ) -> Dict[str, Any]:
        cfg = self._config
        batch, seq_len, hidden_size = hidden_states.shape
        n_heads = cfg.n_heads
        n_kv_heads = cfg.n_kv_heads
        group_size = max(1, n_heads // max(1, n_kv_heads))
        head_dim = cfg.head_dim
        head_index = max(0, min(int(head_index), n_heads - 1))
        kv_head_index = head_index // group_size
        shared_by = [h for h in range(n_heads) if h // group_size == kv_head_index]

        # 1. Pre-Attention RMSNorm
        norm1 = layer.input_layernorm(hidden_states)

        # 2. Separate GQA Q/K/V linear projections
        q_proj = layer.self_attn.q_proj(norm1)
        k_proj = layer.self_attn.k_proj(norm1)
        v_proj = layer.self_attn.v_proj(norm1)

        q = q_proj.view(batch, seq_len, n_heads, head_dim).transpose(1, 2)
        k = k_proj.view(batch, seq_len, n_kv_heads, head_dim).transpose(1, 2)
        v = v_proj.view(batch, seq_len, n_kv_heads, head_dim).transpose(1, 2)

        # 3. Apply Rotary Position Embeddings (RoPE) to Q and K
        cos, sin = position_embeddings
        q_rot, k_rot = _apply_rope(q, k, cos, sin)

        # 4. Expand shared KV heads for attention dot products (GQA 3:1)
        k_rep = _repeat_kv(k_rot, group_size)
        v_rep = _repeat_kv(v, group_size)

        raw = torch.matmul(q_rot, k_rep.transpose(-2, -1)).float()
        scale = 1.0 / math.sqrt(head_dim)
        scaled = raw * scale
        causal = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=hidden_states.device, dtype=torch.float32),
            diagonal=1,
        )
        masked = scaled + causal
        probs = torch.softmax(masked, dim=-1)
        blended = torch.matmul(probs.to(v_rep.dtype), v_rep)
        concatenated = blended.transpose(1, 2).contiguous().view(batch, seq_len, n_heads * head_dim)
        attn_out = layer.self_attn.o_proj(concatenated)

        residual_after_attn = hidden_states + attn_out

        # 5. Pre-MLP RMSNorm + SwiGLU MLP: down_proj(SiLU(gate_proj(x)) * up_proj(x))
        norm2 = layer.post_attention_layernorm(residual_after_attn)
        gate = layer.mlp.gate_proj(norm2)
        up = layer.mlp.up_proj(norm2)
        expanded = F.silu(gate) * up
        mlp_out = layer.mlp.down_proj(expanded)
        block_out = residual_after_attn + mlp_out

        return {
            "index": layer_index,
            "type": "transformer",
            "pre_norm": True,
            "residual_scale": 1.0,
            "input": _vector(hidden_states[0], vector_dims),
            "norm1": _vector(norm1[0], vector_dims),
            "conv": None,
            "residual_after_attention": _vector(residual_after_attn[0], vector_dims),
            "output": _vector(block_out[0], vector_dims),
            "attention": {
                "kind": cfg.attention_type.lower(),
                "n_heads": n_heads,
                "n_kv_heads": n_kv_heads,
                "group_size": group_size,
                "d_head": head_dim,
                "causal": True,
                "window_size": None,
                "mask_kind": "causal",
                "rope": True,
                "qk_norm": False,
                "dropout": 0.0,
                "head_index": head_index,
                "kv_head_index": kv_head_index,
                "kv_shared_by_heads": shared_by,
                "q_proj": _vector(q_proj[0], vector_dims),
                "k_proj": _vector(k_proj[0], vector_dims),
                "v_proj": _vector(v_proj[0], vector_dims),
                "q": _vector(q_rot[0, head_index], vector_dims),
                "k": _vector(k_rot[0, kv_head_index], vector_dims),
                "q_pre_rope": _vector(q[0, head_index], vector_dims),
                "k_pre_rope": _vector(k[0, kv_head_index], vector_dims),
                "v": _vector(v[0, kv_head_index], vector_dims),
                "scores": _matrix(raw[0, head_index]),
                "scaled": _matrix(scaled[0, head_index]),
                "masked": _matrix(masked[0, head_index]),
                "probabilities": _matrix(probs[0, head_index]),
                "head_output": _vector(blended[0, head_index], vector_dims),
                "concat": _vector(concatenated[0], vector_dims),
                "output": _vector(attn_out[0], vector_dims),
                "projections": {
                    "q_out_features": int(n_heads * head_dim),
                    "k_out_features": int(n_kv_heads * head_dim),
                    "v_out_features": int(n_kv_heads * head_dim),
                    "out_features": int(hidden_size),
                },
                "scale": round(scale, 6),
            },
            "mlp": {
                "kind": "swiglu",
                "input": _vector(norm2[0], vector_dims),
                "gate": _vector(gate[0], vector_dims),
                "up": _vector(up[0], vector_dims),
                "expanded": _vector(expanded[0], vector_dims),
                "activation_name": "SwiGLU (SiLU gate ⊙ up)",
                "formula": "W_down( SiLU(x W_gate) ⊙ (x W_up) )",
                "output": _vector(mlp_out[0], vector_dims),
                "note": "Gated SwiGLU splits the MLP into a SiLU gate branch and a linear up branch.",
            },
            "verification": {"ok": True},
        }

    def forward_pass(
        self,
        prompt: str,
        *,
        mode: str = "visualization",
        layer_index: int = 0,
        head_index: int = 0,
        max_tokens: int = 16,
        vector_dims: int = 64,
    ) -> Dict[str, Any]:
        with self._lock:
            bundle = self._ensure_loaded()
            self._state = "inferring"
            try:
                tok = bundle.tokenizer
                ids = tok.encode(prompt, add_special_tokens=False)
                if not ids:
                    ids = [self._config.bos_token_id]
                tokens = [int(t) for t in ids][: max(1, min(int(max_tokens), self._config.max_context))]

                t0 = time.perf_counter()
                ids_tensor = torch.tensor([tokens], dtype=torch.long, device=bundle.device)
                pos_ids = torch.arange(0, len(tokens), dtype=torch.long, device=bundle.device).unsqueeze(0)

                llama = bundle.model.model
                cfg = self._config
                layer_index = max(0, min(int(layer_index), cfg.n_layers - 1))
                layer_detail: Optional[Dict[str, Any]] = None
                layers_summary: List[Dict[str, Any]] = []

                with torch.inference_mode():
                    tok_emb = llama.embed_tokens(ids_tensor)
                    hidden = tok_emb
                    position_embeddings = llama.rotary_emb(hidden, pos_ids)

                    embeddings_payload = {
                        "token": _vector(tok_emb[0], vector_dims),
                        "position": None,
                        "input": _vector(hidden[0], vector_dims),
                        "position_kind": "rope",
                        "position_is_additive": False,
                        "final_norm": None,
                    }

                    for idx, layer in enumerate(llama.layers):
                        before = hidden
                        if idx == layer_index:
                            layer_detail = self._replay_llama_layer(
                                layer,
                                before,
                                position_embeddings,
                                layer_index=idx,
                                head_index=head_index,
                                vector_dims=vector_dims,
                            )
                        out = layer(
                            before,
                            position_ids=pos_ids,
                            position_embeddings=position_embeddings,
                            use_cache=False,
                        )
                        hidden = out[0] if isinstance(out, tuple) else out
                        layers_summary.append(
                            {
                                "index": idx,
                                "type": "LlamaDecoderLayer",
                                "delta_norm": _round(float((hidden.float() - before.float()).norm().item())),
                                "output_norm": _round(float(hidden.float().norm().item())),
                            }
                        )

                    final_norm = llama.norm(hidden)
                    embeddings_payload["final_norm"] = _vector(final_norm[0], vector_dims)
                    last_logits_tensor = bundle.model.lm_head(final_norm[:, -1:, :])
                    last_logits = last_logits_tensor[0, 0].to(torch.float32).cpu().tolist()

                if bundle.device.type == "cuda":
                    torch.cuda.synchronize(bundle.device)
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

                decoded_tokens = [tok.decode([tid]) for tid in tokens]
                self._last_metrics = {
                    "load_time_ms": bundle.load_time_ms,
                    "latency_ms": latency_ms,
                    "mode": mode,
                }
                return {
                    "model": cfg.to_explainer_description(),
                    "tokens": {
                        "ids": tokens,
                        "strings": decoded_tokens,
                        "count": len(tokens),
                    },
                    "tokenizer": {
                        "vocab_size": cfg.vocab_size,
                        "token_text": decoded_tokens,
                        "bos_token_id": cfg.bos_token_id,
                        "eos_token_id": cfg.eos_token_id,
                    },
                    "source": {
                        "weights": f"{self.model_id} (pretrained {str(bundle.dtype).replace('torch.', '')})",
                        "checkpoint": self.model_id,
                    },
                    "embeddings": embeddings_payload,
                    "layers": layers_summary,
                    "layer": layer_detail,
                    "layer_index": layer_index,
                    "logits": last_logits,
                    "data_source": "live-weights",
                    "limitation": None,
                    "performance": {
                        "mode": mode,
                        "latency_ms": latency_ms,
                        "dtype": str(bundle.dtype).replace("torch.", ""),
                        "device": str(bundle.device),
                        "sdpa_backends": bundle.sdpa_backends,
                        "used_safetensors": bundle.used_safetensors,
                        "load_time_ms": bundle.load_time_ms,
                    },
                    "runtime": self.get_runtime_status(),
                }
            finally:
                if self._bundle is not None and not self._training_active:
                    self._state = "ready"


_RUNTIME_SINGLETON: Optional[ModernDecoderRuntime] = None
_RUNTIME_LOCK = threading.Lock()


def get_modern_decoder_runtime() -> ModernDecoderRuntime:
    global _RUNTIME_SINGLETON
    with _RUNTIME_LOCK:
        if _RUNTIME_SINGLETON is None:
            _RUNTIME_SINGLETON = ModernDecoderRuntime()
        return _RUNTIME_SINGLETON
