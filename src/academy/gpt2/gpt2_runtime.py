"""Unified dedicated runtime facade for NeuralFoundry Academy GPT-2 Small."""

from __future__ import annotations

import logging
import threading
from typing import Any, Dict, List, Optional

import torch

from .gpt2_config import DEFAULT_MODEL_ID, Gpt2Config
from .gpt2_inference import fast_forward_logits, fast_generate
from .gpt2_instrumentation import MAX_TOKENS_DEFAULT, VECTOR_DIMS_DEFAULT, explain_gpt2_forward
from .gpt2_loader import LoadedGpt2Bundle, load_gpt2_bundle, load_gpt2_tokenizer
from .gpt2_memory_manager import (
    AcademyBusyError,
    AcademySuspendedError,
    Gpt2MemoryManager,
)

logger = logging.getLogger(__name__)


class Gpt2Runtime:
    """Dedicated, memory-managed inference and educational visualization runtime for GPT-2 Small."""

    def __init__(self, model_id: str = DEFAULT_MODEL_ID) -> None:
        self.model_id = model_id
        self.memory = Gpt2MemoryManager()
        self._bundle: Optional[LoadedGpt2Bundle] = None
        self._tokenizer_only: Any = None
        self._vocab_cache: Optional[List[str]] = None
        self._config_cache: Gpt2Config = Gpt2Config(model_id=model_id)
        self._last_metrics: Dict[str, Any] = {}
        self._op_lock = threading.Lock()

    def _clear_bundle(self) -> Optional[torch.device]:
        device = self._bundle.device if self._bundle is not None else None
        if self._bundle is not None:
            try:
                self._bundle.model.to("meta")
            except Exception:
                pass
            del self._bundle.model
            self._bundle = None
        return device

    def load_model(
        self,
        *,
        prefer_device: Optional[str] = None,
        prefer_dtype: Optional[str] = None,
        compile_model: bool = False,
    ) -> Dict[str, Any]:
        """Load pretrained GPT-2 Small onto the inference device if not already loaded."""
        if self._bundle is not None and self.memory.state in ("ready", "inferring"):
            return self.get_runtime_status()

        self.memory.begin_loading()
        try:
            bundle = load_gpt2_bundle(
                self.model_id,
                prefer_device=prefer_device,
                prefer_dtype=prefer_dtype,
                compile_model=compile_model,
            )
            self._bundle = bundle
            self._tokenizer_only = bundle.tokenizer
            self._config_cache = bundle.config
            self.memory.finish_loading(True)
            return self.get_runtime_status()
        except Exception as exc:
            self._bundle = None
            self.memory.finish_loading(False, str(exc))
            raise

    def unload_model(self) -> Dict[str, Any]:
        """Unload GPT-2 Small and release all GPU memory."""
        stats = self.memory.unload_manual(self._clear_bundle)
        return {"status": self.get_runtime_status(), "memory": stats}

    def suspend_for_training(self) -> Dict[str, Any]:
        """Automatically unload GPT-2 and release GPU resources before training starts."""
        stats = self.memory.suspend_for_training(self._clear_bundle)
        return {"status": self.get_runtime_status(), "memory": stats}

    def resume_from_training(self) -> Dict[str, Any]:
        """Notify Academy that training has finished. Keeps GPT-2 unloaded until explicitly reloaded."""
        self.memory.resume_from_training()
        return self.get_runtime_status()

    def _ensure_loaded(self) -> LoadedGpt2Bundle:
        if self.memory.is_training_active or self.memory.state == "suspended_for_training":
            raise AcademySuspendedError(
                "Academy is suspended because training is running. Wait until training completes, then click Reload GPT-2."
            )
        if self._bundle is None:
            self.load_model()
        if self._bundle is None:
            raise RuntimeError("GPT-2 model failed to load.")
        return self._bundle

    def _get_tokenizer(self) -> Any:
        if self._bundle is not None:
            return self._bundle.tokenizer
        if self._tokenizer_only is None:
            self._tokenizer_only = load_gpt2_tokenizer(self.model_id)
        return self._tokenizer_only

    def get_vocabulary(self) -> List[str]:
        """Return all 50,257 decoded GPT-2 vocabulary tokens (kept on CPU)."""
        if self._vocab_cache is None:
            tok = self._get_tokenizer()
            vocab_size = int(tok.vocab_size)
            eos_id = int(tok.eos_token_id)
            tokens: List[str] = []
            for tid in range(vocab_size):
                if tid == eos_id:
                    tokens.append("<|eos|>")
                else:
                    tokens.append(tok.decode([tid]))
            self._vocab_cache = tokens
        return self._vocab_cache

    def tokenize(self, prompt: str, *, max_tokens: int = MAX_TOKENS_DEFAULT) -> Dict[str, Any]:
        tok = self._get_tokenizer()
        all_ids = tok.encode(prompt, add_special_tokens=False)
        if not all_ids:
            raise ValueError("prompt produced no tokens")
        clipped = all_ids[: max(1, min(int(max_tokens), self._config_cache.max_context))]
        token_text = [
            "<|eos|>" if int(tid) == int(tok.eos_token_id) else tok.decode([int(tid)])
            for tid in clipped
        ]
        return {
            "ids": [int(t) for t in clipped],
            "token_text": token_text,
            "requested_tokens": len(all_ids),
            "truncated": len(all_ids) > len(clipped),
            "vocab_size": int(tok.vocab_size),
            "bos_token_id": int(tok.bos_token_id),
            "eos_token_id": int(tok.eos_token_id),
        }

    def forward_pass(
        self,
        prompt: str,
        *,
        mode: str = "visualization",
        layer_index: int = 0,
        head_index: int = 0,
        max_tokens: int = MAX_TOKENS_DEFAULT,
        vector_dims: int = VECTOR_DIMS_DEFAULT,
    ) -> Dict[str, Any]:
        """Execute either fast inference or educational visualization forward pass."""
        bundle = self._ensure_loaded()
        tok_info = self.tokenize(prompt, max_tokens=max_tokens)
        ids = tok_info["ids"]

        self.memory.acquire_for_inference()
        try:
            with self._op_lock:
                if mode == "fast":
                    result = fast_forward_logits(bundle, ids)
                    self._last_metrics = {
                        "mode": "fast_inference",
                        "latency_ms": result["latency_ms"],
                        "token_count": result["token_count"],
                        "memory": self.memory.get_memory_stats(bundle.device),
                    }
                    return result

                payload = explain_gpt2_forward(
                    bundle,
                    ids,
                    layer_index=layer_index,
                    head_index=head_index,
                    max_tokens=max_tokens,
                    vector_dims=vector_dims,
                )
                payload["tokenizer"] = {
                    "vocab_size": tok_info["vocab_size"],
                    "token_text": tok_info["token_text"],
                    "bos_token_id": tok_info["bos_token_id"],
                    "eos_token_id": tok_info["eos_token_id"],
                }
                payload["source"] = {
                    "weights": f"openai-community/gpt2 (pretrained {payload['performance']['dtype']})",
                    "checkpoint": self.model_id,
                    "network_id": "gpt2-small",
                    "prompt": prompt,
                    "truncated": tok_info["truncated"],
                    "requested_tokens": tok_info["requested_tokens"],
                }
                payload["device"] = str(bundle.device)
                payload["gpu_arbitrated"] = self.memory.is_training_active
                mem_stats = self.memory.get_memory_stats(bundle.device)
                payload["memory"] = mem_stats
                payload["runtime"] = self.memory.get_status(model_loaded=True)
                self._last_metrics = {
                    **payload["performance"],
                    "memory": mem_stats,
                }
                return payload
        finally:
            self.memory.release_from_inference(model_loaded=self._bundle is not None)

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 24,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Fast autoregressive generation using KV cache and SDPA."""
        bundle = self._ensure_loaded()
        self.memory.acquire_for_inference()
        try:
            with self._op_lock:
                result = fast_generate(
                    bundle,
                    prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    memory_manager=self.memory,
                )
                mem_stats = self.memory.get_memory_stats(bundle.device)
                result["memory"] = mem_stats
                result["device"] = str(bundle.device)
                result["dtype"] = str(bundle.dtype).replace("torch.", "")
                self._last_metrics = {
                    "mode": "fast_generate",
                    "first_token_latency_ms": result["first_token_latency_ms"],
                    "total_latency_ms": result["total_latency_ms"],
                    "tokens_per_sec": result["tokens_per_sec"],
                    "kv_cache_mb": result["kv_cache_mb"],
                    "memory": mem_stats,
                }
                return result
        finally:
            self.memory.release_from_inference(model_loaded=self._bundle is not None)

    def get_attention(self, prompt: str, *, layer_index: int = 0, head_index: int = 0) -> Dict[str, Any]:
        payload = self.forward_pass(prompt, mode="visualization", layer_index=layer_index, head_index=head_index)
        return payload["layer"]["attention"]

    def get_embeddings(self, prompt: str) -> Dict[str, Any]:
        payload = self.forward_pass(prompt, mode="visualization", layer_index=0, head_index=0)
        return payload["embeddings"]

    def get_hidden_states(self, prompt: str, *, layer_index: int = 0) -> Dict[str, Any]:
        payload = self.forward_pass(prompt, mode="visualization", layer_index=layer_index, head_index=0)
        return {
            "layers": payload["layers"],
            "layer": {
                "index": payload["layer"]["index"],
                "input": payload["layer"]["input"],
                "output": payload["layer"]["output"],
                "residual_after_attention": payload["layer"]["residual_after_attention"],
            },
            "final_norm": payload["embeddings"]["final_norm"],
        }

    def get_logits(self, prompt: str) -> List[float]:
        result = self.forward_pass(prompt, mode="fast")
        return result["logits"]

    def get_architecture_summary(self) -> Dict[str, Any]:
        cfg = self._bundle.config if self._bundle is not None else self._config_cache
        desc = cfg.to_explainer_description()
        desc["blocks"] = [
            {"index": i, "type": f"GPT2Block (Pre-LN · MHA · {cfg.activation_function})", "parameters": 7_087_872}
            for i in range(cfg.n_layers)
        ]
        return {
            "model": desc,
            "weights": f"openai-community/gpt2 (pretrained)",
            "source": "checkpoint" if self._bundle is not None else "config",
        }

    def get_memory_stats(self) -> Dict[str, Any]:
        device = self._bundle.device if self._bundle is not None else None
        return self.memory.get_memory_stats(device=device)

    def get_runtime_status(self) -> Dict[str, Any]:
        status = self.memory.get_status(model_loaded=self._bundle is not None)
        bundle = self._bundle
        status.update(
            {
                "model_id": self.model_id,
                "config": (bundle.config if bundle is not None else self._config_cache).to_dict(),
                "device": str(bundle.device) if bundle is not None else ("cuda" if torch.cuda.is_available() else "cpu"),
                "dtype": str(bundle.dtype).replace("torch.", "") if bundle is not None else ("float16" if torch.cuda.is_available() else "float32"),
                "load_time_ms": bundle.load_time_ms if bundle is not None else None,
                "used_safetensors": bundle.used_safetensors if bundle is not None else None,
                "sdpa_backends": bundle.sdpa_backends if bundle is not None else None,
                "last_metrics": self._last_metrics,
                "memory": self.get_memory_stats(),
            }
        )
        return status


_RUNTIME_LOCK = threading.Lock()
_RUNTIME_SINGLETON: Optional[Gpt2Runtime] = None


def get_gpt2_runtime() -> Gpt2Runtime:
    """Return the process-wide dedicated GPT-2 Academy runtime singleton."""
    global _RUNTIME_SINGLETON
    if _RUNTIME_SINGLETON is None:
        with _RUNTIME_LOCK:
            if _RUNTIME_SINGLETON is None:
                _RUNTIME_SINGLETON = Gpt2Runtime()
    return _RUNTIME_SINGLETON
