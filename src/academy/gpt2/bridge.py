"""Persistent stdio JSON-RPC bridge for Tauri desktop Academy GPT-2 requests."""

from __future__ import annotations

import json
import sys
import threading
from typing import Any, Dict, Optional

from .gpt2_config import Gpt2Config
from ..modern_decoder.modern_config import ModernDecoderConfig
from ..t5_encdec.t5_config import T5EncDecConfig

_runtime_ready = threading.Event()
_runtime_instance: Any = None
_modern_runtime_instance: Any = None
_t5_runtime_instance: Any = None
_runtime_import_error: Optional[Exception] = None


def _warmup_runtime() -> None:
    """Import torch/transformers and initialize the singleton runtimes off the request path."""
    global _runtime_instance, _modern_runtime_instance, _t5_runtime_instance, _runtime_import_error
    try:
        from .gpt2_runtime import get_gpt2_runtime
        from ..modern_decoder.modern_runtime import get_modern_decoder_runtime
        from ..t5_encdec.t5_runtime import get_t5_encdec_runtime

        _runtime_instance = get_gpt2_runtime()
        _modern_runtime_instance = get_modern_decoder_runtime()
        _t5_runtime_instance = get_t5_encdec_runtime()
    except Exception as exc:
        _runtime_import_error = exc
    finally:
        _runtime_ready.set()


def _resolve_module(payload: Dict[str, Any]) -> str:
    raw = str(payload.get("module") or "classic-transformer").strip().lower()
    if raw in ("modern-decoder", "modern", "smollm2"):
        return "modern-decoder"
    if raw in ("encoder-decoder", "encdec", "t5", "flan-t5"):
        return "encoder-decoder"
    return "classic-transformer"


def _get_runtime(module: str = "classic-transformer") -> Any:
    _runtime_ready.wait()
    if _runtime_import_error is not None:
        raise _runtime_import_error
    if module == "modern-decoder":
        return _modern_runtime_instance
    if module == "encoder-decoder":
        return _t5_runtime_instance
    return _runtime_instance


def _fast_unloaded_status(module: str = "classic-transformer") -> Dict[str, Any]:
    if module == "modern-decoder":
        cfg: Any = ModernDecoderConfig()
        label = "Pretrained SmolLM2 unloaded"
    elif module == "encoder-decoder":
        cfg = T5EncDecConfig()
        label = "Pretrained Flan-T5 unloaded"
    else:
        cfg = Gpt2Config()
        label = "Pretrained GPT-2 unloaded"
    return {
        "state": "unloaded",
        "label": label,
        "loaded": False,
        "model_loaded": False,
        "training_active": False,
        "reload_available": True,
        "model_id": cfg.model_id,
        "device": None,
        "dtype": None,
        "used_safetensors": None,
        "sdpa_backends": {},
        "config": cfg.to_dict(),
        "memory": {
            "device": "none",
            "cuda_allocated_mb": 0.0,
            "cuda_reserved_mb": 0.0,
            "cuda_peak_allocated_mb": 0.0,
            "cuda_peak_reserved_mb": 0.0,
            "model_param_mb": 0.0,
        },
        "metrics": {},
        "last_error": None,
    }


def _module_labels(module: str) -> tuple[str, str]:
    if module == "modern-decoder":
        return (
            "SmolLM2 BPE (HuggingFaceTB/SmolLM2-135M)",
            "Modern Decoder · SmolLM2-135M (RoPE · RMSNorm · GQA · SwiGLU)",
        )
    if module == "encoder-decoder":
        return (
            "T5 SentencePiece (google/flan-t5-small)",
            "Encoder-Decoder · Flan-T5-Small (Bidirectional Enc + Cross-Attn Dec)",
        )
    return (
        "GPT-2 BPE (openai-community/gpt2)",
        "GPT-2 Small (openai-community/gpt2 · Pretrained 124M)",
    )


def _fast_catalog(module: str = "classic-transformer") -> Dict[str, Any]:
    status = _fast_unloaded_status(module)
    cfg = status["config"]
    tok_name, model_label = _module_labels(module)
    return {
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
    }


def _catalog(module: str = "classic-transformer") -> Dict[str, Any]:
    if not _runtime_ready.is_set():
        return _fast_catalog(module)
    runtime = _get_runtime(module)
    status = runtime.get_runtime_status()
    cfg = status["config"]
    tok_name, model_label = _module_labels(module)
    return {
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
    }


def _unload_others(active_module: str) -> None:
    for mod, inst in (
        ("classic-transformer", _runtime_instance),
        ("modern-decoder", _modern_runtime_instance),
        ("encoder-decoder", _t5_runtime_instance),
    ):
        if mod != active_module and inst is not None:
            try:
                inst.unload_model(reason="switch_module")
            except Exception:
                pass


def _dispatch(action: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    module = _resolve_module(payload)
    if action == "catalog":
        return _catalog(module)
    if action == "status" and not _runtime_ready.is_set():
        return _fast_unloaded_status(module)
    if action == "architecture" and not _runtime_ready.is_set():
        cfg: Any = (
            ModernDecoderConfig()
            if module == "modern-decoder"
            else (T5EncDecConfig() if module == "encoder-decoder" else Gpt2Config())
        )
        _, model_label = _module_labels(module)
        return {
            "architecture": cfg.to_explainer_description(),
            "source": "pretrained",
            "model_label": model_label,
            "runtime": _fast_unloaded_status(module),
        }

    runtime = _get_runtime(module)
    if action == "vocabulary":
        tokens = runtime.get_vocabulary()
        return {"tokens": tokens, "totals": len(tokens)}
    if action == "architecture":
        return runtime.get_architecture_summary()
    if action == "status":
        return runtime.get_runtime_status()
    if action == "load":
        _unload_others(module)
        return runtime.load_model()
    if action == "unload":
        return {"status": runtime.unload_model(reason="manual")}
    if action == "suspend":
        for inst in (_modern_runtime_instance, _t5_runtime_instance):
            if inst is not None:
                inst.suspend_for_training()
        return {"status": _get_runtime("classic-transformer").suspend_for_training()}
    if action == "resume":
        for inst in (_modern_runtime_instance, _t5_runtime_instance):
            if inst is not None:
                inst.resume_from_training()
        return {"status": _get_runtime("classic-transformer").resume_from_training()}
    if action == "forward":
        _unload_others(module)
        prompt = str(payload.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("prompt is required")
        max_tokens = max(2, min(64, int(payload.get("max_tokens", 16) or 16)))
        vector_dims = max(8, min(256, int(payload.get("vector_dims", 64) or 64)))
        layer_index = int(payload.get("layer_index", 0) or 0)
        head_index = int(payload.get("head_index", 0) or 0)
        mode = str(payload.get("mode") or "visualization")
        if module == "encoder-decoder":
            target_prompt = payload.get("target_prompt")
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
    raise ValueError(f"Unknown Academy bridge action: {action}")


def main() -> int:
    threading.Thread(target=_warmup_runtime, daemon=True, name="gpt2-warmup").start()

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req_id: Any = None
        try:
            req = json.loads(line)
            req_id = req.get("id")
            action = str(req.get("action") or "").strip()
            if action == "shutdown":
                if _runtime_ready.is_set():
                    for inst in (_runtime_instance, _modern_runtime_instance, _t5_runtime_instance):
                        if inst is not None:
                            try:
                                inst.unload_model(reason="shutdown")
                            except Exception:
                                pass
                sys.stdout.write(json.dumps({"id": req_id, "ok": True, "data": {"shutdown": True}}) + "\n")
                sys.stdout.flush()
                return 0
            payload = req.get("payload") or {}
            if not isinstance(payload, dict):
                payload = {}
            data = _dispatch(action, payload)
            resp: Dict[str, Any] = {"id": req_id, "ok": True, "data": data}
        except ValueError as exc:
            resp = {"id": req_id, "ok": False, "status": 400, "error": str(exc)}
        except Exception as exc:
            exc_name = type(exc).__name__
            if exc_name in ("AcademySuspendedError", "AcademyBusyError"):
                status_code = 409
            elif exc_name == "Gpt2LoadError":
                status_code = 503
            else:
                status_code = 500
            resp = {"id": req_id, "ok": False, "status": status_code, "error": str(exc)}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
    if _runtime_ready.is_set() and _runtime_instance is not None:
        _runtime_instance.unload_model(reason="eof")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
