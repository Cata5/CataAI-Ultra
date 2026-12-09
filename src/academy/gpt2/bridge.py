"""Persistent stdio JSON-RPC bridge for Tauri desktop Academy GPT-2 requests."""

from __future__ import annotations

import json
import sys
from typing import Any, Dict

from . import (
    AcademyBusyError,
    AcademySuspendedError,
    Gpt2LoadError,
    get_gpt2_runtime,
)


def _catalog() -> Dict[str, Any]:
    runtime = get_gpt2_runtime()
    status = runtime.get_runtime_status()
    cfg = status["config"]
    return {
        "architectures": [],
        "checkpoints": [],
        "tokenizer": {
            "vocab_size": cfg["vocab_size"],
            "bos_token_id": cfg["bos_token_id"],
            "eos_token_id": cfg["eos_token_id"],
            "name": "GPT-2 BPE (openai-community/gpt2)",
        },
        "default_model": {
            "label": "GPT-2 Small (openai-community/gpt2 · Pretrained 124M)",
            "source": "pretrained",
        },
        "runtime": status,
    }


def _dispatch(action: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    runtime = get_gpt2_runtime()
    if action == "catalog":
        return _catalog()
    if action == "vocabulary":
        tokens = runtime.get_vocabulary()
        return {"tokens": tokens, "totals": len(tokens)}
    if action == "architecture":
        return runtime.get_architecture_summary()
    if action == "status":
        return runtime.get_runtime_status()
    if action == "load":
        return runtime.load_model()
    if action == "unload":
        return {"status": runtime.unload_model(reason="manual")}
    if action == "suspend":
        return {"status": runtime.suspend_for_training()}
    if action == "resume":
        return {"status": runtime.resume_from_training()}
    if action == "forward":
        prompt = str(payload.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("prompt is required")
        max_tokens = max(2, min(64, int(payload.get("max_tokens", 16) or 16)))
        vector_dims = max(8, min(256, int(payload.get("vector_dims", 64) or 64)))
        layer_index = int(payload.get("layer_index", 0) or 0)
        head_index = int(payload.get("head_index", 0) or 0)
        mode = str(payload.get("mode") or "visualization")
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
                get_gpt2_runtime().unload_model(reason="shutdown")
                sys.stdout.write(json.dumps({"id": req_id, "ok": True, "data": {"shutdown": True}}) + "\n")
                sys.stdout.flush()
                return 0
            payload = req.get("payload") or {}
            if not isinstance(payload, dict):
                payload = {}
            data = _dispatch(action, payload)
            resp: Dict[str, Any] = {"id": req_id, "ok": True, "data": data}
        except (AcademySuspendedError, AcademyBusyError) as exc:
            resp = {"id": req_id, "ok": False, "status": 409, "error": str(exc)}
        except Gpt2LoadError as exc:
            resp = {"id": req_id, "ok": False, "status": 503, "error": str(exc)}
        except ValueError as exc:
            resp = {"id": req_id, "ok": False, "status": 400, "error": str(exc)}
        except Exception as exc:
            resp = {"id": req_id, "ok": False, "status": 500, "error": str(exc)}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
    get_gpt2_runtime().unload_model(reason="eof")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
