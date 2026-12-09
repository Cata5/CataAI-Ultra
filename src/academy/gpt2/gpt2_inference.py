"""Fast inference path for GPT-2 Small (SDPA + KV cache + minimal allocations)."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F

from .gpt2_loader import LoadedGpt2Bundle
from .gpt2_memory_manager import Gpt2MemoryManager


def _estimate_kv_cache_bytes(past_key_values: Any) -> int:
    """Compute actual byte footprint of GPT-2 past_key_values."""
    if past_key_values is None:
        return 0
    total = 0
    # transformers >= 4.36 Cache objects expose key_cache/value_cache or layers
    if hasattr(past_key_values, "layers"):
        for layer in past_key_values.layers:
            if getattr(layer, "keys", None) is not None:
                total += layer.keys.numel() * layer.keys.element_size()
            if getattr(layer, "values", None) is not None:
                total += layer.values.numel() * layer.values.element_size()
        if total > 0:
            return total
    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        for tensor in list(past_key_values.key_cache) + list(past_key_values.value_cache):
            if isinstance(tensor, torch.Tensor):
                total += tensor.numel() * tensor.element_size()
        return total
    if isinstance(past_key_values, (tuple, list)):
        for entry in past_key_values:
            if isinstance(entry, (tuple, list)):
                for tensor in entry:
                    if isinstance(tensor, torch.Tensor):
                        total += tensor.numel() * tensor.element_size()
    return total


def _sample_next_token(
    logits_1d: torch.Tensor,
    temperature: float,
    top_k: Optional[int],
    top_p: Optional[float],
) -> int:
    """Sample or greedily pick the next token from 1D FP32 logits."""
    if temperature <= 0.0:
        return int(torch.argmax(logits_1d).item())

    scaled = logits_1d / max(0.01, float(temperature))

    if top_k is not None and top_k > 0 and top_k < scaled.shape[-1]:
        top_vals, _ = torch.topk(scaled, int(top_k))
        cutoff = top_vals[-1]
        scaled = torch.where(scaled < cutoff, torch.full_like(scaled, float("-inf")), scaled)

    probs = F.softmax(scaled, dim=-1)

    if top_p is not None and 0.0 < float(top_p) < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        remove_mask = cumulative - sorted_probs > float(top_p)
        sorted_probs = torch.where(remove_mask, torch.zeros_like(sorted_probs), sorted_probs)
        total = sorted_probs.sum()
        if total > 0:
            sorted_probs = sorted_probs / total
        choice = torch.multinomial(sorted_probs, num_samples=1)
        return int(sorted_indices[choice].item())

    choice = torch.multinomial(probs, num_samples=1)
    return int(choice.item())


def fast_forward_logits(
    bundle: LoadedGpt2Bundle,
    token_ids: List[int],
) -> Dict[str, Any]:
    """Run fast SDPA forward pass and return only last-position logits."""
    if not token_ids:
        raise ValueError("token_ids must not be empty")
    max_ctx = bundle.config.max_context
    clipped = token_ids[-max_ctx:]

    if bundle.device.type == "cuda":
        torch.cuda.synchronize(bundle.device)
        torch.cuda.reset_peak_memory_stats(bundle.device)

    t0 = time.perf_counter()
    input_tensor = torch.tensor([clipped], dtype=torch.long, device=bundle.device)
    with torch.inference_mode():
        outputs = bundle.model(
            input_ids=input_tensor,
            use_cache=False,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True,
        )
        last_logits = outputs.logits[0, -1].to(torch.float32).cpu().tolist()
    if bundle.device.type == "cuda":
        torch.cuda.synchronize(bundle.device)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    del input_tensor, outputs
    return {
        "logits": last_logits,
        "latency_ms": latency_ms,
        "token_count": len(clipped),
        "mode": "fast_inference",
    }


def fast_generate(
    bundle: LoadedGpt2Bundle,
    prompt: str,
    *,
    max_new_tokens: int = 24,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    memory_manager: Optional[Gpt2MemoryManager] = None,
) -> Dict[str, Any]:
    """Autoregressive generation using GPT-2 KV cache and SDPA."""
    token_ids = bundle.tokenizer.encode(prompt, add_special_tokens=False)
    if not token_ids:
        token_ids = [bundle.config.bos_token_id]

    max_ctx = bundle.config.max_context
    if len(token_ids) >= max_ctx:
        token_ids = token_ids[-(max_ctx - 1) :]

    max_new = max(1, min(int(max_new_tokens), max_ctx - len(token_ids)))

    if bundle.device.type == "cuda":
        torch.cuda.synchronize(bundle.device)
        torch.cuda.reset_peak_memory_stats(bundle.device)

    generated_ids: List[int] = []
    past_key_values: Any = None
    kv_cache_bytes = 0
    t_start = time.perf_counter()
    first_token_ms: Optional[float] = None

    try:
        with torch.inference_mode():
            cur_input = torch.tensor([token_ids], dtype=torch.long, device=bundle.device)
            for step in range(max_new):
                outputs = bundle.model(
                    input_ids=cur_input,
                    past_key_values=past_key_values,
                    use_cache=True,
                    output_attentions=False,
                    output_hidden_states=False,
                    return_dict=True,
                )
                past_key_values = outputs.past_key_values
                kv_cache_bytes = max(kv_cache_bytes, _estimate_kv_cache_bytes(past_key_values))
                if memory_manager is not None:
                    memory_manager.set_kv_cache_bytes(kv_cache_bytes)

                next_logits = outputs.logits[0, -1].to(torch.float32)
                next_id = _sample_next_token(next_logits, temperature=temperature, top_k=top_k, top_p=top_p)
                if first_token_ms is None:
                    if bundle.device.type == "cuda":
                        torch.cuda.synchronize(bundle.device)
                    first_token_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

                generated_ids.append(next_id)
                if next_id == bundle.config.eos_token_id:
                    break
                cur_input = torch.tensor([[next_id]], dtype=torch.long, device=bundle.device)

        if bundle.device.type == "cuda":
            torch.cuda.synchronize(bundle.device)
        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        decode_ms = max(0.001, total_ms - (first_token_ms or total_ms))
        decode_tokens = max(0, len(generated_ids) - 1)
        tps = round((decode_tokens / (decode_ms / 1000.0)) if decode_tokens > 0 else (len(generated_ids) / max(0.001, total_ms / 1000.0)), 2)

        completion = bundle.tokenizer.decode(generated_ids, skip_special_tokens=False)
        return {
            "prompt": prompt,
            "completion": completion,
            "full_text": prompt + completion,
            "prompt_tokens": len(token_ids),
            "generated_token_ids": generated_ids,
            "generated_tokens": len(generated_ids),
            "first_token_latency_ms": first_token_ms,
            "total_latency_ms": total_ms,
            "tokens_per_sec": tps,
            "kv_cache_mb": round(kv_cache_bytes / (1024.0 * 1024.0), 4),
        }
    finally:
        # Release KV cache immediately after generation completes.
        past_key_values = None
        if memory_manager is not None:
            memory_manager.set_kv_cache_bytes(0)
