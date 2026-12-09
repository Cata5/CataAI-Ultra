"""Academy educational forward-pass instrumentation for pretrained GPT-2 Small.

Captures only the tensors required for the selected layer and head:
- Token embeddings (wte), learned positional embeddings (wpe), and their sum
- Selected layer's LayerNorm, Conv1D Q/K/V projections, attention matrices
  (raw scores, scaled, causal mask, softmax probabilities), head blend, concat,
  and output projection
- Selected layer's GELU MLP (c_fc -> gelu_new -> c_proj)
- Compact per-layer norm summaries for all 12 blocks
- Final LayerNorm (ln_f) and last-position logits (50,257 vocab)
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence

import torch

from .gpt2_loader import LoadedGpt2Bundle

MAX_TOKENS_DEFAULT = 24
VECTOR_DIMS_DEFAULT = 64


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


def _unwrap_tensor(output: Any) -> torch.Tensor:
    if isinstance(output, tuple):
        return output[0]
    return output


def _replay_gpt2_block(
    block: Any,
    hidden_states: torch.Tensor,
    layer_index: int,
    head_index: int,
    vector_dims: int,
    n_heads: int,
    head_dim: int,
) -> Dict[str, Any]:
    """Replay one GPT2Block step-by-step and verify against the block's own forward."""
    batch, seq_len, hidden_size = hidden_states.shape
    head_index = max(0, min(int(head_index), n_heads - 1))

    # Reference block output using the model's actual SDPA path
    ref_out = _unwrap_tensor(block(hidden_states, use_cache=False))

    # 1. Pre-Attention LayerNorm
    norm1 = block.ln_1(hidden_states)

    # 2. Conv1D combined QKV projection: [B, T, 768] -> [B, T, 2304] -> 3 x [B, T, 768]
    qkv = block.attn.c_attn(norm1)
    q_flat, k_flat, v_flat = qkv.split(hidden_size, dim=2)
    q = q_flat.view(batch, seq_len, n_heads, head_dim).transpose(1, 2)
    k = k_flat.view(batch, seq_len, n_heads, head_dim).transpose(1, 2)
    v = v_flat.view(batch, seq_len, n_heads, head_dim).transpose(1, 2)

    # 3. Eager educational attention replay for the selected head
    raw = torch.matmul(q, k.transpose(-2, -1)).float()
    scale = 1.0 / math.sqrt(head_dim)
    scaled = raw * scale
    causal = torch.triu(
        torch.full((seq_len, seq_len), float("-inf"), device=hidden_states.device, dtype=torch.float32),
        diagonal=1,
    )
    masked = scaled + causal
    probs = torch.softmax(masked, dim=-1)
    blended = torch.matmul(probs.to(v.dtype), v)
    concatenated = blended.transpose(1, 2).contiguous().view(batch, seq_len, hidden_size)
    attn_out = block.attn.c_proj(concatenated)

    # Compare eager attention replay against block.attn
    ref_attn = _unwrap_tensor(block.attn(norm1, use_cache=False))
    attn_diff = float((attn_out.float() - ref_attn.float()).abs().max().item())

    residual_after_attn = hidden_states + attn_out

    # 4. Pre-MLP LayerNorm + GELU MLP (c_fc -> gelu_new -> c_proj)
    norm2 = block.ln_2(residual_after_attn)
    fc = block.mlp.c_fc(norm2)
    activated = block.mlp.act(fc)
    mlp_out = block.mlp.c_proj(activated)
    ref_mlp = block.mlp(norm2)
    mlp_diff = float((mlp_out.float() - ref_mlp.float()).abs().max().item())

    replayed_block = residual_after_attn + mlp_out
    block_diff = float((replayed_block.float() - ref_out.float()).abs().max().item())

    # FP16 has coarser ULP (1/128 - 1/64 at typical GPT-2 activation magnitudes)
    tolerance = 2e-2 if hidden_states.dtype in (torch.float16, torch.bfloat16) else 1e-4

    return {
        "index": layer_index,
        "type": "transformer",
        "pre_norm": True,
        "residual_scale": 1.0,
        "input": _vector(hidden_states[0], vector_dims),
        "output": _vector(ref_out[0], vector_dims),
        "norm1": _vector(norm1[0], vector_dims),
        "residual_after_attention": _vector(residual_after_attn[0], vector_dims),
        "attention": {
            "kind": "mha",
            "n_heads": n_heads,
            "n_kv_heads": n_heads,
            "group_size": 1,
            "d_head": head_dim,
            "causal": True,
            "window_size": None,
            "mask_kind": "causal",
            "rope": False,
            "qk_norm": False,
            "dropout": float(getattr(block.attn.attn_dropout, "p", 0.1)),
            "head_index": head_index,
            "kv_head_index": head_index,
            "q_proj": _vector(q[0, head_index], vector_dims),
            "k_proj": _vector(k[0, head_index], vector_dims),
            "v_proj": _vector(v[0, head_index], vector_dims),
            "q": _vector(q[0, head_index], vector_dims),
            "k": _vector(k[0, head_index], vector_dims),
            "v": _vector(v[0, head_index], vector_dims),
            "kv_shared_by_heads": [head_index],
            "scores": _matrix(raw[0, head_index]),
            "scaled": _matrix(scaled[0, head_index]),
            "masked": _matrix(masked[0, head_index]),
            "probabilities": _matrix(probs[0, head_index]),
            "head_output": _vector(blended[0, head_index], vector_dims),
            "concat": _vector(concatenated[0], vector_dims),
            "output": _vector(attn_out[0], vector_dims),
            "projections": {
                "q_out_features": hidden_size,
                "k_out_features": hidden_size,
                "v_out_features": hidden_size,
                "out_features": hidden_size,
            },
            "scale": _round(scale, 9),
        },
        "conv": None,
        "mlp": {
            "kind": "gelu_new",
            "input": _vector(norm2[0], vector_dims),
            "gate": None,
            "up": None,
            "expanded": _vector(activated[0], vector_dims),
            "activation_name": "GELU (gelu_new)",
            "formula": "c_proj( gelu_new( c_fc(x) ) )",
            "output": _vector(mlp_out[0], vector_dims),
            "note": None,
        },
        "verification": {
            "attention_max_abs_diff": _round(attn_diff, 9),
            "mlp_max_abs_diff": _round(mlp_diff, 9),
            "block_max_abs_diff": _round(block_diff, 9),
            "tolerance": tolerance,
            "ok": bool(attn_diff <= tolerance and mlp_diff <= tolerance and block_diff <= tolerance),
        },
    }


def explain_gpt2_forward(
    bundle: LoadedGpt2Bundle,
    input_ids: Sequence[int],
    *,
    layer_index: int = 0,
    head_index: int = 0,
    max_tokens: int = MAX_TOKENS_DEFAULT,
    vector_dims: int = VECTOR_DIMS_DEFAULT,
) -> Dict[str, Any]:
    """Run an educational GPT-2 Small forward pass returning only requested layer/head tensors."""
    tokens = [int(t) for t in input_ids][: max(1, min(int(max_tokens), bundle.config.max_context))]
    if not tokens:
        raise ValueError("input_ids must not be empty")

    model = bundle.model
    transformer = model.transformer
    cfg = bundle.config
    layer_index = max(0, min(int(layer_index), cfg.n_layers - 1))

    if bundle.device.type == "cuda":
        torch.cuda.synchronize(bundle.device)
        torch.cuda.reset_peak_memory_stats(bundle.device)

    t0 = time.perf_counter()
    ids_tensor = torch.tensor([tokens], dtype=torch.long, device=bundle.device)
    pos_ids = torch.arange(0, len(tokens), dtype=torch.long, device=bundle.device).unsqueeze(0)

    layer_detail: Optional[Dict[str, Any]] = None
    layers_summary: List[Dict[str, Any]] = []

    with torch.inference_mode():
        tok_emb = transformer.wte(ids_tensor)
        pos_emb = transformer.wpe(pos_ids)
        hidden = tok_emb + pos_emb

        embeddings_payload = {
            "token": _vector(tok_emb[0], vector_dims),
            "position": _vector(pos_emb[0], vector_dims),
            "input": _vector(hidden[0], vector_dims),
            "position_kind": "learned_absolute",
            "position_is_additive": True,
            "final_norm": None,
        }

        for idx, block in enumerate(transformer.h):
            before = hidden
            if idx == layer_index:
                layer_detail = _replay_gpt2_block(
                    block,
                    before,
                    layer_index=idx,
                    head_index=head_index,
                    vector_dims=vector_dims,
                    n_heads=cfg.n_heads,
                    head_dim=cfg.head_dim,
                )
            hidden = _unwrap_tensor(block(before, use_cache=False))
            layers_summary.append(
                {
                    "index": idx,
                    "type": "GPT2Block",
                    "delta_norm": _round(float((hidden.float() - before.float()).norm().item())),
                    "output_norm": _round(float(hidden.float().norm().item())),
                }
            )

        final_norm = transformer.ln_f(hidden)
        embeddings_payload["final_norm"] = _vector(final_norm[0], vector_dims)

        # Compute LM head logits ONLY for the final token position to avoid allocating [1, T, 50257].
        last_logits_tensor = model.lm_head(final_norm[:, -1:, :])
        last_logits = last_logits_tensor[0, 0].to(torch.float32).cpu().tolist()

    if bundle.device.type == "cuda":
        torch.cuda.synchronize(bundle.device)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    del ids_tensor, pos_ids, tok_emb, pos_emb, hidden, final_norm, last_logits_tensor

    return {
        "model": cfg.to_explainer_description(),
        "tokens": {"ids": tokens, "count": len(tokens)},
        "embeddings": embeddings_payload,
        "layers": layers_summary,
        "layer": layer_detail,
        "layer_index": layer_index,
        "logits": last_logits,
        "data_source": "live-weights",
        "limitation": None,
        "performance": {
            "mode": "visualization",
            "latency_ms": latency_ms,
            "dtype": str(bundle.dtype).replace("torch.", ""),
            "device": str(bundle.device),
            "sdpa_backends": bundle.sdpa_backends,
            "used_safetensors": bundle.used_safetensors,
            "load_time_ms": bundle.load_time_ms,
        },
    }
