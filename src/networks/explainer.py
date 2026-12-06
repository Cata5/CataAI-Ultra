"""Forward-pass instrumentation for the NeuralFoundry Academy explainer.

Everything returned here is computed by an actual forward pass of the selected
network. Nothing is sampled, mocked or hard coded.

Attention probabilities are not exposed by PyTorch: `GroupedQueryAttention` calls
the fused `F.scaled_dot_product_attention`, which never materialises the weights.
This probe therefore replays the attention stage by stage
(raw scores -> / sqrt(d_h) -> causal/window mask -> softmax -> value blend ->
out_proj) and then *checks* the replay against the module's own output. The
difference is reported in `verification` so the UI can refuse to draw a mismatch
instead of pretending the numbers are real.

Only what the visualisation needs is collected: Q/K/V vectors and the four
attention matrices for one selected layer and head, embeddings for every token,
and one compact summary row per layer. Full logits (vocabulary size) are returned
for the last position so the client can apply temperature / top-k / top-p itself.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .components import (
    GeGLUFFN,
    GenericTransformerBlock,
    GroupedQueryAttention,
    LearnedPositionalEmbedding,
    SinusoidalPositionalEncoding,
    StandardMLP,
    SwiGLUFFN,
    apply_rotary_pos_emb,
)

MAX_TOKENS_DEFAULT = 24
VECTOR_DIMS_DEFAULT = 64


class ExplainerError(ValueError):
    """Raised when the requested network cannot be explained."""


def _round(value: float, digits: int = 6) -> Optional[float]:
    number = float(value)
    if number != number or number in (float("inf"), float("-inf")):
        # JSON has no Infinity; the client renders null as a masked cell.
        return None
    return round(number, digits)


def _matrix(tensor: torch.Tensor) -> List[List[Optional[float]]]:
    rows = tensor.detach().to(torch.float32).cpu().tolist()
    return [[_round(value) for value in row] for row in rows]


def _vector(tensor: Optional[torch.Tensor], dims: int) -> Optional[Dict[str, Any]]:
    """`[T, D]` -> rows of at most `dims` samples plus the true width."""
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


class _Capture:
    """Collects the outputs of a fixed set of submodules through forward hooks."""

    def __init__(self, modules: Dict[str, torch.nn.Module]) -> None:
        self.records: Dict[str, torch.Tensor] = {}
        self._handles: List[Any] = []
        for name, module in modules.items():
            self._handles.append(module.register_forward_hook(self._hook(name)))

    def _hook(self, name: str):
        def hook(_module, _inputs, output):
            if isinstance(output, torch.Tensor):
                self.records[name] = output.detach()

        return hook

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []

    def __enter__(self) -> "_Capture":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


class _AttentionTrace:
    """Every intermediate tensor of one GroupedQueryAttention call."""

    def __init__(
        self,
        attention: GroupedQueryAttention,
        x: torch.Tensor,
        context: Optional[torch.Tensor] = None,
    ) -> None:
        b, s, _ = x.shape
        kv_input = context if context is not None else x
        s_kv = kv_input.shape[1]

        q = attention.q_proj(x).view(b, s, attention.n_q, attention.d_h).transpose(1, 2)
        k = attention.k_proj(kv_input).view(b, s_kv, attention.n_kv, attention.d_h).transpose(1, 2)
        v = attention.v_proj(kv_input).view(b, s_kv, attention.n_kv, attention.d_h).transpose(1, 2)
        self.q_proj, self.k_proj, self.v_proj = q.detach(), k.detach(), v.detach()

        if attention.qk_norm_enabled:
            q = attention.q_norm(q)
            k = attention.k_norm(k)

        self.rotated = False
        if attention.use_rope and context is None:
            cos, sin = attention.rotary(x, s)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            self.rotated = True

        # Heads before KV expansion: these are what a GQA diagram must show.
        self.q_heads, self.k_heads, self.v_heads = q, k, v
        if attention.n_q != attention.n_kv:
            repeat = attention.n_q // attention.n_kv
            k = k.repeat_interleave(repeat, dim=1)
            v = v.repeat_interleave(repeat, dim=1)

        self.raw = torch.matmul(q, k.transpose(-2, -1))
        self.scaled = self.raw / math.sqrt(attention.d_h)

        mask = None
        self.mask_kind = "none"
        if attention.window_size is not None:
            q_pos = torch.arange(s, device=x.device).unsqueeze(1)
            k_pos = torch.arange(s_kv, device=x.device).unsqueeze(0)
            if attention.causal:
                allow = (k_pos <= q_pos) & (k_pos > q_pos - attention.window_size)
            else:
                allow = (k_pos - q_pos).abs() < attention.window_size
            mask = allow.unsqueeze(0).unsqueeze(0)
            self.mask_kind = "sliding_window"
        elif attention.causal and context is None:
            allow = torch.tril(torch.ones(s, s_kv, dtype=torch.bool, device=x.device))
            mask = allow.unsqueeze(0).unsqueeze(0)
            self.mask_kind = "causal"

        self.masked = self.scaled.masked_fill(~mask, float("-inf")) if mask is not None else self.scaled
        self.probabilities = torch.softmax(self.masked, dim=-1)
        self.blended = torch.matmul(self.probabilities, v)
        self.concatenated = self.blended.transpose(1, 2).contiguous().view(
            b, s, attention.n_q * attention.d_h
        )
        self.output = attention.out_proj(self.concatenated)


def _ffn_kind(ffn: torch.nn.Module) -> str:
    if isinstance(ffn, SwiGLUFFN):
        return "swiglu"
    if isinstance(ffn, GeGLUFFN):
        return "geglu"
    if isinstance(ffn, StandardMLP):
        return "standard"
    return type(ffn).__name__


_FFN_CHILDREN = (
    "fc1",
    "act",
    "fc2",
    "gate_proj",
    "up_proj",
    "down_proj",
    "experts",
    "router",
)


def _ffn_modules(ffn: torch.nn.Module) -> Dict[str, torch.nn.Module]:
    return {name: getattr(ffn, name) for name in _FFN_CHILDREN if hasattr(ffn, name)}


def _block_detail(
    block: GenericTransformerBlock,
    x: torch.Tensor,
    vector_dims: int,
    head_index: int,
) -> Dict[str, Any]:
    """Replay one block; return its tensors plus a correctness check."""
    reference = block(x).detach()
    detail: Dict[str, Any] = {
        "index": None,
        "type": "transformer",
        "pre_norm": bool(block.pre_norm),
        "residual_scale": float(block.residual_scale),
        "input": _vector(x[0], vector_dims),
        "output": _vector(reference[0], vector_dims),
        "verification": {},
    }

    attention = getattr(block, "attention", None)
    if not isinstance(attention, GroupedQueryAttention):
        detail["type"] = "opaque"
        detail["reason"] = (
            "This block does not use the catalogue attention module, so its attention "
            "weights cannot be read back. Only the block input and output are shown."
        )
        return detail

    # ---- normalisation / conv before attention ----
    if block.pre_norm:
        norm_in = block.norm1(x)
        conv_delta = block.conv(norm_in) if block.use_local_conv else None
        attention_input = norm_in + conv_delta if conv_delta is not None else norm_in
    else:
        norm_in = None
        conv_delta = block.conv(x) if block.use_local_conv else None
        attention_input = x + conv_delta if conv_delta is not None else x

    trace = _AttentionTrace(attention, attention_input)
    attention_diff = float((trace.output - attention(attention_input)).abs().max().item())

    n_heads = int(attention.n_q)
    head_index = max(0, min(head_index, n_heads - 1))
    group = max(1, n_heads // max(1, int(attention.n_kv)))
    kv_head = head_index // group

    def one_head(tensor: torch.Tensor, index: int) -> torch.Tensor:
        return tensor[0, index]

    detail["attention"] = {
        "kind": (
            "mha" if attention.n_q == attention.n_kv else ("mqa" if attention.n_kv == 1 else "gqa")
        ),
        "n_heads": n_heads,
        "n_kv_heads": int(attention.n_kv),
        "group_size": group,
        "d_head": int(attention.d_h),
        "causal": bool(attention.causal),
        "window_size": attention.window_size,
        "mask_kind": trace.mask_kind,
        "rope": bool(trace.rotated),
        "qk_norm": bool(attention.qk_norm_enabled),
        "dropout": float(attention.dropout_p),
        "head_index": head_index,
        "kv_head_index": kv_head,
        "q_proj": _vector(trace.q_proj[0, head_index], vector_dims),
        "k_proj": _vector(trace.k_proj[0, kv_head], vector_dims),
        "v_proj": _vector(trace.v_proj[0, kv_head], vector_dims),
        "q": _vector(one_head(trace.q_heads, head_index), vector_dims),
        "k": _vector(one_head(trace.k_heads, kv_head), vector_dims),
        "v": _vector(one_head(trace.v_heads, kv_head), vector_dims),
        "kv_shared_by_heads": [i for i in range(n_heads) if i // group == kv_head],
        "scores": _matrix(trace.raw[0, head_index]),
        "scaled": _matrix(trace.scaled[0, head_index]),
        "masked": _matrix(trace.masked[0, head_index]),
        "probabilities": _matrix(trace.probabilities[0, head_index]),
        "head_output": _vector(one_head(trace.blended, head_index), vector_dims),
        "concat": _vector(trace.concatenated[0], vector_dims),
        "output": _vector(trace.output[0], vector_dims),
        "projections": {
            "q_out_features": int(attention.q_proj.out_features),
            "k_out_features": int(attention.k_proj.out_features),
            "v_out_features": int(attention.v_proj.out_features),
            "out_features": int(attention.out_proj.out_features),
        },
        "scale": _round(1.0 / math.sqrt(attention.d_h), 9),
    }
    detail["norm1"] = _vector(norm_in, vector_dims)
    detail["conv"] = _vector(conv_delta, vector_dims)

    # ---- feed-forward ----
    if block.pre_norm:
        after_attention = x + trace.output * block.residual_scale
        ffn_input = block.norm2(after_attention)
    else:
        after_attention = block.norm1(x + trace.output * block.residual_scale)
        ffn_input = after_attention

    capture = _Capture(_ffn_modules(block.ffn))
    with capture:
        ffn_output = block.ffn(ffn_input)
    records = capture.records

    kind = _ffn_kind(block.ffn)
    mlp: Dict[str, Any] = {
        "kind": kind,
        "input": _vector(ffn_input, vector_dims),
        "gate": None,
        "up": None,
        "expanded": None,
        "activation_name": None,
        "output": _vector(ffn_output, vector_dims),
        "note": None,
    }
    if isinstance(block.ffn, (SwiGLUFFN, GeGLUFFN)):
        gate = records.get("gate_proj")
        up = records.get("up_proj")
        activation = F.silu(gate) if isinstance(block.ffn, SwiGLUFFN) else F.gelu(gate)
        gated = activation * up
        mlp.update(
            {
                "activation_name": "SiLU" if isinstance(block.ffn, SwiGLUFFN) else "GELU",
                "gate": _vector(activation[0], vector_dims),
                "up": _vector(up[0], vector_dims),
                "expanded": _vector(gated[0], vector_dims),
                "output": _vector(records.get("down_proj", ffn_output)[0], vector_dims),
                "formula": (
                    "W_down( " + ("SiLU" if isinstance(block.ffn, SwiGLUFFN) else "GELU")
                    + "(W_gate x) * (W_up x) )"
                ),
            }
        )
    elif isinstance(block.ffn, StandardMLP):
        hidden = records.get("fc1")
        activated = records.get("act")
        mlp.update(
            {
                "activation_name": type(block.ffn.act).__name__,
                "gate": _vector(hidden[0] if hidden is not None else None, vector_dims),
                "expanded": _vector(activated[0] if activated is not None else None, vector_dims),
                "output": _vector(records.get("fc2", ffn_output)[0], vector_dims),
                "formula": "W2 " + type(block.ffn.act).__name__ + "(W1 x)",
            }
        )
    else:
        mlp["note"] = (
            type(block.ffn).__name__
            + " is not one of the catalogue feed-forward modules; only its input and "
            "output are shown."
        )
    detail["mlp"] = mlp

    # ---- the replay must reproduce the block it claims to explain ----
    if block.pre_norm:
        replayed = after_attention + ffn_output * block.residual_scale
    else:
        replayed = block.norm2(after_attention + ffn_output * block.residual_scale)
    detail["residual_after_attention"] = _vector(after_attention[0], vector_dims)
    detail["verification"] = {
        "attention_max_abs_diff": _round(attention_diff, 9),
        "block_max_abs_diff": _round(float((replayed - reference).abs().max().item()), 9),
        "tolerance": 1e-4,
        "ok": bool(attention_diff <= 1e-4 and (replayed - reference).abs().max() <= 1e-4),
    }
    return detail


def summarize_config(config: Dict[str, Any], fallback_name: Optional[str] = None) -> Dict[str, Any]:
    """Describe a stored Studio/canvas config without instantiating any weights."""
    layers = config.get("layers_config") or config.get("layers") or []
    graphs = [layer for layer in layers if isinstance(layer, dict)]
    canvas_nodes = [layer for layer in graphs if "componentId" in layer or "component_id" in layer]
    family = str(
        config.get("architecture_family") or config.get("architecture_type") or "decoder_only"
    )
    n_q = int(config.get("n_q") or 0)
    n_kv = int(config.get("n_kv") or config.get("n_kv_heads") or 0)
    return {
        "name": config.get("name") or fallback_name or config.get("id") or "Untitled network",
        "task": config.get("task_type") or config.get("task"),
        "family": family,
        "d_model": int(config.get("d_model") or 0),
        "n_layers": int(config.get("n_layers") or len(graphs)),
        "n_heads": n_q,
        "n_kv_heads": n_kv,
        "d_ff": int(config.get("d_ff") or 0),
        "vocab_size": int(config.get("vocab_size") or 0),
        "parameters": config.get("total_parameters") or config.get("parameters"),
        "canvas_nodes": len(canvas_nodes),
        "explainable": bool(config.get("d_model") and config.get("vocab_size")),
    }


def describe_model(model: torch.nn.Module) -> Dict[str, Any]:
    """A compact description of what the visualisation is about to draw."""
    pos_emb = getattr(model, "pos_emb", None)
    pos_kind = getattr(model, "pos_encoding", "rope")
    if isinstance(pos_emb, LearnedPositionalEmbedding):
        pos_kind = "learned"
    elif isinstance(pos_emb, SinusoidalPositionalEncoding):
        pos_kind = "sinusoidal"
    if hasattr(model, "layers") and hasattr(model, "rotary") and not hasattr(model, "blocks"):
        # src.model.architecture.CausalLM, the hand written General Causal LM.
        cfg = getattr(model, "config", None)
        stack = list(getattr(model, "layers", []))
        attn = stack[0].attn if stack else None
        n_q = int(getattr(attn, "n_q", getattr(cfg, "n_q", 0)))
        n_kv = int(getattr(attn, "n_kv", getattr(cfg, "n_kv", 0)))
        return {
            "family": "causal_lm",
            "architecture": getattr(cfg, "architecture", "causal_lm"),
            "n_layers": len(stack),
            "d_model": int(getattr(cfg, "d_model", 0)),
            "d_h": int(getattr(attn, "d_h", 0)),
            "vocab_size": int(getattr(cfg, "vocab_size", 0)),
            "max_seq_len": int(getattr(cfg, "max_seq_len", 0)),
            "norm_type": "rmsnorm",
            "pos_encoding": "rope",
            "position_is_additive": False,
            "ffn_kind": "swiglu",
            "attention_kind": "mha" if n_q == n_kv else ("mqa" if n_kv == 1 else "gqa"),
            "n_heads": n_q,
            "n_kv_heads": n_kv,
            "local_conv": bool(getattr(cfg, "use_local_conv", False)),
            "qk_norm": bool(getattr(cfg, "qk_norm", False)),
            "kernel_size": int(getattr(cfg, "kernel_size", 0)),
            "tied_embeddings": bool(getattr(cfg, "tie_word_embeddings", False)),
            "total_parameters": int(sum(p.numel() for p in model.parameters())),
            "block_types": [type(block).__name__ for block in stack],
        }
    blocks = list(getattr(model, "blocks", []))
    first = blocks[0] if blocks else None
    attention = getattr(first, "attention", None)
    attention_kind = None
    if isinstance(attention, GroupedQueryAttention):
        attention_kind = (
            "mha" if attention.n_q == attention.n_kv else ("mqa" if attention.n_kv == 1 else "gqa")
        )
    return {
        "family": getattr(model, "family", "decoder_only"),
        "n_layers": len(blocks),
        "d_model": int(getattr(model, "d_model", 0)),
        "d_h": int(getattr(attention, "d_h", 0)),
        "vocab_size": int(getattr(model, "vocab_size", 0)),
        "max_seq_len": int(getattr(model, "max_seq_len", 0)),
        "norm_type": getattr(model, "norm_type", "rmsnorm"),
        "pos_encoding": pos_kind,
        "position_is_additive": pos_emb is not None,
        "ffn_kind": _ffn_kind(first.ffn) if isinstance(first, GenericTransformerBlock) else None,
        "attention_kind": attention_kind,
        "n_heads": int(getattr(attention, "n_q", 0)),
        "n_kv_heads": int(getattr(attention, "n_kv", 0)),
        "local_conv": bool(getattr(first, "use_local_conv", False)),
        "qk_norm": bool(getattr(first, "qk_norm_enabled", False)),
        "tied_embeddings": bool(getattr(model, "tie_word_embeddings", False)),
        "total_parameters": int(sum(p.numel() for p in model.parameters())),
        "block_types": [type(block).__name__ for block in blocks],
    }


def _model_device(model: torch.nn.Module) -> torch.device:
    """Where the model actually lives, so the replay tensors follow it."""
    try:
        return next(model.parameters()).device
    except StopIteration:  # pragma: no cover - parameterless stub
        return torch.device("cpu")


def _prepare_tokens(input_ids: Sequence[int], max_tokens: int) -> List[int]:
    tokens = [int(token_id) for token_id in input_ids][: max(1, int(max_tokens))]
    if not tokens:
        raise ExplainerError("The prompt produced no tokens.")
    return tokens


def _build_payload(
    model: torch.nn.Module,
    layer_detail: Optional[Dict[str, Any]],
    layers: List[Dict[str, Any]],
    embeddings: Dict[str, Any],
    tokens: List[int],
    last_logits: torch.Tensor,
    layer_index: int,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": describe_model(model),
        "tokens": {"ids": tokens, "count": len(tokens)},
        "embeddings": embeddings,
        "layers": layers,
        "layer": layer_detail,
        "layer_index": layer_index,
        "logits": [_round(value) for value in last_logits.tolist()],
        "data_source": "live-weights",
    }
    if layer_detail is None:
        payload["limitation"] = (
            "Layer " + str(layer_index) + " is not a catalogue transformer block, so only the "
            "per-layer summaries can be shown for it."
        )
    elif layer_detail.get("type") == "opaque":
        payload["limitation"] = layer_detail.get("reason")
    return payload


def _explain_modular(
    model: torch.nn.Module,
    tokens: List[int],
    layer_index: int,
    head_index: int,
    vector_dims: int,
) -> Dict[str, Any]:
    blocks = list(getattr(model, "blocks"))
    layer_index = max(0, min(int(layer_index), len(blocks) - 1))

    ids = torch.tensor([tokens], dtype=torch.long).to(_model_device(model))
    token_embedding = model.embed_tokens(ids)
    pos_emb = getattr(model, "pos_emb", None)
    if pos_emb is not None:
        with_position = pos_emb(token_embedding)
        position_delta = with_position - token_embedding
        input_embedding = with_position
    else:
        position_delta = torch.zeros_like(token_embedding)
        input_embedding = token_embedding

    hidden = input_embedding
    layers: List[Dict[str, Any]] = []
    layer_detail: Optional[Dict[str, Any]] = None
    for index, block in enumerate(blocks):
        before = hidden
        if index == layer_index and isinstance(block, GenericTransformerBlock):
            layer_detail = _block_detail(block, before, vector_dims, head_index)
            layer_detail["index"] = index
        hidden = block(before)
        layers.append(
            {
                "index": index,
                "type": type(block).__name__,
                "delta_norm": _round(float((hidden - before).norm().item())),
                "output_norm": _round(float(hidden.norm().item())),
            }
        )

    final_norm = getattr(model, "final_norm", None)
    final_hidden = final_norm(hidden) if final_norm is not None else hidden
    head = getattr(model, "lm_head", None)
    logits = head(final_hidden) if head is not None else final_hidden
    model_info = describe_model(model)
    embeddings = {
        "token": _vector(token_embedding[0], vector_dims),
        "position": _vector(position_delta[0], vector_dims),
        "input": _vector(input_embedding[0], vector_dims),
        "position_kind": model_info["pos_encoding"],
        "position_is_additive": model_info["position_is_additive"],
        "final_norm": _vector(final_hidden[0], vector_dims),
    }
    return _build_payload(
        model, layer_detail, layers, embeddings, tokens, logits[0, -1].to(torch.float32).cpu(), layer_index
    )


def _legacy_block_detail(
    block: torch.nn.Module,
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    vector_dims: int,
    head_index: int,
    index: int,
) -> Dict[str, Any]:
    """Replay one `src.model.architecture.TransformerBlock` (the 48.5M CausalLM).

    That block owns its own attention (`CausalSelfAttention`) rather than the
    catalogue `GroupedQueryAttention`, with the same stage semantics:
    norm -> optional conv -> q/k/v -> QK-norm -> RoPE -> GQA repeat -> causal softmax.
    """
    from ..model.architecture import apply_rope

    attn = block.attn
    config = attn.config
    reference = block(x, cos, sin).detach()

    norm_attn = block.attn_norm(x)
    # src.model.local_conv.CausalDepthwiseConv1d already adds its own residual, so
    # its output IS the conv input (unlike the modular catalogue conv, which does not).
    attn_input = block.attn_conv(norm_attn) if getattr(config, "use_local_conv", False) else norm_attn
    conv_delta = attn_input - norm_attn

    q = attn.q_proj(attn_input)
    k = attn.k_proj(attn_input)
    v = attn.v_proj(attn_input)
    if getattr(config, "use_local_conv", False):
        qkv = attn.qkv_conv(torch.cat([q, k, v], dim=-1))
        sizes = [attn.n_q * attn.d_h, attn.n_kv * attn.d_h, attn.n_kv * attn.d_h]
        q, k, v = torch.split(qkv, sizes, dim=-1)
    batch, seq_len, _ = q.shape
    q = q.view(batch, seq_len, attn.n_q, attn.d_h)
    k = k.view(batch, seq_len, attn.n_kv, attn.d_h)
    if getattr(config, "qk_norm", True):
        q = attn.q_norm(q)
        k = attn.k_norm(k)
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.view(batch, seq_len, attn.n_kv, attn.d_h).transpose(1, 2)
    q_proj_out, k_proj_out, v_proj_out = q.detach(), k.detach(), v.detach()
    q = apply_rope(q, cos, sin)
    k = apply_rope(k, cos, sin)

    q_heads, k_heads, v_heads = q, k, v
    groups = max(1, attn.n_q // attn.n_kv)
    k_rep = k.repeat_interleave(groups, dim=1)
    v_rep = v.repeat_interleave(groups, dim=1)
    raw = q @ k_rep.transpose(-2, -1)
    scaled = raw / math.sqrt(attn.d_h)
    causal = torch.triu(
        torch.full((seq_len, seq_len), float("-inf"), device=x.device, dtype=x.dtype), diagonal=1
    )
    masked = scaled + causal
    probs = torch.softmax(masked, dim=-1)
    blended = probs @ v_rep
    concatenated = blended.transpose(1, 2).contiguous().view(batch, seq_len, attn.d_model)
    out = attn.o_proj(concatenated) * float(getattr(attn, "scale", 1.0))
    attention_diff = float((out - attn(attn_input, cos, sin)).abs().max().item())

    head_index = max(0, min(head_index, int(attn.n_q) - 1))
    kv_head = head_index // groups

    norm_ffn = block.ffn_norm(x + out)
    mlp_input = block.ffn_conv(norm_ffn) if getattr(config, "use_local_conv", False) else norm_ffn
    mlp = block.mlp
    gate = mlp.gate_proj(mlp_input)
    up = mlp.up_proj(mlp_input)
    if getattr(config, "use_local_conv", False):
        merged = mlp.gate_conv(torch.cat([gate, up], dim=-1))
        gate, up = torch.split(merged, [mlp.d_ff, mlp.d_ff], dim=-1)
    hidden = F.silu(gate) * up
    mlp_out = mlp.down_proj(hidden) * float(getattr(mlp, "scale", 1.0))
    mlp_diff = float((mlp_out - mlp(mlp_input)).abs().max().item())
    replayed = x + out + mlp_out
    block_diff = float((replayed - reference).abs().max().item())

    detail: Dict[str, Any] = {
        "index": index,
        "type": "transformer",
        "pre_norm": True,
        "residual_scale": float(getattr(attn, "scale", 1.0)),
        "input": _vector(x[0], vector_dims),
        "output": _vector(reference[0], vector_dims),
        "norm1": _vector(norm_attn, vector_dims),
        "residual_after_attention": _vector(x + out, vector_dims),
        "attention": {
            "kind": "mha" if attn.n_q == attn.n_kv else ("mqa" if attn.n_kv == 1 else "gqa"),
            "n_heads": int(attn.n_q),
            "n_kv_heads": int(attn.n_kv),
            "group_size": groups,
            "d_head": int(attn.d_h),
            "causal": True,
            "window_size": None,
            "mask_kind": "causal",
            "rope": True,
            "qk_norm": bool(getattr(config, "qk_norm", False)),
            "dropout": 0.0,
            "head_index": head_index,
            "kv_head_index": kv_head,
            "q_proj": _vector(q_proj_out[0, head_index], vector_dims),
            "k_proj": _vector(k_proj_out[0, kv_head], vector_dims),
            "v_proj": _vector(v_proj_out[0, kv_head], vector_dims),
            "q": _vector(q_heads[0, head_index], vector_dims),
            "k": _vector(k_heads[0, kv_head], vector_dims),
            "v": _vector(v_heads[0, kv_head], vector_dims),
            "kv_shared_by_heads": [i for i in range(int(attn.n_q)) if i // groups == kv_head],
            "scores": _matrix(raw[0, head_index]),
            "scaled": _matrix(scaled[0, head_index]),
            "masked": _matrix(masked[0, head_index]),
            "probabilities": _matrix(probs[0, head_index]),
            "head_output": _vector(blended[0, head_index], vector_dims),
            "concat": _vector(concatenated[0], vector_dims),
            "output": _vector(out[0], vector_dims),
            "projections": {
                "q_out_features": int(attn.q_proj.out_features),
                "k_out_features": int(attn.k_proj.out_features),
                "v_out_features": int(attn.v_proj.out_features),
                "out_features": int(attn.o_proj.out_features),
            },
            "scale": _round(1.0 / math.sqrt(attn.d_h), 9),
        },
        "conv": _vector(conv_delta, vector_dims),
        "mlp": {
            "kind": "swiglu",
            "input": _vector(mlp_input, vector_dims),
            "gate": _vector(F.silu(gate)[0], vector_dims),
            "up": _vector(up[0], vector_dims),
            "expanded": _vector(hidden[0], vector_dims),
            "activation_name": "SiLU",
            "formula": "W_down( SiLU(W_gate x) * (W_up x) )",
            "output": _vector(mlp_out[0], vector_dims),
            "note": None,
        },
        "verification": {
            "attention_max_abs_diff": _round(attention_diff, 9),
            "mlp_max_abs_diff": _round(mlp_diff, 9),
            "block_max_abs_diff": _round(block_diff, 9),
            "tolerance": 1e-4,
            "ok": bool(attention_diff <= 1e-4 and mlp_diff <= 1e-4 and block_diff <= 1e-4),
        },
    }
    return detail


def _explain_causal_lm(
    model: torch.nn.Module,
    tokens: List[int],
    layer_index: int,
    head_index: int,
    vector_dims: int,
) -> Dict[str, Any]:
    layers_stack = list(getattr(model, "layers"))
    layer_index = max(0, min(int(layer_index), len(layers_stack) - 1))

    ids = torch.tensor([tokens], dtype=torch.long).to(_model_device(model))
    cos, sin = model.rotary.get_cos_sin(ids.shape[1], device=ids.device, dtype=torch.float32)
    token_embedding = model.embed_tokens(ids)
    position_delta = torch.zeros_like(token_embedding)

    hidden = token_embedding
    layers: List[Dict[str, Any]] = []
    layer_detail: Optional[Dict[str, Any]] = None
    for index, block in enumerate(layers_stack):
        before = hidden
        if index == layer_index:
            layer_detail = _legacy_block_detail(block, before, cos, sin, vector_dims, head_index, index)
        hidden = block(before, cos, sin)
        layers.append(
            {
                "index": index,
                "type": type(block).__name__,
                "delta_norm": _round(float((hidden - before).norm().item())),
                "output_norm": _round(float(hidden.norm().item())),
            }
        )

    final_hidden = model.norm(hidden)
    logits = model.lm_head(final_hidden)
    embeddings = {
        "token": _vector(token_embedding[0], vector_dims),
        "position": _vector(position_delta[0], vector_dims),
        "input": _vector(token_embedding[0], vector_dims),
        "position_kind": "rope",
        "position_is_additive": False,
        "rope_note": (
            "RoPE rotates query and key vectors inside every attention block; it never "
            "adds a vector to the input embedding, so the positional delta here is zero."
        ),
        "final_norm": _vector(final_hidden[0], vector_dims),
    }
    return _build_payload(
        model, layer_detail, layers, embeddings, tokens, logits[0, -1].to(torch.float32).cpu(), layer_index
    )


def explain_forward(
    model: torch.nn.Module,
    input_ids: Sequence[int],
    *,
    layer_index: int = 0,
    head_index: int = 0,
    max_tokens: int = MAX_TOKENS_DEFAULT,
    vector_dims: int = VECTOR_DIMS_DEFAULT,
) -> Dict[str, Any]:
    """Run one real forward pass and return the tensors the visualisation needs."""
    tokens = _prepare_tokens(input_ids, max_tokens)
    if getattr(model, "embed_tokens", None) is None:
        raise ExplainerError(
            "This network consumes dense features instead of token ids, so there is nothing "
            "to tokenise or highlight."
        )
    modular = hasattr(model, "blocks") and len(getattr(model, "blocks")) > 0
    legacy = hasattr(model, "layers") and hasattr(model, "rotary")
    if not modular and not legacy:
        raise ExplainerError(
            "This network is not a token transformer (no block stack), so the expl"
            "ainer cannot walk it."
        )

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            if modular:
                return _explain_modular(model, tokens, layer_index, head_index, vector_dims)
            return _explain_causal_lm(model, tokens, layer_index, head_index, vector_dims)
    finally:
        if was_training:
            model.train()


__all__ = ["ExplainerError", "describe_model", "explain_forward", "summarize_config"]