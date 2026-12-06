"""
Single source of truth for Network Studio's component library.

Each catalog entry carries its level (Layer, Module, Architecture Block), UI
metadata, tensor contracts, schema, validation, parameter formula, PyTorch
reference, composition manifest, runtime support and implementation factory.
The /api/networks/components endpoint serializes this module; the frontend
does not keep a parallel block list.

Only entries whose factory returns a real torch.nn.Module are registered.
Optional backends that are not installed (for example mamba_ssm) are reported
as unavailable rather than exposed as placeholder blocks.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .component_ops import (
    ActivationLayer,
    AdaptiveAvgPool1dLayer,
    ALiBiBias,
    BilinearProjection,
    ComposedBlock,
    Concatenate,
    Conv1dLayer,
    Conv2dLayer,
    Conv3dLayer,
    ConvBlock,
    ConvTranspose1dLayer,
    DiagonalSSM,
    DropPath,
    EmbeddingPositionModule,
    EncoderDecoderBlock,
    ExpertRouter,
    FactorizedEmbedding,
    FeedForwardModule,
    GatedActivationUnit,
    GatedMLP,
    GatedResidual,
    GatedStateSpaceLayer,
    GlobalAvgPool1d,
    LayerScale,
    LinearAttention,
    LowRankLinear,
    Merge,
    MixtureOfExperts,
    MoEBlock,
    Multiply,
    OutputHead,
    Pool1dLayer,
    Pool2dLayer,
    PositionalEncodingModule,
    QKVProjection,
    RecurrentBlock,
    RecurrentEncoder,
    ResidualAdd,
    SegmentEmbedding,
    SeparableConv1d,
    SpatialDropout1d,
    Split,
    SSMBlock,
    StrategyPool,
    TemporalConvBlock,
    ThreeLayerMLP,
    TransformerEncoderBlock,
    WeightTiedLinear,
)
from .components import (
    CausalDepthwiseConv1d,
    GenericTransformerBlock,
    GroupedQueryAttention,
    LearnedPositionalEmbedding,
    SinusoidalPositionalEncoding,
    get_norm_layer,
)


CATALOG_VERSION = "2026.02.1"

LEVEL_LABELS = {
    "layer": "Layer",
    "module": "Module",
    "architecture": "Architecture Block",
}

DEVICE_SUPPORT = ["cpu", "cuda"]
DTYPE_SUPPORT = ["float32", "float64", "float16", "bfloat16"]


@dataclass(frozen=True)
class Category:
    id: str
    name: str
    icon: str
    description: str
    order: int


CATEGORIES: Sequence[Category] = (
    Category("input_embeddings", "Input & Embeddings", "LogIn", "Token, feature, segment and positional embedding paths.", 1),
    Category("positional_encoding", "Positional Encoding", "MapPin", "Absolute and relative order signals applied to sequence states.", 2),
    Category("attention", "Attention", "Orbit", "Self, cross, sparse and linear token-mixing operations.", 3),
    Category("normalization", "Normalization", "Layers", "Activation-scale and batch statistics normalization.", 4),
    Category("feed_forward", "Feed Forward & MLP", "ChartNoAxesColumn", "Pointwise expansion, gating and sparse expert networks.", 5),
    Category("activation", "Activation", "Zap", "Elementwise nonlinearities and gated activation units.", 6),
    Category("linear_projection", "Linear & Projection", "MoveRight", "Dense, factorized, bilinear and tied projections.", 7),
    Category("residual", "Residual & Connections", "GitBranch", "Residual addition, gating, scaling and branch merges.", 8),
    Category("regularization", "Regularization", "Shield", "Dropout families used during training only.", 9),
    Category("convolution", "Convolution", "Grid3x3", "Causal, depthwise, 2D/3D and pooling operations.", 10),
    Category("recurrent", "Recurrent & Sequence", "Repeat", "RNN, LSTM, GRU and temporal convolutional encoders.", 11),
    Category("state_space", "State Space Models", "Waves", "Diagonal and gated state-space sequence mixers.", 12),
    Category("output", "Output", "LogOut", "Language-model, classification, regression and token heads.", 13),
)


def _field(
    key: str,
    label: str,
    kind: str,
    default: Any,
    *,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
    step: Optional[float] = None,
    options: Optional[Sequence[str]] = None,
    description: str = "",
) -> Dict[str, Any]:
    entry: Dict[str, Any] = {
        "key": key,
        "label": label,
        "type": kind,
        "default": default,
        "description": description,
    }
    if minimum is not None:
        entry["min"] = minimum
    if maximum is not None:
        entry["max"] = maximum
    if step is not None:
        entry["step"] = step
    if options is not None:
        entry["options"] = list(options)
    return entry


def _comp(
    component_id: str,
    name: str,
    level: str,
    category: str,
    icon: str,
    description: str,
    input_contract: str,
    output_contract: str,
    factory: str,
    fields: Sequence[Dict[str, Any]],
    *,
    pytorch_reference: str,
    parameter_formula: str,
    validation: Sequence[str] = (),
    children: Sequence[Dict[str, str]] = (),
    tags: Sequence[str] = (),
    notes: str = "",
    internal_options: Optional[Dict[str, Any]] = None,
    legacy_layer_types: Sequence[str] = (),
    expandable: Optional[bool] = None,
    has_parameters: bool = True,
    dependencies: Sequence[str] = ("torch>=2.0",),
    optional_dependencies: Sequence[str] = (),
) -> Dict[str, Any]:
    defaults = {field["key"]: field["default"] for field in fields}
    is_expandable = bool(children) if expandable is None else bool(expandable)
    return {
        "id": component_id,
        "name": name,
        "level": level,
        "level_label": LEVEL_LABELS[level],
        "category": category,
        "icon": icon,
        "description": description,
        "input_contract": input_contract,
        "output_contract": output_contract,
        "default_config": defaults,
        "config_schema": [dict(field) for field in fields],
        "validation": list(validation),
        "parameter_formula": parameter_formula,
        "pytorch_reference": pytorch_reference,
        "factory": factory,
        "children": list(children),
        "expandable": is_expandable,
        "has_parameters": has_parameters,
        "serialization": {"format": "state_dict", "supported": True},
        "training": True,
        "inference": True,
        "dtypes": list(DTYPE_SUPPORT),
        "devices": list(DEVICE_SUPPORT),
        "dependencies": list(dependencies),
        "optional_dependencies": list(optional_dependencies),
        "tags": list(tags),
        "notes": notes,
        "internal_options": internal_options or {},
        "legacy_layer_types": list(legacy_layer_types),
        "available": True,
    }


def _child(component_id: str, role: str) -> Dict[str, str]:
    return {"component_id": component_id, "role": role}


SEQ = "[B, S, D]"

_COMPONENTS: List[Dict[str, Any]] = []


def _register(entry: Dict[str, Any]) -> None:
    if any(existing["id"] == entry["id"] for existing in _COMPONENTS):
        raise ValueError(f"Duplicate component id: {entry['id']}")
    _COMPONENTS.append(entry)


# ---------------- 01 Input & Embeddings ----------------

_register(_comp(
    "token_embedding", "Token Embedding", "layer", "input_embeddings", "LogIn",
    "Maps int64 token ids to learned dense vectors. This is a real lookup table with a vocabulary-sized parameter bank.",
    "[B, S] (int64)", "[B, S, d_model]", "embedding",
    [
        _field("vocab_size", "Vocabulary size", "int", 12288, minimum=1, maximum=2_000_000, description="Number of embedding rows."),
        _field("d_model", "Model width", "int", 512, minimum=1, maximum=65536, description="Embedding vector width."),
        _field("padding_idx", "Padding index", "int", -1, minimum=-1, maximum=2_000_000, description="-1 disables padding; otherwise the row is frozen at zero."),
    ],
    pytorch_reference="torch.nn.Embedding",
    parameter_formula="vocab_size * d_model (padding row still allocated)",
    validation=["vocab_size > 0", "d_model > 0", "padding_idx is -1 or inside the vocabulary"],
    tags=["token", "vocabulary", "lookup"],
    legacy_layer_types=["token_emb", "Embedding", "TokenEmbedding"],
))
_register(_comp(
    "embedding_projection", "Embedding Projection", "layer", "input_embeddings", "MoveRight",
    "Projects continuous feature vectors into the model width. Use this for tabular or precomputed features rather than token ids.",
    "[B, S, in_features]", "[B, S, out_features]", "linear",
    [
        _field("in_features", "Input features", "int", 256, minimum=1, maximum=1_000_000),
        _field("out_features", "Output features", "int", 512, minimum=1, maximum=1_000_000),
        _field("bias", "Bias", "bool", True),
    ],
    pytorch_reference="torch.nn.Linear",
    parameter_formula="in_features * out_features + (out_features if bias else 0)",
    validation=["features > 0"],
    tags=["features", "projection", "input"],
))
_register(_comp(
    "factorized_embedding", "Factorized Embedding", "layer", "input_embeddings", "Boxes",
    "Stores a low-rank vocabulary table and projects it up to the model width. Saves parameters when vocab_size * rank is much smaller than vocab_size * d_model.",
    "[B, S] (int64)", "[B, S, d_model]", "factorized_embedding",
    [
        _field("vocab_size", "Vocabulary size", "int", 12288, minimum=1, maximum=2_000_000),
        _field("d_model", "Model width", "int", 512, minimum=1, maximum=65536),
        _field("rank", "Embedding rank", "int", 128, minimum=1, maximum=65536),
    ],
    pytorch_reference="src.networks.component_ops.FactorizedEmbedding",
    parameter_formula="vocab_size * rank + rank * d_model",
    validation=["rank <= d_model"],
    tags=["token", "low-rank", "memory"],
))
_register(_comp(
    "embedding_position_module", "Embedding + Position Module", "module", "input_embeddings", "Layers",
    "A reusable input stem that combines a token lookup, an absolute positional signal and dropout.",
    "[B, S] (int64)", "[B, S, d_model]", "embedding_position",
    [
        _field("vocab_size", "Vocabulary size", "int", 12288, minimum=1, maximum=2_000_000),
        _field("d_model", "Model width", "int", 512, minimum=1, maximum=65536),
        _field("max_seq_len", "Maximum sequence length", "int", 2048, minimum=1, maximum=1_000_000),
        _field("position_mode", "Position mode", "str", "learned", options=["learned", "sinusoidal", "none"]),
        _field("dropout", "Embedding dropout", "float", 0.0, minimum=0.0, maximum=1.0, step=0.01),
    ],
    pytorch_reference="src.networks.component_ops.EmbeddingPositionModule",
    parameter_formula="vocab_size*d_model + (max_seq_len*d_model when learned else 0)",
    validation=["position_mode is supported", "dropout in [0, 1]"],
    children=[_child("token_embedding", "lookup"), _child("position_encoding", "order signal"), _child("dropout", "regularization")],
    tags=["input", "embedding", "composition"],
))

# ---------------- 02 Positional Encoding ----------------

_register(_comp(
    "position_encoding", "Positional Encoding", "layer", "positional_encoding", "MapPin",
    "Adds learned absolute positions, fixed sinusoidal positions, or nothing to an existing sequence representation.",
    SEQ, SEQ, "position_encoding",
    [
        _field("d_model", "Model width", "int", 512, minimum=1, maximum=65536),
        _field("max_seq_len", "Maximum sequence length", "int", 2048, minimum=1, maximum=1_000_000),
        _field("mode", "Encoding", "str", "learned", options=["learned", "sinusoidal", "none"]),
    ],
    pytorch_reference="src.networks.component_ops.PositionalEncodingModule",
    parameter_formula="max_seq_len*d_model for learned; 0 for sinusoidal/none",
    validation=["mode is learned, sinusoidal or none"],
    tags=["absolute", "position", "learned", "sinusoidal"],
    notes="RoPE and ALiBi are attention-internal options, configured on attention blocks rather than applied as tensor layers.",
    internal_options={"rope": "available through attention use_rope", "alibi": "implemented by ALiBiBias"},
    legacy_layer_types=["pos_emb", "PositionalEncoding"],
))
_register(_comp(
    "segment_embedding", "Segment Embedding", "layer", "positional_encoding", "Tags",
    "Adds a learned token-type or segment vector, used by BERT-style pair inputs.",
    "[B, S, D] + optional [B, S] segment ids", "[B, S, D]", "segment_embedding",
    [
        _field("num_segments", "Number of segments", "int", 2, minimum=1, maximum=1024),
        _field("d_model", "Model width", "int", 512, minimum=1, maximum=65536),
    ],
    pytorch_reference="src.networks.component_ops.SegmentEmbedding",
    parameter_formula="num_segments * d_model",
    validation=["num_segments > 0"],
    tags=["segment", "token-type", "bert"],
))
_register(_comp(
    "rotary_attention", "RoPE Self-Attention", "module", "positional_encoding", "RotateCw",
    "A self-attention module that applies rotary position embeddings to queries and keys before the dot product.",
    SEQ, SEQ, "attention",
    [
        _field("d_model", "Model width", "int", 512, minimum=1, maximum=65536),
        _field("n_heads", "Query heads", "int", 8, minimum=1, maximum=1024),
        _field("n_kv_heads", "KV heads", "int", 8, minimum=1, maximum=1024),
        _field("head_dim", "Head dimension (0 = auto)", "int", 0, minimum=0, maximum=4096),
        _field("max_seq_len", "RoPE cache length", "int", 2048, minimum=1, maximum=1_000_000),
        _field("dropout", "Attention dropout", "float", 0.0, minimum=0.0, maximum=1.0, step=0.01),
        _field("bias", "Projection bias", "bool", False),
    ],
    pytorch_reference="src.networks.components.GroupedQueryAttention(use_rope=True)",
    parameter_formula="4*d_model^2 when n_kv_heads=n_heads (GQA reduces K/V terms)",
    validation=["d_model divisible by n_heads", "n_heads divisible by n_kv_heads", "head_dim=0 or n_heads*head_dim=d_model"],
    children=[_child("qkv_projection", "q/k/v"), _child("attention_output_projection", "output"), _child("dropout", "attention dropout")],
    tags=["rope", "rotary", "attention", "composition"],
))
# ---------------- 03 Attention ----------------

_ATTN_FIELDS = [
    _field("d_model", "Model width", "int", 512, minimum=1, maximum=65536),
    _field("n_heads", "Query heads", "int", 8, minimum=1, maximum=1024),
    _field("n_kv_heads", "KV heads", "int", 8, minimum=1, maximum=1024),
    _field("head_dim", "Head dimension (0 = auto)", "int", 0, minimum=0, maximum=4096),
    _field("dropout", "Attention dropout", "float", 0.0, minimum=0.0, maximum=1.0, step=0.01),
    _field("bias", "Projection bias", "bool", False),
    _field("causal", "Causal mask", "bool", True),
    _field("window_size", "Sliding window (0 = global)", "int", 0, minimum=0, maximum=1_000_000),
    _field("qk_norm", "QK RMSNorm", "bool", False),
    _field("use_rope", "Rotary positions", "bool", False),
    _field("max_seq_len", "RoPE cache length", "int", 2048, minimum=1, maximum=1_000_000),
]
_ATTN_VALIDATION = [
    "d_model divisible by n_heads",
    "n_heads divisible by n_kv_heads",
    "head_dim=0 (auto) or n_heads*head_dim=d_model",
    "dropout in [0, 1]",
]

_register(_comp(
    "single_head_attention", "Single-Head Attention", "layer", "attention", "Orbit",
    "One full-width attention head. Correct as a baseline but expensive: each head sees the entire model width.",
    SEQ, SEQ, "attention",
    [
        _field("d_model", "Model width", "int", 512, minimum=1, maximum=65536),
        _field("dropout", "Attention dropout", "float", 0.0, minimum=0.0, maximum=1.0, step=0.01),
        _field("bias", "Projection bias", "bool", False),
        _field("causal", "Causal mask", "bool", True),
        _field("window_size", "Sliding window (0 = global)", "int", 0, minimum=0, maximum=1_000_000),
        _field("qk_norm", "QK RMSNorm", "bool", False),
        _field("use_rope", "Rotary positions", "bool", False),
        _field("max_seq_len", "RoPE cache length", "int", 2048, minimum=1, maximum=1_000_000),
    ],
    pytorch_reference="src.networks.components.GroupedQueryAttention(n_q=1,n_kv=1)",
    parameter_formula="4*d_model^2 (+ 2*d_model for QK norm)",
    validation=["d_model > 0", "dropout in [0, 1]"],
    tags=["attention", "single-head", "baseline"],
))
_register(_comp(
    "multi_head_attention", "Multi-Head Attention", "layer", "attention", "Orbit",
    "Standard MHA: every query head owns an independent key and value projection. Full quality with the largest KV cache.",
    SEQ, SEQ, "attention",
    _ATTN_FIELDS,
    pytorch_reference="src.networks.components.GroupedQueryAttention (n_kv_heads=n_heads)",
    parameter_formula="d*(n_heads*d_h) + 2*d*(n_heads*d_h) + (n_heads*d_h)*d",
    validation=_ATTN_VALIDATION,
    tags=["attention", "mha", "self-attention"],
    legacy_layer_types=["mha", "MultiheadAttention", "MHAAttention", "MultiHeadAttention"],
))
_register(_comp(
    "grouped_query_attention", "Grouped-Query Attention (GQA)", "layer", "attention", "Orbit",
    "Query heads are split into groups that share key/value projections. The default 8 query / 2 KV layout cuts cache size without collapsing to a single KV head.",
    SEQ, SEQ, "attention",
    _ATTN_FIELDS,
    pytorch_reference="src.networks.components.GroupedQueryAttention",
    parameter_formula="d*(n_q*d_h) + 2*d*(n_kv*d_h) + (n_q*d_h)*d",
    validation=_ATTN_VALIDATION,
    tags=["attention", "gqa", "kv-cache"],
    legacy_layer_types=["gqa", "GQAAttention"],
))
_register(_comp(
    "multi_query_attention", "Multi-Query Attention (MQA)", "layer", "attention", "Orbit",
    "All query heads share one key/value head. Smallest KV cache of the standard attention family, with a possible quality trade-off.",
    SEQ, SEQ, "attention",
    _ATTN_FIELDS,
    pytorch_reference="src.networks.components.GroupedQueryAttention(n_kv=1)",
    parameter_formula="d^2 + 2*d*d_h + d^2",
    validation=_ATTN_VALIDATION,
    tags=["attention", "mqa", "kv-cache"],
    legacy_layer_types=["mqa", "MQAAttention"],
))
_register(_comp(
    "causal_self_attention", "Causal Self-Attention", "layer", "attention", "ArrowDownToLine",
    "Pre-norm-ready causal GQA with the mask applied inside scaled dot-product attention. Tokens cannot attend to the future.",
    SEQ, SEQ, "attention",
    _ATTN_FIELDS,
    pytorch_reference="src.networks.components.GroupedQueryAttention(causal=True)",
    parameter_formula="same as GQA",
    validation=_ATTN_VALIDATION,
    tags=["attention", "causal", "decoder", "gpt"],
    legacy_layer_types=["causal_attn", "CausalSelfAttention"],
))
_register(_comp(
    "bidirectional_self_attention", "Bidirectional Self-Attention", "layer", "attention", "Orbit",
    "Full self-attention without a causal mask, as used by encoder-only models such as BERT.",
    SEQ, SEQ, "attention",
    _ATTN_FIELDS,
    pytorch_reference="src.networks.components.GroupedQueryAttention(causal=False)",
    parameter_formula="same as GQA",
    validation=_ATTN_VALIDATION,
    tags=["attention", "encoder", "bert", "bidirectional"],
))
_register(_comp(
    "sliding_window_attention", "Sliding Window Attention", "layer", "attention", "ScanLine",
    "Local causal attention restricted to the most recent window. Memory and compute scale with the window rather than the full prefix.",
    SEQ, SEQ, "attention",
    _ATTN_FIELDS,
    pytorch_reference="src.networks.components.GroupedQueryAttention(window_size=...)",
    parameter_formula="same as GQA; attention matrix is masked to the window",
    validation=_ATTN_VALIDATION + ["window_size > 0"],
    tags=["attention", "local", "long-context"],
))
_register(_comp(
    "cross_attention", "Cross Attention", "layer", "attention", "GitMerge",
    "Queries from the decoder attend to encoder states supplied as a second tensor. Masking and head layout follow GQA.",
    "query [B, S_q, D] + context [B, S_kv, D]", "[B, S_q, D]", "attention",
    _ATTN_FIELDS,
    pytorch_reference="src.networks.components.GroupedQueryAttention(context=...)",
    parameter_formula="same as GQA",
    validation=_ATTN_VALIDATION,
    tags=["attention", "cross", "encoder-decoder", "translation"],
    legacy_layer_types=["cross_attn", "CrossAttention"],
))
_register(_comp(
    "linear_attention", "Linear Attention", "layer", "attention", "Sigma",
    "Kernelized linear attention with a cumulative key-value summary. Runs in O(S) time instead of materializing an S x S matrix.",
    SEQ, SEQ, "linear_attention",
    [
        _field("d_model", "Model width", "int", 512, minimum=1, maximum=65536),
        _field("n_heads", "Heads", "int", 8, minimum=1, maximum=1024),
        _field("head_dim", "Head dimension (0 = auto)", "int", 0, minimum=0, maximum=4096),
        _field("causal", "Causal summary", "bool", True),
        _field("bias", "Projection bias", "bool", False),
    ],
    pytorch_reference="src.networks.component_ops.LinearAttention",
    parameter_formula="4*d_model^2 when head_dim=d_model/n_heads",
    validation=["d_model divisible by n_heads", "head_dim=0 or n_heads*head_dim=d_model"],
    tags=["attention", "linear", "long-context"],
))
_register(_comp(
    "qkv_projection", "Q/K/V Projection", "layer", "attention", "SplitSquareHorizontal",
    "Three independent linear projections that produce query, key and value tensors with configurable widths.",
    "[B, S, d_model]", "q [B,S,q_dim], k [B,S,kv_dim], v [B,S,kv_dim]", "qkv_projection",
    [
        _field("d_model", "Input width", "int", 512, minimum=1, maximum=65536),
        _field("q_dim", "Query width", "int", 512, minimum=1, maximum=65536),
        _field("kv_dim", "Key/value width", "int", 128, minimum=1, maximum=65536),
        _field("bias", "Bias", "bool", False),
    ],
    pytorch_reference="src.networks.component_ops.QKVProjection",
    parameter_formula="d*q_dim + d*kv_dim*2 (+ biases)",
    validation=["d_model, q_dim, kv_dim > 0"],
    tags=["attention", "projection", "qkv"],
))
_register(_comp(
    "attention_output_projection", "Attention Output Projection", "layer", "attention", "MoveRight",
    "Projects concatenated attention heads back into the residual-stream width.",
    "[B, S, in_features]", "[B, S, out_features]", "linear",
    [
        _field("in_features", "Head width", "int", 512, minimum=1, maximum=65536),
        _field("out_features", "Output width", "int", 512, minimum=1, maximum=65536),
        _field("bias", "Bias", "bool", False),
    ],
    pytorch_reference="torch.nn.Linear",
    parameter_formula="in_features*out_features + (out_features if bias else 0)",
    validation=["features > 0"],
    tags=["attention", "projection", "output"],
))
_register(_comp(
    "self_attention_module", "Self-Attention Module", "module", "attention", "Orbit",
    "A reusable attention stage: Q/K/V projection, scaled dot-product mixing, output projection and dropout. Inspect its children or change head layout in the inspector.",
    SEQ, SEQ, "attention",
    _ATTN_FIELDS,
    pytorch_reference="src.networks.components.GroupedQueryAttention",
    parameter_formula="same as GQA",
    validation=_ATTN_VALIDATION,
    children=[_child("qkv_projection", "query/key/value"), _child("attention_output_projection", "head merge"), _child("dropout", "dropout")],
    tags=["attention", "module", "self-attention", "composition"],
))
_register(_comp(
    "cross_attention_module", "Cross-Attention Module", "module", "attention", "GitMerge",
    "A decoder cross-attention stage with separate query and context inputs, output projection and dropout.",
    "query [B,S_q,D] + context [B,S_kv,D]", "[B,S_q,D]", "attention",
    _ATTN_FIELDS,
    pytorch_reference="src.networks.components.GroupedQueryAttention(context=...)",
    parameter_formula="same as GQA",
    validation=_ATTN_VALIDATION,
    children=[_child("qkv_projection", "q/k/v"), _child("attention_output_projection", "head merge"), _child("dropout", "dropout")],
    tags=["attention", "cross", "module", "composition"],
))
# ---------------- 04 Normalization ----------------

_NORM_VALIDATION = ["d_model > 0", "eps > 0", "num_groups divides d_model when used"]
_register(_comp("layernorm", "LayerNorm", "layer", "normalization", "Layers",
    "Normalizes each token across the model width and applies a learned affine pair. The default pre-norm choice for transformers.",
    SEQ, SEQ, "layernorm", [
        _field("d_model", "Model width", "int", 512, minimum=1, maximum=65536),
        _field("eps", "Epsilon", "float", 1e-5, minimum=1e-12, maximum=1.0, step=1e-6),
        _field("affine", "Learn affine scale/shift", "bool", True),
    ], pytorch_reference="torch.nn.LayerNorm", parameter_formula="2*d_model when affine else 0",
    validation=_NORM_VALIDATION, tags=["norm", "layer", "pre-norm"], legacy_layer_types=["layernorm", "LayerNorm"]))
_register(_comp("rmsnorm", "RMSNorm", "layer", "normalization", "Layers",
    "Root-mean-square normalization with a learned scale and no mean subtraction. Cheaper than LayerNorm and standard in Llama-style models.",
    SEQ, SEQ, "rmsnorm", [
        _field("d_model", "Model width", "int", 512, minimum=1, maximum=65536),
        _field("eps", "Epsilon", "float", 1e-6, minimum=1e-12, maximum=1.0, step=1e-6),
    ], pytorch_reference="src.networks.components.RMSNorm", parameter_formula="d_model",
    validation=["d_model > 0", "eps > 0"], tags=["norm", "rms", "llama"], legacy_layer_types=["rmsnorm", "RMSNorm"]))
_register(_comp("batchnorm1d", "BatchNorm1d (Sequence)", "layer", "normalization", "Layers",
    "Batch normalization over [B, S, D] states using per-channel batch statistics. Training and inference behave differently because running statistics are used at inference.",
    SEQ, SEQ, "batchnorm1d", [
        _field("d_model", "Channels", "int", 512, minimum=1, maximum=65536),
        _field("eps", "Epsilon", "float", 1e-5, minimum=1e-12, maximum=1.0, step=1e-6),
        _field("affine", "Learn affine scale/shift", "bool", True),
    ], pytorch_reference="src.networks.components.SequenceBatchNorm1d", parameter_formula="2*d_model when affine; running stats are non-trainable buffers",
    validation=_NORM_VALIDATION, tags=["norm", "batch", "sequence"], legacy_layer_types=["batchnorm", "BatchNorm1d"]))
_register(_comp("groupnorm", "GroupNorm", "layer", "normalization", "Layers",
    "Divides channels into groups and normalizes within each group. Stable for small batches and common in convolutional stems.",
    SEQ, SEQ, "groupnorm", [
        _field("d_model", "Channels", "int", 512, minimum=1, maximum=65536),
        _field("num_groups", "Groups", "int", 32, minimum=1, maximum=1024),
        _field("eps", "Epsilon", "float", 1e-5, minimum=1e-12, maximum=1.0, step=1e-6),
        _field("affine", "Learn affine scale/shift", "bool", True),
    ], pytorch_reference="src.networks.components.SequenceGroupNorm", parameter_formula="2*d_model when affine else 0",
    validation=_NORM_VALIDATION, tags=["norm", "group", "conv"], legacy_layer_types=["GroupNorm"]))
_register(_comp("instancenorm1d", "InstanceNorm1d (Sequence)", "layer", "normalization", "Layers",
    "Normalizes every sample and channel independently across the sequence axis.",
    SEQ, SEQ, "instancenorm1d", [
        _field("d_model", "Channels", "int", 512, minimum=1, maximum=65536),
        _field("eps", "Epsilon", "float", 1e-5, minimum=1e-12, maximum=1.0, step=1e-6),
        _field("affine", "Learn affine scale/shift", "bool", False),
    ], pytorch_reference="src.networks.components.SequenceInstanceNorm1d", parameter_formula="2*d_model when affine else 0",
    validation=_NORM_VALIDATION, tags=["norm", "instance", "style"], legacy_layer_types=["InstanceNorm"]))
_register(_comp("scalenorm", "ScaleNorm", "layer", "normalization", "Layers",
    "Normalizes by the L2 norm of each token and learns one scalar gain. Minimal parameter overhead.",
    SEQ, SEQ, "scalenorm", [
        _field("d_model", "Model width", "int", 512, minimum=1, maximum=65536),
        _field("eps", "Epsilon", "float", 1e-6, minimum=1e-12, maximum=1.0, step=1e-6),
    ], pytorch_reference="src.networks.component_ops.ScaleNorm", parameter_formula="1 scalar",
    validation=["d_model > 0", "eps > 0"], tags=["norm", "scale", "lightweight"], legacy_layer_types=["ScaleNorm"]))
_register(_comp("batchnorm2d", "BatchNorm2d", "layer", "normalization", "Layers",
    "Batch normalization for image feature maps [B, C, H, W]. Uses running statistics during inference.",
    "[B, C, H, W]", "[B, C, H, W]", "batchnorm2d", [
        _field("d_model", "Channels", "int", 64, minimum=1, maximum=65536),
        _field("eps", "Epsilon", "float", 1e-5, minimum=1e-12, maximum=1.0, step=1e-6),
        _field("affine", "Learn affine scale/shift", "bool", True),
    ], pytorch_reference="torch.nn.BatchNorm2d", parameter_formula="2*channels when affine",
    validation=["channels > 0"], tags=["norm", "batch", "image"], legacy_layer_types=["BatchNorm2d"]))
_register(_comp("instancenorm2d", "InstanceNorm2d", "layer", "normalization", "Layers",
    "Per-sample, per-channel normalization for image features.",
    "[B, C, H, W]", "[B, C, H, W]", "instancenorm2d", [
        _field("d_model", "Channels", "int", 64, minimum=1, maximum=65536),
        _field("eps", "Epsilon", "float", 1e-5, minimum=1e-12, maximum=1.0, step=1e-6),
        _field("affine", "Learn affine scale/shift", "bool", False),
    ], pytorch_reference="torch.nn.InstanceNorm2d", parameter_formula="2*channels when affine",
    validation=["channels > 0"], tags=["norm", "instance", "image"], legacy_layer_types=["InstanceNorm2d"]))
_register(_comp("identity_norm", "Identity Normalization", "layer", "normalization", "Minus",
    "An explicit no-op normalization slot. Useful for ablations and for preserving tensor flow when testing whether a norm is necessary.",
    SEQ, SEQ, "identity_norm", [_field("d_model", "Model width", "int", 512, minimum=1, maximum=65536)],
    pytorch_reference="torch.nn.Identity", parameter_formula="0", validation=[], tags=["norm", "identity", "ablation"], has_parameters=False))

# ---------------- 05 Feed Forward & MLP ----------------

_FF_FIELDS = [
    _field("d_model", "Model width", "int", 512, minimum=1, maximum=65536),
    _field("d_ff", "Hidden width", "int", 2048, minimum=1, maximum=1_000_000),
    _field("activation", "Activation", "str", "gelu", options=["gelu", "silu", "relu", "tanh"]),
    _field("dropout", "Dropout", "float", 0.0, minimum=0.0, maximum=1.0, step=0.01),
    _field("bias", "Bias", "bool", False),
]
_register(_comp("standard_ffn", "Standard FFN", "module", "feed_forward", "ChartNoAxesColumn",
    "Two learned projections with an activation between them. This is the transformer position-wise feed-forward network.",
    SEQ, SEQ, "ffn", _FF_FIELDS, pytorch_reference="src.networks.components.StandardMLP",
    parameter_formula="d_model*d_ff + d_ff*d_model (+ biases)",
    validation=["d_model > 0", "d_ff > 0", "dropout in [0,1]"],
    children=[_child("linear_projection", "expand"), _child("gelu", "nonlinearity"), _child("linear_projection", "contract")],
    tags=["ffn", "mlp", "transformer"], legacy_layer_types=["mlp", "MLP", "DenseMLP"]))
_register(_comp("gated_ffn", "Gated FFN (SwiGLU / GeGLU)", "module", "feed_forward", "ChartNoAxesColumn",
    "Parallel gate and value projections multiplied elementwise before the output projection. Compared with a plain FFN, three matrices are used unless d_ff is reduced.",
    SEQ, SEQ, "gated_ffn", [
        _field("d_model", "Model width", "int", 512, minimum=1, maximum=65536),
        _field("d_ff", "Hidden width", "int", 1365, minimum=1, maximum=1_000_000),
        _field("activation", "Gate activation", "str", "silu", options=["silu", "gelu", "relu", "tanh"]),
        _field("dropout", "Dropout", "float", 0.0, minimum=0.0, maximum=1.0, step=0.01),
        _field("bias", "Bias", "bool", False),
    ], pytorch_reference="src.networks.component_ops.GatedMLP",
    parameter_formula="3*d_model*d_ff (+ biases)",
    validation=["d_model > 0", "d_ff > 0", "dropout in [0,1]"],
    children=[_child("linear_projection", "gate"), _child("silu", "gate activation"), _child("linear_projection", "value"), _child("linear_projection", "contract")],
    tags=["ffn", "swiglu", "geglu", "llama"], legacy_layer_types=["swiglu", "SwiGLU"]))
_register(_comp("three_layer_mlp", "Three-Layer MLP", "module", "feed_forward", "ChartNoAxesColumn",
    "Three projections with two activation stages. Use it for deeper pointwise mixing without changing sequence length.",
    SEQ, SEQ, "three_layer_mlp", [
        _field("d_model", "Model width", "int", 512, minimum=1, maximum=65536),
        _field("d_hidden", "First hidden width", "int", 2048, minimum=1, maximum=1_000_000),
        _field("d_ff", "Second hidden width", "int", 2048, minimum=1, maximum=1_000_000),
        _field("activation", "Activation", "str", "gelu", options=["gelu", "silu", "relu", "tanh"]),
        _field("dropout", "Dropout", "float", 0.0, minimum=0.0, maximum=1.0, step=0.01),
        _field("bias", "Bias", "bool", True),
    ], pytorch_reference="src.networks.component_ops.ThreeLayerMLP",
    parameter_formula="d_model*d_hidden + d_hidden*d_ff + d_ff*d_model (+ biases)",
    validation=["all widths > 0"], tags=["mlp", "deep", "pointwise"], legacy_layer_types=["ThreeLayerMLP"]))
_register(_comp("mixture_of_experts", "Mixture of Experts", "module", "feed_forward", "Network",
    "Token-level top-k routing to independent MLP experts. All experts are real parameters; routing is sparse per token but the full expert bank remains resident unless an external sharding layer is added.",
    SEQ, SEQ, "moe", [
        _field("d_model", "Model width", "int", 512, minimum=1, maximum=65536),
        _field("d_ff", "Expert hidden width", "int", 2048, minimum=1, maximum=1_000_000),
        _field("num_experts", "Experts", "int", 4, minimum=1, maximum=256),
        _field("top_k", "Active experts per token", "int", 2, minimum=1, maximum=32),
        _field("activation", "Expert activation", "str", "gelu", options=["gelu", "silu", "relu", "tanh"]),
        _field("dropout", "Dropout", "float", 0.0, minimum=0.0, maximum=1.0, step=0.01),
        _field("bias", "Bias", "bool", False),
    ], pytorch_reference="src.networks.component_ops.MixtureOfExperts",
    parameter_formula="num_experts*(2*d_model*d_ff) + d_model*num_experts (router)",
    validation=["1 <= top_k <= num_experts"],
    children=[_child("expert_router", "routing"), _child("standard_ffn", "expert"), _child("residual_add", "residual if wrapped in a block")],
    tags=["moe", "sparse", "experts", "routing"], legacy_layer_types=["MoE"]))
_register(_comp("expert_router", "Expert Router", "layer", "feed_forward", "SplitSquareHorizontal",
    "Linear token router that returns normalized top-k expert weights and indices. Its output is a routing decision, not a hidden-state tensor.",
    "[B, S, d_model]", "weights [B,S,k], indices [B,S,k]", "router", [
        _field("d_model", "Model width", "int", 512, minimum=1, maximum=65536),
        _field("num_experts", "Experts", "int", 4, minimum=1, maximum=256),
        _field("top_k", "Top-k", "int", 2, minimum=1, maximum=32),
    ], pytorch_reference="src.networks.component_ops.ExpertRouter",
    parameter_formula="d_model*num_experts (no router bias)",
    validation=["1 <= top_k <= num_experts"], tags=["moe", "routing"], legacy_layer_types=["ExpertRouter"]))
# ---------------- 06 Activation ----------------

_ACTIVATIONS = [
    ("relu", "ReLU", "Clamps negative values to zero. Cheap and sparse, but can produce dead units.", "max(0, x)"),
    ("relu6", "ReLU6", "ReLU capped at six. Common in mobile and quantized convolutional models.", "min(max(0, x), 6)"),
    ("gelu", "GELU", "Smooth Gaussian error linear unit. The standard transformer FFN activation.", "x * Phi(x)"),
    ("silu", "SiLU / Swish", "Smooth self-gated activation x*sigmoid(x), used by SwiGLU and Llama FFNs.", "x * sigmoid(x)"),
    ("mish", "Mish", "Smooth non-monotonic activation with a softplus-based gate.", "x * tanh(softplus(x))"),
    ("leaky_relu", "LeakyReLU", "ReLU with a small negative slope instead of a hard zero.", "max(alpha*x, x)"),
    ("prelu", "PReLU", "ReLU with one learned negative slope per channel.", "max(0, x) + a*min(0, x)"),
    ("elu", "ELU", "Exponential negative saturation with a unit slope for positives.", "x if x>0 else alpha*(exp(x)-1)"),
    ("selu", "SELU", "Self-normalizing ELU with fixed alpha and scale constants.", "scale * (x if x>0 else alpha*(exp(x)-1))"),
    ("tanh", "Tanh", "Squashes values into [-1, 1]. Saturates at large magnitudes.", "(exp(2x)-1)/(exp(2x)+1)"),
    ("sigmoid", "Sigmoid", "Squashes values into [0, 1], typically for gates and binary outputs.", "1/(1+exp(-x))"),
    ("softplus", "Softplus", "Smooth positive activation, used for rate parameters.", "log(1+exp(x))"),
    ("softmax", "Softmax", "Normalizes the configured axis into a probability distribution.", "exp(x_i)/sum_j exp(x_j)"),
    ("logsoftmax", "LogSoftmax", "Numerically stable log of softmax for classification losses.", "x_i - logsumexp(x)"),
    ("identity", "Identity", "Explicit no-op activation for ablations and residual paths.", "x"),
]

for _act_id, _act_name, _act_desc, _act_formula in _ACTIVATIONS:
    _register(_comp(
        f"activation_{_act_id}", _act_name, "layer", "activation", "Zap", _act_desc,
        "[...]" if _act_id not in ("softmax", "logsoftmax") else "[..., features]",
        "[...]" if _act_id not in ("softmax", "logsoftmax") else "[..., features]",
        "activation",
        [_field("activation", "Activation", "str", _act_id, options=[a[0] for a in _ACTIVATIONS])],
        pytorch_reference="src.networks.components.get_activation_fn",
        parameter_formula=("num_parameters (PReLU only)" if _act_id == "prelu" else "0"),
        validation=["activation name is supported"],
        tags=["activation", _act_id],
        has_parameters=(_act_id == "prelu"),
        legacy_layer_types=(["gelu_act", "GELU"] if _act_id == "gelu" else (["silu_act", "SiLU", "Swish"] if _act_id == "silu" else [])),
    ))

_register(_comp("gated_activation_unit", "Gated Linear Unit", "layer", "activation", "SplitSquareHorizontal",
    "Splits the final axis into gate and value halves and returns act(gate) * value. This is the atomic gated operation behind GLU variants.",
    "[..., 2*d]", "[..., d]", "gated_unit", [
        _field("activation", "Gate activation", "str", "silu", options=["silu", "gelu", "relu", "tanh"]),
        _field("dim", "Split axis", "int", -1, minimum=-3, maximum=3),
    ], pytorch_reference="src.networks.component_ops.GatedActivationUnit",
    parameter_formula="0", validation=["last axis is even"], tags=["activation", "glu", "gating"], has_parameters=False, legacy_layer_types=["GLU"]))

# ---------------- 07 Linear & Projection ----------------

_register(_comp("linear_projection", "Linear / Dense Projection", "layer", "linear_projection", "MoveRight",
    "A learned affine map over the final axis, applied independently to every token or feature vector.",
    "[..., in_features]", "[..., out_features]", "linear", [
        _field("in_features", "Input features", "int", 512, minimum=1, maximum=1_000_000),
        _field("out_features", "Output features", "int", 512, minimum=1, maximum=1_000_000),
        _field("bias", "Bias", "bool", True),
    ], pytorch_reference="torch.nn.Linear", parameter_formula="in_features*out_features + (out_features if bias else 0)",
    validation=["in_features > 0", "out_features > 0"], tags=["linear", "dense", "projection"], legacy_layer_types=["linear_proj", "Linear"]))
_register(_comp("low_rank_projection", "Low-Rank Projection", "layer", "linear_projection", "Boxes",
    "Factorizes a dense projection into a down-projection and up-projection. Saves parameters when rank is below the smaller feature dimension.",
    "[..., in_features]", "[..., out_features]", "low_rank_linear", [
        _field("in_features", "Input features", "int", 512, minimum=1, maximum=1_000_000),
        _field("out_features", "Output features", "int", 512, minimum=1, maximum=1_000_000),
        _field("rank", "Rank", "int", 64, minimum=1, maximum=65536),
        _field("bias", "Bias", "bool", True),
    ], pytorch_reference="src.networks.component_ops.LowRankLinear", parameter_formula="in_features*rank + rank*out_features + bias",
    validation=["rank <= min(in_features, out_features)"], tags=["linear", "low-rank", "lora"], legacy_layer_types=["LowRankLinear"]))
_register(_comp("bilinear_projection", "Bilinear Projection", "layer", "linear_projection", "Combine",
    "A bilinear interaction between two feature tensors, producing one output tensor. Both inputs must share batch and sequence layout.",
    "x1 [..., in1] + x2 [..., in2]", "[..., out_features]", "bilinear", [
        _field("in1_features", "First input features", "int", 512, minimum=1, maximum=1_000_000),
        _field("in2_features", "Second input features", "int", 512, minimum=1, maximum=1_000_000),
        _field("out_features", "Output features", "int", 512, minimum=1, maximum=1_000_000),
        _field("bias", "Bias", "bool", True),
    ], pytorch_reference="torch.nn.Bilinear", parameter_formula="in1*out*in2 + out if bias",
    validation=["all feature widths > 0"], tags=["linear", "bilinear", "interaction"], legacy_layer_types=["Bilinear"]))
_register(_comp("weight_tied_projection", "Weight-Tied Projection", "layer", "linear_projection", "Link",
    "A linear projection that can share its weight matrix with an embedding table. Tying is explicit: count the shared matrix once and reuse it for both paths.",
    "[B, S, in_features]", "[B, S, out_features]", "tied_linear", [
        _field("in_features", "Input features", "int", 512, minimum=1, maximum=65536),
        _field("out_features", "Output features", "int", 12288, minimum=1, maximum=2_000_000),
        _field("bias", "Bias", "bool", False),
    ], pytorch_reference="src.networks.component_ops.WeightTiedLinear",
    parameter_formula="in_features*out_features once, shared with the tied embedding",
    validation=["shapes must match the tied embedding"], tags=["linear", "tied", "embedding"], legacy_layer_types=["TiedLinear"]))
_register(_comp("query_projection", "Query Projection (Wq)", "layer", "linear_projection", "Search",
    "Projects hidden states to query vectors. The output is reshaped by the attention module according to its head layout.",
    "[B, S, d_model]", "[B, S, q_dim]", "linear", [
        _field("d_model", "Input width", "int", 512, minimum=1, maximum=65536),
        _field("q_dim", "Query width", "int", 512, minimum=1, maximum=65536),
        _field("bias", "Bias", "bool", False),
    ], pytorch_reference="torch.nn.Linear", parameter_formula="d_model*q_dim + bias",
    validation=["widths > 0"], tags=["attention", "query", "projection"], legacy_layer_types=["Wq"]))
_register(_comp("key_projection", "Key Projection (Wk)", "layer", "linear_projection", "KeyRound",
    "Projects hidden states to key vectors. In GQA the key width is n_kv_heads*head_dim, not the full model width.",
    "[B, S, d_model]", "[B, S, kv_dim]", "linear", [
        _field("d_model", "Input width", "int", 512, minimum=1, maximum=65536),
        _field("kv_dim", "Key width", "int", 128, minimum=1, maximum=65536),
        _field("bias", "Bias", "bool", False),
    ], pytorch_reference="torch.nn.Linear", parameter_formula="d_model*kv_dim + bias",
    validation=["widths > 0"], tags=["attention", "key", "projection"], legacy_layer_types=["Wk"]))
_register(_comp("value_projection", "Value Projection (Wv)", "layer", "linear_projection", "Database",
    "Projects hidden states to value vectors. Values are mixed by the attention weights after the QK dot product.",
    "[B, S, d_model]", "[B, S, kv_dim]", "linear", [
        _field("d_model", "Input width", "int", 512, minimum=1, maximum=65536),
        _field("kv_dim", "Value width", "int", 128, minimum=1, maximum=65536),
        _field("bias", "Bias", "bool", False),
    ], pytorch_reference="torch.nn.Linear", parameter_formula="d_model*kv_dim + bias",
    validation=["widths > 0"], tags=["attention", "value", "projection"], legacy_layer_types=["Wv"]))
# ---------------- 08 Residual & Connections ----------------

_register(_comp("residual_add", "Residual Add", "layer", "residual", "GitBranch",
    "Adds aligned branch tensors elementwise. Shapes are checked and must match exactly; no broadcasting is attempted.",
    "x [B,S,D] + residual [B,S,D] (or more)", "[B,S,D]", "residual_add", [
        _field("scale", "Output scale", "float", 1.0, minimum=-100.0, maximum=100.0, step=0.1),
    ], pytorch_reference="src.networks.component_ops.ResidualAdd", parameter_formula="0",
    validation=["all input shapes match"], tags=["residual", "merge", "connection"], has_parameters=False, legacy_layer_types=["residual", "ResidualBlock"]))
_register(_comp("skip_connection", "Skip Connection", "layer", "residual", "Forward",
    "Identity pass-through for a branch that must remain reachable without transformation.",
    SEQ, SEQ, "identity", [_field("d_model", "Model width", "int", 512, minimum=1, maximum=65536)],
    pytorch_reference="torch.nn.Identity", parameter_formula="0", validation=[], tags=["skip", "identity", "connection"], has_parameters=False, legacy_layer_types=["SkipConnection"]))
_register(_comp("gated_residual", "Gated Residual", "layer", "residual", "ToggleRight",
    "A sigmoid gate controls how much of the branch enters the residual stream. The gate is conditioned on the branch activation.",
    "x [B,S,D] + residual [B,S,D]", "[B,S,D]", "gated_residual", [
        _field("d_model", "Model width", "int", 512, minimum=1, maximum=65536),
    ], pytorch_reference="src.networks.component_ops.GatedResidual", parameter_formula="d_model^2 + d_model",
    validation=["input shapes match"], tags=["residual", "gating", "highway"], legacy_layer_types=["GatedResidual"]))
_register(_comp("layer_scale", "LayerScale", "layer", "residual", "Scaling",
    "Multiplies each channel by a learned scale initialized near zero, stabilizing deep residual stacks.",
    SEQ, SEQ, "layer_scale", [
        _field("d_model", "Model width", "int", 512, minimum=1, maximum=65536),
        _field("init_value", "Initial scale", "float", 0.000001, minimum=-1.0, maximum=1.0, step=0.000001),
    ], pytorch_reference="src.networks.component_ops.LayerScale", parameter_formula="d_model",
    validation=["d_model > 0"], tags=["residual", "scale", "deep"], legacy_layer_types=["LayerScale"]))
_register(_comp("multiply", "Elementwise Multiply", "layer", "residual", "X",
    "Multiplies aligned tensors elementwise. Both branches must have identical shapes.",
    "x [B,S,D] + gate [B,S,D]", "[B,S,D]", "multiply", [],
    pytorch_reference="src.networks.component_ops.Multiply", parameter_formula="0",
    validation=["all input shapes match"], tags=["merge", "gate", "multiply"], has_parameters=False, legacy_layer_types=["Multiply"]))
_register(_comp("concatenate", "Concatenate", "layer", "residual", "Combine",
    "Joins branch tensors along a chosen axis. The axis is preserved and all other axes must agree.",
    "x1 [..., D1] + x2 [..., D2]", "[..., D1+D2]", "concatenate", [
        _field("dim", "Axis", "int", -1, minimum=-4, maximum=4),
    ], pytorch_reference="src.networks.component_ops.Concatenate", parameter_formula="0",
    validation=["non-concatenated axes match"], tags=["merge", "concat", "branch"], has_parameters=False, legacy_layer_types=["Concat"]))
_register(_comp("split", "Split", "layer", "residual", "Split",
    "Splits the chosen axis into equal chunks. The component has multiple outputs; consumers must respect the chunk order.",
    "[..., D]", "tuple of [..., D/chunks]", "split", [
        _field("chunks", "Chunks", "int", 2, minimum=1, maximum=64),
        _field("dim", "Axis", "int", -1, minimum=-4, maximum=4),
    ], pytorch_reference="src.networks.component_ops.Split", parameter_formula="0",
    validation=["axis size divisible by chunks"], tags=["split", "multi-output", "branch"], has_parameters=False, legacy_layer_types=["Split"]))
_register(_comp("branch_merge", "Branch Merge Projection", "layer", "residual", "GitMerge",
    "Concatenates branches and projects them back to a target width. Use it to recombine multi-branch outputs.",
    "branches [..., D1], [..., D2]", "[..., out_features]", "merge", [
        _field("in_features", "Concatenated features", "int", 1024, minimum=1, maximum=1_000_000),
        _field("out_features", "Output features", "int", 512, minimum=1, maximum=1_000_000),
        _field("dim", "Axis", "int", -1, minimum=-4, maximum=4),
    ], pytorch_reference="src.networks.component_ops.Merge", parameter_formula="in_features*out_features",
    validation=["input feature width matches in_features"], tags=["merge", "projection", "branch"], legacy_layer_types=["Merge"]))

# ---------------- 09 Regularization ----------------

_register(_comp("dropout", "Dropout", "layer", "regularization", "Shield",
    "Randomly zeroes activations during training and applies the inverted scale. At inference the layer is an identity.",
    SEQ, SEQ, "dropout", [
        _field("p", "Drop probability", "float", 0.1, minimum=0.0, maximum=1.0, step=0.01),
    ], pytorch_reference="torch.nn.Dropout", parameter_formula="0",
    validation=["0 <= p <= 1"], tags=["dropout", "regularization", "training-only"], has_parameters=False, legacy_layer_types=["dropout", "Dropout"]))
_register(_comp("drop_path", "DropPath / Stochastic Depth", "layer", "regularization", "Route",
    "Drops an entire residual branch per sample in training, scaled by the keep probability. Commonly placed on attention/FFN branches.",
    SEQ, SEQ, "drop_path", [
        _field("p", "Drop probability", "float", 0.1, minimum=0.0, maximum=1.0, step=0.01),
    ], pytorch_reference="src.networks.component_ops.DropPath", parameter_formula="0",
    validation=["0 <= p <= 1"], tags=["stochastic-depth", "residual", "regularization"], has_parameters=False, legacy_layer_types=["DropPath"]))
_register(_comp("spatial_dropout", "Spatial Dropout 1D", "layer", "regularization", "Shield",
    "Drops whole feature channels across a sequence, forcing redundancy instead of relying on individual activations.",
    SEQ, SEQ, "spatial_dropout", [
        _field("p", "Drop probability", "float", 0.1, minimum=0.0, maximum=1.0, step=0.01),
    ], pytorch_reference="src.networks.component_ops.SpatialDropout1d", parameter_formula="0",
    validation=["0 <= p <= 1"], tags=["dropout", "spatial", "regularization"], has_parameters=False, legacy_layer_types=["SpatialDropout"]))
# ---------------- 10 Convolution ----------------

_CONV1_FIELDS = [
    _field("in_channels", "Input channels", "int", 512, minimum=1, maximum=65536),
    _field("out_channels", "Output channels", "int", 512, minimum=1, maximum=65536),
    _field("kernel_size", "Kernel size", "int", 3, minimum=1, maximum=64),
    _field("padding", "Padding", "int", 1, minimum=0, maximum=64),
    _field("dilation", "Dilation", "int", 1, minimum=1, maximum=32),
    _field("groups", "Groups", "int", 1, minimum=1, maximum=65536),
    _field("bias", "Bias", "bool", True),
    _field("causal", "Causal padding", "bool", False),
]
_register(_comp("conv1d", "Conv1D", "layer", "convolution", "Grid3x3",
    "One-dimensional convolution over channel-last sequences. Padding, dilation and groups are real PyTorch settings; output length changes when stride is not configured as same-padding.",
    "[B, S, C_in]", "[B, S_out, C_out]", "conv1d", _CONV1_FIELDS,
    pytorch_reference="src.networks.component_ops.Conv1dLayer", parameter_formula="C_out*C_in/groups*kernel + C_out if bias",
    validation=["channels divisible by groups", "padding/dilation/kernel > 0"], tags=["conv", "sequence", "1d"], legacy_layer_types=["conv1d", "Conv1D", "Conv1d"]))
_register(_comp("causal_conv1d", "Causal Conv1D", "layer", "convolution", "ArrowRight",
    "Left-pads the sequence so position t cannot see future positions. The causal flag is implemented by real left padding rather than a label.",
    "[B, S, C_in]", "[B, S, C_out]", "conv1d", _CONV1_FIELDS,
    pytorch_reference="src.networks.component_ops.Conv1dLayer(causal=True)", parameter_formula="C_out*C_in/groups*kernel + C_out",
    validation=["channels divisible by groups"], tags=["conv", "causal", "local"], legacy_layer_types=["CausalConv1d", "CausalConv1D"]))
_register(_comp("depthwise_conv1d", "Depthwise Conv1D", "layer", "convolution", "Grid3x3",
    "A separate convolution per channel. Set groups equal to the channel count to force depthwise behavior; the implementation checks the constraint.",
    "[B, S, C]", "[B, S, C]", "conv1d", _CONV1_FIELDS,
    pytorch_reference="torch.nn.Conv1d(groups=C)", parameter_formula="C*kernel + C if bias",
    validation=["groups divides in_channels", "groups divides out_channels"], tags=["conv", "depthwise", "efficient"], legacy_layer_types=["DepthwiseConv1d", "DepthwiseConv1D"]))
_register(_comp("pointwise_conv1d", "Pointwise Conv1D", "layer", "convolution", "Dot",
    "A 1x1 convolution, equivalent to a channel projection with spatial weight sharing.",
    "[B, S, C_in]", "[B, S, C_out]", "conv1d", _CONV1_FIELDS,
    pytorch_reference="torch.nn.Conv1d(kernel_size=1)", parameter_formula="C_out*C_in + C_out if bias",
    validation=["channels divisible by groups"], tags=["conv", "pointwise", "projection"], legacy_layer_types=["PointwiseConv1d"]))
_register(_comp("separable_conv1d", "Separable Conv1D", "layer", "convolution", "Grid3x3",
    "Depthwise spatial mixing followed by a pointwise projection. Far fewer parameters than a full Conv1D at the same width.",
    "[B, S, C]", "[B, S, C]", "separable_conv1d", [
        _field("channels", "Channels", "int", 512, minimum=1, maximum=65536),
        _field("kernel_size", "Kernel size", "int", 3, minimum=1, maximum=64),
        _field("bias", "Bias", "bool", False),
    ], pytorch_reference="src.networks.component_ops.SeparableConv1d", parameter_formula="C*kernel + C^2",
    validation=["channels > 0"], tags=["conv", "separable", "efficient"], legacy_layer_types=["SeparableConv1d"]))
_register(_comp("transposed_conv1d", "Transposed Conv1D", "layer", "convolution", "Grid3x3",
    "Upsamples the sequence with a learned transposed convolution.",
    "[B, S, C_in]", "[B, S*stride, C_out]", "conv_transpose1d", [
        _field("in_channels", "Input channels", "int", 512, minimum=1, maximum=65536),
        _field("out_channels", "Output channels", "int", 256, minimum=1, maximum=65536),
        _field("kernel_size", "Kernel size", "int", 2, minimum=1, maximum=64),
        _field("stride", "Stride", "int", 2, minimum=1, maximum=64),
        _field("bias", "Bias", "bool", True),
    ], pytorch_reference="src.networks.component_ops.ConvTranspose1dLayer", parameter_formula="C_in*C_out*kernel + C_out if bias",
    validation=["stride > 0"], tags=["conv", "transposed", "upsample"], legacy_layer_types=["ConvTranspose1d"]))
_register(_comp("conv2d", "Conv2D", "layer", "convolution", "Grid3x3",
    "Two-dimensional convolution for image tensors. Tensor rank is [B, C, H, W], not a sequence.",
    "[B, C_in, H, W]", "[B, C_out, H_out, W_out]", "conv2d", [
        _field("in_channels", "Input channels", "int", 64, minimum=1, maximum=65536),
        _field("out_channels", "Output channels", "int", 64, minimum=1, maximum=65536),
        _field("kernel_size", "Kernel size", "int", 3, minimum=1, maximum=64),
        _field("stride", "Stride", "int", 1, minimum=1, maximum=64),
        _field("padding", "Padding", "int", 1, minimum=0, maximum=64),
        _field("dilation", "Dilation", "int", 1, minimum=1, maximum=32),
        _field("groups", "Groups", "int", 1, minimum=1, maximum=65536),
        _field("bias", "Bias", "bool", True),
    ], pytorch_reference="src.networks.component_ops.Conv2dLayer", parameter_formula="C_out*C_in/groups*kernel^2 + C_out",
    validation=["channels divisible by groups"], tags=["conv", "image", "2d"], legacy_layer_types=["conv2d", "Conv2D"]))
_register(_comp("conv3d", "Conv3D", "layer", "convolution", "Grid3x3",
    "Three-dimensional convolution for volumetric tensors [B, C, D, H, W].",
    "[B, C_in, D, H, W]", "[B, C_out, D, H, W]", "conv3d", [
        _field("in_channels", "Input channels", "int", 16, minimum=1, maximum=65536),
        _field("out_channels", "Output channels", "int", 16, minimum=1, maximum=65536),
        _field("kernel_size", "Kernel size", "int", 3, minimum=1, maximum=32),
        _field("bias", "Bias", "bool", True),
    ], pytorch_reference="src.networks.component_ops.Conv3dLayer", parameter_formula="C_out*C_in*kernel^3 + C_out",
    validation=["channels > 0"], tags=["conv", "video", "volumetric", "3d"], legacy_layer_types=["conv3d"]))
_register(_comp("max_pool1d", "Max Pool 1D", "layer", "convolution", "Minimize2",
    "Non-overlapping or strided max pooling over a sequence. Reduces length without parameters.",
    "[B, S, C]", "[B, floor(S/kernel), C]", "pool1d", [
        _field("kernel_size", "Kernel size", "int", 2, minimum=1, maximum=64),
        _field("kind", "Pooling", "str", "max", options=["max", "avg"]),
    ], pytorch_reference="torch.nn.MaxPool1d", parameter_formula="0", validation=["kernel_size > 0"], tags=["pool", "1d"], has_parameters=False, legacy_layer_types=["MaxPool1d"]))
_register(_comp("avg_pool1d", "Average Pool 1D", "layer", "convolution", "Minimize2",
    "Average pooling over a channel-last sequence. Reduces length without parameters.",
    "[B, S, C]", "[B, floor(S/kernel), C]", "pool1d", [
        _field("kernel_size", "Kernel size", "int", 2, minimum=1, maximum=64),
        _field("kind", "Pooling", "str", "avg", options=["max", "avg"]),
    ], pytorch_reference="torch.nn.AvgPool1d", parameter_formula="0", validation=["kernel_size > 0"], tags=["pool", "1d"], has_parameters=False, legacy_layer_types=["AvgPool1d"]))
_register(_comp("max_pool2d", "Max Pool 2D", "layer", "convolution", "Minimize2",
    "Spatial max pooling for image feature maps.",
    "[B, C, H, W]", "[B, C, H/2, W/2]", "pool2d", [
        _field("kernel_size", "Kernel size", "int", 2, minimum=1, maximum=64),
        _field("kind", "Pooling", "str", "max", options=["max", "avg"]),
    ], pytorch_reference="torch.nn.MaxPool2d", parameter_formula="0", validation=["kernel_size > 0"], tags=["pool", "image", "2d"], has_parameters=False, legacy_layer_types=["MaxPool2d"]))
_register(_comp("global_avg_pool1d", "Global Average Pool 1D", "layer", "convolution", "Minimize2",
    "Averages the sequence axis and returns one vector per sample. Frequently used before a classification head.",
    "[B, S, C]", "[B, C]", "global_avg_pool", [_field("channels", "Channels", "int", 512, minimum=1, maximum=65536)],
    pytorch_reference="src.networks.component_ops.GlobalAvgPool1d", parameter_formula="0", validation=[], tags=["pool", "global", "classification"], has_parameters=False, legacy_layer_types=["GlobalAvgPool1d"]))
_register(_comp("adaptive_avg_pool1d", "Adaptive Average Pool 1D", "layer", "convolution", "Minimize2",
    "Pools a sequence to a fixed output length regardless of input length. Useful before a fixed-size projection.",
    "[B, S, C]", "[B, output_size, C]", "adaptive_pool", [
        _field("output_size", "Output length", "int", 1, minimum=1, maximum=100000),
    ], pytorch_reference="torch.nn.AdaptiveAvgPool1d", parameter_formula="0", validation=["output_size > 0"], tags=["pool", "adaptive", "sequence"], has_parameters=False, legacy_layer_types=["AdaptiveAvgPool1d"]))

# ---------------- 11 Recurrent & Sequence ----------------

_REC_FIELDS = [
    _field("input_size", "Input width", "int", 512, minimum=1, maximum=65536),
    _field("hidden_size", "Hidden width", "int", 512, minimum=1, maximum=65536),
    _field("num_layers", "Layers", "int", 1, minimum=1, maximum=64),
    _field("dropout", "Inter-layer dropout", "float", 0.0, minimum=0.0, maximum=1.0, step=0.01),
    _field("return_sequences", "Return full sequence", "bool", True),
]
_register(_comp("rnn", "Simple RNN", "layer", "recurrent", "Repeat",
    "Vanilla Elman recurrent layer. Fast but prone to vanishing gradients; use LSTM/GRU for long dependencies.",
    "[B, S, input_size]", "[B, S, hidden] or [B, hidden]", "recurrent", _REC_FIELDS,
    pytorch_reference="torch.nn.RNN", parameter_formula="per layer: hidden*(input+hidden+1) (+ hidden^2+hidden for deeper layers)",
    validation=["widths > 0", "dropout only applies when num_layers > 1"], tags=["rnn", "sequence", "recurrent"], legacy_layer_types=["RNN"]))
_register(_comp("lstm", "LSTM", "layer", "recurrent", "Repeat",
    "Long short-term memory with input, forget and output gates. Handles longer dependencies than a vanilla RNN.",
    "[B, S, input_size]", "[B, S, hidden] or [B, hidden]", "recurrent", _REC_FIELDS,
    pytorch_reference="torch.nn.LSTM", parameter_formula="per layer: 4*hidden*(input+hidden+1) (+ 4*hidden^2+4*hidden for deeper layers)",
    validation=["widths > 0"], tags=["lstm", "sequence", "gated"], legacy_layer_types=["LSTM"]))
_register(_comp("gru", "GRU", "layer", "recurrent", "Repeat",
    "Gated recurrent unit with reset and update gates. Fewer parameters than LSTM and often similar quality.",
    "[B, S, input_size]", "[B, S, hidden] or [B, hidden]", "recurrent", _REC_FIELDS,
    pytorch_reference="torch.nn.GRU", parameter_formula="per layer: 3*hidden*(input+hidden+1) (+ 3*hidden^2+3*hidden for deeper layers)",
    validation=["widths > 0"], tags=["gru", "sequence", "gated"], legacy_layer_types=["GRU"]))
_register(_comp("bilstm", "Bidirectional LSTM", "layer", "recurrent", "Repeat",
    "Runs an LSTM in both directions and concatenates the outputs. The sequence output width doubles.",
    "[B, S, input_size]", "[B, S, 2*hidden] or [B, 2*hidden]", "recurrent", _REC_FIELDS,
    pytorch_reference="torch.nn.LSTM(bidirectional=True)", parameter_formula="2x the unidirectional LSTM parameter count",
    validation=["widths > 0"], tags=["lstm", "bidirectional", "sequence"], legacy_layer_types=["BiLSTM"]))
_register(_comp("bigru", "Bidirectional GRU", "layer", "recurrent", "Repeat",
    "Runs a GRU in both directions and concatenates the outputs.",
    "[B, S, input_size]", "[B, S, 2*hidden] or [B, 2*hidden]", "recurrent", _REC_FIELDS,
    pytorch_reference="torch.nn.GRU(bidirectional=True)", parameter_formula="2x the unidirectional GRU parameter count",
    validation=["widths > 0"], tags=["gru", "bidirectional", "sequence"], legacy_layer_types=["BiGRU"]))
_register(_comp("temporal_conv_block", "Temporal Conv Block", "module", "recurrent", "Waves",
    "A residual stack of dilated causal depthwise convolutions. An efficient alternative to recurrence for local sequence structure.",
    "[B, S, D]", "[B, S, D]", "temporal_conv", [
        _field("d_model", "Model width", "int", 512, minimum=1, maximum=65536),
        _field("kernel_size", "Kernel size", "int", 3, minimum=1, maximum=64),
    ], pytorch_reference="src.networks.component_ops.TemporalConvBlock", parameter_formula="3 breadthwise kernels + pointwise projection",
    validation=["d_model > 0"], children=[_child("depthwise_conv1d", "dilation 1"), _child("depthwise_conv1d", "dilation 2"), _child("depthwise_conv1d", "dilation 4"), _child("activation_gelu", "GELU"), _child("pointwise_conv1d", "output projection"), _child("residual_add", "residual")], tags=["tcn", "causal", "sequence", "module"]))
_register(_comp("recurrent_block", "Recurrent Block", "architecture", "recurrent", "Repeat",
    "Pre-norm, recurrent encoder and projected residual. Sequence-preserving and ready to stack with other blocks.",
    "[B, S, D]", "[B, S, D]", "recurrent_block", [
        _field("d_model", "Model width", "int", 512, minimum=1, maximum=65536),
        _field("hidden_size", "Hidden width", "int", 512, minimum=1, maximum=65536),
        _field("cell", "Cell", "str", "lstm", options=["rnn", "lstm", "gru"]),
        _field("num_layers", "Layers", "int", 1, minimum=1, maximum=64),
        _field("bidirectional", "Bidirectional", "bool", False),
        _field("dropout", "Dropout", "float", 0.0, minimum=0.0, maximum=1.0, step=0.01),
        _field("norm_type", "Norm", "str", "layernorm", options=["layernorm", "rmsnorm", "none"]),
    ], pytorch_reference="src.networks.component_ops.RecurrentBlock", parameter_formula="recurrent cell parameters + projection (if hidden*dirs != d_model)",
    validation=["cell supported", "d_model > 0"], children=[_child("layernorm", "norm"), _child("lstm", "recurrence"), _child("linear_projection", "project"), _child("residual_add", "residual")], tags=["architecture", "recurrent", "residual"]))
# ---------------- 12 State Space Models ----------------

_SSM_FIELDS = [
    _field("d_model", "Model width", "int", 512, minimum=1, maximum=65536),
    _field("d_state", "State width", "int", 16, minimum=1, maximum=1024),
    _field("expand", "Inner expansion", "int", 1, minimum=1, maximum=16),
    _field("dropout", "Dropout", "float", 0.0, minimum=0.0, maximum=1.0, step=0.01),
]
_register(_comp("diagonal_ssm", "Diagonal State Space Layer", "layer", "state_space", "Waves",
    "A stable diagonal state-space recurrence: h_t = exp(-exp(A_log)*dt_t) h_(t-1) + dt_t B u_t, y_t = C h_t + D u_t. This is a real recurrent scan, not a selective Mamba kernel.",
    "[B, S, d_model]", "[B, S, d_model]", "diagonal_ssm", _SSM_FIELDS,
    pytorch_reference="src.networks.component_ops.DiagonalSSM", parameter_formula="d*inner + inner*d_state*3 + inner*2 + inner*d",
    validation=["d_model > 0", "d_state > 0", "expand >= 1"], tags=["ssm", "state-space", "long-context"],
    notes="Selective Mamba requires the optional mamba_ssm CUDA extension and is intentionally not exposed. This diagonal layer itself has no optional dependency.",
    optional_dependencies=[]))
_register(_comp("gated_ssm", "Gated State Space Layer", "layer", "state_space", "Waves",
    "A diagonal SSM output multiplied by a SiLU gate and projected back to the residual width.",
    "[B, S, d_model]", "[B, S, d_model]", "gated_ssm", _SSM_FIELDS,
    pytorch_reference="src.networks.component_ops.GatedStateSpaceLayer", parameter_formula="diagonal SSM + 2*d_model^2 gates",
    validation=["d_model > 0", "d_state > 0"], tags=["ssm", "gated", "long-context"],
    notes="Not a selective Mamba implementation and it has no mamba_ssm dependency. Use it where a diagonal state-space mixer is sufficient.",
    optional_dependencies=[]))
_register(_comp("ssm_block", "State Space Block", "architecture", "state_space", "Waves",
    "Pre-norm residual wrapper around a diagonal SSM with dropout. Stack-safe and fully differentiable.",
    "[B, S, D]", "[B, S, D]", "ssm_block", [
        _field("d_model", "Model width", "int", 512, minimum=1, maximum=65536),
        _field("d_state", "State width", "int", 16, minimum=1, maximum=1024),
        _field("expand", "Inner expansion", "int", 1, minimum=1, maximum=16),
        _field("dropout", "Dropout", "float", 0.0, minimum=0.0, maximum=1.0, step=0.01),
        _field("norm_type", "Norm", "str", "rmsnorm", options=["rmsnorm", "layernorm", "none"]),
    ], pytorch_reference="src.networks.component_ops.SSMBlock", parameter_formula="diagonal SSM parameters + norm",
    validation=["d_model > 0", "d_state > 0"], children=[_child("rmsnorm", "norm"), _child("diagonal_ssm", "sequence mixer"), _child("residual_add", "residual")],
    tags=["architecture", "ssm", "residual"], notes="Diagonal SSM only; Mamba is not silently substituted and this block has no mamba_ssm dependency.", optional_dependencies=[]))

# ---------------- 13 Output ----------------

_register(_comp("lm_head", "Language Model Head", "layer", "output", "LogOut",
    "Projects hidden states to vocabulary logits. A real affine head; tie it to the input embedding only through the explicit Weight-Tied Projection component or an architecture-level tying option.",
    "[B, S, d_model]", "[B, S, vocab_size]", "lm_head", [
        _field("d_model", "Model width", "int", 512, minimum=1, maximum=65536),
        _field("vocab_size", "Vocabulary size", "int", 12288, minimum=1, maximum=2_000_000),
        _field("bias", "Bias", "bool", False),
    ], pytorch_reference="src.networks.component_ops.OutputHead(kind='lm')", parameter_formula="d_model*vocab_size + (vocab_size if bias else 0)",
    validation=["d_model > 0", "vocab_size > 0"], tags=["output", "logits", "language-model"], legacy_layer_types=["lm_head"]))
_register(_comp("classification_head", "Classification Head", "layer", "output", "Tags",
    "Pools the sequence and projects to class logits. It does not apply softmax; pair it with the Softmax activation or a cross-entropy loss during training.",
    "[B, S, d_model]", "[B, num_classes]", "classification_head", [
        _field("d_model", "Model width", "int", 512, minimum=1, maximum=65536),
        _field("num_classes", "Classes", "int", 10, minimum=1, maximum=1_000_000),
        _field("pooling", "Pooling", "str", "mean", options=["mean", "max", "first"]),
        _field("bias", "Bias", "bool", True),
    ], pytorch_reference="src.networks.component_ops.OutputHead(kind='classification')", parameter_formula="d_model*num_classes + num_classes",
    validation=["d_model > 0", "num_classes > 0"], tags=["output", "classification", "bert"], legacy_layer_types=["cls_head"]))
_register(_comp("regression_head", "Regression Head", "layer", "output", "ChartNoAxesColumnIncreasing",
    "Pools the sequence and projects to one or more continuous targets.",
    "[B, S, d_model]", "[B, out_features]", "regression_head", [
        _field("d_model", "Model width", "int", 512, minimum=1, maximum=65536),
        _field("out_features", "Targets", "int", 1, minimum=1, maximum=1_000_000),
        _field("pooling", "Pooling", "str", "mean", options=["mean", "max", "first"]),
        _field("bias", "Bias", "bool", True),
    ], pytorch_reference="src.networks.component_ops.OutputHead(kind='regression')", parameter_formula="d_model*out_features + out_features",
    validation=["d_model > 0", "out_features > 0"], tags=["output", "regression"], legacy_layer_types=["reg_head"]))
_register(_comp("token_classification_head", "Token Classification Head", "layer", "output", "Tags",
    "Projects each token independently to label logits for tagging, NER or token-level tasks. No pooling is applied.",
    "[B, S, d_model]", "[B, S, num_labels]", "token_head", [
        _field("d_model", "Model width", "int", 512, minimum=1, maximum=65536),
        _field("num_labels", "Labels", "int", 9, minimum=1, maximum=1_000_000),
        _field("bias", "Bias", "bool", True),
    ], pytorch_reference="src.networks.component_ops.OutputHead(kind='token')", parameter_formula="d_model*num_labels + num_labels",
    validation=["d_model > 0", "num_labels > 0"], tags=["output", "token", "ner"], legacy_layer_types=["token_cls_head"]))
_register(_comp("sequence_pooling", "Sequence Pooling", "layer", "output", "Minimize2",
    "Reduces [B, S, D] to [B, D] with mean, max or first-token pooling. No parameters and no hidden projection.",
    "[B, S, D]", "[B, D]", "sequence_pool", [
        _field("mode", "Pooling", "str", "mean", options=["mean", "max", "first"]),
    ], pytorch_reference="src.networks.component_ops.StrategyPool", parameter_formula="0",
    validation=["mode is mean, max or first"], tags=["output", "pooling", "classification"], has_parameters=False, legacy_layer_types=["SequencePool"]))

# ---------------- Architecture Blocks ----------------

_BLOCK_FIELDS = [
    _field("d_model", "Model width", "int", 512, minimum=1, maximum=65536),
    _field("n_heads", "Query heads", "int", 8, minimum=1, maximum=1024),
    _field("n_kv_heads", "KV heads", "int", 2, minimum=1, maximum=1024),
    _field("head_dim", "Head dimension (0 = auto)", "int", 0, minimum=0, maximum=4096),
    _field("d_ff", "FFN hidden width", "int", 2048, minimum=1, maximum=1_000_000),
    _field("norm_type", "Norm", "str", "rmsnorm", options=["rmsnorm", "layernorm", "none"]),
    _field("activation", "FFN activation", "str", "silu", options=["silu", "gelu", "relu", "tanh", "swiglu", "geglu"]),
    _field("dropout", "Dropout", "float", 0.0, minimum=0.0, maximum=1.0, step=0.01),
    _field("pre_norm", "Pre-norm", "bool", True),
    _field("bias", "Linear bias", "bool", False),
    _field("qk_norm", "QK RMSNorm", "bool", False),
    _field("use_rope", "Rotary positions", "bool", False),
    _field("max_seq_len", "RoPE cache length", "int", 2048, minimum=1, maximum=1_000_000),
    _field("causal", "Causal attention", "bool", True),
]
_register(_comp("transformer_block", "Transformer Block", "architecture", "attention", "Orbit",
    "A complete post-embedding transformer stage: norm, self-attention, residual, norm, feed-forward and residual. Every child is configurable and the block is stackable.",
    "[B, S, D]", "[B, S, D]", "transformer_block", _BLOCK_FIELDS,
    pytorch_reference="src.networks.components.GenericTransformerBlock", parameter_formula="attention parameters + FFN parameters + 2 norm parameter sets",
    validation=["d_model divisible by n_heads", "n_heads divisible by n_kv_heads", "head_dim=0 or n_heads*head_dim=d_model"],
    children=[_child("rmsnorm", "pre-attention norm"), _child("self_attention_module", "attention"), _child("residual_add", "residual"), _child("rmsnorm", "pre-FFN norm"), _child("standard_ffn", "FFN"), _child("residual_add", "residual")],
    tags=["architecture", "transformer", "residual", "stack"], legacy_layer_types=["TransformerBlock"]))
_register(_comp("gpt_block", "GPT Decoder Block", "architecture", "attention", "Orbit",
    "GPT-style decoder preset: pre-LayerNorm causal multi-head attention and a GELU feed-forward network. It keeps the same inspectable children as the generic transformer block.",
    "[B, S, D]", "[B, S, D]", "transformer_block", _BLOCK_FIELDS,
    pytorch_reference="src.networks.components.GenericTransformerBlock (GPT preset)", parameter_formula="attention + GELU FFN + two LayerNorm sets",
    validation=["d_model divisible by n_heads", "n_kv_heads=n_heads for full MHA"],
    children=[_child("layernorm", "pre-attention norm"), _child("self_attention_module", "causal attention"), _child("residual_add", "attention residual"), _child("layernorm", "pre-FFN norm"), _child("standard_ffn", "GELU FFN"), _child("residual_add", "FFN residual")],
    tags=["architecture", "gpt", "decoder", "autoregressive"], legacy_layer_types=["GPTBlock"]))
_register(_comp("llama_block", "Llama Decoder Block", "architecture", "attention", "Orbit",
    "Llama-style preset: RMSNorm, GQA with optional QK norm and RoPE, SwiGLU FFN and residual connections. This is a real block, not a visual template.",
    "[B, S, D]", "[B, S, D]", "transformer_block", _BLOCK_FIELDS,
    pytorch_reference="src.networks.components.GenericTransformerBlock (Llama preset)", parameter_formula="GQA + SwiGLU + two RMSNorm sets",
    validation=["d_model divisible by n_heads", "n_heads divisible by n_kv_heads"],
    children=[_child("rmsnorm", "pre-attention norm"), _child("grouped_query_attention", "GQA + RoPE"), _child("residual_add", "attention residual"), _child("rmsnorm", "pre-FFN norm"), _child("gated_ffn", "SwiGLU"), _child("residual_add", "FFN residual")],
    tags=["architecture", "llama", "decoder", "swiglu"], legacy_layer_types=["LlamaBlock"]))
_register(_comp("encoder_block", "BERT Encoder Block", "architecture", "attention", "Orbit",
    "Bidirectional transformer encoder: full self-attention without a causal mask, LayerNorm and a GELU FFN. Both directions are genuinely visible to every token.",
    "[B, S, D]", "[B, S, D]", "encoder_block", _BLOCK_FIELDS,
    pytorch_reference="src.networks.component_ops.TransformerEncoderBlock", parameter_formula="bidirectional attention + FFN + norms",
    validation=["d_model divisible by n_heads", "n_heads divisible by n_kv_heads"],
    children=[_child("layernorm", "pre-attention norm"), _child("bidirectional_self_attention", "bidirectional attention"), _child("residual_add", "attention residual"), _child("layernorm", "pre-FFN norm"), _child("standard_ffn", "FFN"), _child("residual_add", "FFN residual")],
    tags=["architecture", "bert", "encoder", "bidirectional"], legacy_layer_types=["BERTBlock"]))
_register(_comp("encoder_decoder_block", "Encoder-Decoder Block", "architecture", "attention", "GitMerge",
    "Causal self-attention, cross-attention over encoder states, and a feed-forward network with residual paths. It requires a second context tensor at execution.",
    "x [B,S,D] + encoder context [B,S_kv,D]", "[B,S,D]", "encoder_decoder_block", [
        _field("d_model", "Model width", "int", 512, minimum=1, maximum=65536),
        _field("n_heads", "Query heads", "int", 8, minimum=1, maximum=1024),
        _field("n_kv_heads", "KV heads", "int", 8, minimum=1, maximum=1024),
        _field("head_dim", "Head dimension (0 = auto)", "int", 0, minimum=0, maximum=4096),
        _field("d_ff", "FFN hidden width", "int", 2048, minimum=1, maximum=1_000_000),
        _field("norm_type", "Norm", "str", "layernorm", options=["layernorm", "rmsnorm", "none"]),
        _field("activation", "Activation", "str", "gelu", options=["gelu", "silu", "relu", "tanh"]),
        _field("dropout", "Dropout", "float", 0.0, minimum=0.0, maximum=1.0, step=0.01),
        _field("bias", "Linear bias", "bool", False),
    ], pytorch_reference="src.networks.component_ops.EncoderDecoderBlock", parameter_formula="self-attention + cross-attention + FFN + norms",
    validation=["d_model divisible by n_heads", "n_heads divisible by n_kv_heads"],
    children=[_child("layernorm", "self-attention norm"), _child("causal_self_attention", "decoder self-attention"), _child("residual_add", "self-attention residual"), _child("layernorm", "cross-attention norm"), _child("cross_attention", "encoder cross-attention"), _child("residual_add", "cross-attention residual"), _child("layernorm", "FFN norm"), _child("standard_ffn", "FFN"), _child("residual_add", "FFN residual")],
    tags=["architecture", "encoder-decoder", "translation", "t5"], legacy_layer_types=["EncoderDecoderBlock"]))
_register(_comp("moe_block", "Mixture-of-Experts Block", "architecture", "feed_forward", "Network",
    "A pre-norm residual block whose FFN is replaced by a token-level top-k mixture of experts. Router and expert weights are all real and serialized.",
    "[B, S, D]", "[B, S, D]", "moe_block", [
        _field("d_model", "Model width", "int", 512, minimum=1, maximum=65536),
        _field("d_ff", "Expert hidden width", "int", 2048, minimum=1, maximum=1_000_000),
        _field("num_experts", "Experts", "int", 4, minimum=1, maximum=256),
        _field("top_k", "Active experts", "int", 2, minimum=1, maximum=32),
        _field("norm_type", "Norm", "str", "rmsnorm", options=["rmsnorm", "layernorm", "none"]),
        _field("activation", "Expert activation", "str", "gelu", options=["gelu", "silu", "relu", "tanh"]),
        _field("dropout", "Dropout", "float", 0.0, minimum=0.0, maximum=1.0, step=0.01),
    ], pytorch_reference="src.networks.component_ops.MoEBlock", parameter_formula="num_experts*FFN + router + norm",
    validation=["1 <= top_k <= num_experts"], children=[_child("rmsnorm", "norm"), _child("mixture_of_experts", "routed experts"), _child("residual_add", "residual")],
    tags=["architecture", "moe", "sparse", "residual"], legacy_layer_types=["MoEBlock"]))
_register(_comp("convolutional_block", "Convolutional Block", "architecture", "convolution", "Grid3x3",
    "Pre-norm residual depthwise Conv1D block for local sequence structure. Preserves sequence length and model width.",
    "[B, S, D]", "[B, S, D]", "conv_block", [
        _field("d_model", "Model width", "int", 512, minimum=1, maximum=65536),
        _field("kernel_size", "Kernel size", "int", 3, minimum=1, maximum=64),
        _field("norm_type", "Norm", "str", "rmsnorm", options=["rmsnorm", "layernorm", "none"]),
        _field("activation", "Activation", "str", "gelu", options=["gelu", "silu", "relu", "tanh"]),
        _field("causal", "Causal padding", "bool", True),
    ], pytorch_reference="src.networks.component_ops.ConvBlock", parameter_formula="depthwise Conv1d weights + bias + norm",
    validation=["d_model > 0", "kernel_size > 0"], children=[_child("rmsnorm", "pre-conv norm"), _child("depthwise_conv1d", "causal local mix"), _child("activation_gelu", "activation"), _child("residual_add", "residual")],
    tags=["architecture", "convolution", "local", "residual"], legacy_layer_types=["ConvBlock"]))

# ---------------- Presets and executable factories ----------------

_PRESETS: Dict[str, Dict[str, Any]] = {
    "multi_query_attention": {"n_kv_heads": 1},
    "bidirectional_self_attention": {"n_kv_heads": 8, "causal": False},
    "cross_attention": {"n_kv_heads": 8, "causal": False},
    "cross_attention_module": {"n_kv_heads": 8, "causal": False},
    "sliding_window_attention": {"window_size": 256},
    "causal_self_attention": {"n_kv_heads": 2, "causal": True},
    "rotary_attention": {"n_kv_heads": 8},
    "causal_conv1d": {"causal": True},
    "depthwise_conv1d": {"groups": 512},
    "pointwise_conv1d": {"kernel_size": 1, "padding": 0},
    "gpt_block": {"n_kv_heads": 8, "norm_type": "layernorm", "activation": "gelu", "bias": True, "qk_norm": False, "use_rope": False, "causal": True},
    "llama_block": {"n_kv_heads": 2, "norm_type": "rmsnorm", "activation": "swiglu", "bias": False, "qk_norm": True, "use_rope": True, "causal": True},
    "encoder_block": {"n_kv_heads": 8, "norm_type": "layernorm", "activation": "gelu", "bias": True, "causal": False},
}


def _apply_presets() -> None:
    for component_id, overrides in _PRESETS.items():
        entry = next(item for item in _COMPONENTS if item["id"] == component_id)
        entry["default_config"].update(overrides)
        for field in entry["config_schema"]:
            if field["key"] in overrides:
                field["default"] = overrides[field["key"]]


_apply_presets()

# Child ids in the manifest must resolve to a real catalog entry. Activation
# children use fully qualified ids.
for _entry in _COMPONENTS:
    for _manifest_child in _entry["children"]:
        _child_id = _manifest_child["component_id"]
        if _child_id in ("gelu", "silu", "relu", "tanh"):
            _manifest_child["component_id"] = f"activation_{_child_id}"


class ComponentConfigError(ValueError):
    """Raised when a component configuration violates its declared contract."""

    def __init__(self, component_id: str, issues: Sequence[str]) -> None:
        self.component_id = component_id
        self.issues = list(issues)
        super().__init__(f"{component_id}: " + "; ".join(self.issues))


COMPONENT_INDEX: Dict[str, Dict[str, Any]] = {entry["id"]: entry for entry in _COMPONENTS}


def list_components(level: Optional[str] = None, category: Optional[str] = None) -> List[Dict[str, Any]]:
    entries = list(_COMPONENTS)
    if level:
        entries = [entry for entry in entries if entry["level"] == level]
    if category:
        entries = [entry for entry in entries if entry["category"] == category]
    return entries


def get_component(component_id: str) -> Dict[str, Any]:
    try:
        return COMPONENT_INDEX[component_id]
    except KeyError as exc:
        raise KeyError(f"Unknown component: {component_id}") from exc


def component_for_legacy_layer_type(layer_type: str) -> Optional[Dict[str, Any]]:
    for entry in _COMPONENTS:
        if layer_type == entry["id"] or layer_type in entry["legacy_layer_types"]:
            return entry
    return None


def normalize_config(component_id: str, config: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    entry = get_component(component_id)
    values = dict(entry["default_config"])
    if config:
        unknown = set(config) - set(values)
        if unknown:
            raise ComponentConfigError(component_id, [f"Unknown configuration key: {sorted(unknown)[0]}"])
        values.update(config)
    return values


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def component_config_errors(component_id: str, config: Optional[Mapping[str, Any]] = None) -> List[str]:
    entry = get_component(component_id)
    try:
        values = normalize_config(component_id, config)
    except ComponentConfigError as exc:
        return exc.issues
    errors: List[str] = []
    for field in entry["config_schema"]:
        key = field["key"]
        value = values[key]
        kind = field["type"]
        if kind == "int":
            if not isinstance(value, int) or isinstance(value, bool):
                errors.append(f"{field['label']} must be an integer.")
                continue
        elif kind == "float":
            if not _is_number(value):
                errors.append(f"{field['label']} must be a number.")
                continue
        elif kind == "bool":
            if not isinstance(value, bool):
                errors.append(f"{field['label']} must be true or false.")
                continue
        elif kind == "str":
            if not isinstance(value, str):
                errors.append(f"{field['label']} must be a string.")
                continue
            if "options" in field and value not in field["options"]:
                errors.append(f"{field['label']} must be one of {', '.join(field['options'])}")
                continue
        if kind in ("int", "float"):
            if "min" in field and value < field["min"]:
                errors.append(f"{field['label']} must be at least {field['min']}.")
            if "max" in field and value > field["max"]:
                errors.append(f"{field['label']} must be at most {field['max']}.")
    if errors:
        return errors

    def positive(*keys: str) -> None:
        for key in keys:
            if key in values and isinstance(values[key], int) and values[key] <= 0:
                errors.append(f"{key} must be positive.")

    cid = component_id
    if cid in (
        "multi_head_attention", "grouped_query_attention", "multi_query_attention",
        "causal_self_attention", "bidirectional_self_attention", "sliding_window_attention",
        "cross_attention", "self_attention_module", "cross_attention_module", "rotary_attention",
    ):
        d_model = int(values["d_model"])
        n_heads = int(values["n_heads"])
        n_kv = int(values["n_kv_heads"])
        head_dim = int(values["head_dim"])
        positive("d_model", "n_heads", "n_kv_heads")
        if n_heads > 0 and n_kv > 0 and n_kv > n_heads:
            errors.append("n_kv_heads cannot exceed n_heads.")
        if n_heads > 0 and n_kv > 0 and n_heads % n_kv != 0:
            errors.append("n_heads must be divisible by n_kv_heads.")
        if n_heads > 0 and d_model % n_heads != 0:
            errors.append("d_model must be divisible by n_heads.")
        if head_dim and n_heads * head_dim != d_model:
            errors.append("n_heads * head_dim must equal d_model.")
    elif cid == "single_head_attention":
        positive("d_model")
    elif cid == "linear_attention":
        positive("d_model", "n_heads")
        if values["d_model"] % values["n_heads"] != 0:
            errors.append("d_model must be divisible by n_heads.")
        if values["head_dim"] and values["n_heads"] * values["head_dim"] != values["d_model"]:
            errors.append("n_heads * head_dim must equal d_model.")
    elif cid in ("qkv_projection",):
        positive("d_model", "q_dim", "kv_dim")
    elif cid in ("linear_projection", "embedding_projection", "low_rank_projection", "query_projection", "key_projection", "value_projection"):
        positive("in_features" if "in_features" in values else "d_model")
        if "in_features" in values:
            positive("in_features", "out_features")
        if "q_dim" in values:
            positive("q_dim")
        if "kv_dim" in values:
            positive("kv_dim")
        if "rank" in values and values["rank"] > min(values["in_features"], values["out_features"]):
            errors.append("rank must not exceed min(in_features, out_features).")
    elif cid == "bilinear_projection":
        positive("in1_features", "in2_features", "out_features")
    elif cid in ("conv1d", "causal_conv1d", "depthwise_conv1d", "pointwise_conv1d"):
        positive("in_channels", "out_channels", "kernel_size", "groups")
        if values["in_channels"] % values["groups"] or values["out_channels"] % values["groups"]:
            errors.append("groups must divide both input and output channels.")
    elif cid in ("conv2d", "conv3d"):
        positive("in_channels", "out_channels", "kernel_size")
        if cid == "conv2d" and (values["in_channels"] % values["groups"] or values["out_channels"] % values["groups"]):
            errors.append("groups must divide both channel counts.")
    elif cid == "separable_conv1d":
        positive("channels", "kernel_size")
    elif cid in ("max_pool1d", "avg_pool1d", "max_pool2d"):
        positive("kernel_size")
    elif cid == "mixture_of_experts" or cid == "moe_block":
        positive("d_model", "d_ff", "num_experts", "top_k")
        if values["top_k"] > values["num_experts"]:
            errors.append("top_k cannot exceed num_experts.")
    elif cid == "expert_router":
        positive("d_model", "num_experts", "top_k")
        if values["top_k"] > values["num_experts"]:
            errors.append("top_k cannot exceed num_experts.")
    elif cid in ("rnn", "lstm", "gru", "bilstm", "bigru"):
        positive("input_size", "hidden_size", "num_layers")
    elif cid == "recurrent_block":
        positive("d_model", "hidden_size", "num_layers")
    elif cid in ("diagonal_ssm", "gated_ssm", "ssm_block"):
        positive("d_model", "d_state", "expand")
    elif cid in ("standard_ffn", "gated_ffn"):
        positive("d_model", "d_ff")
    elif cid == "three_layer_mlp":
        positive("d_model", "d_hidden", "d_ff")
    elif cid in ("lm_head", "classification_head", "regression_head", "token_classification_head"):
        positive("d_model")
        for key in ("vocab_size", "num_classes", "out_features", "num_labels"):
            if key in values:
                positive(key)
    elif cid in ("transformer_block", "gpt_block", "llama_block", "encoder_block"):
        positive("d_model", "n_heads", "n_kv_heads", "d_ff")
        if values["n_kv_heads"] > values["n_heads"] or values["n_heads"] % values["n_kv_heads"]:
            errors.append("n_heads must be a multiple of n_kv_heads.")
        if values["d_model"] % values["n_heads"]:
            errors.append("d_model must be divisible by n_heads.")
        if values["head_dim"] and values["n_heads"] * values["head_dim"] != values["d_model"]:
            errors.append("n_heads * head_dim must equal d_model.")
    elif cid == "encoder_decoder_block":
        positive("d_model", "n_heads", "n_kv_heads", "d_ff")
        if values["n_kv_heads"] > values["n_heads"] or values["n_heads"] % values["n_kv_heads"]:
            errors.append("n_heads must be a multiple of n_kv_heads.")
        if values["d_model"] % values["n_heads"]:
            errors.append("d_model must be divisible by n_heads.")
        if values["head_dim"] and values["n_heads"] * values["head_dim"] != values["d_model"]:
            errors.append("n_heads * head_dim must equal d_model.")
    elif cid == "convolutional_block":
        positive("d_model", "kernel_size")
    elif cid == "temporal_conv_block":
        positive("d_model", "kernel_size")
    elif cid == "groupnorm":
        positive("d_model", "num_groups")
        if values["d_model"] % values["num_groups"]:
            errors.append("num_groups must divide d_model.")
    elif cid == "weight_tied_projection":
        positive("in_features", "out_features")
    elif cid == "gated_activation_unit":
        pass
    return errors


def validate_component_config(component_id: str, config: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    values = normalize_config(component_id, config)
    errors = component_config_errors(component_id, values)
    if errors:
        raise ComponentConfigError(component_id, errors)
    return values


def _build_attention(config: Mapping[str, Any], *, force_rope: bool = False) -> nn.Module:
    return GroupedQueryAttention(
        d_model=int(config["d_model"]),
        n_q=int(config.get("n_heads", 1)),
        n_kv=int(config.get("n_kv_heads", 1)),
        d_h=int(config.get("head_dim", 0)) or None,
        causal=bool(config.get("causal", True)),
        dropout=float(config.get("dropout", 0.0)),
        qk_norm=bool(config.get("qk_norm", False)),
        bias=bool(config.get("bias", False)),
        use_rope=bool(config.get("use_rope", False)) or force_rope,
        max_seq_len=int(config.get("max_seq_len", 2048)),
        window_size=int(config.get("window_size", 0)) or None,
    )


def _build_component(component_id: str, config: Mapping[str, Any]) -> nn.Module:
    entry = get_component(component_id)
    factory = entry["factory"]
    c = config

    if factory == "embedding":
        padding = int(c.get("padding_idx", -1))
        return nn.Embedding(int(c["vocab_size"]), int(c["d_model"]), padding_idx=padding if padding >= 0 else None)
    if factory == "linear":
        if "in_features" in c:
            return nn.Linear(int(c["in_features"]), int(c["out_features"]), bias=bool(c.get("bias", True)))
        return nn.Linear(int(c["d_model"]), int(c.get("q_dim", c.get("kv_dim"))), bias=bool(c.get("bias", False)))
    if factory == "low_rank_linear":
        return LowRankLinear(int(c["in_features"]), int(c["out_features"]), int(c["rank"]), bool(c.get("bias", True)))
    if factory == "bilinear":
        return BilinearProjection(int(c["in1_features"]), int(c["in2_features"]), int(c["out_features"]), bool(c.get("bias", True)))
    if factory == "tied_linear":
        return WeightTiedLinear(int(c["in_features"]), int(c["out_features"]), bool(c.get("bias", False)))
    if factory == "factorized_embedding":
        return FactorizedEmbedding(int(c["vocab_size"]), int(c["d_model"]), int(c["rank"]))
    if factory == "embedding_position":
        return EmbeddingPositionModule(int(c["vocab_size"]), int(c["d_model"]), int(c["max_seq_len"]), str(c["position_mode"]), float(c["dropout"]))
    if factory == "position_encoding":
        return PositionalEncodingModule(str(c["mode"]), int(c["d_model"]), int(c["max_seq_len"]))
    if factory == "segment_embedding":
        return SegmentEmbedding(int(c["num_segments"]), int(c["d_model"]))
    if factory == "attention":
        return _build_attention(c, force_rope=(component_id == "rotary_attention"))
    if factory == "linear_attention":
        return LinearAttention(int(c["d_model"]), int(c["n_heads"]), int(c["head_dim"]) or None, bool(c.get("causal", True)), bool(c.get("bias", False)))
    if factory == "qkv_projection":
        return QKVProjection(int(c["d_model"]), int(c["q_dim"]), int(c["kv_dim"]), bool(c.get("bias", False)))
    if factory == "activation":
        return ActivationLayer(str(c["activation"]))
    if factory == "gated_unit":
        return GatedActivationUnit(str(c.get("activation", "silu")), int(c.get("dim", -1)))
    if factory in ("layernorm", "rmsnorm", "batchnorm1d", "groupnorm", "instancenorm1d", "scalenorm", "batchnorm2d", "instancenorm2d", "identity_norm"):
        if factory == "identity_norm":
            return nn.Identity()
        kind = {
            "layernorm": "layernorm", "rmsnorm": "rmsnorm", "batchnorm1d": "batchnorm1d",
            "groupnorm": "groupnorm", "instancenorm1d": "instancenorm1d", "scalenorm": "scalenorm",
            "batchnorm2d": "batchnorm2d", "instancenorm2d": "instancenorm2d",
        }[factory]
        return get_norm_layer(kind, int(c["d_model"]), float(c.get("eps", 1e-5)), affine=bool(c.get("affine", True)), num_groups=c.get("num_groups"))
    if factory == "ffn":
        return FeedForwardModule(int(c["d_model"]), int(c["d_ff"]), str(c["activation"]), float(c["dropout"]), bool(c["bias"]))
    if factory == "gated_ffn":
        return GatedMLP(int(c["d_model"]), int(c["d_ff"]), str(c["activation"]), bool(c["bias"]), float(c["dropout"]))
    if factory == "three_layer_mlp":
        return ThreeLayerMLP(int(c["d_model"]), int(c["d_hidden"]), int(c["d_ff"]), str(c["activation"]), bool(c["bias"]), float(c["dropout"]))
    if factory == "moe":
        return MixtureOfExperts(int(c["d_model"]), int(c["d_ff"]), int(c["num_experts"]), int(c["top_k"]), str(c["activation"]), bool(c["bias"]), float(c["dropout"]))
    if factory == "router":
        return ExpertRouter(int(c["d_model"]), int(c["num_experts"]), int(c["top_k"]))
    if factory == "conv1d":
        return Conv1dLayer(
            int(c["in_channels"]), int(c["out_channels"]), int(c["kernel_size"]),
            padding=int(c["padding"]), dilation=int(c["dilation"]), groups=int(c["groups"]),
            bias=bool(c["bias"]), causal=bool(c["causal"]),
        )
    if factory == "separable_conv1d":
        return SeparableConv1d(int(c["channels"]), int(c["kernel_size"]), bool(c["bias"]))
    if factory == "conv_transpose1d":
        return ConvTranspose1dLayer(int(c["in_channels"]), int(c["out_channels"]), int(c["kernel_size"]), int(c["stride"]), bool(c["bias"]))
    if factory == "conv2d":
        return Conv2dLayer(int(c["in_channels"]), int(c["out_channels"]), int(c["kernel_size"]), int(c["stride"]), int(c["padding"]), int(c["dilation"]), int(c["groups"]), bool(c["bias"]))
    if factory == "conv3d":
        return Conv3dLayer(int(c["in_channels"]), int(c["out_channels"]), int(c["kernel_size"]), bool(c["bias"]))
    if factory == "pool1d":
        return Pool1dLayer(str(c["kind"]), int(c["kernel_size"]))
    if factory == "pool2d":
        return Pool2dLayer(str(c["kind"]), int(c["kernel_size"]))
    if factory == "global_avg_pool":
        return GlobalAvgPool1d()
    if factory == "adaptive_pool":
        return AdaptiveAvgPool1dLayer(int(c["output_size"]))
    if factory == "recurrent":
        cell = "gru" if component_id in ("gru", "bigru") else ("rnn" if component_id == "rnn" else "lstm")
        bidirectional = component_id in ("bilstm", "bigru")
        return RecurrentEncoder(int(c["input_size"]), int(c["hidden_size"]), cell, int(c["num_layers"]), bidirectional, float(c["dropout"]), bool(c["return_sequences"]))
    if factory == "temporal_conv":
        return TemporalConvBlock(int(c["d_model"]), int(c["kernel_size"]))
    if factory == "diagonal_ssm":
        return DiagonalSSM(int(c["d_model"]), int(c["d_state"]), int(c["expand"]), dropout=float(c["dropout"]))
    if factory == "gated_ssm":
        return GatedStateSpaceLayer(int(c["d_model"]), int(c["d_state"]), int(c["expand"]), float(c["dropout"]))
    if factory == "residual_add":
        return ResidualAdd(float(c.get("scale", 1.0)))
    if factory == "identity":
        return nn.Identity()
    if factory == "gated_residual":
        return GatedResidual(int(c["d_model"]))
    if factory == "layer_scale":
        return LayerScale(int(c["d_model"]), float(c["init_value"]))
    if factory == "multiply":
        return Multiply()
    if factory == "concatenate":
        return Concatenate(int(c["dim"]))
    if factory == "split":
        return Split(int(c["chunks"]), int(c["dim"]))
    if factory == "merge":
        return Merge(int(c["in_features"]), int(c["out_features"]), int(c["dim"]))
    if factory == "dropout":
        return nn.Dropout(float(c["p"]))
    if factory == "drop_path":
        return DropPath(float(c["p"]))
    if factory == "spatial_dropout":
        return SpatialDropout1d(float(c["p"]))
    if factory in ("lm_head", "classification_head", "regression_head", "token_head"):
        kind = {"lm_head": "lm", "classification_head": "classification", "regression_head": "regression", "token_head": "token"}[factory]
        out_features = c.get("vocab_size", c.get("num_classes", c.get("out_features", c.get("num_labels"))))
        return OutputHead(kind, int(c["d_model"]), int(out_features), str(c.get("pooling", "mean")), bool(c.get("bias", True)))
    if factory == "sequence_pool":
        return StrategyPool(str(c.get("mode", "mean")))
    if factory == "recurrent_block":
        return RecurrentBlock(int(c["d_model"]), int(c["hidden_size"]), str(c["cell"]), int(c["num_layers"]), bool(c["bidirectional"]), float(c["dropout"]), str(c["norm_type"]))
    if factory == "ssm_block":
        return SSMBlock(int(c["d_model"]), int(c["d_state"]), int(c["expand"]), str(c["norm_type"]), float(c["dropout"]))
    if factory in ("transformer_block", "encoder_block"):
        return GenericTransformerBlock(
            d_model=int(c["d_model"]), n_q=int(c["n_heads"]), n_kv=int(c["n_kv_heads"]),
            d_h=int(c["head_dim"]) or None, d_ff=int(c["d_ff"]), attention_type="gqa",
            norm_type=str(c["norm_type"]), activation=str(c["activation"]), dropout=float(c["dropout"]),
            pre_norm=bool(c["pre_norm"]), qk_norm=bool(c["qk_norm"]), bias=bool(c["bias"]),
            use_rope=bool(c["use_rope"]), max_seq_len=int(c["max_seq_len"]), causal=bool(c["causal"]),
        )
    if factory == "encoder_decoder_block":
        return EncoderDecoderBlock(
            int(c["d_model"]), int(c["n_heads"]), int(c["n_kv_heads"]),
            int(c["d_ff"]), str(c["norm_type"]), str(c["activation"]),
            float(c["dropout"]), bool(c["bias"]), int(c["head_dim"]) or None,
        )
    if factory == "moe_block":
        return MoEBlock(int(c["d_model"]), int(c["d_ff"]), int(c["num_experts"]), int(c["top_k"]), str(c["norm_type"]), str(c["activation"]), float(c["dropout"]))
    if factory == "conv_block":
        return ConvBlock(int(c["d_model"]), int(c["kernel_size"]), str(c["norm_type"]), str(c["activation"]), bool(c["causal"]))
    raise ValueError(f"No executable builder registered for {component_id} ({factory}).")


def build_component(component_id: str, config: Optional[Mapping[str, Any]] = None) -> nn.Module:
    values = validate_component_config(component_id, config)
    return _build_component(component_id, values)


def component_parameter_count(component_id: str, config: Optional[Mapping[str, Any]] = None) -> int:
    module = build_component(component_id, config)
    seen: set[int] = set()
    total = 0
    for parameter in module.parameters():
        if id(parameter) not in seen:
            seen.add(id(parameter))
            total += parameter.numel()
    return total


def module_parameter_breakdown(module: nn.Module) -> Dict[str, int]:
    """Count unique parameters per direct child, without double-counting ties."""
    breakdown: Dict[str, int] = {}
    seen: set[int] = set()
    for name, child in module.named_children():
        total = 0
        for parameter in child.parameters():
            if id(parameter) not in seen:
                seen.add(id(parameter))
                total += parameter.numel()
        if total:
            breakdown[name] = total
    direct = 0
    for parameter in module.parameters(recurse=False):
        if id(parameter) not in seen:
            seen.add(id(parameter))
            direct += parameter.numel()
    if direct:
        breakdown["self"] = direct
    return breakdown


def component_parameter_breakdown(component_id: str, config: Optional[Mapping[str, Any]] = None) -> Dict[str, int]:
    return module_parameter_breakdown(build_component(component_id, config))


def optional_dependency_status() -> Dict[str, bool]:
    return {
        name: importlib.util.find_spec(name) is not None
        for name in ("mamba_ssm", "flash_attn")
    }


UNAVAILABLE_FEATURES = [
    {
        "id": "mamba_selective_ssm",
        "name": "Selective Mamba Block",
        "reason": "This build has verified diagonal state-space layers but no selective-scan kernel. A Mamba block is not exposed as a functional component.",
        "dependency": "mamba_ssm",
    },
    {
        "id": "multi_head_latent_attention",
        "name": "Multi-Head Latent Attention (MLA)",
        "reason": "No verified latent KV compression implementation is registered; use GQA/MQA for a supported cache reduction.",
        "dependency": None,
    },
]


def validate_catalog() -> None:
    category_ids = {category.id for category in CATEGORIES}
    component_ids = set(COMPONENT_INDEX)
    for entry in _COMPONENTS:
        if entry["category"] not in category_ids:
            raise ValueError(f"{entry['id']} has unknown category {entry['category']}")
        if entry["level"] not in LEVEL_LABELS:
            raise ValueError(f"{entry['id']} has unknown level {entry['level']}")
        for child in entry["children"]:
            if child["component_id"] not in component_ids:
                raise ValueError(f"{entry['id']} references missing child {child['component_id']}")


validate_catalog()


def catalog_snapshot() -> Dict[str, Any]:
    level_order = {"layer": 0, "module": 1, "architecture": 2}
    category_order = {category.id: category.order for category in CATEGORIES}
    components = [
        # Copied so the catalog exposed over HTTP can carry the composition flag
        # without mutating the module-level entries shared with the builder.
        dict(item, stage_composable=is_stage_component(item["id"]))
        for item in sorted(
            _COMPONENTS,
            key=lambda item: (category_order[item["category"]], level_order[item["level"]], item["name"]),
        )
    ]
    categories = []
    for category in sorted(CATEGORIES, key=lambda item: item.order):
        members = [item for item in components if item["category"] == category.id]
        categories.append({
            "id": category.id,
            "name": category.name,
            "icon": category.icon,
            "description": category.description,
            "order": category.order,
            "count": len(members),
            "level_counts": {level: sum(1 for item in members if item["level"] == level) for level in LEVEL_LABELS},
        })
    return {
        "version": CATALOG_VERSION,
        "categories": categories,
        "components": components,
        "levels": [{"id": key, "label": value} for key, value in LEVEL_LABELS.items()],
        "optional_dependencies": optional_dependency_status(),
        "unavailable": UNAVAILABLE_FEATURES,
        "legacy_layer_types": {
            legacy: item["id"]
            for item in components
            for legacy in item["legacy_layer_types"]
        },
        "counts": {
            "total": len(components),
            "layer": sum(1 for item in components if item["level"] == "layer"),
            "module": sum(1 for item in components if item["level"] == "module"),
            "architecture": sum(1 for item in components if item["level"] == "architecture"),
        },
    }


# ---------------------------------------------------------------------------
# Composed blocks
# ---------------------------------------------------------------------------
#
# A composed block is an ordered chain of catalog primitives that behaves like a
# single backbone block ([B, S, D] -> [B, S, D]). Before this existed only the
# ~15 self-contained components could occupy a backbone slot, and every other
# library entry was silently dropped when a canvas was saved.

_COMPOSE_INPUTS = {
    "[b,s,d]",
    "[...]",
    "[...,d]",
    "[...,features]",
    "[...,in_features]",
    "[b,s,c]",
    "[b,s,d_model]",
    "[b,s,input_size]",
}
_COMPOSE_OUTPUTS = {
    "[b,s,d]",
    "[...]",
    "[...,d]",
    "[...,features]",
    "[...,out_features]",
    "[...,hidden]",
    "[b,s,c]",
    "[b,s,d_model]",
    "[b,s,hidden]",
}


def _contract_token(raw: Any) -> str:
    return "".join(str(raw or "").split()).lower()


def stage_contract_error(component_id: str) -> Optional[str]:
    """Returns why a component cannot be a stage of a composed block, or None.

    Deliberately conservative: multi-input ops (residual add, multiply, merge),
    tuple producers (split), embeddings ([B, S] -> [B, S, D]) and everything
    that changes the rank (2D/3D conv, pooling to [B, C]) is excluded. The
    validator additionally probes the built chain with the real d_model.
    """
    entry = COMPONENT_INDEX.get(str(component_id))
    if entry is None:
        return "Unknown component " + repr(component_id) + "."
    if not entry.get("available", True):
        return repr(component_id) + " is not available in this build."
    raw_source = entry.get("input_contract")
    raw_target = entry.get("output_contract")
    source = _contract_token(raw_source)
    target = _contract_token(raw_target)
    if source not in _COMPOSE_INPUTS:
        return (
            repr(component_id) + " takes " + str(raw_source) + ";"
            " a block stage must accept a single [B, S, D] tensor."
        )
    if target not in _COMPOSE_OUTPUTS:
        return (
            repr(component_id) + " returns " + str(raw_target) + ";"
            " a block stage must return a single [B, S, D] tensor."
        )
    if source.strip("[]").split(",") == ["b", "s"]:
        return repr(component_id) + " consumes token ids, not hidden states."
    return None


def is_stage_component(component_id: str) -> bool:
    return stage_contract_error(component_id) is None


def stage_component_ids() -> List[str]:
    """Component ids that can be used as a stage of a composed block."""
    return [item["id"] for item in _COMPONENTS if is_stage_component(item["id"])]


def stage_config_for(
    component_id: str,
    *,
    d_model: int,
    d_ff: Optional[int] = None,
    max_seq_len: Optional[int] = None,
    n_heads: Optional[int] = None,
    overrides: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Fills a stage config from the block width, keeping explicit choices.

    The builder and the estimator both go through this helper, which is what
    keeps estimated parameters equal to built parameters for composed blocks.
    """
    entry = get_component(component_id)
    schema_keys = {field["key"] for field in entry["config_schema"]}
    resolved: Dict[str, Any] = dict(overrides or {})
    defaults = {
        "d_model": d_model,
        "d_ff": d_ff,
        "max_seq_len": max_seq_len,
        "n_heads": n_heads,
        "n_q": n_heads,
    }
    for key, value in defaults.items():
        if value is not None and key in schema_keys and key not in resolved:
            resolved[key] = int(value)
    if "d_model" in schema_keys:
        resolved["d_model"] = int(resolved.get("d_model", d_model))
    # Projections whose schema exposes an explicit width follow the block width
    # so a stage cannot silently change the hidden size.
    for key in ("in_features", "out_features"):
        if key in schema_keys and key not in resolved:
            resolved[key] = int(d_model)
    # Channel-first stages ("[B, S, C]") use the block width as their channel
    # count; catalog defaults are absolute numbers (512) that do not match the
    # block the stage is attached to.
    for key in ("in_channels", "out_channels", "channels"):
        if key in schema_keys and key not in resolved:
            resolved[key] = int(d_model)
    if "groups" in schema_keys and "groups" not in resolved:
        resolved["groups"] = int(d_model) if component_id == "depthwise_conv1d" else 1
    # A factorised projection cannot have a rank wider than the block itself.
    if "rank" in schema_keys and "rank" not in resolved:
        schema_rank = next(
            (int(field.get("default", 1)) for field in entry["config_schema"] if field["key"] == "rank"),
            1,
        )
        resolved["rank"] = max(1, min(schema_rank, int(d_model)))
    # Attention-style stages must use the block head layout, otherwise a stage
    # silently reshapes the hidden state (n_heads * head_dim != d_model).
    if "n_heads" in schema_keys and n_heads:
        heads = int(n_heads)
        resolved["n_heads"] = heads
        if "n_kv_heads" in schema_keys and "n_kv_heads" not in (overrides or {}):
            resolved["n_kv_heads"] = max(1, min(int(resolved.get("n_kv_heads", heads) or heads), heads))
        elif "n_kv_heads" in schema_keys:
            resolved["n_kv_heads"] = max(1, min(int(resolved["n_kv_heads"]), heads))
        if "head_dim" in schema_keys and "head_dim" not in (overrides or {}):
            resolved["head_dim"] = max(1, int(d_model) // heads)
    return {key: value for key, value in resolved.items() if key in schema_keys}


def compose_config_errors(
    stages: Sequence[Mapping[str, Any]],
    *,
    d_model: int,
    d_ff: Optional[int] = None,
    max_seq_len: Optional[int] = None,
    n_heads: Optional[int] = None,
) -> List[str]:
    """Statically validates a chain of stages before anything is built."""
    if not isinstance(stages, Sequence) or isinstance(stages, (str, bytes)):
        return ["components must be a list of {id, config} entries."]
    if not stages:
        return ["components is empty; a composed block needs at least one stage."]
    errors: List[str] = []
    for index, stage in enumerate(stages):
        if not isinstance(stage, Mapping):
            errors.append("Stage " + str(index) + ": expected an object with an id.")
            continue
        component_id = str(stage.get("id") or stage.get("component_id") or "")
        if not component_id:
            errors.append("Stage " + str(index) + ": missing id.")
            continue
        problem = stage_contract_error(component_id)
        if problem:
            errors.append("Stage " + str(index) + ": " + problem)
            continue
        overrides = stage.get("config") if isinstance(stage.get("config"), dict) else {}
        try:
            resolved = stage_config_for(
                component_id,
                d_model=d_model,
                d_ff=d_ff,
                max_seq_len=max_seq_len,
                n_heads=n_heads,
                overrides=overrides,
            )
            for message in component_config_errors(component_id, resolved):
                errors.append("Stage " + str(index) + " (" + component_id + "): " + message)
        except Exception as exc:  # pragma: no cover - defensive
            errors.append("Stage " + str(index) + " (" + component_id + "): " + str(exc))
    return errors


def build_composed_block(
    stages: Sequence[Mapping[str, Any]],
    *,
    d_model: int,
    d_ff: Optional[int] = None,
    max_seq_len: Optional[int] = None,
    n_heads: Optional[int] = None,
    residual: bool = False,
    residual_scale: float = 1.0,
) -> ComposedBlock:
    """Builds ordered stages into one executable [B, S, D] -> [B, S, D] block."""
    errors = compose_config_errors(
        stages, d_model=d_model, d_ff=d_ff, max_seq_len=max_seq_len, n_heads=n_heads
    )
    if errors:
        raise ValueError("Invalid composed block: " + " ".join(errors))
    built: List[Tuple[str, nn.Module]] = []
    for stage in stages:
        component_id = str(stage.get("id") or stage.get("component_id"))
        overrides = stage.get("config") if isinstance(stage.get("config"), dict) else {}
        config = stage_config_for(
            component_id,
            d_model=d_model,
            d_ff=d_ff,
            max_seq_len=max_seq_len,
            n_heads=n_heads,
            overrides=overrides,
        )
        built.append((component_id, build_component(component_id, config)))
    return ComposedBlock(built, residual=residual, residual_scale=residual_scale)
