"""
Executable PyTorch operations used by the Network Studio component catalog.

The classes here are real nn.Module implementations. The catalog only exposes
a component when its factory can instantiate one of these operations (or an
existing implementation from src.networks.components).
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .components import (
    CausalDepthwiseConv1d,
    GenericTransformerBlock,
    GroupedQueryAttention,
    LearnedPositionalEmbedding,
    RMSNorm,
    SinusoidalPositionalEncoding,
    StandardMLP,
    get_activation_fn,
    get_norm_layer,
)


class ActivationLayer(nn.Module):
    """A standalone activation with a shape-preserving contract."""

    def __init__(
        self,
        name: str = "gelu",
        *,
        negative_slope: float = 0.01,
        num_parameters: int = 1,
        softmax_dim: int = -1,
    ) -> None:
        super().__init__()
        self.name = name
        self.activation = get_activation_fn(
            name,
            negative_slope=negative_slope,
            num_parameters=num_parameters,
            softmax_dim=softmax_dim,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x)


class LowRankLinear(nn.Module):
    """Factorized linear projection W = U V with rank r."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 64,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError("Low-rank linear dimensions must be positive.")
        if not 0 < rank <= min(in_features, out_features):
            raise ValueError("rank must be in [1, min(in_features, out_features)].")
        self.down = nn.Linear(in_features, rank, bias=False)
        self.up = nn.Linear(rank, out_features, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x))


class BilinearProjection(nn.Module):
    """Bilinear interaction of two feature tensors."""

    def __init__(self, in1_features: int, in2_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.bilinear = nn.Bilinear(in1_features, in2_features, out_features, bias=bias)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        return self.bilinear(x1, x2)


class WeightTiedLinear(nn.Module):
    """Linear projection whose weight can be tied to an embedding table."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def tie_to(self, embedding: nn.Embedding) -> None:
        weight = embedding.weight
        if tuple(weight.shape) != tuple(self.linear.weight.shape):
            raise ValueError(
                f"Cannot tie {tuple(weight.shape)} to projection {tuple(self.linear.weight.shape)}."
            )
        self.linear.weight = weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class EmbeddingPositionModule(nn.Module):
    """Token embedding followed by absolute positional encoding and dropout."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        max_seq_len: int = 2048,
        position_mode: str = "learned",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_encoding = PositionalEncodingModule(position_mode, d_model, max_seq_len)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.position_encoding(self.token_embedding(input_ids)))


class FactorizedEmbedding(nn.Module):
    """Vocabulary lookup through a low-rank factorized table."""

    def __init__(self, vocab_size: int, d_model: int, rank: int = 64) -> None:
        super().__init__()
        if not 0 < rank <= d_model:
            raise ValueError("rank must be in [1, d_model].")
        self.embed = nn.Embedding(vocab_size, rank)
        self.up = nn.Linear(rank, d_model, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.up(self.embed(input_ids))


class SegmentEmbedding(nn.Module):
    """Adds a learned segment/token-type embedding to [B, S, D] states."""

    def __init__(self, num_segments: int, d_model: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(num_segments, d_model)

    def forward(self, x: torch.Tensor, segment_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        if segment_ids is None:
            segment_ids = torch.zeros(x.shape[:2], dtype=torch.long, device=x.device)
        return x + self.embedding(segment_ids)


class PositionalEncodingModule(nn.Module):
    """Learned, sinusoidal, or absent absolute positional encoding."""

    def __init__(self, mode: str, d_model: int, max_seq_len: int = 2048) -> None:
        super().__init__()
        self.mode = str(mode or "none").lower()
        if self.mode == "learned":
            self.encoder: nn.Module = LearnedPositionalEmbedding(max_seq_len, d_model)
        elif self.mode == "sinusoidal":
            self.encoder = SinusoidalPositionalEncoding(d_model, max_seq_len)
        elif self.mode in ("none", "nope", "identity"):
            self.encoder = nn.Identity()
        else:
            raise ValueError(f"Unsupported positional encoding mode: {mode}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class ALiBiBias(nn.Module):
    """Attention-only ALiBi head bias."""

    def __init__(self, num_heads: int, causal: bool = True) -> None:
        super().__init__()
        self.num_heads = int(num_heads)
        self.causal = bool(causal)
        slopes = torch.tensor(
            [2.0 ** (-(8 * (i + 1) / max(1, self.num_heads))) for i in range(self.num_heads)],
            dtype=torch.float32,
        )
        self.register_buffer("slopes", slopes, persistent=False)

    def forward(self, seq_len: int, device: Optional[torch.device] = None) -> torch.Tensor:
        pos = torch.arange(seq_len, device=device, dtype=torch.float32)
        distance = pos.unsqueeze(0) - pos.unsqueeze(1)
        bias = -distance.abs().unsqueeze(0) * self.slopes[:, None, None]
        if self.causal:
            bias = bias.masked_fill(distance < 0, float("-inf"))
        return bias


class GatedMLP(nn.Module):
    """Gated feed-forward network (SwiGLU, GeGLU, ReGLU, or GLU)."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        activation: str = "silu",
        bias: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=bias)
        self.up_proj = nn.Linear(d_model, d_ff, bias=bias)
        self.down_proj = nn.Linear(d_ff, d_model, bias=bias)
        self.act = get_activation_fn(activation)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.act(self.gate_proj(x))
        return self.dropout(self.down_proj(gate * self.up_proj(x)))


class ThreeLayerMLP(nn.Module):
    """Three learned projections with two activation stages."""

    def __init__(
        self,
        d_model: int,
        d_hidden: int,
        d_ff: Optional[int] = None,
        activation: str = "gelu",
        bias: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        inner = int(d_ff or d_hidden)
        self.net = nn.Sequential(
            nn.Linear(d_model, d_hidden, bias=bias),
            get_activation_fn(activation),
            nn.Linear(d_hidden, inner, bias=bias),
            get_activation_fn(activation),
            nn.Linear(inner, d_model, bias=bias),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ExpertRouter(nn.Module):
    """Token-level top-k expert router."""

    def __init__(self, d_model: int, num_experts: int, top_k: int = 2) -> None:
        super().__init__()
        if top_k <= 0 or top_k > num_experts:
            raise ValueError("top_k must be in [1, num_experts].")
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.router = nn.Linear(d_model, num_experts, bias=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.router(x)
        probs = F.softmax(logits, dim=-1)
        weights, indices = torch.topk(probs, self.top_k, dim=-1)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        return weights, indices


class MixtureOfExperts(nn.Module):
    """Sparse top-k mixture of independently parameterized MLP experts."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        num_experts: int = 4,
        top_k: int = 2,
        activation: str = "gelu",
        bias: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if num_experts <= 0:
            raise ValueError("num_experts must be positive.")
        self.router = ExpertRouter(d_model, num_experts, top_k)
        self.experts = nn.ModuleList(
            [StandardMLP(d_model, d_ff, activation=activation, dropout=dropout, bias=bias) for _ in range(num_experts)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        original_shape = x.shape
        flat = x.reshape(-1, original_shape[-1])
        weights, indices = self.router(flat)
        output = torch.zeros_like(flat)
        for slot in range(indices.shape[1]):
            slot_indices = indices[:, slot]
            slot_weights = weights[:, slot]
            for expert_idx, expert in enumerate(self.experts):
                selected = slot_indices == expert_idx
                if bool(selected.any()):
                    output[selected] = output[selected] + expert(flat[selected]) * slot_weights[selected].unsqueeze(-1)
        return output.view(original_shape)


class QKVProjection(nn.Module):
    """Combined Q/K/V projection with separate output widths."""

    def __init__(self, d_model: int, q_dim: int, kv_dim: int, bias: bool = False) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d_model, q_dim, bias=bias)
        self.k_proj = nn.Linear(d_model, kv_dim, bias=bias)
        self.v_proj = nn.Linear(d_model, kv_dim, bias=bias)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.q_proj(x), self.k_proj(x), self.v_proj(x)


class LinearAttention(nn.Module):
    """O(S) linear attention using an elu+1 feature map."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        d_h: Optional[int] = None,
        causal: bool = True,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")
        self.n_heads = n_heads
        self.d_h = int(d_h or d_model // n_heads)
        self.causal = causal
        self.q_proj = nn.Linear(d_model, n_heads * self.d_h, bias=bias)
        self.k_proj = nn.Linear(d_model, n_heads * self.d_h, bias=bias)
        self.v_proj = nn.Linear(d_model, n_heads * self.d_h, bias=bias)
        self.out_proj = nn.Linear(n_heads * self.d_h, d_model, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        q = F.elu(self.q_proj(x).view(b, s, self.n_heads, self.d_h).transpose(1, 2)) + 1.0
        k = F.elu(self.k_proj(x).view(b, s, self.n_heads, self.d_h).transpose(1, 2)) + 1.0
        v = self.v_proj(x).view(b, s, self.n_heads, self.d_h).transpose(1, 2)
        # Normaliser must be weighted by the query feature map:
        #   causal:     denom_t = sum_{s<=t} <q_t, k_s>
        #   non-causal: denom   = sum_s <q_t, k_s>
        # An unweighted sum of k gives each position a query-independent scale and
        # breaks the identity out_0 == v_0 at t=0.
        if self.causal:
            kv = torch.einsum("bhsd,bhse->bhsde", k, v).cumsum(dim=2)
            denom = torch.einsum("bhsd,bhsd->bhs", q, k.cumsum(dim=2)).unsqueeze(-1)
            out = torch.einsum("bhsd,bhsde->bhse", q, kv)
        else:
            kv = torch.einsum("bhsd,bhse->bhde", k, v)
            denom = torch.einsum("bhsd,bhd->bhs", q, k.sum(dim=2)).unsqueeze(-1)
            out = torch.einsum("bhsd,bhde->bhse", q, kv)
        out = out / denom.clamp_min(1e-6)
        return self.out_proj(out.transpose(1, 2).contiguous().view(b, s, self.n_heads * self.d_h))


class DropPath(nn.Module):
    """Per-sample stochastic depth (residual branch dropout)."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_prob <= 0:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep)
        return x * mask / keep


class SpatialDropout1d(nn.Module):
    """Drops whole channels for [B, S, C] feature maps."""

    def __init__(self, p: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout1d(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError("SpatialDropout1d expects [B, S, C].")
        return self.dropout(x.transpose(1, 2)).transpose(1, 2)


class Conv1dLayer(nn.Module):
    """Conv1d adapter for channel-last sequences with optional causal padding."""

    def __init__(
        self,
        in_channels: int,
        out_channels: Optional[int] = None,
        kernel_size: int = 3,
        stride: int = 1,
        padding: Optional[int] = None,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        causal: bool = False,
    ) -> None:
        super().__init__()
        out_channels = int(out_channels or in_channels)
        if in_channels % groups != 0 or out_channels % groups != 0:
            raise ValueError("in/out channels must be divisible by groups.")
        self.causal = bool(causal)
        self.dilation = int(dilation)
        self.padding = int(padding if padding is not None else (kernel_size - 1) // 2)
        if self.causal:
            self.padding = 0
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=self.padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = x.transpose(1, 2)
        if self.causal:
            pad = (self.conv.kernel_size[0] - 1) * self.dilation
            xt = F.pad(xt, (pad, 0))
        return self.conv(xt).transpose(1, 2)


class SeparableConv1d(nn.Module):
    """Depthwise convolution followed by pointwise channel mixing."""

    def __init__(self, channels: int, kernel_size: int = 3, bias: bool = False) -> None:
        super().__init__()
        self.depthwise = Conv1dLayer(channels, channels, kernel_size, groups=channels, bias=bias)
        self.pointwise = nn.Conv1d(channels, channels, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(x).transpose(1, 2)).transpose(1, 2)


class ConvTranspose1dLayer(nn.Module):
    """Transposed Conv1d for channel-last sequence upsampling."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 2, stride: int = 2, bias: bool = True) -> None:
        super().__init__()
        self.conv = nn.ConvTranspose1d(in_channels, out_channels, kernel_size, stride=stride, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x.transpose(1, 2)).transpose(1, 2)


class Conv2dLayer(nn.Module):
    """Standard Conv2d for [B, C, H, W] inputs."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: Optional[int] = None,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride=stride,
            padding=int(padding if padding is not None else kernel_size // 2),
            dilation=dilation, groups=groups, bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Conv3dLayer(nn.Module):
    """Standard Conv3d for volumetric [B, C, D, H, W] inputs."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, bias: bool = True) -> None:
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, padding=kernel_size // 2, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Pool1dLayer(nn.Module):
    """Max or average pooling over a channel-last 1D sequence."""

    def __init__(self, kind: str = "max", kernel_size: int = 2) -> None:
        super().__init__()
        cls = nn.MaxPool1d if str(kind).lower() == "max" else nn.AvgPool1d
        self.pool = cls(kernel_size=kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(x.transpose(1, 2)).transpose(1, 2)


class Pool2dLayer(nn.Module):
    """Max or average pooling for [B, C, H, W]."""

    def __init__(self, kind: str = "max", kernel_size: int = 2) -> None:
        super().__init__()
        cls = nn.MaxPool2d if str(kind).lower() == "max" else nn.AvgPool2d
        self.pool = cls(kernel_size=kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(x)


class GlobalAvgPool1d(nn.Module):
    """Global average over the sequence axis, yielding [B, C]."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            return x.mean(dim=1)
        return x.mean(dim=-1)


class AdaptiveAvgPool1dLayer(nn.Module):
    """Adaptive average pooling to a fixed sequence length."""

    def __init__(self, output_size: int = 1) -> None:
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(x.transpose(1, 2)).transpose(1, 2)


class RecurrentEncoder(nn.Module):
    """RNN/LSTM/GRU encoder returning full sequences or final states."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        cell: str = "lstm",
        num_layers: int = 1,
        bidirectional: bool = False,
        dropout: float = 0.0,
        return_sequences: bool = True,
    ) -> None:
        super().__init__()
        cells = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}
        cell_cls = cells.get(str(cell).lower())
        if cell_cls is None:
            raise ValueError(f"Unsupported recurrent cell: {cell}")
        self.return_sequences = bool(return_sequences)
        self.rnn = cell_cls(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, hidden = self.rnn(x)
        if self.return_sequences:
            return output
        if isinstance(hidden, tuple):
            hidden = hidden[0]
        return hidden[-1]


class TemporalConvBlock(nn.Module):
    """Residual dilated causal temporal convolution block."""

    def __init__(self, dim: int, kernel_size: int = 3, dilations: Sequence[int] = (1, 2, 4)) -> None:
        super().__init__()
        self.convs = nn.ModuleList([
            CausalDepthwiseConv1d(dim, kernel_size=kernel_size + 2 * (d - 1))
            for d in dilations
        ])
        self.proj = nn.Conv1d(dim, dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for conv in self.convs:
            h = h + conv(h)
        return x + self.proj(F.gelu(h).transpose(1, 2)).transpose(1, 2)


class DiagonalSSM(nn.Module):
    """Stable diagonal state-space layer with a real recurrent scan."""

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        expand: int = 1,
        bias: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        inner = d_model * int(expand)
        self.inner = inner
        self.d_state = int(d_state)
        self.in_proj = nn.Linear(d_model, inner, bias=bias)
        self.dt_proj = nn.Linear(d_model, inner, bias=True)
        self.A_log = nn.Parameter(torch.randn(inner, self.d_state) * 0.1)
        self.B = nn.Parameter(torch.randn(inner, self.d_state) * 0.02)
        self.C = nn.Parameter(torch.randn(inner, self.d_state) * 0.02)
        self.D = nn.Parameter(torch.ones(inner))
        self.out_proj = nn.Linear(inner, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        u = self.in_proj(x)
        dt = F.softplus(self.dt_proj(x)).clamp(max=10.0)
        h = x.new_zeros((b, self.inner, self.d_state))
        outputs = []
        for t in range(s):
            step = dt[:, t, :, None]
            decay = torch.exp(-torch.exp(self.A_log).unsqueeze(0) * step)
            h = decay * h + step * u[:, t, :, None] * self.B.unsqueeze(0)
            y = (h * self.C.unsqueeze(0)).sum(dim=-1) + self.D.unsqueeze(0) * u[:, t]
            outputs.append(y)
        y = torch.stack(outputs, dim=1)
        return self.dropout(self.out_proj(y))


class GatedStateSpaceLayer(nn.Module):
    """Gated diagonal SSM with SiLU gating."""

    def __init__(self, d_model: int, d_state: int = 16, expand: int = 1, dropout: float = 0.0) -> None:
        super().__init__()
        self.ssm = DiagonalSSM(d_model, d_state=d_state, expand=expand, dropout=dropout)
        self.gate_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.out_proj(self.ssm(x) * F.silu(self.gate_proj(x))))


class ResidualAdd(nn.Module):
    """Adds two or more branch tensors with an optional scale."""

    def __init__(self, scale: float = 1.0) -> None:
        super().__init__()
        self.scale = float(scale)

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        if not inputs:
            raise ValueError("ResidualAdd requires at least one input.")
        out = inputs[0]
        for tensor in inputs[1:]:
            if tensor.shape != out.shape:
                raise ValueError(f"Incompatible residual shapes: {tuple(out.shape)} vs {tuple(tensor.shape)}.")
            out = out + tensor
        return out * self.scale


class Multiply(nn.Module):
    """Element-wise product of aligned tensors."""

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        if not inputs:
            raise ValueError("Multiply requires at least one input.")
        out = inputs[0]
        for tensor in inputs[1:]:
            if tensor.shape != out.shape:
                raise ValueError(f"Incompatible multiplication shapes: {tuple(out.shape)} vs {tuple(tensor.shape)}.")
            out = out * tensor
        return out


class Concatenate(nn.Module):
    """Concatenate tensors along a configurable axis."""

    def __init__(self, dim: int = -1) -> None:
        super().__init__()
        self.dim = int(dim)

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        if not inputs:
            raise ValueError("Concatenate requires at least one input.")
        return torch.cat(inputs, dim=self.dim)


class Split(nn.Module):
    """Split a tensor into equal or configured chunks."""

    def __init__(self, chunks: int = 2, dim: int = -1) -> None:
        super().__init__()
        self.chunks = int(chunks)
        self.dim = int(dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        return tuple(torch.chunk(x, self.chunks, dim=self.dim))


class Merge(nn.Module):
    """Concatenate branches and project back to a target width."""

    def __init__(self, in_features: int, out_features: int, dim: int = -1) -> None:
        super().__init__()
        self.dim = int(dim)
        self.proj = nn.Linear(in_features, out_features, bias=False)

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.cat(inputs, dim=self.dim))


class GatedResidual(nn.Module):
    """Learned sigmoid gate on a residual branch."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gate = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        if x.shape != residual.shape:
            raise ValueError("GatedResidual inputs must have equal shapes.")
        return residual + torch.sigmoid(self.gate(x)) * x


class LayerScale(nn.Module):
    """Per-channel learnable residual scaling."""

    def __init__(self, dim: int, init_value: float = 1e-6) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.full((dim,), float(init_value)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class GatedActivationUnit(nn.Module):
    """Element-wise gated activation over the last two halves of a tensor."""

    def __init__(self, activation: str = "silu", dim: int = -1) -> None:
        super().__init__()
        self.activation = get_activation_fn(activation)
        self.dim = int(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, value = torch.chunk(x, 2, dim=self.dim)
        return self.activation(gate) * value


class FeedForwardModule(nn.Module):
    """Standard two-projection feed-forward network with configurable activation."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        activation: str = "gelu",
        dropout: float = 0.0,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.net = StandardMLP(d_model, d_ff, activation=activation, dropout=dropout, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class OutputHead(nn.Module):
    """Projection head for LM, classification, regression, or token labels."""

    def __init__(
        self,
        kind: str,
        d_model: int,
        out_features: int,
        pooling: str = "mean",
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.kind = str(kind).lower()
        self.pooling = pooling
        self.proj = nn.Linear(d_model, out_features, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.kind == "lm":
            return self.proj(x)
        if self.kind == "token":
            return self.proj(x)
        if self.pooling == "max":
            pooled = x.max(dim=1).values
        elif self.pooling == "first":
            pooled = x[:, 0]
        else:
            pooled = x.mean(dim=1)
        return self.proj(pooled)


class StrategyPool(nn.Module):
    """Pool a sequence to a fixed vector for classification/regression heads."""

    def __init__(self, mode: str = "mean") -> None:
        super().__init__()
        self.mode = str(mode).lower()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "max":
            return x.max(dim=1).values
        if self.mode == "first":
            return x[:, 0]
        return x.mean(dim=1)


class TransformerEncoderBlock(nn.Module):
    """Pre/post-norm bidirectional transformer block."""

    def __init__(
        self,
        d_model: int = 512,
        n_q: int = 8,
        n_kv: int = 8,
        d_ff: int = 2048,
        norm_type: str = "layernorm",
        activation: str = "gelu",
        dropout: float = 0.0,
        pre_norm: bool = True,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.block = GenericTransformerBlock(
            d_model=d_model, n_q=n_q, n_kv=n_kv, d_ff=d_ff, norm_type=norm_type,
            activation=activation, dropout=dropout, pre_norm=pre_norm, bias=bias,
            causal=False,
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.block(x, mask=mask)


class EncoderDecoderBlock(nn.Module):
    """Self-attention, cross-attention, and feed-forward for encoder-decoder models."""

    def __init__(
        self,
        d_model: int = 512,
        n_q: int = 8,
        n_kv: int = 8,
        d_ff: int = 2048,
        norm_type: str = "layernorm",
        activation: str = "gelu",
        dropout: float = 0.0,
        bias: bool = False,
        d_h: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.self_norm = get_norm_layer(norm_type, d_model)
        self.cross_norm = get_norm_layer(norm_type, d_model)
        self.ffn_norm = get_norm_layer(norm_type, d_model)
        self.self_attn = GroupedQueryAttention(d_model, n_q, n_kv, d_h=d_h, causal=True, dropout=dropout, bias=bias)
        self.cross_attn = GroupedQueryAttention(d_model, n_q, n_kv, d_h=d_h, causal=False, dropout=dropout, bias=bias)
        self.ffn = StandardMLP(d_model, d_ff, activation=activation, dropout=dropout, bias=bias)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        x = x + self.dropout(self.self_attn(self.self_norm(x)))
        x = x + self.dropout(self.cross_attn(self.cross_norm(x), context=context))
        x = x + self.dropout(self.ffn(self.ffn_norm(x)))
        return x


class MoEBlock(nn.Module):
    """Pre-norm residual block with a sparse mixture-of-experts FFN."""

    def __init__(
        self,
        d_model: int = 512,
        d_ff: int = 2048,
        num_experts: int = 4,
        top_k: int = 2,
        norm_type: str = "rmsnorm",
        activation: str = "gelu",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm = get_norm_layer(norm_type, d_model)
        self.moe = MixtureOfExperts(d_model, d_ff, num_experts, top_k, activation, dropout=dropout)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.dropout(self.moe(self.norm(x)))


class ConvBlock(nn.Module):
    """Pre-norm residual Conv1d block for channel-last sequences."""

    def __init__(
        self,
        d_model: int = 512,
        kernel_size: int = 3,
        norm_type: str = "rmsnorm",
        activation: str = "gelu",
        causal: bool = True,
    ) -> None:
        super().__init__()
        self.norm = get_norm_layer(norm_type, d_model)
        self.conv = Conv1dLayer(d_model, d_model, kernel_size=kernel_size, causal=causal, groups=d_model)
        self.act = get_activation_fn(activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.act(self.conv(self.norm(x)))


class RecurrentBlock(nn.Module):
    """Residual recurrent block with projection back to d_model."""

    def __init__(
        self,
        d_model: int = 512,
        hidden_size: int = 512,
        cell: str = "lstm",
        num_layers: int = 1,
        bidirectional: bool = False,
        dropout: float = 0.0,
        norm_type: str = "layernorm",
    ) -> None:
        super().__init__()
        self.norm = get_norm_layer(norm_type, d_model)
        self.rnn = RecurrentEncoder(d_model, hidden_size, cell=cell, num_layers=num_layers, bidirectional=bidirectional, dropout=dropout, return_sequences=True)
        out_dim = hidden_size * (2 if bidirectional else 1)
        self.proj = nn.Identity() if out_dim == d_model else nn.Linear(out_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.proj(self.rnn(self.norm(x)))


class SSMBlock(nn.Module):
    """Pre-norm residual state-space block."""

    def __init__(
        self,
        d_model: int = 512,
        d_state: int = 16,
        expand: int = 1,
        norm_type: str = "rmsnorm",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm = get_norm_layer(norm_type, d_model)
        self.ssm = DiagonalSSM(d_model, d_state=d_state, expand=expand, dropout=dropout)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.dropout(self.ssm(self.norm(x)))


class ComposedBlock(nn.Module):
    """A backbone block assembled from ordered catalog primitives.

    The Block Library lists ~100 parts, but only self-contained components could
    occupy a backbone slot before: every extra primitive was dropped at save time
    because there was no object meaning "these stages are one layer". This module
    is that object. It runs stages left to right on a [B, S, D] tensor and can add
    a residual connection over the whole chain, which is the only op that needs
    the block boundary to be known.

    Shape safety is enforced in two places on purpose:

    * statically, by ``component_catalog.compose_config_errors`` (contracts must
      chain [B, S, D] -> ... -> [B, S, D]);
    * at runtime, by the ``validate_shape`` probe below, which the validator runs
      with the real d_model so a configuration cannot pass validation and blow up
      on the first training step.
    """

    def __init__(
        self,
        stages: Sequence[Tuple[str, nn.Module]],
        residual: bool = False,
        residual_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.stage_ids = [str(component_id) for component_id, _ in stages]
        self.stages = nn.ModuleList([module for _, module in stages])
        self.residual = bool(residual)
        self.residual_scale = float(residual_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = x
        for stage in self.stages:
            hidden = self._run(stage, hidden)
        if self.residual:
            hidden = x + self.residual_scale * hidden
        return hidden

    @staticmethod
    def _run(stage: nn.Module, x: torch.Tensor) -> torch.Tensor:
        output = stage(x)
        if not isinstance(output, torch.Tensor):
            raise TypeError(
                f"Stage {type(stage).__name__} returned {type(output).__name__}, not a Tensor. "
                "Only single-input, single-tensor stages can be composed into a block."
            )
        return output

    @torch.no_grad()
    def validate_shape(self, d_model: int, seq_len: int = 4) -> Tuple[int, ...]:
        """Runs the chain on a dummy [1, S, D] batch and returns the output shape.

        Raises ValueError naming the first stage whose output stopped being
        [B, S, D]; the caller turns that into a validation error instead of an
        opaque failure during training.
        """
        was_training = self.training
        self.eval()
        try:
            probe = torch.zeros(1, max(2, int(seq_len)), int(d_model))
            hidden = probe
            for component_id, stage in zip(self.stage_ids, self.stages):
                hidden = self._run(stage, hidden)
                if hidden.shape != probe.shape:
                    raise ValueError(
                        f"Stage {component_id!r} produced {tuple(hidden.shape)} from "
                        f"{tuple(probe.shape)}; every stage of a composed block must keep "
                        "[B, S, D]."
                    )
            return tuple(hidden.shape)
        finally:
            if was_training:
                self.train()
