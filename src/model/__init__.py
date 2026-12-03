"""
General Causal LM Model Package.

Exposes General Causal LM 48.5M architectural components, configurations, and causal convolutions.
"""

from .architecture import (
    RMSNorm,
    CausalSelfAttention,
    TransformerBlock,
    ModelConfig,
    CausalLM,
    SwiGLUFeedForward,
    RotaryEmbedding,
    apply_rope,
)
from .local_conv import CausalDepthwiseConv1d

__all__ = [
    "CausalDepthwiseConv1d",
    "RMSNorm",
    "RotaryEmbedding",
    "apply_rope",
    "CausalSelfAttention",
    "SwiGLUFeedForward",
    "TransformerBlock",
    "ModelConfig",
    "CausalLM",
]
