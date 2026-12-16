"""Dedicated Modern Decoder (Llama-style: RoPE + RMSNorm + GQA + SwiGLU) configuration."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict

DEFAULT_MODERN_MODEL_ID = "HuggingFaceTB/SmolLM2-135M"


@dataclass(frozen=True)
class ModernDecoderConfig:
    """Architectural parameters for pretrained SmolLM2-135M (Llama-style Modern Decoder)."""

    model_id: str = DEFAULT_MODERN_MODEL_ID
    model_type: str = "llama"
    n_layers: int = 30
    hidden_size: int = 576
    n_heads: int = 9
    n_kv_heads: int = 3
    head_dim: int = 64
    intermediate_size: int = 1536
    activation_function: str = "swiglu"
    vocab_size: int = 49152
    max_context: int = 8192
    positional_encoding: str = "rope"
    rope_theta: float = 100000.0
    normalization: str = "RMSNorm"
    rms_norm_eps: float = 1e-5
    tie_word_embeddings: bool = True
    bos_token_id: int = 0
    eos_token_id: int = 0
    attention_type: str = "GQA"
    total_parameters: int = 134_515_008
    source: str = DEFAULT_MODERN_MODEL_ID

    @classmethod
    def from_hf_config(
        cls,
        hf_config: Any,
        model_id: str = DEFAULT_MODERN_MODEL_ID,
        total_parameters: int = 134_515_008,
    ) -> "ModernDecoderConfig":
        hidden_size = int(getattr(hf_config, "hidden_size", 576))
        n_heads = int(getattr(hf_config, "num_attention_heads", 9))
        n_kv_heads = int(getattr(hf_config, "num_key_value_heads", n_heads))
        head_dim = int(getattr(hf_config, "head_dim", hidden_size // max(1, n_heads)))
        intermediate_size = int(getattr(hf_config, "intermediate_size", 1536))
        rope_theta = float(getattr(hf_config, "rope_theta", 100000.0))
        rms_eps = float(getattr(hf_config, "rms_norm_eps", 1e-5))
        bos_id = getattr(hf_config, "bos_token_id", 0)
        eos_id = getattr(hf_config, "eos_token_id", 0)
        if isinstance(eos_id, list) and eos_id:
            eos_id = eos_id[0]
        attn_type = "MHA" if n_kv_heads == n_heads else ("MQA" if n_kv_heads == 1 else "GQA")
        return cls(
            model_id=model_id,
            model_type=str(getattr(hf_config, "model_type", "llama")),
            n_layers=int(getattr(hf_config, "num_hidden_layers", 30)),
            hidden_size=hidden_size,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            intermediate_size=intermediate_size,
            activation_function="swiglu",
            vocab_size=int(getattr(hf_config, "vocab_size", 49152)),
            max_context=int(getattr(hf_config, "max_position_embeddings", 8192)),
            positional_encoding="rope",
            rope_theta=rope_theta,
            normalization="RMSNorm",
            rms_norm_eps=rms_eps,
            tie_word_embeddings=bool(getattr(hf_config, "tie_word_embeddings", True)),
            bos_token_id=int(bos_id if bos_id is not None else 0),
            eos_token_id=int(eos_id if eos_id is not None else 0),
            attention_type=attn_type,
            total_parameters=int(total_parameters),
            source=model_id,
        )

    def to_explainer_description(self) -> Dict[str, Any]:
        return {
            "family": "Modern Decoder · SmolLM2-135M (Pretrained)",
            "model_id": self.model_id,
            "n_layers": self.n_layers,
            "d_model": self.hidden_size,
            "d_h": self.head_dim,
            "d_ff": self.intermediate_size,
            "vocab_size": self.vocab_size,
            "max_seq_len": self.max_context,
            "norm_type": f"RMSNorm (eps={self.rms_norm_eps:g})",
            "pos_encoding": f"RoPE (θ={int(self.rope_theta):,})",
            "position_is_additive": False,
            "ffn_kind": "swiglu",
            "attention_kind": self.attention_type.lower(),
            "n_heads": self.n_heads,
            "n_kv_heads": self.n_kv_heads,
            "local_conv": False,
            "qk_norm": False,
            "tied_embeddings": self.tie_word_embeddings,
            "bos_token_id": self.bos_token_id,
            "eos_token_id": self.eos_token_id,
            "total_parameters": self.total_parameters,
            "block_types": [
                f"LlamaDecoderLayer (RMSNorm · GQA {self.n_heads}Q/{self.n_kv_heads}KV · RoPE · SwiGLU)"
            ]
            * self.n_layers,
        }

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
