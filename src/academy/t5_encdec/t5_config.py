"""Dedicated Encoder-Decoder (google/flan-t5-small) configuration for Academy Lesson 3."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict

DEFAULT_T5_MODEL_ID = "google/flan-t5-small"


@dataclass(frozen=True)
class T5EncDecConfig:
    """Architectural parameters for pretrained Flan-T5-Small (77M Encoder-Decoder)."""

    model_id: str = DEFAULT_T5_MODEL_ID
    model_type: str = "t5"
    n_layers: int = 6
    hidden_size: int = 512
    n_heads: int = 8
    n_kv_heads: int = 8
    head_dim: int = 64
    intermediate_size: int = 1024
    activation_function: str = "geglu"
    vocab_size: int = 32128
    max_context: int = 512
    positional_encoding: str = "relative_bias"
    normalization: str = "RMSNorm (T5)"
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = True
    bos_token_id: int = 0
    eos_token_id: int = 1
    attention_type: str = "Cross-Attention + Bidirectional MHA"
    total_parameters: int = 76_961_152
    source: str = DEFAULT_T5_MODEL_ID

    @classmethod
    def from_hf_config(
        cls,
        hf_config: Any,
        model_id: str = DEFAULT_T5_MODEL_ID,
        total_parameters: int = 76_961_152,
    ) -> "T5EncDecConfig":
        d_model = int(getattr(hf_config, "d_model", 512))
        n_heads = int(getattr(hf_config, "num_heads", 8))
        d_kv = int(getattr(hf_config, "d_kv", 64))
        d_ff = int(getattr(hf_config, "d_ff", 1024))
        n_layers = int(getattr(hf_config, "num_layers", 6))
        vocab_size = int(getattr(hf_config, "vocab_size", 32128))
        eos_id = int(getattr(hf_config, "eos_token_id", 1) or 1)
        pad_id = int(getattr(hf_config, "decoder_start_token_id", getattr(hf_config, "pad_token_id", 0)) or 0)
        is_gated = bool(getattr(hf_config, "is_gated_act", True))
        return cls(
            model_id=model_id,
            model_type=str(getattr(hf_config, "model_type", "t5")),
            n_layers=n_layers,
            hidden_size=d_model,
            n_heads=n_heads,
            n_kv_heads=n_heads,
            head_dim=d_kv,
            intermediate_size=d_ff,
            activation_function="geglu" if is_gated else "relu",
            vocab_size=vocab_size,
            max_context=int(getattr(hf_config, "n_positions", 512)),
            positional_encoding="relative_bias",
            normalization="RMSNorm (T5)",
            rms_norm_eps=float(getattr(hf_config, "layer_norm_epsilon", 1e-6)),
            tie_word_embeddings=bool(getattr(hf_config, "tie_word_embeddings", True)),
            bos_token_id=pad_id,
            eos_token_id=eos_id,
            attention_type="Cross-Attention + Bidirectional MHA",
            total_parameters=int(total_parameters),
            source=model_id,
        )

    def to_explainer_description(self) -> Dict[str, Any]:
        return {
            "family": "Encoder-Decoder · Flan-T5-Small (Pretrained 77M)",
            "model_id": self.model_id,
            "n_layers": self.n_layers,
            "d_model": self.hidden_size,
            "d_h": self.head_dim,
            "d_ff": self.intermediate_size,
            "vocab_size": self.vocab_size,
            "max_seq_len": self.max_context,
            "norm_type": f"T5 RMSNorm (eps={self.rms_norm_eps:g})",
            "pos_encoding": "Relative position bias (bucketed)",
            "position_is_additive": False,
            "ffn_kind": self.activation_function,
            "attention_kind": "mha",
            "n_heads": self.n_heads,
            "n_kv_heads": self.n_kv_heads,
            "local_conv": False,
            "qk_norm": False,
            "tied_embeddings": self.tie_word_embeddings,
            "bos_token_id": self.bos_token_id,
            "eos_token_id": self.eos_token_id,
            "total_parameters": self.total_parameters,
            "block_types": [
                f"T5Block (Enc Bidir + Dec Causal + Cross-Attn · {self.activation_function.upper()})"
            ]
            * self.n_layers,
        }

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
