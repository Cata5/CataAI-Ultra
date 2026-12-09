"""Dedicated GPT-2 Small configuration, verified against the official Hugging Face checkpoint."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict

DEFAULT_MODEL_ID = "openai-community/gpt2"


@dataclass(frozen=True)
class Gpt2Config:
    """Exact architectural parameters for OpenAI GPT-2 Small (124M)."""

    model_id: str = DEFAULT_MODEL_ID
    model_type: str = "gpt2"
    n_layers: int = 12
    hidden_size: int = 768
    n_heads: int = 12
    n_kv_heads: int = 12
    head_dim: int = 64
    intermediate_size: int = 3072
    activation_function: str = "gelu_new"
    vocab_size: int = 50257
    max_context: int = 1024
    positional_encoding: str = "learned_absolute"
    normalization: str = "LayerNorm"
    layer_norm_epsilon: float = 1e-5
    embd_pdrop: float = 0.1
    attn_pdrop: float = 0.1
    resid_pdrop: float = 0.1
    tie_word_embeddings: bool = True
    bos_token_id: int = 50256
    eos_token_id: int = 50256
    attention_type: str = "MHA"
    total_parameters: int = 124_439_808
    source: str = "openai-community/gpt2"

    @classmethod
    def from_hf_config(cls, hf_config: Any, model_id: str = DEFAULT_MODEL_ID, total_parameters: int = 124_439_808) -> "Gpt2Config":
        """Build and validate Gpt2Config from a loaded Hugging Face GPT2Config."""
        n_embd = int(getattr(hf_config, "n_embd", 768))
        n_head = int(getattr(hf_config, "n_head", 12))
        n_inner = getattr(hf_config, "n_inner", None)
        intermediate_size = int(n_inner) if n_inner is not None else 4 * n_embd
        head_dim = n_embd // n_head
        return cls(
            model_id=model_id,
            model_type=str(getattr(hf_config, "model_type", "gpt2")),
            n_layers=int(getattr(hf_config, "n_layer", 12)),
            hidden_size=n_embd,
            n_heads=n_head,
            n_kv_heads=n_head,
            head_dim=head_dim,
            intermediate_size=intermediate_size,
            activation_function=str(getattr(hf_config, "activation_function", "gelu_new")),
            vocab_size=int(getattr(hf_config, "vocab_size", 50257)),
            max_context=int(getattr(hf_config, "n_positions", getattr(hf_config, "n_ctx", 1024))),
            positional_encoding="learned_absolute",
            normalization="LayerNorm",
            layer_norm_epsilon=float(getattr(hf_config, "layer_norm_epsilon", 1e-5)),
            embd_pdrop=float(getattr(hf_config, "embd_pdrop", 0.1)),
            attn_pdrop=float(getattr(hf_config, "attn_pdrop", 0.1)),
            resid_pdrop=float(getattr(hf_config, "resid_pdrop", 0.1)),
            tie_word_embeddings=bool(getattr(hf_config, "tie_word_embeddings", True)),
            bos_token_id=int(getattr(hf_config, "bos_token_id", 50256)),
            eos_token_id=int(getattr(hf_config, "eos_token_id", 50256)),
            attention_type="MHA",
            total_parameters=int(total_parameters),
            source=model_id,
        )

    def validate(self) -> None:
        """Verify that the loaded config matches GPT-2 Small."""
        checks = {
            "model_type": (self.model_type, "gpt2"),
            "n_layers": (self.n_layers, 12),
            "hidden_size": (self.hidden_size, 768),
            "n_heads": (self.n_heads, 12),
            "n_kv_heads": (self.n_kv_heads, 12),
            "head_dim": (self.head_dim, 64),
            "intermediate_size": (self.intermediate_size, 3072),
            "vocab_size": (self.vocab_size, 50257),
            "max_context": (self.max_context, 1024),
            "bos_token_id": (self.bos_token_id, 50256),
            "eos_token_id": (self.eos_token_id, 50256),
            "tie_word_embeddings": (self.tie_word_embeddings, True),
        }
        mismatches = [f"{k}={actual!r} (expected {expected!r})" for k, (actual, expected) in checks.items() if actual != expected]
        if mismatches:
            raise ValueError("Checkpoint configuration does not match GPT-2 Small: " + ", ".join(mismatches))

    def to_explainer_description(self) -> Dict[str, Any]:
        """Format configuration for the Academy frontend contract."""
        return {
            "family": "GPT-2 Small (Pretrained)",
            "model_id": self.model_id,
            "n_layers": self.n_layers,
            "d_model": self.hidden_size,
            "d_h": self.head_dim,
            "d_ff": self.intermediate_size,
            "vocab_size": self.vocab_size,
            "max_seq_len": self.max_context,
            "norm_type": f"LayerNorm (eps={self.layer_norm_epsilon:g})",
            "pos_encoding": "Learned absolute embeddings",
            "position_is_additive": True,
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
            "block_types": [f"GPT2Block (Pre-LN · MHA · {self.activation_function})"] * self.n_layers,
        }

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
