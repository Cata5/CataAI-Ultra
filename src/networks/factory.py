"""
src/networks/factory.py
Model Factory and Generic Modular Network for Network Studio.
Dynamically instantiates neural networks across multiple families:
Decoder-only Transformers, Encoder-only, MLPs, CNNs, and Hybrids.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .components import (
    CausalDepthwiseConv1d,
    GenericTransformerBlock,
    LearnedPositionalEmbedding,
    RMSNorm,
    SinusoidalPositionalEncoding,
    get_activation_fn,
    get_norm_layer,
)

logger = logging.getLogger(__name__)


class CnnBlock(nn.Module):
    """1D Convolutional Block maintaining [Batch, Seq, Channels] dimension."""

    def __init__(self, dim: int, kernel_size: int = 3, act: str = "gelu", norm_type: str = "rmsnorm") -> None:
        super().__init__()
        self.conv = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2)
        self.act = get_activation_fn(act)
        self.norm = get_norm_layer(norm_type, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x is [B, S, D] -> transpose to [B, D, S] for Conv1d then back to [B, S, D]
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        return self.norm(self.act(h))


def _normalized_contract(contract: str) -> str:
    return "".join(str(contract).split()).lower()


def _build_catalog_backbone_block(
    component_id: str,
    d_model: int,
    component_config: Optional[Dict[str, Any]] = None,
    defaults: Optional[Dict[str, Any]] = None,
) -> nn.Module:
    """Build a sequence-preserving registry component as a backbone block.

    Used when a saved `layers_config` entry names a catalog component, either
    written by hand or derived from a wired Studio canvas by
    ``NetworkRegistry.save_network``. Existing homogeneous and heterogeneous
    configurations are untouched.
    """
    from .component_catalog import build_component, get_component

    entry = get_component(component_id)
    if not entry.get("available", True):
        raise ValueError(f"Catalog component '{component_id}' is not available in this build.")
    if (
        _normalized_contract(entry["input_contract"]) != "[b,s,d]"
        or _normalized_contract(entry["output_contract"]) != "[b,s,d]"
    ):
        raise ValueError(
            f"Catalog component '{component_id}' cannot be used as a backbone block: "
            f"contract is {entry['input_contract']} -> {entry['output_contract']}, "
            "but a backbone block must map [B, S, D] -> [B, S, D]."
        )

    resolved = dict(component_config or {})
    schema_keys = {field["key"] for field in entry["config_schema"]}
    # The estimator fills these widths from the layer spec / network config before
    # instantiating a component to count its parameters. Filling them here with the
    # same values is what keeps "estimated parameters" equal to "built parameters".
    for key, value in (defaults or {}).items():
        if value is not None and key in schema_keys and key not in resolved:
            resolved[key] = int(value)
    if "d_model" in schema_keys:
        configured = int(resolved.get("d_model", d_model))
        if configured != d_model:
            raise ValueError(
                f"Catalog component '{component_id}' was configured for d_model={configured}, "
                f"but layer width is {d_model}."
            )
        resolved["d_model"] = d_model
    return build_component(component_id, resolved)


def composed_stages_for(layer_spec: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
    """Returns the ordered stage list of a layer spec, or None when not composed.

    A block node with attached stages runs those stages first and then its own
    component (when it names one), so nothing on the canvas is silently ignored.
    """
    stages = layer_spec.get("components") if isinstance(layer_spec, dict) else None
    if not stages:
        return None
    ordered: List[Dict[str, Any]] = [
        {"id": str(stage.get("id") or stage.get("component_id")), "config": dict(stage.get("config") or {})}
        for stage in stages
        if isinstance(stage, dict) and (stage.get("id") or stage.get("component_id"))
    ]
    component_id = layer_spec.get("component_id")
    if component_id:
        ordered.append(
            {
                "id": str(component_id),
                "config": dict(layer_spec.get("component_config") or {}),
            }
        )
    return ordered or None


def _build_composed_backbone_block(
    stages: Any,
    d_model: int,
    *,
    d_ff: Optional[int] = None,
    n_heads: Optional[int] = None,
    max_seq_len: Optional[int] = None,
    residual: bool = False,
    residual_scale: float = 1.0,
) -> nn.Module:
    """Builds an ordered chain of catalog primitives into one backbone block.

    This is what makes the layer half of the Block Library executable: without
    it a primitive could be inspected and dragged but never trained.
    """
    from .component_catalog import build_composed_block

    return build_composed_block(
        stages,
        d_model=d_model,
        d_ff=d_ff,
        max_seq_len=max_seq_len,
        n_heads=n_heads,
        residual=residual,
        residual_scale=residual_scale,
    )


class GenericModularNetwork(nn.Module):
    """
    General-purpose neural network implementation instantiated from modular architecture JSON.
    Supports Causal LM, Masked LM, Classification, and Sequence Regression tasks.
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__()
        self.config = config
        self.family = config.get("architecture_family", "decoder_only").lower()
        self.supported_tasks = config.get("supported_tasks", ["causal_lm"])

        self.vocab_size = int(config.get("vocab_size", 12288))
        self.d_model = int(config.get("d_model", 512))
        self.n_layers = int(config.get("n_layers", 8))
        self.max_seq_len = int(config.get("max_seq_len", 1024))
        self.tie_word_embeddings = bool(
            config.get("tie_word_embeddings", config.get("tied_embeddings", True))
        )
        self.pos_encoding = config.get("pos_encoding", "rope").lower()
        self.norm_type = config.get("norm_type", "rmsnorm")

        # 1. Input Stage
        if self.family in ("decoder_only", "encoder_only", "encoder_decoder", "hybrid"):
            self.embed_tokens = nn.Embedding(self.vocab_size, self.d_model)
            if self.pos_encoding == "learned":
                self.pos_emb = LearnedPositionalEmbedding(self.max_seq_len, self.d_model)
            elif self.pos_encoding == "sinusoidal":
                self.pos_emb = SinusoidalPositionalEncoding(self.d_model, self.max_seq_len)
            else:
                self.pos_emb = None
        elif self.family in ("mlp", "cnn"):
            in_dim = int(config.get("input_dim", 64))
            self.input_proj = nn.Linear(in_dim, self.d_model)
            self.embed_tokens = None
            self.pos_emb = None
        else:
            self.embed_tokens = nn.Embedding(self.vocab_size, self.d_model)
            self.pos_emb = None

        # 2. Backbone Blocks (Heterogeneous or Uniform)
        layers_cfg = config.get("layers_config", [])
        self.blocks = nn.ModuleList()

        residual_scale = float(config.get("residual_scale", 1.0))
        if config.get("scale_residual_with_layers", False):
            residual_scale = 1.0 / math.sqrt(2.0 * self.n_layers)

        for l_idx in range(self.n_layers):
            # Check for per-layer override (heterogeneous layer support)
            layer_spec = layers_cfg[l_idx] if l_idx < len(layers_cfg) else {}

            b_dim = int(layer_spec.get("d_model", self.d_model))
            b_nq = int(layer_spec.get("n_q", config.get("n_q", 8)))
            b_nkv = int(layer_spec.get("n_kv", config.get("n_kv", 2)))
            b_dff = int(layer_spec.get("d_ff", config.get("d_ff", 1280)))
            b_act = layer_spec.get("activation", config.get("activation", "swiglu"))
            b_has_conv = bool(layer_spec.get("use_local_conv", config.get("use_local_conv", False)))
            b_qk_norm = bool(layer_spec.get("qk_norm", config.get("qk_norm", False)))
            b_use_rope = (self.pos_encoding == "rope")

            custom_mod_name = layer_spec.get("custom_module")
            catalog_component_id = layer_spec.get("component_id")
            if custom_mod_name:
                from .custom_loader import CustomModuleRegistry
                custom_cls = CustomModuleRegistry().get_module(custom_mod_name)
                if custom_cls is not None:
                    custom_params = layer_spec.get("custom_params", {})
                    block = custom_cls(dim=b_dim, **custom_params)
                else:
                    logger.warning("Custom module '%s' requested but not registered.", custom_mod_name)
                    block = CnnBlock(dim=b_dim, kernel_size=3, act=b_act, norm_type=self.norm_type)
            elif layer_spec.get("components"):
                # A block may scale its own residual; otherwise it inherits the
                # network default so depth scaling still applies.
                block_residual_scale = residual_scale
                layer_residual_scale = layer_spec.get("residual_scale")
                if layer_residual_scale is not None:
                    try:
                        block_residual_scale = float(layer_residual_scale)
                    except (TypeError, ValueError):
                        block_residual_scale = residual_scale
                block = _build_composed_backbone_block(
                    composed_stages_for(layer_spec) or [],
                    b_dim,
                    d_ff=b_dff,
                    n_heads=b_nq,
                    max_seq_len=self.max_seq_len,
                    residual=bool(layer_spec.get("residual", False)),
                    residual_scale=block_residual_scale,
                )
            elif catalog_component_id:
                merged_component_config = dict(layer_spec.get("component_config") or {})
                if not merged_component_config.get("d_model"):
                    merged_component_config["d_model"] = b_dim
                block = _build_catalog_backbone_block(
                    str(catalog_component_id),
                    b_dim,
                    merged_component_config,
                    defaults={
                        "d_ff": b_dff,
                        "n_q": b_nq,
                        "n_kv": b_nkv,
                        "max_seq_len": self.max_seq_len,
                    },
                )
            elif self.family == "mlp":
                # MLP stack
                block = nn.Sequential(
                    nn.Linear(b_dim, b_dff),
                    get_activation_fn(b_act),
                    nn.Linear(b_dff, b_dim),
                    get_norm_layer(self.norm_type, b_dim),
                )
            elif self.family == "cnn":
                k_size = int(layer_spec.get("kernel_size", 3))
                block = CnnBlock(dim=b_dim, kernel_size=k_size, act=b_act, norm_type=self.norm_type)
            else:
                # Transformer Block
                block = GenericTransformerBlock(
                    d_model=b_dim,
                    n_q=b_nq,
                    n_kv=b_nkv,
                    d_ff=b_dff,
                    norm_type=self.norm_type,
                    activation=b_act,
                    pre_norm=bool(config.get("pre_norm", True)),
                    residual_scale=residual_scale,
                    use_local_conv=b_has_conv,
                    conv_kernel_size=int(
                        layer_spec.get("conv_kernel_size", config.get("conv_kernel_size", 4))
                    ),
                    qk_norm=b_qk_norm,
                    bias=bool(layer_spec.get("bias", config.get("bias", False))),
                    use_rope=b_use_rope,
                    max_seq_len=self.max_seq_len,
                    causal=(self.family != "encoder_only"),
                )

            self.blocks.append(block)

        # 3. Final Normalization
        self.final_norm = get_norm_layer(self.norm_type, self.d_model)

        # 4. Output Head
        head_spec = config.get("output_head", {"type": "lm_head"})
        head_type = head_spec.get("type", "lm_head").lower()

        if head_type == "lm_head":
            self.lm_head = nn.Linear(self.d_model, self.vocab_size, bias=False)
            if self.tie_word_embeddings and self.embed_tokens is not None:
                self.lm_head.weight = self.embed_tokens.weight
        elif head_type == "classifier":
            num_classes = int(head_spec.get("num_classes", 2))
            self.classifier = nn.Linear(self.d_model, num_classes)
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(self.d_model, self.vocab_size, bias=False)

        # 5. Weight initialisation
        # Without this the network starts at a pathological loss (CE ~ 59 instead
        # of ~ln(vocab)) because nn.Linear/nn.Embedding keep PyTorch's default
        # uniform/Kaiming draws. Mirrors CausalLM._init_weights so that a canvas
        # model and an equivalent CausalLM start from comparable statistics.
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """Initialise parameters with the same scheme as CausalLM.

        * Linear/Embedding/Conv: truncated normal, std = config initializer_range (0.02).
        * Residual output projections (o_proj / out_proj / down_proj) are scaled by
          1 / sqrt(2 * n_layers) for training stability.
        * Normalisation layers: weight = 1, bias = 0.
        * Recurrent cells keep PyTorch's own initialisation.
        """
        std = float(self.config.get("initializer_range", 0.02))
        n_layers = max(1, int(self.n_layers))
        residual_std = std / math.sqrt(2.0 * n_layers)
        for name, module in self.named_modules():
            if isinstance(module, nn.RNNBase):
                continue
            if isinstance(module, nn.Linear):
                layer_std = residual_std if name.endswith(("o_proj", "out_proj", "down_proj")) else std
                nn.init.trunc_normal_(
                    module.weight, mean=0.0, std=layer_std, a=-2 * layer_std, b=2 * layer_std
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.trunc_normal_(module.weight, mean=0.0, std=std, a=-2 * std, b=2 * std)
                if module.padding_idx is not None:
                    with torch.no_grad():
                        module.weight[module.padding_idx].zero_()
            elif isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                nn.init.trunc_normal_(module.weight, mean=0.0, std=std, a=-2 * std, b=2 * std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif (
                "norm" in type(module).__name__.lower()
                and getattr(module, "weight", None) is not None
                and isinstance(module.weight, nn.Parameter)
                and module.weight.ndim == 1
            ):
                nn.init.ones_(module.weight)
                if getattr(module, "bias", None) is not None:
                    nn.init.zeros_(module.bias)

    def get_num_params(self, non_embedding: bool = False) -> int:
        """Returns total parameter count, optionally omitting token embeddings."""
        if non_embedding and self.embed_tokens is not None:
            emb_params = sum(p.numel() for p in self.embed_tokens.parameters())
            total = sum(p.numel() for p in self.parameters())
            return total - emb_params
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        input_ids_or_features: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        cu_seqlens: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        x = input_ids_or_features
        if x.dtype in (torch.int64, torch.int32) and self.embed_tokens is None:
            raise TypeError(
                "This network consumes dense feature vectors, not token ids: it has no token "
                "embedding. Pass a float tensor of shape [batch, seq, d_model] (or "
                "[batch, input_dim]) instead of integer ids."
            )

        # Token embedding / input projection
        if self.embed_tokens is not None and x.dtype in (torch.int64, torch.int32):
            h = self.embed_tokens(x)
            if self.pos_emb is not None:
                h = self.pos_emb(h)
        elif hasattr(self, "input_proj") and self.input_proj is not None:
            h = self.input_proj(x)
        else:
            h = x

        # Backbone pass
        use_ckpt = bool(self.training and self.config.get("gradient_checkpointing", False))
        for block in self.blocks:
            if use_ckpt:
                h = torch.utils.checkpoint.checkpoint(block, h, use_reentrant=False)
            else:
                h = block(h)

        h = self.final_norm(h)

        # Output projection
        if hasattr(self, "classifier") and self.classifier is not None:
            # Classification pooling (mean over sequence or first token)
            pooled = h.mean(dim=1) if h.dim() == 3 else h
            logits = self.classifier(pooled)
            if labels is not None:
                loss = F.cross_entropy(logits, labels)
                return logits, loss
            return logits

        logits = self.lm_head(h)
        if labels is not None:
            # Standard shifted cross-entropy for next-token prediction
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(shift_logits.view(-1, self.vocab_size), shift_labels.view(-1))
            return logits, loss

        return logits


class ModelFactory:
    """Instantiates and registers models for Network Studio."""

    @staticmethod
    def create(config: Dict[str, Any]) -> nn.Module:
        """Resolves configuration and builds instantiated PyTorch model."""
        config = dict(config)
        family_raw = str(
            config.get("architecture_family")
            or config.get("architecture_type")
            or "decoder_only"
        ).lower()
        if "hybrid" in family_raw:
            family = "hybrid"
        elif "encoder_decoder" in family_raw:
            family = "encoder_decoder"
        elif "encoder" in family_raw:
            family = "encoder_only"
        elif family_raw in ("mlp", "cnn"):
            family = family_raw
        else:
            family = "decoder_only"
        config["architecture_family"] = family
        if config.get("use_local_conv") is None:
            config["use_local_conv"] = (
                family == "hybrid"
                or "hybrid" in str(config.get("architecture_type") or "").lower()
            )
        # The standard causal-LM implementation is used whenever the selected
        # architecture asks for the residual depthwise-convolution stack.
        head_spec = config.get("output_head") or {"type": "lm_head"}
        head_type = str(head_spec.get("type", "lm_head")).lower()
        if family in ("mlp", "cnn") and head_type in ("lm_head", "language_model", "causal_lm"):
            raise ValueError(
                f"architecture_family {family!r} builds a feature network from dense inputs and "
                f"cannot produce language-model logits over token ids (output_head is {head_type!r}). "
                "Choose a decoder_only/encoder_only/encoder_decoder architecture for token tasks, "
                "or select the classifier/regression head for an mlp/cnn network."
            )
        if (
            family in ("decoder_only", "hybrid")
            and bool(config.get("use_local_conv"))
            and not config.get("layers_config")
            and head_type == "lm_head"
        ):
            from ..model.architecture import ModelConfig, CausalLM
            m_cfg = ModelConfig(
                vocab_size=int(config.get("vocab_size", 12288)),
                d_model=int(config.get("d_model", 512)),
                n_layers=int(config.get("n_layers", 16)),
                n_q=int(config.get("n_q", 8)),
                n_kv=int(config.get("n_kv", 2)),
                d_h=int(config.get("d_h", 64)),
                d_ff=int(config.get("d_ff", 1280)),
                kernel_size=int(config.get("conv_kernel_size", 4)),
                max_seq_len=int(config.get("max_seq_len", 2048)),
                tie_word_embeddings=bool(
                    config.get("tie_word_embeddings", config.get("tied_embeddings", True))
                ),
            )
            return CausalLM(m_cfg)

        # Sanity check required dimensions
        if "d_model" not in config:
            config["d_model"] = 512
        if "n_layers" not in config:
            config["n_layers"] = 8

        model = GenericModularNetwork(config)
        logger.info(
            "ModelFactory created %s model with %d parameters (%s)",
            config.get("name", "CustomNetwork"),
            model.get_num_params(),
            config.get("architecture_family", "decoder_only"),
        )
        return model
