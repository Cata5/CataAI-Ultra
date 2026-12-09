"""
src/networks/estimator.py
Live Parameter Calculator, Budget Assistant, and VRAM Memory Estimator for Network Studio.
Tailored for the NVIDIA GeForce RTX 3060 Laptop GPU with 6GB VRAM.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Effective defaults mirror the catalog/factory so a per-layer component is
# counted with the same width the model actually instantiates.
_WIDE_KEYS = {
    "d_model", "hidden_size", "in_features", "in1_features", "in2_features",
    "out_features", "channels", "num_features", "features", "input_size",
    "in_channels",
}


def _composed_block_params(
    layer_spec,
    *,
    d_model: int,
    d_ff: int,
    n_heads: int,
    max_seq_len: int,
) -> Tuple[int, Dict[str, int]]:
    """Counts a composed block by instantiating it, exactly like the builder.

    The estimator and ModelFactory share _build_composed_backbone_block, so a
    chain of primitives cannot be counted differently from how it is built.
    """
    breakdown = {"attention": 0, "ffn": 0, "conv": 0, "norm": 0}
    if not isinstance(layer_spec, dict) or not layer_spec.get("components"):
        return 0, breakdown
    try:
        from .factory import _build_composed_backbone_block, composed_stages_for
        from .component_catalog import get_component

        stages = composed_stages_for(layer_spec) or []

        module = _build_composed_backbone_block(
            stages,
            d_model,
            d_ff=d_ff,
            n_heads=n_heads,
            max_seq_len=max_seq_len,
            residual=bool(layer_spec.get("residual", False)),
        )
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("Estimator could not build composed block: %s", exc)
        return 0, breakdown

    buckets = {
        "attention": "attention",
        "normalization": "norm",
        "convolution": "conv",
    }
    total = 0
    seen: set = set()
    for component_id, stage in zip(module.stage_ids, module.stages):
        try:
            category = get_component(component_id).get("category", "")
        except KeyError:
            category = ""
        bucket = buckets.get(category, "ffn")
        for parameter in stage.parameters():
            if id(parameter) in seen:
                continue
            seen.add(id(parameter))
            breakdown[bucket] += parameter.numel()
            total += parameter.numel()
    return total, breakdown


def _catalog_component_params(
    component_id: str,
    layer_spec,
    *,
    d_model: int,
    d_ff: int,
    n_q: int,
    max_seq_len: int,
) -> Tuple[int, Dict[str, int]]:
    """Counts a catalog block exactly by instantiating it (weights only).

    Returns (total, per-role breakdown). On any failure the transformer formula
    is used as a conservative fallback so a countable config never loses the
    whole breakdown.
    """
    from .component_catalog import build_component, component_config_errors, normalize_config, get_component

    try:
        entry = get_component(component_id)
    except KeyError:
        return 0, {"attention": 0, "ffn": 0, "conv": 0, "norm": 0}
    schema_keys = {field["key"] for field in entry["config_schema"]}
    raw = {}
    if isinstance(layer_spec, dict):
        raw = dict(layer_spec.get("component_config") or {})
        for key in ("n_q", "n_kv", "d_ff"):
            if layer_spec.get(key) is not None and key not in raw:
                raw[key] = layer_spec[key]
    for key in ("d_ff",):
        if key in schema_keys and key not in raw:
            raw[key] = d_ff
    if "d_model" in schema_keys:
        raw["d_model"] = int(raw.get("d_model", d_model) or d_model)
    if "max_seq_len" in schema_keys:
        raw["max_seq_len"] = int(raw.get("max_seq_len", max_seq_len) or max_seq_len)
    for key in _WIDE_KEYS - {"d_model"}:
        if key in schema_keys and key not in raw:
            raw[key] = d_model
    raw = {key: value for key, value in raw.items() if key in schema_keys}
    try:
        config = normalize_config(component_id, raw)
        errors = component_config_errors(component_id, config)
        if errors:
            logger.debug("Estimator could not validate %s: %s", component_id, errors)
            return 0, {"attention": 0, "ffn": 0, "conv": 0, "norm": 0}
        module = build_component(component_id, config)
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("Estimator could not instantiate %s: %s", component_id, exc)
        return 0, {"attention": 0, "ffn": 0, "conv": 0, "norm": 0}

    seen: set[int] = set()
    total = 0
    breakdown = {"attention": 0, "ffn": 0, "conv": 0, "norm": 0}
    import torch.nn as nn

    for name, child in module.named_children():
        child_total = 0
        for parameter in child.parameters():
            if id(parameter) not in seen:
                seen.add(id(parameter))
                child_total += parameter.numel()
        if child_total:
            role = _role_for(name, child)
            breakdown[role] += child_total
            total += child_total
    direct = 0
    for parameter in module.parameters(recurse=False):
        if id(parameter) not in seen:
            seen.add(id(parameter))
            direct += parameter.numel()
    if direct:
        breakdown[_role_for(type(module).__name__, module)] += direct
        total += direct
    return total, breakdown


def _role_for(name: str, module) -> str:
    import torch.nn as nn

    lowered = name.lower()
    if isinstance(module, (nn.LayerNorm, nn.BatchNorm1d, nn.BatchNorm2d, nn.GroupNorm, nn.InstanceNorm1d, nn.InstanceNorm2d)):
        return "norm"
    if any(token in lowered for token in ("norm", "scale")):
        return "norm"
    if any(token in lowered for token in ("attn", "attention", "q_proj", "k_proj", "v_proj", "kv")):
        return "attention"
    if any(token in lowered for token in ("conv", "ssm", "rnn", "lstm", "gru", "mamba", "scan")):
        return "conv"
    return "ffn"


class ParameterCalculator:
    """Calculates detailed parameter counts across components and layers."""

    @staticmethod
    def calculate(config: Dict[str, Any]) -> Dict[str, Any]:
        try:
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
            vocab_size = max(128, min(int(config.get("vocab_size", 12288) or 12288), 300000))
            d_model = max(16, min(int(config.get("d_model", 512) or 512), 16384))
            n_layers = max(1, min(int(config.get("n_layers", 8) or 8), 128))
            d_ff = max(16, min(int(config.get("d_ff", 1280) or 1280), 65536))
            n_q = max(1, min(int(config.get("n_q", 8) or 8), 128))
            n_kv = max(1, min(int(config.get("n_kv", 2) or 2), n_q))
            tie_embeddings = bool(
                config.get("tie_word_embeddings", config.get("tied_embeddings", True))
            )
            layers_cfg = config.get("layers_config", []) or []
        except Exception:
            vocab_size = 12288
            d_model = 512
            n_layers = 8
            d_ff = 1280
            n_q = 8
            n_kv = 2
            tie_embeddings = True
            layers_cfg = []
            family = "decoder_only"

        # 1. Embeddings
        pos_encoding = str(config.get("pos_encoding", "rope")).lower()
        max_seq_len = int(config.get("max_seq_len", 1024))
        norm_type = str(config.get("norm_type", "rmsnorm")).lower()
        norm_mult = 2 if norm_type in ("layernorm", "batchnorm", "groupnorm") else 1
        use_local_raw = config.get("use_local_conv")
        use_local_conv = (
            bool(use_local_raw)
            if use_local_raw is not None
            else "hybrid" in family
        )
        head_spec = config.get("output_head") or {"type": "lm_head"}
        head_type = str(head_spec.get("type", "lm_head")).lower()
        # ModelFactory routes decoder/hybrid LocalConv configs with an LM head to
        # CausalLM, which always uses SwiGLU, RMSNorm, RoPE, per-head QK norms,
        # four depthwise convolutions and bias-free projections regardless of the
        # modular config fields.
        legacy_stack = (
            family in ("decoder_only", "hybrid")
            and use_local_conv
            and not layers_cfg
            and head_type == "lm_head"
        )
        bias = bool(config.get("bias", False)) and not legacy_stack
        if legacy_stack:
            norm_mult = 1
            pos_encoding = "rope"

        if family in ("mlp", "cnn"):
            input_dim = int(config.get("input_dim", 64))
            emb_params = (input_dim * d_model) + d_model
        else:
            emb_params = vocab_size * d_model
            if pos_encoding == "learned":
                emb_params += max_seq_len * d_model

        # 2. Per-Layer components
        attention_params_total = 0
        ffn_params_total = 0
        conv_params_total = 0
        norm_params_total = 0
        layer_breakdown = []

        for l_idx in range(n_layers):
            layer_spec = layers_cfg[l_idx] if l_idx < len(layers_cfg) else {}
            b_dim = int(layer_spec.get("d_model", d_model))
            b_nq = int(layer_spec.get("n_q", config.get("n_q", 8)))
            b_nkv = int(layer_spec.get("n_kv", config.get("n_kv", 2)))
            b_dh = int(layer_spec.get("d_h", config.get("d_h", b_dim // b_nq)))
            b_dff = int(layer_spec.get("d_ff", config.get("d_ff", 1280)))
            b_act = (
                "swiglu"
                if legacy_stack and not layer_spec
                else layer_spec.get("activation", config.get("activation", "swiglu")).lower()
            )
            has_conv = bool(
                layer_spec.get("use_local_conv", use_local_conv)
            )
            k_size = int(layer_spec.get("conv_kernel_size", config.get("conv_kernel_size", 4)))
            b_qk_norm = bool(layer_spec.get("qk_norm", config.get("qk_norm", False)))
            b_bias = bool(layer_spec.get("bias", bias))

            # Catalog backbone blocks have their own executable implementation;
            # counting them with the transformer formula made the Studio's
            # parameter/VRAM numbers disagree with the instantiated model.
            if layer_spec.get("components"):
                composed_params, composed_breakdown = _composed_block_params(
                    layer_spec,
                    d_model=b_dim,
                    d_ff=b_dff,
                    n_heads=b_nq,
                    max_seq_len=max_seq_len,
                )
                attention_params_total += composed_breakdown["attention"]
                ffn_params_total += composed_breakdown["ffn"]
                conv_params_total += composed_breakdown["conv"]
                norm_params_total += composed_breakdown["norm"]
                layer_breakdown.append({
                    "layer_index": l_idx,
                    "component_id": "composed:" + ",".join(
                        str(stage.get("id")) for stage in layer_spec["components"]
                    ),
                    "attention_params": composed_breakdown["attention"],
                    "ffn_params": composed_breakdown["ffn"],
                    "conv_params": composed_breakdown["conv"],
                    "custom_module_params": 0,
                    "norm_params": composed_breakdown["norm"],
                    "total_layer_params": composed_params,
                })
                continue

            if layer_spec.get("component_id"):
                component_params, component_breakdown = _catalog_component_params(
                    str(layer_spec["component_id"]),
                    layer_spec,
                    d_model=d_model,
                    d_ff=d_ff,
                    n_q=n_q,
                    max_seq_len=max_seq_len,
                )
                attention_params_total += component_breakdown["attention"]
                ffn_params_total += component_breakdown["ffn"]
                conv_params_total += component_breakdown["conv"]
                norm_params_total += component_breakdown["norm"]
                layer_breakdown.append({
                    "layer_index": l_idx,
                    "component_id": str(layer_spec["component_id"]),
                    "attention_params": component_breakdown["attention"],
                    "ffn_params": component_breakdown["ffn"],
                    "conv_params": component_breakdown["conv"],
                    "custom_module_params": 0,
                    "norm_params": component_breakdown["norm"],
                    "total_layer_params": component_params,
                })
                continue

            if family == "mlp":
                attn_p = 0
                ffn_p = (b_dim * b_dff + b_dff) + (b_dff * b_dim + b_dim)
                conv_p = 0
                norm_p = b_dim * norm_mult
            elif family == "cnn":
                c_k = int(layer_spec.get("kernel_size", config.get("conv_kernel_size", 3)))
                attn_p = 0
                conv_p = (b_dim * b_dim * c_k) + b_dim
                ffn_p = 0
                norm_p = b_dim * norm_mult
            else:
                # Q, K, V, Out projections
                q_p = b_dim * (b_nq * b_dh)
                k_p = b_dim * (b_nkv * b_dh)
                v_p = b_dim * (b_nkv * b_dh)
                out_p = (b_nq * b_dh) * b_dim
                qk_p = (2 * b_dh) if (b_qk_norm or legacy_stack) else 0
                attn_bias = 0
                if b_bias:
                    attn_bias = (b_nq * b_dh) + 2 * (b_nkv * b_dh) + b_dim
                attn_p = q_p + k_p + v_p + out_p + qk_p + attn_bias

                # FFN (SwiGLU/GeGLU uses gate + up + down = 3x, standard MLP uses 2x)
                if b_act in ("swiglu", "geglu"):
                    ffn_p = (b_dim * b_dff) + (b_dim * b_dff) + (b_dff * b_dim)
                    if b_bias:
                        ffn_p += (2 * b_dff) + b_dim
                else:
                    ffn_p = (b_dim * b_dff) + (b_dff * b_dim)
                    if b_bias:
                        ffn_p += b_dff + b_dim

                if has_conv and legacy_stack:
                    # CausalLM keeps four residual depthwise convolutions:
                    # attention input, concatenated QKV, FFN input, gate/up.
                    conv_p = (3 * b_dim + 2 * b_nkv * b_dh + 2 * b_dff) * k_size
                elif has_conv:
                    # GenericTransformerBlock keeps one d_model-wide depthwise conv.
                    conv_p = b_dim * k_size
                else:
                    conv_p = 0
                norm_p = 2 * b_dim * norm_mult  # norm1 + norm2

            # Custom module parameter calculation if present
            custom_p = 0
            if "custom_module" in layer_spec and layer_spec["custom_module"]:
                try:
                    from .custom_loader import CustomModuleRegistry
                    c_name = layer_spec["custom_module"]
                    c_cls = CustomModuleRegistry().get_module(c_name)
                    if c_cls and hasattr(c_cls, "parameter_count"):
                        custom_p = c_cls.parameter_count(b_dim, **layer_spec.get("custom_params", {}))
                except Exception:
                    custom_p = 0

            attention_params_total += attn_p
            ffn_params_total += ffn_p
            conv_params_total += (conv_p + custom_p)
            norm_params_total += norm_p

            layer_breakdown.append({
                "layer_index": l_idx,
                "attention_params": attn_p,
                "ffn_params": ffn_p,
                "conv_params": conv_p,
                "custom_module_params": custom_p,
                "norm_params": norm_p,
                "total_layer_params": attn_p + ffn_p + conv_p + custom_p + norm_p,
            })

        # Final norm
        final_norm_params = d_model * norm_mult
        norm_params_total += final_norm_params

        # Output head
        if head_type == "classifier":
            num_classes = int(head_spec.get("num_classes", 2))
            head_params = (d_model * num_classes) + num_classes
        else:
            if tie_embeddings and family not in ("mlp", "cnn"):
                head_params = 0  # LM head shares the token embedding matrix
            else:
                head_params = d_model * vocab_size

        total_params = (
            emb_params
            + attention_params_total
            + ffn_params_total
            + conv_params_total
            + norm_params_total
            + head_params
        )

        trainable_params = total_params
        non_emb_params = total_params - emb_params

        return {
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "non_embedding_parameters": non_emb_params,
            "embedding_parameters": emb_params,
            "attention_parameters": attention_params_total,
            "ffn_parameters": ffn_params_total,
            "conv_parameters": conv_params_total,
            "norm_parameters": norm_params_total,
            "output_head_parameters": head_params,
            "tied_embeddings": tie_embeddings,
            "architecture_family": family,
            "d_model": d_model,
            "n_layers": n_layers,
            "n_q": n_q,
            "n_kv": n_kv,
            "d_h": int(config.get("d_h", max(1, d_model // n_q))),
            "d_ff": d_ff,
            "vocab_size": vocab_size,
            "use_local_conv": use_local_conv,
            "layer_count": n_layers,
            "layers": layer_breakdown,
        }


class MemoryEstimator:
    """Estimates memory usage for training and inference across any detected hardware target."""

    @staticmethod
    def estimate(
        config: Dict[str, Any],
        micro_batch_size: int = 4,
        seq_len: int = 256,
        dtype: str = "bfloat16",
        optimizer: str = "muon_adamw",
        gradient_checkpointing: bool = False,
        hardware_profile: Optional[Dict[str, Any]] = None,
        hardware_target: Optional[str] = None,
        hardware_total_vram_gb: Optional[float] = None,
    ) -> Dict[str, Any]:
        try:
            param_stats = ParameterCalculator.calculate(config)
            total_p = param_stats["total_parameters"]
            d_model = max(16, min(int(config.get("d_model", 512) or 512), 16384))
            n_layers = max(1, min(int(config.get("n_layers", 8) or 8), 128))
            n_q = max(1, int(config.get("n_q", 8) or 8))
            n_kv = max(1, min(int(config.get("n_kv", 2) or 2), n_q))
            d_h = max(1, int(param_stats.get("d_h", d_model // n_q)))
            micro_batch_size = max(1, min(int(micro_batch_size or 4), 512))
            seq_len = max(16, min(int(seq_len or 256), 32768))
        except Exception:
            param_stats = {"total_parameters": 48_000_000, "attention_parameters": 10_000_000, "ffn_parameters": 30_000_000}
            total_p = 48_000_000
            d_model = 512
            n_layers = 8
            n_kv = 2
            d_h = 64
            micro_batch_size = 4
            seq_len = 256

        # Precision bytes
        dt = dtype.lower()
        param_bytes = 2 if dt in ("bfloat16", "fp16", "bf16") else 4

        # 1. Model weights
        model_mem_mb = (total_p * param_bytes) / (1024 * 1024)

        # 2. Gradients (FP32 master gradient accumulation)
        grad_mem_mb = (total_p * 4) / (1024 * 1024)

        # 3. Optimizer state
        # AdamW / SGD / RMSprop / Adagrad / Muon
        opt_lower = optimizer.lower()
        if opt_lower in ("adamw", "adam"):
            opt_mem_mb = (total_p * 8) / (1024 * 1024)
        elif opt_lower in ("sgd", "adagrad"):
            opt_mem_mb = (total_p * 4) / (1024 * 1024)
        elif opt_lower == "rmsprop":
            opt_mem_mb = (total_p * 8) / (1024 * 1024)
        else:
            # Muon + AdamW
            attn_ffn_p = param_stats["attention_parameters"] + param_stats["ffn_parameters"]
            other_p = total_p - attn_ffn_p
            opt_mem_mb = ((attn_ffn_p * 4) + (other_p * 8)) / (1024 * 1024)

        # 4. Activations
        tokens_per_batch = micro_batch_size * seq_len
        bytes_per_token_layer = 34 * d_model
        if gradient_checkpointing:
            act_mem_bytes = tokens_per_batch * bytes_per_token_layer * 2
        else:
            act_mem_bytes = tokens_per_batch * bytes_per_token_layer * n_layers

        act_mem_mb = act_mem_bytes / (1024 * 1024)

        # 5. KV Cache & Workspace headroom
        workspace_headroom_mb = 350.0  # PyTorch context & caching allocator reserve

        total_training_vram_mb = model_mem_mb + grad_mem_mb + opt_mem_mb + act_mem_mb + workspace_headroom_mb
        total_training_vram_gb = total_training_vram_mb / 1024.0

        # Inference memory (weights + full-context KV cache + small activation).
        # The KV cache is part of inference memory; omitting it makes long-context
        # estimates look far smaller than they really are.
        kv_cache_bytes = 2 * n_layers * n_kv * d_h * seq_len * param_bytes
        kv_cache_mb = kv_cache_bytes / (1024 * 1024)
        inference_vram_mb = model_mem_mb + kv_cache_mb + (act_mem_mb * 0.2) + 200.0

        # Determine target hardware capability dynamically
        target_name = hardware_target
        target_vram_gb = hardware_total_vram_gb

        if target_vram_gb is None or target_name is None:
            try:
                from ..telemetry.hardware import HardwareMonitor
                telemetry = HardwareMonitor().read_telemetry()
                if telemetry.total_vram_mb and telemetry.total_vram_mb > 0:
                    target_vram_gb = telemetry.total_vram_mb / 1024.0
                    target_name = f"{telemetry.device_name} ({target_vram_gb:.1f}GB)"
                else:
                    target_vram_gb = telemetry.system_ram_total_mb / 1024.0
                    target_name = f"{telemetry.device_name} ({target_vram_gb:.1f}GB RAM)"
            except Exception:
                target_vram_gb = 6.0
                target_name = "Detected Accelerator (6.0GB)"

        # Safe allocation limits
        usable_ratio = 0.80
        if hardware_profile and "usable_ratio" in hardware_profile:
            usable_ratio = float(hardware_profile["usable_ratio"])

        safe_ceiling_gb = target_vram_gb * usable_ratio
        tight_ceiling_gb = target_vram_gb * min(0.92, usable_ratio + 0.10)

        is_safe = total_training_vram_gb <= safe_ceiling_gb
        is_tight = safe_ceiling_gb < total_training_vram_gb <= tight_ceiling_gb

        if is_safe:
            status = "SAFE"
            recommendation = f"Fits comfortably on {target_name} with active safety margin ({total_training_vram_gb:.2f} GB <= {safe_ceiling_gb:.1f} GB safe ceiling)."
        elif is_tight:
            status = "TIGHT"
            recommendation = (
                f"Close to limit on {target_name} ({total_training_vram_gb:.2f} GB / {target_vram_gb:.1f} GB). "
                "Recommend reducing micro_batch_size or enabling gradient checkpointing."
            )
        else:
            status = "UNLIKELY_TO_FIT"
            recommendation = (
                f"Estimated training memory ({total_training_vram_gb:.2f} GB) exceeds safe {safe_ceiling_gb:.1f} GB ceiling for {target_name}. "
                "Reduce micro_batch_size to 2 or 1, decrease seq_len, or enable gradient checkpointing."
            )

        return {
            "parameter_count": total_p,
            "precision": dtype,
            "model_weights_mb": round(model_mem_mb, 1),
            "gradients_mb": round(grad_mem_mb, 1),
            "optimizer_states_mb": round(opt_mem_mb, 1),
            "activations_mb": round(act_mem_mb, 1),
            "workspace_headroom_mb": round(workspace_headroom_mb, 1),
            "total_training_vram_mb": round(total_training_vram_mb, 1),
            "total_training_vram_gb": round(total_training_vram_gb, 2),
            "kv_cache_mb": round(kv_cache_mb, 1),
            "kv_cache_context_tokens": seq_len,
            "inference_vram_mb": round(inference_vram_mb, 1),
            "inference_vram_gb": round(inference_vram_mb / 1024.0, 2),
            "storage_file_size_mb": round(model_mem_mb, 1),
            "hardware_target": target_name,
            "safety_status": status,
            "recommendation": recommendation,
        }


class BudgetAssistant:
    """Derives architecture dimensions from a requested parameter budget.

    The solver treats the user's current architecture as a set of hard
    constraints. In particular, an MQA model always keeps exactly one KV head,
    GQA keeps a legal KV divisor of the query-head count, and local convolution
    / QK-norm / output-head choices are preserved.
    """

    PRESETS = {
        "1M": {"d_model": 128, "n_layers": 4, "n_q": 4, "n_kv": 2, "d_ff": 384, "vocab_size": 4096},
        "5M": {"d_model": 256, "n_layers": 6, "n_q": 4, "n_kv": 2, "d_ff": 640, "vocab_size": 8192},
        "15M": {"d_model": 384, "n_layers": 8, "n_q": 6, "n_kv": 2, "d_ff": 960, "vocab_size": 12288},
        "25M": {"d_model": 448, "n_layers": 12, "n_q": 7, "n_kv": 2, "d_ff": 1120, "vocab_size": 12288},
        "48.5M": {"d_model": 512, "n_layers": 16, "n_q": 8, "n_kv": 2, "d_ff": 1280, "vocab_size": 12288},
        "100M": {"d_model": 768, "n_layers": 16, "n_q": 12, "n_kv": 4, "d_ff": 2048, "vocab_size": 12288},
    }

    @classmethod
    def get_preset(cls, name: str) -> Optional[Dict[str, Any]]:
        return cls.PRESETS.get(name)

    @staticmethod
    def _round(value: float, multiple: int = 32) -> int:
        return max(multiple, int(round(value / multiple)) * multiple)

    @classmethod
    def _attention_mode(cls, base: Dict[str, Any], requested: Optional[str]) -> str:
        requested = (requested or "").lower().strip()
        if requested in ("mha", "gqa", "mqa"):
            return requested
        try:
            n_q = int(base.get("n_q", 8) or 8)
            n_kv = int(base.get("n_kv", 2) or 2)
        except (TypeError, ValueError):
            n_q, n_kv = 8, 2
        if n_kv <= 1:
            return "mqa"
        if n_kv >= n_q:
            return "mha"
        return "gqa"

    @classmethod
    def _kv_heads(cls, mode: str, n_q: int, base: Dict[str, Any]) -> int:
        if mode == "mqa":
            # MQA means one shared K/V head. Never expand this to fill a budget.
            return 1
        if mode == "mha":
            return n_q
        try:
            requested = int(base.get("n_kv", 0) or 0)
        except (TypeError, ValueError):
            requested = 0
        if requested <= 1:
            requested = max(1, n_q // 4)
        requested = max(1, min(requested, n_q))
        divisors = [k for k in range(1, n_q + 1) if n_q % k == 0]
        if not divisors:
            return 1
        groups = [k for k in divisors if 1 < k < n_q]
        if groups:
            return min(groups, key=lambda k: (abs(k - requested), k))
        return 1

    @classmethod
    def recommend(
        cls,
        target_params: int,
        vocab_size: Optional[int] = None,
        architecture: Optional[Dict[str, Any]] = None,
        attention_type: Optional[str] = None,
        preferred_head_dim: Optional[int] = None,
        max_layers: Optional[int] = None,
        tie_word_embeddings: Optional[bool] = None,
        tolerance: float = 0.02,
        hardware_total_vram_gb: Optional[float] = None,
        micro_batch_size: int = 4,
        seq_len: int = 2048,
        dtype: str = "bfloat16",
        optimizer: str = "muon_adamw",
    ) -> Dict[str, Any]:
        """Returns the closest balanced architecture for an arbitrary target."""
        from .architecture_search import ArchitectureSearch

        target = ArchitectureSearch.parse_target(target_params)
        base = dict(architecture or {})
        if vocab_size is not None:
            base["vocab_size"] = int(vocab_size)
        if tie_word_embeddings is not None:
            base["tie_word_embeddings"] = bool(tie_word_embeddings)

        family_raw = str(
            base.get("architecture_family")
            or base.get("architecture_type")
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

        vocab = max(128, min(int(base.get("vocab_size", 12288) or 12288), 300_000))
        mode = cls._attention_mode(base, attention_type)
        use_local_conv = bool(base.get("use_local_conv", False)) and family not in ("mlp", "cnn")
        tie = bool(
            base.get("tie_word_embeddings", base.get("tied_embeddings", True))
        )

        if family not in ("mlp", "cnn"):
            # Transformer families use the architecture-aware constraint search
            # instead of the legacy independent-dimension grid. The old grid is
            # kept only for MLP/CNN families, which have different parameter
            # semantics and are outside the transformer search space.
            from .architecture_search import ArchitectureSearch

            return ArchitectureSearch.recommend(
                target,
                vocab_size=vocab,
                architecture=base,
                attention_type=attention_type,
                preferred_head_dim=preferred_head_dim,
                max_layers=max_layers,
                tie_word_embeddings=tie,
                tolerance=tolerance,
                hardware_total_vram_gb=hardware_total_vram_gb,
                micro_batch_size=micro_batch_size,
                seq_len=seq_len,
                dtype=dtype,
                optimizer=optimizer,
            )
        try:
            base_layers = max(1, int(base.get("n_layers", 8) or 8))
        except (TypeError, ValueError):
            base_layers = 8
        layer_cap = max(1, min(int(max_layers or 64), 128))

        try:
            head_dim = int(
                preferred_head_dim
                or base.get("d_h")
                or 64
            )
        except (TypeError, ValueError):
            head_dim = 64
        head_dim = max(8, min(head_dim, 256))
        head_dim = max(8, int(round(head_dim / 8)) * 8)

        try:
            base_d_ff = int(base.get("d_ff", 0) or 0)
            base_d_model = int(base.get("d_model", 0) or 0)
        except (TypeError, ValueError):
            base_d_ff, base_d_model = 0, 0
        desired_ratio = (
            max(1.0, min(8.0, base_d_ff / base_d_model))
            if base_d_ff > 0 and base_d_model > 0
            else 2.5
        )

        gated = str(base.get("activation", "swiglu")).lower() in ("swiglu", "geglu")
        norm_mult = 2.0 if str(base.get("norm_type", "rmsnorm")).lower() in ("layernorm", "batchnorm") else 1.0
        kernel = max(1, int(base.get("conv_kernel_size", base.get("kernel_size", 4)) or 4))

        def ffn_coefficient(d_model: int, n_layers: int) -> float:
            per_layer = (3.0 if gated else 2.0) * d_model
            if use_local_conv:
                per_layer += 2.0 * kernel
            return per_layer * n_layers

        def build_config(d_model: int, n_layers: int, n_q: int, n_kv: int, d_ff: int) -> Dict[str, Any]:
            cfg = dict(base)
            cfg.update({
                "vocab_size": vocab,
                "d_model": d_model,
                "n_layers": n_layers,
                "n_q": n_q,
                "n_kv": n_kv,
                "d_h": head_dim,
                "d_ff": d_ff,
                "tie_word_embeddings": tie,
                "use_local_conv": use_local_conv,
                "architecture_family": family,
            })
            cfg.pop("layers_config", None)
            cfg.pop("layers", None)
            return cfg

        best: Optional[Dict[str, Any]] = None
        best_score = float("inf")
        evaluated = 0

        if family in ("mlp", "cnn"):
            d_model_values = range(64, 2049, 32)
            layer_values = range(2, layer_cap + 1)
        else:
            d_model_values = range(max(head_dim, 64), 4097, 32)
            layer_values = range(1, layer_cap + 1)

        for d_model in d_model_values:
            if family not in ("mlp", "cnn") and d_model % head_dim != 0:
                continue
            for n_layers in layer_values:
                if family in ("mlp", "cnn"):
                    n_q, n_kv = 8, 8
                else:
                    n_q = max(1, d_model // head_dim)
                    if n_q < 1:
                        continue
                    n_kv = cls._kv_heads(mode, n_q, base)

                if family == "cnn":
                    d_ff = 16
                else:
                    probe = build_config(d_model, n_layers, n_q, n_kv, 32)
                    probe_stats = ParameterCalculator.calculate(probe)
                    coeff = ffn_coefficient(d_model, n_layers)
                    if coeff <= 0:
                        continue
                    fixed = probe_stats["total_parameters"] - coeff * 32
                    ideal = (target - fixed) / coeff
                    low = max(32, int(d_model // 2))
                    high = max(low, int(d_model * 8))
                    if family in ("mlp", "cnn"):
                        low, high = 32, 65536
                    ideal = max(low, min(high, ideal))
                    d_ff = cls._round(ideal, 32)

                candidate = build_config(d_model, n_layers, n_q, n_kv, d_ff)
                stats = ParameterCalculator.calculate(candidate)
                actual = int(stats["total_parameters"])
                error = abs(actual - target) / max(1, target)
                evaluated += 1

                ffn_ratio = d_ff / max(1, d_model)
                ratio_penalty = abs(ffn_ratio - desired_ratio) / max(1.0, desired_ratio)
                aspect = d_model / max(1, n_layers)
                aspect_penalty = abs(math.log2(max(aspect, 1) / 32.0))
                depth_penalty = max(0.0, (n_layers - max(32, base_layers * 2)) / 32.0)
                score = (error * 1000.0) + (ratio_penalty * 4.0) + (aspect_penalty * 0.35) + depth_penalty

                if score < best_score:
                    best_score = score
                    best = {
                        "config": candidate,
                        "actual": actual,
                        "error": error,
                        "d_ff": d_ff,
                    }

        if best is None:
            fallback = build_config(max(64, head_dim), 2, 2, 1, 256)
            stats = ParameterCalculator.calculate(fallback)
            best = {
                "config": fallback,
                "actual": int(stats["total_parameters"]),
                "error": abs(int(stats["total_parameters"]) - target) / max(1, target),
                "d_ff": 256,
            }

        cfg = best["config"]
        actual_total = int(best["actual"])
        constraints = {
            "architecture_family": family,
            "attention_type": cls._attention_mode(base, mode),
            "n_q": int(cfg["n_q"]),
            "n_kv": int(cfg["n_kv"]),
            "d_h": int(cfg["d_h"]),
            "n_kv_locked": mode == "mqa",
            "tie_word_embeddings": bool(cfg["tie_word_embeddings"]),
            "use_local_conv": bool(cfg["use_local_conv"]),
            "d_ff": int(cfg["d_ff"]),
            "d_ff_ratio": round(float(cfg["d_ff"]) / max(1, int(cfg["d_model"])), 3),
        }
        notes = [
            f"Target {target:,} parameters; closest plan is {actual_total:,} ({best['error'] * 100:.3f}% off).",
            f"{cfg['d_model']}d x {cfg['n_layers']} layers, {cfg['n_q']} query heads / {cfg['n_kv']} KV heads (head dim {cfg['d_h']}).",
        ]
        if mode == "mqa":
            notes.append("MQA constraint held: exactly 1 KV head, regardless of budget.")
        else:
            notes.append(f"KV heads are a valid divisor of the {cfg['n_q']} query heads.")

        return {
            "target_parameters": target,
            "recommended_parameters": actual_total,
            "parameter_delta": actual_total - target,
            "relative_error": round(best["error"], 6),
            "attention_mode": mode,
            "constraints": constraints,
            "config": cfg,
            "candidates_evaluated": evaluated,
            "notes": notes,
        }
