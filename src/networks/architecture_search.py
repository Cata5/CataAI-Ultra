"""
src/networks/architecture_search.py
Architecture search engine behind the Network Studio "Find Best" action.

The search never samples hidden size, depth, head count and MLP width
independently. It enumerates combinations that are legal for the requested
attention layout, solves the MLP width analytically against the parameter
target with the same closed form the model factory instantiates, scores every
candidate with a transparent breakdown and returns the ranked shortlist.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

# Search space (ranges, not architectural requirements).
# The main range starts at 512. Very small budgets may need 256-448 wide
# models once the token embedding table is paid for, so those sizes are only
# explored for targets below SMALL_TARGET_THRESHOLD.
HIDDEN_MIN = 512
HIDDEN_MIN_SMALL = 256
SMALL_TARGET_THRESHOLD = 50_000_000
HIDDEN_MAX = 8192
HIDDEN_STEP_SMALL = 16
HIDDEN_STEP_LARGE = 64
HIDDEN_STEP_LARGE_FROM = 1024
LAYER_MIN = 8
LAYER_MAX = 80
PREFERRED_HEAD_DIMS = (128, 64)
EXOTIC_HEAD_DIMS = (96, 160, 192, 256)
HEAD_DIM_MIN = 32
HEAD_DIM_MAX = 256
MLP_MULTIPLE = 32
MLP_RATIO_MIN = 2.5
MLP_RATIO_MAX = 4.0
GATED_MLP_RATIO_MAX = 5.0
GQA_KV_HEAD_CHOICES = (2, 4, 8, 16)
MQA_GQA_MAX_Q_PER_KV = 8
MHA_MAX_HEADS = 128
DEFAULT_RELATIVE_TOLERANCE = 0.02
SHORTLIST_SIZE = 4


class ArchitectureSearchError(ValueError):
    """Raised for requests the search cannot honour (bad target/constraints)."""


def normalize_family(raw: Any) -> str:
    """Maps a stored architecture type onto a model-factory family name."""
    text = str(raw or "decoder_only").lower()
    if "hybrid" in text:
        return "hybrid"
    if "encoder_decoder" in text:
        return "encoder_decoder"
    if "encoder" in text:
        return "encoder_only"
    if text in ("mlp", "cnn"):
        return text
    return "decoder_only"


def conv_kernel_size(config: Dict[str, Any]) -> int:
    """LocalConv kernel width used by the factory (conv_kernel_size first)."""
    # ModelFactory only reads `conv_kernel_size` for transformer blocks
    # (default 4); the legacy `kernel_size` field is used by CNN stacks instead.
    try:
        return max(1, int(config.get("conv_kernel_size", 4) or 4))
    except (TypeError, ValueError, OverflowError):
        return 4


def attention_layout(n_q: int, n_kv: int) -> str:
    """Derives the semantic attention layout from the head counts."""
    if n_kv >= n_q:
        return "mha"
    if n_kv == 1:
        return "mqa"
    return "gqa"


def attention_type_for_heads(n_q: int, n_kv: int) -> str:
    """Label for a generated head pair (used in UI tables)."""
    return attention_layout(n_q, n_kv)


def local_conv_enabled(
    config: Dict[str, Any], family: Optional[str] = None
) -> bool:
    """Whether the factory builds the LocalConv stack for this config.

    `architecture_type: hybrid_cnn_transformer` implies LocalConv when the
    explicit switch is absent; the stored 48.5M baseline relies on that default.
    """
    if config.get("use_local_conv") is not None:
        return bool(config.get("use_local_conv"))
    family = normalize_family(
        family or config.get("architecture_family") or config.get("architecture_type")
    )
    return family == "hybrid" or "hybrid" in str(
        config.get("architecture_type") or ""
    ).lower()


def uses_legacy_causal_stack(config: Dict[str, Any], family: Optional[str] = None) -> bool:
    """Whether ModelFactory routes this config to the fixed CausalLM stack."""
    family = normalize_family(
        family or config.get("architecture_family") or config.get("architecture_type")
    )
    head = config.get("output_head") or {"type": "lm_head"}
    head_type = str(head.get("type", "lm_head")).lower() if isinstance(head, dict) else "lm_head"
    return (
        family in ("decoder_only", "hybrid")
        and local_conv_enabled(config, family)
        and not config.get("layers_config")
        and head_type == "lm_head"
    )


def validate_attention(
    d_model: int,
    n_q: int,
    n_kv: int,
    d_h: int,
    kv_heads_pinned: bool = False,
) -> Tuple[List[str], List[str]]:
    """Returns (errors, warnings) for one attention configuration."""
    errors: List[str] = []
    warnings: List[str] = []
    if n_q <= 0 or n_kv <= 0:
        errors.append("query and KV head counts must be positive")
    if d_h <= 0:
        errors.append("head dimension must be positive")
    if n_kv > n_q:
        errors.append(f"n_kv ({n_kv}) cannot exceed n_q ({n_q})")
    elif n_q > 0 and n_kv > 0 and n_q % n_kv != 0:
        errors.append(
            f"n_q ({n_q}) must be divisible by n_kv ({n_kv}) so each KV head serves whole query heads"
        )
    if n_q > 0 and d_model % n_q != 0:
        errors.append(f"d_model ({d_model}) must be divisible by n_q ({n_q})")
    if n_q * d_h != d_model:
        errors.append(f"n_q * d_h ({n_q * d_h}) must equal d_model ({d_model})")
    if n_q < 2:
        errors.append("at least two query heads are required for a transformer attention block")
    if kv_heads_pinned and n_q == n_kv:
        warnings.append("MHA was requested but the pinned KV head count equals the query head count")
    if not errors:
        if attention_layout(n_q, n_kv) == "gqa" and n_q // n_kv > MQA_GQA_MAX_Q_PER_KV:
            warnings.append(
                "group size above 8 behaves like MQA and compresses the KV cache aggressively"
            )
        if attention_layout(n_q, n_kv) == "mqa":
            warnings.append("single KV head (MQA) can hurt quality at large scale; GQA is usually a safer default")
        if n_q % 2 != 0:
            warnings.append("odd query head count is legal but unusual")
    return errors, warnings


def is_gated_activation(activation: Any) -> bool:
    return str(activation or "swiglu").lower() in ("swiglu", "geglu")


def norm_multiplier(norm_type: Any) -> int:
    """Parameter multiplier for an affine normalisation layer."""
    return 2 if str(norm_type or "rmsnorm").lower() in ("layernorm", "batchnorm", "groupnorm") else 1


class ExactParameterModel:
    """Closed form parameter count matching GenericModularNetwork/CausalLM.

    Per transformer block the factory instantiates two affine norms over
    d_model, Q/K/V/out projections of n_q*d_h, n_kv*d_h, n_kv*d_h and n_q*d_h,
    optional per-head QK RMSNorm (2*d_h), optional depthwise causal convolution
    (d_model*kernel_size, matching CausalDepthwiseConv1d), and a SwiGLU/GeGLU
    (three matrices) or standard FFN (two matrices) over d_ff. On top sit token
    embeddings, an optional learned positional table, the final norm and a
    tied or untied LM head. Every term is linear in d_ff, which lets the search
    solve the MLP width in closed form instead of approximating it.
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self.family = normalize_family(
            config.get("architecture_family") or config.get("architecture_type")
        )
        self.d_model = int(config.get("d_model", 512) or 512)
        self.n_layers = int(config.get("n_layers", 8) or 8)
        self.n_q = int(config.get("n_q", 8) or 8)
        self.n_kv = int(config.get("n_kv", 2) or 2)
        self.d_h = int(config.get("d_h") or max(1, self.d_model // max(1, self.n_q)))
        self.q_width = self.n_q * self.d_h
        self.kv_width = self.n_kv * self.d_h
        self.d_ff = int(config.get("d_ff", 1280) or 1280)
        self.vocab_size = int(config.get("vocab_size", 12288) or 12288)
        self.max_seq_len = int(config.get("max_seq_len", 1024) or 1024)
        self.pos_encoding = str(config.get("pos_encoding", "rope") or "rope").lower()
        self.tie_embeddings = bool(
            config.get("tie_word_embeddings", config.get("tied_embeddings", True))
        )
        head_spec = config.get("output_head") or {"type": "lm_head"}
        self.head_type = str(head_spec.get("type", "lm_head")).lower()
        try:
            self.num_classes = int(head_spec.get("num_classes", 2))
        except (TypeError, ValueError, OverflowError):
            self.num_classes = 2
        self.is_gated = is_gated_activation(config.get("activation"))
        self.norm_mult = norm_multiplier(config.get("norm_type"))
        self.use_local_conv = local_conv_enabled(config, self.family)
        self.qk_norm = bool(config.get("qk_norm", False))
        self.bias = bool(config.get("bias", False))
        self.kernel_size = conv_kernel_size(config)
        # ModelFactory routes decoder/hybrid LocalConv configs with an LM head to
        # the standard CausalLM stack. That stack ignores modular activation/norm/
        # position/bias choices: it always instantiates SwiGLU, RMSNorm, RoPE,
        # bias-free projections, per-head QK-norm parameters and four depthwise
        # convolutions per block.
        self.legacy_stack = uses_legacy_causal_stack(config, self.family)
        if self.legacy_stack:
            self.is_gated = True
            self.norm_mult = 1
            self.pos_encoding = "rope"
            self.bias = False
        self.qk_norm_params = self.qk_norm or self.legacy_stack

    # -- components -----------------------------------------------------
    def embedding_parameters(self) -> int:
        if self.family in ("mlp", "cnn"):
            return 0
        total = self.vocab_size * self.d_model
        if self.pos_encoding == "learned":
            total += self.max_seq_len * self.d_model
        return total

    def head_parameters(self) -> int:
        if self.family in ("mlp", "cnn"):
            return 0
        if self.head_type == "classifier":
            return self.d_model * self.num_classes + self.num_classes
        if self.tie_embeddings:
            return 0
        return self.d_model * self.vocab_size

    def conv_parameters(self) -> int:
        """Depthwise causal convolution parameters for one layer.

        The standard CausalLM stack keeps four depthwise convolutions per block
        (attention input, concatenated QKV, FFN input, concatenated gate/up);
        the modular GenericTransformerBlock path keeps one d_model-wide one.
        """
        if not self.use_local_conv:
            return 0
        if self.legacy_stack:
            # attn_conv (d_model) + qkv_conv (d_model + 2*kv_width)
            # + ffn_conv (d_model) + gate_conv (2*d_ff).
            return (3 * self.d_model + 2 * self.kv_width + 2 * self.d_ff) * self.kernel_size
        return self.d_model * self.kernel_size

    def ffn_fixed_parameters(self) -> int:
        """Bias term of the MLP output projection (independent of d_ff)."""
        return self.d_model if self.bias else 0

    def ffn_coefficient(self) -> int:
        """Per-layer parameter growth per unit of d_ff.

        The LocalConv stack adds a gate/up convolution of width 2*d_ff, so in
        that path the MLP width also drives convolution parameters. Gated MLPs
        have two input projections (plus two biases); standard FFNs have one.
        """
        coefficient = (3 if self.is_gated else 2) * self.d_model
        if self.bias:
            coefficient += 2 if self.is_gated else 1
        if self.legacy_stack:
            coefficient += 2 * self.kernel_size
        return coefficient

    def conv_fixed_parameters(self) -> int:
        """Convolution parameters that do not depend on d_ff."""
        if not self.use_local_conv:
            return 0
        if self.legacy_stack:
            return (3 * self.d_model + 2 * self.kv_width) * self.kernel_size
        return self.d_model * self.kernel_size

    def fixed_layer_parameters(self) -> int:
        """Per-layer parameters that do not depend on d_ff (given the coefficient)."""
        projections = 2 * self.d_model * self.q_width + 2 * self.d_model * self.kv_width
        attn_bias = 0
        if self.bias:
            attn_bias = self.q_width + 2 * self.kv_width + self.d_model
        norms = 2 * self.d_model * self.norm_mult
        qk = 2 * self.d_h if self.qk_norm_params else 0
        return (
            projections
            + attn_bias
            + norms
            + qk
            + self.conv_fixed_parameters()
            + self.ffn_fixed_parameters()
        )

    def backbone_fixed_parameters(self) -> int:
        """Everything except the d_ff-dependent MLP terms."""
        final_norm = self.d_model * self.norm_mult
        return (
            self.embedding_parameters()
            + self.head_parameters()
            + final_norm
            + self.n_layers * self.fixed_layer_parameters()
        )

    # -- totals ---------------------------------------------------------
    @property
    def total_parameters(self) -> int:
        return int(
            self.backbone_fixed_parameters()
            + self.n_layers * self.ffn_coefficient() * self.d_ff
        )

    @property
    def mlp_parameters(self) -> int:
        return int(
            self.n_layers
            * (self.ffn_coefficient() * self.d_ff + self.ffn_fixed_parameters())
        )

    @property
    def kv_cache_parameters(self) -> int:
        """K+V tensors for one layer at 2048 tokens (comparison baseline)."""
        return int(2 * self.n_kv * self.d_h * 2048)

    def breakdown(self) -> Dict[str, int]:
        attention_bias = 0
        if self.bias:
            attention_bias = self.q_width + 2 * self.kv_width + self.d_model
        attention = self.n_layers * (
            2 * self.d_model * self.q_width
            + 2 * self.d_model * self.kv_width
            + (2 * self.d_h if self.qk_norm_params else 0)
            + attention_bias
        )
        conv = self.n_layers * self.conv_parameters()
        norms = (
            self.n_layers * 2 * self.d_model * self.norm_mult
            + self.d_model * self.norm_mult
        )
        return {
            "embedding": self.embedding_parameters(),
            "attention": attention,
            "mlp": self.mlp_parameters,
            "conv": conv,
            "norms": norms,
            "output_head": self.head_parameters(),
            "total": self.total_parameters,
        }

    def solve_d_ff(self, target: int) -> int:
        """MLP width that reaches the target exactly before rounding to a multiple."""
        per_unit = self.n_layers * self.ffn_coefficient()
        if per_unit <= 0:
            return self.d_ff
        return int(
            round(
                (int(target) - self.backbone_fixed_parameters())
                / per_unit
            )
        )


def count_parameters(config: Dict[str, Any]) -> int:
    return ExactParameterModel(config).total_parameters


def kv_cache_bytes(
    config: Dict[str, Any],
    batch_size: int = 1,
    seq_len: int = 2048,
    bytes_per_element: int = 2,
) -> int:
    """KV cache footprint for one full-sequence prefill/decode step."""
    model = ExactParameterModel(config)
    per_token = 2 * model.n_layers * model.n_kv * model.d_h
    return int(max(1, batch_size) * max(1, seq_len) * per_token * bytes_per_element)


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def _soft_band(value: float, low: float, high: float, softness: float) -> float:
    """1.0 inside [low, high], decaying smoothly outside (0 at the band edge)."""
    if low <= value <= high:
        return 1.0
    distance = (low - value) if value < low else (value - high)
    return max(0.0, 1.0 - distance / max(1e-6, softness))


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    limit = int(math.isqrt(value))
    for factor in range(3, limit + 1, 2):
        if value % factor == 0:
            return False
    return True


def _round_multiple(value: float, multiple: int = MLP_MULTIPLE) -> int:
    return max(multiple, int(round(value / multiple)) * multiple)


def _param_bytes(dtype: str) -> float:
    return 2.0 if str(dtype or "bfloat16").lower() in ("bfloat16", "bf16", "fp16", "float16", "half") else 4.0


class ArchitectureSearch:
    """Find Best solver: legal architecture generation plus transparent ranking."""

    SOURCE = "architecture_search"

    @staticmethod
    def parse_target(raw: Any) -> int:
        """Parses 5B, 1500M, 48_500_000 and comma-grouped numbers."""
        if isinstance(raw, bool):
            raise ArchitectureSearchError("target_params must be a number, not a boolean")
        if isinstance(raw, (int, float)):
            if not math.isfinite(float(raw)):
                raise ArchitectureSearchError(
                    "target_params must be a finite positive parameter count."
                )
            value = int(raw)
        elif isinstance(raw, str):
            cleaned = raw.strip().lower().replace(",", "").replace("_", "").replace(" ", "")
            if not cleaned:
                raise ArchitectureSearchError("target_params is required")
            multiplier = 1
            if cleaned.endswith("b"):
                multiplier, cleaned = 1_000_000_000, cleaned[:-1]
            elif cleaned.endswith("m"):
                multiplier, cleaned = 1_000_000, cleaned[:-1]
            elif cleaned.endswith("k"):
                multiplier, cleaned = 1_000, cleaned[:-1]
            try:
                value = int(float(cleaned) * multiplier)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ArchitectureSearchError(
                    "target_params must be a positive parameter count (for example 48500000 or 48.5M)."
                ) from exc
        else:
            raise ArchitectureSearchError(
                "target_params must be a positive parameter count (for example 48500000 or 48.5M)."
            )
        if value < 1_000:
            raise ArchitectureSearchError("target_params must be at least 1,000.")
        if value > 10_000_000_000_000:
            raise ArchitectureSearchError("target_params must be at most 10 trillion.")
        return value

    @staticmethod
    def _requested_mode(base: Dict[str, Any], attention_type: Optional[str]) -> str:
        requested = str(attention_type or "").lower().strip()
        if requested in ("mha", "gqa", "mqa"):
            return requested
        raw = str(
            base.get("attention_type")
            or base.get("attention_mode")
            or ""
        ).lower().strip()
        if raw in ("mha", "gqa", "mqa"):
            return raw
        # No explicit request: search all three legal layouts so the user can
        # compare MHA, GQA and MQA rather than silently inheriting the current
        # config's layout.
        return "auto"

    @classmethod
    def _head_layouts(
        cls,
        d_model: int,
        requested_mode: str,
        preferred_head_dim: Optional[int],
        base: Dict[str, Any],
    ) -> List[Tuple[int, int, int]]:
        """Legal (n_q, n_kv, d_h) triples for one hidden size."""
        head_dims: List[int] = []
        if preferred_head_dim:
            try:
                preferred = max(HEAD_DIM_MIN, min(HEAD_DIM_MAX, int(preferred_head_dim)))
            except (TypeError, ValueError, OverflowError):
                preferred = 0
            if preferred and d_model % preferred == 0:
                head_dims.append(preferred)
        for candidate in PREFERRED_HEAD_DIMS + EXOTIC_HEAD_DIMS:
            if candidate not in head_dims and d_model % candidate == 0:
                head_dims.append(candidate)

        try:
            base_n_kv = int(base.get("n_kv", 0) or 0)
        except (TypeError, ValueError, OverflowError):
            base_n_kv = 0

        layouts: List[Tuple[int, int, int]] = []
        seen = set()
        for d_h in head_dims:
            n_q = d_model // d_h
            if n_q < 2 or n_q > MHA_MAX_HEADS:
                continue
            # Prime or odd head counts (59, 27, 61, ...) leave no useful GQA
            # divisors and produce poor tensor-core layouts. Avoid generating
            # them; the explicit anchor path can still preserve an already-saved
            # config instead of silently rewriting it.
            if n_q % 2 != 0 or _is_prime(n_q):
                continue
            if requested_mode == "mha":
                n_kv_values = [n_q]
            elif requested_mode == "mqa":
                n_kv_values = [1]
            elif requested_mode == "gqa":
                # Conventional grouped layouts: 2/4/8/16 KV heads. An already
                # saved legal divisor is preserved as an extra option, but the
                # search does not invent arbitrary KV head counts to fit a target.
                n_kv_values = [
                    k for k in GQA_KV_HEAD_CHOICES if k < n_q and n_q % k == 0
                ]
                if 1 < base_n_kv < n_q and n_q % base_n_kv == 0:
                    n_kv_values.append(base_n_kv)
                if not n_kv_values:
                    # Never silently fall back to MQA: a GQA request must stay GQA.
                    continue
            else:
                n_kv_values = [n_q, 1]
                for k in GQA_KV_HEAD_CHOICES:
                    if k < n_q and n_q % k == 0:
                        n_kv_values.append(k)
                if 1 < base_n_kv < n_q and n_q % base_n_kv == 0:
                    n_kv_values.append(base_n_kv)
            for n_kv in sorted(set(n_kv_values)):
                errors, _ = validate_attention(d_model, n_q, n_kv, d_h)
                if errors:
                    continue
                key = (n_q, n_kv, d_h)
                if key in seen:
                    continue
                seen.add(key)
                layouts.append(key)
        # Preferred head dimensions first, then conventional GQA group sizes.
        layouts.sort(key=lambda item: (0 if item[2] in PREFERRED_HEAD_DIMS else 1, abs(item[0] / item[1] - 6)))
        return layouts

    @staticmethod
    def _candidate_config(
        base: Dict[str, Any],
        family: str,
        vocab: int,
        d_model: int,
        n_layers: int,
        n_q: int,
        n_kv: int,
        d_h: int,
        d_ff: int,
        use_local_conv: bool,
        kernel: int,
        tie_embeddings: bool,
        max_seq_len: int,
    ) -> Dict[str, Any]:
        cfg = dict(base)
        type_by_family = {
            "decoder_only": "decoder_only",
            "hybrid": "hybrid_cnn_transformer",
            "encoder_only": "encoder_only",
            "encoder_decoder": "encoder_decoder",
        }
        cfg.update(
            {
                "architecture_family": family,
                "architecture_type": type_by_family.get(family, "decoder_only"),
                "vocab_size": vocab,
                "d_model": d_model,
                "n_layers": n_layers,
                "n_q": n_q,
                "n_kv": n_kv,
                "d_h": d_h,
                "d_ff": d_ff,
                "tie_word_embeddings": tie_embeddings,
                "tied_embeddings": tie_embeddings,
                "use_local_conv": use_local_conv,
                "conv_kernel_size": kernel,
                "max_seq_len": max_seq_len,
            }
        )
        cfg.pop("layers_config", None)
        cfg.pop("layers", None)
        if uses_legacy_causal_stack(cfg, family):
            # Record the settings the fixed CausalLM stack actually instantiates,
            # instead of claiming the modular flags were honoured.
            cfg.update(
                {
                    "activation": "swiglu",
                    "norm_type": "rmsnorm",
                    "pos_encoding": "rope",
                    "qk_norm": True,
                    "bias": False,
                }
            )
        else:
            cfg["bias"] = bool(base.get("bias", False))
        return cfg

    @classmethod
    def _score(
        cls,
        *,
        model: ExactParameterModel,
        config: Dict[str, Any],
        target: int,
        tolerance: float,
        hardware_gb: Optional[float],
        dtype: str,
        micro_batch_size: int,
        seq_len: int,
        optimizer: str,
    ) -> Dict[str, Any]:
        total = model.total_parameters
        error = abs(total - target) / max(1, target)
        errors, warnings = validate_attention(
            model.d_model, model.n_q, model.n_kv, model.d_h
        )
        breakdown = model.breakdown()
        layout = attention_layout(model.n_q, model.n_kv)
        ffn_ratio = model.d_ff / max(1, model.d_model)
        aspect = model.d_model / max(1, model.n_layers)
        kv_width = model.n_kv * model.d_h
        kv_ratio = kv_width / max(1, model.d_model)

        parameter_penalty = error * 120.0
        accuracy_penalty = max(0.0, error - tolerance) * 2500.0
        validity_penalty = 250.0 if errors else 0.0
        head_dim_penalty = 0.0 if model.d_h in PREFERRED_HEAD_DIMS else 0.9
        head_count_penalty = 0.0
        if model.n_q % 2 != 0:
            head_count_penalty += 0.4
        if _is_prime(model.n_q) and model.n_q > 7:
            head_count_penalty += 1.0
        if model.n_q < 4:
            head_count_penalty += 0.35
        if model.n_q > 64:
            head_count_penalty += 0.35
        # Conventional depth sits near 32 layers (8..80 accepted). Deep-and-thin
        # or shallow-and-wide stacks are legal but score worse. Below 16 layers
        # the stack is too shallow for general language modelling, mirroring the
        # runtime warning rather than letting a wide 8-layer model win on
        # parameter fit alone.
        depth_penalty = abs(model.n_layers - 32) / 32.0 * 0.55
        depth_penalty += max(0, 16 - model.n_layers) * 0.14
        # Hidden/depth ratio near 96 matches published budgets; penalise both
        # directions rather than rewarding extremely shallow stacks.
        aspect_penalty = abs(math.log2(max(aspect, 1e-6) / 96.0)) * 0.75
        mlp_penalty = abs(math.log2(max(ffn_ratio, 1e-6) / 3.0)) * 0.6

        attention_penalty = 0.0
        group = model.n_q // max(1, model.n_kv)
        if layout == "mqa":
            attention_penalty += 0.4
        elif layout == "gqa":
            if not 4 <= group <= 8:
                attention_penalty += 0.2 if group < 4 else 0.6
        else:
            attention_penalty += 0.08

        # KV efficiency is reported and rewarded, but it is not treated as free
        # quality: MQA still pays the attention-quality caution above.
        kv_penalty = max(0.0, kv_ratio - 0.5) * 0.65
        layer_balance = abs(
            math.log2(max(model.n_layers, 1) / max(1.0, model.d_model / 128.0))
        ) * 0.3

        param_bytes = _param_bytes(dtype)
        try:
            batch = max(1, min(4096, int(micro_batch_size)))
        except (TypeError, ValueError, OverflowError):
            batch = 4
        tokens = batch * max(1, int(seq_len))
        weight_gb = total * param_bytes / 1e9
        grad_gb = total * 4.0 / 1e9
        opt_lower = str(optimizer or "muon_adamw").lower()
        if opt_lower in ("adamw", "adam"):
            opt_gb = total * 8.0 / 1e9
        elif opt_lower in ("sgd", "adagrad"):
            opt_gb = total * 4.0 / 1e9
        elif opt_lower == "rmsprop":
            opt_gb = total * 8.0 / 1e9
        else:
            attn_ffn = breakdown["attention"] + breakdown["mlp"] + breakdown["conv"]
            opt_gb = (attn_ffn * 4.0 + (total - attn_ffn) * 8.0) / 1e9
        activation_gb = tokens * 34.0 * model.d_model * model.n_layers / 1e9
        training_gb = weight_gb + grad_gb + opt_gb + activation_gb + 0.35
        # Estimate inference at the requested context, not at an unrelated model
        # maximum; training activations already use the same seq_len.
        context_tokens = max(1, int(seq_len or model.max_seq_len or 2048))
        kv_cache_mb = (
            2.0 * model.n_layers * model.n_kv * model.d_h * context_tokens * param_bytes
            / (1024 * 1024)
        )
        inference_gb = weight_gb + kv_cache_mb / 1024.0 + 0.2
        # A full fine-tune is the same training recipe as pre-training here:
        # weights, fp32 gradients, optimizer state and activations all coexist.
        finetune_gb = training_gb
        # Quantized inference (int8 / 4-bit) shrinks only the weights; the KV
        # cache stays in activation precision, so never claim fit from weights.
        quant_weight_gb = total * 1.0 / 1e9
        quant_weight_4bit_gb = total * 0.5 / 1e9
        quant_inference_gb = quant_weight_gb + kv_cache_mb / 1024.0 + 0.2
        quant_4bit_inference_gb = quant_weight_4bit_gb + kv_cache_mb / 1024.0 + 0.2

        training_penalty = 0.0
        inference_penalty = 0.0
        quant_penalty = 0.0
        fits_training: Optional[bool] = None
        fits_inference: Optional[bool] = None
        fits_quantized: Optional[bool] = None
        if hardware_gb and hardware_gb > 0:
            safe = hardware_gb * 0.80
            tight = hardware_gb * 0.92
            fits_training = training_gb <= safe
            fits_inference = inference_gb <= safe
            fits_quantized = quant_4bit_inference_gb <= safe
            if training_gb > tight:
                # Saturate once training is clearly impossible: otherwise a
                # larger GPU-feasibility deficit can overwhelm architecture
                # quality and push the search toward unnecessarily thin models.
                training_penalty = 2.0 + min(5.0, (training_gb - tight) / max(0.1, tight) * 2.5)
            elif training_gb > safe:
                training_penalty = 0.05 + (training_gb - safe) / max(0.1, tight - safe)
            if inference_gb > tight:
                inference_penalty = 1.0 + min(3.0, (inference_gb - tight) / max(0.1, tight) * 1.5)
            elif inference_gb > safe:
                inference_penalty = 0.05 + (inference_gb - safe) / max(0.1, tight - safe) * 0.5
            if quant_4bit_inference_gb > tight:
                quant_penalty = 0.5 + min(2.0, (quant_4bit_inference_gb - tight) / max(0.1, tight))

        components = {
            "parameter_accuracy": round(parameter_penalty, 4),
            "tolerance_overflow": round(accuracy_penalty, 4),
            "attention_validity": round(validity_penalty, 4),
            "head_dimension": round(head_dim_penalty, 4),
            "head_count": round(head_count_penalty, 4),
            "depth": round(depth_penalty, 4),
            "hidden_depth_balance": round(aspect_penalty, 4),
            "mlp_ratio": round(mlp_penalty, 4),
            "attention_layout": round(attention_penalty, 4),
            "kv_cache_efficiency": round(kv_penalty, 4),
            "layer_balance": round(layer_balance, 4),
            "training_memory": round(training_penalty, 4),
            "inference_memory": round(inference_penalty, 4),
            "quantized_inference_memory": round(quant_penalty, 4),
        }
        penalty = round(sum(components.values()), 4)
        # 0-100 architecture quality: 100 is best, lower means accumulated
        # architectural or hardware penalties. The raw penalty stays available so
        # the score never becomes an opaque number.
        quality = round(100.0 * math.exp(-max(0.0, penalty) / 12.0), 2)

        reasons: List[str] = []
        reasons.append(
            f"{total:,} parameters is {error * 100:.3f}% from the {target:,} target "
            f"({'inside' if error <= tolerance else 'outside'} the {tolerance * 100:.1f}% tolerance)."
        )
        reasons.append(
            f"{layout.upper()} attention: {model.n_q} query heads, {model.n_kv} KV head(s), "
            f"head dimension {model.d_h}."
        )
        if model.d_h in PREFERRED_HEAD_DIMS:
            reasons.append(f"Head dimension {model.d_h} is one of the preferred values.")
        else:
            reasons.append(f"Head dimension {model.d_h} is valid but outside the preferred 64/128 set.")
        reasons.append(
            f"{model.n_layers} layers with hidden size {model.d_model} "
            f"(d_model/depth ratio {aspect:.1f}); MLP ratio {ffn_ratio:.2f}x."
        )
        if layout == "gqa":
            reasons.append(
                f"GQA group size is {group} query head(s) per KV head; KV width is "
                f"{kv_width} ({kv_ratio:.3f} of d_model)."
            )
        elif layout == "mqa":
            reasons.append(
                "MQA gives the smallest KV cache, but it can reduce quality at large scale; "
                "GQA is usually the safer default."
            )
        else:
            reasons.append("MHA keeps full KV capacity with no grouped-query compression.")
        if hardware_gb and hardware_gb > 0:
            reasons.append(
                f"Estimated training/full-finetune memory {training_gb:.2f} GB and "
                f"inference memory {inference_gb:.2f} GB against {hardware_gb:.1f} GB VRAM."
            )
            if not fits_training and fits_quantized:
                reasons.append(
                    "Quantized inference may fit, but training/full fine-tuning does not."
                )

        if _is_prime(model.n_q) and model.n_q > 7:
            warnings.append(
                f"{model.n_q} query heads is prime; it leaves no grouped-KV divisors except 1."
            )
        if ffn_ratio < MLP_RATIO_MIN:
            warnings.append(
                f"MLP ratio {ffn_ratio:.2f}x is below the usual 2.5-4x band for this depth."
            )
        elif ffn_ratio > MLP_RATIO_MAX:
            warnings.append(
                f"MLP ratio {ffn_ratio:.2f}x is wider than the usual 2.5-4x band; "
                "inference becomes more memory-bound."
            )
        if aspect < 64:
            warnings.append(
                f"Hidden-size/depth ratio {aspect:.1f} is narrow and deep; "
                "optimization and parallel inference may be harder."
            )
        elif aspect > 256:
            warnings.append(
                f"Hidden-size/depth ratio {aspect:.1f} is wide and shallow; "
                "depth may limit reasoning."
            )
        if error > tolerance:
            warnings.append(
                f"Closest legal architecture is {error * 100:.3f}% off target, outside the configured tolerance."
            )
        if hardware_gb and hardware_gb > 0:
            if not fits_training:
                warnings.append(
                    f"Training/full fine-tuning needs {training_gb:.2f} GB, above the "
                    f"{hardware_gb * 0.80:.2f} GB (80%) safe VRAM ceiling."
                )
            if not fits_inference:
                warnings.append(
                    f"Inference needs {inference_gb:.2f} GB including KV cache, above the "
                    f"{hardware_gb * 0.80:.2f} GB safe ceiling."
                )
            if not fits_training and fits_quantized:
                warnings.append(
                    "Quantized inference may fit, but training does not. Never claim that a "
                    "model fits in VRAM based solely on its quantized inference size."
                )
            if not fits_quantized:
                warnings.append(
                    f"Even 4-bit inference needs {quant_4bit_inference_gb:.2f} GB and "
                    f"exceeds the {hardware_gb * 0.80:.2f} GB safe VRAM ceiling."
                )

        score_details = [
            {
                "key": "parameter_accuracy",
                "label": "Parameter accuracy",
                "penalty": round(parameter_penalty, 4),
                "explanation": f"{total:,} vs {target:,} parameters ({error * 100:.3f}% error).",
            },
            {
                "key": "tolerance_overflow",
                "label": "Tolerance overflow",
                "penalty": round(accuracy_penalty, 4),
                "explanation": (
                    f"Inside the configured {tolerance * 100:.1f}% tolerance."
                    if error <= tolerance
                    else f"Exceeds the configured {tolerance * 100:.1f}% tolerance."
                ),
            },
            {
                "key": "attention_validity",
                "label": "Attention validity",
                "penalty": round(validity_penalty, 4),
                "explanation": "All head/divisibility invariants pass." if not errors else "; ".join(errors),
            },
            {
                "key": "head_dimension",
                "label": "Head dimension quality",
                "penalty": round(head_dim_penalty, 4),
                "explanation": (
                    f"d_h={model.d_h} is a preferred 64/128 head width."
                    if model.d_h in PREFERRED_HEAD_DIMS
                    else f"d_h={model.d_h} is legal but outside the preferred 64/128 widths."
                ),
            },
            {
                "key": "head_count",
                "label": "Head-count layout",
                "penalty": round(head_count_penalty, 4),
                "explanation": (
                    f"{model.n_q} query heads; even, non-prime head counts give clean tensor-core layouts."
                    if model.n_q % 2 == 0 and not _is_prime(model.n_q)
                    else f"{model.n_q} query heads is legal but less regular."
                ),
            },
            {
                "key": "depth",
                "label": "Depth",
                "penalty": round(depth_penalty, 4),
                "explanation": f"{model.n_layers} layers; 32 layers is the neutral reference, not a requirement.",
            },
            {
                "key": "hidden_depth_balance",
                "label": "Hidden/depth balance",
                "penalty": round(aspect_penalty, 4),
                "explanation": f"d_model/depth={aspect:.1f}; very shallow or extreme stacks are penalised both ways.",
            },
            {
                "key": "mlp_ratio",
                "label": "MLP ratio",
                "penalty": round(mlp_penalty, 4),
                "explanation": f"d_ff/d_model={ffn_ratio:.2f}x; 2.5-4x is the usual band.",
            },
            {
                "key": "attention_layout",
                "label": "Attention layout",
                "penalty": round(attention_penalty, 4),
                "explanation": (
                    f"GQA with group size {group} balances quality and KV-cache size."
                    if layout == "gqa"
                    else "MQA compresses KV aggressively but carries a quality caution."
                    if layout == "mqa"
                    else "MHA has no KV compression and a larger cache."
                ),
            },
            {
                "key": "kv_cache_efficiency",
                "label": "KV-cache efficiency",
                "penalty": round(kv_penalty, 4),
                "explanation": f"KV width is {kv_ratio:.3f} of d_model; smaller is cheaper at long context.",
            },
            {
                "key": "layer_balance",
                "label": "Layer-to-hidden balance",
                "penalty": round(layer_balance, 4),
                "explanation": f"{model.n_layers} layers at width {model.d_model}; neither depth nor width is over-weighted.",
            },
            {
                "key": "training_memory",
                "label": "Training memory",
                "penalty": round(training_penalty, 4),
                "explanation": (
                    f"Estimated {training_gb:.2f} GB for weights, gradients, optimizer and activations."
                    if hardware_gb
                    else "No VRAM limit supplied; memory is reported but not scored."
                ),
            },
            {
                "key": "inference_memory",
                "label": "Inference memory",
                "penalty": round(inference_penalty, 4),
                "explanation": (
                    f"Estimated {inference_gb:.2f} GB including KV cache at {context_tokens} tokens."
                    if hardware_gb
                    else "No VRAM limit supplied; inference memory is reported but not scored."
                ),
            },
            {
                "key": "quantized_inference_memory",
                "label": "Quantized inference memory",
                "penalty": round(quant_penalty, 4),
                "explanation": (
                    f"4-bit weights plus KV cache estimate {quant_4bit_inference_gb:.2f} GB; "
                    "this is inference-only and says nothing about training fit."
                    if hardware_gb
                    else "Quantized inference is reported separately from training."
                ),
            },
        ]

        return {
            "score": quality,
            "penalty": penalty,
            "score_breakdown": components,
            "score_details": score_details,
            "error": error,
            "total": total,
            "layout": layout,
            "ffn_ratio": ffn_ratio,
            "aspect": aspect,
            "kv_width": kv_width,
            "kv_ratio": kv_ratio,
            "kv_cache_mb": kv_cache_mb,
            "training_gb": training_gb,
            "inference_gb": inference_gb,
            "finetune_gb": finetune_gb,
            "quant_inference_gb": quant_inference_gb,
            "quant_4bit_inference_gb": quant_4bit_inference_gb,
            "fits_training": fits_training,
            "fits_inference": fits_inference,
            "fits_quantized_inference": fits_quantized,
            "feasibility": {
                "hardware_total_vram_gb": hardware_gb,
                "safe_ceiling_gb": round(hardware_gb * 0.80, 2) if hardware_gb else None,
                "tight_ceiling_gb": round(hardware_gb * 0.92, 2) if hardware_gb else None,
                "fits_training": fits_training,
                "fits_full_finetune": fits_training,
                "fits_inference": fits_inference,
                "fits_quantized_inference": fits_quantized,
                "note": (
                    "Quantized inference size alone does not establish that a model fits for training."
                ),
            },
            "warnings": list(dict.fromkeys(warnings)),
            "errors": errors,
            "explanations": reasons,
            "breakdown": breakdown,
        }

    @classmethod
    def recommend(
        cls,
        target_params: Any,
        *,
        vocab_size: Optional[int] = None,
        architecture: Optional[Dict[str, Any]] = None,
        attention_type: Optional[str] = None,
        preferred_head_dim: Optional[int] = None,
        max_layers: Optional[int] = None,
        tie_word_embeddings: Optional[bool] = None,
        tolerance: float = DEFAULT_RELATIVE_TOLERANCE,
        hardware_total_vram_gb: Optional[float] = None,
        micro_batch_size: int = 4,
        seq_len: int = 2048,
        dtype: str = "bfloat16",
        optimizer: str = "muon_adamw",
        shortlist_size: int = SHORTLIST_SIZE,
    ) -> Dict[str, Any]:
        target = cls.parse_target(target_params)
        try:
            tolerance = float(tolerance)
        except (TypeError, ValueError, OverflowError):
            raise ArchitectureSearchError("tolerance must be a number between 0 and 0.25")
        if not 0.0 <= tolerance <= 0.25:
            raise ArchitectureSearchError("tolerance must be between 0 and 0.25")
        base = dict(architecture or {})
        if vocab_size is not None:
            base["vocab_size"] = int(vocab_size)
        if tie_word_embeddings is not None:
            base["tie_word_embeddings"] = bool(tie_word_embeddings)
        family = normalize_family(
            base.get("architecture_family") or base.get("architecture_type")
        )
        if family in ("mlp", "cnn"):
            raise ArchitectureSearchError(
                "Find Best currently searches transformer families; select a transformer architecture."
            )
        if base.get("layers_config") or base.get("layers"):
            raise ArchitectureSearchError(
                "Find Best does not reshape heterogeneous per-layer configs. "
                "Remove layers_config or search from a homogeneous transformer config."
            )

        vocab = max(128, min(int(base.get("vocab_size", 12288) or 12288), 300_000))
        try:
            max_seq = max(128, min(int(base.get("max_seq_len", 2048) or 2048), 131_072))
        except (TypeError, ValueError, OverflowError):
            max_seq = 2048
        try:
            requested_seq = max(128, min(int(seq_len or 2048), 131_072))
        except (TypeError, ValueError, OverflowError):
            requested_seq = 2048
        # The generated config must actually support the context used for the
        # memory estimate and requested by the caller.
        max_seq = max(max_seq, requested_seq)
        seq_len = requested_seq
        try:
            tolerance = float(tolerance)
        except (TypeError, ValueError, OverflowError):
            tolerance = 0.02
        if not math.isfinite(tolerance):
            tolerance = 0.02
        tolerance = max(0.0, min(tolerance, 0.25))
        try:
            layer_cap = max(LAYER_MIN, min(int(max_layers or LAYER_MAX), LAYER_MAX))
        except (TypeError, ValueError, OverflowError):
            layer_cap = LAYER_MAX
        use_local_conv = local_conv_enabled(base, family) and family not in ("mlp", "cnn")
        tie = bool(
            base.get("tie_word_embeddings", base.get("tied_embeddings", True))
        )
        kernel = conv_kernel_size(base)
        requested_mode = cls._requested_mode(base, attention_type)
        try:
            hardware_gb = (
                float(hardware_total_vram_gb) if hardware_total_vram_gb else None
            )
        except (TypeError, ValueError, OverflowError):
            hardware_gb = None
        if hardware_gb is not None and (
            not math.isfinite(hardware_gb) or hardware_gb <= 0
        ):
            hardware_gb = None

        hidden_start = (
            HIDDEN_MIN if target >= SMALL_TARGET_THRESHOLD else HIDDEN_MIN_SMALL
        )
        hidden_values: List[int] = []
        hidden = hidden_start
        while hidden <= HIDDEN_MAX:
            hidden_values.append(hidden)
            hidden += HIDDEN_STEP_SMALL if hidden < HIDDEN_STEP_LARGE_FROM else HIDDEN_STEP_LARGE
        if HIDDEN_MAX not in hidden_values:
            hidden_values.append(HIDDEN_MAX)

        candidates: List[Dict[str, Any]] = []
        evaluated = 0
        for d_model in hidden_values:
            head_layouts = cls._head_layouts(
                d_model, requested_mode, preferred_head_dim, base
            )
            if not head_layouts:
                continue
            for n_layers in range(LAYER_MIN, layer_cap + 1):
                for n_q, n_kv, d_h in head_layouts:
                    probe = ExactParameterModel(
                        cls._candidate_config(
                            base, family, vocab, d_model, n_layers, n_q, n_kv, d_h, 32,
                            use_local_conv, kernel, tie, max_seq,
                        )
                    )
                    per_unit = probe.n_layers * probe.ffn_coefficient()
                    if per_unit <= 0:
                        continue
                    ideal = (target - probe.backbone_fixed_parameters()) / per_unit
                    if ideal <= 0:
                        continue
                    # Keep the selected MLP close to the conventional 2.5-4x
                    # band. Very small budgets need a lower floor because the
                    # embedding and attention terms dominate; large budgets
                    # must not buy an exact parameter count solely by making a
                    # shallow model's FFN implausibly wide.
                    if target >= SMALL_TARGET_THRESHOLD:
                        soft_low = (2.2 if probe.is_gated else 2.5) * d_model
                        soft_high = 4.2 * d_model
                    else:
                        soft_low = (1.8 if probe.is_gated else 2.1) * d_model
                        soft_high = 5.0 * d_model
                    if ideal > soft_high:
                        continue
                    ideal = max(soft_low, ideal)
                    floor_dff = max(
                        MLP_MULTIPLE, int(ideal // MLP_MULTIPLE) * MLP_MULTIPLE
                    )
                    best_here = None
                    for d_ff in {floor_dff, floor_dff + MLP_MULTIPLE}:
                        if d_ff < MLP_MULTIPLE:
                            continue
                        config = cls._candidate_config(
                            base, family, vocab, d_model, n_layers, n_q, n_kv, d_h, d_ff,
                            use_local_conv, kernel, tie, max_seq,
                        )
                        model = ExactParameterModel(config)
                        score_info = cls._score(
                            model=model,
                            config=config,
                            target=target,
                            tolerance=tolerance,
                            hardware_gb=hardware_gb,
                            dtype=dtype,
                            micro_batch_size=micro_batch_size,
                            seq_len=seq_len,
                            optimizer=optimizer,
                        )
                        if score_info["errors"]:
                            continue
                        evaluated += 1
                        candidate = {
                            "config": config,
                            "model": model,
                            **score_info,
                        }
                        # Both widths are the same architecture; keep the one
                        # closest to the target, then prefer the better score.
                        key = (
                            abs(score_info["total"] - target),
                            score_info["penalty"],
                        )
                        if best_here is None or key < best_here[0]:
                            best_here = (key, candidate)
                    if best_here is not None:
                        candidates.append(best_here[1])

        # Honour an explicitly supplied architecture when it already lands on the
        # requested budget exactly. This keeps existing saved/template configs
        # stable instead of swapping them for a near-equivalent shape.
        anchor_keys = ("d_model", "n_layers", "n_q", "n_kv", "d_ff")
        anchor_model = None
        anchor_config: Optional[Dict[str, Any]] = None
        if all(key in base for key in anchor_keys):
            try:
                anchor_d_model = int(base["d_model"])
                anchor_n_q = int(base["n_q"])
                anchor_d_h = int(base.get("d_h") or anchor_d_model // max(1, anchor_n_q))
                anchor_config = cls._candidate_config(
                    base, family, vocab,
                    anchor_d_model, int(base["n_layers"]),
                    anchor_n_q, int(base["n_kv"]), anchor_d_h,
                    int(base["d_ff"]), use_local_conv, kernel, tie, max_seq,
                )
                anchor_model = ExactParameterModel(anchor_config)
                if (
                    requested_mode in ("mha", "gqa", "mqa")
                    and attention_layout(anchor_model.n_q, anchor_model.n_kv)
                    != requested_mode
                ):
                    # An exact saved config cannot override an explicit layout
                    # request; MHA/GQA/MQA must never be silently rewritten.
                    anchor_config = None
                    anchor_model = None
            except Exception:
                anchor_config = None
                anchor_model = None
        if anchor_config is not None and anchor_model is not None:
            anchor_delta = abs(anchor_model.total_parameters - target)
            if anchor_delta <= max(1, target * 1e-9):
                anchor_score = cls._score(
                    model=anchor_model,
                    config=anchor_config,
                    target=target,
                    tolerance=tolerance,
                    hardware_gb=hardware_gb,
                    dtype=dtype,
                    micro_batch_size=micro_batch_size,
                    seq_len=seq_len,
                    optimizer=optimizer,
                )
                if not anchor_score["errors"]:
                    evaluated += 1
                    candidates.append(
                        {
                            "config": anchor_config,
                            "model": anchor_model,
                            **anchor_score,
                            "_exact_anchor": True,
                        }
                    )

        if not candidates:
            raise ArchitectureSearchError(
                "No legal transformer configuration fits the requested search limits; "
                "widen max_layers or check the target parameter count."
            )

        candidates.sort(
            key=lambda c: (
                0 if c.get("_exact_anchor") else 1,
                # Scores within 0.001 are a practical tie. Prefer the layout
                # with fewer query heads in that case: at an equal score it has
                # lower attention metadata overhead and a wider head slice.
                round(c["penalty"], 3),
                c["model"].n_q,
                c["error"],
                abs(c["total"] - target),
                c["model"].total_parameters,
            )
        )

        limit = max(2, min(8, int(shortlist_size)))
        selected: List[Dict[str, Any]] = []

        def _shape_key(candidate: Dict[str, Any]) -> Tuple[int, int, int, int, int]:
            model = candidate["model"]
            return (
                model.d_model,
                model.n_layers,
                model.n_q,
                model.n_kv,
                model.d_ff,
            )

        selected_shapes = set()
        # Keep an exact previously-saved anchor first (backward compatibility).
        for candidate in candidates:
            if candidate.get("_exact_anchor"):
                selected.append(candidate)
                selected_shapes.add(_shape_key(candidate))
                break
        # Then guarantee one candidate per legal layout in auto mode, so the
        # shortlist is a genuine side-by-side comparison rather than four GQA
        # variants that happen to score best. Do not show the same physical
        # architecture twice when the exact anchor also appears in the grid.
        mode_order = (
            [requested_mode]
            if requested_mode in ("mha", "gqa", "mqa")
            else ["gqa", "mha", "mqa"]
        )
        for layout in mode_order:
            if len(selected) >= limit:
                break
            for candidate in candidates:
                shape = _shape_key(candidate)
                if shape in selected_shapes or candidate["layout"] != layout:
                    continue
                selected.append(candidate)
                selected_shapes.add(shape)
                break
        for candidate in candidates:
            if len(selected) >= limit:
                break
            shape = _shape_key(candidate)
            if shape not in selected_shapes:
                selected.append(candidate)
                selected_shapes.add(shape)
        selected.sort(
            key=lambda c: (
                0 if c.get("_exact_anchor") else 1,
                round(c["penalty"], 3),
                c["model"].n_q,
                c["error"],
            )
        )

        # Use the production memory estimator for the final shortlist. A failure
        # here is a real bug, not something to hide behind empty memory fields.
        from .estimator import MemoryEstimator

        for candidate in selected:
            memory = MemoryEstimator.estimate(
                candidate["config"],
                micro_batch_size=micro_batch_size,
                seq_len=seq_len,
                dtype=dtype,
                optimizer=optimizer,
                hardware_total_vram_gb=hardware_gb,
            )
            kv_cache_mb = float(candidate["kv_cache_mb"])
            memory["kv_cache_mb"] = round(kv_cache_mb, 2)
            memory["kv_cache_context_tokens"] = int(max(1, int(seq_len)))
            memory["inference_with_kv_vram_gb"] = round(candidate["inference_gb"], 2)
            memory["full_finetune_vram_gb"] = round(candidate["finetune_gb"], 2)
            memory["quantized_inference_vram_gb"] = round(
                candidate["quant_inference_gb"], 2
            )
            memory["quantized_4bit_inference_vram_gb"] = round(
                candidate["quant_4bit_inference_gb"], 2
            )
            if hardware_gb and hardware_gb > 0:
                safe = hardware_gb * 0.80
                memory["fits_training_vram"] = candidate["training_gb"] <= safe
                memory["fits_finetune_vram"] = candidate["finetune_gb"] <= safe
                memory["fits_inference_vram"] = candidate["inference_gb"] <= safe
                memory["fits_quantized_inference_vram"] = (
                    candidate["quant_4bit_inference_gb"] <= safe
                )
            candidate["memory"] = memory

        ranked: List[Dict[str, Any]] = []
        for index, candidate in enumerate(selected):
            model = candidate["model"]
            memory = candidate["memory"] or {}
            ranked.append(
                {
                    "rank": index + 1,
                    "selected": index == 0,
                    "config": candidate["config"],
                    "d_model": model.d_model,
                    "n_layers": model.n_layers,
                    "n_q": model.n_q,
                    "n_kv": model.n_kv,
                    "d_h": model.d_h,
                    "d_ff": model.d_ff,
                    "attention_type": candidate["layout"],
                    "estimated_parameters": candidate["total"],
                    "parameter_delta": int(candidate["total"]) - target,
                    "relative_error": round(candidate["error"], 6),
                    "within_tolerance": candidate["error"] <= tolerance,
                    "score": candidate["score"],
                    "penalty": candidate["penalty"],
                    "score_breakdown": candidate["score_breakdown"],
                    "score_details": candidate["score_details"],
                    "explanations": candidate["explanations"],
                    "warnings": candidate["warnings"],
                    "parameter_breakdown": candidate["breakdown"],
                    "kv_cache_efficiency": round(candidate["kv_ratio"], 6),
                    "estimated_kv_cache_mb": round(candidate["kv_cache_mb"], 2),
                    "estimated_training_vram_gb": round(candidate["training_gb"], 2),
                    "estimated_inference_vram_gb": round(candidate["inference_gb"], 2),
                    "estimated_finetune_vram_gb": round(candidate["finetune_gb"], 2),
                    "estimated_quantized_inference_vram_gb": round(
                        candidate["quant_inference_gb"], 2
                    ),
                    "estimated_quantized_4bit_inference_vram_gb": round(
                        candidate["quant_4bit_inference_gb"], 2
                    ),
                    "feasibility": candidate["feasibility"],
                    "memory": memory,
                    "ffn_ratio": round(candidate["ffn_ratio"], 3),
                    "d_model_over_depth": round(candidate["aspect"], 3),
                }
            )

        best = ranked[0]
        best_cfg = best["config"]
        notes = [
            f"Target {target:,} parameters; closest ranked plan is "
            f"{best['estimated_parameters']:,} ({best['relative_error'] * 100:.3f}% off).",
            f"Searched {evaluated:,} legal architectures across hidden sizes "
            f"{hidden_start}-{HIDDEN_MAX}, depth {LAYER_MIN}-{layer_cap}, "
            f"head dimensions {', '.join(str(h) for h in PREFERRED_HEAD_DIMS)} preferred, "
            f"and GQA KV groups {', '.join(str(k) for k in GQA_KV_HEAD_CHOICES)}.",
            f"Selected {best['attention_type'].upper()} with {best['n_q']} query heads, "
            f"{best['n_kv']} KV head(s) and head dimension {best['d_h']}.",
        ]
        if not best["within_tolerance"]:
            notes.append(
                f"No legal candidate landed inside the {tolerance * 100:.1f}% tolerance; "
                "the closest valid architecture is shown."
            )

        return {
            "source": cls.SOURCE,
            "target_parameters": target,
            "recommended_parameters": best["estimated_parameters"],
            "parameter_delta": best["parameter_delta"],
            "relative_error": best["relative_error"],
            "tolerance": tolerance,
            "within_tolerance": best["within_tolerance"],
            "attention_mode": best["attention_type"],
            "requested_attention_type": requested_mode,
            "score": best["score"],
            "score_kind": "quality_0_100",
            "score_definition": (
                "0-100 architecture quality; 100 is best. Each named penalty is "
                "subtracted from an exponential quality score, so higher is better "
                "and the raw penalty plus per-term explanations remain visible."
            ),
            "penalty": best["penalty"],
            "score_breakdown": best["score_breakdown"],
            "score_details": best["score_details"],
            "explanations": best["explanations"],
            "warnings": best["warnings"],
            "memory": best["memory"],
            "feasibility": best["feasibility"],
            "constraints": {
                "architecture_family": family,
                "attention_type": best["attention_type"],
                "n_q": best["n_q"],
                "n_kv": best["n_kv"],
                "d_h": best["d_h"],
                "n_kv_locked": requested_mode == "mqa",
                "tie_word_embeddings": bool(best_cfg["tie_word_embeddings"]),
                "use_local_conv": bool(best_cfg.get("use_local_conv", False)),
                "d_ff": best["d_ff"],
                "d_ff_ratio": best["ffn_ratio"],
                "preferred_head_dims": list(PREFERRED_HEAD_DIMS),
                "gqa_kv_head_choices": list(GQA_KV_HEAD_CHOICES),
                "hidden_range": [hidden_start, HIDDEN_MAX],
                "layer_range": [LAYER_MIN, layer_cap],
                "tolerance": tolerance,
            },
            "config": best_cfg,
            "candidates": ranked,
            "candidates_evaluated": evaluated,
            "notes": notes,
        }

