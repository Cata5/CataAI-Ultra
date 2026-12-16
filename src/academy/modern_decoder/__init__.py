"""Dedicated pretrained Modern Decoder (Llama / SmolLM2-135M) runtime for NeuralFoundry Academy."""

from .modern_config import DEFAULT_MODERN_MODEL_ID, ModernDecoderConfig

__all__ = [
    "DEFAULT_MODERN_MODEL_ID",
    "ModernDecoderConfig",
    "ModernDecoderRuntime",
    "get_modern_decoder_runtime",
]


def __getattr__(name: str):
    if name in ("ModernDecoderRuntime", "get_modern_decoder_runtime"):
        from . import modern_runtime

        return getattr(modern_runtime, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
