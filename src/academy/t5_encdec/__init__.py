"""Dedicated pretrained Encoder-Decoder (Flan-T5-Small) runtime for NeuralFoundry Academy Lesson 3."""

from .t5_config import DEFAULT_T5_MODEL_ID, T5EncDecConfig

__all__ = [
    "DEFAULT_T5_MODEL_ID",
    "T5EncDecConfig",
    "T5EncDecRuntime",
    "get_t5_encdec_runtime",
]


def __getattr__(name: str):
    if name in ("T5EncDecRuntime", "get_t5_encdec_runtime"):
        from . import t5_runtime

        return getattr(t5_runtime, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
