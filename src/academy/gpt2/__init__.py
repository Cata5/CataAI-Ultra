"""Dedicated pretrained GPT-2 Small runtime for NeuralFoundry Academy."""

from .gpt2_config import DEFAULT_MODEL_ID, Gpt2Config

__all__ = [
    "AcademyBusyError",
    "AcademySuspendedError",
    "DEFAULT_MODEL_ID",
    "Gpt2Config",
    "Gpt2LoadError",
    "Gpt2MemoryManager",
    "Gpt2Runtime",
    "LoadedGpt2Bundle",
    "get_gpt2_runtime",
]


def __getattr__(name: str):
    if name in ("Gpt2LoadError", "LoadedGpt2Bundle"):
        from . import gpt2_loader

        return getattr(gpt2_loader, name)
    if name in ("AcademyBusyError", "AcademySuspendedError", "Gpt2MemoryManager"):
        from . import gpt2_memory_manager

        return getattr(gpt2_memory_manager, name)
    if name in ("Gpt2Runtime", "get_gpt2_runtime"):
        from . import gpt2_runtime

        return getattr(gpt2_runtime, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
