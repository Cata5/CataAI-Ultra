"""General Causal LM Tokenizer package.

Milestone 1 for General Causal LM 48.5M Bilingual SLM.
Exports ModelTokenizer, SPECIAL_TOKENS, and DEFAULT_VOCAB_SIZE.
"""

from src.tokenizer.tokenizer import (
    DEFAULT_VOCAB_SIZE,
    SPECIAL_TOKENS,
    ModelTokenizer,
)

__all__ = [
    "DEFAULT_VOCAB_SIZE",
    "SPECIAL_TOKENS",
    "ModelTokenizer",
]
