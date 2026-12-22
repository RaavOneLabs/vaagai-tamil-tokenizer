"""
Vaagai v1 — Akshara-Safe Tamil Dynamic Boundary Neural Tokenizer.

Usage:
    from vaagai import VaagaiTokenizer
    tok = VaagaiTokenizer()
    tokens = tok.tokenize("வணக்கம் நண்பா! இன்று என்ன படிக்கலாம்?")
"""

from .model import (
    BYTE_BOS,
    BYTE_EOS,
    BYTE_PAD,
    BYTE_VOCAB_SIZE,
    VaagaiConfig,
    VaagaiNeuralTokenizer,
    compute_akshara_boundary_mask,
)
from .tokenizer import VaagaiTokenizer

__all__ = [
    "VaagaiTokenizer",
    "VaagaiNeuralTokenizer",
    "VaagaiConfig",
    "compute_akshara_boundary_mask",
    "BYTE_PAD",
    "BYTE_BOS",
    "BYTE_EOS",
    "BYTE_VOCAB_SIZE",
]
