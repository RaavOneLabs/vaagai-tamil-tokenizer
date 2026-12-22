"""
Vaagai v1 Public Tokenizer API (Fast Batched GPU + FP16 + Akshara-Safe)
------------------------------------------------------------------------
Clean drop-in API wrapping the trained Vaagai neural checkpoint:

    from vaagai.tokenizer import VaagaiTokenizer
    tok = VaagaiTokenizer()
    tok.tokenize("வணக்கம் நண்பா! இன்று என்ன படிக்கலாம்?")
    tok.tokenize_batch(list_of_texts, batch_size=32)

Run built-in 500-line speed benchmark:
    python vaagai/tokenizer.py
"""

import glob
import time
import unicodedata
from pathlib import Path
from typing import List, Optional

import torch

VAAGAI_DIR = Path(__file__).resolve().parent
import sys
if str(VAAGAI_DIR) not in sys.path:
    sys.path.insert(0, str(VAAGAI_DIR))

from model import (
    BYTE_BOS,
    BYTE_EOS,
    BYTE_PAD,
    VaagaiConfig,
    VaagaiNeuralTokenizer,
)


def _find_latest_ckpt(ckpt_dir: Path) -> Path:
    files = sorted(ckpt_dir.glob("vaagai_step_*.pt"))
    if not files:
        raise FileNotFoundError(f"No vaagai_step_*.pt checkpoints found in {ckpt_dir}")
    return files[-1]


class VaagaiTokenizer:
    """High-speed, Akshara-safe Tamil Neural Tokenizer (Vaagai v1)."""

    def __init__(
        self,
        ckpt_path: Optional[str | Path] = None,
        device: Optional[str | torch.device] = None,
        threshold: float = 0.5,
        use_fp16: bool = True,
    ):
        self.device = torch.device(device) if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.threshold = threshold
        self.use_fp16 = bool(use_fp16 and self.device.type == "cuda")

        path = Path(ckpt_path) if ckpt_path is not None else _find_latest_ckpt(VAAGAI_DIR / "checkpoints")
        ckpt = torch.load(str(path), map_location=self.device, weights_only=False)
        self.cfg = VaagaiConfig(**ckpt["config"])
        self.step = int(ckpt["step"])
        self.ckpt_path = path

        self.model = VaagaiNeuralTokenizer(self.cfg).to(self.device)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()
        if self.use_fp16:
            self.model = self.model.half()

    @staticmethod
    def _split_text_from_probs(text: str, probs: List[float], threshold: float) -> List[str]:
        chunks: List[str] = []
        cur = ""
        byte_idx = 0
        for ch in text:
            cb = ch.encode("utf-8")
            is_combining = unicodedata.category(ch).startswith("M")
            if probs[byte_idx] >= threshold and not is_combining and cur:
                chunks.append(cur)
                cur = ""
            cur += ch
            byte_idx += len(cb)
        if cur:
            chunks.append(cur)
        return chunks

    @torch.no_grad()
    def tokenize(self, text: str, threshold: Optional[float] = None) -> List[str]:
        if not text:
            return []
        return self.tokenize_batch([text], batch_size=1, threshold=threshold)[0]

    @classmethod
    def from_pretrained(cls, ckpt_path: Optional[str | Path] = None, **kwargs) -> "VaagaiTokenizer":
        """Hugging Face-style convenience loader for VaagaiTokenizer."""
        return cls(ckpt_path=ckpt_path, **kwargs)

    @torch.no_grad()
    def tokenize_batch(
        self,
        texts: List[str],
        batch_size: int = 64,
        threshold: Optional[float] = None,
    ) -> List[List[str]]:
        """Fast batched GPU tokenization with optional FP16."""
        thr = self.threshold if threshold is None else threshold
        results: List[List[str]] = []

        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            raws = [[BYTE_BOS] + list(t.encode("utf-8")) + [BYTE_EOS] for t in batch]
            raw_lens = [len(r) - 2 for r in raws]
            max_len = max(len(r) for r in raws)

            x = torch.full((len(batch), max_len), BYTE_PAD, dtype=torch.long, device=self.device)
            for i, r in enumerate(raws):
                x[i, : len(r)] = torch.tensor(r, dtype=torch.long, device=self.device)

            _, p_full, _ = self.model.encode_bytes(x)
            p_cpu = p_full.float().cpu().tolist()

            for text, rlen, probs in zip(batch, raw_lens, p_cpu):
                if rlen == 0:
                    results.append([])
                else:
                    results.append(self._split_text_from_probs(text, probs[1 : 1 + rlen], thr))

        return results


if __name__ == "__main__":
    tok = VaagaiTokenizer(use_fp16=True)
    bench_file = VAAGAI_DIR / "data" / "raw" / "tamil_part_00200.txt"
    lines = [
        l.strip() for l in bench_file.open(encoding="utf-8", errors="replace")
        if 30 <= len(l.strip()) <= 200
    ][:500]
    tw = sum(len(l.split()) for l in lines)
    tb = sum(len(l.encode("utf-8")) for l in lines)

    # Warmup
    _ = tok.tokenize_batch(lines[:16], batch_size=16)
    if tok.device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.time()
    all_toks = tok.tokenize_batch(lines, batch_size=32)
    if tok.device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.time() - t0

    n_toks = sum(len(t) for t in all_toks)
    broken = sum(
        1 for ts in all_toks for t in ts if t and unicodedata.category(t[0]).startswith("M")
    )
    print(f"VaagaiTokenizer step={tok.step} | device={tok.device} | fp16={tok.use_fp16}")
    print(f"500 lines | tokens={n_toks} | {n_toks/tw:.3f} tok/word | {tb/n_toks:.2f} B/tok | broken={broken} | time={dt:.3f}s")
