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
import json
import re
import time
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional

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

SPECIAL_TOKENS = ["<PAD>", "<BOS>", "<EOS>", "<UNK>"]
BYTE_TOKENS = [f"<0x{b:02X}>" for b in range(256)]
_WS_SPLIT_RE = re.compile(r"(\s+)")


def normalize_tamil(text: str) -> str:
    """Normalize Tamil Unicode (NFC) and remove stray ZWNJ/ZWJ characters."""
    text = unicodedata.normalize("NFC", text)
    return text.replace("\u200c", "").replace("\u200d", "")


def _build_default_vocab() -> Dict[str, int]:
    """Minimal lossless vocab: special tokens + 256 UTF-8 byte fallback tokens."""
    vocab: Dict[str, int] = {}
    for tok in SPECIAL_TOKENS + BYTE_TOKENS:
        vocab[tok] = len(vocab)
    return vocab


def _find_latest_ckpt(ckpt_dir: Path) -> Path:
    files = sorted(ckpt_dir.glob("vaagai_step_*.pt"))
    if not files:
        raise FileNotFoundError(f"No vaagai_step_*.pt checkpoints found in {ckpt_dir}")
    return files[-1]


class VaagaiTokenizer:
    """High-speed, Akshara-safe, Lossless Tamil Neural Tokenizer (Vaagai v2)."""

    def __init__(
        self,
        ckpt_path: Optional[str | Path] = None,
        device: Optional[str | torch.device] = None,
        threshold: float = 0.5,
        use_fp16: bool = True,
        vocab_path: Optional[str | Path] = None,
        normalize: bool = True,
    ):
        # Safe CPU/GPU fallback
        if device is not None:
            requested = torch.device(device)
            if requested.type == "cuda" and not torch.cuda.is_available():
                print("[VaagaiTokenizer] CUDA requested but not available; falling back to CPU.")
                self.device = torch.device("cpu")
            else:
                self.device = requested
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.threshold = threshold
        self.use_fp16 = bool(use_fp16 and self.device.type == "cuda")
        self.normalize = normalize

        path = Path(ckpt_path) if ckpt_path is not None else _find_latest_ckpt(VAAGAI_DIR / "checkpoints")
        try:
            ckpt = torch.load(str(path), map_location=self.device, weights_only=False)
        except RuntimeError as e:
            if self.device.type != "cpu":
                print(f"[VaagaiTokenizer] Failed to load on {self.device} ({e}); falling back to CPU.")
                self.device = torch.device("cpu")
                self.use_fp16 = False
                ckpt = torch.load(str(path), map_location=self.device, weights_only=False)
            else:
                raise

        self.cfg = VaagaiConfig(**ckpt["config"])
        self.step = int(ckpt["step"])
        self.ckpt_path = path

        self.model = VaagaiNeuralTokenizer(self.cfg).to(self.device)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()
        if self.use_fp16:
            self.model = self.model.half()

        # Vocab setup: load explicit vocab_path, default vaagai/vocab.json if present, else byte fallback vocab
        default_vocab_path = VAAGAI_DIR / "vocab.json"
        if vocab_path is not None:
            self.load_vocab(vocab_path)
        elif default_vocab_path.exists():
            self.load_vocab(default_vocab_path)
        else:
            self._set_vocab(_build_default_vocab())

    def _set_vocab(self, vocab: Dict[str, int]) -> None:
        # Ensure special tokens and byte fallback tokens exist
        merged = dict(vocab)
        for tok in SPECIAL_TOKENS + BYTE_TOKENS:
            if tok not in merged:
                merged[tok] = len(merged)
        self.vocab: Dict[str, int] = merged
        self.id_to_token: Dict[int, str] = {i: t for t, i in merged.items()}
        self.pad_id = merged["<PAD>"]
        self.bos_id = merged["<BOS>"]
        self.eos_id = merged["<EOS>"]
        self.unk_id = merged["<UNK>"]
        self._byte_token_ids = [merged[f"<0x{b:02X}>"] for b in range(256)]
        self._id_to_byte = {merged[f"<0x{b:02X}>"]: b for b in range(256)}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def load_vocab(self, path: str | Path) -> None:
        with open(path, "r", encoding="utf-8") as f:
            vocab = json.load(f)
        self._set_vocab(vocab)

    def save_vocab(self, path: str | Path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.vocab, f, ensure_ascii=False, indent=2)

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

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
        threshold: Optional[float] = None,
        normalize: Optional[bool] = None,
    ) -> List[int]:
        """Lossless encode to token IDs with UTF-8 byte fallback (0% <UNK>)."""
        if normalize if normalize is not None else self.normalize:
            text = normalize_tamil(text)

        ids: List[int] = []
        if add_bos:
            ids.append(self.bos_id)

        if text:
            # Split into whitespace vs non-whitespace runs so spaces/newlines are preserved losslessly
            parts = _WS_SPLIT_RE.split(text)
            non_ws = [p for i, p in enumerate(parts) if i % 2 == 0 and p]
            tok_lists = self.tokenize_batch(non_ws, batch_size=64, threshold=threshold) if non_ws else []
            non_ws_idx = 0

            for i, part in enumerate(parts):
                if not part:
                    continue
                if i % 2 == 1:
                    chunks = [part]
                else:
                    chunks = tok_lists[non_ws_idx]
                    non_ws_idx += 1

                for ch in chunks:
                    tid = self.vocab.get(ch)
                    if tid is not None:
                        ids.append(tid)
                    else:
                        # Byte fallback -> 0% <UNK>
                        for b in ch.encode("utf-8"):
                            ids.append(self._byte_token_ids[b])

        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        """Exact lossless decode from token IDs back to string."""
        special_ids = {self.pad_id, self.bos_id, self.eos_id, self.unk_id}
        out_parts: List[str] = []
        byte_buf = bytearray()

        def flush_bytes() -> None:
            if byte_buf:
                out_parts.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        for tid in ids:
            b = self._id_to_byte.get(tid)
            if b is not None:
                byte_buf.append(b)
                continue
            flush_bytes()
            if skip_special_tokens and tid in special_ids:
                continue
            tok = self.id_to_token.get(tid)
            if tok is not None:
                out_parts.append(tok)

        flush_bytes()
        return "".join(out_parts)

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
