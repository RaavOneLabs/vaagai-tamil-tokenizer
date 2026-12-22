"""
Reusable Tamil LLM Tokenizer Benchmark
--------------------------------------
Compares Vaagai (neural dynamic boundary) against other Tamil tokenizers
on identical real Tamil lines:
- Total tokens (lower = longer effective LLM context window)
- Fertility (tokens / word, lower = better)
- Bytes / token (higher = better compression)
- Broken Tamil graphemes (combining mark M* at token start, target = 0)
- Latency (seconds)

Run (from repo root or vaagai/):
    python vaagai/benchmark_compare.py --lines 500
"""

import argparse
import sys
import time
import unicodedata
from pathlib import Path

VAAGAI_DIR = Path(__file__).resolve().parent
REPO_ROOT = VAAGAI_DIR.parent
if str(VAAGAI_DIR) not in sys.path:
    sys.path.insert(0, str(VAAGAI_DIR))

from tokenizers import Tokenizer
from transformers import AutoTokenizer

from tokenizer import VaagaiTokenizer


def count_broken(tokens: list[str]) -> int:
    return sum(1 for t in tokens if t and unicodedata.category(t[0]).startswith("M"))


def main():
    p = argparse.ArgumentParser(description="Compare Tamil LLM tokenizers on identical data")
    p.add_argument("--data", type=str, default=str(VAAGAI_DIR / "data" / "raw" / "tamil_part_00200.txt"))
    p.add_argument("--lines", type=int, default=500)
    p.add_argument("--batch_size", type=int, default=64)
    args = p.parse_args()

    lines = [
        l.strip()
        for l in Path(args.data).open(encoding="utf-8", errors="replace")
        if 30 <= len(l.strip()) <= 200
    ][: args.lines]
    tw = sum(len(l.split()) for l in lines)
    tb = sum(len(l.encode("utf-8")) for l in lines)

    print(f"Benchmark: {len(lines)} real Tamil lines | {tw} words | {tb} bytes\n")
    print(f"| Tokenizer | Tokens | tok/word | B/tok | Broken | Time |")
    print(f"|---|---:|---:|---:|---:|---:|")

    # 1. Vaagai (FP16 batched GPU)
    vt = VaagaiTokenizer.from_pretrained(use_fp16=True)
    _ = vt.tokenize_batch(lines[:16], batch_size=16)
    t0 = time.time()
    out = vt.tokenize_batch(lines, batch_size=args.batch_size)
    dt = time.time() - t0
    nt = sum(len(x) for x in out)
    nb = sum(count_broken(x) for x in out)
    print(f"| **Vaagai-{vt.step} (Neural)** | {nt} | {nt/tw:.3f} | {tb/nt:.2f} | {nb} | {dt:.3f}s |")

    # 2. Local Standard BPE (8k)
    bpe_path = REPO_ROOT / "tokenizer.json"
    if bpe_path.exists():
        bpe = Tokenizer.from_file(str(bpe_path))
        t0 = time.time()
        nt = nb = 0
        for s in lines:
            ts = bpe.encode(s).tokens
            nt += len(ts)
            nb += count_broken(ts)
        dt = time.time() - t0
        print(f"| Standard BPE (8k) | {nt} | {nt/tw:.3f} | {tb/nt:.2f} | {nb} | {dt:.3f}s |")

    # 3. Hugging Face Tamil tokenizers
    for name in ["zhagaramlabs/ezhuthu-64k", "Timegravity/tamil-lm-2b-base"]:
        try:
            tz = AutoTokenizer.from_pretrained(name)
            t0 = time.time()
            nt = nb = 0
            for s in lines:
                ts = [tz.decode([i]) for i in tz(s, add_special_tokens=False)["input_ids"]]
                nt += len(ts)
                nb += count_broken(ts)
            dt = time.time() - t0
            print(f"| {name} | {nt} | {nt/tw:.3f} | {tb/nt:.2f} | {nb} | {dt:.3f}s |")
        except Exception as e:
            print(f"| {name} | SKIP | - | - | - | {type(e).__name__} |")


if __name__ == "__main__":
    main()
