---
language:
- ta
tags:
- tamil
- tokenizer
- neural-tokenizer
- llm
- byte-level
- akshara-safe
- paandiya
license: apache-2.0
---

<div align="center">

# 🔥 Vaagai v1 — Akshara-Safe Tamil Neural Tokenizer

**A fast, lightweight (`1.84M` params, `14.55 MB`) dynamic boundary neural tokenizer built for Tamil LLMs — part of the [Paandiya](https://huggingface.co/RaavOne) Tamil AI family.**

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Parameters](https://img.shields.io/badge/Params-1.84M-success.svg)]()
[![Model Size](https://img.shields.io/badge/Size-14.55_MB-orange.svg)]()
[![Broken Tamil Graphemes](https://img.shields.io/badge/Broken_Tamil_Letters-0%25-brightgreen.svg)]()
[![Language](https://img.shields.io/badge/Language-Tamil_%7C_Code_%7C_Math-purple.svg)]()

</div>

---

## ✨ Why Vaagai v1?

Standard BPE tokenizers split Tamil letters across UTF-8 bytes or combining vowel signs (`ி`, `்`), inflating token counts and wasting LLM context windows. **Vaagai v1** solves this with a learned neural boundary router and a hard GPU Akshara-safety mask:

| Feature | Detail |
|---|---|
| **0% Broken Tamil Letters** | Hard GPU mask blocks UTF-8 continuation bytes (`0x80..0xBF`) & Tamil combining marks/pulli (`U+0BBE..U+0BCD`, `U+0BD7`) |
| **Byte-Level (`259` vocab)** | `0%` `[UNK]` on Tamil, English, Maths, Science, and Code |
| **Tiny Footprint** | Only **`1.84M` params (`14.55 MB`)** — saves `~129M` embedding params vs a 64k BPE vocab in a 1B LLM (`d_model=2048`) |
| **Fast Batched FP16 GPU** | **`0.30s`** for 500 real Tamil lines on CUDA |

---

## 📊 Verified Benchmark (500 Real Tamil Lines)

> **Dataset:** `6,049` words | `148,273` UTF-8 bytes (identical lines across all tokenizers)

| Tokenizer | Type | Tokens ↓ | Fertility (`tok/word`) ↓ | Compression (`B/tok`) ↑ | Broken `ி`/`்` ↓ | Time |
|---|---|---:|---:|---:|---:|---:|
| **🏆 Vaagai-38000 (Ours)** | Neural (`1.84M`) | **9,519** | **1.574** | **15.58** | **0** | `0.304s` |
| `zhagaramlabs/ezhuthu-64k` | 64k BPE | 10,751 | 1.777 | 13.79 | 0 | `0.183s` |
| `Timegravity/tamil-lm-2b-base` | SentencePiece | 10,926 | 1.806 | 13.57 | 569 | `0.240s` |
| Standard BPE (`8k`) | 8k BPE | 13,129 | 2.170 | 11.29 | 1,769 | `0.111s` |

* **-11.5%** fewer tokens vs `zhagaramlabs/ezhuthu-64k`
* **-12.9%** fewer tokens vs `Timegravity/tamil-lm-2b-base` (**0** vs **569** broken Tamil letters!)
* **-27.5%** fewer tokens vs Standard 8k BPE (**0** vs **1,769** broken Tamil letters!)

Reproduce locally:
```bash
python benchmark_compare.py --lines 500
```

---

## 🧪 Example Tokenizations

```text
Input  : அகர முதல எழுத்தெல்லாம் ஆதி பகவன் முதற்றே உலகு.
Tokens : அகர |  முதல |  எழுத்தெல்லாம் |  ஆதி |  பகவன் |  முதற்றே |  உலகு | .

Input  : சென்னையில் மழை பெய்ததால் போக்குவரத்து நெரிசல் ஏற்பட்டது.
Tokens : சென்னை | யில் |  மழை |  பெய்ததால் |  போக்குவரத்து |  நெரிசல் |  ஏற்பட்டது | .

Input  : பாண்டியா ஒரு தமிழ் செயற்கை நுண்ணறிவு மாதிரி ஆகும்.
Tokens : பாண்டியா |  ஒரு |  தமிழ் |  செயற்கை |  நுண்ணறிவு |  மாதிரி |  ஆகும் | .
```

---

## 🚀 Quick Start

```python
from vaagai import VaagaiTokenizer

tok = VaagaiTokenizer.from_pretrained("checkpoints/vaagai_step_0038000.pt")

# Single sentence
print(tok.tokenize("வணக்கம் நண்பா! இன்று என்ன படிக்கலாம்?"))

# Fast batched FP16 GPU
print(tok.tokenize_batch([
    "தமிழ் மொழி மிகவும் அழகானது.",
    "அறிவியல் மற்றும் கணிதம்.",
], batch_size=64))
```

---

## 📄 License & Author

Released under **Apache-2.0** by **RaavOne (`RaavOneLabs`)** — free for open-source research and commercial Tamil AI projects.
