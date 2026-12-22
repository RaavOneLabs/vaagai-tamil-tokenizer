---
language:
  - ta
license: apache-2.0
tags:
  - tamil
  - tamil-tokenizer
  - tokenizer
  - tamil-nlp
  - neural-tokenizer
  - byte-level
  - unicode
  - llm
---

<div align="center">

# VAAGAI v1

### Tamil Neural Tokenizer

**A lightweight neural tokenizer built to preserve Tamil character integrity and learn dynamic token boundaries.**

Part of the **[Paandiya Tamil-First AI Family](https://huggingface.co/RaavOne)** · By RaavOneLabs

[![License](https://img.shields.io/badge/License-Apache--2.0-641C2B?style=for-the-badge)](https://opensource.org/licenses/Apache-2.0)
[![Parameters](https://img.shields.io/badge/Parameters-1.84M-C6A15B?style=for-the-badge)]()
[![Size](https://img.shields.io/badge/Model%20Size-14.55%20MB-68795A?style=for-the-badge)]()
[![Language](https://img.shields.io/badge/Language-Tamil-30231D?style=for-the-badge)]()
[![Architecture](https://img.shields.io/badge/Architecture-Neural-473B63?style=for-the-badge)]()

</div>

---

## 🌿 What is Vaagai?

**Vaagai is a Tamil neural tokenizer that learns how to divide text into smaller token segments while protecting important Tamil character boundaries.**

A tokenizer is the first step in how a language model processes text. It converts written text into smaller units called tokens.

For Tamil, this process needs special care. Vowels, consonants, vowel signs, and pulli marks combine to represent written characters. Splitting these structures incorrectly can produce undesirable token boundaries.

Vaagai takes a byte-level approach and combines neural boundary prediction with a character-boundary safety mechanism.

<details>
<summary><strong>Why does this matter?</strong></summary>

A tokenizer affects how much text a language model can process within its context window.

A tokenizer that produces fewer tokens on a given dataset may allow more text to fit within the same token budget. However, token efficiency alone does not determine language-model quality.

Vaagai explores whether learned segmentation can improve token efficiency while preserving Tamil text integrity.

</details>

---

## ✨ Vaagai at a Glance

<div align="center">

|  |  |  |
|:---:|:---:|:---:|
| **1.84M** | **14.55 MB** | **259** |
| Parameters | Reported model size | Vocabulary IDs |

| Feature | Description |
|---|---|
| Primary language | Tamil |
| Tokenization approach | Neural, byte-level |
| Boundary prediction | Learned dynamic boundaries |
| Character protection | Configured boundary-safety mechanism |
| GPU inference | Batched FP16 on CUDA |
| AI family | Paandiya Tamil-First AI |
| License | Apache-2.0 |

</div>

---

## 🚀 Why Vaagai?

### 01 — Tamil-first design

Designed specifically for Tamil text, with attention to Unicode encoding and Tamil character structure.

### 02 — Byte-level processing

Uses 256 possible byte values alongside three special token IDs, giving a vocabulary of 259 IDs.

### 03 — Learned token boundaries

A neural boundary router predicts where text should be segmented instead of relying exclusively on a fixed subword vocabulary.

### 04 — Lightweight architecture

The reported model contains 1.84 million parameters, making it compact compared with many large language-model components.

### 05 — Token efficiency

In the reported 500-line Tamil benchmark, Vaagai generated fewer tokens than the three selected baseline tokenizers.

### 06 — Open-source research

Released under Apache-2.0 for research and development, subject to the license terms.

---

## 🧠 How Vaagai Works

The pipeline can be understood in five steps:

<div align="center">

<svg xmlns="http://www.w3.org/2000/svg" width="100%" viewBox="0 0 640 520" role="img" aria-labelledby="vaagai-title vaagai-desc">
  <title id="vaagai-title">Vaagai Tamil Neural Tokenizer Architecture</title>
  <desc id="vaagai-desc">Tamil input passes through UTF-8 byte encoding, a causal convolutional encoder, a neural boundary router, a character boundary safety mechanism, and dynamic token segmentation.</desc>
  <rect x="1" y="1" width="638" height="518" rx="18" fill="#FFF8ED" stroke="#E6D7BF"/>
  <text x="320" y="32" font-size="17" font-weight="700" text-anchor="middle" fill="#641C2B">VAAGAI v1 · TOKENIZATION PIPELINE</text>
  <rect x="100" y="52" width="440" height="54" rx="10" fill="#641C2B"/>
  <text x="320" y="75" font-size="14" font-weight="700" text-anchor="middle" fill="#FFF8ED">01 · Tamil Input Text</text>
  <text x="320" y="93" font-size="12" text-anchor="middle" fill="#FFF8ED">வணக்கம் நண்பா!</text>
  <path d="M320 106 V128" stroke="#C6A15B" stroke-width="3" fill="none"/>
  <path d="M313 121 L320 129 L327 121" stroke="#C6A15B" stroke-width="3" fill="none"/>
  <rect x="100" y="132" width="440" height="50" rx="10" fill="#F0E2C9" stroke="#C6A15B"/>
  <text x="320" y="153" font-size="14" font-weight="700" text-anchor="middle" fill="#30231D">02 · UTF-8 Byte Encoding</text>
  <text x="320" y="170" font-size="12" text-anchor="middle" fill="#30231D">256 byte values + 3 special IDs</text>
  <path d="M320 182 V204" stroke="#C6A15B" stroke-width="3" fill="none"/>
  <path d="M313 197 L320 205 L327 197" stroke="#C6A15B" stroke-width="3" fill="none"/>
  <rect x="100" y="208" width="440" height="50" rx="10" fill="#E3E8F0" stroke="#7C8AA5"/>
  <text x="320" y="229" font-size="14" font-weight="700" text-anchor="middle" fill="#30231D">03 · Byte-Level Encoder</text>
  <text x="320" y="246" font-size="12" text-anchor="middle" fill="#30231D">Causal Conv1D · Local context features</text>
  <path d="M320 258 V280" stroke="#C6A15B" stroke-width="3" fill="none"/>
  <path d="M313 273 L320 281 L327 273" stroke="#C6A15B" stroke-width="3" fill="none"/>
  <rect x="100" y="284" width="440" height="50" rx="10" fill="#E6EEDC" stroke="#68795A"/>
  <text x="320" y="305" font-size="14" font-weight="700" text-anchor="middle" fill="#30231D">04 · Neural Boundary Router</text>
  <text x="320" y="322" font-size="12" text-anchor="middle" fill="#30231D">Predicts token boundary positions</text>
  <path d="M320 334 V356" stroke="#C6A15B" stroke-width="3" fill="none"/>
  <path d="M313 349 L320 357 L327 349" stroke="#C6A15B" stroke-width="3" fill="none"/>
  <rect x="100" y="360" width="440" height="50" rx="10" fill="#F4DFD8" stroke="#B66B59"/>
  <text x="320" y="381" font-size="14" font-weight="700" text-anchor="middle" fill="#641C2B">05 · Character-Boundary Safety</text>
  <text x="320" y="398" font-size="12" text-anchor="middle" fill="#641C2B">Blocks configured invalid split positions</text>
  <path d="M320 410 V432" stroke="#C6A15B" stroke-width="3" fill="none"/>
  <path d="M313 425 L320 433 L327 425" stroke="#C6A15B" stroke-width="3" fill="none"/>
  <rect x="100" y="436" width="440" height="54" rx="10" fill="#30231D"/>
  <text x="320" y="459" font-size="14" font-weight="700" text-anchor="middle" fill="#FFF8ED">Dynamic Token Segmentation</text>
  <text x="320" y="477" font-size="12" text-anchor="middle" fill="#C6A15B">Final token sequence</text>
</svg>

</div>

### Architecture explained

| Stage | What it does |
|---|---|
| UTF-8 encoding | Converts the input text into byte values. |
| Byte encoder | Extracts local contextual features using causal convolution. |
| Boundary router | Predicts potential token boundaries. |
| Safety mechanism | Blocks configured invalid boundary positions. |
| Segmentation | Produces the final token sequence. |

The diagram describes the high-level architecture. Exact implementation details and guarantees depend on the model code and validation procedure.

---

## 📊 Benchmark Results

### Evaluation on 500 real Tamil lines

The following results are from the reported benchmark run using identical input lines across the compared tokenizers.

**Dataset statistics**

- 500 Tamil lines
- 6,049 words
- 148,273 UTF-8 bytes

### Tokenizer comparison

| Tokenizer | Type | Tokens ↓ | Tokens/word ↓ | Bytes/token ↑ | Broken marks ↓ | Time |
|---|---|---:|---:|---:|---:|---:|
| **Vaagai-38000** | Neural, 1.84M params | **9,519** | **1.574** | **15.58** | **0** | 0.304 s |
| `zhagaramlabs/ezhuthu-64k` | 64k BPE | 10,751 | 1.777 | 13.79 | 0 | 0.183 s |
| `Timegravity/tamil-lm-2b-base` | SentencePiece | 10,926 | 1.806 | 13.57 | 569 | 0.240 s |
| Standard BPE (8k) | BPE | 13,129 | 2.170 | 11.29 | 1,769 | 0.111 s |

### Results visualized

<svg xmlns="http://www.w3.org/2000/svg" width="100%" viewBox="0 0 640 290" role="img" aria-labelledby="chart-title chart-desc">
  <title id="chart-title">Tokenizer token-count comparison</title>
  <desc id="chart-desc">Reported token counts: Vaagai 9519, Ezhuthu 10751, SentencePiece 10926, and standard 8k BPE 13129.</desc>
  <rect x="1" y="1" width="638" height="288" rx="14" fill="#FFF8ED" stroke="#E6D7BF"/>
  <text x="24" y="30" font-size="16" font-weight="700" fill="#30231D">Token count · lower is better</text>
  <text x="24" y="49" font-size="11" fill="#6D6257">500 Tamil lines · Reported benchmark</text>
  <g font-size="12" fill="#30231D">
    <text x="24" y="91">Vaagai</text>
    <text x="24" y="143">Ezhuthu-64k</text>
    <text x="24" y="195">SentencePiece</text>
    <text x="24" y="247">Standard BPE</text>
  </g>
  <g>
    <rect x="145" y="70" width="340" height="29" rx="5" fill="#641C2B"/>
    <rect x="145" y="122" width="384" height="29" rx="5" fill="#C6A15B"/>
    <rect x="145" y="174" width="390" height="29" rx="5" fill="#8995A6"/>
    <rect x="145" y="226" width="469" height="29" rx="5" fill="#68795A"/>
  </g>
  <g font-size="12" font-weight="700" fill="#30231D">
    <text x="493" y="89">9,519</text>
    <text x="537" y="141">10,751</text>
    <text x="543" y="193">10,926</text>
    <text x="590" y="245">13,129</text>
  </g>
</svg>

### Key findings

- **11.5% fewer tokens** than the Ezhuthu-64k baseline.
- **12.9% fewer tokens** than the SentencePiece baseline.
- **27.5% fewer tokens** than standard 8k BPE.
- **Zero broken Tamil marks** reported for Vaagai under the benchmark's validation method.

Vaagai produced fewer tokens than the listed baselines, but its measured runtime was slower than the alternatives in this run. Token efficiency, segmentation quality, and speed are separate evaluation criteria.

### Reproduce the benchmark

```bash
python benchmark_compare.py --lines 500
```

Run this command in the project environment with the required checkpoints and dependencies installed.

---

## 🔤 Tamil Tokenization Examples

### Example 1 — Classical Tamil

**Input**

```text
அகர முதல எழுத்தெல்லாம் ஆதி பகவன் முதற்றே உலகு.
```

**Output**

```text
அகர | முதல | எழுத்தெல்லாம் | ஆதி | பகவன் | முதற்றே | உலகு | .
```

### Example 2 — Modern Tamil

**Input**

```text
சென்னையில் மழை பெய்ததால் போக்குவரத்து நெரிசல் ஏற்பட்டது.
```

**Output**

```text
சென்னை | யில் | மழை | பெய்ததால் | போக்குவரத்து | நெரிசல் | ஏற்பட்டது | .
```

### Example 3 — Tamil AI

**Input**

```text
பாண்டியா ஒரு தமிழ் செயற்கை நுண்ணறிவு மாதிரி ஆகும்.
```

**Output**

```text
பாண்டியா | ஒரு | தமிழ் | செயற்கை | நுண்ணறிவு | மாதிரி | ஆகும் | .
```

These examples illustrate the expected output format; the actual segmentation should be verified against the published checkpoint.

---

## ⚡ Quick Start

### Tokenize a single sentence

```python
from vaagai import VaagaiTokenizer

tokenizer = VaagaiTokenizer.from_pretrained(
    "checkpoints/vaagai_step_0038000.pt"
)

text = "வணக்கம் நண்பா! இன்று என்ன படிக்கலாம்?"

tokens = tokenizer.tokenize(text)

print(tokens)
```

### Batch tokenization

```python
from vaagai import VaagaiTokenizer

tokenizer = VaagaiTokenizer.from_pretrained(
    "checkpoints/vaagai_step_0038000.pt"
)

sentences = [
    "தமிழ் மொழி மிகவும் அழகானது.",
    "அறிவியல் மற்றும் கணிதம்.",
    "செயற்கை நுண்ணறிவு வேகமாக வளர்கிறது.",
]

results = tokenizer.tokenize_batch(
    sentences,
    batch_size=64,
)

for text, tokens in zip(sentences, results):
    print("Input :", text)
    print("Tokens:", tokens)
```

**Note:** These examples assume the stated Python API and checkpoint path are available in your repository. Follow your implementation's device and precision settings for GPU inference.

---

## 🎯 Use Cases

Vaagai is designed for research and development in:

- Tamil language models (LLMs)
- Tamil NLP pipelines
- Tamil text preprocessing
- Neural tokenization research
- Unicode-aware text segmentation
- Tamil-English code-mixed text experiments

Performance should be evaluated independently for each downstream task.

---

## 🛣️ Roadmap

- [x] Byte-level text representation
- [x] Neural dynamic-boundary prediction
- [x] Character-boundary safety mechanism
- [x] Benchmark comparison on 500 Tamil lines
- [ ] Expanded Tamil morphology evaluation
- [ ] Larger and more diverse Tamil benchmarks
- [ ] Tamil-English code-mixed evaluation
- [ ] Standardized package installation
- [ ] Integration with Paandiya language models

---

## 🏛️ Paandiya Tamil-First AI Family

**Vaagai** is a tokenizer project within the Paandiya Tamil-First AI Family, developed under **RaavOneLabs**.

The project explores neural tokenization with a focus on Tamil character integrity, efficient segmentation, and practical integration into language-model pipelines.

---

## 📜 License

Vaagai is released under the **Apache License 2.0**.

Use, modification, and redistribution are governed by the terms of the license.

---

<div align="center">

### VAAGAI v1

**Tamil Neural Tokenizer · Tamil NLP · Byte-Level Segmentation**

Part of the **Paandiya Tamil-First AI Family**

Developed by **RaavOneLabs**

</div>
