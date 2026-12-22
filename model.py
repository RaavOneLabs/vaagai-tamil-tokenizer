"""
Vaagai Dynamic Boundary Neural Tokenizer (H-Net / BLT-style)
------------------------------------------------------------
Part of the Paandiya-1B Tamil-First LLM Family.
- Raw UTF-8 byte input (vocab = 259: 0..255 bytes + PAD, BOS, EOS) -> 0% [UNK]
- Causal Conv1d local byte encoder for Tamil UTF-8 context
- Learned DynamicBoundaryRouter predicts morpheme/word boundaries (p_t in 0..1)
- Straight-Through Estimator (STE) for end-to-end differentiable chunking
- Compression ratio auxiliary loss keeps average chunk length near target_ratio
- Residual byte decoder for self-supervised pretraining & integration into Paandiya-1B
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


BYTE_PAD = 256
BYTE_BOS = 257
BYTE_EOS = 258
BYTE_VOCAB_SIZE = 259


@dataclass
class VaagaiConfig:
    d_model: int = 256
    encoder_layers: int = 2
    kernel_size: int = 5
    target_ratio: float = 5.0
    boundary_threshold: float = 0.65
    norm_eps: float = 1e-5


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() * rms).type_as(x) * self.weight


class CausalConvBlock(nn.Module):
    """Lightweight causal Conv1d residual block for local UTF-8 byte context."""
    def __init__(self, d_model: int, kernel_size: int = 5, eps: float = 1e-5):
        super().__init__()
        self.pad = kernel_size - 1
        self.norm = RMSNorm(d_model, eps)
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=kernel_size)
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x).transpose(1, 2)
        h = F.pad(h, (self.pad, 0))
        h = F.silu(self.conv(h)).transpose(1, 2)
        return x + self.proj(h)


def compute_akshara_boundary_mask(byte_ids: torch.Tensor) -> torch.Tensor:
    """
    Vectorized GPU mask (B, T) where 1.0 = allowed to start a new chunk,
    0.0 = FORBIDDEN (prevents splitting inside ANY UTF-8 char or Tamil combining mark).

    Blocks:
    - UTF-8 continuation bytes: 0x80..0xBF
    - Tamil vowel signs & pulli (U+0BBE..U+0BCD, U+0BD7):
      In UTF-8 these are 3-byte sequences:
        0xE0 0xAE 0xBE..0xBF  (ா, ி)
        0xE0 0xAF 0x80..0x8D  (ீ, ு, ூ, ெ, ே, ை, ொ, ோ, ௌ, ்)
        0xE0 0xAF 0x97        (ௗ)
    """
    # 1. Start with all positions allowed except UTF-8 continuation bytes
    is_cont = (byte_ids >= 0x80) & (byte_ids <= 0xBF)
    mask = (~is_cont).float()

    # 2. Block start byte (0xE0) of any Tamil combining mark / pulli
    B, T = byte_ids.shape
    if T >= 3:
        b0 = byte_ids[:, :-2]
        b1 = byte_ids[:, 1:-1]
        b2 = byte_ids[:, 2:]
        is_ta_mark = (b0 == 0xE0) & (
            ((b1 == 0xAE) & (b2 >= 0xBE) & (b2 <= 0xBF)) |
            ((b1 == 0xAF) & (b2 >= 0x80) & (b2 <= 0x8D)) |
            ((b1 == 0xAF) & (b2 == 0x97))
        )
        mask[:, :-2] = mask[:, :-2] * (~is_ta_mark).float()

    # Position 0 always starts a chunk
    mask[:, 0] = 1.0
    return mask


class DynamicBoundaryRouter(nn.Module):
    """Predicts boundary probability p_t in (0, 1) comparing byte t with t-1."""
    def __init__(self, d_model: int):
        super().__init__()
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(
        self,
        x: torch.Tensor,
        threshold: float = 0.5,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        q = F.normalize(self.wq(x), dim=-1)
        k = F.normalize(self.wk(x), dim=-1)

        k_prev = torch.zeros_like(k)
        k_prev[:, 1:, :] = k[:, :-1, :]

        sim = (q * k_prev).sum(dim=-1)
        p = 0.5 * (1.0 - torch.tanh(self.scale) * sim)
        p = p.clone()
        p[:, 0] = 1.0

        # Enforce 100% Akshara-safe Tamil boundaries directly inside the router
        if valid_mask is not None:
            p = p * valid_mask

        b_hard = (p >= threshold).float()
        if valid_mask is not None:
            b_hard = b_hard * valid_mask
        b_hard[:, 0] = 1.0
        b_ste = b_hard - p.detach() + p
        return p, b_ste


def compression_ratio_loss(p: torch.Tensor, b_hard: torch.Tensor, target_ratio: float) -> torch.Tensor:
    N = target_ratio
    f = b_hard.mean()
    g = p.mean()
    return (N / max(1e-6, N - 1.0)) * ((N - 1.0) * f * g + (1.0 - f) * (1.0 - g))


def anti_fragmentation_loss(p: torch.Tensor, window: int = 6) -> torch.Tensor:
    """
    Penalizes placing two high-probability boundaries within `window` bytes
    (prevents unnecessary 1-letter Tamil splits like ப | க | வ | ன்).
    """
    if p.size(1) <= window:
        return p.new_tensor(0.0)
    total = p.new_tensor(0.0)
    for k in range(1, window + 1):
        total = total + (p[:, k:] * p[:, :-k]).mean()
    return total / window


class VaagaiNeuralTokenizer(nn.Module):
    """Dynamic Boundary Neural Tokenizer (Vaagai) for Tamil & multi-skill text."""
    def __init__(self, cfg: VaagaiConfig):
        super().__init__()
        self.cfg = cfg
        self.byte_emb = nn.Embedding(BYTE_VOCAB_SIZE, cfg.d_model, padding_idx=BYTE_PAD)
        self.encoder = nn.ModuleList([
            CausalConvBlock(cfg.d_model, cfg.kernel_size, cfg.norm_eps)
            for _ in range(cfg.encoder_layers)
        ])
        self.router = DynamicBoundaryRouter(cfg.d_model)
        self.decoder = nn.ModuleList([
            CausalConvBlock(cfg.d_model, cfg.kernel_size, cfg.norm_eps)
            for _ in range(cfg.encoder_layers)
        ])
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.byte_head = nn.Linear(cfg.d_model, BYTE_VOCAB_SIZE, bias=False)

    def encode_bytes(self, byte_ids: torch.Tensor):
        h = self.byte_emb(byte_ids)
        for layer in self.encoder:
            h = layer(h)
        valid_mask = compute_akshara_boundary_mask(byte_ids)
        p, b = self.router(h, threshold=self.cfg.boundary_threshold, valid_mask=valid_mask)
        return h, p, b

    def chunk_and_pool(self, h: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """
        Fast vectorized GPU boundary-conditioned chunk pooling.
        Groups consecutive positions sharing the same chunk ID (cumsum of b)
        and computes their cumulative running mean in parallel — no Python loop!
        """
        B, T, D = h.shape
        chunk_id = (b > 0.5).long().cumsum(dim=1) - 1  # (B, T), 0-indexed
        chunk_id = chunk_id.clamp(min=0)
        # Expand for scatter_add along time axis per batch
        idx = chunk_id.unsqueeze(-1).expand(B, T, D)

        # Compute sum and count per chunk
        ones = torch.ones((B, T, 1), device=h.device, dtype=h.dtype)
        sums = torch.zeros((B, T, D), device=h.device, dtype=h.dtype)
        cnts = torch.zeros((B, T, 1), device=h.device, dtype=h.dtype)
        sums.scatter_add_(1, idx, h)
        cnts.scatter_add_(1, chunk_id.unsqueeze(-1), ones)

        means = sums / cnts.clamp(min=1.0)
        # Gather each byte position's chunk mean back to (B, T, D)
        return means.gather(1, idx)

    def forward(self, byte_ids: torch.Tensor, targets: Optional[torch.Tensor] = None):
        h, p, b = self.encode_bytes(byte_ids)
        z = self.chunk_and_pool(h, b)

        dec = z + h
        for layer in self.decoder:
            dec = layer(dec)
        logits = self.byte_head(self.norm(dec))

        aux_loss = compression_ratio_loss(p, b.detach(), self.cfg.target_ratio)
        total_loss = None
        if targets is not None:
            lm_loss = F.cross_entropy(
                logits.view(-1, BYTE_VOCAB_SIZE),
                targets.view(-1),
                ignore_index=BYTE_PAD,
            )
            total_loss = lm_loss + 1.0 * aux_loss

        return {
            "logits": logits,
            "latents": z,
            "probs": p,
            "boundaries": b,
            "aux_loss": aux_loss,
            "loss": total_loss,
        }


def text_to_byte_tensor(text: str, device: torch.device) -> torch.Tensor:
    raw = [BYTE_BOS] + list(text.encode("utf-8")) + [BYTE_EOS]
    return torch.tensor([raw], dtype=torch.long, device=device)


def visualize_chunks(text: str, boundaries: torch.Tensor):
    raw = text.encode("utf-8")
    flags = boundaries[0, 1 : 1 + len(raw)].detach().cpu().tolist()
    chunks = []
    cur = bytearray()
    for byte_val, is_start in zip(raw, flags):
        # In UTF-8, continuation bytes are 0x80..0xBF (never start a new char there).
        is_char_start = not (0x80 <= byte_val <= 0xBF)
        if is_start >= 0.5 and is_char_start and len(cur) > 0:
            chunks.append(cur.decode("utf-8", errors="replace"))
            cur = bytearray()
        cur.append(byte_val)
    if cur:
        chunks.append(cur.decode("utf-8", errors="replace"))
    ratio = len(raw) / max(1, len(chunks))
    print(f"  Bytes={len(raw)} | Chunks={len(chunks)} | Ratio={ratio:.2f} bytes/chunk")
    print(f"  Segments: {' | '.join(chunks)}")
