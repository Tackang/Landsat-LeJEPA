"""Summarizer: per-pixel attention over the images of a sequence -> one 128-d summarized representation per pixel.

Two stages, applied independently at every pixel of the 16 x 16 patch:
  1. one pre-LN Transformer block across the images of the pixel (multi-head self-attention, 8 heads, residual, MLP
     768 -> 3072 -> 768 with GELU); the temporal embedding of each image is added to the queries and keys only;
  2. attention pooling with one learned query shared by all pixels (8 heads): keys = updated representations + the
     temporal embedding of a second embedder, values = updated representations; then a residual MLP (768 -> 3072 -> 768)
     and a linear layer 768 -> 128.
Calendar time enters through timecode(phi) -> TemporalEmbedder (12 -> 10 -> 3072 -> 768); the two stages use separate
embedders of the same architecture. Images excluded by the mask are removed from both attention stages.
"""
import torch
from torch import nn

from .timecode import TemporalEmbedder, timecode, TIMECODE_DIM


class Summarizer(nn.Module):
    def __init__(self, d=768, heads=8, out_dim=128):
        super().__init__()
        self.d, self.out_dim = d, out_dim
        self.query = nn.Parameter(torch.randn(1, d) * 0.02)
        self.sa_time_emb = TemporalEmbedder(TIMECODE_DIM, d)
        self.sa_norm1 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.sa_attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.sa_norm2 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.sa_mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.pool_time_emb = TemporalEmbedder(TIMECODE_DIM, d)
        self.pool_attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.norm_q = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.norm_mlp = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.out = nn.Linear(d, out_dim)

    def forward(self, tokens, keep, phase):
        """tokens [B, T, P, D] pixel-level representations, keep [B, T, P] bool (False = image excluded at that pixel),
        phase [B, T] calendar time (years from the anchor) -> map [B, P, out_dim], valid [B, P] (any image kept)."""
        B, T, P, D = tokens.shape
        tf = timecode(phase)                                                   # [B, T, 12]
        pad = ~keep.permute(0, 2, 1).reshape(B * P, T)                        # True = excluded
        valid = ~pad.all(-1)
        pad = pad & valid[:, None]                                             # a pixel with nothing kept attends to all (output marked invalid)
        # stage 1: self-attention across the images of each pixel
        x = tokens.permute(0, 2, 1, 3).reshape(B * P, T, D)
        pe_sa = self.sa_time_emb(tf).to(tokens.dtype)[:, :, None].expand(B, T, P, D).permute(0, 2, 1, 3).reshape(B * P, T, D)
        xn = self.sa_norm1(x); qk = xn + pe_sa
        a_sa, _ = self.sa_attn(qk, qk, xn, key_padding_mask=pad)
        x = x + a_sa
        x = x + self.sa_mlp(self.sa_norm2(x))
        # stage 2: attention pooling with the shared learned query
        pe = self.pool_time_emb(tf).to(tokens.dtype)                           # [B, T, D]
        k = (x.reshape(B, P, T, D).permute(0, 2, 1, 3) + pe[:, :, None]).permute(0, 2, 1, 3).reshape(B * P, T, D)
        q = self.query.expand(P, D)[None].expand(B, P, D).reshape(B * P, 1, D)
        a, _ = self.pool_attn(self.norm_q(q), k, x, key_padding_mask=pad)
        y = a + self.mlp(self.norm_mlp(a))
        return self.out(y)[:, 0].reshape(B, P, self.out_dim), valid.reshape(B, P)
