"""Calendar-time encoding and the temporal embedder shared by the sequence predictor, the summarizer and the
constituent predictor.

timecode(phi): calendar time phi (years from the anchor) -> 12 sinusoidal components
    [sin(2 pi phi / P_k), cos(2 pi phi / P_k)],  P_k = 4, 2, 1, 1/2, 1/4, 1/8 years.
TemporalEmbedder: 1x1 convolution (input -> 10 channels) followed by a two-layer MLP with SiLU
    (10 -> 4 d -> d). Architecture of the action embedder of LeWorldModel; 10 is its default width.
modulate: adaptive layer-normalisation (AdaLN-Zero) modulation x * (1 + scale) + shift.
TemporalEmbedder and modulate are adapted from LeWorldModel (https://github.com/lucas-maes/le-wm, MIT License,
Copyright (c) 2026 Lucas Maes).
"""
import math
import torch
from torch import nn

PERIODS_YEARS = (4.0, 2.0, 1.0, 0.5, 0.25, 0.125)
TIMECODE_DIM = 2 * len(PERIODS_YEARS)


def timecode(phi):
    """phi [...] (float, years) -> [..., 12] float32 = [sin(2 pi phi / P_1..6), cos(2 pi phi / P_1..6)]."""
    per = torch.tensor(PERIODS_YEARS, dtype=torch.float32, device=phi.device)
    ang = 2 * math.pi * phi.float()[..., None] / per
    return torch.cat([ang.sin(), ang.cos()], -1)


def modulate(x, shift, scale):
    return x * (1 + scale) + shift


class TemporalEmbedder(nn.Module):
    """[B, T, input_dim] -> [B, T, emb_dim]: Conv1d(input_dim -> 10, kernel 1), Linear(10 -> 4 emb), SiLU, Linear(4 emb -> emb)."""

    def __init__(self, input_dim, emb_dim, smoothed_dim=10, mlp_scale=4):
        super().__init__()
        self.patch_embed = nn.Conv1d(input_dim, smoothed_dim, kernel_size=1, stride=1)
        self.embed = nn.Sequential(nn.Linear(smoothed_dim, mlp_scale * emb_dim), nn.SiLU(),
                                   nn.Linear(mlp_scale * emb_dim, emb_dim))

    def forward(self, x):
        x = x.float().permute(0, 2, 1)
        x = self.patch_embed(x).permute(0, 2, 1)
        return self.embed(x)


class SequenceTimeEmbedder(nn.Module):
    """Temporal information of the sequence predictor: [standardised dt, phi] -> [dt_z, timecode(phi)] (13) -> embedding."""

    def __init__(self, emb_dim):
        super().__init__()
        self.emb = TemporalEmbedder(1 + TIMECODE_DIM, emb_dim)

    def forward(self, act):
        """act [..., T, 2] = (dt z-score to the target, calendar time of the target)."""
        x = torch.cat([act[..., :1].float(), timecode(act[..., 1])], -1)
        return self.emb(x)
