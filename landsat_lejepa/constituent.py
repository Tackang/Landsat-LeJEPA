"""Constituent predictor: summarized representation of a pixel (128-d) + calendar time of a target image -> predicted
pixel-level representation (768-d) of that image at that pixel. One AdaLN-Zero residual block (LayerNorm without
affine parameters, MLP 128 -> 512 -> 128 with GELU, zero-initialised shift/scale/gate from the temporal embedding)
followed by a linear layer 128 -> 768. Applied independently at every pixel.
"""
from torch import nn

from .timecode import TemporalEmbedder, modulate, timecode, TIMECODE_DIM


class ConstituentPredictor(nn.Module):
    def __init__(self, d=128, hidden=512, d_out=768):
        super().__init__()
        self.d, self.d_out = d, d_out
        self.time_emb = TemporalEmbedder(TIMECODE_DIM, d)
        self.norm = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.adaln = nn.Sequential(nn.SiLU(), nn.Linear(d, 3 * d, bias=True))
        nn.init.constant_(self.adaln[-1].weight, 0)
        nn.init.constant_(self.adaln[-1].bias, 0)
        self.mlp = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, d))
        self.out = nn.Linear(d, d_out)

    def forward(self, m, phase):
        """m [B, P, d] summarized representations (already resampled onto the target image's grid), phase [B] calendar
        time of the target image -> [B, P, d_out]."""
        e = self.time_emb(timecode(phase)[:, None, :])[:, 0].to(m.dtype)      # [B, d]
        sh, sc, g = self.adaln(e).chunk(3, dim=-1)
        x = m + g[:, None] * self.mlp(modulate(self.norm(m), sh[:, None], sc[:, None]))
        return self.out(x)
