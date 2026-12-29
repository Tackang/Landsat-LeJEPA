"""Encoder: ViT-Base with a 1 x 1-pixel patch over 16 x 16 Landsat images (6 bands), and the projection head that
turns the class token into the image-level representation.

encoder(px [N, 6, 16, 16]) -> tokens [N, 257, 768]: index 0 = class token, 1..256 = pixel tokens in row-major order.
ProjectionHead: Linear(768 -> 2048), BatchNorm, GELU, Linear(2048 -> 768).
"""
from torch import nn

from .recipe import D, N_BANDS


class PixelViT(nn.Module):
    def __init__(self, in_chans=N_BANDS, img_size=16):
        super().__init__()
        import timm
        self.n_bands = int(in_chans)
        self.net = timm.create_model("vit_base_patch16_224", pretrained=False, patch_size=1, img_size=int(img_size),
                                     in_chans=in_chans, num_classes=0, dynamic_img_size=True)
        assert self.net.embed_dim == D

    def set_grad_checkpointing(self, on=True):
        self.net.set_grad_checkpointing(on)

    def forward(self, px):
        """px [N, C, H, W] standardised reflectance (the first 6 channels are used) -> [N, 1 + H W, 768]."""
        return self.net.forward_features(px[:, :self.n_bands])


class ProjectionHead(nn.Module):
    def __init__(self, dim=D, hidden=2048):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.BatchNorm1d(hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x):
        return self.net(x)
