"""Spatial augmentation and the crop geometry of the losses.

A random resized crop (area 0.3-1.0 of the 16 x 16 patch, aspect ratio 3/4-4/3, horizontal flip with probability
0.5) is drawn once per sequence and applied to all its images; crop = (top, left, h, w, flip) in patch pixel units.
warp_grid maps the output pixel centres of one crop into the normalised coordinates of another crop, so a map
produced on one sequence's grid can be resampled onto the other's (bilinear). Only pixel centres inside the other
crop's support are supervised.
"""
import numpy as np
import torch
import torch.nn.functional as Fnn

SIZE = 16


def rrc_params(rng, size=SIZE, scale=(0.3, 1.0), ratio=(3 / 4, 4 / 3)):
    """torchvision RandomResizedCrop.get_params (10 attempts, then the full window). Returns top, left, h, w."""
    area = size * size
    for _ in range(10):
        ta = area * rng.uniform(*scale)
        r = np.exp(rng.uniform(np.log(ratio[0]), np.log(ratio[1])))
        w = int(round(np.sqrt(ta * r)))
        h = int(round(np.sqrt(ta / r)))
        if 0 < w <= size and 0 < h <= size:
            return int(rng.integers(0, size - h + 1)), int(rng.integers(0, size - w + 1)), h, w
    return 0, 0, size, size


def apply_view_crop(px, top, left, h, w, flip, out_size=SIZE):
    """px [T, C, 16, 16] numpy -> crop shared by the T images, bilinear + antialias resize to out_size, optional
    horizontal flip; the last channel (valid mask) is re-binarised."""
    t = torch.from_numpy(px[:, :, top:top + h, left:left + w])
    out = Fnn.interpolate(t, size=(int(out_size), int(out_size)), mode="bilinear", align_corners=False, antialias=True)
    if flip:
        out = torch.flip(out, dims=[3])
    out[:, -1] = (out[:, -1] > 0.5).float()
    return out.numpy()


def warp_grid(crop_src, crop_dst, device, S=SIZE):
    """crop_* [B, 5] = (top, left, h, w, flip). Output pixel (y, x) of the src crop -> normalised grid_sample
    coordinates in the dst crop (align_corners=False). Returns grid [B, S, S, 2], inside [B, S, S]."""
    ys, xs = torch.meshgrid(torch.arange(S, device=device), torch.arange(S, device=device), indexing="ij")
    xs = xs[None].float(); ys = ys[None].float()
    fs = crop_src[:, 4:5, None]
    x_pre = torch.where(torch.remainder(fs, 2) > 0.5, (S - 1) - xs, xs)
    y_pre = torch.where(fs > 1.5, (S - 1) - ys, ys)
    u = crop_src[:, 1:2, None] + (x_pre + 0.5) * crop_src[:, 3:4, None] / S
    v = crop_src[:, 0:1, None] + (y_pre + 0.5) * crop_src[:, 2:3, None] / S
    xd = (u - crop_dst[:, 1:2, None]) * S / crop_dst[:, 3:4, None] - 0.5
    yd = (v - crop_dst[:, 0:1, None]) * S / crop_dst[:, 2:3, None] - 0.5
    fd = crop_dst[:, 4:5, None]
    xd = torch.where(torch.remainder(fd, 2) > 0.5, (S - 1) - xd, xd)
    yd = torch.where(fd > 1.5, (S - 1) - yd, yd)
    gx = (xd + 0.5) / S * 2 - 1
    gy = (yd + 0.5) / S * 2 - 1
    inside = (xd >= 0) & (xd <= S - 1) & (yd >= 0) & (yd <= S - 1)
    return torch.stack([gx, gy], -1), inside


def sample_map(m, valid, grid):
    """m [B, P, D], valid [B, P] on a crop grid; grid from warp_grid(other crop -> this crop) ->
    m_at [B, P, D] float32 resampled at the other crop's pixel centres, v_at [B, P] (all four neighbours valid)."""
    B, P, D = m.shape
    S = int(round(P ** 0.5))
    mi = m.float().transpose(1, 2).reshape(B, D, S, S)
    m_at = Fnn.grid_sample(mi, grid, mode="bilinear", padding_mode="border", align_corners=False).reshape(B, D, P).transpose(1, 2)
    v_at = Fnn.grid_sample(valid.float().reshape(B, 1, S, S), grid, mode="bilinear", padding_mode="zeros",
                           align_corners=False).reshape(B, P) > 0.999
    return m_at, v_at


def aligned_map_sse(m_src, m_dst, v_src, v_dst, crop_src, crop_dst):
    """Sum over the overlapping valid pixels of the src grid of the per-pixel mean squared difference (over D) between
    m_src and m_dst resampled onto the src grid; returns (sse, n_pixels)."""
    B, P, D = m_src.shape
    S = int(round(P ** 0.5))
    grid, inside = warp_grid(crop_src, crop_dst, m_src.device, S=S)
    md_s, vd_s = sample_map(m_dst, v_dst, grid)
    m = (v_src & vd_s & inside.reshape(B, P)).float()
    return ((m_src.float() - md_s).pow(2).mean(-1) * m).sum(), m.sum()
