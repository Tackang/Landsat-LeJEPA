"""Checkpoint -> inference context. The input constants (band standardisation, dt statistics) are read from the
checkpoint so a model is never run with another model's constants.

Inference of the annual map of a window: the K selected images (K <= 12, chronological) -> encoder -> pixel-level
representations -> summarizer over all K images with calendar time phi = years since Jan 1 of the product year.
The sequence predictor and the constituent predictor are training-only.
"""
import hashlib
from pathlib import Path
import numpy as np
import torch

from ..model import LandsatLeJEPA
from .. import bands

PRECISION = "bf16"     # bf16 autocast on CUDA (the training regime); CPU runs fp32


def autocast(device):
    dev = torch.device(device) if not isinstance(device, torch.device) else device
    if dev.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=(PRECISION == "bf16"))
    return torch.autocast("cpu", enabled=False)


def _state_sha(state):
    """Short weights fingerprint written into the product metadata: SHA-256 over the parameter names and the first
    4 KB of every tensor (fast; identifies the checkpoint, it is not a full-file checksum)."""
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode()); h.update(state[k].detach().cpu().numpy().tobytes()[:4096])
    return h.hexdigest()[:16]


class InferCtx:
    """Model + constants. raw = input int16 [..., 16, 16, 8] (layout: bands.py)."""

    def __init__(self, model, band_mean, band_std, dt, provenance, device):
        self.model, self.band_mean, self.band_std, self.dt = model, band_mean, band_std, dt
        self.T, self.D, self.Dm = model.T, model.D, model.feat_dim
        self.provenance, self.device = provenance, device

    def prep(self, raw):
        """int16 [..., 16, 16, 8] -> float32 [..., 6, 16, 16] (decode + z-score, identical to training)."""
        z = bands.standardize(raw, self.band_mean, self.band_std)
        return np.ascontiguousarray(np.moveaxis(z, -1, -3)).astype(np.float32)

    @staticmethod
    def phases(doys, year):
        """Chronological DOYs -> calendar time [K] (years since Jan 1 of `year`)."""
        doy = np.asarray(doys, np.float64)
        assert (np.diff(doy) >= 0).all(), "observations must be chronological"
        return ((year + (doy - 1) / 365.25) - float(year)).astype(np.float32)

    @torch.no_grad()
    def forward_windows(self, px, ph):
        """px [B, K, 6, 16, 16] float32 (standardised), ph [B, K] -> annual map [B, 256, Dm] float32 (device)."""
        m = self.model
        B, K = px.shape[:2]
        px = px if torch.is_tensor(px) else torch.from_numpy(np.ascontiguousarray(px, dtype=np.float32))
        ph = ph if torch.is_tensor(ph) else torch.from_numpy(np.array(ph, dtype=np.float32, copy=True))
        px = px.to(self.device); ph = ph.to(self.device).float()
        with autocast(self.device):
            tok = m.encoder(px.reshape(B * K, px.shape[2], 16, 16))[:, 1:].reshape(B, K, 256, self.D)
            out = m.summarize(tok, ph)
        return out.float()

    @torch.no_grad()
    def annual_features(self, raw, doys, year):
        """raw int16 [B, K, 16, 16, 8] sharing one chronological DOY list -> [B, 256, Dm] float32 (device)."""
        B, K = raw.shape[:2]
        assert K <= self.T, f"K={K} > T={self.T}"
        ph = self.phases(doys, year)
        return self.forward_windows(self.prep(raw), np.broadcast_to(ph, (B, K)))


def load_inference(ckpt, device):
    """Package checkpoint -> InferCtx (model in eval mode, no grad)."""
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    model, sd = LandsatLeJEPA.from_checkpoint(sd)
    cfg = sd["config"]
    assert [int(v) for v in cfg.get("band_idx", bands.INPUT_BANDS)] == bands.INPUT_BANDS, cfg.get("band_idx")
    band_mean, band_std = np.asarray(cfg["band_mean"], np.float32), np.asarray(cfg["band_std"], np.float32)
    dt = (float(cfg["dt_mean"]), float(cfg["dt_std"]))
    model.to(device).eval().requires_grad_(False)
    prov = {"ckpt": str(Path(ckpt).resolve()), "step": int(sd.get("step", -1)), "state_sha256": _state_sha(sd["model"]),
            "T": model.T, "D": model.D, "feat_dim": model.feat_dim,
            "band_idx": bands.INPUT_BANDS, "band_mean": band_mean.tolist(), "band_std": band_std.tolist(),
            "dt_mean": dt[0], "dt_std": dt[1], "qa_valid": list(cfg.get("valid_qa", bands.VALID_QA)),
            "infer_precision": PRECISION + " (cuda autocast; cpu fp32)", "package": "landsat_lejepa",
            "package_version": cfg.get("package_version")}
    return InferCtx(model, band_mean, band_std, dt, prov, device)
