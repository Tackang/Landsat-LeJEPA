"""Landsat-LeJEPA: model container, training losses and checkpoint I/O.

Notation: B batch, V = 2 sequences, T images per sequence (<= 12), P = 256 pixels, D = 768, Dm = 128.

Training objective (lambda = 0.2):
    L = (1 - lambda) * (L_intra + L_cross + L_map + L_const) / 4 + lambda * (SIGReg(c) + SIGReg(map)) / 2
  L_intra : predict the image-level representation of image i + 1 from images 1..i of the same sequence
            (sequence predictor with temporal information [dt, phi]; prediction through the predictor's projection head)
  L_cross : from images 1..i of one sequence, predict the image-level representation of the first image of the other
            sequence acquired after image i (second causal pass of the same predictor; positions without a later
            image in the other sequence are excluded, also from the projection head's BatchNorm statistics)
  L_map   : the two summarized representation maps compared on their spatial overlap, in both resampling directions
  L_const : constituent prediction: the summarized representation map of one sequence (resampled onto the other
            sequence's crop) + the calendar time of an image of the other sequence -> that image's pixel-level
            representations (detached), on valid pixels of images acquired within the sub-period summarized by the map
  SIGReg  : on the image-level representations c (per sequence position, across the batch) and on the summarized
            representation maps (per pixel position, across the batch); both sequences averaged.
"""
import torch
from torch import nn

from .recipe import D, T as T_MAX, N_BANDS, FEAT_DIM, PREDICTOR_DROPOUT, LAMBDA
from .encoder import PixelViT, ProjectionHead
from .predictor import SequencePredictor
from .timecode import SequenceTimeEmbedder
from .summarizer import Summarizer
from .constituent import ConstituentPredictor
from .geometry import warp_grid, sample_map, aligned_map_sse

__version__ = "1.0"


def interval_mask(phase, p_full, min_len, gen):
    """Sub-period augmentation: for every (sample, sequence) one consecutive run of images is kept as the summarizer
    input. L ~ U{min_len..K} (with probability p_full L = K), start ~ U{0..K-L}. phase [B, V, K] -> keep [B, V, K] bool."""
    B, V, K = phase.shape
    assert 2 <= min_len <= K, (min_len, K)
    u = torch.rand(B, V, 3, generator=gen, device=phase.device)
    L = (min_len + (u[..., 0] * (K - min_len + 1)).long()).clamp(max=K)
    L = torch.where(u[..., 1] < p_full, torch.full_like(L, K), L)
    s = torch.minimum((u[..., 2] * (K - L + 1)).long(), K - L)
    idx = torch.arange(K, device=phase.device)
    return (idx >= s[..., None]) & (idx < (s + L)[..., None])


def interval_bounds(phase, keep):
    """Calendar times of the first and last kept image: phase [B, V, K], keep [B, V, K] -> (phi_s, phi_e) [B, V]."""
    big = torch.finfo(phase.dtype).max
    return phase.masked_fill(~keep, big).amin(-1), phase.masked_fill(~keep, -big).amax(-1)


def subset_frames(px, phase, K, dt_mean, dt_std, gen):
    """Sequence-length augmentation: keep K of the T images of every sequence (random, acquisition order kept) and
    rebuild the temporal information (dt z-score to the next image, calendar time of the next image; last row 0)."""
    B, V, T = px.shape[:3]
    idx = torch.rand(B, V, T, generator=gen, device=px.device).topk(K, dim=-1).indices.sort(-1).values
    px = px.gather(2, idx[..., None, None, None].expand(-1, -1, -1, *px.shape[3:]))
    phase = phase.gather(2, idx)
    act = torch.zeros(B, V, K, 2, device=px.device, dtype=torch.float32)
    act[:, :, :-1, 0] = ((phase[:, :, 1:] - phase[:, :, :-1]) - dt_mean) / dt_std
    act[:, :, :-1, 1] = phase[:, :, 1:]
    return px, act, phase


class LandsatLeJEPA(nn.Module):
    def __init__(self, dt_mean, dt_std, T=T_MAX, n_bands=N_BANDS, feat_dim=FEAT_DIM, predictor_dropout=PREDICTOR_DROPOUT,
                 grad_ckpt=False):
        super().__init__()
        self.D, self.T, self.n_bands, self.feat_dim = D, int(T), int(n_bands), int(feat_dim)
        self.dt_mean, self.dt_std = float(dt_mean), float(dt_std)
        self.encoder = PixelViT(in_chans=n_bands)
        if grad_ckpt:
            self.encoder.set_grad_checkpointing(True)
        self.projector = ProjectionHead(D)
        self.predictor = SequencePredictor(D, num_frames=T, dropout=predictor_dropout)
        self.pred_proj = ProjectionHead(D)
        self.time_embedder = SequenceTimeEmbedder(D)
        self.summarizer = Summarizer(D, heads=8, out_dim=feat_dim)
        self.constituent = ConstituentPredictor(feat_dim, hidden=512, d_out=D)

    # ------------------------------------------------------------------ checkpoint I/O
    def config(self):
        return {"T": self.T, "n_bands": self.n_bands, "feat_dim": self.feat_dim, "dt_mean": self.dt_mean,
                "dt_std": self.dt_std, "package": "landsat_lejepa", "package_version": __version__}

    @staticmethod
    def from_checkpoint(sd, predictor_dropout=PREDICTOR_DROPOUT, grad_ckpt=False):
        """sd = torch.load(...) of a package checkpoint {"model": state_dict, "config": {...}, "step": n}."""
        c = sd["config"]
        assert c.get("package") == "landsat_lejepa", "not a landsat_lejepa checkpoint"
        m = LandsatLeJEPA(dt_mean=c["dt_mean"], dt_std=c["dt_std"], T=c["T"], n_bands=c.get("n_bands", N_BANDS),
                          feat_dim=c["feat_dim"], predictor_dropout=predictor_dropout, grad_ckpt=grad_ckpt)
        m.load_state_dict(sd["model"], strict=True)
        return m, sd

    # ------------------------------------------------------------------ building blocks
    def encode(self, px):
        """px [N, C, 16, 16] (first 6 channels = standardised bands) -> tokens [N, 256, D], c [N, D]."""
        out = self.encoder(px)
        return out[:, 1:], self.projector(out[:, 0])

    @staticmethod
    def cross_targets(phase_v, phase_o, eps=1e-4):
        """For every position i of sequence v: j = index of the first image of sequence o acquired after image i.
        Returns jstar [B, T] (long), dmin [B, T] (years; 9.9 when none), has [B, T] (1 = target exists)."""
        d = phase_o.unsqueeze(1) - phase_v.unsqueeze(-1)                       # [B, T(i), T(j)]
        dpos = torch.where(d > eps, d, torch.full_like(d, 9.9))
        jstar = dpos.argmin(-1)
        dmin = dpos.gather(-1, jstar[..., None])[..., 0]
        return jstar, dmin, (dmin < 9.0).float()

    @torch.no_grad()
    def summarize(self, tokens, phase, keep=None):
        """Inference: tokens [B, K, 256, D], phase [B, K] -> summarized representation map [B, 256, Dm]."""
        if keep is None:
            keep = torch.ones(tokens.shape[:3], dtype=torch.bool, device=tokens.device)
        return self.summarizer(tokens, keep, phase)[0]

    # ------------------------------------------------------------------ training forward
    def forward(self, px, act, phase, crop, keep):
        """px [B, 2, T, 7, 16, 16] (6 standardised bands + valid mask), act [B, 2, T, 2] ([dt z-score, phi] of the next
        image; last row 0), phase [B, 2, T] (years from the anchor), crop [B, 2, 5] (top, left, h, w, flip),
        keep [B, 2, T] bool (sub-period kept by the summarizer). Returns the four loss terms, c and the maps."""
        B, V, T = px.shape[:3]
        assert V == 2 and 2 <= T <= self.T, (V, T, self.T)
        C = px.shape[3]; P = 256; hs = T - 1
        tok, zf = self.encode(px.reshape(B * V * T, C, 16, 16))
        D_ = zf.shape[-1]
        z = zf.reshape(B, V, T, D_)
        tok = tok.reshape(B, V, T, P, D_)
        valid_px = px[:, :, :, C - 1].reshape(B, V, T, P) > 0.5
        # intra-sequence prediction: one causal pass over both sequences, positions 0..T-2 predict images 1..T-1
        ae = self.time_embedder(act.reshape(B * V, T, 2)).reshape(B, V, T, D_)
        hall = self.predictor(z.reshape(B * V, T, D_), ae.reshape(B * V, T, D_))
        pred = self.pred_proj(hall[:, :hs].reshape(B * V * hs, D_)).reshape(B, V, hs, D_)
        intra = torch.stack([(pred[:, v] - z[:, v, 1:]).pow(2).mean() for v in range(V)]).mean()
        # cross-sequence prediction: second causal pass, temporal information of the other sequence's next image
        jstars, hass, aes = [], [], []
        for v in range(V):
            o = 1 - v
            jstar, dmin, has = self.cross_targets(phase[:, v], phase[:, o])
            a_c = torch.stack([(dmin - self.dt_mean) / self.dt_std, phase[:, o].gather(1, jstar)], -1) * has[..., None]
            jstars.append(jstar); hass.append(has); aes.append(self.time_embedder(a_c))
        hc = self.predictor(z.reshape(B * V, T, D_), torch.stack(aes, 1).reshape(B * V, T, D_))
        has_all = torch.stack(hass, 1).reshape(B * V * T) > 0.5
        tgt_all = torch.stack([z[:, 1 - v].gather(1, jstars[v][..., None].expand(-1, -1, D_)) for v in range(V)], 1).reshape(B * V * T, D_)
        n_cross = has_all.sum()
        pv = self.pred_proj(hc[:, :T].reshape(B * V * T, D_)[has_all])
        cross = (pv - tgt_all[has_all]).pow(2).mean(-1).sum() / n_cross.clamp(min=1)
        # summarized representation maps (sub-period of each sequence)
        maps, valids = [], []
        for v in range(V):
            m, va = self.summarizer(tok[:, v], keep[:, v][:, :, None].expand(B, T, P), phase[:, v])
            maps.append(m); valids.append(va)
        # map loss: both resampling directions pooled by pixel count
        sa, na = aligned_map_sse(maps[0], maps[1], valids[0], valids[1], crop[:, 0], crop[:, 1])
        sb, nb = aligned_map_sse(maps[1], maps[0], valids[1], valids[0], crop[:, 1], crop[:, 0])
        map_loss = (sa + sb) / (na + nb).clamp(min=1)
        # constituent prediction: map of v (on o's crop) + phi_j -> pixel-level representations of image j of o
        phs, phe = interval_bounds(phase, keep)
        gs = torch.zeros((), device=px.device); gn = torch.zeros((), device=px.device)
        for v in range(V):
            o = 1 - v
            grid, inside = warp_grid(crop[:, o], crop[:, v], px.device)
            m_at, v_at = sample_map(maps[v], valids[v], grid)
            base = v_at & inside.reshape(B, P)
            for j in range(T):
                in_period = (phase[:, o, j] >= phs[:, v]) & (phase[:, o, j] <= phe[:, v])
                msk = (base & valid_px[:, o, j] & in_period[:, None]).float()
                pred_t = self.constituent(m_at, phase[:, o, j])
                gs = gs + ((pred_t - tok[:, o, j].detach().float()).pow(2).mean(-1) * msk).sum()
                gn = gn + msk.sum()
        const = gs / gn.clamp(min=1)
        return {"intra": intra, "cross": cross, "map": map_loss, "const": const, "z": z, "maps": torch.cat(maps, 0),
                "cross_valid_frac": n_cross.float() / (V * B * T), "const_valid_frac": gn / (V * B * T * P),
                "overlap": (na + nb) / (2 * B * P)}


def total_loss(out, sigreg, step, lam=LAMBDA, sync=True, sig_scale=1.0):
    """Objective of the paper. SIGReg in fp32 outside autocast; sig_scale = reference batch / global batch keeps the
    balance of the reference global batch (128) when training with another batch size."""
    z, maps = out["z"], out["maps"]
    B, V = z.shape[:2]
    with torch.autocast("cuda", enabled=False):
        sig_z = sum(sigreg(z[:, v].transpose(0, 1).float(), step, sync) for v in range(V)) / V
        sig_m = sum(sigreg(maps[v * B:(v + 1) * B].transpose(0, 1).float(), step, sync) for v in range(V)) / V
        sig_z, sig_m = sig_z * sig_scale, sig_m * sig_scale
    L_pred = (out["intra"] + out["cross"] + out["map"] + out["const"]) / 4
    L_sig = (sig_z + sig_m) / 2
    return (1 - lam) * L_pred + lam * L_sig, {"L_pred": L_pred, "L_sig": L_sig, "sig_z": sig_z, "sig_map": sig_m}
