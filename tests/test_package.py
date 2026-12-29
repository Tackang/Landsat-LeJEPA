"""Synthetic-data tests of the package (CPU): model construction and training forward, total loss, augmentation
helpers, window selection, input encoding. No data needed."""
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from landsat_lejepa import LandsatLeJEPA, SIGReg, total_loss, interval_mask, interval_bounds, subset_frames, recipe as R  # noqa: E402
from landsat_lejepa.timecode import timecode, TIMECODE_DIM  # noqa: E402
from landsat_lejepa.infer.selection import select_windows  # noqa: E402
from landsat_lejepa.geometry import warp_grid  # noqa: E402
from landsat_lejepa import bands  # noqa: E402


def _batch(B=2, T=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    px = torch.randn(B, 2, T, 7, 16, 16, generator=g)
    px[:, :, :, 6] = (torch.rand(B, 2, T, 16, 16, generator=g) > 0.2).float()
    phase = torch.sort(torch.rand(B, 2, T, generator=g), dim=-1).values
    act = torch.zeros(B, 2, T, 2)
    act[:, :, :-1, 0] = (phase[:, :, 1:] - phase[:, :, :-1] - 0.0773) / 0.0664
    act[:, :, :-1, 1] = phase[:, :, 1:]
    crop = torch.tensor([[[0., 0., 16., 16., 0.], [2., 3., 10., 12., 1.]]] * B)
    keep = torch.ones(B, 2, T, dtype=torch.bool)
    return px, act, phase, crop, keep


def test_forward_and_loss():
    torch.manual_seed(0)
    m = LandsatLeJEPA(dt_mean=0.0773, dt_std=0.0664).train()
    px, act, phase, crop, keep = _batch()
    out = m(px, act, phase, crop, keep)
    assert out["z"].shape == (2, 2, 4, R.D) and out["maps"].shape == (4, 256, R.FEAT_DIM)
    loss, terms = total_loss(out, SIGReg(R.SIG_KNOTS, R.SIG_PROJ), step=1, sync=False)
    assert torch.isfinite(loss) and all(torch.isfinite(out[k]) for k in ("intra", "cross", "map", "const"))
    assert 0 < out["overlap"] <= 1 and 0 < out["cross_valid_frac"] <= 1


def test_checkpoint_roundtrip():
    m = LandsatLeJEPA(dt_mean=0.0773, dt_std=0.0664)
    sd = {"model": m.state_dict(), "config": m.config() | {"band_idx": [0, 1, 2, 3, 4, 5]}, "step": 0}
    m2, _ = LandsatLeJEPA.from_checkpoint(sd)
    assert all(torch.equal(a, b) for a, b in zip(m.state_dict().values(), m2.state_dict().values()))


def test_augmentation_helpers():
    g = torch.Generator().manual_seed(1)
    phase = torch.sort(torch.rand(8, 2, 12, generator=g), dim=-1).values
    keep = interval_mask(phase, R.SUBPERIOD_PFULL, R.SUBPERIOD_MIN, g)
    runs = keep.int().diff(dim=-1).abs().sum(-1)                      # a single consecutive run has <= 2 edges
    assert (runs <= 2).all() and (keep.sum(-1) >= R.SUBPERIOD_MIN).all()
    phs, phe = interval_bounds(phase, keep)
    assert (phs <= phe).all()
    px = torch.randn(8, 2, 12, 7, 16, 16)
    px2, act2, ph2 = subset_frames(px, phase, 5, 0.0773, 0.0664, g)
    assert px2.shape[2] == 5 and (ph2.diff(dim=-1) >= 0).all() and torch.allclose(act2[:, :, :-1, 1], ph2[:, :, 1:])
    assert timecode(torch.zeros(3)).shape == (3, TIMECODE_DIM)
    grid, inside = warp_grid(torch.tensor([[0., 0., 16., 16., 0.]]), torch.tensor([[0., 0., 16., 16., 0.]]), "cpu")
    assert inside.all() and torch.allclose(grid[0, 0, 0], torch.tensor([-15 / 16, -15 / 16]))


def test_selection_rule():
    # 20 scenes over the year, two windows; window 1 sees scene 3 as cloudy; same-date pair (scenes 5 and 6)
    doys = np.array([10, 40, 70, 100, 130, 160, 160, 190, 220, 250, 280, 310, 340, 15, 45, 75, 105, 135, 165, 195])
    sids = [f"LT05{i:02d}" for i in range(20)]
    vfrac = np.full((20, 2), 0.9, np.float32); vfrac[3, 1] = 0.2; vfrac[6, :] = 0.95
    sel, nsel = select_windows(vfrac, doys, sids, 2000, cap=12)
    assert nsel.tolist() == [12, 12]
    assert 3 in sel[0] and 3 not in sel[1]                               # eligibility is per window
    assert not (5 in sel[0] and 6 in sel[0])                             # one scene per date
    for w in range(2):
        s = sel[w][sel[w] >= 0]
        assert (np.diff(doys[s]) >= 0).all()                             # chronological
        assert len({(d - 1) // 30 for d in doys[s]}) >= 10               # spread over the months


def test_input_encoding():
    # Collection 2 Level-2 integers -> input array -> surface reflectance; QA_PIXEL bits -> QA class
    dn = np.arange(1, 65535, 7, dtype=np.int64)
    sr = np.repeat(dn[:, None], 6, axis=1)
    raw = bands.encode_c2l2(sr, np.zeros(len(dn), np.int16), st=dn)
    rho = bands.decode(raw)
    err = np.abs(rho[:, :6] - (dn[:, None] * 2.75e-5 - 0.2))
    assert raw.dtype == np.int16 and raw.shape == (len(dn), 8)
    assert err.max() <= 1.01e-4                                             # int16 storage step 1e-4 reflectance
    qa = bands.qa_class_from_qa_pixel(np.array([1, 1 << 6, (1 << 6) | (1 << 7), 1 << 5, 1 << 4, 1 << 3, 1 << 1, (1 << 3) | (1 << 7)]))
    assert qa.tolist() == [255, 0, 1, 3, 2, 4, 4, 4]
    edge = bands.encode_c2l2(np.array([[0] * 6, [65535] * 6, [10000] * 6]), np.zeros(3, np.int16))
    assert bands.valid_mask(edge).tolist() == [False, False, True]          # fill and saturation are not observations


if __name__ == "__main__":
    for f in (test_forward_and_loss, test_checkpoint_roundtrip, test_augmentation_helpers, test_selection_rule,
              test_input_encoding):
        f(); print("ok", f.__name__)
