"""Training data: pairs of single-sensor Landsat image sequences of one 16 x 16 patch within a one-year window.

Eras (sensor timeline; drawn with probabilities proportional to their duration):
  0  Landsat 4/5 only      Mar 1984 - Jul 1999   both sequences from Landsat 4/5 (one sensor code), disjoint, T images each
  1  Landsat 5 and 7       Jul 1999 - Nov 2011   sequence A = 12 Landsat 5 images, B = 12 Landsat 7 images
  2  Landsat 7 only        Nov 2011 - Mar 2013   both sequences from Landsat 7, disjoint
  3  Landsat 7 and 8/9     Apr 2013 - Nov 2023   A = 12 Landsat 7 images, B = 12 Landsat 8/9 images
Every batch draws one era (EraBatchSampler; the same for all ranks); for a single-sensor era it also draws the sequence
length T from {2, 3, 4, 6}. Per sample: a patch uniformly among the patches eligible in that era, a one-year window
start on a 7-day grid (+ jitter) at which the window holds enough images, the images (same-date duplicates removed,
chronological), then one random resized crop + flip per sequence. Calendar time phi = years since Jan 1 of the year of
the earlier of the two first images.

Training patches (HDF5 files {shard_id}.h5): groups patch_XXXXX with imagery [N, 16, 16, 8] int16 (input layout, bands.py), year, doy,
sensor (0 = Landsat 4/5, 1 = 7, 2 = 8, 3 = 9 -> merged into 2). Standardisation and the valid mask: bands.py.
"""
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .bands import load_band_stats, standardize, valid_mask, VALID_QA
from .geometry import rrc_params, apply_view_crop
from .recipe import T as T_MAX, SINGLE_KS, RRC_SCALE, MIN_SCENES

ERAS = [(1984.2, 1999.5, 0, 0), (1999.5, 2011.85, 0, 1), (2011.85, 2013.23, 1, 1), (2013.3, 2023.9, 1, 2)]   # (start, end, sensor a, sensor b)
GRID_DAYS = 7
FULL_CROP = np.array([0., 0., 16., 16., 0.], np.float32)


def dedup_same_date(idx, yr, doy):
    """Keep the first image per (year, doy): adjacent scenes of one orbit are acquired the same day."""
    if len(idx) < 2:
        return idx
    key = yr[idx].astype(np.int64) * 1000 + doy[idx].astype(np.int64)
    _, first = np.unique(key, return_index=True)
    return idx[np.sort(first)]


def _times(dyear, sen, yr, doy, sc):
    m = sen == sc
    if not m.any():
        return np.zeros(0)
    key = yr[m].astype(np.int64) * 1000 + doy[m].astype(np.int64)
    _, first = np.unique(key, return_index=True)
    return np.sort(dyear[m][first])


def good_t0_two(rng, dyear, sen, yr, doy, lo, hi, sa, sb, need, jitter=True):
    """Two-sensor era: window start in [lo, hi) on the 7-day grid where both sensors have >= need distinct-date
    images in [t0, t0 + 1); uniform among the good grid points (+ jitter inside the grid cell). None if none."""
    ta, tb = _times(dyear, sen, yr, doy, sa), _times(dyear, sen, yr, doy, sb)
    if len(ta) < need or len(tb) < need:
        return None
    grid = np.arange(lo, hi, GRID_DAYS / 365.25)
    ca = np.searchsorted(ta, grid + 1.0, side="left") - np.searchsorted(ta, grid, side="left")
    cb = np.searchsorted(tb, grid + 1.0, side="left") - np.searchsorted(tb, grid, side="left")
    good = np.where((ca >= need) & (cb >= need))[0]
    if len(good) == 0:
        return None
    g0 = grid[int(good[int(rng.integers(len(good)))])]
    if not jitter:
        return float(min(g0, hi - 1e-9))
    return float(min(g0 + rng.uniform(0, GRID_DAYS / 365.25), hi - 1e-9))


def good_t0_single(rng, dyear, sen, yr, doy, lo, hi, sa, need, jitter=True):
    """Single-sensor era: window [t0, t0 + 1) inside the era (t0 <= hi - 1) with >= need distinct-date images of sensor sa."""
    m = sen == sa
    if m.sum() < need or hi - 1.0 < lo:
        return None
    key = yr[m].astype(np.int64) * 1000 + doy[m].astype(np.int64)
    _, first = np.unique(key, return_index=True); ta = np.sort(dyear[m][first])
    grid = np.arange(lo, hi - 1.0 + 1e-9, GRID_DAYS / 365.25)
    cnt = np.searchsorted(ta, grid + 1.0, side="left") - np.searchsorted(ta, grid, side="left")
    good = np.where(cnt >= need)[0]
    if len(good) == 0:
        return None
    g0 = grid[int(good[int(rng.integers(len(good)))])]
    if not jitter:
        return float(g0)
    return float(min(g0 + rng.uniform(0, GRID_DAYS / 365.25), hi - 1.0))


class SequencePairDataset(Dataset):
    MAX_RETRY = 300

    def __init__(self, hdf5_dir, patch_parquet, eligibility_npz, band_stats, dt_mean, dt_std, n_frames=T_MAX,
                 valid_qa=VALID_QA, min_scenes=MIN_SCENES, rrc_scale=RRC_SCALE):
        super().__init__()
        self.hdf5_dir = Path(hdf5_dir)
        self.t = int(n_frames)
        self.dt_mean, self.dt_std = float(dt_mean), float(dt_std)
        self.valid_qa = tuple(int(v) for v in valid_qa)
        self.rrc_scale = tuple(rrc_scale)
        self.rng_salt = 0                       # set to the resume step so a resumed run does not replay the sample stream
        self.band_mean, self.band_std = load_band_stats(band_stats)
        df = pd.read_parquet(patch_parquet, columns=["shard_id", "patch_idx", "n_valid_scenes"])
        df = df[df.n_valid_scenes >= min_scenes].reset_index(drop=True)
        self.shard_ids = df.shard_id.to_numpy(); self.patch_idx = df.patch_idx.to_numpy()
        self.n = len(df)
        e = np.load(eligibility_npz, allow_pickle=False)
        key2row = {(str(s), int(p)): r for r, (s, p) in enumerate(zip(self.shard_ids, self.patch_idx))}
        rows = np.array([key2row.get((str(s), int(p)), -1) for s, p in zip(e["shard_ids"], e["patch_idx"])])
        assert (rows >= 0).all(), "eligibility table lists a patch that is not in the patch table"
        assert e["elig"].shape[1] == len(ERAS) and "maxcnt" in e.files, "eligibility table must have 4 eras and maxcnt (scripts/build_eligibility.py)"
        self.rowids = rows
        self.maxcnt = np.asarray(e["maxcnt"], np.int32)
        self.n_eligible = [int(x) for x in np.asarray(e["elig"], bool).sum(0)]
        self._rows_cache = {}
        self._h5 = {}; self._access = 0

    def __len__(self):
        return self.n

    def __getstate__(self):
        s = self.__dict__.copy(); s["_h5"] = {}
        return s

    def _get_h5(self, shard_id):
        self._access += 1
        if self._access % 200 == 0:
            for h in self._h5.values():
                h.close()
            self._h5.clear()
        if shard_id not in self._h5:
            self._h5[shard_id] = h5py.File(self.hdf5_dir / f"{shard_id}.h5", "r")
        return self._h5[shard_id]

    def eligible_rows(self, e, K):
        """Dataset rows eligible in era e (single-sensor era: windows with >= 2K distinct-date images of the sensor)."""
        key = (int(e), int(K))
        if key not in self._rows_cache:
            lo, hi, sa, sb = ERAS[e]
            m = (self.maxcnt[:, e] >= 2 * K) if sa == sb else (self.maxcnt[:, e] > 0)
            r = np.sort(self.rowids[m])
            if len(r) == 0:
                raise ValueError(f"no patch has enough images for era {e} ({lo}-{hi}, sequence length {K}); "
                                 "add data for that period or edit ERAS in landsat_lejepa/data.py")
            self._rows_cache[key] = r
        return self._rows_cache[key]

    def _px(self, raw):
        """raw int16 [T, 16, 16, 8] -> [T, 7, 16, 16]: 6 standardised bands + valid mask (QA in valid set, no fill, no saturation)."""
        arr = standardize(raw, self.band_mean, self.band_std)
        vm = valid_mask(raw, self.valid_qa).astype(np.float32)[:, None]
        return np.concatenate([np.ascontiguousarray(arr.transpose(0, 3, 1, 2)), vm], 1)

    def _view(self, g, sel, yr, doy, anchor):
        sel = np.sort(sel)
        px = self._px(g["imagery"][sel])
        dyear = yr[sel] + (doy[sel] - 1) / 365.25
        act = np.full((len(sel), 2), np.nan, np.float32)
        act[:-1, 0] = (np.diff(dyear).astype(np.float32) - self.dt_mean) / self.dt_std
        phase = (dyear - anchor).astype(np.float32)
        act[:-1, 1] = phase[1:]
        return px, act, phase

    def __getitem__(self, key):
        """key = (index, era, K): index seeds the random stream, era and K come from EraBatchSampler."""
        i, e, K = int(key[0]), int(key[1]), int(key[2])
        wi = torch.utils.data.get_worker_info()
        self._calls = getattr(self, "_calls", 0) + 1
        salt = [int(self.rng_salt)] if self.rng_salt else []
        # per-sample stream; the constants in the seed lists (here and in EraBatchSampler) only separate the streams
        rng = np.random.default_rng([int(wi.seed) if wi is not None else 0, i, self._calls, 1964] + salt)
        lo, hi, sa, sb = ERAS[e]; single = sa == sb
        T = K if single else self.t
        need = 2 * T if single else self.t
        rows = self.eligible_rows(e, T if single else 0)
        j = None; tries = 0
        for _ in range(self.MAX_RETRY):
            if j is None:
                j = int(rows[int(rng.integers(len(rows)))]); tries = 0
            tries += 1
            g = self._get_h5(self.shard_ids[j])[f"patch_{int(self.patch_idx[j]):05d}"]
            yr, doy = g["year"][:], g["doy"][:]
            sen = np.minimum(g["sensor"][:], 2)
            dyear = yr + (doy - 1) / 365.25
            jit = tries <= 4
            t0 = (good_t0_single(rng, dyear, sen, yr, doy, lo, hi, sa, need, jitter=jit) if single
                  else good_t0_two(rng, dyear, sen, yr, doy, lo, hi, sa, sb, need, jitter=jit))
            if t0 is None:
                j = None; continue
            win = (dyear >= t0) & (dyear < t0 + 1.0)
            if single:
                ia_all = dedup_same_date(np.where(win & (sen == sa))[0], yr, doy)
                if len(ia_all) < need:
                    if tries > 5:
                        j = None
                    continue
                perm = rng.permutation(ia_all)
                sel_a, sel_b = np.sort(perm[:T]), np.sort(perm[T:2 * T])
            else:
                ia = dedup_same_date(np.where(win & (sen == sa))[0], yr, doy)
                ib = dedup_same_date(np.where(win & (sen == sb))[0], yr, doy)
                if len(ia) < need or len(ib) < need:
                    if tries > 5:
                        j = None
                    continue
                sel_a = np.sort(rng.choice(ia, T, replace=False)); sel_b = np.sort(rng.choice(ib, T, replace=False))
            anchor = float(int(min(dyear[sel_a[0]], dyear[sel_b[0]])))
            pa, aa, pha = self._view(g, sel_a, yr, doy, anchor)
            pb, ab, phb = self._view(g, sel_b, yr, doy, anchor)
            crop = np.stack([FULL_CROP, FULL_CROP]).astype(np.float32); prm = []
            for v in range(2):
                top, left, h, w = rrc_params(rng, size=16, scale=self.rrc_scale)
                flip = float(rng.random() < 0.5)
                prm.append((top, left, h, w, flip)); crop[v] = [top, left, h, w, flip]
            pa = apply_view_crop(pa, *prm[0]); pb = apply_view_crop(pb, *prm[1])
            return {"pixels": torch.from_numpy(np.stack([pa, pb])), "action": torch.from_numpy(np.stack([aa, ab])),
                    "phase": torch.from_numpy(np.stack([pha, phb])), "crop": torch.from_numpy(crop),
                    "era": torch.tensor(e, dtype=torch.int8)}
        raise RuntimeError(f"no valid sample after {self.MAX_RETRY} draws (index {i}, era {e}, K {K})")


def collate(batch):
    return {k: torch.stack([b[k] for b in batch]) for k in batch[0]}


class EraBatchSampler:
    """Batch sampler: batch b of epoch ep draws (era, T) from the stream (seed, 2027, ep, b), identical on all ranks,
    and yields (index, era, T) tuples; the indices are a rank-split permutation that only seeds the per-sample stream.
    Era probabilities are proportional to the era durations."""

    def __init__(self, n, batch_size, rank=0, world=1, seed=0, ks=SINGLE_KS, t_cross=T_MAX):
        self.n, self.bs, self.rank, self.world, self.seed = int(n), int(batch_size), int(rank), int(world), int(seed)
        self.ks, self.t_cross, self.epoch = tuple(int(k) for k in ks), int(t_cross), 0
        dur = np.array([hi - lo for lo, hi, _, _ in ERAS], float)
        self.single_e, self.cross_e = [0, 2], [1, 3]
        self.p_single = float((dur[0] + dur[2]) / dur.sum())
        sw, cw = dur[[0, 2]], dur[[1, 3]]
        self.single_w = sw / sw.sum(); self.cross_w = cw / cw.sum()

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return (self.n // self.world) // self.bs

    def mode(self, b):
        gm = np.random.default_rng([self.seed, 2027, self.epoch, int(b)])
        if gm.random() < self.p_single:
            return int(self.single_e[int(gm.choice(len(self.single_e), p=self.single_w))]), int(self.ks[int(gm.integers(len(self.ks)))])
        return int(self.cross_e[int(gm.choice(len(self.cross_e), p=self.cross_w))]), self.t_cross

    def __iter__(self):
        perm = np.random.default_rng([self.seed, 1009, self.epoch]).permutation(self.n)
        mine = perm[self.rank::self.world][: self.n // self.world]
        for b in range(len(self)):
            e, K = self.mode(b)
            yield [(int(i), e, K) for i in mine[b * self.bs:(b + 1) * self.bs]]
