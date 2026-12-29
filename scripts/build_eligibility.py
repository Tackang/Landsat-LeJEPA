#!/usr/bin/env python3
"""Build the patch x era eligibility table used by the training sampler (metadata only, CPU).

For every patch and era: the one-year window starts on a 7-day grid inside the era are scanned.
  two-sensor era : a start is good when both sensors have >= 12 distinct-date images in [t0, t0 + 1 y);
                   maxcnt = max over starts of min(count a, count b) (0 when no start is good)
  single-sensor era: starts with t0 <= era end - 1 y; maxcnt = max over starts of the sensor's distinct-date image count;
                   a start is good when that count >= 4 (two sequences of two images)
Output npz: shard_ids, patch_idx, elig [N, 4] (n_good > 0), n_good_t0 [N, 4], maxcnt [N, 4]; plus a json summary.
"""
import argparse, json, sys, time
from multiprocessing import Pool
from pathlib import Path
import h5py, numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from landsat_lejepa.data import ERAS, GRID_DAYS  # noqa: E402

NEED_TWO, NEED_SINGLE = 12, 4


def _times(dyear, key, m):
    _, first = np.unique(key[m], return_index=True)
    return np.unique(dyear[m][first])


def one_shard(args):
    hdf5_dir, sid, pidx_list = args
    out = np.zeros((len(pidx_list), len(ERAS)), np.int32); mx = np.zeros((len(pidx_list), len(ERAS)), np.int32)
    with h5py.File(Path(hdf5_dir) / f"{sid}.h5", "r") as h:
        for k, pidx in enumerate(pidx_list):
            g = h[f"patch_{int(pidx):05d}"]
            yr = g["year"][:].astype(np.int64); doy = g["doy"][:].astype(np.int64); sen = np.minimum(g["sensor"][:], 2)
            key = yr * 1000 + doy; dyear = yr + (doy - 1) / 365.25
            if (np.diff(dyear) < 0).any():
                raise ValueError(f"{sid}.h5 patch_{int(pidx):05d}: images are not sorted by date (sort imagery, year, doy, sensor by year and day of year)")
            for e, (lo, hi, sa, sb) in enumerate(ERAS):
                ta = _times(dyear, key, sen == sa)
                if sa == sb:
                    if len(ta) < NEED_SINGLE or hi - 1.0 < lo:
                        continue
                    grid = np.arange(lo, hi - 1.0 + 1e-9, GRID_DAYS / 365.25)
                    cnt = np.searchsorted(ta, grid + 1.0, side="left") - np.searchsorted(ta, grid, side="left")
                    mx[k, e] = int(cnt.max()); out[k, e] = int((cnt >= NEED_SINGLE).sum())
                    continue
                tb = _times(dyear, key, sen == sb)
                if len(ta) < NEED_TWO or len(tb) < NEED_TWO:
                    continue
                grid = np.arange(lo, hi, GRID_DAYS / 365.25)
                ca = np.searchsorted(ta, grid + 1.0, side="left") - np.searchsorted(ta, grid, side="left")
                cb = np.searchsorted(tb, grid + 1.0, side="left") - np.searchsorted(tb, grid, side="left")
                good = (ca >= NEED_TWO) & (cb >= NEED_TWO)
                out[k, e] = int(good.sum()); mx[k, e] = int(np.minimum(ca, cb).max()) if good.any() else 0
    return sid, pidx_list, out, mx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hdf5-dir", required=True); ap.add_argument("--patch-parquet", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--min-scenes", type=int, default=30); ap.add_argument("--nproc", type=int, default=12)
    ap.add_argument("--shards", default="", help="comma list of shard ids (subset, for checks)")
    a = ap.parse_args()
    df = pd.read_parquet(a.patch_parquet, columns=["shard_id", "patch_idx", "n_valid_scenes"])
    df = df[df.n_valid_scenes >= a.min_scenes].reset_index(drop=True)
    if a.shards:
        df = df[df.shard_id.isin(a.shards.split(","))].reset_index(drop=True)
    jobs = [(a.hdf5_dir, sid, grp.patch_idx.to_numpy()) for sid, grp in df.groupby("shard_id", sort=False)]
    t0 = time.time(); res = {}
    with Pool(a.nproc) as pool:
        for i, (sid, pl, out, mx) in enumerate(pool.imap_unordered(one_shard, jobs)):
            res[sid] = (pl, out, mx); print(f"  {i+1}/{len(jobs)} {sid} ({time.time()-t0:.0f}s)", flush=True)
    N = len(df); n_good = np.zeros((N, len(ERAS)), np.int32); maxcnt = np.zeros((N, len(ERAS)), np.int32)
    pos = {(s, int(p)): i for i, (s, p) in enumerate(zip(df.shard_id, df.patch_idx))}
    for sid, (pl, out, mx) in res.items():
        for k, p in enumerate(pl):
            n_good[pos[(sid, int(p))]] = out[k]; maxcnt[pos[(sid, int(p))]] = mx[k]
    elig = n_good > 0
    np.savez_compressed(a.out, shard_ids=df.shard_id.to_numpy().astype(str), patch_idx=df.patch_idx.to_numpy(), elig=elig, n_good_t0=n_good, maxcnt=maxcnt)
    summ = {"n_patch": int(N), "eligible_per_era": [int(x) for x in elig.sum(0)], "grid_days": GRID_DAYS, "need_two_sensor": NEED_TWO,
            "need_single_sensor": NEED_SINGLE, "elapsed_s": round(time.time() - t0), "when": time.strftime("%Y-%m-%d %H:%M")}
    json.dump(summ, open(str(a.out).replace(".npz", ".json"), "w"), indent=1); print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
