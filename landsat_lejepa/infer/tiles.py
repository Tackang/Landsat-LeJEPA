"""ARD tile geometry: scene filenames, tile geotransforms, the tile index and the mosaic rule.

Point reads (assign_tiles): a pixel inside several (overlapping) tiles is read from the containing tile whose centroid
is nearest (Voronoi over tile centroids). It has no axis assumption, so the 1-degree tiles — tilted when projected to
UTM — leave neither gaps nor duplicates. The published maps are mosaicked by clipping each map to its own 1-degree cell
(README, configs/product.yaml); the two rules pick a different tile only within about 16 pixels of a 1-degree line
(0.46 % of pixels), where both tiles were computed with the full margin.
"""
import glob
import os
import pickle
import numpy as np


def scene_date(fn):
    """Scene file name {sensor}{path}{row}{year}{DOY}*.npy, e.g. LC81170342013218.npy
    -> (sensor code LT4/LT5/LE7/LC8/LC9, year, DOY)."""
    b = os.path.basename(fn)
    return b[:3], int(b[9:13]), int(b[13:16])


def tile_geotransform(ard_root, tile):
    """{tile}/geotransform/*.pkl -> (GeoTransform tuple, projection WKT, Cols, Rows)."""
    gp = sorted(glob.glob(f"{ard_root}/{tile}/geotransform/*.pkl"))[0]
    d = pickle.load(open(gp, "rb"))
    v = next(iter(d.values()))
    return tuple(v["GeoTransform"]), v["Projection"], int(v["Cols"]), int(v["Rows"])


def list_tiles(ard_root):
    """Tile folders of an input root: every subfolder that holds a geotransform/ folder."""
    return sorted(os.path.basename(os.path.dirname(p.rstrip("/"))) for p in glob.glob(f"{ard_root}/*/geotransform/"))


def build_tile_index(ard_root):
    """[(tile, x0, y0(top), x1, y1(bottom), GT, Cols, Rows), ...] for every tile folder."""
    idx = []
    for t in list_tiles(ard_root):
        GT, _, Cols, Rows = tile_geotransform(ard_root, t)
        idx.append((t, GT[0], GT[3], GT[0] + 30 * Cols, GT[3] - 30 * Rows, GT, Cols, Rows))
    return idx


def tile_centroids(idx):
    return [(0.5 * (x0 + x1), 0.5 * (y0 + y1)) for (t, x0, y0, x1, y1, GT, C, R) in idx]


def assign_tiles(xs, ys, idx):
    """Map coordinates -> (tile index, row, col) by the mosaic rule; -1 where no tile contains the point."""
    xs = np.asarray(xs, np.float64); ys = np.asarray(ys, np.float64)
    cents = tile_centroids(idx)
    best = np.full(len(xs), -1, np.int32); bestd = np.full(len(xs), np.inf)
    rows = np.zeros(len(xs), np.int64); cols = np.zeros(len(xs), np.int64)
    for k, (t, x0, y0, x1, y1, GT, C, R) in enumerate(idx):
        m = (xs >= x0) & (xs < x1) & (ys <= y0) & (ys > y1)
        if not m.any():
            continue
        cx, cy = cents[k]
        d = (xs[m] - cx) ** 2 + (ys[m] - cy) ** 2
        mi = np.where(m)[0]; better = d < bestd[mi]
        sel = mi[better]
        c = ((xs[sel] - GT[0]) / 30).astype(np.int64); r = ((GT[3] - ys[sel]) / 30).astype(np.int64)
        okb = (c >= 0) & (c < C) & (r >= 0) & (r < R)
        sel = sel[okb]; best[sel] = k; bestd[sel] = d[better][okb]; rows[sel] = r[okb]; cols[sel] = c[okb]
    return best, rows, cols


def mirror_rows(p0, p1, pad, H):
    """Padded rows [p0, p1) -> source rows under numpy 'reflect' padding (edge not repeated)."""
    pr = np.arange(p0, p1) - pad
    per = 2 * (H - 1)
    idx = np.abs(pr) % per
    idx = np.where(idx >= H, per - idx, idx)
    return idx.astype(np.int64)
