"""Per-window observation selection: every 16 x 16 window (the size of a training patch) picks its own <= 12 scenes
among the scenes that cover it.

Rule: candidates = scenes of the year whose valid-QA fraction (clear, water, snow — i.e. everything but cloud, shadow,
fill) over the window's real pixels is >= 0.5; among same-date scenes only the first eligible one per window
(adjacent WRS rows are acquired the same day; removing them globally would empty whole bands of the tile);
score = valid fraction; one best per calendar month, then runner-ups by score, up to 12; ties broken by
(-score, DOY, scene_id); returned in chronological order. A window with no eligible scene stays empty.
The valid fractions are exact box sums over integral images (one QA plane per scene in memory at a time).
"""
import os
from datetime import date
import numpy as np

QA_IDX = 7
VALID_QA = (0, 1, 3)
CAP = 12
VALID_MIN = 0.5
SELECTION_DESC = ("per inference window: scenes of the year with valid-QA fraction (clear, water, snow) >= 0.5 over the window; "
                  "same-date scenes: first eligible per window; score = valid fraction; best per calendar month, then runner-ups "
                  "by score, <= 12; ties (-score, DOY, scene_id); chronological")


# ----------------------------------------------------------------------------- window QA statistics
def _integral(b):
    S = np.zeros((b.shape[0] + 1, b.shape[1] + 1), np.int32)
    np.cumsum(np.cumsum(b, axis=0, dtype=np.int32), axis=1, out=S[1:, 1:])
    return S


def _box_sums(S, r0, r1, c0, c1):
    return (S[r1[:, None], c1[None, :]] - S[r0[:, None], c1[None, :]]
            - S[r1[:, None], c0[None, :]] + S[r0[:, None], c0[None, :]])


def window_valid_fraction(qa_planes_iter, n_scenes, H, W, grid_y, gx, pad, win=16):
    """QA planes [H, W] (chronological iterator) -> vfrac [K, nY, nX]: fraction of each window's real (unpadded)
    pixels flagged clear, water or snow. grid_y / gx are the window origins on the padded grid."""
    gy = np.asarray(grid_y, np.int64); gxa = np.asarray(gx, np.int64)
    r0 = np.clip(gy - pad, 0, H); r1 = np.clip(gy - pad + win, 0, H)
    c0 = np.clip(gxa - pad, 0, W); c1 = np.clip(gxa - pad + win, 0, W)
    n_real = ((r1 - r0)[:, None] * (c1 - c0)[None, :]).astype(np.float32)
    vfrac = np.zeros((n_scenes, len(gy), len(gxa)), np.float32)
    for k, qa in enumerate(qa_planes_iter):
        n_val = _box_sums(_integral(np.isin(np.asarray(qa), VALID_QA)), r0, r1, c0, c1)
        vfrac[k] = n_val / n_real
    return vfrac


# ----------------------------------------------------------------------------- selection
def chrono_rank(doys, sids):
    """Deterministic chronological order: (DOY, scene_id) lexicographic."""
    doys = np.asarray(doys)
    sids = np.asarray([str(s) for s in sids])
    order = np.lexsort((sids, doys))
    rank = np.empty(len(doys), np.int64)
    rank[order] = np.arange(len(doys))
    return order, rank


def select_windows(vfrac, doys, sids, year, cap=CAP):
    """vfrac [K, *S] valid-QA fraction per scene and window (S = window grid shape; S=() for one window).
    Returns sel [*S, cap] (scene indices into axis 0, -1 = empty slot, chronological) and nsel [*S]."""
    vfrac = np.asarray(vfrac, np.float32)
    K = vfrac.shape[0]
    S = vfrac.shape[1:]
    squeeze = (S == ())
    if squeeze:
        vfrac = vfrac[:, None]; S = (1,)
    sel = np.full(S + (cap,), -1, np.int32)
    nsel = np.zeros(S, np.int32)
    if K == 0 or cap <= 0:
        return (sel[0], nsel[0]) if squeeze else (sel, nsel)
    capk = int(min(cap, K))
    order, _ = chrono_rank(doys, sids)
    v_c = vfrac[order]
    base = date(int(year), 1, 1).toordinal()
    month = np.array([date.fromordinal(base + int(d) - 1).month for d in np.asarray(doys)[order]])
    ok = v_c >= VALID_MIN
    # same-date scenes: per window, keep only the first eligible one
    d_sorted = np.asarray(doys)[order]
    gid = np.cumsum(np.r_[True, d_sorted[1:] != d_sorted[:-1]]) - 1
    for g in np.where(np.bincount(gid) > 1)[0]:
        mi = np.where(gid == g)[0]
        okg = ok[mi]
        ok[mi] = okg & ((np.cumsum(okg, axis=0) - okg) == 0)
    used = np.zeros_like(ok)
    selr = np.full(S + (capk,), -1, np.int32)
    # 1) best per month (ties -> earliest); if more months than slots, top-capk by score (ties chronological)
    mb = np.full((12,) + S, -1, np.int64)
    mbs = np.full((12,) + S, -np.inf, np.float32)
    for mo in range(1, 13):
        mi = np.where(month == mo)[0]
        if not len(mi):
            continue
        v = np.where(ok[mi], v_c[mi], -1.0)
        best = v.argmax(0)
        has = v.max(0) >= 0
        mb[mo - 1] = np.where(has, mi[best], -1)
        mbs[mo - 1] = np.where(has, v.max(0), -np.inf)
    morder = np.argsort(-mbs, axis=0, kind="stable")
    for r in range(12):
        cand_m = morder[r]
        gi = np.take_along_axis(mb, cand_m[None], 0)[0]
        pos = np.nonzero((gi >= 0) & (nsel < capk))
        if not len(pos[0]):
            continue
        selr[pos + (nsel[pos],)] = gi[pos]
        used[(gi[pos],) + pos] = True
        nsel[pos] += 1
    # 2) remaining slots: runner-ups by score (stable -> chronological ties)
    rank_order = np.argsort(-v_c, axis=0, kind="stable")
    for r in range(K):
        need = nsel < capk
        if not need.any():
            break
        cand = rank_order[r]
        okc = np.take_along_axis(ok, cand[None], 0)[0] & need
        usedc = np.take_along_axis(used, cand[None], 0)[0]
        pos = np.nonzero(okc & ~usedc)
        selr[pos + (nsel[pos],)] = cand[pos]
        used[(cand[pos],) + pos] = True
        nsel[pos] += 1
    # 3) chronological order, empty slots last, back to input indices
    big = np.where(selr < 0, K, selr)
    big.sort(axis=-1)
    srt = np.where(big >= K, -1, big)
    sel[..., :capk] = np.where(srt >= 0, order[np.clip(srt, 0, K - 1)], -1).astype(np.int32)
    return (sel[0], nsel[0]) if squeeze else (sel, nsel)


def selection_sidecar(sel, nsel, files, doys, year, tile, grid_y=None, gx=None, extra=None):
    """Reproducibility sidecar (.sel.npz) stored next to each product tile: the scenes selected for every window
    (sel, indices into files), their number (nsel), the scene list and the rule."""
    cap = sel.shape[-1]
    nsel_hist = np.bincount(nsel.ravel(), minlength=cap + 1)[:cap + 1]
    d = {"sel": sel.astype(np.int16), "nsel": nsel.astype(np.int8),
         "files": np.array([os.path.basename(f) for f in files]),
         "doys": np.asarray(doys, np.int16), "year": int(year), "tile": str(tile),
         "nsel_hist": nsel_hist.astype(np.int64), "rule": SELECTION_DESC,
         "relaxed": np.zeros(nsel.shape, bool)}   # always False; kept so the file layout matches the published sidecars
    if grid_y is not None:
        d["grid_y"] = np.asarray(grid_y, np.int32); d["gx"] = np.asarray(gx, np.int32)
    if extra:
        d.update(extra)
    return d
