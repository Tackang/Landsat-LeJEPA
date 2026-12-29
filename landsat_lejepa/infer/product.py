"""Seamless annual representation-map production for one (tile, year).

Per tile-year: the scenes of the year, chronological -> window grid (16 x 16 windows, stride 6, tile reflect-padded
by 4 px so every pixel can be a window centre) -> per-window QA statistics and scene selection (selection.py) -> row
strips: windows batched by their scene count K, each window's own scenes gathered by index, one forward per batch ->
the central 8 x 8 of each window Hann-blended into the strip canvas -> int8 quantisation q = clip(round(16 * feat),
-127, 127) -> nodata where no window contributed or the pixel has zero valid observations among the contributing
scenes. Quality layer: per-pixel count of valid observations (max over contributing windows).
"""
import os
import re
import time
import numpy as np
import torch

from .selection import window_valid_fraction, select_windows, selection_sidecar, SELECTION_DESC, CAP, QA_IDX, VALID_QA
from .tiles import scene_date, mirror_rows

WIN = 16                        # window (= training patch) size
KEEP = 8                        # central block kept per window
STRIDE = 6                      # window stride
PAD = (WIN - KEEP) // 2         # reflect padding so that edge pixels can be window centres
QUANT = 16.0                    # q = round(16 * feat); fixed scale, dequantisation feat = q / 16
NODATA = -128


def _epsg(wkt):
    """EPSG code of a projection WKT (its last AUTHORITY entry), or None."""
    m = re.findall(r'AUTHORITY\["EPSG","(\d+)"\]', wkt or "")
    return int(m[-1]) if m else None


def _hann(keep=KEEP):
    h1 = np.hanning(keep + 2)[1:-1].astype(np.float32)
    return np.outer(h1, h1).astype(np.float32)


def _quantize(F, device, chunk=262144):
    out = np.empty(F.shape, np.int8)
    for i in range(0, F.shape[0], chunk):
        t = torch.from_numpy(F[i:i + chunk]).to(device)
        q = torch.clamp(torch.round(t * QUANT), -127, 127)
        out[i:i + chunk] = q.to(torch.int8).cpu().numpy()
    return out


@torch.no_grad()
def _blend_windows(ctx, pxf_g, valid3, sid, doys_w, year, ys, xs, p0, R0, R1, W, canv_g, wsum_g, nvalid_px, img_budget, hann):
    """Windows sharing the same K: gather each window's scenes, forward, Hann-accumulate the central block (GPU
    index_add) and update the per-pixel valid-observation count (padded row = y + PAD - p0)."""
    device = ctx.device
    B, K = sid.shape
    Hs = R1 - R0
    hw = torch.from_numpy(hann).to(device)
    a16 = torch.arange(WIN, device=device); ak = torch.arange(KEEP, device=device)
    bs = max(1, img_budget // max(K, 1))
    sid_t = torch.from_numpy(sid).to(device)
    ys_t = torch.from_numpy(ys).to(device); xs_t = torch.from_numpy(xs).to(device)
    dyear = year + (doys_w.astype(np.float64) - 1) / 365.25
    ph = (dyear - float(year)).astype(np.float32)
    for i0 in range(0, B, bs):
        b = slice(i0, i0 + bs); nb = min(bs, B - i0)
        iy = (ys_t[b] - p0)[:, None] + a16
        ix = xs_t[b][:, None] + a16
        px = pxf_g[sid_t[b][:, :, None, None], :, iy[:, None, :, None], ix[:, None, None, :]]   # [nb, K, 16, 16, 6]
        pt = px.permute(0, 1, 4, 2, 3).contiguous()
        m = ctx.forward_windows(pt, ph[b])                                                      # [nb, 256, Dm]
        Dh = m.shape[-1]
        cen = m.reshape(nb, WIN, WIN, Dh)[:, PAD:PAD + KEEP, PAD:PAD + KEEP, :]
        gy0 = ys_t[b][:, None] + ak
        gx0 = xs_t[b][:, None] + ak
        vr = (gy0 >= R0) & (gy0 < R1); vc = (gx0 >= 0) & (gx0 < W)
        w2 = hw[None] * vr[:, :, None].float() * vc[:, None, :].float()
        ri = (gy0 - R0).clamp(0, Hs - 1); ci = gx0.clamp(0, W - 1)
        idx = (ri[:, :, None] * W + ci[:, None, :]).reshape(-1)
        canv_g.index_add_(0, idx, (cen * w2[..., None]).reshape(-1, Dh))
        wsum_g.index_add_(0, idx, w2.reshape(-1, 1))
        sid_b = sid[b]; ys_b = ys[b]; xs_b = xs[b]
        ry = (ys_b[:, None] + PAD - p0) + np.arange(KEEP)[None]
        cx = xs_b[:, None] + np.arange(KEEP)[None]
        cnt = valid3[sid_b[:, :, None, None], ry[:, None, :, None], np.clip(cx, 0, W - 1)[:, None, None, :]].sum(1)
        for j in range(nb):
            r0, r1 = max(int(ys_b[j]), R0), min(int(ys_b[j]) + KEEP, R1)
            c0, c1 = max(int(xs_b[j]), 0), min(int(xs_b[j]) + KEEP, W)
            if r1 > r0 and c1 > c0:
                blk = nvalid_px[r0 - R0:r1 - R0, c0:c1]
                np.maximum(blk, cnt[j, r0 - int(ys_b[j]):r1 - int(ys_b[j]), c0 - int(xs_b[j]):c1 - int(xs_b[j])].astype(np.uint8), out=blk)


def produce_tile_year(ctx, tile, year, files, geo, strip=512, img_budget=3072, max_rows=0, log=False,
                      tile_centroid=None, obs_cap=CAP):
    """files: scene paths of this tile (any year; the year filter is applied here). geo: (GT, proj WKT, Cols, Rows).
    max_rows > 0 limits the computation to the first rows (quick test). Returns (int8 [Dm, H, W], meta dict with
    '_sidecar') or (None, None) when the year has no scene."""
    GT, PROJW, Cols, Rows = geo
    H, W = Rows, Cols
    device = ctx.device
    files = [f for f in files if scene_date(f)[1] == year]
    files.sort(key=lambda f: (scene_date(f)[2], os.path.basename(f)))
    if not files:
        return None, None
    doy = np.array([scene_date(f)[2] for f in files], np.int64)
    smm = [np.load(f, mmap_mode="r") for f in files]
    for f, m in zip(files, smm):
        if m.shape != (H, W, 8) or m.dtype != np.int16:
            raise ValueError(f"{os.path.basename(f)}: {m.shape} {m.dtype}, expected ({H}, {W}, 8) int16 as in geotransform/ (README)")
    K = len(smm)
    Hp, Wp = H + 2 * PAD, W + 2 * PAD
    gx = sorted(set(list(range(0, Wp - WIN + 1, STRIDE)) + [Wp - WIN]))
    grid_y = sorted(set(list(range(0, Hp - WIN + 1, STRIDE)) + [Hp - WIN]))
    if max_rows:
        qhi = min(H, max_rows + WIN)
        def _qa_band(m):
            q = np.full((H, W), 255, np.uint8); q[:qhi] = np.asarray(m[:qhi, :, QA_IDX]); return q
        qa_iter = (_qa_band(m) for m in smm)
    else:
        qa_iter = (np.asarray(m[:, :, QA_IDX]) for m in smm)
    vfrac = window_valid_fraction(qa_iter, K, H, W, grid_y, gx, PAD, WIN)
    sids = [os.path.basename(f) for f in files]
    wsel, nsel = select_windows(vfrac, doy, sids, year, cap=obs_cap)
    del vfrac
    gy_index = {y: i for i, y in enumerate(grid_y)}
    sidecar = selection_sidecar(wsel, nsel, files, doy, year, tile, grid_y=grid_y, gx=gx,
                                extra={"win": WIN, "keep": KEEP, "stride": STRIDE, "pad": PAD})
    n_empty = int((nsel == 0).sum())
    hann = _hann(KEEP)
    Denc = ctx.Dm
    out = np.full((Denc, H, W), NODATA, np.int8)
    nvalid_full = np.zeros((H, W), np.uint8)
    Hlim = min(H, max_rows) if max_rows else H
    t0 = time.time(); nvalid = 0
    nsat = 0; nq = 0; fmax = 0.0
    for R0 in range(0, Hlim, strip):
        R1 = min(R0 + strip, H)
        gy = [y for y in grid_y if y < R1 and y + KEEP > R0]
        if not gy:
            continue
        p0, p1 = gy[0], gy[-1] + WIN
        oidx = mirror_rows(p0, p1, PAD, H)
        iy_rows = np.array([gy_index[y] for y in gy])
        W_sel = wsel[iy_rows]
        N_sel = nsel[iy_rows]
        yy, xx = np.nonzero(N_sel > 0)
        canvas = np.zeros((R1 - R0, W, Denc), np.float32)
        wsum = np.zeros((R1 - R0, W, 1), np.float32)
        nvalid_px = np.zeros((R1 - R0, W), np.uint8)
        if len(yy):
            used = np.unique(W_sel[yy, xx][W_sel[yy, xx] >= 0])
            loc = np.full(K, -1, np.int64); loc[used] = np.arange(len(used))
            core = np.stack([np.asarray(smm[i][oidx]) for i in used])
            qa_core = core[:, :, :, QA_IDX]
            valid3 = np.isin(qa_core, VALID_QA).astype(np.uint8)
            core = np.pad(core, ((0, 0), (0, 0), (PAD, PAD), (0, 0)), mode="reflect")
            pxf = ctx.prep(core); del core
            pxf_g = torch.from_numpy(pxf).to(device); del pxf
            canv_g = torch.zeros((R1 - R0) * W, Denc, device=device)
            wsum_g = torch.zeros((R1 - R0) * W, 1, device=device)
            ys_all = np.array([gy[i] for i in yy]); xs_all = np.array([gx[j] for j in xx])
            for Kw in np.unique(N_sel[yy, xx]):
                mK = N_sel[yy, xx] == Kw
                sel_k = W_sel[yy[mK], xx[mK], :Kw]
                _blend_windows(ctx, pxf_g, valid3, loc[sel_k], doy[sel_k], year, ys_all[mK], xs_all[mK],
                               p0, R0, R1, W, canv_g, wsum_g, nvalid_px, img_budget, hann)
            canvas += canv_g.reshape(R1 - R0, W, -1).cpu().numpy(); wsum += wsum_g.reshape(R1 - R0, W, 1).cpu().numpy()
            del pxf_g, canv_g, wsum_g
        feat = canvas / np.maximum(wsum, 1e-6)
        q = _quantize(feat.reshape(-1, Denc), device).reshape(R1 - R0, W, Denc)
        ok_px = (wsum[..., 0] > 0) & (nvalid_px > 0)
        if ok_px.any():
            nsat += int((np.abs(q[ok_px].astype(np.int16)) >= 127).sum()); nq += int(ok_px.sum()) * Denc
            fmax = max(fmax, float(np.abs(feat[ok_px]).max()))
        q[~ok_px] = NODATA
        nvalid += int(ok_px.sum())
        out[:, R0:R1, :] = q.transpose(2, 0, 1)
        nvalid_full[R0:R1] = nvalid_px
        if log and (R0 // strip) % 2 == 0:
            r = R1 / max(time.time() - t0, 1e-6)
            print(f"    [{tile} {year}] rows {R1}/{H} K={K} ({r:.0f} row/s, ETA {(H - R1) / max(r, 1e-6):.0f}s)", flush=True)
    prov = ctx.provenance
    meta = {"tile": tile, "year": int(year), "H": H, "W": W, "bands": Denc,
            "dtype": "int8", "nodata": NODATA, "GeoTransform": list(GT),
            "Projection": PROJW, "epsg": _epsg(PROJW), "K_scenes": K,
            "obs_cap": obs_cap, "win": WIN, "keep": KEEP, "stride": STRIDE, "pad": PAD,
            "selection": SELECTION_DESC,
            "nsel_hist": sidecar["nsel_hist"].tolist(),
            "nsel_mean": round(float(nsel[nsel > 0].mean()), 3) if (nsel > 0).any() else 0.0,
            "n_windows": int(nsel.size), "n_windows_empty": n_empty,
            "valid_frac": round(nvalid / (H * W), 4),
            "nodata_rule": "no contributing window (no scene with valid QA {0,1,3} >= 50% in any covering window) OR zero valid-QA observations at the pixel among the contributing scenes",
            "quality_layer": "sidecar nvalid_px[H,W] uint8 = max over contributing windows of #scenes with valid QA {0,1,3} at the pixel",
            "mosaic_rule": "maps are produced per 1-degree cell with a margin of about 9 km (175-377 pixels) on each side, so neighbouring maps overlap; to mosaic, clip each map to its own 1-degree cell and discard the margins",
            "tile_centroid": [float(v) for v in tile_centroid] if tile_centroid else None,
            "method": f"seamless windows {WIN}x{WIN}, central {KEEP}x{KEEP} kept, stride {STRIDE}, Hann blend; per-window selection of <= {obs_cap} scenes",
            "model": f"Landsat-LeJEPA checkpoint step {prov['step']} (state {prov['state_sha256']}), {Denc}-d, int8 x{QUANT:.0f}",
            "quant": f"q = clip(round({QUANT:.0f} * feat), -127, 127); dequantisation feat = q / {QUANT:.0f}",
            "sat_frac": (nsat / nq) if nq else 0.0,
            "feat_abs_max": round(fmax, 4),
            "sat_gate_ok": bool(((nsat / nq) if nq else 0.0) <= 1e-6),
            "pipeline": "landsat_lejepa.infer.product",
            "provenance": dict(prov)}
    sidecar["nvalid_px"] = nvalid_full
    meta["_sidecar"] = sidecar
    return out, meta
