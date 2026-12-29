#!/usr/bin/env python3
"""Produce annual representation maps (int8, 128 bands) for every (tile, year).

Input: --input-dir with one folder per tile (scene .npy files + geotransform/, see README).
Output per tile and year in --out-dir: {tile}__{year}.feat.npy (int8 [128, H, W]), .meta.json, .sel.npz (selected
images per window + quality layer) and done/{tile}__{year}.json (finished units are skipped on a rerun).
scripts/to_cog.py turns the outputs into Cloud-Optimized GeoTIFFs.

Run: python scripts/produce.py --ckpt <checkpoint> --input-dir <input dir> --years 2019 --out-dir <out dir>
     [--tiles a,b] [--worker i --nworkers n]   (several GPUs: one process per GPU, each takes every n-th unit)
"""
import argparse, glob, json, os, sys, time
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from landsat_lejepa.infer import load_inference, produce_tile_year, build_tile_index, tile_centroids, tile_geotransform, list_tiles  # noqa: E402


def dump_atomic(obj, path):
    tmp = str(path) + ".tmp"
    json.dump(obj, open(tmp, "w"), ensure_ascii=False, default=str); os.replace(tmp, path)


def save_outputs(out, meta, tile, year, out_dir, t0, test_rows=0):
    ft = Path(out_dir) / f"{tile}__{year}.feat.npy"
    np.save(str(ft) + ".partial.npy", out); os.replace(str(ft) + ".partial.npy", ft)
    sc = meta.pop("_sidecar")
    scp = Path(out_dir) / f"{tile}__{year}.sel.npz"
    np.savez_compressed(str(scp) + ".partial.npz", **sc); os.replace(str(scp) + ".partial.npz", scp)
    meta["selection_sidecar"] = scp.name
    if test_rows:
        meta["limit_rows"] = test_rows
    dump_atomic(meta, Path(out_dir) / f"{tile}__{year}.meta.json")
    if not test_rows:
        dump_atomic({"elapsed_s": round(time.time() - t0), "valid_frac": meta["valid_frac"], "K": meta["K_scenes"],
                     "sat_frac": meta["sat_frac"], "stage": "feat_ready_for_cog"}, Path(out_dir) / "done" / f"{tile}__{year}.json")
    return ft


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--input-dir", required=True, help="one folder per tile with scene .npy files and geotransform/")
    ap.add_argument("--years", required=True, help="comma-separated years, e.g. 1989,2019")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tiles", default="", help="comma-separated tile folders (default: all)")
    ap.add_argument("--worker", type=int, default=0); ap.add_argument("--nworkers", type=int, default=1)
    ap.add_argument("--strip", type=int, default=512, help="rows per strip (memory)")
    ap.add_argument("--img-budget", type=int, default=3072, help="images per forward batch (memory)")
    ap.add_argument("--limit-rows", type=int, default=0, help="quick test: only the first N rows (no done marker)")
    args = ap.parse_args()
    tiles = [t for t in args.tiles.split(",") if t.strip()] if args.tiles else list_tiles(args.input_dir)
    unknown = sorted(set(tiles) - set(list_tiles(args.input_dir)))
    if unknown:
        raise SystemExit(f"--tiles: {unknown} not found in {args.input_dir} (a tile is a folder with a geotransform/ subfolder)")
    torch.set_num_threads(4)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ctx = load_inference(args.ckpt, device)
    idx = build_tile_index(args.input_dir); cent = {t[0]: c for t, c in zip(idx, tile_centroids(idx))}
    os.makedirs(Path(args.out_dir) / "done", exist_ok=True)
    p = ctx.provenance
    print(f"[init] step={p['step']} T={ctx.T} D={ctx.D} feat_dim={ctx.Dm} device={device} "
          f"dt={p['dt_mean']}/{p['dt_std']} precision={p['infer_precision']}", flush=True)
    years = [int(y) for y in args.years.split(",") if y.strip()]
    units = [(t, y) for t in tiles for y in years][args.worker::args.nworkers]
    print(f"[plan] worker {args.worker}/{args.nworkers}: {len(units)} units", flush=True)
    for tile, year in units:
        if (Path(args.out_dir) / "done" / f"{tile}__{year}.json").exists() and not args.limit_rows:
            print(f"[skip] {tile} {year} (done)", flush=True); continue
        t0 = time.time()
        files = sorted(glob.glob(f"{args.input_dir}/{tile}/*.npy"))
        out, meta = produce_tile_year(ctx, tile, year, files, tile_geotransform(args.input_dir, tile), strip=args.strip,
                                      img_budget=args.img_budget, max_rows=args.limit_rows, log=True,
                                      tile_centroid=cent.get(tile))
        if out is None:
            dump_atomic({"empty": True}, Path(args.out_dir) / "done" / f"{tile}__{year}.json")
            print(f"[empty] {tile} {year}: no scene of that year", flush=True); continue
        ft = save_outputs(out, meta, tile, year, args.out_dir, t0, test_rows=args.limit_rows)
        print(f"[map] {tile} {year} {out.shape} valid={meta['valid_frac']} K={meta['K_scenes']} "
              f"in {(time.time() - t0) / 60:.1f}m -> {ft.name}", flush=True)
        if args.limit_rows:
            return
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
