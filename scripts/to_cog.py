#!/usr/bin/env python3
"""Convert the outputs of scripts/produce.py ({in}/{tile}__{year}.feat.npy int8 [D,H,W] + .meta.json + .sel.npz) into
Cloud-Optimized GeoTIFFs: {out}/{year}/{tile}.tif (+ .aux.json, .sel.npz). Requires GDAL >= 3.7 (Int8).
COG options: DEFLATE + integer predictor, 512 blocks, BigTIFF, overviews (average). nodata = -128.
Dequantisation: feat = q / 16. All product metadata (provenance, selection rule, mosaic rule, quality layer,
saturation gate) is written as dataset tags. Quick-test outputs (--limit-rows) are skipped.
Needs the GDAL Python bindings. Run: python scripts/to_cog.py --in-dir <produce out dir> --out-dir <cog dir>"""
import argparse, glob, json, os, shutil, time
from pathlib import Path
import numpy as np
from osgeo import gdal
gdal.UseExceptions()

NODATA = -128
COPTS = ["COMPRESS=DEFLATE", "PREDICTOR=YES", "LEVEL=6", "BLOCKSIZE=512", "BIGTIFF=YES", "NUM_THREADS=ALL_CPUS",
         "OVERVIEWS=AUTO", "OVERVIEW_RESAMPLING=AVERAGE"]
TAG_KEYS = ("method", "model", "quant", "K_scenes", "valid_frac", "selection", "nodata_rule",
            "quality_layer", "mosaic_rule", "pipeline", "sat_frac", "feat_abs_max", "sat_gate_ok", "n_windows",
            "n_windows_empty", "nsel_mean", "selection_sidecar")


def convert_one(feat_path, meta_path, out_dir, done_dir):
    meta = json.load(open(meta_path))
    if meta.get("limit_rows"):
        print(f"[skip] {Path(feat_path).name}: quick-test output (--limit-rows)", flush=True); return None, 0.0
    tile, year, H, W = meta["tile"], meta["year"], meta["H"], meta["W"]
    NB = int(meta["bands"])
    arr = np.load(feat_path, mmap_mode="r")
    assert arr.shape == (NB, H, W), (arr.shape, NB, H, W)
    yr_dir = Path(out_dir) / str(year); yr_dir.mkdir(parents=True, exist_ok=True)
    final = yr_dir / f"{tile}.tif"; tmp = str(final) + ".tmp"
    if os.path.exists(tmp):
        os.remove(tmp)
    mem = gdal.GetDriverByName("MEM").Create("", W, H, NB, gdal.GDT_Int8)
    mem.SetGeoTransform(tuple(meta["GeoTransform"])); mem.SetProjection(meta["Projection"])
    mem.WriteArray(np.ascontiguousarray(arr))
    for b in range(NB):
        band = mem.GetRasterBand(b + 1); band.SetNoDataValue(NODATA); band.SetDescription(f"d{b:03d}")
    tags = {k: str(meta.get(k, "")) for k in TAG_KEYS}
    tags.update({"nodata": str(NODATA), "epsg": str(meta.get("epsg")),
                 "provenance": json.dumps(meta.get("provenance", {}), ensure_ascii=False),
                 "tile_centroid": json.dumps(meta.get("tile_centroid")), "nsel_hist": json.dumps(meta.get("nsel_hist", [])),
                 "keep_stride_pad": f"{meta.get('keep')}/{meta.get('stride')}/{meta.get('pad', 4)}", "dequant": "feat = q / 16"})
    mem.SetMetadata(tags)
    gdal.Translate(tmp, mem, format="COG", creationOptions=COPTS)
    mem = None
    os.replace(tmp, final)
    json.dump({"dequant": "feat = q / 16", "bands": NB, "nodata": NODATA, "epsg": meta.get("epsg"),
               "pipeline": meta.get("pipeline"), "model": meta.get("model")}, open(str(final) + ".aux.json", "w"))
    sc = feat_path[:-len(".feat.npy")] + ".sel.npz"
    if os.path.exists(sc):
        dst = str(yr_dir / f"{tile}.sel.npz"); shutil.copyfile(sc, dst + ".tmp"); os.replace(dst + ".tmp", dst)
    sz = os.path.getsize(final) / 1e9
    dj = Path(done_dir) / f"{tile}__{year}.json"
    rec = json.load(open(dj)) if dj.exists() else {}
    rec.update({"stage": "cog_done", "cog": str(final), "cog_GB": round(sz, 3), "cog_time": time.strftime("%Y-%m-%d %H:%M:%S")})
    tmpj = str(dj) + ".tmp"; json.dump(rec, open(tmpj, "w")); os.replace(tmpj, dj)
    os.remove(feat_path); os.remove(meta_path)
    if os.path.exists(sc):
        os.remove(sc)
    return final, sz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True, help="output folder of scripts/produce.py")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--threads", default="ALL_CPUS", help="GDAL NUM_THREADS")
    args = ap.parse_args()
    COPTS[:] = [o if not o.startswith("NUM_THREADS=") else f"NUM_THREADS={args.threads}" for o in COPTS]
    os.makedirs(args.out_dir, exist_ok=True)
    done_dir = Path(args.in_dir) / "done"; done_dir.mkdir(parents=True, exist_ok=True)
    for f in sorted(glob.glob(f"{args.in_dir}/*.feat.npy")):
        m = f[:-len(".feat.npy")] + ".meta.json"
        if not os.path.exists(m):
            continue
        t0 = time.time()
        final, sz = convert_one(f, m, args.out_dir, done_dir)
        if final is not None:
            print(f"[cog] {Path(final).parent.name}/{Path(final).name} {sz:.2f}GB in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
