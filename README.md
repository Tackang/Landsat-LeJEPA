<div align="center">

# 🛰️ Landsat-LeJEPA

*Temporal Generalization for Historical Land Cover Mapping with Contemporary Reference Data*

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Maps & checkpoint: CC BY 4.0](https://img.shields.io/badge/Maps_%26_checkpoint-CC_BY_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Python 3.14](https://img.shields.io/badge/Python-3.14-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)

Official code for the paper (preprint: https://arxiv.org/abs/2612.46077)<br>
[Model checkpoint](https://github.com/Tackang/Landsat-LeJEPA/releases/download/v1.0/landsat_lejepa.pt) (690 MB) · Annual representation maps (link to be added)

[Installation](#-installation) · [Input data](#-input-data) · [Training](#-training) · [Inference](#-inference) ·
[Changing settings](#-changing-settings) · [Tests](#-tests) · [License](#-license) · [Citation](#-citation)

</div>

---

## 📦 Installation

```bash
git clone https://github.com/Tackang/Landsat-LeJEPA.git && cd Landsat-LeJEPA
pip install -r requirements.txt          # PyTorch >= 2.4, timm, einops, numpy, pandas, pyarrow, h5py
```

| Also needed | For |
|---|---|
| CUDA GPUs | training; map production also runs on the CPU, much slower |
| GDAL Python bindings ≥ 3.7, e.g. `conda install -c conda-forge gdal` | converting maps to GeoTIFF (`scripts/to_cog.py`) |

We tested with Python 3.14, PyTorch 2.11 (CUDA 12.6) and timm 1.0.27. All commands below are run from the repository
folder.

---

## 🧾 Input data

This section explains how to prepare the input files from your own Landsat data. How you download and tile the
scenes (for example USGS bulk download or a Google Earth Engine export, for any area) is up to you; the code only
expects the file formats below.

| Input | Files | Used for |
|---|---|---|
| Scene files | one `.npy` per Landsat scene | producing maps |
| Patch files | `.h5` (HDF5) files holding the image time series of 16 × 16 pixel locations, plus one `.parquet` table | training |

### Pixel values

Use Landsat 4/5, 7 and 8/9 Collection 2 Level-2 Tier 1 scenes. Both kinds of input store each pixel as 8 int16
values:

| Index | Content | Stored value |
|---|---|---|
| 0–5 | blue, green, red, NIR, SWIR1, SWIR2 surface reflectance | int16(10000 × reflectance) |
| 6 | surface temperature (not used by the model) | int16(10 × kelvin) |
| 7 | QA class | 0 clear, 1 water, 2 shadow, 3 snow, 4 cloud, 255 fill |

Collection 2 Level-2 bands as delivered by USGS or Google Earth Engine (the stored integers, before the scale factors
are applied) are converted with two functions. Each band below is a 2-D integer array of one scene, read for example
with GDAL or rasterio:

```python
import numpy as np
from landsat_lejepa import bands

qa = bands.qa_class_from_qa_pixel(qa_pixel)                        # QA_PIXEL bit flags -> QA class
sr = np.stack([sr_b1, sr_b2, sr_b3, sr_b4, sr_b5, sr_b7], -1)      # Landsat 4/5/7; Landsat 8/9: SR_B2 ... SR_B7
x = bands.encode_c2l2(sr, qa, st=st_b6)                            # (H, W, 8) int16; Landsat 8/9: st=st_b10
np.save(f"{input_dir}/my_tile/LE71150342019037.npy", x)            # a scene file, named as described below
```

### Scene files (inference)

```
<input dir>/
  my_tile/                         one folder per tile (any name)
    LE71150342019037.npy           one scene: int16 array (H, W, 8) saved with np.save
    LC81150342019029.npy
    ...
    geotransform/my_tile.pkl       the grid of the tile (see below)
```

The geotransform file is a pickled dictionary that gives the output maps their location and projection.

<details>
<summary>Writing the geotransform file with GDAL</summary>

With `ds` a GDAL dataset on the tile's 30 m grid (for example one band of a scene clipped to the tile):

```python
import pickle
grid = {"GeoTransform": ds.GetGeoTransform(), "Projection": ds.GetProjection(), "Cols": ds.RasterXSize, "Rows": ds.RasterYSize}
pickle.dump({"my_tile": grid}, open(f"{input_dir}/my_tile/geotransform/my_tile.pkl", "wb"))
```

</details>

> [!IMPORTANT]
> - File names start with sensor, path, row, year and day of year, for example `LE7` `115` `034` `2019` `037`
>   (Landsat 7, path 115, row 34, 6 February 2019). Sensor is `LT4`, `LT5`, `LE7`, `LC8` or `LC9`, path and row have
>   3 digits each, the year 4 and the day of year 3. The date is read from these character positions; anything after
>   them is ignored.
> - A map of a year uses the scenes of that year in the tile folder. Every `.npy` file directly in a tile folder is
>   read as a scene, so keep other `.npy` files elsewhere.
> - All scenes of a tile have the shape `(Rows, Cols, 8)` given in the geotransform file, on the same 30 m grid
>   (`produce.py` stops with an error otherwise).
> - Only folders that contain a `geotransform/` subfolder are read as tiles; other folders are ignored. Put one `.pkl`
>   file in it (if there are several, the first by name is used).

### Patch files (training)

For training you write two kinds of files: HDF5 files holding the patches, and one table (a Parquet file) listing
all patches.

```
<patch dir>/
  shard_a.h5                       any number of HDF5 files; the file name without .h5 is the patch's shard_id
    patch_00000/                   one group per patch: patch_ + a 5-digit number (the patch's patch_idx)
      imagery  [N, 16, 16, 8]      int16, the same 16 x 16 pixels in N images, sorted by date (oldest first)
      year     [N]                 acquisition year of each image
      doy      [N]                 day of year of each image
      sensor   [N]                 0 Landsat 4/5, 1 Landsat 7, 2 Landsat 8, 3 Landsat 9
    patch_00001/
    ...
  shard_b.h5
patches.parquet                    the patch table (any name and location)
```

The patch table has one row per patch and three columns. The first row below stands for group `patch_00000` in
`<patch dir>/shard_a.h5`, which holds 412 images:

| shard_id | patch_idx | n_valid_scenes |
|---|---|---|
| shard_a | 0 | 412 |
| shard_a | 1 | 388 |

<details>
<summary>Writing one patch and the table with h5py and pandas</summary>

```python
import h5py, pandas as pd

with h5py.File("patches/shard_a.h5", "w") as f:
    g = f.create_group("patch_00000")
    g["imagery"] = imgs                  # [N, 16, 16, 8] int16, sorted by date
    g["year"], g["doy"], g["sensor"] = years, doys, sensors
pd.DataFrame({"shard_id": ["shard_a"], "patch_idx": [0], "n_valid_scenes": [len(imgs)]}).to_parquet("patches.parquet")
```

</details>

> [!IMPORTANT]
> - The four arrays of a patch share one order: image `i` of `imagery` was taken in `year[i]` on day `doy[i]` by
>   `sensor[i]`. HDF5 keeps arrays in the order you write them, and training uses that order as the time order, so
>   sort the images by date before writing (`build_eligibility.py` stops if a patch is not sorted).
> - Patches with fewer than 30 images are skipped. For the published model, each patch kept only the images in which
>   at least half of its pixels were clear.
> - Each training sample is a pair of image sequences of one patch within one year: Landsat 5 and Landsat 7 in
>   1999–2011, Landsat 7 and Landsat 8/9 in 2013–2023, and two sequences of one sensor in 1984–1999 (Landsat 4/5) and
>   2011–2013 (Landsat 7). These periods are `ERAS` in `landsat_lejepa/data.py`. Every period needs some patches with
>   enough images in one year (12 per sensor in the paired periods, 4 in the others); otherwise training stops with a
>   message naming the period.

---

## 🚀 Training

### Step 1. Build the eligibility table

Records for every patch the periods in which it has enough images. Rerun it whenever the patches change.

```bash
python scripts/build_eligibility.py --hdf5-dir <patch dir> --patch-parquet patches.parquet --out eligibility.npz
```

### Step 2. Train with a constant learning rate

After a short warm-up the learning rate stays constant. The published model: 200,000 steps on 4 GPUs with 32 patches
each; `--grad-ckpt` lowers GPU memory use.

```bash
torchrun --nproc_per_node=4 scripts/train.py --run main --hdf5-dir <patch dir> --patch-parquet patches.parquet \
    --eligibility eligibility.npz --batch-size 32 --max-steps 200000 --grad-ckpt
```

### Step 3. Decrease the learning rate to zero

Continues from step 200,000 with the learning rate decreasing linearly to zero. The published model: 40,000 more
steps.

```bash
torchrun --nproc_per_node=4 scripts/train.py --run cooldown --branch-from runs/main/resume_step200000.pt \
    --cooldown-steps 40000 --hdf5-dir <patch dir> --patch-parquet patches.parquet \
    --eligibility eligibility.npz --batch-size 32 --grad-ckpt
```

Every 5,000 steps a run saves `runs/{run}/ckpt_step{N}.pt` (the model) and `resume_step{N}.pt` (the model with the
optimizer state, used by `--branch-from`). The final model, `runs/cooldown/ckpt_step240000.pt`, is what
`produce.py --ckpt` takes.

---

## 🌍 Inference

### Step 1. Produce maps

Makes one map per tile and year: 128 bands of int8 values, where the representation is value / 16 and -128 marks
pixels without data.

All tile folders in `<input dir>`:

```bash
python scripts/produce.py --ckpt landsat_lejepa.pt --input-dir <input dir> --years 2019 --out-dir maps
```

One tile only (the folder `<input dir>/my_tile`):

```bash
python scripts/produce.py --ckpt landsat_lejepa.pt --input-dir <input dir> --tiles my_tile --years 2019 --out-dir maps
```

| Option | Meaning |
|---|---|
| `--ckpt` | the released checkpoint (link above) or your own final model |
| `--input-dir` | the folder with one subfolder per tile |
| `--years` | one or more years, e.g. `1989,2019` |
| `--out-dir` | where the maps are written |
| `--tiles` | only these tile folders, e.g. `my_tile,other_tile` (default: all) |
| `--worker i --nworkers n` | split the tiles over n processes, e.g. one per GPU with `CUDA_VISIBLE_DEVICES=i` |

Each map is written to `maps/` as `my_tile__2019.feat.npy` (int8 `[128, H, W]`), with its metadata (`.meta.json`)
and the images used in each window (`.sel.npz`). Tile-years that are already finished are skipped when the command
is rerun.

> [!NOTE]
> How a map is made: 16 × 16 pixel windows are placed every 6 pixels over the tile. Each window uses up to 12 images
> of the year in which at least half of the window is clear, water or snow (the best image of each month first). The
> central 8 × 8 pixels of the overlapping windows are blended with smooth weights. Details: `configs/product.yaml`.

### Step 2. Convert to Cloud-Optimized GeoTIFF

Writes one GeoTIFF per tile and year (`cog/2019/my_tile.tif`, with the metadata stored in the file and the
`.sel.npz` copied next to it). The files in `maps/` are deleted after conversion.

```bash
python scripts/to_cog.py --in-dir maps --out-dir cog
```

### Using the model in your own code

`produce.py` makes whole maps. To compute the representation of individual 16 × 16 pixel windows in your own code
instead (for example around field plots):

```python
from landsat_lejepa.infer import load_inference

ctx = load_inference("landsat_lejepa.pt", "cuda")
rep = ctx.annual_features(x, doys, 2019)
```

| Argument | Content |
|---|---|
| `x` | int16 array `[B, K, 16, 16, 8]`: B windows, each with the same K images (K ≤ 12) of 2019 in the input layout above, sorted by date (for example crops of your scene files) |
| `doys` | the days of year of the K images, in ascending order |
| `rep` (output) | `[B, 256, 128]` torch tensor on the chosen device: the 128 values of each of the 16 × 16 = 256 pixels of every window, row by row |

Unlike `produce.py`, this does not choose images or blend overlapping windows; you pass the images to use.

---

## 🔧 Changing settings

Most settings are constants in a few files:

| To change | Edit |
|---|---|
| training settings (model size, augmentation, loss weights, optimizer, steps) | `landsat_lejepa/recipe.py` |
| sensor periods used for the sequence pairs | `ERAS` in `landsat_lejepa/data.py` |
| input band layout or scaling | `landsat_lejepa/bands.py` |
| per-band means and standard deviations, and time-gap statistics, used to standardize training inputs | `configs/band_stats.json`, `configs/dt_stats.json` (inference takes them from the checkpoint) |
| images per window, clear-pixel threshold | `CAP`, `VALID_MIN` in `landsat_lejepa/infer/selection.py` |
| window size, kept center, window spacing, int8 scale | `WIN`, `KEEP`, `STRIDE`, `QUANT` in `landsat_lejepa/infer/product.py` |

Changing the input bands, the patch size or the number of images per sequence means training a new model.

---

## 🧪 Tests

Checks the model, losses, image selection and input conversion on synthetic data (CPU, about 15 s; needs pytest):

```bash
python -m pytest tests/test_package.py
```

## 📁 Repository layout

```
scripts/          the commands above: build_eligibility.py, train.py, produce.py, to_cog.py
landsat_lejepa/   the model, losses, input bands and training data (imported by the scripts)
  infer/          checkpoint loading, per-window image selection, map production
configs/          band and time-gap statistics, training recipe, map specification
tests/
```

---

## 📜 License

Code: MIT (`LICENSE`). The sequence predictor, temporal embedder and SIGReg are adapted from
[LeWorldModel](https://github.com/lucas-maes/le-wm) (MIT). Annual maps and model checkpoint: CC BY 4.0.
Landsat data courtesy of the U.S. Geological Survey.

## 📖 Citation

```bibtex
@article{yang_landsat_lejepa,
  title   = {Landsat-LeJEPA: Temporal Generalization for Historical Land Cover Mapping with Contemporary Reference Data},
  author  = {Yang, Tackang and Ryu, Youngryel and Jeong, Sungchan and Choi, Changhyun and Choi, Wonseok and
             Lee, Jooseo and Jo, Seongwoo and Kwon, Ryoungseob},
  note    = {submitted}
}
```
