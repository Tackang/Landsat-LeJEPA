"""Input files: band layout, decoding and standardisation (shared by training and inference), and helpers to write them.

One int16 array (H, W, 8) per scene:
  0 blue, 1 green, 2 red, 3 NIR, 4 SWIR1, 5 SWIR2   int16(10000 * surface reflectance)
  6 thermal                                         int16(10 * surface temperature in kelvin); not used by the model
  7 QA class                                        0 clear, 1 water, 2 shadow, 3 snow, 4 cloud, 255 fill
With Collection 2 Level-2 integers (DN, as delivered): reflectance = DN * 2.75e-5 - 0.2, kelvin = DN * 0.00341802 + 149.
encode_c2l2() and qa_class_from_qa_pixel() write this layout from Collection 2 Level-2 bands.
"""
import json
import numpy as np

QA_IDX = 7
QA_CLEAR, QA_WATER, QA_SHADOW, QA_SNOW, QA_CLOUD, QA_FILL = 0, 1, 2, 3, 4, 255
INPUT_BANDS = [0, 1, 2, 3, 4, 5]        # Blue, Green, Red, NIR, SWIR1, SWIR2
VALID_QA = (QA_CLEAR, QA_WATER, QA_SNOW)  # pixels that count as observed ground in the losses
BAND_NAMES = ["blue", "green", "red", "nir", "swir1", "swir2", "thermal", "qa"]

_SR_GAIN, _SR_OFF, _ST_GAIN, _ST_OFF = 2.75e-5, -0.2, 0.00341802, 149.0     # Collection 2 Level-2 scale factors
FILL_REFLECTANCE = -0.2                  # DN 0 (fill) decodes to -0.2 reflectance
SATURATION = 1.0                         # DN 65535 decodes to 1.6022; anything >= 1.0 is clipped sensor output


def decode(raw):
    """raw int16 [..., 8] -> float32 [..., 7] physical values (idx 0-5 reflectance, idx 6 kelvin)."""
    v = raw[..., :7].astype(np.float32)
    out = v / 10000.0
    out[..., 6] = v[..., 6] / 10.0
    return out


def load_band_stats(path):
    """Standardisation constants json: {"idx": [...], "mean": [...], "std": [...]} (configs/band_stats.json)."""
    d = json.load(open(path))
    assert list(d["idx"]) == INPUT_BANDS, d["idx"]
    return np.asarray(d["mean"], np.float32), np.asarray(d["std"], np.float32)


def standardize(raw, mean, std):
    """raw int16 [..., 8] -> z-scored reflectance [..., 6] (float32)."""
    return (decode(raw)[..., INPUT_BANDS] - mean) / std


def valid_mask(raw, valid_qa=VALID_QA):
    """Loss-target mask [...]: QA in valid set AND every input band is a real measurement
    (not the fill code, not saturated)."""
    dec = decode(raw)[..., INPUT_BANDS]
    bad = (dec <= FILL_REFLECTANCE + 1e-3).any(-1) | (dec >= SATURATION).any(-1)
    return np.isin(raw[..., QA_IDX], valid_qa) & ~bad


# ----------------------------------------------------------------------------- writing input files
def qa_class_from_qa_pixel(qa_pixel):
    """Collection 2 QA_PIXEL bit flags [...] -> QA class [...] (int16).

    Later flags win: clear (bit 6) -> 0, water (bit 7) -> 1, snow (bit 5) -> 3, shadow (bit 4) -> 2,
    cloud (bit 3) or dilated cloud (bit 1) -> 4; pixels with none of these flags (fill) stay 255.
    """
    q = np.asarray(qa_pixel).astype(np.int64)
    out = np.full(q.shape, QA_FILL, np.int16)
    for bit, cls in ((6, QA_CLEAR), (7, QA_WATER), (5, QA_SNOW), (4, QA_SHADOW), (3, QA_CLOUD), (1, QA_CLOUD)):
        out[(q & (1 << bit)) > 0] = cls
    return out


def encode_c2l2(sr, qa_class, st=None):
    """Collection 2 Level-2 integers as delivered (no scaling applied) -> one input array [..., 8] int16.

    sr       [..., 6] SR_B* integers in the order blue, green, red, nir, swir1, swir2
             (Landsat 4/5/7: SR_B1, B2, B3, B4, B5, B7; Landsat 8/9: SR_B2, B3, B4, B5, B6, B7)
    qa_class [...]    QA class (qa_class_from_qa_pixel)
    st       [...]    surface temperature integers (ST_B6 or ST_B10); not used by the model, may be omitted
    """
    sr = np.asarray(sr, np.float64)
    out = np.empty(sr.shape[:-1] + (8,), np.int16)
    out[..., :6] = (10000 * (sr * _SR_GAIN + _SR_OFF)).astype(np.int16)
    st = np.zeros(sr.shape[:-1]) if st is None else np.asarray(st, np.float64)
    out[..., 6] = (10 * (st * _ST_GAIN + _ST_OFF)).astype(np.int16)
    out[..., 7] = np.asarray(qa_class, np.int16)
    return out
