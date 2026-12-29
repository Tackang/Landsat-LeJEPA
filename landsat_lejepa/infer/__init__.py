"""Inference: checkpoint loading, per-window observation selection, seamless annual representation-map production
and tile geometry."""
from .loader import load_inference, InferCtx, PRECISION  # noqa: F401
from .selection import window_valid_fraction, select_windows, selection_sidecar, SELECTION_DESC, CAP, VALID_MIN, chrono_rank  # noqa: F401
from .tiles import scene_date, tile_geotransform, list_tiles, build_tile_index, tile_centroids, assign_tiles, mirror_rows  # noqa: F401
from .product import produce_tile_year, WIN, KEEP, STRIDE, PAD, QUANT, NODATA  # noqa: F401
