"""Build Topo3 on the full RGB source grid before any tiling or padding.

Input: native grayscale DEM image and the target RGB height and width.
Output: float32 H x W x 3 array (relative elevation, slope, curvature).
Requires numpy, opencv-python and Pillow.
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np
from PIL import Image


FEATURES = ("rel_dem", "slope", "curvature")


def resize_continuous(arr: np.ndarray, out_hw: tuple[int, int]) -> np.ndarray:
    h, w = out_hw
    if arr.shape[:2] == (h, w):
        return arr.astype("float32", copy=False)
    return cv2.resize(arr.astype("float32"), (w, h), interpolation=cv2.INTER_CUBIC).astype("float32")


def robust_clip_zscore(arr: np.ndarray, p_low: float = 1.0, p_high: float = 99.0) -> np.ndarray:
    arr = np.asarray(arr, dtype="float32")
    valid = np.isfinite(arr)
    if not np.any(valid):
        return np.zeros_like(arr, dtype="float32")
    lo, hi = np.percentile(arr[valid], [p_low, p_high])
    clipped = np.clip(arr, lo, hi).astype("float32", copy=False)
    mean = float(clipped[valid].mean())
    std = float(clipped[valid].std())
    if std < 1e-6:
        out = np.zeros_like(clipped, dtype="float32")
    else:
        out = (clipped - mean) / (std + 1e-6)
    out[~valid] = 0.0
    return out.astype("float32")


def native_topo_features(dem: np.ndarray) -> dict[str, np.ndarray]:
    dem_f = dem.astype("float32")
    rel_dem = dem_f - float(np.median(dem_f))
    gy, gx = np.gradient(dem_f)
    slope = np.degrees(np.arctan(np.sqrt(gx * gx + gy * gy))).astype("float32")
    gyy, _ = np.gradient(gy)
    _, gxx = np.gradient(gx)
    curvature = (gxx + gyy).astype("float32")
    return {
        "rel_dem": rel_dem.astype("float32"),
        "slope": slope,
        "curvature": curvature,
    }


def build_topo_aligned(dem: np.ndarray, out_hw: tuple[int, int]) -> np.ndarray:
    native = native_topo_features(dem)
    aligned = []
    for name in FEATURES:
        arr = resize_continuous(native[name], out_hw)
        aligned.append(robust_clip_zscore(arr))
    return np.stack(aligned, axis=-1).astype("float32")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dem", help="Native DEM image (grayscale intensity)")
    parser.add_argument("output", help="Destination .npy file")
    parser.add_argument("--rgb-size", nargs=2, type=int, required=True, metavar=("HEIGHT", "WIDTH"))
    args = parser.parse_args()
    with Image.open(args.dem) as image:
        dem = np.asarray(image.convert("L"))
    np.save(args.output, build_topo_aligned(dem, tuple(args.rgb_size)))


if __name__ == "__main__":
    main()
