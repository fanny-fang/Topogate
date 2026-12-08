"""Build a float32 Topo3 patch for one rectangle on a georeferenced RGB grid.

Inputs: native DEM raster, RGB reference raster (same CRS), and four rectangle
corners in RGB pixel coordinates (column, row) ordered around the perimeter.
Output channels: relative elevation, slope magnitude, and curvature.
Requires numpy, scipy, opencv-python, rasterio, affine and shapely.
"""
from __future__ import annotations

import argparse
import math

import cv2
import numpy as np
import rasterio
from affine import Affine
from rasterio.warp import Resampling, reproject
from rasterio.windows import Window
from scipy.ndimage import gaussian_filter
from shapely.geometry import Polygon


FEATURES = ("rel_dem", "slope", "curvature")
TOPO_SMOOTH_SIGMA = 5.0


def bounds_to_window(left: float, bottom: float, right: float, top: float, transform: Affine) -> Window:
    inv = ~transform
    corners = [inv * (left, top), inv * (right, top), inv * (left, bottom), inv * (right, bottom)]
    cols = [c for c, _ in corners]
    rows = [r for _, r in corners]
    return Window(min(cols), min(rows), max(cols) - min(cols), max(rows) - min(rows))


def int_window_for_bounds(bounds: tuple[float, float, float, float], transform: Affine, pad_pixels: int = 0) -> Window:
    raw = bounds_to_window(*bounds, transform=transform)
    col0 = int(math.floor(raw.col_off)) - pad_pixels
    row0 = int(math.floor(raw.row_off)) - pad_pixels
    col1 = int(math.ceil(raw.col_off + raw.width)) + pad_pixels
    row1 = int(math.ceil(raw.row_off + raw.height)) + pad_pixels
    return Window(col0, row0, max(1, col1 - col0), max(1, row1 - row0))


def get_window_bounds(win: Window, transform: Affine) -> tuple[float, float, float, float]:
    col0 = float(win.col_off)
    row0 = float(win.row_off)
    col1 = col0 + float(win.width)
    row1 = row0 + float(win.height)
    corners = [
        transform * (col0, row0),
        transform * (col1, row0),
        transform * (col0, row1),
        transform * (col1, row1),
    ]
    xs = [x for x, _ in corners]
    ys = [y for _, y in corners]
    return min(xs), min(ys), max(xs), max(ys)


def get_window_transform(win: Window, transform: Affine) -> Affine:
    return transform * Affine.translation(float(win.col_off), float(win.row_off))


def safe_bounds_for_rotated_rect(geom, extra_pad: float = 0.0) -> tuple[float, float, float, float]:
    minx, miny, maxx, maxy = geom.bounds
    w = maxx - minx
    h = maxy - miny
    diagonal = math.hypot(w, h)
    pad = diagonal / 2.0 + extra_pad
    return minx - pad, miny - pad, maxx + pad, maxy + pad


def read_dem_native(src_dem, win: Window) -> tuple[np.ndarray, np.ndarray]:
    nodata = src_dem.nodata
    fill_value = nodata if nodata is not None else np.nan
    dem = src_dem.read(1, window=win, boundless=True, fill_value=fill_value).astype("float32")
    valid = np.isfinite(dem)
    if nodata is not None and np.isfinite(nodata):
        valid &= ~np.isclose(dem, nodata)
    dem[~valid] = np.nan
    return dem, valid


def fill_invalid_dem(dem: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    dem = dem.astype("float32", copy=True)
    if valid is None:
        valid = np.isfinite(dem)
    if np.any(valid):
        dem[~valid] = float(np.median(dem[valid]))
    else:
        dem[:] = 0.0
    return dem


def calculate_native_topo(dem: np.ndarray, valid: np.ndarray, pixel_size_x: float, pixel_size_y: float) -> dict[str, np.ndarray]:
    dem_filled = fill_invalid_dem(dem, valid)
    if np.count_nonzero(valid) < 4 or min(dem_filled.shape[:2]) < 2:
        return {name: np.zeros_like(dem_filled, dtype="float32") for name in FEATURES}

    dem_smooth = gaussian_filter(dem_filled, sigma=TOPO_SMOOTH_SIGMA)
    dy, dx = np.gradient(dem_smooth, pixel_size_y, pixel_size_x)
    slope = np.sqrt(dx ** 2 + dy ** 2).astype("float32")
    dyy, _ = np.gradient(dy, pixel_size_y, pixel_size_x)
    _, dxx = np.gradient(dx, pixel_size_y, pixel_size_x)
    curvature = (dxx + dyy).astype("float32")

    rel_dem = (dem_filled - float(np.median(dem_filled[valid]))).astype("float32")
    features = {
        "rel_dem": rel_dem,
        "slope": slope,
        "curvature": curvature,
    }
    for name, arr in features.items():
        arr = arr.astype("float32", copy=False)
        arr[~valid] = np.nan
        features[name] = arr
    return features


def align_native_feature_to_rgb_chunk(
    feature: np.ndarray,
    valid: np.ndarray,
    src_transform: Affine,
    src_crs,
    dst_transform: Affine,
    dst_crs,
    dst_shape: tuple[int, int],
) -> np.ndarray:
    feature_filled = np.nan_to_num(feature.astype("float32"), nan=0.0)
    dst = np.zeros(dst_shape, dtype="float32")
    reproject(
        source=feature_filled,
        destination=dst,
        src_transform=src_transform,
        src_crs=src_crs,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        resampling=Resampling.bilinear,
    )

    valid_dst = np.zeros(dst_shape, dtype="float32")
    reproject(
        source=valid.astype("float32"),
        destination=valid_dst,
        src_transform=src_transform,
        src_crs=src_crs,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        resampling=Resampling.bilinear,
    )
    dst[valid_dst < 0.5] = np.nan
    return dst.astype("float32")


def build_topo_on_rgb_chunk(src_dem, chunk_bounds, rgb_chunk_transform: Affine, rgb_chunk_shape: tuple[int, int]) -> np.ndarray:
    dem_win = int_window_for_bounds(chunk_bounds, src_dem.transform, pad_pixels=2)
    dem_native, valid = read_dem_native(src_dem, dem_win)
    dem_transform = get_window_transform(dem_win, src_dem.transform)
    xres = abs(float(src_dem.transform.a))
    yres = abs(float(src_dem.transform.e))
    native = calculate_native_topo(dem_native, valid, xres, yres)

    aligned = []
    for name in FEATURES:
        arr = align_native_feature_to_rgb_chunk(
            native[name],
            valid,
            dem_transform,
            src_dem.crs,
            rgb_chunk_transform,
            src_dem.crs,
            rgb_chunk_shape,
        )
        aligned.append(arr)
    return np.stack(aligned, axis=-1).astype("float32")


def geom_pixel_coords(geom, transform: Affine) -> np.ndarray:
    inv = ~transform
    coords = list(geom.exterior.coords)[:-1]
    points = []
    for x, y in coords:
        col, row = inv * (x, y)
        points.append([col, row])
    return np.asarray(points, dtype="float32")


def rect_from_geom_pixels(pixel_coords: np.ndarray):
    rect_center, (rect_w, rect_h), angle = cv2.minAreaRect(pixel_coords)
    if rect_w < rect_h:
        angle += 90.0
        rect_w, rect_h = rect_h, rect_w
    return rect_center, (float(rect_w), float(rect_h)), float(angle)


def crop_axis_aligned_rect(rotated: np.ndarray, center, size) -> np.ndarray:
    h, w = rotated.shape[:2]
    center_x, center_y = center
    rect_w, rect_h = size
    x0 = max(0, int(math.floor(center_x - rect_w / 2.0)))
    x1 = min(w, int(math.ceil(center_x + rect_w / 2.0)))
    y0 = max(0, int(math.floor(center_y - rect_h / 2.0)))
    y1 = min(h, int(math.ceil(center_y + rect_h / 2.0)))
    return rotated[y0:y1, x0:x1]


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


def build_topo_patch(src_dem, rgb_transform, rectangle, target_size=512):
    """Sample a rectangle polygon in map coordinates, in the DEM and RGB CRS."""
    bounds = safe_bounds_for_rotated_rect(rectangle, extra_pad=4 * abs(rgb_transform.a))
    win = int_window_for_bounds(bounds, rgb_transform)
    transform = get_window_transform(win, rgb_transform)
    terrain = build_topo_on_rgb_chunk(
        src_dem, get_window_bounds(win, rgb_transform), transform, (int(win.height), int(win.width))
    )
    center, size, angle = rect_from_geom_pixels(geom_pixel_coords(rectangle, transform))
    rotation = cv2.getRotationMatrix2D(center, angle, 1.0)
    channels = []
    for channel in cv2.split(terrain):
        rotated = cv2.warpAffine(channel, rotation, (channel.shape[1], channel.shape[0]),
                                 flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        crop = crop_axis_aligned_rect(rotated, center, size)
        h, w = crop.shape
        scale = target_size / max(h, w)
        width, height = max(1, round(w * scale)), max(1, round(h * scale))
        resized = cv2.resize(crop, (width, height), interpolation=cv2.INTER_CUBIC)
        finite = resized[np.isfinite(resized)]
        pad_value = float(np.median(finite)) if finite.size else 0.0
        dh, dw = target_size - height, target_size - width
        padded = cv2.copyMakeBorder(resized, dh // 2, dh - dh // 2, dw // 2, dw - dw // 2,
                                    cv2.BORDER_CONSTANT, value=pad_value)
        channels.append(robust_clip_zscore(padded))
    return np.stack(channels, axis=-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dem", help="Native DEM raster")
    parser.add_argument("rgb", help="RGB reference raster")
    parser.add_argument("output", help="Destination .npy file")
    parser.add_argument("--corners", type=float, nargs=8, required=True,
                        help="Four RGB pixel corners: col1 row1 ... col4 row4")
    args = parser.parse_args()
    with rasterio.open(args.dem) as dem, rasterio.open(args.rgb) as rgb:
        if dem.crs is None or rgb.crs != dem.crs:
            parser.error("DEM and RGB must have the same defined CRS")
        corners = np.asarray(args.corners).reshape(4, 2)
        rectangle = Polygon([rgb.transform * tuple(point) for point in corners])
        np.save(args.output, build_topo_patch(dem, rgb.transform, rectangle))


if __name__ == "__main__":
    main()
