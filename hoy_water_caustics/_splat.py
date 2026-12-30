"""Bilinear sampling, flux splatting, and separable Gaussian filtering."""

from __future__ import annotations

import math

import numpy as np

from .config import VALID_MODES, ConfigValidationError

__all__ = [
    "bilinear_sample_2d",
    "bilinear_splat_add",
    "gaussian_blur_2d",
]


def bilinear_sample_2d(
    grid: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    mode: str,
) -> np.ndarray:
    """Bilinearly sample a square 2D array at continuous (gx, gy) pixel-center coordinates."""
    r = grid.shape[0]
    gx_f = np.asarray(gx, dtype=np.float64)
    gy_f = np.asarray(gy, dtype=np.float64)
    ix = np.floor(gx_f).astype(np.int64)
    iy = np.floor(gy_f).astype(np.int64)
    fx = gx_f - ix.astype(np.float64)
    fy = gy_f - iy.astype(np.float64)

    if mode == "periodic":
        ix0 = ix % r
        ix1 = (ix + 1) % r
        iy0 = iy % r
        iy1 = (iy + 1) % r
    else:
        ix0 = np.clip(ix, 0, r - 1)
        ix1 = np.clip(ix + 1, 0, r - 1)
        iy0 = np.clip(iy, 0, r - 1)
        iy1 = np.clip(iy + 1, 0, r - 1)

    v00 = grid[iy0, ix0].astype(np.float64, copy=False)
    v10 = grid[iy0, ix1].astype(np.float64, copy=False)
    v01 = grid[iy1, ix0].astype(np.float64, copy=False)
    v11 = grid[iy1, ix1].astype(np.float64, copy=False)

    omx = 1.0 - fx
    omy = 1.0 - fy
    return (v00 * omx + v10 * fx) * omy + (v01 * omx + v11 * fx) * fy


def bilinear_splat_add(
    accum: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    weights: np.ndarray,
    mode: str,
) -> None:
    """Accumulate weighted sub-ray deposits into accum via bilinear splatting."""
    if gx.size == 0:
        return
    r = accum.shape[0]
    r_sq = r * r
    ix = np.floor(gx).astype(np.int64)
    iy = np.floor(gy).astype(np.int64)
    fx = gx - ix.astype(np.float64)
    fy = gy - iy.astype(np.float64)

    if mode == "periodic":
        ix0 = ix % r
        ix1 = (ix + 1) % r
        iy0 = iy % r
        iy1 = (iy + 1) % r
    else:
        ix0 = np.clip(ix, 0, r - 1)
        ix1 = np.clip(ix + 1, 0, r - 1)
        iy0 = np.clip(iy, 0, r - 1)
        iy1 = np.clip(iy + 1, 0, r - 1)

    omx = 1.0 - fx
    omy = 1.0 - fy
    w = weights
    w00 = (omx * omy) * w
    w10 = (fx * omy) * w
    w01 = (omx * fy) * w
    w11 = (fx * fy) * w

    flat = accum.ravel()
    flat += np.bincount(iy0 * r + ix0, weights=w00, minlength=r_sq)
    flat += np.bincount(iy0 * r + ix1, weights=w10, minlength=r_sq)
    flat += np.bincount(iy1 * r + ix0, weights=w01, minlength=r_sq)
    flat += np.bincount(iy1 * r + ix1, weights=w11, minlength=r_sq)


def _convolve_1d_axis(
    arr: np.ndarray,
    kernel: np.ndarray,
    axis: int,
    pad_mode: str,
) -> np.ndarray:
    radius = kernel.shape[0] // 2
    if axis == 1:
        padded = np.pad(arr, ((0, 0), (radius, radius)), mode=pad_mode)
        width = arr.shape[1]
        out = np.zeros_like(arr, dtype=np.float64)
        for k_idx, weight in enumerate(kernel):
            if weight != 0.0:
                out += float(weight) * padded[:, k_idx : k_idx + width]
        return out
    padded = np.pad(arr, ((radius, radius), (0, 0)), mode=pad_mode)
    height = arr.shape[0]
    out = np.zeros_like(arr, dtype=np.float64)
    for k_idx, weight in enumerate(kernel):
        if weight != 0.0:
            out += float(weight) * padded[k_idx : k_idx + height, :]
    return out


def gaussian_blur_2d(image: np.ndarray, sigma_px: float, mode: str) -> np.ndarray:
    """Apply separable Gaussian blur with wrap (periodic) or edge (bounded) padding."""
    if mode not in VALID_MODES:
        raise ConfigValidationError(f"mode must be one of {VALID_MODES} (got {mode!r}).")
    if isinstance(sigma_px, bool) or not isinstance(sigma_px, (int, float)) or not math.isfinite(float(sigma_px)):
        raise ConfigValidationError(f"sigma_px must be a finite number (got {sigma_px!r}).")
    sigma = float(sigma_px)
    if sigma < 0.0:
        raise ConfigValidationError(f"sigma_px must be >= 0.0 (got {sigma}).")
    if image.ndim not in (2, 3):
        raise ConfigValidationError(f"image must be 2D or 3D (got shape {image.shape}).")

    if sigma == 0.0:
        return image.copy()

    radius = max(1, int(math.ceil(3.0 * sigma)))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    kernel /= float(np.sum(kernel))
    pad_mode = "wrap" if mode == "periodic" else "edge"

    if image.ndim == 2:
        tmp = _convolve_1d_axis(image.astype(np.float64, copy=False), kernel, axis=1, pad_mode=pad_mode)
        out = _convolve_1d_axis(tmp, kernel, axis=0, pad_mode=pad_mode)
        return out.astype(image.dtype, copy=False)

    out_3d = np.empty(image.shape, dtype=np.float64)
    for ch in range(image.shape[2]):
        plane = image[:, :, ch].astype(np.float64, copy=False)
        tmp = _convolve_1d_axis(plane, kernel, axis=1, pad_mode=pad_mode)
        out_3d[:, :, ch] = _convolve_1d_axis(tmp, kernel, axis=0, pad_mode=pad_mode)
    return out_3d.astype(image.dtype, copy=False)
