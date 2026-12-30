"""Pure-Python raw linear EXR analyzer and acceptance gate checker for Stage 3 GPU verification."""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import json
import logging
import math
import os
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from _stage3_checks import (
    GateCallbacks,
    _is_cpu_device_label,
    _is_rtx5080_optix_label,
    _strip_blender_log_prefix,
    check_cycles_device,
    check_gobo_projection,
    check_luxcore_calibration,
    check_sequence_and_noise,
    check_shader_projection,
    parse_cycles_device_report,
)

try:
    import OpenImageIO as oiio
except ImportError:  # pragma: no cover - optional when only running log/math helpers
    oiio = None  # type: ignore[assignment]

_log = logging.getLogger(__name__)


def rec709_luminance(rgb: np.ndarray) -> np.ndarray:
    """Compute linear Rec.709 luminance Y = 0.2126*R + 0.7152*G + 0.0722*B."""
    arr = np.asarray(rgb, dtype=np.float64)
    if arr.ndim == 2:
        return arr
    return 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]


def compute_sigma_mc_pair(
    y101: np.ndarray,
    y202: np.ndarray,
    y303: np.ndarray,
    roi_mask: np.ndarray | None = None,
) -> float:
    """Exact paired-difference Monte Carlo noise RMS over ROI (single /3 denominator).

    sigma_MC_pair(R) = max(1e-5, sqrt(sum_p((Y101-Y202)^2 + (Y202-Y303)^2 + (Y303-Y101)^2) / (3 * |R|)))
    """
    a = np.asarray(y101, dtype=np.float64)
    b = np.asarray(y202, dtype=np.float64)
    c = np.asarray(y303, dtype=np.float64)
    if a.shape != b.shape or a.shape != c.shape:
        raise ValueError(f"Seed image shapes must match: {a.shape}, {b.shape}, {c.shape}")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b)) and np.all(np.isfinite(c))):
        raise ValueError("Non-finite pixel in seed images")
    if roi_mask is not None:
        m = np.asarray(roi_mask, dtype=bool)
        if m.shape != a.shape:
            raise ValueError(f"ROI mask shape {m.shape} does not match image {a.shape}")
        a, b, c = a[m], b[m], c[m]
    count = a.size
    if count == 0:
        raise ValueError("ROI mask is empty")
    sq_sum = float(np.sum((a - b) ** 2 + (b - c) ** 2 + (c - a) ** 2))
    return max(1e-5, math.sqrt(sq_sum / (3.0 * float(count))))


def analyze_gobo_contrast_transfer(
    rendered_luma: np.ndarray,
    ideal_pattern: np.ndarray,
    *,
    min_mtf: float = 0.70,
    min_phase_corr: float = 0.70,
) -> dict[str, Any]:
    """High-frequency phase-sensitive gobo contrast-transfer check."""
    ren = np.asarray(rendered_luma, dtype=np.float64)
    ideal = np.asarray(ideal_pattern, dtype=np.float64)
    if ren.shape != ideal.shape:
        raise ValueError(f"Shape mismatch: rendered {ren.shape} vs ideal {ideal.shape}")

    ren_span = float(np.percentile(ren, 95) - np.percentile(ren, 5))
    ideal_span = float(np.percentile(ideal, 95) - np.percentile(ideal, 5))
    # Normalize rendered mean to ideal mean so exposure scalar does not skew MTF.
    ren_mean = float(np.mean(ren))
    ideal_mean = float(np.mean(ideal))
    scale = (ideal_mean / ren_mean) if ren_mean > 1e-12 else 1.0
    mtf = (ren_span * scale / ideal_span) if ideal_span > 1e-12 else 0.0

    rc = ren - ren_mean
    ic = ideal - ideal_mean
    denom = math.sqrt(max(1e-30, float(np.sum(rc * rc)) * float(np.sum(ic * ic))))
    phase_corr = float(np.sum(rc * ic) / denom)
    ok = (mtf >= min_mtf) and (phase_corr >= min_phase_corr)
    return {
        "ok": ok,
        "mtf": mtf,
        "phase_corr": phase_corr,
        "min_mtf": min_mtf,
        "min_phase_corr": min_phase_corr,
    }


def _normalized_corr(a: np.ndarray, b: np.ndarray) -> float:
    ac = a.astype(np.float64) - float(np.mean(a))
    bc = b.astype(np.float64) - float(np.mean(b))
    d = math.sqrt(max(1e-30, float(np.sum(ac * ac)) * float(np.sum(bc * bc))))
    return float(np.sum(ac * bc) / d)


def analyze_asymmetric_l_marker(
    rendered_luma: np.ndarray,
    expected_luma: np.ndarray,
) -> dict[str, Any]:
    """Check projection orientation matches expected L-marker (not mirrored/flipped)."""
    c_exp = _normalized_corr(rendered_luma, expected_luma)
    c_flip_x = _normalized_corr(rendered_luma, np.fliplr(expected_luma))
    c_flip_y = _normalized_corr(rendered_luma, np.flipud(expected_luma))
    c_rot180 = _normalized_corr(rendered_luma, np.rot90(expected_luma, 2))
    ok = (c_exp > max(c_flip_x, c_flip_y, c_rot180) + 0.15) and (c_exp > 0.70)
    return {
        "ok": ok,
        "corr_expected": c_exp,
        "corr_flip_x": c_flip_x,
        "corr_flip_y": c_flip_y,
        "corr_rot180": c_rot180,
    }


def analyze_hdr_linearity(
    principled_vals: Sequence[float],
    diffuse_vals: Sequence[float],
) -> dict[str, Any]:
    """Verify Principled vs Diffuse HDR linearity ([0.25..32.0])."""
    x = np.asarray(diffuse_vals, dtype=np.float64)
    y = np.asarray(principled_vals, dtype=np.float64)
    if x.size < 2 or x.shape != y.shape:
        raise ValueError("Invalid HDR swatch arrays")
    xm, ym = float(np.mean(x)), float(np.mean(y))
    dx, dy = x - xm, y - ym
    var_x = float(np.sum(dx * dx))
    if var_x <= 1e-30:
        return {"ok": False, "r2": 0.0, "slope": 0.0, "intercept": 0.0}
    slope = float(np.sum(dx * dy) / var_x)
    intercept = ym - slope * xm
    ss_res = float(np.sum((y - (slope * x + intercept)) ** 2))
    ss_tot = float(np.sum(dy * dy))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-30 else 0.0
    ok = (r2 > 0.9999) and (abs(slope - 1.0) < 0.03) and (abs(intercept) < 0.01)
    return {"ok": ok, "r2": r2, "slope": slope, "intercept": intercept}


def _compute_tile_wrap_metrics(luma_frames: Sequence[np.ndarray]) -> tuple[float, float, bool]:
    """Compute 8x8 lit-tile temporal second-difference RMS W(t) across cyclic wrap."""
    n = len(luma_frames)
    h, w = luma_frames[0].shape
    grid_n = 8
    th, tw = max(1, h // grid_n), max(1, w // grid_n)
    tiles_t = np.zeros((n, grid_n, grid_n), dtype=np.float64)
    for t, y in enumerate(luma_frames):
        for gy in range(grid_n):
            y0 = gy * th
            y1 = h if gy == grid_n - 1 else (gy + 1) * th
            for gx in range(grid_n):
                x0 = gx * tw
                x1 = w if gx == grid_n - 1 else (gx + 1) * tw
                tiles_t[t, gy, gx] = float(np.mean(y[y0:y1, x0:x1]))

    lit_tiles = np.mean(tiles_t, axis=0) > 0.02
    if not np.any(lit_tiles):
        lit_tiles = np.ones((grid_n, grid_n), dtype=bool)

    w_vals = [
        math.sqrt(
            float(
                np.mean(
                    (tiles_t[(t + 1) % n] - 2.0 * tiles_t[t] + tiles_t[(t - 1) % n])[lit_tiles]
                    ** 2
                )
            )
        )
        for t in range(n)
    ]
    wrap_w = max(w_vals[0], w_vals[-1])
    interior_w = max(w_vals[2 : n - 2]) if n >= 6 else max(w_vals)
    wrap_ok = wrap_w <= 1.10 * max(1e-12, interior_w)
    return wrap_w, interior_w, wrap_ok


def analyze_sequence_frames(
    frames_rgb: Sequence[np.ndarray],
    *,
    expected_count: int = 56,
    sigma_mc_sunlit: float = 1e-3,
    sunlit_mask: np.ndarray | None = None,
    shadow_bypass_on_mean: float | None = None,
    shadow_bypass_off_mean: float | None = None,
) -> dict[str, Any]:
    """Run all 56-frame sequence QA gates: NaN/Inf, firefly, step, 8x8 tile wrap, motion, shadow A/B."""
    n = len(frames_rgb)
    if n != expected_count:
        return {
            "ok": False,
            "reason": f"Expected {expected_count} frames, got {n}",
            "num_frames": n,
        }

    non_finite_count = 0
    max_firefly_frac = 0.0
    luma_frames: list[np.ndarray] = []
    global_means: list[float] = []
    for arr in frames_rgb:
        f64 = np.asarray(arr, dtype=np.float64)
        if not np.all(np.isfinite(f64)):
            non_finite_count += int(np.sum(~np.isfinite(f64)))
        y = rec709_luminance(f64)
        max_firefly_frac = max(max_firefly_frac, float(np.mean(y > 25.0)))
        luma_frames.append(y)
        global_means.append(float(np.mean(y)))

    max_global_step = max(abs(global_means[i + 1] - global_means[i]) for i in range(n - 1))
    full_mean = max(1e-6, float(np.mean(global_means)))
    max_global_rel_step = max_global_step / full_mean

    if sunlit_mask is not None and bool(np.any(sunlit_mask)):
        roi_means = [float(np.mean(y[sunlit_mask])) for y in luma_frames]
        max_roi_step = max(abs(roi_means[i + 1] - roi_means[i]) for i in range(n - 1))
        max_roi_rel_step = max_roi_step / max(1e-6, float(np.mean(roi_means)))
    else:
        max_roi_step = max_global_step
        max_roi_rel_step = max_global_rel_step
    global_step_ok = max_global_rel_step < 0.03
    roi_step_ok = max_roi_rel_step < 0.06

    wrap_w, interior_w, wrap_ok = _compute_tile_wrap_metrics(luma_frames)

    # Motion check: frame 15 vs frame 1 (0-indexed 14 vs 0).
    idx_motion = min(14, n - 1)
    if sunlit_mask is not None:
        diff_m = luma_frames[idx_motion][sunlit_mask] - luma_frames[0][sunlit_mask]
    else:
        diff_m = luma_frames[idx_motion] - luma_frames[0]
    motion_rms = math.sqrt(float(np.mean(diff_m ** 2)))
    motion_thresh = max(0.02, 5.0 * sigma_mc_sunlit)
    motion_ok = motion_rms > motion_thresh

    shadow_ratio: float | None = None
    shadow_ok = False
    if shadow_bypass_on_mean is not None and shadow_bypass_off_mean is not None:
        shadow_ratio = shadow_bypass_on_mean / max(1e-6, shadow_bypass_off_mean)
        shadow_ok = shadow_ratio > 2.0

    ok = (
        (non_finite_count == 0)
        and (max_firefly_frac < 0.002)
        and global_step_ok
        and roi_step_ok
        and wrap_ok
        and motion_ok
        and shadow_ok
    )
    return {
        "ok": ok,
        "num_frames": n,
        "non_finite_count": non_finite_count,
        "max_firefly_frac": max_firefly_frac,
        "max_global_step": max_global_step,
        "max_global_rel_step": max_global_rel_step,
        "global_step_ok": global_step_ok,
        "max_roi_step": max_roi_step,
        "max_roi_rel_step": max_roi_rel_step,
        "roi_step_ok": roi_step_ok,
        "wrap_w_max": wrap_w,
        "interior_w_max": interior_w,
        "wrap_ratio": wrap_w / max(1e-12, interior_w),
        "wrap_ok": wrap_ok,
        "motion_rms": motion_rms,
        "motion_thresh": motion_thresh,
        "motion_ok": motion_ok,
        "shadow_bypass_ratio": shadow_ratio,
        "shadow_ok": shadow_ok,
    }


def analyze_projection_checks(
    mode: str,
    *,
    flat_parity_ratio: float,
    shaded_diff_rms: float | None = None,
    sunlit_diff_rms: float | None = None,
    sigma_mc_shaded: float | None = None,
    sigma_mc_sunlit: float | None = None,
    beer_lambert_rgb_depths: Sequence[tuple[float, float, float]] | None = None,
    dry_beach_value: float | None = None,
    hdr_linearity: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Check projection-specific parity, shaded-ROI invariance, and SHADER_PROJECTION gates."""
    parity_ok = abs(flat_parity_ratio - 1.0) <= 0.05
    if mode in ("GOBO_PLUS_ABSORPTION", "LIGHT_GOBO"):
        if shaded_diff_rms is None or sigma_mc_shaded is None:
            raise RuntimeError("shaded_diff_rms and sigma_mc_shaded are required for gobo parity checks")
        if sunlit_diff_rms is None or sigma_mc_sunlit is None:
            raise RuntimeError("sunlit_diff_rms and sigma_mc_sunlit are required for gobo parity checks")
        shaded_ok = shaded_diff_rms <= 2.5 * sigma_mc_shaded
        sunlit_ok = sunlit_diff_rms >= max(0.03, 10.0 * sigma_mc_sunlit)
        return {
            "ok": parity_ok and shaded_ok and sunlit_ok,
            "mode": mode,
            "parity_ok": parity_ok,
            "shaded_ok": shaded_ok,
            "sunlit_ok": sunlit_ok,
            "shaded_diff_rms": shaded_diff_rms,
            "sunlit_diff_rms": sunlit_diff_rms,
        }
    if mode == "SHADER_PROJECTION":
        bl_ok = False
        if beer_lambert_rgb_depths and len(beer_lambert_rgb_depths) >= 2:
            # Verify RGB ordering R < G < B at every depth and monotonic decay across depths.
            order_ok = all(r < g < b for r, g, b in beer_lambert_rgb_depths)
            mono_ok = all(
                beer_lambert_rgb_depths[i][c] > beer_lambert_rgb_depths[i + 1][c]
                for i in range(len(beer_lambert_rgb_depths) - 1)
                for c in range(3)
            )
            bl_ok = order_ok and mono_ok
        dry_ok = dry_beach_value is not None and abs(dry_beach_value - 1.0) <= 0.02
        hdr_ok = bool(hdr_linearity and hdr_linearity.get("ok"))
        return {
            "ok": parity_ok and bl_ok and dry_ok and hdr_ok,
            "mode": mode,
            "parity_ok": parity_ok,
            "beer_lambert_ok": bl_ok,
            "dry_beach_ok": dry_ok,
            "hdr_linearity_ok": hdr_ok,
        }
    return {"ok": False, "mode": mode, "reason": f"Unknown projection mode: {mode}"}


def erode_mask_margin(mask: np.ndarray, margin_px: int = 4) -> np.ndarray:
    """Pure-NumPy binary mask erosion by ``margin_px`` pixels (4-neighborhood box)."""
    m = np.asarray(mask, dtype=bool)
    if margin_px <= 0:
        return m.copy()
    h, w = m.shape
    out = m.copy()
    for dy in range(-margin_px, margin_px + 1):
        for dx in range(-margin_px, margin_px + 1):
            if dy == 0 and dx == 0:
                continue
            shifted = np.zeros_like(m, dtype=bool)
            y_src_0 = max(0, -dy)
            y_src_1 = min(h, h - dy)
            x_src_0 = max(0, -dx)
            x_src_1 = min(w, w - dx)
            y_dst_0 = max(0, dy)
            y_dst_1 = min(h, h + dy)
            x_dst_0 = max(0, dx)
            x_dst_1 = min(w, w + dx)
            if y_src_1 > y_src_0 and x_src_1 > x_src_0:
                shifted[y_dst_0:y_dst_1, x_dst_0:x_dst_1] = m[y_src_0:y_src_1, x_src_0:x_src_1]
            out &= shifted
    return out


def sample_vertical_x_strips(
    rgb: np.ndarray,
    num_strips: int = 4,
    inner_margin_frac: float = 0.20,
) -> list[tuple[float, float, float]]:
    """Sample mean RGB from ``num_strips`` vertical X strips with inner margin."""
    arr = np.asarray(rgb, dtype=np.float64)
    h, w, _c = arr.shape
    y0 = round(h * inner_margin_frac)
    y1 = max(y0 + 1, round(h * (1.0 - inner_margin_frac)))
    strip_w = w / float(num_strips)
    means: list[tuple[float, float, float]] = []
    for idx in range(num_strips):
        sx0 = idx * strip_w
        sx1 = (idx + 1) * strip_w
        pad = strip_w * inner_margin_frac
        x0 = max(0, round(sx0 + pad))
        x1 = min(w, max(x0 + 1, round(sx1 - pad)))
        patch = arr[y0:y1, x0:x1, :3]
        means.append(
            (float(np.mean(patch[..., 0])), float(np.mean(patch[..., 1])), float(np.mean(patch[..., 2])))
        )
    return means


def _roi_box_to_mask(shape: tuple[int, int], box: Sequence[float]) -> np.ndarray:
    """Convert normalized ``[y0, y1, x0, x1]`` box to boolean mask."""
    h, w = shape
    y0 = max(0, min(h - 1, round(box[0] * h)))
    y1 = max(y0 + 1, min(h, round(box[1] * h)))
    x0 = max(0, min(w - 1, round(box[2] * w)))
    x1 = max(x0 + 1, min(w, round(box[3] * w)))
    mask = np.zeros((h, w), dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask


def analyze_oblique_shift(
    rendered_luma: np.ndarray,
    expected_luma: np.ndarray,
    shift_px: Sequence[float],
    *,
    min_corr: float = 0.90,
) -> dict[str, Any]:
    """Verify oblique-sun shallow-plane projection matches ``expected_luma`` shifted by ``(dx_px, dy_px)``."""
    dx = round(float(shift_px[0]))
    dy = round(float(shift_px[1]))
    ren = np.asarray(rendered_luma, dtype=np.float64)
    exp = np.asarray(expected_luma, dtype=np.float64)
    if ren.shape != exp.shape:
        return {"ok": False, "reason": f"Shape mismatch {ren.shape} vs {exp.shape}"}
    if not (np.all(np.isfinite(ren)) and np.all(np.isfinite(exp))):
        return {"ok": False, "reason": "Non-finite pixel in oblique shift images"}
    h, w = ren.shape
    rx0, rx1 = max(0, dx), min(w, w + dx)
    ry0, ry1 = max(0, dy), min(h, h + dy)
    ex0, ex1 = rx0 - dx, rx1 - dx
    ey0, ey1 = ry0 - dy, ry1 - dy
    if rx1 - rx0 < 16 or ry1 - ry0 < 16:
        return {"ok": False, "reason": f"Shift {(dx, dy)} leaves insufficient overlap"}
    r_crop = ren[ry0:ry1, rx0:rx1]
    e_crop = exp[ey0:ey1, ex0:ex1]
    corr_shifted = _normalized_corr(r_crop, e_crop)
    corr_unshifted = _normalized_corr(r_crop, exp[ry0:ry1, rx0:rx1])
    ok = (corr_shifted > min_corr) and (corr_shifted > corr_unshifted)
    return {
        "ok": ok,
        "shift_px": [dx, dy],
        "corr_shifted": corr_shifted,
        "corr_unshifted": corr_unshifted,
        "min_corr": min_corr,
    }


def _read_exr_rgb(path: Path) -> np.ndarray:
    if oiio is None:
        raise RuntimeError("OpenImageIO is required to read EXR files")
    inp = oiio.ImageInput.open(str(path))
    if inp is None:
        raise RuntimeError(f"Failed to open EXR: {path}")
    try:
        spec = inp.spec()
        px = inp.read_image(format=oiio.FLOAT)
        if px is None:
            raise RuntimeError(f"Failed to read pixels: {path}")
        arr = np.asarray(px, dtype=np.float32).reshape(spec.height, spec.width, spec.nchannels)
        return arr[..., :3]
    finally:
        inp.close()


def _check_meta(
    out_dir: Path,
    expected_run_id: str | None,
) -> tuple[dict[str, Any], dict[str, Any], bool]:
    """Load and validate stage3_scene_meta.json."""
    meta_path = out_dir / "stage3_scene_meta.json"
    if not meta_path.is_file():
        return {}, {"ok": False, "reason": "Missing stage3_scene_meta.json"}, False
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta_ok = isinstance(meta, dict)
    if expected_run_id is not None:
        meta_ok = meta_ok and (meta.get("run_id") == expected_run_id)
    meta_dict = meta if isinstance(meta, dict) else {}
    return meta_dict, {"ok": meta_ok, "run_id": meta_dict.get("run_id"), "expected_run_id": expected_run_id}, meta_ok


def _check_fp32_patch(out_dir: Path) -> dict[str, Any]:
    """Verify FP32 patch exactness (< 1e-4)."""
    fp32_path = out_dir / "fp32_patch.exr"
    if not fp32_path.is_file():
        return {"ok": False, "reason": "Missing fp32_patch.exr"}
    med = np.median(_read_exr_rgb(fp32_path).reshape(-1, 3), axis=0)
    fp32_ok = bool(
        abs(float(med[0]) - 0.25) < 1e-4
        and abs(float(med[1]) - 1.50049) < 1e-4
        and abs(float(med[2]) - 7.25) < 1e-4
    )
    return {"ok": fp32_ok, "median_rgb": [float(v) for v in med]}


def _check_hdr_linearity(meta: Mapping[str, Any], meta_ok: bool) -> dict[str, Any]:
    """Verify Principled vs Diffuse HDR linearity from metadata swatches."""
    sw = meta.get("hdr_swatches") if meta_ok else None
    if isinstance(sw, dict) and sw.get("principled") and sw.get("diffuse"):
        return analyze_hdr_linearity(sw["principled"], sw["diffuse"])
    return {"ok": False, "reason": "Missing hdr_swatches in stage3_scene_meta.json"}


def _check_gobo_mtf(out_dir: Path) -> dict[str, Any]:
    """Verify high-frequency phase-sensitive gobo MTF gate."""
    mtf_ren_p, mtf_pat_p = out_dir / "mtf_rendered.exr", out_dir / "mtf_gobo_pattern.exr"
    if not (mtf_ren_p.is_file() and mtf_pat_p.is_file()):
        return {"ok": False, "reason": "Missing mtf_rendered.exr or mtf_gobo_pattern.exr"}
    return analyze_gobo_contrast_transfer(
        rec709_luminance(_read_exr_rgb(mtf_ren_p)),
        rec709_luminance(_read_exr_rgb(mtf_pat_p)),
        min_mtf=0.70,
        min_phase_corr=0.70,
    )


def _check_l_marker(out_dir: Path) -> dict[str, Any]:
    """Verify asymmetric L-marker orientation gate."""
    lm_ren_p, lm_exp_p = out_dir / "l_marker_rendered.exr", out_dir / "l_marker_expected.exr"
    if not (lm_ren_p.is_file() and lm_exp_p.is_file()):
        return {"ok": False, "reason": "Missing l_marker_rendered.exr or l_marker_expected.exr"}
    return analyze_asymmetric_l_marker(
        rec709_luminance(_read_exr_rgb(lm_ren_p)),
        rec709_luminance(_read_exr_rgb(lm_exp_p)),
    )


def _check_proof_video(out_dir: Path, expected_frames: int) -> dict[str, Any]:
    """Check proof MP4 size and contiguous AgX PNG frame filenames."""
    mp4_path = out_dir / "stage3_pool_56f.mp4"
    expected_png_names = [f"frame_{i:04d}.png" for i in range(1, expected_frames + 1)]
    actual_png_names = sorted(p.name for p in out_dir.glob("frame_*.png"))
    mp4_bytes = mp4_path.stat().st_size if mp4_path.is_file() else 0
    png_contig = actual_png_names == expected_png_names
    return {
        "ok": mp4_bytes > 10_240 and png_contig,
        "mp4_bytes": mp4_bytes,
        "png_count": len(actual_png_names),
        "expected_png_count": expected_frames,
        "png_contiguous": png_contig,
    }


def _build_gate_callbacks() -> GateCallbacks:
    return GateCallbacks(
        read_exr_rgb=_read_exr_rgb,
        rec709_luminance=rec709_luminance,
        compute_sigma_mc_pair=compute_sigma_mc_pair,
        analyze_gobo_contrast_transfer=analyze_gobo_contrast_transfer,
        analyze_asymmetric_l_marker=analyze_asymmetric_l_marker,
        analyze_hdr_linearity=analyze_hdr_linearity,
        analyze_sequence_frames=analyze_sequence_frames,
        analyze_projection_checks=analyze_projection_checks,
        erode_mask_margin=erode_mask_margin,
        sample_vertical_x_strips=sample_vertical_x_strips,
        roi_box_to_mask=_roi_box_to_mask,
        analyze_oblique_shift=analyze_oblique_shift,
    )


def analyze_stage3_dir(
    out_dir: Path,
    *,
    log_path: Path | None = None,
    raw_log_text: str | None = None,
    expected_run_id: str | None = None,
    require_luxcore: bool = False,
) -> dict[str, Any]:
    """Load rendered Stage 3 artifacts from ``out_dir`` and evaluate all acceptance gates (fail-closed)."""
    ops = _build_gate_callbacks()
    report: dict[str, Any] = {"out_dir": out_dir.name}
    checks: list[bool] = []

    meta, meta_rep, meta_ok = _check_meta(out_dir, expected_run_id)
    report["meta"] = meta_rep
    checks.append(meta_ok)

    report["cycles_device"] = check_cycles_device(
        out_dir, meta, meta_ok, log_path=log_path, raw_log_text=raw_log_text
    )
    checks.append(bool(report["cycles_device"].get("ok")))

    report["fp32_patch"] = _check_fp32_patch(out_dir)
    checks.append(bool(report["fp32_patch"]["ok"]))

    report["hdr_linearity"] = _check_hdr_linearity(meta, meta_ok)
    checks.append(bool(report["hdr_linearity"].get("ok")))

    report["gobo_mtf"] = _check_gobo_mtf(out_dir)
    checks.append(bool(report["gobo_mtf"].get("ok")))

    report["l_marker"] = _check_l_marker(out_dir)
    checks.append(bool(report["l_marker"].get("ok")))

    report["gobo_projection"] = check_gobo_projection(out_dir, ops)
    checks.append(bool(report["gobo_projection"].get("ok")))

    report["shader_projection"] = check_shader_projection(
        out_dir, meta, report["hdr_linearity"], ops
    )
    checks.append(bool(report["shader_projection"].get("ok")))

    expected_frames = int(meta.get("num_frames", 56))
    seq_rep, sigma_mc_pair = check_sequence_and_noise(out_dir, meta, expected_frames, ops)
    report["sigma_mc_pair"] = sigma_mc_pair
    report["sequence"] = seq_rep
    checks.append(bool(seq_rep.get("ok")))

    report["proof_video"] = _check_proof_video(out_dir, expected_frames)
    checks.append(bool(report["proof_video"]["ok"]))

    if require_luxcore or (out_dir / "luxcore_calibration_params.json").is_file():
        report["luxcore_calibration"] = check_luxcore_calibration(out_dir, require_luxcore, ops)
        checks.append(bool(report["luxcore_calibration"]["ok"]))

    report["all_ok"] = all(checks)
    out_json = out_dir / "stage3_report.json"
    tmp_json = out_dir / f".stage3_report.json.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    try:
        tmp_json.write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")
        os.replace(tmp_json, out_json)
    except BaseException:
        try:
            if tmp_json.exists():
                tmp_json.unlink()
        except OSError as exc:
            _log.debug("Failed to remove temporary report %s: %s", tmp_json.name, exc)
        raise
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze Stage 3 raw EXR verification outputs.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--log-path", type=Path, default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)
    rep = analyze_stage3_dir(args.out_dir, log_path=args.log_path)
    print(json.dumps(rep, indent=2))
    return 0 if rep.get("all_ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "_is_cpu_device_label",
    "_is_rtx5080_optix_label",
    "_read_exr_rgb",
    "_roi_box_to_mask",
    "_strip_blender_log_prefix",
    "analyze_asymmetric_l_marker",
    "analyze_gobo_contrast_transfer",
    "analyze_hdr_linearity",
    "analyze_oblique_shift",
    "analyze_projection_checks",
    "analyze_sequence_frames",
    "analyze_stage3_dir",
    "compute_sigma_mc_pair",
    "erode_mask_margin",
    "main",
    "oiio",
    "os",
    "parse_cycles_device_report",
    "rec709_luminance",
    "sample_vertical_x_strips",
]
