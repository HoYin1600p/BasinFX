"""Pure-Python raw linear EXR analyzer and acceptance gate checker for Stage 3 GPU verification."""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Mapping, Sequence
import uuid

import numpy as np

try:
    import OpenImageIO as oiio
except ImportError:  # pragma: no cover - optional when only running log/math helpers
    oiio = None  # type: ignore[assignment]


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


def _strip_blender_log_prefix(line: str) -> str:
    """Strip Blender 5.2 timestamp/subsystem pipe prefix (e.g. '00:01.812 cycles | ...')."""
    if "|" in line:
        left, right = line.split("|", 1)
        if not left.strip() or "cycles" in left.lower() or re.search(r"\d+:\d+\.\d+", left):
            return right.strip()
    return line.strip()


def _is_cpu_device_label(label: str) -> bool:
    up = label.upper()
    return bool(re.search(r"\bCPU\b", up)) or ("INTEL" in up) or ("AMD RYZEN" in up)


def _is_rtx5080_optix_label(label: str) -> bool:
    up = label.upper()
    return ("RTX 5080" in up) and ("OPTIX" in up) and (not _is_cpu_device_label(label))


def parse_cycles_device_report(log_text: str) -> dict[str, Any]:
    """Parse Blender 5.2.2 Cycles ``--cycles-print-stats`` path-tracing reports strictly.

    Fail-closed: requires >= 1 ``Full path tracing report:`` block, EVERY
    ``Path tracing on:`` line matching a single RTX 5080 OptiX device, zero CPU
    workers in ``Path tracing on:`` or ``Denoising on:``, and positive
    ``Path Tracing`` wall time (> 0.0 s) in every block.
    """
    text = log_text or ""
    lines = text.splitlines()
    block_starts = [
        idx for idx, raw in enumerate(lines) if "Full path tracing report:" in raw
    ]
    if not block_starts:
        return {
            "ok": False,
            "reason": "Missing Cycles 'Full path tracing report:' block",
            "blocks": [],
            "has_cpu": False,
            "has_rtx5080_optix": False,
        }

    pt_on_re = re.compile(r"^Path tracing on:\s*(.+?)\s*$", re.IGNORECASE)
    den_on_re = re.compile(r"^Denoising on:\s*(.+?)\s*$", re.IGNORECASE)
    wall_re = re.compile(
        r"^Path Tracing\s+([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)"
        r"(?:\s+([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?))?\s*$",
        re.IGNORECASE,
    )

    blocks: list[dict[str, Any]] = []
    any_cpu = False
    all_optix = True
    all_positive_wall = True
    failure_reasons: list[str] = []

    for b_idx, start_i in enumerate(block_starts):
        end_i = block_starts[b_idx + 1] if b_idx + 1 < len(block_starts) else len(lines)
        pt_devices: list[str] = []
        den_devices: list[str] = []
        wall_s: float | None = None
        avg_s: float | None = None
        in_time_section = False

        for raw in lines[start_i + 1 : min(end_i, start_i + 160)]:
            stripped = _strip_blender_log_prefix(raw)
            if not stripped:
                continue
            # Stop at non-pipe unrelated log lines after we have already seen Time section.
            if in_time_section and wall_s is not None and "|" not in raw and not raw.startswith(" "):
                break
            m_pt = pt_on_re.match(stripped)
            if m_pt:
                pt_devices.append(m_pt.group(1).strip())
                continue
            m_den = den_on_re.match(stripped)
            if m_den:
                den_devices.append(m_den.group(1).strip())
                continue
            if stripped.lower().startswith("time (in seconds):"):
                in_time_section = True
                continue
            if in_time_section:
                m_wall = wall_re.match(stripped)
                if m_wall:
                    wall_s = float(m_wall.group(1))
                    if m_wall.group(2) is not None:
                        avg_s = float(m_wall.group(2))
                    continue

        block_cpu = any(_is_cpu_device_label(d) for d in (*pt_devices, *den_devices))
        if block_cpu:
            any_cpu = True
            failure_reasons.append(f"block {b_idx}: CPU worker detected")

        # Require strictly one single-device RTX 5080 OptiX 'Path tracing on:' line per block.
        pt_ok = (
            len(pt_devices) == 1
            and _is_rtx5080_optix_label(pt_devices[0])
            and ("+" not in pt_devices[0])
            and ("," not in pt_devices[0])
            and ("MULTI" not in pt_devices[0].upper())
        )
        if not pt_ok:
            all_optix = False
            failure_reasons.append(
                f"block {b_idx}: invalid Path tracing on device(s): {pt_devices!r}"
            )

        # If denoising line is present, verify it is also not CPU / hybrid.
        den_ok = all(
            _is_rtx5080_optix_label(d) and ("+" not in d) and ("," not in d)
            for d in den_devices
        )
        if den_devices and not den_ok:
            all_optix = False
            failure_reasons.append(
                f"block {b_idx}: non-RTX5080-OptiX denoising device(s): {den_devices!r}"
            )

        wall_ok = wall_s is not None and math.isfinite(wall_s) and wall_s > 0.0
        if not wall_ok:
            all_positive_wall = False
            failure_reasons.append(
                f"block {b_idx}: missing or non-positive Path Tracing wall time ({wall_s!r})"
            )

        blocks.append(
            {
                "path_tracing_on": pt_devices,
                "denoising_on": den_devices,
                "wall_seconds": wall_s,
                "avg_seconds": avg_s,
                "ok": (not block_cpu) and pt_ok and den_ok and wall_ok,
            }
        )

    ok = (not any_cpu) and all_optix and all_positive_wall and len(blocks) >= 1
    return {
        "ok": ok,
        "reason": "OK" if ok else "; ".join(failure_reasons),
        "block_count": len(blocks),
        "blocks": blocks,
        "has_cpu": any_cpu,
        "has_rtx5080_optix": all_optix and all_positive_wall and len(blocks) >= 1,
    }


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


def analyze_asymmetric_l_marker(
    rendered_luma: np.ndarray,
    expected_luma: np.ndarray,
) -> dict[str, Any]:
    """Check projection orientation matches expected L-marker (not mirrored/flipped)."""
    def _corr(a: np.ndarray, b: np.ndarray) -> float:
        ac = a.astype(np.float64) - float(np.mean(a))
        bc = b.astype(np.float64) - float(np.mean(b))
        d = math.sqrt(max(1e-30, float(np.sum(ac * ac)) * float(np.sum(bc * bc))))
        return float(np.sum(ac * bc) / d)

    c_exp = _corr(rendered_luma, expected_luma)
    c_flip_x = _corr(rendered_luma, np.fliplr(expected_luma))
    c_flip_y = _corr(rendered_luma, np.flipud(expected_luma))
    c_rot180 = _corr(rendered_luma, np.rot90(expected_luma, 2))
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
        roi_mean = max(1e-6, float(np.mean(roi_means)))
        max_roi_rel_step = max_roi_step / roi_mean
    else:
        max_roi_step = max_global_step
        max_roi_rel_step = max_global_rel_step
    global_step_ok = max_global_rel_step < 0.03
    roi_step_ok = max_roi_rel_step < 0.06

    # 8x8 lit-tile temporal second-difference RMS W(t) across cyclic wrap.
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

    tile_mean_all = np.mean(tiles_t, axis=0)
    lit_tiles = tile_mean_all > 0.02
    if not np.any(lit_tiles):
        lit_tiles = np.ones((grid_n, grid_n), dtype=bool)

    w_vals: list[float] = []
    for t in range(n):
        prev_t = (t - 1) % n
        next_t = (t + 1) % n
        d2 = tiles_t[next_t] - 2.0 * tiles_t[t] + tiles_t[prev_t]
        w_vals.append(math.sqrt(float(np.mean(d2[lit_tiles] ** 2))))

    wrap_w = max(w_vals[0], w_vals[-1])
    interior_w = max(w_vals[2 : n - 2]) if n >= 6 else max(w_vals)
    wrap_ok = wrap_w <= 1.10 * max(1e-12, interior_w)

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
    y0 = int(round(h * inner_margin_frac))
    y1 = max(y0 + 1, int(round(h * (1.0 - inner_margin_frac))))
    strip_w = w / float(num_strips)
    means: list[tuple[float, float, float]] = []
    for idx in range(num_strips):
        sx0 = idx * strip_w
        sx1 = (idx + 1) * strip_w
        pad = strip_w * inner_margin_frac
        x0 = max(0, int(round(sx0 + pad)))
        x1 = min(w, max(x0 + 1, int(round(sx1 - pad))))
        patch = arr[y0:y1, x0:x1, :3]
        means.append(
            (float(np.mean(patch[..., 0])), float(np.mean(patch[..., 1])), float(np.mean(patch[..., 2])))
        )
    return means


def _roi_box_to_mask(shape: tuple[int, int], box: Sequence[float]) -> np.ndarray:
    """Convert normalized ``[y0, y1, x0, x1]`` box to boolean mask."""
    h, w = shape
    y0 = max(0, min(h - 1, int(round(box[0] * h))))
    y1 = max(y0 + 1, min(h, int(round(box[1] * h))))
    x0 = max(0, min(w - 1, int(round(box[2] * w))))
    x1 = max(x0 + 1, min(w, int(round(box[3] * w))))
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
    dx = int(round(float(shift_px[0])))
    dy = int(round(float(shift_px[1])))
    ren = np.asarray(rendered_luma, dtype=np.float64)
    exp = np.asarray(expected_luma, dtype=np.float64)
    if ren.shape != exp.shape:
        return {"ok": False, "reason": f"Shape mismatch {ren.shape} vs {exp.shape}"}
    if not (np.all(np.isfinite(ren)) and np.all(np.isfinite(exp))):
        return {"ok": False, "reason": "Non-finite pixel in oblique shift images"}
    h, w = ren.shape
    # Overlapping interior region where shifted expected pattern stays inside image bounds.
    rx0, rx1 = max(0, dx), min(w, w + dx)
    ry0, ry1 = max(0, dy), min(h, h + dy)
    ex0, ex1 = rx0 - dx, rx1 - dx
    ey0, ey1 = ry0 - dy, ry1 - dy
    if rx1 - rx0 < 16 or ry1 - ry0 < 16:
        return {"ok": False, "reason": f"Shift {(dx, dy)} leaves insufficient overlap"}
    r_crop = ren[ry0:ry1, rx0:rx1]
    e_crop = exp[ey0:ey1, ex0:ex1]
    rc = r_crop - float(np.mean(r_crop))
    ec = e_crop - float(np.mean(e_crop))
    denom = math.sqrt(max(1e-30, float(np.sum(rc * rc)) * float(np.sum(ec * ec))))
    corr_shifted = float(np.sum(rc * ec) / denom)
    # Also compute unshifted correlation for diagnostic contrast.
    uc = exp[ry0:ry1, rx0:rx1] - float(np.mean(exp[ry0:ry1, rx0:rx1]))
    denom_u = math.sqrt(max(1e-30, float(np.sum(rc * rc)) * float(np.sum(uc * uc))))
    corr_unshifted = float(np.sum(rc * uc) / denom_u)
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


def analyze_stage3_dir(
    out_dir: Path,
    *,
    log_path: Path | None = None,
    raw_log_text: str | None = None,
    expected_run_id: str | None = None,
    require_luxcore: bool = False,
) -> dict[str, Any]:
    """Load rendered Stage 3 artifacts from ``out_dir`` and evaluate all acceptance gates (fail-closed)."""
    report: dict[str, Any] = {"out_dir": out_dir.name}
    checks: list[bool] = []

    # 0. Required stage3_scene_meta.json (never fail-open).
    meta_path = out_dir / "stage3_scene_meta.json"
    meta: dict[str, Any] = {}
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta_ok = isinstance(meta, dict)
        if expected_run_id is not None:
            meta_ok = meta_ok and (meta.get("run_id") == expected_run_id)
        report["meta"] = {
            "ok": meta_ok,
            "run_id": meta.get("run_id"),
            "expected_run_id": expected_run_id,
        }
    else:
        meta_ok = False
        report["meta"] = {"ok": False, "reason": "Missing stage3_scene_meta.json"}
    checks.append(meta_ok)

    # 1. Cycles single-device RTX 5080 OptiX report + REQUIRED positive expected_cycles_reports.
    log_file = log_path or (out_dir / "blender_stage3.log")
    exp_blocks = meta.get("expected_cycles_reports") if meta_ok else None
    exp_blocks_valid = (
        not isinstance(exp_blocks, bool)
        and isinstance(exp_blocks, int)
        and exp_blocks > 0
    )
    if raw_log_text is None and not log_file.is_file():
        cycles_rep = {"ok": False, "reason": f"Missing log file: {log_file.name}"}
    elif not exp_blocks_valid:
        cycles_rep = {
            "ok": False,
            "reason": f"Missing or invalid expected_cycles_reports in stage3_scene_meta.json ({exp_blocks!r})",
        }
    else:
        log_source = (
            raw_log_text
            if raw_log_text is not None
            else log_file.read_text(encoding="utf-8", errors="replace")
        )
        cycles_rep = parse_cycles_device_report(log_source)
        if cycles_rep.get("ok") and int(cycles_rep.get("block_count", -1)) != int(exp_blocks):
            cycles_rep["ok"] = False
            cycles_rep["reason"] = (
                f"Expected {int(exp_blocks)} Cycles report blocks, got {cycles_rep.get('block_count')}"
            )
    report["cycles_device"] = cycles_rep
    checks.append(bool(cycles_rep.get("ok")))

    # 2. FP32 patch exactness (< 1e-4).
    fp32_path = out_dir / "fp32_patch.exr"
    if fp32_path.is_file():
        patch = _read_exr_rgb(fp32_path)
        med = np.median(patch.reshape(-1, 3), axis=0)
        fp32_ok = bool(
            abs(float(med[0]) - 0.25) < 1e-4
            and abs(float(med[1]) - 1.50049) < 1e-4
            and abs(float(med[2]) - 7.25) < 1e-4
        )
        report["fp32_patch"] = {"ok": fp32_ok, "median_rgb": [float(v) for v in med]}
    else:
        report["fp32_patch"] = {"ok": False, "reason": "Missing fp32_patch.exr"}
    checks.append(bool(report["fp32_patch"]["ok"]))

    # 3. Principled vs Diffuse HDR linearity (always required).
    sw = meta.get("hdr_swatches") if meta_ok else None
    if isinstance(sw, dict) and sw.get("principled") and sw.get("diffuse"):
        hdr_rep = analyze_hdr_linearity(sw["principled"], sw["diffuse"])
    else:
        hdr_rep = {"ok": False, "reason": "Missing hdr_swatches in stage3_scene_meta.json"}
    report["hdr_linearity"] = hdr_rep
    checks.append(bool(hdr_rep.get("ok")))

    # 4. High-frequency phase-sensitive gobo MTF.
    mtf_ren_p = out_dir / "mtf_rendered.exr"
    mtf_pat_p = out_dir / "mtf_gobo_pattern.exr"
    if mtf_ren_p.is_file() and mtf_pat_p.is_file():
        mtf_rep = analyze_gobo_contrast_transfer(
            rec709_luminance(_read_exr_rgb(mtf_ren_p)),
            rec709_luminance(_read_exr_rgb(mtf_pat_p)),
            min_mtf=0.70,
            min_phase_corr=0.70,
        )
    else:
        mtf_rep = {"ok": False, "reason": "Missing mtf_rendered.exr or mtf_gobo_pattern.exr"}
    report["gobo_mtf"] = mtf_rep
    checks.append(bool(mtf_rep.get("ok")))

    # 5. Asymmetric L-marker orientation.
    lm_ren_p = out_dir / "l_marker_rendered.exr"
    lm_exp_p = out_dir / "l_marker_expected.exr"
    if lm_ren_p.is_file() and lm_exp_p.is_file():
        lm_rep = analyze_asymmetric_l_marker(
            rec709_luminance(_read_exr_rgb(lm_ren_p)),
            rec709_luminance(_read_exr_rgb(lm_exp_p)),
        )
    else:
        lm_rep = {"ok": False, "reason": "Missing l_marker_rendered.exr or l_marker_expected.exr"}
    report["l_marker"] = lm_rep
    checks.append(bool(lm_rep.get("ok")))

    # 6. Flat-water parity + paired coping-shaded ROI check (GOBO_PLUS_ABSORPTION).
    fp_gobo_p = out_dir / "flat_parity_gobo.exr"
    fp_sun_p = out_dir / "flat_parity_sun.exr"
    p_ref_p = out_dir / "paired_sun_mask_ref.exr"
    p_on_p = out_dir / "paired_caustic_on.exr"
    p_off_p = out_dir / "paired_caustic_off.exr"
    p_202_p = out_dir / "paired_seed202.exr"
    p_303_p = out_dir / "paired_seed303.exr"
    if all(p.is_file() for p in (fp_gobo_p, fp_sun_p, p_ref_p, p_on_p, p_off_p, p_202_p, p_303_p)):
        g_mean = float(np.mean(rec709_luminance(_read_exr_rgb(fp_gobo_p))))
        s_mean = float(np.mean(rec709_luminance(_read_exr_rgb(fp_sun_p))))
        parity_ratio = g_mean / max(1e-12, s_mean)
        ref_y = rec709_luminance(_read_exr_rgb(p_ref_p))
        ref_max = float(np.max(ref_y))
        shaded_mask = erode_mask_margin(ref_y < 0.15 * ref_max, margin_px=4)
        sunlit_mask = erode_mask_margin(ref_y > 0.65 * ref_max, margin_px=4)
        y_on = rec709_luminance(_read_exr_rgb(p_on_p))
        y_off = rec709_luminance(_read_exr_rgb(p_off_p))
        y_202 = rec709_luminance(_read_exr_rgb(p_202_p))
        y_303 = rec709_luminance(_read_exr_rgb(p_303_p))
        if np.any(shaded_mask) and np.any(sunlit_mask):
            sig_sh = compute_sigma_mc_pair(y_on, y_202, y_303, roi_mask=shaded_mask)
            sig_su = compute_sigma_mc_pair(y_on, y_202, y_303, roi_mask=sunlit_mask)
            diff_sh = math.sqrt(float(np.mean((y_on[shaded_mask] - y_off[shaded_mask]) ** 2)))
            diff_su = math.sqrt(float(np.mean((y_on[sunlit_mask] - y_off[sunlit_mask]) ** 2)))
            gobo_proj_rep = analyze_projection_checks(
                "GOBO_PLUS_ABSORPTION",
                flat_parity_ratio=parity_ratio,
                shaded_diff_rms=diff_sh,
                sunlit_diff_rms=diff_su,
                sigma_mc_shaded=sig_sh,
                sigma_mc_sunlit=sig_su,
            )
            gobo_proj_rep["flat_parity_ratio"] = parity_ratio
            gobo_proj_rep["shaded_pixels"] = int(np.sum(shaded_mask))
            gobo_proj_rep["sunlit_pixels"] = int(np.sum(sunlit_mask))
        else:
            gobo_proj_rep = {"ok": False, "reason": "Empty eroded shaded or sunlit mask"}
    else:
        gobo_proj_rep = {"ok": False, "reason": "Missing flat_parity or paired ROI EXR files"}
    report["gobo_projection"] = gobo_proj_rep
    checks.append(bool(gobo_proj_rep.get("ok")))

    # 7. SHADER_PROJECTION flat-water parity, projected L-marker, and quantitative Beer-Lambert + dry-beach check.
    sp_beach_p = out_dir / "shader_proj_beach.exr"
    sp_ref_p = out_dir / "shader_proj_dry_ref.exr"
    sp_par_rig_p = out_dir / "shader_proj_parity_rig.exr"
    sp_par_sun_p = out_dir / "shader_proj_parity_sun.exr"
    sp_lm_p = out_dir / "shader_proj_lmarker_rendered.exr"
    if all(p.is_file() for p in (sp_beach_p, sp_ref_p, sp_par_rig_p, sp_par_sun_p, sp_lm_p, lm_exp_p)):
        sp_rig_mean = float(np.mean(rec709_luminance(_read_exr_rgb(sp_par_rig_p))))
        sp_sun_mean = float(np.mean(rec709_luminance(_read_exr_rgb(sp_par_sun_p))))
        sp_parity_ratio = sp_rig_mean / max(1e-12, sp_sun_mean)

        sp_lm_rep = analyze_asymmetric_l_marker(
            rec709_luminance(_read_exr_rgb(sp_lm_p)),
            rec709_luminance(_read_exr_rgb(lm_exp_p)),
        )

        beach_strips = sample_vertical_x_strips(_read_exr_rgb(sp_beach_p), num_strips=4, inner_margin_frac=0.20)
        ref_strips = sample_vertical_x_strips(_read_exr_rgb(sp_ref_p), num_strips=4, inner_margin_frac=0.20)
        dry_ratio = float(np.mean(beach_strips[0])) / max(1e-12, float(np.mean(ref_strips[0])))
        ratios = [
            (
                beach_strips[i][0] / max(1e-12, ref_strips[i][0]),
                beach_strips[i][1] / max(1e-12, ref_strips[i][1]),
                beach_strips[i][2] / max(1e-12, ref_strips[i][2]),
            )
            for i in (1, 2, 3)
        ]

        # Quantitative Beer-Lambert match against exp(-density * sigma * d) (<= 0.02 per channel/depth).
        bl_cfg = meta.get("shader_proj_absorption") or {
            "rgb": [0.22, 0.055, 0.035],
            "density": 1.0,
            "depths_m": [0.5, 1.0, 1.8],
        }
        sigma_rgb = bl_cfg["rgb"]
        density = float(bl_cfg["density"])
        depths_m = bl_cfg["depths_m"]
        max_bl_err = 0.0
        for d_idx, depth_m in enumerate(depths_m):
            for ch in range(3):
                expected = math.exp(-density * float(sigma_rgb[ch]) * float(depth_m))
                max_bl_err = max(max_bl_err, abs(ratios[d_idx][ch] - expected))
        bl_quant_ok = max_bl_err <= 0.02

        sp_rep = analyze_projection_checks(
            "SHADER_PROJECTION",
            flat_parity_ratio=sp_parity_ratio,
            beer_lambert_rgb_depths=ratios,
            dry_beach_value=dry_ratio,
            hdr_linearity=report["hdr_linearity"],
        )
        sp_rep["ok"] = bool(sp_rep["ok"] and sp_lm_rep["ok"] and bl_quant_ok)
        sp_rep["flat_parity_ratio"] = sp_parity_ratio
        sp_rep["l_marker"] = sp_lm_rep
        sp_rep["dry_ratio"] = dry_ratio
        sp_rep["depth_ratios_rgb"] = ratios
        sp_rep["beer_lambert_max_err"] = max_bl_err
        sp_rep["beer_lambert_quant_ok"] = bl_quant_ok

        sp_obl_p = out_dir / "shader_proj_oblique_shallow.exr"
        obl_shift = meta.get("oblique_expected_shift_px")
        if sp_obl_p.is_file() and isinstance(obl_shift, (list, tuple)) and len(obl_shift) == 2:
            obl_rep = analyze_oblique_shift(
                rec709_luminance(_read_exr_rgb(sp_obl_p)),
                rec709_luminance(_read_exr_rgb(lm_exp_p)),
                obl_shift,
                min_corr=0.90,
            )
        else:
            obl_rep = {
                "ok": False,
                "reason": "Missing shader_proj_oblique_shallow.exr or oblique_expected_shift_px in meta",
            }
        sp_rep["oblique_shift"] = obl_rep
        sp_rep["ok"] = bool(sp_rep["ok"] and obl_rep["ok"])
    else:
        sp_rep = {
            "ok": False,
            "reason": "Missing shader_proj_{beach,dry_ref,parity_rig,parity_sun,lmarker_rendered}.exr or l_marker_expected.exr",
        }
    report["shader_projection"] = sp_rep
    checks.append(bool(sp_rep.get("ok")))

    # 8. 56-frame sequence + required 3-seed noise + required shadow-bypass A/B.
    roi_box = meta.get("pool_roi_box", [0.32, 0.68, 0.22, 0.60])
    expected_frames = int(meta.get("num_frames", 56))
    s101_p = out_dir / "frame1_seed101.exr"
    s202_p = out_dir / "frame1_seed202.exr"
    s303_p = out_dir / "frame1_seed303.exr"
    sb_on = out_dir / "frame28_shadow_bypass_on.exr"
    sb_off = out_dir / "frame28_shadow_bypass_off.exr"

    seeds_ok = all(p.is_file() for p in (s101_p, s202_p, s303_p))
    sb_files_ok = sb_on.is_file() and sb_off.is_file()
    expected_seq_names = [f"linear_raw_{i:04d}.exr" for i in range(1, expected_frames + 1)]
    actual_seq_names = sorted(p.name for p in out_dir.glob("linear_raw_*.exr"))
    seq_names_ok = actual_seq_names == expected_seq_names

    if not seeds_ok:
        report["sigma_mc_pair"] = None
        seq_rep = {"ok": False, "reason": "Missing required frame1_seed{101,202,303}.exr"}
    elif not sb_files_ok:
        report["sigma_mc_pair"] = None
        seq_rep = {"ok": False, "reason": "Missing required frame28_shadow_bypass_{on,off}.exr"}
    elif not seq_names_ok:
        report["sigma_mc_pair"] = None
        seq_rep = {
            "ok": False,
            "reason": f"Sequence filenames mismatch: got {len(actual_seq_names)} files, expected {expected_frames} contiguous linear_raw_0001..{expected_frames:04d}.exr",
        }
    else:
        y101 = rec709_luminance(_read_exr_rgb(s101_p))
        y202 = rec709_luminance(_read_exr_rgb(s202_p))
        y303 = rec709_luminance(_read_exr_rgb(s303_p))
        on28_rgb = _read_exr_rgb(sb_on)
        off28_rgb = _read_exr_rgb(sb_off)
        if not (np.all(np.isfinite(on28_rgb)) and np.all(np.isfinite(off28_rgb))):
            report["sigma_mc_pair"] = None
            seq_rep = {"ok": False, "reason": "Non-finite pixel in frame28_shadow_bypass_{on,off}.exr"}
        else:
            on28_y = rec709_luminance(on28_rgb)
            off28_y = rec709_luminance(off28_rgb)
            ref_scale = max(1e-9, float(np.percentile(on28_y, 95)))
            sunlit_pool_mask = (on28_y - off28_y) > (0.12 * ref_scale)
            min_coverage = int(math.ceil(0.05 * on28_y.size))
            sunlit_px = int(np.sum(sunlit_pool_mask))
            if sunlit_px < min_coverage:
                report["sigma_mc_pair"] = None
                seq_rep = {
                    "ok": False,
                    "reason": f"Derived sunlit pool mask coverage too small ({sunlit_px} px < {min_coverage} px = 5%)",
                    "sunlit_mask_pixels": sunlit_px,
                }
            else:
                sigma_mc_sunlit = compute_sigma_mc_pair(y101, y202, y303, roi_mask=sunlit_pool_mask)
                report["sigma_mc_pair"] = sigma_mc_sunlit
                frames = [_read_exr_rgb(out_dir / name) for name in expected_seq_names]
                on_mean = float(np.mean(on28_y[sunlit_pool_mask]))
                off_mean = float(np.mean(off28_y[sunlit_pool_mask]))
                seq_rep = analyze_sequence_frames(
                    frames,
                    expected_count=expected_frames,
                    sigma_mc_sunlit=sigma_mc_sunlit,
                    sunlit_mask=sunlit_pool_mask,
                    shadow_bypass_on_mean=on_mean,
                    shadow_bypass_off_mean=off_mean,
                )
                seq_rep["sunlit_mask_pixels"] = sunlit_px
                box_mask = _roi_box_to_mask(y101.shape, roi_box)
                box_means = [float(np.mean(rec709_luminance(f)[box_mask])) for f in frames]
                seq_rep["pool_roi_box_max_step"] = max(
                    abs(box_means[i + 1] - box_means[i]) for i in range(len(box_means) - 1)
                )
    report["sequence"] = seq_rep
    checks.append(bool(seq_rep.get("ok")))

    # 9. Proof video & exact contiguous AgX PNG filenames.
    mp4_path = out_dir / "stage3_pool_56f.mp4"
    expected_png_names = [f"frame_{i:04d}.png" for i in range(1, expected_frames + 1)]
    actual_png_names = sorted(p.name for p in out_dir.glob("frame_*.png"))
    mp4_bytes = mp4_path.stat().st_size if mp4_path.is_file() else 0
    pv_ok = mp4_bytes > 10_240 and actual_png_names == expected_png_names
    report["proof_video"] = {
        "ok": pv_ok,
        "mp4_bytes": mp4_bytes,
        "png_count": len(actual_png_names),
        "expected_png_count": expected_frames,
        "png_contiguous": actual_png_names == expected_png_names,
    }
    checks.append(pv_ok)

    # 10. Optional or required LuxCore calibration reference.
    lux_params_p = out_dir / "luxcore_calibration_params.json"
    if require_luxcore or lux_params_p.is_file():
        lux_ref_p = out_dir / "luxcore_calibration_ref.exr"
        if not lux_params_p.is_file():
            report["luxcore_calibration"] = {
                "ok": False,
                "reason": "Missing luxcore_calibration_params.json (require_luxcore=True)",
            }
        else:
            lux_params = json.loads(lux_params_p.read_text(encoding="utf-8"))
            is_dict = isinstance(lux_params, dict)
            rc_val = lux_params.get("returncode") if is_dict else None
            act_val = lux_params.get("active_processes_after") if is_dict else None
            rc_ok = (not isinstance(rc_val, bool)) and isinstance(rc_val, int) and rc_val == 0
            act_ok = (not isinstance(act_val, bool)) and isinstance(act_val, int) and act_val == 0
            timed_out_val = lux_params.get("timed_out") if is_dict else None
            unchanged_val = lux_params.get("source_profile_unchanged") if is_dict else None
            params_ok = is_dict and rc_ok and act_ok and (timed_out_val is False) and (unchanged_val is True)
            if not params_ok:
                summary = {
                    "returncode": rc_val if isinstance(rc_val, (int, bool)) else None,
                    "timed_out": timed_out_val if isinstance(timed_out_val, bool) else None,
                    "source_profile_unchanged": unchanged_val if isinstance(unchanged_val, bool) else None,
                    "active_processes_after": act_val if isinstance(act_val, (int, bool)) else None,
                }
                report["luxcore_calibration"] = {
                    "ok": False,
                    "reason": f"Invalid LuxCore calibration status in params JSON: {summary}",
                }
            elif lux_ref_p.is_file():
                lux_runtime_p = out_dir / "luxcore_calib_runtime.json"
                runtime_present = lux_runtime_p.is_file()
                runtime_ok = True
                runtime_reason = None
                if not runtime_present:
                    if require_luxcore:
                        runtime_ok = False
                        runtime_reason = "Missing luxcore_calib_runtime.json (require_luxcore=True)"
                else:
                    try:
                        rt = json.loads(lux_runtime_p.read_text(encoding="utf-8"))
                    except (OSError, ValueError) as exc:
                        runtime_ok = False
                        runtime_reason = f"Invalid luxcore_calib_runtime.json ({type(exc).__name__})"
                        rt = None
                    if runtime_ok:
                        if not isinstance(rt, dict):
                            runtime_ok = False
                            runtime_reason = "LuxCore calibration runtime JSON must be an object."
                        else:
                            bad_fields: list[str] = []
                            if rt.get("device") != "OCL":
                                bad_fields.append("device")
                            if rt.get("use_native_cpu") is not True:
                                bad_fields.append("use_native_cpu")
                            if rt.get("hybridbackforward_enable") is not True:
                                bad_fields.append("hybridbackforward_enable")
                            part_val = rt.get("hybridbackforward_lightpartition_opencl")
                            part_ok = (
                                isinstance(part_val, (int, float))
                                and not isinstance(part_val, bool)
                                and part_val == 100.0
                            )
                            if not part_ok:
                                bad_fields.append("hybridbackforward_lightpartition_opencl")
                            if rt.get("pass_used") != "DENOISED":
                                bad_fields.append("pass_used")
                            if bad_fields:
                                runtime_ok = False
                                runtime_reason = f"LuxCore calibration runtime mismatch on fields: {bad_fields}"
                lux_rgb = _read_exr_rgb(lux_ref_p)
                lux_y = rec709_luminance(lux_rgb)
                pixels_ok = bool(np.all(np.isfinite(lux_rgb)) and float(np.mean(lux_y)) > 0.0)
                lux_ok = pixels_ok and runtime_ok
                report["luxcore_calibration"] = {
                    "ok": lux_ok,
                    "mean_luma": float(np.mean(lux_y)),
                    "max_luma": float(np.max(lux_y)),
                    "runtime_verified": bool(runtime_present and runtime_ok),
                }
                if runtime_reason:
                    report["luxcore_calibration"]["reason"] = runtime_reason
            else:
                report["luxcore_calibration"] = {
                    "ok": False,
                    "reason": "Missing luxcore_calibration_ref.exr",
                }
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
        except OSError:
            pass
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
