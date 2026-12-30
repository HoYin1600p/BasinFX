"""Cohesive Cycles device report parsing and Stage 3 per-gate checks."""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class GateCallbacks:
    """Callables passed from stage3_analyze to avoid circular imports."""

    read_exr_rgb: Callable[[Path], np.ndarray]
    rec709_luminance: Callable[[np.ndarray], np.ndarray]
    compute_sigma_mc_pair: Callable[..., float]
    analyze_gobo_contrast_transfer: Callable[..., dict[str, Any]]
    analyze_asymmetric_l_marker: Callable[[np.ndarray, np.ndarray], dict[str, Any]]
    analyze_hdr_linearity: Callable[[Sequence[float], Sequence[float]], dict[str, Any]]
    analyze_sequence_frames: Callable[..., dict[str, Any]]
    analyze_projection_checks: Callable[..., dict[str, Any]]
    erode_mask_margin: Callable[..., np.ndarray]
    sample_vertical_x_strips: Callable[..., list[tuple[float, float, float]]]
    roi_box_to_mask: Callable[[tuple[int, int], Sequence[float]], np.ndarray]
    analyze_oblique_shift: Callable[..., dict[str, Any]]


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


def _is_valid_int(val: Any) -> bool:
    return (not isinstance(val, bool)) and isinstance(val, int)


def _extract_cycles_block_metrics(
    lines: Sequence[str],
    start_i: int,
    end_i: int,
    pt_on_re: re.Pattern[str],
    den_on_re: re.Pattern[str],
    wall_re: re.Pattern[str],
) -> tuple[list[str], list[str], float | None, float | None]:
    """Extract device lists and wall/avg timings from one Cycles report block."""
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

    return pt_devices, den_devices, wall_s, avg_s


def _evaluate_cycles_block(
    b_idx: int,
    pt_devices: list[str],
    den_devices: list[str],
    wall_s: float | None,
    avg_s: float | None,
) -> tuple[dict[str, Any], bool, bool, bool, list[str]]:
    """Validate one parsed Cycles report block against single-GPU OptiX rules."""
    reasons: list[str] = []
    block_cpu = any(_is_cpu_device_label(d) for d in (*pt_devices, *den_devices))
    if block_cpu:
        reasons.append(f"block {b_idx}: CPU worker detected")

    # Require strictly one single-device RTX 5080 OptiX 'Path tracing on:' line per block.
    pt_ok = (
        len(pt_devices) == 1
        and _is_rtx5080_optix_label(pt_devices[0])
        and ("+" not in pt_devices[0])
        and ("," not in pt_devices[0])
        and ("MULTI" not in pt_devices[0].upper())
    )
    if not pt_ok:
        reasons.append(f"block {b_idx}: invalid Path tracing on device(s): {pt_devices!r}")

    # If denoising line is present, verify it is also not CPU / hybrid.
    den_ok = all(
        _is_rtx5080_optix_label(d) and ("+" not in d) and ("," not in d)
        for d in den_devices
    )
    if den_devices and not den_ok:
        reasons.append(f"block {b_idx}: non-RTX5080-OptiX denoising device(s): {den_devices!r}")

    wall_ok = wall_s is not None and math.isfinite(wall_s) and wall_s > 0.0
    if not wall_ok:
        reasons.append(
            f"block {b_idx}: missing or non-positive Path Tracing wall time ({wall_s!r})"
        )

    optix_ok = pt_ok and ((not den_devices) or den_ok)
    block_dict = {
        "path_tracing_on": pt_devices,
        "denoising_on": den_devices,
        "wall_seconds": wall_s,
        "avg_seconds": avg_s,
        "ok": (not block_cpu) and pt_ok and den_ok and wall_ok,
    }
    return block_dict, block_cpu, optix_ok, wall_ok, reasons


def parse_cycles_device_report(log_text: str) -> dict[str, Any]:
    """Parse Blender 5.2.2 Cycles ``--cycles-print-stats`` path-tracing reports strictly.

    Fail-closed: requires >= 1 ``Full path tracing report:`` block, EVERY
    ``Path tracing on:`` line matching a single RTX 5080 OptiX device, zero CPU
    workers in ``Path tracing on:`` or ``Denoising on:``, and positive
    ``Path Tracing`` wall time (> 0.0 s) in every block.
    """
    lines = (log_text or "").splitlines()
    block_starts = [idx for idx, raw in enumerate(lines) if "Full path tracing report:" in raw]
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
        pt_devices, den_devices, wall_s, avg_s = _extract_cycles_block_metrics(
            lines, start_i, end_i, pt_on_re, den_on_re, wall_re
        )
        block_dict, block_cpu, optix_ok, wall_ok, reasons = _evaluate_cycles_block(
            b_idx, pt_devices, den_devices, wall_s, avg_s
        )
        any_cpu = any_cpu or block_cpu
        all_optix = all_optix and optix_ok
        all_positive_wall = all_positive_wall and wall_ok
        failure_reasons.extend(reasons)
        blocks.append(block_dict)

    ok = (not any_cpu) and all_optix and all_positive_wall
    return {
        "ok": ok,
        "reason": "OK" if ok else "; ".join(failure_reasons),
        "block_count": len(blocks),
        "blocks": blocks,
        "has_cpu": any_cpu,
        "has_rtx5080_optix": all_optix and all_positive_wall,
    }


def check_cycles_device(
    out_dir: Path,
    meta: Mapping[str, Any],
    meta_ok: bool,
    *,
    log_path: Path | None,
    raw_log_text: str | None,
) -> dict[str, Any]:
    """Validate Cycles OptiX report count and device constraints."""
    log_file = log_path or (out_dir / "blender_stage3.log")
    exp_blocks = meta.get("expected_cycles_reports") if meta_ok else None
    exp_blocks_valid = _is_valid_int(exp_blocks) and exp_blocks > 0
    if raw_log_text is None and not log_file.is_file():
        return {"ok": False, "reason": f"Missing log file: {log_file.name}"}
    if not exp_blocks_valid:
        return {
            "ok": False,
            "reason": f"Missing or invalid expected_cycles_reports in stage3_scene_meta.json ({exp_blocks!r})",
        }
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
    return cycles_rep


def check_gobo_projection(out_dir: Path, ops: GateCallbacks) -> dict[str, Any]:
    """Check flat-water parity and paired coping-shaded ROI gate (GOBO_PLUS_ABSORPTION)."""
    paths = (
        out_dir / "flat_parity_gobo.exr",
        out_dir / "flat_parity_sun.exr",
        out_dir / "paired_sun_mask_ref.exr",
        out_dir / "paired_caustic_on.exr",
        out_dir / "paired_caustic_off.exr",
        out_dir / "paired_seed202.exr",
        out_dir / "paired_seed303.exr",
    )
    if not all(p.is_file() for p in paths):
        return {"ok": False, "reason": "Missing flat_parity or paired ROI EXR files"}
    fp_gobo_p, fp_sun_p, p_ref_p, p_on_p, p_off_p, p_202_p, p_303_p = paths
    g_mean = float(np.mean(ops.rec709_luminance(ops.read_exr_rgb(fp_gobo_p))))
    s_mean = float(np.mean(ops.rec709_luminance(ops.read_exr_rgb(fp_sun_p))))
    parity_ratio = g_mean / max(1e-12, s_mean)
    ref_y = ops.rec709_luminance(ops.read_exr_rgb(p_ref_p))
    ref_max = float(np.max(ref_y))
    shaded_mask = ops.erode_mask_margin(ref_y < 0.15 * ref_max, margin_px=4)
    sunlit_mask = ops.erode_mask_margin(ref_y > 0.65 * ref_max, margin_px=4)
    if not (np.any(shaded_mask) and np.any(sunlit_mask)):
        return {"ok": False, "reason": "Empty eroded shaded or sunlit mask"}
    y_on = ops.rec709_luminance(ops.read_exr_rgb(p_on_p))
    y_off = ops.rec709_luminance(ops.read_exr_rgb(p_off_p))
    y_202 = ops.rec709_luminance(ops.read_exr_rgb(p_202_p))
    y_303 = ops.rec709_luminance(ops.read_exr_rgb(p_303_p))
    sig_sh = ops.compute_sigma_mc_pair(y_on, y_202, y_303, roi_mask=shaded_mask)
    sig_su = ops.compute_sigma_mc_pair(y_on, y_202, y_303, roi_mask=sunlit_mask)
    diff_sh = math.sqrt(float(np.mean((y_on[shaded_mask] - y_off[shaded_mask]) ** 2)))
    diff_su = math.sqrt(float(np.mean((y_on[sunlit_mask] - y_off[sunlit_mask]) ** 2)))
    rep = ops.analyze_projection_checks(
        "GOBO_PLUS_ABSORPTION",
        flat_parity_ratio=parity_ratio,
        shaded_diff_rms=diff_sh,
        sunlit_diff_rms=diff_su,
        sigma_mc_shaded=sig_sh,
        sigma_mc_sunlit=sig_su,
    )
    rep["flat_parity_ratio"] = parity_ratio
    rep["shaded_pixels"] = int(np.sum(shaded_mask))
    rep["sunlit_pixels"] = int(np.sum(sunlit_mask))
    return rep


def check_shader_projection(
    out_dir: Path,
    meta: Mapping[str, Any],
    hdr_linearity: Mapping[str, Any],
    ops: GateCallbacks,
) -> dict[str, Any]:
    """Check SHADER_PROJECTION parity, L-marker, Beer-Lambert, and oblique shift."""
    lm_exp_p = out_dir / "l_marker_expected.exr"
    paths = (
        out_dir / "shader_proj_beach.exr",
        out_dir / "shader_proj_dry_ref.exr",
        out_dir / "shader_proj_parity_rig.exr",
        out_dir / "shader_proj_parity_sun.exr",
        out_dir / "shader_proj_lmarker_rendered.exr",
        lm_exp_p,
    )
    if not all(p.is_file() for p in paths):
        return {
            "ok": False,
            "reason": "Missing shader_proj_{beach,dry_ref,parity_rig,parity_sun,lmarker_rendered}.exr or l_marker_expected.exr",
        }
    sp_beach_p, sp_ref_p, sp_par_rig_p, sp_par_sun_p, sp_lm_p, _ = paths
    sp_rig_mean = float(np.mean(ops.rec709_luminance(ops.read_exr_rgb(sp_par_rig_p))))
    sp_sun_mean = float(np.mean(ops.rec709_luminance(ops.read_exr_rgb(sp_par_sun_p))))
    sp_parity_ratio = sp_rig_mean / max(1e-12, sp_sun_mean)

    sp_lm_rep = ops.analyze_asymmetric_l_marker(
        ops.rec709_luminance(ops.read_exr_rgb(sp_lm_p)),
        ops.rec709_luminance(ops.read_exr_rgb(lm_exp_p)),
    )

    beach_strips = ops.sample_vertical_x_strips(ops.read_exr_rgb(sp_beach_p), num_strips=4, inner_margin_frac=0.20)
    ref_strips = ops.sample_vertical_x_strips(ops.read_exr_rgb(sp_ref_p), num_strips=4, inner_margin_frac=0.20)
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
    max_bl_err = max(
        abs(ratios[d_idx][ch] - math.exp(-density * float(sigma_rgb[ch]) * float(depth_m)))
        for d_idx, depth_m in enumerate(bl_cfg["depths_m"])
        for ch in range(3)
    )
    bl_quant_ok = max_bl_err <= 0.02

    sp_rep = ops.analyze_projection_checks(
        "SHADER_PROJECTION",
        flat_parity_ratio=sp_parity_ratio,
        beer_lambert_rgb_depths=ratios,
        dry_beach_value=dry_ratio,
        hdr_linearity=hdr_linearity,
    )
    sp_obl_p = out_dir / "shader_proj_oblique_shallow.exr"
    obl_shift = meta.get("oblique_expected_shift_px")
    if sp_obl_p.is_file() and isinstance(obl_shift, (list, tuple)) and len(obl_shift) == 2:
        obl_rep = ops.analyze_oblique_shift(
            ops.rec709_luminance(ops.read_exr_rgb(sp_obl_p)),
            ops.rec709_luminance(ops.read_exr_rgb(lm_exp_p)),
            obl_shift,
            min_corr=0.90,
        )
    else:
        obl_rep = {
            "ok": False,
            "reason": "Missing shader_proj_oblique_shallow.exr or oblique_expected_shift_px in meta",
        }
    sp_rep["flat_parity_ratio"] = sp_parity_ratio
    sp_rep["l_marker"] = sp_lm_rep
    sp_rep["dry_ratio"] = dry_ratio
    sp_rep["depth_ratios_rgb"] = ratios
    sp_rep["beer_lambert_max_err"] = max_bl_err
    sp_rep["beer_lambert_quant_ok"] = bl_quant_ok
    sp_rep["oblique_shift"] = obl_rep
    sp_rep["ok"] = bool(sp_rep["ok"] and sp_lm_rep["ok"] and bl_quant_ok and obl_rep["ok"])
    return sp_rep


def check_sequence_and_noise(
    out_dir: Path,
    meta: Mapping[str, Any],
    expected_frames: int,
    ops: GateCallbacks,
) -> tuple[dict[str, Any], float | None]:
    """Check 56-frame sequence, 3-seed noise, and shadow-bypass A/B gate."""
    roi_box = meta.get("pool_roi_box", [0.32, 0.68, 0.22, 0.60])
    s101_p = out_dir / "frame1_seed101.exr"
    s202_p = out_dir / "frame1_seed202.exr"
    s303_p = out_dir / "frame1_seed303.exr"
    sb_on = out_dir / "frame28_shadow_bypass_on.exr"
    sb_off = out_dir / "frame28_shadow_bypass_off.exr"
    expected_seq_names = [f"linear_raw_{i:04d}.exr" for i in range(1, expected_frames + 1)]
    actual_seq_names = sorted(p.name for p in out_dir.glob("linear_raw_*.exr"))

    if not all(p.is_file() for p in (s101_p, s202_p, s303_p)):
        return {"ok": False, "reason": "Missing required frame1_seed{101,202,303}.exr"}, None
    if not (sb_on.is_file() and sb_off.is_file()):
        return {"ok": False, "reason": "Missing required frame28_shadow_bypass_{on,off}.exr"}, None
    if actual_seq_names != expected_seq_names:
        return {
            "ok": False,
            "reason": (
                f"Sequence filenames mismatch: got {len(actual_seq_names)} files, "
                f"expected {expected_frames} contiguous linear_raw_0001..{expected_frames:04d}.exr"
            ),
        }, None

    on28_rgb = ops.read_exr_rgb(sb_on)
    off28_rgb = ops.read_exr_rgb(sb_off)
    if not (np.all(np.isfinite(on28_rgb)) and np.all(np.isfinite(off28_rgb))):
        return {"ok": False, "reason": "Non-finite pixel in frame28_shadow_bypass_{on,off}.exr"}, None

    on28_y = ops.rec709_luminance(on28_rgb)
    off28_y = ops.rec709_luminance(off28_rgb)
    ref_scale = max(1e-9, float(np.percentile(on28_y, 95)))
    sunlit_pool_mask = (on28_y - off28_y) > (0.12 * ref_scale)
    min_coverage = int(math.ceil(0.05 * on28_y.size))
    sunlit_px = int(np.sum(sunlit_pool_mask))
    if sunlit_px < min_coverage:
        return {
            "ok": False,
            "reason": f"Derived sunlit pool mask coverage too small ({sunlit_px} px < {min_coverage} px = 5%)",
            "sunlit_mask_pixels": sunlit_px,
        }, None

    y101 = ops.rec709_luminance(ops.read_exr_rgb(s101_p))
    y202 = ops.rec709_luminance(ops.read_exr_rgb(s202_p))
    y303 = ops.rec709_luminance(ops.read_exr_rgb(s303_p))
    sigma_mc_sunlit = ops.compute_sigma_mc_pair(y101, y202, y303, roi_mask=sunlit_pool_mask)
    frames = [ops.read_exr_rgb(out_dir / name) for name in expected_seq_names]
    seq_rep = ops.analyze_sequence_frames(
        frames,
        expected_count=expected_frames,
        sigma_mc_sunlit=sigma_mc_sunlit,
        sunlit_mask=sunlit_pool_mask,
        shadow_bypass_on_mean=float(np.mean(on28_y[sunlit_pool_mask])),
        shadow_bypass_off_mean=float(np.mean(off28_y[sunlit_pool_mask])),
    )
    seq_rep["sunlit_mask_pixels"] = sunlit_px
    box_mask = ops.roi_box_to_mask(y101.shape, roi_box)
    box_means = [float(np.mean(ops.rec709_luminance(f)[box_mask])) for f in frames]
    seq_rep["pool_roi_box_max_step"] = max(
        abs(box_means[i + 1] - box_means[i]) for i in range(len(box_means) - 1)
    )
    return seq_rep, sigma_mc_sunlit


def _validate_luxcore_runtime(
    lux_runtime_p: Path,
    require_luxcore: bool,
) -> tuple[bool, bool, str | None]:
    """Validate optional/required luxcore_calib_runtime.json metadata."""
    if not lux_runtime_p.is_file():
        if require_luxcore:
            return False, False, "Missing luxcore_calib_runtime.json (require_luxcore=True)"
        return False, True, None
    try:
        rt = json.loads(lux_runtime_p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return True, False, f"Invalid luxcore_calib_runtime.json ({type(exc).__name__})"
    if not isinstance(rt, dict):
        return True, False, "LuxCore calibration runtime JSON must be an object."
    part_val = rt.get("hybridbackforward_lightpartition_opencl")
    part_ok = isinstance(part_val, (int, float)) and (not isinstance(part_val, bool)) and part_val == 100.0
    checks = (
        ("device", rt.get("device") == "OCL"),
        ("use_native_cpu", rt.get("use_native_cpu") is True),
        ("hybridbackforward_enable", rt.get("hybridbackforward_enable") is True),
        ("hybridbackforward_lightpartition_opencl", part_ok),
        ("pass_used", rt.get("pass_used") == "DENOISED"),
    )
    bad_fields = [name for name, ok in checks if not ok]
    if bad_fields:
        return True, False, f"LuxCore calibration runtime mismatch on fields: {bad_fields}"
    return True, True, None


def check_luxcore_calibration(
    out_dir: Path,
    require_luxcore: bool,
    ops: GateCallbacks,
) -> dict[str, Any]:
    """Validate optional or required LuxCore calibration artifacts."""
    lux_params_p = out_dir / "luxcore_calibration_params.json"
    lux_ref_p = out_dir / "luxcore_calibration_ref.exr"
    if not lux_params_p.is_file():
        return {
            "ok": False,
            "reason": "Missing luxcore_calibration_params.json (require_luxcore=True)",
        }
    lux_params = json.loads(lux_params_p.read_text(encoding="utf-8"))
    is_dict = isinstance(lux_params, dict)
    rc_val = lux_params.get("returncode") if is_dict else None
    act_val = lux_params.get("active_processes_after") if is_dict else None
    timed_out_val = lux_params.get("timed_out") if is_dict else None
    unchanged_val = lux_params.get("source_profile_unchanged") if is_dict else None
    params_ok = (
        is_dict
        and _is_valid_int(rc_val)
        and rc_val == 0
        and _is_valid_int(act_val)
        and act_val == 0
        and timed_out_val is False
        and unchanged_val is True
    )
    if not params_ok:
        fields = (
            ("returncode", (int, bool)),
            ("timed_out", bool),
            ("source_profile_unchanged", bool),
            ("active_processes_after", (int, bool)),
        )
        summary = {
            key: (val if isinstance(val := (lux_params.get(key) if is_dict else None), types) else None)
            for key, types in fields
        }
        return {
            "ok": False,
            "reason": f"Invalid LuxCore calibration status in params JSON: {summary}",
        }
    if not lux_ref_p.is_file():
        return {"ok": False, "reason": "Missing luxcore_calibration_ref.exr"}
    runtime_present, runtime_ok, runtime_reason = _validate_luxcore_runtime(
        out_dir / "luxcore_calib_runtime.json", require_luxcore
    )
    lux_rgb = ops.read_exr_rgb(lux_ref_p)
    lux_y = ops.rec709_luminance(lux_rgb)
    pixels_ok = bool(np.all(np.isfinite(lux_rgb)) and float(np.mean(lux_y)) > 0.0)
    entry: dict[str, Any] = {
        "ok": pixels_ok and runtime_ok,
        "mean_luma": float(np.mean(lux_y)),
        "max_luma": float(np.max(lux_y)),
        "runtime_verified": bool(runtime_present and runtime_ok),
    }
    if runtime_reason:
        entry["reason"] = runtime_reason
    return entry


__all__ = [
    "GateCallbacks",
    "_is_cpu_device_label",
    "_is_rtx5080_optix_label",
    "_strip_blender_log_prefix",
    "check_cycles_device",
    "check_gobo_projection",
    "check_luxcore_calibration",
    "check_sequence_and_noise",
    "check_shader_projection",
    "parse_cycles_device_report",
]
