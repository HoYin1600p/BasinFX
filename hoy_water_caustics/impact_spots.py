"""Pure-Python impact spot parsing, ballistic fountain arc solvers, and landing clustering."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass

from ._manifest import loads_strict_json


@dataclass(frozen=True)
class ImpactSpot:
    """World-space XY landing point with positive relative strength weight."""

    x: float
    y: float
    weight: float = 1.0


def _validate_finite_number(value, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite JSON number (not bool or string).")
    fv = float(value)
    if not math.isfinite(fv):
        raise ValueError(f"{label} must be finite, got {value!r}.")
    return fv


def validate_impact_spot(x, y, weight=1.0, *, label: str = "impact_spot") -> ImpactSpot:
    """Validate finite XY coordinates and positive weight for an ImpactSpot."""
    xf = _validate_finite_number(x, label=f"{label}.x")
    yf = _validate_finite_number(y, label=f"{label}.y")
    wf = _validate_finite_number(weight, label=f"{label}.weight")
    if wf <= 0.0:
        raise ValueError(f"{label}.weight must be > 0, got {wf}.")
    return ImpactSpot(x=xf, y=yf, weight=wf)


def parse_impact_spots_json(raw: str) -> tuple[ImpactSpot, ...]:
    """Parse strict JSON list of [x, y], [x, y, weight], or {'x', 'y', 'weight'} entries."""
    text = str(raw).strip()
    if not text:
        return ()
    data = loads_strict_json(text)
    if not isinstance(data, list):
        raise ValueError("impact_spots_json must be a JSON array.")
    spots: list[ImpactSpot] = []
    for idx, item in enumerate(data):
        label = f"impact_spots_json[{idx}]"
        if isinstance(item, dict):
            if "x" not in item or "y" not in item:
                raise ValueError(f"{label} object must include 'x' and 'y'.")
            w = item["weight"] if "weight" in item else 1.0
            spots.append(validate_impact_spot(item["x"], item["y"], w, label=label))
        elif isinstance(item, list):
            if len(item) not in (2, 3):
                raise ValueError(f"{label} must be [x, y] or [x, y, weight].")
            w = item[2] if len(item) == 3 else 1.0
            spots.append(validate_impact_spot(item[0], item[1], w, label=label))
        else:
            raise ValueError(f"{label} must be a [x, y] / [x, y, weight] array or object.")
    return tuple(spots)


def format_impact_spots_json(spots: Sequence[ImpactSpot]) -> str:
    """Serialize impact spots compactly as [[x, y, weight], ...], preserving positive tiny weights."""
    payload = []
    for s in spots:
        rw = round(float(s.weight), 4)
        w_out = rw if rw > 0.0 else float(s.weight)
        payload.append([round(float(s.x), 4), round(float(s.y), 4), w_out])
    return json.dumps(payload, separators=(",", ":"))


def solve_arc_length_u_cut(
    r0: float,
    vr: float,
    z0: float,
    vz0: float,
    t_hit_zero: float,
    target_frac: float,
    steps: int = 200,
    *,
    gravity: float = 9.81,
    t_start: float = 0.0,
) -> tuple[float, float]:
    """Solve for time fraction u_cut where cumulative above-water arc length equals target_frac * total_length."""
    n = max(16, int(steps))
    g = float(gravity)
    t_end = float(t_hit_zero)
    t0 = max(0.0, min(t_end, float(t_start)))
    t_span = max(1e-9, t_end - t0)
    cum = [0.0]
    prev_r = float(r0) + float(vr) * t0
    prev_z = float(z0) + float(vz0) * t0 - 0.5 * g * t0 * t0
    for i in range(1, n + 1):
        t = t0 + (i / n) * t_span
        r = float(r0) + float(vr) * t
        z = float(z0) + float(vz0) * t - 0.5 * g * t * t
        cum.append(cum[-1] + math.hypot(r - prev_r, z - prev_z))
        prev_r, prev_z = r, z
    total_len = cum[-1]
    target_s = max(0.0, min(1.0, float(target_frac))) * total_len
    for i in range(1, n + 1):
        if cum[i] >= target_s:
            ds = max(1e-9, cum[i] - cum[i - 1])
            alpha = (target_s - cum[i - 1]) / ds
            frac_span = ((i - 1) + alpha) / n
            t_cut = t0 + frac_span * t_span
            return t_cut / max(1e-9, t_end), total_len
    t_cut = t0 + max(0.0, min(1.0, float(target_frac))) * t_span
    return t_cut / max(1e-9, t_end), total_len


def _ballistic_crossing_time(z0: float, vz0: float, z_target: float, g: float, *, falling: bool) -> float:
    disc = vz0 * vz0 + 2.0 * g * (z0 - z_target)
    if disc < 0.0:
        raise ValueError(
            f"Ballistic arc peak does not reach z={z_target:.3f} m (z0={z0:.3f}, vz0={vz0:.3f})."
        )
    root = math.sqrt(disc)
    t_cross = (vz0 + root) / g if falling else (vz0 - root) / g
    if falling and t_cross <= 0.0:
        raise ValueError(
            f"Ballistic arc crossing time must be positive (got {t_cross:.4f}s for z_target={z_target:.3f})."
        )
    return t_cross if falling else max(0.0, t_cross)


def _rising_crossing_time(z0: float, vz0: float, z_target: float, g: float) -> float:
    """Return non-negative rising-branch time when z0 + vz0*t - 0.5*g*t^2 crosses z_target upward."""
    return _ballistic_crossing_time(z0, vz0, z_target, g, falling=False)


def _falling_crossing_time(z0: float, vz0: float, z_target: float, g: float) -> float:
    """Return positive falling-branch time when z0 + vz0*t - 0.5*g*t^2 crosses z_target."""
    return _ballistic_crossing_time(z0, vz0, z_target, g, falling=True)


def compute_fountain_arc_specs(
    *,
    origin_xy: tuple[float, float] = (0.0, 0.0),
    water_z: float = 0.0,
    nozzle_z_offset: float = 0.22,
    nozzle_radius_m: float = 0.115,
    jet_count: int = 8,
    peak_height_m: float = 1.15,
    peak_variation_m: float = 0.10,
    landing_radius_m: float = 0.96,
    landing_variation_m: float = 0.10,
    breakup_arc_fraction: float = 0.56,
    breakup_variation: float = 0.03,
    pierce_depth_m: float = 0.42,
    droplets_per_arc: int = 260,
    include_center_geyser: bool = True,
    center_geyser_height_m: float = 1.42,
    center_crown_rays: int = 10,
    center_crown_droplets: int = 48,
    gravity: float = 9.81,
) -> dict:
    """Compute exact ballistic fountain arcs, breakup droplet specs, core parameters, and landing ImpactSpots."""
    n_jets = max(1, int(jet_count))
    g = float(gravity)
    if g <= 0.0:
        raise ValueError(f"gravity must be > 0, got {gravity}.")
    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    wz = float(water_z)
    z0 = wz + float(nozzle_z_offset)
    # Pierce depth always sits below BOTH water_z and any submerged nozzle z0.
    z_end = min(wz, z0) - max(0.05, float(pierce_depth_m))
    r0 = max(0.0, float(nozzle_radius_m))

    arcs: list[dict] = []
    breakup_specs: list[dict] = []
    impact_spots: list[ImpactSpot] = []

    for idx in range(n_jets):
        ang_deg = idx * (360.0 / n_jets)
        ang = math.radians(ang_deg)
        ca, sa = math.cos(ang), math.sin(ang)
        phase = math.sin(idx * 2.39996 + 0.7)
        phase2 = math.cos(idx * 1.73205 + 0.3)
        z_peak = wz + max(0.05, float(nozzle_z_offset) + 0.05, float(peak_height_m) + float(peak_variation_m) * phase)
        if z_peak <= max(wz, z0):
            raise ValueError(f"Arc peak height ({z_peak:.3f}) must exceed both water_z ({wz:.3f}) and nozzle ({z0:.3f}).")
        r_land = max(r0 + 0.05, float(landing_radius_m) + float(landing_variation_m) * phase2)
        target_arc_frac = max(
            0.20,
            min(0.95, float(breakup_arc_fraction) + float(breakup_variation) * math.sin(idx * 1.9 + 0.4)),
        )

        vz0 = math.sqrt(2.0 * g * (z_peak - z0))
        t_hit_zero = _falling_crossing_time(z0, vz0, wz, g)
        t_start_above = _rising_crossing_time(z0, vz0, wz, g) if z0 < wz else 0.0
        vr = (r_land - r0) / max(1e-6, t_hit_zero)
        t_total = _falling_crossing_time(z0, vz0, z_end, g)
        u_cut_above, full_arc_len_above = solve_arc_length_u_cut(
            r0, vr, z0, vz0, t_hit_zero, target_arc_frac, gravity=g, t_start=t_start_above
        )
        u_cut = u_cut_above * (t_hit_zero / max(1e-6, t_total))

        arcs.append(
            {
                "ox": ox,
                "oy": oy,
                "ca": ca,
                "sa": sa,
                "r0": r0,
                "vr": vr,
                "z0": z0,
                "vz0": vz0,
                "t_hit_zero": t_hit_zero,
                "t_total": t_total,
                "u_cut": u_cut,
                "full_arc_len_above": full_arc_len_above,
                "target_arc_frac": target_arc_frac,
            }
        )
        impact_spots.append(ImpactSpot(x=ox + r_land * ca, y=oy + r_land * sa, weight=1.0))
        breakup_specs.append(
            {
                "ox": ox,
                "oy": oy,
                "r0": r0,
                "vr": vr,
                "z0": z0,
                "vz0": vz0,
                "t_total": t_total,
                "ca": ca,
                "sa": sa,
                "u_start": max(0.0, u_cut - 0.015 * (t_hit_zero / max(1e-6, t_total))),
                "count": max(1, int(droplets_per_arc)),
            }
        )

    core_info: dict | None = None
    if include_center_geyser:
        z0_core = z0 + 0.02
        z_peak_core = wz + max(0.12, float(nozzle_z_offset) + 0.12, float(center_geyser_height_m))
        if z_peak_core <= max(wz, z0_core):
            raise ValueError(
                f"Center geyser peak ({z_peak_core:.3f}) must exceed both water_z ({wz:.3f}) and core nozzle ({z0_core:.3f})."
            )
        vz0_core = math.sqrt(2.0 * g * (z_peak_core - z0_core))
        t_hit_zero_core = _falling_crossing_time(z0_core, vz0_core, wz, g)
        t_tot_core = _falling_crossing_time(z0_core, vz0_core, z_end, g)
        n_rays = max(1, int(center_crown_rays))
        for idx in range(n_rays):
            ang = math.radians(idx * (360.0 / n_rays) + 18.0)
            ca, sa = math.cos(ang), math.sin(ang)
            vr_c = (0.34 + 0.07 * math.sin(idx * 1.7)) / max(1e-6, t_hit_zero_core)
            breakup_specs.append(
                {
                    "ox": ox,
                    "oy": oy,
                    "r0": 0.015,
                    "vr": vr_c,
                    "z0": z0_core,
                    "vz0": vz0_core,
                    "t_total": t_tot_core,
                    "ca": ca,
                    "sa": sa,
                    "u_start": 0.09,
                    "count": max(1, int(center_crown_droplets)),
                }
            )
        core_info = {
            "ox": ox,
            "oy": oy,
            "z0": z0_core,
            "z_peak": z_peak_core,
            "vz0": vz0_core,
            "t_hit_zero": t_hit_zero_core,
            "t_total": t_tot_core,
        }

    return {
        "arcs": arcs,
        "breakup_specs": breakup_specs,
        "impact_spots": impact_spots,
        "core": core_info,
    }


def cluster_secondary_landing_spots(
    points_xy: Sequence[tuple[float, float]],
    primary_spots: Sequence[ImpactSpot],
    *,
    origin_xy: tuple[float, float] = (0.0, 0.0),
    min_radius_m: float = 0.28,
    max_radius_m: float = 1.48,
    cell_size_m: float = 0.08,
    min_sep_m: float = 0.26,
    min_primary_dist_m: float = 0.18,
    min_cluster_pts: int = 20,
    max_spots: int = 8,
    weight: float = 0.50,
) -> list[ImpactSpot]:
    """Deterministically cluster surviving liquid impact points outside primary landing zones."""
    if max_spots <= 0 or not points_xy:
        return []
    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    cell = max(1e-3, float(cell_size_m))
    bins: dict[tuple[int, int], list[float]] = {}
    for px_raw, py_raw in points_xy:
        px, py = float(px_raw), float(py_raw)
        rxy = math.hypot(px - ox, py - oy)
        if rxy < float(min_radius_m) or rxy > float(max_radius_m):
            continue
        if any(math.hypot(px - ps.x, py - ps.y) <= float(min_primary_dist_m) for ps in primary_spots):
            continue
        key = (int(math.floor(px / cell)), int(math.floor(py / cell)))
        acc = bins.get(key)
        if acc is None:
            bins[key] = [px, py, 1.0]
        else:
            acc[0] += px
            acc[1] += py
            acc[2] += 1.0

    # Deterministic tie-breaking on cell coordinates after count.
    ranked = sorted(bins.items(), key=lambda kv: (-kv[1][2], kv[0][0], kv[0][1]))
    selected: list[ImpactSpot] = []
    for _key, (sx, sy, cnt) in ranked:
        if cnt < float(min_cluster_pts):
            break
        cx, cy = sx / cnt, sy / cnt
        if any(math.hypot(cx - s.x, cy - s.y) < float(min_sep_m) for s in selected):
            continue
        selected.append(ImpactSpot(x=cx, y=cy, weight=float(weight)))
        if len(selected) >= int(max_spots):
            break
    return selected
