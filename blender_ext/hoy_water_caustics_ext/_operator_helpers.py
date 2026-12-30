"""Cohesive non-operator helpers for BasinFX water caustics operators."""

import logging
import math
import shutil
import time
from pathlib import Path

import bpy

from . import _core_bridge
from . import shader_nodes

_log = logging.getLogger(__name__)

# Active modal bake sessions keyed by unique token string.
_ACTIVE_SESSIONS: dict[str, dict] = {}
_MIN_STEP_INTERVAL_S = 0.005


def _parse_seed_str(seed_str: str) -> int:
    text = str(seed_str).strip()
    if not text or not text.isascii() or not text.isdigit():
        raise ValueError("Seed must be a base-10 non-negative integer.")
    val = int(text, 10)
    if val < 0 or val > (1 << 63) - 1:
        raise ValueError("Seed must be in [0, 2^63 - 1].")
    return val


def _apply_scene_fps(scene, fps_val: float) -> None:
    fps = max(0.01, float(fps_val))
    fps_int = math.ceil(fps)
    scene.render.fps = fps_int
    scene.render.fps_base = float(fps_int) / fps


def _resolve_blend_path(raw_path: str, *, label: str) -> Path:
    text = str(raw_path).strip()
    if text.startswith("//") and not bpy.data.is_saved:
        raise ValueError(
            f"{label} uses a blend-relative path ('//'), but the .blend file is unsaved."
        )
    return Path(bpy.path.abspath(text))


def _resolve_custom_center_xy(props) -> tuple[float, float] | None:
    if not bool(props.use_custom_center_xy):
        return None
    vec = props.domain_center_xy
    cx = float(vec[0])
    cy = float(vec[1])
    if not (math.isfinite(cx) and math.isfinite(cy)):
        raise ValueError(f"domain_center_xy must contain finite floats (got {vec!r}).")
    return (cx, cy)


def _warn_if_bake_center_mismatch(
    operator,
    props,
    manifest: dict,
    cx: float,
    cy: float,
    *,
    water_obj=None,
    label: str = "Domain",
) -> bool:
    obj = water_obj if water_obj is not None else getattr(props, "water_object", None)
    if obj is None:
        return False
    bake_gen = obj.get("hoy_water_bake_gen_id")
    bake_cxy = obj.get("hoy_water_bake_center_xy")
    manifest_gen = str(manifest.get("generation_id", ""))
    if (
        not manifest_gen
        or bake_gen != manifest_gen
        or bake_cxy is None
        or len(bake_cxy) != 2
    ):
        return False
    try:
        bx, by = float(bake_cxy[0]), float(bake_cxy[1])
        cx_f, cy_f = float(cx), float(cy)
    except (TypeError, ValueError):
        return False
    if not (math.isfinite(bx) and math.isfinite(by) and math.isfinite(cx_f) and math.isfinite(cy_f)):
        return False
    if math.hypot(cx_f - bx, cy_f - by) > 1e-3:
        operator.report(
            {"WARNING"},
            f"{label} center ({cx_f:.3f}, {cy_f:.3f}) differs from bake center "
            f"({bx:.3f}, {by:.3f}) for generation {manifest_gen[:8]}.",
        )
        return True
    return False


def _resolve_caustics_max_peak(props, cfg_mod) -> float | None:
    raw = float(props.caustics_max_peak)
    if not math.isfinite(raw):
        raise cfg_mod.ConfigValidationError(f"caustics_max_peak must be finite (got {raw!r}).")
    if raw == 0.0:
        return None
    min_peak = float(getattr(cfg_mod, "CAUSTICS_MAX_PEAK_MIN", 1.5))
    if raw < min_peak:
        raise cfg_mod.ConfigValidationError(
            f"caustics_max_peak must be 0.0 (disabled) or >= {min_peak} (got {raw})."
        )
    return raw


def _build_simulation_config(props):
    cfg_mod = _core_bridge.load_config_module()
    exr_mod = _core_bridge.load_exr_io_module()

    seed = _parse_seed_str(props.seed_str)
    max_k = None if int(props.spectrum_max_k) == 0 else int(props.spectrum_max_k)

    raw_waypoints = exr_mod.loads_strict_json(props.wake_waypoints_json)
    if not isinstance(raw_waypoints, list):
        raise cfg_mod.ConfigValidationError("wake_waypoints_json must be a JSON array.")
    waypoints = []
    for item in raw_waypoints:
        if not isinstance(item, list) or len(item) != 3:
            raise cfg_mod.ConfigValidationError(
                "Each wake waypoint must be [time_norm, x_m, y_m]."
            )
        for comp in item:
            if isinstance(comp, bool) or not isinstance(comp, (int, float)):
                raise cfg_mod.ConfigValidationError(
                    "Wake waypoint coordinates must be JSON numbers (not bool or string)."
                )
        waypoints.append(
            cfg_mod.EmitterWakeWaypoint(
                time_norm=float(item[0]),
                x_m=float(item[1]),
                y_m=float(item[2]),
            )
        )

    if props.sun_object is not None and props.sun_object.type == "LIGHT" and props.sun_object.data.type == "SUN":
        d = shader_nodes._sun_dir_from_object(props.sun_object)
        sun_dir = (float(d.x), float(d.y), float(d.z))
    else:
        sv = props.sun_dir
        sun_dir = (float(sv[0]), float(sv[1]), float(sv[2]))

    return cfg_mod.SimulationConfig(
        resolution=int(props.resolution),
        num_frames=int(props.num_frames),
        start_frame=int(props.start_frame),
        fps=float(props.fps),
        mode=str(props.mode),
        domain_size_m=float(props.domain_size_m),
        depth_m=float(props.depth_m),
        wave_speed_m_s=float(props.wave_speed_m_s),
        damping_per_s=float(props.damping_per_s),
        substeps=int(props.substeps),
        auto_substep=bool(props.auto_substep),
        loop=bool(props.loop),
        warmup_frames=int(props.warmup_frames),
        seed=seed,
        ior=float(props.ior),
        rays_per_cell_axis=int(props.rays_per_cell_axis),
        dispersion=bool(props.dispersion),
        dispersion_delta=float(props.dispersion_delta),
        sun_dir=sun_dir,
        blur_px=float(props.blur_px),
        bit_depth=str(props.bit_depth),
        compression=str(props.compression),
        caustics_max_peak=_resolve_caustics_max_peak(props, cfg_mod),
        grazing_blur_scale=bool(props.grazing_blur_scale),
        max_ram_bytes=int(props.max_ram_mb) * 1024 * 1024,
        initial_spectrum=cfg_mod.InitialSpectrumConfig(
            enabled=bool(props.spectrum_enabled),
            num_modes=int(props.spectrum_num_modes),
            max_wavenumber=max_k,
            amplitude_m=float(props.spectrum_amp_m),
        ),
        rain=cfg_mod.EmitterRainConfig(
            enabled=bool(props.rain_enabled),
            rate_hz=float(props.rain_rate_hz),
            radius_m=float(props.rain_radius_m),
            amplitude_m=float(props.rain_amp_m),
        ),
        jet=cfg_mod.EmitterJetConfig(
            enabled=bool(props.jet_enabled),
            x_m=float(props.jet_x_m),
            y_m=float(props.jet_y_m),
            radius_m=float(props.jet_radius_m),
            amplitude_m=float(props.jet_amp_m),
            freq_hz=float(props.jet_freq_hz),
            phase_rad=float(props.jet_phase_rad),
        ),
        wake=cfg_mod.EmitterWakeConfig(
            enabled=bool(props.wake_enabled),
            radius_m=float(props.wake_radius_m),
            amplitude_m=float(props.wake_amp_m),
            waypoints=tuple(waypoints),
        ),
        foam=cfg_mod.FoamConfig(
            enabled=bool(props.foam_enabled),
            steepness_threshold=float(props.foam_steepness_threshold),
            curvature_threshold=float(props.foam_curvature_threshold),
            decay_per_s=float(props.foam_decay_per_s),
            shore_depth_m=float(props.foam_shore_depth_m),
            splash_threshold=float(props.foam_splash_threshold),
            advect_strength=float(props.foam_advect_strength),
        ),
    )


def _finalize_bake_result(
    scene,
    out_dir: Path,
    manifest: dict,
    *,
    baked_water_obj=None,
    baked_center_xy: tuple[float, float] | None = None,
) -> None:
    props = scene.hoy_water_caustics
    props.last_manifest_path = str((out_dir / "manifest.json").resolve())
    gen_id = str(manifest.get("generation_id", ""))
    props.last_generation_id = gen_id
    if baked_water_obj is not None and baked_center_xy is not None:
        baked_water_obj["hoy_water_bake_gen_id"] = gen_id
        baked_water_obj["hoy_water_bake_center_xy"] = [
            float(baked_center_xy[0]),
            float(baked_center_xy[1]),
        ]
    fps_val = float(manifest.get("config", {}).get("fps", props.fps))
    _apply_scene_fps(scene, fps_val)
    shader_nodes.reload_managed_sequence_images()


def _make_app_timer_callback(token: str):
    def _timer_cb():
        entry = _ACTIVE_SESSIONS.get(token)
        if entry is None:
            return None
        if entry.get("busy"):
            return 0.01
        entry["busy"] = True
        try:
            session = entry["session"]
            if entry.get("cancel_requested"):
                session.request_cancel()
            active = session.step_unit()
            entry["last_step_t"] = time.monotonic()
            if not active:
                entry["done"] = True
                entry["timer_fn"] = None
                return None
            return 0.005
        except BaseException as exc:  # noqa: BLE001
            entry["error"] = exc
            entry["done"] = True
            entry["timer_fn"] = None
            return None
        finally:
            entry["busy"] = False

    return _timer_cb


def _close_session_entry(token: str, *, cancel: bool = False) -> None:
    entry = _ACTIVE_SESSIONS.pop(token, None)
    if entry is None:
        return
    timer_fn = entry.get("timer_fn")
    if timer_fn is not None:
        try:
            if bpy.app.timers.is_registered(timer_fn):
                bpy.app.timers.unregister(timer_fn)
        except Exception as exc:  # noqa: BLE001
            _log.debug("Timer unregister failed during session cleanup: %s", exc)
        entry["timer_fn"] = None
    wm = entry.get("wm")
    event_timer = entry.get("event_timer")
    if wm is not None and event_timer is not None:
        try:
            wm.event_timer_remove(event_timer)
        except Exception as exc:  # noqa: BLE001
            _log.debug("Event timer removal failed during session cleanup: %s", exc)
        entry["event_timer"] = None
    if entry.get("progress_started") and wm is not None:
        try:
            wm.progress_end()
        except Exception as exc:  # noqa: BLE001
            _log.debug("progress_end failed during session cleanup: %s", exc)
        entry["progress_started"] = False
    session = entry.get("session")
    if session is not None:
        try:
            if cancel:
                session.request_cancel()
        except Exception as exc:  # noqa: BLE001
            _log.debug("Session cancel request failed during cleanup: %s", exc)
        try:
            session.close()
        except Exception as exc:  # noqa: BLE001
            _log.debug("Session close failed during cleanup: %s", exc)
    temp_surf_dir = entry.get("temp_surf_dir")
    if temp_surf_dir is not None:
        try:
            shutil.rmtree(temp_surf_dir, ignore_errors=True)
        except Exception as exc:  # noqa: BLE001
            _log.debug("Temp surface dir cleanup failed: %s", exc)
        entry["temp_surf_dir"] = None


def cleanup_active_sessions() -> None:
    """Cancel and close all active bake sessions and timers (called on unregister)."""
    for token in list(_ACTIVE_SESSIONS.keys()):
        _close_session_entry(token, cancel=True)


def _load_manifest_for_rig(props) -> tuple[dict, Path]:
    cfg_mod = _core_bridge.load_config_module()
    manifest_mod = _core_bridge.load_core_submodule("_manifest")
    raw_manifest = str(props.last_manifest_path).strip()
    if raw_manifest:
        m_path = _resolve_blend_path(raw_manifest, label="Manifest path")
    else:
        out_dir = _resolve_blend_path(props.output_dir, label="Output directory")
        m_path = out_dir / "manifest.json"
    if not m_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {m_path}")

    data = manifest_mod.read_and_validate_manifest_file(m_path)
    cfg_mod.config_from_dict(data["config"])
    return data, m_path.parent


def _load_secondary_manifest_for_rig(props) -> tuple[dict, Path, Path] | tuple[None, None, None]:
    raw_sec = str(props.secondary_output_dir).strip()
    if not raw_sec:
        return None, None, None
    sec_dir = _resolve_blend_path(raw_sec, label="Secondary Output Dir")
    sec_manifest_path = sec_dir / "manifest.json"
    if not sec_manifest_path.is_file():
        raise FileNotFoundError(f"Secondary manifest not found: {sec_manifest_path}")
    cfg_mod = _core_bridge.load_config_module()
    manifest_mod = _core_bridge.load_core_submodule("_manifest")
    sec_data = manifest_mod.read_and_validate_manifest_file(sec_manifest_path)
    cfg_mod.config_from_dict(sec_data["config"])
    sec_files = sec_data["files"]
    sec_sf = int(sec_files["start_frame"])
    sec_c_first = sec_dir / (sec_files["caustics_pattern"] % sec_sf)
    return sec_data, sec_dir, sec_c_first


def extract_manifest_max_splash(manifest: dict) -> float | None:
    """Extract optional maximum foam_splash_max across manifest frame stats."""
    splash_vals: list[float] = []
    raw_stats = manifest.get("stats")
    raw_frames = raw_stats.get("frames") if isinstance(raw_stats, dict) else None
    if not isinstance(raw_frames, (list, tuple)):
        return None
    for frame in raw_frames:
        if not isinstance(frame, dict):
            continue
        sv = frame.get("foam_splash_max")
        if isinstance(sv, (int, float)) and not isinstance(sv, bool):
            try:
                splash_vals.append(float(sv))
            except (OverflowError, ValueError):
                continue
    return max(splash_vals) if splash_vals else None


def resolve_fountain_origin_xy(props) -> tuple[float, float]:
    """Return world XY fountain/pedestal origin from object or manual vector."""
    if props.fountain_origin_object is not None:
        loc = props.fountain_origin_object.matrix_world.translation
        return (float(loc.x), float(loc.y))
    return (float(props.fountain_origin_xy[0]), float(props.fountain_origin_xy[1]))


def compute_physika_fit_frames(props) -> tuple[int, ...]:
    """Compute sorted unique frame indices for Physika breakup fitting."""
    f0 = int(props.physika_fit_frame_start)
    f1 = max(f0, int(props.physika_fit_frame_end))
    n_samp = max(1, int(props.physika_fit_frame_samples))
    if n_samp == 1 or f0 == f1:
        return (f0,)
    return tuple(sorted({round(f0 + i * (f1 - f0) / (n_samp - 1)) for i in range(n_samp)}))


__all__ = [
    "_ACTIVE_SESSIONS",
    "_MIN_STEP_INTERVAL_S",
    "_apply_scene_fps",
    "_build_simulation_config",
    "_close_session_entry",
    "_finalize_bake_result",
    "_load_manifest_for_rig",
    "_load_secondary_manifest_for_rig",
    "_make_app_timer_callback",
    "_parse_seed_str",
    "_resolve_blend_path",
    "_resolve_caustics_max_peak",
    "_resolve_custom_center_xy",
    "_warn_if_bake_center_mismatch",
    "cleanup_active_sessions",
    "compute_physika_fit_frames",
    "extract_manifest_max_splash",
    "resolve_fountain_origin_xy",
]
