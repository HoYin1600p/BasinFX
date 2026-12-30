"""Operators for baking water caustics sequences and managing scene rigs."""

import logging
import math
import shutil
import tempfile
import time
import uuid
from pathlib import Path

import bpy

from . import _core_bridge
from . import _rig_ownership as own_mod
from . import gn_ripples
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
    fps_int = int(math.ceil(fps))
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
        except Exception:  # noqa: BLE001
            pass
        entry["event_timer"] = None
    if entry.get("progress_started") and wm is not None:
        try:
            wm.progress_end()
        except Exception:  # noqa: BLE001
            pass
        entry["progress_started"] = False
    session = entry.get("session")
    if session is not None:
        try:
            if cancel:
                session.request_cancel()
        except Exception:  # noqa: BLE001
            pass
        try:
            session.close()
        except Exception:  # noqa: BLE001
            pass
    temp_surf_dir = entry.get("temp_surf_dir")
    if temp_surf_dir is not None:
        try:
            shutil.rmtree(temp_surf_dir, ignore_errors=True)
        except Exception:  # noqa: BLE001
            pass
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


class HOY_OT_bake_water_caustics(bpy.types.Operator):
    bl_idname = "hoy_water.bake_sequence"
    bl_label = "Bake Water Caustics"
    bl_description = "Bake animated water height, normal, and HDR caustics OpenEXR sequences"
    bl_options = {"REGISTER"}

    _timer = None
    _token: str | None = None
    _last_modal_t: float = 0.0
    _progress_started: bool = False

    def _prepare_session(self, context):
        if context.view_layer is not None:
            context.view_layer.update()
        props = context.scene.hoy_water_caustics
        out_dir = _resolve_blend_path(props.output_dir, label="Output directory")
        bathy_path = None
        if str(props.bathymetry_path).strip():
            bathy_path = _resolve_blend_path(props.bathymetry_path, label="Bathymetry EXR")

        surface_height_path = None
        temp_surf_dir: Path | None = None
        exr_mod = _core_bridge.load_exr_io_module()
        custom_center_xy = _resolve_custom_center_xy(props)
        baked_center_xy: tuple[float, float] | None = custom_center_xy
        baked_water_obj = props.water_object if (props.water_object is not None and props.water_object.type == "MESH") else None
        try:
            if str(props.surface_height_path).strip():
                surface_height_path = _resolve_blend_path(
                    props.surface_height_path, label="Surface Height EXR"
                )
            elif (
                bool(props.auto_sample_water_surface)
                and baked_water_obj is not None
            ):
                deps = context.evaluated_depsgraph_get()
                z_offsets, sampled_cx, sampled_cy, _zw, is_non_planar = shader_nodes.sample_mesh_surface_height(
                    baked_water_obj,
                    resolution=int(props.resolution),
                    domain_size_m=float(props.domain_size_m),
                    mode=str(props.mode),
                    center_xy=custom_center_xy,
                    depsgraph=deps,
                )
                baked_center_xy = (float(sampled_cx), float(sampled_cy))
                if is_non_planar:
                    temp_surf_dir = Path(tempfile.mkdtemp(prefix="hoy_wc_surf_"))
                    surface_height_path = temp_surf_dir / "surface_height.exr"
                    exr_mod.write_exr(
                        surface_height_path,
                        z_offsets,
                        bit_depth="float32",
                        compression=str(props.compression),
                    )
            elif baked_water_obj is not None and custom_center_xy is None:
                c_x, c_y, _z_w = shader_nodes.resolve_domain_center_and_z(baked_water_obj)
                baked_center_xy = (float(c_x), float(c_y))
            config = _build_simulation_config(props)
            session = exr_mod.BakeSession(
                config,
                out_dir,
                overwrite=bool(props.overwrite),
                bathymetry_path=bathy_path,
                surface_height_path=surface_height_path,
            )
            return session, out_dir, temp_surf_dir, baked_water_obj, baked_center_xy
        except BaseException:
            if temp_surf_dir is not None:
                shutil.rmtree(temp_surf_dir, ignore_errors=True)
            raise

    def execute(self, context):
        try:
            session, out_dir, temp_surf_dir, baked_water_obj, baked_center_xy = self._prepare_session(context)
        except Exception as exc:  # noqa: BLE001
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        token = uuid.uuid4().hex
        _ACTIVE_SESSIONS[token] = {
            "session": session,
            "timer_fn": None,
            "done": False,
            "temp_surf_dir": temp_surf_dir,
        }
        try:
            manifest = session.run_all()
            _finalize_bake_result(
                context.scene,
                out_dir,
                manifest,
                baked_water_obj=baked_water_obj,
                baked_center_xy=baked_center_xy,
            )
            for w in session.warnings:
                self.report({"WARNING"}, w)
            self.report(
                {"INFO"},
                f"Baked {manifest['files']['num_frames']} frames (id={manifest['generation_id'][:8]}).",
            )
            return {"FINISHED"}
        except Exception as exc:  # noqa: BLE001
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        finally:
            _close_session_entry(token, cancel=False)

    def invoke(self, context, event):
        del event
        try:
            session, out_dir, temp_surf_dir, baked_water_obj, baked_center_xy = self._prepare_session(context)
        except Exception as exc:  # noqa: BLE001
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        token = uuid.uuid4().hex
        timer_fn = _make_app_timer_callback(token)
        wm = context.window_manager
        _ACTIVE_SESSIONS[token] = {
            "session": session,
            "scene": context.scene,
            "wm": wm,
            "event_timer": None,
            "progress_started": False,
            "out_dir": out_dir,
            "temp_surf_dir": temp_surf_dir,
            "baked_water_obj": baked_water_obj,
            "baked_center_xy": baked_center_xy,
            "timer_fn": timer_fn,
            "done": False,
            "busy": False,
            "cancel_requested": False,
            "error": None,
            "last_step_t": 0.0,
        }
        self._token = token
        self._last_modal_t = time.monotonic()

        try:
            wm.progress_begin(0, max(1, int(session.total_units)))
            _ACTIVE_SESSIONS[token]["progress_started"] = True
            self._progress_started = True
            event_timer = wm.event_timer_add(0.05, window=context.window)
            _ACTIVE_SESSIONS[token]["event_timer"] = event_timer
            self._timer = event_timer
            bpy.app.timers.register(timer_fn, first_interval=0.005)
            wm.modal_handler_add(self)
        except BaseException as exc:  # noqa: BLE001
            self._timer = None
            self._progress_started = False
            self._token = None
            _close_session_entry(token, cancel=True)
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"RUNNING_MODAL"}

    def _finish_modal(self, context, status: str):
        del context
        self._timer = None
        self._progress_started = False
        token = self._token
        self._token = None
        if token is not None:
            _close_session_entry(token, cancel=(status != "FINISHED"))
        return {status}

    def modal(self, context, event):
        token = self._token
        entry = _ACTIVE_SESSIONS.get(token) if token is not None else None
        if entry is None:
            return self._finish_modal(context, "CANCELLED")

        if event.type == "ESC":
            entry["cancel_requested"] = True
            entry["session"].request_cancel()
            self.report({"WARNING"}, "Bake cancellation requested.")
            return {"RUNNING_MODAL"}

        if event.type != "TIMER" or self._timer is None:
            return {"PASS_THROUGH"}

        # Monotonic-time throttle tolerating unrelated timer wakeups.
        now = time.monotonic()
        if (now - self._last_modal_t) < _MIN_STEP_INTERVAL_S and not entry.get("done"):
            return {"RUNNING_MODAL"}
        self._last_modal_t = now

        try:
            session = entry["session"]
            total = max(1, int(session.total_units))
            done_units = min(total, int(session.completed_units))
            context.window_manager.progress_update(done_units)

            if not entry.get("done"):
                return {"RUNNING_MODAL"}

            err = entry.get("error")
            if err is not None:
                self.report({"ERROR"}, str(err))
                return self._finish_modal(context, "CANCELLED")

            state = str(session.state)
            for w in session.warnings:
                self.report({"WARNING"}, w)

            if state == "COMPLETE" and session.result_manifest is not None:
                target_scene = entry.get("scene") or context.scene
                _finalize_bake_result(
                    target_scene,
                    entry["out_dir"],
                    session.result_manifest,
                    baked_water_obj=entry.get("baked_water_obj"),
                    baked_center_xy=entry.get("baked_center_xy"),
                )
                self.report(
                    {"INFO"},
                    f"Baked {session.result_manifest['files']['num_frames']} frames "
                    f"(id={session.result_manifest['generation_id'][:8]}).",
                )
                return self._finish_modal(context, "FINISHED")

            if state == "CANCELLED":
                self.report({"WARNING"}, "Water caustics bake cancelled.")
                return self._finish_modal(context, "CANCELLED")

            self.report({"ERROR"}, f"Water caustics bake ended in state '{state}'.")
            return self._finish_modal(context, "CANCELLED")
        except Exception as exc:  # noqa: BLE001
            self.report({"ERROR"}, str(exc))
            return self._finish_modal(context, "CANCELLED")

    def cancel(self, context):
        self._finish_modal(context, "CANCELLED")


class HOY_OT_apply_water_caustic_rig(bpy.types.Operator):
    bl_idname = "hoy_water.apply_water_caustic_rig"
    bl_label = "Apply Water Caustic Rig"
    bl_description = "Bind baked EXR sequences to water, floor, and gobo/shader projection rig"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.hoy_water_caustics
        water_obj = props.water_object
        floor_obj = props.floor_object
        if water_obj is None or water_obj.type != "MESH":
            self.report({"ERROR"}, "Select a valid Water mesh object.")
            return {"CANCELLED"}
        if floor_obj is not None and floor_obj is water_obj:
            self.report(
                {"ERROR"},
                f"Projection mode '{props.projection_mode}' requires a distinct Floor mesh object (cannot be the Water object).",
            )
            return {"CANCELLED"}
        if str(props.projection_mode) in ("GOBO_PLUS_ABSORPTION", "LIGHT_GOBO"):
            if not own_mod.is_obj_live(floor_obj) or floor_obj.type != "MESH":
                self.report(
                    {"ERROR"},
                    f"Projection mode '{props.projection_mode}' requires a distinct, live Floor mesh object.",
                )
                return {"CANCELLED"}

        try:
            if context.view_layer is not None:
                context.view_layer.update()
            manifest, seq_dir = _load_manifest_for_rig(props)
            sec_manifest, sec_seq_dir, sec_c_first = _load_secondary_manifest_for_rig(props)
            custom_center_xy = _resolve_custom_center_xy(props)
            files = manifest["files"]
            cfg = manifest["config"]
            start_frame = int(files["start_frame"])
            num_frames = int(files["num_frames"])
            h_first = seq_dir / (files["height_pattern"] % start_frame)
            n_first = seq_dir / (files["normal_pattern"] % start_frame)
            c_first = seq_dir / (files["caustics_pattern"] % start_frame)
            dx_m = float(manifest.get("stepping", {}).get("dx_m", cfg["domain_size_m"] / cfg["resolution"]))
            surface_height_used = bool(files.get("surface_height_used", False))
            sh_file = files.get("surface_height_file")
            surface_height_path = (seq_dir / sh_file) if (surface_height_used and sh_file) else None
            foam_used = bool(files.get("foam_used", False))
            foam_pat = files.get("foam_pattern")
            foam_first = (seq_dir / (foam_pat % start_frame)) if (foam_used and foam_pat) else None

            res = shader_nodes.apply_water_caustic_rig(
                context.scene,
                water_obj,
                floor_obj,
                height_pattern_first=h_first,
                normal_pattern_first=n_first,
                caustics_pattern_first=c_first,
                start_frame=start_frame,
                num_frames=num_frames,
                is_loop=bool(cfg.get("loop", True)),
                domain_size_m=float(cfg["domain_size_m"]),
                depth_m=float(cfg["depth_m"]),
                dx_m=dx_m,
                mode=str(cfg["mode"]),
                ior=float(cfg["ior"]),
                sun_obj=props.sun_object,
                sun_dir=tuple(cfg.get("sun_dir", props.sun_dir)),
                gobo_sun_energy=float(props.gobo_sun_energy),
                gobo_spread_deg=float(props.gobo_spread_deg),
                gobo_auto_sharpness=bool(props.gobo_auto_sharpness),
                projection_mode=str(props.projection_mode),
                allow_planar_gobo_on_bathymetry=bool(props.allow_planar_gobo_on_bathymetry),
                bathymetry_used=bool(files.get("bathymetry_used", False)),
                surface_height_path=surface_height_path,
                surface_height_used=surface_height_used,
                foam_pattern_first=foam_first,
                foam_used=foam_used,
                foam_strength=float(props.foam_strength),
                shore_foam_strength=float(props.shore_foam_strength),
                foam_color=tuple(props.foam_color),
                foam_roughness=float(props.foam_roughness),
                use_true_displacement=bool(props.use_true_displacement),
                caustic_strength=float(props.caustic_strength),
                absorption_rgb=tuple(props.absorption_rgb),
                absorption_density=float(props.absorption_density),
                apply_h3_cycles_preset=bool(props.apply_h3_cycles_preset),
                manifest=manifest,
                seq_dir=seq_dir,
                splice_into_existing_material=bool(props.splice_into_existing_material),
                splice_apply_absorption=bool(props.splice_apply_absorption),
                splice_into_existing_water=bool(props.splice_into_existing_water),
                water_normal_blend=float(props.water_normal_blend),
                water_shader_style=str(props.water_shader_style),
                center_xy=custom_center_xy,
                tile_world_xy=bool(props.tile_world_xy),
                offshore_fade_start_m=float(props.offshore_fade_start_m),
                offshore_fade_end_m=float(props.offshore_fade_end_m),
                receiver_collection=props.receiver_collection,
                secondary_caustics_pattern_first=sec_c_first,
                secondary_manifest=sec_manifest,
                secondary_seq_dir=sec_seq_dir,
                caustic_golden_mix=float(props.caustic_golden_mix),
                caustic_contrast=float(props.caustic_contrast),
                caustic_camera_max_peak=float(props.caustic_camera_max_peak),
                fix_open_sheet_normals=bool(props.auto_fix_open_water_normals),
            )
            cx, cy, _zw = shader_nodes.resolve_domain_center_and_z(
                water_obj, center_xy=custom_center_xy
            )
            _warn_if_bake_center_mismatch(
                self,
                props,
                manifest,
                cx,
                cy,
                water_obj=water_obj,
                label="Rig domain",
            )
            for w in res["warnings"]:
                self.report({"WARNING"}, w)
            spliced_cnt = int(res.get("spliced_materials_count", 0))
            msg = f"Applied rig '{res['rig_id'][:8]}' ({res['effective_projection_mode']}"
            if spliced_cnt > 0:
                msg += f", spliced={spliced_cnt}"
            msg += ")."
            self.report({"INFO"}, msg)
            return {"FINISHED"}
        except Exception as exc:  # noqa: BLE001
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class HOY_OT_detach_water_caustic_rig(bpy.types.Operator):
    bl_idname = "hoy_water.detach_water_caustic_rig"
    bl_label = "Detach Water Caustic Rig"
    bl_description = "Restore original materials/Light Linking, remove managed gobo, and clean orphans"
    bl_options = {"REGISTER", "UNDO"}

    reconcile_only: bpy.props.BoolProperty(
        name="Reconcile Orphans Only",
        default=False,
        description="Only clean up orphaned rigs without detaching the selected water object",
    )

    def execute(self, context):
        props = context.scene.hoy_water_caustics
        water_obj = None if self.reconcile_only else props.water_object
        floor_obj = None if self.reconcile_only else props.floor_object
        try:
            stats = own_mod.detach_rig(
                water_obj=water_obj,
                floor_obj=floor_obj,
                scene=context.scene,
                reconcile_orphans=True,
            )
            for w in stats["warnings"]:
                self.report({"WARNING"}, w)
            self.report(
                {"INFO"},
                f"Detached/reconciled: floors={stats['floors_restored']}, "
                f"waters={stats['waters_restored']}, gobos={stats['gobos_removed']}, "
                f"suns={stats['suns_reconciled']}, unspliced={stats.get('materials_unspliced', 0)}.",
            )
            return {"FINISHED"}
        except Exception as exc:  # noqa: BLE001
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class HOY_OT_build_gn_ripple_rig(bpy.types.Operator):
    bl_idname = "hoy_water.build_gn_ripple_rig"
    bl_label = "Build GN Ripple Rig"
    bl_description = "Attach Geometry Nodes Simulation Zone ripple rig to the water object"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.hoy_water_caustics
        target = props.water_object or context.active_object
        if target is None or target.type != "MESH":
            self.report({"ERROR"}, "Select a valid Mesh object for the GN ripple rig.")
            return {"CANCELLED"}
        try:
            mod = gn_ripples.build_gn_ripple_rig(target)
            self.report({"INFO"}, f"Attached '{mod.name}' to '{target.name}'.")
            return {"FINISHED"}
        except Exception as exc:  # noqa: BLE001
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class HOY_OT_build_gn_spray_rig(bpy.types.Operator):
    bl_idname = "hoy_water.build_gn_spray_rig"
    bl_label = "Build GN Spray Rig"
    bl_description = "Attach Geometry Nodes ballistic splash-spray emitter driven by baked foam EXR Channel B"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.hoy_water_caustics
        target = props.water_object or context.active_object
        if target is None or target.type != "MESH":
            self.report({"ERROR"}, "Select a valid Water mesh object for the GN spray rig.")
            return {"CANCELLED"}
        try:
            if context.view_layer is not None:
                context.view_layer.update()
            manifest, seq_dir = _load_manifest_for_rig(props)
            files = manifest["files"]
            cfg = manifest["config"]
            shader_nodes.validate_declared_exr_assets(seq_dir, manifest, require_foam=True)
            # Extract optional max splash defensively BEFORE rig-ID resolution or image refresh.
            splash_vals: list[float] = []
            raw_stats = manifest.get("stats")
            raw_frames = raw_stats.get("frames") if isinstance(raw_stats, dict) else None
            if isinstance(raw_frames, (list, tuple)):
                for f in raw_frames:
                    if isinstance(f, dict):
                        sv = f.get("foam_splash_max")
                        if isinstance(sv, (int, float)) and not isinstance(sv, bool):
                            try:
                                fv = float(sv)
                            except (OverflowError, ValueError):
                                continue
                            splash_vals.append(fv)
            max_splash = max(splash_vals) if splash_vals else None

            start_frame = int(files["start_frame"])
            num_frames = int(files["num_frames"])
            foam_first = seq_dir / (files["foam_pattern"] % start_frame)
            # Pre-validate spray ownership and candidate budget before resolving rig IDs or reloading foam images.
            existing_spray_mod = gn_ripples.resolve_spray_modifier_for_rebuild(target)
            custom_center_xy = _resolve_custom_center_xy(props)
            cx, cy, _zw = shader_nodes.resolve_domain_center_and_z(
                target, center_xy=custom_center_xy
            )
            gn_ripples.validate_spray_refresh_budget(
                target,
                existing_spray_mod,
                cx=cx,
                cy=cy,
                offshore_fade_end_m=float(props.offshore_fade_end_m),
                spray_density=float(props.spray_density),
            )
            rig_id, was_dup = own_mod.resolve_water_rig_id(target)
            if was_dup:
                self.report(
                    {"WARNING"},
                    f"Detected duplicate water object '{target.name}'; assigned fresh rig ID.",
                )
            foam_img = shader_nodes.load_or_refresh_exr_sequence(
                f"{shader_nodes._MANAGED_IMG_PREFIX}foam_{rig_id[:8]}",
                foam_first,
                start_frame=start_frame,
                num_frames=num_frames,
                is_loop=bool(cfg.get("loop", True)),
                kind="foam",
                rig_id=rig_id,
                owner_obj=target,
            )

            mod = gn_ripples.build_gn_spray_rig(
                target,
                foam_img=foam_img,
                cx=cx,
                cy=cy,
                domain_size_m=float(cfg["domain_size_m"]),
                mode=str(cfg["mode"]),
                start_frame=start_frame,
                num_frames=num_frames,
                is_loop=bool(cfg.get("loop", True)),
                spray_density=float(props.spray_density),
                spray_threshold=float(props.spray_threshold),
                launch_speed=float(props.spray_launch_speed),
                droplet_radius=float(props.spray_droplet_radius),
                offshore_fade_end_m=float(props.offshore_fade_end_m),
                tile_world_xy=bool(props.tile_world_xy),
            )
            _warn_if_bake_center_mismatch(
                self,
                props,
                manifest,
                cx,
                cy,
                water_obj=target,
                label="Spray domain",
            )
            if max_splash is not None and max_splash < float(props.spray_threshold):
                self.report(
                    {"WARNING"},
                    f"Manifest max splash ({max_splash:.3f}) is below Spray Mask Threshold "
                    f"({float(props.spray_threshold):.3f}); emitter will produce zero droplets.",
                )
            self.report({"INFO"}, f"Attached '{mod.name}' to '{target.name}'.")
            return {"FINISHED"}
        except Exception as exc:  # noqa: BLE001
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class HOY_OT_apply_water_preset(bpy.types.Operator):
    bl_idname = "hoy_water.apply_water_preset"
    bl_label = "Apply Preset"
    bl_description = "Populate simulation, emitter, and lookdev settings from the selected preset"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        import json

        props = context.scene.hoy_water_caustics
        try:
            presets_mod = _core_bridge.load_presets_module()
            preset = presets_mod.get_preset(props.preset_name)
            cfg = preset.config
            ld = preset.lookdev

            props.resolution = int(cfg.resolution)
            props.num_frames = int(cfg.num_frames)
            props.start_frame = int(cfg.start_frame)
            props.fps = float(cfg.fps)
            props.mode = str(cfg.mode)
            props.domain_size_m = float(cfg.domain_size_m)
            props.depth_m = float(cfg.depth_m)
            props.wave_speed_m_s = float(cfg.wave_speed_m_s)
            props.damping_per_s = float(cfg.damping_per_s)
            props.substeps = int(cfg.substeps)
            props.auto_substep = bool(cfg.auto_substep)
            props.loop = bool(cfg.loop)
            props.warmup_frames = int(cfg.warmup_frames)
            props.seed_str = str(int(cfg.seed))

            props.ior = float(cfg.ior)
            props.rays_per_cell_axis = int(cfg.rays_per_cell_axis)
            props.dispersion = bool(cfg.dispersion)
            props.dispersion_delta = float(cfg.dispersion_delta)
            props.sun_dir = tuple(float(c) for c in cfg.sun_dir)
            props.blur_px = float(cfg.blur_px)
            props.caustics_max_peak = (
                0.0 if cfg.caustics_max_peak is None else float(cfg.caustics_max_peak)
            )
            props.grazing_blur_scale = bool(cfg.grazing_blur_scale)
            props.bit_depth = str(cfg.bit_depth)
            props.compression = str(cfg.compression)

            props.spectrum_enabled = bool(cfg.initial_spectrum.enabled)
            props.spectrum_num_modes = int(cfg.initial_spectrum.num_modes)
            props.spectrum_max_k = (
                0 if cfg.initial_spectrum.max_wavenumber is None else int(cfg.initial_spectrum.max_wavenumber)
            )
            props.spectrum_amp_m = float(cfg.initial_spectrum.amplitude_m)

            props.rain_enabled = bool(cfg.rain.enabled)
            props.rain_rate_hz = float(cfg.rain.rate_hz)
            props.rain_radius_m = float(cfg.rain.radius_m)
            props.rain_amp_m = float(cfg.rain.amplitude_m)

            props.jet_enabled = bool(cfg.jet.enabled)
            props.jet_x_m = float(cfg.jet.x_m)
            props.jet_y_m = float(cfg.jet.y_m)
            props.jet_radius_m = float(cfg.jet.radius_m)
            props.jet_amp_m = float(cfg.jet.amplitude_m)
            props.jet_freq_hz = float(cfg.jet.freq_hz)
            props.jet_phase_rad = float(cfg.jet.phase_rad)

            props.wake_enabled = bool(cfg.wake.enabled)
            props.wake_radius_m = float(cfg.wake.radius_m)
            props.wake_amp_m = float(cfg.wake.amplitude_m)
            props.wake_waypoints_json = json.dumps(
                [[float(wp.time_norm), float(wp.x_m), float(wp.y_m)] for wp in cfg.wake.waypoints],
                separators=(",", ":"),
            )

            props.foam_enabled = bool(cfg.foam.enabled)
            props.foam_steepness_threshold = float(cfg.foam.steepness_threshold)
            props.foam_curvature_threshold = float(cfg.foam.curvature_threshold)
            props.foam_decay_per_s = float(cfg.foam.decay_per_s)
            props.foam_shore_depth_m = float(cfg.foam.shore_depth_m)
            props.foam_splash_threshold = float(cfg.foam.splash_threshold)
            props.foam_advect_strength = float(cfg.foam.advect_strength)

            props.projection_mode = str(ld.projection_mode)
            props.caustic_strength = float(ld.caustic_strength)
            props.absorption_rgb = tuple(float(c) for c in ld.absorption_rgb)
            props.absorption_density = float(ld.absorption_density)
            props.use_true_displacement = bool(ld.use_true_displacement)
            props.gobo_spread_deg = float(ld.gobo_spread_deg)
            props.gobo_auto_sharpness = bool(ld.gobo_auto_sharpness)

            self.report({"INFO"}, f"Applied preset '{preset.label}' ({preset.name}).")
            return {"FINISHED"}
        except Exception as exc:  # noqa: BLE001
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class HOY_OT_apply_impact_contact_rig(bpy.types.Operator):
    bl_idname = "hoy_water.apply_impact_contact_rig"
    bl_label = "Apply Impact Contact Rig"
    bl_description = "Attach non-destructive impact ripples, craters, animated whitewater foam, and splash crowns"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        from . import fountain_rigs

        props = context.scene.hoy_water_caustics
        water_obj = props.water_object or context.active_object
        if water_obj is None or water_obj.type != "MESH":
            self.report({"ERROR"}, "Select a valid Water mesh object for the impact contact rig.")
            return {"CANCELLED"}
        try:
            if context.view_layer is not None:
                context.view_layer.update()
            imp_mod = _core_bridge.load_impact_spots_module()
            spots = imp_mod.parse_impact_spots_json(props.impact_spots_json)
            if not spots and not bool(props.impact_include_pedestal_ring):
                self.report(
                    {"WARNING"},
                    "No impact spots provided and Include Center Ring is off; skipped impact contact rig.",
                )
                return {"CANCELLED"}
            if props.fountain_origin_object is not None:
                loc = props.fountain_origin_object.matrix_world.translation
                ped_xy = (float(loc.x), float(loc.y))
            else:
                ped_xy = (float(props.fountain_origin_xy[0]), float(props.fountain_origin_xy[1]))
            res = fountain_rigs.build_impact_contact_rig(
                context.scene,
                water_obj,
                spots,
                auto_subdivide=bool(props.impact_auto_subdivide),
                subdiv_level=int(props.impact_subdiv_level),
                ripple_amplitude_m=float(props.impact_ripple_amplitude_m),
                crater_depth_m=float(props.impact_crater_depth_m),
                ripple_wavelength_scale=float(props.impact_ripple_wavelength_scale),
                ripple_pulse_scale=float(props.impact_ripple_pulse_scale),
                foam_radius_m=float(props.impact_foam_radius_m),
                foam_strength=float(props.impact_foam_strength),
                foam_warp_strength=float(props.impact_foam_warp_strength),
                include_pedestal_ring=bool(props.impact_include_pedestal_ring),
                pedestal_center_xy=ped_xy,
                pedestal_radius_m=float(props.impact_pedestal_radius_m),
                foam_ramp_min=float(props.impact_foam_ramp_min),
                foam_ramp_max=float(props.impact_foam_ramp_max),
                foam_peak_opacity=float(props.impact_foam_peak_opacity),
                foam_noise_scale=float(props.impact_foam_noise_scale),
                foam_drift_speed=float(props.impact_foam_drift_speed),
                foam_color=tuple(float(c) for c in props.foam_color),
                foam_roughness=float(props.foam_roughness),
                build_splashes=bool(props.impact_build_splashes),
                droplets_per_spot=int(props.impact_droplets_per_spot),
                splash_vz_min=float(props.impact_splash_vz_min),
                splash_vz_max=float(props.impact_splash_vz_max),
                splash_vr_min=float(props.impact_splash_vr_min),
                splash_vr_max=float(props.impact_splash_vr_max),
                splash_radius_min=float(props.impact_splash_radius_min),
                splash_radius_max=float(props.impact_splash_radius_max),
                splash_jitter_m=float(props.impact_splash_jitter_m),
                center_ring_count=int(props.impact_center_ring_count),
                seed=int(props.impact_seed),
            )
            for w in res["warnings"]:
                self.report({"WARNING"}, w)
            self.report(
                {"INFO"},
                f"Applied impact contact rig ({res['spot_count']} spots, subdiv={res['subdiv_active']}, foam={res['foam_shader_hooked']}).",
            )
            return {"FINISHED"}
        except Exception as exc:  # noqa: BLE001
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class HOY_OT_build_fountain_stream_rig(bpy.types.Operator):
    bl_idname = "hoy_water.build_fountain_stream_rig"
    bl_label = "Build Fountain Stream Rig"
    bl_description = "Build configurable procedural arc jets with traveling beading and ballistic breakup droplets"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        from . import fountain_rigs

        props = context.scene.hoy_water_caustics
        try:
            if context.view_layer is not None:
                context.view_layer.update()
            if props.fountain_origin_object is not None:
                loc = props.fountain_origin_object.matrix_world.translation
                origin_xy = (float(loc.x), float(loc.y))
            else:
                origin_xy = (float(props.fountain_origin_xy[0]), float(props.fountain_origin_xy[1]))
            res = fountain_rigs.build_fountain_stream_rig(
                context.scene,
                water_obj=props.water_object,
                origin_xy=origin_xy,
                nozzle_z_offset=float(props.fountain_nozzle_z_offset),
                nozzle_radius_m=float(props.fountain_nozzle_radius_m),
                jet_count=int(props.fountain_jet_count),
                peak_height_m=float(props.fountain_peak_height_m),
                peak_variation_m=float(props.fountain_peak_variation_m),
                landing_radius_m=float(props.fountain_landing_radius_m),
                landing_variation_m=float(props.fountain_landing_variation_m),
                breakup_arc_fraction=float(props.fountain_breakup_arc_fraction),
                breakup_variation=float(props.fountain_breakup_variation),
                tube_radius_m=float(props.fountain_tube_radius_m),
                beading_amplitude=float(props.fountain_beading_amplitude),
                droplets_per_arc=int(props.fountain_droplets_per_arc),
                droplet_spread_m=float(props.fountain_droplet_spread_m),
                pierce_depth_m=float(props.fountain_pierce_depth_m),
                underwater_cutoff_m=float(props.fountain_underwater_cutoff_m),
                include_center_geyser=bool(props.fountain_include_center_geyser),
                center_geyser_height_m=float(props.fountain_center_geyser_height_m),
                owner_key=None,
            )
            if props.fountain_auto_sync_impact_spots:
                imp_mod = _core_bridge.load_impact_spots_module()
                props.impact_spots_json = imp_mod.format_impact_spots_json(res["impact_spots"])
            if props.fountain_apply_crisp_shutter:
                if "hoy_water_prev_mblur" not in context.scene:
                    context.scene["hoy_water_prev_mblur"] = [
                        1 if context.scene.render.use_motion_blur else 0,
                        float(context.scene.render.motion_blur_shutter),
                    ]
                context.scene.render.use_motion_blur = True
                context.scene.render.motion_blur_shutter = float(props.fountain_shutter)
            self.report(
                {"INFO"},
                f"Built fountain stream rig ({len(res['impact_spots'])} jets, cuts={res['measured_cuts']}).",
            )
            return {"FINISHED"}
        except Exception as exc:  # noqa: BLE001
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class HOY_OT_fit_physika_breakup_rig(bpy.types.Operator):
    bl_idname = "hoy_water.fit_physika_breakup_rig"
    bl_label = "Fit Physika Breakup Rig"
    bl_description = "Erode Physika liquid mesh, add analytic motion-blur velocity, and fit breakup droplets & landing spots"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        from . import fountain_rigs

        props = context.scene.hoy_water_caustics
        liquid_obj = props.physika_liquid_object or context.active_object
        if liquid_obj is None or liquid_obj.type != "MESH":
            self.report({"ERROR"}, "Select a valid Physika Liquid mesh object.")
            return {"CANCELLED"}
        try:
            if context.view_layer is not None:
                context.view_layer.update()
            if props.fountain_origin_object is not None:
                loc = props.fountain_origin_object.matrix_world.translation
                origin_xy = (float(loc.x), float(loc.y))
            else:
                origin_xy = (float(props.fountain_origin_xy[0]), float(props.fountain_origin_xy[1]))
            f0 = int(props.physika_fit_frame_start)
            f1 = max(f0, int(props.physika_fit_frame_end))
            n_samp = max(1, int(props.physika_fit_frame_samples))
            if n_samp == 1 or f0 == f1:
                fit_frames = (f0,)
            else:
                fit_frames = tuple(
                    sorted({int(round(f0 + i * (f1 - f0) / (n_samp - 1))) for i in range(n_samp)})
                )
            res = fountain_rigs.fit_physika_breakup_rig(
                context.scene,
                [liquid_obj],
                water_obj=props.water_object,
                origin_xy=origin_xy,
                jet_count=int(props.physika_jet_count),
                erode_r_min_m=float(props.physika_erode_r_min_m),
                erode_r_max_m=float(props.physika_erode_r_max_m),
                erode_z_top_m=float(props.physika_erode_z_top_m),
                erode_z_bot_m=float(props.physika_erode_z_bot_m),
                erode_threshold=float(props.physika_erode_threshold),
                fit_frames=fit_frames,
                outer_snap_r_min_m=float(props.physika_outer_snap_r_min_m),
                vr_min_m_s=float(props.physika_vr_min_m_s),
                vr_max_m_s=float(props.physika_vr_max_m_s),
                droplets_per_jet=int(props.physika_droplets_per_jet),
                pierce_depth_m=float(props.fountain_pierce_depth_m),
                underwater_cutoff_m=float(props.fountain_underwater_cutoff_m),
                secondary_max_spots=int(props.physika_secondary_max_spots),
                secondary_weight=float(props.physika_secondary_weight),
                owner_key=None,
            )
            if props.physika_auto_sync_impact_spots:
                if len(res["fallback_jets"]) == int(props.physika_jet_count):
                    self.report(
                        {"WARNING"},
                        "Skipped impact_spots_json sync because zero jets had usable Physika samples.",
                    )
                else:
                    imp_mod = _core_bridge.load_impact_spots_module()
                    props.impact_spots_json = imp_mod.format_impact_spots_json(res["all_spots"])
            for msg in res.get("warnings", ()):
                self.report({"WARNING"}, msg)
            self.report(
                {"INFO"},
                f"Fitted Physika breakup ({len(res['primary_spots'])} primary + {len(res['secondary_spots'])} secondary spots).",
            )
            return {"FINISHED"}
        except Exception as exc:  # noqa: BLE001
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class HOY_OT_clear_fountain_contact_rigs(bpy.types.Operator):
    bl_idname = "hoy_water.clear_fountain_contact_rigs"
    bl_label = "Clear Fountain & Contact Rigs"
    bl_description = "Remove managed impact contact, fountain stream, and Physika breakup helpers"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        from . import fountain_rigs

        try:
            ic_stats = fountain_rigs.remove_all_impact_contact_rigs()
            fs_cnt = fountain_rigs.remove_fountain_stream_rig(owner_key=None)
            pb_cnt = fountain_rigs.remove_physika_breakup_rig(liquid_objs=None, owner_key=None)
            restored_scenes = 0
            for scn in bpy.data.scenes:
                if "hoy_water_prev_mblur" in scn:
                    prev_mb = scn["hoy_water_prev_mblur"]
                    scn.render.use_motion_blur = bool(int(prev_mb[0]))
                    scn.render.motion_blur_shutter = float(prev_mb[1])
                    del scn["hoy_water_prev_mblur"]
                    restored_scenes += 1
            self.report(
                {"INFO"},
                f"Cleared contact={ic_stats['splashes_removed']} splashes / {ic_stats['modifiers_removed']} mods, "
                f"fountain={fs_cnt}, physika={pb_cnt}, restored_mblur_scenes={restored_scenes}.",
            )
            return {"FINISHED"}
        except Exception as exc:  # noqa: BLE001
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class HOY_OT_sync_lighting_preset(bpy.types.Operator):
    bl_idname = "hoy_water.sync_lighting_preset"
    bl_label = "Sync Lighting Preset"
    bl_description = "Synchronize managed caustic rig controls and gobos to the selected lighting preset"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.hoy_water_caustics
        try:
            preset_mode = str(props.lighting_preset_mode).upper()
            raw_mix = float(props.caustic_golden_mix)
            if preset_mode in ("DAY", "NIGHT"):
                eff_mix_arg = None
            elif preset_mode == "GOLDEN":
                eff_mix_arg = raw_mix if raw_mix > 0.0 else None
            else:  # AUTO
                eff_mix_arg = raw_mix if (0.0 < raw_mix < 1.0) else None

            res = shader_nodes.sync_caustic_lighting_controls(
                context.scene,
                preset=preset_mode,
                water_obj=props.water_object,
                sun_obj=props.sun_object,
                day_strength=float(props.caustic_strength),
                golden_strength=float(props.caustic_strength),
                golden_mix=eff_mix_arg,
                contrast=float(props.caustic_contrast),
                camera_max_peak=float(props.caustic_camera_max_peak),
            )
            props.caustic_golden_mix = float(res["golden_mix"])
            for w in res.get("warnings", ()):
                self.report({"WARNING"}, w)
            self.report(
                {"INFO"},
                f"Synced lighting preset '{res['effective_preset']}' "
                f"(rigs={res['updated_rigs']}, strength={res['caustic_strength']:.2f}, "
                f"golden_mix={res['golden_mix']:.2f}).",
            )
            return {"FINISHED"}
        except Exception as exc:  # noqa: BLE001
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class HOY_OT_fix_water_normals(bpy.types.Operator):
    bl_idname = "hoy_water.fix_water_normals"
    bl_label = "Fix Water Normals"
    bl_description = "Flip downward-facing open-sheet water mesh components so normals point toward +Z"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.hoy_water_caustics
        water_obj = props.water_object or context.active_object
        if water_obj is None or water_obj.type != "MESH":
            self.report({"ERROR"}, "Select a valid Water mesh object.")
            return {"CANCELLED"}
        try:
            res = shader_nodes.ensure_open_water_upward_normals(water_obj, fix=True)
            if res.get("warning"):
                self.report({"WARNING"}, res["warning"])
            flipped = int(res.get("flipped_polygons", 0))
            if flipped > 0:
                self.report(
                    {"INFO"},
                    f"Flipped {flipped} polygon(s) on '{water_obj.name}' to face +Z.",
                )
            elif res.get("is_open_sheet"):
                self.report(
                    {"INFO"},
                    f"Open water sheet '{water_obj.name}' normals already face +Z.",
                )
            else:
                self.report(
                    {"INFO"},
                    f"Mesh '{water_obj.name}' has no downward-facing open-sheet components.",
                )
            return {"FINISHED"}
        except Exception as exc:  # noqa: BLE001
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


CLASSES = (
    HOY_OT_apply_water_preset,
    HOY_OT_bake_water_caustics,
    HOY_OT_apply_water_caustic_rig,
    HOY_OT_detach_water_caustic_rig,
    HOY_OT_build_gn_ripple_rig,
    HOY_OT_build_gn_spray_rig,
    HOY_OT_sync_lighting_preset,
    HOY_OT_fix_water_normals,
    HOY_OT_apply_impact_contact_rig,
    HOY_OT_build_fountain_stream_rig,
    HOY_OT_fit_physika_breakup_rig,
    HOY_OT_clear_fountain_contact_rigs,
)
