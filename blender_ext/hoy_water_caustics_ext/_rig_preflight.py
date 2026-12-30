"""Read-only preflight validation, asset loading, and water subsurf management for rig assembly."""

from __future__ import annotations

import logging
import math
from pathlib import Path

from mathutils import Vector

from . import _rig_ownership as own_mod

_log = logging.getLogger(__name__)
_PROJECTION_MODES = ("GOBO_PLUS_ABSORPTION", "LIGHT_GOBO", "SHADER_PROJECTION")
_WATER_SHADER_STYLES = ("GLASS", "REFRACTION")
_MANAGED_IMG_PREFIX = "hoy_wc_seq_"
_MAX_WATER_SUBDIV_FACES = 250_000


def _validate_apply_inputs(
    water_obj,
    floor_obj,
    projection_mode: str,
    water_shader_style: str,
    offshore_fade_start_m: float,
    offshore_fade_end_m: float,
) -> str:
    if water_obj is None or water_obj.type != "MESH":
        raise ValueError("water_obj must be a valid Mesh object.")
    if projection_mode not in _PROJECTION_MODES:
        raise ValueError(f"Unsupported projection_mode: {projection_mode}")
    style_u = str(water_shader_style or "GLASS").upper()
    if style_u not in _WATER_SHADER_STYLES:
        raise ValueError(f"Unsupported water_shader_style: {water_shader_style!r}")
    if floor_obj is not None and floor_obj is water_obj:
        raise ValueError(
            f"projection_mode '{projection_mode}' requires floor_obj to be distinct from water_obj."
        )
    if float(offshore_fade_end_m) > 0.0 and float(offshore_fade_end_m) <= float(offshore_fade_start_m):
        raise ValueError(
            f"offshore_fade_end_m ({float(offshore_fade_end_m)}) must be greater than "
            f"offshore_fade_start_m ({float(offshore_fade_start_m)}) when enabled."
        )
    return style_u


def _check_direct_exr(oiio, path: str | Path | None, label: str) -> None:
    if path is None or not Path(path).is_file():
        raise FileNotFoundError(f"Declared {label} EXR asset is missing: {path}")
    inp = oiio.ImageInput.open(str(path))
    if inp is None:
        raise RuntimeError(f"Unreadable {label} EXR asset {path}: {oiio.geterror() or 'open failed'}")
    try:
        if inp.format_name() != "openexr":
            raise ValueError(f"{label} asset {path} must be OpenEXR (got {inp.format_name()!r}).")
    finally:
        inp.close()


def _resolve_primary_assets(sn, params: dict) -> tuple[dict, int | None]:
    manifest = params["manifest"]
    seq_dir = params["seq_dir"]
    if (manifest is None) != (seq_dir is None):
        raise ValueError("manifest and seq_dir must both be supplied together (or both omitted).")
    if manifest is not None and seq_dir is not None:
        sn.validate_declared_exr_assets(seq_dir, manifest, require_foam=False)
        mf_files = manifest["files"]
        mf_cfg = manifest["config"]
        seq_root = Path(seq_dir)
        start_frame = int(mf_files["start_frame"])
        res_mf = int(mf_cfg["resolution"])
        domain_size_m = float(mf_cfg.get("domain_size_m", params["domain_size_m"]))
        sun_dir = params["sun_dir"]
        if (
            params["sun_obj"] is None
            and isinstance(mf_cfg.get("sun_dir"), (list, tuple))
            and len(mf_cfg["sun_dir"]) == 3
        ):
            sd = mf_cfg["sun_dir"]
            sun_dir = (float(sd[0]), float(sd[1]), float(sd[2]))
        surface_height_used = bool(mf_files.get("surface_height_used", False))
        foam_used = bool(mf_files.get("foam_used", False))
        resolved = dict(params)
        resolved.update({
            "start_frame": start_frame,
            "num_frames": int(mf_files["num_frames"]),
            "is_loop": bool(mf_cfg.get("loop", True)),
            "mode": str(mf_cfg.get("mode", params["mode"])),
            "domain_size_m": domain_size_m,
            "depth_m": float(mf_cfg.get("depth_m", params["depth_m"])),
            "ior": float(mf_cfg.get("ior", params["ior"])),
            "dx_m": domain_size_m / float(res_mf),
            "sun_dir": sun_dir,
            "bathymetry_used": bool(mf_files.get("bathymetry_used", False)),
            "height_pattern_first": seq_root / (mf_files["height_pattern"] % start_frame),
            "normal_pattern_first": seq_root / (mf_files["normal_pattern"] % start_frame),
            "caustics_pattern_first": seq_root / (mf_files["caustics_pattern"] % start_frame),
            "surface_height_used": surface_height_used,
            "surface_height_path": (seq_root / mf_files["surface_height_file"]) if surface_height_used else None,
            "foam_used": foam_used,
            "foam_pattern_first": (seq_root / (mf_files["foam_pattern"] % start_frame)) if foam_used else None,
        })
        return resolved, res_mf

    import OpenImageIO as oiio

    _check_direct_exr(oiio, params["height_pattern_first"], "height")
    _check_direct_exr(oiio, params["normal_pattern_first"], "normal")
    _check_direct_exr(oiio, params["caustics_pattern_first"], "caustics")
    if params["surface_height_used"] or params["surface_height_path"] is not None:
        _check_direct_exr(oiio, params["surface_height_path"], "surface_height")
    if params["foam_used"] or params["foam_pattern_first"] is not None:
        _check_direct_exr(oiio, params["foam_pattern_first"], "foam")
    return dict(params), None


def _check_secondary_compatibility(resolved: dict, primary_res_mf: int | None, secondary_manifest: dict) -> tuple[dict, dict]:
    sf_files = secondary_manifest["files"]
    sf_cfg = secondary_manifest["config"]
    sec_sf = int(sf_files["start_frame"])
    sec_nf = int(sf_files["num_frames"])
    sec_res = int(sf_cfg["resolution"])
    sec_dom = float(sf_cfg.get("domain_size_m", resolved["domain_size_m"]))
    sec_mode = str(sf_cfg.get("mode", resolved["mode"]))
    sec_loop = bool(sf_cfg.get("loop", resolved["is_loop"]))
    sec_depth = float(sf_cfg.get("depth_m", resolved["depth_m"]))
    sec_bathy = bool(sf_files.get("bathymetry_used", False))
    sec_surf = bool(sf_files.get("surface_height_used", False))

    checks = [
        (sec_sf != int(resolved["start_frame"]) or sec_nf != int(resolved["num_frames"]),
         f"Secondary sequence frame range ({sec_sf}, {sec_nf}) != primary ({resolved['start_frame']}, {resolved['num_frames']})."),
        (primary_res_mf is not None and sec_res != primary_res_mf,
         f"Secondary sequence resolution ({sec_res}) != primary ({primary_res_mf})."),
        (abs(sec_dom - float(resolved["domain_size_m"])) > 1e-6,
         f"Secondary sequence domain_size_m ({sec_dom}) != primary ({resolved['domain_size_m']})."),
        (sec_mode != str(resolved["mode"]),
         f"Secondary sequence mode ({sec_mode!r}) != primary ({resolved['mode']!r})."),
        (sec_loop != bool(resolved["is_loop"]),
         f"Secondary sequence loop ({sec_loop}) != primary ({resolved['is_loop']})."),
        (abs(sec_depth - float(resolved["depth_m"])) > 1e-6,
         f"Secondary sequence depth_m ({sec_depth}) != primary ({resolved['depth_m']})."),
        (sec_bathy != bool(resolved["bathymetry_used"]),
         f"Secondary sequence bathymetry_used ({sec_bathy}) != primary ({resolved['bathymetry_used']})."),
        (sec_surf != bool(resolved["surface_height_used"]),
         f"Secondary sequence surface_height_used ({sec_surf}) != primary ({resolved['surface_height_used']})."),
    ]
    for bad, msg in checks:
        if bad:
            raise ValueError(msg)

    pri_manifest = resolved["manifest"]
    pri_bathy_sha = pri_manifest["files"].get("bathymetry_sha256") if pri_manifest is not None else None
    sec_bathy_sha = sf_files.get("bathymetry_sha256")
    if pri_bathy_sha is not None and sec_bathy_sha is not None and str(pri_bathy_sha) != str(sec_bathy_sha):
        raise ValueError(
            f"Secondary sequence bathymetry_sha256 ({sec_bathy_sha!r}) != primary ({pri_bathy_sha!r})."
        )
    return sf_files, sf_cfg


def _resolve_secondary_assets(sn, resolved: dict, primary_res_mf: int | None) -> tuple[Path | str | None, Vector | None, float | None]:
    sec_mf = resolved["secondary_manifest"]
    sec_dir = resolved["secondary_seq_dir"]
    sec_pat = resolved["secondary_caustics_pattern_first"]
    if (sec_mf is None) != (sec_dir is None):
        raise ValueError("secondary_manifest and secondary_seq_dir must both be supplied together (or both omitted).")
    if sec_mf is not None and sec_dir is not None:
        sn.validate_declared_exr_assets(sec_dir, sec_mf, require_foam=False)
        sf_files, sf_cfg = _check_secondary_compatibility(resolved, primary_res_mf, sec_mf)
        secondary_ior = float(sf_cfg.get("ior", resolved["ior"]))
        secondary_sun_dir_unit = None
        if isinstance(sf_cfg.get("sun_dir"), (list, tuple)) and len(sf_cfg["sun_dir"]) == 3:
            sd2 = sf_cfg["sun_dir"]
            secondary_sun_dir_unit = sn._normalize_sun_dir((float(sd2[0]), float(sd2[1]), float(sd2[2])))
        return Path(sec_dir) / (sf_files["caustics_pattern"] % int(sf_files["start_frame"])), secondary_sun_dir_unit, secondary_ior

    if sec_pat is not None:
        import OpenImageIO as oiio

        _check_direct_exr(oiio, sec_pat, "secondary caustics")
    return sec_pat, None, None


def _resolve_effective_projection_mode(
    sn,
    floor_obj,
    *,
    projection_mode: str,
    cx: float,
    cy: float,
    z_water: float,
    depth_m: float,
    offshore_fade_end_m: float,
    bathymetry_used: bool,
    non_planar_water: bool,
    allow_planar_gobo_on_bathymetry: bool,
) -> tuple[str, list[str]]:
    if floor_obj is None or projection_mode not in ("GOBO_PLUS_ABSORPTION", "LIGHT_GOBO"):
        return projection_mode, []
    floor_corners = sn._world_bbox_corners(floor_obj)
    floor_max_z = max((c.z for c in floor_corners), default=z_water - depth_m)
    emergent = floor_max_z > (z_water + 1e-3)
    fade_oversized = float(offshore_fade_end_m) > 0.0 and any(
        math.hypot(c.x - cx, c.y - cy) > float(offshore_fade_end_m) + 1e-3
        for c in floor_corners
    )
    if fade_oversized:
        return "SHADER_PROJECTION", [
            (
                f"Auto-switched projection_mode from '{projection_mode}' to 'SHADER_PROJECTION' "
                f"because floor '{floor_obj.name}' extends beyond offshore_fade_end_m="
                f"{float(offshore_fade_end_m):.2f}m (prevents dark cutoffs outside the gobo fade box)."
            )
        ]
    if (bathymetry_used or emergent or non_planar_water) and not allow_planar_gobo_on_bathymetry:
        if bathymetry_used:
            reason = "bathymetry"
        elif non_planar_water:
            reason = "non-planar water surface"
        else:
            reason = "emergent floor geometry above water plane"
        return "SHADER_PROJECTION", [
            (
                f"Auto-switched projection_mode from '{projection_mode}' to 'SHADER_PROJECTION' "
                f"due to {reason}. Set allow_planar_gobo_on_bathymetry=True to override."
            )
        ]
    return projection_mode, []


def _load_rig_images(sn, water_obj, rig_id: str, resolved: dict, sec_pat) -> dict:
    kw = {
        "start_frame": resolved["start_frame"],
        "num_frames": resolved["num_frames"],
        "is_loop": resolved["is_loop"],
        "rig_id": rig_id,
        "owner_obj": water_obj,
    }
    prefix = f"{_MANAGED_IMG_PREFIX}"
    rid8 = rig_id[:8]
    images = {
        "height_img": sn.load_or_refresh_exr_sequence(f"{prefix}height_{rid8}", resolved["height_pattern_first"], kind="height", **kw),
        "normal_img": sn.load_or_refresh_exr_sequence(f"{prefix}normal_{rid8}", resolved["normal_pattern_first"], kind="normal", **kw),
        "caustics_img": sn.load_or_refresh_exr_sequence(f"{prefix}caustics_{rid8}", resolved["caustics_pattern_first"], kind="caustics", **kw),
        "secondary_caustics_img": (
            sn.load_or_refresh_exr_sequence(f"{prefix}caustics2_{rid8}", sec_pat, kind="caustics", **kw)
            if sec_pat is not None
            else None
        ),
        "surface_height_img": None,
        "foam_img": None,
    }
    sh_path = resolved["surface_height_path"]
    if sh_path is not None and Path(sh_path).is_file():
        images["surface_height_img"] = sn.load_or_refresh_exr_single(
            f"{prefix}surface_height_{rid8}", Path(sh_path), kind="surface_height", rig_id=rig_id, owner_obj=water_obj
        )
    fm_path = resolved["foam_pattern_first"]
    if fm_path is not None and Path(fm_path).is_file():
        images["foam_img"] = sn.load_or_refresh_exr_sequence(f"{prefix}foam_{rid8}", Path(fm_path), kind="foam", **kw)
    return images


def _same_mod(a, b) -> bool:
    """Compare two Blender modifier RNA wrappers reliably."""
    if a is None or b is None:
        return False
    if a == b:
        return True
    try:
        return int(a.persistent_uid) == int(b.persistent_uid)
    except Exception as exc:  # noqa: BLE001
        _log.debug("Failed comparing modifier persistent_uid: %s", exc)
        return False


def _max_subdiv_level(fountain_rigs, mesh_data, base_other_lvl: int, max_lvl: int) -> int:
    best_lvl = 0
    for lvl in range(max_lvl + 1):
        if fountain_rigs.estimate_subdiv_faces(mesh_data, base_other_lvl + lvl) <= _MAX_WATER_SUBDIV_FACES:
            best_lvl = lvl
        else:
            break
    return best_lvl


def _ensure_water_subsurf(water_obj, *, enabled: bool) -> str | None:
    if not enabled:
        own_mod.remove_managed_subsurf_modifier(water_obj)
        return None
    from . import fountain_rigs

    fountain_rigs.persist_legacy_impact_uids(water_obj)
    mod = own_mod.find_managed_subsurf_modifier(water_obj)
    if (
        mod is None
        and own_mod.has_stored_uid(water_obj, own_mod.KEY_WATER_SUBSURF_UID)
        and own_mod.has_water_subsurf_candidate(water_obj)
    ):
        return (
            f"Skipped creating HoY_Water_Subsurf on '{water_obj.name}' because "
            f"'{own_mod.KEY_WATER_SUBSURF_UID}' is unresolved alongside an existing "
            f"HoY_Water_Subsurf Simple Subsurf modifier; remove or rename it manually before rebuilding."
        )
    impact_sub = fountain_rigs._find_managed_impact_subdiv(water_obj)
    base_faces = max(1, len(water_obj.data.polygons))
    other_lvl = sum(
        max(int(m.levels), int(m.render_levels))
        for m in water_obj.modifiers
        if m.type == "SUBSURF"
        and (m.show_viewport or m.show_render)
        and not _same_mod(m, mod)
        and not _same_mod(m, impact_sub)
    )
    best_lvl = _max_subdiv_level(fountain_rigs, water_obj.data, other_lvl, 5)
    warnings_out: list[str] = []
    if impact_sub is not None:
        imp_req = max(int(impact_sub.levels), int(impact_sub.render_levels))
        imp_best = _max_subdiv_level(fountain_rigs, water_obj.data, other_lvl + best_lvl, imp_req)
        if imp_best == 0:
            water_obj.modifiers.remove(impact_sub)
            if fountain_rigs.KEY_IMPACT_SUBDIV_UID in water_obj:
                del water_obj[fountain_rigs.KEY_IMPACT_SUBDIV_UID]
            warnings_out.append(
                f"Removed managed HoY_ImpactSubdiv on '{water_obj.name}' before applying water subdivision "
                f"to stay within {_MAX_WATER_SUBDIV_FACES:,}-face budget."
            )
        elif imp_best < imp_req:
            impact_sub.levels = imp_best
            impact_sub.render_levels = imp_best
            warnings_out.append(
                f"Pre-clamped HoY_ImpactSubdiv from {imp_req} to {imp_best} on '{water_obj.name}' "
                f"for combined {_MAX_WATER_SUBDIV_FACES:,}-face budget."
            )
    if best_lvl == 0:
        if mod is not None:
            own_mod.remove_managed_subsurf_modifier(water_obj)
        warnings_out.append(
            f"Skipped managed HoY_Water_Subsurf on '{water_obj.name}' to stay within "
            f"{_MAX_WATER_SUBDIV_FACES:,}-face budget (base_faces={base_faces}, existing_subsurf={other_lvl})."
        )
        return " ".join(warnings_out)
    if mod is None:
        mod = water_obj.modifiers.new("HoY_Water_Subsurf", type="SUBSURF")
        water_obj[own_mod.KEY_WATER_SUBSURF_UID] = int(mod.persistent_uid)
    mod.subdivision_type = "SIMPLE"
    mod.render_levels = best_lvl
    mod.levels = min(4, best_lvl)
    if best_lvl < 5:
        warnings_out.append(
            f"Clamped HoY_Water_Subsurf render level from 5 to {best_lvl} on '{water_obj.name}' "
            f"(base_faces={base_faces}, existing_subsurf={other_lvl}, budget={_MAX_WATER_SUBDIV_FACES:,})."
        )
    sub_idx = water_obj.modifiers.find(mod.name)
    earliest = len(water_obj.modifiers)
    for blocker in (
        own_mod.find_managed_spray_modifier(water_obj),
        fountain_rigs._find_managed_impact_ripples(water_obj),
    ):
        if blocker is not None:
            b_idx = water_obj.modifiers.find(blocker.name)
            if b_idx >= 0:
                earliest = min(earliest, b_idx)
    if earliest < sub_idx:
        water_obj.modifiers.move(sub_idx, earliest)
    return " ".join(warnings_out) if warnings_out else None
