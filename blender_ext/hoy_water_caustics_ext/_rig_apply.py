"""Orchestration for assembling and updating the complete managed water caustic rig."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import bpy
from mathutils import Vector

from . import _gobo_light as gobo_mod
from . import _rig_apply_tx as tx_mod
from . import _rig_ownership as own_mod
from . import _rig_preflight as pre_mod

_APPLY_RIG_OPTION_DEFAULTS: dict[str, Any] = {
    "gobo_sun_energy": 5.0,
    "gobo_spread_deg": gobo_mod.MIN_GPU_SAFE_SPREAD_DEG,
    "gobo_auto_sharpness": True,
    "allow_planar_gobo_on_bathymetry": False,
    "bathymetry_used": False,
    "surface_height_path": None,
    "surface_height_used": False,
    "foam_pattern_first": None,
    "foam_used": False,
    "foam_strength": 0.85,
    "shore_foam_strength": 0.85,
    "foam_color": (0.94, 0.96, 0.98),
    "foam_roughness": 0.45,
    "use_true_displacement": False,
    "caustic_strength": 1.0,
    "absorption_rgb": (0.22, 0.055, 0.035),
    "absorption_density": 1.0,
    "splice_into_existing_material": False,
    "splice_apply_absorption": True,
    "splice_into_existing_water": False,
    "water_normal_blend": 0.85,
    "water_shader_style": "GLASS",
    "tile_world_xy": False,
    "offshore_fade_start_m": 0.0,
    "offshore_fade_end_m": 0.0,
    "target_materials": None,
    "receiver_collection": None,
    "secondary_caustics_pattern_first": None,
    "secondary_manifest": None,
    "secondary_seq_dir": None,
    "caustic_golden_mix": 0.0,
    "caustic_contrast": 1.0,
    "caustic_camera_max_peak": 0.0,
    "fix_open_sheet_normals": False,
}


def _resolve_apply_options(options: dict[str, Any]) -> dict[str, Any]:
    for key in options:
        if key not in _APPLY_RIG_OPTION_DEFAULTS:
            raise TypeError(f"apply_water_caustic_rig() got an unexpected keyword argument '{key}'")
    return {**_APPLY_RIG_OPTION_DEFAULTS, **options}

_APPLY_PARAM_KEYS = frozenset({
    "height_pattern_first", "normal_pattern_first", "caustics_pattern_first",
    "start_frame", "num_frames", "is_loop", "domain_size_m", "depth_m", "dx_m",
    "mode", "ior", "sun_obj", "sun_dir", "gobo_sun_energy", "gobo_spread_deg",
    "gobo_auto_sharpness", "bathymetry_used", "surface_height_path",
    "surface_height_used", "foam_pattern_first", "foam_used", "foam_strength",
    "shore_foam_strength", "foam_color", "foam_roughness", "use_true_displacement",
    "caustic_strength", "absorption_rgb", "absorption_density", "manifest",
    "seq_dir", "splice_into_existing_material", "splice_apply_absorption",
    "splice_into_existing_water", "water_normal_blend", "tile_world_xy",
    "offshore_fade_start_m", "offshore_fade_end_m", "target_materials",
    "receiver_collection", "secondary_caustics_pattern_first",
    "secondary_manifest", "secondary_seq_dir", "caustic_golden_mix",
    "caustic_contrast", "caustic_camera_max_peak",
})


def _build_and_bind_water(
    sn,
    cs_mod,
    water_obj,
    rig_id: str,
    images: dict,
    resolved: dict,
    cx: float,
    cy: float,
    existing_water_mat,
    old_water_splice_mat,
    warnings: list[str],
):
    common_kw = {
        "height_img": images["height_img"],
        "normal_img": images["normal_img"],
        "cx": cx,
        "cy": cy,
        "domain_size_m": resolved["domain_size_m"],
        "mode": resolved["mode"],
        "ior": resolved["ior"],
        "start_frame": resolved["start_frame"],
        "num_frames": resolved["num_frames"],
        "is_loop": resolved["is_loop"],
        "use_true_displacement": resolved["use_true_displacement"],
        "foam_img": images["foam_img"],
        "foam_strength": resolved["foam_strength"],
        "shore_foam_strength": resolved["shore_foam_strength"],
        "foam_color": resolved["foam_color"],
        "foam_roughness": resolved["foam_roughness"],
        "tile_world_xy": resolved["tile_world_xy"],
        "offshore_fade_start_m": resolved["offshore_fade_start_m"],
        "offshore_fade_end_m": resolved["offshore_fade_end_m"],
        "rig_id": rig_id,
    }
    use_splice = False
    if resolved["splice_into_existing_water"]:
        orig_water_mat = cs_mod.resolve_canonical_water_source_material(water_obj)
        if orig_water_mat is None or getattr(orig_water_mat, "node_tree", None) is None:
            warnings.append(
                f"Water '{water_obj.name}' has no node-based source material to splice; "
                "falling back to generated water material."
            )
        else:
            use_splice = True
            water_mat = cs_mod.build_spliced_water_material(
                f"HoY_WaterSplice_{rig_id[:8]}",
                orig_water_mat=orig_water_mat,
                water_normal_blend=resolved["water_normal_blend"],
                **common_kw,
            )
    if not use_splice:
        water_mat = sn.build_water_material(
            f"HoY_WaterMat_{rig_id[:8]}",
            water_shader_style=resolved["style_u"],
            existing_mat=(None if old_water_splice_mat is not None else existing_water_mat),
            **common_kw,
        )
    own_mod.bind_water_managed_material(water_obj, water_mat)
    subsurf_warn = sn._ensure_water_subsurf(water_obj, enabled=resolved["use_true_displacement"])
    if subsurf_warn:
        warnings.append(subsurf_warn)
    return water_mat


def _refresh_or_retire_spray(water_obj, images: dict, resolved: dict, cx: float, cy: float, warnings: list[str]) -> None:
    foam_img = images["foam_img"]
    if foam_img is not None:
        from . import fountain_rigs, gn_ripples

        existing_spray_mod = gn_ripples.resolve_spray_modifier_for_rebuild(water_obj)
        if existing_spray_mod is None:
            return
        water_obj[own_mod.KEY_WATER_SPRAY_UID] = int(existing_spray_mod.persistent_uid)
        gn_ripples.refresh_gn_spray_rig_inputs(
            water_obj,
            existing_spray_mod,
            foam_img=foam_img,
            cx=cx,
            cy=cy,
            domain_size_m=resolved["domain_size_m"],
            mode=resolved["mode"],
            start_frame=resolved["start_frame"],
            num_frames=resolved["num_frames"],
            is_loop=resolved["is_loop"],
            offshore_fade_end_m=resolved["offshore_fade_end_m"],
            tile_world_xy=resolved["tile_world_xy"],
        )
        fountain_rigs._position_impact_ripples_modifier(water_obj)
        return

    if own_mod.find_managed_spray_modifier(water_obj) is not None:
        own_mod.remove_managed_spray_modifier(water_obj)
        warnings.append(
            f"Removed managed spray modifier on '{water_obj.name}' because the applied bake has no foam sequence."
        )
    elif (
        own_mod.has_stored_uid(water_obj, own_mod.KEY_WATER_SPRAY_UID)
        and own_mod.has_managed_spray_candidate(water_obj)
    ):
        warnings.append(
            f"Retained managed spray modifier on '{water_obj.name}' because "
            f"'{own_mod.KEY_WATER_SPRAY_UID}' is unresolved and the applied bake has no foam sequence; "
            "remove or rebuild the spray rig manually."
        )


def _stage_splice_ng(cs_mod, tx: dict, canon_name: str, **ng_kwargs):
    existing_ng = bpy.data.node_groups.get(canon_name)
    if existing_ng is not None:
        new_ng = cs_mod.build_caustic_splice_node_group(
            f"{canon_name}_staging", force_new=True, **ng_kwargs
        )
        tx["staged_splice_ngs"].append((new_ng, canon_name, existing_ng))
        return new_ng
    return cs_mod.build_caustic_splice_node_group(canon_name, **ng_kwargs)


def _build_phase1_assets(
    sn,
    cs_mod,
    tx: dict,
    scene,
    water_obj,
    floor_obj,
    rig_id: str,
    effective_mode: str,
    wants_splice: bool,
    floor_proj_en: bool,
    images: dict,
    resolved: dict,
    cx: float,
    cy: float,
    z_water: float,
    sun_dir_unit: Vector,
    secondary_sun_dir_unit: Vector,
    secondary_ior: float,
    existing_floor_mat,
    warnings: list[str],
):
    gobo_obj = None
    if effective_mode in ("LIGHT_GOBO", "GOBO_PLUS_ABSORPTION"):
        gobo_obj, g_warns = sn.build_or_update_gobo_light(
            scene, water_obj, floor_obj, rig_id,
            caustics_img=images["caustics_img"],
            secondary_caustics_img=images["secondary_caustics_img"],
            cx=cx, cy=cy, z_water=z_water,
            domain_size_m=resolved["domain_size_m"], depth_m=resolved["depth_m"],
            dx_m=resolved["dx_m"], mode=resolved["mode"],
            sun_obj=resolved["sun_obj"], sun_dir_unit=sun_dir_unit,
            gobo_sun_energy=resolved["gobo_sun_energy"],
            gobo_spread_deg=resolved["gobo_spread_deg"],
            gobo_auto_sharpness=resolved["gobo_auto_sharpness"],
            start_frame=resolved["start_frame"], num_frames=resolved["num_frames"],
            is_loop=resolved["is_loop"], caustic_strength=resolved["caustic_strength"],
            caustic_golden_mix=resolved["caustic_golden_mix"],
            caustic_camera_max_peak=resolved["caustic_camera_max_peak"],
            tile_world_xy=resolved["tile_world_xy"],
            offshore_fade_start_m=resolved["offshore_fade_start_m"],
            offshore_fade_end_m=resolved["offshore_fade_end_m"],
            old_data_out=tx["old_gobo_data_to_remove"],
        )
        warnings.extend(g_warns)

    floor_mat = None
    splice_existing = resolved["splice_into_existing_material"]
    if (
        effective_mode in ("GOBO_PLUS_ABSORPTION", "SHADER_PROJECTION")
        and floor_obj is not None
        and floor_obj.type == "MESH"
        and not splice_existing
    ):
        same_floor_owner = (
            floor_obj.get(own_mod.KEY_FLOOR_RIG_ID) == rig_id
            and floor_obj.get(own_mod.KEY_FLOOR_OWNER_OBJ) is water_obj
        )
        raw_slot_idx = (
            int(own_mod._get_prop(floor_obj, own_mod.KEY_FLOOR_ORIG_SLOT_IDX, 0))
            if same_floor_owner
            else int(getattr(floor_obj, "active_material_index", 0))
        )
        f_slot_idx = max(0, min(raw_slot_idx, max(0, len(floor_obj.material_slots) - 1)))
        f_slot_mat = floor_obj.material_slots[f_slot_idx].material if len(floor_obj.material_slots) > 0 else None
        orig_floor_mat = cs_mod._resolve_slot_original_material(floor_obj, f_slot_idx, f_slot_mat, rig_id)
        floor_mat = sn.build_floor_material(
            f"HoY_FloorMat_{rig_id[:8]}",
            orig_mat=orig_floor_mat,
            caustics_img=images["caustics_img"],
            secondary_caustics_img=images["secondary_caustics_img"],
            secondary_sun_dir_unit=secondary_sun_dir_unit,
            secondary_ior=secondary_ior,
            cx=cx, cy=cy, z_water=z_water,
            domain_size_m=resolved["domain_size_m"], depth_m=resolved["depth_m"],
            mode=resolved["mode"], sun_dir_unit=sun_dir_unit, ior=resolved["ior"],
            start_frame=resolved["start_frame"], num_frames=resolved["num_frames"],
            is_loop=resolved["is_loop"], bathymetry_used=resolved["bathymetry_used"],
            caustic_strength=(resolved["caustic_strength"] if effective_mode == "SHADER_PROJECTION" else 0.0),
            caustic_golden_mix=resolved["caustic_golden_mix"],
            caustic_contrast=resolved["caustic_contrast"],
            caustic_camera_max_peak=resolved["caustic_camera_max_peak"],
            absorption_rgb=resolved["absorption_rgb"],
            absorption_density=resolved["absorption_density"],
            shader_projection_enabled=(effective_mode == "SHADER_PROJECTION"),
            surface_height_img=images["surface_height_img"],
            tile_world_xy=resolved["tile_world_xy"],
            offshore_fade_start_m=resolved["offshore_fade_start_m"],
            offshore_fade_end_m=resolved["offshore_fade_end_m"],
            projection_mode=effective_mode, owner_obj=water_obj,
            existing_mat=existing_floor_mat, rig_id=rig_id,
        )

    splice_ng_full = None
    splice_ng_absorb = None
    if wants_splice:
        base_kw = {
            "rig_id": rig_id, "owner_obj": water_obj,
            "caustics_img": images["caustics_img"],
            "secondary_caustics_img": images["secondary_caustics_img"],
            "cx": cx, "cy": cy, "z_water": z_water,
            "domain_size_m": resolved["domain_size_m"], "depth_m": resolved["depth_m"],
            "mode": resolved["mode"], "sun_dir_unit": sun_dir_unit,
            "secondary_sun_dir_unit": secondary_sun_dir_unit,
            "ior": resolved["ior"], "secondary_ior": secondary_ior,
            "start_frame": resolved["start_frame"], "num_frames": resolved["num_frames"],
            "is_loop": resolved["is_loop"], "bathymetry_used": resolved["bathymetry_used"],
            "projection_mode": effective_mode,
            "caustic_golden_mix": resolved["caustic_golden_mix"],
            "caustic_contrast": resolved["caustic_contrast"],
            "caustic_camera_max_peak": resolved["caustic_camera_max_peak"],
            "absorption_rgb": resolved["absorption_rgb"],
            "absorption_density": resolved["absorption_density"],
            "splice_apply_absorption": resolved["splice_apply_absorption"],
            "surface_height_img": images["surface_height_img"],
            "tile_world_xy": resolved["tile_world_xy"],
            "offshore_fade_start_m": resolved["offshore_fade_start_m"],
            "offshore_fade_end_m": resolved["offshore_fade_end_m"],
        }
        need_full = bool(
            (splice_existing and floor_proj_en)
            or resolved["receiver_collection"] is not None
            or bool(resolved["target_materials"])
        )
        need_absorb = bool(splice_existing and effective_mode == "GOBO_PLUS_ABSORPTION")
        if need_full:
            splice_ng_full = _stage_splice_ng(
                cs_mod, tx, f"HoY_CausticSplice_{rig_id[:8]}",
                caustic_strength=resolved["caustic_strength"],
                shader_projection_enabled=True, **base_kw,
            )
        if need_absorb:
            splice_ng_absorb = _stage_splice_ng(
                cs_mod, tx, f"HoY_CausticAbsorbSplice_{rig_id[:8]}",
                caustic_strength=0.0,
                shader_projection_enabled=False, **base_kw,
            )
    return gobo_obj, floor_mat, splice_ng_full, splice_ng_absorb


def _retire_prev_receivers(cs_mod, tx: dict, water_obj, floor_obj, prev_floor, rig_id: str, warnings: list[str]) -> None:
    for obj in list(bpy.data.objects):
        if own_mod.KEY_RECV_SLOT_COUNT in obj or own_mod.KEY_RECV_RIG_ID in obj:
            if obj is not water_obj and obj is not floor_obj and obj is not prev_floor:
                tx["prev_recv_snaps"].append(tx_mod._snap_obj_state(obj))
            _cnt, fm, w_r = own_mod.restore_receiver_slots(obj, rig_id=rig_id, owner_obj=water_obj)
            tx["prev_freed_recv"].extend(fm)
            warnings.extend(w_r)
    for mat in list(bpy.data.materials):
        if (
            str(mat.get(own_mod.KEY_MAT_SPLICE_RIG_ID, "")) != rig_id
            or mat.get(own_mod.KEY_MAT_SPLICE_OWNER) is not water_obj
        ):
            continue
        nt_old = getattr(mat, "node_tree", None)
        if nt_old is not None:
            prev_ng_ref = next(
                (
                    nd.node_tree
                    for nd in nt_old.nodes
                    if cs_mod._is_splice_group_node(nd, rig_id=rig_id)
                    and getattr(nd, "node_tree", None) is not None
                ),
                None,
            )
            if prev_ng_ref is not None:
                tx["prev_spliced_mat_state"].append((mat, prev_ng_ref))
        _u, w_u = cs_mod.unsplice_caustics_from_material(
            mat, rig_id=rig_id, owner_obj=water_obj, check_owner=True
        )
        warnings.extend(w_u)


def _restore_owned_floor(tx: dict, target_floor, water_obj, rig_id: str, warnings: list[str], *, defer_sun_key: bool) -> None:
    if target_floor.get(own_mod.KEY_FLOOR_RIG_ID) == rig_id and target_floor.get(own_mod.KEY_FLOOR_OWNER_OBJ) is water_obj:
        recorded_sun = target_floor.get(own_mod.KEY_FLOOR_SUN_OBJ)
        _r, w_list = own_mod.restore_floor_binding(
            target_floor, defer_sun_release=True, freed_mats_out=tx["prev_freed_floor_mats"]
        )
        warnings.extend(w_list)
        if defer_sun_key and recorded_sun is not None:
            tx["deferred_floor_releases"].append((target_floor, recorded_sun))
    elif defer_sun_key:
        f_sun = target_floor.get(own_mod.KEY_FLOOR_SUN_OBJ)
        if f_sun is not None:
            tx["deferred_floor_releases"].append((target_floor, f_sun))


def _retire_mode_floor_and_gobos(
    tx: dict,
    *,
    effective_mode: str,
    water_obj,
    floor_obj,
    prev_floor,
    prev_gobo,
    floor_mat,
    rig_id: str,
    splice_existing: bool,
    warnings: list[str],
) -> None:
    if effective_mode == "LIGHT_GOBO":
        if prev_floor is not None:
            _restore_owned_floor(
                tx, prev_floor, water_obj, rig_id, warnings, defer_sun_key=(prev_floor is not floor_obj)
            )
        return

    if effective_mode == "GOBO_PLUS_ABSORPTION":
        if prev_floor is not None and prev_floor is not floor_obj:
            _restore_owned_floor(tx, prev_floor, water_obj, rig_id, warnings, defer_sun_key=True)
        if floor_obj is not None and floor_obj.type == "MESH":
            if splice_existing:
                _restore_owned_floor(tx, floor_obj, water_obj, rig_id, warnings, defer_sun_key=False)
            else:
                warnings.extend(own_mod.bind_floor_managed_material(floor_obj, water_obj, rig_id, floor_mat))
        return

    # SHADER_PROJECTION
    if prev_gobo is not None and prev_gobo.get(own_mod.KEY_GOBO_OWNER_OBJ) is water_obj:
        tx["gobos_to_remove"].append(prev_gobo)
    _floors_old, gobos_old = own_mod.find_rig_objects_for_id(rig_id)
    for g_old in gobos_old:
        if g_old.get(own_mod.KEY_GOBO_OWNER_OBJ) is water_obj and g_old not in tx["gobos_to_remove"]:
            tx["gobos_to_remove"].append(g_old)
    if prev_floor is not None and prev_floor is not floor_obj:
        _restore_owned_floor(tx, prev_floor, water_obj, rig_id, warnings, defer_sun_key=True)
    if floor_obj is not None and floor_obj.type == "MESH":
        if splice_existing:
            _restore_owned_floor(tx, floor_obj, water_obj, rig_id, warnings, defer_sun_key=True)
        else:
            warnings.extend(own_mod.bind_floor_managed_material(floor_obj, water_obj, rig_id, floor_mat))
    else:
        warnings.append(
            f"No Floor object set for SHADER_PROJECTION on '{water_obj.name}'; applied water shader only (no floor caustics created)."
        )


def _new_tx_state(scene, water_obj, floor_obj, prev_floor, prev_gobo, existing_water_mat) -> dict:
    old_water_splice_mat = (
        existing_water_mat
        if (existing_water_mat is not None and bool(existing_water_mat.get("hoy_water_water_splice")))
        else None
    )
    return {
        "water_snap": tx_mod._snap_obj_state(water_obj),
        "floor_snap": tx_mod._snap_obj_state(floor_obj),
        "prev_floor_snap": tx_mod._snap_obj_state(prev_floor) if (prev_floor is not None and prev_floor is not floor_obj) else None,
        "gobo_snap": gobo_mod._snapshot_gobo_state(prev_gobo, scene) if (prev_gobo is not None and own_mod._is_valid_datablock(prev_gobo)) else None,
        "objs_before": set(bpy.data.objects),
        "lights_before": set(bpy.data.lights),
        "mats_before": set(bpy.data.materials),
        "ngs_before": set(bpy.data.node_groups),
        "old_water_splice_mat": old_water_splice_mat,
        "prev_freed_recv": [],
        "prev_freed_floor_mats": [],
        "deferred_floor_releases": [],
        "prev_recv_snaps": [],
        "prev_spliced_mat_state": [],
        "sun_ll_snaps": {},
        "floor_ll_snaps": [],
        "splice_journal": {},
        "gobos_to_remove": [],
        "old_gobo_data_to_remove": [],
        "staged_splice_ngs": [],
    }


def _preflight_and_prepare_rig(
    sn,
    cs_mod,
    scene,
    water_obj,
    floor_obj,
    params: dict,
    *,
    projection_mode: str,
    allow_planar_gobo_on_bathymetry: bool,
    center_xy,
    fix_open_sheet_normals: bool,
) -> dict:
    resolved, primary_res_mf = pre_mod._resolve_primary_assets(sn, params)
    sec_pat, sec_sun_dir, sec_ior = pre_mod._resolve_secondary_assets(sn, resolved, primary_res_mf)

    if projection_mode in ("GOBO_PLUS_ABSORPTION", "LIGHT_GOBO") and (
        not own_mod.is_obj_live(floor_obj) or floor_obj.type != "MESH"
    ):
        raise ValueError(f"projection_mode '{projection_mode}' requires a distinct, live Mesh floor_obj.")
    if floor_obj is not None:
        own_mod.check_floor_owner_conflict(floor_obj, water_obj)

    non_planar_water = bool(resolved["surface_height_used"] or resolved["surface_height_path"] is not None)
    cx, cy, z_water = cs_mod.resolve_domain_center_and_z(
        water_obj, center_xy=center_xy, use_top_z=(not non_planar_water)
    )
    if resolved["dx_m"] is None:
        resolved["dx_m"] = float(resolved["domain_size_m"]) / 512.0

    effective_mode, warnings = pre_mod._resolve_effective_projection_mode(
        sn, floor_obj, projection_mode=projection_mode, cx=cx, cy=cy, z_water=z_water,
        depth_m=resolved["depth_m"], offshore_fade_end_m=resolved["offshore_fade_end_m"],
        bathymetry_used=resolved["bathymetry_used"], non_planar_water=non_planar_water,
        allow_planar_gobo_on_bathymetry=allow_planar_gobo_on_bathymetry,
    )
    target_materials = resolved["target_materials"]
    wants_splice = bool(
        resolved["splice_into_existing_material"]
        or resolved["receiver_collection"] is not None
        or bool(target_materials)
    )
    splice_floor_now = bool(resolved["splice_into_existing_material"] and effective_mode != "LIGHT_GOBO")
    floor_proj_en = effective_mode == "SHADER_PROJECTION"

    if wants_splice:
        cs_mod._plan_receiver_assignments(
            water_obj=water_obj, floor_obj=floor_obj, splice_floor=splice_floor_now,
            floor_shader_projection=floor_proj_en, receiver_collection=resolved["receiver_collection"],
            target_materials=target_materials, rig_id=str(water_obj.get(own_mod.KEY_WATER_RIG_ID) or ""),
        )

    if resolved["foam_pattern_first"] is not None and Path(resolved["foam_pattern_first"]).is_file():
        from . import gn_ripples

        preflight_spray_mod = gn_ripples.resolve_spray_modifier_for_rebuild(water_obj)
        if preflight_spray_mod is not None:
            gn_ripples.validate_spray_refresh_budget(
                water_obj, preflight_spray_mod, cx=cx, cy=cy,
                offshore_fade_end_m=resolved["offshore_fade_end_m"],
            )

    own_mod.reconcile_orphaned_rigs(scene=scene)
    if target_materials and any(m is not None and not own_mod._is_valid_datablock(m) for m in target_materials):
        raise ValueError(
            "An explicit target_materials entry is no longer valid after orphan "
            "reconciliation (it may have been an orphaned managed material copy)."
        )

    if resolved["tile_world_xy"] and resolved["mode"] == "bounded":
        warnings.append(
            "tile_world_xy=True with mode='bounded' forces REPEAT extension and disables "
            "the [0,1]^2 bounds mask; use mode='periodic' for seamless tile edges."
        )
    norm_res = cs_mod.ensure_open_water_upward_normals(water_obj, fix=bool(fix_open_sheet_normals))
    if norm_res.get("warning"):
        warnings.append(norm_res["warning"])

    rig_id, was_duplicate = own_mod.resolve_water_rig_id(water_obj)
    if was_duplicate:
        warnings.append(f"Detected duplicate water object '{water_obj.name}'; assigned fresh rig ID.")
        if wants_splice:
            cs_mod._plan_receiver_assignments(
                water_obj=water_obj, floor_obj=floor_obj, splice_floor=splice_floor_now,
                floor_shader_projection=floor_proj_en, receiver_collection=resolved["receiver_collection"],
                target_materials=target_materials, rig_id=rig_id,
            )

    sun_obj = resolved["sun_obj"]
    sun_dir_unit = sn._sun_dir_from_object(sun_obj) if sun_obj is not None else sn._normalize_sun_dir(resolved["sun_dir"])
    return {
        "resolved": resolved,
        "sec_pat": sec_pat,
        "cx": cx,
        "cy": cy,
        "z_water": z_water,
        "effective_mode": effective_mode,
        "warnings": warnings,
        "wants_splice": wants_splice,
        "splice_floor_now": splice_floor_now,
        "floor_proj_en": floor_proj_en,
        "rig_id": rig_id,
        "sun_dir_unit": sun_dir_unit,
        "secondary_sun_dir_unit": sec_sun_dir if sec_sun_dir is not None else sun_dir_unit,
        "secondary_ior": sec_ior if sec_ior is not None else float(resolved["ior"]),
    }


def apply_water_caustic_rig(
    scene,
    water_obj,
    floor_obj,
    *,
    height_pattern_first: str | Path,
    normal_pattern_first: str | Path,
    caustics_pattern_first: str | Path,
    start_frame: int = 1,
    num_frames: int = 56,
    is_loop: bool = True,
    domain_size_m: float = 4.0,
    depth_m: float = 1.4,
    dx_m: float | None = None,
    mode: str = "periodic",
    ior: float = 1.333,
    sun_obj=None,
    sun_dir: tuple[float, float, float] = (0.25, -0.20, -0.947),
    projection_mode: str = "GOBO_PLUS_ABSORPTION",
    manifest: dict | None = None,
    seq_dir: str | Path | None = None,
    apply_h3_cycles_preset: bool = True,
    cpu_only: bool = False,
    center_xy: tuple[float, float] | None = None,
    **options: Any,
) -> dict:
    """Assemble or update the complete managed water caustic rig."""
    from . import _caustic_splice as cs_mod
    from . import _lighting_sync as ls_mod
    from . import shader_nodes as sn

    opts = _resolve_apply_options(options)
    style_u = pre_mod._validate_apply_inputs(
        water_obj, floor_obj, projection_mode, opts["water_shader_style"],
        opts["offshore_fade_start_m"], opts["offshore_fade_end_m"],
    )
    target_materials = list(opts["target_materials"]) if opts["target_materials"] is not None else None
    opts["target_materials"] = target_materials
    receiver_collection = opts["receiver_collection"]
    splice_into_existing_material = opts["splice_into_existing_material"]
    splice_into_existing_water = opts["splice_into_existing_water"]
    if getattr(bpy.context, "view_layer", None) is not None:
        bpy.context.view_layer.update()

    merged = {
        **opts,
        "height_pattern_first": height_pattern_first,
        "normal_pattern_first": normal_pattern_first,
        "caustics_pattern_first": caustics_pattern_first,
        "start_frame": start_frame,
        "num_frames": num_frames,
        "is_loop": is_loop,
        "domain_size_m": domain_size_m,
        "depth_m": depth_m,
        "dx_m": dx_m,
        "mode": mode,
        "ior": ior,
        "sun_obj": sun_obj,
        "sun_dir": sun_dir,
        "manifest": manifest,
        "seq_dir": seq_dir,
    }
    params = {k: v for k, v in merged.items() if k in _APPLY_PARAM_KEYS}
    params["style_u"] = style_u
    prep = _preflight_and_prepare_rig(
        sn, cs_mod, scene, water_obj, floor_obj, params,
        projection_mode=projection_mode,
        allow_planar_gobo_on_bathymetry=opts["allow_planar_gobo_on_bathymetry"],
        center_xy=center_xy,
        fix_open_sheet_normals=opts["fix_open_sheet_normals"],
    )
    resolved = prep["resolved"]
    rig_id = prep["rig_id"]
    effective_mode = prep["effective_mode"]
    warnings = prep["warnings"]

    prev_sun = water_obj.get(own_mod.KEY_WATER_SUN_OBJ)
    prev_floor = water_obj.get(own_mod.KEY_WATER_FLOOR_OBJ)
    prev_gobo = water_obj.get(own_mod.KEY_WATER_GOBO_OBJ)
    existing_water_mat = water_obj.get(own_mod.KEY_WATER_MANAGED_MAT)
    existing_floor_mat = (
        floor_obj.get(own_mod.KEY_FLOOR_MANAGED_MAT)
        if (
            floor_obj is not None
            and floor_obj.get(own_mod.KEY_FLOOR_RIG_ID) == rig_id
            and floor_obj.get(own_mod.KEY_FLOOR_OWNER_OBJ) is water_obj
        )
        else None
    )
    tx = _new_tx_state(scene, water_obj, floor_obj, prev_floor, prev_gobo, existing_water_mat)
    gobo_obj = None
    floor_mat = None

    try:
        images = pre_mod._load_rig_images(sn, water_obj, rig_id, resolved, prep["sec_pat"])
        water_mat = _build_and_bind_water(
            sn, cs_mod, water_obj, rig_id, images, resolved, prep["cx"], prep["cy"],
            existing_water_mat, tx["old_water_splice_mat"], warnings,
        )
        _refresh_or_retire_spray(water_obj, images, resolved, prep["cx"], prep["cy"], warnings)

        gobo_obj, floor_mat, splice_ng_full, splice_ng_absorb = _build_phase1_assets(
            sn, cs_mod, tx, scene, water_obj, floor_obj, rig_id, effective_mode,
            prep["wants_splice"], prep["floor_proj_en"], images, resolved,
            prep["cx"], prep["cy"], prep["z_water"], prep["sun_dir_unit"],
            prep["secondary_sun_dir_unit"], prep["secondary_ior"], existing_floor_mat, warnings,
        )

        _retire_prev_receivers(cs_mod, tx, water_obj, floor_obj, prev_floor, rig_id, warnings)
        _retire_mode_floor_and_gobos(
            tx, effective_mode=effective_mode, water_obj=water_obj, floor_obj=floor_obj,
            prev_floor=prev_floor, prev_gobo=prev_gobo, floor_mat=floor_mat, rig_id=rig_id,
            splice_existing=splice_into_existing_material, warnings=warnings,
        )

        spliced_materials_count = 0
        if prep["wants_splice"]:
            receiver_assignments, receiver_plan_warnings = cs_mod._plan_receiver_assignments(
                water_obj=water_obj, floor_obj=floor_obj, splice_floor=prep["splice_floor_now"],
                floor_shader_projection=prep["floor_proj_en"], receiver_collection=receiver_collection,
                target_materials=target_materials, rig_id=rig_id,
            )
            spliced_materials_count, sp_warns = cs_mod.apply_receiver_splices(
                water_obj=water_obj, floor_obj=floor_obj, rig_id=rig_id,
                splice_floor=prep["splice_floor_now"], floor_shader_projection=prep["floor_proj_en"],
                receiver_collection=receiver_collection, target_materials=target_materials,
                splice_ng_full=splice_ng_full, splice_ng_absorb=splice_ng_absorb,
                assignments=receiver_assignments, plan_warnings=receiver_plan_warnings,
                journal_out=tx["splice_journal"],
            )
            warnings.extend(sp_warns)

        tx_mod._update_phase3_sun_ll(
            ls_mod, tx, effective_mode=effective_mode, water_obj=water_obj,
            gobo_obj=gobo_obj, floor_obj=floor_obj, prev_floor=prev_floor,
            prev_gobo=prev_gobo, prev_sun=prev_sun, sun_obj=sun_obj,
            rig_id=rig_id, warnings=warnings,
        )
        water_obj[own_mod.KEY_WATER_FLOOR_OBJ] = floor_obj
        water_obj[own_mod.KEY_WATER_GOBO_OBJ] = gobo_obj
        water_obj[own_mod.KEY_WATER_SUN_OBJ] = sun_obj if effective_mode != "SHADER_PROJECTION" else None
    except Exception:
        tx_mod._rollback_apply_rig(tx, cs_mod, scene, water_obj, prev_gobo, rig_id)
        raise

    tx_mod._commit_apply_rig(tx, gobo_obj, water_mat, rig_id, splice_into_existing_water)

    from . import fountain_rigs

    _clamp_warn = fountain_rigs.reclamp_impact_subdiv_budget(water_obj)
    if _clamp_warn:
        warnings.append(_clamp_warn)
    _rehooked, _rh_warn = fountain_rigs.rehook_impact_foam_after_caustic_rig(scene, water_obj)
    if _rh_warn:
        warnings.append(_rh_warn)
    if apply_h3_cycles_preset:
        sn.configure_h3_safe_cycles(scene, cpu_only=cpu_only)

    return {
        "rig_id": rig_id,
        "effective_projection_mode": effective_mode,
        "water_mat": water_mat,
        "floor_mat": floor_mat,
        "gobo_obj": gobo_obj,
        "spliced_materials_count": spliced_materials_count,
        "warnings": warnings,
    }
