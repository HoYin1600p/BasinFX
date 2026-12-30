"""Sharp adaptive collimated AREA gobo light builder, snapshot/restore, and corner culling."""

from __future__ import annotations

import logging
import math

import bpy
from mathutils import Matrix, Vector

from . import _light_linking as ll_mod
from . import _rig_ownership as own_mod

_log = logging.getLogger(__name__)

MIN_GPU_SAFE_SPREAD_DEG = 0.25
_GOBO_MIN_NEG_SZ = 0.05
_KEY_MAT_RIG_ID = "hoy_water_rig_id"


def _check_world_sky_sun_disc(scene) -> list[str]:
    warnings: list[str] = []
    world = getattr(scene, "world", None)
    nt = getattr(world, "node_tree", None) if world is not None else None
    if nt is None:
        return warnings
    for node in nt.nodes:
        if node.type == "TEX_SKY" and getattr(node, "sun_disc", False):
            warnings.append(
                "World Sky Texture has sun_disc enabled; disable it to avoid double direct sun lighting."
            )
            break
    return warnings


def _clamp_pt_to_box(pt: Vector, min_x: float, max_x: float, min_y: float, max_y: float, enabled: bool) -> Vector:
    if not enabled:
        return pt
    return Vector((
        max(min_x, min(max_x, pt.x)),
        max(min_y, min(max_y, pt.y)),
        pt.z,
    ))


def _is_gobo_scene_candidate(obj, floor_obj) -> bool:
    if obj.hide_render or obj.type in ("LIGHT", "CAMERA", "EMPTY") or obj is floor_obj:
        return False
    if obj.get(own_mod.KEY_GOBO_RIG_ID) or obj.get(own_mod.KEY_GOBO_OWNER_OBJ) is not None:
        return False
    return hasattr(obj, "bound_box") and obj.type in ("MESH", "CURVE", "SURFACE", "META", "FONT")


def _collect_gobo_scene_corners(
    scene,
    floor_obj,
    *,
    cx: float,
    cy: float,
    z_water: float,
    domain_size_m: float,
    depth_m: float,
    offshore_fade_end_m: float = 0.0,
    water_obj=None,
) -> tuple[list[Vector], list[Vector]]:
    """Return (clearance_corners, receiver_corners) in world space."""
    from . import shader_nodes as sn

    half_l = 0.5 * domain_size_m
    fade_r = float(offshore_fade_end_m)
    use_fade_clamp = fade_r > 0.0
    min_x, max_x = cx - fade_r, cx + fade_r
    min_y, max_y = cy - fade_r, cy + fade_r

    domain_corners = [
        _clamp_pt_to_box(Vector((cx + dx, cy + dy, z_water + dz)), min_x, max_x, min_y, max_y, use_fade_clamp)
        for dx in (-half_l, half_l)
        for dy in (-half_l, half_l)
        for dz in (0.0, -depth_m)
    ]
    floor_corners = (
        [_clamp_pt_to_box(c, min_x, max_x, min_y, max_y, use_fade_clamp) for c in sn._world_bbox_corners(floor_obj)]
        if floor_obj is not None
        else []
    )
    if floor_corners:
        fx = max(c.x for c in floor_corners) - min(c.x for c in floor_corners)
        fy = max(c.y for c in floor_corners) - min(c.y for c in floor_corners)
        fz = max(c.z for c in floor_corners) - min(c.z for c in floor_corners)
        floor_diag = math.sqrt(fx * fx + fy * fy + fz * fz)
    else:
        floor_diag = domain_size_m

    sky_threshold = max(500.0, 20.0 * max(domain_size_m, floor_diag))
    receiver_corners = list(domain_corners) + list(floor_corners)
    clearance_corners = list(receiver_corners)

    for obj in scene.objects:
        if not _is_gobo_scene_candidate(obj, floor_obj):
            continue
        corners = sn._world_bbox_corners(obj)
        span_x = max(c.x for c in corners) - min(c.x for c in corners)
        span_y = max(c.y for c in corners) - min(c.y for c in corners)
        span_z = max(c.z for c in corners) - min(c.z for c in corners)
        if use_fade_clamp and obj is water_obj:
            clearance_corners.extend(
                c for c in corners if (min_x <= c.x <= max_x and min_y <= c.y <= max_y)
            )
            continue
        if max(span_x, span_y, span_z) > sky_threshold:
            continue
        if use_fade_clamp:
            clearance_corners.extend(_clamp_pt_to_box(c, min_x, max_x, min_y, max_y, True) for c in corners)
        else:
            clearance_corners.extend(corners)

    return clearance_corners, receiver_corners


def _copy_idprop_value(v):
    """Return a detached copy of an IDProperty value (handling IDPropertyArray/Group)."""
    if hasattr(v, "to_list"):
        return [_copy_idprop_value(item) for item in v.to_list()]
    if hasattr(v, "to_dict"):
        return {k: _copy_idprop_value(val) for k, val in v.to_dict().items()}
    if isinstance(v, list):
        return [_copy_idprop_value(item) for item in v]
    if isinstance(v, dict):
        return {k: _copy_idprop_value(val) for k, val in v.items()}
    return v


def _snapshot_gobo_state(gobo_obj, scene) -> dict | None:
    """Capture gobo datablock, transform, visibility, Light Linking membership, and IDProps."""
    del scene
    if gobo_obj is None:
        return None
    from . import _lighting_sync as ls_mod

    idprop_keys = (
        own_mod.KEY_GOBO_RIG_ID,
        own_mod.KEY_GOBO_OWNER_OBJ,
        own_mod.KEY_GOBO_FLOOR_OBJ,
        own_mod.KEY_GOBO_SUN_OBJ,
        own_mod.KEY_GOBO_MANAGED_DATA,
        ls_mod.KEY_GOBO_BUILD_DESC,
        ls_mod.KEY_GOBO_SUN_DIR,
        ls_mod.KEY_GOBO_BASE_ENERGY,
        ls_mod.KEY_GOBO_PENDING_REBUILD,
        ll_mod.KEY_GOBO_MANAGED_LL_COL,
    )
    ll = getattr(gobo_obj, "light_linking", None)
    rc = ll.receiver_collection if ll is not None else None
    bc = ll.blocker_collection if ll is not None else None
    rc_members = None
    if rc is not None:
        try:
            rc_members = [
                (ob, str(rc.collection_objects[i].light_linking.link_state))
                for i, ob in enumerate(rc.objects)
            ]
        except Exception as exc:  # noqa: BLE001
            _log.debug("Failed reading receiver_collection link states: %s", exc)
            rc_members = [(ob, "INCLUDE") for ob in list(getattr(rc, "objects", ()))]
    return {
        "data": gobo_obj.data,
        "matrix_world": gobo_obj.matrix_world.copy(),
        "visible_camera": gobo_obj.visible_camera,
        "visible_glossy": gobo_obj.visible_glossy,
        "visible_transmission": gobo_obj.visible_transmission,
        "visible_volume_scatter": gobo_obj.visible_volume_scatter,
        "visible_diffuse": gobo_obj.visible_diffuse,
        "visible_shadow": getattr(gobo_obj, "visible_shadow", None),
        "receiver_collection": rc,
        "receiver_collection_members": rc_members,
        "blocker_collection": bc,
        "idprops": {k: _copy_idprop_value(gobo_obj[k]) for k in idprop_keys if k in gobo_obj},
        "was_unlinked": len(gobo_obj.users_scene) == 0,
    }


def _restore_gobo_state(gobo_obj, prev_state: dict | None, scene) -> None:
    """Restore a gobo object captured by _snapshot_gobo_state (including receiver_collection members)."""
    if gobo_obj is None or prev_state is None:
        return
    try:
        gobo_obj.data = prev_state["data"]
        gobo_obj.matrix_world = prev_state["matrix_world"]
        gobo_obj.visible_camera = prev_state["visible_camera"]
        gobo_obj.visible_glossy = prev_state["visible_glossy"]
        gobo_obj.visible_transmission = prev_state["visible_transmission"]
        gobo_obj.visible_volume_scatter = prev_state["visible_volume_scatter"]
        gobo_obj.visible_diffuse = prev_state["visible_diffuse"]
        if prev_state["visible_shadow"] is not None and hasattr(gobo_obj, "visible_shadow"):
            gobo_obj.visible_shadow = prev_state["visible_shadow"]
        if hasattr(gobo_obj, "light_linking"):
            rc = prev_state["receiver_collection"]
            gobo_obj.light_linking.receiver_collection = rc
            gobo_obj.light_linking.blocker_collection = prev_state["blocker_collection"]
            if rc is not None and prev_state.get("receiver_collection_members") is not None:
                kept_objs = set()
                for m_obj, m_state in prev_state["receiver_collection_members"]:
                    if own_mod._is_valid_datablock(m_obj):
                        ll_mod._set_obj_link_state(rc, m_obj, m_state)
                        kept_objs.add(m_obj)
                for cur_ob in list(rc.objects):
                    if cur_ob not in kept_objs:
                        rc.objects.unlink(cur_ob)
        for k in (
            own_mod.KEY_GOBO_RIG_ID,
            own_mod.KEY_GOBO_OWNER_OBJ,
            own_mod.KEY_GOBO_FLOOR_OBJ,
            own_mod.KEY_GOBO_SUN_OBJ,
            own_mod.KEY_GOBO_MANAGED_DATA,
            "hoy_water_gobo_build_desc",
            "hoy_water_gobo_sun_dir",
            "hoy_water_gobo_base_energy",
            "hoy_water_gobo_pending_rebuild",
            ll_mod.KEY_GOBO_MANAGED_LL_COL,
        ):
            if k in prev_state["idprops"]:
                gobo_obj[k] = _copy_idprop_value(prev_state["idprops"][k])
            elif k in gobo_obj:
                del gobo_obj[k]
        if prev_state["was_unlinked"] and scene is not None and gobo_obj.name in scene.collection.objects:
            scene.collection.objects.unlink(gobo_obj)
    except Exception as exc:  # noqa: BLE001
        _log.debug("Failed restoring gobo state: %s", exc)


def _compute_gobo_geometry(
    scene,
    floor_obj,
    water_obj,
    *,
    cx: float,
    cy: float,
    z_water: float,
    domain_size_m: float,
    depth_m: float,
    dx_m: float,
    sun_dir_unit: Vector,
    gobo_spread_deg: float,
    gobo_auto_sharpness: bool,
    fade_end: float,
    warnings: list[str],
):
    from . import shader_nodes as sn

    e_x, e_y, e_z = sn._orthonormal_basis_from_sun(sun_dir_unit)
    neg_sz = max(-sun_dir_unit.z, _GOBO_MIN_NEG_SZ)
    p_floor_center = Vector((cx, cy, z_water - depth_m))
    clearance_corners, receiver_corners = _collect_gobo_scene_corners(
        scene,
        floor_obj,
        cx=cx,
        cy=cy,
        z_water=z_water,
        domain_size_m=domain_size_m,
        depth_m=depth_m,
        offshore_fade_end_m=fade_end,
        water_obj=water_obj,
    )
    max_along_neg_s = max((-(pt - p_floor_center).dot(sun_dir_unit) for pt in clearance_corners), default=0.0)
    t0 = max(max_along_neg_s + 2.0, max(4.0, 1.5 * domain_size_m) / neg_sz)
    p_light = p_floor_center - t0 * sun_dir_unit

    min_safe_rad = math.radians(MIN_GPU_SAFE_SPREAD_DEG)
    req_rad = math.radians(float(gobo_spread_deg))
    if gobo_auto_sharpness:
        target_rad = 2.0 * math.atan(0.5 * float(dx_m) * neg_sz / max(t0, 1.0))
        spread_rad = max(min_safe_rad, min(req_rad, target_rad))
        if target_rad < min_safe_rad and req_rad >= min_safe_rad:
            blur_texels = (2.0 * t0 * math.tan(0.5 * spread_rad) / neg_sz) / max(float(dx_m), 1e-6)
            warnings.append(
                f"GPU-safe gobo spread floor ({MIN_GPU_SAFE_SPREAD_DEG:.2f} deg) overrode "
                f"auto-sharpness target ({math.degrees(target_rad):.3f} deg); "
                f"estimated blur is {blur_texels:.2f} texels."
            )
    else:
        spread_rad = req_rad
        if spread_rad < min_safe_rad:
            warnings.append(
                f"gobo_spread_deg={float(gobo_spread_deg):.3f} deg is below "
                f"{MIN_GPU_SAFE_SPREAD_DEG:.2f} deg; Cycles GPU fast_acosf attenuates "
                "narrow AREA spreads (>5% energy loss below 0.25 deg, zero below ~0.035 deg)."
            )
    spread_rad = max(0.0, min(math.pi, spread_rad))

    spread_pad = 2.0 * t0 * math.tan(0.5 * spread_rad) + max(0.1, 2.0 * float(dx_m))
    max_abs_px = max((abs((pt - p_light).dot(e_x)) for pt in receiver_corners), default=0.5 * domain_size_m)
    max_abs_py = max((abs((pt - p_light).dot(e_y)) for pt in receiver_corners), default=0.5 * domain_size_m)
    size_x = max(0.1, 2.0 * max_abs_px + spread_pad)
    size_y = max(0.1, 2.0 * max_abs_py + spread_pad)
    return e_x, e_y, e_z, p_light, spread_rad, size_x, size_y


def _copy_sun_appearance(light_data, sun_obj, gobo_sun_energy: float, size_x: float, size_y: float) -> None:
    from . import shader_nodes as sn

    e_sun_eff = sn._effective_sun_energy(sun_obj, gobo_sun_energy)
    if sun_obj is not None and sun_obj.type == "LIGHT" and sun_obj.data.type == "SUN":
        src = sun_obj.data
        light_data.color = tuple(src.color)
        if hasattr(light_data, "exposure") and hasattr(src, "exposure"):
            light_data.exposure = float(src.exposure)
        if hasattr(light_data, "use_temperature") and hasattr(src, "use_temperature"):
            light_data.use_temperature = bool(src.use_temperature)
        if hasattr(light_data, "temperature") and hasattr(src, "temperature"):
            light_data.temperature = float(src.temperature)
    else:
        light_data.color = (1.0, 1.0, 1.0)
        if hasattr(light_data, "exposure"):
            light_data.exposure = 0.0
        if hasattr(light_data, "use_temperature"):
            light_data.use_temperature = False
    light_data.energy = float(e_sun_eff) * float(size_x) * float(size_y)


def _build_gobo_node_tree(
    light_data,
    *,
    e_x: Vector,
    e_y: Vector,
    size_x: float,
    size_y: float,
    domain_size_m: float,
    mode: str,
    tile_world_xy: bool,
    caustics_img,
    secondary_caustics_img,
    start_frame: int,
    num_frames: int,
    is_loop: bool,
    caustic_strength: float,
    caustic_golden_mix: float,
    caustic_camera_max_peak: float,
    fade_start: float,
    fade_end: float,
) -> None:
    from . import _caustic_splice as cs_mod
    from . import shader_nodes as sn

    det = e_x.x * e_y.y - e_x.y * e_y.x
    if abs(det) < 1e-6:
        det = 1e-6 if det >= 0.0 else -1e-6
    inv_00, inv_01 = e_y.y / det, -e_x.y / det
    inv_10, inv_11 = -e_y.x / det, e_x.x / det

    nt = sn._ensure_node_tree(light_data)
    sn._clear_node_tree(nt)
    out = nt.nodes.new("ShaderNodeOutputLight")
    out.location = (900, 0)
    em = nt.nodes.new("ShaderNodeEmission")
    em.location = (660, 0)
    em.inputs["Strength"].default_value = 1.0
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])

    geo = nt.nodes.new("ShaderNodeNewGeometry")
    geo.location = (-1000, 0)
    sep_p = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep_p.location = (-820, 0)
    nt.links.new(geo.outputs["Parametric"], sep_p.inputs["Vector"])

    pu_c = sn._new_math(nt, "SUBTRACT", location=(-640, 120))
    pu_c.inputs[1].default_value = 0.5
    nt.links.new(sep_p.outputs["X"], pu_c.inputs[0])
    lx = sn._new_math(nt, "MULTIPLY", location=(-480, 120))
    lx.inputs[1].default_value = float(size_x)
    nt.links.new(pu_c.outputs["Value"], lx.inputs[0])

    pv_c = sn._new_math(nt, "SUBTRACT", location=(-640, -100))
    pv_c.inputs[1].default_value = 0.5
    nt.links.new(sep_p.outputs["Y"], pv_c.inputs[0])
    ly = sn._new_math(nt, "MULTIPLY", location=(-480, -100))
    ly.inputs[1].default_value = float(size_y)
    nt.links.new(pv_c.outputs["Value"], ly.inputs[0])

    m00 = sn._new_math(nt, "MULTIPLY", location=(-300, 200))
    m00.inputs[1].default_value = float(inv_00)
    nt.links.new(lx.outputs["Value"], m00.inputs[0])
    m01 = sn._new_math(nt, "MULTIPLY", location=(-300, 80))
    m01.inputs[1].default_value = float(inv_01)
    nt.links.new(ly.outputs["Value"], m01.inputs[0])
    dx_w = sn._new_math(nt, "ADD", location=(-140, 140))
    nt.links.new(m00.outputs["Value"], dx_w.inputs[0])
    nt.links.new(m01.outputs["Value"], dx_w.inputs[1])

    m10 = sn._new_math(nt, "MULTIPLY", location=(-300, -60))
    m10.inputs[1].default_value = float(inv_10)
    nt.links.new(lx.outputs["Value"], m10.inputs[0])
    m11 = sn._new_math(nt, "MULTIPLY", location=(-300, -180))
    m11.inputs[1].default_value = float(inv_11)
    nt.links.new(ly.outputs["Value"], m11.inputs[0])
    dy_w = sn._new_math(nt, "ADD", location=(-140, -120))
    nt.links.new(m10.outputs["Value"], dy_w.inputs[0])
    nt.links.new(m11.outputs["Value"], dy_w.inputs[1])

    u_div = sn._new_math(nt, "DIVIDE", location=(20, 140))
    u_div.inputs[1].default_value = float(domain_size_m)
    nt.links.new(dx_w.outputs["Value"], u_div.inputs[0])
    u_val = sn._new_math(nt, "ADD", location=(160, 140))
    u_val.inputs[1].default_value = 0.5
    nt.links.new(u_div.outputs["Value"], u_val.inputs[0])

    v_div = sn._new_math(nt, "DIVIDE", location=(20, -120))
    v_div.inputs[1].default_value = float(domain_size_m)
    nt.links.new(dy_w.outputs["Value"], v_div.inputs[0])
    v_val = sn._new_math(nt, "ADD", location=(160, -120))
    v_val.inputs[1].default_value = 0.5
    nt.links.new(v_div.outputs["Value"], v_val.inputs[0])

    uv_comb = nt.nodes.new("ShaderNodeCombineXYZ")
    uv_comb.location = (300, 10)
    nt.links.new(u_val.outputs["Value"], uv_comb.inputs["X"])
    nt.links.new(v_val.outputs["Value"], uv_comb.inputs["Y"])

    ext = "REPEAT" if (mode == "periodic" or tile_world_xy) else "CLIP"
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.name = "HoY_GoboCausticsSeq1"
    tex.location = (220, 320)
    tex.image = caustics_img
    tex.extension = ext
    tex.interpolation = "Linear"
    sn.configure_image_user(tex.image_user, start_frame=start_frame, num_frames=num_frames, is_loop=is_loop)
    nt.links.new(uv_comb.outputs["Vector"], tex.inputs["Vector"])

    cs_val = nt.nodes.new("ShaderNodeValue")
    cs_val.name = sn.NODE_CAUSTIC_STRENGTH
    cs_val.label = "Caustic Strength"
    cs_val.location = (220, -240)
    cs_val.outputs[0].default_value = float(caustic_strength)

    gm_val = nt.nodes.new("ShaderNodeValue")
    gm_val.name = sn.NODE_CAUSTIC_GOLDEN_MIX
    gm_val.label = "Caustic Golden Mix"
    gm_val.location = (220, -120)
    gm_val.outputs[0].default_value = max(0.0, min(1.0, float(caustic_golden_mix)))

    pk_val = nt.nodes.new("ShaderNodeValue")
    pk_val.name = sn.NODE_CAUSTIC_CAMERA_MAX_PEAK
    pk_val.label = "Caustic Camera Max Peak"
    pk_val.location = (220, -360)
    pk_val.outputs[0].default_value = max(0.0, float(caustic_camera_max_peak))

    if secondary_caustics_img is not None:
        tex2 = nt.nodes.new("ShaderNodeTexImage")
        tex2.name = "HoY_GoboCausticsSeq2"
        tex2.location = (220, 560)
        tex2.image = secondary_caustics_img
        tex2.extension = ext
        tex2.interpolation = "Linear"
        sn.configure_image_user(tex2.image_user, start_frame=start_frame, num_frames=num_frames, is_loop=is_loop)
        nt.links.new(uv_comb.outputs["Vector"], tex2.inputs["Vector"])

        mix_seq = sn._new_mix_rgba(nt, location=(360, 420), clamp_factor=True)
        mix_seq.clamp_result = False
        nt.links.new(gm_val.outputs[0], sn._sock_by_name_type(mix_seq.inputs, "Factor", "VALUE"))
        nt.links.new(tex.outputs["Color"], sn._sock_by_name_type(mix_seq.inputs, "A", "RGBA"))
        nt.links.new(tex2.outputs["Color"], sn._sock_by_name_type(mix_seq.inputs, "B", "RGBA"))
        c_raw_sock = sn._sock_by_name_type(mix_seq.outputs, "Result", "RGBA")
    else:
        c_raw_sock = tex.outputs["Color"]

    c_capped_sock = cs_mod._build_camera_cap_and_diffuse_clamp(nt, c_raw_sock, pk_val, location=(360, 120))
    if mode == "bounded" and not tile_world_xy:
        in_bounds = sn._build_in_bounds_mask(nt, u_val.outputs["Value"], v_val.outputs["Value"], location=(300, -340))
        eff_fac = sn._new_math(nt, "MULTIPLY", location=(460, -180))
        nt.links.new(cs_val.outputs[0], eff_fac.inputs[0])
        nt.links.new(in_bounds, eff_fac.inputs[1])
        fac_sock = eff_fac.outputs["Value"]
    else:
        fac_sock = cs_val.outputs[0]

    if fade_end > 0.0:
        fade_sock = cs_mod.build_offshore_fade_mask(
            nt, dx_w.outputs["Value"], dy_w.outputs["Value"], 0.0, 0.0, fade_start, fade_end, location=(320, -560)
        )
        eff_fade = sn._new_math(nt, "MULTIPLY", location=(560, -240))
        nt.links.new(fac_sock, eff_fade.inputs[0])
        nt.links.new(fade_sock, eff_fade.inputs[1])
        fac_sock = eff_fade.outputs["Value"]

    mix_col = sn._new_mix_rgba(nt, location=(680, 120), clamp_factor=True)
    mix_col.clamp_result = False
    nt.links.new(fac_sock, sn._sock_by_name_type(mix_col.inputs, "Factor", "VALUE"))
    sn._sock_by_name_type(mix_col.inputs, "A", "RGBA").default_value = (1.0, 1.0, 1.0, 1.0)
    nt.links.new(c_capped_sock, sn._sock_by_name_type(mix_col.inputs, "B", "RGBA"))
    nt.links.new(sn._sock_by_name_type(mix_col.outputs, "Result", "RGBA"), em.inputs["Color"])

    if out.inputs.get("Surface") is None or not out.inputs["Surface"].is_linked:
        raise RuntimeError("Built gobo light node tree is missing a linked Surface output.")


def build_or_update_gobo_light(
    scene,
    water_obj,
    floor_obj,
    rig_id: str,
    *,
    caustics_img,
    cx: float,
    cy: float,
    z_water: float,
    domain_size_m: float,
    depth_m: float,
    dx_m: float,
    mode: str,
    sun_obj,
    sun_dir_unit: Vector,
    gobo_sun_energy: float,
    gobo_spread_deg: float,
    gobo_auto_sharpness: bool,
    start_frame: int,
    num_frames: int,
    is_loop: bool,
    caustic_strength: float,
    secondary_caustics_img=None,
    caustic_golden_mix: float = 0.0,
    caustic_camera_max_peak: float = 0.0,
    tile_world_xy: bool = False,
    offshore_fade_start_m: float = 0.0,
    offshore_fade_end_m: float = 0.0,
    old_data_out: list | None = None,
):
    """Create or update the sharp adaptive collimated AREA gobo light for rig_id atomically."""
    fade_start = float(offshore_fade_start_m)
    fade_end = float(offshore_fade_end_m)
    if fade_end > 0.0 and fade_end <= fade_start:
        raise ValueError(
            f"offshore_fade_end_m ({fade_end}) must be greater than "
            f"offshore_fade_start_m ({fade_start}) when enabled."
        )

    warnings = _check_world_sky_sun_disc(scene)
    e_x, e_y, e_z, p_light, spread_rad, size_x, size_y = _compute_gobo_geometry(
        scene,
        floor_obj,
        water_obj,
        cx=cx, cy=cy, z_water=z_water, domain_size_m=domain_size_m, depth_m=depth_m,
        dx_m=dx_m, sun_dir_unit=sun_dir_unit, gobo_spread_deg=gobo_spread_deg,
        gobo_auto_sharpness=gobo_auto_sharpness, fade_end=fade_end, warnings=warnings,
    )

    gobo_obj = next(
        (
            obj for obj in bpy.data.objects
            if obj.get(own_mod.KEY_GOBO_RIG_ID) == rig_id and obj.get(own_mod.KEY_GOBO_OWNER_OBJ) is water_obj
        ),
        None,
    )

    light_data = bpy.data.lights.new(f"HoY_Gobo_{water_obj.name}", type="AREA")
    light_data[_KEY_MAT_RIG_ID] = rig_id
    created_new_gobo = False
    prev_state = None
    old_managed_data = None
    try:
        light_data.shape = "RECTANGLE"
        light_data.size = float(size_x)
        light_data.size_y = float(size_y)
        if hasattr(light_data, "spread"):
            light_data.spread = float(spread_rad)
        if hasattr(light_data, "normalize"):
            light_data.normalize = True

        _copy_sun_appearance(light_data, sun_obj, gobo_sun_energy, size_x, size_y)
        _build_gobo_node_tree(
            light_data,
            e_x=e_x, e_y=e_y, size_x=size_x, size_y=size_y, domain_size_m=domain_size_m,
            mode=mode, tile_world_xy=tile_world_xy, caustics_img=caustics_img,
            secondary_caustics_img=secondary_caustics_img, start_frame=start_frame,
            num_frames=num_frames, is_loop=is_loop, caustic_strength=caustic_strength,
            caustic_golden_mix=caustic_golden_mix, caustic_camera_max_peak=caustic_camera_max_peak,
            fade_start=fade_start, fade_end=fade_end,
        )

        from . import _lighting_sync as ls_mod

        if gobo_obj is None:
            gobo_obj = bpy.data.objects.new(f"HoY_Gobo_{water_obj.name}", light_data)
            scene.collection.objects.link(gobo_obj)
            created_new_gobo = True
        else:
            old_managed_data = gobo_obj.get(own_mod.KEY_GOBO_MANAGED_DATA)
            prev_state = _snapshot_gobo_state(gobo_obj, scene)
            if gobo_obj.name not in scene.collection.objects and len(gobo_obj.users_scene) == 0:
                scene.collection.objects.link(gobo_obj)
            gobo_obj.data = light_data

        gobo_obj.matrix_world = Matrix((
            (e_x.x, e_y.x, e_z.x, p_light.x),
            (e_x.y, e_y.y, e_z.y, p_light.y),
            (e_x.z, e_y.z, e_z.z, p_light.z),
            (0.0, 0.0, 0.0, 1.0),
        ))
        gobo_obj.visible_camera = False
        gobo_obj.visible_glossy = False
        gobo_obj.visible_transmission = False
        gobo_obj.visible_volume_scatter = False
        gobo_obj.visible_diffuse = True
        if hasattr(gobo_obj, "visible_shadow"):
            gobo_obj.visible_shadow = False

        gobo_obj[own_mod.KEY_GOBO_RIG_ID] = rig_id
        gobo_obj[own_mod.KEY_GOBO_OWNER_OBJ] = water_obj
        gobo_obj[own_mod.KEY_GOBO_FLOOR_OBJ] = floor_obj
        gobo_obj[own_mod.KEY_GOBO_SUN_OBJ] = sun_obj
        gobo_obj[own_mod.KEY_GOBO_MANAGED_DATA] = light_data

        ls_mod.persist_gobo_build_descriptor(
            gobo_obj,
            cx=cx, cy=cy, z_water=z_water, domain_size_m=domain_size_m, depth_m=depth_m,
            dx_m=dx_m, mode=mode, sun_dir_unit=sun_dir_unit, gobo_sun_energy=gobo_sun_energy,
            gobo_spread_deg=gobo_spread_deg, gobo_auto_sharpness=gobo_auto_sharpness,
            start_frame=start_frame, num_frames=num_frames, is_loop=is_loop,
            caustic_strength=caustic_strength, caustic_golden_mix=caustic_golden_mix,
            caustic_camera_max_peak=caustic_camera_max_peak, tile_world_xy=tile_world_xy,
            offshore_fade_start_m=fade_start, offshore_fade_end_m=fade_end,
        )
        warnings.extend(ll_mod.attach_gobo_floor_inclusion(gobo_obj, floor_obj, rig_id))
    except Exception:
        if created_new_gobo and gobo_obj is not None:
            try:
                ll_mod.release_gobo_light_linking(gobo_obj)
                bpy.data.objects.remove(gobo_obj, do_unlink=True)
            except ReferenceError as exc:
                _log.debug("New gobo already removed during rollback: %s", exc)
        elif prev_state is not None and gobo_obj is not None:
            _restore_gobo_state(gobo_obj, prev_state, scene)
        try:
            if light_data.users == 0:
                bpy.data.lights.remove(light_data)
        except ReferenceError as exc:
            _log.debug("Light data already removed during rollback: %s", exc)
        raise

    if (
        old_managed_data is not None
        and old_managed_data is not light_data
        and old_managed_data.get(_KEY_MAT_RIG_ID) == rig_id
    ):
        if old_data_out is not None:
            old_data_out.append((old_managed_data, rig_id))
        else:
            try:
                if old_managed_data.users == 0:
                    bpy.data.lights.remove(old_managed_data)
            except ReferenceError as exc:
                _log.debug("Old gobo light data already removed: %s", exc)

    return gobo_obj, warnings
