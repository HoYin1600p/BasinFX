"""Cycles lighting preset sync (DAY / GOLDEN / NIGHT / AUTO) and gobo rebuild helpers."""

from __future__ import annotations

import json
import logging
import math

import bpy
from mathutils import Vector

from . import _core_bridge
from . import _rig_ownership as own_mod

_log = logging.getLogger(__name__)

KEY_GOBO_BUILD_DESC = "hoy_water_gobo_build_desc"
KEY_GOBO_BASE_ENERGY = "hoy_water_gobo_base_energy"
KEY_GOBO_SUN_DIR = "hoy_water_gobo_sun_dir"
KEY_GOBO_PENDING_REBUILD = "hoy_water_gobo_pending_rebuild"

_VALID_PRESETS = ("AUTO", "DAY", "GOLDEN", "NIGHT")
_SUPPORTED_SKY_TYPES = ("SINGLE_SCATTERING", "MULTIPLE_SCATTERING", "NISHITA")


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def _sky_angles_from_dir(direction: Vector) -> tuple[float, float]:
    """Convert downward ray vector to (signed_elev_deg, rotation_deg) via core helper."""
    cfg_mod = _core_bridge.load_config_module()
    fn = getattr(cfg_mod, "sky_angles_from_sun_dir", None)
    if callable(fn):
        return fn((float(direction.x), float(direction.y), float(direction.z)))
    # Safe fallback only if older core is present in test mock.
    v = Vector((float(direction.x), float(direction.y), float(direction.z)))
    if v.length <= 1e-12:
        return 0.0, 0.0
    v.normalize()
    elev = math.degrees(math.asin(max(-1.0, min(1.0, -v.z))))
    rot = 0.0 if math.hypot(v.x, v.y) <= 1e-12 else (math.degrees(math.atan2(-v.x, -v.y)) % 360.0)
    return elev, rot


def _sun_dir_from_angles(elev_deg: float, rot_deg: float) -> Vector:
    """Convert sky (elevation_deg, rotation_deg) to downward ray vector via core helper."""
    cfg_mod = _core_bridge.load_config_module()
    fn = getattr(cfg_mod, "sun_dir_from_sky_angles", None)
    if callable(fn) and elev_deg > math.degrees(math.asin(0.05)):
        sx, sy, sz = fn(float(elev_deg), float(rot_deg))
        return Vector((sx, sy, sz)).normalized()
    e = math.radians(float(elev_deg))
    r = math.radians(float(rot_deg))
    if elev_deg == 90.0:
        return Vector((0.0, 0.0, -1.0))
    return Vector((-math.cos(e) * math.sin(r), -math.cos(e) * math.cos(r), -math.sin(e))).normalized()


def _find_active_world_sky_node(scene):
    world = getattr(scene, "world", None)
    if world is None:
        return None
    # Never access .use_nodes when node_tree already exists!
    nt = getattr(world, "node_tree", None)
    if nt is None:
        return None

    # Prefer a TEX_SKY reachable from the World Output Surface socket.
    out = next(
        (n for n in nt.nodes if getattr(n, "type", "") == "OUTPUT_WORLD" and getattr(n, "is_active_output", False)),
        None,
    ) or next((n for n in nt.nodes if getattr(n, "type", "") == "OUTPUT_WORLD"), None)
    if out is not None and out.inputs.get("Surface") is not None:
        visited: set = set()
        stack = [lk.from_node for lk in out.inputs["Surface"].links if not getattr(lk, "is_muted", False)]
        while stack:
            nd = stack.pop()
            if nd is None or nd in visited:
                continue
            visited.add(nd)
            if (
                getattr(nd, "type", "") == "TEX_SKY"
                and getattr(nd, "sky_type", "") in _SUPPORTED_SKY_TYPES
                and not getattr(nd, "mute", False)
            ):
                return nd
            for inp in getattr(nd, "inputs", ()):
                for lk in getattr(inp, "links", ()):
                    if not getattr(lk, "is_muted", False) and lk.from_node not in visited:
                        stack.append(lk.from_node)

    # Fallback: any unmuted supported TEX_SKY node in the world tree.
    for nd in nt.nodes:
        if (
            getattr(nd, "type", "") == "TEX_SKY"
            and getattr(nd, "sky_type", "") in _SUPPORTED_SKY_TYPES
            and not getattr(nd, "mute", False)
        ):
            return nd
    return None


def persist_gobo_build_descriptor(
    gobo_obj,
    *,
    cx: float,
    cy: float,
    z_water: float,
    domain_size_m: float,
    depth_m: float,
    dx_m: float,
    mode: str,
    sun_dir_unit: Vector,
    gobo_sun_energy: float,
    gobo_spread_deg: float,
    gobo_auto_sharpness: bool,
    start_frame: int,
    num_frames: int,
    is_loop: bool,
    caustic_strength: float,
    caustic_golden_mix: float = 0.0,
    caustic_camera_max_peak: float = 0.0,
    tile_world_xy: bool = False,
    offshore_fade_start_m: float = 0.0,
    offshore_fade_end_m: float = 0.0,
) -> None:
    """Persist full gobo build parameters so lighting sync can rebuild atomically."""
    desc = {
        "cx": float(cx),
        "cy": float(cy),
        "z_water": float(z_water),
        "domain_size_m": float(domain_size_m),
        "depth_m": float(depth_m),
        "dx_m": float(dx_m),
        "mode": str(mode),
        "gobo_sun_energy": float(gobo_sun_energy),
        "gobo_spread_deg": float(gobo_spread_deg),
        "gobo_auto_sharpness": bool(gobo_auto_sharpness),
        "start_frame": int(start_frame),
        "num_frames": int(num_frames),
        "is_loop": bool(is_loop),
        "caustic_strength": float(caustic_strength),
        "caustic_golden_mix": float(caustic_golden_mix),
        "caustic_camera_max_peak": max(0.0, float(caustic_camera_max_peak)),
        "tile_world_xy": bool(tile_world_xy),
        "offshore_fade_start_m": float(offshore_fade_start_m),
        "offshore_fade_end_m": float(offshore_fade_end_m),
    }
    gobo_obj[KEY_GOBO_BUILD_DESC] = json.dumps(desc, separators=(",", ":"))
    gobo_obj[KEY_GOBO_SUN_DIR] = [float(sun_dir_unit.x), float(sun_dir_unit.y), float(sun_dir_unit.z)]
    # Clear stale NIGHT saved base energy and pending-rebuild flag on rebuild.
    if KEY_GOBO_BASE_ENERGY in gobo_obj:
        del gobo_obj[KEY_GOBO_BASE_ENERGY]
    if KEY_GOBO_PENDING_REBUILD in gobo_obj:
        del gobo_obj[KEY_GOBO_PENDING_REBUILD]


def _set_value_node(nt, name: str, value: float) -> bool:
    if nt is None:
        return False
    nd = nt.nodes.get(name)
    if nd is not None and getattr(nd, "type", "") == "VALUE":
        nd.outputs[0].default_value = float(value)
        return True
    return False


def _is_same_id(a, b) -> bool:
    if a is None or b is None:
        return False
    if a is b or a == b:
        return True
    try:
        return a.as_pointer() == b.as_pointer()
    except Exception:  # noqa: BLE001
        return False


def _snapshot_sun_ll(sun_obj) -> dict | None:
    if sun_obj is None or not hasattr(sun_obj, "light_linking"):
        return None
    from . import _light_linking as ll_mod

    ll = sun_obj.light_linking
    cur_col = ll.receiver_collection
    orig_col = sun_obj.get(ll_mod.KEY_SUN_ORIG_LL_COL)
    managed_col = sun_obj.get(ll_mod.KEY_SUN_MANAGED_LL_COL)

    def _snap_col(col):
        if col is None or not own_mod._is_valid_datablock(col):
            return None
        objs = [
            (ob, str(col.collection_objects[i].light_linking.link_state))
            for i, ob in enumerate(col.objects)
        ]
        children = [
            (ch, str(col.collection_children[i].light_linking.link_state))
            for i, ch in enumerate(col.children)
        ]
        return {"col": col, "name": str(col.name), "objs": objs, "children": children}

    return {
        "sun_obj": sun_obj,
        "cur_col": _snap_col(cur_col),
        "orig_col": orig_col,
        "has_orig": ll_mod.KEY_SUN_ORIG_LL_COL in sun_obj,
        "managed_col": _snap_col(managed_col),
        "has_managed": ll_mod.KEY_SUN_MANAGED_LL_COL in sun_obj,
    }


def _restore_sun_ll(snap: dict | None) -> None:
    if snap is None:
        return
    from . import _light_linking as ll_mod

    sun_obj = snap["sun_obj"]
    if not own_mod._is_valid_datablock(sun_obj) or not hasattr(sun_obj, "light_linking"):
        return
    ll = sun_obj.light_linking
    cur_after = ll.receiver_collection
    managed_after = sun_obj.get(ll_mod.KEY_SUN_MANAGED_LL_COL)

    def _rehydrate_col(col_snap):
        if col_snap is None:
            return None
        col = col_snap["col"]
        if not own_mod._is_valid_datablock(col):
            col = bpy.data.collections.new(col_snap["name"])
        kept_objs = set()
        for ob, state in col_snap["objs"]:
            if own_mod._is_valid_datablock(ob):
                ll_mod._set_obj_link_state(col, ob, state)
                kept_objs.add(ob)
        for ob in list(col.objects):
            if ob not in kept_objs:
                col.objects.unlink(ob)
        kept_children = set()
        for ch, state in col_snap["children"]:
            if own_mod._is_valid_datablock(ch):
                idx = ll_mod._find_child_index(col, ch)
                if idx is None:
                    col.children.link(ch)
                    idx = ll_mod._find_child_index(col, ch)
                if idx is not None:
                    col.collection_children[idx].light_linking.link_state = state
                kept_children.add(ch)
        for ch in list(col.children):
            if ch not in kept_children:
                col.children.unlink(ch)
        return col

    managed_snap = snap["managed_col"]
    cur_snap = snap["cur_col"]
    restored_managed = _rehydrate_col(managed_snap)
    if cur_snap is not None and managed_snap is not None and cur_snap["col"] is managed_snap["col"]:
        restored_cur = restored_managed
    else:
        restored_cur = _rehydrate_col(cur_snap)

    ll.receiver_collection = restored_cur
    if snap["has_orig"]:
        orig_col = snap["orig_col"]
        sun_obj[ll_mod.KEY_SUN_ORIG_LL_COL] = (
            orig_col if (orig_col is None or own_mod._is_valid_datablock(orig_col)) else None
        )
    elif ll_mod.KEY_SUN_ORIG_LL_COL in sun_obj:
        del sun_obj[ll_mod.KEY_SUN_ORIG_LL_COL]
    if snap["has_managed"]:
        sun_obj[ll_mod.KEY_SUN_MANAGED_LL_COL] = restored_managed
    elif ll_mod.KEY_SUN_MANAGED_LL_COL in sun_obj:
        del sun_obj[ll_mod.KEY_SUN_MANAGED_LL_COL]

    # Clean up any newly created unused managed collection from the failed call.
    if managed_after is not None and managed_after is not restored_managed and managed_after is not restored_cur:
        try:
            if own_mod._is_valid_datablock(managed_after) and managed_after.users == 0:
                bpy.data.collections.remove(managed_after)
        except ReferenceError:
            pass
    if cur_after is not None and cur_after is not restored_cur and cur_after is not restored_managed:
        try:
            if own_mod._is_valid_datablock(cur_after) and cur_after.users == 0:
                bpy.data.collections.remove(cur_after)
        except ReferenceError:
            pass


def reassign_rig_sun(
    water_obj,
    gobo_obj,
    floor_obj,
    rig_id: str,
    new_sun_obj,
    *,
    old_sun_obj=None,
    old_floor_obj=None,
) -> list[str]:
    """Reassign sun object on a gobo rig, updating Light Linking exclusions and stored pointers."""
    from . import _light_linking as ll_mod

    warnings: list[str] = []
    prev_sun = old_sun_obj
    if prev_sun is None and gobo_obj is not None:
        prev_sun = gobo_obj.get(own_mod.KEY_GOBO_SUN_OBJ)
    if prev_sun is None and water_obj is not None:
        prev_sun = water_obj.get(own_mod.KEY_WATER_SUN_OBJ)

    same_sun = _is_same_id(prev_sun, new_sun_obj)
    prev_sun_snap = _snapshot_sun_ll(prev_sun)
    new_sun_snap = None if same_sun else _snapshot_sun_ll(new_sun_obj)
    floor_ll_snaps: list[tuple[object, dict]] = []
    for f_ob in (old_floor_obj, floor_obj):
        if f_ob is not None and all(f_ob is not prev_f for prev_f, _ in floor_ll_snaps):
            floor_ll_snaps.append((f_ob, {k: f_ob[k] for k in own_mod._FLOOR_LL_KEYS if k in f_ob}))
    had_gobo_sun = (gobo_obj is not None and own_mod.KEY_GOBO_SUN_OBJ in gobo_obj)
    prev_gobo_sun = gobo_obj.get(own_mod.KEY_GOBO_SUN_OBJ) if had_gobo_sun else None
    had_water_sun = (water_obj is not None and own_mod.KEY_WATER_SUN_OBJ in water_obj)
    prev_water_sun = water_obj.get(own_mod.KEY_WATER_SUN_OBJ) if had_water_sun else None

    try:
        if same_sun:
            if new_sun_obj is not None and floor_obj is not None and gobo_obj is not None:
                warnings.extend(
                    ll_mod.attach_sun_floor_exclusion(new_sun_obj, floor_obj, rig_id, owner_obj=water_obj)
                )
            if gobo_obj is not None:
                gobo_obj[own_mod.KEY_GOBO_SUN_OBJ] = new_sun_obj
            if water_obj is not None:
                water_obj[own_mod.KEY_WATER_SUN_OBJ] = new_sun_obj
            return warnings

        if gobo_obj is not None:
            gobo_obj[own_mod.KEY_GOBO_SUN_OBJ] = new_sun_obj
        if prev_sun is not None:
            warnings.extend(
                ll_mod.release_sun_floors_batch(
                    prev_sun,
                    floors=tuple(f for f in (old_floor_obj, floor_obj) if f is not None),
                    owner_obj=water_obj,
                    rig_id=rig_id,
                    exclude_gobo=gobo_obj,
                )
            )
        if new_sun_obj is not None and floor_obj is not None:
            warnings.extend(
                ll_mod.attach_sun_floor_exclusion(new_sun_obj, floor_obj, rig_id, owner_obj=water_obj)
            )
        if water_obj is not None:
            water_obj[own_mod.KEY_WATER_SUN_OBJ] = new_sun_obj
    except Exception:
        _restore_sun_ll(prev_sun_snap)
        if new_sun_snap is not None:
            _restore_sun_ll(new_sun_snap)
        for f_ob, had_floor_ll in floor_ll_snaps:
            if own_mod._is_valid_datablock(f_ob):
                for k in own_mod._FLOOR_LL_KEYS:
                    if k in had_floor_ll:
                        f_ob[k] = had_floor_ll[k]
                    elif k in f_ob:
                        del f_ob[k]
        if gobo_obj is not None and own_mod._is_valid_datablock(gobo_obj):
            if had_gobo_sun:
                gobo_obj[own_mod.KEY_GOBO_SUN_OBJ] = prev_gobo_sun
            elif own_mod.KEY_GOBO_SUN_OBJ in gobo_obj:
                del gobo_obj[own_mod.KEY_GOBO_SUN_OBJ]
        if water_obj is not None and own_mod._is_valid_datablock(water_obj):
            if had_water_sun:
                water_obj[own_mod.KEY_WATER_SUN_OBJ] = prev_water_sun
            elif own_mod.KEY_WATER_SUN_OBJ in water_obj:
                del water_obj[own_mod.KEY_WATER_SUN_OBJ]
        raise
    return warnings


def _water_in_scene(water_obj, scene) -> bool:
    if not own_mod.is_obj_live(water_obj):
        return False
    if scene is None:
        return True
    try:
        return scene in water_obj.users_scene
    except ReferenceError:
        return False


def _find_gobo_images(gobo_obj) -> tuple[object | None, object | None]:
    nt = getattr(getattr(gobo_obj, "data", None), "node_tree", None)
    if nt is None:
        return None, None
    tex1 = nt.nodes.get("HoY_GoboCausticsSeq1")
    tex2 = nt.nodes.get("HoY_GoboCausticsSeq2")
    img1 = getattr(tex1, "image", None) if tex1 is not None else None
    img2 = getattr(tex2, "image", None) if tex2 is not None else None
    if img1 is None:
        for nd in nt.nodes:
            if (
                getattr(nd, "type", "") == "TEX_IMAGE"
                and getattr(nd, "image", None) is not None
                and nd.image.get("hoy_water_seq_kind") == "caustics"
            ):
                img1 = nd.image
                break
    return img1, img2


def _compute_caustic_shift_xy(
    sn, dir_vec: Vector | None, eff_ior: float, bathy: bool
) -> tuple[float, float]:
    if bathy or dir_vec is None:
        return 0.0, 0.0
    clamped_dir = sn._clamp_low_sun_dir(dir_vec)
    t0 = sn._refract_sun_dir_snell(clamped_dir, eff_ior)
    inv_neg_tz = 1.0 / max(-t0.z, 1e-5)
    return float(t0.x * inv_neg_tz), float(t0.y * inv_neg_tz)


def _resolve_sync_sun_state(
    scene,
    target_waters: list,
    *,
    sun_obj,
    sun_dir: tuple[float, float, float] | None,
    sun_elevation_deg: float | None,
    sun_rotation_deg: float | None,
) -> tuple[Vector | None, float | None, bool]:
    """Resolve raw un-clamped sun direction, signed elevation, and sun-off night flag."""
    if sun_dir is not None:
        raw_dir = Vector((float(sun_dir[0]), float(sun_dir[1]), float(sun_dir[2])))
        if raw_dir.length > 1e-12:
            raw_dir.normalize()
            elev_deg, _rot_deg = _sky_angles_from_dir(raw_dir)
            return raw_dir, elev_deg, False
        return raw_dir, None, False

    if sun_elevation_deg is not None:
        elev_deg = float(sun_elevation_deg)
        rot_deg = float(sun_rotation_deg or 0.0)
        return _sun_dir_from_angles(elev_deg, rot_deg), elev_deg, False

    probe_sun = sun_obj
    if probe_sun is None and len(target_waters) == 1:
        probe_sun = target_waters[0].get(own_mod.KEY_WATER_SUN_OBJ)
    props = getattr(scene, "hoy_water_caustics", None)
    if probe_sun is None and props is not None:
        probe_sun = getattr(props, "sun_object", None)

    if probe_sun is not None and own_mod.is_obj_live(probe_sun) and getattr(probe_sun, "type", "") == "LIGHT":
        sun_energy = float(getattr(probe_sun.data, "energy", 0.0))
        if not getattr(probe_sun, "hide_render", False) and sun_energy > 0.0:
            raw_dir = (probe_sun.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
            elev_deg, _rot_deg = _sky_angles_from_dir(raw_dir)
            return raw_dir, elev_deg, False
        sky_node = _find_active_world_sky_node(scene)
        if sky_node is None:
            return None, None, True
        elev_deg = math.degrees(float(getattr(sky_node, "sun_elevation", 0.0)))
        rot_deg = math.degrees(float(getattr(sky_node, "sun_rotation", 0.0)))
        return _sun_dir_from_angles(elev_deg, rot_deg), elev_deg, False

    sky_node = _find_active_world_sky_node(scene)
    if sky_node is not None:
        elev_deg = math.degrees(float(getattr(sky_node, "sun_elevation", 0.0)))
        rot_deg = math.degrees(float(getattr(sky_node, "sun_rotation", 0.0)))
        return _sun_dir_from_angles(elev_deg, rot_deg), elev_deg, False

    if props is not None and hasattr(props, "sun_dir"):
        sd = props.sun_dir
        v = Vector((float(sd[0]), float(sd[1]), float(sd[2])))
        if v.length > 1e-12:
            raw_dir = v.normalized()
            elev_deg, _rot_deg = _sky_angles_from_dir(raw_dir)
            return raw_dir, elev_deg, False
    return None, None, False


def _resolve_sync_preset_and_strength(
    preset_u: str,
    elev_deg: float | None,
    night_by_sun_state: bool,
    *,
    day_strength: float | None,
    golden_strength: float | None,
    golden_mix: float | None,
) -> tuple[str, float, float]:
    """Resolve effective preset name, caustic strength, and golden mix factor."""
    if preset_u == "AUTO":
        if night_by_sun_state or (elev_deg is not None and elev_deg <= 0.5):
            eff_preset = "NIGHT"
        elif elev_deg is not None and elev_deg <= 18.0:
            eff_preset = "GOLDEN"
        else:
            eff_preset = "DAY"
    else:
        eff_preset = preset_u

    base_day = 1.0 if day_strength is None else float(day_strength)
    base_golden = 1.0 if golden_strength is None else float(golden_strength)
    if eff_preset == "NIGHT":
        eff_strength = 0.0
        eff_mix = 0.0 if golden_mix is None else max(0.0, min(1.0, float(golden_mix)))
    elif eff_preset == "GOLDEN":
        twilight_ramp = (
            _smoothstep(0.5, 4.0, elev_deg)
            if (preset_u == "AUTO" and elev_deg is not None)
            else 1.0
        )
        eff_strength = base_golden * twilight_ramp
        eff_mix = 1.0 if golden_mix is None else max(0.0, min(1.0, float(golden_mix)))
    else:
        eff_strength = base_day
        eff_mix = 0.0 if golden_mix is None else max(0.0, min(1.0, float(golden_mix)))
    return eff_preset, eff_strength, eff_mix


def _gobo_needs_sync_rebuild(gobo_obj, sn, raw_dir: Vector | None) -> tuple[bool, Vector | None]:
    """Determine clamped target sun dir and whether it differs from the gobo's stored dir."""
    prev_sd_raw = gobo_obj.get(KEY_GOBO_SUN_DIR)
    if raw_dir is not None:
        new_sd_clamped = sn._clamp_low_sun_dir(raw_dir)
    elif prev_sd_raw is not None and len(prev_sd_raw) == 3:
        new_sd_clamped = sn._clamp_low_sun_dir(
            Vector((float(prev_sd_raw[0]), float(prev_sd_raw[1]), float(prev_sd_raw[2])))
        )
    else:
        new_sd_clamped = None

    changed_dir = True
    if new_sd_clamped is not None and prev_sd_raw is not None and len(prev_sd_raw) == 3:
        prev_sd = Vector((float(prev_sd_raw[0]), float(prev_sd_raw[1]), float(prev_sd_raw[2])))
        if prev_sd.length > 1e-8 and (prev_sd.normalized() - new_sd_clamped).length <= 1e-5:
            changed_dir = False
    return changed_dir, new_sd_clamped


def _rebuild_single_gobo_for_sync(
    scene,
    w_obj,
    gobo_obj,
    g_floor,
    prev_sun,
    g_sun,
    rig_id: str,
    *,
    sn,
    sun_obj,
    new_sd_clamped: Vector,
    sun_changed: bool,
    eff_strength: float,
    eff_mix: float,
    camera_max_peak: float | None,
    warnings: list[str],
    failed_rebuilds: list[str],
) -> tuple[bool, bool]:
    """Atomically rebuild a single managed gobo light and return (rebuilt, rebuild_failed)."""
    img1, img2 = _find_gobo_images(gobo_obj)
    if img1 is None:
        msg = (
            f"Failed atomic gobo rebuild on '{gobo_obj.name}': "
            "required primary caustics image is missing or unrecoverable."
        )
        warnings.append(msg)
        failed_rebuilds.append(msg)
        return False, True

    gobo_snap = sn._snapshot_gobo_state(gobo_obj, scene)
    old_data_list: list = []
    new_light_data = None
    try:
        desc = json.loads(str(gobo_obj[KEY_GOBO_BUILD_DESC]))
        eff_peak_rebuild = (
            max(0.0, float(camera_max_peak))
            if camera_max_peak is not None
            else max(0.0, float(desc.get("caustic_camera_max_peak", 0.0)))
        )
        sn.build_or_update_gobo_light(
            scene,
            w_obj,
            g_floor,
            rig_id,
            caustics_img=img1,
            secondary_caustics_img=img2,
            cx=desc["cx"],
            cy=desc["cy"],
            z_water=desc["z_water"],
            domain_size_m=desc["domain_size_m"],
            depth_m=desc["depth_m"],
            dx_m=desc["dx_m"],
            mode=desc["mode"],
            sun_obj=g_sun,
            sun_dir_unit=new_sd_clamped,
            gobo_sun_energy=desc["gobo_sun_energy"],
            gobo_spread_deg=desc["gobo_spread_deg"],
            gobo_auto_sharpness=desc["gobo_auto_sharpness"],
            start_frame=desc["start_frame"],
            num_frames=desc["num_frames"],
            is_loop=desc["is_loop"],
            caustic_strength=eff_strength,
            caustic_golden_mix=eff_mix,
            caustic_camera_max_peak=eff_peak_rebuild,
            tile_world_xy=bool(desc.get("tile_world_xy", False)),
            offshore_fade_start_m=float(desc.get("offshore_fade_start_m", 0.0)),
            offshore_fade_end_m=float(desc.get("offshore_fade_end_m", 0.0)),
            old_data_out=old_data_list,
        )
        new_light_data = getattr(gobo_obj, "data", None)
        if sun_changed:
            warnings.extend(
                reassign_rig_sun(
                    w_obj,
                    gobo_obj,
                    g_floor,
                    rig_id,
                    sun_obj,
                    old_sun_obj=prev_sun,
                )
            )
    except Exception as exc:  # noqa: BLE001
        if gobo_snap is not None:
            sn._restore_gobo_state(gobo_obj, gobo_snap, scene)
        if (
            new_light_data is not None
            and new_light_data is not (gobo_snap["data"] if gobo_snap else None)
        ):
            try:
                if new_light_data.users == 0:
                    bpy.data.lights.remove(new_light_data)
            except ReferenceError:
                pass
        msg = f"Failed atomic gobo rebuild on '{gobo_obj.name}': {exc}"
        warnings.append(msg)
        failed_rebuilds.append(msg)
        return False, True

    # Commit: retire old managed light datablock only after reassign_rig_sun succeeded.
    cur_data = getattr(gobo_obj, "data", None)
    for old_ld, old_rid in old_data_list:
        if (
            old_ld is not None
            and old_ld is not cur_data
            and old_ld.get(sn._KEY_MAT_RIG_ID) == old_rid
        ):
            try:
                if old_ld.users == 0:
                    bpy.data.lights.remove(old_ld)
            except ReferenceError:
                pass
    return True, False


def _sync_rig_gobos_phase1(
    scene,
    w_obj,
    rig_id: str,
    *,
    sn,
    sun_obj,
    raw_dir: Vector | None,
    eff_preset: str,
    eff_strength: float,
    eff_mix: float,
    camera_max_peak: float | None,
    warnings: list[str],
    failed_rebuilds: list[str],
) -> tuple[list[tuple[object, object, object, bool, bool]], bool]:
    """Phase 1: rebuild managed gobos owned by w_obj before mutating shader controls."""
    _floors, gobos = own_mod.find_rig_objects_for_id(rig_id)
    gobo_entries: list[tuple[object, object, object, bool, bool]] = []
    for gobo_obj in gobos:
        if gobo_obj.get(own_mod.KEY_GOBO_OWNER_OBJ) is not w_obj:
            continue
        g_data = getattr(gobo_obj, "data", None)
        managed_data = gobo_obj.get(own_mod.KEY_GOBO_MANAGED_DATA)
        if g_data is None or not _is_same_id(g_data, managed_data):
            warnings.append(
                f"Skipped gobo '{gobo_obj.name}': its light datablock does not match the "
                "managed gobo datablock (preserving user-replaced light)."
            )
            continue

        g_floor = gobo_obj.get(own_mod.KEY_GOBO_FLOOR_OBJ)
        prev_sun = gobo_obj.get(own_mod.KEY_GOBO_SUN_OBJ)
        g_sun = sun_obj if sun_obj is not None else prev_sun

        rebuilt = False
        rebuild_failed = False
        sun_changed = sun_obj is not None and not _is_same_id(prev_sun, sun_obj)
        pending_rebuild = bool(gobo_obj.get(KEY_GOBO_PENDING_REBUILD, False))
        if eff_preset != "NIGHT" and KEY_GOBO_BUILD_DESC in gobo_obj:
            changed_dir, new_sd_clamped = _gobo_needs_sync_rebuild(gobo_obj, sn, raw_dir)
            if (changed_dir or sun_changed or pending_rebuild) and new_sd_clamped is not None:
                rebuilt, rebuild_failed = _rebuild_single_gobo_for_sync(
                    scene,
                    w_obj,
                    gobo_obj,
                    g_floor,
                    prev_sun,
                    g_sun,
                    rig_id,
                    sn=sn,
                    sun_obj=sun_obj,
                    new_sd_clamped=new_sd_clamped,
                    sun_changed=sun_changed,
                    eff_strength=eff_strength,
                    eff_mix=eff_mix,
                    camera_max_peak=camera_max_peak,
                    warnings=warnings,
                    failed_rebuilds=failed_rebuilds,
                )

        if rebuild_failed:
            return gobo_entries, True
        gobo_entries.append((gobo_obj, g_floor, prev_sun, rebuilt, sun_changed))
    return gobo_entries, False


def _apply_sync_controls_to_tree(
    nt,
    props_holder,
    sn,
    *,
    strength_node_name: str,
    proj_en: bool,
    ior: float | None,
    default_ior: float,
    eff_strength: float,
    eff_mix: float,
    contrast: float | None,
    camera_max_peak: float | None,
    raw_dir: Vector | None,
) -> tuple[float, float]:
    """Apply synchronized caustic lighting controls and Snell shifts to a node tree."""
    bathy = bool(props_holder.get("hoy_water_bathymetry_used", False))
    eff_ior = float(ior) if ior is not None else float(props_holder.get("hoy_water_ior", default_ior))
    _set_value_node(nt, strength_node_name, eff_strength if proj_en else 0.0)
    _set_value_node(nt, sn.NODE_CAUSTIC_GOLDEN_MIX, eff_mix)
    if contrast is not None:
        _set_value_node(nt, sn.NODE_CAUSTIC_CONTRAST, max(0.1, float(contrast)))
    if camera_max_peak is not None:
        _set_value_node(nt, sn.NODE_CAUSTIC_CAMERA_MAX_PEAK, max(0.0, float(camera_max_peak)))
    shx, shy = _compute_caustic_shift_xy(sn, raw_dir, eff_ior, bathy)
    _set_value_node(nt, sn.NODE_CAUSTIC_SHIFT_X, 0.0 if bathy else shx)
    _set_value_node(nt, sn.NODE_CAUSTIC_SHIFT_Y, 0.0 if bathy else shy)
    # Always keep Shift_X/Y zero when bathymetry_used=True.
    if bathy:
        _set_value_node(nt, sn.NODE_CAUSTIC_SHIFT2_X, 0.0)
        _set_value_node(nt, sn.NODE_CAUSTIC_SHIFT2_Y, 0.0)
    else:
        sec_sd_raw = props_holder.get("hoy_water_secondary_sun_dir")
        sec_ior = (
            float(ior)
            if ior is not None
            else float(props_holder.get("hoy_water_secondary_ior", eff_ior))
        )
        if sec_sd_raw is not None and len(sec_sd_raw) == 3:
            sec_dir = Vector((float(sec_sd_raw[0]), float(sec_sd_raw[1]), float(sec_sd_raw[2])))
            if sec_dir.length > 1e-8:
                sh2x, sh2y = _compute_caustic_shift_xy(sn, sec_dir, sec_ior, False)
                _set_value_node(nt, sn.NODE_CAUSTIC_SHIFT2_X, sh2x)
                _set_value_node(nt, sn.NODE_CAUSTIC_SHIFT2_Y, sh2y)
    return shx, shy


def _finalize_rig_gobos_phase4(
    gobo_entries: list[tuple[object, object, object, bool, bool]],
    sn,
    *,
    eff_preset: str,
    eff_strength: float,
    eff_mix: float,
    camera_max_peak: float | None,
) -> bool:
    """Phase 4: finalize non-rebuilt gobo controls, NIGHT deferred rebuild flags, and energy."""
    updated = False
    for gobo_obj, _g_floor, _prev_sun, rebuilt, sun_changed in gobo_entries:
        g_data = getattr(gobo_obj, "data", None)
        nt_g = getattr(g_data, "node_tree", None)
        if not rebuilt:
            _set_value_node(nt_g, sn.NODE_CAUSTIC_STRENGTH, eff_strength)
            _set_value_node(nt_g, sn.NODE_CAUSTIC_GOLDEN_MIX, eff_mix)
            if camera_max_peak is not None:
                eff_peak = max(0.0, float(camera_max_peak))
                _set_value_node(nt_g, sn.NODE_CAUSTIC_CAMERA_MAX_PEAK, eff_peak)
                if KEY_GOBO_BUILD_DESC in gobo_obj:
                    try:
                        desc_upd = json.loads(str(gobo_obj[KEY_GOBO_BUILD_DESC]))
                        desc_upd["caustic_camera_max_peak"] = eff_peak
                        gobo_obj[KEY_GOBO_BUILD_DESC] = json.dumps(desc_upd, separators=(",", ":"))
                    except Exception as exc:  # noqa: BLE001
                        _log.debug(
                            "Could not update caustic_camera_max_peak in build desc on '%s': %s",
                            getattr(gobo_obj, "name", ""),
                            exc,
                        )

        if eff_preset == "NIGHT":
            if sun_changed:
                gobo_obj[KEY_GOBO_PENDING_REBUILD] = True
            # Save base energy ONLY if absent so repeated NIGHT syncs never overwrite with 0.0!
            if KEY_GOBO_BASE_ENERGY not in gobo_obj:
                gobo_obj[KEY_GOBO_BASE_ENERGY] = float(g_data.energy)
            g_data.energy = 0.0
        elif not rebuilt and KEY_GOBO_BASE_ENERGY in gobo_obj:
            g_data.energy = float(gobo_obj[KEY_GOBO_BASE_ENERGY])
            del gobo_obj[KEY_GOBO_BASE_ENERGY]
        updated = True
    return updated


def sync_caustic_lighting_controls(
    scene,
    *,
    preset: str = "AUTO",
    water_obj=None,
    sun_obj=None,
    sun_dir: tuple[float, float, float] | None = None,
    sun_elevation_deg: float | None = None,
    sun_rotation_deg: float | None = None,
    ior: float | None = None,
    day_strength: float | None = None,
    golden_strength: float | None = None,
    golden_mix: float | None = None,
    contrast: float | None = None,
    camera_max_peak: float | None = None,
) -> dict:
    """Synchronize managed caustic rig shader controls & gobos to a lighting preset."""
    from . import shader_nodes as sn

    preset_u = str(preset or "AUTO").upper()
    if preset_u not in _VALID_PRESETS:
        raise ValueError(f"Unsupported lighting preset {preset!r}; expected one of {_VALID_PRESETS}.")

    warnings: list[str] = []
    if water_obj is not None:
        target_waters = (
            [water_obj]
            if own_mod.is_obj_live(water_obj) and water_obj.get(own_mod.KEY_WATER_RIG_ID)
            else []
        )
    else:
        target_waters = [
            obj
            for obj in bpy.data.objects
            if _water_in_scene(obj, scene) and obj.get(own_mod.KEY_WATER_RIG_ID)
        ]

    raw_dir, elev_deg, night_by_sun_state = _resolve_sync_sun_state(
        scene,
        target_waters,
        sun_obj=sun_obj,
        sun_dir=sun_dir,
        sun_elevation_deg=sun_elevation_deg,
        sun_rotation_deg=sun_rotation_deg,
    )
    eff_preset, eff_strength, eff_mix = _resolve_sync_preset_and_strength(
        preset_u,
        elev_deg,
        night_by_sun_state,
        day_strength=day_strength,
        golden_strength=golden_strength,
        golden_mix=golden_mix,
    )

    default_ior = 1.333 if ior is None else float(ior)
    reported_shift_xy = _compute_caustic_shift_xy(sn, raw_dir, default_ior, False)
    updated_rigs = 0
    failed_rebuilds: list[str] = []

    for w_obj in target_waters:
        rig_id = str(w_obj.get(own_mod.KEY_WATER_RIG_ID, ""))
        if not rig_id:
            continue
        rig_updated = False
        pending_shift_xy = reported_shift_xy

        # 1. Rebuild managed gobo lights FIRST (before mutating any shader controls).
        gobo_entries, rig_failed = _sync_rig_gobos_phase1(
            scene,
            w_obj,
            rig_id,
            sn=sn,
            sun_obj=sun_obj,
            raw_dir=raw_dir,
            eff_preset=eff_preset,
            eff_strength=eff_strength,
            eff_mix=eff_mix,
            camera_max_peak=camera_max_peak,
            warnings=warnings,
            failed_rebuilds=failed_rebuilds,
        )
        if rig_failed:
            continue

        # 1b. Run non-rebuild sun reassignments (including NIGHT sun switches) BEFORE
        # mutating splice node groups, floor materials, or gobo energy.
        for gobo_obj, g_floor, prev_sun, rebuilt, sun_changed in gobo_entries:
            if not rebuilt and sun_changed:
                warnings.extend(
                    reassign_rig_sun(
                        w_obj,
                        gobo_obj,
                        g_floor,
                        rig_id,
                        sun_obj,
                        old_sun_obj=prev_sun,
                    )
                )

        # 2. Update managed splice node groups owned by this rig.
        for ng in bpy.data.node_groups:
            if (
                getattr(ng, "type", "") == "SHADER"
                and bool(ng.get("hoy_water_managed_ng"))
                and ng.get("hoy_water_group_kind") == "caustic_splice"
                and str(ng.get(own_mod.KEY_WATER_RIG_ID, "")) == rig_id
                and ng.get("hoy_water_owner_obj") in (None, w_obj)
            ):
                proj_en = bool(ng.get("hoy_water_shader_projection_enabled", True))
                shx, shy = _apply_sync_controls_to_tree(
                    ng,
                    ng,
                    sn,
                    strength_node_name=sn.NODE_WATER_CAUSTIC_STRENGTH,
                    proj_en=proj_en,
                    ior=ior,
                    default_ior=default_ior,
                    eff_strength=eff_strength,
                    eff_mix=eff_mix,
                    contrast=contrast,
                    camera_max_peak=camera_max_peak,
                    raw_dir=raw_dir,
                )
                if proj_en:
                    pending_shift_xy = (shx, shy)
                rig_updated = True

        # 3. Update managed floor materials owned by this rig.
        for mat in bpy.data.materials:
            if (
                bool(mat.get("hoy_water_managed_mat"))
                and not bool(mat.get("hoy_water_water_splice"))
                and str(mat.get(own_mod.KEY_WATER_RIG_ID, "")) == rig_id
                and mat.get("hoy_water_owner_obj") in (None, w_obj)
            ):
                nt = getattr(mat, "node_tree", None)
                if nt is None:
                    continue
                proj_mode = str(mat.get("hoy_water_projection_mode", "SHADER_PROJECTION"))
                proj_en = bool(
                    mat.get("hoy_water_shader_projection_enabled", proj_mode == "SHADER_PROJECTION")
                )
                _apply_sync_controls_to_tree(
                    nt,
                    mat,
                    sn,
                    strength_node_name=sn.NODE_CAUSTIC_STRENGTH,
                    proj_en=proj_en,
                    ior=ior,
                    default_ior=default_ior,
                    eff_strength=eff_strength,
                    eff_mix=eff_mix,
                    contrast=contrast,
                    camera_max_peak=camera_max_peak,
                    raw_dir=raw_dir,
                )
                rig_updated = True

        # 4. Finalize gobo controls, NIGHT deferred rebuild flags, and energy state.
        if _finalize_rig_gobos_phase4(
            gobo_entries,
            sn,
            eff_preset=eff_preset,
            eff_strength=eff_strength,
            eff_mix=eff_mix,
            camera_max_peak=camera_max_peak,
        ):
            rig_updated = True

        reported_shift_xy = pending_shift_xy
        if rig_updated:
            updated_rigs += 1

    return {
        "effective_preset": eff_preset,
        "caustic_strength": float(eff_strength),
        "golden_mix": float(eff_mix),
        "shift_xy": reported_shift_xy,
        "sun_elevation_deg": elev_deg,
        "updated_rigs": updated_rigs,
        "failed_rebuilds": failed_rebuilds,
        "warnings": warnings,
    }
