"""Sun direction conversion, world sky discovery, and Light Linking reassignment."""

from __future__ import annotations

import logging
import math

import bpy
from mathutils import Vector

from . import _core_bridge
from . import _rig_ownership as own_mod

_log = logging.getLogger(__name__)
_SUPPORTED_SKY_TYPES = ("SINGLE_SCATTERING", "MULTIPLE_SCATTERING", "NISHITA")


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
