"""Rest-surface sampling, spot normalization, and orphan splash/foam cleanup for fountain rigs."""

from __future__ import annotations

from contextlib import contextmanager

import bpy
from mathutils import Vector

from . import _core_bridge
from . import _rig_ownership as own_mod
from ._fountain_common import (
    KEY_CORE_MANAGED_NG,
    KEY_FOAM_MAT_OWNER_UID,
    KEY_FOAM_SPLICED_MAT,
    KEY_IMPACT_FOAM_NG,
    KEY_IMPACT_RIPPLES_MOD,
    KEY_MANAGED_NG,
    KEY_MANAGED_OWNER_OBJ,
    KEY_MANAGED_OWNER_UID,
    KEY_MANAGED_RIG_KIND,
    KEY_WATER_FOUNTAIN_UID,
    _delete_obj_and_cleanup,
    _find_managed_impact_ripples,
    _find_managed_impact_subdiv,
    _find_managed_physika_breakup,
    _is_obj_live,
    _purge_zero_user_data,
    _same_mod,
)
from ._fountain_foam import (
    _is_impact_foam_group_node,
    _strip_impact_foam_nodes_from_material,
)


def estimate_subdiv_faces(mesh, total_levels: int) -> int:
    """Topology-aware subdivision face count estimator (handles n-gons accurately)."""
    lvl = max(0, int(total_levels))
    if lvl == 0:
        return max(1, len(mesh.polygons))
    corners = sum(int(p.loop_total) for p in mesh.polygons)
    return max(1, corners) * (4 ** (lvl - 1))


def _managed_sampling_modifiers(water_obj) -> list:
    """Return corroborated managed modifiers to hide temporarily during rest-surface Z sampling."""
    if water_obj is None:
        return []
    known = [
        m
        for m in (
            _find_managed_impact_subdiv(water_obj),
            _find_managed_impact_ripples(water_obj),
            _find_managed_physika_breakup(water_obj),
            own_mod.find_managed_subsurf_modifier(water_obj),
            own_mod.find_managed_spray_modifier(water_obj),
        )
        if m is not None
    ]
    out: list = []
    for mod in water_obj.modifiers:
        is_known = any(_same_mod(mod, km) for km in known)
        is_managed_gn = (
            mod.type == "NODES"
            and mod.node_group is not None
            and (bool(mod.node_group.get(KEY_CORE_MANAGED_NG)) or bool(mod.node_group.get(KEY_MANAGED_NG)))
        )
        if is_known or is_managed_gn:
            out.append(mod)
    return out


@contextmanager
def _hide_managed_modifiers(water_obj, *, always_update: bool = False):
    hidden: list[tuple[object, bool]] = []
    try:
        for mod in _managed_sampling_modifiers(water_obj):
            if mod.show_viewport:
                hidden.append((mod, True))
                mod.show_viewport = False
        if (always_update or hidden) and getattr(bpy.context, "view_layer", None) is not None:
            bpy.context.view_layer.update()
        yield
    finally:
        for mod, prev in hidden:
            mod.show_viewport = prev
        if hidden and getattr(bpy.context, "view_layer", None) is not None:
            bpy.context.view_layer.update()


def _stable_water_surface_z(water_obj) -> float:
    """Return rest-mesh world-space top Z with managed GN/Subsurf modifiers temporarily hidden."""
    if water_obj is None:
        return 0.0
    with _hide_managed_modifiers(water_obj, always_update=True):
        deps = bpy.context.evaluated_depsgraph_get()
        ev = water_obj.evaluated_get(deps)
        me = ev.to_mesh()
        try:
            if len(me.vertices) == 0:
                return float(water_obj.matrix_world.translation.z)
            mw = ev.matrix_world
            return float(max((mw @ v.co).z for v in me.vertices))
        finally:
            ev.to_mesh_clear()


def _project_spots_z_batch(
    water_obj,
    xy_list: list[tuple[float, float]],
    fallback_z: float,
) -> list[float]:
    """Batch-intersect vertical world rays onto rest water mesh (hides mods once, scale-safe local dist)."""
    if not xy_list:
        return []
    if water_obj is None or water_obj.type != "MESH":
        return [float(fallback_z)] * len(xy_list)
    with _hide_managed_modifiers(water_obj):
        inv_mw = water_obj.matrix_world.inverted()
        mw = water_obj.matrix_world
        out: list[float] = []
        for x, y in xy_list:
            p0_l = inv_mw @ Vector((float(x), float(y), float(fallback_z) + 50.0))
            p1_l = inv_mw @ Vector((float(x), float(y), float(fallback_z) - 150.0))
            delta = p1_l - p0_l
            dist_l = delta.length
            if dist_l > 1e-8:
                hit, loc_l, _norm_l, _idx = water_obj.ray_cast(p0_l, delta / dist_l, distance=dist_l)
                out.append(float((mw @ loc_l).z) if hit else float(fallback_z))
            else:
                out.append(float(fallback_z))
        return out


def _normalize_spots(spots) -> list:
    imp_mod = _core_bridge.load_impact_spots_module()
    out = []
    for idx, item in enumerate(spots):
        label = f"impact_spots[{idx}]"
        if isinstance(item, imp_mod.ImpactSpot):
            out.append(imp_mod.validate_impact_spot(item.x, item.y, item.weight, label=label))
        elif isinstance(item, dict):
            if "x" not in item or "y" not in item:
                raise ValueError(f"{label} object must include 'x' and 'y'.")
            out.append(imp_mod.validate_impact_spot(item["x"], item["y"], item.get("weight", 1.0), label=label))
        else:
            if len(item) not in (2, 3):
                raise ValueError(f"{label} must be [x, y] or [x, y, weight].")
            w = item[2] if len(item) == 3 else 1.0
            out.append(imp_mod.validate_impact_spot(item[0], item[1], w, label=label))
    return out


def _has_any_impact_foam_ng() -> bool:
    return any(ng.type == "SHADER" and bool(ng.get(KEY_IMPACT_FOAM_NG)) for ng in bpy.data.node_groups)


def _splash_owner_is_live(splash_obj, live_uids_cache: list[set[str] | None]) -> bool:
    """Return True if splash_obj's owner water object is still live (lazy UID cache, handles nulled ptrs)."""
    owner_obj = splash_obj.get(KEY_MANAGED_OWNER_OBJ)
    if owner_obj is not None and _is_obj_live(owner_obj):
        return True
    uid = str(splash_obj.get(KEY_MANAGED_OWNER_UID, ""))
    if not uid:
        return False
    if live_uids_cache[0] is None:
        live_uids_cache[0] = {
            str(o.get(KEY_WATER_FOUNTAIN_UID))
            for o in bpy.data.objects
            if (KEY_WATER_FOUNTAIN_UID in o) and _is_obj_live(o)
        }
    return uid in live_uids_cache[0]


def _mat_has_impact_foam_node(mat) -> bool:
    if mat is None or mat.node_tree is None:
        return False
    return any(_is_impact_foam_group_node(nd) for nd in mat.node_tree.nodes)


def _get_live_rigged_material_state() -> tuple[set[str], set]:
    """Collect UIDs of live objects and materials owned by live objects with active impact/foam rigs."""
    live_uids: set[str] = set()
    live_mats: set = set()
    for o in bpy.data.objects:
        has_uid = KEY_WATER_FOUNTAIN_UID in o
        has_spliced = KEY_FOAM_SPLICED_MAT in o
        has_ripples = (getattr(o, "type", None) == "MESH") and (o.modifiers.get(KEY_IMPACT_RIPPLES_MOD) is not None)
        if not (has_uid or has_spliced or has_ripples) or not _is_obj_live(o):
            continue
        if has_uid:
            live_uids.add(str(o.get(KEY_WATER_FOUNTAIN_UID)))
        if has_ripples:
            for slot in getattr(o, "material_slots", ()):
                if slot.material is not None:
                    live_mats.add(slot.material)
        if has_spliced and o.get(KEY_FOAM_SPLICED_MAT) is not None:
            live_mats.add(o.get(KEY_FOAM_SPLICED_MAT))
    return live_uids, live_mats


def has_orphaned_splash_objects() -> bool:
    """Fast O(N) check: zero users_scene/node-tree scans when no splashes or orphaned foam mats exist."""
    splash_objs = [o for o in bpy.data.objects if o.get(KEY_MANAGED_RIG_KIND) == "impact_splash"]
    tagged_mats = [m for m in bpy.data.materials if KEY_FOAM_MAT_OWNER_UID in m]
    if not splash_objs and not tagged_mats:
        return False
    live_uids_cache: list[set[str] | None] = [None]
    if any(not _splash_owner_is_live(obj, live_uids_cache) for obj in splash_objs):
        return True
    if tagged_mats:
        live_uids, live_mats = _get_live_rigged_material_state()
        for mat in tagged_mats:
            if mat in live_mats:
                continue
            owner_uid = str(mat.get(KEY_FOAM_MAT_OWNER_UID, ""))
            if owner_uid and owner_uid not in live_uids and _mat_has_impact_foam_node(mat):
                return True
    return False


def strip_orphaned_impact_foam_materials(*, include_unowned: bool = False) -> int:
    """Strip foam nodes from orphaned rig materials (never strips live single-user copies or backups)."""
    if not _has_any_impact_foam_ng():
        return 0
    live_uids, live_mats = _get_live_rigged_material_state()
    stripped = 0
    for mat in list(bpy.data.materials):
        if mat in live_mats:
            continue
        owner_uid = str(mat.get(KEY_FOAM_MAT_OWNER_UID, ""))
        if not include_unowned and (not owner_uid or owner_uid in live_uids):
            continue
        if _strip_impact_foam_nodes_from_material(mat):
            stripped += 1
        if KEY_FOAM_MAT_OWNER_UID in mat:
            del mat[KEY_FOAM_MAT_OWNER_UID]
    for ng in list(bpy.data.node_groups):
        if ng.type == "SHADER" and bool(ng.get(KEY_IMPACT_FOAM_NG)) and ng.users == 0:
            bpy.data.node_groups.remove(ng)
    return stripped


def reconcile_orphaned_splash_objects() -> int:
    """Remove orphaned splash crown objects and strip foam splices owned by deleted rigs."""
    splash_objs = [o for o in list(bpy.data.objects) if o.get(KEY_MANAGED_RIG_KIND) == "impact_splash"]
    removed = 0
    if splash_objs:
        live_uids_cache: list[set[str] | None] = [None]
        candidate_meshes: list = []
        candidate_ngs: list = []
        for obj in splash_objs:
            if not _splash_owner_is_live(obj, live_uids_cache):
                _delete_obj_and_cleanup(obj, candidate_meshes, candidate_ngs)
                removed += 1
        _purge_zero_user_data(candidate_meshes, candidate_ngs)
    strip_orphaned_impact_foam_materials(include_unowned=False)
    return removed
