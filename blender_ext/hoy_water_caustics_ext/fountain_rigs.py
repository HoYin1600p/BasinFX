"""Configurable water impact contact, procedural fountain breakup, and Physika adapter rigs."""

from __future__ import annotations

import json
import math
import random
from typing import Sequence
import uuid

import bpy
from mathutils import Vector

from . import _core_bridge
from . import _rig_ownership as own_mod
from . import gn_ripples

KEY_IMPACT_SUBDIV_MOD = "HoY_ImpactSubdiv"
KEY_IMPACT_RIPPLES_MOD = "HoY_GN_WaterImpactRipples"
KEY_IMPACT_FOAM_NODE = "HoY_ImpactFoamLayer"
KEY_PHYS_BREAKUP_MOD = "HoY_GN_PhysikaBreakup"

KEY_MANAGED_RIG_KIND = "hoy_water_fountain_rig_kind"
KEY_MANAGED_OWNER = "hoy_water_fountain_owner"
KEY_MANAGED_OWNER_OBJ = "hoy_water_fountain_owner_obj"
KEY_MANAGED_OWNER_UID = "hoy_water_fountain_owner_uid"
KEY_WATER_FOUNTAIN_UID = "hoy_water_fountain_uid"
KEY_MANAGED_NG = "hoy_water_fountain_managed_ng"
KEY_CORE_MANAGED_NG = "hoy_water_managed_ng"
KEY_CORE_GROUP_KIND = "hoy_water_group_kind"
KEY_IMPACT_FOAM_NG = "hoy_water_impact_foam_ng"

# Stored on water_obj for safe unhook / re-hook across caustic rig apply & detach.
KEY_FOAM_SPLICED_MAT = "hoy_water_impact_foam_mat"
KEY_FOAM_ORIG_MAT = "hoy_water_impact_foam_orig_mat"
KEY_FOAM_SLOT_IDX = "hoy_water_impact_foam_slot_idx"
KEY_FOAM_SLOT_LINK = "hoy_water_impact_foam_slot_link"
KEY_FOAM_SLOT_WAS_EMPTY = "hoy_water_impact_foam_was_empty"
KEY_FOAM_COPIED_MAT = "hoy_water_impact_foam_copied_mat"
KEY_FOAM_PARAMS_JSON = "hoy_water_impact_foam_params_json"
KEY_FOAM_MAT_OWNER_UID = "hoy_water_impact_foam_owner_uid"
KEY_IMPACT_SUBDIV_UID = "hoy_water_impact_subdiv_uid"
KEY_IMPACT_RIPPLES_UID = "hoy_water_impact_ripples_uid"
KEY_PHYS_BREAKUP_UID = "hoy_water_physika_breakup_uid"

_MAX_SUBDIV_FACES = 250_000
_MAX_IMPACT_SPOTS = 64
_MAX_TOTAL_SPLASH_DROPLETS = 50_000


def _same_mod(a, b) -> bool:
    """Compare two Blender modifier RNA wrappers reliably (Blender creates new wrappers per access)."""
    if a is None or b is None:
        return False
    if a == b:
        return True
    try:
        return int(a.persistent_uid) == int(b.persistent_uid)
    except Exception:  # noqa: BLE001
        return False


def _ng_has_input_sockets(ng, required: tuple[str, ...]) -> bool:
    try:
        found = {
            item.name
            for item in ng.interface.items_tree
            if getattr(item, "item_type", None) == "SOCKET" and getattr(item, "in_out", None) == "INPUT"
        }
    except Exception:  # noqa: BLE001
        return False
    return all(name in found for name in required)


def _is_managed_impact_ripples_mod(mod) -> bool:
    if (
        mod is None
        or mod.type != "NODES"
        or mod.node_group is None
        or not bool(mod.node_group.get(KEY_MANAGED_NG))
    ):
        return False
    kind = mod.node_group.get(KEY_CORE_GROUP_KIND)
    if kind == "impact_ripples":
        return True
    if kind is None:
        return mod.node_group.name.startswith(KEY_IMPACT_RIPPLES_MOD) and _ng_has_input_sockets(
            mod.node_group, ("Ripple Scale", "Crater Scale", "Foam Scale")
        )
    return False


def _is_managed_physika_mod(mod) -> bool:
    if (
        mod is None
        or mod.type != "NODES"
        or mod.node_group is None
        or not bool(mod.node_group.get(KEY_MANAGED_NG))
    ):
        return False
    kind = mod.node_group.get(KEY_CORE_GROUP_KIND)
    if kind == "physika_breakup":
        return True
    if kind is None:
        return mod.node_group.name.startswith(KEY_PHYS_BREAKUP_MOD) and _ng_has_input_sockets(
            mod.node_group, ("Erode Threshold",)
        )
    return False


def _is_managed_impact_subdiv_mod(mod) -> bool:
    return (
        mod is not None
        and mod.type == "SUBSURF"
        and mod.subdivision_type == "SIMPLE"
        and mod.name.startswith(KEY_IMPACT_SUBDIV_MOD)
    )


def estimate_subdiv_faces(mesh, total_levels: int) -> int:
    """Topology-aware subdivision face count estimator (handles n-gons accurately)."""
    lvl = max(0, int(total_levels))
    if lvl == 0:
        return max(1, len(mesh.polygons))
    corners = sum(int(p.loop_total) for p in mesh.polygons)
    return max(1, corners) * (4 ** (lvl - 1))


def _find_managed_impact_ripples(water_obj):
    if water_obj is None:
        return None
    if KEY_IMPACT_RIPPLES_UID in water_obj:
        want = own_mod.parse_uid_int(water_obj[KEY_IMPACT_RIPPLES_UID])
        if want is None:
            return None
        for mod in water_obj.modifiers:
            if _is_managed_impact_ripples_mod(mod) and own_mod.parse_uid_int(getattr(mod, "persistent_uid", None)) == want:
                return mod
        return None
    for mod in water_obj.modifiers:
        if mod.name == KEY_IMPACT_RIPPLES_MOD and _is_managed_impact_ripples_mod(mod):
            return mod
    return None


def _find_managed_impact_subdiv(water_obj):
    """Read-only lookup of positively owned managed impact subdiv (requires KEY_IMPACT_SUBDIV_UID)."""
    if water_obj is None or KEY_IMPACT_SUBDIV_UID not in water_obj:
        return None
    want = own_mod.parse_uid_int(water_obj[KEY_IMPACT_SUBDIV_UID])
    if want is None:
        return None
    for mod in water_obj.modifiers:
        if _is_managed_impact_subdiv_mod(mod) and own_mod.parse_uid_int(getattr(mod, "persistent_uid", None)) == want:
            return mod
    return None


def _find_managed_physika_breakup(obj):
    if obj is None:
        return None
    if KEY_PHYS_BREAKUP_UID in obj:
        want = own_mod.parse_uid_int(obj[KEY_PHYS_BREAKUP_UID])
        if want is None:
            return None
        for mod in obj.modifiers:
            if _is_managed_physika_mod(mod) and own_mod.parse_uid_int(getattr(mod, "persistent_uid", None)) == want:
                return mod
        return None
    for mod in obj.modifiers:
        if mod.name == KEY_PHYS_BREAKUP_MOD and _is_managed_physika_mod(mod):
            return mod
    return None


def _find_or_recover_managed_physika_breakup(obj):
    """Rebuild-only helper: recover a single corroborated Physika modifier if its stored UID is unresolved."""
    mod = _find_managed_physika_breakup(obj)
    if mod is not None or obj is None or not own_mod.has_stored_uid(obj, KEY_PHYS_BREAKUP_UID):
        return mod
    corroborated = [m for m in obj.modifiers if _is_managed_physika_mod(m)]
    if len(corroborated) == 1:
        return corroborated[0]
    if len(corroborated) > 1:
        raise ValueError(
            f"Cannot rebuild Physika breakup on '{obj.name}': unresolved {KEY_PHYS_BREAKUP_UID} "
            f"alongside {len(corroborated)} managed Physika modifiers; remove duplicates first."
        )
    return None


def _is_obj_live(obj) -> bool:
    if obj is None:
        return False
    try:
        return len(obj.users_scene) > 0
    except ReferenceError:
        return False


def _resolve_water_uid(water_obj) -> str:
    """Return a unique UID for water_obj, minting a fresh one ONLY on a duplicated copy."""
    existing = water_obj.get(KEY_WATER_FOUNTAIN_UID)
    if not existing:
        uid = uuid.uuid4().hex
        water_obj[KEY_WATER_FOUNTAIN_UID] = uid
        return uid
    uid = str(existing)
    # Only check liveness on the rare objects sharing the exact same UID.
    other_live = [
        o for o in bpy.data.objects
        if o is not water_obj and str(o.get(KEY_WATER_FOUNTAIN_UID, "")) == uid and _is_obj_live(o)
    ]
    if not other_live:
        return uid
    # Check whether any managed rig object (splash, fountain, or physika) points back to water_obj vs other_live.
    matches_self = False
    matches_other = False
    for obj in bpy.data.objects:
        if obj.get(KEY_MANAGED_RIG_KIND) not in ("impact_splash", "fountain_stream", "physika_breakup"):
            continue
        if str(obj.get(KEY_MANAGED_OWNER_UID, "")) != uid:
            continue
        owner_ptr = obj.get(KEY_MANAGED_OWNER_OBJ)
        if owner_ptr is water_obj:
            matches_self = True
        elif owner_ptr in other_live:
            matches_other = True
    if matches_self and not matches_other:
        return uid
    # Duplicate (or ambiguous copy): mint fresh UID without touching the original.
    fresh = uuid.uuid4().hex
    water_obj[KEY_WATER_FOUNTAIN_UID] = fresh
    return fresh


def _set_gn_mod_input(mod, socket_identifier: str, value) -> None:
    """Safely assign a Geometry Nodes modifier input value on Blender 5.2."""
    props = getattr(mod, "properties", None)
    if props is None:
        return
    inputs = getattr(props, "inputs", None)
    if inputs is None:
        return
    sock_prop = getattr(inputs, socket_identifier, None)
    if sock_prop is not None and hasattr(sock_prop, "value"):
        sock_prop.value = value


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


def _stable_water_surface_z(water_obj) -> float:
    """Return rest-mesh world-space top Z with managed GN/Subsurf modifiers temporarily hidden."""
    if water_obj is None:
        return 0.0
    hidden: list[tuple[object, bool]] = []
    try:
        for mod in _managed_sampling_modifiers(water_obj):
            if mod.show_viewport:
                hidden.append((mod, True))
                mod.show_viewport = False
        if getattr(bpy.context, "view_layer", None) is not None:
            bpy.context.view_layer.update()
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
    finally:
        for mod, prev in hidden:
            mod.show_viewport = prev
        if hidden and getattr(bpy.context, "view_layer", None) is not None:
            bpy.context.view_layer.update()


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
    hidden: list[tuple[object, bool]] = []
    try:
        for mod in _managed_sampling_modifiers(water_obj):
            if mod.show_viewport:
                hidden.append((mod, True))
                mod.show_viewport = False
        if hidden and getattr(bpy.context, "view_layer", None) is not None:
            bpy.context.view_layer.update()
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
    finally:
        for mod, prev in hidden:
            mod.show_viewport = prev
        if hidden and getattr(bpy.context, "view_layer", None) is not None:
            bpy.context.view_layer.update()


def _ensure_frame_driver(scene: bpy.types.Scene, id_owner, data_path: str, index: int, expr: str) -> None:
    """Create or replace a safe Blender 5.2 SINGLE_PROP SCRIPTED driver reading scene.frame_current."""
    try:
        id_owner.driver_remove(data_path, index) if index >= 0 else id_owner.driver_remove(data_path)
    except (TypeError, RuntimeError, ValueError):
        pass
    fc = id_owner.driver_add(data_path, index) if index >= 0 else id_owner.driver_add(data_path)
    drv = fc.driver
    drv.type = "SCRIPTED"
    drv.use_self = False
    var = drv.variables.new()
    var.name = "f"
    var.type = "SINGLE_PROP"
    var.targets[0].id_type = "SCENE"
    var.targets[0].id = scene
    var.targets[0].data_path = "frame_current"
    drv.expression = str(expr)


def _delete_obj_and_cleanup(obj, candidate_meshes: list, candidate_ngs: list) -> None:
    if obj.type == "MESH" and obj.data is not None:
        candidate_meshes.append(obj.data)
    for mod in list(obj.modifiers):
        if mod.type == "NODES" and mod.node_group is not None and (
            mod.node_group.get(KEY_MANAGED_NG) or mod.node_group.get(KEY_CORE_MANAGED_NG)
        ):
            candidate_ngs.append(mod.node_group)
    bpy.data.objects.remove(obj, do_unlink=True)


def _purge_zero_user_data(candidate_meshes: list, candidate_ngs: list) -> None:
    for me in candidate_meshes:
        try:
            if me.users == 0:
                bpy.data.meshes.remove(me)
        except ReferenceError:
            pass
    for ng in candidate_ngs:
        try:
            if ng.users == 0:
                bpy.data.node_groups.remove(ng)
        except ReferenceError:
            pass


def _remove_managed_objects(
    kind: str,
    *,
    owner_obj=None,
    owner_key: str | None = None,
) -> int:
    """Delete managed helper objects matching kind and owner_obj pointer or owner_key string."""
    removed = 0
    candidate_meshes: list = []
    candidate_ngs: list = []
    for obj in list(bpy.data.objects):
        if obj.get(KEY_MANAGED_RIG_KIND) != kind:
            continue
        if owner_obj is not None:
            ptr = obj.get(KEY_MANAGED_OWNER_OBJ)
            if ptr is not None and _is_obj_live(ptr):
                if ptr is not owner_obj:
                    continue
            else:
                uid = str(obj.get(KEY_MANAGED_OWNER_UID, ""))
                target_uid = str(owner_obj.get(KEY_WATER_FOUNTAIN_UID, ""))
                if not (uid and target_uid and uid == target_uid):
                    continue
        elif owner_key is not None and str(obj.get(KEY_MANAGED_OWNER, "")) != str(owner_key):
            continue
        _delete_obj_and_cleanup(obj, candidate_meshes, candidate_ngs)
        removed += 1
    _purge_zero_user_data(candidate_meshes, candidate_ngs)
    return removed


def _has_any_impact_foam_ng() -> bool:
    for ng in bpy.data.node_groups:
        if ng.type == "SHADER" and bool(ng.get(KEY_IMPACT_FOAM_NG)):
            return True
    return False


def _splash_owner_is_live(splash_obj, live_uids_cache: list[set[str] | None]) -> bool:
    """Return True if splash_obj's owner water object is still live (lazy UID cache, handles nulled ptrs)."""
    owner_obj = splash_obj.get(KEY_MANAGED_OWNER_OBJ)
    if owner_obj is not None:
        if _is_obj_live(owner_obj):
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
        if not (has_uid or has_spliced or has_ripples):
            continue
        if not _is_obj_live(o):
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
    for obj in splash_objs:
        if not _splash_owner_is_live(obj, live_uids_cache):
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
        if not include_unowned:
            if not owner_uid or owner_uid in live_uids:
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


def _make_droplet_mat(name: str, froth_mix: float = 0.15, roughness: float = 0.012):
    """Create or reuse a refractive water-droplet shader with shadow-ray transparency bypass."""
    existing = bpy.data.materials.get(name)
    if existing is not None and existing.get(KEY_MANAGED_NG):
        nt = existing.node_tree
        for nd in nt.nodes:
            if nd.type == "BSDF_GLASS":
                nd.inputs["Roughness"].default_value = float(roughness)
            elif nd.type == "MIX_SHADER" and not nd.inputs["Fac"].is_linked:
                nd.inputs["Fac"].default_value = float(froth_mix)
        return existing

    mat = bpy.data.materials.new(name)
    mat[KEY_MANAGED_NG] = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    glass = nt.nodes.new("ShaderNodeBsdfGlass")
    glass.inputs["Color"].default_value = (0.96, 0.99, 1.0, 1.0)
    glass.inputs["Roughness"].default_value = float(roughness)
    glass.inputs["IOR"].default_value = 1.333
    foam = nt.nodes.new("ShaderNodeBsdfPrincipled")
    foam.inputs["Base Color"].default_value = (0.97, 0.99, 1.0, 1.0)
    foam.inputs["Roughness"].default_value = 0.22
    mix_w = nt.nodes.new("ShaderNodeMixShader")
    mix_w.inputs["Fac"].default_value = float(froth_mix)
    nt.links.new(glass.outputs["BSDF"], mix_w.inputs[1])
    nt.links.new(foam.outputs["BSDF"], mix_w.inputs[2])
    lp = nt.nodes.new("ShaderNodeLightPath")
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp.inputs["Color"].default_value = (0.94, 0.97, 0.99, 1.0)
    mix_s = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Shadow Ray"], mix_s.inputs["Fac"])
    nt.links.new(mix_w.outputs["Shader"], mix_s.inputs[1])
    nt.links.new(transp.outputs["BSDF"], mix_s.inputs[2])
    nt.links.new(mix_s.outputs["Shader"], out.inputs["Surface"])
    return mat


def _make_stream_water_mat(name: str = "HoY_FountainStreamMat"):
    """Create or reuse refractive fountain jet water shader with subtle aerated froth & shadow bypass."""
    existing = bpy.data.materials.get(name)
    if existing is not None and existing.get(KEY_MANAGED_NG):
        return existing
    mat = bpy.data.materials.new(name)
    mat[KEY_MANAGED_NG] = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    glass = nt.nodes.new("ShaderNodeBsdfGlass")
    glass.inputs["Color"].default_value = (0.95, 0.99, 1.0, 1.0)
    glass.inputs["Roughness"].default_value = 0.015
    glass.inputs["IOR"].default_value = 1.333
    foam = nt.nodes.new("ShaderNodeBsdfPrincipled")
    foam.inputs["Base Color"].default_value = (0.96, 0.99, 1.0, 1.0)
    foam.inputs["Roughness"].default_value = 0.22
    if "Specular IOR Level" in foam.inputs:
        foam.inputs["Specular IOR Level"].default_value = 0.72
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.30
    tc = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 26.0
    noise.inputs["Detail"].default_value = 8.0
    noise.inputs["Roughness"].default_value = 0.62
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
    mul_f = nt.nodes.new("ShaderNodeMath")
    mul_f.operation = "MULTIPLY"
    nt.links.new(lw.outputs["Facing"], mul_f.inputs[0])
    nt.links.new(noise.outputs["Fac"], mul_f.inputs[1])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.22
    ramp.color_ramp.elements[0].color = (0.05, 0.05, 0.05, 1.0)
    ramp.color_ramp.elements[1].position = 0.66
    ramp.color_ramp.elements[1].color = (0.60, 0.60, 0.60, 1.0)
    nt.links.new(mul_f.outputs["Value"], ramp.inputs["Fac"])
    mix_water = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(ramp.outputs["Color"], mix_water.inputs["Fac"])
    nt.links.new(glass.outputs["BSDF"], mix_water.inputs[1])
    nt.links.new(foam.outputs["BSDF"], mix_water.inputs[2])
    lp = nt.nodes.new("ShaderNodeLightPath")
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp.inputs["Color"].default_value = (0.92, 0.96, 0.99, 1.0)
    mix_shad = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Shadow Ray"], mix_shad.inputs["Fac"])
    nt.links.new(mix_water.outputs["Shader"], mix_shad.inputs[1])
    nt.links.new(transp.outputs["BSDF"], mix_shad.inputs[2])
    nt.links.new(mix_shad.outputs["Shader"], out.inputs["Surface"])
    return mat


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


# ---------------------------------------------------------------------------
# System 1: Water Impact Contact Rig (Subdiv + Ripples GN + Foam Shader + Splashes)
# ---------------------------------------------------------------------------

def _is_impact_foam_group_node(nd) -> bool:
    if nd.type != "GROUP" or nd.node_tree is None:
        return False
    return bool(nd.node_tree.get(KEY_IMPACT_FOAM_NG))


def _get_or_build_impact_foam_shader_group():
    """Return reusable HoY_ImpactFoamLayer ShaderNodeTree tagged by custom property."""
    for ng in bpy.data.node_groups:
        if ng.type == "SHADER" and bool(ng.get(KEY_IMPACT_FOAM_NG)):
            return ng

    ng = bpy.data.node_groups.new(KEY_IMPACT_FOAM_NODE, "ShaderNodeTree")
    ng[KEY_MANAGED_NG] = True
    ng[KEY_IMPACT_FOAM_NG] = True
    ng.interface.new_socket("Base Shader", in_out="INPUT", socket_type="NodeSocketShader")
    s_rmin = ng.interface.new_socket("Ramp Min", in_out="INPUT", socket_type="NodeSocketFloat")
    s_rmin.default_value = 0.12
    s_rmax = ng.interface.new_socket("Ramp Max", in_out="INPUT", socket_type="NodeSocketFloat")
    s_rmax.default_value = 0.58
    s_op = ng.interface.new_socket("Peak Opacity", in_out="INPUT", socket_type="NodeSocketFloat")
    s_op.default_value = 0.62
    s_nsc = ng.interface.new_socket("Noise Scale", in_out="INPUT", socket_type="NodeSocketFloat")
    s_nsc.default_value = 28.0
    s_nw = ng.interface.new_socket("Noise W", in_out="INPUT", socket_type="NodeSocketFloat")
    s_nw.default_value = 0.0
    s_col = ng.interface.new_socket("Foam Color", in_out="INPUT", socket_type="NodeSocketColor")
    s_col.default_value = (0.96, 0.99, 1.0, 1.0)
    s_rgh = ng.interface.new_socket("Foam Roughness", in_out="INPUT", socket_type="NodeSocketFloat")
    s_rgh.default_value = 0.24
    ng.interface.new_socket("Shader", in_out="OUTPUT", socket_type="NodeSocketShader")

    n = ng.nodes.new
    lk = ng.links.new
    g_in = n("NodeGroupInput")
    g_out = n("NodeGroupOutput")

    attr = n("ShaderNodeAttribute")
    attr.attribute_name = "impact_foam"
    tc = n("ShaderNodeTexCoord")
    noise = n("ShaderNodeTexNoise")
    noise.noise_dimensions = "4D"
    noise.inputs["Detail"].default_value = 8.0
    noise.inputs["Roughness"].default_value = 0.62
    lk(tc.outputs["Object"], noise.inputs["Vector"])
    lk(g_in.outputs["Noise Scale"], noise.inputs["Scale"])
    lk(g_in.outputs["Noise W"], noise.inputs["W"])

    mul_fn = n("ShaderNodeMath")
    mul_fn.operation = "MULTIPLY"
    lk(attr.outputs["Fac"], mul_fn.inputs[0])
    lk(noise.outputs["Fac"], mul_fn.inputs[1])

    mr = n("ShaderNodeMapRange")
    mr.clamp = True
    lk(mul_fn.outputs["Value"], mr.inputs["Value"])
    lk(g_in.outputs["Ramp Min"], mr.inputs["From Min"])
    lk(g_in.outputs["Ramp Max"], mr.inputs["From Max"])
    mr.inputs["To Min"].default_value = 0.0
    lk(g_in.outputs["Peak Opacity"], mr.inputs["To Max"])

    lp = n("ShaderNodeLightPath")
    not_shadow = n("ShaderNodeMath")
    not_shadow.operation = "SUBTRACT"
    not_shadow.inputs[0].default_value = 1.0
    lk(lp.outputs["Is Shadow Ray"], not_shadow.inputs[1])

    foam_fac = n("ShaderNodeMath")
    foam_fac.operation = "MULTIPLY"
    lk(mr.outputs["Result"], foam_fac.inputs[0])
    lk(not_shadow.outputs["Value"], foam_fac.inputs[1])

    foam_bsdf = n("ShaderNodeBsdfPrincipled")
    lk(g_in.outputs["Foam Color"], foam_bsdf.inputs["Base Color"])
    lk(g_in.outputs["Foam Roughness"], foam_bsdf.inputs["Roughness"])
    if "Specular IOR Level" in foam_bsdf.inputs:
        foam_bsdf.inputs["Specular IOR Level"].default_value = 0.68

    mix_sh = n("ShaderNodeMixShader")
    lk(foam_fac.outputs["Value"], mix_sh.inputs["Fac"])
    lk(g_in.outputs["Base Shader"], mix_sh.inputs[1])
    lk(foam_bsdf.outputs["BSDF"], mix_sh.inputs[2])
    lk(mix_sh.outputs["Shader"], g_out.inputs["Shader"])
    return ng


def _strip_impact_foam_nodes_from_material(mat) -> bool:
    """Remove ALL HoY_ImpactFoamLayer nodes from mat, preserving any downstream user nodes."""
    if mat is None or mat.node_tree is None:
        return False
    nt = mat.node_tree
    removed = False
    for nd in [x for x in list(nt.nodes) if _is_impact_foam_group_node(x)]:
        base_sock = nd.inputs["Base Shader"].links[0].from_socket if nd.inputs["Base Shader"].is_linked else None
        out_links = [(lk.to_socket) for lk in list(nd.outputs["Shader"].links)]
        if base_sock is not None:
            for to_sock in out_links:
                nt.links.new(base_sock, to_sock)
        nt.nodes.remove(nd)
        removed = True
    return removed


def _mat_used_by_other_objects(mat, self_obj) -> bool:
    for obj in bpy.data.objects:
        if obj is self_obj:
            continue
        for slot in getattr(obj, "material_slots", ()):
            if slot.material is mat:
                return True
    return False


def _mat_spliced_by_other_water(mat, self_obj) -> bool:
    for obj in bpy.data.objects:
        if obj is self_obj:
            continue
        if obj.get(KEY_FOAM_SPLICED_MAT) is mat:
            return True
    return False


def hook_water_impact_foam_shader(
    scene: bpy.types.Scene,
    water_obj,
    *,
    ramp_min: float = 0.12,
    ramp_max: float = 0.58,
    peak_opacity: float = 0.62,
    noise_scale: float = 28.0,
    drift_speed: float = 0.008,
    foam_color: tuple[float, float, float] = (0.96, 0.99, 1.0),
    foam_roughness: float = 0.24,
    target_slot_idx: int | None = None,
) -> tuple[bool, str | None]:
    """Idempotently splice or update HoY_ImpactFoamLayer (per-object copy if material is shared)."""
    params_payload = json.dumps(
        {
            "ramp_min": float(ramp_min),
            "ramp_max": float(ramp_max),
            "peak_opacity": float(peak_opacity),
            "noise_scale": float(noise_scale),
            "drift_speed": float(drift_speed),
            "foam_color": [float(foam_color[0]), float(foam_color[1]), float(foam_color[2])],
            "foam_roughness": float(foam_roughness),
        },
        separators=(",", ":"),
    )
    # Persist params before ANY recoverable early return so later caustic rig apply can re-hook cleanly.
    water_obj[KEY_FOAM_PARAMS_JSON] = params_payload

    slot_idx = max(0, int(water_obj.active_material_index))
    mat = None
    if target_slot_idx is not None and 0 <= int(target_slot_idx) < len(water_obj.material_slots):
        slot_idx = int(target_slot_idx)
        mat = water_obj.material_slots[slot_idx].material
    if mat is None:
        slot_idx = max(0, int(water_obj.active_material_index))
        mat = water_obj.active_material
    if mat is None:
        for i, s in enumerate(water_obj.material_slots):
            if s.material is not None:
                slot_idx = i
                mat = s.material
                break
    if mat is None or mat.node_tree is None:
        return False, (
            f"Water '{water_obj.name}' has no node-based material; saved foam settings "
            "(apply the water caustic rig or re-run the impact contact rig after assigning a material)."
        )

    # If switching to a different slot while another slot holds our _ImpactCopy, restore the old copy first!
    prev_copied = water_obj.get(KEY_FOAM_COPIED_MAT)
    prev_slot_idx = int(water_obj.get(KEY_FOAM_SLOT_IDX, -1)) if KEY_FOAM_SLOT_IDX in water_obj else -1
    if prev_copied is not None and (prev_slot_idx != slot_idx or prev_copied is not mat):
        _restore_isolated_foam_slot(water_obj)
        if 0 <= slot_idx < len(water_obj.material_slots):
            mat = water_obj.material_slots[slot_idx].material
        if mat is None or mat.node_tree is None:
            return False, (
                f"Water '{water_obj.name}' has no node-based material; saved foam settings "
                "(apply the water caustic rig or re-run the impact contact rig after assigning a material)."
            )

    # Always isolate when shared with another object, even if water_obj inherited KEY_FOAM_COPIED_MAT via Duplicate!
    if _mat_used_by_other_objects(mat, water_obj):
        slot = water_obj.material_slots[slot_idx]
        if not (water_obj.get(KEY_FOAM_COPIED_MAT) is mat and KEY_FOAM_ORIG_MAT in water_obj):
            water_obj[KEY_FOAM_ORIG_MAT] = slot.material
            water_obj[KEY_FOAM_SLOT_LINK] = slot.link
            water_obj[KEY_FOAM_SLOT_WAS_EMPTY] = (slot.material is None)
        water_obj[KEY_FOAM_SLOT_IDX] = slot_idx
        base_name = mat.name[:-11] if mat.name.endswith("_ImpactCopy") else mat.name
        copied = mat.copy()
        copied.name = f"{base_name}_ImpactCopy"
        copied[KEY_MANAGED_NG] = True
        slot.link = "OBJECT"
        slot.material = copied
        water_obj[KEY_FOAM_COPIED_MAT] = copied
        mat = copied

    nt = mat.node_tree
    out = next((nd for nd in nt.nodes if nd.type == "OUTPUT_MATERIAL" and nd.is_active_output), None)
    if out is None:
        out = next((nd for nd in nt.nodes if nd.type == "OUTPUT_MATERIAL"), None)
    if out is None or not out.inputs["Surface"].is_linked:
        return False, f"Material '{mat.name}' output Surface is unlinked; skipped impact foam shader splice."

    # Collect nodes upstream of active Material Output.Surface so disconnected foam nodes are replaced.
    connected_nodes: set = set()
    stack = [out]
    while stack:
        cur = stack.pop()
        if cur in connected_nodes:
            continue
        connected_nodes.add(cur)
        for inp in cur.inputs:
            for lk in inp.links:
                if lk.from_node not in connected_nodes:
                    stack.append(lk.from_node)

    existing_groups = [nd for nd in list(nt.nodes) if _is_impact_foam_group_node(nd)]
    connected_groups = [nd for nd in existing_groups if nd in connected_nodes]
    for nd in existing_groups:
        if nd not in connected_nodes:
            base_sock = nd.inputs["Base Shader"].links[0].from_socket if nd.inputs["Base Shader"].is_linked else None
            if base_sock is not None:
                for lk in list(nd.outputs["Shader"].links):
                    nt.links.new(base_sock, lk.to_socket)
            nt.nodes.remove(nd)
    if connected_groups:
        grp_node = connected_groups[0]
        for extra in connected_groups[1:]:
            base_sock = extra.inputs["Base Shader"].links[0].from_socket if extra.inputs["Base Shader"].is_linked else None
            if base_sock is not None:
                for lk in list(extra.outputs["Shader"].links):
                    nt.links.new(base_sock, lk.to_socket)
            nt.nodes.remove(extra)
    else:
        ng = _get_or_build_impact_foam_shader_group()
        orig_sock = out.inputs["Surface"].links[0].from_socket
        grp_node = nt.nodes.new("ShaderNodeGroup")
        grp_node.name = KEY_IMPACT_FOAM_NODE
        grp_node.node_tree = ng
        nt.links.new(orig_sock, grp_node.inputs["Base Shader"])
        nt.links.new(grp_node.outputs["Shader"], out.inputs["Surface"])

    grp_node.inputs["Ramp Min"].default_value = float(ramp_min)
    grp_node.inputs["Ramp Max"].default_value = float(ramp_max)
    grp_node.inputs["Peak Opacity"].default_value = float(peak_opacity)
    grp_node.inputs["Noise Scale"].default_value = float(noise_scale)
    grp_node.inputs["Foam Color"].default_value = (float(foam_color[0]), float(foam_color[1]), float(foam_color[2]), 1.0)
    grp_node.inputs["Foam Roughness"].default_value = float(foam_roughness)
    _ensure_frame_driver(scene, grp_node.inputs["Noise W"], "default_value", -1, f"{float(drift_speed):.6f} * (f - 1.0)")

    mat[KEY_FOAM_MAT_OWNER_UID] = _resolve_water_uid(water_obj)
    water_obj[KEY_FOAM_SPLICED_MAT] = mat
    water_obj[KEY_FOAM_PARAMS_JSON] = json.dumps(
        {
            "ramp_min": float(ramp_min),
            "ramp_max": float(ramp_max),
            "peak_opacity": float(peak_opacity),
            "noise_scale": float(noise_scale),
            "drift_speed": float(drift_speed),
            "foam_color": [float(foam_color[0]), float(foam_color[1]), float(foam_color[2])],
            "foam_roughness": float(foam_roughness),
        },
        separators=(",", ":"),
    )
    return True, None


def _restore_isolated_foam_slot(water_obj) -> None:
    """Restore an OBJECT-linked _ImpactCopy material slot and purge the copy if now unused."""
    copied_mat = water_obj.get(KEY_FOAM_COPIED_MAT)
    orig_mat = water_obj.get(KEY_FOAM_ORIG_MAT)
    orig_link = str(water_obj.get(KEY_FOAM_SLOT_LINK, "DATA"))
    was_empty = bool(water_obj.get(KEY_FOAM_SLOT_WAS_EMPTY, False))
    idx = int(water_obj.get(KEY_FOAM_SLOT_IDX, 0))
    if copied_mat is not None and 0 <= idx < len(water_obj.material_slots):
        slot = water_obj.material_slots[idx]
        if slot.material is copied_mat:
            slot.material = None
            slot.link = orig_link
            if orig_link == "OBJECT":
                slot.material = None if was_empty else orig_mat
            elif not was_empty:
                data_mat = water_obj.data.materials[idx] if idx < len(water_obj.data.materials) else None
                if data_mat is not orig_mat and water_obj.data.users == 1:
                    slot.material = orig_mat
                elif data_mat is not orig_mat:
                    slot.link = "OBJECT"
                    slot.material = orig_mat
    for prop_key in (
        KEY_FOAM_SPLICED_MAT,
        KEY_FOAM_ORIG_MAT,
        KEY_FOAM_SLOT_IDX,
        KEY_FOAM_SLOT_LINK,
        KEY_FOAM_SLOT_WAS_EMPTY,
        KEY_FOAM_COPIED_MAT,
    ):
        if prop_key in water_obj:
            del water_obj[prop_key]
    if copied_mat is not None:
        try:
            if copied_mat.users == 0:
                bpy.data.materials.remove(copied_mat)
        except ReferenceError:
            pass


def unhook_water_impact_foam_shader(water_obj) -> bool:
    """Safely unhook HoY_ImpactFoamLayer ONLY from positively owned materials (never strips user backups)."""
    if water_obj is None:
        return False
    removed = False
    water_uid = str(water_obj.get(KEY_WATER_FOUNTAIN_UID, ""))

    candidates: list = []
    for prop_key in (KEY_FOAM_SPLICED_MAT, KEY_FOAM_COPIED_MAT):
        m = water_obj.get(prop_key)
        if m is not None and m not in candidates:
            candidates.append(m)
    if water_uid:
        for slot in getattr(water_obj, "material_slots", ()):
            m = slot.material
            if m is not None and m not in candidates and str(m.get(KEY_FOAM_MAT_OWNER_UID, "")) == water_uid:
                candidates.append(m)

    for mat in candidates:
        try:
            _ = mat.name
        except ReferenceError:
            continue
        if _mat_spliced_by_other_water(mat, water_obj):
            continue
        if _strip_impact_foam_nodes_from_material(mat):
            removed = True
        if KEY_FOAM_MAT_OWNER_UID in mat:
            del mat[KEY_FOAM_MAT_OWNER_UID]

    _restore_isolated_foam_slot(water_obj)
    for prop_key in (KEY_FOAM_PARAMS_JSON,):
        if prop_key in water_obj:
            del water_obj[prop_key]

    for ng in list(bpy.data.node_groups):
        if ng.type == "SHADER" and bool(ng.get(KEY_IMPACT_FOAM_NG)) and ng.users == 0:
            bpy.data.node_groups.remove(ng)
    return removed


def rehook_impact_foam_after_caustic_rig(scene: bpy.types.Scene, water_obj) -> tuple[bool, str | None]:
    """Transfer true original shared material across caustic rig, strip old splice, and re-hook foam."""
    copied_mat = water_obj.get(KEY_FOAM_COPIED_MAT)
    foam_orig_mat = water_obj.get(KEY_FOAM_ORIG_MAT)
    foam_orig_link = water_obj.get(KEY_FOAM_SLOT_LINK)
    foam_was_empty = water_obj.get(KEY_FOAM_SLOT_WAS_EMPTY)

    # ALWAYS transfer true original material & slot link before checking ripple ownership,
    # so detach restores the user's real shared material even when the ripple UID is unresolved.
    if copied_mat is not None:
        if water_obj.get("hoy_water_orig_water_mat") is copied_mat:
            water_obj["hoy_water_orig_water_mat"] = foam_orig_mat
            if foam_orig_link is not None:
                water_obj["hoy_water_slot_link"] = str(foam_orig_link)
            if foam_was_empty is not None:
                water_obj["hoy_water_slot_was_empty"] = bool(foam_was_empty)
        else:
            idx = int(water_obj.get(KEY_FOAM_SLOT_IDX, 0))
            if 0 <= idx < len(water_obj.material_slots) and water_obj.material_slots[idx].material is copied_mat:
                slot = water_obj.material_slots[idx]
                orig_link = str(foam_orig_link or "DATA")
                was_empty = bool(foam_was_empty)
                slot.material = None
                slot.link = orig_link
                if orig_link == "OBJECT":
                    slot.material = None if was_empty else foam_orig_mat
                elif not was_empty:
                    data_mat = water_obj.data.materials[idx] if idx < len(water_obj.data.materials) else None
                    if data_mat is not foam_orig_mat and water_obj.data.users == 1:
                        slot.material = foam_orig_mat
                    elif data_mat is not foam_orig_mat:
                        slot.link = "OBJECT"
                        slot.material = foam_orig_mat

    orig_mat = water_obj.get("hoy_water_orig_water_mat")
    water_uid = str(water_obj.get(KEY_WATER_FOUNTAIN_UID, ""))
    if (
        orig_mat is not None
        and water_uid
        and str(orig_mat.get(KEY_FOAM_MAT_OWNER_UID, "")) == water_uid
        and not _mat_spliced_by_other_water(orig_mat, water_obj)
    ):
        _strip_impact_foam_nodes_from_material(orig_mat)
        del orig_mat[KEY_FOAM_MAT_OWNER_UID]

    for prop_key in (
        KEY_FOAM_SPLICED_MAT,
        KEY_FOAM_ORIG_MAT,
        KEY_FOAM_SLOT_IDX,
        KEY_FOAM_SLOT_LINK,
        KEY_FOAM_SLOT_WAS_EMPTY,
        KEY_FOAM_COPIED_MAT,
    ):
        if prop_key in water_obj:
            del water_obj[prop_key]

    if copied_mat is not None:
        try:
            if copied_mat.users == 0:
                bpy.data.materials.remove(copied_mat)
        except ReferenceError:
            pass

    raw = water_obj.get(KEY_FOAM_PARAMS_JSON)
    if not raw or _find_managed_impact_ripples(water_obj) is None:
        return False, None

    params = json.loads(str(raw))
    target_slot = int(water_obj["hoy_water_slot_idx"]) if "hoy_water_slot_idx" in water_obj else None
    return hook_water_impact_foam_shader(
        scene,
        water_obj,
        ramp_min=params["ramp_min"],
        ramp_max=params["ramp_max"],
        peak_opacity=params["peak_opacity"],
        noise_scale=params["noise_scale"],
        drift_speed=params["drift_speed"],
        foam_color=tuple(params["foam_color"]),
        foam_roughness=params["foam_roughness"],
        target_slot_idx=target_slot,
    )


def _build_water_impact_ripples_ng(
    world_spots: list[tuple[float, float, float]],
    *,
    pedestal_world_xy: tuple[float, float],
    ng_name: str,
    ripple_amplitude_m: float,
    crater_depth_m: float,
    ripple_wavelength_scale: float,
    ripple_pulse_scale: float,
    foam_radius_m: float,
    foam_strength: float,
    foam_warp_strength: float,
    include_pedestal_ring: bool,
    pedestal_radius_m: float,
    seed: int,
):
    """Build world-space GN tree tagged with hoy_water_managed_ng so rest sampling hides it."""
    old = bpy.data.node_groups.get(ng_name)
    if old is not None and old.users == 0 and bool(old.get(KEY_MANAGED_NG)):
        bpy.data.node_groups.remove(old)
    ng = bpy.data.node_groups.new(ng_name, "GeometryNodeTree")
    ng[KEY_MANAGED_NG] = True
    ng[KEY_CORE_MANAGED_NG] = True
    ng[KEY_CORE_GROUP_KIND] = "impact_ripples"

    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    s_rip = ng.interface.new_socket("Ripple Scale", in_out="INPUT", socket_type="NodeSocketFloat")
    s_rip.default_value = 1.0
    s_cra = ng.interface.new_socket("Crater Scale", in_out="INPUT", socket_type="NodeSocketFloat")
    s_cra.default_value = 1.0
    s_fom = ng.interface.new_socket("Foam Scale", in_out="INPUT", socket_type="NodeSocketFloat")
    s_fom.default_value = 1.0
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    n = ng.nodes.new
    lk = ng.links.new

    def mop(op: str, a=None, b=None):
        nd = n("ShaderNodeMath")
        nd.operation = op
        if a is not None:
            if isinstance(a, (int, float)):
                nd.inputs[0].default_value = float(a)
            else:
                lk(a, nd.inputs[0])
        if b is not None:
            if isinstance(b, (int, float)):
                nd.inputs[1].default_value = float(b)
            else:
                lk(b, nd.inputs[1])
        return nd.outputs["Value"]

    def mr(val, f0, f1, t0, t1, clamp=True):
        nd = n("ShaderNodeMapRange")
        nd.clamp = clamp
        lk(val, nd.inputs["Value"])
        nd.inputs["From Min"].default_value = float(f0)
        nd.inputs["From Max"].default_value = float(f1)
        nd.inputs["To Min"].default_value = float(t0)
        nd.inputs["To Max"].default_value = float(t1)
        return nd.outputs["Result"]

    src = n("NodeGroupInput")
    dst = n("NodeGroupOutput")
    sec = n("GeometryNodeInputSceneTime").outputs["Seconds"]

    # Transform Position to WORLD space so all metre-named radii/wavelengths stay exact under scale/rotation.
    self_obj = n("GeometryNodeSelfObject")
    obj_info = n("GeometryNodeObjectInfo")
    obj_info.transform_space = "ORIGINAL"
    lk(self_obj.outputs["Self Object"], obj_info.inputs["Object"])
    inv_mat = n("FunctionNodeInvertMatrix")
    lk(obj_info.outputs["Transform"], inv_mat.inputs["Matrix"])

    pos_local = n("GeometryNodeInputPosition").outputs["Position"]
    wpos = n("FunctionNodeTransformPoint")
    lk(pos_local, wpos.inputs["Vector"])
    lk(obj_info.outputs["Transform"], wpos.inputs["Transform"])
    sep = n("ShaderNodeSeparateXYZ")
    lk(wpos.outputs["Vector"], sep.inputs["Vector"])
    px, py = sep.outputs["X"], sep.outputs["Y"]

    n_coord = n("ShaderNodeCombineXYZ")
    lk(px, n_coord.inputs["X"])
    lk(py, n_coord.inputs["Y"])
    lk(mop("MULTIPLY", sec, 0.25), n_coord.inputs["Z"])

    n_low = n("ShaderNodeTexNoise")
    n_low.noise_dimensions = "3D"
    n_low.inputs["Scale"].default_value = 6.5
    n_low.inputs["Detail"].default_value = 4.0
    n_low.inputs["Roughness"].default_value = 0.55
    lk(n_coord.outputs["Vector"], n_low.inputs["Vector"])
    warp_low = mop("MULTIPLY", mop("SUBTRACT", n_low.outputs["Fac"], 0.5), 2.0)

    n_med = n("ShaderNodeTexNoise")
    n_med.noise_dimensions = "3D"
    n_med.inputs["Scale"].default_value = 14.0
    n_med.inputs["Detail"].default_value = 5.0
    n_med.inputs["Roughness"].default_value = 0.60
    lk(n_coord.outputs["Vector"], n_med.inputs["Vector"])
    warp_med = mop("MULTIPLY", mop("SUBTRACT", n_med.outputs["Fac"], 0.5), 2.0)
    ring_mod = mr(mop("ADD", 0.5, mop("MULTIPLY", 0.5, warp_med)), 0.0, 1.0, 0.0, 1.0, clamp=True)

    wl_inv = 1.0 / max(0.05, float(ripple_wavelength_scale))
    pulse_s = max(0.0, float(ripple_pulse_scale))
    total_ring = None
    total_crater = None
    total_foam = None

    for idx, (ix, iy, w) in enumerate(world_spots):
        rng = random.Random(int(seed) + idx * 97)
        rad_scale = rng.uniform(0.68, 1.32) * (0.72 if w < 0.75 else 1.0)
        str_scale = rng.uniform(0.65, 1.28) * w
        omega = rng.uniform(20.0, 34.0) * pulse_s
        k_wave = rng.uniform(38.0, 50.0) * wl_inv
        phase0 = rng.uniform(0.0, 2.0 * math.pi)
        ell_ang = rng.uniform(0.0, math.pi)
        ell_stretch = rng.uniform(0.84, 1.18)
        ec, es = math.cos(ell_ang), math.sin(ell_ang)

        dx = mop("SUBTRACT", px, float(ix))
        dy = mop("SUBTRACT", py, float(iy))
        d2 = mop("ADD", mop("MULTIPLY", dx, dx), mop("MULTIPLY", dy, dy))
        d = mop("SQRT", d2)

        phase = mop("ADD", mop("SUBTRACT", mop("MULTIPLY", k_wave, d), mop("MULTIPLY", omega, sec)), phase0)
        sin_p = mop("SINE", phase)
        env_r = mop("EXPONENT", mop("DIVIDE", d, -0.34 * rad_scale))
        center_ramp = mr(d, 0.0, 0.035, 0.0, 1.0, clamp=True)
        ring = mop("MULTIPLY", mop("MULTIPLY", float(ripple_amplitude_m) * str_scale, env_r), mop("MULTIPLY", sin_p, center_ramp))
        crater_r = 0.075 * rad_scale
        crater_e = mop("EXPONENT", mop("MULTIPLY", -1.0, mop("DIVIDE", d2, crater_r * crater_r)))
        crater = mop("MULTIPLY", -abs(float(crater_depth_m)) * str_scale, crater_e)

        lx = mop("MULTIPLY", mop("ADD", mop("MULTIPLY", dx, ec), mop("MULTIPLY", dy, es)), ell_stretch)
        ly = mop("MULTIPLY", mop("SUBTRACT", mop("MULTIPLY", dy, ec), mop("MULTIPLY", dx, es)), 1.0 / ell_stretch)
        d_ell = mop("SQRT", mop("ADD", mop("MULTIPLY", lx, lx), mop("MULTIPLY", ly, ly)))
        d_foam = mop(
            "MAXIMUM",
            mop("ADD", mop("ADD", d_ell, mop("MULTIPLY", float(foam_warp_strength), warp_low)), mop("MULTIPLY", 0.42 * float(foam_warp_strength), warp_med)),
            0.0,
        )
        r_core = max(0.01, float(foam_radius_m) * rad_scale)
        foam_core = mop(
            "MULTIPLY",
            float(foam_strength) * str_scale,
            mop("EXPONENT", mop("MULTIPLY", -1.0, mop("DIVIDE", mop("MULTIPLY", d_foam, d_foam), r_core * r_core))),
        )
        sin_pos = mop("MAXIMUM", sin_p, 0.0)
        foam_ring = mop(
            "MULTIPLY",
            mop("MULTIPLY", 0.53 * float(foam_strength) * str_scale, mop("EXPONENT", mop("DIVIDE", d_foam, -0.24 * rad_scale))),
            mop("MULTIPLY", mop("MULTIPLY", sin_pos, sin_pos), ring_mod),
        )
        f_i = mop("ADD", foam_core, foam_ring)

        total_ring = ring if total_ring is None else mop("ADD", total_ring, ring)
        total_crater = crater if total_crater is None else mop("ADD", total_crater, crater)
        total_foam = f_i if total_foam is None else mop("ADD", total_foam, f_i)

    if include_pedestal_ring:
        pdx = mop("SUBTRACT", px, float(pedestal_world_xy[0]))
        pdy = mop("SUBTRACT", py, float(pedestal_world_xy[1]))
        r_ped = mop("SQRT", mop("ADD", mop("MULTIPLY", pdx, pdx), mop("MULTIPLY", pdy, pdy)))
        d_ped = mop("ABSOLUTE", mop("SUBTRACT", r_ped, float(pedestal_radius_m)))
        ped_ramp = mr(r_ped, max(0.02, float(pedestal_radius_m) - 0.07), max(0.05, float(pedestal_radius_m) - 0.02), 0.0, 1.0, clamp=True)
        ped_h = mop(
            "MULTIPLY",
            mop("MULTIPLY", 0.43 * float(ripple_amplitude_m), mop("EXPONENT", mop("DIVIDE", d_ped, -0.22))),
            mop("MULTIPLY", mop("SINE", mop("SUBTRACT", mop("MULTIPLY", 48.0 * wl_inv, r_ped), mop("MULTIPLY", 24.0 * pulse_s, sec))), ped_ramp),
        )
        d_ped_f = mop("MAXIMUM", mop("ADD", d_ped, mop("MULTIPLY", 0.58 * float(foam_warp_strength), warp_low)), 0.0)
        ped_f = mop(
            "MULTIPLY",
            0.50 * float(foam_strength),
            mop("EXPONENT", mop("MULTIPLY", -1.0, mop("DIVIDE", mop("MULTIPLY", d_ped_f, d_ped_f), 0.085 * 0.085))),
        )
        total_ring = ped_h if total_ring is None else mop("ADD", total_ring, ped_h)
        total_foam = ped_f if total_foam is None else mop("ADD", total_foam, ped_f)

    ring_val = 0.0 if total_ring is None else mop("MULTIPLY", total_ring, src.outputs["Ripple Scale"])
    crater_val = 0.0 if total_crater is None else mop("MULTIPLY", total_crater, src.outputs["Crater Scale"])
    total_h = mop("ADD", ring_val, crater_val)

    foam_scaled = 0.0 if total_foam is None else mop("MULTIPLY", total_foam, src.outputs["Foam Scale"])
    clamp_foam = n("ShaderNodeClamp")
    clamp_foam.inputs["Min"].default_value = 0.0
    clamp_foam.inputs["Max"].default_value = 1.0
    if isinstance(foam_scaled, (int, float)):
        clamp_foam.inputs["Value"].default_value = float(foam_scaled)
    else:
        lk(foam_scaled, clamp_foam.inputs["Value"])

    # Convert world +Z displacement vector back to local space cleanly.
    disp_w = n("ShaderNodeCombineXYZ")
    if isinstance(total_h, (int, float)):
        disp_w.inputs["Z"].default_value = float(total_h)
    else:
        lk(total_h, disp_w.inputs["Z"])
    disp_l = n("FunctionNodeTransformDirection")
    lk(disp_w.outputs["Vector"], disp_l.inputs["Direction"])
    lk(inv_mat.outputs["Matrix"], disp_l.inputs["Transform"])

    set_pos = n("GeometryNodeSetPosition")
    lk(src.outputs["Geometry"], set_pos.inputs["Geometry"])
    lk(disp_l.outputs["Direction"], set_pos.inputs["Offset"])

    store_foam = n("GeometryNodeStoreNamedAttribute")
    store_foam.data_type = "FLOAT"
    store_foam.domain = "POINT"
    store_foam.inputs["Name"].default_value = "impact_foam"
    lk(set_pos.outputs["Geometry"], store_foam.inputs["Geometry"])
    lk(clamp_foam.outputs["Result"], store_foam.inputs["Value"])

    smooth = n("GeometryNodeSetShadeSmooth")
    lk(store_foam.outputs["Geometry"], smooth.inputs["Geometry"])
    lk(smooth.outputs["Geometry"], dst.inputs["Geometry"])
    return ng


def _build_impact_splash_object(
    scene: bpy.types.Scene,
    spot_xyz_w: list[tuple[float, float, float, float]],
    droplet_mat,
    *,
    owner_obj,
    obj_name: str,
    droplets_per_spot: int,
    vz_min: float,
    vz_max: float,
    vr_min: float,
    vr_max: float,
    radius_min: float,
    radius_max: float,
    jitter_m: float,
    include_center_ring: bool,
    center_xyz: tuple[float, float, float],
    center_ring_count: int,
    center_ring_r_min: float,
    center_ring_r_max: float,
    seed: int,
):
    """Create persistent world-space rebounding splash crowns launching cleanly from per-spot surface Z."""
    _remove_managed_objects("impact_splash", owner_obj=owner_obj)
    rng = random.Random(int(seed))
    g = 9.81
    positions = []
    attrs = {
        "sp_x0": [],
        "sp_y0": [],
        "sp_z0": [],
        "sp_vx": [],
        "sp_vy": [],
        "sp_vz0": [],
        "sp_t_life": [],
        "sp_u_off": [],
        "sp_rad": [],
    }
    for ix, iy, iz, w in spot_xyz_w:
        cnt = max(1, int(round(int(droplets_per_spot) * w)))
        vel_scale = 0.75 if w < 0.75 else 1.0
        for _ in range(cnt):
            ang = rng.uniform(0.0, 2.0 * math.pi)
            jr = rng.uniform(0.0, max(0.0, float(jitter_m)))
            ca, sa = math.cos(ang), math.sin(ang)
            vr_out = rng.uniform(float(vr_min), max(float(vr_min), float(vr_max))) * vel_scale
            vz_up = rng.uniform(max(0.1, float(vz_min)), max(0.1, float(vz_min), float(vz_max))) * vel_scale
            positions.append((0.0, 0.0, 0.0))
            attrs["sp_x0"].append(float(ix) + jr * ca)
            attrs["sp_y0"].append(float(iy) + jr * sa)
            attrs["sp_z0"].append(float(iz))
            attrs["sp_vx"].append(vr_out * ca)
            attrs["sp_vy"].append(vr_out * sa)
            attrs["sp_vz0"].append(vz_up)
            attrs["sp_t_life"].append(((2.0 * vz_up) / g) / 0.84)
            attrs["sp_u_off"].append(rng.random())
            attrs["sp_rad"].append(rng.uniform(float(radius_min), max(float(radius_min), float(radius_max))))

    if include_center_ring and int(center_ring_count) > 0:
        cx, cy, cz = float(center_xyz[0]), float(center_xyz[1]), float(center_xyz[2])
        for _ in range(int(center_ring_count)):
            ang = rng.uniform(0.0, 2.0 * math.pi)
            jr = rng.uniform(float(center_ring_r_min), max(float(center_ring_r_min), float(center_ring_r_max)))
            ca, sa = math.cos(ang), math.sin(ang)
            vr_out = rng.uniform(float(vr_min), max(float(vr_min), float(vr_max) * 0.85))
            vz_up = rng.uniform(max(0.1, float(vz_min)), max(0.1, float(vz_min), float(vz_max) * 0.90))
            positions.append((0.0, 0.0, 0.0))
            attrs["sp_x0"].append(cx + jr * ca)
            attrs["sp_y0"].append(cy + jr * sa)
            attrs["sp_z0"].append(cz)
            attrs["sp_vx"].append(vr_out * ca)
            attrs["sp_vy"].append(vr_out * sa)
            attrs["sp_vz0"].append(vz_up)
            attrs["sp_t_life"].append(((2.0 * vz_up) / g) / 0.84)
            attrs["sp_u_off"].append(rng.random())
            attrs["sp_rad"].append(rng.uniform(float(radius_min), max(float(radius_min), float(radius_max))))

    if not positions:
        return None

    uid = _resolve_water_uid(owner_obj)
    me = bpy.data.meshes.new(f"{obj_name}Mesh")
    me.from_pydata(positions, [], [])
    me.update()
    for name, vals in attrs.items():
        me.attributes.new(name, "FLOAT", "POINT").data.foreach_set("value", vals)
    ob = bpy.data.objects.new(obj_name, me)
    ob[KEY_MANAGED_RIG_KIND] = "impact_splash"
    ob[KEY_MANAGED_OWNER_OBJ] = owner_obj
    ob[KEY_MANAGED_OWNER_UID] = uid
    ob[KEY_MANAGED_OWNER] = uid
    scene.collection.objects.link(ob)

    ng = bpy.data.node_groups.new(f"HoY_GN_{obj_name}", "GeometryNodeTree")
    ng[KEY_MANAGED_NG] = True
    ng[KEY_CORE_GROUP_KIND] = "impact_splash"
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    s_dsc = ng.interface.new_socket("Droplet Scale", in_out="INPUT", socket_type="NodeSocketFloat")
    s_dsc.default_value = 1.0
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    n = ng.nodes.new
    lk = ng.links.new

    def na(attr_name: str):
        nd = n("GeometryNodeInputNamedAttribute")
        nd.data_type = "FLOAT"
        nd.inputs["Name"].default_value = attr_name
        return nd.outputs["Attribute"]

    def mop(op: str, a=None, b=None):
        nd = n("ShaderNodeMath")
        nd.operation = op
        if a is not None:
            if isinstance(a, (int, float)):
                nd.inputs[0].default_value = float(a)
            else:
                lk(a, nd.inputs[0])
        if b is not None:
            if isinstance(b, (int, float)):
                nd.inputs[1].default_value = float(b)
            else:
                lk(b, nd.inputs[1])
        return nd.outputs["Value"]

    def mr(val, f0, f1, t0, t1, clamp=True):
        nd = n("ShaderNodeMapRange")
        nd.clamp = clamp
        lk(val, nd.inputs["Value"])
        nd.inputs["From Min"].default_value = float(f0)
        nd.inputs["From Max"].default_value = float(f1)
        nd.inputs["To Min"].default_value = float(t0)
        nd.inputs["To Max"].default_value = float(t1)
        return nd.outputs["Result"]

    src = n("NodeGroupInput")
    dst = n("NodeGroupOutput")
    sec = n("GeometryNodeInputSceneTime").outputs["Seconds"]

    x0, y0, z0 = na("sp_x0"), na("sp_y0"), na("sp_z0")
    vx, vy, vz0 = na("sp_vx"), na("sp_vy"), na("sp_vz0")
    t_life, u_off, rad = na("sp_t_life"), na("sp_u_off"), na("sp_rad")

    u_cyc = mop("FRACT", mop("ADD", u_off, mop("DIVIDE", sec, t_life)))
    t_eff = mop("MULTIPLY", mop("SUBTRACT", u_cyc, 0.045), t_life)
    px = mop("ADD", x0, mop("MULTIPLY", vx, t_eff))
    py = mop("ADD", y0, mop("MULTIPLY", vy, t_eff))
    pz_rel = mop("SUBTRACT", mop("MULTIPLY", vz0, t_eff), mop("MULTIPLY", 4.905, mop("MULTIPLY", t_eff, t_eff)))
    pz = mop("ADD", z0, pz_rel)

    pos = n("ShaderNodeCombineXYZ")
    lk(px, pos.inputs["X"])
    lk(py, pos.inputs["Y"])
    lk(pz, pos.inputs["Z"])

    vel = n("ShaderNodeCombineXYZ")
    lk(vx, vel.inputs["X"])
    lk(vy, vel.inputs["Y"])
    lk(mop("SUBTRACT", vz0, mop("MULTIPLY", 9.81, t_eff)), vel.inputs["Z"])

    guard = mop(
        "MULTIPLY",
        mop("MULTIPLY", mop("GREATER_THAN", u_cyc, 0.045), mop("LESS_THAN", u_cyc, 0.955)),
        mop("GREATER_THAN", pz_rel, -0.015),
    )
    final_rad = mop("MULTIPLY", mop("MULTIPLY", rad, src.outputs["Droplet Scale"]), guard)
    stretch = mr(u_cyc, 0.0, 1.0, 1.85, 1.25, clamp=True)
    sc = n("ShaderNodeCombineXYZ")
    lk(final_rad, sc.inputs["X"])
    lk(final_rad, sc.inputs["Y"])
    lk(mop("MULTIPLY", final_rad, stretch), sc.inputs["Z"])

    set_pos = n("GeometryNodeSetPosition")
    lk(src.outputs["Geometry"], set_pos.inputs["Geometry"])
    lk(pos.outputs["Vector"], set_pos.inputs["Position"])

    ico = n("GeometryNodeMeshIcoSphere")
    ico.inputs["Radius"].default_value = 1.0
    ico.inputs["Subdivisions"].default_value = 2
    ico_smooth = n("GeometryNodeSetShadeSmooth")
    lk(ico.outputs["Mesh"], ico_smooth.inputs["Geometry"])

    align = n("FunctionNodeAlignRotationToVector")
    align.axis = "Z"
    lk(vel.outputs["Vector"], align.inputs["Vector"])

    inst = n("GeometryNodeInstanceOnPoints")
    lk(set_pos.outputs["Geometry"], inst.inputs["Points"])
    lk(ico_smooth.outputs["Geometry"], inst.inputs["Instance"])
    lk(align.outputs["Rotation"], inst.inputs["Rotation"])
    lk(sc.outputs["Vector"], inst.inputs["Scale"])

    set_mat = n("GeometryNodeSetMaterial")
    set_mat.inputs["Material"].default_value = droplet_mat
    lk(inst.outputs["Instances"], set_mat.inputs["Geometry"])
    lk(set_mat.outputs["Geometry"], dst.inputs["Geometry"])

    mod = ob.modifiers.new("HoY_GN_ImpactSplashes", type="NODES")
    mod.node_group = ng
    return ob


def _safe_subdiv_level(water_obj, requested_level: int) -> tuple[int, str | None]:
    """Clamp Simple Subsurf level against _MAX_SUBDIV_FACES using topology-aware n-gon face counting."""
    base_faces = max(1, len(water_obj.data.polygons))
    own_sub = _find_managed_impact_subdiv(water_obj)
    existing_lvl = 0
    for mod in water_obj.modifiers:
        if mod.type == "SUBSURF" and (not _same_mod(mod, own_sub)) and (mod.show_viewport or mod.show_render):
            existing_lvl += max(int(mod.levels), int(mod.render_levels))
    best = 0
    for lvl in range(0, max(0, int(requested_level)) + 1):
        if estimate_subdiv_faces(water_obj.data, existing_lvl + lvl) <= _MAX_SUBDIV_FACES:
            best = lvl
        else:
            break
    if best < int(requested_level):
        return best, (
            f"Clamped impact subdiv level from {int(requested_level)} to {best} "
            f"(base_faces={base_faces}, existing_subsurf={existing_lvl}, budget={_MAX_SUBDIV_FACES})."
        )
    return best, None


def _position_impact_ripples_modifier(water_obj) -> None:
    """Keep managed Subsurf modifiers before HoY_GN_WaterImpactRipples, and ripples strictly before managed spray."""
    spray_mod = own_mod.find_managed_spray_modifier(water_obj)
    rip_mod = _find_managed_impact_ripples(water_obj)
    water_sub = own_mod.find_managed_subsurf_modifier(water_obj)
    imp_sub = _find_managed_impact_subdiv(water_obj)
    managed_subs = []
    for sub in (water_sub, imp_sub):
        if sub is not None and not any(_same_mod(sub, prev) for prev in managed_subs):
            managed_subs.append(sub)
    for sub in managed_subs:
        rip_idx = water_obj.modifiers.find(rip_mod.name) if rip_mod is not None else -1
        spray_idx = water_obj.modifiers.find(spray_mod.name) if spray_mod is not None else -1
        bounds = [idx for idx in (rip_idx, spray_idx) if idx >= 0]
        if bounds:
            bound = min(bounds)
            s_idx = water_obj.modifiers.find(sub.name)
            if s_idx > bound:
                water_obj.modifiers.move(s_idx, bound)
    if rip_mod is None:
        return
    r_idx = water_obj.modifiers.find(rip_mod.name)
    spray_idx = water_obj.modifiers.find(spray_mod.name) if spray_mod is not None else -1
    last_sub_idx = -1
    for i, m in enumerate(water_obj.modifiers):
        if m.type == "SUBSURF" and (spray_idx < 0 or i < spray_idx):
            last_sub_idx = i
    violates_sub = last_sub_idx >= 0 and r_idx < last_sub_idx
    violates_spray = spray_idx >= 0 and r_idx > spray_idx
    if not violates_sub and not violates_spray:
        return
    target_idx = last_sub_idx if violates_sub else spray_idx
    if spray_idx >= 0:
        limit = spray_idx - 1 if r_idx < spray_idx else spray_idx
        target_idx = min(target_idx, limit)
    target_idx = max(0, min(len(water_obj.modifiers) - 1, target_idx))
    if target_idx != r_idx:
        water_obj.modifiers.move(r_idx, target_idx)


def persist_legacy_impact_uids(water_obj) -> None:
    """Persist corroborated legacy impact ripple UID without adopting untagged SUBSURF modifiers."""
    if water_obj is None:
        return
    rip_mod = _find_managed_impact_ripples(water_obj)
    if rip_mod is not None and KEY_IMPACT_RIPPLES_UID not in water_obj:
        water_obj[KEY_IMPACT_RIPPLES_UID] = int(rip_mod.persistent_uid)


def reclamp_impact_subdiv_budget(water_obj) -> str | None:
    """Re-clamp managed HoY_ImpactSubdiv after another Subsurf is added, and keep ripples after Subsurf."""
    if water_obj is None or getattr(water_obj, "type", None) != "MESH":
        return None
    persist_legacy_impact_uids(water_obj)
    sub_mod = _find_managed_impact_subdiv(water_obj)
    warn = None
    if sub_mod is not None:
        req = max(int(sub_mod.levels), int(sub_mod.render_levels))
        safe_lvl, warn = _safe_subdiv_level(water_obj, req)
        if safe_lvl == 0:
            water_obj.modifiers.remove(sub_mod)
            if KEY_IMPACT_SUBDIV_UID in water_obj:
                del water_obj[KEY_IMPACT_SUBDIV_UID]
        elif safe_lvl < req:
            sub_mod.levels = safe_lvl
            sub_mod.render_levels = safe_lvl
    _position_impact_ripples_modifier(water_obj)
    return warn


def build_impact_contact_rig(
    scene: bpy.types.Scene,
    water_obj,
    impact_spots,
    *,
    auto_subdivide: bool = True,
    subdiv_level: int = 7,
    ripple_amplitude_m: float = 0.014,
    crater_depth_m: float = 0.0085,
    ripple_wavelength_scale: float = 1.0,
    ripple_pulse_scale: float = 1.0,
    foam_radius_m: float = 0.115,
    foam_strength: float = 0.72,
    foam_warp_strength: float = 0.060,
    include_pedestal_ring: bool = False,
    pedestal_center_xy: tuple[float, float] = (0.0, 0.0),
    pedestal_radius_m: float = 0.27,
    foam_ramp_min: float = 0.12,
    foam_ramp_max: float = 0.58,
    foam_peak_opacity: float = 0.62,
    foam_noise_scale: float = 28.0,
    foam_drift_speed: float = 0.008,
    foam_color: tuple[float, float, float] = (0.96, 0.99, 1.0),
    foam_roughness: float = 0.24,
    build_splashes: bool = True,
    droplets_per_spot: int = 120,
    splash_vz_min: float = 1.05,
    splash_vz_max: float = 2.35,
    splash_vr_min: float = 0.25,
    splash_vr_max: float = 1.15,
    splash_radius_min: float = 0.0028,
    splash_radius_max: float = 0.0095,
    splash_jitter_m: float = 0.11,
    center_ring_count: int = 160,
    center_ring_r_min: float = 0.22,
    center_ring_r_max: float = 0.30,
    seed: int = 20261233,
) -> dict:
    """Attach budget-safe subdivision, world-space ripples/foam GN, foam shader splice, and splash crowns."""
    if water_obj is None or water_obj.type != "MESH":
        raise ValueError("A valid Water mesh object is required for the impact contact rig.")
    spots = _normalize_spots(impact_spots)
    if len(spots) > _MAX_IMPACT_SPOTS:
        raise ValueError(
            f"Too many impact spots ({len(spots)} > {_MAX_IMPACT_SPOTS}). Reduce spot count."
        )
    if build_splashes and (spots or (include_pedestal_ring and center_ring_count > 0)):
        planned_droplets = sum(
            max(1, int(round(int(droplets_per_spot) * float(sp.weight)))) for sp in spots
        ) + (max(0, int(center_ring_count)) if include_pedestal_ring else 0)
        if planned_droplets > _MAX_TOTAL_SPLASH_DROPLETS:
            raise ValueError(
                f"Weighted splash droplet allocation ({planned_droplets:,}) exceeds safety limit "
                f"({_MAX_TOTAL_SPLASH_DROPLETS:,}). Lower droplets_per_spot or impact spot weights."
            )
    # Pre-validate ripple ownership BEFORE any mutation so ambiguous candidates fail atomically.
    pre_rip = _find_managed_impact_ripples(water_obj)
    if pre_rip is None and own_mod.has_stored_uid(water_obj, KEY_IMPACT_RIPPLES_UID):
        corroborated_rip = [m for m in water_obj.modifiers if _is_managed_impact_ripples_mod(m)]
        if len(corroborated_rip) == 1:
            pre_rip = corroborated_rip[0]
        elif len(corroborated_rip) > 1:
            raise ValueError(
                f"Cannot rebuild impact ripples on '{water_obj.name}': unresolved {KEY_IMPACT_RIPPLES_UID} "
                f"alongside {len(corroborated_rip)} managed impact ripple modifiers; remove duplicates first."
            )
    resolved_rip_uid = own_mod.parse_uid_int(getattr(pre_rip, "persistent_uid", None)) if pre_rip is not None else None

    warnings: list[str] = []
    water_z = _stable_water_surface_z(water_obj)
    uid = _resolve_water_uid(water_obj)

    # 1. Budget-safe non-destructive Simple Subsurf for low-poly water planes (positive UID ownership).
    sub_mod = _find_managed_impact_subdiv(water_obj)
    if auto_subdivide and int(subdiv_level) > 0:
        if (
            sub_mod is None
            and own_mod.has_stored_uid(water_obj, KEY_IMPACT_SUBDIV_UID)
            and any(_is_managed_impact_subdiv_mod(m) for m in water_obj.modifiers)
        ):
            warnings.append(
                f"Skipped creating HoY_ImpactSubdiv on '{water_obj.name}' because "
                f"'{KEY_IMPACT_SUBDIV_UID}' is unresolved alongside an existing HoY_ImpactSubdiv "
                f"Simple Subsurf modifier; remove or rename it manually before rebuilding."
            )
        else:
            safe_lvl, warn = _safe_subdiv_level(water_obj, int(subdiv_level))
            if warn:
                warnings.append(warn)
            if safe_lvl > 0:
                if sub_mod is None:
                    sub_mod = water_obj.modifiers.new(KEY_IMPACT_SUBDIV_MOD, type="SUBSURF")
                water_obj[KEY_IMPACT_SUBDIV_UID] = int(sub_mod.persistent_uid)
                sub_mod.subdivision_type = "SIMPLE"
                sub_mod.levels = safe_lvl
                sub_mod.render_levels = safe_lvl
                s_idx = water_obj.modifiers.find(sub_mod.name)
                if s_idx > 0:
                    water_obj.modifiers.move(s_idx, 0)
            elif sub_mod is not None:
                water_obj.modifiers.remove(sub_mod)
                if KEY_IMPACT_SUBDIV_UID in water_obj:
                    del water_obj[KEY_IMPACT_SUBDIV_UID]
    elif sub_mod is not None:
        water_obj.modifiers.remove(sub_mod)
        if KEY_IMPACT_SUBDIV_UID in water_obj:
            del water_obj[KEY_IMPACT_SUBDIV_UID]

    # 2. World-space ripples & noise-warped foam GN modifier placed before HoY_GN_SplashSpray.
    world_spots = [(float(sp.x), float(sp.y), float(sp.weight)) for sp in spots]
    rip_mod = None
    if resolved_rip_uid is not None:
        rip_mod = next(
            (
                m
                for m in water_obj.modifiers
                if _is_managed_impact_ripples_mod(m)
                and own_mod.parse_uid_int(getattr(m, "persistent_uid", None)) == resolved_rip_uid
            ),
            None,
        )
    old_ng = rip_mod.node_group if rip_mod is not None else None
    ng_name = f"HoY_GN_WaterImpactRipples_{uid[:8]}"
    if old_ng is not None and old_ng.name == ng_name:
        ng_name = f"{ng_name}_tmp"
    new_ng = _build_water_impact_ripples_ng(
        world_spots,
        pedestal_world_xy=(float(pedestal_center_xy[0]), float(pedestal_center_xy[1])),
        ng_name=ng_name,
        ripple_amplitude_m=ripple_amplitude_m,
        crater_depth_m=crater_depth_m,
        ripple_wavelength_scale=ripple_wavelength_scale,
        ripple_pulse_scale=ripple_pulse_scale,
        foam_radius_m=foam_radius_m,
        foam_strength=foam_strength,
        foam_warp_strength=foam_warp_strength,
        include_pedestal_ring=include_pedestal_ring,
        pedestal_radius_m=pedestal_radius_m,
        seed=seed,
    )
    if rip_mod is None:
        rip_mod = water_obj.modifiers.new(KEY_IMPACT_RIPPLES_MOD, type="NODES")
    rip_mod.node_group = new_ng
    water_obj[KEY_IMPACT_RIPPLES_UID] = int(rip_mod.persistent_uid)
    if old_ng is not None and old_ng.get(KEY_MANAGED_NG) and old_ng.users == 0:
        bpy.data.node_groups.remove(old_ng)

    _position_impact_ripples_modifier(water_obj)

    # 3. Idempotent impact whitewater foam shader splice (with per-object copy if material is shared).
    foam_hooked, warn = hook_water_impact_foam_shader(
        scene,
        water_obj,
        ramp_min=foam_ramp_min,
        ramp_max=foam_ramp_max,
        peak_opacity=foam_peak_opacity,
        noise_scale=foam_noise_scale,
        drift_speed=foam_drift_speed,
        foam_color=foam_color,
        foam_roughness=foam_roughness,
    )
    if warn:
        warnings.append(warn)

    # 4. Persistent rebounding splash crowns projected onto actual rest surface Z (batched, scale-safe).
    splash_obj = None
    if build_splashes and (spots or (include_pedestal_ring and center_ring_count > 0)):
        drop_mat = _make_droplet_mat("HoY_ImpactSplashDropletMat", froth_mix=0.14, roughness=0.012)
        xy_query = [(sp.x, sp.y) for sp in spots] + [(float(pedestal_center_xy[0]), float(pedestal_center_xy[1]))]
        z_proj = _project_spots_z_batch(water_obj, xy_query, water_z)
        spot_xyz_w = [(sp.x, sp.y, z_proj[i], sp.weight) for i, sp in enumerate(spots)]
        cz = z_proj[-1]
        splash_obj = _build_impact_splash_object(
            scene,
            spot_xyz_w,
            drop_mat,
            owner_obj=water_obj,
            obj_name=f"HoY_ImpactSplashes_{uid[:8]}",
            droplets_per_spot=droplets_per_spot,
            vz_min=splash_vz_min,
            vz_max=splash_vz_max,
            vr_min=splash_vr_min,
            vr_max=splash_vr_max,
            radius_min=splash_radius_min,
            radius_max=splash_radius_max,
            jitter_m=splash_jitter_m,
            include_center_ring=include_pedestal_ring,
            center_xyz=(float(pedestal_center_xy[0]), float(pedestal_center_xy[1]), cz),
            center_ring_count=center_ring_count,
            center_ring_r_min=center_ring_r_min,
            center_ring_r_max=center_ring_r_max,
            seed=int(seed) + 1,
        )
    else:
        _remove_managed_objects("impact_splash", owner_obj=water_obj)

    return {
        "water_z": water_z,
        "spot_count": len(spots),
        "subdiv_active": _find_managed_impact_subdiv(water_obj) is not None,
        "foam_shader_hooked": foam_hooked,
        "splash_object": splash_obj,
        "warnings": warnings,
    }


def remove_impact_contact_rig(water_obj) -> dict:
    """Remove positively owned impact contact modifiers, shader splice, and splash crown objects."""
    stats = {"modifiers_removed": 0, "foam_unhooked": False, "splashes_removed": 0}
    if water_obj is None or not _is_obj_live(water_obj):
        return stats
    sub_mod = _find_managed_impact_subdiv(water_obj)
    if sub_mod is not None:
        water_obj.modifiers.remove(sub_mod)
        stats["modifiers_removed"] += 1
        if KEY_IMPACT_SUBDIV_UID in water_obj:
            del water_obj[KEY_IMPACT_SUBDIV_UID]
    elif KEY_IMPACT_SUBDIV_UID in water_obj and not any(_is_managed_impact_subdiv_mod(m) for m in water_obj.modifiers):
        del water_obj[KEY_IMPACT_SUBDIV_UID]
    rip_mod = _find_managed_impact_ripples(water_obj)
    if rip_mod is not None:
        ng = rip_mod.node_group
        water_obj.modifiers.remove(rip_mod)
        stats["modifiers_removed"] += 1
        if ng is not None and (ng.get(KEY_MANAGED_NG) or ng.get(KEY_CORE_MANAGED_NG)) and ng.users == 0:
            bpy.data.node_groups.remove(ng)
        if KEY_IMPACT_RIPPLES_UID in water_obj:
            del water_obj[KEY_IMPACT_RIPPLES_UID]
    elif KEY_IMPACT_RIPPLES_UID in water_obj and not any(_is_managed_impact_ripples_mod(m) for m in water_obj.modifiers):
        del water_obj[KEY_IMPACT_RIPPLES_UID]
    stats["foam_unhooked"] = unhook_water_impact_foam_shader(water_obj)
    stats["splashes_removed"] = _remove_managed_objects("impact_splash", owner_obj=water_obj)
    return stats


def remove_all_impact_contact_rigs() -> dict:
    """Safely remove managed impact contact rigs in two passes (never touches unrelated mods or backups)."""
    totals = {"modifiers_removed": 0, "foam_unhooked": 0, "splashes_removed": 0}
    owners = [
        obj
        for obj in list(bpy.data.objects)
        if obj.get(KEY_MANAGED_RIG_KIND) != "impact_splash"
        and (
            _find_managed_impact_subdiv(obj) is not None
            or _find_managed_impact_ripples(obj) is not None
            or (KEY_FOAM_SPLICED_MAT in obj)
            or (KEY_FOAM_PARAMS_JSON in obj)
        )
    ]
    for obj in owners:
        if not _is_obj_live(obj):
            continue
        st = remove_impact_contact_rig(obj)
        totals["modifiers_removed"] += st["modifiers_removed"]
        totals["foam_unhooked"] += int(bool(st["foam_unhooked"]))
        totals["splashes_removed"] += st["splashes_removed"]
    totals["splashes_removed"] += _remove_managed_objects("impact_splash", owner_key=None)
    strip_orphaned_impact_foam_materials(include_unowned=False)
    return totals


# ---------------------------------------------------------------------------
# System 2: Procedural Fountain Stream & Breakup Rig
# ---------------------------------------------------------------------------

def _make_lathe_mesh(
    name: str,
    profile_rz: list[tuple[float, float]],
    origin_xy: tuple[float, float],
    segs: int = 28,
    *,
    breakup_weights: list[float] | None = None,
    tube_u: list[float] | None = None,
    wave_omega: float = 38.0,
):
    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    verts, faces, rad_dirs, rad_vals = [], [], [], []
    for r, z in profile_rz:
        for iseg in range(segs):
            ang = 2.0 * math.pi * iseg / segs
            ca, sa = math.cos(ang), math.sin(ang)
            verts.append((ox + r * ca, oy + r * sa, z))
            rad_dirs.append((ca, sa, 0.0))
            rad_vals.append(float(r))
    for ir in range(len(profile_rz) - 1):
        for iseg in range(segs):
            a = ir * segs + iseg
            b = ir * segs + ((iseg + 1) % segs)
            c = (ir + 1) * segs + ((iseg + 1) % segs)
            d = (ir + 1) * segs + iseg
            faces.append((a, b, c, d))
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    for p in me.polygons:
        p.use_smooth = True
    me.update()
    ob = bpy.data.objects.new(name, me)
    if breakup_weights is not None:
        vg = ob.vertex_groups.new(name="BreakupWeight")
        for ir, w in enumerate(breakup_weights):
            vg.add([ir * segs + iseg for iseg in range(segs)], float(w), "REPLACE")
    if tube_u is not None:
        me.attributes.new("tube_u", "FLOAT", "POINT").data.foreach_set(
            "value", [float(u) for u in tube_u for _ in range(segs)]
        )
        me.attributes.new("radial_dir", "FLOAT_VECTOR", "POINT").data.foreach_set(
            "vector", [c for v in rad_dirs for c in v]
        )
        me.attributes.new("tube_r", "FLOAT", "POINT").data.foreach_set("value", rad_vals)
        me.attributes.new("wave_omega", "FLOAT", "POINT").data.foreach_set(
            "value", [float(wave_omega)] * len(verts)
        )
    return ob


def _make_tube_object(
    name: str,
    centers: list[Vector],
    radii: list[float],
    segs: int = 12,
    *,
    breakup_weights: list[float] | None = None,
    tube_u: list[float] | None = None,
    wave_omega: float = 38.0,
):
    verts, faces, rad_dirs, rad_vals = [], [], [], []
    n = len(centers)
    prev_n = None
    for i, c in enumerate(centers):
        if i == 0:
            t = (centers[1] - centers[0]).normalized()
        elif i == n - 1:
            t = (centers[-1] - centers[-2]).normalized()
        else:
            t = (centers[i + 1] - centers[i - 1]).normalized()
        if prev_n is None:
            ref = Vector((0.0, 0.0, 1.0)) if abs(t.z) < 0.92 else Vector((1.0, 0.0, 0.0))
            n_vec = t.cross(ref).normalized()
        else:
            proj = prev_n - t * prev_n.dot(t)
            if proj.length < 1e-6:
                ref = Vector((0.0, 0.0, 1.0)) if abs(t.z) < 0.92 else Vector((1.0, 0.0, 0.0))
                n_vec = t.cross(ref).normalized()
            else:
                n_vec = proj.normalized()
        b_vec = t.cross(n_vec).normalized()
        prev_n = n_vec
        r = max(0.001, float(radii[i]))
        for j in range(segs):
            ang = 2.0 * math.pi * j / segs
            rdir = math.cos(ang) * n_vec + math.sin(ang) * b_vec
            verts.append(tuple(c + rdir * r))
            rad_dirs.append(tuple(rdir))
            rad_vals.append(r)

    for i in range(n - 1):
        for j in range(segs):
            a = i * segs + j
            b = i * segs + ((j + 1) % segs)
            c = (i + 1) * segs + ((j + 1) % segs)
            d = (i + 1) * segs + j
            faces.append((a, b, c, d))

    s_idx = len(verts)
    verts.append(tuple(centers[0]))
    rad_dirs.append((0.0, 0.0, 0.0))
    rad_vals.append(0.0)
    e_idx = len(verts)
    verts.append(tuple(centers[-1]))
    rad_dirs.append((0.0, 0.0, 0.0))
    rad_vals.append(0.0)
    last_base = (n - 1) * segs
    for j in range(segs):
        jn = (j + 1) % segs
        faces.append((s_idx, jn, j))
        faces.append((e_idx, last_base + j, last_base + jn))

    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    for p in me.polygons:
        p.use_smooth = True
    me.update()
    ob = bpy.data.objects.new(name, me)
    if breakup_weights is not None:
        vg = ob.vertex_groups.new(name="BreakupWeight")
        for i, w in enumerate(breakup_weights):
            vg.add([i * segs + j for j in range(segs)], float(w), "REPLACE")
        vg.add([s_idx], float(breakup_weights[0]), "REPLACE")
        vg.add([e_idx], float(breakup_weights[-1]), "REPLACE")
    if tube_u is not None:
        u_vals = [float(u) for u in tube_u for _ in range(segs)] + [float(tube_u[0]), float(tube_u[-1])]
        me.attributes.new("tube_u", "FLOAT", "POINT").data.foreach_set("value", u_vals)
        me.attributes.new("radial_dir", "FLOAT_VECTOR", "POINT").data.foreach_set(
            "vector", [c for v in rad_dirs for c in v]
        )
        me.attributes.new("tube_r", "FLOAT", "POINT").data.foreach_set("value", rad_vals)
        me.attributes.new("wave_omega", "FLOAT", "POINT").data.foreach_set(
            "value", [float(wave_omega)] * len(verts)
        )
    return ob


def _get_or_make_tube_beading_ng():
    existing = bpy.data.node_groups.get("HoY_GN_TubeBeading")
    if existing is not None and existing.get(KEY_MANAGED_NG):
        return existing
    ng = bpy.data.node_groups.new("HoY_GN_TubeBeading", "GeometryNodeTree")
    ng[KEY_MANAGED_NG] = True
    ng[KEY_CORE_GROUP_KIND] = "tube_beading"
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    s_amp = ng.interface.new_socket("Beading Amplitude", in_out="INPUT", socket_type="NodeSocketFloat")
    s_amp.default_value = 0.24
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    n = ng.nodes.new
    lk = ng.links.new
    src = n("NodeGroupInput")
    dst = n("NodeGroupOutput")
    sec = n("GeometryNodeInputSceneTime").outputs["Seconds"]

    def na(name, dt="FLOAT"):
        nd = n("GeometryNodeInputNamedAttribute")
        nd.data_type = dt
        nd.inputs["Name"].default_value = name
        return nd.outputs["Attribute"]

    def mop(op, a, b=None):
        nd = n("ShaderNodeMath")
        nd.operation = op
        if isinstance(a, (int, float)):
            nd.inputs[0].default_value = float(a)
        else:
            lk(a, nd.inputs[0])
        if b is not None:
            if isinstance(b, (int, float)):
                nd.inputs[1].default_value = float(b)
            else:
                lk(b, nd.inputs[1])
        return nd.outputs["Value"]

    phase = mop("SUBTRACT", mop("MULTIPLY", 38.0, na("tube_u")), mop("MULTIPLY", na("wave_omega"), sec))
    amp = mop(
        "MULTIPLY",
        mop("MULTIPLY", mop("SINE", phase), na("BreakupWeight")),
        mop("MULTIPLY", src.outputs["Beading Amplitude"], na("tube_r")),
    )
    off = n("ShaderNodeVectorMath")
    off.operation = "SCALE"
    lk(na("radial_dir", "FLOAT_VECTOR"), off.inputs[0])
    lk(amp, off.inputs["Scale"])
    sp = n("GeometryNodeSetPosition")
    lk(src.outputs["Geometry"], sp.inputs["Geometry"])
    lk(off.outputs["Vector"], sp.inputs["Offset"])
    lk(sp.outputs["Geometry"], dst.inputs["Geometry"])
    return ng


def _build_persistent_breakup_droplets(
    scene: bpy.types.Scene,
    arc_specs: list[dict],
    droplet_mat,
    *,
    obj_name: str,
    rig_kind: str,
    owner_key: str,
    owner_obj=None,
    owner_uid: str = "",
    water_z: float,
    underwater_cutoff_m: float = 0.055,
    seed: int = 20261229,
    spread_amp: float = 0.14,
    base_spread: float = 0.0,
    u_start_jitter: float = 0.015,
    r_early_start: float = 0.0095,
    r_early_peak: float = 0.0130,
    r_late_end: float = 0.0055,
    bead_boost_val: float = 0.22,
):
    """Build persistent GN ballistic droplet stream with exact 1.0x gravity and post-spread underwater cutoff."""
    rng = random.Random(int(seed))
    positions = []
    attrs = {
        "arc_ox": [],
        "arc_oy": [],
        "arc_r0": [],
        "arc_vr": [],
        "arc_z0": [],
        "arc_vz0": [],
        "arc_t_total": [],
        "arc_cos": [],
        "arc_sin": [],
        "u_offset": [],
        "u_start": [],
        "size_seed": [],
        "is_bead": [],
        "spread_vec": [],
    }
    for spec in arc_specs:
        for _ in range(int(spec["count"])):
            positions.append((0.0, 0.0, 0.0))
            attrs["arc_ox"].append(float(spec.get("ox", 0.0)))
            attrs["arc_oy"].append(float(spec.get("oy", 0.0)))
            attrs["arc_r0"].append(float(spec["r0"]))
            attrs["arc_vr"].append(float(spec["vr"]))
            attrs["arc_z0"].append(float(spec["z0"]))
            attrs["arc_vz0"].append(float(spec["vz0"]))
            attrs["arc_t_total"].append(float(spec["t_total"]))
            attrs["arc_cos"].append(float(spec["ca"]))
            attrs["arc_sin"].append(float(spec["sa"]))
            attrs["u_offset"].append(rng.random())
            attrs["u_start"].append(max(0.0, float(spec["u_start"]) + rng.uniform(-float(u_start_jitter), float(u_start_jitter))))
            attrs["size_seed"].append(rng.uniform(0.45, 1.25))
            attrs["is_bead"].append(1.0 if rng.random() < 0.35 else 0.0)
            while True:
                sx, sy, sz = rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)
                if sx * sx + sy * sy + sz * sz <= 1.0:
                    attrs["spread_vec"].append((sx, sy, sz))
                    break

    me = None
    ob = None
    ng = None
    try:
        me = bpy.data.meshes.new(f"{obj_name}Mesh")
        me.from_pydata(positions, [], [])
        me.update()
        for name, vals in attrs.items():
            if name == "spread_vec":
                me.attributes.new(name, "FLOAT_VECTOR", "POINT").data.foreach_set(
                    "vector", [c for v in vals for c in v]
                )
            else:
                me.attributes.new(name, "FLOAT", "POINT").data.foreach_set("value", vals)

        ob = bpy.data.objects.new(obj_name, me)
        ob[KEY_MANAGED_RIG_KIND] = rig_kind
        ob[KEY_MANAGED_OWNER] = str(owner_key)
        if owner_obj is not None:
            ob[KEY_MANAGED_OWNER_OBJ] = owner_obj
        if owner_uid:
            ob[KEY_MANAGED_OWNER_UID] = str(owner_uid)
        scene.collection.objects.link(ob)

        ng = bpy.data.node_groups.new(f"HoY_GN_{obj_name}", "GeometryNodeTree")
        ng[KEY_MANAGED_NG] = True
        ng[KEY_CORE_GROUP_KIND] = "breakup_droplets"
        ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        s_dsc = ng.interface.new_socket("Droplet Scale", in_out="INPUT", socket_type="NodeSocketFloat")
        s_dsc.default_value = 1.0
        ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        n = ng.nodes.new
        lk = ng.links.new

        def na(attr_name: str, data_type: str = "FLOAT"):
            nd = n("GeometryNodeInputNamedAttribute")
            nd.data_type = data_type
            nd.inputs["Name"].default_value = attr_name
            return nd.outputs["Attribute"]

        def mop(op: str, a=None, b=None):
            nd = n("ShaderNodeMath")
            nd.operation = op
            if a is not None:
                if isinstance(a, (int, float)):
                    nd.inputs[0].default_value = float(a)
                else:
                    lk(a, nd.inputs[0])
            if b is not None:
                if isinstance(b, (int, float)):
                    nd.inputs[1].default_value = float(b)
                else:
                    lk(b, nd.inputs[1])
            return nd.outputs["Value"]

        def mr(val, f0, f1, t0, t1, clamp=True):
            nd = n("ShaderNodeMapRange")
            nd.clamp = clamp
            lk(val, nd.inputs["Value"])
            nd.inputs["From Min"].default_value = float(f0)
            nd.inputs["From Max"].default_value = float(f1)
            nd.inputs["To Min"].default_value = float(t0)
            nd.inputs["To Max"].default_value = float(t1)
            return nd.outputs["Result"]

        src = n("NodeGroupInput")
        dst = n("NodeGroupOutput")
        sec = n("GeometryNodeInputSceneTime").outputs["Seconds"]

        ox, oy = na("arc_ox"), na("arc_oy")
        arc_r0, arc_vr = na("arc_r0"), na("arc_vr")
        arc_z0, arc_vz0 = na("arc_z0"), na("arc_vz0")
        arc_t = na("arc_t_total")
        arc_cos, arc_sin = na("arc_cos"), na("arc_sin")
        u_off, u_start = na("u_offset"), na("u_start")
        sz_seed, is_bead = na("size_seed"), na("is_bead")
        spread_vec = na("spread_vec", "FLOAT_VECTOR")

        u_span = mop("SUBTRACT", 1.02, u_start)
        u_cyc = mop("FRACT", mop("ADD", u_off, mop("DIVIDE", sec, mop("MULTIPLY", arc_t, u_span))))
        u = mop("ADD", u_start, mop("MULTIPLY", u_cyc, u_span))
        t_val = mop("MULTIPLY", u, arc_t)

        r_val = mop("ADD", arc_r0, mop("MULTIPLY", arc_vr, t_val))
        z_val = mop("SUBTRACT", mop("ADD", arc_z0, mop("MULTIPLY", arc_vz0, t_val)), mop("MULTIPLY", 4.905, mop("MULTIPLY", t_val, t_val)))

        base_pos = n("ShaderNodeCombineXYZ")
        lk(mop("ADD", ox, mop("MULTIPLY", r_val, arc_cos)), base_pos.inputs["X"])
        lk(mop("ADD", oy, mop("MULTIPLY", r_val, arc_sin)), base_pos.inputs["Y"])
        lk(z_val, base_pos.inputs["Z"])

        frac_prog = mop("MAXIMUM", 0.0, mop("DIVIDE", mop("SUBTRACT", u, u_start), mop("SUBTRACT", 1.0, u_start)))
        disp_var = mop("MULTIPLY", float(spread_amp), mop("POWER", frac_prog, 1.45))
        disp_amp = mop("ADD", float(base_spread), disp_var) if base_spread > 0.0 else disp_var
        disp_vec = n("ShaderNodeVectorMath")
        disp_vec.operation = "SCALE"
        lk(spread_vec, disp_vec.inputs[0])
        lk(disp_amp, disp_vec.inputs["Scale"])

        pos_add = n("ShaderNodeVectorMath")
        pos_add.operation = "ADD"
        lk(base_pos.outputs["Vector"], pos_add.inputs[0])
        lk(disp_vec.outputs["Vector"], pos_add.inputs[1])

        sep_final = n("ShaderNodeSeparateXYZ")
        lk(pos_add.outputs["Vector"], sep_final.inputs["Vector"])

        vel_vec = n("ShaderNodeCombineXYZ")
        lk(mop("MULTIPLY", arc_vr, arc_cos), vel_vec.inputs["X"])
        lk(mop("MULTIPLY", arc_vr, arc_sin), vel_vec.inputs["Y"])
        lk(mop("SUBTRACT", arc_vz0, mop("MULTIPLY", 9.81, t_val)), vel_vec.inputs["Z"])

        r_early = mr(frac_prog, 0.0, 0.18, r_early_start, r_early_peak, clamp=True)
        r_late = mr(frac_prog, 0.18, 1.0, r_early_peak, r_late_end, clamp=True)
        is_late = mop("GREATER_THAN", frac_prog, 0.18)
        r_prog = mop("ADD", mop("MULTIPLY", r_early, mop("SUBTRACT", 1.0, is_late)), mop("MULTIPLY", r_late, is_late))
        bead_boost = mop("ADD", 1.0, mop("MULTIPLY", is_bead, float(bead_boost_val)))
        base_rad = mop("MULTIPLY", mop("MULTIPLY", mop("MULTIPLY", r_prog, sz_seed), bead_boost), src.outputs["Droplet Scale"])

        cutoff_z = float(water_z) - abs(float(underwater_cutoff_m))
        guard = mop(
            "MULTIPLY",
            mop("MULTIPLY", mop("GREATER_THAN", u_cyc, 0.045), mop("LESS_THAN", u_cyc, 0.955)),
            mop("GREATER_THAN", sep_final.outputs["Z"], cutoff_z),
        )
        final_rad = mop("MULTIPLY", base_rad, guard)
        stretch = mr(frac_prog, 0.0, 1.0, 1.85, 1.25, clamp=True)
        sc = n("ShaderNodeCombineXYZ")
        lk(final_rad, sc.inputs["X"])
        lk(final_rad, sc.inputs["Y"])
        lk(mop("MULTIPLY", final_rad, stretch), sc.inputs["Z"])

        set_pos = n("GeometryNodeSetPosition")
        lk(src.outputs["Geometry"], set_pos.inputs["Geometry"])
        lk(pos_add.outputs["Vector"], set_pos.inputs["Position"])

        ico = n("GeometryNodeMeshIcoSphere")
        ico.inputs["Radius"].default_value = 1.0
        ico.inputs["Subdivisions"].default_value = 2
        ico_smooth = n("GeometryNodeSetShadeSmooth")
        lk(ico.outputs["Mesh"], ico_smooth.inputs["Geometry"])

        align = n("FunctionNodeAlignRotationToVector")
        align.axis = "Z"
        lk(vel_vec.outputs["Vector"], align.inputs["Vector"])

        inst = n("GeometryNodeInstanceOnPoints")
        lk(set_pos.outputs["Geometry"], inst.inputs["Points"])
        lk(ico_smooth.outputs["Geometry"], inst.inputs["Instance"])
        lk(align.outputs["Rotation"], inst.inputs["Rotation"])
        lk(sc.outputs["Vector"], inst.inputs["Scale"])

        set_mat = n("GeometryNodeSetMaterial")
        set_mat.inputs["Material"].default_value = droplet_mat
        lk(inst.outputs["Instances"], set_mat.inputs["Geometry"])
        lk(set_mat.outputs["Geometry"], dst.inputs["Geometry"])

        mod = ob.modifiers.new(f"{obj_name}GN", type="NODES")
        mod.node_group = ng
        return ob
    except Exception:
        if ob is not None:
            try:
                bpy.data.objects.remove(ob, do_unlink=True)
            except ReferenceError:
                pass
        if me is not None:
            try:
                if me.users == 0:
                    bpy.data.meshes.remove(me)
            except ReferenceError:
                pass
        if ng is not None:
            try:
                if ng.users == 0:
                    bpy.data.node_groups.remove(ng)
            except ReferenceError:
                pass
        raise


def build_fountain_stream_rig(
    scene: bpy.types.Scene,
    *,
    water_obj=None,
    origin_xy: tuple[float, float] = (0.0, 0.0),
    water_z: float | None = None,
    nozzle_z_offset: float = 0.22,
    nozzle_radius_m: float = 0.115,
    jet_count: int = 8,
    peak_height_m: float = 1.15,
    peak_variation_m: float = 0.10,
    landing_radius_m: float = 0.96,
    landing_variation_m: float = 0.10,
    breakup_arc_fraction: float = 0.56,
    breakup_variation: float = 0.03,
    tube_radius_m: float = 0.020,
    beading_amplitude: float = 0.24,
    droplets_per_arc: int = 260,
    droplet_spread_m: float = 0.14,
    droplet_radius_start: float = 0.0095,
    droplet_radius_peak: float = 0.0130,
    droplet_radius_end: float = 0.0055,
    pierce_depth_m: float = 0.42,
    underwater_cutoff_m: float = 0.055,
    include_center_geyser: bool = True,
    center_geyser_height_m: float = 1.42,
    center_crown_rays: int = 10,
    center_crown_droplets: int = 48,
    droplet_froth_mix: float = 0.15,
    seed: int = 20261229,
    owner_key: str | None = None,
) -> dict:
    """Build procedural nozzle arc jets with tip-safe beading and 1.0x breakup droplets (compute before swap)."""
    imp_mod = _core_bridge.load_impact_spots_module()
    wz = _stable_water_surface_z(water_obj) if water_z is None else float(water_z)
    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    owner_uid = _resolve_water_uid(water_obj) if water_obj is not None else ""
    if owner_key is None:
        owner_key = f"water:{owner_uid[:8]}" if water_obj is not None else f"scene:{scene.name}"

    # Compute and validate ALL arc specs BEFORE removing the previous rig.
    spec_data = imp_mod.compute_fountain_arc_specs(
        origin_xy=(ox, oy),
        water_z=wz,
        nozzle_z_offset=nozzle_z_offset,
        nozzle_radius_m=nozzle_radius_m,
        jet_count=jet_count,
        peak_height_m=peak_height_m,
        peak_variation_m=peak_variation_m,
        landing_radius_m=landing_radius_m,
        landing_variation_m=landing_variation_m,
        breakup_arc_fraction=breakup_arc_fraction,
        breakup_variation=breakup_variation,
        pierce_depth_m=pierce_depth_m,
        droplets_per_arc=droplets_per_arc,
        include_center_geyser=include_center_geyser,
        center_geyser_height_m=center_geyser_height_m,
        center_crown_rays=center_crown_rays,
        center_crown_droplets=center_crown_droplets,
    )

    # Stage ALL new fountain objects BEFORE retiring the prior rig so failures never drop an existing fountain.
    tube_mat = _make_stream_water_mat("HoY_FountainStreamMat")
    drop_mat = _make_droplet_mat("HoY_FountainDropletMat", froth_mix=droplet_froth_mix, roughness=0.012)
    beading_ng = _get_or_make_tube_beading_ng()
    amp_sock = next(
        it.identifier for it in beading_ng.interface.items_tree
        if getattr(it, "in_out", None) == "INPUT" and it.name == "Beading Amplitude"
    )
    created: list = []
    intended_names: list[tuple[object, str]] = []
    measured_cuts: list[float] = []
    g = 9.81
    safe_tag = owner_key.replace(":", "_")

    try:
        if spec_data["core"] is not None:
            cinfo = spec_data["core"]
            core_prof, core_w, core_u = [], [], []
            steps = 30
            top_span = max(0.25, (cinfo["z_peak"] - cinfo["z0"]) * 0.62)
            for i in range(steps + 1):
                t = i / steps
                z = cinfo["z0"] + t * top_span
                w_ramp = max(0.0, min(1.0, (t - 0.30) / 0.70))
                tip_fade = max(0.0, min(1.0, (1.0 - t) / 0.08))
                core_w.append(w_ramp * tip_fade)
                core_u.append(t)
                taper = math.sqrt(max(0.0, 1.0 - max(0.0, (t - 0.65) / 0.35) ** 1.5))
                r = max(0.002, (float(tube_radius_m) * 2.2 + 0.014 * (t ** 0.7)) * taper)
                core_prof.append((r, z))
            core_name = f"HoY_FountainCore_{safe_tag}"
            core_ob = _make_lathe_mesh(
                core_name,
                core_prof,
                (ox, oy),
                segs=28,
                breakup_weights=core_w,
                tube_u=core_u,
                wave_omega=38.0 / max(1e-4, cinfo["t_total"]),
            )
            core_ob[KEY_MANAGED_RIG_KIND] = "fountain_stream"
            core_ob[KEY_MANAGED_OWNER] = str(owner_key)
            if water_obj is not None:
                core_ob[KEY_MANAGED_OWNER_OBJ] = water_obj
                core_ob[KEY_MANAGED_OWNER_UID] = owner_uid
            scene.collection.objects.link(core_ob)
            created.append(core_ob)
            intended_names.append((core_ob, core_name))
            core_ob.data.materials.append(tube_mat)
            cb_mod = core_ob.modifiers.new("TubeBeading", type="NODES")
            cb_mod.node_group = beading_ng
            _set_gn_mod_input(cb_mod, amp_sock, float(beading_amplitude))

        for idx, arc in enumerate(spec_data["arcs"]):
            ring_steps = 28
            centers, radii, weights, u_list = [], [], [], []
            u_cut = float(arc["u_cut"])
            t_tot = float(arc["t_total"])
            for s_idx in range(ring_steps):
                u = (s_idx / (ring_steps - 1)) * u_cut
                t = u * t_tot
                r = arc["r0"] + arc["vr"] * t
                z = arc["z0"] + arc["vz0"] * t - 0.5 * g * t * t
                centers.append(Vector((arc["ox"] + r * arc["ca"], arc["oy"] + r * arc["sa"], z)))
                u_list.append(u)
                w_ramp = max(0.0, min(1.0, (u - 0.28) / max(0.05, u_cut - 0.28)))
                tip_fade = max(0.0, min(1.0, (u_cut - u) / max(0.02, 0.07 * u_cut)))
                weights.append(w_ramp * tip_fade)
                pinch_u = max(0.0, (u - (u_cut - 0.18)) / 0.18)
                pinch = math.sqrt(max(0.0, 1.0 - pinch_u * pinch_u))
                base_r = (float(tube_radius_m) + 0.005 * math.sin(math.pi * min(1.0, u))) * pinch
                radii.append(max(0.001, base_r))

            t_rise = imp_mod._rising_crossing_time(arc["z0"], arc["vz0"], wz, g) if arc["z0"] < wz else 0.0
            t_cut_abs = u_cut * t_tot
            if t_cut_abs > t_rise:
                m_steps = 28
                m_pts = []
                for m_i in range(m_steps + 1):
                    mt = t_rise + (m_i / m_steps) * (t_cut_abs - t_rise)
                    mr = arc["r0"] + arc["vr"] * mt
                    mz = arc["z0"] + arc["vz0"] * mt - 0.5 * g * mt * mt
                    m_pts.append((mr, mz))
                poly_len = sum(math.hypot(m_pts[i][0] - m_pts[i - 1][0], m_pts[i][1] - m_pts[i - 1][1]) for i in range(1, len(m_pts)))
            else:
                poly_len = 0.0
            measured_cuts.append(round(poly_len / max(1e-6, arc["full_arc_len_above"]), 4))

            arc_name = f"HoY_FountainArc_{safe_tag}_{idx}"
            arc_ob = _make_tube_object(
                arc_name,
                centers,
                radii,
                segs=12,
                breakup_weights=weights,
                tube_u=u_list,
                wave_omega=38.0 / max(1e-4, t_tot),
            )
            arc_ob[KEY_MANAGED_RIG_KIND] = "fountain_stream"
            arc_ob[KEY_MANAGED_OWNER] = str(owner_key)
            if water_obj is not None:
                arc_ob[KEY_MANAGED_OWNER_OBJ] = water_obj
                arc_ob[KEY_MANAGED_OWNER_UID] = owner_uid
            scene.collection.objects.link(arc_ob)
            created.append(arc_ob)
            intended_names.append((arc_ob, arc_name))
            arc_ob.data.materials.append(tube_mat)
            ab_mod = arc_ob.modifiers.new("TubeBeading", type="NODES")
            ab_mod.node_group = beading_ng
            _set_gn_mod_input(ab_mod, amp_sock, float(beading_amplitude))

        drop_name = f"HoY_FountainBreakupDroplets_{safe_tag}"
        drop_ob = _build_persistent_breakup_droplets(
            scene,
            spec_data["breakup_specs"],
            drop_mat,
            obj_name=drop_name,
            rig_kind="fountain_stream",
            owner_key=owner_key,
            owner_obj=water_obj,
            owner_uid=owner_uid,
            water_z=wz,
            underwater_cutoff_m=underwater_cutoff_m,
            seed=seed,
            spread_amp=droplet_spread_m,
            base_spread=0.0,
            u_start_jitter=0.015,
            r_early_start=droplet_radius_start,
            r_early_peak=droplet_radius_peak,
            r_late_end=droplet_radius_end,
            bead_boost_val=0.22,
        )
        created.append(drop_ob)
        intended_names.append((drop_ob, drop_name))
    except Exception:
        c_me: list = []
        c_ng: list = []
        for obj in created:
            if _is_obj_live(obj):
                _delete_obj_and_cleanup(obj, c_me, c_ng)
        _purge_zero_user_data(c_me, c_ng)
        raise

    # Retire superseded fountain objects only after the full replacement succeeded,
    # then restore exact intended names (safe for scenes named e.g. Scene.001).
    created_set = set(created)
    old_c_me: list = []
    old_c_ng: list = []
    for obj in list(bpy.data.objects):
        if obj in created_set:
            continue
        if obj.get(KEY_MANAGED_RIG_KIND) == "fountain_stream" and str(obj.get(KEY_MANAGED_OWNER, "")) == str(owner_key):
            _delete_obj_and_cleanup(obj, old_c_me, old_c_ng)
    _purge_zero_user_data(old_c_me, old_c_ng)
    for obj, intended in intended_names:
        if obj.name != intended and intended not in bpy.data.objects:
            obj.name = intended

    return {
        "created_objects": created,
        "droplets_object": drop_ob,
        "impact_spots": spec_data["impact_spots"],
        "measured_cuts": measured_cuts,
        "water_z": wz,
    }


def remove_fountain_stream_rig(owner_key: str | None = None) -> int:
    """Remove managed procedural fountain stream objects."""
    return _remove_managed_objects("fountain_stream", owner_key=owner_key)


# ---------------------------------------------------------------------------
# System 3: Physika 3D Liquid Breakup & Impact Fitting Adapter
# ---------------------------------------------------------------------------

def _attach_physika_surface_breakup_gn(
    obj,
    *,
    origin_xy: tuple[float, float],
    water_z: float,
    erode_r_min_m: float,
    erode_r_max_m: float,
    erode_z_top_m: float,
    erode_z_bot_m: float,
    erode_threshold: float,
    erode_noise_scale: float,
    delete_old_ng: bool = True,
):
    """Attach/replace world-space HoY_GN_PhysikaBreakup (stage new node tree before swapping)."""
    ng = bpy.data.node_groups.new(f"HoY_GN_PhysikaBreakup_{obj.name}", "GeometryNodeTree")
    ng[KEY_MANAGED_NG] = True
    ng[KEY_CORE_GROUP_KIND] = "physika_breakup"
    try:
        ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        s_eth = ng.interface.new_socket("Erode Threshold", in_out="INPUT", socket_type="NodeSocketFloat")
        s_eth.default_value = float(erode_threshold)
        ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        n = ng.nodes.new
        lk = ng.links.new
        src = n("NodeGroupInput")
        dst = n("NodeGroupOutput")
        sec = n("GeometryNodeInputSceneTime").outputs["Seconds"]

        # Transform Position to WORLD space so erosion/origin_xy/water_z agree with mw @ v.co fitting!
        self_obj = n("GeometryNodeSelfObject")
        obj_info = n("GeometryNodeObjectInfo")
        obj_info.transform_space = "ORIGINAL"
        lk(self_obj.outputs["Self Object"], obj_info.inputs["Object"])
        inv_mat = n("FunctionNodeInvertMatrix")
        lk(obj_info.outputs["Transform"], inv_mat.inputs["Matrix"])

        pos_local = n("GeometryNodeInputPosition").outputs["Position"]
        wpos = n("FunctionNodeTransformPoint")
        lk(pos_local, wpos.inputs["Vector"])
        lk(obj_info.outputs["Transform"], wpos.inputs["Transform"])
        sep = n("ShaderNodeSeparateXYZ")
        lk(wpos.outputs["Vector"], sep.inputs["Vector"])

        dx = n("ShaderNodeMath")
        dx.operation = "SUBTRACT"
        dx.inputs[1].default_value = float(origin_xy[0])
        lk(sep.outputs["X"], dx.inputs[0])
        dy = n("ShaderNodeMath")
        dy.operation = "SUBTRACT"
        dy.inputs[1].default_value = float(origin_xy[1])
        lk(sep.outputs["Y"], dy.inputs[0])
        x2 = n("ShaderNodeMath")
        x2.operation = "MULTIPLY"
        lk(dx.outputs["Value"], x2.inputs[0])
        lk(dx.outputs["Value"], x2.inputs[1])
        y2 = n("ShaderNodeMath")
        y2.operation = "MULTIPLY"
        lk(dy.outputs["Value"], y2.inputs[0])
        lk(dy.outputs["Value"], y2.inputs[1])
        s2 = n("ShaderNodeMath")
        s2.operation = "ADD"
        lk(x2.outputs["Value"], s2.inputs[0])
        lk(y2.outputs["Value"], s2.inputs[1])
        rxy = n("ShaderNodeMath")
        rxy.operation = "SQRT"
        lk(s2.outputs["Value"], rxy.inputs[0])

        z_rel = n("ShaderNodeMath")
        z_rel.operation = "SUBTRACT"
        z_rel.inputs[1].default_value = float(water_z)
        lk(sep.outputs["Z"], z_rel.inputs[0])

        mr_r = n("ShaderNodeMapRange")
        mr_r.clamp = True
        mr_r.inputs["From Min"].default_value = float(erode_r_min_m)
        mr_r.inputs["From Max"].default_value = max(float(erode_r_min_m) + 0.01, float(erode_r_max_m))
        mr_r.inputs["To Min"].default_value = 0.0
        mr_r.inputs["To Max"].default_value = 1.0
        lk(rxy.outputs["Value"], mr_r.inputs["Value"])

        mr_z = n("ShaderNodeMapRange")
        mr_z.clamp = True
        mr_z.inputs["From Min"].default_value = float(erode_z_top_m)
        mr_z.inputs["From Max"].default_value = min(float(erode_z_top_m) - 0.01, float(erode_z_bot_m))
        mr_z.inputs["To Min"].default_value = 0.0
        mr_z.inputs["To Max"].default_value = 1.0
        lk(z_rel.outputs["Value"], mr_z.inputs["Value"])

        bt = n("ShaderNodeMath")
        bt.operation = "MULTIPLY"
        lk(mr_r.outputs["Result"], bt.inputs[0])
        lk(mr_z.outputs["Result"], bt.inputs[1])

        # Build analytic world-space velocity, then transform back to local space for Cycles motion blur!
        r_safe = n("ShaderNodeMath")
        r_safe.operation = "MAXIMUM"
        r_safe.inputs[1].default_value = 0.05
        lk(rxy.outputs["Value"], r_safe.inputs[0])
        inv_r = n("ShaderNodeMath")
        inv_r.operation = "DIVIDE"
        inv_r.inputs[0].default_value = 1.15
        lk(r_safe.outputs["Value"], inv_r.inputs[1])
        vx = n("ShaderNodeMath")
        vx.operation = "MULTIPLY"
        lk(dx.outputs["Value"], vx.inputs[0])
        lk(inv_r.outputs["Value"], vx.inputs[1])
        vy = n("ShaderNodeMath")
        vy.operation = "MULTIPLY"
        lk(dy.outputs["Value"], vy.inputs[0])
        lk(inv_r.outputs["Value"], vy.inputs[1])
        vz_mr = n("ShaderNodeMapRange")
        vz_mr.clamp = True
        vz_mr.inputs["From Min"].default_value = 0.15
        vz_mr.inputs["From Max"].default_value = 0.85
        vz_mr.inputs["To Min"].default_value = 4.2
        vz_mr.inputs["To Max"].default_value = -4.4
        lk(rxy.outputs["Value"], vz_mr.inputs[0])
        vel_w = n("ShaderNodeCombineXYZ")
        lk(vx.outputs["Value"], vel_w.inputs["X"])
        lk(vy.outputs["Value"], vel_w.inputs["Y"])
        lk(vz_mr.outputs["Result"], vel_w.inputs["Z"])
        vel_l = n("FunctionNodeTransformDirection")
        lk(vel_w.outputs["Vector"], vel_l.inputs["Direction"])
        lk(inv_mat.outputs["Matrix"], vel_l.inputs["Transform"])

        store_vel = n("GeometryNodeStoreNamedAttribute")
        store_vel.data_type = "FLOAT_VECTOR"
        store_vel.domain = "POINT"
        store_vel.inputs["Name"].default_value = "velocity"
        lk(src.outputs["Geometry"], store_vel.inputs["Geometry"])
        lk(vel_l.outputs["Direction"], store_vel.inputs["Value"])

        t_off = n("ShaderNodeCombineXYZ")
        t_mul = n("ShaderNodeMath")
        t_mul.operation = "MULTIPLY"
        t_mul.inputs[1].default_value = 2.6
        lk(sec, t_mul.inputs[0])
        lk(t_mul.outputs["Value"], t_off.inputs["Z"])
        n_pos = n("ShaderNodeVectorMath")
        n_pos.operation = "ADD"
        lk(wpos.outputs["Vector"], n_pos.inputs[0])
        lk(t_off.outputs["Vector"], n_pos.inputs[1])
        noise = n("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = float(erode_noise_scale)
        noise.inputs["Detail"].default_value = 5.0
        lk(n_pos.outputs["Vector"], noise.inputs["Vector"])

        erode_thr = n("ShaderNodeMath")
        erode_thr.operation = "MULTIPLY"
        lk(bt.outputs["Value"], erode_thr.inputs[0])
        lk(src.outputs["Erode Threshold"], erode_thr.inputs[1])
        del_sel = n("ShaderNodeMath")
        del_sel.operation = "LESS_THAN"
        lk(noise.outputs["Fac"], del_sel.inputs[0])
        lk(erode_thr.outputs["Value"], del_sel.inputs[1])

        del_geo = n("GeometryNodeDeleteGeometry")
        del_geo.domain = "FACE"
        lk(store_vel.outputs["Geometry"], del_geo.inputs["Geometry"])
        lk(del_sel.outputs["Value"], del_geo.inputs["Selection"])
        lk(del_geo.outputs["Geometry"], dst.inputs["Geometry"])
    except Exception:
        if ng.users == 0:
            bpy.data.node_groups.remove(ng)
        raise

    mod = _find_or_recover_managed_physika_breakup(obj)
    old_ng = mod.node_group if mod is not None else None
    if mod is None:
        mod = obj.modifiers.new(KEY_PHYS_BREAKUP_MOD, type="NODES")
    mod.node_group = ng
    obj[KEY_PHYS_BREAKUP_UID] = int(mod.persistent_uid)
    if delete_old_ng and old_ng is not None and old_ng is not ng and old_ng.get(KEY_MANAGED_NG) and old_ng.users == 0:
        bpy.data.node_groups.remove(old_ng)
    return mod


def fit_physika_breakup_rig(
    scene: bpy.types.Scene,
    liquid_objs: Sequence,
    *,
    water_obj=None,
    origin_xy: tuple[float, float] = (0.0, 0.0),
    water_z: float | None = None,
    jet_count: int = 8,
    erode_r_min_m: float = 0.44,
    erode_r_max_m: float = 0.78,
    erode_z_top_m: float = 1.12,
    erode_z_bot_m: float = 0.60,
    erode_threshold: float = 0.88,
    erode_noise_scale: float = 18.0,
    fit_frames: Sequence[int] = (57, 70, 84, 98, 112),
    outer_snap_r_min_m: float = 0.46,
    vr_min_m_s: float = 0.55,
    vr_max_m_s: float = 1.45,
    droplets_per_jet: int = 240,
    droplet_spread_m: float = 0.14,
    droplet_base_spread_m: float = 0.018,
    u_start_jitter: float = 0.04,
    droplet_radius_start: float = 0.0085,
    droplet_radius_peak: float = 0.0115,
    droplet_radius_end: float = 0.0045,
    pierce_depth_m: float = 0.42,
    underwater_cutoff_m: float = 0.055,
    secondary_max_spots: int = 8,
    secondary_weight: float = 0.50,
    secondary_min_pts: int = 20,
    seed: int = 20261230,
    owner_key: str | None = None,
) -> dict:
    """Attach world-space erosion/velocity GN, fit breakup droplets, and extract primary + secondary spots."""
    imp_mod = _core_bridge.load_impact_spots_module()
    meshes = [o for o in liquid_objs if o is not None and o.type == "MESH"]
    if not meshes:
        raise ValueError("No valid Mesh liquid objects provided for Physika breakup fitting.")

    # Pre-validate Physika ownership across all meshes before mutating scene/objects.
    for o in meshes:
        _find_or_recover_managed_physika_breakup(o)

    wz = _stable_water_surface_z(water_obj) if water_z is None else float(water_z)
    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    n_jets = max(1, int(jet_count))
    frames = tuple(int(f) for f in fit_frames) or (int(scene.frame_current),)
    saved_frame = int(scene.frame_current)
    owner_uid = _resolve_water_uid(water_obj) if water_obj is not None else ""
    if owner_key is None:
        owner_key = f"water:{owner_uid[:8]}" if water_obj is not None else f"scene:{scene.name}"

    # Attach NEW erosion modifier temporarily so fitting ALWAYS samples the exact eroded state
    # (deterministic across re-runs), rolling back modifiers & live input values on ANY failure!
    saved_mods: dict = {}
    for o in meshes:
        old_mod = _find_or_recover_managed_physika_breakup(o)
        prev_uid = o[KEY_PHYS_BREAKUP_UID] if KEY_PHYS_BREAKUP_UID in o else None
        if old_mod is not None:
            prev_eth = None
            if old_mod.node_group is not None:
                eth_sock = next(
                    (it.identifier for it in old_mod.node_group.interface.items_tree
                     if getattr(it, "in_out", None) == "INPUT" and it.name == "Erode Threshold"),
                    None,
                )
                if eth_sock is not None:
                    inp_obj = getattr(getattr(getattr(old_mod, "properties", None), "inputs", None), eth_sock, None)
                    if inp_obj is not None and hasattr(inp_obj, "value"):
                        prev_eth = (eth_sock, float(inp_obj.value))
            saved_mods[o] = (old_mod.node_group, o.modifiers.find(old_mod.name), prev_eth, prev_uid)
        else:
            saved_mods[o] = (None, -1, None, prev_uid)

    new_mods: list[tuple[object, object]] = []
    drop_ob = None

    def _rollback_mods() -> None:
        if drop_ob is not None and _is_obj_live(drop_ob):
            c_me: list = []
            c_ng: list = []
            _delete_obj_and_cleanup(drop_ob, c_me, c_ng)
            _purge_zero_user_data(c_me, c_ng)
        for o, new_ng in new_mods:
            prev_ng, prev_idx, prev_eth, prev_uid = saved_mods[o]
            cur = _find_managed_physika_breakup(o)
            if cur is not None:
                if prev_ng is not None:
                    cur.node_group = prev_ng
                    if prev_eth is not None:
                        _set_gn_mod_input(cur, prev_eth[0], prev_eth[1])
                    if prev_idx >= 0:
                        o.modifiers.move(o.modifiers.find(cur.name), prev_idx)
                else:
                    o.modifiers.remove(cur)
            if prev_uid is not None:
                o[KEY_PHYS_BREAKUP_UID] = prev_uid
            elif KEY_PHYS_BREAKUP_UID in o:
                del o[KEY_PHYS_BREAKUP_UID]
            if new_ng is not None and new_ng is not prev_ng and new_ng.get(KEY_MANAGED_NG) and new_ng.users == 0:
                bpy.data.node_groups.remove(new_ng)

    hi_z = [[] for _ in range(n_jets)]
    br_r = [[] for _ in range(n_jets)]
    br_z = [[] for _ in range(n_jets)]
    lo_r = [[] for _ in range(n_jets)]
    lo_z = [[] for _ in range(n_jets)]
    lo_pts = [[] for _ in range(n_jets)]
    sp_r = [[] for _ in range(n_jets)]
    sp_z = [[] for _ in range(n_jets)]
    sec_pts = [[[] for _ in range(len(frames))] for _ in range(n_jets)]
    low_strand_xy: list[tuple[float, float]] = []

    half_sector = 180.0 / n_jets
    try:
        for o in meshes:
            m = _attach_physika_surface_breakup_gn(
                o,
                origin_xy=(ox, oy),
                water_z=wz,
                erode_r_min_m=erode_r_min_m,
                erode_r_max_m=erode_r_max_m,
                erode_z_top_m=erode_z_top_m,
                erode_z_bot_m=erode_z_bot_m,
                erode_threshold=erode_threshold,
                erode_noise_scale=erode_noise_scale,
                delete_old_ng=False,
            )
            new_mods.append((o, m.node_group))

        usable_obs = [set() for _ in range(n_jets)]
        for fi, fr in enumerate(frames):
            scene.frame_set(fr)
            deps = bpy.context.evaluated_depsgraph_get()
            for mi, o in enumerate(meshes):
                ev = o.evaluated_get(deps)
                me = ev.to_mesh()
                try:
                    mw = ev.matrix_world
                    for vi, v in enumerate(me.vertices):
                        p = mw @ v.co
                        dx_v = float(p.x) - ox
                        dy_v = float(p.y) - oy
                        z_rel = float(p.z) - wz
                        rxy = math.hypot(dx_v, dy_v)
                        if 0.01 <= z_rel <= 0.14 and 0.28 <= rxy <= 1.48:
                            low_strand_xy.append((float(p.x), float(p.y)))
                        if rxy <= 0.34 or z_rel < 0.38:
                            continue
                        deg = (math.degrees(math.atan2(dy_v, dx_v)) + 360.0) % 360.0
                        for i in range(n_jets):
                            target = i * (360.0 / n_jets)
                            diff = abs(((deg - target + 180.0) % 360.0) - 180.0)
                            if diff <= min(18.0, half_sector * 0.72) and 0.62 <= z_rel <= 0.98:
                                sec_pts[i][fi].append((dx_v, dy_v, z_rel))
                                if 0.66 <= z_rel <= 0.94:
                                    usable_obs[i].add((fi, mi, vi))
                            if diff <= min(14.0, half_sector * 0.58) and rxy > 0.36:
                                if 0.86 <= z_rel <= 1.05:
                                    hi_z[i].append(z_rel)
                                if 0.72 <= z_rel <= 0.86:
                                    br_r[i].append(rxy)
                                    br_z[i].append(z_rel)
                                    usable_obs[i].add((fi, mi, vi))
                                if 0.46 <= z_rel <= 0.64:
                                    lo_r[i].append(rxy)
                                    lo_z[i].append(z_rel)
                                if 0.38 <= z_rel <= 0.70:
                                    lo_pts[i].append((rxy, z_rel))
                                if 0.60 <= z_rel <= 0.90:
                                    sp_r[i].append(rxy)
                                    sp_z[i].append(z_rel)
                                    usable_obs[i].add((fi, mi, vi))
                                break
                finally:
                    ev.to_mesh_clear()

        def pct(vals: list[float], q: float, fallback: float) -> float:
            if not vals:
                return fallback
            s = sorted(vals)
            return float(s[min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))])

        g = 9.81
        z_end_rel = -max(0.05, float(pierce_depth_m))
        specs: list[dict] = []
        primary_spots: list = []
        fitted_vr: list[float] = []
        sample_counts: list[int] = []
        fallback_jets: list[int] = []
        fit_warnings: list[str] = []

        for i in range(n_jets):
            ang = math.radians(i * (360.0 / n_jets))
            ca, sa = math.cos(ang), math.sin(ang)
            has_br = len(br_r[i]) >= 10
            has_sp = len(sp_r[i]) > 0
            all_cands = [pt for f_list in sec_pts[i] for pt in f_list if 0.66 <= pt[2] <= 0.94]
            if has_br:
                r_break = pct(br_r[i], 0.50, 0.56)
                z_break = pct(br_z[i], 0.50, 0.79)
            else:
                r_break = pct(sp_r[i], 0.50, 0.56)
                z_break = pct(sp_z[i], 0.50, 0.76)
            used_fallback = (not has_br) and (not has_sp) and (not all_cands)
            sample_counts.append(len(usable_obs[i]))
            if used_fallback:
                fallback_jets.append(i)

            if all_cands:
                cand_rs = sorted(math.hypot(pt[0], pt[1]) for pt in all_cands)
                med_r = cand_rs[len(cand_rs) // 2]
                outer_cands = [pt for pt in all_cands if math.hypot(pt[0], pt[1]) >= max(float(outer_snap_r_min_m), med_r)]
                if outer_cands:
                    all_cands = outer_cands
                sample_cands = all_cands[::max(1, len(all_cands) // 160)]
                frame_refs = [f_list[::max(1, len(f_list) // 400)] if f_list else [] for f_list in sec_pts[i]]
                best_pt, best_score = None, 1e9
                for cx, cy, cz in sample_cands:
                    dists = []
                    for ref_pts in frame_refs:
                        if not ref_pts:
                            dists.append(9.0)
                            continue
                        dists.append(math.sqrt(min((px - cx) ** 2 + (py - cy) ** 2 + (pz - cz) ** 2 for px, py, pz in ref_pts)))
                    dists.sort()
                    score = dists[len(dists) // 2] + 0.05 * abs(cz - 0.80)
                    if score < best_score:
                        best_score = score
                        best_pt = (cx, cy, cz)
                if best_pt is not None:
                    r_break = math.hypot(best_pt[0], best_pt[1])
                    z_break = best_pt[2]
                    if r_break > 1e-4:
                        ca = best_pt[0] / r_break
                        sa = best_pt[1] / r_break

            z_peak = max(z_break + 0.08, pct(hi_z[i], 0.90, z_break + 0.25))
            outer_lo = [(r, z) for r, z in lo_pts[i] if r >= r_break + 0.02 and z <= z_break - 0.08]
            if len(outer_lo) >= 6:
                r_lo = pct([r for r, _ in outer_lo], 0.65, r_break + 0.14)
                z_lo = pct([z for _, z in outer_lo], 0.50, z_break - 0.22)
            else:
                r_lo = pct(lo_r[i], 0.50, r_break + 0.12)
                z_lo = pct(lo_z[i], 0.50, 0.55)

            vz_break = -math.sqrt(max(0.6, 2.0 * g * max(0.05, z_peak - z_break)))
            dz_lo = max(0.05, z_break - z_lo)
            vz_lo = -math.sqrt(vz_break * vz_break + 2.0 * g * dz_lo)
            t_between = max(0.06, (vz_break - vz_lo) / g)
            vr = max(float(vr_min_m_s), min(max(float(vr_min_m_s), float(vr_max_m_s)), (r_lo - r_break) / t_between))
            fitted_vr.append(round(vr, 4))

            t_hit_zero = (-abs(vz_break) + math.sqrt(vz_break * vz_break + 2.0 * g * max(0.0, z_break))) / g
            r_land = r_break + vr * t_hit_zero
            primary_spots.append(imp_mod.ImpactSpot(x=ox + r_land * ca, y=oy + r_land * sa, weight=1.0))

            t_fall = (-abs(vz_break) + math.sqrt(vz_break * vz_break + 2.0 * g * max(0.0, z_break - z_end_rel))) / g
            dt_guard = 0.05 * t_fall
            z0_world = wz + z_break - vz_break * dt_guard + 0.5 * g * dt_guard * dt_guard
            r0 = max(0.35, r_break - vr * dt_guard)
            vz0 = vz_break + g * dt_guard
            t_total = t_fall + dt_guard
            specs.append(
                {
                    "ox": ox,
                    "oy": oy,
                    "r0": r0,
                    "vr": vr,
                    "z0": z0_world,
                    "vz0": vz0,
                    "t_total": t_total,
                    "ca": ca,
                    "sa": sa,
                    "u_start": 0.0,
                    "count": max(1, int(droplets_per_jet)),
                }
            )

        secondary_spots = imp_mod.cluster_secondary_landing_spots(
            low_strand_xy,
            primary_spots,
            origin_xy=(ox, oy),
            min_cluster_pts=int(secondary_min_pts),
            max_spots=int(secondary_max_spots),
            weight=float(secondary_weight),
        )

        spray_mat = _make_droplet_mat("HoY_PhysikaDropletMat", froth_mix=0.06, roughness=0.01)
        safe_tag = owner_key.replace(":", "_")
        drop_ob = _build_persistent_breakup_droplets(
            scene,
            specs,
            spray_mat,
            obj_name=f"HoY_PhysikaBreakupDroplets_{safe_tag}",
            rig_kind="physika_breakup",
            owner_key=owner_key,
            owner_obj=water_obj,
            owner_uid=owner_uid,
            water_z=wz,
            underwater_cutoff_m=underwater_cutoff_m,
            seed=seed,
            spread_amp=droplet_spread_m,
            base_spread=droplet_base_spread_m,
            u_start_jitter=u_start_jitter,
            r_early_start=droplet_radius_start,
            r_early_peak=droplet_radius_peak,
            r_late_end=droplet_radius_end,
            bead_boost_val=0.20,
        )
    except Exception:
        _rollback_mods()
        raise
    finally:
        scene.frame_set(saved_frame)

    # All fitting + droplet build succeeded; remove superseded old droplet objects & node groups,
    # then restore canonical droplet object name so rebuilds do not alternate .001 suffixes.
    for obj in list(bpy.data.objects):
        if obj is drop_ob:
            continue
        if obj.get(KEY_MANAGED_RIG_KIND) == "physika_breakup" and str(obj.get(KEY_MANAGED_OWNER, "")) == str(owner_key):
            c_me: list = []
            c_ng: list = []
            _delete_obj_and_cleanup(obj, c_me, c_ng)
            _purge_zero_user_data(c_me, c_ng)
    canon_drop_name = f"HoY_PhysikaBreakupDroplets_{safe_tag}"
    if drop_ob.name != canon_drop_name and canon_drop_name not in bpy.data.objects:
        drop_ob.name = canon_drop_name
    for prev_ng, _prev_idx, _prev_eth, _prev_uid in saved_mods.values():
        if prev_ng is not None:
            try:
                if prev_ng.get(KEY_MANAGED_NG) and prev_ng.users == 0:
                    bpy.data.node_groups.remove(prev_ng)
            except ReferenceError:
                pass
    if fallback_jets:
        fit_warnings.append(
            f"Physika fit found zero samples for {len(fallback_jets)}/{n_jets} jet(s) "
            f"(indices {fallback_jets}); fell back to default fountain window (~1.15 m peak / ~1 m radius). "
            "Verify cache frames, origin XY, and fluid scale."
        )
    return {
        "droplets_object": drop_ob,
        "primary_spots": primary_spots,
        "secondary_spots": secondary_spots,
        "all_spots": list(primary_spots) + list(secondary_spots),
        "fitted_vr_m_s": fitted_vr,
        "sample_counts": sample_counts,
        "fallback_jets": fallback_jets,
        "warnings": fit_warnings,
        "water_z": wz,
    }


def remove_physika_breakup_rig(liquid_objs: Sequence | None = None, owner_key: str | None = None) -> int:
    """Remove positively owned HoY_GN_PhysikaBreakup modifiers and managed droplet objects."""
    removed = _remove_managed_objects("physika_breakup", owner_key=owner_key)
    targets = liquid_objs if liquid_objs is not None else bpy.data.objects
    for obj in list(targets):
        if obj is None or getattr(obj, "type", None) != "MESH":
            continue
        mod = _find_managed_physika_breakup(obj)
        if mod is not None:
            ng = mod.node_group
            obj.modifiers.remove(mod)
            removed += 1
            if ng is not None and ng.get(KEY_MANAGED_NG) and ng.users == 0:
                bpy.data.node_groups.remove(ng)
            if KEY_PHYS_BREAKUP_UID in obj:
                del obj[KEY_PHYS_BREAKUP_UID]
        elif KEY_PHYS_BREAKUP_UID in obj and not any(_is_managed_physika_mod(m) for m in obj.modifiers):
            del obj[KEY_PHYS_BREAKUP_UID]
    return removed
