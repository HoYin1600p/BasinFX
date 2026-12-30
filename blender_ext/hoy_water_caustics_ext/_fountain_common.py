"""Shared constants, modifier ownership helpers, GN builders, and materials for fountain rigs."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable

import bpy

_log = logging.getLogger(__name__)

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

_MANAGED_RIG_KINDS = ("impact_splash", "fountain_stream", "physika_breakup")


def _same_mod(a, b) -> bool:
    """Compare two Blender modifier RNA wrappers reliably (Blender creates new wrappers per access)."""
    if a is None or b is None:
        return False
    if a == b:
        return True
    try:
        return int(a.persistent_uid) == int(b.persistent_uid)
    except Exception as exc:  # noqa: BLE001
        _log.debug("Modifier persistent_uid comparison failed: %s", exc)
        return False


def _ng_has_input_sockets(ng, required: tuple[str, ...]) -> bool:
    try:
        found = {
            item.name
            for item in ng.interface.items_tree
            if getattr(item, "item_type", None) == "SOCKET" and getattr(item, "in_out", None) == "INPUT"
        }
    except Exception as exc:  # noqa: BLE001
        _log.debug("Node group socket inspection failed: %s", exc)
        return False
    return all(name in found for name in required)


def _find_input_socket_id(ng, socket_name: str) -> str | None:
    if ng is None:
        return None
    return next(
        (
            it.identifier
            for it in ng.interface.items_tree
            if getattr(it, "in_out", None) == "INPUT" and it.name == socket_name
        ),
        None,
    )


def _is_managed_gn_mod(
    mod,
    expected_kind: str,
    legacy_prefix: str,
    required_sockets: tuple[str, ...],
) -> bool:
    if (
        mod is None
        or mod.type != "NODES"
        or mod.node_group is None
        or not bool(mod.node_group.get(KEY_MANAGED_NG))
    ):
        return False
    kind = mod.node_group.get(KEY_CORE_GROUP_KIND)
    if kind == expected_kind:
        return True
    if kind is None:
        return mod.node_group.name.startswith(legacy_prefix) and _ng_has_input_sockets(
            mod.node_group, required_sockets
        )
    return False


def _is_managed_impact_ripples_mod(mod) -> bool:
    return _is_managed_gn_mod(
        mod,
        "impact_ripples",
        KEY_IMPACT_RIPPLES_MOD,
        ("Ripple Scale", "Crater Scale", "Foam Scale"),
    )


def _is_managed_physika_mod(mod) -> bool:
    return _is_managed_gn_mod(
        mod,
        "physika_breakup",
        KEY_PHYS_BREAKUP_MOD,
        ("Erode Threshold",),
    )


def _is_managed_impact_subdiv_mod(mod) -> bool:
    return (
        mod is not None
        and mod.type == "SUBSURF"
        and mod.subdivision_type == "SIMPLE"
        and mod.name.startswith(KEY_IMPACT_SUBDIV_MOD)
    )


def _find_managed_mod_by_uid(
    obj,
    uid_key: str,
    mod_name: str | None,
    predicate: Callable,
    *,
    require_uid: bool = False,
):
    from . import _rig_ownership as own_mod

    if obj is None:
        return None
    if uid_key in obj:
        want = own_mod.parse_uid_int(obj[uid_key])
        if want is None:
            return None
        return next(
            (
                mod
                for mod in obj.modifiers
                if predicate(mod) and own_mod.parse_uid_int(getattr(mod, "persistent_uid", None)) == want
            ),
            None,
        )
    if require_uid or mod_name is None:
        return None
    return next((mod for mod in obj.modifiers if mod.name == mod_name and predicate(mod)), None)


def _find_managed_impact_ripples(water_obj):
    return _find_managed_mod_by_uid(
        water_obj, KEY_IMPACT_RIPPLES_UID, KEY_IMPACT_RIPPLES_MOD, _is_managed_impact_ripples_mod
    )


def _find_managed_impact_subdiv(water_obj):
    """Read-only lookup of positively owned managed impact subdiv (requires KEY_IMPACT_SUBDIV_UID)."""
    return _find_managed_mod_by_uid(
        water_obj, KEY_IMPACT_SUBDIV_UID, None, _is_managed_impact_subdiv_mod, require_uid=True
    )


def _find_managed_physika_breakup(obj):
    return _find_managed_mod_by_uid(
        obj, KEY_PHYS_BREAKUP_UID, KEY_PHYS_BREAKUP_MOD, _is_managed_physika_mod
    )


def _find_or_recover_managed_physika_breakup(obj):
    """Rebuild-only helper: recover a single corroborated Physika modifier if its stored UID is unresolved."""
    from . import _rig_ownership as own_mod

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
    other_live = [
        o for o in bpy.data.objects
        if o is not water_obj and str(o.get(KEY_WATER_FOUNTAIN_UID, "")) == uid and _is_obj_live(o)
    ]
    if not other_live:
        return uid
    matches_self = False
    matches_other = False
    for obj in bpy.data.objects:
        if obj.get(KEY_MANAGED_RIG_KIND) not in _MANAGED_RIG_KINDS or str(obj.get(KEY_MANAGED_OWNER_UID, "")) != uid:
            continue
        owner_ptr = obj.get(KEY_MANAGED_OWNER_OBJ)
        if owner_ptr is water_obj:
            matches_self = True
        elif owner_ptr in other_live:
            matches_other = True
    if matches_self and not matches_other:
        return uid
    fresh = uuid.uuid4().hex
    water_obj[KEY_WATER_FOUNTAIN_UID] = fresh
    return fresh


def _set_gn_mod_input(mod, socket_identifier: str, value) -> None:
    """Safely assign a Geometry Nodes modifier input value on Blender 5.2."""
    inputs = getattr(getattr(mod, "properties", None), "inputs", None)
    sock_prop = getattr(inputs, socket_identifier, None) if inputs is not None else None
    if sock_prop is not None and hasattr(sock_prop, "value"):
        sock_prop.value = value


def _ensure_frame_driver(scene: bpy.types.Scene, id_owner, data_path: str, index: int, expr: str) -> None:
    """Create or replace a safe Blender 5.2 SINGLE_PROP SCRIPTED driver reading scene.frame_current."""
    try:
        id_owner.driver_remove(data_path, index) if index >= 0 else id_owner.driver_remove(data_path)
    except (TypeError, RuntimeError, ValueError) as exc:
        _log.debug("No existing driver to remove on %s: %s", data_path, exc)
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
        except ReferenceError as exc:
            _log.debug("Cleanup skipped already-freed mesh datablock: %s", exc)
    for ng in candidate_ngs:
        try:
            if ng.users == 0:
                bpy.data.node_groups.remove(ng)
        except ReferenceError as exc:
            _log.debug("Cleanup skipped already-freed node group datablock: %s", exc)


def _safe_remove_unused_ng(ng, *, require_managed: bool = True) -> None:
    if ng is None:
        return
    try:
        is_allowed = (not require_managed) or bool(ng.get(KEY_MANAGED_NG)) or bool(ng.get(KEY_CORE_MANAGED_NG))
        if is_allowed and ng.users == 0:
            bpy.data.node_groups.remove(ng)
    except ReferenceError as exc:
        _log.debug("Cleanup skipped already-freed node group: %s", exc)


def _managed_obj_matches_owner(obj, owner_obj, owner_key: str | None) -> bool:
    if owner_obj is not None:
        ptr = obj.get(KEY_MANAGED_OWNER_OBJ)
        if ptr is not None and _is_obj_live(ptr):
            return ptr is owner_obj
        uid = str(obj.get(KEY_MANAGED_OWNER_UID, ""))
        target_uid = str(owner_obj.get(KEY_WATER_FOUNTAIN_UID, ""))
        return bool(uid and target_uid and uid == target_uid)
    if owner_key is not None:
        return str(obj.get(KEY_MANAGED_OWNER, "")) == str(owner_key)
    return True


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
        if not _managed_obj_matches_owner(obj, owner_obj, owner_key):
            continue
        _delete_obj_and_cleanup(obj, candidate_meshes, candidate_ngs)
        removed += 1
    _purge_zero_user_data(candidate_meshes, candidate_ngs)
    return removed


def _link_managed_obj(
    scene: bpy.types.Scene,
    obj,
    rig_kind: str,
    owner_key: str,
    *,
    owner_obj=None,
    owner_uid: str = "",
) -> None:
    obj[KEY_MANAGED_RIG_KIND] = rig_kind
    obj[KEY_MANAGED_OWNER] = str(owner_key)
    if owner_obj is not None:
        obj[KEY_MANAGED_OWNER_OBJ] = owner_obj
    if owner_uid:
        obj[KEY_MANAGED_OWNER_UID] = str(owner_uid)
    scene.collection.objects.link(obj)


def _create_point_cloud_obj(
    scene: bpy.types.Scene,
    obj_name: str,
    positions: list[tuple[float, float, float]],
    attrs: dict[str, list],
    *,
    rig_kind: str,
    owner_key: str,
    owner_obj=None,
    owner_uid: str = "",
    vector_attrs: tuple[str, ...] = (),
):
    me = bpy.data.meshes.new(f"{obj_name}Mesh")
    me.from_pydata(positions, [], [])
    me.update()
    for name, vals in attrs.items():
        if name in vector_attrs:
            me.attributes.new(name, "FLOAT_VECTOR", "POINT").data.foreach_set(
                "vector", [c for v in vals for c in v]
            )
        else:
            me.attributes.new(name, "FLOAT", "POINT").data.foreach_set("value", vals)
    ob = bpy.data.objects.new(obj_name, me)
    _link_managed_obj(scene, ob, rig_kind, owner_key, owner_obj=owner_obj, owner_uid=owner_uid)
    return me, ob


class _GNBuilder:
    """Compact Geometry Nodes wiring helper shared across fountain rig builders."""

    def __init__(self, ng):
        self.ng = ng
        self.n = ng.nodes.new
        self.lk = ng.links.new

    def na(self, attr_name: str, data_type: str = "FLOAT"):
        nd = self.n("GeometryNodeInputNamedAttribute")
        nd.data_type = data_type
        nd.inputs["Name"].default_value = attr_name
        return nd.outputs["Attribute"]

    def mop(self, op: str, a=None, b=None):
        nd = self.n("ShaderNodeMath")
        nd.operation = op
        if a is not None:
            if isinstance(a, (int, float)):
                nd.inputs[0].default_value = float(a)
            else:
                self.lk(a, nd.inputs[0])
        if b is not None:
            if isinstance(b, (int, float)):
                nd.inputs[1].default_value = float(b)
            else:
                self.lk(b, nd.inputs[1])
        return nd.outputs["Value"]

    def mr(self, val, f0, f1, t0, t1, clamp: bool = True):
        nd = self.n("ShaderNodeMapRange")
        nd.clamp = clamp
        self.lk(val, nd.inputs["Value"])
        nd.inputs["From Min"].default_value = float(f0)
        nd.inputs["From Max"].default_value = float(f1)
        nd.inputs["To Min"].default_value = float(t0)
        nd.inputs["To Max"].default_value = float(t1)
        return nd.outputs["Result"]

    def world_pos_nodes(self):
        self_obj = self.n("GeometryNodeSelfObject")
        obj_info = self.n("GeometryNodeObjectInfo")
        obj_info.transform_space = "ORIGINAL"
        self.lk(self_obj.outputs["Self Object"], obj_info.inputs["Object"])
        inv_mat = self.n("FunctionNodeInvertMatrix")
        self.lk(obj_info.outputs["Transform"], inv_mat.inputs["Matrix"])
        pos_local = self.n("GeometryNodeInputPosition").outputs["Position"]
        wpos = self.n("FunctionNodeTransformPoint")
        self.lk(pos_local, wpos.inputs["Vector"])
        self.lk(obj_info.outputs["Transform"], wpos.inputs["Transform"])
        sep = self.n("ShaderNodeSeparateXYZ")
        self.lk(wpos.outputs["Vector"], sep.inputs["Vector"])
        return inv_mat, wpos, sep

    def finish_droplet_instances(self, src, dst, pos_vec, vel_vec, scale_vec, droplet_mat) -> None:
        set_pos = self.n("GeometryNodeSetPosition")
        self.lk(src.outputs["Geometry"], set_pos.inputs["Geometry"])
        self.lk(pos_vec, set_pos.inputs["Position"])

        ico = self.n("GeometryNodeMeshIcoSphere")
        ico.inputs["Radius"].default_value = 1.0
        ico.inputs["Subdivisions"].default_value = 2
        ico_smooth = self.n("GeometryNodeSetShadeSmooth")
        self.lk(ico.outputs["Mesh"], ico_smooth.inputs["Geometry"])

        align = self.n("FunctionNodeAlignRotationToVector")
        align.axis = "Z"
        self.lk(vel_vec, align.inputs["Vector"])

        inst = self.n("GeometryNodeInstanceOnPoints")
        self.lk(set_pos.outputs["Geometry"], inst.inputs["Points"])
        self.lk(ico_smooth.outputs["Geometry"], inst.inputs["Instance"])
        self.lk(align.outputs["Rotation"], inst.inputs["Rotation"])
        self.lk(scale_vec, inst.inputs["Scale"])

        set_mat = self.n("GeometryNodeSetMaterial")
        set_mat.inputs["Material"].default_value = droplet_mat
        self.lk(inst.outputs["Instances"], set_mat.inputs["Geometry"])
        self.lk(set_mat.outputs["Geometry"], dst.inputs["Geometry"])

    def finish_guarded_droplets(
        self,
        src,
        dst,
        pos_sock,
        vel_sock,
        rad_sock,
        u_cyc_sock,
        z_guard_sock,
        z_min: float,
        stretch_t_sock,
        droplet_mat,
    ) -> None:
        guard = self.mop(
            "MULTIPLY",
            self.mop("MULTIPLY", self.mop("GREATER_THAN", u_cyc_sock, 0.045), self.mop("LESS_THAN", u_cyc_sock, 0.955)),
            self.mop("GREATER_THAN", z_guard_sock, z_min),
        )
        final_rad = self.mop("MULTIPLY", rad_sock, guard)
        stretch = self.mr(stretch_t_sock, 0.0, 1.0, 1.85, 1.25, clamp=True)
        sc = self.n("ShaderNodeCombineXYZ")
        self.lk(final_rad, sc.inputs["X"])
        self.lk(final_rad, sc.inputs["Y"])
        self.lk(self.mop("MULTIPLY", final_rad, stretch), sc.inputs["Z"])
        self.finish_droplet_instances(src, dst, pos_sock, vel_sock, sc.outputs["Vector"], droplet_mat)


def _init_managed_gn_tree(
    ng_name: str,
    group_kind: str,
    float_inputs: tuple[tuple[str, float], ...],
    *,
    core_managed: bool = False,
):
    """Create a managed GeometryNodeTree with Geometry I/O, float inputs, and scene time."""
    ng = bpy.data.node_groups.new(ng_name, "GeometryNodeTree")
    ng[KEY_MANAGED_NG] = True
    if core_managed:
        ng[KEY_CORE_MANAGED_NG] = True
    ng[KEY_CORE_GROUP_KIND] = group_kind
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    for sock_name, default_val in float_inputs:
        ng.interface.new_socket(
            sock_name, in_out="INPUT", socket_type="NodeSocketFloat"
        ).default_value = float(default_val)
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gb = _GNBuilder(ng)
    src = gb.n("NodeGroupInput")
    dst = gb.n("NodeGroupOutput")
    sec = gb.n("GeometryNodeInputSceneTime").outputs["Seconds"]
    return ng, gb, src, dst, sec


def _init_managed_droplet_gn_tree(obj_name: str, group_kind: str):
    """Create a managed GeometryNodeTree with standard Geometry/Droplet Scale sockets and scene time."""
    return _init_managed_gn_tree(f"HoY_GN_{obj_name}", group_kind, (("Droplet Scale", 1.0),))


def _create_managed_water_glass_foam_base(
    name: str,
    *,
    glass_color: tuple[float, float, float, float],
    glass_roughness: float,
    foam_color: tuple[float, float, float, float],
    foam_roughness: float,
):
    mat = bpy.data.materials.new(name)
    mat[KEY_MANAGED_NG] = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    glass = nt.nodes.new("ShaderNodeBsdfGlass")
    glass.inputs["Color"].default_value = glass_color
    glass.inputs["Roughness"].default_value = float(glass_roughness)
    glass.inputs["IOR"].default_value = 1.333
    foam = nt.nodes.new("ShaderNodeBsdfPrincipled")
    foam.inputs["Base Color"].default_value = foam_color
    foam.inputs["Roughness"].default_value = float(foam_roughness)
    return mat, nt, out, glass, foam


def _make_droplet_mat(name: str, froth_mix: float = 0.15, roughness: float = 0.012):
    """Create or reuse a refractive water-droplet shader with shadow-ray transparency bypass."""
    existing = bpy.data.materials.get(name)
    if existing is not None and existing.get(KEY_MANAGED_NG):
        for nd in existing.node_tree.nodes:
            if nd.type == "BSDF_GLASS":
                nd.inputs["Roughness"].default_value = float(roughness)
            elif nd.type == "MIX_SHADER" and not nd.inputs["Fac"].is_linked:
                nd.inputs["Fac"].default_value = float(froth_mix)
        return existing

    mat, nt, out, glass, foam = _create_managed_water_glass_foam_base(
        name,
        glass_color=(0.96, 0.99, 1.0, 1.0),
        glass_roughness=roughness,
        foam_color=(0.97, 0.99, 1.0, 1.0),
        foam_roughness=0.22,
    )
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
    mat, nt, out, glass, foam = _create_managed_water_glass_foam_base(
        name,
        glass_color=(0.95, 0.99, 1.0, 1.0),
        glass_roughness=0.015,
        foam_color=(0.96, 0.99, 1.0, 1.0),
        foam_roughness=0.22,
    )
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
