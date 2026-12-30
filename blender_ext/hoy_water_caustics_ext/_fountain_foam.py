"""Impact whitewater foam shader splice, per-object material isolation, and re-hook helpers."""

from __future__ import annotations

import json
import logging

import bpy

from ._fountain_common import (
    KEY_FOAM_COPIED_MAT,
    KEY_FOAM_MAT_OWNER_UID,
    KEY_FOAM_ORIG_MAT,
    KEY_FOAM_PARAMS_JSON,
    KEY_FOAM_SLOT_IDX,
    KEY_FOAM_SLOT_LINK,
    KEY_FOAM_SLOT_WAS_EMPTY,
    KEY_FOAM_SPLICED_MAT,
    KEY_IMPACT_FOAM_NG,
    KEY_IMPACT_FOAM_NODE,
    KEY_MANAGED_NG,
    KEY_WATER_FOUNTAIN_UID,
    _ensure_frame_driver,
    _find_managed_impact_ripples,
    _resolve_water_uid,
)

_log = logging.getLogger(__name__)


def _is_impact_foam_group_node(nd) -> bool:
    if nd.type != "GROUP" or nd.node_tree is None:
        return False
    return bool(nd.node_tree.get(KEY_IMPACT_FOAM_NG))


def _bypass_and_remove_group_node(nt, nd) -> None:
    base_sock = nd.inputs["Base Shader"].links[0].from_socket if nd.inputs["Base Shader"].is_linked else None
    if base_sock is not None:
        for lk in list(nd.outputs["Shader"].links):
            nt.links.new(base_sock, lk.to_socket)
    nt.nodes.remove(nd)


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
        _bypass_and_remove_group_node(nt, nd)
        removed = True
    return removed


def _mat_used_by_other_objects(mat, self_obj) -> bool:
    for obj in bpy.data.objects:
        if obj is self_obj:
            continue
        if any(slot.material is mat for slot in getattr(obj, "material_slots", ())):
            return True
    return False


def _mat_spliced_by_other_water(mat, self_obj) -> bool:
    return any(obj is not self_obj and obj.get(KEY_FOAM_SPLICED_MAT) is mat for obj in bpy.data.objects)


def _foam_params_json(
    ramp_min: float,
    ramp_max: float,
    peak_opacity: float,
    noise_scale: float,
    drift_speed: float,
    foam_color: tuple[float, float, float],
    foam_roughness: float,
) -> str:
    return json.dumps(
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


def _select_foam_target_slot(water_obj, target_slot_idx: int | None):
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
                return i, s.material
    return slot_idx, mat


def _isolate_shared_foam_mat(water_obj, slot_idx: int, mat):
    slot = water_obj.material_slots[slot_idx]
    if not (water_obj.get(KEY_FOAM_COPIED_MAT) is mat and KEY_FOAM_ORIG_MAT in water_obj):
        water_obj[KEY_FOAM_ORIG_MAT] = slot.material
        water_obj[KEY_FOAM_SLOT_LINK] = slot.link
        water_obj[KEY_FOAM_SLOT_WAS_EMPTY] = slot.material is None
    water_obj[KEY_FOAM_SLOT_IDX] = slot_idx
    base_name = mat.name[:-11] if mat.name.endswith("_ImpactCopy") else mat.name
    copied = mat.copy()
    copied.name = f"{base_name}_ImpactCopy"
    copied[KEY_MANAGED_NG] = True
    slot.link = "OBJECT"
    slot.material = copied
    water_obj[KEY_FOAM_COPIED_MAT] = copied
    return copied


def _collect_connected_nodes(out_node) -> set:
    connected_nodes: set = set()
    stack = [out_node]
    while stack:
        cur = stack.pop()
        if cur in connected_nodes:
            continue
        connected_nodes.add(cur)
        for inp in cur.inputs:
            for lk in inp.links:
                if lk.from_node not in connected_nodes:
                    stack.append(lk.from_node)
    return connected_nodes


def _ensure_connected_foam_group_node(nt, out_node):
    connected_nodes = _collect_connected_nodes(out_node)
    existing_groups = [nd for nd in list(nt.nodes) if _is_impact_foam_group_node(nd)]
    connected_groups = [nd for nd in existing_groups if nd in connected_nodes]
    for nd in existing_groups:
        if nd not in connected_nodes:
            _bypass_and_remove_group_node(nt, nd)
    if connected_groups:
        for extra in connected_groups[1:]:
            _bypass_and_remove_group_node(nt, extra)
        return connected_groups[0]
    ng = _get_or_build_impact_foam_shader_group()
    orig_sock = out_node.inputs["Surface"].links[0].from_socket
    grp_node = nt.nodes.new("ShaderNodeGroup")
    grp_node.name = KEY_IMPACT_FOAM_NODE
    grp_node.node_tree = ng
    nt.links.new(orig_sock, grp_node.inputs["Base Shader"])
    nt.links.new(grp_node.outputs["Shader"], out_node.inputs["Surface"])
    return grp_node


def _restore_slot_material(water_obj, idx: int, copied_mat, orig_mat, orig_link: str, was_empty: bool) -> None:
    if copied_mat is None or not (0 <= idx < len(water_obj.material_slots)):
        return
    slot = water_obj.material_slots[idx]
    if slot.material is not copied_mat:
        return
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


def _clear_foam_slot_props(water_obj, copied_mat) -> None:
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
        except ReferenceError as exc:
            _log.debug("Cleanup skipped already-freed copied foam material: %s", exc)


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
    params_payload = _foam_params_json(
        ramp_min, ramp_max, peak_opacity, noise_scale, drift_speed, foam_color, foam_roughness
    )
    # Persist params before ANY recoverable early return so later caustic rig apply can re-hook cleanly.
    water_obj[KEY_FOAM_PARAMS_JSON] = params_payload
    no_mat_msg = (
        f"Water '{water_obj.name}' has no node-based material; saved foam settings "
        "(apply the water caustic rig or re-run the impact contact rig after assigning a material)."
    )

    slot_idx, mat = _select_foam_target_slot(water_obj, target_slot_idx)
    if mat is None or mat.node_tree is None:
        return False, no_mat_msg

    # If switching to a different slot while another slot holds our _ImpactCopy, restore the old copy first!
    prev_copied = water_obj.get(KEY_FOAM_COPIED_MAT)
    prev_slot_idx = int(water_obj.get(KEY_FOAM_SLOT_IDX, -1)) if KEY_FOAM_SLOT_IDX in water_obj else -1
    if prev_copied is not None and (prev_slot_idx != slot_idx or prev_copied is not mat):
        _restore_isolated_foam_slot(water_obj)
        mat = water_obj.material_slots[slot_idx].material if 0 <= slot_idx < len(water_obj.material_slots) else None
        if mat is None or mat.node_tree is None:
            return False, no_mat_msg

    # Always isolate when shared with another object, even if water_obj inherited KEY_FOAM_COPIED_MAT via Duplicate!
    if _mat_used_by_other_objects(mat, water_obj):
        mat = _isolate_shared_foam_mat(water_obj, slot_idx, mat)

    nt = mat.node_tree
    out = next((nd for nd in nt.nodes if nd.type == "OUTPUT_MATERIAL" and nd.is_active_output), None)
    if out is None:
        out = next((nd for nd in nt.nodes if nd.type == "OUTPUT_MATERIAL"), None)
    if out is None or not out.inputs["Surface"].is_linked:
        return False, f"Material '{mat.name}' output Surface is unlinked; skipped impact foam shader splice."

    grp_node = _ensure_connected_foam_group_node(nt, out)
    grp_node.inputs["Ramp Min"].default_value = float(ramp_min)
    grp_node.inputs["Ramp Max"].default_value = float(ramp_max)
    grp_node.inputs["Peak Opacity"].default_value = float(peak_opacity)
    grp_node.inputs["Noise Scale"].default_value = float(noise_scale)
    grp_node.inputs["Foam Color"].default_value = (float(foam_color[0]), float(foam_color[1]), float(foam_color[2]), 1.0)
    grp_node.inputs["Foam Roughness"].default_value = float(foam_roughness)
    _ensure_frame_driver(scene, grp_node.inputs["Noise W"], "default_value", -1, f"{float(drift_speed):.6f} * (f - 1.0)")

    mat[KEY_FOAM_MAT_OWNER_UID] = _resolve_water_uid(water_obj)
    water_obj[KEY_FOAM_SPLICED_MAT] = mat
    water_obj[KEY_FOAM_PARAMS_JSON] = params_payload
    return True, None


def _restore_isolated_foam_slot(water_obj) -> None:
    """Restore an OBJECT-linked _ImpactCopy material slot and purge the copy if now unused."""
    copied_mat = water_obj.get(KEY_FOAM_COPIED_MAT)
    _restore_slot_material(
        water_obj,
        int(water_obj.get(KEY_FOAM_SLOT_IDX, 0)),
        copied_mat,
        water_obj.get(KEY_FOAM_ORIG_MAT),
        str(water_obj.get(KEY_FOAM_SLOT_LINK, "DATA")),
        bool(water_obj.get(KEY_FOAM_SLOT_WAS_EMPTY, False)),
    )
    _clear_foam_slot_props(water_obj, copied_mat)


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
    if KEY_FOAM_PARAMS_JSON in water_obj:
        del water_obj[KEY_FOAM_PARAMS_JSON]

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
            _restore_slot_material(
                water_obj,
                int(water_obj.get(KEY_FOAM_SLOT_IDX, 0)),
                copied_mat,
                foam_orig_mat,
                str(foam_orig_link or "DATA"),
                bool(foam_was_empty),
            )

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

    _clear_foam_slot_props(water_obj, copied_mat)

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
