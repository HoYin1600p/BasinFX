"""Non-destructive Cycles material/water splicing, open-sheet normal checks, and tiling helpers."""

from __future__ import annotations

import logging

import bpy

from . import _rig_ownership as own_mod
from ._receiver_splicing import (
    _isolate_object_slot_copy,
    _plan_receiver_assignments,
    _resolve_slot_original_material,
    _restore_single_slot_copy,
    apply_receiver_splices,
    rollback_receiver_splice_journal,
)
from ._splice_graph import (
    _SPLICE_ABSORB_ONLY_PROP,
    _SPLICE_NG_KIND,
    _build_camera_cap_and_diffuse_clamp,
    _build_contrast_power,
    _build_diffuse_clamp,
    _find_water_normal_bsdfs,
    _is_fade_active,
    build_caustic_splice_node_group,
    build_offshore_fade_mask,
    build_spliced_water_material,
    resolve_canonical_water_source_material,
)
from ._water_normals import (
    ensure_open_water_upward_normals,
    iter_collection_mesh_objects,
    resolve_domain_center_and_z,
)

_log = logging.getLogger(__name__)

_BSDF_TYPES = (
    "BSDF_PRINCIPLED",
    "BSDF_DIFFUSE",
    "BSDF_TRANSLUCENT",
    "BSDF_GLOSSY",
    "BSDF_ANISOTROPIC",
    "BSDF_VELVET",
    "BSDF_SHEEN",
)
_SPLICE_NODE_PROP = "hoy_water_caustic_splice"
_SPLICE_ORIG_LINKED_PROP = "hoy_orig_was_linked"
_SPLICE_ORIG_RGBA_PROP = "hoy_orig_rgba"
_MANAGED_TAG_PREFIXES = ("hoy_water_",)

__all__ = [
    "_SPLICE_ABSORB_ONLY_PROP",
    "_SPLICE_NG_KIND",
    "_build_camera_cap_and_diffuse_clamp",
    "_build_contrast_power",
    "_build_diffuse_clamp",
    "_find_existing_splice_upstream",
    "_find_water_normal_bsdfs",
    "_get_cycles_output_node",
    "_is_fade_active",
    "_is_splice_group_node",
    "_isolate_object_slot_copy",
    "_mat_used_outside_objects",
    "_plan_receiver_assignments",
    "_resolve_slot_original_material",
    "_restore_single_slot_copy",
    "_strip_managed_tags",
    "apply_receiver_splices",
    "build_caustic_splice_node_group",
    "build_offshore_fade_mask",
    "build_spliced_water_material",
    "ensure_open_water_upward_normals",
    "find_active_surface_bsdf_targets",
    "iter_collection_mesh_objects",
    "resolve_canonical_water_source_material",
    "resolve_domain_center_and_z",
    "rollback_receiver_splice_journal",
    "splice_caustics_into_material",
    "unsplice_caustics_from_material",
]


def _strip_managed_tags(id_block) -> None:
    if id_block is None:
        return
    try:
        keys = [k for k in list(id_block.keys()) if any(str(k).startswith(p) for p in _MANAGED_TAG_PREFIXES)]
        for k in keys:
            del id_block[k]
    except (ReferenceError, AttributeError, TypeError) as exc:
        _log.debug("Failed stripping managed tags: %s", exc)


def _get_cycles_output_node(nt):
    if nt is None:
        return None
    getter = getattr(nt, "get_output_node", None)
    if callable(getter):
        try:
            out = getter("CYCLES")
            if out is not None:
                return out
        except Exception as exc:  # noqa: BLE001
            _log.debug("get_output_node('CYCLES') failed: %s", exc)
    out = next(
        (n for n in nt.nodes if getattr(n, "type", "") == "OUTPUT_MATERIAL" and getattr(n, "is_active_output", False)),
        None,
    )
    if out is not None:
        return out
    return next((n for n in nt.nodes if getattr(n, "type", "") == "OUTPUT_MATERIAL"), None)


def _is_splice_group_node(node, *, rig_id: str | None = None) -> bool:
    if node is None or getattr(node, "type", "") != "GROUP":
        return False
    if not bool(node.get(_SPLICE_NODE_PROP)):
        return False
    return not (rig_id is not None and str(node.get(own_mod.KEY_WATER_RIG_ID, "")) != str(rig_id))


def _bsdf_color_socket_name(node) -> str | None:
    ntype = getattr(node, "type", "")
    if ntype == "BSDF_PRINCIPLED":
        return "Base Color" if "Base Color" in node.inputs else None
    if ntype in _BSDF_TYPES:
        return "Color" if "Color" in node.inputs else None
    return None


def _active_upstream_links(node):
    """Yield active (non-muted) incoming links across node inputs."""
    for inp in getattr(node, "inputs", ()):
        for lk in getattr(inp, "links", ()):
            if not getattr(lk, "is_muted", False) and getattr(lk, "is_valid", True) is not False:
                yield lk


def find_active_surface_bsdf_targets(nt) -> list[tuple[object, object]]:
    """Return top-level (bsdf_node, color_socket) pairs reachable from Cycles Surface output."""
    out = _get_cycles_output_node(nt)
    if out is None or out.inputs.get("Surface") is None:
        return []

    visited: set = set()
    targets: list[tuple[object, object]] = []
    seen_targets: set = set()
    stack = [
        lk.from_node
        for lk in out.inputs["Surface"].links
        if lk.from_node is not None
        and not getattr(lk, "is_muted", False)
        and getattr(lk, "is_valid", True) is not False
    ]

    while stack:
        node = stack.pop()
        if node in visited:
            continue
        visited.add(node)

        sock_name = _bsdf_color_socket_name(node)
        if sock_name is not None:
            key = (node, sock_name)
            if key not in seen_targets:
                seen_targets.add(key)
                targets.append((node, node.inputs[sock_name]))
            continue

        if getattr(node, "type", "") == "GROUP":
            continue
        if getattr(node, "type", "") == "REROUTE":
            inp = node.inputs[0] if node.inputs else None
            if inp is not None:
                stack.extend(
                    lk.from_node
                    for lk in inp.links
                    if lk.from_node not in visited
                    and not getattr(lk, "is_muted", False)
                    and getattr(lk, "is_valid", True) is not False
                )
            continue

        stack.extend(
            lk.from_node
            for lk in _active_upstream_links(node)
            if lk.from_node is not None and lk.from_node not in visited
        )

    return targets


def _find_existing_splice_upstream(sock, rig_id: str):
    """Walk the upstream chain of a BSDF color socket to find an existing splice for rig_id."""
    visited: set = set()
    stack = [sock]
    while stack:
        cur_sock = stack.pop()
        for lk in getattr(cur_sock, "links", ()):
            if getattr(lk, "is_muted", False):
                continue
            fn = lk.from_node
            if fn is None or fn in visited:
                continue
            visited.add(fn)
            if _is_splice_group_node(fn, rig_id=rig_id):
                return fn
            if getattr(fn, "type", "") == "REROUTE" and fn.inputs:
                stack.append(fn.inputs[0])
            elif _is_splice_group_node(fn):
                bc = fn.inputs.get("Base Color")
                if bc is not None:
                    stack.append(bc)
    return None


def _rollback_splice_actions(mat, nt, undo_actions: list[tuple], prev_meta: tuple) -> None:
    prev_mat_rig_id, prev_mat_owner, had_mat_rig_id, had_mat_owner = prev_meta
    for action in reversed(undo_actions):
        try:
            if action[0] == "insert":
                _kind, grp, color_sock, prev_from_sock, prev_rgba = action
                if prev_from_sock is not None:
                    nt.links.new(prev_from_sock, color_sock)
                else:
                    for lk in list(color_sock.links):
                        if lk.from_node == grp:
                            nt.links.remove(lk)
                    try:
                        color_sock.default_value = prev_rgba
                    except (TypeError, ValueError) as exc:
                        _log.debug("Failed restoring default_value during splice rollback: %s", exc)
                nt.nodes.remove(grp)
            elif action[0] == "update":
                _kind, existing_grp, prev_ng, prev_owner, had_owner = action
                existing_grp.node_tree = prev_ng
                if had_owner:
                    existing_grp[own_mod.KEY_WATER_OWNER_OBJ] = prev_owner
                elif own_mod.KEY_WATER_OWNER_OBJ in existing_grp:
                    del existing_grp[own_mod.KEY_WATER_OWNER_OBJ]
        except Exception as exc:  # noqa: BLE001
            _log.debug("Failed rolling back splice action on material '%s': %s", mat.name, exc)
    if had_mat_rig_id:
        mat[own_mod.KEY_MAT_SPLICE_RIG_ID] = prev_mat_rig_id
    elif own_mod.KEY_MAT_SPLICE_RIG_ID in mat:
        del mat[own_mod.KEY_MAT_SPLICE_RIG_ID]
    if had_mat_owner:
        mat[own_mod.KEY_MAT_SPLICE_OWNER] = prev_mat_owner
    elif own_mod.KEY_MAT_SPLICE_OWNER in mat:
        del mat[own_mod.KEY_MAT_SPLICE_OWNER]


def splice_caustics_into_material(
    mat,
    splice_ng,
    *,
    rig_id: str,
    owner_obj,
) -> tuple[bool, list[str]]:
    """Non-destructively splice splice_ng into all active reachable BSDF color inputs of mat."""
    if mat is None:
        return False, []
    if getattr(mat, "library", None) is not None:
        return False, [f"Skipped library-linked material '{mat.name}'."]
    nt = getattr(mat, "node_tree", None)
    if nt is None:
        return False, [f"Skipped non-node material '{mat.name}'."]

    targets = find_active_surface_bsdf_targets(nt)
    if not targets:
        return False, [
            f"Skipped material '{mat.name}': no reachable top-level BSDF on Cycles Surface output."
        ]

    prev_meta = (
        mat.get(own_mod.KEY_MAT_SPLICE_RIG_ID),
        mat.get(own_mod.KEY_MAT_SPLICE_OWNER),
        own_mod.KEY_MAT_SPLICE_RIG_ID in mat,
        own_mod.KEY_MAT_SPLICE_OWNER in mat,
    )
    undo_actions: list[tuple] = []
    modified = False
    try:
        for bsdf_node, color_sock in targets:
            existing_grp = _find_existing_splice_upstream(color_sock, str(rig_id))
            if existing_grp is not None:
                undo_actions.append((
                    "update",
                    existing_grp,
                    existing_grp.node_tree,
                    existing_grp.get(own_mod.KEY_WATER_OWNER_OBJ),
                    own_mod.KEY_WATER_OWNER_OBJ in existing_grp,
                ))
                existing_grp.node_tree = splice_ng
                existing_grp[own_mod.KEY_WATER_OWNER_OBJ] = owner_obj
                modified = True
                continue

            orig_links = [
                lk for lk in list(color_sock.links)
                if not getattr(lk, "is_muted", False) and getattr(lk, "is_valid", True) is not False
            ]
            prev_from_sock = orig_links[0].from_socket if orig_links else None
            prev_rgba = tuple(float(c) for c in color_sock.default_value)

            grp = nt.nodes.new("ShaderNodeGroup")
            undo_actions.append(("insert", grp, color_sock, prev_from_sock, prev_rgba))
            grp.name = f"HoY_CausticSplice_{str(rig_id)[:8]}"
            grp.node_tree = splice_ng
            grp[_SPLICE_NODE_PROP] = True
            grp[own_mod.KEY_WATER_RIG_ID] = str(rig_id)
            grp[own_mod.KEY_WATER_OWNER_OBJ] = owner_obj
            loc = getattr(bsdf_node, "location", (0.0, 0.0))
            grp.location = (loc[0] - 240.0, loc[1])

            if prev_from_sock is not None:
                grp[_SPLICE_ORIG_LINKED_PROP] = True
                nt.links.new(prev_from_sock, grp.inputs["Base Color"])
            else:
                grp[_SPLICE_ORIG_LINKED_PROP] = False
                grp[_SPLICE_ORIG_RGBA_PROP] = list(prev_rgba)
                grp.inputs["Base Color"].default_value = prev_rgba

            nt.links.new(grp.outputs["Color"], color_sock)
            modified = True

        if modified:
            mat[own_mod.KEY_MAT_SPLICE_RIG_ID] = str(rig_id)
            mat[own_mod.KEY_MAT_SPLICE_OWNER] = owner_obj
    except Exception:
        _rollback_splice_actions(mat, nt, undo_actions, prev_meta)
        raise
    return modified, []


def _restore_unsplice_group(mat, nt, grp, warnings: list[str]) -> None:
    in_bc = grp.inputs.get("Base Color")
    out_col = grp.outputs.get("Color")
    downstream = (
        [lk.to_socket for lk in list(out_col.links) if getattr(lk, "is_valid", True) is not False]
        if out_col is not None
        else []
    )
    in_links = (
        [
            lk for lk in list(in_bc.links)
            if not getattr(lk, "is_muted", False) and getattr(lk, "is_valid", True) is not False
        ]
        if in_bc is not None
        else []
    )
    if in_links:
        src_sock = in_links[0].from_socket
        for to_sock in downstream:
            nt.links.new(src_sock, to_sock)
    else:
        cur_rgba = (
            tuple(float(c) for c in in_bc.default_value)
            if in_bc is not None
            else tuple(float(c) for c in grp.get(_SPLICE_ORIG_RGBA_PROP, (0.8, 0.8, 0.8, 1.0)))
        )
        for to_sock in downstream:
            try:
                to_sock.default_value = cur_rgba
            except (TypeError, ValueError) as exc:
                _log.debug("Failed restoring socket default_value during unsplice: %s", exc)
        if bool(grp.get(_SPLICE_ORIG_LINKED_PROP, False)):
            warnings.append(
                f"Material '{mat.name}' splice group '{grp.name}' had its Base Color input "
                "manually disconnected; removed splice without restoring stale link."
            )
    nt.nodes.remove(grp)


def unsplice_caustics_from_material(
    mat,
    *,
    rig_id: str | None = None,
    owner_obj=None,
    check_owner: bool = True,
) -> tuple[bool, list[str]]:
    """Remove managed caustic splice groups from mat, restoring from current Base Color input."""
    warnings: list[str] = []
    if mat is None or getattr(mat, "library", None) is not None:
        return False, warnings
    nt = getattr(mat, "node_tree", None)
    if nt is None:
        return False, warnings

    if rig_id is not None and check_owner:
        mat_owner = mat.get(own_mod.KEY_MAT_SPLICE_OWNER)
        if owner_obj is not None and mat_owner is not None and mat_owner is not owner_obj:
            return False, warnings

    groups_to_remove = []
    for node in list(nt.nodes):
        if not _is_splice_group_node(node, rig_id=rig_id):
            continue
        if check_owner and owner_obj is not None:
            nd_owner = node.get(own_mod.KEY_WATER_OWNER_OBJ)
            if nd_owner is not None and nd_owner is not owner_obj:
                continue
        groups_to_remove.append(node)

    if not groups_to_remove:
        if (
            rig_id is not None
            and str(mat.get(own_mod.KEY_MAT_SPLICE_RIG_ID, "")) == str(rig_id)
            and (
                not check_owner
                or owner_obj is None
                or mat.get(own_mod.KEY_MAT_SPLICE_OWNER) in (None, owner_obj)
            )
        ):
            own_mod._del_keys(mat, (own_mod.KEY_MAT_SPLICE_RIG_ID, own_mod.KEY_MAT_SPLICE_OWNER))
        return False, warnings

    for grp in groups_to_remove:
        _restore_unsplice_group(mat, nt, grp, warnings)

    if (
        (rig_id is None or str(mat.get(own_mod.KEY_MAT_SPLICE_RIG_ID, "")) == str(rig_id))
        and not any(_is_splice_group_node(n, rig_id=rig_id) for n in nt.nodes)
    ):
        own_mod._del_keys(mat, (own_mod.KEY_MAT_SPLICE_RIG_ID, own_mod.KEY_MAT_SPLICE_OWNER))
    return True, warnings


def _mat_used_outside_objects(mat, allowed_objs: set) -> bool:
    for obj in bpy.data.objects:
        if obj in allowed_objs or not own_mod.is_obj_live(obj):
            continue
        if any(slot.material is mat for slot in getattr(obj, "material_slots", ())):
            return True
    return False
