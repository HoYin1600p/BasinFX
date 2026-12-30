"""Non-destructive Cycles material/water splicing, open-sheet normal checks, and tiling helpers."""

from __future__ import annotations

import logging
import math
from collections import deque

import bpy
from mathutils import Vector

from . import _rig_ownership as own_mod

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
_WATER_NORMAL_BSDF_TYPES = (
    "BSDF_PRINCIPLED",
    "BSDF_GLASS",
    "BSDF_REFRACTION",
    "BSDF_GLOSSY",
    "BSDF_ANISOTROPIC",
)
_SPLICE_NODE_PROP = "hoy_water_caustic_splice"
_SPLICE_ORIG_LINKED_PROP = "hoy_orig_was_linked"
_SPLICE_ORIG_RGBA_PROP = "hoy_orig_rgba"
_SPLICE_NG_KIND = "caustic_splice"
_SPLICE_ABSORB_ONLY_PROP = "hoy_water_splice_absorb_only"

_MANAGED_TAG_PREFIXES = (
    "hoy_water_",
)


def iter_collection_mesh_objects(collection, *, exclude_objs=()) -> list:
    """Recursively collect live MESH objects from collection via objects and children."""
    if collection is None:
        return []
    exclude_ptrs = set()
    for o in exclude_objs:
        if o is None:
            continue
        try:
            exclude_ptrs.add(o.as_pointer() if hasattr(o, "as_pointer") else id(o))
        except ReferenceError:
            continue

    visited_cols: set[int] = set()
    visited_objs: set[int] = set()
    result: list = []

    def _walk(col) -> None:
        if col is None:
            return
        try:
            c_key = col.as_pointer() if hasattr(col, "as_pointer") else id(col)
        except ReferenceError:
            return
        if c_key in visited_cols:
            return
        visited_cols.add(c_key)

        for obj in list(getattr(col, "objects", ())):
            if obj is None:
                continue
            try:
                o_key = obj.as_pointer() if hasattr(obj, "as_pointer") else id(obj)
            except ReferenceError:
                continue
            if o_key in visited_objs or o_key in exclude_ptrs:
                continue
            visited_objs.add(o_key)
            if not own_mod.is_obj_live(obj):
                continue
            if getattr(obj, "type", None) != "MESH":
                continue
            if obj.get(own_mod.KEY_GOBO_RIG_ID) or obj.get(own_mod.KEY_GOBO_OWNER_OBJ) is not None:
                continue
            result.append(obj)

        for child in list(getattr(col, "children", ())):
            _walk(child)

    _walk(collection)
    return result


def resolve_domain_center_and_z(
    water_obj,
    *,
    center_xy: tuple[float, float] | None = None,
    use_top_z: bool = False,
    depsgraph=None,
) -> tuple[float, float, float]:
    """Resolve world (cx, cy, z_water), optionally overriding (cx, cy) via vertical ray cast."""
    from . import shader_nodes as sn

    if center_xy is None:
        return sn._world_domain_center_and_z(water_obj, use_top_z=use_top_z)

    cx = float(center_xy[0])
    cy = float(center_xy[1])
    if not (math.isfinite(cx) and math.isfinite(cy)):
        raise ValueError(f"center_xy must contain finite floats, got {center_xy!r}.")

    _fallback_cx, _fallback_cy, fallback_z = sn._world_domain_center_and_z(
        water_obj, use_top_z=use_top_z
    )
    if getattr(water_obj, "type", None) != "MESH":
        return cx, cy, fallback_z

    from mathutils.bvhtree import BVHTree

    hidden_mods: list[tuple[object, bool]] = []
    try:
        mods = getattr(water_obj, "modifiers", None)
        if mods is not None:
            for mod in mods:
                ng = getattr(mod, "node_group", None)
                if (
                    getattr(mod, "type", "") == "NODES"
                    and sn._is_managed_or_legacy_gn_group(ng)
                    and getattr(mod, "show_viewport", False)
                ):
                    hidden_mods.append((mod, True))
                    mod.show_viewport = False

        if hidden_mods or depsgraph is None:
            if getattr(bpy.context, "view_layer", None) is not None:
                bpy.context.view_layer.update()
            depsgraph = bpy.context.evaluated_depsgraph_get()
        eval_obj = water_obj.evaluated_get(depsgraph)
        mesh = eval_obj.to_mesh()
        try:
            if mesh is not None and len(mesh.vertices) > 0 and len(mesh.polygons) > 0:
                mw = eval_obj.matrix_world
                world_verts = [mw @ v.co for v in mesh.vertices]
                z_max = max(v.z for v in world_verts)
                polys = [tuple(p.vertices) for p in mesh.polygons]
                bvh = BVHTree.FromPolygons(world_verts, polys)
                hit_loc, _hit_n, _hit_idx, _hit_dist = bvh.ray_cast(
                    Vector((cx, cy, z_max + 10.0)),
                    Vector((0.0, 0.0, -1.0)),
                )
                if hit_loc is not None:
                    return cx, cy, float(hit_loc.z)
        finally:
            eval_obj.to_mesh_clear()
    except Exception as exc:  # noqa: BLE001
        _log.debug(
            "Vertical ray cast failed for '%s': %s",
            getattr(water_obj, "name", ""),
            exc,
        )
    finally:
        for mod, prev_vis in hidden_mods:
            mod.show_viewport = prev_vis
        if hidden_mods and getattr(bpy.context, "view_layer", None) is not None:
            bpy.context.view_layer.update()

    return cx, cy, fallback_z


def ensure_open_water_upward_normals(water_obj, *, fix: bool = False) -> dict:
    """Detect (and optionally flip) inverted open-sheet water components to +Z world normal.

    Uses inverse-transpose of the 3x3 world matrix (NO determinant factor) so mirrored
    objects match Cycles True Normal and gn_ripples.py. Never flips closed manifold components.
    """
    result = {
        "is_open_sheet": False,
        "had_downward_normals": False,
        "flipped_polygons": 0,
        "warning": None,
    }
    if water_obj is None or getattr(water_obj, "type", None) != "MESH":
        return result
    mesh = getattr(water_obj, "data", None)
    if mesh is None or len(mesh.polygons) == 0:
        return result

    mw_3 = water_obj.matrix_world.to_3x3()
    det = float(mw_3.determinant())
    if abs(det) < 1e-12:
        result["warning"] = (
            f"Skipped normal orientation check on '{water_obj.name}' because its world "
            f"transform is singular or near-singular (det={det:.3e})."
        )
        return result

    # CRITICAL: inverse-transpose WITHOUT determinant factor matches Cycles & gn_ripples.py.
    norm_mat = mw_3.inverted_safe().transposed()
    mw = water_obj.matrix_world
    world_verts = [mw @ v.co for v in mesh.vertices]

    # Build edge -> polygon adjacency for edge-connected component partitioning.
    edge_to_polys: dict[tuple[int, int], list[int]] = {}
    poly_edges: list[list[tuple[int, int]]] = []
    poly_world_nz: list[float] = []
    poly_world_area: list[float] = []

    for p in mesh.polygons:
        verts = list(p.vertices)
        n_v = len(verts)
        edges = []
        for i in range(n_v):
            a = verts[i]
            b = verts[(i + 1) % n_v]
            ek = (a, b) if a < b else (b, a)
            edges.append(ek)
            edge_to_polys.setdefault(ek, []).append(p.index)
        poly_edges.append(edges)

        nw = norm_mat @ p.normal
        nlen = nw.length
        nz = float(nw.z / nlen) if nlen > 1e-12 else 0.0
        poly_world_nz.append(nz)

        # World-space polygon area via fan triangulation (exact under non-uniform/negative scale).
        area = 0.0
        if n_v >= 3:
            v0 = world_verts[verts[0]]
            for i in range(1, n_v - 1):
                e1 = world_verts[verts[i]] - v0
                e2 = world_verts[verts[i + 1]] - v0
                area += 0.5 * e1.cross(e2).length
        poly_world_area.append(area)

    num_polys = len(mesh.polygons)
    visited = [False] * num_polys
    components: list[list[int]] = []

    for start in range(num_polys):
        if visited[start]:
            continue
        comp: list[int] = []
        q = deque([start])
        visited[start] = True
        while q:
            idx = q.popleft()
            comp.append(idx)
            for ek in poly_edges[idx]:
                for nb in edge_to_polys[ek]:
                    if not visited[nb]:
                        visited[nb] = True
                        q.append(nb)
        components.append(comp)

    any_open_sheet = False
    polys_to_flip: list[int] = []

    for comp in components:
        comp_edge_counts: dict[tuple[int, int], int] = {}
        for idx in comp:
            for ek in poly_edges[idx]:
                comp_edge_counts[ek] = comp_edge_counts.get(ek, 0) + 1
        # A closed manifold component has exactly 2 incident faces on every edge; NEVER flip it.
        is_closed = bool(comp_edge_counts) and all(cnt == 2 for cnt in comp_edge_counts.values())
        if is_closed:
            continue
        any_open_sheet = True

        up_area = 0.0
        down_area = 0.0
        signed_nz_area = 0.0
        for idx in comp:
            nz = poly_world_nz[idx]
            ar = poly_world_area[idx]
            signed_nz_area += nz * ar
            if nz > 0.25:
                up_area += ar
            elif nz < -0.25:
                down_area += ar

        if down_area > up_area or (up_area == 0.0 and down_area == 0.0 and signed_nz_area < -1e-12):
            polys_to_flip.extend(comp)

    result["is_open_sheet"] = any_open_sheet
    result["had_downward_normals"] = bool(polys_to_flip)

    if not polys_to_flip:
        return result

    if not fix:
        result["warning"] = (
            f"Open water sheet '{water_obj.name}' has {len(polys_to_flip)} polygon(s) in "
            "downward-facing (-Z) component(s); Refraction/Glass BSDF can suffer Total Internal "
            "Reflection (dark water) and GN Spray will emit 0 droplets. Enable "
            "fix_open_sheet_normals or run hoy_water.fix_water_normals."
        )
        return result

    if getattr(mesh, "library", None) is not None:
        result["warning"] = (
            f"Open water sheet '{water_obj.name}' has downward (-Z) normals, but its mesh "
            "is library-linked and cannot be edited in place."
        )
        return result
    if getattr(mesh, "users", 1) > 1:
        result["warning"] = (
            f"Open water sheet '{water_obj.name}' has downward (-Z) normals on a shared mesh "
            f"(users={mesh.users}); make it single-user before flipping normals."
        )
        return result
    if getattr(water_obj, "mode", "OBJECT") == "EDIT" or getattr(mesh, "is_editmode", False):
        result["warning"] = (
            f"Open water sheet '{water_obj.name}' has downward (-Z) normals, but is currently "
            "in Edit Mode; exit Edit Mode before auto-flipping normals."
        )
        return result

    for idx in polys_to_flip:
        mesh.polygons[idx].flip()
    mesh.update()
    result["flipped_polygons"] = len(polys_to_flip)
    return result


def build_offshore_fade_mask(
    nt,
    px_sock,
    py_sock,
    cx: float,
    cy: float,
    start_m: float,
    end_m: float,
    *,
    location=(0, 0),
):
    """Return float socket fading smoothly from 1.0 (<= start_m) to 0.0 (>= end_m)."""
    from . import shader_nodes as sn

    x0, y0 = location
    dx = sn._new_math(nt, "SUBTRACT", location=(x0, y0 + 60))
    dx.inputs[1].default_value = float(cx)
    nt.links.new(px_sock, dx.inputs[0])

    dy = sn._new_math(nt, "SUBTRACT", location=(x0, y0 - 60))
    dy.inputs[1].default_value = float(cy)
    nt.links.new(py_sock, dy.inputs[0])

    dx2 = sn._new_math(nt, "MULTIPLY", location=(x0 + 160, y0 + 60))
    nt.links.new(dx.outputs["Value"], dx2.inputs[0])
    nt.links.new(dx.outputs["Value"], dx2.inputs[1])

    dy2 = sn._new_math(nt, "MULTIPLY", location=(x0 + 160, y0 - 60))
    nt.links.new(dy.outputs["Value"], dy2.inputs[0])
    nt.links.new(dy.outputs["Value"], dy2.inputs[1])

    r2 = sn._new_math(nt, "ADD", location=(x0 + 320, y0))
    nt.links.new(dx2.outputs["Value"], r2.inputs[0])
    nt.links.new(dy2.outputs["Value"], r2.inputs[1])

    r = sn._new_math(nt, "SQRT", location=(x0 + 480, y0))
    nt.links.new(r2.outputs["Value"], r.inputs[0])

    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.interpolation_type = "SMOOTHSTEP"
    mr.clamp = True
    mr.location = (x0 + 640, y0)
    mr.inputs["From Min"].default_value = float(start_m)
    mr.inputs["From Max"].default_value = float(end_m)
    mr.inputs["To Min"].default_value = 1.0
    mr.inputs["To Max"].default_value = 0.0
    nt.links.new(r.outputs["Value"], mr.inputs["Value"])
    return mr.outputs["Result"]


def _is_fade_active(start_m: float, end_m: float) -> bool:
    return float(end_m) > 0.0 and float(end_m) > float(start_m)


def _strip_managed_tags(id_block) -> None:
    if id_block is None:
        return
    try:
        keys = [k for k in list(id_block.keys()) if any(str(k).startswith(p) for p in _MANAGED_TAG_PREFIXES)]
        for k in keys:
            del id_block[k]
    except (ReferenceError, AttributeError, TypeError):
        pass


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
            if getattr(lk, "is_muted", False):
                continue
            if getattr(lk, "is_valid", True) is False:
                continue
            yield lk


def find_active_surface_bsdf_targets(nt) -> list[tuple[object, object]]:
    """Return top-level (bsdf_node, color_socket) pairs reachable from Cycles Surface output.

    Respects reroutes and skips muted links; never descends into user node groups.
    """
    out = _get_cycles_output_node(nt)
    if out is None:
        return []
    surf = out.inputs.get("Surface")
    if surf is None:
        return []

    visited: set = set()
    targets: list[tuple[object, object]] = []
    seen_targets: set = set()
    stack: list = []
    for lk in surf.links:
        if getattr(lk, "is_muted", False) or getattr(lk, "is_valid", True) is False:
            continue
        if lk.from_node is not None:
            stack.append(lk.from_node)

    while stack:
        node = stack.pop()
        if node in visited:
            continue
        visited.add(node)

        sock_name = _bsdf_color_socket_name(node)
        if sock_name is not None:
            sock = node.inputs[sock_name]
            key = (node, sock_name)
            if key not in seen_targets:
                seen_targets.add(key)
                targets.append((node, sock))
            # Continue upstream through non-color BSDF? Usually BSDFs are terminal shaders.
            continue

        # Never dive into or mutate shared user node groups.
        if getattr(node, "type", "") == "GROUP":
            continue

        # Follow reroutes, Mix Shaders, Add Shaders, etc.
        if getattr(node, "type", "") == "REROUTE":
            inp = node.inputs[0] if node.inputs else None
            if inp is not None:
                for lk in inp.links:
                    if (
                        not getattr(lk, "is_muted", False)
                        and getattr(lk, "is_valid", True) is not False
                        and lk.from_node not in visited
                    ):
                        stack.append(lk.from_node)
            continue

        for lk in _active_upstream_links(node):
            if lk.from_node is not None and lk.from_node not in visited:
                stack.append(lk.from_node)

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
            # Traverse through reroutes or other rigs' splice groups.
            if getattr(fn, "type", "") == "REROUTE":
                if fn.inputs:
                    stack.append(fn.inputs[0])
            elif _is_splice_group_node(fn):
                bc = fn.inputs.get("Base Color")
                if bc is not None:
                    stack.append(bc)
    return None


def _build_camera_cap_and_diffuse_clamp(nt, rgb_sock, peak_node, *, location=(0, 0)):
    """Apply camera peak cap (>= 1.0 when > 0) returning capped RGB sock."""
    from . import shader_nodes as sn

    x0, y0 = location
    cap_on = sn._new_math(nt, "GREATER_THAN", location=(x0, y0 + 180))
    cap_on.inputs[1].default_value = 0.0
    nt.links.new(peak_node.outputs[0], cap_on.inputs[0])

    # Clamp positive caps up to 1.0 so dry/neutral multipliers are never darkened.
    eff_peak = sn._new_math(nt, "MAXIMUM", location=(x0, y0 + 80))
    eff_peak.inputs[1].default_value = 1.0
    nt.links.new(peak_node.outputs[0], eff_peak.inputs[0])

    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (x0 + 160, y0)
    nt.links.new(rgb_sock, sep.inputs["Vector"])

    min_r = sn._new_math(nt, "MINIMUM", location=(x0 + 320, y0 + 80))
    min_g = sn._new_math(nt, "MINIMUM", location=(x0 + 320, y0))
    min_b = sn._new_math(nt, "MINIMUM", location=(x0 + 320, y0 - 80))
    nt.links.new(sep.outputs["X"], min_r.inputs[0])
    nt.links.new(eff_peak.outputs["Value"], min_r.inputs[1])
    nt.links.new(sep.outputs["Y"], min_g.inputs[0])
    nt.links.new(eff_peak.outputs["Value"], min_g.inputs[1])
    nt.links.new(sep.outputs["Z"], min_b.inputs[0])
    nt.links.new(eff_peak.outputs["Value"], min_b.inputs[1])

    comb_cap = nt.nodes.new("ShaderNodeCombineXYZ")
    comb_cap.location = (x0 + 480, y0)
    nt.links.new(min_r.outputs["Value"], comb_cap.inputs["X"])
    nt.links.new(min_g.outputs["Value"], comb_cap.inputs["Y"])
    nt.links.new(min_b.outputs["Value"], comb_cap.inputs["Z"])

    mix_cap = sn._new_mix_rgba(nt, location=(x0 + 640, y0 + 60), clamp_factor=True)
    mix_cap.clamp_result = False
    nt.links.new(cap_on.outputs["Value"], sn._sock_by_name_type(mix_cap.inputs, "Factor", "VALUE"))
    nt.links.new(rgb_sock, sn._sock_by_name_type(mix_cap.inputs, "A", "RGBA"))
    nt.links.new(comb_cap.outputs["Vector"], sn._sock_by_name_type(mix_cap.inputs, "B", "RGBA"))
    return sn._sock_by_name_type(mix_cap.outputs, "Result", "RGBA")


def _build_diffuse_clamp(nt, rgb_sock, *, location=(0, 0)):
    """Clamp RGB channels <= 1.0 when LightPath Is Diffuse Ray > 0."""
    from . import shader_nodes as sn

    x0, y0 = location
    lp = nt.nodes.new("ShaderNodeLightPath")
    lp.location = (x0, y0 + 160)

    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (x0, y0)
    nt.links.new(rgb_sock, sep.inputs["Vector"])

    cl_r = sn._new_math(nt, "MINIMUM", location=(x0 + 160, y0 + 60))
    cl_r.inputs[1].default_value = 1.0
    nt.links.new(sep.outputs["X"], cl_r.inputs[0])
    cl_g = sn._new_math(nt, "MINIMUM", location=(x0 + 160, y0 - 20))
    cl_g.inputs[1].default_value = 1.0
    nt.links.new(sep.outputs["Y"], cl_g.inputs[0])
    cl_b = sn._new_math(nt, "MINIMUM", location=(x0 + 160, y0 - 100))
    cl_b.inputs[1].default_value = 1.0
    nt.links.new(sep.outputs["Z"], cl_b.inputs[0])

    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    comb.location = (x0 + 320, y0 - 20)
    nt.links.new(cl_r.outputs["Value"], comb.inputs["X"])
    nt.links.new(cl_g.outputs["Value"], comb.inputs["Y"])
    nt.links.new(cl_b.outputs["Value"], comb.inputs["Z"])

    mix_diff = sn._new_mix_rgba(nt, location=(x0 + 480, y0 + 60), clamp_factor=True)
    mix_diff.clamp_result = False
    nt.links.new(lp.outputs["Is Diffuse Ray"], sn._sock_by_name_type(mix_diff.inputs, "Factor", "VALUE"))
    nt.links.new(rgb_sock, sn._sock_by_name_type(mix_diff.inputs, "A", "RGBA"))
    nt.links.new(comb.outputs["Vector"], sn._sock_by_name_type(mix_diff.inputs, "B", "RGBA"))
    return sn._sock_by_name_type(mix_diff.outputs, "Result", "RGBA")


def _build_contrast_power(nt, rgb_sock, contrast_node, *, location=(0, 0)):
    """Compute per-channel max(C, 0)^gamma without clipping HDR peaks."""
    from . import shader_nodes as sn

    x0, y0 = location
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (x0, y0)
    nt.links.new(rgb_sock, sep.inputs["Vector"])

    outs = []
    for idx, ch in enumerate(("X", "Y", "Z")):
        yy = y0 + (1 - idx) * 100
        mx = sn._new_math(nt, "MAXIMUM", location=(x0 + 160, yy))
        mx.inputs[1].default_value = 0.0
        nt.links.new(sep.outputs[ch], mx.inputs[0])
        pw = sn._new_math(nt, "POWER", location=(x0 + 320, yy))
        nt.links.new(mx.outputs["Value"], pw.inputs[0])
        nt.links.new(contrast_node.outputs[0], pw.inputs[1])
        outs.append(pw.outputs["Value"])

    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    comb.location = (x0 + 480, y0)
    nt.links.new(outs[0], comb.inputs["X"])
    nt.links.new(outs[1], comb.inputs["Y"])
    nt.links.new(outs[2], comb.inputs["Z"])
    return comb.outputs["Vector"]


def _get_or_create_splice_node_group(group_name: str, rig_id: str, owner_obj, *, force_new: bool = False):
    existing = None if force_new else bpy.data.node_groups.get(group_name)
    if (
        existing is not None
        and getattr(existing, "type", "") == "SHADER"
        and bool(existing.get("hoy_water_managed_ng"))
        and existing.get("hoy_water_group_kind") == _SPLICE_NG_KIND
        and str(existing.get(own_mod.KEY_WATER_RIG_ID, "")) == str(rig_id)
        and existing.get("hoy_water_owner_obj") in (None, owner_obj)
    ):
        ng = existing
    else:
        ng = bpy.data.node_groups.new(group_name, "ShaderNodeTree")
    ng["hoy_water_managed_ng"] = True
    ng["hoy_water_group_kind"] = _SPLICE_NG_KIND
    ng[own_mod.KEY_WATER_RIG_ID] = str(rig_id)
    ng["hoy_water_owner_obj"] = owner_obj
    return ng


def _ensure_splice_interface(ng) -> None:
    has_in = False
    has_out = False
    for item in ng.interface.items_tree:
        if getattr(item, "item_type", None) != "SOCKET":
            continue
        if item.in_out == "INPUT" and item.name == "Base Color":
            has_in = True
        elif item.in_out == "OUTPUT" and item.name == "Color":
            has_out = True
    if not has_in:
        s_in = ng.interface.new_socket("Base Color", in_out="INPUT", socket_type="NodeSocketColor")
        s_in.default_value = (0.8, 0.8, 0.8, 1.0)
    if not has_out:
        ng.interface.new_socket("Color", in_out="OUTPUT", socket_type="NodeSocketColor")


def build_caustic_splice_node_group(
    group_name: str,
    *,
    rig_id: str,
    owner_obj,
    caustics_img,
    secondary_caustics_img=None,
    cx: float,
    cy: float,
    z_water: float,
    domain_size_m: float,
    depth_m: float,
    mode: str,
    sun_dir_unit: Vector,
    secondary_sun_dir_unit: Vector | None = None,
    ior: float,
    secondary_ior: float | None = None,
    start_frame: int,
    num_frames: int,
    is_loop: bool,
    bathymetry_used: bool,
    projection_mode: str,
    caustic_strength: float,
    caustic_golden_mix: float = 0.0,
    caustic_contrast: float = 1.0,
    caustic_camera_max_peak: float = 0.0,
    absorption_rgb: tuple[float, float, float] = (0.22, 0.055, 0.035),
    absorption_density: float = 1.0,
    splice_apply_absorption: bool = True,
    shader_projection_enabled: bool = True,
    surface_height_img=None,
    tile_world_xy: bool = False,
    offshore_fade_start_m: float = 0.0,
    offshore_fade_end_m: float = 0.0,
    force_new: bool = False,
):
    """Build or update a reusable ShaderNodeTree splicing Beer-Lambert + HDR caustics."""
    from . import shader_nodes as sn

    ng = _get_or_create_splice_node_group(group_name, rig_id, owner_obj, force_new=force_new)
    _ensure_splice_interface(ng)
    ng.nodes.clear()

    # Persist authoritative metadata on managed group for lighting sync & ownership.
    ng["hoy_water_bathymetry_used"] = bool(bathymetry_used)
    ng["hoy_water_projection_mode"] = str(projection_mode)
    ng["hoy_water_ior"] = float(ior)
    eff_secondary_ior = float(ior) if secondary_ior is None else float(secondary_ior)
    ng["hoy_water_depth_m"] = float(depth_m)
    ng["hoy_water_shader_projection_enabled"] = bool(shader_projection_enabled)
    ng[_SPLICE_ABSORB_ONLY_PROP] = not bool(shader_projection_enabled)
    if secondary_sun_dir_unit is not None or secondary_caustics_img is not None:
        ng["hoy_water_secondary_ior"] = eff_secondary_ior
    if secondary_sun_dir_unit is not None:
        ng["hoy_water_secondary_sun_dir"] = [
            float(secondary_sun_dir_unit.x),
            float(secondary_sun_dir_unit.y),
            float(secondary_sun_dir_unit.z),
        ]

    g_in = ng.nodes.new("NodeGroupInput")
    g_in.location = (-1600, 0)
    g_out = ng.nodes.new("NodeGroupOutput")
    g_out.location = (1800, 0)

    geo = ng.nodes.new("ShaderNodeNewGeometry")
    geo.location = (-1500, -250)
    sep = ng.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-1320, -250)
    ng.links.new(geo.outputs["Position"], sep.inputs["Vector"])

    ext = "REPEAT" if (mode == "periodic" or tile_world_xy) else "CLIP"

    # Surface waterline z_surf(Px, Py)
    if surface_height_img is not None:
        sx_rel = sn._new_math(ng, "SUBTRACT", location=(-1160, -520))
        sx_rel.inputs[1].default_value = float(cx)
        ng.links.new(sep.outputs["X"], sx_rel.inputs[0])
        su_div = sn._new_math(ng, "DIVIDE", location=(-1000, -520))
        su_div.inputs[1].default_value = float(domain_size_m)
        ng.links.new(sx_rel.outputs["Value"], su_div.inputs[0])
        su_add = sn._new_math(ng, "ADD", location=(-840, -520))
        su_add.inputs[1].default_value = 0.5
        ng.links.new(su_div.outputs["Value"], su_add.inputs[0])

        sy_rel = sn._new_math(ng, "SUBTRACT", location=(-1160, -680))
        sy_rel.inputs[1].default_value = float(cy)
        ng.links.new(sep.outputs["Y"], sy_rel.inputs[0])
        sv_div = sn._new_math(ng, "DIVIDE", location=(-1000, -680))
        sv_div.inputs[1].default_value = float(domain_size_m)
        ng.links.new(sy_rel.outputs["Value"], sv_div.inputs[0])
        sv_add = sn._new_math(ng, "ADD", location=(-840, -680))
        sv_add.inputs[1].default_value = 0.5
        ng.links.new(sv_div.outputs["Value"], sv_add.inputs[0])

        s_uv = ng.nodes.new("ShaderNodeCombineXYZ")
        s_uv.location = (-680, -600)
        ng.links.new(su_add.outputs["Value"], s_uv.inputs["X"])
        ng.links.new(sv_add.outputs["Value"], s_uv.inputs["Y"])

        tex_surf = ng.nodes.new("ShaderNodeTexImage")
        tex_surf.location = (-520, -600)
        tex_surf.image = surface_height_img
        tex_surf.extension = "REPEAT" if (mode == "periodic" or tile_world_xy) else "EXTEND"
        tex_surf.interpolation = "Linear"
        ng.links.new(s_uv.outputs["Vector"], tex_surf.inputs["Vector"])

        sep_surf = ng.nodes.new("ShaderNodeSeparateXYZ")
        sep_surf.location = (-280, -600)
        ng.links.new(tex_surf.outputs["Color"], sep_surf.inputs["Vector"])

        z_surf_add = sn._new_math(ng, "ADD", location=(-120, -600))
        z_surf_add.inputs[0].default_value = float(z_water)
        ng.links.new(sep_surf.outputs["X"], z_surf_add.inputs[1])
        z_surf_sock = z_surf_add.outputs["Value"]
    else:
        z_surf_sock = None

    # Strict underwater mask: P_z < z_surf
    under_water = sn._new_math(ng, "LESS_THAN", location=(-960, -280))
    if z_surf_sock is not None:
        ng.links.new(z_surf_sock, under_water.inputs[1])
    else:
        under_water.inputs[1].default_value = float(z_water)
    ng.links.new(sep.outputs["Z"], under_water.inputs[0])

    # Unshifted world-XY UV for spatial bounds / fade mask (and bathymetry).
    px_rel = sn._new_math(ng, "SUBTRACT", location=(-1140, 180))
    px_rel.inputs[1].default_value = float(cx)
    ng.links.new(sep.outputs["X"], px_rel.inputs[0])
    py_rel = sn._new_math(ng, "SUBTRACT", location=(-1140, 20))
    py_rel.inputs[1].default_value = float(cy)
    ng.links.new(sep.outputs["Y"], py_rel.inputs[0])

    u0_div = sn._new_math(ng, "DIVIDE", location=(-960, 260))
    u0_div.inputs[1].default_value = float(domain_size_m)
    ng.links.new(px_rel.outputs["Value"], u0_div.inputs[0])
    u0_add = sn._new_math(ng, "ADD", location=(-800, 260))
    u0_add.inputs[1].default_value = 0.5
    ng.links.new(u0_div.outputs["Value"], u0_add.inputs[0])

    v0_div = sn._new_math(ng, "DIVIDE", location=(-960, 120))
    v0_div.inputs[1].default_value = float(domain_size_m)
    ng.links.new(py_rel.outputs["Value"], v0_div.inputs[0])
    v0_add = sn._new_math(ng, "ADD", location=(-800, 120))
    v0_add.inputs[1].default_value = 0.5
    ng.links.new(v0_div.outputs["Value"], v0_add.inputs[0])

    spatial_sock = under_water.outputs["Value"]
    caustic_base_spatial_sock = under_water.outputs["Value"]
    if _is_fade_active(offshore_fade_start_m, offshore_fade_end_m):
        fade_sock = build_offshore_fade_mask(
            ng,
            sep.outputs["X"],
            sep.outputs["Y"],
            cx,
            cy,
            offshore_fade_start_m,
            offshore_fade_end_m,
            location=(-820, -400),
        )
        sp_f = sn._new_math(ng, "MULTIPLY", location=(-160, -280))
        ng.links.new(caustic_base_spatial_sock, sp_f.inputs[0])
        ng.links.new(fade_sock, sp_f.inputs[1])
        caustic_base_spatial_sock = sp_f.outputs["Value"]
        spatial_sock = caustic_base_spatial_sock

    # Keep unshifted (u0, v0) bounds mask for Beer-Lambert d_eff only.
    if mode == "bounded" and not tile_world_xy:
        in_bounds_0 = sn._build_in_bounds_mask(
            ng, u0_add.outputs["Value"], v0_add.outputs["Value"], location=(-620, -140)
        )
        sp_b = sn._new_math(ng, "MULTIPLY", location=(-40, -240))
        ng.links.new(spatial_sock, sp_b.inputs[0])
        ng.links.new(in_bounds_0, sp_b.inputs[1])
        spatial_sock = sp_b.outputs["Value"]

    # Depth d_eff = max(0, z_surf - P_z) * spatial_sock
    sub_d = sn._new_math(ng, "SUBTRACT", location=(-600, -420))
    if z_surf_sock is not None:
        ng.links.new(z_surf_sock, sub_d.inputs[0])
    else:
        sub_d.inputs[0].default_value = float(z_water)
    ng.links.new(sep.outputs["Z"], sub_d.inputs[1])

    d_raw = sn._new_math(ng, "MAXIMUM", location=(-440, -420))
    d_raw.inputs[1].default_value = 0.0
    ng.links.new(sub_d.outputs["Value"], d_raw.inputs[0])

    d_eff = sn._new_math(ng, "MULTIPLY", location=(-240, -420))
    ng.links.new(d_raw.outputs["Value"], d_eff.inputs[0])
    ng.links.new(spatial_sock, d_eff.inputs[1])

    # Beer-Lambert transmittance (equals exact (1, 1, 1) whenever d_eff == 0 or rho == 0).
    sigma_node = ng.nodes.new("ShaderNodeCombineXYZ")
    sigma_node.name = sn.NODE_ABSORPTION_RGB
    sigma_node.label = "Absorption RGB"
    sigma_node.location = (-440, -760)
    sigma_node.inputs["X"].default_value = float(absorption_rgb[0])
    sigma_node.inputs["Y"].default_value = float(absorption_rgb[1])
    sigma_node.inputs["Z"].default_value = float(absorption_rgb[2])

    rho_node = ng.nodes.new("ShaderNodeValue")
    rho_node.name = sn.NODE_ABSORPTION_DENSITY
    rho_node.label = "Absorption Density"
    rho_node.location = (-440, -900)
    rho_node.outputs[0].default_value = float(absorption_density) if splice_apply_absorption else 0.0

    neg_rho = sn._new_math(ng, "MULTIPLY", location=(-260, -900))
    neg_rho.inputs[1].default_value = -1.0
    ng.links.new(rho_node.outputs[0], neg_rho.inputs[0])

    neg_rho_d = sn._new_math(ng, "MULTIPLY", location=(-80, -780))
    ng.links.new(neg_rho.outputs["Value"], neg_rho_d.inputs[0])
    ng.links.new(d_eff.outputs["Value"], neg_rho_d.inputs[1])

    att_vec = ng.nodes.new("ShaderNodeVectorMath")
    att_vec.operation = "SCALE"
    att_vec.location = (80, -780)
    ng.links.new(sigma_node.outputs["Vector"], att_vec.inputs[0])
    ng.links.new(neg_rho_d.outputs["Value"], att_vec.inputs["Scale"])

    sep_att = ng.nodes.new("ShaderNodeSeparateXYZ")
    sep_att.location = (240, -780)
    ng.links.new(att_vec.outputs["Vector"], sep_att.inputs["Vector"])

    exp_r = sn._new_math(ng, "EXPONENT", location=(400, -680))
    ng.links.new(sep_att.outputs["X"], exp_r.inputs[0])
    exp_g = sn._new_math(ng, "EXPONENT", location=(400, -780))
    ng.links.new(sep_att.outputs["Y"], exp_g.inputs[0])
    exp_b = sn._new_math(ng, "EXPONENT", location=(400, -880))
    ng.links.new(sep_att.outputs["Z"], exp_b.inputs[0])

    comb_t = ng.nodes.new("ShaderNodeCombineXYZ")
    comb_t.location = (560, -780)
    ng.links.new(exp_r.outputs["Value"], comb_t.inputs["X"])
    ng.links.new(exp_g.outputs["Value"], comb_t.inputs["Y"])
    ng.links.new(exp_b.outputs["Value"], comb_t.inputs["Z"])

    # Unclipped HDR multiply for Beer-Lambert absorption.
    abs_mix = sn._new_mix_rgba(ng, location=(760, -560), clamp_factor=True)
    abs_mix.blend_type = "MULTIPLY"
    abs_mix.clamp_result = False
    sn._sock_by_name_type(abs_mix.inputs, "Factor", "VALUE").default_value = 1.0
    ng.links.new(g_in.outputs["Base Color"], sn._sock_by_name_type(abs_mix.inputs, "A", "RGBA"))
    ng.links.new(comb_t.outputs["Vector"], sn._sock_by_name_type(abs_mix.inputs, "B", "RGBA"))
    c_abs_sock = sn._sock_by_name_type(abs_mix.outputs, "Result", "RGBA")

    # Always create standardized lighting control Value nodes on splice groups.
    cs_node = ng.nodes.new("ShaderNodeValue")
    cs_node.name = sn.NODE_WATER_CAUSTIC_STRENGTH
    cs_node.label = "Caustic Strength"
    cs_node.location = (-260, 560)
    cs_node.outputs[0].default_value = float(caustic_strength) if shader_projection_enabled else 0.0

    gm_node = ng.nodes.new("ShaderNodeValue")
    gm_node.name = sn.NODE_CAUSTIC_GOLDEN_MIX
    gm_node.label = "Caustic Golden Mix"
    gm_node.location = (-260, 440)
    gm_node.outputs[0].default_value = max(0.0, min(1.0, float(caustic_golden_mix)))

    ct_node = ng.nodes.new("ShaderNodeValue")
    ct_node.name = sn.NODE_CAUSTIC_CONTRAST
    ct_node.label = "Caustic Contrast"
    ct_node.location = (-260, 320)
    ct_node.outputs[0].default_value = max(0.1, float(caustic_contrast))

    pk_node = ng.nodes.new("ShaderNodeValue")
    pk_node.name = sn.NODE_CAUSTIC_CAMERA_MAX_PEAK
    pk_node.label = "Caustic Camera Max Peak"
    pk_node.location = (-260, 200)
    pk_node.outputs[0].default_value = max(0.0, float(caustic_camera_max_peak))

    if bathymetry_used:
        sx_slope = 0.0
        sy_slope = 0.0
        sx2_slope = 0.0
        sy2_slope = 0.0
    else:
        t0 = sn._refract_sun_dir_snell(sun_dir_unit, ior)
        inv_neg_tz = 1.0 / max(-t0.z, 1e-5)
        sx_slope = float(t0.x * inv_neg_tz)
        sy_slope = float(t0.y * inv_neg_tz)
        if secondary_sun_dir_unit is not None:
            t1 = sn._refract_sun_dir_snell(secondary_sun_dir_unit, eff_secondary_ior)
            inv_neg_t1z = 1.0 / max(-t1.z, 1e-5)
            sx2_slope = float(t1.x * inv_neg_t1z)
            sy2_slope = float(t1.y * inv_neg_t1z)
        else:
            sx2_slope = sx_slope
            sy2_slope = sy_slope

    shx_node = ng.nodes.new("ShaderNodeValue")
    shx_node.name = sn.NODE_CAUSTIC_SHIFT_X
    shx_node.label = "Caustic Shift X"
    shx_node.location = (-960, 480)
    shx_node.outputs[0].default_value = sx_slope

    shy_node = ng.nodes.new("ShaderNodeValue")
    shy_node.name = sn.NODE_CAUSTIC_SHIFT_Y
    shy_node.label = "Caustic Shift Y"
    shy_node.location = (-960, 380)
    shy_node.outputs[0].default_value = sy_slope

    if not shader_projection_enabled:
        ng.links.new(c_abs_sock, g_out.inputs["Color"])
        return ng

    # Primary Snell-projected UV
    h_bed = sn._new_math(ng, "SUBTRACT", location=(-960, -40))
    ng.links.new(sep.outputs["Z"], h_bed.inputs[0])
    h_bed.inputs[1].default_value = float(z_water) - float(depth_m)

    def _build_shifted_uv(shift_x_node, shift_y_node, y_off: int):
        dx_sh = sn._new_math(ng, "MULTIPLY", location=(-760, 220 + y_off))
        ng.links.new(h_bed.outputs["Value"], dx_sh.inputs[0])
        ng.links.new(shift_x_node.outputs[0], dx_sh.inputs[1])
        dy_sh = sn._new_math(ng, "MULTIPLY", location=(-760, 80 + y_off))
        ng.links.new(h_bed.outputs["Value"], dy_sh.inputs[0])
        ng.links.new(shift_y_node.outputs[0], dy_sh.inputs[1])

        dx_w = sn._new_math(ng, "ADD", location=(-600, 220 + y_off))
        ng.links.new(px_rel.outputs["Value"], dx_w.inputs[0])
        ng.links.new(dx_sh.outputs["Value"], dx_w.inputs[1])
        dy_w = sn._new_math(ng, "ADD", location=(-600, 80 + y_off))
        ng.links.new(py_rel.outputs["Value"], dy_w.inputs[0])
        ng.links.new(dy_sh.outputs["Value"], dy_w.inputs[1])

        ud = sn._new_math(ng, "DIVIDE", location=(-440, 220 + y_off))
        ud.inputs[1].default_value = float(domain_size_m)
        ng.links.new(dx_w.outputs["Value"], ud.inputs[0])
        ua = sn._new_math(ng, "ADD", location=(-280, 220 + y_off))
        ua.inputs[1].default_value = 0.5
        ng.links.new(ud.outputs["Value"], ua.inputs[0])

        vd = sn._new_math(ng, "DIVIDE", location=(-440, 80 + y_off))
        vd.inputs[1].default_value = float(domain_size_m)
        ng.links.new(dy_w.outputs["Value"], vd.inputs[0])
        va = sn._new_math(ng, "ADD", location=(-280, 80 + y_off))
        va.inputs[1].default_value = 0.5
        ng.links.new(vd.outputs["Value"], va.inputs[0])

        comb = ng.nodes.new("ShaderNodeCombineXYZ")
        comb.location = (-120, 150 + y_off)
        ng.links.new(ua.outputs["Value"], comb.inputs["X"])
        ng.links.new(va.outputs["Value"], comb.inputs["Y"])
        return comb.outputs["Vector"], ua.outputs["Value"], va.outputs["Value"]

    uv1_sock, u1_sock, v1_sock = _build_shifted_uv(shx_node, shy_node, 220)

    tex_c1 = ng.nodes.new("ShaderNodeTexImage")
    tex_c1.name = "HoY_CausticsSeq1"
    tex_c1.location = (60, 420)
    tex_c1.image = caustics_img
    tex_c1.extension = ext
    tex_c1.interpolation = "Linear"
    sn.configure_image_user(
        tex_c1.image_user, start_frame=start_frame, num_frames=num_frames, is_loop=is_loop
    )
    ng.links.new(uv1_sock, tex_c1.inputs["Vector"])

    bounded_no_tile = (mode == "bounded" and not tile_world_xy)
    in_bounds_1 = None
    in_bounds_2 = None
    if bounded_no_tile:
        in_bounds_1 = sn._build_in_bounds_mask(ng, u1_sock, v1_sock, location=(-80, -80))

    if secondary_caustics_img is not None:
        shx2_node = ng.nodes.new("ShaderNodeValue")
        shx2_node.name = sn.NODE_CAUSTIC_SHIFT2_X
        shx2_node.label = "Caustic Shift2 X"
        shx2_node.location = (-960, 620)
        shx2_node.outputs[0].default_value = sx2_slope

        shy2_node = ng.nodes.new("ShaderNodeValue")
        shy2_node.name = sn.NODE_CAUSTIC_SHIFT2_Y
        shy2_node.label = "Caustic Shift2 Y"
        shy2_node.location = (-960, 540)
        shy2_node.outputs[0].default_value = sy2_slope

        uv2_sock, u2_sock, v2_sock = _build_shifted_uv(shx2_node, shy2_node, 520)

        tex_c2 = ng.nodes.new("ShaderNodeTexImage")
        tex_c2.name = "HoY_CausticsSeq2"
        tex_c2.location = (60, 720)
        tex_c2.image = secondary_caustics_img
        tex_c2.extension = ext
        tex_c2.interpolation = "Linear"
        sn.configure_image_user(
            tex_c2.image_user, start_frame=start_frame, num_frames=num_frames, is_loop=is_loop
        )
        ng.links.new(uv2_sock, tex_c2.inputs["Vector"])

        c1_sock = tex_c1.outputs["Color"]
        c2_sock = tex_c2.outputs["Color"]
        if bounded_no_tile:
            in_bounds_2 = sn._build_in_bounds_mask(ng, u2_sock, v2_sock, location=(-80, 920))
            m1_gate = sn._new_mix_rgba(ng, location=(220, 420), clamp_factor=True)
            m1_gate.clamp_result = False
            ng.links.new(in_bounds_1, sn._sock_by_name_type(m1_gate.inputs, "Factor", "VALUE"))
            sn._sock_by_name_type(m1_gate.inputs, "A", "RGBA").default_value = (1.0, 1.0, 1.0, 1.0)
            ng.links.new(c1_sock, sn._sock_by_name_type(m1_gate.inputs, "B", "RGBA"))
            c1_sock = sn._sock_by_name_type(m1_gate.outputs, "Result", "RGBA")

            m2_gate = sn._new_mix_rgba(ng, location=(220, 720), clamp_factor=True)
            m2_gate.clamp_result = False
            ng.links.new(in_bounds_2, sn._sock_by_name_type(m2_gate.inputs, "Factor", "VALUE"))
            sn._sock_by_name_type(m2_gate.inputs, "A", "RGBA").default_value = (1.0, 1.0, 1.0, 1.0)
            ng.links.new(c2_sock, sn._sock_by_name_type(m2_gate.inputs, "B", "RGBA"))
            c2_sock = sn._sock_by_name_type(m2_gate.outputs, "Result", "RGBA")

        mix_seq = sn._new_mix_rgba(ng, location=(360, 540), clamp_factor=True)
        mix_seq.clamp_result = False
        ng.links.new(gm_node.outputs[0], sn._sock_by_name_type(mix_seq.inputs, "Factor", "VALUE"))
        ng.links.new(c1_sock, sn._sock_by_name_type(mix_seq.inputs, "A", "RGBA"))
        ng.links.new(c2_sock, sn._sock_by_name_type(mix_seq.inputs, "B", "RGBA"))
        c_seq_sock = sn._sock_by_name_type(mix_seq.outputs, "Result", "RGBA")
    else:
        c_seq_sock = tex_c1.outputs["Color"]

    # Contrast power: max(C, 0)^gamma
    c_pow_sock = _build_contrast_power(ng, c_seq_sock, ct_node, location=(420, 320))

    # Camera peak cap applied BEFORE mixing with neutral white (1, 1, 1)!
    # Dry pixels (f_eff == 0) are guaranteed 100.0% (1, 1, 1).
    c_cam_sock = _build_camera_cap_and_diffuse_clamp(ng, c_pow_sock, pk_node, location=(420, 40))

    # Focus ramp & effective strength (gated by shifted UV bounds in bounded non-tiled mode).
    caustic_spatial_sock = caustic_base_spatial_sock
    if bounded_no_tile:
        if in_bounds_2 is not None:
            ib_any = sn._new_math(ng, "MAXIMUM", location=(120, -40), clamp=True)
            ng.links.new(in_bounds_1, ib_any.inputs[0])
            ng.links.new(in_bounds_2, ib_any.inputs[1])
            caustic_ib = ib_any.outputs["Value"]
        else:
            caustic_ib = in_bounds_1
        sp_c = sn._new_math(ng, "MULTIPLY", location=(180, -140))
        ng.links.new(caustic_spatial_sock, sp_c.inputs[0])
        ng.links.new(caustic_ib, sp_c.inputs[1])
        caustic_spatial_sock = sp_c.outputs["Value"]

    div_f = sn._new_math(ng, "DIVIDE", location=(20, -240), clamp=True)
    div_f.inputs[1].default_value = max(0.05, 0.15 * float(depth_m))
    ng.links.new(d_raw.outputs["Value"], div_f.inputs[0])

    r_focus = sn._new_math(ng, "MULTIPLY", location=(180, -240))
    ng.links.new(div_f.outputs["Value"], r_focus.inputs[0])
    ng.links.new(caustic_spatial_sock, r_focus.inputs[1])

    f_eff = sn._new_math(ng, "MULTIPLY", location=(340, -200))
    ng.links.new(cs_node.outputs[0], f_eff.inputs[0])
    ng.links.new(r_focus.outputs["Value"], f_eff.inputs[1])

    mix_white = sn._new_mix_rgba(ng, location=(1060, 140), clamp_factor=True)
    mix_white.clamp_result = False
    ng.links.new(f_eff.outputs["Value"], sn._sock_by_name_type(mix_white.inputs, "Factor", "VALUE"))
    sn._sock_by_name_type(mix_white.inputs, "A", "RGBA").default_value = (1.0, 1.0, 1.0, 1.0)
    ng.links.new(c_cam_sock, sn._sock_by_name_type(mix_white.inputs, "B", "RGBA"))
    c_mixed_sock = sn._sock_by_name_type(mix_white.outputs, "Result", "RGBA")

    # Diffuse ray clamp <= 1.0
    c_mult_sock = _build_diffuse_clamp(ng, c_mixed_sock, location=(1140, -140))

    # Unclipped HDR multiply against Beer-Lambert attenuated Base Color.
    final_mul = sn._new_mix_rgba(ng, location=(1600, 0), clamp_factor=True)
    final_mul.blend_type = "MULTIPLY"
    final_mul.clamp_result = False
    sn._sock_by_name_type(final_mul.inputs, "Factor", "VALUE").default_value = 1.0
    ng.links.new(c_abs_sock, sn._sock_by_name_type(final_mul.inputs, "A", "RGBA"))
    ng.links.new(c_mult_sock, sn._sock_by_name_type(final_mul.inputs, "B", "RGBA"))
    ng.links.new(sn._sock_by_name_type(final_mul.outputs, "Result", "RGBA"), g_out.inputs["Color"])
    return ng


def splice_caustics_into_material(
    mat,
    splice_ng,
    *,
    rig_id: str,
    owner_obj,
) -> tuple[bool, list[str]]:
    """Non-destructively splice splice_ng into all active reachable BSDF color inputs of mat."""
    warnings: list[str] = []
    if mat is None:
        return False, warnings
    if getattr(mat, "library", None) is not None:
        warnings.append(f"Skipped library-linked material '{mat.name}'.")
        return False, warnings
    nt = getattr(mat, "node_tree", None)
    if nt is None:
        warnings.append(f"Skipped non-node material '{mat.name}'.")
        return False, warnings

    targets = find_active_surface_bsdf_targets(nt)
    if not targets:
        warnings.append(
            f"Skipped material '{mat.name}': no reachable top-level BSDF on Cycles Surface output."
        )
        return False, warnings

    prev_mat_rig_id = mat.get(own_mod.KEY_MAT_SPLICE_RIG_ID)
    prev_mat_owner = mat.get(own_mod.KEY_MAT_SPLICE_OWNER)
    had_mat_rig_id = own_mod.KEY_MAT_SPLICE_RIG_ID in mat
    had_mat_owner = own_mod.KEY_MAT_SPLICE_OWNER in mat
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
                        except (TypeError, ValueError):
                            pass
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
        raise
    return modified, warnings


def unsplice_caustics_from_material(
    mat,
    *,
    rig_id: str | None = None,
    owner_obj=None,
    check_owner: bool = True,
) -> tuple[bool, list[str]]:
    """Remove managed caustic splice groups from mat, restoring from current Base Color input."""
    warnings: list[str] = []
    if mat is None:
        return False, warnings
    if getattr(mat, "library", None) is not None:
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
            for k in (own_mod.KEY_MAT_SPLICE_RIG_ID, own_mod.KEY_MAT_SPLICE_OWNER):
                if k in mat:
                    del mat[k]
        return False, warnings

    removed_any = False
    for grp in groups_to_remove:
        in_bc = grp.inputs.get("Base Color")
        out_col = grp.outputs.get("Color")
        downstream = [
            lk.to_socket for lk in list(out_col.links)
            if getattr(lk, "is_valid", True) is not False
        ] if out_col is not None else []
        in_links = [
            lk for lk in list(in_bc.links)
            if not getattr(lk, "is_muted", False) and getattr(lk, "is_valid", True) is not False
        ] if in_bc is not None else []
        orig_was_linked = bool(grp.get(_SPLICE_ORIG_LINKED_PROP, False))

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
                except (TypeError, ValueError):
                    pass
            if orig_was_linked:
                # Was originally linked, but user manually disconnected Base Color input while spliced.
                warnings.append(
                    f"Material '{mat.name}' splice group '{grp.name}' had its Base Color input "
                    "manually disconnected; removed splice without restoring stale link."
                )

        nt.nodes.remove(grp)
        removed_any = True

    # Clear mat-level splice ownership tags only if no splice nodes remain for that rig.
    if rig_id is None or str(mat.get(own_mod.KEY_MAT_SPLICE_RIG_ID, "")) == str(rig_id):
        still_has_matching = any(
            _is_splice_group_node(n, rig_id=rig_id) for n in nt.nodes
        )
        if not still_has_matching:
            for k in (own_mod.KEY_MAT_SPLICE_RIG_ID, own_mod.KEY_MAT_SPLICE_OWNER):
                if k in mat:
                    del mat[k]

    return removed_any, warnings


def _mat_used_outside_objects(mat, allowed_objs: set) -> bool:
    for obj in bpy.data.objects:
        if obj in allowed_objs:
            continue
        if not own_mod.is_obj_live(obj):
            continue
        for slot in getattr(obj, "material_slots", ()):
            if slot.material is mat:
                return True
    return False


def _is_canonical_clean_water_source(mat, water_obj) -> bool:
    if mat is None:
        return False
    if bool(mat.get("hoy_water_managed_mat")) and not bool(mat.get("hoy_water_water_splice")):
        return False
    if bool(mat.get("hoy_water_water_splice")):
        return False
    return not mat.name.endswith("_ImpactCopy")


def resolve_canonical_water_source_material(water_obj):
    """Resolve the user's true clean source water material (never cloning _ImpactCopy)."""
    from . import fountain_rigs

    # Check impact foam backup first if water_obj has an _ImpactCopy active.
    copied_foam = water_obj.get(fountain_rigs.KEY_FOAM_COPIED_MAT)
    foam_orig = water_obj.get(fountain_rigs.KEY_FOAM_ORIG_MAT)
    caustic_orig = water_obj.get(own_mod.KEY_WATER_ORIG_MAT)
    active = getattr(water_obj, "active_material", None)

    candidates = []
    if own_mod.KEY_WATER_MANAGED_MAT in water_obj:
        if caustic_orig is copied_foam and foam_orig is not None:
            candidates.append(foam_orig)
        elif caustic_orig is not None and caustic_orig is not copied_foam:
            candidates.append(caustic_orig)
    if copied_foam is not None and active is copied_foam and foam_orig is not None:
        candidates.append(foam_orig)
    if active is not None and active is not copied_foam:
        candidates.append(active)
    if foam_orig is not None:
        candidates.append(foam_orig)

    for cand in candidates:
        if _is_canonical_clean_water_source(cand, water_obj):
            return cand
    return None


def _find_water_normal_bsdfs(nt) -> list:
    out = _get_cycles_output_node(nt)
    if out is None or out.inputs.get("Surface") is None:
        return []
    visited: set = set()
    found: list = []
    stack = [lk.from_node for lk in out.inputs["Surface"].links if not getattr(lk, "is_muted", False)]
    while stack:
        node = stack.pop()
        if node is None or node in visited:
            continue
        visited.add(node)
        if getattr(node, "type", "") in _WATER_NORMAL_BSDF_TYPES and "Normal" in node.inputs:
            found.append(node)
            continue
        if getattr(node, "type", "") == "GROUP":
            continue
        for lk in _active_upstream_links(node):
            if lk.from_node is not None and lk.from_node not in visited:
                stack.append(lk.from_node)
    return found


def build_spliced_water_material(
    mat_name: str,
    *,
    orig_water_mat,
    height_img,
    normal_img,
    cx: float,
    cy: float,
    domain_size_m: float,
    mode: str,
    ior: float,
    start_frame: int,
    num_frames: int,
    is_loop: bool,
    use_true_displacement: bool,
    water_normal_blend: float = 0.85,
    shadow_bypass_enable: float = 1.0,
    foam_img=None,
    foam_strength: float = 0.85,
    shore_foam_strength: float = 0.85,
    foam_color: tuple[float, float, float] = (0.94, 0.96, 0.98),
    foam_roughness: float = 0.45,
    tile_world_xy: bool = False,
    offshore_fade_start_m: float = 0.0,
    offshore_fade_end_m: float = 0.0,
    rig_id: str | None = None,
):
    """Clone orig_water_mat freshly and splice BasinFX normals/displacement/foam/bypass."""
    from . import shader_nodes as sn

    mat = orig_water_mat.copy()
    mat.name = mat_name
    _strip_managed_tags(mat)
    # Strip any inherited impact foam wrapper nodes from the clone only.
    nt = sn._ensure_node_tree(mat)
    for nd in list(nt.nodes):
        if getattr(nd, "type", "") == "GROUP" and (
            nd.name.startswith("HoY_ImpactFoamLayer")
            or (nd.node_tree is not None and bool(nd.node_tree.get("hoy_water_impact_foam_ng")))
        ):
            base_in = nd.inputs.get("Base Shader")
            sh_out = nd.outputs.get("Shader")
            if base_in is not None and base_in.is_linked and sh_out is not None:
                src_s = base_in.links[0].from_socket
                for lk in list(sh_out.links):
                    nt.links.new(src_s, lk.to_socket)
            nt.nodes.remove(nd)

    mat["hoy_water_managed_mat"] = True
    mat["hoy_water_water_splice"] = True
    if rig_id is not None:
        mat[own_mod.KEY_WATER_RIG_ID] = str(rig_id)

    out = _get_cycles_output_node(nt)
    if out is None:
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        out.location = (900, 0)

    ext = "REPEAT" if (mode == "periodic" or tile_world_xy) else "EXTEND"
    geo, sep, u_sock, v_sock = sn._world_xy_uv_nodes(nt, cx, cy, domain_size_m, x_base=(-1200, -400))
    comb_uv = nt.nodes.new("ShaderNodeCombineXYZ")
    comb_uv.location = (-340, -400)
    nt.links.new(u_sock, comb_uv.inputs["X"])
    nt.links.new(v_sock, comb_uv.inputs["Y"])

    # Spatial weight: bounds (unless periodic or tile_world_xy) * offshore smoothstep fade.
    w_spatial_sock = None
    if mode == "bounded" and not tile_world_xy:
        w_spatial_sock = sn._build_in_bounds_mask(nt, u_sock, v_sock, location=(-420, -680))
    if _is_fade_active(offshore_fade_start_m, offshore_fade_end_m):
        fade_sock = build_offshore_fade_mask(
            nt,
            sep.outputs["X"],
            sep.outputs["Y"],
            cx,
            cy,
            offshore_fade_start_m,
            offshore_fade_end_m,
            location=(-420, -900),
        )
        if w_spatial_sock is not None:
            m_wf = sn._new_math(nt, "MULTIPLY", location=(380, -760))
            nt.links.new(w_spatial_sock, m_wf.inputs[0])
            nt.links.new(fade_sock, m_wf.inputs[1])
            w_spatial_sock = m_wf.outputs["Value"]
        else:
            w_spatial_sock = fade_sock

    if use_true_displacement:
        mat.displacement_method = "DISPLACEMENT"
        tex_h = nt.nodes.new("ShaderNodeTexImage")
        tex_h.location = (-60, -640)
        tex_h.image = height_img
        tex_h.extension = ext
        tex_h.interpolation = "Linear"
        sn.configure_image_user(
            tex_h.image_user, start_frame=start_frame, num_frames=num_frames, is_loop=is_loop
        )
        nt.links.new(comb_uv.outputs["Vector"], tex_h.inputs["Vector"])

        sep_h = nt.nodes.new("ShaderNodeSeparateXYZ")
        sep_h.location = (180, -640)
        nt.links.new(tex_h.outputs["Color"], sep_h.inputs["Vector"])

        eta_sock = sep_h.outputs["X"]
        if w_spatial_sock is not None:
            eta_w = sn._new_math(nt, "MULTIPLY", location=(340, -640))
            nt.links.new(eta_sock, eta_w.inputs[0])
            nt.links.new(w_spatial_sock, eta_w.inputs[1])
            eta_sock = eta_w.outputs["Value"]

        disp_vec = nt.nodes.new("ShaderNodeCombineXYZ")
        disp_vec.location = (500, -640)
        disp_vec.inputs["X"].default_value = 0.0
        disp_vec.inputs["Y"].default_value = 0.0
        nt.links.new(eta_sock, disp_vec.inputs["Z"])

        disp = nt.nodes.new("ShaderNodeVectorDisplacement")
        disp.space = "WORLD"
        disp.location = (660, -640)
        disp.inputs["Midlevel"].default_value = 0.0
        disp.inputs["Scale"].default_value = 1.0
        nt.links.new(disp_vec.outputs["Vector"], disp.inputs["Vector"])

        out_disp = out.inputs.get("Displacement")
        if out_disp is not None:
            if out_disp.is_linked:
                prev_d = out_disp.links[0].from_socket
                add_d = nt.nodes.new("ShaderNodeVectorMath")
                add_d.operation = "ADD"
                add_d.location = (820, -640)
                nt.links.new(prev_d, add_d.inputs[0])
                nt.links.new(disp.outputs["Displacement"], add_d.inputs[1])
                nt.links.new(add_d.outputs["Vector"], out_disp)
            else:
                nt.links.new(disp.outputs["Displacement"], out_disp)
        nmap_sock = None
    else:
        tex_n = nt.nodes.new("ShaderNodeTexImage")
        tex_n.location = (-60, -400)
        tex_n.image = normal_img
        tex_n.extension = ext
        tex_n.interpolation = "Linear"
        sn.configure_image_user(
            tex_n.image_user, start_frame=start_frame, num_frames=num_frames, is_loop=is_loop
        )
        nt.links.new(comb_uv.outputs["Vector"], tex_n.inputs["Vector"])

        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.space = "WORLD"
        nmap.location = (180, -400)
        nmap.inputs["Strength"].default_value = 1.0
        nt.links.new(tex_n.outputs["Color"], nmap.inputs["Color"])
        nmap_sock = nmap.outputs["Normal"]

        if w_spatial_sock is not None:
            wn = sn._new_math(nt, "MULTIPLY", location=(380, -520), clamp=True)
            wn.inputs[0].default_value = max(0.0, min(1.0, float(water_normal_blend)))
            nt.links.new(w_spatial_sock, wn.inputs[1])
            wn_sock = wn.outputs["Value"]
        else:
            wn = nt.nodes.new("ShaderNodeValue")
            wn.location = (380, -520)
            wn.outputs[0].default_value = max(0.0, min(1.0, float(water_normal_blend)))
            wn_sock = wn.outputs[0]

        for bsdf in _find_water_normal_bsdfs(nt):
            n_in = bsdf.inputs["Normal"]
            if n_in.is_linked:
                prev_n_sock = n_in.links[0].from_socket
            else:
                prev_n_sock = geo.outputs["Normal"]
            mix_n = nt.nodes.new("ShaderNodeMix")
            mix_n.data_type = "VECTOR"
            mix_n.clamp_factor = True
            mix_n.location = (bsdf.location[0] - 280.0, bsdf.location[1] - 180.0)
            nt.links.new(wn_sock, sn._sock_by_name_type(mix_n.inputs, "Factor", "VALUE"))
            nt.links.new(prev_n_sock, sn._sock_by_name_type(mix_n.inputs, "A", "VECTOR"))
            nt.links.new(nmap_sock, sn._sock_by_name_type(mix_n.inputs, "B", "VECTOR"))
            norm_n = nt.nodes.new("ShaderNodeVectorMath")
            norm_n.operation = "NORMALIZE"
            norm_n.location = (bsdf.location[0] - 120.0, bsdf.location[1] - 180.0)
            nt.links.new(sn._sock_by_name_type(mix_n.outputs, "Result", "VECTOR"), norm_n.inputs[0])
            nt.links.new(norm_n.outputs["Vector"], n_in)

    surf_in = out.inputs.get("Surface")
    if surf_in is None or not surf_in.is_linked:
        fallback_bsdf = nt.nodes.new("ShaderNodeBsdfGlass")
        fallback_bsdf.inputs["IOR"].default_value = float(ior)
        cur_surf_sock = fallback_bsdf.outputs["BSDF"]
    else:
        cur_surf_sock = surf_in.links[0].from_socket

    # Optional foam coat weighted by bounds * fade.
    foam_cov_sock = None
    shadow_mul_sock = None
    transparent = nt.nodes.new("ShaderNodeBsdfTransparent")
    transparent.location = (820, -180)
    transparent.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)

    lp = nt.nodes.new("ShaderNodeLightPath")
    lp.location = (440, 380)

    bypass_val = nt.nodes.new("ShaderNodeValue")
    bypass_val.name = sn.NODE_SHADOW_BYPASS
    bypass_val.label = "Shadow Bypass Enable"
    bypass_val.location = (440, 240)
    bypass_val.outputs[0].default_value = float(shadow_bypass_enable)

    shadow_mul = sn._new_math(nt, "MULTIPLY", location=(620, 300))
    nt.links.new(lp.outputs["Is Shadow Ray"], shadow_mul.inputs[0])
    nt.links.new(bypass_val.outputs[0], shadow_mul.inputs[1])
    shadow_mul_sock = shadow_mul.outputs["Value"]

    if foam_img is not None:
        tex_f = nt.nodes.new("ShaderNodeTexImage")
        tex_f.location = (60, -960)
        tex_f.image = foam_img
        tex_f.extension = ext
        tex_f.interpolation = "Linear"
        sn.configure_image_user(
            tex_f.image_user, start_frame=start_frame, num_frames=num_frames, is_loop=is_loop
        )
        nt.links.new(comb_uv.outputs["Vector"], tex_f.inputs["Vector"])

        sep_f = nt.nodes.new("ShaderNodeSeparateXYZ")
        sep_f.location = (260, -960)
        nt.links.new(tex_f.outputs["Color"], sep_f.inputs["Vector"])

        f_crest = sn._new_math(nt, "MULTIPLY", location=(420, -880))
        f_crest.inputs[1].default_value = float(foam_strength)
        nt.links.new(sep_f.outputs["X"], f_crest.inputs[0])

        f_shore = sn._new_math(nt, "MULTIPLY", location=(420, -980))
        f_shore.inputs[1].default_value = float(shore_foam_strength)
        nt.links.new(sep_f.outputs["Y"], f_shore.inputs[0])

        f_splash = sn._new_math(nt, "MULTIPLY", location=(420, -1080))
        f_splash.inputs[1].default_value = 0.35 * float(foam_strength)
        nt.links.new(sep_f.outputs["Z"], f_splash.inputs[0])

        f_max1 = sn._new_math(nt, "MAXIMUM", location=(560, -920))
        nt.links.new(f_crest.outputs["Value"], f_max1.inputs[0])
        nt.links.new(f_shore.outputs["Value"], f_max1.inputs[1])

        f_max2 = sn._new_math(nt, "MAXIMUM", location=(700, -980), clamp=True)
        nt.links.new(f_max1.outputs["Value"], f_max2.inputs[0])
        nt.links.new(f_splash.outputs["Value"], f_max2.inputs[1])
        foam_cov_sock = f_max2.outputs["Value"]

        if w_spatial_sock is not None:
            f_w = sn._new_math(nt, "MULTIPLY", location=(840, -980), clamp=True)
            nt.links.new(foam_cov_sock, f_w.inputs[0])
            nt.links.new(w_spatial_sock, f_w.inputs[1])
            foam_cov_sock = f_w.outputs["Value"]

        foam_bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        foam_bsdf.location = (840, -480)
        foam_bsdf.inputs["Base Color"].default_value = (
            float(foam_color[0]),
            float(foam_color[1]),
            float(foam_color[2]),
            1.0,
        )
        foam_bsdf.inputs["Roughness"].default_value = float(foam_roughness)
        foam_bsdf.inputs["Metallic"].default_value = 0.0
        if "IOR" in foam_bsdf.inputs:
            foam_bsdf.inputs["IOR"].default_value = float(ior)
        if "Subsurface Weight" in foam_bsdf.inputs:
            foam_bsdf.inputs["Subsurface Weight"].default_value = 0.15
        if nmap_sock is not None:
            nt.links.new(nmap_sock, foam_bsdf.inputs["Normal"])

        t_mul = sn._new_math(nt, "MULTIPLY", location=(760, -1120))
        t_mul.inputs[1].default_value = -0.75
        nt.links.new(foam_cov_sock, t_mul.inputs[0])
        t_add = sn._new_math(nt, "ADD", location=(880, -1120), clamp=True)
        t_add.inputs[1].default_value = 1.0
        nt.links.new(t_mul.outputs["Value"], t_add.inputs[0])
        t_floor = sn._new_math(nt, "MAXIMUM", location=(1000, -1120), clamp=True)
        t_floor.inputs[1].default_value = 0.25
        nt.links.new(t_add.outputs["Value"], t_floor.inputs[0])
        t_rgb = nt.nodes.new("ShaderNodeCombineXYZ")
        t_rgb.location = (1120, -1120)
        nt.links.new(t_floor.outputs["Value"], t_rgb.inputs["X"])
        nt.links.new(t_floor.outputs["Value"], t_rgb.inputs["Y"])
        nt.links.new(t_floor.outputs["Value"], t_rgb.inputs["Z"])

        t_shadow_mix = sn._new_mix_rgba(nt, location=(1240, -1040), clamp_factor=True)
        nt.links.new(shadow_mul_sock, sn._sock_by_name_type(t_shadow_mix.inputs, "Factor", "VALUE"))
        sn._sock_by_name_type(t_shadow_mix.inputs, "A", "RGBA").default_value = (1.0, 1.0, 1.0, 1.0)
        nt.links.new(t_rgb.outputs["Vector"], sn._sock_by_name_type(t_shadow_mix.inputs, "B", "RGBA"))
        nt.links.new(sn._sock_by_name_type(t_shadow_mix.outputs, "Result", "RGBA"), transparent.inputs["Color"])

        mix_foam = nt.nodes.new("ShaderNodeMixShader")
        mix_foam.location = (980, -40)
        nt.links.new(foam_cov_sock, mix_foam.inputs["Fac"])
        nt.links.new(cur_surf_sock, mix_foam.inputs[1])
        nt.links.new(foam_bsdf.outputs["BSDF"], mix_foam.inputs[2])
        cur_surf_sock = mix_foam.outputs["Shader"]

    # Always wrap Surface with max(Is Shadow Ray * HoY_ShadowBypassEnable, Is Diffuse Ray) -> Transparent.
    fac_max = sn._new_math(nt, "MAXIMUM", location=(820, 320), clamp=True)
    nt.links.new(shadow_mul_sock, fac_max.inputs[0])
    nt.links.new(lp.outputs["Is Diffuse Ray"], fac_max.inputs[1])

    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    mix_sh.location = (1140, 80)
    nt.links.new(fac_max.outputs["Value"], mix_sh.inputs["Fac"])
    nt.links.new(cur_surf_sock, mix_sh.inputs[1])
    nt.links.new(transparent.outputs["BSDF"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])

    return mat


def _resolve_slot_original_material(obj, slot_idx: int, mat, rig_id: str):
    """Resolve canonical original material for (obj, slot_idx), unwrapping rig-owned copies.

    Only uses KEY_FLOOR_ORIG_MAT when slot_idx strictly matches KEY_FLOOR_ORIG_SLOT_IDX.
    Unwraps KEY_MAT_ISOLATED_COPY via hoy_water_recv_s*_orig_mat for matching rig_id and slot_idx.
    """
    if obj is None:
        return mat
    if (
        rig_id
        and str(own_mod._get_prop(obj, own_mod.KEY_FLOOR_RIG_ID, "")) == str(rig_id)
        and int(slot_idx) == int(own_mod._get_prop(obj, own_mod.KEY_FLOOR_ORIG_SLOT_IDX, -1))
    ):
        if bool(own_mod._get_prop(obj, own_mod.KEY_FLOOR_ORIG_SLOT_WAS_EMPTY, False)):
            f_managed = own_mod._get_prop(obj, own_mod.KEY_FLOOR_MANAGED_MAT)
            if mat is None or mat is f_managed:
                return None
        f_orig = own_mod._get_prop(obj, own_mod.KEY_FLOOR_ORIG_MAT)
        if f_orig is not None and own_mod._is_valid_datablock(f_orig):
            return f_orig
    if mat is None or not own_mod._is_valid_datablock(mat):
        return None
    if (
        rig_id
        and bool(own_mod._get_prop(mat, own_mod.KEY_MAT_ISOLATED_COPY))
        and str(own_mod._get_prop(mat, own_mod.KEY_WATER_RIG_ID, "")) == str(rig_id)
    ):
        rec_cnt = int(own_mod._get_prop(obj, own_mod.KEY_RECV_SLOT_COUNT, 0) or 0)
        for ri in range(rec_cnt):
            p = f"hoy_water_recv_s{ri}_"
            if (
                int(own_mod._get_prop(obj, f"{p}idx", -1)) == int(slot_idx)
                and own_mod._get_prop(obj, f"{p}copied_mat") is mat
                and str(own_mod._get_prop(obj, f"{p}rig_id", "")) == str(rig_id)
            ):
                orig = own_mod._get_prop(obj, f"{p}orig_mat")
                if orig is not None and own_mod._is_valid_datablock(orig):
                    return orig
                break
    return mat


def _plan_receiver_assignments(
    *,
    water_obj,
    floor_obj,
    splice_floor: bool,
    floor_shader_projection: bool,
    receiver_collection,
    target_materials,
    rig_id: str,
) -> tuple[list[dict], list[str]]:
    """Read-only preflight resolving roles, conflicts, and isolation plans before ANY mutation.

    Returns (assignments, warnings). Each assignment dict has:
      {"kind": "in_place" | "object_slot", "mat": mat, "obj": obj|None, "slot_idx": int|None,
       "shader_projection_enabled": bool}
    """
    warnings: list[str] = []
    water_mat_cur = getattr(water_obj, "active_material", None)
    water_mats = set()
    for slot in getattr(water_obj, "material_slots", ()):
        if slot.material is not None:
            water_mats.add(slot.material)
    if water_mat_cur is not None:
        water_mats.add(water_mat_cur)
    orig_w = water_obj.get(own_mod.KEY_WATER_ORIG_MAT)
    if orig_w is not None:
        water_mats.add(orig_w)

    # Collect target objects
    prop_objs = (
        iter_collection_mesh_objects(receiver_collection, exclude_objs=(water_obj,))
        if receiver_collection is not None
        else []
    )
    if floor_obj is not None and floor_obj in prop_objs:
        prop_objs = [o for o in prop_objs if o is not floor_obj]

    spliced_objs: set = set(prop_objs)
    if splice_floor and floor_obj is not None:
        spliced_objs.add(floor_obj)

    explicit_mats: list = []
    seen_explicit: set = set()
    if target_materials:
        for m in target_materials:
            if m is None:
                continue
            if not own_mod._is_valid_datablock(m):
                raise ValueError(
                    "target_materials contains an invalid or removed material reference."
                )
            if m in seen_explicit:
                continue
            seen_explicit.add(m)
            if m in water_mats:
                raise ValueError(
                    f"target_materials includes water material '{m.name}' belonging to '{water_obj.name}'."
                )
            own_mod.check_material_splice_conflict(m, water_obj, rig_id=rig_id)
            explicit_mats.append(m)

    # Detect which shader_projection_enabled variant each material needs on spliced objects.
    mat_roles: dict = {}
    if (
        splice_floor
        and floor_obj is not None
        and getattr(floor_obj, "type", None) == "MESH"
        and len(floor_obj.material_slots) > 0
    ):
        f_slot_idx = max(
            0,
            min(int(getattr(floor_obj, "active_material_index", 0)), len(floor_obj.material_slots) - 1),
        )
        f_orig = _resolve_slot_original_material(
            floor_obj, f_slot_idx, floor_obj.material_slots[f_slot_idx].material, rig_id
        )
        if f_orig is not None:
            mat_roles.setdefault(f_orig, set()).add(bool(floor_shader_projection))

    for obj in prop_objs:
        for s_idx, slot in enumerate(getattr(obj, "material_slots", ())):
            m = slot.material
            if m is None:
                continue
            orig_m = _resolve_slot_original_material(obj, s_idx, m, rig_id)
            if orig_m is not None:
                mat_roles.setdefault(orig_m, set()).add(True)

    for m in explicit_mats:
        mat_roles.setdefault(m, set()).add(True)

    assignments: list[dict] = []
    in_place_done: set = set()

    # Check in-place explicit target_materials first.
    for m in explicit_mats:
        if getattr(m, "library", None) is not None:
            warnings.append(f"Skipped library-linked target material '{m.name}'.")
            continue
        if len(mat_roles.get(m, set())) > 1:
            # Explicit target material gets full shader projection; conflicting floor will isolate.
            pass
        assignments.append({
            "kind": "in_place",
            "mat": m,
            "obj": None,
            "slot_idx": None,
            "shader_projection_enabled": True,
        })
        in_place_done.add(m)

    # Check floor splice assignment.
    if splice_floor and floor_obj is not None and getattr(floor_obj, "type", None) == "MESH":
        slot_idx = max(0, min(int(getattr(floor_obj, "active_material_index", 0)), max(0, len(floor_obj.material_slots) - 1)))
        if len(floor_obj.material_slots) > 0:
            raw_mat = _resolve_slot_original_material(
                floor_obj, slot_idx, floor_obj.material_slots[slot_idx].material, rig_id
            )
            if raw_mat is not None:
                roles = mat_roles.get(raw_mat, {bool(floor_shader_projection)})
                needs_iso = (
                    getattr(raw_mat, "library", None) is not None
                    or (raw_mat in in_place_done and not floor_shader_projection)
                    or (raw_mat not in in_place_done and _mat_used_outside_objects(raw_mat, spliced_objs))
                    or len(roles) > 1
                    or (raw_mat in water_mats)
                    or (
                        raw_mat not in in_place_done
                        and raw_mat.get(own_mod.KEY_MAT_SPLICE_OWNER) not in (None, water_obj)
                        and own_mod.is_obj_live(raw_mat.get(own_mod.KEY_MAT_SPLICE_OWNER))
                    )
                )
                if not needs_iso:
                    own_mod.check_material_splice_conflict(raw_mat, water_obj, rig_id=rig_id)
                if needs_iso:
                    assignments.append({
                        "kind": "object_slot",
                        "mat": raw_mat,
                        "obj": floor_obj,
                        "slot_idx": slot_idx,
                        "shader_projection_enabled": bool(floor_shader_projection),
                    })
                elif raw_mat not in in_place_done:
                    assignments.append({
                        "kind": "in_place",
                        "mat": raw_mat,
                        "obj": floor_obj,
                        "slot_idx": slot_idx,
                        "shader_projection_enabled": bool(floor_shader_projection),
                    })
                    in_place_done.add(raw_mat)
            else:
                warnings.append(f"Floor '{floor_obj.name}' has an empty active material slot; skipped splice.")

    # Check receiver_collection prop slots.
    for obj in prop_objs:
        for s_idx, slot in enumerate(getattr(obj, "material_slots", ())):
            m = slot.material
            if m is None:
                continue
            orig_for_slot = _resolve_slot_original_material(obj, s_idx, m, rig_id)
            if orig_for_slot is None:
                continue

            roles = mat_roles.get(orig_for_slot, {True})
            needs_iso = (
                getattr(orig_for_slot, "library", None) is not None
                or (orig_for_slot not in in_place_done and _mat_used_outside_objects(orig_for_slot, spliced_objs))
                or len(roles) > 1
                or (orig_for_slot in water_mats)
                or (
                    orig_for_slot not in in_place_done
                    and orig_for_slot.get(own_mod.KEY_MAT_SPLICE_OWNER) not in (None, water_obj)
                    and own_mod.is_obj_live(orig_for_slot.get(own_mod.KEY_MAT_SPLICE_OWNER))
                )
            )
            if not needs_iso:
                own_mod.check_material_splice_conflict(orig_for_slot, water_obj, rig_id=rig_id)
            if needs_iso:
                assignments.append({
                    "kind": "object_slot",
                    "mat": orig_for_slot,
                    "obj": obj,
                    "slot_idx": s_idx,
                    "shader_projection_enabled": True,
                })
            elif orig_for_slot not in in_place_done:
                assignments.append({
                    "kind": "in_place",
                    "mat": orig_for_slot,
                    "obj": obj,
                    "slot_idx": s_idx,
                    "shader_projection_enabled": True,
                })
                in_place_done.add(orig_for_slot)

    return assignments, warnings


def _isolate_object_slot_copy(obj, slot_idx: int, orig_mat, rig_id: str, owner_obj):
    """Create/assign an isolated _HoYCaustic_<rig8> OBJECT slot copy and record backup."""
    slot = obj.material_slots[slot_idx]
    existing_cnt = int(obj.get(own_mod.KEY_RECV_SLOT_COUNT, 0))
    # Reuse existing backup entry if this slot is already isolated for this rig.
    for ri in range(existing_cnt):
        p = f"hoy_water_recv_s{ri}_"
        if (
            int(obj.get(f"{p}idx", -1)) == slot_idx
            and str(obj.get(f"{p}rig_id", "")) == str(rig_id)
            and obj.get(f"{p}owner_obj") is owner_obj
        ):
            cur_copy = obj.get(f"{p}copied_mat")
            if cur_copy is not None and slot.material is cur_copy:
                return cur_copy, False

    copied = orig_mat.copy()
    copied.name = f"{orig_mat.name}_HoYCaustic_{str(rig_id)[:8]}"
    _strip_managed_tags(copied)
    unsplice_caustics_from_material(copied, rig_id=None, owner_obj=None, check_owner=False)
    copied[own_mod.KEY_MAT_MANAGED] = True
    copied[own_mod.KEY_MAT_ISOLATED_COPY] = True
    copied[own_mod.KEY_WATER_RIG_ID] = str(rig_id)

    prev_link = str(slot.link)
    prev_mat = slot.material
    p = f"hoy_water_recv_s{existing_cnt}_"
    try:
        obj[f"{p}idx"] = int(slot_idx)
        obj[f"{p}link"] = prev_link
        obj[f"{p}was_empty"] = (prev_mat is None)
        obj[f"{p}orig_mat"] = orig_mat
        obj[f"{p}copied_mat"] = copied
        obj[f"{p}rig_id"] = str(rig_id)
        obj[f"{p}owner_obj"] = owner_obj
        obj[own_mod.KEY_RECV_SLOT_COUNT] = existing_cnt + 1
        obj[own_mod.KEY_RECV_RIG_ID] = str(rig_id)
        obj[own_mod.KEY_RECV_OWNER_OBJ] = owner_obj

        slot.link = "OBJECT"
        slot.material = copied
    except Exception:
        try:
            slot.link = prev_link
            slot.material = prev_mat
        except Exception as exc:  # noqa: BLE001
            _log.debug("Failed restoring slot link/material during isolation rollback: %s", exc)
        for k in (
            f"{p}idx",
            f"{p}link",
            f"{p}was_empty",
            f"{p}orig_mat",
            f"{p}copied_mat",
            f"{p}rig_id",
            f"{p}owner_obj",
        ):
            if k in obj:
                del obj[k]
        if existing_cnt > 0:
            obj[own_mod.KEY_RECV_SLOT_COUNT] = existing_cnt
        else:
            for k in (own_mod.KEY_RECV_SLOT_COUNT, own_mod.KEY_RECV_RIG_ID, own_mod.KEY_RECV_OWNER_OBJ):
                if k in obj:
                    del obj[k]
        try:
            if copied.users == 0:
                bpy.data.materials.remove(copied)
        except ReferenceError:
            pass
        raise
    return copied, True


def _restore_single_slot_copy(obj, slot_idx: int, copied_mat, rig_id: str, owner_obj) -> None:
    """Restore ONLY the specified isolated receiver slot copy and purge copied_mat if unused."""
    if obj is None:
        return
    rec_cnt = int(obj.get(own_mod.KEY_RECV_SLOT_COUNT, 0) or 0)
    if rec_cnt <= 0:
        return
    kept_entries: list[dict] = []
    for ri in range(rec_cnt):
        p = f"hoy_water_recv_s{ri}_"
        e_idx = int(obj.get(f"{p}idx", -1))
        e_link = str(obj.get(f"{p}link", "DATA"))
        e_was_empty = bool(obj.get(f"{p}was_empty", False))
        e_orig = obj.get(f"{p}orig_mat")
        e_copied = obj.get(f"{p}copied_mat")
        e_rig = obj.get(f"{p}rig_id")
        e_owner = obj.get(f"{p}owner_obj")

        if (
            e_idx == int(slot_idx)
            and e_copied is copied_mat
            and str(e_rig or "") == str(rig_id)
            and e_owner is owner_obj
        ):
            if getattr(obj, "type", None) == "MESH" and 0 <= e_idx < len(obj.material_slots):
                slot = obj.material_slots[e_idx]
                if slot.material is e_copied:
                    if e_was_empty:
                        slot.material = None
                        slot.link = e_link
                    elif e_link == "OBJECT":
                        slot.link = "OBJECT"
                        slot.material = e_orig
                    else:
                        slot.material = None
                        slot.link = "DATA"
                        if getattr(obj.data, "users", 1) == 1:
                            slot.material = e_orig
                        else:
                            data_mat = obj.data.materials[e_idx] if e_idx < len(obj.data.materials) else None
                            if data_mat is not e_orig:
                                slot.link = "OBJECT"
                                slot.material = e_orig
            continue

        kept_entries.append({
            "idx": e_idx,
            "link": e_link,
            "was_empty": e_was_empty,
            "orig_mat": e_orig,
            "copied_mat": e_copied,
            "rig_id": e_rig,
            "owner_obj": e_owner,
        })

    for ri in range(rec_cnt):
        p = f"hoy_water_recv_s{ri}_"
        for suf in ("idx", "link", "was_empty", "orig_mat", "copied_mat", "rig_id", "owner_obj"):
            k = f"{p}{suf}"
            if k in obj:
                del obj[k]

    if kept_entries:
        for ni, ent in enumerate(kept_entries):
            p = f"hoy_water_recv_s{ni}_"
            obj[f"{p}idx"] = int(ent["idx"])
            obj[f"{p}link"] = str(ent["link"])
            obj[f"{p}was_empty"] = bool(ent["was_empty"])
            obj[f"{p}orig_mat"] = ent["orig_mat"]
            obj[f"{p}copied_mat"] = ent["copied_mat"]
            obj[f"{p}rig_id"] = str(ent["rig_id"]) if ent["rig_id"] is not None else ""
            obj[f"{p}owner_obj"] = ent["owner_obj"]
        obj[own_mod.KEY_RECV_SLOT_COUNT] = len(kept_entries)
        obj[own_mod.KEY_RECV_RIG_ID] = str(kept_entries[0]["rig_id"] or "")
        obj[own_mod.KEY_RECV_OWNER_OBJ] = kept_entries[0]["owner_obj"]
    else:
        for k in (own_mod.KEY_RECV_RIG_ID, own_mod.KEY_RECV_OWNER_OBJ, own_mod.KEY_RECV_SLOT_COUNT):
            if k in obj:
                del obj[k]

    if copied_mat is not None:
        try:
            if bool(copied_mat.get(own_mod.KEY_MAT_MANAGED)) and copied_mat.users == 0:
                bpy.data.materials.remove(copied_mat)
        except ReferenceError:
            pass


def rollback_receiver_splice_journal(
    journal: dict | None,
    *,
    rig_id: str,
    owner_obj,
) -> None:
    """Undo newly applied receiver splices and isolated copies recorded in journal."""
    if not journal:
        return
    for mat in reversed(journal.get("modified_mats", ())):
        try:
            if own_mod._is_valid_datablock(mat):
                unsplice_caustics_from_material(
                    mat, rig_id=rig_id, owner_obj=owner_obj, check_owner=True
                )
        except Exception as exc:  # noqa: BLE001
            _log.debug("Failed unsplicing material during journal rollback: %s", exc)
    for obj, s_idx, copied in reversed(journal.get("created_copies", ())):
        try:
            if own_mod._is_valid_datablock(obj):
                _restore_single_slot_copy(obj, s_idx, copied, rig_id, owner_obj)
        except Exception as exc:  # noqa: BLE001
            _log.debug("Failed restoring isolated slot copy during journal rollback: %s", exc)


def apply_receiver_splices(
    *,
    water_obj,
    floor_obj,
    rig_id: str,
    splice_floor: bool,
    floor_shader_projection: bool,
    receiver_collection,
    target_materials,
    splice_ng_full,
    splice_ng_absorb,
    assignments=None,
    plan_warnings=None,
    journal_out: dict | None = None,
) -> tuple[int, list[str]]:
    """Run read-only preflight (or reuse precomputed plan), then splice with rollback on error."""
    if assignments is None:
        assignments, warnings = _plan_receiver_assignments(
            water_obj=water_obj,
            floor_obj=floor_obj,
            splice_floor=splice_floor,
            floor_shader_projection=floor_shader_projection,
            receiver_collection=receiver_collection,
            target_materials=target_materials,
            rig_id=rig_id,
        )
    else:
        warnings = list(plan_warnings or ())
    if not assignments:
        return 0, warnings

    spliced_count = 0
    modified_mats: list = []
    created_copies: list[tuple] = []  # (obj, slot_idx, copied_mat)

    try:
        for item in assignments:
            ng = splice_ng_full if item["shader_projection_enabled"] else splice_ng_absorb
            if ng is None:
                continue
            if item["kind"] == "in_place":
                mat = item["mat"]
                if getattr(mat, "node_tree", None) is None:
                    warnings.append(f"Skipped non-node material '{mat.name}'.")
                    continue
                if not find_active_surface_bsdf_targets(mat.node_tree):
                    warnings.append(
                        f"Skipped material '{mat.name}': no reachable top-level BSDF on Cycles Surface output."
                    )
                    continue
                ok, w_list = splice_caustics_into_material(mat, ng, rig_id=rig_id, owner_obj=water_obj)
                warnings.extend(w_list)
                if ok:
                    modified_mats.append(mat)
                    spliced_count += 1
            else:
                obj = item["obj"]
                slot_idx = item["slot_idx"]
                orig_mat = item["mat"]
                if getattr(orig_mat, "node_tree", None) is None:
                    warnings.append(f"Skipped non-node material '{orig_mat.name}' on '{obj.name}'.")
                    continue
                if not find_active_surface_bsdf_targets(orig_mat.node_tree):
                    warnings.append(
                        f"Skipped material '{orig_mat.name}' on '{obj.name}': no reachable top-level BSDF."
                    )
                    continue
                copied, is_new = _isolate_object_slot_copy(obj, slot_idx, orig_mat, rig_id, water_obj)
                if is_new:
                    created_copies.append((obj, slot_idx, copied))
                ok, w_list = splice_caustics_into_material(copied, ng, rig_id=rig_id, owner_obj=water_obj)
                warnings.extend(w_list)
                if ok:
                    modified_mats.append(copied)
                    spliced_count += 1
                elif is_new:
                    _restore_single_slot_copy(obj, slot_idx, copied, rig_id, water_obj)
                    created_copies.pop()
    except Exception:
        # Roll back mutations made during this splice pass in reverse order and purge 0-user copies.
        for mat in reversed(modified_mats):
            try:
                unsplice_caustics_from_material(mat, rig_id=rig_id, owner_obj=water_obj, check_owner=True)
            except Exception as exc:  # noqa: BLE001
                _log.debug("Failed unsplicing material '%s' during rollback: %s", mat.name, exc)
        for obj, s_idx, copied in reversed(created_copies):
            try:
                _restore_single_slot_copy(obj, s_idx, copied, rig_id, water_obj)
            except Exception as exc:  # noqa: BLE001
                _log.debug("Failed restoring isolated copy on '%s' during rollback: %s", obj.name, exc)
        raise

    if journal_out is not None:
        journal_out["modified_mats"] = list(modified_mats)
        journal_out["created_copies"] = list(created_copies)
    return spliced_count, warnings
