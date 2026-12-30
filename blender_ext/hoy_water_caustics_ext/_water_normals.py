"""Open-sheet water normal checks, collection mesh iteration, and domain center resolution."""

from __future__ import annotations

import logging
import math
from collections import deque

import bpy
from mathutils import Vector

from . import _rig_ownership as own_mod

_log = logging.getLogger(__name__)


def _obj_ptr(obj) -> int | None:
    try:
        return obj.as_pointer() if hasattr(obj, "as_pointer") else id(obj)
    except ReferenceError:
        return None


def _is_collectable_mesh(obj) -> bool:
    if not own_mod.is_obj_live(obj) or getattr(obj, "type", None) != "MESH":
        return False
    return not (
        obj.get(own_mod.KEY_GOBO_RIG_ID)
        or obj.get(own_mod.KEY_GOBO_OWNER_OBJ) is not None
    )


def iter_collection_mesh_objects(collection, *, exclude_objs=()) -> list:
    """Recursively collect live MESH objects from collection via objects and children."""
    if collection is None:
        return []
    exclude_ptrs = {
        ptr
        for o in exclude_objs
        if o is not None and (ptr := _obj_ptr(o)) is not None
    }
    visited_cols: set[int] = set()
    visited_objs: set[int] = set()
    result: list = []

    def _walk(col) -> None:
        if col is None:
            return
        c_key = _obj_ptr(col)
        if c_key is None or c_key in visited_cols:
            return
        visited_cols.add(c_key)

        for obj in list(getattr(col, "objects", ())):
            if obj is None:
                continue
            o_key = _obj_ptr(obj)
            if o_key is None or o_key in visited_objs or o_key in exclude_ptrs:
                continue
            visited_objs.add(o_key)
            if _is_collectable_mesh(obj):
                result.append(obj)

        for child in list(getattr(col, "children", ())):
            _walk(child)

    _walk(collection)
    return result


def _hide_managed_gn_modifiers(water_obj, sn) -> list[tuple[object, bool]]:
    hidden_mods: list[tuple[object, bool]] = []
    mods = getattr(water_obj, "modifiers", None)
    if mods is None:
        return hidden_mods
    for mod in mods:
        ng = getattr(mod, "node_group", None)
        if (
            getattr(mod, "type", "") == "NODES"
            and sn._is_managed_or_legacy_gn_group(ng)
            and getattr(mod, "show_viewport", False)
        ):
            hidden_mods.append((mod, True))
            mod.show_viewport = False
    return hidden_mods


def _ray_cast_water_z(water_obj, cx: float, cy: float, depsgraph, sn) -> float | None:
    from mathutils.bvhtree import BVHTree

    hidden_mods = _hide_managed_gn_modifiers(water_obj, sn)
    try:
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
                    return float(hit_loc.z)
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
    return None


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

    hit_z = _ray_cast_water_z(water_obj, cx, cy, depsgraph, sn)
    return cx, cy, (hit_z if hit_z is not None else fallback_z)


def _build_mesh_poly_topology(mesh, mw, norm_mat) -> tuple[dict, list, list, list]:
    world_verts = [mw @ v.co for v in mesh.vertices]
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
        poly_world_nz.append(float(nw.z / nlen) if nlen > 1e-12 else 0.0)

        area = 0.0
        if n_v >= 3:
            v0 = world_verts[verts[0]]
            for i in range(1, n_v - 1):
                e1 = world_verts[verts[i]] - v0
                e2 = world_verts[verts[i + 1]] - v0
                area += 0.5 * e1.cross(e2).length
        poly_world_area.append(area)

    return edge_to_polys, poly_edges, poly_world_nz, poly_world_area


def _find_edge_components(num_polys: int, poly_edges: list, edge_to_polys: dict) -> list[list[int]]:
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
    return components


def _select_downward_open_polys(
    components: list[list[int]],
    poly_edges: list,
    poly_world_nz: list[float],
    poly_world_area: list[float],
) -> tuple[bool, list[int]]:
    any_open_sheet = False
    polys_to_flip: list[int] = []

    for comp in components:
        comp_edge_counts: dict[tuple[int, int], int] = {}
        for idx in comp:
            for ek in poly_edges[idx]:
                comp_edge_counts[ek] = comp_edge_counts.get(ek, 0) + 1
        # A closed manifold component has exactly 2 incident faces on every edge; NEVER flip it.
        if comp_edge_counts and all(cnt == 2 for cnt in comp_edge_counts.values()):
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

    return any_open_sheet, polys_to_flip


def _flip_blocker_warning(water_obj, mesh) -> str | None:
    if getattr(mesh, "library", None) is not None:
        return (
            f"Open water sheet '{water_obj.name}' has downward (-Z) normals, but its mesh "
            "is library-linked and cannot be edited in place."
        )
    if getattr(mesh, "users", 1) > 1:
        return (
            f"Open water sheet '{water_obj.name}' has downward (-Z) normals on a shared mesh "
            f"(users={mesh.users}); make it single-user before flipping normals."
        )
    if getattr(water_obj, "mode", "OBJECT") == "EDIT" or getattr(mesh, "is_editmode", False):
        return (
            f"Open water sheet '{water_obj.name}' has downward (-Z) normals, but is currently "
            "in Edit Mode; exit Edit Mode before auto-flipping normals."
        )
    return None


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
    edge_to_polys, poly_edges, poly_world_nz, poly_world_area = _build_mesh_poly_topology(
        mesh, water_obj.matrix_world, norm_mat
    )
    components = _find_edge_components(len(mesh.polygons), poly_edges, edge_to_polys)
    any_open_sheet, polys_to_flip = _select_downward_open_polys(
        components, poly_edges, poly_world_nz, poly_world_area
    )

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

    blocker = _flip_blocker_warning(water_obj, mesh)
    if blocker is not None:
        result["warning"] = blocker
        return result

    for idx in polys_to_flip:
        mesh.polygons[idx].flip()
    mesh.update()
    result["flipped_polygons"] = len(polys_to_flip)
    return result
