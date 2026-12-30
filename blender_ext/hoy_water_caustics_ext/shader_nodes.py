"""Cycles water shader, sharp adaptive AREA gobo, Beer-Lambert floor, and rig assembly."""

from __future__ import annotations

import logging
import math

import bpy
from mathutils import Vector

from . import _light_linking as ll_mod
from ._exr_assets import (
    _bicubic_upsample_2d,
    _is_managed_or_legacy_gn_group,
    configure_image_user,
    load_or_refresh_exr_sequence,
    load_or_refresh_exr_single,
    reload_managed_sequence_images,
    sample_mesh_surface_height,
    validate_declared_exr_assets,
)
from ._gobo_light import (
    MIN_GPU_SAFE_SPREAD_DEG,
    _collect_gobo_scene_corners,
    _copy_idprop_value,
    _restore_gobo_state,
    _snapshot_gobo_state,
    build_or_update_gobo_light,
)
from ._rig_apply import apply_water_caustic_rig
from ._rig_preflight import (
    _MANAGED_IMG_PREFIX,
    _MAX_WATER_SUBDIV_FACES,
    _PROJECTION_MODES,
    _WATER_SHADER_STYLES,
    _ensure_water_subsurf,
    _same_mod,
)
from ._water_materials import (
    _extract_orig_base_and_roughness,
    _get_or_create_managed_material,
    build_floor_material,
    build_water_material,
)

_log = logging.getLogger(__name__)

NODE_SHADOW_BYPASS = "HoY_ShadowBypassEnable"
NODE_CAUSTIC_STRENGTH = "HoY_CausticStrength"
NODE_WATER_CAUSTIC_STRENGTH = "HoY_Water_Caustic_Strength"
NODE_CAUSTIC_GOLDEN_MIX = "HoY_Caustic_Golden_Mix"
NODE_CAUSTIC_SHIFT_X = "HoY_Caustic_Shift_X"
NODE_CAUSTIC_SHIFT_Y = "HoY_Caustic_Shift_Y"
NODE_CAUSTIC_SHIFT2_X = "HoY_Caustic_Shift2_X"
NODE_CAUSTIC_SHIFT2_Y = "HoY_Caustic_Shift2_Y"
NODE_CAUSTIC_CONTRAST = "HoY_Caustic_Contrast"
NODE_CAUSTIC_CAMERA_MAX_PEAK = "HoY_Caustic_Camera_Max_Peak"
NODE_ABSORPTION_RGB = "HoY_AbsorptionRGB"
NODE_ABSORPTION_DENSITY = "HoY_AbsorptionDensity"
_MIN_NEG_SZ = 0.05
_GOBO_MIN_NEG_SZ = 0.05
_MAX_XY_LEN = math.sqrt(1.0 - _MIN_NEG_SZ * _MIN_NEG_SZ)
_KEY_MAT_RIG_ID = "hoy_water_rig_id"
_KEY_IMG_RIG_ID = "hoy_water_rig_id"

__all__ = [
    "MIN_GPU_SAFE_SPREAD_DEG",
    "NODE_ABSORPTION_DENSITY",
    "NODE_ABSORPTION_RGB",
    "NODE_CAUSTIC_CAMERA_MAX_PEAK",
    "NODE_CAUSTIC_CONTRAST",
    "NODE_CAUSTIC_GOLDEN_MIX",
    "NODE_CAUSTIC_SHIFT2_X",
    "NODE_CAUSTIC_SHIFT2_Y",
    "NODE_CAUSTIC_SHIFT_X",
    "NODE_CAUSTIC_SHIFT_Y",
    "NODE_CAUSTIC_STRENGTH",
    "NODE_SHADOW_BYPASS",
    "NODE_WATER_CAUSTIC_STRENGTH",
    "_GOBO_MIN_NEG_SZ",
    "_KEY_IMG_RIG_ID",
    "_KEY_MAT_RIG_ID",
    "_MANAGED_IMG_PREFIX",
    "_MAX_WATER_SUBDIV_FACES",
    "_MAX_XY_LEN",
    "_MIN_NEG_SZ",
    "_PROJECTION_MODES",
    "_WATER_SHADER_STYLES",
    "_bicubic_upsample_2d",
    "_build_in_bounds_mask",
    "_clamp_low_sun_dir",
    "_clear_node_tree",
    "_collect_gobo_scene_corners",
    "_copy_idprop_value",
    "_effective_sun_energy",
    "_ensure_node_tree",
    "_ensure_water_subsurf",
    "_extract_orig_base_and_roughness",
    "_get_or_create_managed_material",
    "_is_managed_or_legacy_gn_group",
    "_new_math",
    "_new_mix_rgba",
    "_normalize_sun_dir",
    "_orthonormal_basis_from_sun",
    "_refract_sun_dir_snell",
    "_restore_gobo_state",
    "_same_mod",
    "_snapshot_gobo_state",
    "_sock_by_name_type",
    "_sun_dir_from_object",
    "_world_bbox_corners",
    "_world_domain_center_and_z",
    "_world_xy_uv_nodes",
    "apply_water_caustic_rig",
    "build_floor_material",
    "build_or_update_gobo_light",
    "build_spliced_water_material",
    "build_water_material",
    "configure_h3_safe_cycles",
    "configure_image_user",
    "ensure_open_water_upward_normals",
    "ll_mod",
    "load_or_refresh_exr_sequence",
    "load_or_refresh_exr_single",
    "reload_managed_sequence_images",
    "resolve_domain_center_and_z",
    "sample_mesh_surface_height",
    "sync_caustic_lighting_controls",
    "validate_declared_exr_assets",
]


def resolve_domain_center_and_z(
    water_obj,
    *,
    center_xy: tuple[float, float] | None = None,
    use_top_z: bool = False,
    depsgraph=None,
) -> tuple[float, float, float]:
    """Resolve world (cx, cy, z_water), optionally overriding (cx, cy) via vertical ray cast."""
    from . import _caustic_splice as cs_mod

    return cs_mod.resolve_domain_center_and_z(
        water_obj, center_xy=center_xy, use_top_z=use_top_z, depsgraph=depsgraph
    )


def ensure_open_water_upward_normals(water_obj, *, fix: bool = False) -> dict:
    """Detect (and optionally flip) inverted open-sheet water components to +Z world normal."""
    from . import _caustic_splice as cs_mod

    return cs_mod.ensure_open_water_upward_normals(water_obj, fix=fix)


def build_spliced_water_material(*args, **kwargs):
    """Clone canonical water material and splice BasinFX normals/displacement/foam/bypass."""
    from . import _caustic_splice as cs_mod

    return cs_mod.build_spliced_water_material(*args, **kwargs)


def sync_caustic_lighting_controls(*args, **kwargs) -> dict:
    """Synchronize managed caustic rig controls & gobos to a lighting preset."""
    from . import _lighting_sync as ls_mod

    return ls_mod.sync_caustic_lighting_controls(*args, **kwargs)


def _ensure_node_tree(id_block):
    """Return node_tree without accessing .use_nodes when node_tree already exists."""
    nt = getattr(id_block, "node_tree", None)
    if nt is not None:
        return nt
    if hasattr(id_block, "use_nodes"):
        id_block.use_nodes = True
    return id_block.node_tree


def _clear_node_tree(nt) -> None:
    nt.nodes.clear()


def _sock_by_name_type(sockets, name: str, sock_type: str):
    for s in sockets:
        if s.name == name and s.type == sock_type:
            return s
    for s in sockets:
        if s.name == name:
            return s
    raise KeyError(f"Socket '{name}' ({sock_type}) not found")


def _new_math(nt, op: str, *, location=(0, 0), clamp: bool = False):
    node = nt.nodes.new("ShaderNodeMath")
    node.operation = op
    node.use_clamp = clamp
    node.location = location
    return node


def _new_mix_rgba(nt, *, location=(0, 0), clamp_factor: bool = True):
    node = nt.nodes.new("ShaderNodeMix")
    node.data_type = "RGBA"
    node.clamp_factor = clamp_factor
    node.location = location
    return node


def configure_h3_safe_cycles(scene, *, cpu_only: bool = False) -> None:
    """Apply Cycles settings suitable for reproducible linear HDR water caustic renders."""
    scene.render.engine = "CYCLES"
    for owner in (scene.render, scene.cycles):
        if hasattr(owner, "use_texture_cache"):
            owner.use_texture_cache = False
        if hasattr(owner, "use_auto_generate_texture_cache"):
            owner.use_auto_generate_texture_cache = False
        if hasattr(owner, "use_persistent_data"):
            owner.use_persistent_data = True

    img_settings = scene.render.image_settings
    if hasattr(img_settings, "compression"):
        img_settings.compression = 0

    cycles = scene.cycles
    if hasattr(cycles, "caustics_reflective"):
        cycles.caustics_reflective = False
    if hasattr(cycles, "caustics_refractive"):
        cycles.caustics_refractive = False
    if hasattr(cycles, "use_denoising"):
        cycles.use_denoising = True
    if hasattr(cycles, "denoiser"):
        try:
            cycles.denoiser = "OPENIMAGEDENOISE"
        except (TypeError, ValueError) as exc:
            _log.debug("Failed setting Cycles denoiser: %s", exc)
    if hasattr(cycles, "denoising_prefilter"):
        try:
            cycles.denoising_prefilter = "FAST"
        except (TypeError, ValueError) as exc:
            _log.debug("Failed setting denoising_prefilter: %s", exc)
    if hasattr(cycles, "denoising_use_gpu"):
        cycles.denoising_use_gpu = not bool(cpu_only)

    try:
        scene.view_settings.view_transform = "AgX"
    except (TypeError, ValueError):
        try:
            scene.view_settings.view_transform = "Standard"
        except (TypeError, ValueError) as exc:
            _log.debug("Failed setting view_transform: %s", exc)


def _world_bbox_corners(obj) -> list[Vector]:
    mw = obj.matrix_world
    return [mw @ Vector(corner) for corner in obj.bound_box]


def _eval_mesh_world_verts(water_obj, hidden_mods: list) -> list[Vector] | None:
    world_verts = None
    eval_obj = None
    used_to_mesh = False
    try:
        if hasattr(bpy.context, "evaluated_depsgraph_get"):
            if hidden_mods and getattr(bpy.context, "view_layer", None) is not None:
                bpy.context.view_layer.update()
            depsgraph = bpy.context.evaluated_depsgraph_get()
            eval_obj = water_obj.evaluated_get(depsgraph)
            eval_mesh = eval_obj.to_mesh()
            used_to_mesh = True
            if eval_mesh is not None and len(eval_mesh.vertices) > 0:
                mw = eval_obj.matrix_world
                world_verts = [mw @ v.co for v in eval_mesh.vertices]
    except Exception as exc:  # noqa: BLE001
        _log.debug("Evaluated mesh vertex lookup failed: %s", exc)
        world_verts = None
    finally:
        if used_to_mesh and eval_obj is not None:
            try:
                eval_obj.to_mesh_clear()
            except Exception as exc:  # noqa: BLE001
                _log.debug("to_mesh_clear failed: %s", exc)
    if world_verts is None and getattr(water_obj, "data", None) is not None:
        verts = getattr(water_obj.data, "vertices", None)
        if verts is not None and len(verts) > 0:
            mw = water_obj.matrix_world
            world_verts = [mw @ v.co for v in verts]
    return world_verts


def _world_domain_center_and_z(water_obj, *, use_top_z: bool = False) -> tuple[float, float, float]:
    """Compute world-space domain center and waterline from evaluated mesh vertices."""
    hidden_mods: list[tuple[object, bool]] = []
    try:
        for mod in getattr(water_obj, "modifiers", None) or ():
            ng = getattr(mod, "node_group", None)
            if (
                getattr(mod, "type", "") == "NODES"
                and _is_managed_or_legacy_gn_group(ng)
                and getattr(mod, "show_viewport", False)
            ):
                hidden_mods.append((mod, True))
                mod.show_viewport = False
        if getattr(water_obj, "type", None) == "MESH":
            world_verts = _eval_mesh_world_verts(water_obj, hidden_mods)
            if world_verts:
                cx = 0.5 * (min(v.x for v in world_verts) + max(v.x for v in world_verts))
                cy = 0.5 * (min(v.y for v in world_verts) + max(v.y for v in world_verts))
                if use_top_z:
                    z_water = max(v.z for v in world_verts)
                else:
                    z_water = 0.5 * (min(v.z for v in world_verts) + max(v.z for v in world_verts))
                return float(cx), float(cy), float(z_water)
    finally:
        for mod, prev_vis in hidden_mods:
            mod.show_viewport = prev_vis
        if hidden_mods and getattr(bpy.context, "view_layer", None) is not None:
            bpy.context.view_layer.update()
    corners = _world_bbox_corners(water_obj)
    cx = 0.5 * (min(c.x for c in corners) + max(c.x for c in corners))
    cy = 0.5 * (min(c.y for c in corners) + max(c.y for c in corners))
    z_water = max(c.z for c in corners) if (use_top_z and corners) else sum(c.z for c in corners) / max(len(corners), 1)
    return float(cx), float(cy), float(z_water)


def _clamp_low_sun_dir(v: Vector) -> Vector:
    if v.length < 1e-8:
        return Vector((0.25, -0.20, -0.947)).normalized()
    v = v.normalized()
    if v.z > -_MIN_NEG_SZ:
        xy_len = math.hypot(v.x, v.y)
        if xy_len > 1e-8:
            scale = _MAX_XY_LEN / xy_len
            v = Vector((v.x * scale, v.y * scale, -_MIN_NEG_SZ))
        else:
            v = Vector((0.0, 0.0, -1.0))
    return v


def _normalize_sun_dir(raw_dir) -> Vector:
    return _clamp_low_sun_dir(Vector((float(raw_dir[0]), float(raw_dir[1]), float(raw_dir[2]))))


def _sun_dir_from_object(sun_obj) -> Vector:
    return _clamp_low_sun_dir(sun_obj.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0)))


def _effective_sun_energy(sun_obj, fallback_energy: float) -> float:
    if sun_obj is None or sun_obj.type != "LIGHT" or sun_obj.data.type != "SUN":
        return float(fallback_energy)
    sun_data = sun_obj.data
    base_energy = float(sun_data.energy)
    nt = getattr(sun_data, "node_tree", None)
    if nt is None:
        return base_energy
    emission_scale = 1.0
    for node in nt.nodes:
        if node.type != "OUTPUT_LIGHT":
            continue
        surf = node.inputs.get("Surface")
        if surf and surf.is_linked:
            src = surf.links[0].from_node
            if src.type == "EMISSION":
                str_sock = src.inputs.get("Strength")
                if str_sock is not None and not str_sock.is_linked:
                    emission_scale = float(str_sock.default_value)
        break
    return base_energy * emission_scale


def _refract_sun_dir_snell(s_hat: Vector, ior: float) -> Vector:
    eta = 1.0 / max(float(ior), 1.0)
    cos_i = -s_hat.z
    k = 1.0 - eta * eta * (1.0 - cos_i * cos_i)
    if k <= 0.0:
        return Vector((0.0, 0.0, -1.0))
    return Vector((eta * s_hat.x, eta * s_hat.y, -math.sqrt(k))).normalized()


def _orthonormal_basis_from_sun(s_hat: Vector) -> tuple[Vector, Vector, Vector]:
    e_z = (-s_hat).normalized()
    ref = Vector((0.0, 0.0, 1.0))
    if abs(e_z.dot(ref)) > 0.99:
        ref = Vector((0.0, 1.0, 0.0))
    e_x = ref.cross(e_z).normalized()
    e_y = e_z.cross(e_x).normalized()
    return e_x, e_y, e_z


def _world_xy_uv_nodes(nt, cx: float, cy: float, domain_size_m: float, *, x_base=(-900, 0)):
    """Create world-XY UV mapping nodes returning (geo_node, sep_node, u_sock, v_sock)."""
    x0, y0 = x_base
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    geo.location = (x0, y0)
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (x0 + 180, y0)
    nt.links.new(geo.outputs["Position"], sep.inputs["Vector"])

    sub_x = _new_math(nt, "SUBTRACT", location=(x0 + 360, y0 + 100))
    sub_x.inputs[1].default_value = float(cx)
    nt.links.new(sep.outputs["X"], sub_x.inputs[0])
    div_x = _new_math(nt, "DIVIDE", location=(x0 + 520, y0 + 100))
    div_x.inputs[1].default_value = float(domain_size_m)
    nt.links.new(sub_x.outputs["Value"], div_x.inputs[0])
    add_u = _new_math(nt, "ADD", location=(x0 + 680, y0 + 100))
    add_u.inputs[1].default_value = 0.5
    nt.links.new(div_x.outputs["Value"], add_u.inputs[0])

    sub_y = _new_math(nt, "SUBTRACT", location=(x0 + 360, y0 - 80))
    sub_y.inputs[1].default_value = float(cy)
    nt.links.new(sep.outputs["Y"], sub_y.inputs[0])
    div_y = _new_math(nt, "DIVIDE", location=(x0 + 520, y0 - 80))
    div_y.inputs[1].default_value = float(domain_size_m)
    nt.links.new(sub_y.outputs["Value"], div_y.inputs[0])
    add_v = _new_math(nt, "ADD", location=(x0 + 680, y0 - 80))
    add_v.inputs[1].default_value = 0.5
    nt.links.new(div_y.outputs["Value"], add_v.inputs[0])
    return geo, sep, add_u.outputs["Value"], add_v.outputs["Value"]


def _build_in_bounds_mask(nt, u_sock, v_sock, *, location=(0, 0)):
    """Return float socket equal to 1.0 iff u in [0, 1] and v in [0, 1]."""
    x0, y0 = location
    u_ge = _new_math(nt, "GREATER_THAN", location=(x0, y0 + 80))
    u_ge.inputs[1].default_value = 0.0
    nt.links.new(u_sock, u_ge.inputs[0])
    u_le = _new_math(nt, "LESS_THAN", location=(x0, y0 - 20))
    u_le.inputs[1].default_value = 1.0
    nt.links.new(u_sock, u_le.inputs[0])
    v_ge = _new_math(nt, "GREATER_THAN", location=(x0, y0 - 120))
    v_ge.inputs[1].default_value = 0.0
    nt.links.new(v_sock, v_ge.inputs[0])
    v_le = _new_math(nt, "LESS_THAN", location=(x0, y0 - 220))
    v_le.inputs[1].default_value = 1.0
    nt.links.new(v_sock, v_le.inputs[0])

    m1 = _new_math(nt, "MULTIPLY", location=(x0 + 180, y0 + 20))
    nt.links.new(u_ge.outputs["Value"], m1.inputs[0])
    nt.links.new(u_le.outputs["Value"], m1.inputs[1])
    m2 = _new_math(nt, "MULTIPLY", location=(x0 + 180, y0 - 160))
    nt.links.new(v_ge.outputs["Value"], m2.inputs[0])
    nt.links.new(v_le.outputs["Value"], m2.inputs[1])
    m_all = _new_math(nt, "MULTIPLY", location=(x0 + 360, y0 - 70))
    nt.links.new(m1.outputs["Value"], m_all.inputs[0])
    nt.links.new(m2.outputs["Value"], m_all.inputs[1])
    return m_all.outputs["Value"]
