"""Geometry Nodes Simulation Zone ripple rig builder for Blender 5.2."""

from __future__ import annotations

import logging
import math

import bpy

from . import _rig_ownership as own_mod

_log = logging.getLogger(__name__)

GN_GROUP_NAME = "HoY_GN_Ripples"
GN_MOD_NAME = "HoY_GN_Ripples"
GN_SPRAY_GROUP_NAME = "HoY_GN_SplashSpray"
GN_SPRAY_GROUP_PERIODIC = "HoY_GN_SplashSpray_Periodic"
GN_SPRAY_GROUP_BOUNDED = "HoY_GN_SplashSpray_Bounded"
GN_SPRAY_MOD_NAME = "HoY_GN_SplashSpray"
_KEY_MANAGED_NG = "hoy_water_managed_ng"
_KEY_GROUP_KIND = "hoy_water_group_kind"
_KEY_GRAPH_VERSION = "hoy_water_graph_version"
_SPRAY_GRAPH_VERSION = 7
MAX_SPRAY_CANDIDATES = 500_000
_SPRAY_DROPLET_MAT_NAME = "HoY_SprayDropletMat"
_REQUIRED_SPRAY_INPUT_TYPES: dict[str, str] = {
    "Geometry": "NodeSocketGeometry",
    "Foam Image": "NodeSocketImage",
    "Domain Center X": "NodeSocketFloat",
    "Domain Center Y": "NodeSocketFloat",
    "Domain Size": "NodeSocketFloat",
    "Active Radius": "NodeSocketFloat",
    "Start Frame": "NodeSocketInt",
    "Num Frames": "NodeSocketInt",
    "Loop Sequence": "NodeSocketBool",
    "Spray Density": "NodeSocketFloat",
    "Splash Threshold": "NodeSocketFloat",
    "Launch Speed": "NodeSocketFloat",
    "Gravity": "NodeSocketFloat",
    "Droplet Radius": "NodeSocketFloat",
    "Lifetime": "NodeSocketFloat",
}
_REQUIRED_SPRAY_INPUTS = frozenset(_REQUIRED_SPRAY_INPUT_TYPES.keys())
_LEGACY_RIPPLE_INPUTS = frozenset({
    "Geometry",
    "Stiffness",
    "Damping",
    "Drop Amplitude",
    "Drop Radius",
    "Pulse Freq Hz",
    "Use Ambient Pulse",
    "Emitter Object",
})


def _is_managed_or_legacy_ripple_group(ng) -> bool:
    if ng is None:
        return False
    if bool(ng.get(_KEY_MANAGED_NG)) and ng.get(_KEY_GROUP_KIND) == "ripples":
        return True
    name = str(getattr(ng, "name", ""))
    if name == GN_GROUP_NAME or name.startswith(f"{GN_GROUP_NAME}."):
        in_names = {
            item.name
            for item in ng.interface.items_tree
            if getattr(item, "in_out", None) == "INPUT"
        }
        return _LEGACY_RIPPLE_INPUTS.issubset(in_names)
    return False


_MISSING = object()


def _get_mod_input(mod, socket_identifier: str, default=None):
    props = getattr(mod, "properties", None)
    if props is None:
        return default
    inputs = getattr(props, "inputs", None)
    if inputs is None:
        return default
    sock_prop = getattr(inputs, socket_identifier, None)
    if sock_prop is None:
        return default
    if hasattr(sock_prop, "value"):
        return sock_prop.value
    return default


def _set_mod_input(mod, socket_identifier: str, value) -> None:
    props = getattr(mod, "properties", None)
    if props is None:
        return
    inputs = getattr(props, "inputs", None)
    if inputs is None:
        return
    sock_prop = getattr(inputs, socket_identifier, None)
    if sock_prop is None:
        return
    if hasattr(sock_prop, "value"):
        sock_prop.value = value


def _build_ripple_node_group(name: str = GN_GROUP_NAME):
    fallback_name = f"{name}_HoY"
    for cand in (name, fallback_name):
        existing = bpy.data.node_groups.get(cand)
        if _is_managed_or_legacy_ripple_group(existing):
            existing[_KEY_MANAGED_NG] = True
            existing[_KEY_GROUP_KIND] = "ripples"
            return existing
    for existing in bpy.data.node_groups:
        if bool(existing.get(_KEY_MANAGED_NG)) and existing.get(_KEY_GROUP_KIND) == "ripples":
            return existing

    target_name = name if bpy.data.node_groups.get(name) is None else fallback_name
    ng = bpy.data.node_groups.new(target_name, "GeometryNodeTree")
    ng[_KEY_MANAGED_NG] = True
    ng[_KEY_GROUP_KIND] = "ripples"

    # Interface sockets
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    s_stiff = ng.interface.new_socket("Stiffness", in_out="INPUT", socket_type="NodeSocketFloat")
    s_stiff.default_value = 0.85
    s_stiff.min_value = 0.05
    s_stiff.max_value = 1.8

    s_damp = ng.interface.new_socket("Damping", in_out="INPUT", socket_type="NodeSocketFloat")
    s_damp.default_value = 0.97
    s_damp.min_value = 0.5
    s_damp.max_value = 1.0

    s_amp = ng.interface.new_socket("Drop Amplitude", in_out="INPUT", socket_type="NodeSocketFloat")
    s_amp.default_value = 0.025
    s_amp.min_value = -10.0
    s_amp.max_value = 10.0

    s_rad = ng.interface.new_socket("Drop Radius", in_out="INPUT", socket_type="NodeSocketFloat")
    s_rad.default_value = 0.20
    s_rad.min_value = 0.001
    s_rad.max_value = 100.0

    s_freq = ng.interface.new_socket("Pulse Freq Hz", in_out="INPUT", socket_type="NodeSocketFloat")
    s_freq.default_value = 2.0
    s_freq.min_value = 0.0
    s_freq.max_value = 60.0

    s_amb = ng.interface.new_socket("Use Ambient Pulse", in_out="INPUT", socket_type="NodeSocketBool")
    s_amb.default_value = True

    ng.interface.new_socket("Emitter Object", in_out="INPUT", socket_type="NodeSocketObject")

    nodes = ng.nodes
    links = ng.links

    g_in = nodes.new("NodeGroupInput")
    g_in.location = (-1400, 0)
    g_out = nodes.new("NodeGroupOutput")
    g_out.location = (1350, 0)

    # Pre-zone: subdivide meshes with < 16 vertices (Level=6).
    dom_size = nodes.new("GeometryNodeAttributeDomainSize")
    dom_size.component = "MESH"
    dom_size.location = (-1180, -180)
    links.new(g_in.outputs["Geometry"], dom_size.inputs["Geometry"])

    cmp_low = nodes.new("FunctionNodeCompare")
    cmp_low.data_type = "INT"
    cmp_low.operation = "LESS_THAN"
    cmp_low.location = (-1000, -180)
    cmp_low.inputs["B"].default_value = 16
    links.new(dom_size.outputs["Point Count"], cmp_low.inputs["A"])

    subdiv = nodes.new("GeometryNodeSubdivideMesh")
    subdiv.location = (-1000, 60)
    subdiv.inputs["Level"].default_value = 6
    links.new(g_in.outputs["Geometry"], subdiv.inputs["Mesh"])

    sw_geo = nodes.new("GeometryNodeSwitch")
    sw_geo.input_type = "GEOMETRY"
    sw_geo.location = (-820, 0)
    links.new(cmp_low.outputs["Result"], sw_geo.inputs["Switch"])
    links.new(g_in.outputs["Geometry"], sw_geo.inputs["False"])
    links.new(subdiv.outputs["Mesh"], sw_geo.inputs["True"])

    # Pre-init "hoy_h" = 0.0 and "hoy_v" = 0.0 (POINT, FLOAT).
    init_h = nodes.new("GeometryNodeStoreNamedAttribute")
    init_h.data_type = "FLOAT"
    init_h.domain = "POINT"
    init_h.location = (-640, 0)
    init_h.inputs["Name"].default_value = "hoy_h"
    init_h.inputs["Value"].default_value = 0.0
    links.new(sw_geo.outputs["Output"], init_h.inputs["Geometry"])

    init_v = nodes.new("GeometryNodeStoreNamedAttribute")
    init_v.data_type = "FLOAT"
    init_v.domain = "POINT"
    init_v.location = (-460, 0)
    init_v.inputs["Name"].default_value = "hoy_v"
    init_v.inputs["Value"].default_value = 0.0
    links.new(init_h.outputs["Geometry"], init_v.inputs["Geometry"])

    # Simulation Zone
    sim_in = nodes.new("GeometryNodeSimulationInput")
    sim_in.location = (-260, 0)
    sim_out = nodes.new("GeometryNodeSimulationOutput")
    sim_out.location = (760, 0)
    sim_in.pair_with_output(sim_out)

    links.new(init_v.outputs["Geometry"], sim_in.inputs["Geometry"])

    # Capture pre-step hoy_h and hoy_v (create capture_items BEFORE linking!).
    cap = nodes.new("GeometryNodeCaptureAttribute")
    cap.domain = "POINT"
    cap.capture_items.new("FLOAT", "hoy_h")
    cap.capture_items.new("FLOAT", "hoy_v")
    cap.location = (-40, 0)
    links.new(sim_in.outputs["Geometry"], cap.inputs["Geometry"])

    in_h = nodes.new("GeometryNodeInputNamedAttribute")
    in_h.data_type = "FLOAT"
    in_h.location = (-260, -240)
    in_h.inputs["Name"].default_value = "hoy_h"
    links.new(in_h.outputs["Attribute"], cap.inputs["hoy_h"])

    in_v = nodes.new("GeometryNodeInputNamedAttribute")
    in_v.data_type = "FLOAT"
    in_v.location = (-260, -340)
    in_v.inputs["Name"].default_value = "hoy_v"
    links.new(in_v.outputs["Attribute"], cap.inputs["hoy_v"])

    # lap = BlurAttribute(FLOAT, Iterations=1, Weight=1.0, Value=cap['hoy_h']) - cap['hoy_h']
    blur = nodes.new("GeometryNodeBlurAttribute")
    blur.data_type = "FLOAT"
    blur.location = (160, -140)
    blur.inputs["Iterations"].default_value = 1
    blur.inputs["Weight"].default_value = 1.0
    links.new(cap.outputs["hoy_h"], blur.inputs["Value"])

    lap = nodes.new("ShaderNodeMath")
    lap.operation = "SUBTRACT"
    lap.location = (320, -140)
    links.new(blur.outputs["Value"], lap.inputs[0])
    links.new(cap.outputs["hoy_h"], lap.inputs[1])

    # Impulse emitter center: ObjectInfo(RELATIVE).Location.xy when assigned, else (0, 0).
    obj_info = nodes.new("GeometryNodeObjectInfo")
    obj_info.transform_space = "RELATIVE"
    obj_info.location = (-600, -560)
    links.new(g_in.outputs["Emitter Object"], obj_info.inputs["Object"])

    scale_len = nodes.new("ShaderNodeVectorMath")
    scale_len.operation = "LENGTH"
    scale_len.location = (-400, -680)
    links.new(obj_info.outputs["Scale"], scale_len.inputs[0])

    has_emitter = nodes.new("FunctionNodeCompare")
    has_emitter.data_type = "FLOAT"
    has_emitter.operation = "GREATER_THAN"
    has_emitter.location = (-220, -680)
    has_emitter.inputs["B"].default_value = 1e-6
    links.new(scale_len.outputs["Value"], has_emitter.inputs["A"])

    pulse_active = nodes.new("FunctionNodeBooleanMath")
    pulse_active.operation = "OR"
    pulse_active.location = (-40, -680)
    links.new(has_emitter.outputs["Result"], pulse_active.inputs[0])
    links.new(g_in.outputs["Use Ambient Pulse"], pulse_active.inputs[1])

    zero_vec = nodes.new("ShaderNodeCombineXYZ")
    zero_vec.location = (-400, -520)

    center_sw = nodes.new("GeometryNodeSwitch")
    center_sw.input_type = "VECTOR"
    center_sw.location = (-220, -520)
    links.new(has_emitter.outputs["Result"], center_sw.inputs["Switch"])
    links.new(zero_vec.outputs["Vector"], center_sw.inputs["False"])
    links.new(obj_info.outputs["Location"], center_sw.inputs["True"])

    pos = nodes.new("GeometryNodeInputPosition")
    pos.location = (-220, -400)

    sep_pos = nodes.new("ShaderNodeSeparateXYZ")
    sep_pos.location = (-60, -400)
    links.new(pos.outputs["Position"], sep_pos.inputs["Vector"])

    sep_ctr = nodes.new("ShaderNodeSeparateXYZ")
    sep_ctr.location = (-60, -540)
    links.new(center_sw.outputs["Output"], sep_ctr.inputs["Vector"])

    dx_n = nodes.new("ShaderNodeMath")
    dx_n.operation = "SUBTRACT"
    dx_n.location = (100, -400)
    links.new(sep_pos.outputs["X"], dx_n.inputs[0])
    links.new(sep_ctr.outputs["X"], dx_n.inputs[1])

    dy_n = nodes.new("ShaderNodeMath")
    dy_n.operation = "SUBTRACT"
    dy_n.location = (100, -520)
    links.new(sep_pos.outputs["Y"], dy_n.inputs[0])
    links.new(sep_ctr.outputs["Y"], dy_n.inputs[1])

    dx2 = nodes.new("ShaderNodeMath")
    dx2.operation = "MULTIPLY"
    dx2.location = (240, -400)
    links.new(dx_n.outputs["Value"], dx2.inputs[0])
    links.new(dx_n.outputs["Value"], dx2.inputs[1])

    dy2 = nodes.new("ShaderNodeMath")
    dy2.operation = "MULTIPLY"
    dy2.location = (240, -520)
    links.new(dy_n.outputs["Value"], dy2.inputs[0])
    links.new(dy_n.outputs["Value"], dy2.inputs[1])

    r2 = nodes.new("ShaderNodeMath")
    r2.operation = "ADD"
    r2.location = (380, -460)
    links.new(dx2.outputs["Value"], r2.inputs[0])
    links.new(dy2.outputs["Value"], r2.inputs[1])

    rad_safe = nodes.new("ShaderNodeMath")
    rad_safe.operation = "MAXIMUM"
    rad_safe.location = (100, -680)
    rad_safe.inputs[1].default_value = 1e-4
    links.new(g_in.outputs["Drop Radius"], rad_safe.inputs[0])

    rad2 = nodes.new("ShaderNodeMath")
    rad2.operation = "MULTIPLY"
    rad2.location = (240, -680)
    links.new(rad_safe.outputs["Value"], rad2.inputs[0])
    links.new(rad_safe.outputs["Value"], rad2.inputs[1])

    r_norm2 = nodes.new("ShaderNodeMath")
    r_norm2.operation = "DIVIDE"
    r_norm2.location = (520, -480)
    links.new(r2.outputs["Value"], r_norm2.inputs[0])
    links.new(rad2.outputs["Value"], r_norm2.inputs[1])

    one_minus = nodes.new("ShaderNodeMath")
    one_minus.operation = "SUBTRACT"
    one_minus.location = (660, -480)
    one_minus.inputs[0].default_value = 1.0
    links.new(r_norm2.outputs["Value"], one_minus.inputs[1])

    clamp_pos = nodes.new("ShaderNodeMath")
    clamp_pos.operation = "MAXIMUM"
    clamp_pos.location = (800, -480)
    clamp_pos.inputs[1].default_value = 0.0
    links.new(one_minus.outputs["Value"], clamp_pos.inputs[0])

    falloff = nodes.new("ShaderNodeMath")
    falloff.operation = "MULTIPLY"
    falloff.location = (940, -480)
    links.new(clamp_pos.outputs["Value"], falloff.inputs[0])
    links.new(clamp_pos.outputs["Value"], falloff.inputs[1])

    scene_time = nodes.new("GeometryNodeInputSceneTime")
    scene_time.location = (380, -820)

    two_pi_f = nodes.new("ShaderNodeMath")
    two_pi_f.operation = "MULTIPLY"
    two_pi_f.location = (520, -820)
    two_pi_f.inputs[1].default_value = 2.0 * math.pi
    links.new(g_in.outputs["Pulse Freq Hz"], two_pi_f.inputs[0])

    phase = nodes.new("ShaderNodeMath")
    phase.operation = "MULTIPLY"
    phase.location = (660, -820)
    links.new(two_pi_f.outputs["Value"], phase.inputs[0])
    links.new(scene_time.outputs["Seconds"], phase.inputs[1])

    osc = nodes.new("ShaderNodeMath")
    osc.operation = "SINE"
    osc.location = (800, -820)
    links.new(phase.outputs["Value"], osc.inputs[0])

    imp_raw = nodes.new("ShaderNodeMath")
    imp_raw.operation = "MULTIPLY"
    imp_raw.location = (1080, -560)
    links.new(g_in.outputs["Drop Amplitude"], imp_raw.inputs[0])
    links.new(falloff.outputs["Value"], imp_raw.inputs[1])

    imp_osc = nodes.new("ShaderNodeMath")
    imp_osc.operation = "MULTIPLY"
    imp_osc.location = (1220, -640)
    links.new(imp_raw.outputs["Value"], imp_osc.inputs[0])
    links.new(osc.outputs["Value"], imp_osc.inputs[1])

    imp_sw = nodes.new("GeometryNodeSwitch")
    imp_sw.input_type = "FLOAT"
    imp_sw.location = (440, -300)
    imp_sw.inputs["False"].default_value = 0.0
    links.new(pulse_active.outputs["Boolean"], imp_sw.inputs["Switch"])
    links.new(imp_osc.outputs["Value"], imp_sw.inputs["True"])

    # dt_scale = clamp(Delta Time * 24.0, 0.25, 2.0), stiff_eff = min(1.8, Stiffness * dt_scale)
    dt_mul = nodes.new("ShaderNodeMath")
    dt_mul.operation = "MULTIPLY"
    dt_mul.location = (40, 200)
    dt_mul.inputs[1].default_value = 24.0
    links.new(sim_in.outputs["Delta Time"], dt_mul.inputs[0])

    dt_clamp = nodes.new("ShaderNodeClamp")
    dt_clamp.location = (180, 200)
    dt_clamp.inputs["Min"].default_value = 0.25
    dt_clamp.inputs["Max"].default_value = 2.0
    links.new(dt_mul.outputs["Value"], dt_clamp.inputs["Value"])

    stiff_mul = nodes.new("ShaderNodeMath")
    stiff_mul.operation = "MULTIPLY"
    stiff_mul.location = (320, 200)
    links.new(g_in.outputs["Stiffness"], stiff_mul.inputs[0])
    links.new(dt_clamp.outputs["Result"], stiff_mul.inputs[1])

    stiff_eff = nodes.new("ShaderNodeMath")
    stiff_eff.operation = "MINIMUM"
    stiff_eff.location = (460, 200)
    stiff_eff.inputs[1].default_value = 1.8
    links.new(stiff_mul.outputs["Value"], stiff_eff.inputs[0])

    # v_new = Damping * (cap['hoy_v'] + stiff_eff * lap + impulse)
    stiff_lap = nodes.new("ShaderNodeMath")
    stiff_lap.operation = "MULTIPLY"
    stiff_lap.location = (460, 40)
    links.new(stiff_eff.outputs["Value"], stiff_lap.inputs[0])
    links.new(lap.outputs["Value"], stiff_lap.inputs[1])

    v_sum1 = nodes.new("ShaderNodeMath")
    v_sum1.operation = "ADD"
    v_sum1.location = (560, -80)
    links.new(cap.outputs["hoy_v"], v_sum1.inputs[0])
    links.new(stiff_lap.outputs["Value"], v_sum1.inputs[1])

    v_sum2 = nodes.new("ShaderNodeMath")
    v_sum2.operation = "ADD"
    v_sum2.location = (560, -220)
    links.new(v_sum1.outputs["Value"], v_sum2.inputs[0])
    links.new(imp_sw.outputs["Output"], v_sum2.inputs[1])

    v_new = nodes.new("ShaderNodeMath")
    v_new.operation = "MULTIPLY"
    v_new.location = (460, -100)
    links.new(g_in.outputs["Damping"], v_new.inputs[0])
    links.new(v_sum2.outputs["Value"], v_new.inputs[1])

    h_new = nodes.new("ShaderNodeMath")
    h_new.operation = "ADD"
    h_new.location = (580, 100)
    links.new(cap.outputs["hoy_h"], h_new.inputs[0])
    links.new(v_new.outputs["Value"], h_new.inputs[1])

    store_h = nodes.new("GeometryNodeStoreNamedAttribute")
    store_h.data_type = "FLOAT"
    store_h.domain = "POINT"
    store_h.location = (420, 0)
    store_h.inputs["Name"].default_value = "hoy_h"
    links.new(cap.outputs["Geometry"], store_h.inputs["Geometry"])
    links.new(h_new.outputs["Value"], store_h.inputs["Value"])

    store_v = nodes.new("GeometryNodeStoreNamedAttribute")
    store_v.data_type = "FLOAT"
    store_v.domain = "POINT"
    store_v.location = (600, 0)
    store_v.inputs["Name"].default_value = "hoy_v"
    links.new(store_h.outputs["Geometry"], store_v.inputs["Geometry"])
    links.new(v_new.outputs["Value"], store_v.inputs["Value"])

    links.new(store_v.outputs["Geometry"], sim_out.inputs["Geometry"])

    # Skip simulation step when Delta Time <= 0.0
    cmp_skip = nodes.new("FunctionNodeCompare")
    cmp_skip.data_type = "FLOAT"
    cmp_skip.operation = "LESS_EQUAL"
    cmp_skip.location = (520, 340)
    cmp_skip.inputs["B"].default_value = 0.0
    links.new(sim_in.outputs["Delta Time"], cmp_skip.inputs["A"])
    links.new(cmp_skip.outputs["Result"], sim_out.inputs["Skip"])

    # Post-zone displacement and smooth shading
    out_h = nodes.new("GeometryNodeInputNamedAttribute")
    out_h.data_type = "FLOAT"
    out_h.location = (820, -180)
    out_h.inputs["Name"].default_value = "hoy_h"

    offset_vec = nodes.new("ShaderNodeCombineXYZ")
    offset_vec.location = (960, -160)
    links.new(out_h.outputs["Attribute"], offset_vec.inputs["Z"])

    set_pos = nodes.new("GeometryNodeSetPosition")
    set_pos.location = (1080, 0)
    links.new(sim_out.outputs["Geometry"], set_pos.inputs["Geometry"])
    links.new(offset_vec.outputs["Vector"], set_pos.inputs["Offset"])

    smooth = nodes.new("GeometryNodeSetShadeSmooth")
    smooth.location = (1220, 0)
    smooth.inputs["Shade Smooth"].default_value = True
    links.new(set_pos.outputs["Geometry"], smooth.inputs["Geometry"])
    links.new(smooth.outputs["Mesh"], g_out.inputs["Geometry"])

    return ng


def build_gn_ripple_rig(
    target_obj,
    *,
    stiffness: float = 0.85,
    damping: float = 0.97,
    drop_amplitude: float = 0.025,
    drop_radius: float = 0.20,
    pulse_freq_hz: float = 2.0,
    use_ambient_pulse: bool = True,
    emitter_obj=None,
):
    """Attach or update the Geometry Nodes ripple simulation rig on target_obj."""
    if target_obj is None or target_obj.type != "MESH":
        raise ValueError("target_obj must be a Mesh object.")

    ng = _build_ripple_node_group(GN_GROUP_NAME)
    mod = next(
        (
            m
            for m in target_obj.modifiers
            if m.type == "NODES" and _is_managed_or_legacy_ripple_group(getattr(m, "node_group", None))
        ),
        None,
    )
    if mod is None:
        mod = target_obj.modifiers.new(GN_MOD_NAME, type="NODES")
    mod.node_group = ng

    # Map interface names -> identifiers for Blender 5.2 mod.properties.inputs.
    id_map = {
        item.name: item.identifier
        for item in ng.interface.items_tree
        if getattr(item, "in_out", None) == "INPUT"
    }
    values = {
        "Stiffness": float(stiffness),
        "Damping": float(damping),
        "Drop Amplitude": float(drop_amplitude),
        "Drop Radius": float(drop_radius),
        "Pulse Freq Hz": float(pulse_freq_hz),
        "Use Ambient Pulse": bool(use_ambient_pulse),
        "Emitter Object": emitter_obj,
    }
    for key, val in values.items():
        ident = id_map.get(key)
        if ident is not None:
            _set_mod_input(mod, ident, val)

    return mod


def _get_or_create_droplet_material():
    mat = bpy.data.materials.get(_SPRAY_DROPLET_MAT_NAME)
    if mat is not None and mat.get("hoy_water_managed_spray_mat"):
        return mat
    mat = bpy.data.materials.new(_SPRAY_DROPLET_MAT_NAME)
    mat["hoy_water_managed_spray_mat"] = True
    nt = mat.node_tree
    if nt is None and hasattr(mat, "use_nodes"):
        mat.use_nodes = True
        nt = mat.node_tree
    if nt is not None:
        bsdf = nt.nodes.get("Principled BSDF") or nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Base Color"].default_value = (0.94, 0.97, 1.0, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.25
        if "Transmission Weight" in bsdf.inputs:
            bsdf.inputs["Transmission Weight"].default_value = 0.35
        if "Subsurface Weight" in bsdf.inputs:
            bsdf.inputs["Subsurface Weight"].default_value = 0.20
    return mat


def _compute_active_spray_area(
    target_obj,
    *,
    cx: float,
    cy: float,
    active_radius_m: float,
    exclude_mod=None,
) -> float:
    """Compute world-space area of evaluated pre-spray faces overlapping the active spray disk/box.

    Evaluates precisely the modifier-stack prefix entering the intended spray modifier by
    temporarily hiding the spray modifier and every modifier after it. When any prefix modifier
    has show_render != show_viewport, evaluates both viewport and render-enabled prefix stacks
    and returns the conservative maximum. Includes the full area of any overlapping face because
    GeometryNodeDistributePointsOnFaces distributes over entire selected faces.
    """
    saved_vis: list[tuple[object, bool]] = []
    try:
        mods = list(getattr(target_obj, "modifiers", ()))
        spray_idx: int | None = None
        for idx, mod in enumerate(mods):
            is_target_spray = (
                (exclude_mod is not None and mod == exclude_mod)
                or (
                    exclude_mod is not None
                    and hasattr(mod, "persistent_uid")
                    and hasattr(exclude_mod, "persistent_uid")
                    and int(mod.persistent_uid) == int(exclude_mod.persistent_uid)
                )
            )
            if is_target_spray:
                spray_idx = idx
                break
        prefix_mods = mods[:spray_idx] if spray_idx is not None else mods
        tail_mods = mods[spray_idx:] if spray_idx is not None else []

        for mod in mods:
            saved_vis.append((mod, bool(getattr(mod, "show_viewport", True))))

        def _measure_current_area() -> float:
            eval_obj = None
            used_to_mesh = False
            try:
                if hasattr(bpy.context, "evaluated_depsgraph_get"):
                    if getattr(bpy.context, "view_layer", None) is not None:
                        bpy.context.view_layer.update()
                    depsgraph = bpy.context.evaluated_depsgraph_get()
                    eval_obj = target_obj.evaluated_get(depsgraph)
                    mesh = eval_obj.to_mesh()
                    used_to_mesh = True
                    mw = eval_obj.matrix_world
                else:
                    mesh = getattr(target_obj, "data", None)
                    mw = target_obj.matrix_world

                if mesh is None or len(mesh.polygons) == 0:
                    return 0.0
                world_verts = [mw @ v.co for v in mesh.vertices]
                use_box = float(active_radius_m) > 0.0
                r = float(active_radius_m)
                min_x = float(cx) - r
                max_x = float(cx) + r
                min_y = float(cy) - r
                max_y = float(cy) + r

                total_area = 0.0
                for p in mesh.polygons:
                    verts = p.vertices
                    n_v = len(verts)
                    if n_v < 3:
                        continue
                    if use_box:
                        xs = [world_verts[vi].x for vi in verts]
                        ys = [world_verts[vi].y for vi in verts]
                        if max(xs) < min_x or min(xs) > max_x or max(ys) < min_y or min(ys) > max_y:
                            continue
                    v0 = world_verts[verts[0]]
                    for i in range(1, n_v - 1):
                        e1 = world_verts[verts[i]] - v0
                        e2 = world_verts[verts[i + 1]] - v0
                        total_area += 0.5 * e1.cross(e2).length
                return total_area
            finally:
                if used_to_mesh and eval_obj is not None:
                    try:
                        eval_obj.to_mesh_clear()
                    except Exception as exc:  # noqa: BLE001
                        _log.debug(
                            "to_mesh_clear failed for '%s': %s",
                            getattr(target_obj, "name", ""),
                            exc,
                        )

        # Hide the spray modifier AND every modifier after it in the stack.
        for mod in tail_mods:
            if getattr(mod, "show_viewport", False):
                mod.show_viewport = False
        area_vp = _measure_current_area()

        # Conservatively evaluate render-enabled prefix if any prefix modifier differs.
        render_differs = any(
            bool(getattr(mod, "show_render", False)) != bool(getattr(mod, "show_viewport", False))
            for mod in prefix_mods
        )
        if render_differs:
            for mod in prefix_mods:
                r_vis = bool(getattr(mod, "show_render", False))
                if bool(getattr(mod, "show_viewport", False)) != r_vis:
                    mod.show_viewport = r_vis
            area_render = _measure_current_area()
            return max(area_vp, area_render)
        return area_vp
    finally:
        restored_any = False
        for mod, prev_vis in saved_vis:
            if bool(getattr(mod, "show_viewport", prev_vis)) != prev_vis:
                mod.show_viewport = prev_vis
                restored_any = True
        if restored_any and getattr(bpy.context, "view_layer", None) is not None:
            bpy.context.view_layer.update()


def _resolve_spray_fps(fps: float | None = None) -> float:
    if fps is not None:
        return max(1e-6, float(fps))
    scene = getattr(bpy.context, "scene", None)
    if scene is not None and getattr(scene, "render", None) is not None:
        r_fps = float(getattr(scene.render, "fps", 24.0))
        r_base = max(1e-6, float(getattr(scene.render, "fps_base", 1.0)))
        return max(1e-6, r_fps / r_base)
    return 24.0


def _read_spray_modifier_density(mod, *, default: float = 2400.0) -> float:
    """Read 'Spray Density' via mod.properties.inputs.<ident>.value; fail safely if unavailable."""
    old_ng = getattr(mod, "node_group", None)
    if old_ng is None:
        return float(default)
    for item in old_ng.interface.items_tree:
        if getattr(item, "in_out", None) == "INPUT" and item.name == "Spray Density":
            raw = _get_mod_input(mod, item.identifier, _MISSING)
            if raw is _MISSING:
                raise ValueError(
                    f"Cannot read 'Spray Density' socket '{item.identifier}' from spray modifier "
                    f"'{getattr(mod, 'name', '')}' (required for candidate budget validation)."
                )
            try:
                val = float(raw)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid 'Spray Density' value {raw!r} on spray modifier "
                    f"'{getattr(mod, 'name', '')}'."
                ) from exc
            if not math.isfinite(val):
                raise ValueError(
                    f"Non-finite 'Spray Density' value {raw!r} on spray modifier "
                    f"'{getattr(mod, 'name', '')}'."
                )
            return val
    raise ValueError(
        f"Spray modifier '{getattr(mod, 'name', '')}' node group '{getattr(old_ng, 'name', '')}' "
        "is missing required 'Spray Density' input socket."
    )


def _capture_spray_user_inputs(mod) -> dict[str, object]:
    """Snapshot user-tunable spray socket values by name before node_group migration."""
    old_ng = getattr(mod, "node_group", None)
    if old_ng is None:
        return {}
    preserved: dict[str, object] = {}
    keep_names = (
        "Spray Density",
        "Splash Threshold",
        "Launch Speed",
        "Gravity",
        "Droplet Radius",
        "Lifetime",
    )
    for item in old_ng.interface.items_tree:
        if getattr(item, "in_out", None) == "INPUT" and item.name in keep_names:
            val = _get_mod_input(mod, item.identifier, _MISSING)
            if val is not _MISSING:
                preserved[item.name] = val
    return preserved


def _validate_spray_candidate_budget(
    target_obj,
    *,
    cx: float,
    cy: float,
    active_radius_m: float,
    spray_density: float,
    fps: float | None = None,
    max_candidates: int = MAX_SPRAY_CANDIDATES,
    exclude_mod=None,
) -> float:
    eff_fps = _resolve_spray_fps(fps)
    active_area = _compute_active_spray_area(
        target_obj, cx=cx, cy=cy, active_radius_m=active_radius_m, exclude_mod=exclude_mod
    )
    est = active_area * max(0.0, float(spray_density)) / eff_fps
    if est > float(max_candidates):
        raise ValueError(
            f"GN spray candidate budget exceeded on '{target_obj.name}': "
            f"active_area={active_area:,.1f} m^2 * spray_density={float(spray_density):.1f} / "
            f"fps={eff_fps:.2f} = {est:,.0f} candidate points/frame > limit {int(max_candidates):,}. "
            "Lower spray_density, set offshore_fade_end_m / active_radius_m, or subdivide/crop "
            "the active emitter patch so giant faces do not trigger massive allocations."
        )
    return est


def validate_spray_budget(
    target_obj,
    *,
    cx: float,
    cy: float,
    spray_density: float,
    offshore_fade_end_m: float = 0.0,
    active_radius_m: float | None = None,
    fps: float | None = None,
    max_candidates: int = MAX_SPRAY_CANDIDATES,
    exclude_mod=None,
) -> float:
    """Read-only preflight validating candidate budget before resolving rig ID or loading images."""
    eff_radius = (
        max(0.0, float(active_radius_m))
        if active_radius_m is not None
        else max(0.0, float(offshore_fade_end_m))
    )
    eff_density = float(spray_density)
    if not math.isfinite(eff_density):
        raise ValueError(f"Non-finite 'spray_density' value {spray_density!r}.")
    return _validate_spray_candidate_budget(
        target_obj,
        cx=cx,
        cy=cy,
        active_radius_m=eff_radius,
        spray_density=eff_density,
        fps=fps,
        max_candidates=max_candidates,
        exclude_mod=exclude_mod,
    )


def validate_spray_refresh_budget(
    target_obj,
    mod,
    *,
    cx: float,
    cy: float,
    offshore_fade_end_m: float = 0.0,
    active_radius_m: float | None = None,
    spray_density: float | None = None,
    fps: float | None = None,
    max_candidates: int = MAX_SPRAY_CANDIDATES,
) -> float:
    """Read-only preflight validating candidate budget for building or refreshing a spray modifier."""
    eff_radius = (
        max(0.0, float(active_radius_m))
        if active_radius_m is not None
        else max(0.0, float(offshore_fade_end_m))
    )
    if spray_density is not None:
        cur_density = float(spray_density)
        if not math.isfinite(cur_density):
            raise ValueError(f"Non-finite 'spray_density' value {spray_density!r}.")
    elif mod is not None:
        cur_density = _read_spray_modifier_density(mod)
    else:
        raise ValueError(
            "validate_spray_refresh_budget requires either mod or an explicit spray_density override."
        )
    return _validate_spray_candidate_budget(
        target_obj,
        cx=cx,
        cy=cy,
        active_radius_m=eff_radius,
        spray_density=cur_density,
        fps=fps,
        max_candidates=max_candidates,
        exclude_mod=mod,
    )


def _is_valid_managed_spray_group(ng, mode: str, *, tile_world_xy: bool = False) -> bool:
    if ng is None:
        return False
    expected_ext_mode = "periodic" if tile_world_xy else mode
    if not (
        bool(ng.get(_KEY_MANAGED_NG))
        and ng.get(_KEY_GROUP_KIND) == "spray"
        and ng.get("hoy_water_boundary_mode") == mode
        and ng.get("hoy_water_spray_ext_mode", mode) == expected_ext_mode
        and int(ng.get(_KEY_GRAPH_VERSION, 0)) == _SPRAY_GRAPH_VERSION
    ):
        return False
    in_types: dict[str, str] = {}
    has_geo_out = False
    for item in ng.interface.items_tree:
        io = getattr(item, "in_out", None)
        if io == "INPUT":
            in_types[item.name] = getattr(item, "socket_type", "")
        elif io == "OUTPUT" and item.name == "Geometry" and getattr(item, "socket_type", "") == "NodeSocketGeometry":
            has_geo_out = True
    if not has_geo_out:
        return False
    for req_name, req_type in _REQUIRED_SPRAY_INPUT_TYPES.items():
        if in_types.get(req_name) != req_type:
            return False
    nodes = getattr(ng, "nodes", None)
    if nodes is not None:
        out_nodes = [
            n for n in nodes
            if getattr(n, "type", "") == "GROUP_OUTPUT" and getattr(n, "is_active_output", True)
        ]
        if not out_nodes:
            return False
        if not any(
            (n.inputs.get("Geometry") is not None and n.inputs["Geometry"].is_linked)
            for n in out_nodes
        ):
            return False
    return True


def _declare_spray_group_interface(ng) -> None:
    """Create all public input/output sockets for a managed spray Geometry Nodes group."""
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Foam Image", in_out="INPUT", socket_type="NodeSocketImage")

    s_cx = ng.interface.new_socket("Domain Center X", in_out="INPUT", socket_type="NodeSocketFloat")
    s_cx.default_value = 0.0
    s_cy = ng.interface.new_socket("Domain Center Y", in_out="INPUT", socket_type="NodeSocketFloat")
    s_cy.default_value = 0.0
    s_size = ng.interface.new_socket("Domain Size", in_out="INPUT", socket_type="NodeSocketFloat")
    s_size.default_value = 4.0
    s_size.min_value = 0.05
    s_ar = ng.interface.new_socket("Active Radius", in_out="INPUT", socket_type="NodeSocketFloat")
    s_ar.default_value = 0.0
    s_ar.min_value = 0.0

    s_sf = ng.interface.new_socket("Start Frame", in_out="INPUT", socket_type="NodeSocketInt")
    s_sf.default_value = 1
    s_nf = ng.interface.new_socket("Num Frames", in_out="INPUT", socket_type="NodeSocketInt")
    s_nf.default_value = 56
    s_nf.min_value = 1
    s_loop = ng.interface.new_socket("Loop Sequence", in_out="INPUT", socket_type="NodeSocketBool")
    s_loop.default_value = True

    s_dens = ng.interface.new_socket("Spray Density", in_out="INPUT", socket_type="NodeSocketFloat")
    s_dens.default_value = 2400.0
    s_dens.min_value = 0.0
    s_dens.max_value = 100000.0

    s_th = ng.interface.new_socket("Splash Threshold", in_out="INPUT", socket_type="NodeSocketFloat")
    s_th.default_value = 0.15
    s_th.min_value = 0.001
    s_th.max_value = 1.0

    s_spd = ng.interface.new_socket("Launch Speed", in_out="INPUT", socket_type="NodeSocketFloat")
    s_spd.default_value = 1.6
    s_spd.min_value = 0.0
    s_spd.max_value = 30.0

    s_grav = ng.interface.new_socket("Gravity", in_out="INPUT", socket_type="NodeSocketFloat")
    s_grav.default_value = 9.81
    s_grav.min_value = 0.0
    s_grav.max_value = 50.0

    s_rad = ng.interface.new_socket("Droplet Radius", in_out="INPUT", socket_type="NodeSocketFloat")
    s_rad.default_value = 0.015
    s_rad.min_value = 0.001
    s_rad.max_value = 1.0

    s_life = ng.interface.new_socket("Lifetime", in_out="INPUT", socket_type="NodeSocketFloat")
    s_life.default_value = 0.45
    s_life.min_value = 0.02
    s_life.max_value = 5.0


def _wire_spray_domain_mask_nodes(nodes, links, g_in, obj_info, sim_in):
    """Wire frame wrapping, world-space emitter transform, active-radius mask, and distribution."""
    # Frame index: cyclic start_frame + ((frame - start_frame) mod num_frames) or clamped.
    # Placed before distribution so looping spray seeds repeat from cycle 2 onward.
    scene_time = nodes.new("GeometryNodeInputSceneTime")
    scene_time.location = (-1680, -680)

    f_sub = nodes.new("ShaderNodeMath")
    f_sub.operation = "SUBTRACT"
    f_sub.location = (-1520, -680)
    links.new(scene_time.outputs["Frame"], f_sub.inputs[0])
    links.new(g_in.outputs["Start Frame"], f_sub.inputs[1])

    f_mod = nodes.new("ShaderNodeMath")
    f_mod.operation = "FLOORED_MODULO"
    f_mod.location = (-1360, -680)
    links.new(f_sub.outputs["Value"], f_mod.inputs[0])
    links.new(g_in.outputs["Num Frames"], f_mod.inputs[1])

    f_wrap = nodes.new("ShaderNodeMath")
    f_wrap.operation = "ADD"
    f_wrap.location = (-1200, -680)
    links.new(f_mod.outputs["Value"], f_wrap.inputs[0])
    links.new(g_in.outputs["Start Frame"], f_wrap.inputs[1])

    f_end = nodes.new("ShaderNodeMath")
    f_end.operation = "ADD"
    f_end.location = (-1520, -820)
    links.new(g_in.outputs["Start Frame"], f_end.inputs[0])
    links.new(g_in.outputs["Num Frames"], f_end.inputs[1])

    f_end_m1 = nodes.new("ShaderNodeMath")
    f_end_m1.operation = "SUBTRACT"
    f_end_m1.location = (-1360, -820)
    f_end_m1.inputs[1].default_value = 1.0
    links.new(f_end.outputs["Value"], f_end_m1.inputs[0])

    f_clamp = nodes.new("ShaderNodeClamp")
    f_clamp.location = (-1200, -820)
    links.new(scene_time.outputs["Frame"], f_clamp.inputs["Value"])
    links.new(g_in.outputs["Start Frame"], f_clamp.inputs["Min"])
    links.new(f_end_m1.outputs["Value"], f_clamp.inputs["Max"])

    f_sw = nodes.new("GeometryNodeSwitch")
    f_sw.input_type = "FLOAT"
    f_sw.location = (-1040, -680)
    links.new(g_in.outputs["Loop Sequence"], f_sw.inputs["Switch"])
    links.new(f_clamp.outputs["Result"], f_sw.inputs["False"])
    links.new(f_wrap.outputs["Value"], f_sw.inputs["True"])

    # Transform source mesh vertices into world space BEFORE distributing points so face area
    # density and face normals are mathematically exact under rotation + non-uniform scaling.
    src_pos = nodes.new("GeometryNodeInputPosition")
    src_pos.location = (-1520, -140)
    src_wpos = nodes.new("FunctionNodeTransformPoint")
    src_wpos.location = (-1360, -140)
    links.new(src_pos.outputs["Position"], src_wpos.inputs["Vector"])
    links.new(obj_info.outputs["Transform"], src_wpos.inputs["Transform"])

    mesh_world = nodes.new("GeometryNodeSetPosition")
    mesh_world.location = (-1200, -140)
    links.new(g_in.outputs["Geometry"], mesh_world.inputs["Geometry"])
    links.new(src_wpos.outputs["Vector"], mesh_world.inputs["Position"])

    dens_dt = nodes.new("ShaderNodeMath")
    dens_dt.operation = "MULTIPLY"
    dens_dt.location = (-1200, 40)
    links.new(g_in.outputs["Spray Density"], dens_dt.inputs[0])
    links.new(sim_in.outputs["Delta Time"], dens_dt.inputs[1])

    # Pre-distribution spatial bound: restrict DistributePointsOnFaces to Active Radius
    # around (Domain Center X, Domain Center Y) whenever Active Radius > 0.
    pre_pos = nodes.new("GeometryNodeInputPosition")
    pre_pos.location = (-1520, 140)
    pre_sep = nodes.new("ShaderNodeSeparateXYZ")
    pre_sep.location = (-1380, 140)
    links.new(pre_pos.outputs["Position"], pre_sep.inputs["Vector"])

    pre_dx = nodes.new("ShaderNodeMath")
    pre_dx.operation = "SUBTRACT"
    pre_dx.location = (-1240, 220)
    links.new(pre_sep.outputs["X"], pre_dx.inputs[0])
    links.new(g_in.outputs["Domain Center X"], pre_dx.inputs[1])
    pre_adx = nodes.new("ShaderNodeMath")
    pre_adx.operation = "ABSOLUTE"
    pre_adx.location = (-1120, 220)
    links.new(pre_dx.outputs["Value"], pre_adx.inputs[0])

    pre_dy = nodes.new("ShaderNodeMath")
    pre_dy.operation = "SUBTRACT"
    pre_dy.location = (-1240, 120)
    links.new(pre_sep.outputs["Y"], pre_dy.inputs[0])
    links.new(g_in.outputs["Domain Center Y"], pre_dy.inputs[1])
    pre_ady = nodes.new("ShaderNodeMath")
    pre_ady.operation = "ABSOLUTE"
    pre_ady.location = (-1120, 120)
    links.new(pre_dy.outputs["Value"], pre_ady.inputs[0])

    pre_in_x = nodes.new("FunctionNodeCompare")
    pre_in_x.data_type = "FLOAT"
    pre_in_x.operation = "LESS_EQUAL"
    pre_in_x.location = (-980, 220)
    links.new(pre_adx.outputs["Value"], pre_in_x.inputs["A"])
    links.new(g_in.outputs["Active Radius"], pre_in_x.inputs["B"])

    pre_in_y = nodes.new("FunctionNodeCompare")
    pre_in_y.data_type = "FLOAT"
    pre_in_y.operation = "LESS_EQUAL"
    pre_in_y.location = (-980, 120)
    links.new(pre_ady.outputs["Value"], pre_in_y.inputs["A"])
    links.new(g_in.outputs["Active Radius"], pre_in_y.inputs["B"])

    pre_in_box = nodes.new("FunctionNodeBooleanMath")
    pre_in_box.operation = "AND"
    pre_in_box.location = (-840, 170)
    links.new(pre_in_x.outputs["Result"], pre_in_box.inputs[0])
    links.new(pre_in_y.outputs["Result"], pre_in_box.inputs[1])

    pre_rad_off = nodes.new("FunctionNodeCompare")
    pre_rad_off.data_type = "FLOAT"
    pre_rad_off.operation = "LESS_EQUAL"
    pre_rad_off.location = (-840, 60)
    pre_rad_off.inputs["B"].default_value = 0.0
    links.new(g_in.outputs["Active Radius"], pre_rad_off.inputs["A"])

    pre_sel = nodes.new("FunctionNodeBooleanMath")
    pre_sel.operation = "OR"
    pre_sel.location = (-700, 120)
    links.new(pre_rad_off.outputs["Result"], pre_sel.inputs[0])
    links.new(pre_in_box.outputs["Boolean"], pre_sel.inputs[1])

    dist_pts = nodes.new("GeometryNodeDistributePointsOnFaces")
    dist_pts.location = (-1000, -140)
    links.new(mesh_world.outputs["Geometry"], dist_pts.inputs["Mesh"])
    links.new(pre_sel.outputs["Boolean"], dist_pts.inputs["Selection"])
    links.new(dens_dt.outputs["Value"], dist_pts.inputs["Density"])
    links.new(f_sw.outputs["Output"], dist_pts.inputs["Seed"])
    return f_sw, dist_pts


def _wire_spray_foam_filter_nodes(nodes, links, g_in, obj_info, inv_mat, f_sw, dist_pts, ext: str):
    """Sample foam sequence, filter downward/low-foam points, and return local-space points."""
    # Distributed point positions are ALREADY in world space — sample directly for foam UV.
    pos = nodes.new("GeometryNodeInputPosition")
    pos.location = (-880, -360)
    sep_pos = nodes.new("ShaderNodeSeparateXYZ")
    sep_pos.location = (-720, -360)
    links.new(pos.outputs["Position"], sep_pos.inputs["Vector"])

    sub_x = nodes.new("ShaderNodeMath")
    sub_x.operation = "SUBTRACT"
    sub_x.location = (-720, -280)
    links.new(sep_pos.outputs["X"], sub_x.inputs[0])
    links.new(g_in.outputs["Domain Center X"], sub_x.inputs[1])

    div_x = nodes.new("ShaderNodeMath")
    div_x.operation = "DIVIDE"
    div_x.location = (-560, -280)
    links.new(sub_x.outputs["Value"], div_x.inputs[0])
    links.new(g_in.outputs["Domain Size"], div_x.inputs[1])

    u_add = nodes.new("ShaderNodeMath")
    u_add.operation = "ADD"
    u_add.location = (-400, -280)
    u_add.inputs[1].default_value = 0.5
    links.new(div_x.outputs["Value"], u_add.inputs[0])

    sub_y = nodes.new("ShaderNodeMath")
    sub_y.operation = "SUBTRACT"
    sub_y.location = (-720, -440)
    links.new(sep_pos.outputs["Y"], sub_y.inputs[0])
    links.new(g_in.outputs["Domain Center Y"], sub_y.inputs[1])

    div_y = nodes.new("ShaderNodeMath")
    div_y.operation = "DIVIDE"
    div_y.location = (-560, -440)
    links.new(sub_y.outputs["Value"], div_y.inputs[0])
    links.new(g_in.outputs["Domain Size"], div_y.inputs[1])

    v_add = nodes.new("ShaderNodeMath")
    v_add.operation = "ADD"
    v_add.location = (-400, -440)
    v_add.inputs[1].default_value = 0.5
    links.new(div_y.outputs["Value"], v_add.inputs[0])

    uv_comb = nodes.new("ShaderNodeCombineXYZ")
    uv_comb.location = (-240, -360)
    links.new(u_add.outputs["Value"], uv_comb.inputs["X"])
    links.new(v_add.outputs["Value"], uv_comb.inputs["Y"])

    img_tex = nodes.new("GeometryNodeImageTexture")
    img_tex.location = (-80, -360)
    img_tex.extension = ext
    img_tex.interpolation = "Linear"
    links.new(g_in.outputs["Foam Image"], img_tex.inputs["Image"])
    links.new(uv_comb.outputs["Vector"], img_tex.inputs["Vector"])
    links.new(f_sw.outputs["Output"], img_tex.inputs["Frame"])

    sep_col = nodes.new("FunctionNodeSeparateColor")
    sep_col.location = (120, -360)
    links.new(img_tex.outputs["Color"], sep_col.inputs["Color"])

    cmp_reject = nodes.new("FunctionNodeCompare")
    cmp_reject.data_type = "FLOAT"
    cmp_reject.operation = "LESS_THAN"
    cmp_reject.location = (220, -360)
    links.new(sep_col.outputs["Blue"], cmp_reject.inputs["A"])
    links.new(g_in.outputs["Splash Threshold"], cmp_reject.inputs["B"])

    # Compute sign(det(upper 3x3)) so negative-scale mirrored water objects keep true upward normals.
    ex_l = nodes.new("ShaderNodeCombineXYZ")
    ex_l.location = (-1680, -80)
    ex_l.inputs["X"].default_value = 1.0
    ey_l = nodes.new("ShaderNodeCombineXYZ")
    ey_l.location = (-1680, -180)
    ey_l.inputs["Y"].default_value = 1.0
    ez_l = nodes.new("ShaderNodeCombineXYZ")
    ez_l.location = (-1680, -280)
    ez_l.inputs["Z"].default_value = 1.0

    ex_w = nodes.new("FunctionNodeTransformDirection")
    ex_w.location = (-1560, -80)
    links.new(ex_l.outputs["Vector"], ex_w.inputs["Direction"])
    links.new(obj_info.outputs["Transform"], ex_w.inputs["Transform"])
    ey_w = nodes.new("FunctionNodeTransformDirection")
    ey_w.location = (-1560, -180)
    links.new(ey_l.outputs["Vector"], ey_w.inputs["Direction"])
    links.new(obj_info.outputs["Transform"], ey_w.inputs["Transform"])
    ez_w = nodes.new("FunctionNodeTransformDirection")
    ez_w.location = (-1560, -280)
    links.new(ez_l.outputs["Vector"], ez_w.inputs["Direction"])
    links.new(obj_info.outputs["Transform"], ez_w.inputs["Transform"])

    det_cross = nodes.new("ShaderNodeVectorMath")
    det_cross.operation = "CROSS_PRODUCT"
    det_cross.location = (-1440, -130)
    links.new(ex_w.outputs["Direction"], det_cross.inputs[0])
    links.new(ey_w.outputs["Direction"], det_cross.inputs[1])

    det_dot = nodes.new("ShaderNodeVectorMath")
    det_dot.operation = "DOT_PRODUCT"
    det_dot.location = (-1320, -180)
    links.new(det_cross.outputs["Vector"], det_dot.inputs[0])
    links.new(ez_w.outputs["Direction"], det_dot.inputs[1])

    det_neg = nodes.new("FunctionNodeCompare")
    det_neg.data_type = "FLOAT"
    det_neg.operation = "LESS_THAN"
    det_neg.location = (-1200, -200)
    det_neg.inputs["B"].default_value = 0.0
    links.new(det_dot.outputs["Value"], det_neg.inputs["A"])

    det_sign = nodes.new("GeometryNodeSwitch")
    det_sign.input_type = "FLOAT"
    det_sign.location = (-1080, -200)
    det_sign.inputs["False"].default_value = 1.0
    det_sign.inputs["True"].default_value = -1.0
    links.new(det_neg.outputs["Result"], det_sign.inputs["Switch"])

    # Upward-face filter on exact world-space face normals (corrected for negative-scale mirrors).
    n_sep = nodes.new("ShaderNodeSeparateXYZ")
    n_sep.location = (120, -480)
    links.new(dist_pts.outputs["Normal"], n_sep.inputs["Vector"])

    n_z_signed = nodes.new("ShaderNodeMath")
    n_z_signed.operation = "MULTIPLY"
    n_z_signed.location = (240, -480)
    links.new(n_sep.outputs["Z"], n_z_signed.inputs[0])
    links.new(det_sign.outputs["Output"], n_z_signed.inputs[1])

    cmp_not_up = nodes.new("FunctionNodeCompare")
    cmp_not_up.data_type = "FLOAT"
    cmp_not_up.operation = "LESS_EQUAL"
    cmp_not_up.location = (360, -480)
    cmp_not_up.inputs["B"].default_value = 0.25
    links.new(n_z_signed.outputs["Value"], cmp_not_up.inputs["A"])

    reject_any = nodes.new("FunctionNodeBooleanMath")
    reject_any.operation = "OR"
    reject_any.location = (360, -360)
    links.new(cmp_reject.outputs["Result"], reject_any.inputs[0])
    links.new(cmp_not_up.outputs["Result"], reject_any.inputs[1])

    del_low = nodes.new("GeometryNodeDeleteGeometry")
    del_low.domain = "POINT"
    del_low.location = (460, -180)
    links.new(dist_pts.outputs["Points"], del_low.inputs["Geometry"])
    links.new(reject_any.outputs["Boolean"], del_low.inputs["Selection"])

    # Transform surviving emitted points back into local object space for simulation storage.
    surv_pos = nodes.new("GeometryNodeInputPosition")
    surv_pos.location = (420, -280)
    surv_local = nodes.new("FunctionNodeTransformPoint")
    surv_local.location = (520, -280)
    links.new(surv_pos.outputs["Position"], surv_local.inputs["Vector"])
    links.new(inv_mat.outputs["Matrix"], surv_local.inputs["Transform"])

    pts_local = nodes.new("GeometryNodeSetPosition")
    pts_local.location = (560, -180)
    links.new(del_low.outputs["Geometry"], pts_local.inputs["Geometry"])
    links.new(surv_local.outputs["Vector"], pts_local.inputs["Position"])
    return pts_local


def _wire_spray_ballistics_and_instances(
    nodes, links, g_in, g_out, inv_mat, sim_in, sim_out, f_sw, pts_local
) -> None:
    """Wire initial launch attributes, ballistic integration, retirement, and droplet instancing."""
    # Initial world-space launch velocity transformed into local space (seeded by wrapped frame).
    rand_vx = nodes.new("FunctionNodeRandomValue")
    rand_vx.data_type = "FLOAT"
    rand_vx.location = (120, -560)
    rand_vx.inputs["Min"].default_value = -0.35
    rand_vx.inputs["Max"].default_value = 0.35
    links.new(f_sw.outputs["Output"], rand_vx.inputs["Seed"])

    rand_vy = nodes.new("FunctionNodeRandomValue")
    rand_vy.data_type = "FLOAT"
    rand_vy.location = (120, -680)
    rand_vy.inputs["Min"].default_value = -0.35
    rand_vy.inputs["Max"].default_value = 0.35
    seed_y = nodes.new("ShaderNodeMath")
    seed_y.operation = "ADD"
    seed_y.location = (-40, -680)
    seed_y.inputs[1].default_value = 17.0
    links.new(f_sw.outputs["Output"], seed_y.inputs[0])
    links.new(seed_y.outputs["Value"], rand_vy.inputs["Seed"])

    rand_vz = nodes.new("FunctionNodeRandomValue")
    rand_vz.data_type = "FLOAT"
    rand_vz.location = (120, -800)
    rand_vz.inputs["Min"].default_value = 0.6
    rand_vz.inputs["Max"].default_value = 1.25
    seed_z = nodes.new("ShaderNodeMath")
    seed_z.operation = "ADD"
    seed_z.location = (-40, -800)
    seed_z.inputs[1].default_value = 41.0
    links.new(f_sw.outputs["Output"], seed_z.inputs[0])
    links.new(seed_z.outputs["Value"], rand_vz.inputs["Seed"])

    v_unit = nodes.new("ShaderNodeCombineXYZ")
    v_unit.location = (280, -640)
    links.new(rand_vx.outputs["Value"], v_unit.inputs["X"])
    links.new(rand_vy.outputs["Value"], v_unit.inputs["Y"])
    links.new(rand_vz.outputs["Value"], v_unit.inputs["Z"])

    v_world = nodes.new("ShaderNodeVectorMath")
    v_world.operation = "SCALE"
    v_world.location = (440, -640)
    links.new(v_unit.outputs["Vector"], v_world.inputs[0])
    links.new(g_in.outputs["Launch Speed"], v_world.inputs["Scale"])

    v_init_local = nodes.new("FunctionNodeTransformDirection")
    v_init_local.location = (600, -640)
    links.new(v_world.outputs["Vector"], v_init_local.inputs["Direction"])
    links.new(inv_mat.outputs["Matrix"], v_init_local.inputs["Transform"])

    init_age = nodes.new("GeometryNodeStoreNamedAttribute")
    init_age.data_type = "FLOAT"
    init_age.domain = "POINT"
    init_age.location = (600, -180)
    init_age.inputs["Name"].default_value = "hoy_age"
    init_age.inputs["Value"].default_value = 0.0
    links.new(pts_local.outputs["Geometry"], init_age.inputs["Geometry"])

    init_vel = nodes.new("GeometryNodeStoreNamedAttribute")
    init_vel.data_type = "FLOAT_VECTOR"
    init_vel.domain = "POINT"
    init_vel.location = (760, -180)
    init_vel.inputs["Name"].default_value = "hoy_vel"
    links.new(init_age.outputs["Geometry"], init_vel.inputs["Geometry"])
    links.new(v_init_local.outputs["Direction"], init_vel.inputs["Value"])

    # Per-droplet deterministic random scale variation (0.35x - 1.25x) so spray reads as
    # varied water droplets/mist instead of uniform beads (repeats cleanly on cycle 2+).
    seed_sc = nodes.new("ShaderNodeMath")
    seed_sc.operation = "ADD"
    seed_sc.location = (600, -480)
    seed_sc.inputs[1].default_value = 73.0
    links.new(f_sw.outputs["Output"], seed_sc.inputs[0])

    rand_sc = nodes.new("FunctionNodeRandomValue")
    rand_sc.data_type = "FLOAT"
    rand_sc.location = (740, -480)
    rand_sc.inputs["Min"].default_value = 0.35
    rand_sc.inputs["Max"].default_value = 1.25
    links.new(seed_sc.outputs["Value"], rand_sc.inputs["Seed"])

    init_sc = nodes.new("GeometryNodeStoreNamedAttribute")
    init_sc.data_type = "FLOAT"
    init_sc.domain = "POINT"
    init_sc.location = (900, -180)
    init_sc.inputs["Name"].default_value = "hoy_scale"
    links.new(init_vel.outputs["Geometry"], init_sc.inputs["Geometry"])
    links.new(rand_sc.outputs["Value"], init_sc.inputs["Value"])

    join_pts = nodes.new("GeometryNodeJoinGeometry")
    join_pts.location = (300, 80)
    links.new(sim_in.outputs["Geometry"], join_pts.inputs["Geometry"])
    links.new(init_sc.outputs["Geometry"], join_pts.inputs["Geometry"])

    in_age = nodes.new("GeometryNodeInputNamedAttribute")
    in_age.data_type = "FLOAT"
    in_age.location = (300, 260)
    in_age.inputs["Name"].default_value = "hoy_age"

    in_vel = nodes.new("GeometryNodeInputNamedAttribute")
    in_vel.data_type = "FLOAT_VECTOR"
    in_vel.location = (300, -60)
    in_vel.inputs["Name"].default_value = "hoy_vel"

    neg_g = nodes.new("ShaderNodeMath")
    neg_g.operation = "MULTIPLY"
    neg_g.location = (300, -180)
    neg_g.inputs[1].default_value = -1.0
    links.new(g_in.outputs["Gravity"], neg_g.inputs[0])

    g_vec_world = nodes.new("ShaderNodeCombineXYZ")
    g_vec_world.location = (440, -180)
    links.new(neg_g.outputs["Value"], g_vec_world.inputs["Z"])

    g_vec_local = nodes.new("FunctionNodeTransformDirection")
    g_vec_local.location = (580, -180)
    links.new(g_vec_world.outputs["Vector"], g_vec_local.inputs["Direction"])
    links.new(inv_mat.outputs["Matrix"], g_vec_local.inputs["Transform"])

    g_dt = nodes.new("ShaderNodeVectorMath")
    g_dt.operation = "SCALE"
    g_dt.location = (740, -160)
    links.new(g_vec_local.outputs["Direction"], g_dt.inputs[0])
    links.new(sim_in.outputs["Delta Time"], g_dt.inputs["Scale"])

    v_next = nodes.new("ShaderNodeVectorMath")
    v_next.operation = "ADD"
    v_next.location = (860, -60)
    links.new(in_vel.outputs["Attribute"], v_next.inputs[0])
    links.new(g_dt.outputs["Vector"], v_next.inputs[1])

    dp = nodes.new("ShaderNodeVectorMath")
    dp.operation = "SCALE"
    dp.location = (980, -40)
    links.new(v_next.outputs["Vector"], dp.inputs[0])
    links.new(sim_in.outputs["Delta Time"], dp.inputs["Scale"])

    age_next = nodes.new("ShaderNodeMath")
    age_next.operation = "ADD"
    age_next.location = (480, 260)
    links.new(in_age.outputs["Attribute"], age_next.inputs[0])
    links.new(sim_in.outputs["Delta Time"], age_next.inputs[1])

    set_p = nodes.new("GeometryNodeSetPosition")
    set_p.location = (520, 80)
    links.new(join_pts.outputs["Geometry"], set_p.inputs["Geometry"])
    links.new(dp.outputs["Vector"], set_p.inputs["Offset"])

    st_vel = nodes.new("GeometryNodeStoreNamedAttribute")
    st_vel.data_type = "FLOAT_VECTOR"
    st_vel.domain = "POINT"
    st_vel.location = (680, 80)
    st_vel.inputs["Name"].default_value = "hoy_vel"
    links.new(set_p.outputs["Geometry"], st_vel.inputs["Geometry"])
    links.new(v_next.outputs["Vector"], st_vel.inputs["Value"])

    st_age = nodes.new("GeometryNodeStoreNamedAttribute")
    st_age.data_type = "FLOAT"
    st_age.domain = "POINT"
    st_age.location = (840, 80)
    st_age.inputs["Name"].default_value = "hoy_age"
    links.new(st_vel.outputs["Geometry"], st_age.inputs["Geometry"])
    links.new(age_next.outputs["Value"], st_age.inputs["Value"])

    # Compare against stored hoy_age (already updated on st_age) to avoid off-by-one retirement.
    cmp_dead = nodes.new("FunctionNodeCompare")
    cmp_dead.data_type = "FLOAT"
    cmp_dead.operation = "GREATER_EQUAL"
    cmp_dead.location = (840, 240)
    links.new(in_age.outputs["Attribute"], cmp_dead.inputs["A"])
    links.new(g_in.outputs["Lifetime"], cmp_dead.inputs["B"])

    del_dead = nodes.new("GeometryNodeDeleteGeometry")
    del_dead.domain = "POINT"
    del_dead.location = (1000, 120)
    links.new(st_age.outputs["Geometry"], del_dead.inputs["Geometry"])
    links.new(cmp_dead.outputs["Result"], del_dead.inputs["Selection"])
    links.new(del_dead.outputs["Geometry"], sim_out.inputs["Geometry"])

    # Metric world-space droplet icospheres with managed whitewater material.
    ico = nodes.new("GeometryNodeMeshIcoSphere")
    ico.location = (1040, -240)
    ico.inputs["Subdivisions"].default_value = 1
    links.new(g_in.outputs["Droplet Radius"], ico.inputs["Radius"])

    ico_pos = nodes.new("GeometryNodeInputPosition")
    ico_pos.location = (1040, -360)
    ico_local = nodes.new("FunctionNodeTransformDirection")
    ico_local.location = (1180, -340)
    links.new(ico_pos.outputs["Position"], ico_local.inputs["Direction"])
    links.new(inv_mat.outputs["Matrix"], ico_local.inputs["Transform"])

    ico_metric = nodes.new("GeometryNodeSetPosition")
    ico_metric.location = (1320, -240)
    links.new(ico.outputs["Mesh"], ico_metric.inputs["Geometry"])
    links.new(ico_local.outputs["Direction"], ico_metric.inputs["Position"])

    set_mat = nodes.new("GeometryNodeSetMaterial")
    set_mat.location = (1440, -240)
    set_mat.inputs["Material"].default_value = _get_or_create_droplet_material()
    links.new(ico_metric.outputs["Geometry"], set_mat.inputs["Geometry"])

    in_sc = nodes.new("GeometryNodeInputNamedAttribute")
    in_sc.data_type = "FLOAT"
    in_sc.location = (1180, 220)
    in_sc.inputs["Name"].default_value = "hoy_scale"

    sc_clamp = nodes.new("ShaderNodeMath")
    sc_clamp.operation = "MAXIMUM"
    sc_clamp.location = (1300, 220)
    sc_clamp.inputs[1].default_value = 0.2
    links.new(in_sc.outputs["Attribute"], sc_clamp.inputs[0])

    sc_vec = nodes.new("ShaderNodeCombineXYZ")
    sc_vec.location = (1380, 220)
    links.new(sc_clamp.outputs["Value"], sc_vec.inputs["X"])
    links.new(sc_clamp.outputs["Value"], sc_vec.inputs["Y"])
    links.new(sc_clamp.outputs["Value"], sc_vec.inputs["Z"])

    inst = nodes.new("GeometryNodeInstanceOnPoints")
    inst.location = (1440, 60)
    links.new(sim_out.outputs["Geometry"], inst.inputs["Points"])
    links.new(set_mat.outputs["Geometry"], inst.inputs["Instance"])
    links.new(sc_vec.outputs["Vector"], inst.inputs["Scale"])

    join_out = nodes.new("GeometryNodeJoinGeometry")
    join_out.location = (1580, 20)
    links.new(g_in.outputs["Geometry"], join_out.inputs["Geometry"])
    links.new(inst.outputs["Instances"], join_out.inputs["Geometry"])
    links.new(join_out.outputs["Geometry"], g_out.inputs["Geometry"])


def _build_spray_node_group(mode: str = "periodic", *, tile_world_xy: bool = False):
    if mode not in ("periodic", "bounded"):
        raise ValueError(f"Unsupported boundary mode for spray rig: {mode!r}")
    base_name = GN_SPRAY_GROUP_PERIODIC if mode == "periodic" else GN_SPRAY_GROUP_BOUNDED
    if tile_world_xy and mode == "bounded":
        base_name = f"{base_name}_Tiled"
    fallback_name = f"{base_name}_HoY"
    ext = "REPEAT" if (mode == "periodic" or tile_world_xy) else "EXTEND"

    for cand_name in (base_name, fallback_name):
        existing = bpy.data.node_groups.get(cand_name)
        if _is_valid_managed_spray_group(existing, mode, tile_world_xy=tile_world_xy):
            return existing

    name = base_name if bpy.data.node_groups.get(base_name) is None else fallback_name
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng[_KEY_MANAGED_NG] = True
    ng[_KEY_GROUP_KIND] = "spray"
    ng["hoy_water_boundary_mode"] = mode
    ng["hoy_water_spray_ext_mode"] = "periodic" if tile_world_xy else mode
    ng[_KEY_GRAPH_VERSION] = _SPRAY_GRAPH_VERSION

    _declare_spray_group_interface(ng)

    nodes = ng.nodes
    links = ng.links

    g_in = nodes.new("NodeGroupInput")
    g_in.location = (-1800, 0)
    g_out = nodes.new("NodeGroupOutput")
    g_out.location = (1700, 0)

    # Object-to-world and world-to-local transforms so moved/rotated/scaled meshes work properly.
    self_obj = nodes.new("GeometryNodeSelfObject")
    self_obj.location = (-1680, -320)
    obj_info = nodes.new("GeometryNodeObjectInfo")
    obj_info.transform_space = "ORIGINAL"
    obj_info.location = (-1520, -320)
    links.new(self_obj.outputs["Self Object"], obj_info.inputs["Object"])

    inv_mat = nodes.new("FunctionNodeInvertMatrix")
    inv_mat.location = (-1320, -480)
    links.new(obj_info.outputs["Transform"], inv_mat.inputs["Matrix"])

    # Simulation Zone created before candidate emission so emission density scales by Delta Time
    # (making Spray Density genuinely per world m^2 per second, independent of FPS).
    empty_pts = nodes.new("GeometryNodePoints")
    empty_pts.location = (-100, 120)
    empty_pts.inputs["Count"].default_value = 0

    sim_in = nodes.new("GeometryNodeSimulationInput")
    sim_in.location = (100, 120)
    sim_out = nodes.new("GeometryNodeSimulationOutput")
    sim_out.location = (1180, 120)
    sim_in.pair_with_output(sim_out)
    links.new(empty_pts.outputs["Points"], sim_in.inputs["Geometry"])

    cmp_skip = nodes.new("FunctionNodeCompare")
    cmp_skip.data_type = "FLOAT"
    cmp_skip.operation = "LESS_EQUAL"
    cmp_skip.location = (960, 340)
    cmp_skip.inputs["B"].default_value = 0.0
    links.new(sim_in.outputs["Delta Time"], cmp_skip.inputs["A"])
    links.new(cmp_skip.outputs["Result"], sim_out.inputs["Skip"])

    f_sw, dist_pts = _wire_spray_domain_mask_nodes(nodes, links, g_in, obj_info, sim_in)
    pts_local = _wire_spray_foam_filter_nodes(nodes, links, g_in, obj_info, inv_mat, f_sw, dist_pts, ext)
    _wire_spray_ballistics_and_instances(nodes, links, g_in, g_out, inv_mat, sim_in, sim_out, f_sw, pts_local)
    return ng


def refresh_gn_spray_rig_inputs(
    target_obj,
    mod,
    *,
    foam_img,
    cx: float,
    cy: float,
    domain_size_m: float,
    mode: str,
    start_frame: int,
    num_frames: int,
    is_loop: bool,
    offshore_fade_end_m: float = 0.0,
    tile_world_xy: bool = False,
    active_radius_m: float | None = None,
    fps: float | None = None,
    max_candidates: int = MAX_SPRAY_CANDIDATES,
) -> None:
    """Update sequence/domain inputs and mode-matched immutable node group on an existing spray modifier."""
    eff_radius = (
        max(0.0, float(active_radius_m))
        if active_radius_m is not None
        else max(0.0, float(offshore_fade_end_m))
    )
    # Read existing Spray Density via mod.properties.inputs.<ident>.value (fails safely if unavailable).
    cur_density = _read_spray_modifier_density(mod)
    _validate_spray_candidate_budget(
        target_obj,
        cx=cx,
        cy=cy,
        active_radius_m=eff_radius,
        spray_density=cur_density,
        fps=fps,
        max_candidates=max_candidates,
        exclude_mod=mod,
    )
    preserved_user_inputs = _capture_spray_user_inputs(mod)
    ng = _build_spray_node_group(mode, tile_world_xy=tile_world_xy)
    mod.node_group = ng
    _refresh_spray_modifier_inputs(
        mod, ng, preserved_user_inputs,
        foam_img=foam_img, cx=cx, cy=cy, domain_size_m=domain_size_m,
        eff_radius=eff_radius, start_frame=start_frame, num_frames=num_frames, is_loop=is_loop,
    )


def _apply_spray_mod_inputs(mod, ng, values: dict[str, object]) -> None:
    id_map = {
        item.name: item.identifier
        for item in ng.interface.items_tree
        if getattr(item, "in_out", None) == "INPUT"
    }
    for key, val in values.items():
        ident = id_map.get(key)
        if ident is not None:
            _set_mod_input(mod, ident, val)


def _refresh_spray_modifier_inputs(
    mod,
    ng,
    preserved_user_inputs: dict[str, object],
    *,
    foam_img,
    cx: float,
    cy: float,
    domain_size_m: float,
    eff_radius: float,
    start_frame: int,
    num_frames: int,
    is_loop: bool,
) -> None:
    updates = dict(preserved_user_inputs)
    updates.update({
        "Foam Image": foam_img,
        "Domain Center X": float(cx),
        "Domain Center Y": float(cy),
        "Domain Size": float(domain_size_m),
        "Active Radius": float(eff_radius),
        "Start Frame": int(start_frame),
        "Num Frames": int(num_frames),
        "Loop Sequence": bool(is_loop),
    })
    _apply_spray_mod_inputs(mod, ng, updates)


def resolve_spray_modifier_for_rebuild(target_obj):
    """Read-only lookup recovering a single corroborated spray modifier on unresolved UID or raising on ambiguity."""
    mod = own_mod.find_managed_spray_modifier(target_obj)
    if mod is None and own_mod.has_stored_uid(target_obj, own_mod.KEY_WATER_SPRAY_UID):
        corroborated = [
            m
            for m in target_obj.modifiers
            if m.type == "NODES" and own_mod.is_managed_spray_group(getattr(m, "node_group", None))
        ]
        if len(corroborated) == 1:
            return corroborated[0]
        if len(corroborated) > 1:
            raise ValueError(
                f"Cannot rebuild GN spray on '{target_obj.name}': unresolved {own_mod.KEY_WATER_SPRAY_UID} "
                f"alongside {len(corroborated)} managed spray modifiers; remove duplicates first."
            )
    return mod


def build_gn_spray_rig(
    target_obj,
    *,
    foam_img,
    cx: float = 0.0,
    cy: float = 0.0,
    domain_size_m: float = 4.0,
    mode: str = "periodic",
    start_frame: int = 1,
    num_frames: int = 56,
    is_loop: bool = True,
    spray_density: float = 2400.0,
    spray_threshold: float = 0.15,
    launch_speed: float = 1.6,
    gravity: float = 9.81,
    droplet_radius: float = 0.015,
    lifetime_s: float = 0.45,
    offshore_fade_end_m: float = 0.0,
    tile_world_xy: bool = False,
    active_radius_m: float | None = None,
    fps: float | None = None,
    max_candidates: int = MAX_SPRAY_CANDIDATES,
):
    """Attach or update the managed Geometry Nodes ballistic splash-spray emitter on target_obj."""
    if target_obj is None or target_obj.type != "MESH":
        raise ValueError("target_obj must be a Mesh object.")

    eff_radius = (
        max(0.0, float(active_radius_m))
        if active_radius_m is not None
        else max(0.0, float(offshore_fade_end_m))
    )
    mod = resolve_spray_modifier_for_rebuild(target_obj)
    _validate_spray_candidate_budget(
        target_obj,
        cx=cx,
        cy=cy,
        active_radius_m=eff_radius,
        spray_density=spray_density,
        fps=fps,
        max_candidates=max_candidates,
        exclude_mod=mod,
    )

    ng = _build_spray_node_group(mode, tile_world_xy=tile_world_xy)
    if mod is None:
        mod = target_obj.modifiers.new(GN_SPRAY_MOD_NAME, type="NODES")
    mod.node_group = ng
    target_obj[own_mod.KEY_WATER_SPRAY_UID] = int(mod.persistent_uid)

    _apply_spray_mod_inputs(
        mod,
        ng,
        {
            "Foam Image": foam_img,
            "Domain Center X": float(cx),
            "Domain Center Y": float(cy),
            "Domain Size": float(domain_size_m),
            "Active Radius": float(eff_radius),
            "Start Frame": int(start_frame),
            "Num Frames": int(num_frames),
            "Loop Sequence": bool(is_loop),
            "Spray Density": float(spray_density),
            "Splash Threshold": float(spray_threshold),
            "Launch Speed": float(launch_speed),
            "Gravity": float(gravity),
            "Droplet Radius": float(droplet_radius),
            "Lifetime": float(lifetime_s),
        },
    )

    from . import fountain_rigs

    fountain_rigs._position_impact_ripples_modifier(target_obj)

    return mod
