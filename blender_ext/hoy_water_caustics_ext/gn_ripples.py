"""Geometry Nodes Simulation Zone ripple rig builder for Blender 5.2."""

from __future__ import annotations

import math

import bpy

from ._gn_spray import (
    _REQUIRED_SPRAY_INPUT_TYPES,
    _REQUIRED_SPRAY_INPUTS,
    _SPRAY_DROPLET_MAT_NAME,
    _SPRAY_GRAPH_VERSION,
    GN_SPRAY_GROUP_BOUNDED,
    GN_SPRAY_GROUP_NAME,
    GN_SPRAY_GROUP_PERIODIC,
    GN_SPRAY_MOD_NAME,
    MAX_SPRAY_CANDIDATES,
    _build_spray_node_group,
    _capture_spray_user_inputs,
    _compute_active_spray_area,
    _declare_spray_group_interface,
    _get_mod_input,
    _get_or_create_droplet_material,
    _is_valid_managed_spray_group,
    _read_spray_modifier_density,
    _resolve_spray_fps,
    _set_mod_input,
    _validate_spray_candidate_budget,
    build_gn_spray_rig,
    refresh_gn_spray_rig_inputs,
    resolve_spray_modifier_for_rebuild,
    validate_spray_budget,
    validate_spray_refresh_budget,
)

__all__ = [
    "GN_GROUP_NAME",
    "GN_MOD_NAME",
    "GN_SPRAY_GROUP_BOUNDED",
    "GN_SPRAY_GROUP_NAME",
    "GN_SPRAY_GROUP_PERIODIC",
    "GN_SPRAY_MOD_NAME",
    "MAX_SPRAY_CANDIDATES",
    "_REQUIRED_SPRAY_INPUTS",
    "_REQUIRED_SPRAY_INPUT_TYPES",
    "_SPRAY_DROPLET_MAT_NAME",
    "_SPRAY_GRAPH_VERSION",
    "_build_spray_node_group",
    "_capture_spray_user_inputs",
    "_compute_active_spray_area",
    "_declare_spray_group_interface",
    "_get_mod_input",
    "_get_or_create_droplet_material",
    "_is_valid_managed_spray_group",
    "_read_spray_modifier_density",
    "_resolve_spray_fps",
    "_set_mod_input",
    "_validate_spray_candidate_budget",
    "build_gn_ripple_rig",
    "build_gn_spray_rig",
    "refresh_gn_spray_rig_inputs",
    "resolve_spray_modifier_for_rebuild",
    "validate_spray_budget",
    "validate_spray_refresh_budget",
]

GN_GROUP_NAME = "HoY_GN_Ripples"
GN_MOD_NAME = "HoY_GN_Ripples"
_KEY_MANAGED_NG = "hoy_water_managed_ng"
_KEY_GROUP_KIND = "hoy_water_group_kind"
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
