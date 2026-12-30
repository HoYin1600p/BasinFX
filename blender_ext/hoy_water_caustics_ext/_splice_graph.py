"""Shader node-group and spliced water material builders for non-destructive Cycles caustics."""

from __future__ import annotations

import bpy
from mathutils import Vector

from . import _rig_ownership as own_mod

_SPLICE_NG_KIND = "caustic_splice"
_SPLICE_ABSORB_ONLY_PROP = "hoy_water_splice_absorb_only"
_WATER_NORMAL_BSDF_TYPES = (
    "BSDF_PRINCIPLED",
    "BSDF_GLASS",
    "BSDF_REFRACTION",
    "BSDF_GLOSSY",
    "BSDF_ANISOTROPIC",
)


def _find_water_normal_bsdfs(nt) -> list:
    from . import _caustic_splice as cs_mod

    out = cs_mod._get_cycles_output_node(nt)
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
        stack.extend(
            lk.from_node
            for lk in cs_mod._active_upstream_links(node)
            if lk.from_node is not None and lk.from_node not in visited
        )
    return found


def _is_canonical_clean_water_source(mat) -> bool:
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

    return next((cand for cand in candidates if _is_canonical_clean_water_source(cand)), None)


def _is_fade_active(start_m: float, end_m: float) -> bool:
    return float(end_m) > 0.0 and float(end_m) > float(start_m)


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


def _build_camera_cap_and_diffuse_clamp(nt, rgb_sock, peak_node, *, location=(0, 0)):
    """Apply camera peak cap (>= 1.0 when > 0) returning capped RGB sock."""
    from . import shader_nodes as sn

    x0, y0 = location
    cap_on = sn._new_math(nt, "GREATER_THAN", location=(x0, y0 + 180))
    cap_on.inputs[1].default_value = 0.0
    nt.links.new(peak_node.outputs[0], cap_on.inputs[0])

    eff_peak = sn._new_math(nt, "MAXIMUM", location=(x0, y0 + 80))
    eff_peak.inputs[1].default_value = 1.0
    nt.links.new(peak_node.outputs[0], eff_peak.inputs[0])

    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (x0 + 160, y0)
    nt.links.new(rgb_sock, sep.inputs["Vector"])

    min_r = sn._new_math(nt, "MINIMUM", location=(x0 + 320, y0 + 80))
    min_g = sn._new_math(nt, "MINIMUM", location=(x0 + 320, y0))
    min_b = sn._new_math(nt, "MINIMUM", location=(x0 + 320, y0 - 80))
    for ch, nd in (("X", min_r), ("Y", min_g), ("Z", min_b)):
        nt.links.new(sep.outputs[ch], nd.inputs[0])
        nt.links.new(eff_peak.outputs["Value"], nd.inputs[1])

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

    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    comb.location = (x0 + 320, y0 - 20)
    for idx, ch in enumerate(("X", "Y", "Z")):
        cl = sn._new_math(nt, "MINIMUM", location=(x0 + 160, y0 + 60 - idx * 80))
        cl.inputs[1].default_value = 1.0
        nt.links.new(sep.outputs[ch], cl.inputs[0])
        nt.links.new(cl.outputs["Value"], comb.inputs[ch])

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

    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    comb.location = (x0 + 480, y0)
    for idx, ch in enumerate(("X", "Y", "Z")):
        yy = y0 + (1 - idx) * 100
        mx = sn._new_math(nt, "MAXIMUM", location=(x0 + 160, yy))
        mx.inputs[1].default_value = 0.0
        nt.links.new(sep.outputs[ch], mx.inputs[0])
        pw = sn._new_math(nt, "POWER", location=(x0 + 320, yy))
        nt.links.new(mx.outputs["Value"], pw.inputs[0])
        nt.links.new(contrast_node.outputs[0], pw.inputs[1])
        nt.links.new(pw.outputs["Value"], comb.inputs[ch])

    return comb.outputs["Vector"]


def _get_or_create_splice_node_group(group_name: str, rig_id: str, owner_obj, *, force_new: bool = False):
    existing = None if force_new else bpy.data.node_groups.get(group_name)
    reusable = (
        existing is not None
        and getattr(existing, "type", "") == "SHADER"
        and bool(existing.get("hoy_water_managed_ng"))
        and existing.get("hoy_water_group_kind") == _SPLICE_NG_KIND
        and str(existing.get(own_mod.KEY_WATER_RIG_ID, "")) == str(rig_id)
        and existing.get("hoy_water_owner_obj") in (None, owner_obj)
    )
    ng = existing if reusable else bpy.data.node_groups.new(group_name, "ShaderNodeTree")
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


def _build_surface_waterline_z(ng, sep, sn, *, surface_height_img, cx, cy, z_water, domain_size_m, ext_surf):
    if surface_height_img is None:
        return None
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
    tex_surf.extension = ext_surf
    tex_surf.interpolation = "Linear"
    ng.links.new(s_uv.outputs["Vector"], tex_surf.inputs["Vector"])

    sep_surf = ng.nodes.new("ShaderNodeSeparateXYZ")
    sep_surf.location = (-280, -600)
    ng.links.new(tex_surf.outputs["Color"], sep_surf.inputs["Vector"])

    z_surf_add = sn._new_math(ng, "ADD", location=(-120, -600))
    z_surf_add.inputs[0].default_value = float(z_water)
    ng.links.new(sep_surf.outputs["X"], z_surf_add.inputs[1])
    return z_surf_add.outputs["Value"]


def _build_beer_lambert_branch(
    ng,
    sn,
    base_color_sock,
    d_eff_sock,
    *,
    absorption_rgb: tuple[float, float, float],
    absorption_density: float,
    splice_apply_absorption: bool,
):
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
    ng.links.new(d_eff_sock, neg_rho_d.inputs[1])

    att_vec = ng.nodes.new("ShaderNodeVectorMath")
    att_vec.operation = "SCALE"
    att_vec.location = (80, -780)
    ng.links.new(sigma_node.outputs["Vector"], att_vec.inputs[0])
    ng.links.new(neg_rho_d.outputs["Value"], att_vec.inputs["Scale"])

    sep_att = ng.nodes.new("ShaderNodeSeparateXYZ")
    sep_att.location = (240, -780)
    ng.links.new(att_vec.outputs["Vector"], sep_att.inputs["Vector"])

    comb_t = ng.nodes.new("ShaderNodeCombineXYZ")
    comb_t.location = (560, -780)
    for idx, ch in enumerate(("X", "Y", "Z")):
        exp_nd = sn._new_math(ng, "EXPONENT", location=(400, -680 - idx * 100))
        ng.links.new(sep_att.outputs[ch], exp_nd.inputs[0])
        ng.links.new(exp_nd.outputs["Value"], comb_t.inputs[ch])

    abs_mix = sn._new_mix_rgba(ng, location=(760, -560), clamp_factor=True)
    abs_mix.blend_type = "MULTIPLY"
    abs_mix.clamp_result = False
    sn._sock_by_name_type(abs_mix.inputs, "Factor", "VALUE").default_value = 1.0
    ng.links.new(base_color_sock, sn._sock_by_name_type(abs_mix.inputs, "A", "RGBA"))
    ng.links.new(comb_t.outputs["Vector"], sn._sock_by_name_type(abs_mix.inputs, "B", "RGBA"))
    return sn._sock_by_name_type(abs_mix.outputs, "Result", "RGBA")


def _compute_snell_slopes(
    sn,
    *,
    bathymetry_used: bool,
    sun_dir_unit: Vector,
    ior: float,
    secondary_sun_dir_unit: Vector | None,
    eff_secondary_ior: float,
) -> tuple[float, float, float, float]:
    if bathymetry_used:
        return 0.0, 0.0, 0.0, 0.0
    t0 = sn._refract_sun_dir_snell(sun_dir_unit, ior)
    inv_neg_tz = 1.0 / max(-t0.z, 1e-5)
    sx_slope = float(t0.x * inv_neg_tz)
    sy_slope = float(t0.y * inv_neg_tz)
    if secondary_sun_dir_unit is None:
        return sx_slope, sy_slope, sx_slope, sy_slope
    t1 = sn._refract_sun_dir_snell(secondary_sun_dir_unit, eff_secondary_ior)
    inv_neg_t1z = 1.0 / max(-t1.z, 1e-5)
    return sx_slope, sy_slope, float(t1.x * inv_neg_t1z), float(t1.y * inv_neg_t1z)


def _build_shifted_uv_socket(ng, sn, px_rel, py_rel, h_bed, shift_x_node, shift_y_node, domain_size_m, y_off: int):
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


def _gate_to_white(ng, sn, mask_sock, col_sock, *, location):
    gate = sn._new_mix_rgba(ng, location=location, clamp_factor=True)
    gate.clamp_result = False
    ng.links.new(mask_sock, sn._sock_by_name_type(gate.inputs, "Factor", "VALUE"))
    sn._sock_by_name_type(gate.inputs, "A", "RGBA").default_value = (1.0, 1.0, 1.0, 1.0)
    ng.links.new(col_sock, sn._sock_by_name_type(gate.inputs, "B", "RGBA"))
    return sn._sock_by_name_type(gate.outputs, "Result", "RGBA")


def _build_splice_projection_branch(
    ng,
    sn,
    *,
    sep,
    px_rel,
    py_rel,
    d_raw,
    caustic_base_spatial_sock,
    c_abs_sock,
    shx_node,
    shy_node,
    cs_node,
    gm_node,
    ct_node,
    pk_node,
    caustics_img,
    secondary_caustics_img,
    z_water: float,
    domain_size_m: float,
    depth_m: float,
    ext: str,
    bounded_no_tile: bool,
    start_frame: int,
    num_frames: int,
    is_loop: bool,
    sx2_slope: float,
    sy2_slope: float,
):
    h_bed = sn._new_math(ng, "SUBTRACT", location=(-960, -40))
    ng.links.new(sep.outputs["Z"], h_bed.inputs[0])
    h_bed.inputs[1].default_value = float(z_water) - float(depth_m)

    uv1_sock, u1_sock, v1_sock = _build_shifted_uv_socket(
        ng, sn, px_rel, py_rel, h_bed, shx_node, shy_node, domain_size_m, 220
    )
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

    in_bounds_1 = sn._build_in_bounds_mask(ng, u1_sock, v1_sock, location=(-80, -80)) if bounded_no_tile else None
    in_bounds_2 = None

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

        uv2_sock, u2_sock, v2_sock = _build_shifted_uv_socket(
            ng, sn, px_rel, py_rel, h_bed, shx2_node, shy2_node, domain_size_m, 520
        )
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
            c1_sock = _gate_to_white(ng, sn, in_bounds_1, c1_sock, location=(220, 420))
            c2_sock = _gate_to_white(ng, sn, in_bounds_2, c2_sock, location=(220, 720))

        mix_seq = sn._new_mix_rgba(ng, location=(360, 540), clamp_factor=True)
        mix_seq.clamp_result = False
        ng.links.new(gm_node.outputs[0], sn._sock_by_name_type(mix_seq.inputs, "Factor", "VALUE"))
        ng.links.new(c1_sock, sn._sock_by_name_type(mix_seq.inputs, "A", "RGBA"))
        ng.links.new(c2_sock, sn._sock_by_name_type(mix_seq.inputs, "B", "RGBA"))
        c_seq_sock = sn._sock_by_name_type(mix_seq.outputs, "Result", "RGBA")
    else:
        c_seq_sock = tex_c1.outputs["Color"]

    c_pow_sock = _build_contrast_power(ng, c_seq_sock, ct_node, location=(420, 320))
    c_cam_sock = _build_camera_cap_and_diffuse_clamp(ng, c_pow_sock, pk_node, location=(420, 40))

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

    c_mixed_sock = _gate_to_white(ng, sn, f_eff.outputs["Value"], c_cam_sock, location=(1060, 140))
    c_mult_sock = _build_diffuse_clamp(ng, c_mixed_sock, location=(1140, -140))

    final_mul = sn._new_mix_rgba(ng, location=(1600, 0), clamp_factor=True)
    final_mul.blend_type = "MULTIPLY"
    final_mul.clamp_result = False
    sn._sock_by_name_type(final_mul.inputs, "Factor", "VALUE").default_value = 1.0
    ng.links.new(c_abs_sock, sn._sock_by_name_type(final_mul.inputs, "A", "RGBA"))
    ng.links.new(c_mult_sock, sn._sock_by_name_type(final_mul.inputs, "B", "RGBA"))
    return sn._sock_by_name_type(final_mul.outputs, "Result", "RGBA")


def _create_splice_control_nodes(
    ng,
    sn,
    *,
    shader_projection_enabled: bool,
    caustic_strength: float,
    caustic_golden_mix: float,
    caustic_contrast: float,
    caustic_camera_max_peak: float,
    sx_slope: float,
    sy_slope: float,
):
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
    return cs_node, gm_node, ct_node, pk_node, shx_node, shy_node


def _build_splice_spatial_and_depth(
    ng,
    sep,
    sn,
    *,
    surface_height_img,
    cx: float,
    cy: float,
    z_water: float,
    domain_size_m: float,
    ext_surf: str,
    bounded_no_tile: bool,
    offshore_fade_start_m: float,
    offshore_fade_end_m: float,
):
    z_surf_sock = _build_surface_waterline_z(
        ng, sep, sn, surface_height_img=surface_height_img,
        cx=cx, cy=cy, z_water=z_water, domain_size_m=domain_size_m, ext_surf=ext_surf,
    )
    under_water = sn._new_math(ng, "LESS_THAN", location=(-960, -280))
    if z_surf_sock is not None:
        ng.links.new(z_surf_sock, under_water.inputs[1])
    else:
        under_water.inputs[1].default_value = float(z_water)
    ng.links.new(sep.outputs["Z"], under_water.inputs[0])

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

    caustic_base_spatial_sock = under_water.outputs["Value"]
    if _is_fade_active(offshore_fade_start_m, offshore_fade_end_m):
        fade_sock = build_offshore_fade_mask(
            ng, sep.outputs["X"], sep.outputs["Y"], cx, cy, offshore_fade_start_m, offshore_fade_end_m, location=(-820, -400)
        )
        sp_f = sn._new_math(ng, "MULTIPLY", location=(-160, -280))
        ng.links.new(caustic_base_spatial_sock, sp_f.inputs[0])
        ng.links.new(fade_sock, sp_f.inputs[1])
        caustic_base_spatial_sock = sp_f.outputs["Value"]

    spatial_sock = caustic_base_spatial_sock
    if bounded_no_tile:
        in_bounds_0 = sn._build_in_bounds_mask(ng, u0_add.outputs["Value"], v0_add.outputs["Value"], location=(-620, -140))
        sp_b = sn._new_math(ng, "MULTIPLY", location=(-40, -240))
        ng.links.new(spatial_sock, sp_b.inputs[0])
        ng.links.new(in_bounds_0, sp_b.inputs[1])
        spatial_sock = sp_b.outputs["Value"]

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
    return px_rel, py_rel, caustic_base_spatial_sock, d_raw, d_eff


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

    eff_secondary_ior = float(ior) if secondary_ior is None else float(secondary_ior)
    ng["hoy_water_bathymetry_used"] = bool(bathymetry_used)
    ng["hoy_water_projection_mode"] = str(projection_mode)
    ng["hoy_water_ior"] = float(ior)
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

    periodic_or_tile = mode == "periodic" or tile_world_xy
    ext = "REPEAT" if periodic_or_tile else "CLIP"
    bounded_no_tile = mode == "bounded" and not tile_world_xy
    px_rel, py_rel, caustic_base_spatial_sock, d_raw, d_eff = _build_splice_spatial_and_depth(
        ng, sep, sn, surface_height_img=surface_height_img, cx=cx, cy=cy, z_water=z_water,
        domain_size_m=domain_size_m, ext_surf=("REPEAT" if periodic_or_tile else "EXTEND"),
        bounded_no_tile=bounded_no_tile, offshore_fade_start_m=offshore_fade_start_m,
        offshore_fade_end_m=offshore_fade_end_m,
    )

    c_abs_sock = _build_beer_lambert_branch(
        ng, sn, g_in.outputs["Base Color"], d_eff.outputs["Value"],
        absorption_rgb=absorption_rgb, absorption_density=absorption_density,
        splice_apply_absorption=splice_apply_absorption,
    )
    sx_slope, sy_slope, sx2_slope, sy2_slope = _compute_snell_slopes(
        sn, bathymetry_used=bathymetry_used, sun_dir_unit=sun_dir_unit, ior=ior,
        secondary_sun_dir_unit=secondary_sun_dir_unit, eff_secondary_ior=eff_secondary_ior,
    )
    cs_node, gm_node, ct_node, pk_node, shx_node, shy_node = _create_splice_control_nodes(
        ng, sn, shader_projection_enabled=shader_projection_enabled,
        caustic_strength=caustic_strength, caustic_golden_mix=caustic_golden_mix,
        caustic_contrast=caustic_contrast, caustic_camera_max_peak=caustic_camera_max_peak,
        sx_slope=sx_slope, sy_slope=sy_slope,
    )
    if not shader_projection_enabled:
        ng.links.new(c_abs_sock, g_out.inputs["Color"])
        return ng

    out_sock = _build_splice_projection_branch(
        ng, sn, sep=sep, px_rel=px_rel, py_rel=py_rel, d_raw=d_raw,
        caustic_base_spatial_sock=caustic_base_spatial_sock, c_abs_sock=c_abs_sock,
        shx_node=shx_node, shy_node=shy_node, cs_node=cs_node, gm_node=gm_node,
        ct_node=ct_node, pk_node=pk_node, caustics_img=caustics_img,
        secondary_caustics_img=secondary_caustics_img, z_water=z_water,
        domain_size_m=domain_size_m, depth_m=depth_m, ext=ext,
        bounded_no_tile=bounded_no_tile, start_frame=start_frame, num_frames=num_frames,
        is_loop=is_loop, sx2_slope=sx2_slope, sy2_slope=sy2_slope,
    )
    ng.links.new(out_sock, g_out.inputs["Color"])
    return ng


def _strip_impact_foam_wrappers(nt) -> None:
    for nd in list(nt.nodes):
        if getattr(nd, "type", "") != "GROUP":
            continue
        is_wrapper = nd.name.startswith("HoY_ImpactFoamLayer") or (
            nd.node_tree is not None and bool(nd.node_tree.get("hoy_water_impact_foam_ng"))
        )
        if not is_wrapper:
            continue
        base_in = nd.inputs.get("Base Shader")
        sh_out = nd.outputs.get("Shader")
        if base_in is not None and base_in.is_linked and sh_out is not None:
            src_s = base_in.links[0].from_socket
            for lk in list(sh_out.links):
                nt.links.new(src_s, lk.to_socket)
        nt.nodes.remove(nd)


def _build_water_displacement_branch(
    mat, nt, out, sn, comb_uv, w_spatial_sock, *, height_img, ext, start_frame, num_frames, is_loop
):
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
    if out_disp is None:
        return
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


def _build_water_normal_branch(
    nt, geo, sn, comb_uv, w_spatial_sock, *, normal_img, ext, start_frame, num_frames, is_loop, water_normal_blend
):
    from . import _caustic_splice as cs_mod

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

    for bsdf in cs_mod._find_water_normal_bsdfs(nt):
        n_in = bsdf.inputs["Normal"]
        prev_n_sock = n_in.links[0].from_socket if n_in.is_linked else geo.outputs["Normal"]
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

    return nmap_sock


def _build_water_foam_branch(
    nt,
    sn,
    comb_uv,
    w_spatial_sock,
    nmap_sock,
    transparent,
    shadow_mul_sock,
    cur_surf_sock,
    *,
    foam_img,
    ext: str,
    start_frame: int,
    num_frames: int,
    is_loop: bool,
    foam_strength: float,
    shore_foam_strength: float,
    foam_color: tuple[float, float, float],
    foam_roughness: float,
    ior: float,
):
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
    for ch in ("X", "Y", "Z"):
        nt.links.new(t_floor.outputs["Value"], t_rgb.inputs[ch])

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
    return mix_foam.outputs["Shader"]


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
    from . import _caustic_splice as cs_mod
    from . import shader_nodes as sn

    mat = orig_water_mat.copy()
    mat.name = mat_name
    cs_mod._strip_managed_tags(mat)
    nt = sn._ensure_node_tree(mat)
    _strip_impact_foam_wrappers(nt)

    mat["hoy_water_managed_mat"] = True
    mat["hoy_water_water_splice"] = True
    if rig_id is not None:
        mat[own_mod.KEY_WATER_RIG_ID] = str(rig_id)

    out = cs_mod._get_cycles_output_node(nt)
    if out is None:
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        out.location = (900, 0)

    ext = "REPEAT" if (mode == "periodic" or tile_world_xy) else "EXTEND"
    geo, sep, u_sock, v_sock = sn._world_xy_uv_nodes(nt, cx, cy, domain_size_m, x_base=(-1200, -400))
    comb_uv = nt.nodes.new("ShaderNodeCombineXYZ")
    comb_uv.location = (-340, -400)
    nt.links.new(u_sock, comb_uv.inputs["X"])
    nt.links.new(v_sock, comb_uv.inputs["Y"])

    w_spatial_sock = (
        sn._build_in_bounds_mask(nt, u_sock, v_sock, location=(-420, -680))
        if (mode == "bounded" and not tile_world_xy)
        else None
    )
    if _is_fade_active(offshore_fade_start_m, offshore_fade_end_m):
        fade_sock = build_offshore_fade_mask(
            nt, sep.outputs["X"], sep.outputs["Y"], cx, cy, offshore_fade_start_m, offshore_fade_end_m, location=(-420, -900)
        )
        if w_spatial_sock is not None:
            m_wf = sn._new_math(nt, "MULTIPLY", location=(380, -760))
            nt.links.new(w_spatial_sock, m_wf.inputs[0])
            nt.links.new(fade_sock, m_wf.inputs[1])
            w_spatial_sock = m_wf.outputs["Value"]
        else:
            w_spatial_sock = fade_sock

    if use_true_displacement:
        _build_water_displacement_branch(
            mat, nt, out, sn, comb_uv, w_spatial_sock,
            height_img=height_img, ext=ext, start_frame=start_frame, num_frames=num_frames, is_loop=is_loop,
        )
        nmap_sock = None
    else:
        nmap_sock = _build_water_normal_branch(
            nt, geo, sn, comb_uv, w_spatial_sock,
            normal_img=normal_img, ext=ext, start_frame=start_frame, num_frames=num_frames,
            is_loop=is_loop, water_normal_blend=water_normal_blend,
        )

    surf_in = out.inputs.get("Surface")
    if surf_in is None or not surf_in.is_linked:
        fallback_bsdf = nt.nodes.new("ShaderNodeBsdfGlass")
        fallback_bsdf.inputs["IOR"].default_value = float(ior)
        cur_surf_sock = fallback_bsdf.outputs["BSDF"]
    else:
        cur_surf_sock = surf_in.links[0].from_socket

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
        cur_surf_sock = _build_water_foam_branch(
            nt, sn, comb_uv, w_spatial_sock, nmap_sock, transparent, shadow_mul_sock, cur_surf_sock,
            foam_img=foam_img, ext=ext, start_frame=start_frame, num_frames=num_frames, is_loop=is_loop,
            foam_strength=foam_strength, shore_foam_strength=shore_foam_strength,
            foam_color=foam_color, foam_roughness=foam_roughness, ior=ior,
        )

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
