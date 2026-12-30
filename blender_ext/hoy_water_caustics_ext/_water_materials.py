"""Managed Cycles water and Beer-Lambert floor material builders."""

from __future__ import annotations

import bpy
from mathutils import Vector

from . import _rig_ownership as own_mod

_KEY_MAT_RIG_ID = "hoy_water_rig_id"
_WATER_SHADER_STYLES = ("GLASS", "REFRACTION")


def _get_or_create_managed_material(existing_mat, fallback_name: str, rig_id: str | None):
    """Reuse existing_mat only when owned by rig_id; never clobber user datablocks by name."""
    if existing_mat is not None and (rig_id is None or existing_mat.get(_KEY_MAT_RIG_ID) == rig_id):
        if rig_id is not None:
            existing_mat[_KEY_MAT_RIG_ID] = rig_id
        return existing_mat
    mat = bpy.data.materials.new(fallback_name)
    if rig_id is not None:
        mat[_KEY_MAT_RIG_ID] = rig_id
    return mat


def _maybe_offshore_fade_mask(
    nt,
    sep,
    cx: float,
    cy: float,
    offshore_fade_start_m: float,
    offshore_fade_end_m: float,
    *,
    location: tuple[float, float],
):
    if float(offshore_fade_end_m) > 0.0 and float(offshore_fade_end_m) > float(offshore_fade_start_m):
        from . import _caustic_splice as cs_mod

        return cs_mod.build_offshore_fade_mask(
            nt, sep.outputs["X"], sep.outputs["Y"], cx, cy,
            offshore_fade_start_m, offshore_fade_end_m, location=location,
        )
    return None


def _build_water_foam_coat(
    nt,
    sn,
    comb_uv,
    fade_sock,
    surf_sock,
    transparent,
    shadow_mul_sock,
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
    nmap_sock=None,
    loc_offset: tuple[float, float] = (0.0, 0.0),
    mix_location: tuple[float, float] = (560.0, 120.0),
):
    ox, oy = loc_offset
    tex_f = nt.nodes.new("ShaderNodeTexImage")
    tex_f.location = (-20 + ox, -420 + oy)
    tex_f.image = foam_img
    tex_f.extension = ext
    tex_f.interpolation = "Linear"
    sn.configure_image_user(tex_f.image_user, start_frame=start_frame, num_frames=num_frames, is_loop=is_loop)
    nt.links.new(comb_uv.outputs["Vector"], tex_f.inputs["Vector"])

    sep_f = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep_f.location = (180 + ox, -420 + oy)
    nt.links.new(tex_f.outputs["Color"], sep_f.inputs["Vector"])

    f_crest = sn._new_math(nt, "MULTIPLY", location=(320 + ox, -340 + oy))
    f_crest.inputs[1].default_value = float(foam_strength)
    nt.links.new(sep_f.outputs["X"], f_crest.inputs[0])

    f_shore = sn._new_math(nt, "MULTIPLY", location=(320 + ox, -440 + oy))
    f_shore.inputs[1].default_value = float(shore_foam_strength)
    nt.links.new(sep_f.outputs["Y"], f_shore.inputs[0])

    f_splash = sn._new_math(nt, "MULTIPLY", location=(320 + ox, -540 + oy))
    f_splash.inputs[1].default_value = 0.35 * float(foam_strength)
    nt.links.new(sep_f.outputs["Z"], f_splash.inputs[0])

    f_max1 = sn._new_math(nt, "MAXIMUM", location=(460 + ox, -380 + oy))
    nt.links.new(f_crest.outputs["Value"], f_max1.inputs[0])
    nt.links.new(f_shore.outputs["Value"], f_max1.inputs[1])

    foam_cov = sn._new_math(nt, "MAXIMUM", location=(580 + ox, -440 + oy), clamp=True)
    nt.links.new(f_max1.outputs["Value"], foam_cov.inputs[0])
    nt.links.new(f_splash.outputs["Value"], foam_cov.inputs[1])
    foam_cov_sock = foam_cov.outputs["Value"]
    if fade_sock is not None:
        foam_fade = sn._new_math(nt, "MULTIPLY", location=(660 + ox, -440 + oy), clamp=True)
        nt.links.new(foam_cov_sock, foam_fade.inputs[0])
        nt.links.new(fade_sock, foam_fade.inputs[1])
        foam_cov_sock = foam_fade.outputs["Value"]

    foam_bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    foam_bsdf.location = (380 + ox, -240 + oy)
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

    t_mul = sn._new_math(nt, "MULTIPLY", location=(480 + ox, -560 + oy))
    t_mul.inputs[1].default_value = -0.75
    nt.links.new(foam_cov_sock, t_mul.inputs[0])
    t_add = sn._new_math(nt, "ADD", location=(600 + ox, -560 + oy), clamp=True)
    t_add.inputs[1].default_value = 1.0
    nt.links.new(t_mul.outputs["Value"], t_add.inputs[0])
    t_floor = sn._new_math(nt, "MAXIMUM", location=(720 + ox, -560 + oy), clamp=True)
    t_floor.inputs[1].default_value = 0.25
    nt.links.new(t_add.outputs["Value"], t_floor.inputs[0])
    t_rgb = nt.nodes.new("ShaderNodeCombineXYZ")
    t_rgb.location = (840 + ox, -560 + oy)
    for ch in ("X", "Y", "Z"):
        nt.links.new(t_floor.outputs["Value"], t_rgb.inputs[ch])

    t_shadow_mix = sn._new_mix_rgba(nt, location=(980 + ox, -480 + oy), clamp_factor=True)
    nt.links.new(shadow_mul_sock, sn._sock_by_name_type(t_shadow_mix.inputs, "Factor", "VALUE"))
    sn._sock_by_name_type(t_shadow_mix.inputs, "A", "RGBA").default_value = (1.0, 1.0, 1.0, 1.0)
    nt.links.new(t_rgb.outputs["Vector"], sn._sock_by_name_type(t_shadow_mix.inputs, "B", "RGBA"))
    nt.links.new(sn._sock_by_name_type(t_shadow_mix.outputs, "Result", "RGBA"), transparent.inputs["Color"])

    mix_foam = nt.nodes.new("ShaderNodeMixShader")
    mix_foam.location = mix_location
    nt.links.new(foam_cov_sock, mix_foam.inputs["Fac"])
    nt.links.new(surf_sock, mix_foam.inputs[1])
    nt.links.new(foam_bsdf.outputs["BSDF"], mix_foam.inputs[2])
    return foam_bsdf, mix_foam.outputs["Shader"]


def _build_water_height_displacement(
    mat,
    nt,
    sn,
    comb_uv,
    fade_sock,
    *,
    height_img,
    ext: str,
    start_frame: int,
    num_frames: int,
    is_loop: bool,
    loc_offset: tuple[float, float] = (0.0, 0.0),
):
    ox, oy = loc_offset
    mat.displacement_method = "DISPLACEMENT"
    tex_h = nt.nodes.new("ShaderNodeTexImage")
    tex_h.location = (20 + ox, -240 + oy)
    tex_h.image = height_img
    tex_h.extension = ext
    tex_h.interpolation = "Linear"
    sn.configure_image_user(tex_h.image_user, start_frame=start_frame, num_frames=num_frames, is_loop=is_loop)
    nt.links.new(comb_uv.outputs["Vector"], tex_h.inputs["Vector"])

    sep_h = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep_h.location = (300 + ox, -240 + oy)
    nt.links.new(tex_h.outputs["Color"], sep_h.inputs["Vector"])

    eta_sock = sep_h.outputs["X"]
    if fade_sock is not None:
        eta_f = sn._new_math(nt, "MULTIPLY", location=(390 + ox, -240 + oy))
        nt.links.new(eta_sock, eta_f.inputs[0])
        nt.links.new(fade_sock, eta_f.inputs[1])
        eta_sock = eta_f.outputs["Value"]

    disp_vec = nt.nodes.new("ShaderNodeCombineXYZ")
    disp_vec.location = (460 + ox, -240 + oy)
    disp_vec.inputs["X"].default_value = 0.0
    disp_vec.inputs["Y"].default_value = 0.0
    nt.links.new(eta_sock, disp_vec.inputs["Z"])

    disp = nt.nodes.new("ShaderNodeVectorDisplacement")
    disp.space = "WORLD"
    disp.location = (620 + ox, -220 + oy)
    disp.inputs["Midlevel"].default_value = 0.0
    disp.inputs["Scale"].default_value = 1.0
    nt.links.new(disp_vec.outputs["Vector"], disp.inputs["Vector"])
    return disp.outputs["Displacement"]


def _build_water_normal_map_node(
    nt,
    sn,
    comb_uv,
    *,
    normal_img,
    ext: str,
    start_frame: int,
    num_frames: int,
    is_loop: bool,
    tex_loc: tuple[float, float],
    nmap_loc: tuple[float, float],
    strength_sock=None,
):
    tex_n = nt.nodes.new("ShaderNodeTexImage")
    tex_n.location = tex_loc
    tex_n.image = normal_img
    tex_n.extension = ext
    tex_n.interpolation = "Linear"
    sn.configure_image_user(tex_n.image_user, start_frame=start_frame, num_frames=num_frames, is_loop=is_loop)
    nt.links.new(comb_uv.outputs["Vector"], tex_n.inputs["Vector"])

    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nmap.space = "WORLD"
    nmap.location = nmap_loc
    if strength_sock is not None:
        nt.links.new(strength_sock, nmap.inputs["Strength"])
    else:
        nmap.inputs["Strength"].default_value = 1.0
    nt.links.new(tex_n.outputs["Color"], nmap.inputs["Color"])
    return nmap.outputs["Normal"]


def _build_beer_lambert_attenuation(
    nt,
    sn,
    d_eff_sock,
    *,
    absorption_rgb: tuple[float, float, float],
    absorption_density: float,
    loc_offset: tuple[float, float] = (0.0, 0.0),
):
    ox, oy = loc_offset
    sigma_node = nt.nodes.new("ShaderNodeCombineXYZ")
    sigma_node.name = sn.NODE_ABSORPTION_RGB
    sigma_node.label = "Absorption RGB"
    sigma_node.location = (-820 + ox, -440 + oy)
    sigma_node.inputs["X"].default_value = float(absorption_rgb[0])
    sigma_node.inputs["Y"].default_value = float(absorption_rgb[1])
    sigma_node.inputs["Z"].default_value = float(absorption_rgb[2])

    rho_node = nt.nodes.new("ShaderNodeValue")
    rho_node.name = sn.NODE_ABSORPTION_DENSITY
    rho_node.label = "Absorption Density"
    rho_node.location = (-820 + ox, -580 + oy)
    rho_node.outputs[0].default_value = float(absorption_density)

    neg_rho = sn._new_math(nt, "MULTIPLY", location=(-640 + ox, -580 + oy))
    neg_rho.inputs[1].default_value = -1.0
    nt.links.new(rho_node.outputs[0], neg_rho.inputs[0])
    neg_rho_d = sn._new_math(nt, "MULTIPLY", location=(-480 + ox, -440 + oy))
    nt.links.new(neg_rho.outputs["Value"], neg_rho_d.inputs[0])
    nt.links.new(d_eff_sock, neg_rho_d.inputs[1])

    att_vec = nt.nodes.new("ShaderNodeVectorMath")
    att_vec.operation = "SCALE"
    att_vec.location = (-320 + ox, -440 + oy)
    nt.links.new(sigma_node.outputs["Vector"], att_vec.inputs[0])
    nt.links.new(neg_rho_d.outputs["Value"], att_vec.inputs["Scale"])

    sep_att = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep_att.location = (-160 + ox, -440 + oy)
    nt.links.new(att_vec.outputs["Vector"], sep_att.inputs["Vector"])

    comb_t = nt.nodes.new("ShaderNodeCombineXYZ")
    comb_t.location = (180 + ox, -440 + oy)
    for idx, ch in enumerate(("X", "Y", "Z")):
        exp_nd = sn._new_math(nt, "EXPONENT", location=(ox, -340 + oy - idx * 100))
        nt.links.new(sep_att.outputs[ch], exp_nd.inputs[0])
        nt.links.new(exp_nd.outputs["Value"], comb_t.inputs[ch])
    return comb_t.outputs["Vector"]


def _wire_water_surface_detail(
    mat,
    nt,
    out,
    sn,
    comb_uv,
    fade_sock,
    base_bsdf,
    foam_bsdf,
    *,
    use_true_displacement: bool,
    height_img,
    normal_img,
    ext: str,
    start_frame: int,
    num_frames: int,
    is_loop: bool,
) -> None:
    if use_true_displacement:
        disp_sock = _build_water_height_displacement(
            mat, nt, sn, comb_uv, fade_sock,
            height_img=height_img, ext=ext, start_frame=start_frame, num_frames=num_frames, is_loop=is_loop,
        )
        nt.links.new(disp_sock, out.inputs["Displacement"])
        return

    mat.displacement_method = "BUMP"
    nmap_sock = _build_water_normal_map_node(
        nt, sn, comb_uv,
        normal_img=normal_img, ext=ext, start_frame=start_frame, num_frames=num_frames, is_loop=is_loop,
        tex_loc=(-20, -20), nmap_loc=(200, -20), strength_sock=fade_sock,
    )
    nt.links.new(nmap_sock, base_bsdf.inputs["Normal"])
    if foam_bsdf is not None:
        nt.links.new(nmap_sock, foam_bsdf.inputs["Normal"])


def _build_shadow_bypass_nodes(
    nt,
    sn,
    *,
    shadow_bypass_enable: float,
    lp_loc: tuple[float, float],
    val_loc: tuple[float, float],
    mul_loc: tuple[float, float],
    max_loc: tuple[float, float],
):
    """Build standard LightPath shadow/diffuse ray bypass nodes shared by managed water materials."""
    lp = nt.nodes.new("ShaderNodeLightPath")
    lp.location = lp_loc
    bypass_val = nt.nodes.new("ShaderNodeValue")
    bypass_val.name = sn.NODE_SHADOW_BYPASS
    bypass_val.label = "Shadow Bypass Enable"
    bypass_val.location = val_loc
    bypass_val.outputs[0].default_value = float(shadow_bypass_enable)
    shadow_mul = sn._new_math(nt, "MULTIPLY", location=mul_loc)
    nt.links.new(lp.outputs["Is Shadow Ray"], shadow_mul.inputs[0])
    nt.links.new(bypass_val.outputs[0], shadow_mul.inputs[1])
    fac_max = sn._new_math(nt, "MAXIMUM", location=max_loc, clamp=True)
    nt.links.new(shadow_mul.outputs["Value"], fac_max.inputs[0])
    nt.links.new(lp.outputs["Is Diffuse Ray"], fac_max.inputs[1])
    return shadow_mul.outputs["Value"], fac_max.outputs["Value"]


def build_water_material(
    mat_name: str,
    *,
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
    shadow_bypass_enable: float = 1.0,
    foam_img=None,
    foam_strength: float = 0.85,
    shore_foam_strength: float = 0.85,
    foam_color: tuple[float, float, float] = (0.94, 0.96, 0.98),
    foam_roughness: float = 0.45,
    water_shader_style: str = "GLASS",
    tile_world_xy: bool = False,
    offshore_fade_start_m: float = 0.0,
    offshore_fade_end_m: float = 0.0,
    existing_mat=None,
    rig_id: str | None = None,
):
    """Build or update the managed water surface Cycles material."""
    from . import shader_nodes as sn

    style = str(water_shader_style or "GLASS").upper()
    if style not in _WATER_SHADER_STYLES:
        raise ValueError(f"Unsupported water_shader_style {water_shader_style!r}; expected {_WATER_SHADER_STYLES}.")

    mat = _get_or_create_managed_material(existing_mat, mat_name, rig_id)
    nt = sn._ensure_node_tree(mat)
    sn._clear_node_tree(nt)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (900, 0)

    _geo, sep, u_sock, v_sock = sn._world_xy_uv_nodes(nt, cx, cy, domain_size_m, x_base=(-1050, 0))
    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    comb.location = (-200, 0)
    nt.links.new(u_sock, comb.inputs["X"])
    nt.links.new(v_sock, comb.inputs["Y"])

    ext = "REPEAT" if (mode == "periodic" or tile_world_xy) else "EXTEND"
    fade_sock = _maybe_offshore_fade_mask(
        nt, sep, cx, cy, offshore_fade_start_m, offshore_fade_end_m, location=(-620, -560)
    )

    bsdf_id = "ShaderNodeBsdfRefraction" if style == "REFRACTION" else "ShaderNodeBsdfGlass"
    base_bsdf = nt.nodes.new(bsdf_id)
    base_bsdf.location = (380, 140)
    base_bsdf.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    base_bsdf.inputs["Roughness"].default_value = 0.01 if style == "REFRACTION" else 0.015
    base_bsdf.inputs["IOR"].default_value = float(ior)

    transparent = nt.nodes.new("ShaderNodeBsdfTransparent")
    transparent.location = (380, -80)
    transparent.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    shadow_mul_sock, fac_max_sock = _build_shadow_bypass_nodes(
        nt,
        sn,
        shadow_bypass_enable=shadow_bypass_enable,
        lp_loc=(40, 360),
        val_loc=(40, 220),
        mul_loc=(240, 300),
        max_loc=(420, 320),
    )

    if foam_img is not None:
        foam_bsdf, water_surface_sock = _build_water_foam_coat(
            nt, sn, comb, fade_sock, base_bsdf.outputs["BSDF"], transparent, shadow_mul_sock,
            foam_img=foam_img, ext=ext, start_frame=start_frame, num_frames=num_frames,
            is_loop=is_loop, foam_strength=foam_strength, shore_foam_strength=shore_foam_strength,
            foam_color=foam_color, foam_roughness=foam_roughness, ior=ior,
        )
    else:
        foam_bsdf = None
        water_surface_sock = base_bsdf.outputs["BSDF"]

    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    mix_sh.location = (740, 80)
    nt.links.new(fac_max_sock, mix_sh.inputs["Fac"])
    nt.links.new(water_surface_sock, mix_sh.inputs[1])
    nt.links.new(transparent.outputs["BSDF"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])

    _wire_water_surface_detail(
        mat, nt, out, sn, comb, fade_sock, base_bsdf, foam_bsdf,
        use_true_displacement=use_true_displacement, height_img=height_img, normal_img=normal_img,
        ext=ext, start_frame=start_frame, num_frames=num_frames, is_loop=is_loop,
    )
    mat["hoy_water_managed_mat"] = True
    return mat


def _unwrap_splice_base_color(bc_sock) -> tuple[float, float, float, float] | None:
    cur_sock = bc_sock
    seen_nodes: set = set()
    while cur_sock is not None and cur_sock.is_linked:
        active_lk = next(
            (
                lk for lk in cur_sock.links
                if not getattr(lk, "is_muted", False) and getattr(lk, "is_valid", True) is not False
            ),
            None,
        )
        up_node = active_lk.from_node if active_lk is not None else None
        if (
            up_node is None
            or up_node in seen_nodes
            or not bool(own_mod._get_prop(up_node, "hoy_water_caustic_splice"))
        ):
            return None
        seen_nodes.add(up_node)
        cur_sock = up_node.inputs.get("Base Color")
    if cur_sock is not None and not cur_sock.is_linked:
        v = cur_sock.default_value
        return (float(v[0]), float(v[1]), float(v[2]), float(v[3]))
    return None


def _extract_orig_base_and_roughness(orig_mat) -> tuple[tuple[float, float, float, float], float]:
    default_color = (0.65, 0.72, 0.75, 1.0)
    default_rough = 0.65
    if orig_mat is None:
        return default_color, default_rough
    nt = getattr(orig_mat, "node_tree", None)
    if nt is None:
        dc = getattr(orig_mat, "diffuse_color", default_color)
        return (float(dc[0]), float(dc[1]), float(dc[2]), float(dc[3])), float(getattr(orig_mat, "roughness", default_rough))
    for node in nt.nodes:
        if node.type != "BSDF_PRINCIPLED":
            continue
        bc_sock = node.inputs.get("Base Color")
        rg_sock = node.inputs.get("Roughness")
        bc = default_color
        if bc_sock is not None:
            if not bc_sock.is_linked:
                v = bc_sock.default_value
                bc = (float(v[0]), float(v[1]), float(v[2]), float(v[3]))
            else:
                unwrapped = _unwrap_splice_base_color(bc_sock)
                if unwrapped is not None:
                    bc = unwrapped
        rg = float(rg_sock.default_value) if (rg_sock is not None and not rg_sock.is_linked) else default_rough
        return bc, rg
    return default_color, default_rough


def _build_floor_depth_and_absorption(
    nt,
    sn,
    sep,
    fade_sock,
    base_col,
    *,
    surface_height_img,
    cx: float,
    cy: float,
    z_water: float,
    domain_size_m: float,
    mode: str,
    tile_world_xy: bool,
    absorption_rgb: tuple[float, float, float],
    absorption_density: float,
):
    from . import _splice_graph as sg_mod

    ext_surf = "REPEAT" if (mode == "periodic" or tile_world_xy) else "EXTEND"
    z_surf_sock = sg_mod._build_surface_waterline_z(
        nt, sep, sn, surface_height_img=surface_height_img,
        cx=cx, cy=cy, z_water=z_water, domain_size_m=domain_size_m, ext_surf=ext_surf,
    )
    sub_d = sn._new_math(nt, "SUBTRACT", location=(-820, -240))
    if z_surf_sock is not None:
        nt.links.new(z_surf_sock, sub_d.inputs[0])
    else:
        sub_d.inputs[0].default_value = float(z_water)
    nt.links.new(sep.outputs["Z"], sub_d.inputs[1])

    d_node = sn._new_math(nt, "MAXIMUM", location=(-660, -240))
    d_node.inputs[1].default_value = 0.0
    nt.links.new(sub_d.outputs["Value"], d_node.inputs[0])
    d_eff_sock = d_node.outputs["Value"]
    if fade_sock is not None:
        d_f = sn._new_math(nt, "MULTIPLY", location=(-560, -240))
        nt.links.new(d_eff_sock, d_f.inputs[0])
        nt.links.new(fade_sock, d_f.inputs[1])
        d_eff_sock = d_f.outputs["Value"]

    comb_t_sock = _build_beer_lambert_attenuation(
        nt, sn, d_eff_sock,
        absorption_rgb=absorption_rgb, absorption_density=absorption_density,
    )

    base_node = nt.nodes.new("ShaderNodeRGB")
    base_node.location = (180, -240)
    base_node.outputs[0].default_value = base_col
    base_att = nt.nodes.new("ShaderNodeVectorMath")
    base_att.operation = "MULTIPLY"
    base_att.location = (400, -300)
    nt.links.new(base_node.outputs[0], base_att.inputs[0])
    nt.links.new(comb_t_sock, base_att.inputs[1])
    return z_surf_sock, d_node, base_att


def _build_floor_caustic_branch(
    nt,
    sn,
    sep,
    z_surf_sock,
    d_node,
    fade_sock,
    base_att,
    cs_node,
    gm_node,
    pk_node,
    shx_node,
    shy_node,
    *,
    caustics_img,
    secondary_caustics_img,
    cx: float,
    cy: float,
    z_water: float,
    domain_size_m: float,
    depth_m: float,
    mode: str,
    tile_world_xy: bool,
    start_frame: int,
    num_frames: int,
    is_loop: bool,
    caustic_contrast: float,
    sx2_slope: float,
    sy2_slope: float,
):
    from . import _caustic_splice as cs_mod
    from . import _splice_graph as sg_mod

    ext = "REPEAT" if (mode == "periodic" or tile_world_xy) else "CLIP"
    px_rel = sn._new_math(nt, "SUBTRACT", location=(-520, 140))
    px_rel.inputs[1].default_value = float(cx)
    nt.links.new(sep.outputs["X"], px_rel.inputs[0])
    py_rel = sn._new_math(nt, "SUBTRACT", location=(-520, 0))
    py_rel.inputs[1].default_value = float(cy)
    nt.links.new(sep.outputs["Y"], py_rel.inputs[0])
    h_bed = sn._new_math(nt, "SUBTRACT", location=(-520, -140))
    nt.links.new(sep.outputs["Z"], h_bed.inputs[0])
    h_bed.inputs[1].default_value = float(z_water) - float(depth_m)

    uv1_sock, u_sock, v_sock = sg_mod._build_shifted_uv_socket(
        nt, sn, px_rel, py_rel, h_bed, shx_node, shy_node, domain_size_m, 0
    )
    tex_c = nt.nodes.new("ShaderNodeTexImage")
    tex_c.location = (380, 160)
    tex_c.image = caustics_img
    tex_c.extension = ext
    tex_c.interpolation = "Linear"
    sn.configure_image_user(tex_c.image_user, start_frame=start_frame, num_frames=num_frames, is_loop=is_loop)
    nt.links.new(uv1_sock, tex_c.inputs["Vector"])

    bounded_no_tile = mode == "bounded" and not tile_world_xy
    in_bounds_1 = sn._build_in_bounds_mask(nt, u_sock, v_sock, location=(120, -120)) if bounded_no_tile else None
    in_bounds_2 = None

    if secondary_caustics_img is not None:
        shx2_node = nt.nodes.new("ShaderNodeValue")
        shx2_node.name = sn.NODE_CAUSTIC_SHIFT2_X
        shx2_node.label = "Caustic Shift2 X"
        shx2_node.location = (-520, 420)
        shx2_node.outputs[0].default_value = sx2_slope
        shy2_node = nt.nodes.new("ShaderNodeValue")
        shy2_node.name = sn.NODE_CAUSTIC_SHIFT2_Y
        shy2_node.label = "Caustic Shift2 Y"
        shy2_node.location = (-520, 340)
        shy2_node.outputs[0].default_value = sy2_slope

        uv2_sock, u2_sock, v2_sock = sg_mod._build_shifted_uv_socket(
            nt, sn, px_rel, py_rel, h_bed, shx2_node, shy2_node, domain_size_m, 260
        )
        tex_c2 = nt.nodes.new("ShaderNodeTexImage")
        tex_c2.location = (380, 420)
        tex_c2.image = secondary_caustics_img
        tex_c2.extension = ext
        tex_c2.interpolation = "Linear"
        sn.configure_image_user(tex_c2.image_user, start_frame=start_frame, num_frames=num_frames, is_loop=is_loop)
        nt.links.new(uv2_sock, tex_c2.inputs["Vector"])

        c1_sock, c2_sock = tex_c.outputs["Color"], tex_c2.outputs["Color"]
        if bounded_no_tile:
            in_bounds_2 = sn._build_in_bounds_mask(nt, u2_sock, v2_sock, location=(120, 420))
            c1_sock = sg_mod._gate_to_white(nt, sn, in_bounds_1, c1_sock, location=(440, 160))
            c2_sock = sg_mod._gate_to_white(nt, sn, in_bounds_2, c2_sock, location=(440, 420))
        mix_seq = sn._new_mix_rgba(nt, location=(500, 280), clamp_factor=True)
        mix_seq.clamp_result = False
        nt.links.new(gm_node.outputs[0], sn._sock_by_name_type(mix_seq.inputs, "Factor", "VALUE"))
        nt.links.new(c1_sock, sn._sock_by_name_type(mix_seq.inputs, "A", "RGBA"))
        nt.links.new(c2_sock, sn._sock_by_name_type(mix_seq.inputs, "B", "RGBA"))
        c_raw_sock = sn._sock_by_name_type(mix_seq.outputs, "Result", "RGBA")
    else:
        c_raw_sock = tex_c.outputs["Color"]

    ct_node = nt.nodes.new("ShaderNodeValue")
    ct_node.name = sn.NODE_CAUSTIC_CONTRAST
    ct_node.label = "Caustic Contrast"
    ct_node.location = (380, -40)
    ct_node.outputs[0].default_value = max(0.1, float(caustic_contrast))
    c_raw_sock = cs_mod._build_contrast_power(nt, c_raw_sock, ct_node, location=(420, -40))
    c_capped_sock = cs_mod._build_camera_cap_and_diffuse_clamp(nt, c_raw_sock, pk_node, location=(420, 40))

    div_f = sn._new_math(nt, "DIVIDE", location=(-200, -180), clamp=True)
    div_f.inputs[1].default_value = max(0.05, 0.15 * float(depth_m))
    nt.links.new(d_node.outputs["Value"], div_f.inputs[0])

    under_water = sn._new_math(nt, "LESS_THAN", location=(-200, -290))
    if z_surf_sock is not None:
        nt.links.new(z_surf_sock, under_water.inputs[1])
    else:
        under_water.inputs[1].default_value = float(z_water)
    nt.links.new(sep.outputs["Z"], under_water.inputs[0])

    r_focus = sn._new_math(nt, "MULTIPLY", location=(-20, -210))
    nt.links.new(div_f.outputs["Value"], r_focus.inputs[0])
    nt.links.new(under_water.outputs["Value"], r_focus.inputs[1])
    eff_fac = sn._new_math(nt, "MULTIPLY", location=(200, 260))
    nt.links.new(cs_node.outputs[0], eff_fac.inputs[0])
    nt.links.new(r_focus.outputs["Value"], eff_fac.inputs[1])
    fac_sock = eff_fac.outputs["Value"]

    if bounded_no_tile:
        if in_bounds_2 is not None:
            ib_any = sn._new_math(nt, "MAXIMUM", location=(260, 320), clamp=True)
            nt.links.new(in_bounds_1, ib_any.inputs[0])
            nt.links.new(in_bounds_2, ib_any.inputs[1])
            floor_ib = ib_any.outputs["Value"]
        else:
            floor_ib = in_bounds_1
        eff_fac_bounded = sn._new_math(nt, "MULTIPLY", location=(360, 320))
        nt.links.new(fac_sock, eff_fac_bounded.inputs[0])
        nt.links.new(floor_ib, eff_fac_bounded.inputs[1])
        fac_sock = eff_fac_bounded.outputs["Value"]

    if fade_sock is not None:
        eff_fac_faded = sn._new_math(nt, "MULTIPLY", location=(460, 320))
        nt.links.new(fac_sock, eff_fac_faded.inputs[0])
        nt.links.new(fade_sock, eff_fac_faded.inputs[1])
        fac_sock = eff_fac_faded.outputs["Value"]

    c_res = sg_mod._gate_to_white(nt, sn, fac_sock, c_capped_sock, location=(600, 220))
    c_diff = sg_mod._build_diffuse_clamp(nt, c_res, location=(600, 40))

    final_mul = nt.nodes.new("ShaderNodeVectorMath")
    final_mul.operation = "MULTIPLY"
    final_mul.location = (760, -280)
    nt.links.new(base_att.outputs["Vector"], final_mul.inputs[0])
    nt.links.new(c_diff, final_mul.inputs[1])
    return final_mul.outputs["Vector"]


def build_floor_material(
    mat_name: str,
    *,
    orig_mat,
    caustics_img,
    cx: float,
    cy: float,
    z_water: float,
    domain_size_m: float,
    depth_m: float,
    mode: str,
    sun_dir_unit: Vector,
    ior: float,
    start_frame: int,
    num_frames: int,
    is_loop: bool,
    bathymetry_used: bool,
    caustic_strength: float,
    absorption_rgb: tuple[float, float, float],
    absorption_density: float,
    shader_projection_enabled: bool,
    surface_height_img=None,
    secondary_caustics_img=None,
    secondary_sun_dir_unit: Vector | None = None,
    secondary_ior: float | None = None,
    caustic_golden_mix: float = 0.0,
    caustic_contrast: float = 1.0,
    caustic_camera_max_peak: float = 0.0,
    tile_world_xy: bool = False,
    offshore_fade_start_m: float = 0.0,
    offshore_fade_end_m: float = 0.0,
    projection_mode: str = "SHADER_PROJECTION",
    owner_obj=None,
    existing_mat=None,
    rig_id: str | None = None,
):
    """Build or update managed floor material (Beer-Lambert + optional SHADER_PROJECTION)."""
    from . import _splice_graph as sg_mod
    from . import shader_nodes as sn

    mat = _get_or_create_managed_material(existing_mat, mat_name, rig_id)
    eff_secondary_ior = float(ior) if secondary_ior is None else float(secondary_ior)
    mat["hoy_water_bathymetry_used"] = bool(bathymetry_used)
    mat["hoy_water_projection_mode"] = str(projection_mode)
    mat["hoy_water_ior"] = float(ior)
    mat["hoy_water_depth_m"] = float(depth_m)
    mat["hoy_water_shader_projection_enabled"] = bool(shader_projection_enabled)
    if secondary_sun_dir_unit is not None or secondary_caustics_img is not None:
        mat["hoy_water_secondary_ior"] = eff_secondary_ior
    if secondary_sun_dir_unit is not None:
        mat["hoy_water_secondary_sun_dir"] = [
            float(secondary_sun_dir_unit.x),
            float(secondary_sun_dir_unit.y),
            float(secondary_sun_dir_unit.z),
        ]
    if owner_obj is not None:
        mat["hoy_water_owner_obj"] = owner_obj

    nt = sn._ensure_node_tree(mat)
    sn._clear_node_tree(nt)
    base_col, rough = _extract_orig_base_and_roughness(orig_mat)

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (1200, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (900, 0)
    bsdf.inputs["Metallic"].default_value = 0.0
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = rough
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    geo = nt.nodes.new("ShaderNodeNewGeometry")
    geo.location = (-1200, 0)
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-1020, 0)
    nt.links.new(geo.outputs["Position"], sep.inputs["Vector"])

    fade_sock = _maybe_offshore_fade_mask(
        nt, sep, cx, cy, offshore_fade_start_m, offshore_fade_end_m, location=(-840, -680)
    )

    z_surf_sock, d_node, base_att = _build_floor_depth_and_absorption(
        nt, sn, sep, fade_sock, base_col,
        surface_height_img=surface_height_img, cx=cx, cy=cy, z_water=z_water,
        domain_size_m=domain_size_m, mode=mode, tile_world_xy=tile_world_xy,
        absorption_rgb=absorption_rgb, absorption_density=absorption_density,
    )

    cs_node = nt.nodes.new("ShaderNodeValue")
    cs_node.name = sn.NODE_CAUSTIC_STRENGTH
    cs_node.label = "Caustic Strength"
    cs_node.location = (-200, 220)
    cs_node.outputs[0].default_value = float(caustic_strength) if shader_projection_enabled else 0.0
    gm_node = nt.nodes.new("ShaderNodeValue")
    gm_node.name = sn.NODE_CAUSTIC_GOLDEN_MIX
    gm_node.label = "Caustic Golden Mix"
    gm_node.location = (-200, 340)
    gm_node.outputs[0].default_value = max(0.0, min(1.0, float(caustic_golden_mix)))
    pk_node = nt.nodes.new("ShaderNodeValue")
    pk_node.name = sn.NODE_CAUSTIC_CAMERA_MAX_PEAK
    pk_node.label = "Caustic Camera Max Peak"
    pk_node.location = (-200, 460)
    pk_node.outputs[0].default_value = max(0.0, float(caustic_camera_max_peak))

    sx_slope, sy_slope, sx2_slope, sy2_slope = sg_mod._compute_snell_slopes(
        sn, bathymetry_used=bathymetry_used, sun_dir_unit=sun_dir_unit, ior=ior,
        secondary_sun_dir_unit=secondary_sun_dir_unit, eff_secondary_ior=eff_secondary_ior,
    )
    shx_node = nt.nodes.new("ShaderNodeValue")
    shx_node.name = sn.NODE_CAUSTIC_SHIFT_X
    shx_node.label = "Caustic Shift X"
    shx_node.location = (-520, 260)
    shx_node.outputs[0].default_value = sx_slope
    shy_node = nt.nodes.new("ShaderNodeValue")
    shy_node.name = sn.NODE_CAUSTIC_SHIFT_Y
    shy_node.label = "Caustic Shift Y"
    shy_node.location = (-520, 160)
    shy_node.outputs[0].default_value = sy_slope

    if not shader_projection_enabled:
        nt.links.new(base_att.outputs["Vector"], bsdf.inputs["Base Color"])
        mat["hoy_water_managed_mat"] = True
        return mat

    col_out = _build_floor_caustic_branch(
        nt, sn, sep, z_surf_sock, d_node, fade_sock, base_att,
        cs_node, gm_node, pk_node, shx_node, shy_node,
        caustics_img=caustics_img, secondary_caustics_img=secondary_caustics_img,
        cx=cx, cy=cy, z_water=z_water, domain_size_m=domain_size_m, depth_m=depth_m,
        mode=mode, tile_world_xy=tile_world_xy, start_frame=start_frame, num_frames=num_frames,
        is_loop=is_loop, caustic_contrast=caustic_contrast, sx2_slope=sx2_slope, sy2_slope=sy2_slope,
    )
    nt.links.new(col_out, bsdf.inputs["Base Color"])
    mat["hoy_water_managed_mat"] = True
    return mat
