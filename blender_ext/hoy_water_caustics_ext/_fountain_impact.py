"""Water impact contact rig: ripples GN, splash crowns, subdiv clamping, and lifecycle."""

from __future__ import annotations

import math
import random

import bpy

from . import _rig_ownership as own_mod
from ._fountain_common import (
    _MAX_IMPACT_SPOTS,
    _MAX_SUBDIV_FACES,
    _MAX_TOTAL_SPLASH_DROPLETS,
    KEY_CORE_GROUP_KIND,
    KEY_CORE_MANAGED_NG,
    KEY_FOAM_PARAMS_JSON,
    KEY_FOAM_SPLICED_MAT,
    KEY_IMPACT_RIPPLES_MOD,
    KEY_IMPACT_RIPPLES_UID,
    KEY_IMPACT_SUBDIV_MOD,
    KEY_IMPACT_SUBDIV_UID,
    KEY_MANAGED_NG,
    KEY_MANAGED_RIG_KIND,
    _create_point_cloud_obj,
    _find_managed_impact_ripples,
    _find_managed_impact_subdiv,
    _GNBuilder,
    _is_managed_impact_ripples_mod,
    _is_managed_impact_subdiv_mod,
    _is_obj_live,
    _make_droplet_mat,
    _remove_managed_objects,
    _resolve_water_uid,
    _safe_remove_unused_ng,
    _same_mod,
)
from ._fountain_foam import (
    hook_water_impact_foam_shader,
    unhook_water_impact_foam_shader,
)
from ._fountain_sampling import (
    _normalize_spots,
    _project_spots_z_batch,
    _stable_water_surface_z,
    estimate_subdiv_faces,
    strip_orphaned_impact_foam_materials,
)


def _add_impact_spot_nodes(
    gb: _GNBuilder,
    px,
    py,
    sec,
    warp_low,
    warp_med,
    ring_mod,
    ix: float,
    iy: float,
    w: float,
    idx: int,
    *,
    ripple_amplitude_m: float,
    crater_depth_m: float,
    wl_inv: float,
    pulse_s: float,
    foam_radius_m: float,
    foam_strength: float,
    foam_warp_strength: float,
    seed: int,
):
    mop, mr = gb.mop, gb.mr
    rng = random.Random(int(seed) + idx * 97)  # nosec B311
    rad_scale = rng.uniform(0.68, 1.32) * (0.72 if w < 0.75 else 1.0)
    str_scale = rng.uniform(0.65, 1.28) * w
    omega = rng.uniform(20.0, 34.0) * pulse_s
    k_wave = rng.uniform(38.0, 50.0) * wl_inv
    phase0 = rng.uniform(0.0, 2.0 * math.pi)
    ell_ang = rng.uniform(0.0, math.pi)
    ell_stretch = rng.uniform(0.84, 1.18)
    ec, es = math.cos(ell_ang), math.sin(ell_ang)

    dx = mop("SUBTRACT", px, float(ix))
    dy = mop("SUBTRACT", py, float(iy))
    d2 = mop("ADD", mop("MULTIPLY", dx, dx), mop("MULTIPLY", dy, dy))
    d = mop("SQRT", d2)

    phase = mop("ADD", mop("SUBTRACT", mop("MULTIPLY", k_wave, d), mop("MULTIPLY", omega, sec)), phase0)
    sin_p = mop("SINE", phase)
    env_r = mop("EXPONENT", mop("DIVIDE", d, -0.34 * rad_scale))
    center_ramp = mr(d, 0.0, 0.035, 0.0, 1.0, clamp=True)
    ring = mop("MULTIPLY", mop("MULTIPLY", float(ripple_amplitude_m) * str_scale, env_r), mop("MULTIPLY", sin_p, center_ramp))
    crater_r = 0.075 * rad_scale
    crater_e = mop("EXPONENT", mop("MULTIPLY", -1.0, mop("DIVIDE", d2, crater_r * crater_r)))
    crater = mop("MULTIPLY", -abs(float(crater_depth_m)) * str_scale, crater_e)

    lx = mop("MULTIPLY", mop("ADD", mop("MULTIPLY", dx, ec), mop("MULTIPLY", dy, es)), ell_stretch)
    ly = mop("MULTIPLY", mop("SUBTRACT", mop("MULTIPLY", dy, ec), mop("MULTIPLY", dx, es)), 1.0 / ell_stretch)
    d_ell = mop("SQRT", mop("ADD", mop("MULTIPLY", lx, lx), mop("MULTIPLY", ly, ly)))
    d_foam = mop(
        "MAXIMUM",
        mop("ADD", mop("ADD", d_ell, mop("MULTIPLY", float(foam_warp_strength), warp_low)), mop("MULTIPLY", 0.42 * float(foam_warp_strength), warp_med)),
        0.0,
    )
    r_core = max(0.01, float(foam_radius_m) * rad_scale)
    foam_core = mop(
        "MULTIPLY",
        float(foam_strength) * str_scale,
        mop("EXPONENT", mop("MULTIPLY", -1.0, mop("DIVIDE", mop("MULTIPLY", d_foam, d_foam), r_core * r_core))),
    )
    sin_pos = mop("MAXIMUM", sin_p, 0.0)
    foam_ring = mop(
        "MULTIPLY",
        mop("MULTIPLY", 0.53 * float(foam_strength) * str_scale, mop("EXPONENT", mop("DIVIDE", d_foam, -0.24 * rad_scale))),
        mop("MULTIPLY", mop("MULTIPLY", sin_pos, sin_pos), ring_mod),
    )
    return ring, crater, mop("ADD", foam_core, foam_ring)


def _add_pedestal_ring_nodes(
    gb: _GNBuilder,
    px,
    py,
    sec,
    warp_low,
    pedestal_world_xy: tuple[float, float],
    pedestal_radius_m: float,
    ripple_amplitude_m: float,
    wl_inv: float,
    pulse_s: float,
    foam_strength: float,
    foam_warp_strength: float,
):
    mop, mr = gb.mop, gb.mr
    pdx = mop("SUBTRACT", px, float(pedestal_world_xy[0]))
    pdy = mop("SUBTRACT", py, float(pedestal_world_xy[1]))
    r_ped = mop("SQRT", mop("ADD", mop("MULTIPLY", pdx, pdx), mop("MULTIPLY", pdy, pdy)))
    d_ped = mop("ABSOLUTE", mop("SUBTRACT", r_ped, float(pedestal_radius_m)))
    ped_ramp = mr(r_ped, max(0.02, float(pedestal_radius_m) - 0.07), max(0.05, float(pedestal_radius_m) - 0.02), 0.0, 1.0, clamp=True)
    ped_h = mop(
        "MULTIPLY",
        mop("MULTIPLY", 0.43 * float(ripple_amplitude_m), mop("EXPONENT", mop("DIVIDE", d_ped, -0.22))),
        mop("MULTIPLY", mop("SINE", mop("SUBTRACT", mop("MULTIPLY", 48.0 * wl_inv, r_ped), mop("MULTIPLY", 24.0 * pulse_s, sec))), ped_ramp),
    )
    d_ped_f = mop("MAXIMUM", mop("ADD", d_ped, mop("MULTIPLY", 0.58 * float(foam_warp_strength), warp_low)), 0.0)
    ped_f = mop(
        "MULTIPLY",
        0.50 * float(foam_strength),
        mop("EXPONENT", mop("MULTIPLY", -1.0, mop("DIVIDE", mop("MULTIPLY", d_ped_f, d_ped_f), 0.085 * 0.085))),
    )
    return ped_h, ped_f


def _build_water_impact_ripples_ng(
    world_spots: list[tuple[float, float, float]],
    *,
    pedestal_world_xy: tuple[float, float],
    ng_name: str,
    ripple_amplitude_m: float,
    crater_depth_m: float,
    ripple_wavelength_scale: float,
    ripple_pulse_scale: float,
    foam_radius_m: float,
    foam_strength: float,
    foam_warp_strength: float,
    include_pedestal_ring: bool,
    pedestal_radius_m: float,
    seed: int,
):
    """Build world-space GN tree tagged with hoy_water_managed_ng so rest sampling hides it."""
    old = bpy.data.node_groups.get(ng_name)
    if old is not None and old.users == 0 and bool(old.get(KEY_MANAGED_NG)):
        bpy.data.node_groups.remove(old)
    ng = bpy.data.node_groups.new(ng_name, "GeometryNodeTree")
    ng[KEY_MANAGED_NG] = True
    ng[KEY_CORE_MANAGED_NG] = True
    ng[KEY_CORE_GROUP_KIND] = "impact_ripples"

    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    for sock_name in ("Ripple Scale", "Crater Scale", "Foam Scale"):
        ng.interface.new_socket(sock_name, in_out="INPUT", socket_type="NodeSocketFloat").default_value = 1.0
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    gb = _GNBuilder(ng)
    n, lk, mop, mr = gb.n, gb.lk, gb.mop, gb.mr
    src = n("NodeGroupInput")
    dst = n("NodeGroupOutput")
    sec = n("GeometryNodeInputSceneTime").outputs["Seconds"]

    inv_mat, _wpos, sep = gb.world_pos_nodes()
    px, py = sep.outputs["X"], sep.outputs["Y"]

    n_coord = n("ShaderNodeCombineXYZ")
    lk(px, n_coord.inputs["X"])
    lk(py, n_coord.inputs["Y"])
    lk(mop("MULTIPLY", sec, 0.25), n_coord.inputs["Z"])

    n_low = n("ShaderNodeTexNoise")
    n_low.noise_dimensions = "3D"
    n_low.inputs["Scale"].default_value = 6.5
    n_low.inputs["Detail"].default_value = 4.0
    n_low.inputs["Roughness"].default_value = 0.55
    lk(n_coord.outputs["Vector"], n_low.inputs["Vector"])
    warp_low = mop("MULTIPLY", mop("SUBTRACT", n_low.outputs["Fac"], 0.5), 2.0)

    n_med = n("ShaderNodeTexNoise")
    n_med.noise_dimensions = "3D"
    n_med.inputs["Scale"].default_value = 14.0
    n_med.inputs["Detail"].default_value = 5.0
    n_med.inputs["Roughness"].default_value = 0.60
    lk(n_coord.outputs["Vector"], n_med.inputs["Vector"])
    warp_med = mop("MULTIPLY", mop("SUBTRACT", n_med.outputs["Fac"], 0.5), 2.0)
    ring_mod = mr(mop("ADD", 0.5, mop("MULTIPLY", 0.5, warp_med)), 0.0, 1.0, 0.0, 1.0, clamp=True)

    wl_inv = 1.0 / max(0.05, float(ripple_wavelength_scale))
    pulse_s = max(0.0, float(ripple_pulse_scale))
    total_ring = None
    total_crater = None
    total_foam = None

    for idx, (ix, iy, w) in enumerate(world_spots):
        ring, crater, f_i = _add_impact_spot_nodes(
            gb, px, py, sec, warp_low, warp_med, ring_mod, ix, iy, w, idx,
            ripple_amplitude_m=ripple_amplitude_m,
            crater_depth_m=crater_depth_m,
            wl_inv=wl_inv,
            pulse_s=pulse_s,
            foam_radius_m=foam_radius_m,
            foam_strength=foam_strength,
            foam_warp_strength=foam_warp_strength,
            seed=seed,
        )
        total_ring = ring if total_ring is None else mop("ADD", total_ring, ring)
        total_crater = crater if total_crater is None else mop("ADD", total_crater, crater)
        total_foam = f_i if total_foam is None else mop("ADD", total_foam, f_i)

    if include_pedestal_ring:
        ped_h, ped_f = _add_pedestal_ring_nodes(
            gb, px, py, sec, warp_low,
            pedestal_world_xy, pedestal_radius_m, ripple_amplitude_m,
            wl_inv, pulse_s, foam_strength, foam_warp_strength,
        )
        total_ring = ped_h if total_ring is None else mop("ADD", total_ring, ped_h)
        total_foam = ped_f if total_foam is None else mop("ADD", total_foam, ped_f)

    ring_val = 0.0 if total_ring is None else mop("MULTIPLY", total_ring, src.outputs["Ripple Scale"])
    crater_val = 0.0 if total_crater is None else mop("MULTIPLY", total_crater, src.outputs["Crater Scale"])
    total_h = mop("ADD", ring_val, crater_val)

    foam_scaled = 0.0 if total_foam is None else mop("MULTIPLY", total_foam, src.outputs["Foam Scale"])
    clamp_foam = n("ShaderNodeClamp")
    clamp_foam.inputs["Min"].default_value = 0.0
    clamp_foam.inputs["Max"].default_value = 1.0
    if isinstance(foam_scaled, (int, float)):
        clamp_foam.inputs["Value"].default_value = float(foam_scaled)
    else:
        lk(foam_scaled, clamp_foam.inputs["Value"])

    disp_w = n("ShaderNodeCombineXYZ")
    if isinstance(total_h, (int, float)):
        disp_w.inputs["Z"].default_value = float(total_h)
    else:
        lk(total_h, disp_w.inputs["Z"])
    disp_l = n("FunctionNodeTransformDirection")
    lk(disp_w.outputs["Vector"], disp_l.inputs["Direction"])
    lk(inv_mat.outputs["Matrix"], disp_l.inputs["Transform"])

    set_pos = n("GeometryNodeSetPosition")
    lk(src.outputs["Geometry"], set_pos.inputs["Geometry"])
    lk(disp_l.outputs["Direction"], set_pos.inputs["Offset"])

    store_foam = n("GeometryNodeStoreNamedAttribute")
    store_foam.data_type = "FLOAT"
    store_foam.domain = "POINT"
    store_foam.inputs["Name"].default_value = "impact_foam"
    lk(set_pos.outputs["Geometry"], store_foam.inputs["Geometry"])
    lk(clamp_foam.outputs["Result"], store_foam.inputs["Value"])

    smooth = n("GeometryNodeSetShadeSmooth")
    lk(store_foam.outputs["Geometry"], smooth.inputs["Geometry"])
    lk(smooth.outputs["Geometry"], dst.inputs["Geometry"])
    return ng


def _append_splash_particle(
    rng: random.Random,
    positions: list,
    attrs: dict[str, list],
    x: float,
    y: float,
    z: float,
    r_min: float,
    r_max: float,
    vz_min: float,
    vz_max: float,
    vr_min: float,
    vr_max: float,
    radius_min: float,
    radius_max: float,
    vel_scale: float,
) -> None:
    g = 9.81
    ang = rng.uniform(0.0, 2.0 * math.pi)
    jr = rng.uniform(r_min, max(r_min, r_max))
    ca, sa = math.cos(ang), math.sin(ang)
    vr_out = rng.uniform(vr_min, max(vr_min, vr_max)) * vel_scale
    vz_up = rng.uniform(max(0.1, vz_min), max(0.1, vz_min, vz_max)) * vel_scale
    positions.append((0.0, 0.0, 0.0))
    attrs["sp_x0"].append(x + jr * ca)
    attrs["sp_y0"].append(y + jr * sa)
    attrs["sp_z0"].append(z)
    attrs["sp_vx"].append(vr_out * ca)
    attrs["sp_vy"].append(vr_out * sa)
    attrs["sp_vz0"].append(vz_up)
    attrs["sp_t_life"].append(((2.0 * vz_up) / g) / 0.84)
    attrs["sp_u_off"].append(rng.random())
    attrs["sp_rad"].append(rng.uniform(radius_min, max(radius_min, radius_max)))


def _build_impact_splash_object(
    scene: bpy.types.Scene,
    spot_xyz_w: list[tuple[float, float, float, float]],
    droplet_mat,
    *,
    owner_obj,
    obj_name: str,
    droplets_per_spot: int,
    vz_min: float,
    vz_max: float,
    vr_min: float,
    vr_max: float,
    radius_min: float,
    radius_max: float,
    jitter_m: float,
    include_center_ring: bool,
    center_xyz: tuple[float, float, float],
    center_ring_count: int,
    center_ring_r_min: float,
    center_ring_r_max: float,
    seed: int,
):
    """Create persistent world-space rebounding splash crowns launching cleanly from per-spot surface Z."""
    _remove_managed_objects("impact_splash", owner_obj=owner_obj)
    rng = random.Random(int(seed))  # nosec B311
    positions: list[tuple[float, float, float]] = []
    attrs: dict[str, list] = {
        k: [] for k in ("sp_x0", "sp_y0", "sp_z0", "sp_vx", "sp_vy", "sp_vz0", "sp_t_life", "sp_u_off", "sp_rad")
    }
    for ix, iy, iz, w in spot_xyz_w:
        cnt = max(1, round(int(droplets_per_spot) * w))
        vel_scale = 0.75 if w < 0.75 else 1.0
        for _ in range(cnt):
            _append_splash_particle(
                rng, positions, attrs, float(ix), float(iy), float(iz),
                0.0, max(0.0, float(jitter_m)),
                float(vz_min), float(vz_max), float(vr_min), float(vr_max),
                float(radius_min), float(radius_max), vel_scale,
            )

    if include_center_ring and int(center_ring_count) > 0:
        cx, cy, cz = float(center_xyz[0]), float(center_xyz[1]), float(center_xyz[2])
        for _ in range(int(center_ring_count)):
            _append_splash_particle(
                rng, positions, attrs, cx, cy, cz,
                float(center_ring_r_min), float(center_ring_r_max),
                float(vz_min), float(vz_max) * 0.90, float(vr_min), float(vr_max) * 0.85,
                float(radius_min), float(radius_max), 1.0,
            )

    if not positions:
        return None

    uid = _resolve_water_uid(owner_obj)
    _me, ob = _create_point_cloud_obj(
        scene, obj_name, positions, attrs,
        rig_kind="impact_splash", owner_key=uid, owner_obj=owner_obj, owner_uid=uid,
    )

    ng = bpy.data.node_groups.new(f"HoY_GN_{obj_name}", "GeometryNodeTree")
    ng[KEY_MANAGED_NG] = True
    ng[KEY_CORE_GROUP_KIND] = "impact_splash"
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Droplet Scale", in_out="INPUT", socket_type="NodeSocketFloat").default_value = 1.0
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    gb = _GNBuilder(ng)
    n, lk, na, mop, mr = gb.n, gb.lk, gb.na, gb.mop, gb.mr
    src = n("NodeGroupInput")
    dst = n("NodeGroupOutput")
    sec = n("GeometryNodeInputSceneTime").outputs["Seconds"]

    x0, y0, z0 = na("sp_x0"), na("sp_y0"), na("sp_z0")
    vx, vy, vz0 = na("sp_vx"), na("sp_vy"), na("sp_vz0")
    t_life, u_off, rad = na("sp_t_life"), na("sp_u_off"), na("sp_rad")

    u_cyc = mop("FRACT", mop("ADD", u_off, mop("DIVIDE", sec, t_life)))
    t_eff = mop("MULTIPLY", mop("SUBTRACT", u_cyc, 0.045), t_life)
    pz_rel = mop("SUBTRACT", mop("MULTIPLY", vz0, t_eff), mop("MULTIPLY", 4.905, mop("MULTIPLY", t_eff, t_eff)))

    pos = n("ShaderNodeCombineXYZ")
    lk(mop("ADD", x0, mop("MULTIPLY", vx, t_eff)), pos.inputs["X"])
    lk(mop("ADD", y0, mop("MULTIPLY", vy, t_eff)), pos.inputs["Y"])
    lk(mop("ADD", z0, pz_rel), pos.inputs["Z"])

    vel = n("ShaderNodeCombineXYZ")
    lk(vx, vel.inputs["X"])
    lk(vy, vel.inputs["Y"])
    lk(mop("SUBTRACT", vz0, mop("MULTIPLY", 9.81, t_eff)), vel.inputs["Z"])

    guard = mop(
        "MULTIPLY",
        mop("MULTIPLY", mop("GREATER_THAN", u_cyc, 0.045), mop("LESS_THAN", u_cyc, 0.955)),
        mop("GREATER_THAN", pz_rel, -0.015),
    )
    final_rad = mop("MULTIPLY", mop("MULTIPLY", rad, src.outputs["Droplet Scale"]), guard)
    stretch = mr(u_cyc, 0.0, 1.0, 1.85, 1.25, clamp=True)
    sc = n("ShaderNodeCombineXYZ")
    lk(final_rad, sc.inputs["X"])
    lk(final_rad, sc.inputs["Y"])
    lk(mop("MULTIPLY", final_rad, stretch), sc.inputs["Z"])

    gb.finish_droplet_instances(src, dst, pos.outputs["Vector"], vel.outputs["Vector"], sc.outputs["Vector"], droplet_mat)

    mod = ob.modifiers.new("HoY_GN_ImpactSplashes", type="NODES")
    mod.node_group = ng
    return ob


def _safe_subdiv_level(water_obj, requested_level: int) -> tuple[int, str | None]:
    """Clamp Simple Subsurf level against _MAX_SUBDIV_FACES using topology-aware n-gon face counting."""
    base_faces = max(1, len(water_obj.data.polygons))
    own_sub = _find_managed_impact_subdiv(water_obj)
    existing_lvl = sum(
        max(int(mod.levels), int(mod.render_levels))
        for mod in water_obj.modifiers
        if mod.type == "SUBSURF" and (not _same_mod(mod, own_sub)) and (mod.show_viewport or mod.show_render)
    )
    best = 0
    for lvl in range(max(0, int(requested_level)) + 1):
        if estimate_subdiv_faces(water_obj.data, existing_lvl + lvl) <= _MAX_SUBDIV_FACES:
            best = lvl
        else:
            break
    if best < int(requested_level):
        return best, (
            f"Clamped impact subdiv level from {int(requested_level)} to {best} "
            f"(base_faces={base_faces}, existing_subsurf={existing_lvl}, budget={_MAX_SUBDIV_FACES})."
        )
    return best, None


def _position_impact_ripples_modifier(water_obj) -> None:
    """Keep managed Subsurf modifiers before HoY_GN_WaterImpactRipples, and ripples strictly before managed spray."""
    mods = water_obj.modifiers
    spray_mod = own_mod.find_managed_spray_modifier(water_obj)
    rip_mod = _find_managed_impact_ripples(water_obj)
    spray_idx = mods.find(spray_mod.name) if spray_mod is not None else -1
    rip_idx = mods.find(rip_mod.name) if rip_mod is not None else -1
    managed_subs = []
    for sub in (own_mod.find_managed_subsurf_modifier(water_obj), _find_managed_impact_subdiv(water_obj)):
        if sub is not None and not any(_same_mod(sub, prev) for prev in managed_subs):
            managed_subs.append(sub)
    bounds = [i for i in (rip_idx, spray_idx) if i >= 0]
    if bounds:
        bound = min(bounds)
        for sub in managed_subs:
            s_idx = mods.find(sub.name)
            if s_idx > bound:
                mods.move(s_idx, bound)
    if rip_mod is None:
        return
    r_idx = mods.find(rip_mod.name)
    spray_idx = mods.find(spray_mod.name) if spray_mod is not None else -1
    last_sub_idx = max(
        (i for i, m in enumerate(mods) if m.type == "SUBSURF" and (spray_idx < 0 or i < spray_idx)),
        default=-1,
    )
    violates_sub = last_sub_idx >= 0 and r_idx < last_sub_idx
    violates_spray = spray_idx >= 0 and r_idx > spray_idx
    if not violates_sub and not violates_spray:
        return
    target_idx = last_sub_idx if violates_sub else spray_idx
    if spray_idx >= 0:
        target_idx = min(target_idx, spray_idx - 1 if r_idx < spray_idx else spray_idx)
    target_idx = max(0, min(len(mods) - 1, target_idx))
    if target_idx != r_idx:
        mods.move(r_idx, target_idx)


def persist_legacy_impact_uids(water_obj) -> None:
    """Persist corroborated legacy impact ripple UID without adopting untagged SUBSURF modifiers."""
    if water_obj is None:
        return
    rip_mod = _find_managed_impact_ripples(water_obj)
    if rip_mod is not None and KEY_IMPACT_RIPPLES_UID not in water_obj:
        water_obj[KEY_IMPACT_RIPPLES_UID] = int(rip_mod.persistent_uid)


def _remove_managed_mod_and_uid(
    water_obj,
    mod,
    uid_key: str,
    predicate,
    *,
    cleanup_ng: bool = False,
) -> int:
    if mod is not None:
        ng = getattr(mod, "node_group", None) if cleanup_ng else None
        water_obj.modifiers.remove(mod)
        if cleanup_ng:
            _safe_remove_unused_ng(ng)
        water_obj.pop(uid_key, None)
        return 1
    if uid_key in water_obj and not any(predicate(m) for m in water_obj.modifiers):
        del water_obj[uid_key]
    return 0


def _drop_impact_subdiv(water_obj, sub_mod) -> None:
    if sub_mod is not None:
        water_obj.modifiers.remove(sub_mod)
        water_obj.pop(KEY_IMPACT_SUBDIV_UID, None)


def reclamp_impact_subdiv_budget(water_obj) -> str | None:
    """Re-clamp managed HoY_ImpactSubdiv after another Subsurf is added, and keep ripples after Subsurf."""
    if water_obj is None or getattr(water_obj, "type", None) != "MESH":
        return None
    persist_legacy_impact_uids(water_obj)
    sub_mod = _find_managed_impact_subdiv(water_obj)
    warn = None
    if sub_mod is not None:
        req = max(int(sub_mod.levels), int(sub_mod.render_levels))
        safe_lvl, warn = _safe_subdiv_level(water_obj, req)
        if safe_lvl == 0:
            _drop_impact_subdiv(water_obj, sub_mod)
        elif safe_lvl < req:
            sub_mod.levels = safe_lvl
            sub_mod.render_levels = safe_lvl
    _position_impact_ripples_modifier(water_obj)
    return warn


def _validate_impact_build_inputs(
    water_obj,
    impact_spots,
    *,
    build_splashes: bool,
    droplets_per_spot: int,
    include_pedestal_ring: bool,
    center_ring_count: int,
) -> tuple[list, int | None]:
    if water_obj is None or water_obj.type != "MESH":
        raise ValueError("A valid Water mesh object is required for the impact contact rig.")
    spots = _normalize_spots(impact_spots)
    if len(spots) > _MAX_IMPACT_SPOTS:
        raise ValueError(f"Too many impact spots ({len(spots)} > {_MAX_IMPACT_SPOTS}). Reduce spot count.")
    if build_splashes and (spots or (include_pedestal_ring and center_ring_count > 0)):
        planned_droplets = sum(
            max(1, round(int(droplets_per_spot) * float(sp.weight))) for sp in spots
        ) + (max(0, int(center_ring_count)) if include_pedestal_ring else 0)
        if planned_droplets > _MAX_TOTAL_SPLASH_DROPLETS:
            raise ValueError(
                f"Weighted splash droplet allocation ({planned_droplets:,}) exceeds safety limit "
                f"({_MAX_TOTAL_SPLASH_DROPLETS:,}). Lower droplets_per_spot or impact spot weights."
            )
    pre_rip = _find_managed_impact_ripples(water_obj)
    if pre_rip is None and own_mod.has_stored_uid(water_obj, KEY_IMPACT_RIPPLES_UID):
        corroborated_rip = [m for m in water_obj.modifiers if _is_managed_impact_ripples_mod(m)]
        if len(corroborated_rip) == 1:
            pre_rip = corroborated_rip[0]
        elif len(corroborated_rip) > 1:
            raise ValueError(
                f"Cannot rebuild impact ripples on '{water_obj.name}': unresolved {KEY_IMPACT_RIPPLES_UID} "
                f"alongside {len(corroborated_rip)} managed impact ripple modifiers; remove duplicates first."
            )
    resolved_rip_uid = own_mod.parse_uid_int(getattr(pre_rip, "persistent_uid", None)) if pre_rip is not None else None
    return spots, resolved_rip_uid


def _configure_impact_subdiv(water_obj, auto_subdivide: bool, subdiv_level: int, warnings: list[str]) -> None:
    sub_mod = _find_managed_impact_subdiv(water_obj)
    if not (auto_subdivide and int(subdiv_level) > 0):
        _drop_impact_subdiv(water_obj, sub_mod)
        return
    if (
        sub_mod is None
        and own_mod.has_stored_uid(water_obj, KEY_IMPACT_SUBDIV_UID)
        and any(_is_managed_impact_subdiv_mod(m) for m in water_obj.modifiers)
    ):
        warnings.append(
            f"Skipped creating HoY_ImpactSubdiv on '{water_obj.name}' because "
            f"'{KEY_IMPACT_SUBDIV_UID}' is unresolved alongside an existing HoY_ImpactSubdiv "
            f"Simple Subsurf modifier; remove or rename it manually before rebuilding."
        )
        return
    safe_lvl, warn = _safe_subdiv_level(water_obj, int(subdiv_level))
    if warn:
        warnings.append(warn)
    if safe_lvl <= 0:
        _drop_impact_subdiv(water_obj, sub_mod)
        return
    if sub_mod is None:
        sub_mod = water_obj.modifiers.new(KEY_IMPACT_SUBDIV_MOD, type="SUBSURF")
    water_obj[KEY_IMPACT_SUBDIV_UID] = int(sub_mod.persistent_uid)
    sub_mod.subdivision_type = "SIMPLE"
    sub_mod.levels = safe_lvl
    sub_mod.render_levels = safe_lvl
    s_idx = water_obj.modifiers.find(sub_mod.name)
    if s_idx > 0:
        water_obj.modifiers.move(s_idx, 0)


def _attach_impact_ripples_mod(
    water_obj,
    uid: str,
    resolved_rip_uid: int | None,
    world_spots: list[tuple[float, float, float]],
    **gn_kwargs,
) -> None:
    rip_mod = None
    if resolved_rip_uid is not None:
        rip_mod = next(
            (
                m
                for m in water_obj.modifiers
                if _is_managed_impact_ripples_mod(m)
                and own_mod.parse_uid_int(getattr(m, "persistent_uid", None)) == resolved_rip_uid
            ),
            None,
        )
    old_ng = rip_mod.node_group if rip_mod is not None else None
    ng_name = f"HoY_GN_WaterImpactRipples_{uid[:8]}"
    if old_ng is not None and old_ng.name == ng_name:
        ng_name = f"{ng_name}_tmp"
    new_ng = _build_water_impact_ripples_ng(world_spots, ng_name=ng_name, **gn_kwargs)
    if rip_mod is None:
        rip_mod = water_obj.modifiers.new(KEY_IMPACT_RIPPLES_MOD, type="NODES")
    rip_mod.node_group = new_ng
    water_obj[KEY_IMPACT_RIPPLES_UID] = int(rip_mod.persistent_uid)
    _safe_remove_unused_ng(old_ng)


def build_impact_contact_rig(
    scene: bpy.types.Scene,
    water_obj,
    impact_spots,
    *,
    auto_subdivide: bool = True,
    subdiv_level: int = 7,
    ripple_amplitude_m: float = 0.014,
    crater_depth_m: float = 0.0085,
    ripple_wavelength_scale: float = 1.0,
    ripple_pulse_scale: float = 1.0,
    foam_radius_m: float = 0.115,
    foam_strength: float = 0.72,
    foam_warp_strength: float = 0.060,
    include_pedestal_ring: bool = False,
    pedestal_center_xy: tuple[float, float] = (0.0, 0.0),
    pedestal_radius_m: float = 0.27,
    foam_ramp_min: float = 0.12,
    foam_ramp_max: float = 0.58,
    foam_peak_opacity: float = 0.62,
    foam_noise_scale: float = 28.0,
    foam_drift_speed: float = 0.008,
    foam_color: tuple[float, float, float] = (0.96, 0.99, 1.0),
    foam_roughness: float = 0.24,
    build_splashes: bool = True,
    droplets_per_spot: int = 120,
    splash_vz_min: float = 1.05,
    splash_vz_max: float = 2.35,
    splash_vr_min: float = 0.25,
    splash_vr_max: float = 1.15,
    splash_radius_min: float = 0.0028,
    splash_radius_max: float = 0.0095,
    splash_jitter_m: float = 0.11,
    center_ring_count: int = 160,
    center_ring_r_min: float = 0.22,
    center_ring_r_max: float = 0.30,
    seed: int = 20261233,
) -> dict:
    """Attach budget-safe subdivision, world-space ripples/foam GN, foam shader splice, and splash crowns."""
    spots, resolved_rip_uid = _validate_impact_build_inputs(
        water_obj,
        impact_spots,
        build_splashes=build_splashes,
        droplets_per_spot=droplets_per_spot,
        include_pedestal_ring=include_pedestal_ring,
        center_ring_count=center_ring_count,
    )
    warnings: list[str] = []
    water_z = _stable_water_surface_z(water_obj)
    uid = _resolve_water_uid(water_obj)

    _configure_impact_subdiv(water_obj, auto_subdivide, subdiv_level, warnings)

    world_spots = [(float(sp.x), float(sp.y), float(sp.weight)) for sp in spots]
    _attach_impact_ripples_mod(
        water_obj, uid, resolved_rip_uid, world_spots,
        pedestal_world_xy=(float(pedestal_center_xy[0]), float(pedestal_center_xy[1])),
        ripple_amplitude_m=ripple_amplitude_m,
        crater_depth_m=crater_depth_m,
        ripple_wavelength_scale=ripple_wavelength_scale,
        ripple_pulse_scale=ripple_pulse_scale,
        foam_radius_m=foam_radius_m,
        foam_strength=foam_strength,
        foam_warp_strength=foam_warp_strength,
        include_pedestal_ring=include_pedestal_ring,
        pedestal_radius_m=pedestal_radius_m,
        seed=seed,
    )
    _position_impact_ripples_modifier(water_obj)

    foam_hooked, warn = hook_water_impact_foam_shader(
        scene, water_obj,
        ramp_min=foam_ramp_min,
        ramp_max=foam_ramp_max,
        peak_opacity=foam_peak_opacity,
        noise_scale=foam_noise_scale,
        drift_speed=foam_drift_speed,
        foam_color=foam_color,
        foam_roughness=foam_roughness,
    )
    if warn:
        warnings.append(warn)

    splash_obj = None
    if build_splashes and (spots or (include_pedestal_ring and center_ring_count > 0)):
        drop_mat = _make_droplet_mat("HoY_ImpactSplashDropletMat", froth_mix=0.14, roughness=0.012)
        xy_query = [(sp.x, sp.y) for sp in spots] + [(float(pedestal_center_xy[0]), float(pedestal_center_xy[1]))]
        z_proj = _project_spots_z_batch(water_obj, xy_query, water_z)
        spot_xyz_w = [(sp.x, sp.y, z_proj[i], sp.weight) for i, sp in enumerate(spots)]
        splash_obj = _build_impact_splash_object(
            scene, spot_xyz_w, drop_mat,
            owner_obj=water_obj,
            obj_name=f"HoY_ImpactSplashes_{uid[:8]}",
            droplets_per_spot=droplets_per_spot,
            vz_min=splash_vz_min,
            vz_max=splash_vz_max,
            vr_min=splash_vr_min,
            vr_max=splash_vr_max,
            radius_min=splash_radius_min,
            radius_max=splash_radius_max,
            jitter_m=splash_jitter_m,
            include_center_ring=include_pedestal_ring,
            center_xyz=(float(pedestal_center_xy[0]), float(pedestal_center_xy[1]), z_proj[-1]),
            center_ring_count=center_ring_count,
            center_ring_r_min=center_ring_r_min,
            center_ring_r_max=center_ring_r_max,
            seed=int(seed) + 1,
        )
    else:
        _remove_managed_objects("impact_splash", owner_obj=water_obj)

    return {
        "water_z": water_z,
        "spot_count": len(spots),
        "subdiv_active": _find_managed_impact_subdiv(water_obj) is not None,
        "foam_shader_hooked": foam_hooked,
        "splash_object": splash_obj,
        "warnings": warnings,
    }


def remove_impact_contact_rig(water_obj) -> dict:
    """Remove positively owned impact contact modifiers, shader splice, and splash crown objects."""
    stats = {"modifiers_removed": 0, "foam_unhooked": False, "splashes_removed": 0}
    if water_obj is None or not _is_obj_live(water_obj):
        return stats
    stats["modifiers_removed"] += _remove_managed_mod_and_uid(
        water_obj, _find_managed_impact_subdiv(water_obj), KEY_IMPACT_SUBDIV_UID, _is_managed_impact_subdiv_mod
    )
    stats["modifiers_removed"] += _remove_managed_mod_and_uid(
        water_obj, _find_managed_impact_ripples(water_obj), KEY_IMPACT_RIPPLES_UID, _is_managed_impact_ripples_mod,
        cleanup_ng=True,
    )
    stats["foam_unhooked"] = unhook_water_impact_foam_shader(water_obj)
    stats["splashes_removed"] = _remove_managed_objects("impact_splash", owner_obj=water_obj)
    return stats


def remove_all_impact_contact_rigs() -> dict:
    """Safely remove managed impact contact rigs in two passes (never touches unrelated mods or backups)."""
    totals = {"modifiers_removed": 0, "foam_unhooked": 0, "splashes_removed": 0}
    owners = [
        obj
        for obj in list(bpy.data.objects)
        if obj.get(KEY_MANAGED_RIG_KIND) != "impact_splash"
        and (
            _find_managed_impact_subdiv(obj) is not None
            or _find_managed_impact_ripples(obj) is not None
            or (KEY_FOAM_SPLICED_MAT in obj)
            or (KEY_FOAM_PARAMS_JSON in obj)
        )
    ]
    for obj in owners:
        if not _is_obj_live(obj):
            continue
        st = remove_impact_contact_rig(obj)
        totals["modifiers_removed"] += st["modifiers_removed"]
        totals["foam_unhooked"] += int(bool(st["foam_unhooked"]))
        totals["splashes_removed"] += st["splashes_removed"]
    totals["splashes_removed"] += _remove_managed_objects("impact_splash", owner_key=None)
    strip_orphaned_impact_foam_materials(include_unowned=False)
    return totals
