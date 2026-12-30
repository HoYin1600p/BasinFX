"""Procedural fountain stream, beading tube, and ballistic breakup droplet builders."""

from __future__ import annotations

import logging
import math
import random

import bpy
from mathutils import Vector

from . import _core_bridge
from ._fountain_common import (
    KEY_CORE_GROUP_KIND,
    KEY_MANAGED_NG,
    KEY_MANAGED_OWNER,
    KEY_MANAGED_RIG_KIND,
    _create_point_cloud_obj,
    _delete_obj_and_cleanup,
    _find_input_socket_id,
    _GNBuilder,
    _is_obj_live,
    _link_managed_obj,
    _make_droplet_mat,
    _make_stream_water_mat,
    _purge_zero_user_data,
    _remove_managed_objects,
    _resolve_water_uid,
    _set_gn_mod_input,
)
from ._fountain_sampling import _stable_water_surface_z

_log = logging.getLogger(__name__)


def _apply_tube_attributes(
    ob,
    me,
    rad_dirs: list[tuple[float, float, float]],
    rad_vals: list[float],
    segs: int,
    ring_count: int,
    vert_count: int,
    *,
    breakup_weights: list[float] | None,
    tube_u: list[float] | None,
    wave_omega: float,
    capped: bool = False,
) -> None:
    if breakup_weights is not None:
        vg = ob.vertex_groups.new(name="BreakupWeight")
        for i, w in enumerate(breakup_weights):
            vg.add([i * segs + j for j in range(segs)], float(w), "REPLACE")
        if capped:
            s_idx = ring_count * segs
            vg.add([s_idx], float(breakup_weights[0]), "REPLACE")
            vg.add([s_idx + 1], float(breakup_weights[-1]), "REPLACE")
    if tube_u is not None:
        u_vals = [float(u) for u in tube_u for _ in range(segs)]
        if capped:
            u_vals += [float(tube_u[0]), float(tube_u[-1])]
        me.attributes.new("tube_u", "FLOAT", "POINT").data.foreach_set("value", u_vals)
        me.attributes.new("radial_dir", "FLOAT_VECTOR", "POINT").data.foreach_set(
            "vector", [c for v in rad_dirs for c in v]
        )
        me.attributes.new("tube_r", "FLOAT", "POINT").data.foreach_set("value", rad_vals)
        me.attributes.new("wave_omega", "FLOAT", "POINT").data.foreach_set(
            "value", [float(wave_omega)] * vert_count
        )


def _make_lathe_mesh(
    name: str,
    profile_rz: list[tuple[float, float]],
    origin_xy: tuple[float, float],
    segs: int = 28,
    *,
    breakup_weights: list[float] | None = None,
    tube_u: list[float] | None = None,
    wave_omega: float = 38.0,
):
    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    verts, faces, rad_dirs, rad_vals = [], [], [], []
    for r, z in profile_rz:
        for iseg in range(segs):
            ang = 2.0 * math.pi * iseg / segs
            ca, sa = math.cos(ang), math.sin(ang)
            verts.append((ox + r * ca, oy + r * sa, z))
            rad_dirs.append((ca, sa, 0.0))
            rad_vals.append(float(r))
    for ir in range(len(profile_rz) - 1):
        for iseg in range(segs):
            a = ir * segs + iseg
            b = ir * segs + ((iseg + 1) % segs)
            faces.append((a, b, (ir + 1) * segs + ((iseg + 1) % segs), (ir + 1) * segs + iseg))
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    for p in me.polygons:
        p.use_smooth = True
    me.update()
    ob = bpy.data.objects.new(name, me)
    _apply_tube_attributes(
        ob, me, rad_dirs, rad_vals, segs, len(profile_rz), len(verts),
        breakup_weights=breakup_weights, tube_u=tube_u, wave_omega=wave_omega, capped=False,
    )
    return ob


def _tube_frame_normal(t: Vector, prev_n: Vector | None) -> Vector:
    if prev_n is not None:
        proj = prev_n - t * prev_n.dot(t)
        if proj.length >= 1e-6:
            return proj.normalized()
    ref = Vector((0.0, 0.0, 1.0)) if abs(t.z) < 0.92 else Vector((1.0, 0.0, 0.0))
    return t.cross(ref).normalized()


def _make_tube_object(
    name: str,
    centers: list[Vector],
    radii: list[float],
    segs: int = 12,
    *,
    breakup_weights: list[float] | None = None,
    tube_u: list[float] | None = None,
    wave_omega: float = 38.0,
):
    verts, faces, rad_dirs, rad_vals = [], [], [], []
    n = len(centers)
    prev_n = None
    for i, c in enumerate(centers):
        if i == 0:
            t = (centers[1] - centers[0]).normalized()
        elif i == n - 1:
            t = (centers[-1] - centers[-2]).normalized()
        else:
            t = (centers[i + 1] - centers[i - 1]).normalized()
        n_vec = _tube_frame_normal(t, prev_n)
        b_vec = t.cross(n_vec).normalized()
        prev_n = n_vec
        r = max(0.001, float(radii[i]))
        for j in range(segs):
            ang = 2.0 * math.pi * j / segs
            rdir = math.cos(ang) * n_vec + math.sin(ang) * b_vec
            verts.append(tuple(c + rdir * r))
            rad_dirs.append(tuple(rdir))
            rad_vals.append(r)

    for i in range(n - 1):
        for j in range(segs):
            a = i * segs + j
            b = i * segs + ((j + 1) % segs)
            faces.append((a, b, (i + 1) * segs + ((j + 1) % segs), (i + 1) * segs + j))

    s_idx = len(verts)
    verts.append(tuple(centers[0]))
    rad_dirs.append((0.0, 0.0, 0.0))
    rad_vals.append(0.0)
    e_idx = len(verts)
    verts.append(tuple(centers[-1]))
    rad_dirs.append((0.0, 0.0, 0.0))
    rad_vals.append(0.0)
    last_base = (n - 1) * segs
    for j in range(segs):
        jn = (j + 1) % segs
        faces.append((s_idx, jn, j))
        faces.append((e_idx, last_base + j, last_base + jn))

    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    for p in me.polygons:
        p.use_smooth = True
    me.update()
    ob = bpy.data.objects.new(name, me)
    _apply_tube_attributes(
        ob, me, rad_dirs, rad_vals, segs, n, len(verts),
        breakup_weights=breakup_weights, tube_u=tube_u, wave_omega=wave_omega, capped=True,
    )
    return ob


def _get_or_make_tube_beading_ng():
    existing = bpy.data.node_groups.get("HoY_GN_TubeBeading")
    if existing is not None and existing.get(KEY_MANAGED_NG):
        return existing
    ng = bpy.data.node_groups.new("HoY_GN_TubeBeading", "GeometryNodeTree")
    ng[KEY_MANAGED_NG] = True
    ng[KEY_CORE_GROUP_KIND] = "tube_beading"
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Beading Amplitude", in_out="INPUT", socket_type="NodeSocketFloat").default_value = 0.24
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    gb = _GNBuilder(ng)
    n, lk, na, mop = gb.n, gb.lk, gb.na, gb.mop
    src = n("NodeGroupInput")
    dst = n("NodeGroupOutput")
    sec = n("GeometryNodeInputSceneTime").outputs["Seconds"]

    phase = mop("SUBTRACT", mop("MULTIPLY", 38.0, na("tube_u")), mop("MULTIPLY", na("wave_omega"), sec))
    amp = mop(
        "MULTIPLY",
        mop("MULTIPLY", mop("SINE", phase), na("BreakupWeight")),
        mop("MULTIPLY", src.outputs["Beading Amplitude"], na("tube_r")),
    )
    off = n("ShaderNodeVectorMath")
    off.operation = "SCALE"
    lk(na("radial_dir", "FLOAT_VECTOR"), off.inputs[0])
    lk(amp, off.inputs["Scale"])
    sp = n("GeometryNodeSetPosition")
    lk(src.outputs["Geometry"], sp.inputs["Geometry"])
    lk(off.outputs["Vector"], sp.inputs["Offset"])
    lk(sp.outputs["Geometry"], dst.inputs["Geometry"])
    return ng


def _sample_breakup_droplet_attrs(arc_specs: list[dict], seed: int, u_start_jitter: float):
    rng = random.Random(int(seed))  # nosec B311
    positions: list[tuple[float, float, float]] = []
    attr_keys = (
        "arc_ox", "arc_oy", "arc_r0", "arc_vr", "arc_z0", "arc_vz0",
        "arc_t_total", "arc_cos", "arc_sin", "u_offset", "u_start",
        "size_seed", "is_bead", "spread_vec",
    )
    attrs: dict[str, list] = {k: [] for k in attr_keys}
    for spec in arc_specs:
        for _ in range(int(spec["count"])):
            positions.append((0.0, 0.0, 0.0))
            attrs["arc_ox"].append(float(spec.get("ox", 0.0)))
            attrs["arc_oy"].append(float(spec.get("oy", 0.0)))
            attrs["arc_r0"].append(float(spec["r0"]))
            attrs["arc_vr"].append(float(spec["vr"]))
            attrs["arc_z0"].append(float(spec["z0"]))
            attrs["arc_vz0"].append(float(spec["vz0"]))
            attrs["arc_t_total"].append(float(spec["t_total"]))
            attrs["arc_cos"].append(float(spec["ca"]))
            attrs["arc_sin"].append(float(spec["sa"]))
            attrs["u_offset"].append(rng.random())
            attrs["u_start"].append(max(0.0, float(spec["u_start"]) + rng.uniform(-float(u_start_jitter), float(u_start_jitter))))
            attrs["size_seed"].append(rng.uniform(0.45, 1.25))
            attrs["is_bead"].append(1.0 if rng.random() < 0.35 else 0.0)
            while True:
                sx, sy, sz = rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)
                if sx * sx + sy * sy + sz * sz <= 1.0:
                    attrs["spread_vec"].append((sx, sy, sz))
                    break
    return positions, attrs


def _build_breakup_droplets_ng(
    obj_name: str,
    droplet_mat,
    *,
    water_z: float,
    underwater_cutoff_m: float,
    spread_amp: float,
    base_spread: float,
    r_early_start: float,
    r_early_peak: float,
    r_late_end: float,
    bead_boost_val: float,
):
    ng = bpy.data.node_groups.new(f"HoY_GN_{obj_name}", "GeometryNodeTree")
    ng[KEY_MANAGED_NG] = True
    ng[KEY_CORE_GROUP_KIND] = "breakup_droplets"
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Droplet Scale", in_out="INPUT", socket_type="NodeSocketFloat").default_value = 1.0
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    gb = _GNBuilder(ng)
    n, lk, na, mop, mr = gb.n, gb.lk, gb.na, gb.mop, gb.mr
    src = n("NodeGroupInput")
    dst = n("NodeGroupOutput")
    sec = n("GeometryNodeInputSceneTime").outputs["Seconds"]

    ox, oy = na("arc_ox"), na("arc_oy")
    arc_r0, arc_vr = na("arc_r0"), na("arc_vr")
    arc_z0, arc_vz0 = na("arc_z0"), na("arc_vz0")
    arc_t = na("arc_t_total")
    arc_cos, arc_sin = na("arc_cos"), na("arc_sin")
    u_off, u_start = na("u_offset"), na("u_start")
    sz_seed, is_bead = na("size_seed"), na("is_bead")
    spread_vec = na("spread_vec", "FLOAT_VECTOR")

    u_span = mop("SUBTRACT", 1.02, u_start)
    u_cyc = mop("FRACT", mop("ADD", u_off, mop("DIVIDE", sec, mop("MULTIPLY", arc_t, u_span))))
    u = mop("ADD", u_start, mop("MULTIPLY", u_cyc, u_span))
    t_val = mop("MULTIPLY", u, arc_t)

    r_val = mop("ADD", arc_r0, mop("MULTIPLY", arc_vr, t_val))
    z_val = mop("SUBTRACT", mop("ADD", arc_z0, mop("MULTIPLY", arc_vz0, t_val)), mop("MULTIPLY", 4.905, mop("MULTIPLY", t_val, t_val)))

    base_pos = n("ShaderNodeCombineXYZ")
    lk(mop("ADD", ox, mop("MULTIPLY", r_val, arc_cos)), base_pos.inputs["X"])
    lk(mop("ADD", oy, mop("MULTIPLY", r_val, arc_sin)), base_pos.inputs["Y"])
    lk(z_val, base_pos.inputs["Z"])

    frac_prog = mop("MAXIMUM", 0.0, mop("DIVIDE", mop("SUBTRACT", u, u_start), mop("SUBTRACT", 1.0, u_start)))
    disp_var = mop("MULTIPLY", float(spread_amp), mop("POWER", frac_prog, 1.45))
    disp_amp = mop("ADD", float(base_spread), disp_var) if base_spread > 0.0 else disp_var
    disp_vec = n("ShaderNodeVectorMath")
    disp_vec.operation = "SCALE"
    lk(spread_vec, disp_vec.inputs[0])
    lk(disp_amp, disp_vec.inputs["Scale"])

    pos_add = n("ShaderNodeVectorMath")
    pos_add.operation = "ADD"
    lk(base_pos.outputs["Vector"], pos_add.inputs[0])
    lk(disp_vec.outputs["Vector"], pos_add.inputs[1])

    sep_final = n("ShaderNodeSeparateXYZ")
    lk(pos_add.outputs["Vector"], sep_final.inputs["Vector"])

    vel_vec = n("ShaderNodeCombineXYZ")
    lk(mop("MULTIPLY", arc_vr, arc_cos), vel_vec.inputs["X"])
    lk(mop("MULTIPLY", arc_vr, arc_sin), vel_vec.inputs["Y"])
    lk(mop("SUBTRACT", arc_vz0, mop("MULTIPLY", 9.81, t_val)), vel_vec.inputs["Z"])

    r_early = mr(frac_prog, 0.0, 0.18, r_early_start, r_early_peak, clamp=True)
    r_late = mr(frac_prog, 0.18, 1.0, r_early_peak, r_late_end, clamp=True)
    is_late = mop("GREATER_THAN", frac_prog, 0.18)
    r_prog = mop("ADD", mop("MULTIPLY", r_early, mop("SUBTRACT", 1.0, is_late)), mop("MULTIPLY", r_late, is_late))
    bead_boost = mop("ADD", 1.0, mop("MULTIPLY", is_bead, float(bead_boost_val)))
    base_rad = mop("MULTIPLY", mop("MULTIPLY", mop("MULTIPLY", r_prog, sz_seed), bead_boost), src.outputs["Droplet Scale"])

    cutoff_z = float(water_z) - abs(float(underwater_cutoff_m))
    guard = mop(
        "MULTIPLY",
        mop("MULTIPLY", mop("GREATER_THAN", u_cyc, 0.045), mop("LESS_THAN", u_cyc, 0.955)),
        mop("GREATER_THAN", sep_final.outputs["Z"], cutoff_z),
    )
    final_rad = mop("MULTIPLY", base_rad, guard)
    stretch = mr(frac_prog, 0.0, 1.0, 1.85, 1.25, clamp=True)
    sc = n("ShaderNodeCombineXYZ")
    lk(final_rad, sc.inputs["X"])
    lk(final_rad, sc.inputs["Y"])
    lk(mop("MULTIPLY", final_rad, stretch), sc.inputs["Z"])

    gb.finish_droplet_instances(src, dst, pos_add.outputs["Vector"], vel_vec.outputs["Vector"], sc.outputs["Vector"], droplet_mat)
    return ng


def _build_persistent_breakup_droplets(
    scene: bpy.types.Scene,
    arc_specs: list[dict],
    droplet_mat,
    *,
    obj_name: str,
    rig_kind: str,
    owner_key: str,
    owner_obj=None,
    owner_uid: str = "",
    water_z: float,
    underwater_cutoff_m: float = 0.055,
    seed: int = 20261229,
    spread_amp: float = 0.14,
    base_spread: float = 0.0,
    u_start_jitter: float = 0.015,
    r_early_start: float = 0.0095,
    r_early_peak: float = 0.0130,
    r_late_end: float = 0.0055,
    bead_boost_val: float = 0.22,
):
    """Build persistent GN ballistic droplet stream with exact 1.0x gravity and post-spread underwater cutoff."""
    positions, attrs = _sample_breakup_droplet_attrs(arc_specs, seed, u_start_jitter)
    me = None
    ob = None
    ng = None
    try:
        me, ob = _create_point_cloud_obj(
            scene, obj_name, positions, attrs,
            rig_kind=rig_kind, owner_key=owner_key, owner_obj=owner_obj, owner_uid=owner_uid,
            vector_attrs=("spread_vec",),
        )
        ng = _build_breakup_droplets_ng(
            obj_name, droplet_mat,
            water_z=water_z, underwater_cutoff_m=underwater_cutoff_m,
            spread_amp=spread_amp, base_spread=base_spread,
            r_early_start=r_early_start, r_early_peak=r_early_peak,
            r_late_end=r_late_end, bead_boost_val=bead_boost_val,
        )
        mod = ob.modifiers.new(f"{obj_name}GN", type="NODES")
        mod.node_group = ng
        return ob
    except Exception:
        if ob is not None:
            try:
                bpy.data.objects.remove(ob, do_unlink=True)
            except ReferenceError as exc:
                _log.debug("Cleanup skipped already-freed droplet object: %s", exc)
        if me is not None:
            try:
                if me.users == 0:
                    bpy.data.meshes.remove(me)
            except ReferenceError as exc:
                _log.debug("Cleanup skipped already-freed droplet mesh: %s", exc)
        if ng is not None:
            try:
                if ng.users == 0:
                    bpy.data.node_groups.remove(ng)
            except ReferenceError as exc:
                _log.debug("Cleanup skipped already-freed droplet node group: %s", exc)
        raise


def _attach_beading_obj(
    scene: bpy.types.Scene,
    ob,
    intended_name: str,
    owner_key: str,
    water_obj,
    owner_uid: str,
    tube_mat,
    beading_ng,
    amp_sock: str,
    beading_amplitude: float,
    created: list,
    intended_names: list,
) -> None:
    _link_managed_obj(scene, ob, "fountain_stream", owner_key, owner_obj=water_obj, owner_uid=owner_uid)
    created.append(ob)
    intended_names.append((ob, intended_name))
    ob.data.materials.append(tube_mat)
    mod = ob.modifiers.new("TubeBeading", type="NODES")
    mod.node_group = beading_ng
    _set_gn_mod_input(mod, amp_sock, float(beading_amplitude))


def _build_fountain_core_obj(cinfo: dict, origin_xy: tuple[float, float], tube_radius_m: float, core_name: str):
    core_prof, core_w, core_u = [], [], []
    steps = 30
    top_span = max(0.25, (cinfo["z_peak"] - cinfo["z0"]) * 0.62)
    for i in range(steps + 1):
        t = i / steps
        z = cinfo["z0"] + t * top_span
        w_ramp = max(0.0, min(1.0, (t - 0.30) / 0.70))
        tip_fade = max(0.0, min(1.0, (1.0 - t) / 0.08))
        core_w.append(w_ramp * tip_fade)
        core_u.append(t)
        taper = math.sqrt(max(0.0, 1.0 - max(0.0, (t - 0.65) / 0.35) ** 1.5))
        r = max(0.002, (float(tube_radius_m) * 2.2 + 0.014 * (t ** 0.7)) * taper)
        core_prof.append((r, z))
    return _make_lathe_mesh(
        core_name, core_prof, origin_xy, segs=28,
        breakup_weights=core_w, tube_u=core_u, wave_omega=38.0 / max(1e-4, cinfo["t_total"]),
    )


def _build_single_fountain_arc(imp_mod, arc: dict, wz: float, tube_radius_m: float, arc_name: str):
    g = 9.81
    ring_steps = 28
    centers, radii, weights, u_list = [], [], [], []
    u_cut = float(arc["u_cut"])
    t_tot = float(arc["t_total"])
    for s_idx in range(ring_steps):
        u = (s_idx / (ring_steps - 1)) * u_cut
        t = u * t_tot
        r = arc["r0"] + arc["vr"] * t
        z = arc["z0"] + arc["vz0"] * t - 0.5 * g * t * t
        centers.append(Vector((arc["ox"] + r * arc["ca"], arc["oy"] + r * arc["sa"], z)))
        u_list.append(u)
        w_ramp = max(0.0, min(1.0, (u - 0.28) / max(0.05, u_cut - 0.28)))
        tip_fade = max(0.0, min(1.0, (u_cut - u) / max(0.02, 0.07 * u_cut)))
        weights.append(w_ramp * tip_fade)
        pinch_u = max(0.0, (u - (u_cut - 0.18)) / 0.18)
        pinch = math.sqrt(max(0.0, 1.0 - pinch_u * pinch_u))
        base_r = (float(tube_radius_m) + 0.005 * math.sin(math.pi * min(1.0, u))) * pinch
        radii.append(max(0.001, base_r))

    t_rise = imp_mod._rising_crossing_time(arc["z0"], arc["vz0"], wz, g) if arc["z0"] < wz else 0.0
    t_cut_abs = u_cut * t_tot
    if t_cut_abs > t_rise:
        m_steps = 28
        m_pts = [
            (
                arc["r0"] + arc["vr"] * (t_rise + (m_i / m_steps) * (t_cut_abs - t_rise)),
                arc["z0"] + arc["vz0"] * (t_rise + (m_i / m_steps) * (t_cut_abs - t_rise))
                - 0.5 * g * (t_rise + (m_i / m_steps) * (t_cut_abs - t_rise)) ** 2,
            )
            for m_i in range(m_steps + 1)
        ]
        poly_len = sum(math.hypot(m_pts[i][0] - m_pts[i - 1][0], m_pts[i][1] - m_pts[i - 1][1]) for i in range(1, len(m_pts)))
    else:
        poly_len = 0.0
    measured_cut = round(poly_len / max(1e-6, arc["full_arc_len_above"]), 4)
    arc_ob = _make_tube_object(
        arc_name, centers, radii, segs=12,
        breakup_weights=weights, tube_u=u_list, wave_omega=38.0 / max(1e-4, t_tot),
    )
    return arc_ob, measured_cut


def _retire_superseded_fountain_objs(created: list, intended_names: list, owner_key: str) -> None:
    created_set = set(created)
    old_c_me: list = []
    old_c_ng: list = []
    for obj in list(bpy.data.objects):
        if obj in created_set:
            continue
        if obj.get(KEY_MANAGED_RIG_KIND) == "fountain_stream" and str(obj.get(KEY_MANAGED_OWNER, "")) == str(owner_key):
            _delete_obj_and_cleanup(obj, old_c_me, old_c_ng)
    _purge_zero_user_data(old_c_me, old_c_ng)
    for obj, intended in intended_names:
        if obj.name != intended and intended not in bpy.data.objects:
            obj.name = intended


def build_fountain_stream_rig(
    scene: bpy.types.Scene,
    *,
    water_obj=None,
    origin_xy: tuple[float, float] = (0.0, 0.0),
    water_z: float | None = None,
    nozzle_z_offset: float = 0.22,
    nozzle_radius_m: float = 0.115,
    jet_count: int = 8,
    peak_height_m: float = 1.15,
    peak_variation_m: float = 0.10,
    landing_radius_m: float = 0.96,
    landing_variation_m: float = 0.10,
    breakup_arc_fraction: float = 0.56,
    breakup_variation: float = 0.03,
    tube_radius_m: float = 0.020,
    beading_amplitude: float = 0.24,
    droplets_per_arc: int = 260,
    droplet_spread_m: float = 0.14,
    droplet_radius_start: float = 0.0095,
    droplet_radius_peak: float = 0.0130,
    droplet_radius_end: float = 0.0055,
    pierce_depth_m: float = 0.42,
    underwater_cutoff_m: float = 0.055,
    include_center_geyser: bool = True,
    center_geyser_height_m: float = 1.42,
    center_crown_rays: int = 10,
    center_crown_droplets: int = 48,
    droplet_froth_mix: float = 0.15,
    seed: int = 20261229,
    owner_key: str | None = None,
) -> dict:
    """Build procedural nozzle arc jets with tip-safe beading and 1.0x breakup droplets (compute before swap)."""
    imp_mod = _core_bridge.load_impact_spots_module()
    wz = _stable_water_surface_z(water_obj) if water_z is None else float(water_z)
    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    owner_uid = _resolve_water_uid(water_obj) if water_obj is not None else ""
    if owner_key is None:
        owner_key = f"water:{owner_uid[:8]}" if water_obj is not None else f"scene:{scene.name}"

    spec_data = imp_mod.compute_fountain_arc_specs(
        origin_xy=(ox, oy),
        water_z=wz,
        nozzle_z_offset=nozzle_z_offset,
        nozzle_radius_m=nozzle_radius_m,
        jet_count=jet_count,
        peak_height_m=peak_height_m,
        peak_variation_m=peak_variation_m,
        landing_radius_m=landing_radius_m,
        landing_variation_m=landing_variation_m,
        breakup_arc_fraction=breakup_arc_fraction,
        breakup_variation=breakup_variation,
        pierce_depth_m=pierce_depth_m,
        droplets_per_arc=droplets_per_arc,
        include_center_geyser=include_center_geyser,
        center_geyser_height_m=center_geyser_height_m,
        center_crown_rays=center_crown_rays,
        center_crown_droplets=center_crown_droplets,
    )

    tube_mat = _make_stream_water_mat("HoY_FountainStreamMat")
    drop_mat = _make_droplet_mat("HoY_FountainDropletMat", froth_mix=droplet_froth_mix, roughness=0.012)
    beading_ng = _get_or_make_tube_beading_ng()
    amp_sock = _find_input_socket_id(beading_ng, "Beading Amplitude")
    created: list = []
    intended_names: list[tuple[object, str]] = []
    measured_cuts: list[float] = []
    safe_tag = owner_key.replace(":", "_")

    try:
        if spec_data["core"] is not None:
            core_name = f"HoY_FountainCore_{safe_tag}"
            core_ob = _build_fountain_core_obj(spec_data["core"], (ox, oy), tube_radius_m, core_name)
            _attach_beading_obj(
                scene, core_ob, core_name, owner_key, water_obj, owner_uid,
                tube_mat, beading_ng, amp_sock, beading_amplitude, created, intended_names,
            )

        for idx, arc in enumerate(spec_data["arcs"]):
            arc_name = f"HoY_FountainArc_{safe_tag}_{idx}"
            arc_ob, m_cut = _build_single_fountain_arc(imp_mod, arc, wz, tube_radius_m, arc_name)
            measured_cuts.append(m_cut)
            _attach_beading_obj(
                scene, arc_ob, arc_name, owner_key, water_obj, owner_uid,
                tube_mat, beading_ng, amp_sock, beading_amplitude, created, intended_names,
            )

        drop_name = f"HoY_FountainBreakupDroplets_{safe_tag}"
        drop_ob = _build_persistent_breakup_droplets(
            scene, spec_data["breakup_specs"], drop_mat,
            obj_name=drop_name, rig_kind="fountain_stream",
            owner_key=owner_key, owner_obj=water_obj, owner_uid=owner_uid,
            water_z=wz, underwater_cutoff_m=underwater_cutoff_m,
            seed=seed, spread_amp=droplet_spread_m, base_spread=0.0,
            u_start_jitter=0.015, r_early_start=droplet_radius_start,
            r_early_peak=droplet_radius_peak, r_late_end=droplet_radius_end, bead_boost_val=0.22,
        )
        created.append(drop_ob)
        intended_names.append((drop_ob, drop_name))
    except Exception:
        c_me: list = []
        c_ng: list = []
        for obj in created:
            if _is_obj_live(obj):
                _delete_obj_and_cleanup(obj, c_me, c_ng)
        _purge_zero_user_data(c_me, c_ng)
        raise

    _retire_superseded_fountain_objs(created, intended_names, owner_key)
    return {
        "created_objects": created,
        "droplets_object": drop_ob,
        "impact_spots": spec_data["impact_spots"],
        "measured_cuts": measured_cuts,
        "water_z": wz,
    }


def remove_fountain_stream_rig(owner_key: str | None = None) -> int:
    """Remove managed procedural fountain stream objects."""
    return _remove_managed_objects("fountain_stream", owner_key=owner_key)
