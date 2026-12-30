"""Procedural fountain stream, beading tube, and Physika breakup rig builders."""

from __future__ import annotations

import logging
import math
import random
from collections.abc import Sequence

import bpy
from mathutils import Vector

from . import _core_bridge
from . import fountain_rigs as _fr

_log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# System 2: Procedural Fountain Stream & Breakup Rig
# ---------------------------------------------------------------------------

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
            c = (ir + 1) * segs + ((iseg + 1) % segs)
            d = (ir + 1) * segs + iseg
            faces.append((a, b, c, d))
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    for p in me.polygons:
        p.use_smooth = True
    me.update()
    ob = bpy.data.objects.new(name, me)
    if breakup_weights is not None:
        vg = ob.vertex_groups.new(name="BreakupWeight")
        for ir, w in enumerate(breakup_weights):
            vg.add([ir * segs + iseg for iseg in range(segs)], float(w), "REPLACE")
    if tube_u is not None:
        me.attributes.new("tube_u", "FLOAT", "POINT").data.foreach_set(
            "value", [float(u) for u in tube_u for _ in range(segs)]
        )
        me.attributes.new("radial_dir", "FLOAT_VECTOR", "POINT").data.foreach_set(
            "vector", [c for v in rad_dirs for c in v]
        )
        me.attributes.new("tube_r", "FLOAT", "POINT").data.foreach_set("value", rad_vals)
        me.attributes.new("wave_omega", "FLOAT", "POINT").data.foreach_set(
            "value", [float(wave_omega)] * len(verts)
        )
    return ob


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
        if prev_n is None:
            ref = Vector((0.0, 0.0, 1.0)) if abs(t.z) < 0.92 else Vector((1.0, 0.0, 0.0))
            n_vec = t.cross(ref).normalized()
        else:
            proj = prev_n - t * prev_n.dot(t)
            if proj.length < 1e-6:
                ref = Vector((0.0, 0.0, 1.0)) if abs(t.z) < 0.92 else Vector((1.0, 0.0, 0.0))
                n_vec = t.cross(ref).normalized()
            else:
                n_vec = proj.normalized()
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
            c = (i + 1) * segs + ((j + 1) % segs)
            d = (i + 1) * segs + j
            faces.append((a, b, c, d))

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
    if breakup_weights is not None:
        vg = ob.vertex_groups.new(name="BreakupWeight")
        for i, w in enumerate(breakup_weights):
            vg.add([i * segs + j for j in range(segs)], float(w), "REPLACE")
        vg.add([s_idx], float(breakup_weights[0]), "REPLACE")
        vg.add([e_idx], float(breakup_weights[-1]), "REPLACE")
    if tube_u is not None:
        u_vals = [float(u) for u in tube_u for _ in range(segs)] + [float(tube_u[0]), float(tube_u[-1])]
        me.attributes.new("tube_u", "FLOAT", "POINT").data.foreach_set("value", u_vals)
        me.attributes.new("radial_dir", "FLOAT_VECTOR", "POINT").data.foreach_set(
            "vector", [c for v in rad_dirs for c in v]
        )
        me.attributes.new("tube_r", "FLOAT", "POINT").data.foreach_set("value", rad_vals)
        me.attributes.new("wave_omega", "FLOAT", "POINT").data.foreach_set(
            "value", [float(wave_omega)] * len(verts)
        )
    return ob


def _get_or_make_tube_beading_ng():
    existing = bpy.data.node_groups.get("HoY_GN_TubeBeading")
    if existing is not None and existing.get(_fr.KEY_MANAGED_NG):
        return existing
    ng = bpy.data.node_groups.new("HoY_GN_TubeBeading", "GeometryNodeTree")
    ng[_fr.KEY_MANAGED_NG] = True
    ng[_fr.KEY_CORE_GROUP_KIND] = "tube_beading"
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    s_amp = ng.interface.new_socket("Beading Amplitude", in_out="INPUT", socket_type="NodeSocketFloat")
    s_amp.default_value = 0.24
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    n = ng.nodes.new
    lk = ng.links.new
    src = n("NodeGroupInput")
    dst = n("NodeGroupOutput")
    sec = n("GeometryNodeInputSceneTime").outputs["Seconds"]

    def na(name, dt="FLOAT"):
        nd = n("GeometryNodeInputNamedAttribute")
        nd.data_type = dt
        nd.inputs["Name"].default_value = name
        return nd.outputs["Attribute"]

    def mop(op, a, b=None):
        nd = n("ShaderNodeMath")
        nd.operation = op
        if isinstance(a, (int, float)):
            nd.inputs[0].default_value = float(a)
        else:
            lk(a, nd.inputs[0])
        if b is not None:
            if isinstance(b, (int, float)):
                nd.inputs[1].default_value = float(b)
            else:
                lk(b, nd.inputs[1])
        return nd.outputs["Value"]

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
    rng = random.Random(int(seed))  # nosec B311
    positions = []
    attrs = {
        "arc_ox": [],
        "arc_oy": [],
        "arc_r0": [],
        "arc_vr": [],
        "arc_z0": [],
        "arc_vz0": [],
        "arc_t_total": [],
        "arc_cos": [],
        "arc_sin": [],
        "u_offset": [],
        "u_start": [],
        "size_seed": [],
        "is_bead": [],
        "spread_vec": [],
    }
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

    me = None
    ob = None
    ng = None
    try:
        me = bpy.data.meshes.new(f"{obj_name}Mesh")
        me.from_pydata(positions, [], [])
        me.update()
        for name, vals in attrs.items():
            if name == "spread_vec":
                me.attributes.new(name, "FLOAT_VECTOR", "POINT").data.foreach_set(
                    "vector", [c for v in vals for c in v]
                )
            else:
                me.attributes.new(name, "FLOAT", "POINT").data.foreach_set("value", vals)

        ob = bpy.data.objects.new(obj_name, me)
        ob[_fr.KEY_MANAGED_RIG_KIND] = rig_kind
        ob[_fr.KEY_MANAGED_OWNER] = str(owner_key)
        if owner_obj is not None:
            ob[_fr.KEY_MANAGED_OWNER_OBJ] = owner_obj
        if owner_uid:
            ob[_fr.KEY_MANAGED_OWNER_UID] = str(owner_uid)
        scene.collection.objects.link(ob)

        ng = bpy.data.node_groups.new(f"HoY_GN_{obj_name}", "GeometryNodeTree")
        ng[_fr.KEY_MANAGED_NG] = True
        ng[_fr.KEY_CORE_GROUP_KIND] = "breakup_droplets"
        ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        s_dsc = ng.interface.new_socket("Droplet Scale", in_out="INPUT", socket_type="NodeSocketFloat")
        s_dsc.default_value = 1.0
        ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        n = ng.nodes.new
        lk = ng.links.new

        def na(attr_name: str, data_type: str = "FLOAT"):
            nd = n("GeometryNodeInputNamedAttribute")
            nd.data_type = data_type
            nd.inputs["Name"].default_value = attr_name
            return nd.outputs["Attribute"]

        def mop(op: str, a=None, b=None):
            nd = n("ShaderNodeMath")
            nd.operation = op
            if a is not None:
                if isinstance(a, (int, float)):
                    nd.inputs[0].default_value = float(a)
                else:
                    lk(a, nd.inputs[0])
            if b is not None:
                if isinstance(b, (int, float)):
                    nd.inputs[1].default_value = float(b)
                else:
                    lk(b, nd.inputs[1])
            return nd.outputs["Value"]

        def mr(val, f0, f1, t0, t1, clamp=True):
            nd = n("ShaderNodeMapRange")
            nd.clamp = clamp
            lk(val, nd.inputs["Value"])
            nd.inputs["From Min"].default_value = float(f0)
            nd.inputs["From Max"].default_value = float(f1)
            nd.inputs["To Min"].default_value = float(t0)
            nd.inputs["To Max"].default_value = float(t1)
            return nd.outputs["Result"]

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

        set_pos = n("GeometryNodeSetPosition")
        lk(src.outputs["Geometry"], set_pos.inputs["Geometry"])
        lk(pos_add.outputs["Vector"], set_pos.inputs["Position"])

        ico = n("GeometryNodeMeshIcoSphere")
        ico.inputs["Radius"].default_value = 1.0
        ico.inputs["Subdivisions"].default_value = 2
        ico_smooth = n("GeometryNodeSetShadeSmooth")
        lk(ico.outputs["Mesh"], ico_smooth.inputs["Geometry"])

        align = n("FunctionNodeAlignRotationToVector")
        align.axis = "Z"
        lk(vel_vec.outputs["Vector"], align.inputs["Vector"])

        inst = n("GeometryNodeInstanceOnPoints")
        lk(set_pos.outputs["Geometry"], inst.inputs["Points"])
        lk(ico_smooth.outputs["Geometry"], inst.inputs["Instance"])
        lk(align.outputs["Rotation"], inst.inputs["Rotation"])
        lk(sc.outputs["Vector"], inst.inputs["Scale"])

        set_mat = n("GeometryNodeSetMaterial")
        set_mat.inputs["Material"].default_value = droplet_mat
        lk(inst.outputs["Instances"], set_mat.inputs["Geometry"])
        lk(set_mat.outputs["Geometry"], dst.inputs["Geometry"])

        mod = ob.modifiers.new(f"{obj_name}GN", type="NODES")
        mod.node_group = ng
        return ob
    except Exception:
        if ob is not None:
            try:
                bpy.data.objects.remove(ob, do_unlink=True)
            except ReferenceError as exc:
                _log.debug("Cleanup skipped already-freed Blender datablock: %s", exc)
        if me is not None:
            try:
                if me.users == 0:
                    bpy.data.meshes.remove(me)
            except ReferenceError as exc:
                _log.debug("Cleanup skipped already-freed Blender datablock: %s", exc)
        if ng is not None:
            try:
                if ng.users == 0:
                    bpy.data.node_groups.remove(ng)
            except ReferenceError as exc:
                _log.debug("Cleanup skipped already-freed Blender datablock: %s", exc)
        raise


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
    wz = _fr._stable_water_surface_z(water_obj) if water_z is None else float(water_z)
    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    owner_uid = _fr._resolve_water_uid(water_obj) if water_obj is not None else ""
    if owner_key is None:
        owner_key = f"water:{owner_uid[:8]}" if water_obj is not None else f"scene:{scene.name}"

    # Compute and validate ALL arc specs BEFORE removing the previous rig.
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

    # Stage ALL new fountain objects BEFORE retiring the prior rig so failures never drop an existing fountain.
    tube_mat = _fr._make_stream_water_mat("HoY_FountainStreamMat")
    drop_mat = _fr._make_droplet_mat("HoY_FountainDropletMat", froth_mix=droplet_froth_mix, roughness=0.012)
    beading_ng = _get_or_make_tube_beading_ng()
    amp_sock = next(
        it.identifier for it in beading_ng.interface.items_tree
        if getattr(it, "in_out", None) == "INPUT" and it.name == "Beading Amplitude"
    )
    created: list = []
    intended_names: list[tuple[object, str]] = []
    measured_cuts: list[float] = []
    g = 9.81
    safe_tag = owner_key.replace(":", "_")

    try:
        if spec_data["core"] is not None:
            cinfo = spec_data["core"]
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
            core_name = f"HoY_FountainCore_{safe_tag}"
            core_ob = _make_lathe_mesh(
                core_name,
                core_prof,
                (ox, oy),
                segs=28,
                breakup_weights=core_w,
                tube_u=core_u,
                wave_omega=38.0 / max(1e-4, cinfo["t_total"]),
            )
            core_ob[_fr.KEY_MANAGED_RIG_KIND] = "fountain_stream"
            core_ob[_fr.KEY_MANAGED_OWNER] = str(owner_key)
            if water_obj is not None:
                core_ob[_fr.KEY_MANAGED_OWNER_OBJ] = water_obj
                core_ob[_fr.KEY_MANAGED_OWNER_UID] = owner_uid
            scene.collection.objects.link(core_ob)
            created.append(core_ob)
            intended_names.append((core_ob, core_name))
            core_ob.data.materials.append(tube_mat)
            cb_mod = core_ob.modifiers.new("TubeBeading", type="NODES")
            cb_mod.node_group = beading_ng
            _fr._set_gn_mod_input(cb_mod, amp_sock, float(beading_amplitude))

        for idx, arc in enumerate(spec_data["arcs"]):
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
                m_pts = []
                for m_i in range(m_steps + 1):
                    mt = t_rise + (m_i / m_steps) * (t_cut_abs - t_rise)
                    mr = arc["r0"] + arc["vr"] * mt
                    mz = arc["z0"] + arc["vz0"] * mt - 0.5 * g * mt * mt
                    m_pts.append((mr, mz))
                poly_len = sum(math.hypot(m_pts[i][0] - m_pts[i - 1][0], m_pts[i][1] - m_pts[i - 1][1]) for i in range(1, len(m_pts)))
            else:
                poly_len = 0.0
            measured_cuts.append(round(poly_len / max(1e-6, arc["full_arc_len_above"]), 4))

            arc_name = f"HoY_FountainArc_{safe_tag}_{idx}"
            arc_ob = _make_tube_object(
                arc_name,
                centers,
                radii,
                segs=12,
                breakup_weights=weights,
                tube_u=u_list,
                wave_omega=38.0 / max(1e-4, t_tot),
            )
            arc_ob[_fr.KEY_MANAGED_RIG_KIND] = "fountain_stream"
            arc_ob[_fr.KEY_MANAGED_OWNER] = str(owner_key)
            if water_obj is not None:
                arc_ob[_fr.KEY_MANAGED_OWNER_OBJ] = water_obj
                arc_ob[_fr.KEY_MANAGED_OWNER_UID] = owner_uid
            scene.collection.objects.link(arc_ob)
            created.append(arc_ob)
            intended_names.append((arc_ob, arc_name))
            arc_ob.data.materials.append(tube_mat)
            ab_mod = arc_ob.modifiers.new("TubeBeading", type="NODES")
            ab_mod.node_group = beading_ng
            _fr._set_gn_mod_input(ab_mod, amp_sock, float(beading_amplitude))

        drop_name = f"HoY_FountainBreakupDroplets_{safe_tag}"
        drop_ob = _build_persistent_breakup_droplets(
            scene,
            spec_data["breakup_specs"],
            drop_mat,
            obj_name=drop_name,
            rig_kind="fountain_stream",
            owner_key=owner_key,
            owner_obj=water_obj,
            owner_uid=owner_uid,
            water_z=wz,
            underwater_cutoff_m=underwater_cutoff_m,
            seed=seed,
            spread_amp=droplet_spread_m,
            base_spread=0.0,
            u_start_jitter=0.015,
            r_early_start=droplet_radius_start,
            r_early_peak=droplet_radius_peak,
            r_late_end=droplet_radius_end,
            bead_boost_val=0.22,
        )
        created.append(drop_ob)
        intended_names.append((drop_ob, drop_name))
    except Exception:
        c_me: list = []
        c_ng: list = []
        for obj in created:
            if _fr._is_obj_live(obj):
                _fr._delete_obj_and_cleanup(obj, c_me, c_ng)
        _fr._purge_zero_user_data(c_me, c_ng)
        raise

    # Retire superseded fountain objects only after the full replacement succeeded,
    # then restore exact intended names (safe for scenes named e.g. Scene.001).
    created_set = set(created)
    old_c_me: list = []
    old_c_ng: list = []
    for obj in list(bpy.data.objects):
        if obj in created_set:
            continue
        if obj.get(_fr.KEY_MANAGED_RIG_KIND) == "fountain_stream" and str(obj.get(_fr.KEY_MANAGED_OWNER, "")) == str(owner_key):
            _fr._delete_obj_and_cleanup(obj, old_c_me, old_c_ng)
    _fr._purge_zero_user_data(old_c_me, old_c_ng)
    for obj, intended in intended_names:
        if obj.name != intended and intended not in bpy.data.objects:
            obj.name = intended

    return {
        "created_objects": created,
        "droplets_object": drop_ob,
        "impact_spots": spec_data["impact_spots"],
        "measured_cuts": measured_cuts,
        "water_z": wz,
    }


def remove_fountain_stream_rig(owner_key: str | None = None) -> int:
    """Remove managed procedural fountain stream objects."""
    return _fr._remove_managed_objects("fountain_stream", owner_key=owner_key)


# ---------------------------------------------------------------------------
# System 3: Physika 3D Liquid Breakup & Impact Fitting Adapter
# ---------------------------------------------------------------------------

def _attach_physika_surface_breakup_gn(
    obj,
    *,
    origin_xy: tuple[float, float],
    water_z: float,
    erode_r_min_m: float,
    erode_r_max_m: float,
    erode_z_top_m: float,
    erode_z_bot_m: float,
    erode_threshold: float,
    erode_noise_scale: float,
    delete_old_ng: bool = True,
):
    """Attach/replace world-space HoY_GN_PhysikaBreakup (stage new node tree before swapping)."""
    ng = bpy.data.node_groups.new(f"HoY_GN_PhysikaBreakup_{obj.name}", "GeometryNodeTree")
    ng[_fr.KEY_MANAGED_NG] = True
    ng[_fr.KEY_CORE_GROUP_KIND] = "physika_breakup"
    try:
        ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        s_eth = ng.interface.new_socket("Erode Threshold", in_out="INPUT", socket_type="NodeSocketFloat")
        s_eth.default_value = float(erode_threshold)
        ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        n = ng.nodes.new
        lk = ng.links.new
        src = n("NodeGroupInput")
        dst = n("NodeGroupOutput")
        sec = n("GeometryNodeInputSceneTime").outputs["Seconds"]

        # Transform Position to WORLD space so erosion/origin_xy/water_z agree with mw @ v.co fitting!
        self_obj = n("GeometryNodeSelfObject")
        obj_info = n("GeometryNodeObjectInfo")
        obj_info.transform_space = "ORIGINAL"
        lk(self_obj.outputs["Self Object"], obj_info.inputs["Object"])
        inv_mat = n("FunctionNodeInvertMatrix")
        lk(obj_info.outputs["Transform"], inv_mat.inputs["Matrix"])

        pos_local = n("GeometryNodeInputPosition").outputs["Position"]
        wpos = n("FunctionNodeTransformPoint")
        lk(pos_local, wpos.inputs["Vector"])
        lk(obj_info.outputs["Transform"], wpos.inputs["Transform"])
        sep = n("ShaderNodeSeparateXYZ")
        lk(wpos.outputs["Vector"], sep.inputs["Vector"])

        dx = n("ShaderNodeMath")
        dx.operation = "SUBTRACT"
        dx.inputs[1].default_value = float(origin_xy[0])
        lk(sep.outputs["X"], dx.inputs[0])
        dy = n("ShaderNodeMath")
        dy.operation = "SUBTRACT"
        dy.inputs[1].default_value = float(origin_xy[1])
        lk(sep.outputs["Y"], dy.inputs[0])
        x2 = n("ShaderNodeMath")
        x2.operation = "MULTIPLY"
        lk(dx.outputs["Value"], x2.inputs[0])
        lk(dx.outputs["Value"], x2.inputs[1])
        y2 = n("ShaderNodeMath")
        y2.operation = "MULTIPLY"
        lk(dy.outputs["Value"], y2.inputs[0])
        lk(dy.outputs["Value"], y2.inputs[1])
        s2 = n("ShaderNodeMath")
        s2.operation = "ADD"
        lk(x2.outputs["Value"], s2.inputs[0])
        lk(y2.outputs["Value"], s2.inputs[1])
        rxy = n("ShaderNodeMath")
        rxy.operation = "SQRT"
        lk(s2.outputs["Value"], rxy.inputs[0])

        z_rel = n("ShaderNodeMath")
        z_rel.operation = "SUBTRACT"
        z_rel.inputs[1].default_value = float(water_z)
        lk(sep.outputs["Z"], z_rel.inputs[0])

        mr_r = n("ShaderNodeMapRange")
        mr_r.clamp = True
        mr_r.inputs["From Min"].default_value = float(erode_r_min_m)
        mr_r.inputs["From Max"].default_value = max(float(erode_r_min_m) + 0.01, float(erode_r_max_m))
        mr_r.inputs["To Min"].default_value = 0.0
        mr_r.inputs["To Max"].default_value = 1.0
        lk(rxy.outputs["Value"], mr_r.inputs["Value"])

        mr_z = n("ShaderNodeMapRange")
        mr_z.clamp = True
        mr_z.inputs["From Min"].default_value = float(erode_z_top_m)
        mr_z.inputs["From Max"].default_value = min(float(erode_z_top_m) - 0.01, float(erode_z_bot_m))
        mr_z.inputs["To Min"].default_value = 0.0
        mr_z.inputs["To Max"].default_value = 1.0
        lk(z_rel.outputs["Value"], mr_z.inputs["Value"])

        bt = n("ShaderNodeMath")
        bt.operation = "MULTIPLY"
        lk(mr_r.outputs["Result"], bt.inputs[0])
        lk(mr_z.outputs["Result"], bt.inputs[1])

        # Build analytic world-space velocity, then transform back to local space for Cycles motion blur!
        r_safe = n("ShaderNodeMath")
        r_safe.operation = "MAXIMUM"
        r_safe.inputs[1].default_value = 0.05
        lk(rxy.outputs["Value"], r_safe.inputs[0])
        inv_r = n("ShaderNodeMath")
        inv_r.operation = "DIVIDE"
        inv_r.inputs[0].default_value = 1.15
        lk(r_safe.outputs["Value"], inv_r.inputs[1])
        vx = n("ShaderNodeMath")
        vx.operation = "MULTIPLY"
        lk(dx.outputs["Value"], vx.inputs[0])
        lk(inv_r.outputs["Value"], vx.inputs[1])
        vy = n("ShaderNodeMath")
        vy.operation = "MULTIPLY"
        lk(dy.outputs["Value"], vy.inputs[0])
        lk(inv_r.outputs["Value"], vy.inputs[1])
        vz_mr = n("ShaderNodeMapRange")
        vz_mr.clamp = True
        vz_mr.inputs["From Min"].default_value = 0.15
        vz_mr.inputs["From Max"].default_value = 0.85
        vz_mr.inputs["To Min"].default_value = 4.2
        vz_mr.inputs["To Max"].default_value = -4.4
        lk(rxy.outputs["Value"], vz_mr.inputs[0])
        vel_w = n("ShaderNodeCombineXYZ")
        lk(vx.outputs["Value"], vel_w.inputs["X"])
        lk(vy.outputs["Value"], vel_w.inputs["Y"])
        lk(vz_mr.outputs["Result"], vel_w.inputs["Z"])
        vel_l = n("FunctionNodeTransformDirection")
        lk(vel_w.outputs["Vector"], vel_l.inputs["Direction"])
        lk(inv_mat.outputs["Matrix"], vel_l.inputs["Transform"])

        store_vel = n("GeometryNodeStoreNamedAttribute")
        store_vel.data_type = "FLOAT_VECTOR"
        store_vel.domain = "POINT"
        store_vel.inputs["Name"].default_value = "velocity"
        lk(src.outputs["Geometry"], store_vel.inputs["Geometry"])
        lk(vel_l.outputs["Direction"], store_vel.inputs["Value"])

        t_off = n("ShaderNodeCombineXYZ")
        t_mul = n("ShaderNodeMath")
        t_mul.operation = "MULTIPLY"
        t_mul.inputs[1].default_value = 2.6
        lk(sec, t_mul.inputs[0])
        lk(t_mul.outputs["Value"], t_off.inputs["Z"])
        n_pos = n("ShaderNodeVectorMath")
        n_pos.operation = "ADD"
        lk(wpos.outputs["Vector"], n_pos.inputs[0])
        lk(t_off.outputs["Vector"], n_pos.inputs[1])
        noise = n("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = float(erode_noise_scale)
        noise.inputs["Detail"].default_value = 5.0
        lk(n_pos.outputs["Vector"], noise.inputs["Vector"])

        erode_thr = n("ShaderNodeMath")
        erode_thr.operation = "MULTIPLY"
        lk(bt.outputs["Value"], erode_thr.inputs[0])
        lk(src.outputs["Erode Threshold"], erode_thr.inputs[1])
        del_sel = n("ShaderNodeMath")
        del_sel.operation = "LESS_THAN"
        lk(noise.outputs["Fac"], del_sel.inputs[0])
        lk(erode_thr.outputs["Value"], del_sel.inputs[1])

        del_geo = n("GeometryNodeDeleteGeometry")
        del_geo.domain = "FACE"
        lk(store_vel.outputs["Geometry"], del_geo.inputs["Geometry"])
        lk(del_sel.outputs["Value"], del_geo.inputs["Selection"])
        lk(del_geo.outputs["Geometry"], dst.inputs["Geometry"])
    except Exception:
        if ng.users == 0:
            bpy.data.node_groups.remove(ng)
        raise

    mod = _fr._find_or_recover_managed_physika_breakup(obj)
    old_ng = mod.node_group if mod is not None else None
    if mod is None:
        mod = obj.modifiers.new(_fr.KEY_PHYS_BREAKUP_MOD, type="NODES")
    mod.node_group = ng
    obj[_fr.KEY_PHYS_BREAKUP_UID] = int(mod.persistent_uid)
    if delete_old_ng and old_ng is not None and old_ng is not ng and old_ng.get(_fr.KEY_MANAGED_NG) and old_ng.users == 0:
        bpy.data.node_groups.remove(old_ng)
    return mod


def fit_physika_breakup_rig(
    scene: bpy.types.Scene,
    liquid_objs: Sequence,
    *,
    water_obj=None,
    origin_xy: tuple[float, float] = (0.0, 0.0),
    water_z: float | None = None,
    jet_count: int = 8,
    erode_r_min_m: float = 0.44,
    erode_r_max_m: float = 0.78,
    erode_z_top_m: float = 1.12,
    erode_z_bot_m: float = 0.60,
    erode_threshold: float = 0.88,
    erode_noise_scale: float = 18.0,
    fit_frames: Sequence[int] = (57, 70, 84, 98, 112),
    outer_snap_r_min_m: float = 0.46,
    vr_min_m_s: float = 0.55,
    vr_max_m_s: float = 1.45,
    droplets_per_jet: int = 240,
    droplet_spread_m: float = 0.14,
    droplet_base_spread_m: float = 0.018,
    u_start_jitter: float = 0.04,
    droplet_radius_start: float = 0.0085,
    droplet_radius_peak: float = 0.0115,
    droplet_radius_end: float = 0.0045,
    pierce_depth_m: float = 0.42,
    underwater_cutoff_m: float = 0.055,
    secondary_max_spots: int = 8,
    secondary_weight: float = 0.50,
    secondary_min_pts: int = 20,
    seed: int = 20261230,
    owner_key: str | None = None,
) -> dict:
    """Attach world-space erosion/velocity GN, fit breakup droplets, and extract primary + secondary spots."""
    imp_mod = _core_bridge.load_impact_spots_module()
    meshes = [o for o in liquid_objs if o is not None and o.type == "MESH"]
    if not meshes:
        raise ValueError("No valid Mesh liquid objects provided for Physika breakup fitting.")

    # Pre-validate Physika ownership across all meshes before mutating scene/objects.
    for o in meshes:
        _fr._find_or_recover_managed_physika_breakup(o)

    wz = _fr._stable_water_surface_z(water_obj) if water_z is None else float(water_z)
    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    n_jets = max(1, int(jet_count))
    frames = tuple(int(f) for f in fit_frames) or (int(scene.frame_current),)
    saved_frame = int(scene.frame_current)
    owner_uid = _fr._resolve_water_uid(water_obj) if water_obj is not None else ""
    if owner_key is None:
        owner_key = f"water:{owner_uid[:8]}" if water_obj is not None else f"scene:{scene.name}"

    # Attach NEW erosion modifier temporarily so fitting ALWAYS samples the exact eroded state
    # (deterministic across re-runs), rolling back modifiers & live input values on ANY failure!
    saved_mods: dict = {}
    for o in meshes:
        old_mod = _fr._find_or_recover_managed_physika_breakup(o)
        prev_uid = o[_fr.KEY_PHYS_BREAKUP_UID] if _fr.KEY_PHYS_BREAKUP_UID in o else None
        if old_mod is not None:
            prev_eth = None
            if old_mod.node_group is not None:
                eth_sock = next(
                    (it.identifier for it in old_mod.node_group.interface.items_tree
                     if getattr(it, "in_out", None) == "INPUT" and it.name == "Erode Threshold"),
                    None,
                )
                if eth_sock is not None:
                    inp_obj = getattr(getattr(getattr(old_mod, "properties", None), "inputs", None), eth_sock, None)
                    if inp_obj is not None and hasattr(inp_obj, "value"):
                        prev_eth = (eth_sock, float(inp_obj.value))
            saved_mods[o] = (old_mod.node_group, o.modifiers.find(old_mod.name), prev_eth, prev_uid)
        else:
            saved_mods[o] = (None, -1, None, prev_uid)

    new_mods: list[tuple[object, object]] = []
    drop_ob = None

    def _rollback_mods() -> None:
        if drop_ob is not None and _fr._is_obj_live(drop_ob):
            c_me: list = []
            c_ng: list = []
            _fr._delete_obj_and_cleanup(drop_ob, c_me, c_ng)
            _fr._purge_zero_user_data(c_me, c_ng)
        for o, new_ng in new_mods:
            prev_ng, prev_idx, prev_eth, prev_uid = saved_mods[o]
            cur = _fr._find_managed_physika_breakup(o)
            if cur is not None:
                if prev_ng is not None:
                    cur.node_group = prev_ng
                    if prev_eth is not None:
                        _fr._set_gn_mod_input(cur, prev_eth[0], prev_eth[1])
                    if prev_idx >= 0:
                        o.modifiers.move(o.modifiers.find(cur.name), prev_idx)
                else:
                    o.modifiers.remove(cur)
            if prev_uid is not None:
                o[_fr.KEY_PHYS_BREAKUP_UID] = prev_uid
            elif _fr.KEY_PHYS_BREAKUP_UID in o:
                del o[_fr.KEY_PHYS_BREAKUP_UID]
            if new_ng is not None and new_ng is not prev_ng and new_ng.get(_fr.KEY_MANAGED_NG) and new_ng.users == 0:
                bpy.data.node_groups.remove(new_ng)

    hi_z = [[] for _ in range(n_jets)]
    br_r = [[] for _ in range(n_jets)]
    br_z = [[] for _ in range(n_jets)]
    lo_r = [[] for _ in range(n_jets)]
    lo_z = [[] for _ in range(n_jets)]
    lo_pts = [[] for _ in range(n_jets)]
    sp_r = [[] for _ in range(n_jets)]
    sp_z = [[] for _ in range(n_jets)]
    sec_pts = [[[] for _ in range(len(frames))] for _ in range(n_jets)]
    low_strand_xy: list[tuple[float, float]] = []

    half_sector = 180.0 / n_jets
    try:
        for o in meshes:
            m = _attach_physika_surface_breakup_gn(
                o,
                origin_xy=(ox, oy),
                water_z=wz,
                erode_r_min_m=erode_r_min_m,
                erode_r_max_m=erode_r_max_m,
                erode_z_top_m=erode_z_top_m,
                erode_z_bot_m=erode_z_bot_m,
                erode_threshold=erode_threshold,
                erode_noise_scale=erode_noise_scale,
                delete_old_ng=False,
            )
            new_mods.append((o, m.node_group))

        usable_obs = [set() for _ in range(n_jets)]
        for fi, fr in enumerate(frames):
            scene.frame_set(fr)
            deps = bpy.context.evaluated_depsgraph_get()
            for mi, o in enumerate(meshes):
                ev = o.evaluated_get(deps)
                me = ev.to_mesh()
                try:
                    mw = ev.matrix_world
                    for vi, v in enumerate(me.vertices):
                        p = mw @ v.co
                        dx_v = float(p.x) - ox
                        dy_v = float(p.y) - oy
                        z_rel = float(p.z) - wz
                        rxy = math.hypot(dx_v, dy_v)
                        if 0.01 <= z_rel <= 0.14 and 0.28 <= rxy <= 1.48:
                            low_strand_xy.append((float(p.x), float(p.y)))
                        if rxy <= 0.34 or z_rel < 0.38:
                            continue
                        deg = (math.degrees(math.atan2(dy_v, dx_v)) + 360.0) % 360.0
                        for i in range(n_jets):
                            target = i * (360.0 / n_jets)
                            diff = abs(((deg - target + 180.0) % 360.0) - 180.0)
                            if diff <= min(18.0, half_sector * 0.72) and 0.62 <= z_rel <= 0.98:
                                sec_pts[i][fi].append((dx_v, dy_v, z_rel))
                                if 0.66 <= z_rel <= 0.94:
                                    usable_obs[i].add((fi, mi, vi))
                            if diff <= min(14.0, half_sector * 0.58) and rxy > 0.36:
                                if 0.86 <= z_rel <= 1.05:
                                    hi_z[i].append(z_rel)
                                if 0.72 <= z_rel <= 0.86:
                                    br_r[i].append(rxy)
                                    br_z[i].append(z_rel)
                                    usable_obs[i].add((fi, mi, vi))
                                if 0.46 <= z_rel <= 0.64:
                                    lo_r[i].append(rxy)
                                    lo_z[i].append(z_rel)
                                if 0.38 <= z_rel <= 0.70:
                                    lo_pts[i].append((rxy, z_rel))
                                if 0.60 <= z_rel <= 0.90:
                                    sp_r[i].append(rxy)
                                    sp_z[i].append(z_rel)
                                    usable_obs[i].add((fi, mi, vi))
                                break
                finally:
                    ev.to_mesh_clear()

        def pct(vals: list[float], q: float, fallback: float) -> float:
            if not vals:
                return fallback
            s = sorted(vals)
            return float(s[min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))])

        g = 9.81
        z_end_rel = -max(0.05, float(pierce_depth_m))
        specs: list[dict] = []
        primary_spots: list = []
        fitted_vr: list[float] = []
        sample_counts: list[int] = []
        fallback_jets: list[int] = []
        fit_warnings: list[str] = []

        for i in range(n_jets):
            ang = math.radians(i * (360.0 / n_jets))
            ca, sa = math.cos(ang), math.sin(ang)
            has_br = len(br_r[i]) >= 10
            has_sp = len(sp_r[i]) > 0
            all_cands = [pt for f_list in sec_pts[i] for pt in f_list if 0.66 <= pt[2] <= 0.94]
            if has_br:
                r_break = pct(br_r[i], 0.50, 0.56)
                z_break = pct(br_z[i], 0.50, 0.79)
            else:
                r_break = pct(sp_r[i], 0.50, 0.56)
                z_break = pct(sp_z[i], 0.50, 0.76)
            used_fallback = (not has_br) and (not has_sp) and (not all_cands)
            sample_counts.append(len(usable_obs[i]))
            if used_fallback:
                fallback_jets.append(i)

            if all_cands:
                cand_rs = sorted(math.hypot(pt[0], pt[1]) for pt in all_cands)
                med_r = cand_rs[len(cand_rs) // 2]
                outer_cands = [pt for pt in all_cands if math.hypot(pt[0], pt[1]) >= max(float(outer_snap_r_min_m), med_r)]
                if outer_cands:
                    all_cands = outer_cands
                sample_cands = all_cands[::max(1, len(all_cands) // 160)]
                frame_refs = [f_list[::max(1, len(f_list) // 400)] if f_list else [] for f_list in sec_pts[i]]
                best_pt, best_score = None, 1e9
                for cx, cy, cz in sample_cands:
                    dists = []
                    for ref_pts in frame_refs:
                        if not ref_pts:
                            dists.append(9.0)
                            continue
                        dists.append(math.sqrt(min((px - cx) ** 2 + (py - cy) ** 2 + (pz - cz) ** 2 for px, py, pz in ref_pts)))
                    dists.sort()
                    score = dists[len(dists) // 2] + 0.05 * abs(cz - 0.80)
                    if score < best_score:
                        best_score = score
                        best_pt = (cx, cy, cz)
                if best_pt is not None:
                    r_break = math.hypot(best_pt[0], best_pt[1])
                    z_break = best_pt[2]
                    if r_break > 1e-4:
                        ca = best_pt[0] / r_break
                        sa = best_pt[1] / r_break

            z_peak = max(z_break + 0.08, pct(hi_z[i], 0.90, z_break + 0.25))
            outer_lo = [(r, z) for r, z in lo_pts[i] if r >= r_break + 0.02 and z <= z_break - 0.08]
            if len(outer_lo) >= 6:
                r_lo = pct([r for r, _ in outer_lo], 0.65, r_break + 0.14)
                z_lo = pct([z for _, z in outer_lo], 0.50, z_break - 0.22)
            else:
                r_lo = pct(lo_r[i], 0.50, r_break + 0.12)
                z_lo = pct(lo_z[i], 0.50, 0.55)

            vz_break = -math.sqrt(max(0.6, 2.0 * g * max(0.05, z_peak - z_break)))
            dz_lo = max(0.05, z_break - z_lo)
            vz_lo = -math.sqrt(vz_break * vz_break + 2.0 * g * dz_lo)
            t_between = max(0.06, (vz_break - vz_lo) / g)
            vr = max(float(vr_min_m_s), min(max(float(vr_min_m_s), float(vr_max_m_s)), (r_lo - r_break) / t_between))
            fitted_vr.append(round(vr, 4))

            t_hit_zero = (-abs(vz_break) + math.sqrt(vz_break * vz_break + 2.0 * g * max(0.0, z_break))) / g
            r_land = r_break + vr * t_hit_zero
            primary_spots.append(imp_mod.ImpactSpot(x=ox + r_land * ca, y=oy + r_land * sa, weight=1.0))

            t_fall = (-abs(vz_break) + math.sqrt(vz_break * vz_break + 2.0 * g * max(0.0, z_break - z_end_rel))) / g
            dt_guard = 0.05 * t_fall
            z0_world = wz + z_break - vz_break * dt_guard + 0.5 * g * dt_guard * dt_guard
            r0 = max(0.35, r_break - vr * dt_guard)
            vz0 = vz_break + g * dt_guard
            t_total = t_fall + dt_guard
            specs.append(
                {
                    "ox": ox,
                    "oy": oy,
                    "r0": r0,
                    "vr": vr,
                    "z0": z0_world,
                    "vz0": vz0,
                    "t_total": t_total,
                    "ca": ca,
                    "sa": sa,
                    "u_start": 0.0,
                    "count": max(1, int(droplets_per_jet)),
                }
            )

        secondary_spots = imp_mod.cluster_secondary_landing_spots(
            low_strand_xy,
            primary_spots,
            origin_xy=(ox, oy),
            min_cluster_pts=int(secondary_min_pts),
            max_spots=int(secondary_max_spots),
            weight=float(secondary_weight),
        )

        spray_mat = _fr._make_droplet_mat("HoY_PhysikaDropletMat", froth_mix=0.06, roughness=0.01)
        safe_tag = owner_key.replace(":", "_")
        drop_ob = _build_persistent_breakup_droplets(
            scene,
            specs,
            spray_mat,
            obj_name=f"HoY_PhysikaBreakupDroplets_{safe_tag}",
            rig_kind="physika_breakup",
            owner_key=owner_key,
            owner_obj=water_obj,
            owner_uid=owner_uid,
            water_z=wz,
            underwater_cutoff_m=underwater_cutoff_m,
            seed=seed,
            spread_amp=droplet_spread_m,
            base_spread=droplet_base_spread_m,
            u_start_jitter=u_start_jitter,
            r_early_start=droplet_radius_start,
            r_early_peak=droplet_radius_peak,
            r_late_end=droplet_radius_end,
            bead_boost_val=0.20,
        )
    except Exception:
        _rollback_mods()
        raise
    finally:
        scene.frame_set(saved_frame)

    # All fitting + droplet build succeeded; remove superseded old droplet objects & node groups,
    # then restore canonical droplet object name so rebuilds do not alternate .001 suffixes.
    for obj in list(bpy.data.objects):
        if obj is drop_ob:
            continue
        if obj.get(_fr.KEY_MANAGED_RIG_KIND) == "physika_breakup" and str(obj.get(_fr.KEY_MANAGED_OWNER, "")) == str(owner_key):
            c_me: list = []
            c_ng: list = []
            _fr._delete_obj_and_cleanup(obj, c_me, c_ng)
            _fr._purge_zero_user_data(c_me, c_ng)
    canon_drop_name = f"HoY_PhysikaBreakupDroplets_{safe_tag}"
    if drop_ob.name != canon_drop_name and canon_drop_name not in bpy.data.objects:
        drop_ob.name = canon_drop_name
    for prev_ng, _prev_idx, _prev_eth, _prev_uid in saved_mods.values():
        if prev_ng is not None:
            try:
                if prev_ng.get(_fr.KEY_MANAGED_NG) and prev_ng.users == 0:
                    bpy.data.node_groups.remove(prev_ng)
            except ReferenceError as exc:
                _log.debug("Cleanup skipped already-freed Blender datablock: %s", exc)
    if fallback_jets:
        fit_warnings.append(
            f"Physika fit found zero samples for {len(fallback_jets)}/{n_jets} jet(s) "
            f"(indices {fallback_jets}); fell back to default fountain window (~1.15 m peak / ~1 m radius). "
            "Verify cache frames, origin XY, and fluid scale."
        )
    return {
        "droplets_object": drop_ob,
        "primary_spots": primary_spots,
        "secondary_spots": secondary_spots,
        "all_spots": list(primary_spots) + list(secondary_spots),
        "fitted_vr_m_s": fitted_vr,
        "sample_counts": sample_counts,
        "fallback_jets": fallback_jets,
        "warnings": fit_warnings,
        "water_z": wz,
    }


def remove_physika_breakup_rig(liquid_objs: Sequence | None = None, owner_key: str | None = None) -> int:
    """Remove positively owned HoY_GN_PhysikaBreakup modifiers and managed droplet objects."""
    removed = _fr._remove_managed_objects("physika_breakup", owner_key=owner_key)
    targets = liquid_objs if liquid_objs is not None else bpy.data.objects
    for obj in list(targets):
        if obj is None or getattr(obj, "type", None) != "MESH":
            continue
        mod = _fr._find_managed_physika_breakup(obj)
        if mod is not None:
            ng = mod.node_group
            obj.modifiers.remove(mod)
            removed += 1
            if ng is not None and ng.get(_fr.KEY_MANAGED_NG) and ng.users == 0:
                bpy.data.node_groups.remove(ng)
            if _fr.KEY_PHYS_BREAKUP_UID in obj:
                del obj[_fr.KEY_PHYS_BREAKUP_UID]
        elif _fr.KEY_PHYS_BREAKUP_UID in obj and not any(_fr._is_managed_physika_mod(m) for m in obj.modifiers):
            del obj[_fr.KEY_PHYS_BREAKUP_UID]
    return removed
