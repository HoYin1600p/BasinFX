"""Physika 3D liquid surface breakup GN and ballistic droplet fitting adapter."""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence

import bpy

from . import _core_bridge
from ._fountain_common import (
    KEY_CORE_GROUP_KIND,
    KEY_MANAGED_NG,
    KEY_MANAGED_OWNER,
    KEY_MANAGED_RIG_KIND,
    KEY_PHYS_BREAKUP_MOD,
    KEY_PHYS_BREAKUP_UID,
    _delete_obj_and_cleanup,
    _find_input_socket_id,
    _find_managed_physika_breakup,
    _find_or_recover_managed_physika_breakup,
    _GNBuilder,
    _is_managed_physika_mod,
    _is_obj_live,
    _make_droplet_mat,
    _purge_zero_user_data,
    _remove_managed_objects,
    _resolve_water_uid,
    _safe_remove_unused_ng,
    _set_gn_mod_input,
)
from ._fountain_sampling import _stable_water_surface_z
from ._fountain_streams import _build_persistent_breakup_droplets

_log = logging.getLogger(__name__)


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
    ng[KEY_MANAGED_NG] = True
    ng[KEY_CORE_GROUP_KIND] = "physika_breakup"
    try:
        ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        ng.interface.new_socket("Erode Threshold", in_out="INPUT", socket_type="NodeSocketFloat").default_value = float(erode_threshold)
        ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

        gb = _GNBuilder(ng)
        n, lk, mop, mr = gb.n, gb.lk, gb.mop, gb.mr
        src = n("NodeGroupInput")
        dst = n("NodeGroupOutput")
        sec = n("GeometryNodeInputSceneTime").outputs["Seconds"]

        inv_mat, wpos, sep = gb.world_pos_nodes()
        dx = mop("SUBTRACT", sep.outputs["X"], float(origin_xy[0]))
        dy = mop("SUBTRACT", sep.outputs["Y"], float(origin_xy[1]))
        rxy = mop("SQRT", mop("ADD", mop("MULTIPLY", dx, dx), mop("MULTIPLY", dy, dy)))
        z_rel = mop("SUBTRACT", sep.outputs["Z"], float(water_z))

        mr_r = mr(rxy, erode_r_min_m, max(float(erode_r_min_m) + 0.01, float(erode_r_max_m)), 0.0, 1.0, clamp=True)
        mr_z = mr(z_rel, erode_z_top_m, min(float(erode_z_top_m) - 0.01, float(erode_z_bot_m)), 0.0, 1.0, clamp=True)
        bt = mop("MULTIPLY", mr_r, mr_z)

        inv_r = mop("DIVIDE", 1.15, mop("MAXIMUM", rxy, 0.05))
        vz_res = mr(rxy, 0.15, 0.85, 4.2, -4.4, clamp=True)
        vel_w = n("ShaderNodeCombineXYZ")
        lk(mop("MULTIPLY", dx, inv_r), vel_w.inputs["X"])
        lk(mop("MULTIPLY", dy, inv_r), vel_w.inputs["Y"])
        lk(vz_res, vel_w.inputs["Z"])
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
        lk(mop("MULTIPLY", sec, 2.6), t_off.inputs["Z"])
        n_pos = n("ShaderNodeVectorMath")
        n_pos.operation = "ADD"
        lk(wpos.outputs["Vector"], n_pos.inputs[0])
        lk(t_off.outputs["Vector"], n_pos.inputs[1])
        noise = n("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = float(erode_noise_scale)
        noise.inputs["Detail"].default_value = 5.0
        lk(n_pos.outputs["Vector"], noise.inputs["Vector"])

        del_sel = mop("LESS_THAN", noise.outputs["Fac"], mop("MULTIPLY", bt, src.outputs["Erode Threshold"]))
        del_geo = n("GeometryNodeDeleteGeometry")
        del_geo.domain = "FACE"
        lk(store_vel.outputs["Geometry"], del_geo.inputs["Geometry"])
        lk(del_sel, del_geo.inputs["Selection"])
        lk(del_geo.outputs["Geometry"], dst.inputs["Geometry"])
    except Exception:
        if ng.users == 0:
            bpy.data.node_groups.remove(ng)
        raise

    mod = _find_or_recover_managed_physika_breakup(obj)
    old_ng = mod.node_group if mod is not None else None
    if mod is None:
        mod = obj.modifiers.new(KEY_PHYS_BREAKUP_MOD, type="NODES")
    mod.node_group = ng
    obj[KEY_PHYS_BREAKUP_UID] = int(mod.persistent_uid)
    if delete_old_ng and old_ng is not None and old_ng is not ng:
        _safe_remove_unused_ng(old_ng)
    return mod


def _snapshot_physika_mod(obj) -> tuple:
    old_mod = _find_or_recover_managed_physika_breakup(obj)
    prev_uid = obj.get(KEY_PHYS_BREAKUP_UID, None)
    if old_mod is None:
        return (None, -1, None, prev_uid)
    prev_eth = None
    eth_sock = _find_input_socket_id(old_mod.node_group, "Erode Threshold")
    if eth_sock is not None:
        inp_obj = getattr(getattr(getattr(old_mod, "properties", None), "inputs", None), eth_sock, None)
        if inp_obj is not None and hasattr(inp_obj, "value"):
            prev_eth = (eth_sock, float(inp_obj.value))
    return (old_mod.node_group, obj.modifiers.find(old_mod.name), prev_eth, prev_uid)


def _rollback_physika_mods(drop_ob, new_mods: list[tuple[object, object]], saved_mods: dict) -> None:
    if drop_ob is not None and _is_obj_live(drop_ob):
        c_me: list = []
        c_ng: list = []
        _delete_obj_and_cleanup(drop_ob, c_me, c_ng)
        _purge_zero_user_data(c_me, c_ng)
    for o, new_ng in new_mods:
        prev_ng, prev_idx, prev_eth, prev_uid = saved_mods[o]
        cur = _find_managed_physika_breakup(o)
        if cur is not None:
            if prev_ng is not None:
                cur.node_group = prev_ng
                if prev_eth is not None:
                    _set_gn_mod_input(cur, prev_eth[0], prev_eth[1])
                if prev_idx >= 0:
                    o.modifiers.move(o.modifiers.find(cur.name), prev_idx)
            else:
                o.modifiers.remove(cur)
        if prev_uid is not None:
            o[KEY_PHYS_BREAKUP_UID] = prev_uid
        elif KEY_PHYS_BREAKUP_UID in o:
            del o[KEY_PHYS_BREAKUP_UID]
        if new_ng is not None and new_ng is not prev_ng:
            _safe_remove_unused_ng(new_ng)


def _bucket_vertex_into_jets(
    fi: int,
    mi: int,
    vi: int,
    dx_v: float,
    dy_v: float,
    z_rel: float,
    rxy: float,
    n_jets: int,
    half_sector: float,
    buckets: dict[str, list],
) -> None:
    deg = (math.degrees(math.atan2(dy_v, dx_v)) + 360.0) % 360.0
    wide_ang = min(18.0, half_sector * 0.72)
    narrow_ang = min(14.0, half_sector * 0.58)
    for i in range(n_jets):
        target = i * (360.0 / n_jets)
        diff = abs(((deg - target + 180.0) % 360.0) - 180.0)
        if diff <= wide_ang and 0.62 <= z_rel <= 0.98:
            buckets["sec_pts"][i][fi].append((dx_v, dy_v, z_rel))
            if 0.66 <= z_rel <= 0.94:
                buckets["usable_obs"][i].add((fi, mi, vi))
        if diff <= narrow_ang and rxy > 0.36:
            if 0.86 <= z_rel <= 1.05:
                buckets["hi_z"][i].append(z_rel)
            if 0.72 <= z_rel <= 0.86:
                buckets["br_r"][i].append(rxy)
                buckets["br_z"][i].append(z_rel)
                buckets["usable_obs"][i].add((fi, mi, vi))
            if 0.46 <= z_rel <= 0.64:
                buckets["lo_r"][i].append(rxy)
                buckets["lo_z"][i].append(z_rel)
            if 0.38 <= z_rel <= 0.70:
                buckets["lo_pts"][i].append((rxy, z_rel))
            if 0.60 <= z_rel <= 0.90:
                buckets["sp_r"][i].append(rxy)
                buckets["sp_z"][i].append(z_rel)
                buckets["usable_obs"][i].add((fi, mi, vi))
            break


def _sample_physika_jets(
    scene: bpy.types.Scene,
    meshes: list,
    frames: tuple[int, ...],
    ox: float,
    oy: float,
    wz: float,
    n_jets: int,
) -> tuple[dict[str, list], list[tuple[float, float]]]:
    buckets: dict[str, list] = {
        "hi_z": [[] for _ in range(n_jets)],
        "br_r": [[] for _ in range(n_jets)],
        "br_z": [[] for _ in range(n_jets)],
        "lo_r": [[] for _ in range(n_jets)],
        "lo_z": [[] for _ in range(n_jets)],
        "lo_pts": [[] for _ in range(n_jets)],
        "sp_r": [[] for _ in range(n_jets)],
        "sp_z": [[] for _ in range(n_jets)],
        "sec_pts": [[[] for _ in range(len(frames))] for _ in range(n_jets)],
        "usable_obs": [set() for _ in range(n_jets)],
    }
    low_strand_xy: list[tuple[float, float]] = []
    half_sector = 180.0 / n_jets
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
                    if rxy > 0.34 and z_rel >= 0.38:
                        _bucket_vertex_into_jets(fi, mi, vi, dx_v, dy_v, z_rel, rxy, n_jets, half_sector, buckets)
            finally:
                ev.to_mesh_clear()
    return buckets, low_strand_xy


def _pct(vals: list[float], q: float, fallback: float) -> float:
    if not vals:
        return fallback
    s = sorted(vals)
    return float(s[min(len(s) - 1, max(0, round(q * (len(s) - 1))))])


def _select_best_breakup_point(
    all_cands: list[tuple[float, float, float]],
    frame_lists: list[list[tuple[float, float, float]]],
    outer_snap_r_min_m: float,
) -> tuple[float, float, float] | None:
    cand_rs = sorted(math.hypot(pt[0], pt[1]) for pt in all_cands)
    med_r = cand_rs[len(cand_rs) // 2]
    outer_cands = [pt for pt in all_cands if math.hypot(pt[0], pt[1]) >= max(float(outer_snap_r_min_m), med_r)]
    if outer_cands:
        all_cands = outer_cands
    sample_cands = all_cands[::max(1, len(all_cands) // 160)]
    frame_refs = [f_list[::max(1, len(f_list) // 400)] if f_list else [] for f_list in frame_lists]
    best_pt, best_score = None, 1e9
    for cx, cy, cz in sample_cands:
        dists = [
            9.0
            if not ref_pts
            else math.sqrt(min((px - cx) ** 2 + (py - cy) ** 2 + (pz - cz) ** 2 for px, py, pz in ref_pts))
            for ref_pts in frame_refs
        ]
        dists.sort()
        score = dists[len(dists) // 2] + 0.05 * abs(cz - 0.80)
        if score < best_score:
            best_score = score
            best_pt = (cx, cy, cz)
    return best_pt


def _fit_single_jet(
    imp_mod,
    i: int,
    n_jets: int,
    buckets: dict[str, list],
    ox: float,
    oy: float,
    wz: float,
    *,
    outer_snap_r_min_m: float,
    vr_min_m_s: float,
    vr_max_m_s: float,
    droplets_per_jet: int,
    z_end_rel: float,
):
    g = 9.81
    ang = math.radians(i * (360.0 / n_jets))
    ca, sa = math.cos(ang), math.sin(ang)
    has_br = len(buckets["br_r"][i]) >= 10
    has_sp = len(buckets["sp_r"][i]) > 0
    all_cands = [pt for f_list in buckets["sec_pts"][i] for pt in f_list if 0.66 <= pt[2] <= 0.94]
    if has_br:
        r_break = _pct(buckets["br_r"][i], 0.50, 0.56)
        z_break = _pct(buckets["br_z"][i], 0.50, 0.79)
    else:
        r_break = _pct(buckets["sp_r"][i], 0.50, 0.56)
        z_break = _pct(buckets["sp_z"][i], 0.50, 0.76)
    used_fallback = (not has_br) and (not has_sp) and (not all_cands)

    if all_cands:
        best_pt = _select_best_breakup_point(all_cands, buckets["sec_pts"][i], outer_snap_r_min_m)
        if best_pt is not None:
            r_break = math.hypot(best_pt[0], best_pt[1])
            z_break = best_pt[2]
            if r_break > 1e-4:
                ca = best_pt[0] / r_break
                sa = best_pt[1] / r_break

    z_peak = max(z_break + 0.08, _pct(buckets["hi_z"][i], 0.90, z_break + 0.25))
    outer_lo = [(r, z) for r, z in buckets["lo_pts"][i] if r >= r_break + 0.02 and z <= z_break - 0.08]
    if len(outer_lo) >= 6:
        r_lo = _pct([r for r, _ in outer_lo], 0.65, r_break + 0.14)
        z_lo = _pct([z for _, z in outer_lo], 0.50, z_break - 0.22)
    else:
        r_lo = _pct(buckets["lo_r"][i], 0.50, r_break + 0.12)
        z_lo = _pct(buckets["lo_z"][i], 0.50, 0.55)

    vz_break = -math.sqrt(max(0.6, 2.0 * g * max(0.05, z_peak - z_break)))
    dz_lo = max(0.05, z_break - z_lo)
    vz_lo = -math.sqrt(vz_break * vz_break + 2.0 * g * dz_lo)
    t_between = max(0.06, (vz_break - vz_lo) / g)
    vr = max(float(vr_min_m_s), min(max(float(vr_min_m_s), float(vr_max_m_s)), (r_lo - r_break) / t_between))

    t_hit_zero = (-abs(vz_break) + math.sqrt(vz_break * vz_break + 2.0 * g * max(0.0, z_break))) / g
    r_land = r_break + vr * t_hit_zero
    spot = imp_mod.ImpactSpot(x=ox + r_land * ca, y=oy + r_land * sa, weight=1.0)

    t_fall = (-abs(vz_break) + math.sqrt(vz_break * vz_break + 2.0 * g * max(0.0, z_break - z_end_rel))) / g
    dt_guard = 0.05 * t_fall
    spec = {
        "ox": ox,
        "oy": oy,
        "r0": max(0.35, r_break - vr * dt_guard),
        "vr": vr,
        "z0": wz + z_break - vz_break * dt_guard + 0.5 * g * dt_guard * dt_guard,
        "vz0": vz_break + g * dt_guard,
        "t_total": t_fall + dt_guard,
        "ca": ca,
        "sa": sa,
        "u_start": 0.0,
        "count": max(1, int(droplets_per_jet)),
    }
    return spec, spot, round(vr, 4), len(buckets["usable_obs"][i]), used_fallback


def _cleanup_superseded_physika(drop_ob, owner_key: str, safe_tag: str, saved_mods: dict) -> None:
    for obj in list(bpy.data.objects):
        if obj is drop_ob:
            continue
        if obj.get(KEY_MANAGED_RIG_KIND) == "physika_breakup" and str(obj.get(KEY_MANAGED_OWNER, "")) == str(owner_key):
            c_me: list = []
            c_ng: list = []
            _delete_obj_and_cleanup(obj, c_me, c_ng)
            _purge_zero_user_data(c_me, c_ng)
    canon_drop_name = f"HoY_PhysikaBreakupDroplets_{safe_tag}"
    if drop_ob.name != canon_drop_name and canon_drop_name not in bpy.data.objects:
        drop_ob.name = canon_drop_name
    for prev_ng, _prev_idx, _prev_eth, _prev_uid in saved_mods.values():
        _safe_remove_unused_ng(prev_ng)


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
    for o in meshes:
        _find_or_recover_managed_physika_breakup(o)

    wz = _stable_water_surface_z(water_obj) if water_z is None else float(water_z)
    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    n_jets = max(1, int(jet_count))
    frames = tuple(int(f) for f in fit_frames) or (int(scene.frame_current),)
    saved_frame = int(scene.frame_current)
    owner_uid = _resolve_water_uid(water_obj) if water_obj is not None else ""
    if owner_key is None:
        owner_key = f"water:{owner_uid[:8]}" if water_obj is not None else f"scene:{scene.name}"

    saved_mods = {o: _snapshot_physika_mod(o) for o in meshes}
    new_mods: list[tuple[object, object]] = []
    drop_ob = None
    safe_tag = owner_key.replace(":", "_")

    try:
        for o in meshes:
            m = _attach_physika_surface_breakup_gn(
                o, origin_xy=(ox, oy), water_z=wz,
                erode_r_min_m=erode_r_min_m, erode_r_max_m=erode_r_max_m,
                erode_z_top_m=erode_z_top_m, erode_z_bot_m=erode_z_bot_m,
                erode_threshold=erode_threshold, erode_noise_scale=erode_noise_scale,
                delete_old_ng=False,
            )
            new_mods.append((o, m.node_group))

        buckets, low_strand_xy = _sample_physika_jets(scene, meshes, frames, ox, oy, wz, n_jets)
        z_end_rel = -max(0.05, float(pierce_depth_m))
        specs, primary_spots, fitted_vr, sample_counts, fallback_jets = [], [], [], [], []
        for i in range(n_jets):
            spec, spot, vr_r, cnt, used_fb = _fit_single_jet(
                imp_mod, i, n_jets, buckets, ox, oy, wz,
                outer_snap_r_min_m=outer_snap_r_min_m,
                vr_min_m_s=vr_min_m_s, vr_max_m_s=vr_max_m_s,
                droplets_per_jet=droplets_per_jet, z_end_rel=z_end_rel,
            )
            specs.append(spec)
            primary_spots.append(spot)
            fitted_vr.append(vr_r)
            sample_counts.append(cnt)
            if used_fb:
                fallback_jets.append(i)

        secondary_spots = imp_mod.cluster_secondary_landing_spots(
            low_strand_xy, primary_spots, origin_xy=(ox, oy),
            min_cluster_pts=int(secondary_min_pts),
            max_spots=int(secondary_max_spots),
            weight=float(secondary_weight),
        )
        spray_mat = _make_droplet_mat("HoY_PhysikaDropletMat", froth_mix=0.06, roughness=0.01)
        drop_ob = _build_persistent_breakup_droplets(
            scene, specs, spray_mat,
            obj_name=f"HoY_PhysikaBreakupDroplets_{safe_tag}",
            rig_kind="physika_breakup", owner_key=owner_key, owner_obj=water_obj, owner_uid=owner_uid,
            water_z=wz, underwater_cutoff_m=underwater_cutoff_m,
            seed=seed, spread_amp=droplet_spread_m, base_spread=droplet_base_spread_m,
            u_start_jitter=u_start_jitter, r_early_start=droplet_radius_start,
            r_early_peak=droplet_radius_peak, r_late_end=droplet_radius_end, bead_boost_val=0.20,
        )
    except Exception:
        _rollback_physika_mods(drop_ob, new_mods, saved_mods)
        raise
    finally:
        scene.frame_set(saved_frame)

    _cleanup_superseded_physika(drop_ob, owner_key, safe_tag, saved_mods)
    fit_warnings = (
        [
            (
                f"Physika fit found zero samples for {len(fallback_jets)}/{n_jets} jet(s) "
                f"(indices {fallback_jets}); fell back to default fountain window (~1.15 m peak / ~1 m radius). "
                "Verify cache frames, origin XY, and fluid scale."
            )
        ]
        if fallback_jets
        else []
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
    removed = _remove_managed_objects("physika_breakup", owner_key=owner_key)
    targets = liquid_objs if liquid_objs is not None else bpy.data.objects
    for obj in list(targets):
        if obj is None or getattr(obj, "type", None) != "MESH":
            continue
        mod = _find_managed_physika_breakup(obj)
        if mod is not None:
            ng = mod.node_group
            obj.modifiers.remove(mod)
            removed += 1
            _safe_remove_unused_ng(ng)
            if KEY_PHYS_BREAKUP_UID in obj:
                del obj[KEY_PHYS_BREAKUP_UID]
        elif KEY_PHYS_BREAKUP_UID in obj and not any(_is_managed_physika_mod(m) for m in obj.modifiers):
            del obj[KEY_PHYS_BREAKUP_UID]
    return removed
