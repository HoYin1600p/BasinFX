"""Transactional snapshot, Phase 3 Light Linking update, rollback, and commit helpers."""

from __future__ import annotations

import logging

import bpy

from . import _gobo_light as gobo_mod
from . import _light_linking as ll_mod
from . import _rig_ownership as own_mod

_log = logging.getLogger(__name__)
_KEY_MAT_RIG_ID = "hoy_water_rig_id"


def _snap_obj_state(ob) -> dict | None:
    if ob is None:
        return None
    slots = [(i, str(s.link), s.material) for i, s in enumerate(getattr(ob, "material_slots", ()))]
    data = getattr(ob, "data", None)
    data_mats = list(data.materials) if (data is not None and hasattr(data, "materials")) else None
    idprops = {k: gobo_mod._copy_idprop_value(ob[k]) for k in list(ob.keys()) if str(k).startswith("hoy_water_")}
    return {"obj": ob, "slots": slots, "data": data, "data_mats": data_mats, "idprops": idprops}


def _restore_slot_entry(ob, si: int, slink: str, smat, idprops: dict) -> None:
    slot = ob.material_slots[si]
    if smat is not None and not own_mod._is_valid_datablock(smat):
        fallback = None
        for mk, ik in (
            (own_mod.KEY_FLOOR_ORIG_MAT, own_mod.KEY_FLOOR_ORIG_SLOT_IDX),
            (own_mod.KEY_WATER_ORIG_MAT, own_mod.KEY_WATER_SLOT_IDX),
        ):
            if si == int(idprops.get(ik, -1)):
                cand = idprops.get(mk)
                if cand is not None and own_mod._is_valid_datablock(cand):
                    fallback = cand
                    break
        smat = fallback
    if slink == "DATA":
        if slot.link == "OBJECT":
            slot.material = None
        slot.link = "DATA"
        if getattr(ob.data, "users", 1) == 1:
            slot.material = smat
        else:
            data_mat = ob.data.materials[si] if si < len(ob.data.materials) else None
            if data_mat is not smat:
                slot.link = "OBJECT"
                slot.material = smat
    else:
        slot.link = slink
        slot.material = smat


def _restore_obj_state(snap: dict | None) -> None:
    if snap is None:
        return
    ob = snap["obj"]
    try:
        if snap["data"] is not None and getattr(ob, "data", None) is not snap["data"]:
            ob.data = snap["data"]
        if (
            snap["data_mats"] is not None
            and snap["data"] is not None
            and getattr(snap["data"], "users", 1) == 1
        ):
            while len(snap["data"].materials) > len(snap["data_mats"]):
                snap["data"].materials.pop()
            while len(snap["data"].materials) < len(snap["data_mats"]):
                snap["data"].materials.append(None)
            for di, dm in enumerate(snap["data_mats"]):
                if di < len(snap["data"].materials) and (dm is None or own_mod._is_valid_datablock(dm)):
                    snap["data"].materials[di] = dm
        cur_data = getattr(ob, "data", None)
        if (
            cur_data is not None
            and hasattr(cur_data, "materials")
            and getattr(cur_data, "users", 1) == 1
        ):
            while len(ob.material_slots) < len(snap["slots"]):
                cur_data.materials.append(None)
        for si, slink, smat in snap["slots"]:
            if si < len(ob.material_slots):
                _restore_slot_entry(ob, si, slink, smat, snap["idprops"])
        for k in [k for k in list(ob.keys()) if str(k).startswith("hoy_water_")]:
            if k not in snap["idprops"]:
                del ob[k]
        for k, v in snap["idprops"].items():
            try:
                ob[k] = gobo_mod._copy_idprop_value(v)
            except Exception as exc:  # noqa: BLE001
                _log.debug("Failed restoring IDProp '%s' on '%s': %s", k, ob.name, exc)
    except Exception as exc:  # noqa: BLE001
        _log.debug("Failed restoring object state snapshot: %s", exc)


def _snapshot_phase3_ll(ls_mod, tx: dict, prev_sun, sun_obj, prev_floor, floor_obj, deferred_floor_releases: list) -> None:
    tx_sun_ll_snaps = tx["sun_ll_snaps"]
    tx_floor_ll_snaps = tx["floor_ll_snaps"]

    def _snap_sun(s_obj) -> None:
        if s_obj is None or id(s_obj) in tx_sun_ll_snaps:
            return
        snap_s = ls_mod._snapshot_sun_ll(s_obj)
        if snap_s is not None:
            tx_sun_ll_snaps[id(s_obj)] = snap_s

    def _snap_floor_ll(f_obj) -> None:
        if f_obj is None or any(f_obj is prev_f for prev_f, _ in tx_floor_ll_snaps):
            return
        tx_floor_ll_snaps.append((f_obj, {k: f_obj[k] for k in own_mod._FLOOR_LL_KEYS if k in f_obj}))

    _snap_sun(prev_sun)
    _snap_sun(sun_obj)
    _snap_floor_ll(prev_floor)
    _snap_floor_ll(floor_obj)
    for df_obj, df_sun in deferred_floor_releases:
        _snap_sun(df_sun)
        _snap_floor_ll(df_obj)


def _release_same_sun_deferred_floor(df_obj, df_sun, water_obj, rig_id: str, warnings: list[str]) -> None:
    managed_col = own_mod._get_prop(df_sun, ll_mod.KEY_SUN_MANAGED_LL_COL)
    rec_sun = own_mod._get_prop(df_obj, own_mod.KEY_FLOOR_SUN_OBJ)
    prev_state = own_mod._get_prop(df_obj, own_mod.KEY_FLOOR_SUN_PREV_STATE)
    rec_owner = own_mod._get_prop(df_obj, own_mod.KEY_FLOOR_LL_OWNER_OBJ)
    rec_rig = own_mod._get_prop(df_obj, own_mod.KEY_FLOOR_LL_RIG_ID)
    if not (
        managed_col is not None
        and rec_sun is df_sun
        and prev_state is not None
        and rec_owner in (None, water_obj)
        and (rec_rig is None or str(rec_rig) == str(rig_id))
    ):
        return
    cur_state = ll_mod._get_obj_link_state(managed_col, df_obj)
    if cur_state == ll_mod._STATE_EXCLUDE:
        ll_mod._set_obj_link_state(managed_col, df_obj, str(prev_state))
    elif cur_state != str(prev_state):
        warnings.append(
            f"Preserved manual Light Linking edit for '{df_obj.name}' on sun '{df_sun.name}'."
        )
    own_mod._del_keys(df_obj, own_mod._FLOOR_LL_KEYS)


def _update_phase3_sun_ll(
    ls_mod,
    tx: dict,
    *,
    effective_mode: str,
    water_obj,
    gobo_obj,
    floor_obj,
    prev_floor,
    prev_gobo,
    prev_sun,
    sun_obj,
    rig_id: str,
    warnings: list[str],
) -> None:
    deferred_floor_releases = tx["deferred_floor_releases"]
    _snapshot_phase3_ll(ls_mod, tx, prev_sun, sun_obj, prev_floor, floor_obj, deferred_floor_releases)

    released_pairs: set[tuple[int, int]] = set()

    def _release_once(s_obj, f_obj=None, excl_gobo=None) -> None:
        if s_obj is None:
            return
        pair_key = (id(s_obj), id(f_obj) if f_obj is not None else 0)
        if pair_key in released_pairs:
            return
        released_pairs.add(pair_key)
        warnings.extend(
            ll_mod.release_sun_floor_exclusion(
                s_obj,
                floor_obj=f_obj,
                owner_obj=water_obj,
                rig_id=rig_id,
                exclude_gobo=excl_gobo,
            )
        )

    if effective_mode in ("LIGHT_GOBO", "GOBO_PLUS_ABSORPTION"):
        old_floor_arg = prev_floor if prev_floor is not floor_obj else None
        warnings.extend(
            ls_mod.reassign_rig_sun(
                water_obj,
                gobo_obj,
                floor_obj,
                rig_id,
                sun_obj,
                old_sun_obj=(prev_sun if prev_sun is not sun_obj else None),
                old_floor_obj=old_floor_arg,
            )
        )
        if prev_sun is not None and not ls_mod._is_same_id(prev_sun, sun_obj):
            if old_floor_arg is not None:
                released_pairs.add((id(prev_sun), id(old_floor_arg)))
            if floor_obj is not None:
                released_pairs.add((id(prev_sun), id(floor_obj)))
        for df_obj, df_sun in deferred_floor_releases:
            if df_obj is None or df_obj is floor_obj or df_sun is None:
                continue
            if df_sun is sun_obj:
                pair_key = (id(df_sun), id(df_obj))
                if pair_key in released_pairs:
                    continue
                released_pairs.add(pair_key)
                _release_same_sun_deferred_floor(df_obj, df_sun, water_obj, rig_id, warnings)
            else:
                _release_once(df_sun, df_obj, None)
    else:
        for df_obj, df_sun in deferred_floor_releases:
            _release_once(df_sun, df_obj, prev_gobo)
        if prev_sun is not None:
            _release_once(prev_sun, prev_floor, prev_gobo)


def _rollback_apply_rig(tx: dict, cs_mod, scene, water_obj, prev_gobo, rig_id: str) -> None:
    cs_mod.rollback_receiver_splice_journal(
        tx["splice_journal"], rig_id=rig_id, owner_obj=water_obj
    )
    if tx["sun_ll_snaps"]:
        from . import _lighting_sync as ls_rb

        for sun_snap in tx["sun_ll_snaps"].values():
            ls_rb._restore_sun_ll(sun_snap)
    for f_ob, had_floor_ll in tx["floor_ll_snaps"]:
        if own_mod._is_valid_datablock(f_ob):
            for k in own_mod._FLOOR_LL_KEYS:
                if k in had_floor_ll:
                    f_ob[k] = had_floor_ll[k]
                elif k in f_ob:
                    del f_ob[k]
    _restore_obj_state(tx["water_snap"])
    _restore_obj_state(tx["floor_snap"])
    _restore_obj_state(tx["prev_floor_snap"])
    if tx["gobo_snap"] is not None and prev_gobo is not None and own_mod._is_valid_datablock(prev_gobo):
        gobo_mod._restore_gobo_state(prev_gobo, tx["gobo_snap"], scene)
    for r_snap in tx["prev_recv_snaps"]:
        _restore_obj_state(r_snap)
    for prev_mat, prev_ng in tx["prev_spliced_mat_state"]:
        try:
            if own_mod._is_valid_datablock(prev_mat) and own_mod._is_valid_datablock(prev_ng):
                cs_mod.splice_caustics_into_material(
                    prev_mat, prev_ng, rig_id=rig_id, owner_obj=water_obj
                )
        except Exception as exc:  # noqa: BLE001
            _log.debug("Failed restoring spliced material during rig rollback: %s", exc)
    for ob in list(bpy.data.objects):
        if ob not in tx["objs_before"] and ob.get(own_mod.KEY_GOBO_RIG_ID) == rig_id:
            own_mod._remove_obj_and_light(ob)
    for ld in list(bpy.data.lights):
        if ld not in tx["lights_before"] and ld.get(_KEY_MAT_RIG_ID) == rig_id:
            try:
                if ld.users == 0:
                    bpy.data.lights.remove(ld)
            except ReferenceError as exc:
                _log.debug("Light already removed during rig rollback: %s", exc)
    for mat in list(bpy.data.materials):
        if mat not in tx["mats_before"] and bool(mat.get(own_mod.KEY_MAT_MANAGED)):
            try:
                if mat.users == 0:
                    bpy.data.materials.remove(mat)
            except ReferenceError as exc:
                _log.debug("Material already removed during rig rollback: %s", exc)
    for ng in list(bpy.data.node_groups):
        if ng not in tx["ngs_before"]:
            own_mod._remove_ng_if_unused(ng)


def _commit_apply_rig(tx: dict, gobo_obj, water_mat, rig_id: str, splice_into_existing_water: bool) -> None:
    for g_old in tx["gobos_to_remove"]:
        own_mod._remove_obj_and_light(g_old)
    cur_gobo_data = getattr(gobo_obj, "data", None) if gobo_obj is not None else None
    for old_ld, old_rid in tx["old_gobo_data_to_remove"]:
        if old_ld is not None and old_ld is not cur_gobo_data and old_ld.get(_KEY_MAT_RIG_ID) == old_rid:
            try:
                if old_ld.users == 0:
                    bpy.data.lights.remove(old_ld)
            except ReferenceError as exc:
                _log.debug("Old gobo light data already removed on commit: %s", exc)
    old_water_splice_mat = tx["old_water_splice_mat"]
    if old_water_splice_mat is not None and old_water_splice_mat is not water_mat:
        try:
            if old_water_splice_mat.users == 0:
                bpy.data.materials.remove(old_water_splice_mat)
                canon_w = f"HoY_WaterSplice_{rig_id[:8]}"
                if splice_into_existing_water and water_mat.name != canon_w and bpy.data.materials.get(canon_w) is None:
                    water_mat.name = canon_w
        except ReferenceError as exc:
            _log.debug("Old water splice material already removed on commit: %s", exc)
    for mat in tx["prev_freed_floor_mats"]:
        own_mod._remove_mat_if_unused(mat)
    for mat in tx["prev_freed_recv"]:
        try:
            if bool(mat.get(own_mod.KEY_MAT_MANAGED)) and mat.users == 0:
                bpy.data.materials.remove(mat)
        except ReferenceError as exc:
            _log.debug("Freed receiver material already removed on commit: %s", exc)
    for new_ng, canon_name, old_ng in tx["staged_splice_ngs"]:
        if old_ng is not None and old_ng is not new_ng:
            own_mod._remove_ng_if_unused(old_ng)
        try:
            if own_mod._is_valid_datablock(new_ng) and bpy.data.node_groups.get(canon_name) is None:
                new_ng.name = canon_name
        except ReferenceError as exc:
            _log.debug("Staged splice node group already removed on commit: %s", exc)
    for ng in list(bpy.data.node_groups):
        own_mod._remove_ng_if_unused(ng)
