"""Orphan detection, reconciliation, and explicit rig detachment helpers."""

from __future__ import annotations

import logging

import bpy

from . import _rig_ownership as own_mod

_log = logging.getLogger(__name__)


def _track_sun_floor(affected_suns: list, sun_retiring_floors: dict, sun_obj, floor_obj=None) -> None:
    if sun_obj is None:
        return
    if sun_obj not in affected_suns:
        affected_suns.append(sun_obj)
    bucket = sun_retiring_floors.setdefault(sun_obj, [])
    if floor_obj is not None and floor_obj not in bucket:
        bucket.append(floor_obj)


def _has_orphaned_obj_refs(obj) -> bool:
    if own_mod._get_prop(obj, own_mod.KEY_FLOOR_RIG_ID) and not own_mod.is_obj_live(
        own_mod._get_prop(obj, own_mod.KEY_FLOOR_OWNER_OBJ)
    ):
        return True
    if any(k in obj for k in own_mod._FLOOR_LL_KEYS) and not own_mod.is_obj_live(
        own_mod._get_prop(obj, own_mod.KEY_FLOOR_LL_OWNER_OBJ)
    ):
        return True
    if own_mod._get_prop(obj, own_mod.KEY_GOBO_RIG_ID) and not own_mod.is_obj_live(
        own_mod._get_prop(obj, own_mod.KEY_GOBO_OWNER_OBJ)
    ):
        return True
    if own_mod._sun_has_managed_ll(obj) and (
        not own_mod.ll_mod._has_active_gobo_for_sun(obj)
        or own_mod.ll_mod.find_unbacked_sun_floors(obj)
    ):
        return True
    rec_cnt = int(own_mod._get_prop(obj, own_mod.KEY_RECV_SLOT_COUNT, 0) or 0)
    if rec_cnt > 0:
        return any(
            not own_mod.is_obj_live(own_mod._get_prop(obj, f"hoy_water_recv_s{ri}_owner_obj"))
            for ri in range(rec_cnt)
        )
    return own_mod.KEY_RECV_RIG_ID in obj and not own_mod.is_obj_live(
        own_mod._get_prop(obj, own_mod.KEY_RECV_OWNER_OBJ)
    )


def _has_orphaned_mat_or_ng() -> bool:
    for mat in bpy.data.materials:
        if own_mod._get_prop(mat, own_mod.KEY_MAT_SPLICE_RIG_ID) and not own_mod.is_obj_live(
            own_mod._get_prop(mat, own_mod.KEY_MAT_SPLICE_OWNER)
        ):
            return True
        if (
            bool(own_mod._get_prop(mat, own_mod.KEY_MAT_ISOLATED_COPY))
            and bool(own_mod._get_prop(mat, own_mod.KEY_MAT_MANAGED))
            and getattr(mat, "users", 1) == 0
        ):
            return True
    for ng in bpy.data.node_groups:
        if (
            bool(own_mod._get_prop(ng, "hoy_water_managed_ng"))
            and own_mod._get_prop(ng, "hoy_water_group_kind") == "caustic_splice"
            and getattr(ng, "users", 1) == 0
        ):
            return True
    return False


def has_orphaned_rigs() -> bool:
    """Strictly read-only check for any orphaned managed floor, gobo, or sun Light Linking."""
    if any(_has_orphaned_obj_refs(obj) for obj in bpy.data.objects):
        return True
    if _has_orphaned_mat_or_ng():
        return True
    from . import fountain_rigs

    return bool(fountain_rigs.has_orphaned_splash_objects())


def _remove_orphan_gobos(affected_suns: list, sun_retiring_floors: dict) -> list:
    orphan_gobos = []
    for obj in list(bpy.data.objects):
        if not own_mod._get_prop(obj, own_mod.KEY_GOBO_RIG_ID):
            continue
        owner = own_mod._get_prop(obj, own_mod.KEY_GOBO_OWNER_OBJ)
        floor = own_mod._get_prop(obj, own_mod.KEY_GOBO_FLOOR_OBJ)
        if not own_mod.is_obj_live(owner):
            orphan_gobos.append(obj)
        elif floor is not None and not own_mod.is_obj_live(floor):
            own_mod._del_keys(obj, (own_mod.KEY_GOBO_FLOOR_OBJ,))

    removed_gobos: list = []
    for gobo_obj in orphan_gobos:
        _track_sun_floor(
            affected_suns,
            sun_retiring_floors,
            own_mod._get_prop(gobo_obj, own_mod.KEY_GOBO_SUN_OBJ),
            own_mod._get_prop(gobo_obj, own_mod.KEY_GOBO_FLOOR_OBJ),
        )
        removed_gobos.append(gobo_obj)
        own_mod._remove_obj_and_light(gobo_obj)
    return removed_gobos


def _restore_orphan_floors(
    affected_suns: list,
    sun_retiring_floors: dict,
    restored_set: set,
    warnings: list[str],
) -> None:
    orphan_mat_floors = []
    orphan_ll_floors = []
    for obj in list(bpy.data.objects):
        mat_owner = own_mod._get_prop(obj, own_mod.KEY_FLOOR_OWNER_OBJ)
        ll_owner = own_mod._get_prop(obj, own_mod.KEY_FLOOR_LL_OWNER_OBJ)
        mat_orphan = bool(own_mod._get_prop(obj, own_mod.KEY_FLOOR_RIG_ID)) and not own_mod.is_obj_live(mat_owner)
        ll_orphan = any(k in obj for k in own_mod._FLOOR_LL_KEYS) and not own_mod.is_obj_live(ll_owner)
        if mat_orphan:
            orphan_mat_floors.append(obj)
        if ll_orphan and not (
            mat_orphan and (ll_owner is None or mat_owner is None or ll_owner is mat_owner)
        ):
            orphan_ll_floors.append(obj)

    for floor_obj in orphan_mat_floors:
        mat_owner = own_mod._get_prop(floor_obj, own_mod.KEY_FLOOR_OWNER_OBJ)
        ll_owner = own_mod._get_prop(floor_obj, own_mod.KEY_FLOOR_LL_OWNER_OBJ)
        if ll_owner is None or mat_owner is None or ll_owner is mat_owner:
            _track_sun_floor(
                affected_suns,
                sun_retiring_floors,
                own_mod._get_prop(floor_obj, own_mod.KEY_FLOOR_SUN_OBJ),
                floor_obj,
            )
        restored, warns = own_mod.restore_floor_binding(floor_obj, defer_sun_release=True)
        if restored:
            restored_set.add(floor_obj)
        warnings.extend(warns)

    for floor_obj in orphan_ll_floors:
        _track_sun_floor(
            affected_suns,
            sun_retiring_floors,
            own_mod._get_prop(floor_obj, own_mod.KEY_FLOOR_SUN_OBJ),
            floor_obj,
        )
        retired, warns = own_mod.retire_floor_ll_metadata(floor_obj, defer_sun_release=True)
        if retired:
            restored_set.add(floor_obj)
        warnings.extend(warns)


def _reconcile_suns_batch(
    affected_suns: list,
    sun_retiring_floors: dict,
    removed_gobos: list,
    restored_set: set,
    warnings: list[str],
    *,
    skip_inactive_check: bool = False,
) -> int:
    reconciled = 0
    for sun_obj in affected_suns:
        if not own_mod._sun_has_managed_ll(sun_obj):
            continue
        floors_to_release = list(sun_retiring_floors.get(sun_obj, ()))
        for uf in own_mod.ll_mod.find_unbacked_sun_floors(sun_obj, exclude_gobos=removed_gobos):
            if uf not in floors_to_release:
                floors_to_release.append(uf)
        should_run = (
            skip_inactive_check
            or floors_to_release
            or not own_mod.ll_mod._has_active_gobo_for_sun(sun_obj, exclude_gobos=removed_gobos)
        )
        if should_run:
            warns = own_mod.ll_mod.release_sun_floors_batch(
                sun_obj,
                floors_to_release,
                exclude_gobos=removed_gobos,
                reverted_out=restored_set,
            )
            reconciled += 1
            warnings.extend(warns)
    return reconciled


def _cleanup_stale_water_pointers() -> None:
    for obj in bpy.data.objects:
        if not own_mod.is_obj_live(obj) or not own_mod._get_prop(obj, own_mod.KEY_WATER_RIG_ID):
            continue
        for key in (
            own_mod.KEY_WATER_FLOOR_OBJ,
            own_mod.KEY_WATER_GOBO_OBJ,
            own_mod.KEY_WATER_SUN_OBJ,
        ):
            ref = own_mod._get_prop(obj, key)
            if ref is not None and not own_mod.is_obj_live(ref):
                own_mod._del_keys(obj, (key,))


def _purge_freed_mats(freed_mats: list, *, include_all_managed: bool = False) -> None:
    for mat in freed_mats:
        try:
            if bool(mat.get(own_mod.KEY_MAT_MANAGED)) and mat.users == 0:
                bpy.data.materials.remove(mat)
        except ReferenceError as exc:
            _log.debug("Freed managed material already removed: %s", exc)
    if include_all_managed:
        for mat in list(bpy.data.materials):
            if mat.get("hoy_water_managed_mat") and mat.users == 0:
                bpy.data.materials.remove(mat)
    for ng in list(bpy.data.node_groups):
        own_mod._remove_ng_if_unused(ng)


def _unsplice_orphaned_materials(warnings: list[str]) -> int:
    from . import _caustic_splice as cs_mod

    unspliced_count = 0
    for mat in list(bpy.data.materials):
        s_rig = own_mod._get_prop(mat, own_mod.KEY_MAT_SPLICE_RIG_ID)
        if not s_rig:
            continue
        if not own_mod.is_obj_live(own_mod._get_prop(mat, own_mod.KEY_MAT_SPLICE_OWNER)):
            unspliced, u_warns = cs_mod.unsplice_caustics_from_material(
                mat, rig_id=str(s_rig), owner_obj=None, check_owner=False
            )
            warnings.extend(u_warns)
            if unspliced:
                unspliced_count += 1
    return unspliced_count


def reconcile_orphaned_rigs(scene=None, *, _restored_floors: set | None = None) -> dict:
    """Clean up orphaned gobo lights, restore orphaned floor bindings, and reconcile suns."""
    del scene  # Operates across bpy.data so unlinked/deleted owners are always caught.
    restored_set = _restored_floors if _restored_floors is not None else set()
    warnings: list[str] = []
    affected_suns: list = []
    sun_retiring_floors: dict = {}

    removed_gobos = _remove_orphan_gobos(affected_suns, sun_retiring_floors)
    _restore_orphan_floors(affected_suns, sun_retiring_floors, restored_set, warnings)

    for obj in list(bpy.data.objects):
        if own_mod._sun_has_managed_ll(obj):
            _track_sun_floor(affected_suns, sun_retiring_floors, obj, None)

    suns_reconciled = _reconcile_suns_batch(
        affected_suns, sun_retiring_floors, removed_gobos, restored_set, warnings
    )
    _cleanup_stale_water_pointers()

    freed_recv_mats: list = []
    for obj in list(bpy.data.objects):
        if own_mod.KEY_RECV_SLOT_COUNT in obj or own_mod.KEY_RECV_RIG_ID in obj:
            _cnt, fm, warns = own_mod.restore_receiver_slots(obj, require_dead_owner=True)
            freed_recv_mats.extend(fm)
            warnings.extend(warns)

    materials_unspliced = _unsplice_orphaned_materials(warnings)
    _purge_freed_mats(freed_recv_mats, include_all_managed=True)

    from . import fountain_rigs

    return {
        "floors_restored": len(restored_set),
        "gobos_removed": len(removed_gobos),
        "suns_reconciled": suns_reconciled,
        "materials_unspliced": materials_unspliced,
        "splashes_removed": fountain_rigs.reconcile_orphaned_splash_objects(),
        "warnings": warnings,
    }


def _collect_detach_targets(water_obj, rig_id, floor_obj, warnings: list[str]) -> tuple[list, list, list]:
    mat_target_floors = []
    target_gobos = []
    if rig_id:
        all_floors, all_gobos = own_mod.find_rig_objects_for_id(str(rig_id))
        mat_target_floors = [
            f for f in all_floors if own_mod._get_prop(f, own_mod.KEY_FLOOR_OWNER_OBJ) is water_obj
        ]
        target_gobos = [
            g for g in all_gobos if own_mod._get_prop(g, own_mod.KEY_GOBO_OWNER_OBJ) is water_obj
        ]
    else:
        f_ptr = own_mod._get_prop(water_obj, own_mod.KEY_WATER_FLOOR_OBJ)
        g_ptr = own_mod._get_prop(water_obj, own_mod.KEY_WATER_GOBO_OBJ)
        if f_ptr is not None and own_mod._get_prop(f_ptr, own_mod.KEY_FLOOR_OWNER_OBJ) in (None, water_obj):
            mat_target_floors.append(f_ptr)
        if g_ptr is not None:
            target_gobos.append(g_ptr)

    mat_target_set = set(mat_target_floors)
    if floor_obj is not None and floor_obj not in mat_target_set:
        try:
            own_mod.check_floor_owner_conflict(floor_obj, water_obj)
        except ValueError:
            warnings.append(
                f"Skipped detaching floor '{floor_obj.name}' because it belongs to another active water rig."
            )
        else:
            f_owner = own_mod._get_prop(floor_obj, own_mod.KEY_FLOOR_OWNER_OBJ)
            if not own_mod._get_prop(floor_obj, own_mod.KEY_FLOOR_RIG_ID) or f_owner is water_obj:
                mat_target_floors.append(floor_obj)
                mat_target_set.add(floor_obj)

    ll_only_target_floors = [
        obj
        for obj in bpy.data.objects
        if own_mod._get_prop(obj, own_mod.KEY_FLOOR_LL_OWNER_OBJ) is water_obj
        and obj not in mat_target_set
    ]
    return mat_target_floors, target_gobos, ll_only_target_floors


def _detach_water_receivers_and_splices(
    water_obj, rig_id: str, warnings: list[str]
) -> tuple[list, int]:
    freed_recv_mats: list = []
    materials_unspliced = 0
    if not rig_id:
        return freed_recv_mats, materials_unspliced
    for obj in list(bpy.data.objects):
        if own_mod.KEY_RECV_SLOT_COUNT in obj or own_mod.KEY_RECV_RIG_ID in obj:
            _cnt, fm, warns = own_mod.restore_receiver_slots(
                obj, rig_id=str(rig_id), owner_obj=water_obj
            )
            freed_recv_mats.extend(fm)
            warnings.extend(warns)

    from . import _caustic_splice as cs_mod

    for mat in list(bpy.data.materials):
        if (
            str(own_mod._get_prop(mat, own_mod.KEY_MAT_SPLICE_RIG_ID, "")) == str(rig_id)
            and own_mod._get_prop(mat, own_mod.KEY_MAT_SPLICE_OWNER) is water_obj
        ):
            unspliced, u_warns = cs_mod.unsplice_caustics_from_material(
                mat, rig_id=str(rig_id), owner_obj=water_obj, check_owner=True
            )
            warnings.extend(u_warns)
            if unspliced:
                materials_unspliced += 1
    return freed_recv_mats, materials_unspliced


def _detach_water_rig(water_obj, floor_obj, restored_floors: set, stats: dict) -> None:
    warnings = stats["warnings"]
    rig_id = own_mod._get_prop(water_obj, own_mod.KEY_WATER_RIG_ID)
    affected_suns: list = []
    sun_retiring_floors: dict = {}

    mat_target_floors, target_gobos, ll_only_target_floors = _collect_detach_targets(
        water_obj, rig_id, floor_obj, warnings
    )
    mat_target_set = set(mat_target_floors)
    ll_only_set = set(ll_only_target_floors)

    removed_gobos: list = []
    for gobo in list(target_gobos):
        gobo_sun = own_mod._get_prop(gobo, own_mod.KEY_GOBO_SUN_OBJ)
        gobo_floor = own_mod._get_prop(gobo, own_mod.KEY_GOBO_FLOOR_OBJ)
        if (
            gobo_floor is not None
            and own_mod.is_obj_live(gobo_floor)
            and gobo_floor not in mat_target_set
            and gobo_floor not in ll_only_set
            and own_mod._get_prop(gobo_floor, own_mod.KEY_FLOOR_LL_OWNER_OBJ) is water_obj
        ):
            ll_only_target_floors.append(gobo_floor)
            ll_only_set.add(gobo_floor)
        _track_sun_floor(affected_suns, sun_retiring_floors, gobo_sun, gobo_floor)
        removed_gobos.append(gobo)
        own_mod._remove_obj_and_light(gobo)
        stats["gobos_removed"] += 1

    for f_obj in list(mat_target_floors):
        if own_mod._get_prop(f_obj, own_mod.KEY_FLOOR_LL_OWNER_OBJ) in (None, water_obj):
            _track_sun_floor(
                affected_suns,
                sun_retiring_floors,
                own_mod._get_prop(f_obj, own_mod.KEY_FLOOR_SUN_OBJ),
                f_obj,
            )
        restored, warns = own_mod.restore_floor_binding(f_obj, defer_sun_release=True)
        if restored:
            restored_floors.add(f_obj)
        warnings.extend(warns)

    for f_obj in list(ll_only_target_floors):
        _track_sun_floor(
            affected_suns,
            sun_retiring_floors,
            own_mod._get_prop(f_obj, own_mod.KEY_FLOOR_SUN_OBJ),
            f_obj,
        )
        restored, warns = own_mod.retire_floor_ll_metadata(f_obj, defer_sun_release=True)
        if restored:
            restored_floors.add(f_obj)
        warnings.extend(warns)

    _track_sun_floor(
        affected_suns,
        sun_retiring_floors,
        own_mod._get_prop(water_obj, own_mod.KEY_WATER_SUN_OBJ),
        None,
    )
    stats["suns_reconciled"] += _reconcile_suns_batch(
        affected_suns,
        sun_retiring_floors,
        removed_gobos,
        restored_floors,
        warnings,
        skip_inactive_check=True,
    )

    freed_recv_mats, unspliced = _detach_water_receivers_and_splices(
        water_obj, str(rig_id) if rig_id else "", warnings
    )
    stats["materials_unspliced"] += unspliced

    from . import fountain_rigs

    fountain_rigs.remove_impact_contact_rig(water_obj)
    restored_w, warns_w = own_mod.restore_water_binding(water_obj)
    if restored_w:
        stats["waters_restored"] += 1
    warnings.extend(warns_w)
    _purge_freed_mats(freed_recv_mats)

    keys_to_del = tuple(
        k
        for k in own_mod._WATER_KEYS
        if not (
            k == own_mod.KEY_WATER_SUBSURF_UID
            and own_mod.has_stored_uid(water_obj, k)
            and own_mod.has_water_subsurf_candidate(water_obj)
        )
        and not (
            k == own_mod.KEY_WATER_SPRAY_UID
            and own_mod.has_stored_uid(water_obj, k)
            and own_mod.has_managed_spray_candidate(water_obj)
        )
    )
    own_mod._del_keys(water_obj, keys_to_del)


def _detach_floor_only(floor_obj, restored_floors: set, stats: dict) -> None:
    try:
        own_mod.check_floor_owner_conflict(floor_obj, None)
    except ValueError:
        stats["warnings"].append(
            f"Skipped detaching floor '{floor_obj.name}' because it belongs to an active water rig."
        )
        return
    sun_obj = own_mod._get_prop(floor_obj, own_mod.KEY_FLOOR_SUN_OBJ)
    restored, warns = own_mod.restore_floor_binding(floor_obj, defer_sun_release=True)
    if restored:
        restored_floors.add(floor_obj)
    stats["warnings"].extend(warns)
    if own_mod._sun_has_managed_ll(sun_obj):
        stats["suns_reconciled"] += _reconcile_suns_batch(
            [sun_obj], {sun_obj: [floor_obj]}, [], restored_floors,
            stats["warnings"], skip_inactive_check=True,
        )


def detach_rig(
    water_obj=None,
    *,
    floor_obj=None,
    scene=None,
    reconcile_orphans: bool = True,
) -> dict:
    """Explicitly detach a specific rig or reconcile all orphaned rigs."""
    restored_floors: set = set()
    stats = {
        "floors_restored": 0,
        "waters_restored": 0,
        "gobos_removed": 0,
        "suns_reconciled": 0,
        "materials_unspliced": 0,
        "warnings": [],
    }

    if water_obj is not None:
        _detach_water_rig(water_obj, floor_obj, restored_floors, stats)
    elif floor_obj is not None:
        _detach_floor_only(floor_obj, restored_floors, stats)

    if reconcile_orphans:
        rec = reconcile_orphaned_rigs(scene=scene, _restored_floors=restored_floors)
        stats["gobos_removed"] += rec["gobos_removed"]
        stats["suns_reconciled"] += rec["suns_reconciled"]
        stats["materials_unspliced"] += rec.get("materials_unspliced", 0)
        stats["warnings"].extend(rec["warnings"])

    stats["floors_restored"] = len(restored_floors)
    return stats
