"""Shared-sun Light Linking ownership and user-edit-safe reconciliation."""

from __future__ import annotations

import bpy

KEY_SUN_ORIG_LL_COL = "hoy_water_orig_ll_col"
KEY_SUN_MANAGED_LL_COL = "hoy_water_managed_ll_col"
KEY_FLOOR_RIG_ID = "hoy_water_floor_rig_id"
KEY_FLOOR_OWNER_OBJ = "hoy_water_floor_owner_obj"
KEY_FLOOR_SUN_OBJ = "hoy_water_floor_sun_obj"
KEY_FLOOR_SUN_PREV_STATE = "hoy_water_sun_prev_link_state"
KEY_FLOOR_LL_OWNER_OBJ = "hoy_water_ll_owner_obj"
KEY_FLOOR_LL_RIG_ID = "hoy_water_ll_rig_id"
KEY_GOBO_RIG_ID = "hoy_water_gobo_rig_id"
KEY_GOBO_OWNER_OBJ = "hoy_water_owner_obj"
KEY_GOBO_FLOOR_OBJ = "hoy_water_gobo_floor_obj"
KEY_GOBO_SUN_OBJ = "hoy_water_gobo_sun_obj"
KEY_GOBO_MANAGED_LL_COL = "hoy_water_gobo_managed_ll_col"

_STATE_ABSENT = "ABSENT"
_STATE_INCLUDE = "INCLUDE"
_STATE_EXCLUDE = "EXCLUDE"


def _is_obj_live(obj) -> bool:
    if obj is None:
        return False
    try:
        return len(obj.users_scene) > 0
    except ReferenceError:
        return False


def _get_id_prop(id_block, key: str):
    if id_block is None:
        return None
    try:
        return id_block.get(key)
    except ReferenceError:
        return None


def _del_id_prop(id_block, key: str) -> None:
    if id_block is None:
        return
    try:
        if key in id_block:
            del id_block[key]
    except (KeyError, ReferenceError):
        pass


def _find_obj_index(col, target_obj) -> int | None:
    for idx, obj in enumerate(col.objects):
        if obj is target_obj:
            return idx
    return None


def _find_child_index(col, target_child) -> int | None:
    for idx, child in enumerate(col.children):
        if child is target_child:
            return idx
    return None


def _get_obj_link_state(col, target_obj) -> str:
    if col is None or target_obj is None:
        return _STATE_ABSENT
    idx = _find_obj_index(col, target_obj)
    if idx is None:
        return _STATE_ABSENT
    return str(col.collection_objects[idx].light_linking.link_state)


def _set_obj_link_state(col, target_obj, state: str) -> None:
    if state == _STATE_ABSENT:
        idx = _find_obj_index(col, target_obj)
        if idx is not None:
            col.objects.unlink(target_obj)
        return
    idx = _find_obj_index(col, target_obj)
    if idx is None:
        col.objects.link(target_obj)
        idx = _find_obj_index(col, target_obj)
    if idx is not None:
        col.collection_objects[idx].light_linking.link_state = state


def _copy_light_linking_collection(src_col, name: str):
    dst_col = bpy.data.collections.new(name)
    if src_col is None:
        return dst_col
    for idx, obj in enumerate(src_col.objects):
        state = str(src_col.collection_objects[idx].light_linking.link_state)
        dst_col.objects.link(obj)
        dst_idx = _find_obj_index(dst_col, obj)
        if dst_idx is not None:
            dst_col.collection_objects[dst_idx].light_linking.link_state = state
    for idx, child in enumerate(src_col.children):
        state = str(src_col.collection_children[idx].light_linking.link_state)
        dst_col.children.link(child)
        dst_idx = _find_child_index(dst_col, child)
        if dst_idx is not None:
            dst_col.collection_children[dst_idx].light_linking.link_state = state
    return dst_col


def _normalize_exclude_gobos(exclude_gobo=None, exclude_gobos=()) -> set:
    excluded = set()
    if exclude_gobo is not None:
        excluded.add(exclude_gobo)
    if exclude_gobos:
        excluded.update(g for g in exclude_gobos if g is not None)
    return excluded


def _iter_active_gobos_for_sun(
    sun_obj,
    *,
    exclude_gobo=None,
    exclude_gobos=(),
    exclude_rig_id: str | None = None,
    exclude_owner_obj=None,
):
    """Yield live (gobo, owner, floor) tuples on sun_obj. Retires matching gobos only by explicit exclude_gobo(s) or an exact (exclude_rig_id, exclude_owner_obj) pair; supplying only one of exclude_rig_id or exclude_owner_obj without the other does not exclude live gobos."""
    excl_g = _normalize_exclude_gobos(exclude_gobo, exclude_gobos)
    for obj in bpy.data.objects:
        if obj in excl_g or not _is_obj_live(obj):
            continue
        g_rig_id = _get_id_prop(obj, KEY_GOBO_RIG_ID)
        if not g_rig_id:
            continue
        if _get_id_prop(obj, KEY_GOBO_SUN_OBJ) is not sun_obj:
            continue
        owner = _get_id_prop(obj, KEY_GOBO_OWNER_OBJ)
        if not _is_obj_live(owner):
            continue
        if exclude_rig_id is not None and exclude_owner_obj is not None:
            if str(g_rig_id) == str(exclude_rig_id) and owner is exclude_owner_obj:
                continue
        floor = _get_id_prop(obj, KEY_GOBO_FLOOR_OBJ)
        yield obj, owner, floor


def _active_managed_floors_for_sun(
    sun_obj,
    *,
    exclude_floor=None,
    exclude_gobo=None,
    exclude_gobos=(),
    exclude_rig_id: str | None = None,
    exclude_owner_obj=None,
) -> set:
    """Return live floor objects backed by an active live gobo on sun_obj."""
    floors = set()
    for _obj, _owner, floor in _iter_active_gobos_for_sun(
        sun_obj,
        exclude_gobo=exclude_gobo,
        exclude_gobos=exclude_gobos,
        exclude_rig_id=exclude_rig_id,
        exclude_owner_obj=exclude_owner_obj,
    ):
        if floor is exclude_floor:
            continue
        if _is_obj_live(floor):
            floors.add(floor)
    return floors


def _has_active_gobo_for_sun(
    sun_obj,
    *,
    exclude_gobo=None,
    exclude_gobos=(),
    exclude_rig_id: str | None = None,
    exclude_owner_obj=None,
) -> bool:
    for _obj, _owner, _floor in _iter_active_gobos_for_sun(
        sun_obj,
        exclude_gobo=exclude_gobo,
        exclude_gobos=exclude_gobos,
        exclude_rig_id=exclude_rig_id,
        exclude_owner_obj=exclude_owner_obj,
    ):
        return True
    return False


def find_unbacked_sun_floors(sun_obj, *, exclude_gobos=()) -> list:
    """Return objects with KEY_FLOOR_SUN_OBJ == sun_obj lacking a live backing gobo."""
    if sun_obj is None:
        return []
    backed_floors = {
        floor
        for _obj, _owner, floor in _iter_active_gobos_for_sun(
            sun_obj,
            exclude_gobos=exclude_gobos,
        )
        if _is_obj_live(floor)
    }

    unbacked = []
    for obj in bpy.data.objects:
        if _get_id_prop(obj, KEY_FLOOR_SUN_OBJ) is sun_obj and obj not in backed_floors:
            unbacked.append(obj)
    return unbacked


def _has_manual_edits_in_managed_col(managed_col, orig_col, ignored_floors: set) -> bool:
    """Detect whether the user manually added, removed, or toggled entries in managed_col."""
    orig_objs: dict = {}
    orig_children: dict = {}
    if orig_col is not None:
        for idx, obj in enumerate(orig_col.objects):
            orig_objs[obj] = str(orig_col.collection_objects[idx].light_linking.link_state)
        for idx, child in enumerate(orig_col.children):
            orig_children[child] = str(orig_col.collection_children[idx].light_linking.link_state)

    cur_objs: dict = {}
    for idx, obj in enumerate(managed_col.objects):
        cur_objs[obj] = str(managed_col.collection_objects[idx].light_linking.link_state)
    cur_children: dict = {}
    for idx, child in enumerate(managed_col.children):
        cur_children[child] = str(managed_col.collection_children[idx].light_linking.link_state)

    if cur_children != orig_children:
        return True

    all_objs = set(orig_objs.keys()) | set(cur_objs.keys())
    for obj in all_objs:
        cur_state = cur_objs.get(obj, _STATE_ABSENT)
        if obj in ignored_floors and cur_state == _STATE_EXCLUDE:
            continue
        if cur_state != orig_objs.get(obj, _STATE_ABSENT):
            return True
    return False


def _remove_collection_if_unused(col) -> None:
    if col is None:
        return
    try:
        if col.users == 0:
            bpy.data.collections.remove(col)
    except ReferenceError:
        pass


def attach_sun_floor_exclusion(
    sun_obj,
    floor_obj,
    rig_id: str,
    *,
    owner_obj=None,
) -> list[str]:
    """Exclude floor_obj from sun_obj's Light Linking receiver collection safely."""
    warnings: list[str] = []
    if sun_obj is None or floor_obj is None or not hasattr(sun_obj, "light_linking"):
        return warnings

    ll = sun_obj.light_linking
    cur_col = ll.receiver_collection
    orig_col = _get_id_prop(sun_obj, KEY_SUN_ORIG_LL_COL)
    managed_col = _get_id_prop(sun_obj, KEY_SUN_MANAGED_LL_COL)

    created_managed_col = False
    if managed_col is None or cur_col is not managed_col:
        # First managed bind on this sun, or user replaced the receiver collection manually.
        orig_col = cur_col
        managed_col = _copy_light_linking_collection(
            orig_col,
            f"HoY_LL_{sun_obj.name}",
        )
        sun_obj[KEY_SUN_ORIG_LL_COL] = orig_col
        sun_obj[KEY_SUN_MANAGED_LL_COL] = managed_col
        ll.receiver_collection = managed_col
        created_managed_col = True

    if created_managed_col:
        state_map = {
            ob: str(managed_col.collection_objects[i].light_linking.link_state)
            for i, ob in enumerate(managed_col.objects)
        }
        for obj in bpy.data.objects:
            if _get_id_prop(obj, KEY_FLOOR_SUN_OBJ) is sun_obj and KEY_FLOOR_SUN_PREV_STATE in obj:
                obj[KEY_FLOOR_SUN_PREV_STATE] = state_map.get(obj, _STATE_ABSENT)
        floor_obj[KEY_FLOOR_SUN_PREV_STATE] = state_map.get(floor_obj, _STATE_ABSENT)
        for g_obj, g_owner, active_floor in _iter_active_gobos_for_sun(sun_obj):
            if active_floor is None or active_floor is floor_obj or not _is_obj_live(active_floor):
                continue
            rec_owner = _get_id_prop(active_floor, KEY_FLOOR_LL_OWNER_OBJ)
            rec_sun = _get_id_prop(active_floor, KEY_FLOOR_SUN_OBJ)
            if (rec_owner is not None and rec_owner is not g_owner) or (
                rec_sun is not None and rec_sun is not sun_obj
            ):
                continue
            active_floor[KEY_FLOOR_SUN_OBJ] = sun_obj
            active_floor[KEY_FLOOR_SUN_PREV_STATE] = state_map.get(active_floor, _STATE_ABSENT)
            active_floor[KEY_FLOOR_LL_OWNER_OBJ] = g_owner
            active_floor[KEY_FLOOR_LL_RIG_ID] = str(_get_id_prop(g_obj, KEY_GOBO_RIG_ID))
            _set_obj_link_state(managed_col, active_floor, _STATE_EXCLUDE)
    elif KEY_FLOOR_SUN_PREV_STATE not in floor_obj or _get_id_prop(floor_obj, KEY_FLOOR_SUN_OBJ) is not sun_obj:
        prev_state = _get_obj_link_state(managed_col, floor_obj)
        floor_obj[KEY_FLOOR_SUN_PREV_STATE] = prev_state
    floor_obj[KEY_FLOOR_SUN_OBJ] = sun_obj
    floor_obj[KEY_FLOOR_LL_RIG_ID] = str(rig_id)
    if owner_obj is not None:
        floor_obj[KEY_FLOOR_LL_OWNER_OBJ] = owner_obj
    elif KEY_FLOOR_LL_OWNER_OBJ in floor_obj:
        _del_id_prop(floor_obj, KEY_FLOOR_LL_OWNER_OBJ)

    _set_obj_link_state(managed_col, floor_obj, _STATE_EXCLUDE)
    return warnings


def release_sun_floors_batch(
    sun_obj,
    floors=(),
    *,
    owner_obj=None,
    rig_id: str | None = None,
    exclude_gobo=None,
    exclude_gobos=(),
    force_restore_check: bool = False,
    reverted_out: set | None = None,
) -> list[str]:
    """Revert managed exclusions for all retiring floors on sun_obj, then reconcile once."""
    del force_restore_check
    warnings: list[str] = []
    if sun_obj is None or not hasattr(sun_obj, "light_linking"):
        return warnings

    ll = sun_obj.light_linking
    managed_col = _get_id_prop(sun_obj, KEY_SUN_MANAGED_LL_COL)
    orig_col = _get_id_prop(sun_obj, KEY_SUN_ORIG_LL_COL)

    if managed_col is None:
        return warnings

    excl_g = _normalize_exclude_gobos(exclude_gobo, exclude_gobos)
    cur_col = ll.receiver_collection
    user_swapped_col = cur_col is not managed_col

    unique_floors = []
    seen_floors = set()
    for f_obj in floors:
        if f_obj is not None and f_obj not in seen_floors:
            seen_floors.add(f_obj)
            unique_floors.append(f_obj)

    # Protect any floor backed by a live active gobo not belonging to excluded gobo/owner.
    other_active_floors = _active_managed_floors_for_sun(
        sun_obj,
        exclude_gobos=excl_g,
        exclude_rig_id=rig_id,
        exclude_owner_obj=owner_obj,
    )
    still_has_gobo = _has_active_gobo_for_sun(
        sun_obj,
        exclude_gobos=excl_g,
        exclude_rig_id=rig_id,
        exclude_owner_obj=owner_obj,
    )

    reverted_floors = set()
    for floor_obj in unique_floors:
        if floor_obj in other_active_floors:
            continue
        recorded_sun = _get_id_prop(floor_obj, KEY_FLOOR_SUN_OBJ)
        prev_state = _get_id_prop(floor_obj, KEY_FLOOR_SUN_PREV_STATE)
        # Strictly idempotent: require recorded sun match AND non-None prev_state.
        if recorded_sun is not sun_obj or prev_state is None:
            continue
        if owner_obj is not None:
            rec_owner = _get_id_prop(floor_obj, KEY_FLOOR_LL_OWNER_OBJ)
            if rec_owner is not None and rec_owner is not owner_obj:
                continue
        if rig_id is not None:
            rec_rig = _get_id_prop(floor_obj, KEY_FLOOR_LL_RIG_ID)
            if rec_rig is not None and str(rec_rig) != str(rig_id):
                continue

        cur_state = _get_obj_link_state(managed_col, floor_obj)
        if cur_state == _STATE_EXCLUDE:
            _set_obj_link_state(managed_col, floor_obj, str(prev_state))
        elif cur_state != str(prev_state):
            warnings.append(
                f"Preserved manual Light Linking edit for '{floor_obj.name}' on sun '{sun_obj.name}'."
            )
        _del_id_prop(floor_obj, KEY_FLOOR_SUN_PREV_STATE)
        _del_id_prop(floor_obj, KEY_FLOOR_SUN_OBJ)
        _del_id_prop(floor_obj, KEY_FLOOR_LL_OWNER_OBJ)
        _del_id_prop(floor_obj, KEY_FLOOR_LL_RIG_ID)
        reverted_floors.add(floor_obj)

    if reverted_out is not None:
        reverted_out.update(reverted_floors)

    if still_has_gobo:
        return warnings

    # Zero active gobo rigs remain on this sun.
    if user_swapped_col:
        warnings.append(
            f"Preserved user-reassigned Light Linking collection on sun '{sun_obj.name}'."
        )
        _del_id_prop(sun_obj, KEY_SUN_ORIG_LL_COL)
        _del_id_prop(sun_obj, KEY_SUN_MANAGED_LL_COL)
        _remove_collection_if_unused(managed_col)
        return warnings

    ignored = set(other_active_floors) | reverted_floors
    has_manual_edits = _has_manual_edits_in_managed_col(managed_col, orig_col, ignored)
    if has_manual_edits:
        _del_id_prop(sun_obj, KEY_SUN_ORIG_LL_COL)
        _del_id_prop(sun_obj, KEY_SUN_MANAGED_LL_COL)
        warnings.append(
            f"Retained Light Linking collection '{managed_col.name}' on sun '{sun_obj.name}' "
            "to preserve manual user exclusions."
        )
        return warnings

    ll.receiver_collection = orig_col
    _del_id_prop(sun_obj, KEY_SUN_ORIG_LL_COL)
    _del_id_prop(sun_obj, KEY_SUN_MANAGED_LL_COL)
    _remove_collection_if_unused(managed_col)
    return warnings


def release_sun_floor_exclusion(
    sun_obj,
    floor_obj=None,
    *,
    owner_obj=None,
    rig_id: str | None = None,
    exclude_gobo=None,
    force_restore_check: bool = False,
) -> list[str]:
    """Revert managed exclusion for floor_obj and reconcile sun_obj's Light Linking."""
    floors = (floor_obj,) if floor_obj is not None else ()
    return release_sun_floors_batch(
        sun_obj,
        floors,
        owner_obj=owner_obj,
        rig_id=rig_id,
        exclude_gobo=exclude_gobo,
        force_restore_check=force_restore_check,
    )


def attach_gobo_floor_inclusion(gobo_obj, floor_obj, rig_id: str) -> list[str]:
    """Isolate gobo_obj receiver collection strictly to floor_obj while keeping blockers intact."""
    if gobo_obj is None or not hasattr(gobo_obj, "light_linking"):
        return []
    if floor_obj is None:
        release_gobo_light_linking(gobo_obj)
        return ["Gobo Light Linking isolation inactive because floor_obj is None."]

    managed_col = _get_id_prop(gobo_obj, KEY_GOBO_MANAGED_LL_COL)
    if managed_col is None:
        managed_col = bpy.data.collections.new(f"HoY_GoboLL_{rig_id[:8]}")

    for obj in list(managed_col.objects):
        if obj is not floor_obj:
            managed_col.objects.unlink(obj)

    _set_obj_link_state(managed_col, floor_obj, _STATE_INCLUDE)

    gobo_obj.light_linking.receiver_collection = managed_col
    gobo_obj.light_linking.blocker_collection = None
    gobo_obj[KEY_GOBO_MANAGED_LL_COL] = managed_col
    return []


def release_gobo_light_linking(gobo_obj) -> None:
    """Release and remove the managed receiver collection owned by gobo_obj."""
    if gobo_obj is None:
        return
    managed_col = _get_id_prop(gobo_obj, KEY_GOBO_MANAGED_LL_COL)
    if hasattr(gobo_obj, "light_linking") and gobo_obj.light_linking.receiver_collection is managed_col:
        gobo_obj.light_linking.receiver_collection = None
    _del_id_prop(gobo_obj, KEY_GOBO_MANAGED_LL_COL)
    _remove_collection_if_unused(managed_col)
