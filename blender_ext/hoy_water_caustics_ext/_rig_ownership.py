"""Survivor-stored rig ownership, shared-mesh isolation, and orphan reconciliation."""

from __future__ import annotations

import numbers
import uuid

import bpy

from . import _light_linking as ll_mod

# Water object IDProps
KEY_WATER_RIG_ID = "hoy_water_rig_id"
KEY_WATER_OWNER_OBJ = "hoy_water_owner_obj"
KEY_WATER_ORIG_MAT = "hoy_water_orig_water_mat"
KEY_WATER_MANAGED_MAT = "hoy_water_managed_water_mat"
KEY_WATER_SLOT_IDX = "hoy_water_slot_idx"
KEY_WATER_SLOT_LINK = "hoy_water_slot_link"
KEY_WATER_SLOT_WAS_EMPTY = "hoy_water_slot_was_empty"
KEY_WATER_ORIG_MESH = "hoy_water_orig_mesh"
KEY_WATER_COPIED_MESH = "hoy_water_copied_mesh"
KEY_WATER_SUBSURF_UID = "hoy_water_subsurf_uid"
KEY_WATER_SPRAY_UID = "hoy_water_spray_uid"
KEY_WATER_FLOOR_OBJ = "hoy_water_floor_obj"
KEY_WATER_GOBO_OBJ = "hoy_water_gobo_obj"
KEY_WATER_SUN_OBJ = "hoy_water_sun_obj"

# Floor object IDProps (survive water_obj deletion)
KEY_FLOOR_RIG_ID = ll_mod.KEY_FLOOR_RIG_ID
KEY_FLOOR_OWNER_OBJ = ll_mod.KEY_FLOOR_OWNER_OBJ
KEY_FLOOR_ORIG_MAT = "hoy_water_orig_mat"
KEY_FLOOR_MANAGED_MAT = "hoy_water_managed_mat"
KEY_FLOOR_ORIG_SLOT_IDX = "hoy_water_orig_slot_idx"
KEY_FLOOR_ORIG_SLOT_LINK = "hoy_water_orig_slot_link"
KEY_FLOOR_ORIG_SLOT_WAS_EMPTY = "hoy_water_orig_slot_was_empty"
KEY_FLOOR_ORIG_MESH = "hoy_water_orig_mesh"
KEY_FLOOR_COPIED_MESH = "hoy_water_copied_mesh"
KEY_FLOOR_SUN_OBJ = ll_mod.KEY_FLOOR_SUN_OBJ
KEY_FLOOR_SUN_PREV_STATE = ll_mod.KEY_FLOOR_SUN_PREV_STATE
KEY_FLOOR_LL_OWNER_OBJ = ll_mod.KEY_FLOOR_LL_OWNER_OBJ
KEY_FLOOR_LL_RIG_ID = ll_mod.KEY_FLOOR_LL_RIG_ID

# Gobo object IDProps (survive water_obj deletion)
KEY_GOBO_RIG_ID = ll_mod.KEY_GOBO_RIG_ID
KEY_GOBO_OWNER_OBJ = ll_mod.KEY_GOBO_OWNER_OBJ
KEY_GOBO_FLOOR_OBJ = ll_mod.KEY_GOBO_FLOOR_OBJ
KEY_GOBO_SUN_OBJ = ll_mod.KEY_GOBO_SUN_OBJ
KEY_GOBO_MANAGED_DATA = "hoy_water_gobo_managed_data"

# Receiver slot isolation & material splice ownership IDProps
KEY_RECV_RIG_ID = "hoy_water_recv_rig_id"
KEY_RECV_OWNER_OBJ = "hoy_water_recv_owner_obj"
KEY_RECV_SLOT_COUNT = "hoy_water_recv_slot_count"
KEY_MAT_MANAGED = "hoy_water_managed_mat"
KEY_MAT_ISOLATED_COPY = "hoy_water_caustic_isolated_copy"
KEY_MAT_SPLICE_RIG_ID = "hoy_water_caustic_splice_rig_id"
KEY_MAT_SPLICE_OWNER = "hoy_water_caustic_splice_owner"

_FLOOR_LL_KEYS = (
    KEY_FLOOR_SUN_OBJ,
    KEY_FLOOR_SUN_PREV_STATE,
    KEY_FLOOR_LL_OWNER_OBJ,
    KEY_FLOOR_LL_RIG_ID,
)

_FLOOR_KEYS = (
    KEY_FLOOR_RIG_ID,
    KEY_FLOOR_OWNER_OBJ,
    KEY_FLOOR_ORIG_MAT,
    KEY_FLOOR_MANAGED_MAT,
    KEY_FLOOR_ORIG_SLOT_IDX,
    KEY_FLOOR_ORIG_SLOT_LINK,
    KEY_FLOOR_ORIG_SLOT_WAS_EMPTY,
    KEY_FLOOR_ORIG_MESH,
    KEY_FLOOR_COPIED_MESH,
    *_FLOOR_LL_KEYS,
)

_FLOOR_MAT_KEYS = tuple(k for k in _FLOOR_KEYS if k not in _FLOOR_LL_KEYS)

_WATER_KEYS = (
    KEY_WATER_RIG_ID,
    KEY_WATER_ORIG_MAT,
    KEY_WATER_MANAGED_MAT,
    KEY_WATER_SLOT_IDX,
    KEY_WATER_SLOT_LINK,
    KEY_WATER_SLOT_WAS_EMPTY,
    KEY_WATER_ORIG_MESH,
    KEY_WATER_COPIED_MESH,
    KEY_WATER_SUBSURF_UID,
    KEY_WATER_SPRAY_UID,
    KEY_WATER_FLOOR_OBJ,
    KEY_WATER_GOBO_OBJ,
    KEY_WATER_SUN_OBJ,
)

_GOBO_KEYS = (
    KEY_GOBO_RIG_ID,
    KEY_GOBO_OWNER_OBJ,
    KEY_GOBO_FLOOR_OBJ,
    KEY_GOBO_SUN_OBJ,
    KEY_GOBO_MANAGED_DATA,
    ll_mod.KEY_GOBO_MANAGED_LL_COL,
)


def is_obj_live(obj) -> bool:
    if obj is None:
        return False
    try:
        return len(obj.users_scene) > 0
    except ReferenceError:
        return False


def _is_valid_datablock(obj) -> bool:
    """Return True if obj is a non-None, non-deleted Blender datablock (even if unlinked)."""
    if obj is None:
        return False
    try:
        _ = obj.name
        return True
    except ReferenceError:
        return False


def _sun_has_managed_ll(sun_obj) -> bool:
    """Return True if sun_obj is a valid datablock with a valid managed LL collection."""
    if not _is_valid_datablock(sun_obj):
        return False
    managed_col = _get_prop(sun_obj, ll_mod.KEY_SUN_MANAGED_LL_COL)
    return _is_valid_datablock(managed_col)


def retire_floor_ll_metadata(
    floor_obj,
    *,
    defer_sun_release: bool = False,
) -> tuple[bool, list[str]]:
    """Retire only Light Linking metadata on floor_obj without touching material ownership."""
    if floor_obj is None or not any(k in floor_obj for k in _FLOOR_LL_KEYS):
        return False, []
    sun_obj = _get_prop(floor_obj, KEY_FLOOR_SUN_OBJ)
    if not _sun_has_managed_ll(sun_obj):
        _del_keys(floor_obj, _FLOOR_LL_KEYS)
        return True, []
    if not defer_sun_release:
        ll_owner = _get_prop(floor_obj, KEY_FLOOR_LL_OWNER_OBJ)
        ll_rig_id = _get_prop(floor_obj, KEY_FLOOR_LL_RIG_ID)
        warnings = ll_mod.release_sun_floor_exclusion(
            sun_obj,
            floor_obj=floor_obj,
            owner_obj=ll_owner,
            rig_id=(str(ll_rig_id) if ll_rig_id else None),
        )
        return True, warnings
    return True, []


def _get_prop(id_block, key: str, default=None):
    if id_block is None:
        return default
    try:
        if key in id_block:
            return id_block[key]
        return default
    except ReferenceError:
        return default


def _del_keys(id_block, keys: tuple[str, ...]) -> None:
    if id_block is None:
        return
    try:
        for k in keys:
            if k in id_block:
                del id_block[k]
    except ReferenceError:
        pass


def _remove_mat_if_unused(mat) -> None:
    if mat is None:
        return
    try:
        if mat.users == 0:
            bpy.data.materials.remove(mat)
    except ReferenceError:
        pass


def check_floor_owner_conflict(floor_obj, water_obj) -> None:
    """Raise ValueError if floor_obj is already owned by another live water rig."""
    if floor_obj is None:
        return
    floor_owner = _get_prop(floor_obj, KEY_FLOOR_OWNER_OBJ)
    if floor_owner is not None and floor_owner is not water_obj and is_obj_live(floor_owner):
        raise ValueError(
            f"Floor '{floor_obj.name}' is already bound to active water rig '{floor_owner.name}'."
        )
    # Also check isolated receiver slot ownership on floor_obj.
    rec_cnt = int(_get_prop(floor_obj, KEY_RECV_SLOT_COUNT, 0) or 0)
    for ri in range(rec_cnt):
        p = f"hoy_water_recv_s{ri}_"
        r_owner = _get_prop(floor_obj, f"{p}owner_obj")
        if r_owner is not None and r_owner is not water_obj and is_obj_live(r_owner):
            raise ValueError(
                f"Floor '{floor_obj.name}' has a caustic receiver slot owned by active water rig '{r_owner.name}'."
            )
    for obj in bpy.data.objects:
        if not _get_prop(obj, KEY_GOBO_RIG_ID):
            continue
        if _get_prop(obj, KEY_GOBO_FLOOR_OBJ) is not floor_obj:
            continue
        gobo_owner = _get_prop(obj, KEY_GOBO_OWNER_OBJ)
        if gobo_owner is not None and gobo_owner is not water_obj and is_obj_live(gobo_owner):
            raise ValueError(
                f"Floor '{floor_obj.name}' is already targeted by active gobo rig '{gobo_owner.name}'."
            )


def check_material_splice_conflict(mat, water_obj, *, rig_id: str | None = None) -> None:
    """Raise ValueError if mat is already spliced in-place by another live water rig."""
    if mat is None:
        return
    mat_rig_id = _get_prop(mat, KEY_MAT_SPLICE_RIG_ID)
    mat_owner = _get_prop(mat, KEY_MAT_SPLICE_OWNER)
    if not mat_rig_id:
        return
    if mat_owner is water_obj:
        return
    if mat_owner is None and rig_id is not None and str(mat_rig_id) == str(rig_id):
        return
    if is_obj_live(mat_owner):
        raise ValueError(
            f"Material '{mat.name}' is already caustic-spliced by active water rig '{mat_owner.name}'."
        )


def _remove_ng_if_unused(ng) -> None:
    if ng is None:
        return
    try:
        if (
            bool(ng.get("hoy_water_managed_ng"))
            and ng.get("hoy_water_group_kind") == "caustic_splice"
            and ng.users == 0
        ):
            bpy.data.node_groups.remove(ng)
    except ReferenceError:
        pass


def restore_receiver_slots(
    obj,
    *,
    rig_id: str | None = None,
    owner_obj=None,
    require_dead_owner: bool = False,
) -> tuple[int, list, list[str]]:
    """Restore isolated _HoYCaustic_ OBJECT slots matching rig_id/owner_obj safely.

    Clears ID-pointer backups BEFORE callers check copied_mat.users == 0.
    Returns (restored_count, freed_copied_mats, warnings).
    """
    warnings: list[str] = []
    freed_mats: list = []
    if obj is None:
        return 0, freed_mats, warnings
    rec_cnt = int(_get_prop(obj, KEY_RECV_SLOT_COUNT, 0) or 0)
    if rec_cnt <= 0:
        if (
            rig_id is None
            and owner_obj is None
            and require_dead_owner
            and not is_obj_live(_get_prop(obj, KEY_RECV_OWNER_OBJ))
        ):
            _del_keys(obj, (KEY_RECV_RIG_ID, KEY_RECV_OWNER_OBJ, KEY_RECV_SLOT_COUNT))
        return 0, freed_mats, warnings

    restored_count = 0
    kept_entries: list[dict] = []
    for ri in range(rec_cnt):
        p = f"hoy_water_recv_s{ri}_"
        e_rig = _get_prop(obj, f"{p}rig_id")
        e_owner = _get_prop(obj, f"{p}owner_obj")
        e_idx = int(_get_prop(obj, f"{p}idx", -1))
        e_link = str(_get_prop(obj, f"{p}link", "DATA"))
        e_was_empty = bool(_get_prop(obj, f"{p}was_empty", False))
        e_orig = _get_prop(obj, f"{p}orig_mat")
        e_copied = _get_prop(obj, f"{p}copied_mat")

        should_restore = False
        if require_dead_owner:
            should_restore = not is_obj_live(e_owner)
        else:
            id_match = (rig_id is None or str(e_rig or "") == str(rig_id))
            owner_match = (owner_obj is None or e_owner is owner_obj)
            should_restore = id_match and owner_match

        if not should_restore:
            kept_entries.append({
                "rig_id": e_rig,
                "owner_obj": e_owner,
                "idx": e_idx,
                "link": e_link,
                "was_empty": e_was_empty,
                "orig_mat": e_orig,
                "copied_mat": e_copied,
            })
            continue

        if getattr(obj, "type", None) == "MESH" and e_copied is not None:
            if 0 <= e_idx < len(obj.material_slots):
                slot = obj.material_slots[e_idx]
                if slot.material is e_copied:
                    if e_was_empty:
                        slot.material = None
                        slot.link = e_link
                    elif e_link == "OBJECT":
                        slot.link = "OBJECT"
                        slot.material = e_orig
                    else:
                        slot.material = None
                        slot.link = "DATA"
                        if getattr(obj.data, "users", 1) == 1:
                            slot.material = e_orig
                        else:
                            data_mat = obj.data.materials[e_idx] if e_idx < len(obj.data.materials) else None
                            if data_mat is not e_orig:
                                slot.link = "OBJECT"
                                slot.material = e_orig
                    restored_count += 1
                else:
                    warnings.append(
                        f"Preserved manual material edit on receiver '{obj.name}' slot {e_idx}."
                    )
            else:
                warnings.append(
                    f"Skipped restoring missing material slot {e_idx} on receiver '{obj.name}'."
                )
        if e_copied is not None:
            freed_mats.append(e_copied)

    # Clear ALL existing slot keys BEFORE re-writing kept entries so ID-pointers drop cleanly.
    for ri in range(rec_cnt):
        p = f"hoy_water_recv_s{ri}_"
        _del_keys(
            obj,
            (
                f"{p}idx",
                f"{p}link",
                f"{p}was_empty",
                f"{p}orig_mat",
                f"{p}copied_mat",
                f"{p}rig_id",
                f"{p}owner_obj",
            ),
        )
    if kept_entries:
        for ni, ent in enumerate(kept_entries):
            p = f"hoy_water_recv_s{ni}_"
            obj[f"{p}idx"] = int(ent["idx"])
            obj[f"{p}link"] = str(ent["link"])
            obj[f"{p}was_empty"] = bool(ent["was_empty"])
            obj[f"{p}orig_mat"] = ent["orig_mat"]
            obj[f"{p}copied_mat"] = ent["copied_mat"]
            obj[f"{p}rig_id"] = str(ent["rig_id"]) if ent["rig_id"] is not None else ""
            obj[f"{p}owner_obj"] = ent["owner_obj"]
        obj[KEY_RECV_SLOT_COUNT] = len(kept_entries)
        obj[KEY_RECV_RIG_ID] = str(kept_entries[0]["rig_id"] or "")
        obj[KEY_RECV_OWNER_OBJ] = kept_entries[0]["owner_obj"]
    else:
        _del_keys(obj, (KEY_RECV_RIG_ID, KEY_RECV_OWNER_OBJ, KEY_RECV_SLOT_COUNT))

    return restored_count, freed_mats, warnings


def _remove_obj_and_light(gobo_obj) -> None:
    if gobo_obj is None:
        return
    try:
        light_data = _get_prop(gobo_obj, KEY_GOBO_MANAGED_DATA)
        if light_data is None and gobo_obj.type == "LIGHT":
            light_data = gobo_obj.data
        ll_mod.release_gobo_light_linking(gobo_obj)
        bpy.data.objects.remove(gobo_obj, do_unlink=True)
        if light_data is not None and light_data.users == 0:
            bpy.data.lights.remove(light_data)
    except ReferenceError:
        pass


def _restore_duplicate_water_slot(water_obj) -> None:
    """Restore inherited managed material slot on a duplicated water object before clearing metadata."""
    if water_obj is None or getattr(water_obj, "type", None) != "MESH":
        return
    managed_mat = _get_prop(water_obj, KEY_WATER_MANAGED_MAT)
    if managed_mat is None:
        return
    orig_mat = _get_prop(water_obj, KEY_WATER_ORIG_MAT)
    slot_idx = int(_get_prop(water_obj, KEY_WATER_SLOT_IDX, 0))
    orig_link = str(_get_prop(water_obj, KEY_WATER_SLOT_LINK, "DATA"))
    orig_was_empty = bool(_get_prop(water_obj, KEY_WATER_SLOT_WAS_EMPTY, False))
    if not (0 <= slot_idx < len(water_obj.material_slots)):
        return
    slot = water_obj.material_slots[slot_idx]
    if slot.material is not managed_mat:
        return
    # Never mutate shared mesh materials when the mesh datablock has multiple users.
    data_mat = (
        water_obj.data.materials[slot_idx]
        if slot_idx < len(water_obj.data.materials)
        else None
    )
    if slot.link == "OBJECT":
        if orig_link == "DATA" and not orig_was_empty:
            if data_mat is orig_mat:
                slot.material = None
                slot.link = "DATA"
            else:
                # Underlying mesh DATA slot changed while rigged; restore snapshot via OBJECT override.
                slot.material = orig_mat
        elif orig_link == "OBJECT":
            slot.material = None if orig_was_empty else orig_mat
        elif orig_was_empty:
            slot.material = None
            if water_obj.data.users == 1 and data_mat is None:
                slot.link = "DATA"
    else:
        if water_obj.data.users > 1:
            slot.link = "OBJECT"
            slot.material = None if orig_was_empty else orig_mat
        else:
            slot.material = None if orig_was_empty else orig_mat


def resolve_water_rig_id(water_obj) -> tuple[str, bool]:
    """Return (rig_id, was_duplicate) preserving the original rig owner.

    Checks whether existing managed datablocks for rig_id point back to
    hoy_water_owner_obj == water_obj:
    - If YES: keep rig_id on the ORIGINAL.
    - If NO (another live owner exists): mint a fresh UUID ONLY on the duplicate.
    """
    existing_id = _get_prop(water_obj, KEY_WATER_RIG_ID)
    if not existing_id:
        rig_id = uuid.uuid4().hex
        water_obj[KEY_WATER_RIG_ID] = rig_id
        return rig_id, False

    existing_id = str(existing_id)
    found_any = False
    matches_self = False
    other_live_owner = False

    for obj in bpy.data.objects:
        if _get_prop(obj, KEY_FLOOR_RIG_ID) == existing_id:
            found_any = True
            owner = _get_prop(obj, KEY_FLOOR_OWNER_OBJ)
            if owner is water_obj:
                matches_self = True
            elif is_obj_live(owner):
                other_live_owner = True
        if _get_prop(obj, KEY_GOBO_RIG_ID) == existing_id:
            found_any = True
            owner = _get_prop(obj, KEY_GOBO_OWNER_OBJ)
            if owner is water_obj:
                matches_self = True
            elif is_obj_live(owner):
                other_live_owner = True
        if obj is not water_obj and is_obj_live(obj) and _get_prop(obj, KEY_WATER_RIG_ID) == existing_id:
            found_any = True
            other_live_owner = True
        rec_cnt = int(_get_prop(obj, KEY_RECV_SLOT_COUNT, 0) or 0)
        for ri in range(rec_cnt):
            if str(_get_prop(obj, f"hoy_water_recv_s{ri}_rig_id", "")) == existing_id:
                found_any = True
                r_owner = _get_prop(obj, f"hoy_water_recv_s{ri}_owner_obj")
                if r_owner is water_obj:
                    matches_self = True
                elif is_obj_live(r_owner):
                    other_live_owner = True

    for mat in bpy.data.materials:
        if str(_get_prop(mat, KEY_MAT_SPLICE_RIG_ID, "")) == existing_id:
            found_any = True
            m_owner = _get_prop(mat, KEY_MAT_SPLICE_OWNER)
            if m_owner is water_obj:
                matches_self = True
            elif is_obj_live(m_owner):
                other_live_owner = True

    for img in bpy.data.images:
        if img.get("hoy_water_managed_seq") and str(img.get("hoy_water_rig_id", "")) == existing_id:
            found_any = True
            img_owner = img.get("hoy_water_owner_obj")
            if img_owner is water_obj:
                matches_self = True
            elif is_obj_live(img_owner):
                other_live_owner = True

    if matches_self or not found_any or not other_live_owner:
        return existing_id, False

    # This water_obj is a duplicate whose rig_id belongs to another live owner.
    # Restore inherited managed material slot and remove copied managed spray/subsurf
    # modifiers BEFORE discarding ownership metadata (leaving managed_mat alive for owner).
    _restore_duplicate_water_slot(water_obj)
    for mod in find_all_managed_spray_modifiers(water_obj):
        water_obj.modifiers.remove(mod)
    for mod in find_all_managed_subsurf_modifiers(water_obj):
        water_obj.modifiers.remove(mod)

    new_rig_id = uuid.uuid4().hex
    water_obj[KEY_WATER_RIG_ID] = new_rig_id
    dup_keys = [
        k
        for k in (
            KEY_WATER_GOBO_OBJ,
            KEY_WATER_FLOOR_OBJ,
            KEY_WATER_SUN_OBJ,
            KEY_WATER_SUBSURF_UID,
            KEY_WATER_SPRAY_UID,
            KEY_WATER_ORIG_MAT,
            KEY_WATER_MANAGED_MAT,
            KEY_WATER_SLOT_IDX,
            KEY_WATER_SLOT_LINK,
            KEY_WATER_SLOT_WAS_EMPTY,
            KEY_WATER_ORIG_MESH,
            KEY_WATER_COPIED_MESH,
        )
        if not (k == KEY_WATER_SUBSURF_UID and has_stored_uid(water_obj, k) and has_water_subsurf_candidate(water_obj))
        and not (k == KEY_WATER_SPRAY_UID and has_stored_uid(water_obj, k) and has_managed_spray_candidate(water_obj))
    ]
    _del_keys(water_obj, tuple(dup_keys))
    return new_rig_id, True


def bind_floor_managed_material(floor_obj, water_obj, rig_id: str, managed_mat) -> list[str]:
    """Assign managed_mat to floor_obj safely with shared-mesh and slot isolation."""
    warnings: list[str] = []
    if floor_obj is None or floor_obj.type != "MESH":
        return warnings

    existing_rig_id = _get_prop(floor_obj, KEY_FLOOR_RIG_ID)
    existing_owner = _get_prop(floor_obj, KEY_FLOOR_OWNER_OBJ)
    already_bound_to_same = (existing_rig_id == rig_id and existing_owner is water_obj)

    if not already_bound_to_same:
        # If floor was previously bound to another owner, record nothing stale.
        if len(floor_obj.data.materials) == 0:
            orig_mesh = floor_obj.data
            if floor_obj.data.users > 1:
                copied_mesh = orig_mesh.copy()
                floor_obj.data = copied_mesh
                floor_obj[KEY_FLOOR_ORIG_MESH] = orig_mesh
                floor_obj[KEY_FLOOR_COPIED_MESH] = copied_mesh
            else:
                floor_obj[KEY_FLOOR_ORIG_MESH] = None
                floor_obj[KEY_FLOOR_COPIED_MESH] = None
            floor_obj.data.materials.append(None)
            slot_idx = 0
            floor_obj[KEY_FLOOR_ORIG_SLOT_IDX] = slot_idx
            floor_obj[KEY_FLOOR_ORIG_SLOT_LINK] = "DATA"
            floor_obj[KEY_FLOOR_ORIG_SLOT_WAS_EMPTY] = True
            floor_obj[KEY_FLOOR_ORIG_MAT] = None
        else:
            slot_idx = int(floor_obj.active_material_index)
            slot_idx = max(0, min(slot_idx, len(floor_obj.material_slots) - 1))
            slot = floor_obj.material_slots[slot_idx]
            orig_link = str(slot.link)
            orig_mat = slot.material
            floor_obj[KEY_FLOOR_ORIG_MESH] = None
            floor_obj[KEY_FLOOR_COPIED_MESH] = None
            floor_obj[KEY_FLOOR_ORIG_SLOT_IDX] = slot_idx
            floor_obj[KEY_FLOOR_ORIG_SLOT_LINK] = orig_link
            floor_obj[KEY_FLOOR_ORIG_SLOT_WAS_EMPTY] = (orig_mat is None)
            floor_obj[KEY_FLOOR_ORIG_MAT] = orig_mat
    else:
        slot_idx = int(_get_prop(floor_obj, KEY_FLOOR_ORIG_SLOT_IDX, 0))
        if slot_idx < 0 or slot_idx >= len(floor_obj.material_slots):
            if len(floor_obj.data.materials) == 0:
                if floor_obj.data.users > 1 and _get_prop(floor_obj, KEY_FLOOR_ORIG_MESH) is None:
                    orig_mesh = floor_obj.data
                    copied_mesh = orig_mesh.copy()
                    floor_obj.data = copied_mesh
                    floor_obj[KEY_FLOOR_ORIG_MESH] = orig_mesh
                    floor_obj[KEY_FLOOR_COPIED_MESH] = copied_mesh
                floor_obj.data.materials.append(None)
            slot_idx = max(0, min(slot_idx, len(floor_obj.material_slots) - 1))
            floor_obj[KEY_FLOOR_ORIG_SLOT_IDX] = slot_idx

    slot = floor_obj.material_slots[slot_idx]
    # Always isolate slot link to 'OBJECT' before assigning managed material.
    slot.link = "OBJECT"
    slot.material = managed_mat

    floor_obj[KEY_FLOOR_RIG_ID] = rig_id
    floor_obj[KEY_FLOOR_OWNER_OBJ] = water_obj
    floor_obj[KEY_FLOOR_MANAGED_MAT] = managed_mat
    return warnings


def bind_water_managed_material(water_obj, managed_mat) -> None:
    """Assign managed_mat to water_obj safely preserving original binding."""
    if water_obj is None or water_obj.type != "MESH":
        return

    if KEY_WATER_MANAGED_MAT not in water_obj:
        if len(water_obj.data.materials) == 0:
            if water_obj.data.users > 1:
                orig_mesh = water_obj.data
                copied_mesh = orig_mesh.copy()
                water_obj.data = copied_mesh
                water_obj[KEY_WATER_ORIG_MESH] = orig_mesh
                water_obj[KEY_WATER_COPIED_MESH] = copied_mesh
            else:
                water_obj[KEY_WATER_ORIG_MESH] = None
                water_obj[KEY_WATER_COPIED_MESH] = None
            water_obj.data.materials.append(None)
            slot_idx = 0
            water_obj[KEY_WATER_SLOT_IDX] = slot_idx
            water_obj[KEY_WATER_SLOT_LINK] = "DATA"
            water_obj[KEY_WATER_SLOT_WAS_EMPTY] = True
            water_obj[KEY_WATER_ORIG_MAT] = None
        else:
            slot_idx = max(0, min(int(water_obj.active_material_index), len(water_obj.material_slots) - 1))
            slot = water_obj.material_slots[slot_idx]
            water_obj[KEY_WATER_ORIG_MESH] = None
            water_obj[KEY_WATER_COPIED_MESH] = None
            water_obj[KEY_WATER_SLOT_IDX] = slot_idx
            water_obj[KEY_WATER_SLOT_LINK] = str(slot.link)
            water_obj[KEY_WATER_SLOT_WAS_EMPTY] = (slot.material is None)
            water_obj[KEY_WATER_ORIG_MAT] = slot.material
    else:
        slot_idx = int(_get_prop(water_obj, KEY_WATER_SLOT_IDX, 0))
        if len(water_obj.data.materials) == 0:
            water_obj.data.materials.append(None)
            slot_idx = 0
            water_obj[KEY_WATER_SLOT_IDX] = slot_idx
        slot_idx = max(0, min(slot_idx, len(water_obj.material_slots) - 1))

    slot = water_obj.material_slots[slot_idx]
    slot.link = "OBJECT"
    slot.material = managed_mat
    water_obj[KEY_WATER_MANAGED_MAT] = managed_mat


def restore_floor_binding(
    floor_obj,
    *,
    defer_sun_release: bool = False,
    freed_mats_out: list | None = None,
) -> tuple[bool, list[str]]:
    """Restore floor_obj's original material/slot cleanly while keeping isolated mesh copies."""
    warnings: list[str] = []
    if floor_obj is None:
        return False, warnings

    rig_id = _get_prop(floor_obj, KEY_FLOOR_RIG_ID)
    if not rig_id:
        return retire_floor_ll_metadata(floor_obj, defer_sun_release=defer_sun_release)

    sun_obj = _get_prop(floor_obj, KEY_FLOOR_SUN_OBJ)
    sun_recoverable = _sun_has_managed_ll(sun_obj)
    floor_owner = _get_prop(floor_obj, KEY_FLOOR_OWNER_OBJ)
    ll_owner = _get_prop(floor_obj, KEY_FLOOR_LL_OWNER_OBJ)
    ll_belongs_to_mat_owner = (
        (ll_owner is None) or (floor_owner is None) or (ll_owner is floor_owner)
    )

    managed_mat = _get_prop(floor_obj, KEY_FLOOR_MANAGED_MAT)
    orig_mat = _get_prop(floor_obj, KEY_FLOOR_ORIG_MAT)
    orig_slot_idx = int(_get_prop(floor_obj, KEY_FLOOR_ORIG_SLOT_IDX, 0))
    orig_slot_link = str(_get_prop(floor_obj, KEY_FLOOR_ORIG_SLOT_LINK, "DATA"))
    orig_was_empty = bool(_get_prop(floor_obj, KEY_FLOOR_ORIG_SLOT_WAS_EMPTY, False))
    orig_mesh = _get_prop(floor_obj, KEY_FLOOR_ORIG_MESH)

    restored = False
    if floor_obj.type == "MESH" and managed_mat is not None:
        if 0 <= orig_slot_idx < len(floor_obj.material_slots):
            slot = floor_obj.material_slots[orig_slot_idx]
            if slot.material is managed_mat:
                if orig_mesh is not None and floor_obj.data is not orig_mesh:
                    # Always keep isolated copied mesh so UV, attribute, and geometry edits survive.
                    slot.material = None
                    slot.link = orig_slot_link
                    _del_keys(floor_obj, (KEY_FLOOR_COPIED_MESH,))
                    if orig_was_empty and len(floor_obj.data.materials) == 1 and floor_obj.data.materials[0] is None and floor_obj.data.users == 1:
                        floor_obj.data.materials.clear()
                    elif not orig_was_empty and floor_obj.data.users == 1:
                        if orig_slot_idx < len(floor_obj.material_slots):
                            floor_obj.material_slots[orig_slot_idx].material = orig_mat
                    warnings.append(
                        f"Retained isolated mesh copy '{floor_obj.data.name}' on floor "
                        f"'{floor_obj.name}' to preserve any user edits."
                    )
                    restored = True
                elif orig_was_empty:
                    slot.material = None
                    slot.link = orig_slot_link
                    restored = True
                else:
                    if orig_slot_link == "OBJECT":
                        slot.link = "OBJECT"
                        slot.material = orig_mat
                    else:
                        # Clear OBJECT-slot reference first so managed_mat.users drops to 0.
                        slot.material = None
                        slot.link = "DATA"
                        if floor_obj.data.users == 1:
                            slot.material = orig_mat
                    restored = True
            else:
                warnings.append(
                    f"Preserved manual material edit on floor '{floor_obj.name}' slot {orig_slot_idx}."
                )
        else:
            warnings.append(
                f"Skipped restoring missing material slot {orig_slot_idx} on floor '{floor_obj.name}'."
            )

    if ll_belongs_to_mat_owner:
        if not defer_sun_release and sun_recoverable:
            warnings.extend(
                ll_mod.release_sun_floor_exclusion(
                    sun_obj,
                    floor_obj=floor_obj,
                    owner_obj=(floor_owner or ll_owner),
                    rig_id=(str(rig_id) if rig_id else None),
                )
            )
        keys_to_clear = _FLOOR_MAT_KEYS if (defer_sun_release and sun_recoverable) else _FLOOR_KEYS
    else:
        keys_to_clear = _FLOOR_MAT_KEYS

    _del_keys(floor_obj, keys_to_clear)
    if managed_mat is not None:
        if freed_mats_out is not None:
            freed_mats_out.append(managed_mat)
        else:
            _remove_mat_if_unused(managed_mat)
    return restored, warnings


def is_managed_spray_group(ng) -> bool:
    """Return True for current or legacy (4593378) managed HoY splash-spray node groups."""
    if ng is None or not bool(ng.get("hoy_water_managed_ng")):
        return False
    kind = ng.get("hoy_water_group_kind")
    if kind == "spray":
        return True
    # Legacy 4593378 spray groups lack hoy_water_group_kind but carry boundary mode + name prefix.
    return (
        kind is None
        and ng.get("hoy_water_boundary_mode") in ("periodic", "bounded")
        and str(getattr(ng, "name", "")).startswith("HoY_GN_SplashSpray")
    )


def parse_uid_int(val) -> int | None:
    """Accept exact integer UIDs (excluding bool, floats, and non-canonical strings); return None if invalid."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, numbers.Integral):
        return int(val)
    if isinstance(val, str):
        if not val or not val.isascii():
            return None
        digits = val[1:] if val[0] == "-" else val
        if not digits or not digits.isdigit():
            return None
        try:
            n = int(val, 10)
        except (ValueError, OverflowError):
            return None
        return n if str(n) == val else None
    return None


def has_stored_uid(obj, key: str) -> bool:
    """Return True when obj stores key (covering malformed, fractional, and stale integer UIDs)."""
    if obj is None:
        return False
    try:
        return key in obj
    except Exception:  # noqa: BLE001
        return True


def has_water_subsurf_candidate(water_obj) -> bool:
    if water_obj is None:
        return False
    return any(
        m.type == "SUBSURF"
        and m.subdivision_type == "SIMPLE"
        and m.name.startswith("HoY_Water_Subsurf")
        for m in water_obj.modifiers
    )


def has_managed_spray_candidate(water_obj) -> bool:
    if water_obj is None:
        return False
    return any(
        m.type == "NODES" and is_managed_spray_group(getattr(m, "node_group", None))
        for m in water_obj.modifiers
    )


def find_all_managed_subsurf_modifiers(water_obj) -> list:
    if water_obj is None:
        return []
    target_uid = parse_uid_int(_get_prop(water_obj, KEY_WATER_SUBSURF_UID))
    if target_uid is None:
        return []
    return [
        mod
        for mod in water_obj.modifiers
        if (
            mod.type == "SUBSURF"
            and mod.name.startswith("HoY_Water_Subsurf")
            and parse_uid_int(getattr(mod, "persistent_uid", None)) == target_uid
        )
    ]


def find_managed_subsurf_modifier(water_obj):
    mods = find_all_managed_subsurf_modifiers(water_obj)
    return mods[0] if mods else None


def remove_managed_subsurf_modifier(water_obj) -> bool:
    mods = find_all_managed_subsurf_modifiers(water_obj)
    if mods:
        for mod in mods:
            water_obj.modifiers.remove(mod)
        _del_keys(water_obj, (KEY_WATER_SUBSURF_UID,))
        return True
    if not has_water_subsurf_candidate(water_obj):
        _del_keys(water_obj, (KEY_WATER_SUBSURF_UID,))
    return False


def find_all_managed_spray_modifiers(water_obj) -> list:
    if water_obj is None:
        return []
    target_uid = parse_uid_int(_get_prop(water_obj, KEY_WATER_SPRAY_UID))
    if target_uid is None:
        return []
    return [
        mod
        for mod in water_obj.modifiers
        if (
            mod.type == "NODES"
            and parse_uid_int(getattr(mod, "persistent_uid", None)) == target_uid
            and is_managed_spray_group(getattr(mod, "node_group", None))
        )
    ]


def find_managed_spray_modifier(water_obj):
    mods = find_all_managed_spray_modifiers(water_obj)
    return mods[0] if mods else None


def remove_managed_spray_modifier(water_obj) -> bool:
    mods = find_all_managed_spray_modifiers(water_obj)
    if mods:
        for mod in mods:
            water_obj.modifiers.remove(mod)
        _del_keys(water_obj, (KEY_WATER_SPRAY_UID,))
        return True
    if not has_managed_spray_candidate(water_obj):
        _del_keys(water_obj, (KEY_WATER_SPRAY_UID,))
    return False


def restore_water_binding(water_obj) -> tuple[bool, list[str]]:
    """Restore water_obj's original material and remove managed SUBSURF modifier."""
    warnings: list[str] = []
    if water_obj is None:
        return False, warnings

    managed_mat = _get_prop(water_obj, KEY_WATER_MANAGED_MAT)
    orig_mat = _get_prop(water_obj, KEY_WATER_ORIG_MAT)
    slot_idx = int(_get_prop(water_obj, KEY_WATER_SLOT_IDX, 0))
    orig_link = str(_get_prop(water_obj, KEY_WATER_SLOT_LINK, "DATA"))
    orig_was_empty = bool(_get_prop(water_obj, KEY_WATER_SLOT_WAS_EMPTY, False))
    orig_mesh = _get_prop(water_obj, KEY_WATER_ORIG_MESH)

    restored = False
    if water_obj.type == "MESH" and managed_mat is not None:
        if 0 <= slot_idx < len(water_obj.material_slots):
            slot = water_obj.material_slots[slot_idx]
            if slot.material is managed_mat:
                if orig_mesh is not None and water_obj.data is not orig_mesh:
                    # Always keep isolated copied mesh so UV, attribute, and geometry edits survive.
                    slot.material = None
                    slot.link = orig_link
                    _del_keys(water_obj, (KEY_WATER_COPIED_MESH,))
                    if orig_was_empty and len(water_obj.data.materials) == 1 and water_obj.data.materials[0] is None and water_obj.data.users == 1:
                        water_obj.data.materials.clear()
                    elif not orig_was_empty and water_obj.data.users == 1:
                        if slot_idx < len(water_obj.material_slots):
                            water_obj.material_slots[slot_idx].material = orig_mat
                    warnings.append(
                        f"Retained isolated mesh copy '{water_obj.data.name}' on water "
                        f"'{water_obj.name}' to preserve any user edits."
                    )
                    restored = True
                elif orig_was_empty:
                    slot.material = None
                    slot.link = orig_link
                    restored = True
                elif orig_link == "OBJECT":
                    slot.link = "OBJECT"
                    slot.material = orig_mat
                    restored = True
                else:
                    # Clear OBJECT-slot reference first so managed_mat.users drops to 0.
                    slot.material = None
                    slot.link = "DATA"
                    if water_obj.data.users == 1:
                        slot.material = orig_mat
                    restored = True
            else:
                warnings.append(
                    f"Preserved manual material edit on water '{water_obj.name}' slot {slot_idx}."
                )

    remove_managed_subsurf_modifier(water_obj)
    remove_managed_spray_modifier(water_obj)
    _del_keys(water_obj, (KEY_WATER_MANAGED_MAT, KEY_WATER_ORIG_MESH, KEY_WATER_COPIED_MESH))
    _remove_mat_if_unused(managed_mat)
    return restored, warnings


def find_rig_objects_for_id(rig_id: str) -> tuple[list, list]:
    """Return (floor_objs, gobo_objs) tagged with rig_id."""
    floors = []
    gobos = []
    for obj in bpy.data.objects:
        if _get_prop(obj, KEY_FLOOR_RIG_ID) == rig_id:
            floors.append(obj)
        if _get_prop(obj, KEY_GOBO_RIG_ID) == rig_id:
            gobos.append(obj)
    return floors, gobos


def has_orphaned_rigs() -> bool:
    """Strictly read-only check for any orphaned managed floor, gobo, or sun Light Linking."""
    for obj in bpy.data.objects:
        if _get_prop(obj, KEY_FLOOR_RIG_ID):
            owner = _get_prop(obj, KEY_FLOOR_OWNER_OBJ)
            if not is_obj_live(owner):
                return True
        if any(k in obj for k in _FLOOR_LL_KEYS):
            if not is_obj_live(_get_prop(obj, KEY_FLOOR_LL_OWNER_OBJ)):
                return True
        if _get_prop(obj, KEY_GOBO_RIG_ID):
            owner = _get_prop(obj, KEY_GOBO_OWNER_OBJ)
            if not is_obj_live(owner):
                return True
        if _sun_has_managed_ll(obj):
            if not ll_mod._has_active_gobo_for_sun(obj):
                return True
            if ll_mod.find_unbacked_sun_floors(obj):
                return True
        # Cheap IDProp-only check for orphaned receiver slot backups.
        rec_cnt = int(_get_prop(obj, KEY_RECV_SLOT_COUNT, 0) or 0)
        if rec_cnt > 0:
            for ri in range(rec_cnt):
                if not is_obj_live(_get_prop(obj, f"hoy_water_recv_s{ri}_owner_obj")):
                    return True
        elif KEY_RECV_RIG_ID in obj:
            if not is_obj_live(_get_prop(obj, KEY_RECV_OWNER_OBJ)):
                return True
    for mat in bpy.data.materials:
        if _get_prop(mat, KEY_MAT_SPLICE_RIG_ID) and not is_obj_live(
            _get_prop(mat, KEY_MAT_SPLICE_OWNER)
        ):
            return True
        if (
            bool(_get_prop(mat, KEY_MAT_ISOLATED_COPY))
            and bool(_get_prop(mat, KEY_MAT_MANAGED))
            and getattr(mat, "users", 1) == 0
        ):
            return True
    for ng in bpy.data.node_groups:
        if (
            bool(_get_prop(ng, "hoy_water_managed_ng"))
            and _get_prop(ng, "hoy_water_group_kind") == "caustic_splice"
            and getattr(ng, "users", 1) == 0
        ):
            return True
    from . import fountain_rigs

    if fountain_rigs.has_orphaned_splash_objects():
        return True
    return False


def reconcile_orphaned_rigs(scene=None, *, _restored_floors: set | None = None) -> dict:
    """Clean up orphaned gobo lights, restore orphaned floor bindings, and reconcile suns."""
    del scene  # Operates across bpy.data so unlinked/deleted owners are always caught.
    restored_set = _restored_floors if _restored_floors is not None else set()
    stats = {
        "floors_restored": 0,
        "gobos_removed": 0,
        "suns_reconciled": 0,
        "materials_unspliced": 0,
        "warnings": [],
    }

    affected_suns: list = []
    sun_retiring_floors: dict = {}

    def _track_sun_floor(sun_obj, floor_obj=None) -> None:
        if sun_obj is None:
            return
        if sun_obj not in affected_suns:
            affected_suns.append(sun_obj)
        bucket = sun_retiring_floors.setdefault(sun_obj, [])
        if floor_obj is not None and floor_obj not in bucket:
            bucket.append(floor_obj)

    # 1. Remove orphaned gobo objects first so sun active-gobo checks reflect their removal.
    orphan_gobos = []
    for obj in list(bpy.data.objects):
        rig_id = _get_prop(obj, KEY_GOBO_RIG_ID)
        if not rig_id:
            continue
        owner = _get_prop(obj, KEY_GOBO_OWNER_OBJ)
        floor = _get_prop(obj, KEY_GOBO_FLOOR_OBJ)
        if not is_obj_live(owner):
            orphan_gobos.append(obj)
        elif floor is not None and not is_obj_live(floor):
            _del_keys(obj, (KEY_GOBO_FLOOR_OBJ,))

    removed_gobos: list = []
    for gobo_obj in orphan_gobos:
        gobo_sun = _get_prop(gobo_obj, KEY_GOBO_SUN_OBJ)
        gobo_floor = _get_prop(gobo_obj, KEY_GOBO_FLOOR_OBJ)
        _track_sun_floor(gobo_sun, gobo_floor)
        removed_gobos.append(gobo_obj)
        _remove_obj_and_light(gobo_obj)
        stats["gobos_removed"] += 1

    # 2. Restore orphaned material floor bindings & retire LL-only metadata independently (O(N)).
    orphan_mat_floors = []
    orphan_ll_floors = []
    for obj in list(bpy.data.objects):
        mat_owner = _get_prop(obj, KEY_FLOOR_OWNER_OBJ)
        ll_owner = _get_prop(obj, KEY_FLOOR_LL_OWNER_OBJ)
        mat_orphan = bool(_get_prop(obj, KEY_FLOOR_RIG_ID)) and not is_obj_live(mat_owner)
        ll_orphan = any(k in obj for k in _FLOOR_LL_KEYS) and not is_obj_live(ll_owner)
        if mat_orphan:
            orphan_mat_floors.append(obj)
        if ll_orphan and not (
            mat_orphan and (ll_owner is None or mat_owner is None or ll_owner is mat_owner)
        ):
            orphan_ll_floors.append(obj)

    for floor_obj in orphan_mat_floors:
        mat_owner = _get_prop(floor_obj, KEY_FLOOR_OWNER_OBJ)
        ll_owner = _get_prop(floor_obj, KEY_FLOOR_LL_OWNER_OBJ)
        if (ll_owner is None) or (mat_owner is None) or (ll_owner is mat_owner):
            sun_obj = _get_prop(floor_obj, KEY_FLOOR_SUN_OBJ)
            _track_sun_floor(sun_obj, floor_obj)
        restored, warns = restore_floor_binding(floor_obj, defer_sun_release=True)
        if restored:
            restored_set.add(floor_obj)
        stats["warnings"].extend(warns)

    for floor_obj in orphan_ll_floors:
        sun_obj = _get_prop(floor_obj, KEY_FLOOR_SUN_OBJ)
        _track_sun_floor(sun_obj, floor_obj)
        retired, warns = retire_floor_ll_metadata(floor_obj, defer_sun_release=True)
        if retired:
            restored_set.add(floor_obj)
        stats["warnings"].extend(warns)

    # 3. Group by sun_obj: revert ALL retiring + unbacked floors BEFORE final manual-edit check.
    for obj in list(bpy.data.objects):
        if _sun_has_managed_ll(obj):
            _track_sun_floor(obj, None)

    for sun_obj in affected_suns:
        if not _sun_has_managed_ll(sun_obj):
            continue
        floors_to_release = list(sun_retiring_floors.get(sun_obj, ()))
        for uf in ll_mod.find_unbacked_sun_floors(sun_obj, exclude_gobos=removed_gobos):
            if uf not in floors_to_release:
                floors_to_release.append(uf)
        if floors_to_release or not ll_mod._has_active_gobo_for_sun(sun_obj, exclude_gobos=removed_gobos):
            warns = ll_mod.release_sun_floors_batch(
                sun_obj,
                floors_to_release,
                exclude_gobos=removed_gobos,
                reverted_out=restored_set,
            )
            stats["suns_reconciled"] += 1
            stats["warnings"].extend(warns)

    # 4. Clear stale floor/gobo/sun pointers on live water objects whose targets were deleted/unlinked.
    for obj in bpy.data.objects:
        if not is_obj_live(obj):
            continue
        if not _get_prop(obj, KEY_WATER_RIG_ID):
            continue
        for key in (KEY_WATER_FLOOR_OBJ, KEY_WATER_GOBO_OBJ, KEY_WATER_SUN_OBJ):
            if key in obj:
                ref = _get_prop(obj, key)
                if ref is not None and not is_obj_live(ref):
                    _del_keys(obj, (key,))

    # 4.5 Restore orphaned receiver slot backups BEFORE checking material user counts.
    freed_recv_mats: list = []
    for obj in list(bpy.data.objects):
        if KEY_RECV_SLOT_COUNT in obj or KEY_RECV_RIG_ID in obj:
            _cnt, fm, warns = restore_receiver_slots(obj, require_dead_owner=True)
            freed_recv_mats.extend(fm)
            stats["warnings"].extend(warns)

    # 4.6 Unsplice orphaned caustic-spliced materials (owner dead/missing).
    from . import _caustic_splice as cs_mod

    for mat in list(bpy.data.materials):
        s_rig = _get_prop(mat, KEY_MAT_SPLICE_RIG_ID)
        if not s_rig:
            continue
        s_owner = _get_prop(mat, KEY_MAT_SPLICE_OWNER)
        if not is_obj_live(s_owner):
            unspliced, u_warns = cs_mod.unsplice_caustics_from_material(
                mat, rig_id=str(s_rig), owner_obj=None, check_owner=False
            )
            stats["warnings"].extend(u_warns)
            if unspliced:
                stats["materials_unspliced"] += 1

    # 5. Purge any orphaned 0-user managed materials & splice node groups left behind by deleted owners.
    for mat in freed_recv_mats:
        try:
            if bool(mat.get(KEY_MAT_MANAGED)) and mat.users == 0:
                bpy.data.materials.remove(mat)
        except ReferenceError:
            pass
    for mat in list(bpy.data.materials):
        if mat.get("hoy_water_managed_mat") and mat.users == 0:
            bpy.data.materials.remove(mat)
    for ng in list(bpy.data.node_groups):
        _remove_ng_if_unused(ng)

    from . import fountain_rigs

    stats["splashes_removed"] = fountain_rigs.reconcile_orphaned_splash_objects()
    stats["floors_restored"] = len(restored_set)
    return stats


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
        rig_id = _get_prop(water_obj, KEY_WATER_RIG_ID)
        affected_suns: list = []
        sun_retiring_floors: dict = {}

        def _track_sun_floor(s_obj, f_obj=None) -> None:
            if s_obj is None:
                return
            if s_obj not in affected_suns:
                affected_suns.append(s_obj)
            bucket = sun_retiring_floors.setdefault(s_obj, [])
            if f_obj is not None and f_obj not in bucket:
                bucket.append(f_obj)

        mat_target_floors = []
        target_gobos = []
        if rig_id:
            all_floors, all_gobos = find_rig_objects_for_id(str(rig_id))
            mat_target_floors = [
                f for f in all_floors
                if _get_prop(f, KEY_FLOOR_OWNER_OBJ) is water_obj
            ]
            target_gobos = [
                g for g in all_gobos
                if _get_prop(g, KEY_GOBO_OWNER_OBJ) is water_obj
            ]
        else:
            f_ptr = _get_prop(water_obj, KEY_WATER_FLOOR_OBJ)
            g_ptr = _get_prop(water_obj, KEY_WATER_GOBO_OBJ)
            if f_ptr is not None and _get_prop(f_ptr, KEY_FLOOR_OWNER_OBJ) in (None, water_obj):
                mat_target_floors.append(f_ptr)
            if g_ptr is not None:
                target_gobos.append(g_ptr)

        mat_target_set = set(mat_target_floors)

        if floor_obj is not None and floor_obj not in mat_target_set:
            try:
                check_floor_owner_conflict(floor_obj, water_obj)
            except ValueError:
                stats["warnings"].append(
                    f"Skipped detaching floor '{floor_obj.name}' because it belongs to another active water rig."
                )
            else:
                if not _get_prop(floor_obj, KEY_FLOOR_RIG_ID) or _get_prop(floor_obj, KEY_FLOOR_OWNER_OBJ) is water_obj:
                    mat_target_floors.append(floor_obj)
                    mat_target_set.add(floor_obj)

        # Keep LL-only survivor floors strictly separate so we never clobber another rig's material.
        ll_only_target_floors = []
        ll_only_set = set()
        for obj in bpy.data.objects:
            if _get_prop(obj, KEY_FLOOR_LL_OWNER_OBJ) is water_obj and obj not in mat_target_set:
                ll_only_target_floors.append(obj)
                ll_only_set.add(obj)

        removed_gobos: list = []
        for gobo in list(target_gobos):
            gobo_sun = _get_prop(gobo, KEY_GOBO_SUN_OBJ)
            gobo_floor = _get_prop(gobo, KEY_GOBO_FLOOR_OBJ)
            if (
                gobo_floor is not None
                and is_obj_live(gobo_floor)
                and gobo_floor not in mat_target_set
                and gobo_floor not in ll_only_set
                and _get_prop(gobo_floor, KEY_FLOOR_LL_OWNER_OBJ) is water_obj
            ):
                ll_only_target_floors.append(gobo_floor)
                ll_only_set.add(gobo_floor)
            _track_sun_floor(gobo_sun, gobo_floor)
            removed_gobos.append(gobo)
            _remove_obj_and_light(gobo)
            stats["gobos_removed"] += 1

        for f_obj in list(mat_target_floors):
            if _get_prop(f_obj, KEY_FLOOR_LL_OWNER_OBJ) in (None, water_obj):
                f_sun = _get_prop(f_obj, KEY_FLOOR_SUN_OBJ)
                _track_sun_floor(f_sun, f_obj)
            restored, warns = restore_floor_binding(f_obj, defer_sun_release=True)
            if restored:
                restored_floors.add(f_obj)
            stats["warnings"].extend(warns)

        for f_obj in list(ll_only_target_floors):
            f_sun = _get_prop(f_obj, KEY_FLOOR_SUN_OBJ)
            _track_sun_floor(f_sun, f_obj)
            restored, warns = retire_floor_ll_metadata(f_obj, defer_sun_release=True)
            if restored:
                restored_floors.add(f_obj)
            stats["warnings"].extend(warns)

        sun_ptr = _get_prop(water_obj, KEY_WATER_SUN_OBJ)
        _track_sun_floor(sun_ptr, None)

        for sun_obj in affected_suns:
            if not _sun_has_managed_ll(sun_obj):
                continue
            floors_to_release = list(sun_retiring_floors.get(sun_obj, ()))
            for uf in ll_mod.find_unbacked_sun_floors(sun_obj, exclude_gobos=removed_gobos):
                if uf not in floors_to_release:
                    floors_to_release.append(uf)
            warns = ll_mod.release_sun_floors_batch(
                sun_obj,
                floors_to_release,
                exclude_gobos=removed_gobos,
                reverted_out=restored_floors,
            )
            stats["suns_reconciled"] += 1
            stats["warnings"].extend(warns)

        # Restore isolated receiver slots & unsplice materials corroborated by rig_id + owner_obj.
        freed_recv_mats: list = []
        if rig_id:
            for obj in list(bpy.data.objects):
                if KEY_RECV_SLOT_COUNT in obj or KEY_RECV_RIG_ID in obj:
                    _cnt, fm, warns = restore_receiver_slots(
                        obj, rig_id=str(rig_id), owner_obj=water_obj
                    )
                    freed_recv_mats.extend(fm)
                    stats["warnings"].extend(warns)

            from . import _caustic_splice as cs_mod

            for mat in list(bpy.data.materials):
                if (
                    str(_get_prop(mat, KEY_MAT_SPLICE_RIG_ID, "")) == str(rig_id)
                    and _get_prop(mat, KEY_MAT_SPLICE_OWNER) is water_obj
                ):
                    unspliced, u_warns = cs_mod.unsplice_caustics_from_material(
                        mat, rig_id=str(rig_id), owner_obj=water_obj, check_owner=True
                    )
                    stats["warnings"].extend(u_warns)
                    if unspliced:
                        stats["materials_unspliced"] += 1

        from . import fountain_rigs

        fountain_rigs.remove_impact_contact_rig(water_obj)
        restored_w, warns_w = restore_water_binding(water_obj)
        if restored_w:
            stats["waters_restored"] += 1
        stats["warnings"].extend(warns_w)

        for mat in freed_recv_mats:
            try:
                if bool(mat.get(KEY_MAT_MANAGED)) and mat.users == 0:
                    bpy.data.materials.remove(mat)
            except ReferenceError:
                pass
        for ng in list(bpy.data.node_groups):
            _remove_ng_if_unused(ng)

        keys_to_del = tuple(
            k
            for k in _WATER_KEYS
            if not (k == KEY_WATER_SUBSURF_UID and has_stored_uid(water_obj, k) and has_water_subsurf_candidate(water_obj))
            and not (k == KEY_WATER_SPRAY_UID and has_stored_uid(water_obj, k) and has_managed_spray_candidate(water_obj))
        )
        _del_keys(water_obj, keys_to_del)

    elif floor_obj is not None:
        try:
            check_floor_owner_conflict(floor_obj, None)
        except ValueError:
            stats["warnings"].append(
                f"Skipped detaching floor '{floor_obj.name}' because it belongs to an active water rig."
            )
        else:
            sun_obj = _get_prop(floor_obj, KEY_FLOOR_SUN_OBJ)
            restored, warns = restore_floor_binding(floor_obj, defer_sun_release=True)
            if restored:
                restored_floors.add(floor_obj)
            stats["warnings"].extend(warns)
            if _sun_has_managed_ll(sun_obj):
                floors_to_release = [floor_obj]
                for uf in ll_mod.find_unbacked_sun_floors(sun_obj):
                    if uf not in floors_to_release:
                        floors_to_release.append(uf)
                stats["warnings"].extend(
                    ll_mod.release_sun_floors_batch(
                        sun_obj,
                        floors_to_release,
                        reverted_out=restored_floors,
                    )
                )
                stats["suns_reconciled"] += 1

    if reconcile_orphans:
        rec = reconcile_orphaned_rigs(scene=scene, _restored_floors=restored_floors)
        stats["gobos_removed"] += rec["gobos_removed"]
        stats["suns_reconciled"] += rec["suns_reconciled"]
        stats["materials_unspliced"] += rec.get("materials_unspliced", 0)
        stats["warnings"].extend(rec["warnings"])

    stats["floors_restored"] = len(restored_floors)
    return stats
