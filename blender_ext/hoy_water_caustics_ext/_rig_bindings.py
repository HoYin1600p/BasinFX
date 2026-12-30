"""Floor, water, and receiver slot binding/restoration helpers for rig ownership."""

from __future__ import annotations

import uuid

import bpy

from . import _rig_ownership as own_mod


def _filter_removable_water_keys(water_obj, keys: tuple[str, ...]) -> tuple[str, ...]:
    """Drop water keys that still hold an unresolved UID with a matching live candidate modifier."""
    return tuple(
        k
        for k in keys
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


def retire_floor_ll_metadata(
    floor_obj,
    *,
    defer_sun_release: bool = False,
) -> tuple[bool, list[str]]:
    """Retire only Light Linking metadata on floor_obj without touching material ownership."""
    if floor_obj is None or not any(k in floor_obj for k in own_mod._FLOOR_LL_KEYS):
        return False, []
    sun_obj = own_mod._get_prop(floor_obj, own_mod.KEY_FLOOR_SUN_OBJ)
    if not own_mod._sun_has_managed_ll(sun_obj):
        own_mod._del_keys(floor_obj, own_mod._FLOOR_LL_KEYS)
        return True, []
    if not defer_sun_release:
        ll_owner = own_mod._get_prop(floor_obj, own_mod.KEY_FLOOR_LL_OWNER_OBJ)
        ll_rig_id = own_mod._get_prop(floor_obj, own_mod.KEY_FLOOR_LL_RIG_ID)
        warnings = own_mod.ll_mod.release_sun_floor_exclusion(
            sun_obj,
            floor_obj=floor_obj,
            owner_obj=ll_owner,
            rig_id=(str(ll_rig_id) if ll_rig_id else None),
        )
        return True, warnings
    return True, []


def restore_slot_material(
    obj,
    slot_idx: int,
    *,
    orig_link: str,
    orig_was_empty: bool,
    orig_mat,
) -> None:
    """Restore a receiver material slot without mutating shared mesh datablocks."""
    slot = obj.material_slots[slot_idx]
    if orig_was_empty:
        slot.material = None
        slot.link = orig_link
        return
    if orig_link == "OBJECT":
        slot.link = "OBJECT"
        slot.material = orig_mat
        return
    slot.material = None
    slot.link = "DATA"
    if getattr(obj.data, "users", 1) == 1:
        slot.material = orig_mat
        return
    data_mat = obj.data.materials[slot_idx] if slot_idx < len(obj.data.materials) else None
    if data_mat is not orig_mat:
        slot.link = "OBJECT"
        slot.material = orig_mat


def _read_receiver_slot_entry(obj, ri: int) -> dict:
    p = f"hoy_water_recv_s{ri}_"
    return {
        "rig_id": own_mod._get_prop(obj, f"{p}rig_id"),
        "owner_obj": own_mod._get_prop(obj, f"{p}owner_obj"),
        "idx": int(own_mod._get_prop(obj, f"{p}idx", -1)),
        "link": str(own_mod._get_prop(obj, f"{p}link", "DATA")),
        "was_empty": bool(own_mod._get_prop(obj, f"{p}was_empty", False)),
        "orig_mat": own_mod._get_prop(obj, f"{p}orig_mat"),
        "copied_mat": own_mod._get_prop(obj, f"{p}copied_mat"),
    }


def _should_restore_receiver_entry(
    entry: dict,
    *,
    rig_id: str | None,
    owner_obj,
    require_dead_owner: bool,
) -> bool:
    if require_dead_owner:
        return not own_mod.is_obj_live(entry["owner_obj"])
    id_match = rig_id is None or str(entry["rig_id"] or "") == str(rig_id)
    owner_match = owner_obj is None or entry["owner_obj"] is owner_obj
    return id_match and owner_match


def _restore_receiver_entry_slot(obj, entry: dict) -> tuple[int, list[str]]:
    if getattr(obj, "type", None) != "MESH" or entry["copied_mat"] is None:
        return 0, []
    e_idx = entry["idx"]
    if not (0 <= e_idx < len(obj.material_slots)):
        return 0, [f"Skipped restoring missing material slot {e_idx} on receiver '{obj.name}'."]
    if obj.material_slots[e_idx].material is not entry["copied_mat"]:
        return 0, [f"Preserved manual material edit on receiver '{obj.name}' slot {e_idx}."]
    restore_slot_material(
        obj,
        e_idx,
        orig_link=entry["link"],
        orig_was_empty=entry["was_empty"],
        orig_mat=entry["orig_mat"],
    )
    return 1, []


def write_receiver_slot_entries(obj, prev_count: int, kept_entries: list[dict]) -> None:
    """Clear all existing receiver slot keys before rewriting kept entries."""
    for ri in range(prev_count):
        p = f"hoy_water_recv_s{ri}_"
        own_mod._del_keys(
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
    if not kept_entries:
        own_mod._del_keys(
            obj,
            (own_mod.KEY_RECV_RIG_ID, own_mod.KEY_RECV_OWNER_OBJ, own_mod.KEY_RECV_SLOT_COUNT),
        )
        return
    for ni, ent in enumerate(kept_entries):
        p = f"hoy_water_recv_s{ni}_"
        obj[f"{p}idx"] = int(ent["idx"])
        obj[f"{p}link"] = str(ent["link"])
        obj[f"{p}was_empty"] = bool(ent["was_empty"])
        obj[f"{p}orig_mat"] = ent["orig_mat"]
        obj[f"{p}copied_mat"] = ent["copied_mat"]
        obj[f"{p}rig_id"] = str(ent["rig_id"]) if ent["rig_id"] is not None else ""
        obj[f"{p}owner_obj"] = ent["owner_obj"]
    obj[own_mod.KEY_RECV_SLOT_COUNT] = len(kept_entries)
    obj[own_mod.KEY_RECV_RIG_ID] = str(kept_entries[0]["rig_id"] or "")
    obj[own_mod.KEY_RECV_OWNER_OBJ] = kept_entries[0]["owner_obj"]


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
    rec_cnt = int(own_mod._get_prop(obj, own_mod.KEY_RECV_SLOT_COUNT, 0) or 0)
    if rec_cnt <= 0:
        if (
            rig_id is None
            and owner_obj is None
            and require_dead_owner
            and not own_mod.is_obj_live(own_mod._get_prop(obj, own_mod.KEY_RECV_OWNER_OBJ))
        ):
            own_mod._del_keys(
                obj,
                (own_mod.KEY_RECV_RIG_ID, own_mod.KEY_RECV_OWNER_OBJ, own_mod.KEY_RECV_SLOT_COUNT),
            )
        return 0, freed_mats, warnings

    restored_count = 0
    kept_entries: list[dict] = []
    for ri in range(rec_cnt):
        entry = _read_receiver_slot_entry(obj, ri)
        if not _should_restore_receiver_entry(
            entry,
            rig_id=rig_id,
            owner_obj=owner_obj,
            require_dead_owner=require_dead_owner,
        ):
            kept_entries.append(entry)
            continue
        r_inc, r_warns = _restore_receiver_entry_slot(obj, entry)
        restored_count += r_inc
        warnings.extend(r_warns)
        if entry["copied_mat"] is not None:
            freed_mats.append(entry["copied_mat"])

    write_receiver_slot_entries(obj, rec_cnt, kept_entries)
    return restored_count, freed_mats, warnings


def _restore_duplicate_water_slot(water_obj) -> None:
    """Restore inherited managed material slot on a duplicated water object before clearing metadata."""
    if water_obj is None or getattr(water_obj, "type", None) != "MESH":
        return
    managed_mat = own_mod._get_prop(water_obj, own_mod.KEY_WATER_MANAGED_MAT)
    if managed_mat is None:
        return
    orig_mat = own_mod._get_prop(water_obj, own_mod.KEY_WATER_ORIG_MAT)
    slot_idx = int(own_mod._get_prop(water_obj, own_mod.KEY_WATER_SLOT_IDX, 0))
    orig_link = str(own_mod._get_prop(water_obj, own_mod.KEY_WATER_SLOT_LINK, "DATA"))
    orig_was_empty = bool(own_mod._get_prop(water_obj, own_mod.KEY_WATER_SLOT_WAS_EMPTY, False))
    if not (0 <= slot_idx < len(water_obj.material_slots)):
        return
    slot = water_obj.material_slots[slot_idx]
    if slot.material is not managed_mat:
        return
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
                slot.material = orig_mat
        elif orig_link == "OBJECT":
            slot.material = None if orig_was_empty else orig_mat
        elif orig_was_empty:
            slot.material = None
            if water_obj.data.users == 1 and data_mat is None:
                slot.link = "DATA"
    elif water_obj.data.users > 1:
        slot.link = "OBJECT"
        slot.material = None if orig_was_empty else orig_mat
    else:
        slot.material = None if orig_was_empty else orig_mat


def _classify_owner(owner, water_obj) -> tuple[bool, bool]:
    if owner is water_obj:
        return True, False
    if own_mod.is_obj_live(owner):
        return False, True
    return False, False


def _scan_rig_id_references(existing_id: str, water_obj) -> tuple[bool, bool, bool]:
    found_any = False
    matches_self = False
    other_live_owner = False

    def _merge(owner) -> None:
        nonlocal found_any, matches_self, other_live_owner
        found_any = True
        self_hit, other_hit = _classify_owner(owner, water_obj)
        matches_self = matches_self or self_hit
        other_live_owner = other_live_owner or other_hit

    for obj in bpy.data.objects:
        if own_mod._get_prop(obj, own_mod.KEY_FLOOR_RIG_ID) == existing_id:
            _merge(own_mod._get_prop(obj, own_mod.KEY_FLOOR_OWNER_OBJ))
        if own_mod._get_prop(obj, own_mod.KEY_GOBO_RIG_ID) == existing_id:
            _merge(own_mod._get_prop(obj, own_mod.KEY_GOBO_OWNER_OBJ))
        if (
            obj is not water_obj
            and own_mod.is_obj_live(obj)
            and own_mod._get_prop(obj, own_mod.KEY_WATER_RIG_ID) == existing_id
        ):
            found_any = True
            other_live_owner = True
        rec_cnt = int(own_mod._get_prop(obj, own_mod.KEY_RECV_SLOT_COUNT, 0) or 0)
        for ri in range(rec_cnt):
            if str(own_mod._get_prop(obj, f"hoy_water_recv_s{ri}_rig_id", "")) == existing_id:
                _merge(own_mod._get_prop(obj, f"hoy_water_recv_s{ri}_owner_obj"))

    for mat in bpy.data.materials:
        if str(own_mod._get_prop(mat, own_mod.KEY_MAT_SPLICE_RIG_ID, "")) == existing_id:
            _merge(own_mod._get_prop(mat, own_mod.KEY_MAT_SPLICE_OWNER))

    for img in bpy.data.images:
        if img.get("hoy_water_managed_seq") and str(img.get("hoy_water_rig_id", "")) == existing_id:
            _merge(img.get("hoy_water_owner_obj"))

    return found_any, matches_self, other_live_owner


def resolve_water_rig_id(water_obj) -> tuple[str, bool]:
    """Return (rig_id, was_duplicate) preserving the original rig owner.

    Checks whether existing managed datablocks for rig_id point back to
    hoy_water_owner_obj == water_obj:
    - If YES: keep rig_id on the ORIGINAL.
    - If NO (another live owner exists): mint a fresh UUID ONLY on the duplicate.
    """
    existing_id = own_mod._get_prop(water_obj, own_mod.KEY_WATER_RIG_ID)
    if not existing_id:
        rig_id = uuid.uuid4().hex
        water_obj[own_mod.KEY_WATER_RIG_ID] = rig_id
        return rig_id, False

    existing_id = str(existing_id)
    found_any, matches_self, other_live_owner = _scan_rig_id_references(existing_id, water_obj)
    if matches_self or not found_any or not other_live_owner:
        return existing_id, False

    # Restore inherited managed material slot and remove copied managed spray/subsurf
    # modifiers BEFORE discarding ownership metadata (leaving managed_mat alive for owner).
    _restore_duplicate_water_slot(water_obj)
    for mod in own_mod.find_all_managed_spray_modifiers(water_obj):
        water_obj.modifiers.remove(mod)
    for mod in own_mod.find_all_managed_subsurf_modifiers(water_obj):
        water_obj.modifiers.remove(mod)

    new_rig_id = uuid.uuid4().hex
    water_obj[own_mod.KEY_WATER_RIG_ID] = new_rig_id
    dup_keys = _filter_removable_water_keys(
        water_obj,
        (
            own_mod.KEY_WATER_GOBO_OBJ,
            own_mod.KEY_WATER_FLOOR_OBJ,
            own_mod.KEY_WATER_SUN_OBJ,
            own_mod.KEY_WATER_SUBSURF_UID,
            own_mod.KEY_WATER_SPRAY_UID,
            own_mod.KEY_WATER_ORIG_MAT,
            own_mod.KEY_WATER_MANAGED_MAT,
            own_mod.KEY_WATER_SLOT_IDX,
            own_mod.KEY_WATER_SLOT_LINK,
            own_mod.KEY_WATER_SLOT_WAS_EMPTY,
            own_mod.KEY_WATER_ORIG_MESH,
            own_mod.KEY_WATER_COPIED_MESH,
        ),
    )
    own_mod._del_keys(water_obj, dup_keys)
    return new_rig_id, True


def _isolate_empty_mesh_if_shared(obj, orig_mesh_key: str, copied_mesh_key: str) -> None:
    if obj.data.users > 1:
        orig_mesh = obj.data
        copied_mesh = orig_mesh.copy()
        obj.data = copied_mesh
        obj[orig_mesh_key] = orig_mesh
        obj[copied_mesh_key] = copied_mesh
    else:
        obj[orig_mesh_key] = None
        obj[copied_mesh_key] = None


def bind_floor_managed_material(floor_obj, water_obj, rig_id: str, managed_mat) -> list[str]:
    """Assign managed_mat to floor_obj safely with shared-mesh and slot isolation."""
    warnings: list[str] = []
    if floor_obj is None or floor_obj.type != "MESH":
        return warnings

    existing_rig_id = own_mod._get_prop(floor_obj, own_mod.KEY_FLOOR_RIG_ID)
    existing_owner = own_mod._get_prop(floor_obj, own_mod.KEY_FLOOR_OWNER_OBJ)
    already_bound_to_same = existing_rig_id == rig_id and existing_owner is water_obj

    if not already_bound_to_same:
        if len(floor_obj.data.materials) == 0:
            _isolate_empty_mesh_if_shared(
                floor_obj, own_mod.KEY_FLOOR_ORIG_MESH, own_mod.KEY_FLOOR_COPIED_MESH
            )
            floor_obj.data.materials.append(None)
            slot_idx = 0
            floor_obj[own_mod.KEY_FLOOR_ORIG_SLOT_IDX] = slot_idx
            floor_obj[own_mod.KEY_FLOOR_ORIG_SLOT_LINK] = "DATA"
            floor_obj[own_mod.KEY_FLOOR_ORIG_SLOT_WAS_EMPTY] = True
            floor_obj[own_mod.KEY_FLOOR_ORIG_MAT] = None
        else:
            slot_idx = max(0, min(int(floor_obj.active_material_index), len(floor_obj.material_slots) - 1))
            slot = floor_obj.material_slots[slot_idx]
            floor_obj[own_mod.KEY_FLOOR_ORIG_MESH] = None
            floor_obj[own_mod.KEY_FLOOR_COPIED_MESH] = None
            floor_obj[own_mod.KEY_FLOOR_ORIG_SLOT_IDX] = slot_idx
            floor_obj[own_mod.KEY_FLOOR_ORIG_SLOT_LINK] = str(slot.link)
            floor_obj[own_mod.KEY_FLOOR_ORIG_SLOT_WAS_EMPTY] = slot.material is None
            floor_obj[own_mod.KEY_FLOOR_ORIG_MAT] = slot.material
    else:
        slot_idx = int(own_mod._get_prop(floor_obj, own_mod.KEY_FLOOR_ORIG_SLOT_IDX, 0))
        if slot_idx < 0 or slot_idx >= len(floor_obj.material_slots):
            if len(floor_obj.data.materials) == 0:
                if (
                    floor_obj.data.users > 1
                    and own_mod._get_prop(floor_obj, own_mod.KEY_FLOOR_ORIG_MESH) is None
                ):
                    _isolate_empty_mesh_if_shared(
                        floor_obj, own_mod.KEY_FLOOR_ORIG_MESH, own_mod.KEY_FLOOR_COPIED_MESH
                    )
                floor_obj.data.materials.append(None)
            slot_idx = max(0, min(slot_idx, len(floor_obj.material_slots) - 1))
            floor_obj[own_mod.KEY_FLOOR_ORIG_SLOT_IDX] = slot_idx

    slot = floor_obj.material_slots[slot_idx]
    slot.link = "OBJECT"
    slot.material = managed_mat

    floor_obj[own_mod.KEY_FLOOR_RIG_ID] = rig_id
    floor_obj[own_mod.KEY_FLOOR_OWNER_OBJ] = water_obj
    floor_obj[own_mod.KEY_FLOOR_MANAGED_MAT] = managed_mat
    return warnings


def bind_water_managed_material(water_obj, managed_mat) -> None:
    """Assign managed_mat to water_obj safely preserving original binding."""
    if water_obj is None or water_obj.type != "MESH":
        return

    if own_mod.KEY_WATER_MANAGED_MAT not in water_obj:
        if len(water_obj.data.materials) == 0:
            _isolate_empty_mesh_if_shared(
                water_obj, own_mod.KEY_WATER_ORIG_MESH, own_mod.KEY_WATER_COPIED_MESH
            )
            water_obj.data.materials.append(None)
            slot_idx = 0
            water_obj[own_mod.KEY_WATER_SLOT_IDX] = slot_idx
            water_obj[own_mod.KEY_WATER_SLOT_LINK] = "DATA"
            water_obj[own_mod.KEY_WATER_SLOT_WAS_EMPTY] = True
            water_obj[own_mod.KEY_WATER_ORIG_MAT] = None
        else:
            slot_idx = max(0, min(int(water_obj.active_material_index), len(water_obj.material_slots) - 1))
            slot = water_obj.material_slots[slot_idx]
            water_obj[own_mod.KEY_WATER_ORIG_MESH] = None
            water_obj[own_mod.KEY_WATER_COPIED_MESH] = None
            water_obj[own_mod.KEY_WATER_SLOT_IDX] = slot_idx
            water_obj[own_mod.KEY_WATER_SLOT_LINK] = str(slot.link)
            water_obj[own_mod.KEY_WATER_SLOT_WAS_EMPTY] = slot.material is None
            water_obj[own_mod.KEY_WATER_ORIG_MAT] = slot.material
    else:
        slot_idx = int(own_mod._get_prop(water_obj, own_mod.KEY_WATER_SLOT_IDX, 0))
        if len(water_obj.data.materials) == 0:
            water_obj.data.materials.append(None)
            slot_idx = 0
            water_obj[own_mod.KEY_WATER_SLOT_IDX] = slot_idx
        slot_idx = max(0, min(slot_idx, len(water_obj.material_slots) - 1))

    slot = water_obj.material_slots[slot_idx]
    slot.link = "OBJECT"
    slot.material = managed_mat
    water_obj[own_mod.KEY_WATER_MANAGED_MAT] = managed_mat


def _restore_bound_slot(
    obj,
    *,
    role: str,
    slot_idx: int,
    managed_mat,
    orig_mat,
    orig_link: str,
    orig_was_empty: bool,
    orig_mesh,
    copied_mesh_key: str,
    warn_missing: bool,
) -> tuple[bool, list[str]]:
    if obj.type != "MESH" or managed_mat is None:
        return False, []
    if not (0 <= slot_idx < len(obj.material_slots)):
        if warn_missing:
            return False, [f"Skipped restoring missing material slot {slot_idx} on {role} '{obj.name}'."]
        return False, []
    slot = obj.material_slots[slot_idx]
    if slot.material is not managed_mat:
        return False, [f"Preserved manual material edit on {role} '{obj.name}' slot {slot_idx}."]

    if orig_mesh is not None and obj.data is not orig_mesh:
        slot.material = None
        slot.link = orig_link
        own_mod._del_keys(obj, (copied_mesh_key,))
        if (
            orig_was_empty
            and len(obj.data.materials) == 1
            and obj.data.materials[0] is None
            and obj.data.users == 1
        ):
            obj.data.materials.clear()
        elif not orig_was_empty and obj.data.users == 1 and slot_idx < len(obj.material_slots):
            obj.material_slots[slot_idx].material = orig_mat
        return True, [
            (
                f"Retained isolated mesh copy '{obj.data.name}' on {role} "
                f"'{obj.name}' to preserve any user edits."
            )
        ]

    if orig_was_empty:
        slot.material = None
        slot.link = orig_link
        return True, []
    if orig_link == "OBJECT":
        slot.link = "OBJECT"
        slot.material = orig_mat
        return True, []
    slot.material = None
    slot.link = "DATA"
    if obj.data.users == 1:
        slot.material = orig_mat
    return True, []


def restore_floor_binding(
    floor_obj,
    *,
    defer_sun_release: bool = False,
    freed_mats_out: list | None = None,
) -> tuple[bool, list[str]]:
    """Restore floor_obj's original material/slot cleanly while keeping isolated mesh copies."""
    if floor_obj is None:
        return False, []

    rig_id = own_mod._get_prop(floor_obj, own_mod.KEY_FLOOR_RIG_ID)
    if not rig_id:
        return retire_floor_ll_metadata(floor_obj, defer_sun_release=defer_sun_release)

    sun_obj = own_mod._get_prop(floor_obj, own_mod.KEY_FLOOR_SUN_OBJ)
    sun_recoverable = own_mod._sun_has_managed_ll(sun_obj)
    floor_owner = own_mod._get_prop(floor_obj, own_mod.KEY_FLOOR_OWNER_OBJ)
    ll_owner = own_mod._get_prop(floor_obj, own_mod.KEY_FLOOR_LL_OWNER_OBJ)
    ll_belongs_to_mat_owner = (
        ll_owner is None or floor_owner is None or ll_owner is floor_owner
    )
    managed_mat = own_mod._get_prop(floor_obj, own_mod.KEY_FLOOR_MANAGED_MAT)
    restored, warnings = _restore_bound_slot(
        floor_obj,
        role="floor",
        slot_idx=int(own_mod._get_prop(floor_obj, own_mod.KEY_FLOOR_ORIG_SLOT_IDX, 0)),
        managed_mat=managed_mat,
        orig_mat=own_mod._get_prop(floor_obj, own_mod.KEY_FLOOR_ORIG_MAT),
        orig_link=str(own_mod._get_prop(floor_obj, own_mod.KEY_FLOOR_ORIG_SLOT_LINK, "DATA")),
        orig_was_empty=bool(own_mod._get_prop(floor_obj, own_mod.KEY_FLOOR_ORIG_SLOT_WAS_EMPTY, False)),
        orig_mesh=own_mod._get_prop(floor_obj, own_mod.KEY_FLOOR_ORIG_MESH),
        copied_mesh_key=own_mod.KEY_FLOOR_COPIED_MESH,
        warn_missing=True,
    )

    if ll_belongs_to_mat_owner:
        if not defer_sun_release and sun_recoverable:
            warnings.extend(
                own_mod.ll_mod.release_sun_floor_exclusion(
                    sun_obj,
                    floor_obj=floor_obj,
                    owner_obj=(floor_owner or ll_owner),
                    rig_id=(str(rig_id) if rig_id else None),
                )
            )
        keys_to_clear = own_mod._FLOOR_MAT_KEYS if (defer_sun_release and sun_recoverable) else own_mod._FLOOR_KEYS
    else:
        keys_to_clear = own_mod._FLOOR_MAT_KEYS

    own_mod._del_keys(floor_obj, keys_to_clear)
    if managed_mat is not None:
        if freed_mats_out is not None:
            freed_mats_out.append(managed_mat)
        else:
            own_mod._remove_mat_if_unused(managed_mat)
    return restored, warnings


def restore_water_binding(water_obj) -> tuple[bool, list[str]]:
    """Restore water_obj's original material and remove managed SUBSURF modifier."""
    if water_obj is None:
        return False, []

    managed_mat = own_mod._get_prop(water_obj, own_mod.KEY_WATER_MANAGED_MAT)
    restored, warnings = _restore_bound_slot(
        water_obj,
        role="water",
        slot_idx=int(own_mod._get_prop(water_obj, own_mod.KEY_WATER_SLOT_IDX, 0)),
        managed_mat=managed_mat,
        orig_mat=own_mod._get_prop(water_obj, own_mod.KEY_WATER_ORIG_MAT),
        orig_link=str(own_mod._get_prop(water_obj, own_mod.KEY_WATER_SLOT_LINK, "DATA")),
        orig_was_empty=bool(own_mod._get_prop(water_obj, own_mod.KEY_WATER_SLOT_WAS_EMPTY, False)),
        orig_mesh=own_mod._get_prop(water_obj, own_mod.KEY_WATER_ORIG_MESH),
        copied_mesh_key=own_mod.KEY_WATER_COPIED_MESH,
        warn_missing=False,
    )
    own_mod.remove_managed_subsurf_modifier(water_obj)
    own_mod.remove_managed_spray_modifier(water_obj)
    own_mod._del_keys(
        water_obj,
        (own_mod.KEY_WATER_MANAGED_MAT, own_mod.KEY_WATER_ORIG_MESH, own_mod.KEY_WATER_COPIED_MESH),
    )
    own_mod._remove_mat_if_unused(managed_mat)
    return restored, warnings
