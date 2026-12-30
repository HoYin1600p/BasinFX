"""Survivor-stored rig ownership, shared-mesh isolation, and orphan reconciliation."""

from __future__ import annotations

import logging
import numbers

import bpy

from . import _light_linking as ll_mod
from ._rig_bindings import (
    _restore_duplicate_water_slot,
    bind_floor_managed_material,
    bind_water_managed_material,
    resolve_water_rig_id,
    restore_floor_binding,
    restore_receiver_slots,
    restore_water_binding,
    retire_floor_ll_metadata,
)
from ._rig_cleanup import (
    detach_rig,
    has_orphaned_rigs,
    reconcile_orphaned_rigs,
)

_log = logging.getLogger(__name__)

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

__all__ = [
    "KEY_FLOOR_COPIED_MESH",
    "KEY_FLOOR_LL_OWNER_OBJ",
    "KEY_FLOOR_LL_RIG_ID",
    "KEY_FLOOR_MANAGED_MAT",
    "KEY_FLOOR_ORIG_MAT",
    "KEY_FLOOR_ORIG_MESH",
    "KEY_FLOOR_ORIG_SLOT_IDX",
    "KEY_FLOOR_ORIG_SLOT_LINK",
    "KEY_FLOOR_ORIG_SLOT_WAS_EMPTY",
    "KEY_FLOOR_OWNER_OBJ",
    "KEY_FLOOR_RIG_ID",
    "KEY_FLOOR_SUN_OBJ",
    "KEY_FLOOR_SUN_PREV_STATE",
    "KEY_GOBO_FLOOR_OBJ",
    "KEY_GOBO_MANAGED_DATA",
    "KEY_GOBO_OWNER_OBJ",
    "KEY_GOBO_RIG_ID",
    "KEY_GOBO_SUN_OBJ",
    "KEY_MAT_ISOLATED_COPY",
    "KEY_MAT_MANAGED",
    "KEY_MAT_SPLICE_OWNER",
    "KEY_MAT_SPLICE_RIG_ID",
    "KEY_RECV_OWNER_OBJ",
    "KEY_RECV_RIG_ID",
    "KEY_RECV_SLOT_COUNT",
    "KEY_WATER_COPIED_MESH",
    "KEY_WATER_FLOOR_OBJ",
    "KEY_WATER_GOBO_OBJ",
    "KEY_WATER_MANAGED_MAT",
    "KEY_WATER_ORIG_MAT",
    "KEY_WATER_ORIG_MESH",
    "KEY_WATER_OWNER_OBJ",
    "KEY_WATER_RIG_ID",
    "KEY_WATER_SLOT_IDX",
    "KEY_WATER_SLOT_LINK",
    "KEY_WATER_SLOT_WAS_EMPTY",
    "KEY_WATER_SPRAY_UID",
    "KEY_WATER_SUBSURF_UID",
    "KEY_WATER_SUN_OBJ",
    "_FLOOR_KEYS",
    "_FLOOR_LL_KEYS",
    "_FLOOR_MAT_KEYS",
    "_GOBO_KEYS",
    "_WATER_KEYS",
    "_del_keys",
    "_get_prop",
    "_is_valid_datablock",
    "_remove_mat_if_unused",
    "_remove_ng_if_unused",
    "_remove_obj_and_light",
    "_restore_duplicate_water_slot",
    "_sun_has_managed_ll",
    "bind_floor_managed_material",
    "bind_water_managed_material",
    "check_floor_owner_conflict",
    "check_material_splice_conflict",
    "detach_rig",
    "find_all_managed_spray_modifiers",
    "find_all_managed_subsurf_modifiers",
    "find_managed_spray_modifier",
    "find_managed_subsurf_modifier",
    "find_rig_objects_for_id",
    "has_managed_spray_candidate",
    "has_orphaned_rigs",
    "has_stored_uid",
    "has_water_subsurf_candidate",
    "is_managed_spray_group",
    "is_obj_live",
    "ll_mod",
    "parse_uid_int",
    "reconcile_orphaned_rigs",
    "remove_managed_spray_modifier",
    "remove_managed_subsurf_modifier",
    "resolve_water_rig_id",
    "restore_floor_binding",
    "restore_receiver_slots",
    "restore_water_binding",
    "retire_floor_ll_metadata",
]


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
    except ReferenceError as exc:
        _log.debug("Object reference invalidated while clearing keys: %s", exc)


def _remove_mat_if_unused(mat) -> None:
    if mat is None:
        return
    try:
        if mat.users == 0:
            bpy.data.materials.remove(mat)
    except ReferenceError as exc:
        _log.debug("Material reference invalidated before removal: %s", exc)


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
    except ReferenceError as exc:
        _log.debug("Node group reference invalidated before removal: %s", exc)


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
    except ReferenceError as exc:
        _log.debug("Gobo reference invalidated during removal: %s", exc)


def check_floor_owner_conflict(floor_obj, water_obj) -> None:
    """Raise ValueError if floor_obj is already owned by another live water rig."""
    if floor_obj is None:
        return
    floor_owner = _get_prop(floor_obj, KEY_FLOOR_OWNER_OBJ)
    if floor_owner is not None and floor_owner is not water_obj and is_obj_live(floor_owner):
        raise ValueError(
            f"Floor '{floor_obj.name}' is already bound to active water rig '{floor_owner.name}'."
        )
    rec_cnt = int(_get_prop(floor_obj, KEY_RECV_SLOT_COUNT, 0) or 0)
    for ri in range(rec_cnt):
        r_owner = _get_prop(floor_obj, f"hoy_water_recv_s{ri}_owner_obj")
        if r_owner is not None and r_owner is not water_obj and is_obj_live(r_owner):
            raise ValueError(
                f"Floor '{floor_obj.name}' has a caustic receiver slot owned by active water rig '{r_owner.name}'."
            )
    for obj in bpy.data.objects:
        if not _get_prop(obj, KEY_GOBO_RIG_ID) or _get_prop(obj, KEY_GOBO_FLOOR_OBJ) is not floor_obj:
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
    if not mat_rig_id or mat_owner is water_obj:
        return
    if mat_owner is None and rig_id is not None and str(mat_rig_id) == str(rig_id):
        return
    if is_obj_live(mat_owner):
        raise ValueError(
            f"Material '{mat.name}' is already caustic-spliced by active water rig '{mat_owner.name}'."
        )


def is_managed_spray_group(ng) -> bool:
    """Return True for current or legacy (4593378) managed HoY splash-spray node groups."""
    if ng is None or not bool(ng.get("hoy_water_managed_ng")):
        return False
    kind = ng.get("hoy_water_group_kind")
    if kind == "spray":
        return True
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
    if not isinstance(val, str) or not val or not val.isascii():
        return None
    digits = val[1:] if val[0] == "-" else val
    if not digits or not digits.isdigit():
        return None
    try:
        n = int(val, 10)
    except (ValueError, OverflowError):
        return None
    return n if str(n) == val else None


def has_stored_uid(obj, key: str) -> bool:
    """Return True when obj stores key (covering malformed, fractional, and stale integer UIDs)."""
    if obj is None:
        return False
    try:
        return key in obj
    except Exception as exc:  # noqa: BLE001
        _log.debug("Failed checking stored UID key '%s': %s", key, exc)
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
