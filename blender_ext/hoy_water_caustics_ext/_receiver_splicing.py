"""Receiver preflight planning, OBJECT-slot isolation, and rollback-safe splicing."""

from __future__ import annotations

import logging

import bpy

from . import _rig_bindings as bind_mod
from . import _rig_ownership as own_mod
from ._water_normals import iter_collection_mesh_objects

_log = logging.getLogger(__name__)


def _resolve_slot_original_material(obj, slot_idx: int, mat, rig_id: str):
    """Resolve canonical original material for (obj, slot_idx), unwrapping rig-owned copies.

    Only uses KEY_FLOOR_ORIG_MAT when slot_idx strictly matches KEY_FLOOR_ORIG_SLOT_IDX.
    Unwraps KEY_MAT_ISOLATED_COPY via hoy_water_recv_s*_orig_mat for matching rig_id and slot_idx.
    """
    if obj is None:
        return mat
    if (
        rig_id
        and str(own_mod._get_prop(obj, own_mod.KEY_FLOOR_RIG_ID, "")) == str(rig_id)
        and int(slot_idx) == int(own_mod._get_prop(obj, own_mod.KEY_FLOOR_ORIG_SLOT_IDX, -1))
    ):
        if bool(own_mod._get_prop(obj, own_mod.KEY_FLOOR_ORIG_SLOT_WAS_EMPTY, False)):
            f_managed = own_mod._get_prop(obj, own_mod.KEY_FLOOR_MANAGED_MAT)
            if mat is None or mat is f_managed:
                return None
        f_orig = own_mod._get_prop(obj, own_mod.KEY_FLOOR_ORIG_MAT)
        if f_orig is not None and own_mod._is_valid_datablock(f_orig):
            return f_orig
    if mat is None or not own_mod._is_valid_datablock(mat):
        return None
    if (
        not rig_id
        or not bool(own_mod._get_prop(mat, own_mod.KEY_MAT_ISOLATED_COPY))
        or str(own_mod._get_prop(mat, own_mod.KEY_WATER_RIG_ID, "")) != str(rig_id)
    ):
        return mat
    rec_cnt = int(own_mod._get_prop(obj, own_mod.KEY_RECV_SLOT_COUNT, 0) or 0)
    for ri in range(rec_cnt):
        p = f"hoy_water_recv_s{ri}_"
        if (
            int(own_mod._get_prop(obj, f"{p}idx", -1)) == int(slot_idx)
            and own_mod._get_prop(obj, f"{p}copied_mat") is mat
            and str(own_mod._get_prop(obj, f"{p}rig_id", "")) == str(rig_id)
        ):
            orig = own_mod._get_prop(obj, f"{p}orig_mat")
            if orig is not None and own_mod._is_valid_datablock(orig):
                return orig
            break
    return mat


def _collect_water_mats(water_obj) -> set:
    water_mats = {
        slot.material
        for slot in getattr(water_obj, "material_slots", ())
        if slot.material is not None
    }
    water_mat_cur = getattr(water_obj, "active_material", None)
    if water_mat_cur is not None:
        water_mats.add(water_mat_cur)
    orig_w = water_obj.get(own_mod.KEY_WATER_ORIG_MAT)
    if orig_w is not None:
        water_mats.add(orig_w)
    return water_mats


def _validate_explicit_mats(target_materials, water_mats: set, water_obj, rig_id: str) -> list:
    explicit_mats: list = []
    seen_explicit: set = set()
    if not target_materials:
        return explicit_mats
    for m in target_materials:
        if m is None:
            continue
        if not own_mod._is_valid_datablock(m):
            raise ValueError(
                "target_materials contains an invalid or removed material reference."
            )
        if m in seen_explicit:
            continue
        seen_explicit.add(m)
        if m in water_mats:
            raise ValueError(
                f"target_materials includes water material '{m.name}' belonging to '{water_obj.name}'."
            )
        own_mod.check_material_splice_conflict(m, water_obj, rig_id=rig_id)
        explicit_mats.append(m)
    return explicit_mats


def _collect_mat_roles(floor_obj, splice_floor: bool, floor_shader_projection: bool, prop_objs: list, explicit_mats: list, rig_id: str) -> dict:
    mat_roles: dict = {}
    if (
        splice_floor
        and floor_obj is not None
        and getattr(floor_obj, "type", None) == "MESH"
        and len(floor_obj.material_slots) > 0
    ):
        f_slot_idx = max(
            0,
            min(int(getattr(floor_obj, "active_material_index", 0)), len(floor_obj.material_slots) - 1),
        )
        f_orig = _resolve_slot_original_material(
            floor_obj, f_slot_idx, floor_obj.material_slots[f_slot_idx].material, rig_id
        )
        if f_orig is not None:
            mat_roles.setdefault(f_orig, set()).add(bool(floor_shader_projection))

    for obj in prop_objs:
        for s_idx, slot in enumerate(getattr(obj, "material_slots", ())):
            if slot.material is None:
                continue
            orig_m = _resolve_slot_original_material(obj, s_idx, slot.material, rig_id)
            if orig_m is not None:
                mat_roles.setdefault(orig_m, set()).add(True)

    for m in explicit_mats:
        mat_roles.setdefault(m, set()).add(True)
    return mat_roles


def _slot_needs_isolation(
    raw_mat,
    *,
    water_obj,
    water_mats: set,
    spliced_objs: set,
    in_place_done: set,
    mat_roles: dict,
    shader_projection_enabled: bool,
) -> bool:
    from . import _caustic_splice as cs_mod

    roles = mat_roles.get(raw_mat, {bool(shader_projection_enabled)})
    other_live_splice = (
        raw_mat not in in_place_done
        and raw_mat.get(own_mod.KEY_MAT_SPLICE_OWNER) not in (None, water_obj)
        and own_mod.is_obj_live(raw_mat.get(own_mod.KEY_MAT_SPLICE_OWNER))
    )
    return (
        getattr(raw_mat, "library", None) is not None
        or (raw_mat in in_place_done and not shader_projection_enabled)
        or (raw_mat not in in_place_done and cs_mod._mat_used_outside_objects(raw_mat, spliced_objs))
        or len(roles) > 1
        or raw_mat in water_mats
        or other_live_splice
    )


def _record_slot_assignment(
    raw_mat,
    *,
    obj,
    slot_idx: int,
    shader_projection_enabled: bool,
    water_obj,
    water_mats: set,
    spliced_objs: set,
    in_place_done: set,
    mat_roles: dict,
    rig_id: str,
    assignments: list[dict],
) -> None:
    needs_iso = _slot_needs_isolation(
        raw_mat,
        water_obj=water_obj,
        water_mats=water_mats,
        spliced_objs=spliced_objs,
        in_place_done=in_place_done,
        mat_roles=mat_roles,
        shader_projection_enabled=shader_projection_enabled,
    )
    if not needs_iso:
        own_mod.check_material_splice_conflict(raw_mat, water_obj, rig_id=rig_id)
    if needs_iso:
        assignments.append({
            "kind": "object_slot",
            "mat": raw_mat,
            "obj": obj,
            "slot_idx": slot_idx,
            "shader_projection_enabled": bool(shader_projection_enabled),
        })
    elif raw_mat not in in_place_done:
        assignments.append({
            "kind": "in_place",
            "mat": raw_mat,
            "obj": obj,
            "slot_idx": slot_idx,
            "shader_projection_enabled": bool(shader_projection_enabled),
        })
        in_place_done.add(raw_mat)


def _plan_receiver_assignments(
    *,
    water_obj,
    floor_obj,
    splice_floor: bool,
    floor_shader_projection: bool,
    receiver_collection,
    target_materials,
    rig_id: str,
) -> tuple[list[dict], list[str]]:
    """Read-only preflight resolving roles, conflicts, and isolation plans before ANY mutation."""
    warnings: list[str] = []
    water_mats = _collect_water_mats(water_obj)
    prop_objs = (
        iter_collection_mesh_objects(receiver_collection, exclude_objs=(water_obj,))
        if receiver_collection is not None
        else []
    )
    if floor_obj is not None and floor_obj in prop_objs:
        prop_objs = [o for o in prop_objs if o is not floor_obj]

    spliced_objs: set = set(prop_objs)
    if splice_floor and floor_obj is not None:
        spliced_objs.add(floor_obj)

    explicit_mats = _validate_explicit_mats(target_materials, water_mats, water_obj, rig_id)
    mat_roles = _collect_mat_roles(
        floor_obj, splice_floor, floor_shader_projection, prop_objs, explicit_mats, rig_id
    )

    assignments: list[dict] = []
    in_place_done: set = set()

    for m in explicit_mats:
        if getattr(m, "library", None) is not None:
            warnings.append(f"Skipped library-linked target material '{m.name}'.")
            continue
        assignments.append({
            "kind": "in_place",
            "mat": m,
            "obj": None,
            "slot_idx": None,
            "shader_projection_enabled": True,
        })
        in_place_done.add(m)

    if splice_floor and floor_obj is not None and getattr(floor_obj, "type", None) == "MESH":
        slot_idx = max(
            0,
            min(int(getattr(floor_obj, "active_material_index", 0)), max(0, len(floor_obj.material_slots) - 1)),
        )
        if len(floor_obj.material_slots) > 0:
            raw_mat = _resolve_slot_original_material(
                floor_obj, slot_idx, floor_obj.material_slots[slot_idx].material, rig_id
            )
            if raw_mat is not None:
                _record_slot_assignment(
                    raw_mat, obj=floor_obj, slot_idx=slot_idx,
                    shader_projection_enabled=bool(floor_shader_projection),
                    water_obj=water_obj, water_mats=water_mats, spliced_objs=spliced_objs,
                    in_place_done=in_place_done, mat_roles=mat_roles, rig_id=rig_id,
                    assignments=assignments,
                )
            else:
                warnings.append(f"Floor '{floor_obj.name}' has an empty active material slot; skipped splice.")

    for obj in prop_objs:
        for s_idx, slot in enumerate(getattr(obj, "material_slots", ())):
            if slot.material is None:
                continue
            orig_for_slot = _resolve_slot_original_material(obj, s_idx, slot.material, rig_id)
            if orig_for_slot is None:
                continue
            _record_slot_assignment(
                orig_for_slot, obj=obj, slot_idx=s_idx, shader_projection_enabled=True,
                water_obj=water_obj, water_mats=water_mats, spliced_objs=spliced_objs,
                in_place_done=in_place_done, mat_roles=mat_roles, rig_id=rig_id,
                assignments=assignments,
            )

    return assignments, warnings


def _isolate_object_slot_copy(obj, slot_idx: int, orig_mat, rig_id: str, owner_obj):
    """Create/assign an isolated _HoYCaustic_<rig8> OBJECT slot copy and record backup."""
    from . import _caustic_splice as cs_mod

    slot = obj.material_slots[slot_idx]
    existing_cnt = int(obj.get(own_mod.KEY_RECV_SLOT_COUNT, 0))
    for ri in range(existing_cnt):
        p = f"hoy_water_recv_s{ri}_"
        if (
            int(obj.get(f"{p}idx", -1)) == slot_idx
            and str(obj.get(f"{p}rig_id", "")) == str(rig_id)
            and obj.get(f"{p}owner_obj") is owner_obj
        ):
            cur_copy = obj.get(f"{p}copied_mat")
            if cur_copy is not None and slot.material is cur_copy:
                return cur_copy, False

    copied = orig_mat.copy()
    copied.name = f"{orig_mat.name}_HoYCaustic_{str(rig_id)[:8]}"
    cs_mod._strip_managed_tags(copied)
    cs_mod.unsplice_caustics_from_material(copied, rig_id=None, owner_obj=None, check_owner=False)
    copied[own_mod.KEY_MAT_MANAGED] = True
    copied[own_mod.KEY_MAT_ISOLATED_COPY] = True
    copied[own_mod.KEY_WATER_RIG_ID] = str(rig_id)

    prev_link = str(slot.link)
    prev_mat = slot.material
    p = f"hoy_water_recv_s{existing_cnt}_"
    try:
        obj[f"{p}idx"] = int(slot_idx)
        obj[f"{p}link"] = prev_link
        obj[f"{p}was_empty"] = prev_mat is None
        obj[f"{p}orig_mat"] = orig_mat
        obj[f"{p}copied_mat"] = copied
        obj[f"{p}rig_id"] = str(rig_id)
        obj[f"{p}owner_obj"] = owner_obj
        obj[own_mod.KEY_RECV_SLOT_COUNT] = existing_cnt + 1
        obj[own_mod.KEY_RECV_RIG_ID] = str(rig_id)
        obj[own_mod.KEY_RECV_OWNER_OBJ] = owner_obj

        slot.link = "OBJECT"
        slot.material = copied
    except Exception:
        try:
            slot.link = prev_link
            slot.material = prev_mat
        except Exception as exc:  # noqa: BLE001
            _log.debug("Failed restoring slot link/material during isolation rollback: %s", exc)
        own_mod._del_keys(
            obj,
            (
                f"{p}idx", f"{p}link", f"{p}was_empty", f"{p}orig_mat",
                f"{p}copied_mat", f"{p}rig_id", f"{p}owner_obj",
            ),
        )
        if existing_cnt > 0:
            obj[own_mod.KEY_RECV_SLOT_COUNT] = existing_cnt
        else:
            own_mod._del_keys(
                obj,
                (own_mod.KEY_RECV_SLOT_COUNT, own_mod.KEY_RECV_RIG_ID, own_mod.KEY_RECV_OWNER_OBJ),
            )
        own_mod._remove_mat_if_unused(copied)
        raise
    return copied, True


def _restore_single_slot_copy(obj, slot_idx: int, copied_mat, rig_id: str, owner_obj) -> None:
    """Restore ONLY the specified isolated receiver slot copy and purge copied_mat if unused."""
    if obj is None:
        return
    rec_cnt = int(obj.get(own_mod.KEY_RECV_SLOT_COUNT, 0) or 0)
    if rec_cnt <= 0:
        return
    kept_entries: list[dict] = []
    for ri in range(rec_cnt):
        entry = bind_mod._read_receiver_slot_entry(obj, ri)
        matches = (
            entry["idx"] == int(slot_idx)
            and entry["copied_mat"] is copied_mat
            and str(entry["rig_id"] or "") == str(rig_id)
            and entry["owner_obj"] is owner_obj
        )
        if not matches:
            kept_entries.append(entry)
            continue
        if (
            getattr(obj, "type", None) == "MESH"
            and 0 <= entry["idx"] < len(obj.material_slots)
            and obj.material_slots[entry["idx"]].material is entry["copied_mat"]
        ):
            bind_mod.restore_slot_material(
                obj,
                entry["idx"],
                orig_link=entry["link"],
                orig_was_empty=entry["was_empty"],
                orig_mat=entry["orig_mat"],
            )

    bind_mod.write_receiver_slot_entries(obj, rec_cnt, kept_entries)
    if copied_mat is not None:
        try:
            if bool(copied_mat.get(own_mod.KEY_MAT_MANAGED)) and copied_mat.users == 0:
                bpy.data.materials.remove(copied_mat)
        except ReferenceError as exc:
            _log.debug("Isolated copy already removed during slot restore: %s", exc)


def rollback_receiver_splice_journal(
    journal: dict | None,
    *,
    rig_id: str,
    owner_obj,
) -> None:
    """Undo newly applied receiver splices and isolated copies recorded in journal."""
    if not journal:
        return
    from . import _caustic_splice as cs_mod

    for mat in reversed(journal.get("modified_mats", ())):
        try:
            if own_mod._is_valid_datablock(mat):
                cs_mod.unsplice_caustics_from_material(
                    mat, rig_id=rig_id, owner_obj=owner_obj, check_owner=True
                )
        except Exception as exc:  # noqa: BLE001
            _log.debug("Failed unsplicing material during journal rollback: %s", exc)
    for obj, s_idx, copied in reversed(journal.get("created_copies", ())):
        try:
            if own_mod._is_valid_datablock(obj):
                _restore_single_slot_copy(obj, s_idx, copied, rig_id, owner_obj)
        except Exception as exc:  # noqa: BLE001
            _log.debug("Failed restoring isolated slot copy during journal rollback: %s", exc)


def _apply_one_assignment(
    item: dict,
    ng,
    *,
    rig_id: str,
    water_obj,
    warnings: list[str],
    modified_mats: list,
    created_copies: list,
) -> bool:
    from . import _caustic_splice as cs_mod

    if item["kind"] == "in_place":
        mat = item["mat"]
        if getattr(mat, "node_tree", None) is None:
            warnings.append(f"Skipped non-node material '{mat.name}'.")
            return False
        if not cs_mod.find_active_surface_bsdf_targets(mat.node_tree):
            warnings.append(
                f"Skipped material '{mat.name}': no reachable top-level BSDF on Cycles Surface output."
            )
            return False
        ok, w_list = cs_mod.splice_caustics_into_material(mat, ng, rig_id=rig_id, owner_obj=water_obj)
        warnings.extend(w_list)
        if ok:
            modified_mats.append(mat)
        return ok

    obj = item["obj"]
    slot_idx = item["slot_idx"]
    orig_mat = item["mat"]
    if getattr(orig_mat, "node_tree", None) is None:
        warnings.append(f"Skipped non-node material '{orig_mat.name}' on '{obj.name}'.")
        return False
    if not cs_mod.find_active_surface_bsdf_targets(orig_mat.node_tree):
        warnings.append(
            f"Skipped material '{orig_mat.name}' on '{obj.name}': no reachable top-level BSDF."
        )
        return False
    copied, is_new = _isolate_object_slot_copy(obj, slot_idx, orig_mat, rig_id, water_obj)
    if is_new:
        created_copies.append((obj, slot_idx, copied))
    ok, w_list = cs_mod.splice_caustics_into_material(copied, ng, rig_id=rig_id, owner_obj=water_obj)
    warnings.extend(w_list)
    if ok:
        modified_mats.append(copied)
        return True
    if is_new:
        _restore_single_slot_copy(obj, slot_idx, copied, rig_id, water_obj)
        created_copies.pop()
    return False


def apply_receiver_splices(
    *,
    water_obj,
    floor_obj,
    rig_id: str,
    splice_floor: bool,
    floor_shader_projection: bool,
    receiver_collection,
    target_materials,
    splice_ng_full,
    splice_ng_absorb,
    assignments=None,
    plan_warnings=None,
    journal_out: dict | None = None,
) -> tuple[int, list[str]]:
    """Run read-only preflight (or reuse precomputed plan), then splice with rollback on error."""
    if assignments is None:
        assignments, warnings = _plan_receiver_assignments(
            water_obj=water_obj,
            floor_obj=floor_obj,
            splice_floor=splice_floor,
            floor_shader_projection=floor_shader_projection,
            receiver_collection=receiver_collection,
            target_materials=target_materials,
            rig_id=rig_id,
        )
    else:
        warnings = list(plan_warnings or ())
    if not assignments:
        return 0, warnings

    spliced_count = 0
    modified_mats: list = []
    created_copies: list[tuple] = []

    try:
        for item in assignments:
            ng = splice_ng_full if item["shader_projection_enabled"] else splice_ng_absorb
            if ng is None:
                continue
            if _apply_one_assignment(
                item,
                ng,
                rig_id=rig_id,
                water_obj=water_obj,
                warnings=warnings,
                modified_mats=modified_mats,
                created_copies=created_copies,
            ):
                spliced_count += 1
    except Exception:
        rollback_receiver_splice_journal(
            {"modified_mats": modified_mats, "created_copies": created_copies},
            rig_id=rig_id,
            owner_obj=water_obj,
        )
        raise

    if journal_out is not None:
        journal_out["modified_mats"] = list(modified_mats)
        journal_out["created_copies"] = list(created_copies)
    return spliced_count, warnings
