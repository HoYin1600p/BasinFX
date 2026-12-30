"""Subprocess headless Blender 5.2 smoke tests for hoy_water_caustics_ext."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess  # nosec B404
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
DEFAULT_BLENDER_EXE = Path(r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe")


def _find_blender_exe() -> Path:
    env_exe = os.environ.get("BLENDER_EXE", "").strip()
    if env_exe:
        return Path(env_exe)
    found = shutil.which("blender")
    if found:
        return Path(found)
    if os.name == "nt":
        return DEFAULT_BLENDER_EXE
    if sys.platform == "darwin":
        return Path("/Applications/Blender.app/Contents/MacOS/Blender")
    return Path("/usr/bin/blender")


def _build_extension_zip(out_dir: Path, blender_exe: Path) -> Path:
    if str(TOOLS_DIR) not in sys.path:
        sys.path.insert(0, str(TOOLS_DIR))
    import build_extension  # noqa: E402

    return build_extension.build_extension_zip(out_dir, blender_exe=blender_exe)


def _isolated_blender_env(cfg_dir: Path, ext_dir: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["BLENDER_USER_CONFIG"] = str(cfg_dir)
    env["BLENDER_USER_EXTENSIONS"] = str(ext_dir)
    env["PYTHONPATH"] = ""
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPYCACHEPREFIX"] = os.environ.get("PYTHONPYCACHEPREFIX") or str(cfg_dir / "pycache")
    return env


def _run_blender(
    blender_exe: Path,
    args: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout_s: float = 180.0,
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(  # nosec B603
        [str(blender_exe), "-b", "--python-exit-code", "1", *args],  # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-tainted-env-args.dangerous-subprocess-use-tainted-env-args
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Blender exited {proc.returncode}\nARGS: {args}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


# Executed inside isolated Blender with repo unavailable (PYTHONPATH="", cwd=temp_dir).
_SMOKE_INNER_SCRIPT = r'''
import json
import math
import os
from pathlib import Path
import sys
import warnings

import bpy
import numpy as np

out_root = Path(sys.argv[sys.argv.index("--") + 1])
results = {}

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always", DeprecationWarning)

    # 1. Verify extension installed & vendored core loaded without repo on sys.path.
    assert hasattr(bpy.types.Scene, "hoy_water_caustics"), "Scene.hoy_water_caustics missing"
    import bl_ext.user_default.hoy_water_caustics_ext as hoy_water_caustics_ext
    import bl_ext.user_default.hoy_water_caustics_ext._core_bridge as cb
    core_mod = cb.load_core_module()
    assert "vendor" in str(Path(core_mod.__file__).resolve()), f"Core not vendored: {core_mod.__file__}"
    results["vendored_ok"] = True

    for op_name in ("bake_sequence", "apply_water_caustic_rig", "detach_water_caustic_rig", "build_gn_ripple_rig"):
        assert hasattr(bpy.ops.hoy_water, op_name), f"Operator hoy_water.{op_name} missing"

    scene = bpy.context.scene
    props = scene.hoy_water_caustics

    # 2. Reject unsaved '//' output path.
    props.output_dir = "//unsaved_water_caustics"
    try:
        res = bpy.ops.hoy_water.bake_sequence()
        rejected = (res == {"CANCELLED"})
    except RuntimeError:
        rejected = True
    assert rejected, "Unsaved '//' output_dir must be rejected"
    results["unsaved_relpath_rejected"] = True

    # 3. Bake tiny 3-frame periodic sequence to temp dir.
    bake_dir = out_root / "bake_seq"
    props.output_dir = str(bake_dir)
    props.overwrite = True
    props.resolution = 32
    props.num_frames = 3
    props.start_frame = 1
    props.fps = 24.0
    props.mode = "periodic"
    props.loop = True
    props.warmup_frames = 4
    props.rays_per_cell_axis = 1
    props.spectrum_enabled = True
    props.spectrum_num_modes = 4
    props.spectrum_max_k = 0
    props.rain_enabled = True
    props.rain_rate_hz = 4.0
    props.projection_mode = "GOBO_PLUS_ABSORPTION"
    props.apply_h3_cycles_preset = True

    rc = bpy.ops.hoy_water.bake_sequence()
    assert rc == {"FINISHED"}, f"Bake failed: {rc}"
    manifest_path = bake_dir / "manifest.json"
    assert manifest_path.is_file(), "manifest.json missing after bake"
    gen_id_1 = props.last_generation_id
    assert len(gen_id_1) == 32

    # Helper to clear default objects cleanly.
    def _reset_scene():
        bpy.ops.wm.read_factory_settings(use_empty=False)
        for obj in list(bpy.data.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        return bpy.context.scene

    # Build clean test objects (sun, water, floor).
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)

    sun_data = bpy.data.lights.new("TestSun", type="SUN")
    sun_data.energy = 5.0
    sun_data.use_temperature = True
    sun_data.temperature = 4200.0
    sun_data.exposure = 1.25
    sun_obj = bpy.data.objects.new("TestSun", sun_data)
    scene.collection.objects.link(sun_obj)
    sun_obj.rotation_euler = (math.radians(45.0), 0.0, math.radians(20.0))

    # Shared-mesh linked duplicates with ZERO initial material slots!
    shared_mesh = bpy.data.meshes.new("SharedFloorMesh")
    shared_mesh.from_pydata([(-2, -2, -1.4), (2, -2, -1.4), (2, 2, -1.4), (-2, 2, -1.4)], [], [(0, 1, 2, 3)])
    shared_mesh.update()
    floor_a = bpy.data.objects.new("FloorA", shared_mesh)
    floor_b = bpy.data.objects.new("FloorB", shared_mesh)
    floor_b.location = (6.0, 0.0, 0.0)
    scene.collection.objects.link(floor_a)
    scene.collection.objects.link(floor_b)
    assert len(floor_a.material_slots) == 0 and len(floor_b.material_slots) == 0

    water_mesh = bpy.data.meshes.new("WaterMesh")
    water_mesh.from_pydata([(-2, -2, 0.0), (2, -2, 0.0), (2, 2, 0.0), (-2, 2, 0.0)], [], [(0, 1, 2, 3)])
    water_mesh.update()
    water_obj = bpy.data.objects.new("WaterObj", water_mesh)
    scene.collection.objects.link(water_obj)

    props.water_object = water_obj
    props.floor_object = floor_a
    props.sun_object = sun_obj
    props.last_manifest_path = str(manifest_path)

    # 4. Apply rig twice (duplicate-rig original-first reapply) + shared mesh isolation.
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    assert len(floor_a.material_slots) == 1
    assert floor_a.material_slots[0].link == "OBJECT", "Must isolate shared mesh via OBJECT link"
    assert len(floor_b.material_slots) == 0 or floor_b.material_slots[0].material is None, "FloorB mutated!"
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    assert len(floor_b.material_slots) == 0 or floor_b.material_slots[0].material is None
    results["shared_mesh_isolation_ok"] = True

    # 5. Warm 4200K exposed sun parity copied to managed gobo light + Light Linking floor inclusion.
    gobos = [o for o in bpy.data.objects if o.type == "LIGHT" and o.get("hoy_water_owner_obj") == water_obj]
    assert len(gobos) == 1, f"Expected 1 managed gobo light, got {len(gobos)}"
    gobo_obj = gobos[0]
    gobo_data = gobo_obj.data
    assert gobo_data.type == "AREA"
    assert getattr(gobo_data, "use_temperature", False) is True
    assert abs(float(gobo_data.temperature) - 4200.0) < 1e-2
    assert abs(float(gobo_data.exposure) - 1.25) < 1e-4
    gobo_recv_col = gobo_obj.light_linking.receiver_collection
    assert gobo_recv_col is not None, "Gobo light must isolate floor via receiver_collection"
    assert floor_a in set(gobo_recv_col.objects), "floor_a must be linked in gobo receiver_collection"
    for idx, obj in enumerate(gobo_recv_col.objects):
        if obj == floor_a:
            state = gobo_recv_col.collection_objects[idx].light_linking.link_state
            assert state == "INCLUDE", f"Expected INCLUDE, got {state}"
    # Verify sun_obj.rotation_euler mutation WITHOUT manual view_layer.update() updates gobo orientation.
    from mathutils import Vector
    old_gobo_dir = (gobo_obj.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
    sun_obj.rotation_euler = (math.radians(35.0), math.radians(10.0), math.radians(-30.0))
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    expected_sun_dir = (sun_obj.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
    new_gobo_dir = (gobo_obj.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
    assert new_gobo_dir.dot(expected_sun_dir) > 0.9999, (
        f"Gobo direction stale after sun rotation: {new_gobo_dir} vs {expected_sun_dir}"
    )
    assert new_gobo_dir.dot(old_gobo_dir) < 0.999, "Gobo direction did not move after sun rotation"
    sun_obj.rotation_euler = (math.radians(45.0), 0.0, math.radians(20.0))
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    results["warm_sun_parity_ok"] = True

    # 6. Mode transitions: GOBO_PLUS_ABSORPTION -> LIGHT_GOBO -> SHADER_PROJECTION.
    props.projection_mode = "LIGHT_GOBO"
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    props.projection_mode = "SHADER_PROJECTION"
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    gobos_sp = [o for o in bpy.data.objects if o.type == "LIGHT" and o.get("hoy_water_owner_obj") == water_obj]
    assert len(gobos_sp) == 0, "SHADER_PROJECTION must not leave active gobo light"
    props.projection_mode = "GOBO_PLUS_ABSORPTION"
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    results["mode_transitions_ok"] = True

    # 7. Rename resilience + manual user exclusion preserved + delete final water_obj restores floor/sun/gobo.
    water_obj.name = "RenamedWater"
    floor_a.name = "RenamedFloor"
    gobos_r = [o for o in bpy.data.objects if o.type == "LIGHT" and o.get("hoy_water_owner_obj") == water_obj]
    assert len(gobos_r) == 1
    gobos_r[0].name = "RenamedGobo"
    sun_obj.name = "RenamedSun"

    # Add a manual user exclusion object onto sun's light-linking collection and assert EXCLUDE explicitly.
    manual_blocker = bpy.data.objects.new("ManualUserExclusion", None)
    scene.collection.objects.link(manual_blocker)
    ll_col = sun_obj.light_linking.receiver_collection
    assert ll_col is not None, "Expected managed sun Light Linking receiver_collection"
    ll_col.objects.link(manual_blocker)
    for idx, obj in enumerate(ll_col.objects):
        if obj == manual_blocker:
            ll_col.collection_objects[idx].light_linking.link_state = "EXCLUDE"
    # Delete final water owner and trigger reconcile via detach operator (no owner left).
    bpy.data.objects.remove(water_obj, do_unlink=True)
    assert bpy.ops.hoy_water.detach_water_caustic_rig() == {"FINISHED"}
    assert len([o for o in bpy.data.objects if o.name == "RenamedGobo"]) == 0, "Orphaned gobo not deleted"
    leftover_gobo_ll = [c.name for c in bpy.data.collections if c.name.startswith("HoY_GoboLL_")]
    assert not leftover_gobo_ll, f"Leaked HoY_GoboLL_ collections after reconcile: {leftover_gobo_ll}"
    assert len(floor_a.material_slots) == 0 or floor_a.material_slots[0].material is None, "Floor not restored"
    assert sun_obj.light_linking.receiver_collection is not None, "Manual sun exclusion collection lost!"
    names_ll = {o.name for o in sun_obj.light_linking.receiver_collection.objects}
    assert "ManualUserExclusion" in names_ll, "Manual user exclusion was lost on reconcile!"
    for idx, obj in enumerate(sun_obj.light_linking.receiver_collection.objects):
        if obj.name == "ManualUserExclusion":
            assert sun_obj.light_linking.receiver_collection.collection_objects[idx].light_linking.link_state == "EXCLUDE"
    # Clean manual exclusion so subsequent checks start with a clean sun.
    sun_obj.light_linking.receiver_collection = None
    bpy.data.objects.remove(manual_blocker, do_unlink=True)
    results["delete_owner_and_rename_ok"] = True

    # 7b. LIGHT_GOBO detach + water-delete + floor-switch sun LL restoration + two-water conflict refusal + floor_obj=None refusal.
    w_lg = bpy.data.objects.new("WaterLG", water_mesh)
    scene.collection.objects.link(w_lg)
    w_conflict = bpy.data.objects.new("WaterConflict", water_mesh)
    scene.collection.objects.link(w_conflict)
    props.water_object = w_lg
    props.floor_object = floor_a
    props.projection_mode = "LIGHT_GOBO"
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    # Conflict check: second water object cannot hijack floor_a.
    props.water_object = w_conflict
    props.floor_object = floor_a
    try:
        conflict_rc = bpy.ops.hoy_water.apply_water_caustic_rig()
        conflict_rejected = (conflict_rc == {"CANCELLED"})
    except RuntimeError:
        conflict_rejected = True
    assert conflict_rejected, "Second water rig must not hijack an active rig's floor!"
    # floor_obj=None refusal for gobo mode.
    props.floor_object = None
    try:
        none_rc = bpy.ops.hoy_water.apply_water_caustic_rig()
        none_rejected = (none_rc == {"CANCELLED"})
    except RuntimeError:
        none_rejected = True
    assert none_rejected, "Gobo mode must refuse floor_obj=None!"
    # Floor switch in LIGHT_GOBO releases prev_floor from sun exclusion.
    props.water_object = w_lg
    props.floor_object = floor_b
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    if sun_obj.light_linking.receiver_collection is not None:
        assert floor_a not in set(sun_obj.light_linking.receiver_collection.objects), "prev_floor remained excluded after switch!"
    # Delete water owner in LIGHT_GOBO and verify floor_b restored (not excluded!).
    bpy.data.objects.remove(w_lg, do_unlink=True)
    assert bpy.ops.hoy_water.detach_water_caustic_rig() == {"FINISHED"}
    if sun_obj.light_linking.receiver_collection is not None:
        for idx, obj in enumerate(sun_obj.light_linking.receiver_collection.objects):
            if obj == floor_b:
                st = sun_obj.light_linking.receiver_collection.collection_objects[idx].light_linking.link_state
                assert st != "EXCLUDE", "floor_b stayed EXCLUDE after LIGHT_GOBO water deletion!"
    # Zero leaked managed materials after detach.
    leaked_mats = [m.name for m in bpy.data.materials if m.get("hoy_water_managed_mat") and m.users == 0]
    assert not leaked_mats, f"Leaked 0-user managed materials: {leaked_mats}"
    bpy.data.objects.remove(w_conflict, do_unlink=True)
    results["light_gobo_and_conflict_ok"] = True

    # 7c. Shared zero-slot mesh geometry edit preservation on detach.
    edit_shared = bpy.data.meshes.new("EditShared")
    edit_shared.from_pydata([(-2, -2, -1.4), (2, -2, -1.4), (2, 2, -1.4), (-2, 2, -1.4)], [], [(0, 1, 2, 3)])
    edit_shared.update()
    f_edit = bpy.data.objects.new("FloorEdit", edit_shared)
    f_sib = bpy.data.objects.new("FloorSib", edit_shared)
    w_edit = bpy.data.objects.new("WaterEdit", edit_shared)
    scene.collection.objects.link(f_edit)
    scene.collection.objects.link(f_sib)
    scene.collection.objects.link(w_edit)
    props.water_object = w_edit
    props.floor_object = f_edit
    props.projection_mode = "GOBO_PLUS_ABSORPTION"
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    # Edit a vertex on the copied floor mesh and confirm detach preserves the edit!
    f_edit.data.vertices[0].co.z = -1.77
    f_edit.data.update()
    assert bpy.ops.hoy_water.detach_water_caustic_rig() == {"FINISHED"}
    assert abs(float(f_edit.data.vertices[0].co.z) - (-1.77)) < 1e-4, "User vertex edit was discarded on detach!"
    for o in (f_edit, f_sib, w_edit):
        bpy.data.objects.remove(o, do_unlink=True)
    results["mesh_edit_preserved_ok"] = True

    # 7d. Gobo-only deletion, two simultaneous orphaned LIGHT_GOBO rigs, floor-only detach refusal,
    # simultaneous floor+sun switch preserving existing exclusion, custom gobo light datablock protection,
    # and UV-only edit preservation on copied zero-slot mesh (floor & water).
    sun_b_d = bpy.data.lights.new("SunB", type="SUN")
    sun_b_o = bpy.data.objects.new("SunB", sun_b_d)
    scene.collection.objects.link(sun_b_o)
    sun_b_o.rotation_euler = (math.radians(40.0), 0.0, 0.0)
    pre_ex_obj = bpy.data.objects.new("SunBPreExcluded", None)
    scene.collection.objects.link(pre_ex_obj)
    sun_b_col = bpy.data.collections.new("SunB_OrigLL")
    sun_b_col.objects.link(pre_ex_obj)
    sun_b_col.collection_objects[0].light_linking.link_state = "EXCLUDE"
    sun_b_o.light_linking.receiver_collection = sun_b_col

    w_pair_1 = bpy.data.objects.new("WaterPair1", water_mesh)
    w_pair_2 = bpy.data.objects.new("WaterPair2", water_mesh)
    f_pair_1 = bpy.data.objects.new("FloorPair1", shared_mesh)
    f_pair_2 = bpy.data.objects.new("FloorPair2", shared_mesh)
    for o in (w_pair_1, w_pair_2, f_pair_1, f_pair_2):
        scene.collection.objects.link(o)

    # Apply rig 1 (LIGHT_GOBO) on sun_obj + f_pair_1, test floor-only detach refusal.
    props.water_object = w_pair_1
    props.floor_object = f_pair_1
    props.sun_object = sun_obj
    props.projection_mode = "LIGHT_GOBO"
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    # Custom light datablock on gobo_obj must not be overwritten.
    g_p1 = [o for o in bpy.data.objects if o.type == "LIGHT" and o.get("hoy_water_owner_obj") == w_pair_1][0]
    custom_ld = bpy.data.lights.new("UserCustomLightData", type="AREA")
    custom_ld.energy = 123.45
    g_p1.data = custom_ld
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    assert abs(float(custom_ld.energy) - 123.45) < 1e-3, "Custom user light datablock was overwritten!"

    # Gobo-only deletion restores f_pair_1 on sun_obj.
    bpy.data.objects.remove(g_p1, do_unlink=True)
    assert bpy.ops.hoy_water.detach_water_caustic_rig() == {"FINISHED"}
    if sun_obj.light_linking.receiver_collection is not None:
        for idx, obj in enumerate(sun_obj.light_linking.receiver_collection.objects):
            if obj == f_pair_1:
                assert sun_obj.light_linking.receiver_collection.collection_objects[idx].light_linking.link_state != "EXCLUDE"

    # Re-apply both rigs on sun_obj, then simultaneously floor+sun switch rig 1 onto (f_pair_2, sun_b_o).
    props.water_object = w_pair_1
    props.floor_object = f_pair_1
    props.sun_object = sun_obj
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    props.floor_object = f_pair_2
    props.sun_object = sun_b_o
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    assert sun_b_o.light_linking.receiver_collection is not None
    assert pre_ex_obj in set(sun_b_o.light_linking.receiver_collection.objects)

    # Apply rig 2 on (w_pair_2, f_pair_1, sun_b_o), then delete BOTH water owners before reconcile.
    props.water_object = w_pair_2
    props.floor_object = f_pair_1
    props.sun_object = sun_b_o
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    bpy.data.objects.remove(w_pair_1, do_unlink=True)
    bpy.data.objects.remove(w_pair_2, do_unlink=True)
    assert bpy.ops.hoy_water.detach_water_caustic_rig() == {"FINISHED"}
    if sun_b_o.light_linking.receiver_collection is not None:
        for idx, obj in enumerate(sun_b_o.light_linking.receiver_collection.objects):
            if obj in (f_pair_1, f_pair_2):
                assert sun_b_o.light_linking.receiver_collection.collection_objects[idx].light_linking.link_state != "EXCLUDE"
        assert pre_ex_obj in set(sun_b_o.light_linking.receiver_collection.objects)
    # Clean up temp objects.
    sun_b_o.light_linking.receiver_collection = None
    bpy.data.collections.remove(sun_b_col)
    for o in (f_pair_1, f_pair_2, pre_ex_obj, sun_b_o):
        bpy.data.objects.remove(o, do_unlink=True)
    bpy.data.lights.remove(custom_ld)
    props.sun_object = sun_obj

    # UV-only edit preserved on copied zero-slot mesh (floor & water).
    uv_shared = bpy.data.meshes.new("UVShared")
    uv_shared.from_pydata([(-2, -2, -1.4), (2, -2, -1.4), (2, 2, -1.4), (-2, 2, -1.4)], [], [(0, 1, 2, 3)])
    uv_shared.update()
    f_uv = bpy.data.objects.new("FloorUV", uv_shared)
    w_uv = bpy.data.objects.new("WaterUV", uv_shared)
    scene.collection.objects.link(f_uv)
    scene.collection.objects.link(w_uv)
    props.water_object = w_uv
    props.floor_object = f_uv
    props.projection_mode = "GOBO_PLUS_ABSORPTION"
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    uv_f_layer = f_uv.data.uv_layers.new(name="UserUV_Floor")
    uv_f_layer.data[0].uv = (0.37, 0.81)
    uv_w_layer = w_uv.data.uv_layers.new(name="UserUV_Water")
    uv_w_layer.data[0].uv = (0.19, 0.64)
    assert bpy.ops.hoy_water.detach_water_caustic_rig() == {"FINISHED"}
    assert "UserUV_Floor" in f_uv.data.uv_layers, "Floor UV-only edit lost on detach!"
    assert "UserUV_Water" in w_uv.data.uv_layers, "Water UV-only edit lost on detach!"
    for o in (f_uv, w_uv):
        bpy.data.objects.remove(o, do_unlink=True)

    # Unlinked gobo does NOT block sun restoration on reconcile.
    w_un = bpy.data.objects.new("WaterUnlink", water_mesh)
    f_un = bpy.data.objects.new("FloorUnlink", shared_mesh)
    scene.collection.objects.link(w_un)
    scene.collection.objects.link(f_un)
    props.water_object = w_un
    props.floor_object = f_un
    props.sun_object = sun_obj
    props.projection_mode = "LIGHT_GOBO"
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    g_un = [o for o in bpy.data.objects if o.type == "LIGHT" and o.get("hoy_water_owner_obj") == w_un][0]
    g_un_name = g_un.name
    scene.collection.objects.unlink(g_un)
    assert bpy.ops.hoy_water.detach_water_caustic_rig() == {"FINISHED"}
    if sun_obj.light_linking.receiver_collection is not None:
        for idx, obj in enumerate(sun_obj.light_linking.receiver_collection.objects):
            if obj == f_un:
                assert sun_obj.light_linking.receiver_collection.collection_objects[idx].light_linking.link_state != "EXCLUDE"
    for o in (w_un, f_un):
        bpy.data.objects.remove(o, do_unlink=True)
    if g_un_name in bpy.data.objects:
        bpy.data.objects.remove(bpy.data.objects[g_un_name], do_unlink=True)
    results["advanced_ownership_ok"] = True

    # 7d2. All 4 shared-sun GOBO_PLUS_ABSORPTION scenarios (floor switch, sun switch, SHADER_PROJECTION, gobo delete)
    # + standalone reconcile_only after unlinking a gobo.
    def _sun_link_state(s_obj, f_obj):
        col = s_obj.light_linking.receiver_collection
        if col is None:
            return None
        for idx, ob in enumerate(col.objects):
            if ob == f_obj:
                return col.collection_objects[idx].light_linking.link_state
        return None

    sun_c_d = bpy.data.lights.new("SunC", type="SUN")
    sun_c_o = bpy.data.objects.new("SunC", sun_c_d)
    scene.collection.objects.link(sun_c_o)
    sun_c_o.rotation_euler = (math.radians(40.0), 0.0, 0.0)
    sun_d_d = bpy.data.lights.new("SunD", type="SUN")
    sun_d_o = bpy.data.objects.new("SunD", sun_d_d)
    scene.collection.objects.link(sun_d_o)
    sun_d_o.rotation_euler = (math.radians(42.0), 0.0, 0.0)

    wg1 = bpy.data.objects.new("WG1", water_mesh)
    wg2 = bpy.data.objects.new("WG2", water_mesh)
    fg1 = bpy.data.objects.new("FG1", shared_mesh)
    fg2 = bpy.data.objects.new("FG2", shared_mesh)
    fg3 = bpy.data.objects.new("FG3", shared_mesh)
    for o in (wg1, wg2, fg1, fg2, fg3):
        scene.collection.objects.link(o)

    def _setup_pair():
        props.projection_mode = "GOBO_PLUS_ABSORPTION"
        props.sun_object = sun_c_o
        props.water_object = wg1
        props.floor_object = fg1
        assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
        props.water_object = wg2
        props.floor_object = fg2
        assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
        assert _sun_link_state(sun_c_o, fg1) == "EXCLUDE"
        assert _sun_link_state(sun_c_o, fg2) == "EXCLUDE"

    def _teardown_pair():
        for w_o, f_o in ((wg1, fg1), (wg1, fg3), (wg2, fg2)):
            props.water_object = w_o
            props.floor_object = f_o
            assert bpy.ops.hoy_water.detach_water_caustic_rig() == {"FINISHED"}
        assert sun_c_o.light_linking.receiver_collection is None
        assert sun_d_o.light_linking.receiver_collection is None

    # (a) Rig 1 switches floor fg1 -> fg3: fg1 restored, fg2 stays EXCLUDE.
    _setup_pair()
    props.water_object = wg1
    props.floor_object = fg3
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    assert _sun_link_state(sun_c_o, fg1) != "EXCLUDE"
    assert _sun_link_state(sun_c_o, fg2) == "EXCLUDE"
    assert _sun_link_state(sun_c_o, fg3) == "EXCLUDE"
    _teardown_pair()

    # (b) Rig 1 switches sun sun_c_o -> sun_d_o: fg1 restored on sun_c_o, fg2 stays EXCLUDE on sun_c_o.
    _setup_pair()
    props.water_object = wg1
    props.floor_object = fg1
    props.sun_object = sun_d_o
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    assert _sun_link_state(sun_c_o, fg1) != "EXCLUDE"
    assert _sun_link_state(sun_c_o, fg2) == "EXCLUDE"
    assert _sun_link_state(sun_d_o, fg1) == "EXCLUDE"
    _teardown_pair()

    # (c) Rig 1 switches mode -> SHADER_PROJECTION: fg1 restored, fg2 stays EXCLUDE.
    _setup_pair()
    props.water_object = wg1
    props.floor_object = fg1
    props.projection_mode = "SHADER_PROJECTION"
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    assert _sun_link_state(sun_c_o, fg1) != "EXCLUDE"
    assert _sun_link_state(sun_c_o, fg2) == "EXCLUDE"
    _teardown_pair()

    # (d) Rig 1 deletes gobo: fg1 restored via reconcile_only=True, fg2 stays EXCLUDE.
    _setup_pair()
    g_wg1 = [o for o in bpy.data.objects if o.type == "LIGHT" and o.get("hoy_water_owner_obj") == wg1][0]
    bpy.data.objects.remove(g_wg1, do_unlink=True)
    assert bpy.ops.hoy_water.detach_water_caustic_rig(reconcile_only=True) == {"FINISHED"}
    assert _sun_link_state(sun_c_o, fg1) != "EXCLUDE"
    assert _sun_link_state(sun_c_o, fg2) == "EXCLUDE"
    _teardown_pair()

    # (e) Standalone reconcile_only=True after unlinking gobo restores sun LL.
    import bl_ext.user_default.hoy_water_caustics_ext._rig_ownership as own_mod
    _setup_pair()
    g_wg1_u = [o for o in bpy.data.objects if o.type == "LIGHT" and o.get("hoy_water_owner_obj") == wg1][0]
    g_wg1_u_name = g_wg1_u.name
    scene.collection.objects.unlink(g_wg1_u)
    own_mod.reconcile_orphaned_rigs(scene=scene)
    assert _sun_link_state(sun_c_o, fg1) != "EXCLUDE"
    assert _sun_link_state(sun_c_o, fg2) == "EXCLUDE"
    if g_wg1_u_name in bpy.data.objects:
        bpy.data.objects.remove(bpy.data.objects[g_wg1_u_name], do_unlink=True)
    _teardown_pair()
    for o in (wg1, wg2, fg1, fg2, fg3, sun_c_o, sun_d_o):
        bpy.data.objects.remove(o, do_unlink=True)
    props.sun_object = sun_obj
    results["four_shared_sun_gobo_scenarios_ok"] = True

    # 7d3. Duplicate/colliding rig_id across two distinct live owners sharing one sun.
    sun_dup_c = bpy.data.objects.new("SunDupC", bpy.data.lights.new("SunDupC", type="SUN"))
    sun_dup_d = bpy.data.objects.new("SunDupD", bpy.data.lights.new("SunDupD", type="SUN"))
    scene.collection.objects.link(sun_dup_c)
    scene.collection.objects.link(sun_dup_d)
    sun_dup_c.rotation_euler = (math.radians(40.0), 0.0, 0.0)
    sun_dup_d.rotation_euler = (math.radians(42.0), 0.0, 0.0)
    wa = bpy.data.objects.new("WA_dup", water_mesh)
    wb = bpy.data.objects.new("WB_dup", water_mesh)
    fa = bpy.data.objects.new("FA_dup", shared_mesh)
    fb = bpy.data.objects.new("FB_dup", shared_mesh)
    fc = bpy.data.objects.new("FC_dup", shared_mesh)
    for o in (wa, wb, fa, fb, fc):
        scene.collection.objects.link(o)

    def _force_shared_rig_id(colliding_id: str) -> None:
        for w_o in (wa, wb):
            w_o["hoy_water_rig_id"] = colliding_id
            for g_o in bpy.data.objects:
                if g_o.type == "LIGHT" and g_o.get("hoy_water_owner_obj") == w_o:
                    g_o["hoy_water_gobo_rig_id"] = colliding_id
        for f_o in (fa, fb):
            if "hoy_water_ll_rig_id" in f_o:
                f_o["hoy_water_ll_rig_id"] = colliding_id
            if "hoy_water_floor_rig_id" in f_o:
                f_o["hoy_water_floor_rig_id"] = colliding_id

    # (1) LIGHT_GOBO colliding rig_id: wa switches sun sun_dup_c -> sun_dup_d.
    props.projection_mode = "LIGHT_GOBO"
    props.sun_object = sun_dup_c
    props.water_object = wa
    props.floor_object = fa
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    props.water_object = wb
    props.floor_object = fb
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    _force_shared_rig_id("deadbeef111122223333444455556666")
    props.water_object = wa
    props.floor_object = fa
    props.sun_object = sun_dup_d
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    assert _sun_link_state(sun_dup_c, fa) != "EXCLUDE"
    assert _sun_link_state(sun_dup_d, fa) == "EXCLUDE"
    assert _sun_link_state(sun_dup_c, fb) == "EXCLUDE"
    assert sun_dup_c.get("hoy_water_managed_ll_col") is not None
    for w_o, f_o in ((wa, fa), (wb, fb)):
        props.water_object = w_o
        props.floor_object = f_o
        assert bpy.ops.hoy_water.detach_water_caustic_rig() == {"FINISHED"}
    assert sun_dup_c.light_linking.receiver_collection is None
    assert sun_dup_d.light_linking.receiver_collection is None

    # (2) GOBO_PLUS_ABSORPTION colliding rig_id: wa switches floor fa -> fc.
    props.projection_mode = "GOBO_PLUS_ABSORPTION"
    props.sun_object = sun_dup_c
    props.water_object = wa
    props.floor_object = fa
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    props.water_object = wb
    props.floor_object = fb
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    _force_shared_rig_id("cafebabe111122223333444455556666")
    props.water_object = wa
    props.floor_object = fc
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    assert _sun_link_state(sun_dup_c, fa) != "EXCLUDE"
    assert _sun_link_state(sun_dup_c, fb) == "EXCLUDE"
    assert _sun_link_state(sun_dup_c, fc) == "EXCLUDE"
    assert sun_dup_c.get("hoy_water_managed_ll_col") is not None
    for w_o, f_o in ((wa, fc), (wb, fb)):
        props.water_object = w_o
        props.floor_object = f_o
        assert bpy.ops.hoy_water.detach_water_caustic_rig() == {"FINISHED"}
    assert sun_dup_c.light_linking.receiver_collection is None
    for o in (wa, wb, fa, fb, fc, sun_dup_c, sun_dup_d):
        bpy.data.objects.remove(o, do_unlink=True)

    # (3) Deleted-sun detach (incl. floor_object=None & deleted gobo) clears all 4 LL keys,
    # unlink->detach->relink->reconcile (plain + manual EXCLUDE), and direct exact-pair checks.
    import bl_ext.user_default.hoy_water_caustics_ext._light_linking as ll_mod

    ll_keys = (
        "hoy_water_floor_sun_obj",
        "hoy_water_sun_prev_link_state",
        "hoy_water_ll_owner_obj",
        "hoy_water_ll_rig_id",
    )
    for test_mode in ("LIGHT_GOBO", "GOBO_PLUS_ABSORPTION"):
        # (3a) Deleted sun with props.floor_object = None (and both sun+gobo deleted for LIGHT_GOBO).
        s_del = bpy.data.objects.new(f"SunDel_{test_mode}", bpy.data.lights.new(f"SunDel_{test_mode}", type="SUN"))
        scene.collection.objects.link(s_del)
        s_del.rotation_euler = (math.radians(40.0), 0.0, 0.0)
        w_del = bpy.data.objects.new(f"WDel_{test_mode}", water_mesh)
        f_del = bpy.data.objects.new(f"FDel_{test_mode}", shared_mesh)
        scene.collection.objects.link(w_del)
        scene.collection.objects.link(f_del)
        props.projection_mode = test_mode
        props.sun_object = s_del
        props.water_object = w_del
        props.floor_object = f_del
        assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
        for k in ll_keys:
            assert k in f_del, f"Key {k} missing before deleting sun in {test_mode}!"
        if test_mode == "LIGHT_GOBO":
            g_del = [o for o in bpy.data.objects if o.type == "LIGHT" and o.get("hoy_water_owner_obj") == w_del][0]
            bpy.data.objects.remove(g_del, do_unlink=True)
        bpy.data.objects.remove(s_del, do_unlink=True)
        props.floor_object = None
        assert bpy.ops.hoy_water.detach_water_caustic_rig() == {"FINISHED"}
        for k in ll_keys:
            assert k not in f_del, f"Key {k} leaked on {test_mode} floor after deleted-sun detach!"
        bpy.data.objects.remove(w_del, do_unlink=True)
        bpy.data.objects.remove(f_del, do_unlink=True)

        # (3b) Unlink -> detach -> relink -> reconcile (plain, no manual edits).
        s_ul = bpy.data.objects.new(f"SunUL_{test_mode}", bpy.data.lights.new(f"SunUL_{test_mode}", type="SUN"))
        scene.collection.objects.link(s_ul)
        s_ul.rotation_euler = (math.radians(40.0), 0.0, 0.0)
        w_ul = bpy.data.objects.new(f"WUL_{test_mode}", water_mesh)
        f_ul = bpy.data.objects.new(f"FUL_{test_mode}", shared_mesh)
        scene.collection.objects.link(w_ul)
        scene.collection.objects.link(f_ul)
        props.projection_mode = test_mode
        props.sun_object = s_ul
        props.water_object = w_ul
        props.floor_object = f_ul
        assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
        scene.collection.objects.unlink(s_ul)
        assert bpy.ops.hoy_water.detach_water_caustic_rig() == {"FINISHED"}
        scene.collection.objects.link(s_ul)
        own_mod.reconcile_orphaned_rigs(scene=scene)
        assert _sun_link_state(s_ul, f_ul) != "EXCLUDE"
        assert s_ul.light_linking.receiver_collection is None
        bpy.data.objects.remove(w_ul, do_unlink=True)
        bpy.data.objects.remove(f_ul, do_unlink=True)
        bpy.data.objects.remove(s_ul, do_unlink=True)

        # (3c) Unlink -> detach -> relink preserving manual EXCLUDE on separate object.
        s_ulm = bpy.data.objects.new(f"SunULM_{test_mode}", bpy.data.lights.new(f"SunULM_{test_mode}", type="SUN"))
        scene.collection.objects.link(s_ulm)
        s_ulm.rotation_euler = (math.radians(40.0), 0.0, 0.0)
        w_ulm = bpy.data.objects.new(f"WULM_{test_mode}", water_mesh)
        f_ulm = bpy.data.objects.new(f"FULM_{test_mode}", shared_mesh)
        manual_ulm = bpy.data.objects.new(f"ManualULM_{test_mode}", shared_mesh)
        scene.collection.objects.link(w_ulm)
        scene.collection.objects.link(f_ulm)
        scene.collection.objects.link(manual_ulm)
        props.projection_mode = test_mode
        props.sun_object = s_ulm
        props.water_object = w_ulm
        props.floor_object = f_ulm
        assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
        rc_col = s_ulm.light_linking.receiver_collection
        assert rc_col is not None
        rc_col.objects.link(manual_ulm)
        for idx, ob in enumerate(rc_col.objects):
            if ob == manual_ulm:
                rc_col.collection_objects[idx].light_linking.link_state = "EXCLUDE"
        scene.collection.objects.unlink(s_ulm)
        assert bpy.ops.hoy_water.detach_water_caustic_rig() == {"FINISHED"}
        scene.collection.objects.link(s_ulm)
        own_mod.reconcile_orphaned_rigs(scene=scene)
        assert own_mod.has_orphaned_rigs() is False
        assert _sun_link_state(s_ulm, f_ulm) != "EXCLUDE"
        assert _sun_link_state(s_ulm, manual_ulm) == "EXCLUDE"
        s_ulm.light_linking.receiver_collection = None
        bpy.data.objects.remove(w_ulm, do_unlink=True)
        bpy.data.objects.remove(f_ulm, do_unlink=True)
        bpy.data.objects.remove(manual_ulm, do_unlink=True)
        bpy.data.objects.remove(s_ulm, do_unlink=True)

        # (3c2) Deleted managed receiver collection + unlinked sun clears all 4 LL keys.
        s_dmc = bpy.data.objects.new(f"SunDMC_{test_mode}", bpy.data.lights.new(f"SunDMC_{test_mode}", type="SUN"))
        scene.collection.objects.link(s_dmc)
        s_dmc.rotation_euler = (math.radians(40.0), 0.0, 0.0)
        w_dmc = bpy.data.objects.new(f"WDMC_{test_mode}", water_mesh)
        f_dmc = bpy.data.objects.new(f"FDMC_{test_mode}", shared_mesh)
        scene.collection.objects.link(w_dmc)
        scene.collection.objects.link(f_dmc)
        props.projection_mode = test_mode
        props.sun_object = s_dmc
        props.water_object = w_dmc
        props.floor_object = f_dmc
        assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
        m_col = s_dmc.get("hoy_water_sun_managed_ll_col") or s_dmc.get("hoy_water_managed_ll_col")
        assert m_col is not None
        bpy.data.collections.remove(m_col, do_unlink=True)
        scene.collection.objects.unlink(s_dmc)
        assert bpy.ops.hoy_water.detach_water_caustic_rig() == {"FINISHED"}
        for k in ll_keys:
            assert k not in f_dmc, f"Key {k} leaked on {test_mode} floor after deleted managed LL col!"
        assert own_mod.has_orphaned_rigs() is False
        bpy.data.objects.remove(w_dmc, do_unlink=True)
        bpy.data.objects.remove(f_dmc, do_unlink=True)
        bpy.data.objects.remove(s_dmc, do_unlink=True)

        # (3c3) Deleted managed collection -> replacement collection including floor -> reapply -> detach.
        s_rep = bpy.data.objects.new(f"SunRep_{test_mode}", bpy.data.lights.new(f"SunRep_{test_mode}", type="SUN"))
        scene.collection.objects.link(s_rep)
        s_rep.rotation_euler = (math.radians(40.0), 0.0, 0.0)
        w_rep = bpy.data.objects.new(f"WRep_{test_mode}", water_mesh)
        f_rep = bpy.data.objects.new(f"FRep_{test_mode}", shared_mesh)
        scene.collection.objects.link(w_rep)
        scene.collection.objects.link(f_rep)
        props.projection_mode = test_mode
        props.sun_object = s_rep
        props.water_object = w_rep
        props.floor_object = f_rep
        assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
        old_m_col = s_rep.get("hoy_water_sun_managed_ll_col") or s_rep.get("hoy_water_managed_ll_col")
        assert old_m_col is not None
        bpy.data.collections.remove(old_m_col, do_unlink=True)
        repl_col = bpy.data.collections.new(f"ReplLL_{test_mode}")
        repl_col.objects.link(f_rep)
        repl_col.collection_objects[0].light_linking.link_state = "INCLUDE"
        s_rep.light_linking.receiver_collection = repl_col
        assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
        assert _sun_link_state(s_rep, f_rep) == "EXCLUDE"
        if test_mode == "LIGHT_GOBO":
            d_stats = own_mod.detach_rig(water_obj=w_rep, floor_obj=None)
            assert d_stats.get("floors_restored") == 1, f"Expected floors_restored=1, got {d_stats}"
        else:
            assert bpy.ops.hoy_water.detach_water_caustic_rig() == {"FINISHED"}
        assert _sun_link_state(s_rep, f_rep) == "INCLUDE"
        assert s_rep.light_linking.receiver_collection == repl_col
        s_rep.light_linking.receiver_collection = None
        bpy.data.collections.remove(repl_col)
        bpy.data.objects.remove(w_rep, do_unlink=True)
        bpy.data.objects.remove(f_rep, do_unlink=True)
        bpy.data.objects.remove(s_rep, do_unlink=True)

    # (3d) Direct exact-pair exclusion assertions on ll_mod._has_active_gobo_for_sun.
    s_ep = bpy.data.objects.new("SunEP", bpy.data.lights.new("SunEP", type="SUN"))
    scene.collection.objects.link(s_ep)
    s_ep.rotation_euler = (math.radians(40.0), 0.0, 0.0)
    w_ep = bpy.data.objects.new("WEP", water_mesh)
    w_ep_other = bpy.data.objects.new("WEP_Other", water_mesh)
    f_ep = bpy.data.objects.new("FEP", shared_mesh)
    for o in (w_ep, w_ep_other, f_ep):
        scene.collection.objects.link(o)
    props.projection_mode = "LIGHT_GOBO"
    props.sun_object = s_ep
    props.water_object = w_ep
    props.floor_object = f_ep
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    g_ep = [o for o in bpy.data.objects if o.type == "LIGHT" and o.get("hoy_water_owner_obj") == w_ep][0]
    ep_rig_id = str(g_ep.get("hoy_water_gobo_rig_id"))
    assert ep_rig_id and ep_rig_id != "None"
    assert ll_mod._has_active_gobo_for_sun(s_ep, exclude_owner_obj=w_ep) is True
    assert ll_mod._has_active_gobo_for_sun(s_ep, exclude_rig_id=ep_rig_id) is True
    assert ll_mod._has_active_gobo_for_sun(s_ep, exclude_rig_id=ep_rig_id, exclude_owner_obj=w_ep_other) is True
    assert ll_mod._has_active_gobo_for_sun(s_ep, exclude_rig_id=ep_rig_id, exclude_owner_obj=w_ep) is False
    assert ll_mod._has_active_gobo_for_sun(s_ep, exclude_gobo=g_ep) is False
    assert bpy.ops.hoy_water.detach_water_caustic_rig() == {"FINISHED"}
    for o in (w_ep, w_ep_other, f_ep, s_ep):
        bpy.data.objects.remove(o, do_unlink=True)

    # (3e) Cross-owner floor reuse (H1): A has LIGHT_GOBO -> delete A's sun & gobo -> B applies SHADER_PROJECTION.
    for delete_a in (False, True):
        s_co = bpy.data.objects.new("SunCO", bpy.data.lights.new("SunCO", type="SUN"))
        scene.collection.objects.link(s_co)
        s_co.rotation_euler = (math.radians(40.0), 0.0, 0.0)
        wa_co = bpy.data.objects.new("WCO_A", water_mesh)
        wb_co = bpy.data.objects.new("WCO_B", water_mesh)
        f_co = bpy.data.objects.new("FCO", shared_mesh)
        for o in (wa_co, wb_co, f_co):
            scene.collection.objects.link(o)
        props.projection_mode = "LIGHT_GOBO"
        props.sun_object = s_co
        props.water_object = wa_co
        props.floor_object = f_co
        assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
        g_co = [o for o in bpy.data.objects if o.type == "LIGHT" and o.get("hoy_water_owner_obj") == wa_co][0]
        bpy.data.objects.remove(g_co, do_unlink=True)
        bpy.data.objects.remove(s_co, do_unlink=True)
        # Water B binds SHADER_PROJECTION onto floor F while A's LL metadata still lingers.
        props.projection_mode = "SHADER_PROJECTION"
        props.water_object = wb_co
        props.floor_object = f_co
        assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
        b_mat = f_co.material_slots[0].material
        b_rig_id = f_co.get("hoy_water_floor_rig_id")
        assert b_mat is not None and b_rig_id

        if not delete_a:
            props.water_object = wa_co
            props.floor_object = None
            assert bpy.ops.hoy_water.detach_water_caustic_rig() == {"FINISHED"}
        else:
            bpy.data.objects.remove(wa_co, do_unlink=True)
            assert own_mod.has_orphaned_rigs() is True
            own_mod.reconcile_orphaned_rigs(scene=scene)

        # B's material & ownership must stay intact while all 4 LL keys from A are cleared.
        assert f_co.material_slots[0].material is b_mat
        assert f_co.get("hoy_water_floor_owner_obj") == wb_co
        assert f_co.get("hoy_water_floor_rig_id") == b_rig_id
        for k in ll_keys:
            assert k not in f_co, f"Key {k} leaked on cross-owner floor (delete_a={delete_a})!"
        assert own_mod.has_orphaned_rigs() is False

        props.water_object = wb_co
        props.floor_object = f_co
        assert bpy.ops.hoy_water.detach_water_caustic_rig() == {"FINISHED"}
        for o in (wb_co, f_co):
            bpy.data.objects.remove(o, do_unlink=True)
        if not delete_a:
            bpy.data.objects.remove(wa_co, do_unlink=True)

    props.sun_object = sun_obj
    results["colliding_rig_id_ok"] = True

    # (3c4) 2-rig shared-sun collection recreation preserving unrelated object U and Rig B exclusion.
    s_rec = bpy.data.objects.new("SunRec2", bpy.data.lights.new("SunRec2", type="SUN"))
    scene.collection.objects.link(s_rec)
    s_rec.rotation_euler = (math.radians(40.0), 0.0, 0.0)
    wa_r = bpy.data.objects.new("WA_Rec2", water_mesh)
    wb_r = bpy.data.objects.new("WB_Rec2", water_mesh)
    fa_r = bpy.data.objects.new("FA_Rec2", shared_mesh)
    fb_r = bpy.data.objects.new("FB_Rec2", shared_mesh)
    u_r = bpy.data.objects.new("Unrelated_Rec2", shared_mesh)
    for o in (wa_r, wb_r, fa_r, fb_r, u_r):
        scene.collection.objects.link(o)
    props.projection_mode = "LIGHT_GOBO"
    props.sun_object = s_rec
    props.water_object = wa_r
    props.floor_object = fa_r
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    props.water_object = wb_r
    props.floor_object = fb_r
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    repl_col2 = bpy.data.collections.new("ReplLL_Rec2")
    for ob in (fa_r, fb_r, u_r):
        repl_col2.objects.link(ob)
    for i in range(len(repl_col2.objects)):
        repl_col2.collection_objects[i].light_linking.link_state = "INCLUDE"
    s_rec.light_linking.receiver_collection = repl_col2
    # Reapply Rig A only -> both Floor A and Floor B must stay EXCLUDE, U preserved.
    props.water_object = wa_r
    props.floor_object = fa_r
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    assert _sun_link_state(s_rec, fa_r) == "EXCLUDE"
    assert _sun_link_state(s_rec, fb_r) == "EXCLUDE"
    assert _sun_link_state(s_rec, u_r) == "INCLUDE"
    # Detach A -> A becomes INCLUDE, B stays EXCLUDE.
    assert bpy.ops.hoy_water.detach_water_caustic_rig() == {"FINISHED"}
    assert _sun_link_state(s_rec, fa_r) == "INCLUDE"
    assert _sun_link_state(s_rec, fb_r) == "EXCLUDE"
    # Detach B -> both INCLUDE and receiver_collection restored to repl_col2.
    props.water_object = wb_r
    props.floor_object = fb_r
    assert bpy.ops.hoy_water.detach_water_caustic_rig() == {"FINISHED"}
    assert _sun_link_state(s_rec, fa_r) == "INCLUDE"
    assert _sun_link_state(s_rec, fb_r) == "INCLUDE"
    assert s_rec.light_linking.receiver_collection == repl_col2
    s_rec.light_linking.receiver_collection = None
    bpy.data.collections.remove(repl_col2)
    for o in (wa_r, wb_r, fa_r, fb_r, u_r, s_rec):
        bpy.data.objects.remove(o, do_unlink=True)

    # (3c5) Relinked-gobo scenario + unbacked-only floors_restored==1 + 2-floor floors_restored==2.
    s_rl = bpy.data.objects.new("SunRL", bpy.data.lights.new("SunRL", type="SUN"))
    scene.collection.objects.link(s_rl)
    s_rl.rotation_euler = (math.radians(40.0), 0.0, 0.0)
    wa_rl = bpy.data.objects.new("WA_RL", water_mesh)
    wb_rl = bpy.data.objects.new("WB_RL", water_mesh)
    fa_rl = bpy.data.objects.new("FA_RL", shared_mesh)
    fb_rl = bpy.data.objects.new("FB_RL", shared_mesh)
    for o in (wa_rl, wb_rl, fa_rl, fb_rl):
        scene.collection.objects.link(o)
    props.projection_mode = "LIGHT_GOBO"
    props.sun_object = s_rl
    props.water_object = wa_rl
    props.floor_object = fa_rl
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    props.water_object = wb_rl
    props.floor_object = fb_rl
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    gb_rl = [o for o in bpy.data.objects if o.type == "LIGHT" and o.get("hoy_water_owner_obj") == wb_rl][0]
    scene.collection.objects.unlink(gb_rl)
    rec_rl = own_mod.reconcile_orphaned_rigs(scene=scene)
    assert rec_rl["floors_restored"] == 1, f"Expected unbacked-only floors_restored=1, got {rec_rl}"
    # Relink B's gobo, replace receiver collection with repl_rl containing A & B as INCLUDE, reapply A only.
    scene.collection.objects.link(gb_rl)
    repl_rl = bpy.data.collections.new("ReplLL_RL")
    for ob in (fa_rl, fb_rl):
        repl_rl.objects.link(ob)
    for i in range(len(repl_rl.objects)):
        repl_rl.collection_objects[i].light_linking.link_state = "INCLUDE"
    s_rl.light_linking.receiver_collection = repl_rl
    props.water_object = wa_rl
    props.floor_object = fa_rl
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    assert _sun_link_state(s_rl, fa_rl) == "EXCLUDE"
    assert _sun_link_state(s_rl, fb_rl) == "EXCLUDE"
    # Detach both A and B cleanly -> both restored to INCLUDE, receiver_collection == repl_rl, zero warnings.
    d_a = own_mod.detach_rig(water_obj=wa_rl, floor_obj=None, scene=scene, reconcile_orphans=False)
    d_b = own_mod.detach_rig(water_obj=wb_rl, floor_obj=None, scene=scene, reconcile_orphans=False)
    assert d_a["floors_restored"] == 1 and d_b["floors_restored"] == 1
    assert _sun_link_state(s_rl, fa_rl) == "INCLUDE"
    assert _sun_link_state(s_rl, fb_rl) == "INCLUDE"
    assert s_rl.light_linking.receiver_collection == repl_rl
    assert not d_a.get("warnings") and not d_b.get("warnings")
    # Also verify two distinct restored floors in one reconcile report floors_restored == 2.
    props.water_object = wa_rl
    props.floor_object = fa_rl
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    props.water_object = wb_rl
    props.floor_object = fb_rl
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    bpy.data.objects.remove(wa_rl, do_unlink=True)
    bpy.data.objects.remove(wb_rl, do_unlink=True)
    rec_both = own_mod.reconcile_orphaned_rigs(scene=scene)
    assert rec_both["floors_restored"] == 2, f"Expected floors_restored=2, got {rec_both}"
    assert s_rl.light_linking.receiver_collection == repl_rl
    s_rl.light_linking.receiver_collection = None
    bpy.data.collections.remove(repl_rl)
    for o in (fa_rl, fb_rl, s_rl):
        bpy.data.objects.remove(o, do_unlink=True)

    # (3e2) Mixed-owner double-count regression: detach_rig(wa, reconcile_orphans=True) returns floors_restored == 1.
    s_dc = bpy.data.objects.new("SunDC", bpy.data.lights.new("SunDC", type="SUN"))
    scene.collection.objects.link(s_dc)
    s_dc.rotation_euler = (math.radians(40.0), 0.0, 0.0)
    wa_dc = bpy.data.objects.new("WDC_A", water_mesh)
    wb_dc = bpy.data.objects.new("WDC_B", water_mesh)
    f_dc = bpy.data.objects.new("FDC", shared_mesh)
    for o in (wa_dc, wb_dc, f_dc):
        scene.collection.objects.link(o)
    props.projection_mode = "LIGHT_GOBO"
    props.sun_object = s_dc
    props.water_object = wa_dc
    props.floor_object = f_dc
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    g_dc = [o for o in bpy.data.objects if o.type == "LIGHT" and o.get("hoy_water_owner_obj") == wa_dc][0]
    bpy.data.objects.remove(g_dc, do_unlink=True)
    bpy.data.objects.remove(s_dc, do_unlink=True)
    props.projection_mode = "SHADER_PROJECTION"
    props.water_object = wb_dc
    props.floor_object = f_dc
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    bpy.data.objects.remove(wb_dc, do_unlink=True)
    dc_stats = own_mod.detach_rig(water_obj=wa_dc, floor_obj=None, scene=scene, reconcile_orphans=True)
    assert dc_stats["floors_restored"] == 1, f"Double-counted floor: {dc_stats}"
    assert own_mod.has_orphaned_rigs() is False
    for o in (wa_dc, f_dc):
        bpy.data.objects.remove(o, do_unlink=True)
    props.sun_object = sun_obj

    # 7e. Low-sun clamp sanity (z == -0.055 < -0.05 so SimulationConfig.validate() accepts).
    sun_obj.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    props.sun_object = sun_obj
    props.output_dir = str(out_root / "low_sun_bake")
    props.num_frames = 2
    props.warmup_frames = 2
    assert bpy.ops.hoy_water.bake_sequence() == {"FINISHED"}
    sun_obj.rotation_euler = (math.radians(45.0), 0.0, math.radians(20.0))
    props.output_dir = str(bake_dir)
    props.num_frames = 3
    props.warmup_frames = 4
    props.last_manifest_path = str(manifest_path)
    results["low_sun_clamp_ok"] = True

    # 8. 100 m floor at 45° sun sharp adaptive spread.
    big_floor_mesh = bpy.data.meshes.new("BigFloorMesh")
    big_floor_mesh.from_pydata([(-50, -50, -1.4), (50, -50, -1.4), (50, 50, -1.4), (-50, 50, -1.4)], [], [(0, 1, 2, 3)])
    big_floor_mesh.update()
    big_floor = bpy.data.objects.new("BigFloor", big_floor_mesh)
    scene.collection.objects.link(big_floor)
    w2 = bpy.data.objects.new("Water2", water_mesh)
    scene.collection.objects.link(w2)
    props.water_object = w2
    props.floor_object = big_floor
    props.projection_mode = "GOBO_PLUS_ABSORPTION"
    props.gobo_auto_sharpness = True
    props.gobo_spread_deg = 2.0
    sun_obj.rotation_euler = (math.radians(45.0), 0.0, 0.0)
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    g_big = [o for o in bpy.data.objects if o.type == "LIGHT" and o.get("hoy_water_owner_obj") == w2]
    assert len(g_big) == 1
    assert math.radians(0.25) - 1e-6 <= g_big[0].data.spread < math.radians(2.0), (
        f"Adaptive spread out of GPU-safe bounds [0.25 deg, 2.0 deg): {math.degrees(g_big[0].data.spread):.5f} deg"
    )
    assert bpy.ops.hoy_water.detach_water_caustic_rig() == {"FINISHED"}
    results["big_floor_adaptive_spread_ok"] = True

    # 9. One-piece emergent shell fallback -> SHADER_PROJECTION.
    shell_mesh = bpy.data.meshes.new("ShellMesh")
    shell_mesh.from_pydata([(-2, -2, -1.4), (2, -2, -1.4), (2, 2, 0.5), (-2, 2, -1.4)], [], [(0, 1, 2, 3)])
    shell_mesh.update()
    shell_obj = bpy.data.objects.new("ShellFloor", shell_mesh)
    scene.collection.objects.link(shell_obj)
    props.floor_object = shell_obj
    props.allow_planar_gobo_on_bathymetry = False
    props.projection_mode = "GOBO_PLUS_ABSORPTION"
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    g_shell = [o for o in bpy.data.objects if o.type == "LIGHT" and o.get("hoy_water_owner_obj") == w2]
    assert len(g_shell) == 0, "Emergent shell must fall back to SHADER_PROJECTION with zero gobo light"
    assert bpy.ops.hoy_water.detach_water_caustic_rig() == {"FINISHED"}
    results["shell_fallback_ok"] = True

    # 10. Persistent-data sequence advance for start_frame in {0, 1, 1001} & rebake reload.
    for sf in (0, 1, 1001):
        sf_dir = out_root / f"bake_sf_{sf}"
        props.output_dir = str(sf_dir)
        props.start_frame = sf
        props.num_frames = 3
        props.loop = (sf == 1)
        assert bpy.ops.hoy_water.bake_sequence() == {"FINISHED"}
        props.last_manifest_path = str(sf_dir / "manifest.json")
        props.floor_object = floor_a
        props.projection_mode = "SHADER_PROJECTION"
        assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
        seq_imgs = [im for im in bpy.data.images if im.source == "SEQUENCE" and "caustics" in im.filepath]
        assert len(seq_imgs) >= 1
        assert bpy.ops.hoy_water.detach_water_caustic_rig() == {"FINISHED"}
    results["sequence_start_frames_ok"] = True

    # 11. Sky-only CPU render brightness >= 0.85x baseline.
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 8
    scene.cycles.use_denoising = False
    scene.render.resolution_x = 64
    scene.render.resolution_y = 64
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.view_settings.view_transform = "Raw"

    cam_data = bpy.data.cameras.new("Cam")
    cam_obj = bpy.data.objects.new("Cam", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = (0.0, -3.5, 2.2)
    cam_obj.rotation_euler = (math.radians(60.0), 0.0, 0.0)
    scene.camera = cam_obj

    world = bpy.data.worlds.new("SkyWorld")
    scene.world = world
    wnt = world.node_tree
    bg = wnt.nodes.get("Background") or wnt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bg.inputs["Strength"].default_value = 1.0
    out_w = wnt.nodes.get("World Output") or wnt.nodes.new("ShaderNodeOutputWorld")
    wnt.links.new(bg.outputs["Background"], out_w.inputs["Surface"])

    # Matte white floor only (baseline).
    mat_w = bpy.data.materials.new("WhiteFloor")
    nt_w = mat_w.node_tree
    bsdf_w = nt_w.nodes.get("Principled BSDF") or nt_w.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf_w.inputs["Base Color"].default_value = (0.8, 0.8, 0.8, 1.0)
    bsdf_w.inputs["Roughness"].default_value = 1.0
    floor_a.data.materials.clear()
    floor_a.material_slots.update() if hasattr(floor_a.material_slots, "update") else None
    if len(floor_a.material_slots) == 0:
        floor_a.data.materials.append(mat_w)
    else:
        floor_a.material_slots[0].link = "OBJECT"
        floor_a.material_slots[0].material = mat_w
    floor_b.hide_render = True
    big_floor.hide_render = True
    shell_obj.hide_render = True
    sun_obj.hide_render = True
    w2.hide_render = True

    def _render_mean(path: Path) -> float:
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        img = bpy.data.images.load(str(path), check_existing=False)
        px = np.array(img.pixels[:], dtype=np.float32).reshape(64, 64, 4)
        bpy.data.images.remove(img)
        return float(np.mean(px[:, :, :3]))

    base_mean = _render_mean(out_root / "sky_base.exr")
    w2.hide_render = False
    props.floor_object = floor_a
    props.water_object = w2
    props.projection_mode = "LIGHT_GOBO"
    props.output_dir = str(bake_dir)
    props.last_manifest_path = str(manifest_path)
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    # Hide managed gobo so only sky illuminates floor through water sheet.
    for o in bpy.data.objects:
        if o.type == "LIGHT" and o.get("hoy_water_owner_obj") == w2:
            o.hide_render = True
    water_mean = _render_mean(out_root / "sky_water.exr")
    assert base_mean > 0.01, f"Sky baseline too dark: {base_mean}"
    ratio = water_mean / base_mean
    assert ratio >= 0.85, f"Sky-only water blocked diffuse light: ratio={ratio:.3f}"
    results["sky_cpu_ratio"] = ratio
    assert bpy.ops.hoy_water.detach_water_caustic_rig() == {"FINISHED"}

    # 12. GN ripple rig forward motion, zero rewind, reproducible replay.
    gn_mesh = bpy.data.meshes.new("GNPlane")
    gn_mesh.from_pydata([(-2, -2, 0), (2, -2, 0), (2, 2, 0), (-2, 2, 0)], [], [(0, 1, 2, 3)])
    gn_mesh.update()
    gn_obj = bpy.data.objects.new("GNWater", gn_mesh)
    scene.collection.objects.link(gn_obj)
    props.water_object = gn_obj
    assert bpy.ops.hoy_water.build_gn_ripple_rig() == {"FINISHED"}

    def _eval_max_abs_z(frame_idx: int) -> float:
        scene.frame_set(frame_idx)
        deps = bpy.context.evaluated_depsgraph_get()
        ev = gn_obj.evaluated_get(deps)
        me = ev.to_mesh()
        zs = np.array([v.co.z for v in me.vertices], dtype=np.float64)
        ev.to_mesh_clear()
        return float(np.max(np.abs(zs))) if zs.size else 0.0

    scene.frame_start = 1
    z_start_1 = _eval_max_abs_z(1)
    zs_pass1 = [_eval_max_abs_z(f) for f in range(1, 16)]
    assert max(zs_pass1) > 1e-4, f"GN ripple produced zero motion: {max(zs_pass1)}"
    z_rewind = _eval_max_abs_z(1)
    assert z_rewind == 0.0, f"GN rewind not zero: {z_rewind}"
    zs_pass2 = [_eval_max_abs_z(f) for f in range(1, 16)]
    for a, b in zip(zs_pass1, zs_pass2):
        assert abs(a - b) <= 1e-6, f"GN replay diverged: {a} vs {b}"
    results["gn_max_z"] = max(zs_pass1)

    # 12. Named water presets operator applies sim/emitter/lookdev without touching scene links/paths.
    saved_out = props.output_dir
    saved_water = props.water_object
    saved_floor = props.floor_object
    saved_sun = props.sun_object
    for pname, exp_mode, exp_proj, exp_disp in (
        ("tropical_lagoon", "periodic", "GOBO_PLUS_ABSORPTION", True),
        ("fountain_plunge", "bounded", "GOBO_PLUS_ABSORPTION", True),
        ("murky_pond", "bounded", "GOBO_PLUS_ABSORPTION", False),
    ):
        props.preset_name = pname
        assert bpy.ops.hoy_water.apply_water_preset() == {"FINISHED"}
        assert props.mode == exp_mode
        assert props.projection_mode == exp_proj
        assert bool(props.dispersion) is exp_disp
        assert props.output_dir == saved_out
        assert props.water_object == saved_water
        assert props.floor_object == saved_floor
        assert props.sun_object == saved_sun
    props.preset_name = "calm_pool"
    assert bpy.ops.hoy_water.apply_water_preset() == {"FINISHED"}
    props.output_dir = str(out_root / "preset_bake_smoke")
    props.resolution = 32
    props.num_frames = 2
    props.warmup_frames = 2
    assert bpy.ops.hoy_water.bake_sequence() == {"FINISHED"}
    results["presets_operator_ok"] = True

    # 13. Non-planar water surface auto-sampling, manifest persistence, and auto SHADER_PROJECTION.
    np_water_mesh = bpy.data.meshes.new("NonPlanarWaterMesh")
    np_water_mesh.from_pydata(
        [(-2.0, -2.0, -0.2), (2.0, -2.0, 0.2), (2.0, 2.0, 0.2), (-2.0, 2.0, -0.2)],
        [],
        [(0, 1, 2, 3)],
    )
    np_water_mesh.update()
    np_water = bpy.data.objects.new("NonPlanarWater", np_water_mesh)
    scene.collection.objects.link(np_water)

    np_bake_dir = out_root / "non_planar_bake"
    props.output_dir = str(np_bake_dir)
    props.overwrite = True
    props.mode = "bounded"
    props.resolution = 32
    props.num_frames = 2
    props.warmup_frames = 0
    props.rays_per_cell_axis = 1
    props.surface_height_path = ""
    props.auto_sample_water_surface = True
    props.water_object = np_water
    props.floor_object = floor_a
    props.projection_mode = "GOBO_PLUS_ABSORPTION"
    props.allow_planar_gobo_on_bathymetry = False

    assert bpy.ops.hoy_water.bake_sequence() == {"FINISHED"}
    np_manifest = json.loads((np_bake_dir / "manifest.json").read_text(encoding="utf-8"))
    assert np_manifest["files"]["surface_height_used"] is True
    assert np_manifest["files"]["surface_height_file"] == "surface_height.exr"
    np_surf_exr = np_bake_dir / "surface_height.exr"
    assert np_surf_exr.is_file(), "surface_height.exr missing after non-planar bake"
    assert float(np_manifest["files"]["surface_height_max_m"]) > 0.1
    assert float(np_manifest["files"]["surface_height_min_m"]) < -0.1

    props.last_manifest_path = str(np_bake_dir / "manifest.json")
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    gobos_np = [o for o in bpy.data.objects if o.type == "LIGHT" and o.get("hoy_water_owner_obj") == np_water]
    assert len(gobos_np) == 0, "Non-planar water must auto-switch to SHADER_PROJECTION with zero gobo lights"
    surf_imgs = [
        im for im in bpy.data.images
        if im.get("hoy_water_managed_seq") and im.get("hoy_water_seq_kind") == "surface_height"
    ]
    assert len(surf_imgs) >= 1, "Managed surface_height image missing"
    assert surf_imgs[0].source == "FILE"
    assert surf_imgs[0].colorspace_settings.name == "Non-Color"
    f_mat = floor_a.material_slots[0].material
    tex_nodes = [n for n in f_mat.node_tree.nodes if n.type == "TEX_IMAGE" and n.image is not None]
    assert any(n.image.get("hoy_water_seq_kind") == "surface_height" for n in tex_nodes), (
        "Floor shader missing TEX_IMAGE bound to surface_height.exr"
    )
    assert bpy.ops.hoy_water.detach_water_caustic_rig() == {"FINISHED"}
    bpy.data.objects.remove(np_water, do_unlink=True)
    bpy.data.meshes.remove(np_water_mesh)
    results["non_planar_surface_ok"] = True

    # 14. Breaking-wave foam/splash mask baking, Cycles whitewater water shader, and GN spray rig.
    foam_water_mesh = bpy.data.meshes.new("FoamWaterMesh")
    foam_water_mesh.from_pydata([(-2, -2, 0), (2, -2, 0), (2, 2, 0), (-2, 2, 0)], [], [(0, 1, 2, 3)])
    foam_water_mesh.update()
    # Subdivide so GeometryNodeDistributePointsOnFaces has good coverage for spray mask sampling.
    foam_water = bpy.data.objects.new("FoamWater", foam_water_mesh)
    scene.collection.objects.link(foam_water)
    sub_mod = foam_water.modifiers.new("SubdFoam", type="SUBSURF")
    sub_mod.subdivision_type = "SIMPLE"
    sub_mod.levels = 4
    sub_mod.render_levels = 4

    foam_bake_dir = out_root / "foam_bake"
    props.output_dir = str(foam_bake_dir)
    props.overwrite = True
    props.mode = "bounded"
    props.resolution = 32
    props.start_frame = 1
    props.num_frames = 6
    props.warmup_frames = 12
    props.loop = True
    props.rays_per_cell_axis = 1
    props.surface_height_path = ""
    props.auto_sample_water_surface = False
    props.spectrum_enabled = True
    props.spectrum_num_modes = 6
    props.spectrum_max_k = 0
    props.spectrum_amp_m = 0.05
    props.rain_enabled = False
    props.jet_enabled = True
    props.jet_x_m = 0.0
    props.jet_y_m = 0.0
    props.jet_radius_m = 0.35
    props.jet_amp_m = 6.0
    props.jet_freq_hz = 2.0
    props.foam_enabled = True
    props.foam_steepness_threshold = 0.02
    props.foam_curvature_threshold = 0.15
    props.foam_decay_per_s = 1.4
    props.foam_shore_depth_m = 0.25
    props.foam_splash_threshold = 0.05
    props.foam_advect_strength = 0.25
    props.water_object = foam_water
    props.floor_object = floor_a
    props.projection_mode = "SHADER_PROJECTION"

    assert bpy.ops.hoy_water.bake_sequence() == {"FINISHED"}
    f_manifest = json.loads((foam_bake_dir / "manifest.json").read_text(encoding="utf-8"))
    assert f_manifest["files"]["foam_used"] is True
    assert (foam_bake_dir / "foam_0001.exr").is_file(), "foam_0001.exr missing"
    assert any(float(fr.get("foam_splash_max", 0.0)) > 0.05 for fr in f_manifest["stats"]["frames"]), (
        f"Expected active splash mask in smoke bake: {[fr.get('foam_splash_max') for fr in f_manifest['stats']['frames']]}"
    )

    props.last_manifest_path = str(foam_bake_dir / "manifest.json")
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    w_mat = foam_water.material_slots[0].material
    w_nodes = w_mat.node_tree.nodes
    foam_tex_nodes = [
        n for n in w_nodes
        if n.type == "TEX_IMAGE" and n.image is not None and n.image.get("hoy_water_seq_kind") == "foam"
    ]
    assert len(foam_tex_nodes) == 1, "Expected 1 foam TEX_IMAGE node in water shader"
    assert foam_tex_nodes[0].image.colorspace_settings.name == "Non-Color"
    assert any(n.type == "BSDF_PRINCIPLED" for n in w_nodes), "Expected whitewater BSDF_PRINCIPLED node"

    # Build GN spray rig and confirm ballistic droplets spawn above z=0 and reset on rewind.
    props.spray_density = 2400.0
    props.spray_threshold = 0.01
    props.spray_launch_speed = 2.0
    props.spray_droplet_radius = 0.02
    assert bpy.ops.hoy_water.build_gn_spray_rig() == {"FINISHED"}
    assert "HoY_GN_SplashSpray" in foam_water.modifiers

    def _eval_spray_stats(f_idx: int):
        scene.frame_set(f_idx)
        deps = bpy.context.evaluated_depsgraph_get()
        ev = foam_water.evaluated_get(deps)
        inst_zs = [
            float(inst.matrix_world.translation.z)
            for inst in deps.object_instances
            if inst.is_instance and inst.parent == ev
        ]
        return len(inst_zs), max(inst_zs, default=0.0)

    ic1, _mz1 = _eval_spray_stats(1)
    spray_stats = [_eval_spray_stats(f) for f in range(1, 6)]
    spray_counts = [s[0] for s in spray_stats]
    spray_max_z = max(s[1] for s in spray_stats)
    assert max(spray_counts) > 0, f"GN spray rig emitted zero droplet instances across frames 1..5: {spray_counts}"
    assert spray_max_z > 0.01, f"GN spray droplets did not rise above water plane: max_z={spray_max_z}"
    ic_rew, _mz_rew = _eval_spray_stats(1)
    assert ic_rew == ic1, f"GN spray did not reset cleanly on rewind: {ic1} -> {ic_rew}"

    assert bpy.ops.hoy_water.detach_water_caustic_rig() == {"FINISHED"}
    bpy.data.objects.remove(foam_water, do_unlink=True)
    bpy.data.meshes.remove(foam_water_mesh)
    props.foam_enabled = False
    props.jet_enabled = False
    props.spectrum_enabled = True
    props.rain_enabled = True
    results["foam_and_spray_ok"] = True

    # 15. Review regressions: thick flat-topped box, GN-ripple exclusion, VectorDisplacement,
    # missing asset preflight, transformed plain-quad spray, dual-mode spray groups, and detach cleanup.
    # (a) Flat-topped thick water box stays planar and uses GOBO_PLUS_ABSORPTION.
    box_mesh = bpy.data.meshes.new("ThickBoxWater")
    box_mesh.from_pydata(
        [
            (-2, -2, -0.5), (2, -2, -0.5), (2, 2, -0.5), (-2, 2, -0.5),
            (-2, -2, 0.0), (2, -2, 0.0), (2, 2, 0.0), (-2, 2, 0.0),
        ],
        [],
        [
            (0, 3, 2, 1), (4, 5, 6, 7),
            (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7),
        ],
    )
    box_mesh.update()
    box_obj = bpy.data.objects.new("ThickBoxWater", box_mesh)
    scene.collection.objects.link(box_obj)
    props.water_object = box_obj
    props.floor_object = floor_a
    props.auto_sample_water_surface = True
    props.surface_height_path = ""
    props.output_dir = str(out_root / "thick_box_bake")
    props.num_frames = 2
    props.warmup_frames = 0
    props.projection_mode = "GOBO_PLUS_ABSORPTION"
    props.allow_planar_gobo_on_bathymetry = False
    assert bpy.ops.hoy_water.bake_sequence() == {"FINISHED"}
    tb_manifest = json.loads((out_root / "thick_box_bake" / "manifest.json").read_text(encoding="utf-8"))
    assert tb_manifest["files"]["surface_height_used"] is False, "Flat-topped thick box flagged non-planar!"
    props.last_manifest_path = str(out_root / "thick_box_bake" / "manifest.json")
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    tb_gobos = [o for o in bpy.data.objects if o.type == "LIGHT" and o.get("hoy_water_owner_obj") == box_obj]
    assert len(tb_gobos) == 1, "Flat-topped thick box must stay on GOBO_PLUS_ABSORPTION!"
    # Verify thick box waterline uses true top face (0.0), NOT bbox midpoint (-0.25).
    tb_f_mat = floor_a.material_slots[0].material
    tb_sub_d = [
        n for n in tb_f_mat.node_tree.nodes
        if n.type == "MATH" and n.operation == "SUBTRACT" and abs(float(n.inputs[0].default_value)) < 1e-4
    ]
    assert len(tb_sub_d) >= 1, "Thick box floor shader did not use top face waterline z_water=0.0!"
    assert bpy.ops.hoy_water.detach_water_caustic_rig() == {"FINISHED"}

    # (b) True displacement uses ShaderNodeVectorDisplacement in WORLD space.
    props.use_true_displacement = True
    props.projection_mode = "SHADER_PROJECTION"
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    w_disp_nodes = [n for n in box_obj.material_slots[0].material.node_tree.nodes if n.type == "VECTOR_DISPLACEMENT"]
    assert len(w_disp_nodes) == 1 and w_disp_nodes[0].space == "WORLD", "Expected WORLD VectorDisplacement!"
    assert bpy.ops.hoy_water.detach_water_caustic_rig() == {"FINISHED"}
    props.use_true_displacement = False
    bpy.data.objects.remove(box_obj, do_unlink=True)
    bpy.data.meshes.remove(box_mesh)

    # (c) Attached HoY_GN_Ripples is temporarily hidden during surface auto-sampling.
    import bl_ext.user_default.hoy_water_caustics_ext.shader_nodes as shader_nodes
    rip_mesh = bpy.data.meshes.new("RipPlane")
    rip_mesh.from_pydata([(-2, -2, 0), (2, -2, 0), (2, 2, 0), (-2, 2, 0)], [], [(0, 1, 2, 3)])
    rip_mesh.update()
    rip_obj = bpy.data.objects.new("RipWater", rip_mesh)
    scene.collection.objects.link(rip_obj)
    props.water_object = rip_obj
    assert bpy.ops.hoy_water.build_gn_ripple_rig() == {"FINISHED"}
    scene.frame_set(5)
    _z_arr, _cx, _cy, _zw, is_np = shader_nodes.sample_mesh_surface_height(
        rip_obj, resolution=32, domain_size_m=4.0
    )
    assert is_np is False, "Active HoY_GN_Ripples leaked into static surface_height auto-sampling!"
    assert rip_obj.modifiers["HoY_GN_Ripples"].show_viewport is True
    scene.frame_set(1)
    bpy.data.objects.remove(rip_obj, do_unlink=True)
    bpy.data.meshes.remove(rip_mesh)

    # (d) Missing declared optional EXR fails cleanly BEFORE mutating floor material.
    miss_dir = out_root / "non_planar_bake"
    (miss_dir / "surface_height.exr").unlink()
    orig_floor_mat_before = floor_a.active_material
    props.last_manifest_path = str(miss_dir / "manifest.json")
    props.water_object = w2
    props.floor_object = floor_a
    try:
        miss_rc = bpy.ops.hoy_water.apply_water_caustic_rig()
        miss_failed = (miss_rc == {"CANCELLED"})
    except RuntimeError:
        miss_failed = True
    assert miss_failed, "Missing declared surface_height.exr must fail apply_water_caustic_rig!"
    assert floor_a.active_material is orig_floor_mat_before

    # (e) Plain unsubdivided 4-vert quad, moved/rotated/non-uniformly scaled, dual-mode spray groups,
    # duplicate rig isolation, user modifier preservation, and detach cleanup.
    sentinel_dir = out_root / "sentinel_foam"
    sentinel_dir.mkdir(parents=True, exist_ok=True)
    import bl_ext.user_default.hoy_water_caustics_ext._core_bridge as cb_s
    exr_s = cb_s.load_exr_io_module()
    # Active quadrant: upper-right (col >= 16, row < 16 => x > cx, y > cy in world space).
    s_arr = np.zeros((32, 32, 3), dtype=np.float32)
    s_arr[:16, 16:, 2] = 0.9
    for sf in (0, 1, 2, 1001, 1002):
        exr_s.write_exr(sentinel_dir / f"foam_{sf:04d}.exr", s_arr)

    quad_mesh = bpy.data.meshes.new("PlainQuad")
    quad_mesh.from_pydata([(-1.0, -1.0, 0.0), (1.0, -1.0, 0.0), (1.0, 1.0, 0.0), (-1.0, 1.0, 0.0)], [], [(0, 1, 2, 3)])
    quad_mesh.update()
    q_per = bpy.data.objects.new("QuadPeriodic", quad_mesh)
    q_bnd = bpy.data.objects.new("QuadBounded", quad_mesh)
    q_per.location = (5.0, -3.0, 1.2)
    q_per.rotation_euler = (0.0, 0.0, math.radians(30.0))
    q_per.scale = (1.5, 0.75, 1.0)
    q_bnd.location = (-6.0, 4.0, 0.5)
    scene.collection.objects.link(q_per)
    scene.collection.objects.link(q_bnd)
    bpy.context.view_layer.update()

    # Add an unrelated user pass-through modifier with the exact same name as HoY_GN_SplashSpray!
    user_mod = q_per.modifiers.new("HoY_GN_SplashSpray", type="NODES")
    user_ng = bpy.data.node_groups.new("UserCustomSprayNG", "GeometryNodeTree")
    user_ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    user_ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    u_in = user_ng.nodes.new("NodeGroupInput")
    u_out = user_ng.nodes.new("NodeGroupOutput")
    user_ng.links.new(u_in.outputs["Geometry"], u_out.inputs["Geometry"])
    user_mod.node_group = user_ng

    import bl_ext.user_default.hoy_water_caustics_ext.gn_ripples as gn_mod
    img_per = shader_nodes.load_or_refresh_exr_sequence(
        "hoy_wc_seq_foam_sent_per", sentinel_dir / "foam_0001.exr", start_frame=1, num_frames=2, is_loop=True, kind="foam"
    )
    img_bnd = shader_nodes.load_or_refresh_exr_sequence(
        "hoy_wc_seq_foam_sent_bnd", sentinel_dir / "foam_1001.exr", start_frame=1001, num_frames=2, is_loop=True, kind="foam"
    )
    cx_p, cy_p, _ = shader_nodes._world_domain_center_and_z(q_per)
    cx_b, cy_b, _ = shader_nodes._world_domain_center_and_z(q_bnd)
    m_per = gn_mod.build_gn_spray_rig(
        q_per, foam_img=img_per, cx=cx_p, cy=cy_p, domain_size_m=4.0, mode="periodic",
        start_frame=1, num_frames=2, spray_density=2400.0, spray_threshold=0.5, launch_speed=1.5,
    )
    m_bnd = gn_mod.build_gn_spray_rig(
        q_bnd, foam_img=img_bnd, cx=cx_b, cy=cy_b, domain_size_m=4.0, mode="bounded",
        start_frame=1001, num_frames=2, spray_density=2400.0, spray_threshold=0.5, launch_speed=1.5,
    )
    assert user_mod.node_group is user_ng, "User modifier named HoY_GN_SplashSpray was hijacked!"
    assert m_per.node_group.name == "HoY_GN_SplashSpray_Periodic"
    assert m_bnd.node_group.name == "HoY_GN_SplashSpray_Bounded"
    per_exts = {n.extension for n in m_per.node_group.nodes if n.type == "IMAGE_TEXTURE"}
    bnd_exts = {n.extension for n in m_bnd.node_group.nodes if n.type == "IMAGE_TEXTURE"}
    assert per_exts == {"REPEAT"} and bnd_exts == {"EXTEND"}, f"Extension clobbered: {per_exts} vs {bnd_exts}"

    # Step frames and verify droplets emit strictly in the active world quadrant (x > cx_p, y > cy_p).
    scene.frame_set(1)
    scene.frame_set(2)
    deps_q = bpy.context.evaluated_depsgraph_get()
    ev_qp = q_per.evaluated_get(deps_q)
    pts_w = [inst.matrix_world.translation.copy() for inst in deps_q.object_instances if inst.is_instance and inst.parent == ev_qp]
    assert len(pts_w) > 0, "Unsubdivided transformed plain quad emitted zero spray droplets!"
    bad_quad = [p for p in pts_w if p.x < cx_p - 0.15 or p.y < cy_p - 0.15]
    assert len(bad_quad) == 0, f"Spray droplets spawned outside active world quadrant: {bad_quad[:5]}"

    # Active-rig duplicate: duplicate q_per WHILE spray is still attached, resolve fresh ID,
    # rebuild spray -> original image untouched, duplicate has EXACTLY 1 managed spray mod,
    # and detach removes it cleanly (0 managed mods) while preserving user_mod.
    orig_rig_id = "11112222333344445555666677778888"
    img_orig = shader_nodes.load_or_refresh_exr_sequence(
        "hoy_wc_seq_foam_dup_test", sentinel_dir / "foam_0001.exr", start_frame=1, num_frames=2,
        is_loop=True, kind="foam", rig_id=orig_rig_id, owner_obj=q_per,
    )
    q_per[own_mod.KEY_WATER_RIG_ID] = orig_rig_id
    q_dup = q_per.copy()
    scene.collection.objects.link(q_dup)
    bpy.context.view_layer.update()
    new_id, was_dup = own_mod.resolve_water_rig_id(q_dup)
    assert was_dup is True and new_id != orig_rig_id, "Active-spray duplicate shared rig_id!"
    assert own_mod.find_managed_spray_modifier(q_dup) is None, "Copied spray mod survived resolve_water_rig_id!"
    # Rebuild spray on duplicate with a distinct image.
    img_dup = shader_nodes.load_or_refresh_exr_sequence(
        "hoy_wc_seq_foam_dup_other", sentinel_dir / "foam_1001.exr", start_frame=1001, num_frames=2,
        is_loop=True, kind="foam", rig_id=new_id, owner_obj=q_dup,
    )
    gn_mod.build_gn_spray_rig(
        q_dup, foam_img=img_dup, cx=cx_p, cy=cy_p, domain_size_m=4.0, mode="periodic",
        start_frame=1001, num_frames=2, spray_density=2400.0, spray_threshold=0.5, launch_speed=1.5,
    )
    dup_spray_mods = [
        m for m in q_dup.modifiers
        if m.type == "NODES" and own_mod.is_managed_spray_group(getattr(m, "node_group", None))
    ]
    assert len(dup_spray_mods) == 1, f"Duplicate accumulated multiple spray mods: {len(dup_spray_mods)}"
    assert str(img_orig.get("hoy_water_rig_id")) == orig_rig_id, "Original image ownership altered!"
    own_mod.detach_rig(water_obj=q_dup, scene=scene, reconcile_orphans=False)
    dup_spray_after = [
        m for m in q_dup.modifiers
        if m.type == "NODES" and own_mod.is_managed_spray_group(getattr(m, "node_group", None))
    ]
    assert len(dup_spray_after) == 0, f"Duplicate retained managed spray mod after detach: {len(dup_spray_after)}"
    assert any(m.node_group is user_ng for m in q_dup.modifiers), "User modifier was lost on duplicate detach!"
    bpy.data.objects.remove(q_dup, do_unlink=True)

    # Legacy 4593378 spray group (hoy_water_managed_ng + boundary mode, NO hoy_water_group_kind) is recognized & removed.
    legacy_ng = bpy.data.node_groups.new("HoY_GN_SplashSpray_Periodic", "GeometryNodeTree")
    legacy_ng["hoy_water_managed_ng"] = True
    legacy_ng["hoy_water_boundary_mode"] = "periodic"
    q_leg = bpy.data.objects.new("QuadLegacySpray", quad_mesh)
    scene.collection.objects.link(q_leg)
    leg_mod = q_leg.modifiers.new("HoY_GN_SplashSpray", type="NODES")
    leg_mod.node_group = legacy_ng
    q_leg[own_mod.KEY_WATER_SPRAY_UID] = int(leg_mod.persistent_uid)
    found_leg = own_mod.find_managed_spray_modifier(q_leg)
    assert found_leg is not None and int(found_leg.persistent_uid) == int(leg_mod.persistent_uid), "Legacy 4593378 spray group not recognized!"
    own_mod.detach_rig(water_obj=q_leg, scene=scene, reconcile_orphans=False)
    assert len([m for m in q_leg.modifiers if m.type == "NODES"]) == 0, "Legacy 4593378 spray mod survived detach!"
    bpy.data.objects.remove(q_leg, do_unlink=True)
    bpy.data.node_groups.remove(legacy_ng)

    # Unrelated user GN modifier named HoY_GN_Ripples is NOT overwritten; legacy untagged HoY_GN_Ripples IS tagged & hidden.
    q_rip = bpy.data.objects.new("QuadRippleProtect", quad_mesh)
    scene.collection.objects.link(q_rip)
    ur_mod = q_rip.modifiers.new("HoY_GN_Ripples", type="NODES")
    ur_mod.node_group = user_ng
    built_rip_mod = gn_mod.build_gn_ripple_rig(q_rip)
    assert ur_mod.node_group == user_ng and int(built_rip_mod.persistent_uid) != int(ur_mod.persistent_uid), "User HoY_GN_Ripples mod was overwritten!"
    bpy.data.objects.remove(q_rip, do_unlink=True)

    # Rotated 45 deg local thick flat-topped box returns true world-vertex top Z (0.0 m), NOT bbox corner (2.0 m).
    rot_box_me = bpy.data.meshes.new("RotThickBox")
    c45 = math.cos(math.radians(45.0))
    s45 = math.sin(math.radians(45.0))
    def _rot_inv(x, y, z):
        # Local coordinates rotated -45 deg around X so object rotation +45 deg around X lands flat at world z in [-0.5, 0.0]
        return (x, y * c45 + z * s45, -y * s45 + z * c45)
    rb_verts = [
        _rot_inv(x, y, z)
        for z in (-0.5, 0.0)
        for (x, y) in ((-2.0, -2.0), (2.0, -2.0), (2.0, 2.0), (-2.0, 2.0))
    ]
    rot_box_me.from_pydata(rb_verts, [], [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
    rot_box_me.update()
    rot_box = bpy.data.objects.new("RotThickBox", rot_box_me)
    rot_box.rotation_euler = (math.radians(45.0), 0.0, 0.0)
    scene.collection.objects.link(rot_box)
    bpy.context.view_layer.update()
    _rcx, _rcy, rzw = shader_nodes._world_domain_center_and_z(rot_box, use_top_z=True)
    assert abs(rzw - 0.0) < 1e-4, f"Rotated thick box waterline wrong: {rzw} (expected 0.0)"

    # Thick 6-face water box emits spray ONLY from upward-facing top face (z >= -0.02), zero from sides/bottom.
    full_arr = np.zeros((32, 32, 3), dtype=np.float32)
    full_arr[..., 2] = 0.95
    exr_s.write_exr(sentinel_dir / "foam_full_0001.exr", full_arr)
    exr_s.write_exr(sentinel_dir / "foam_full_0002.exr", full_arr)
    img_full = shader_nodes.load_or_refresh_exr_sequence(
        "hoy_wc_seq_foam_full", sentinel_dir / "foam_full_0001.exr", start_frame=1, num_frames=2, is_loop=True, kind="foam"
    )
    gn_mod.build_gn_spray_rig(
        rot_box, foam_img=img_full, cx=0.0, cy=0.0, domain_size_m=4.0, mode="bounded",
        start_frame=1, num_frames=2, spray_density=2400.0, spray_threshold=0.5, launch_speed=2.0,
    )
    scene.frame_set(1)
    scene.frame_set(2)
    deps_rb = bpy.context.evaluated_depsgraph_get()
    ev_rb = rot_box.evaluated_get(deps_rb)
    rb_zs = [inst.matrix_world.translation.z for inst in deps_rb.object_instances if inst.is_instance and inst.parent == ev_rb]
    assert len(rb_zs) > 0, "Thick box top face emitted zero droplets!"
    assert min(rb_zs) >= -0.02, f"Spray emitted from side/bottom face of thick box: min_z={min(rb_zs)}"
    bpy.data.objects.remove(rot_box, do_unlink=True)
    bpy.data.meshes.remove(rot_box_me)

    # Alternating spatial masks across start_frame in (0, 1, 1001): frame sf active right (x>0), sf+1 active left (x<0).
    alt_right = np.zeros((32, 32, 3), dtype=np.float32)
    alt_right[:, 16:, 2] = 0.95
    alt_left = np.zeros((32, 32, 3), dtype=np.float32)
    alt_left[:, :16, 2] = 0.95
    for sf_base in (0, 1, 1001):
        alt_dir = out_root / f"alt_mask_{sf_base}"
        alt_dir.mkdir(parents=True, exist_ok=True)
        exr_s.write_exr(alt_dir / f"foam_{sf_base:04d}.exr", alt_right)
        exr_s.write_exr(alt_dir / f"foam_{sf_base + 1:04d}.exr", alt_left)
        q_alt = bpy.data.objects.new(f"QuadAlt_{sf_base}", quad_mesh)
        q_alt.scale = (2.0, 2.0, 1.0)
        scene.collection.objects.link(q_alt)
        bpy.context.view_layer.update()
        img_alt = shader_nodes.load_or_refresh_exr_sequence(
            f"hoy_wc_seq_alt_{sf_base}", alt_dir / f"foam_{sf_base:04d}.exr",
            start_frame=sf_base, num_frames=2, is_loop=True, kind="foam",
        )
        gn_mod.build_gn_spray_rig(
            q_alt, foam_img=img_alt, cx=0.0, cy=0.0, domain_size_m=4.0, mode="periodic",
            start_frame=sf_base, num_frames=2, spray_density=2400.0, spray_threshold=0.5,
            launch_speed=1.5, lifetime_s=0.08,
        )
        prev_fs = int(scene.frame_start)
        prev_fe = int(scene.frame_end)
        scene.frame_start = int(sf_base)
        scene.frame_end = max(prev_fe, int(sf_base) + 5)
        scene.frame_set(sf_base)
        scene.frame_set(sf_base + 1)
        deps_a = bpy.context.evaluated_depsgraph_get()
        ev_a = q_alt.evaluated_get(deps_a)
        xs_a = [inst.matrix_world.translation.x for inst in deps_a.object_instances if inst.is_instance and inst.parent == ev_a]
        scene.frame_start = prev_fs
        scene.frame_end = prev_fe
        assert len(xs_a) > 0 and max(xs_a) < 0.25, f"Alternating mask failed at sf={sf_base}: xs={xs_a[:5]}"
        bpy.data.objects.remove(q_alt, do_unlink=True)

    # Periodic -> Bounded refresh updates node group cleanly; detach removes it.
    gn_mod.refresh_gn_spray_rig_inputs(
        q_per, m_per, foam_img=img_bnd, cx=cx_p, cy=cy_p, domain_size_m=4.0,
        mode="bounded", start_frame=1001, num_frames=2, is_loop=True,
    )
    assert m_per.node_group.name == "HoY_GN_SplashSpray_Bounded", "Refresh failed to switch periodic->bounded!"

    # Now detach q_per (keeping user_mod intact).
    per_spray_name = m_per.name
    own_mod.detach_rig(water_obj=q_per, scene=scene, reconcile_orphans=False)
    assert own_mod.find_managed_spray_modifier(q_per) is None
    assert per_spray_name not in q_per.modifiers, "Managed spray modifier survived detach!"
    assert user_mod.name in q_per.modifiers and user_mod.node_group is user_ng

    # Stale UID reuse safety: delete managed spray mod, add user GN mod with copied UID, detach must leave user mod intact.
    q_bnd[own_mod.KEY_WATER_SPRAY_UID] = int(q_bnd.get(own_mod.KEY_WATER_SPRAY_UID))
    q_bnd.modifiers.remove(m_bnd)
    user_mod2 = q_bnd.modifiers.new("UserPostDelete", type="NODES")
    user_mod2.node_group = user_ng
    q_bnd[own_mod.KEY_WATER_SPRAY_UID] = int(user_mod2.persistent_uid)
    assert own_mod.find_managed_spray_modifier(q_bnd) is None, "UID check accepted unrelated user GN mod!"
    own_mod.detach_rig(water_obj=q_bnd, scene=scene, reconcile_orphans=False)
    assert user_mod2.name in q_bnd.modifiers and user_mod2.node_group is user_ng

    # Strict EXR preflight rejects missing intermediate normal_0002, wrong hoy:frame,
    # missing hoy:generation_id, wrong hoy:channel_kind, and wrong channel names.
    bad_foam_dir = out_root / "bad_foam_preflight"
    bad_foam_dir.mkdir(parents=True, exist_ok=True)
    foam_mf = json.loads((foam_bake_dir / "manifest.json").read_text(encoding="utf-8"))
    for fr in range(1, int(foam_mf["files"]["num_frames"]) + 1):
        for pat in (foam_mf["files"]["height_pattern"], foam_mf["files"]["normal_pattern"], foam_mf["files"]["caustics_pattern"]):
            (bad_foam_dir / (pat % fr)).write_bytes((foam_bake_dir / (pat % fr)).read_bytes())
        if fr != 2:
            fp = foam_mf["files"]["foam_pattern"] % fr
            (bad_foam_dir / fp).write_bytes((foam_bake_dir / fp).read_bytes())
    (bad_foam_dir / "manifest.json").write_text(json.dumps(foam_mf), encoding="utf-8")
    try:
        shader_nodes.validate_declared_exr_assets(bad_foam_dir, foam_mf, require_foam=True)
        mid_failed = False
    except FileNotFoundError:
        mid_failed = True
    assert mid_failed, "Missing intermediate foam_0002.exr passed preflight!"

    # Missing intermediate normal_0002.exr
    (bad_foam_dir / "foam_0002.exr").write_bytes((foam_bake_dir / "foam_0002.exr").read_bytes())
    saved_n2 = (bad_foam_dir / "normal_0002.exr").read_bytes()
    (bad_foam_dir / "normal_0002.exr").unlink()
    try:
        shader_nodes.validate_declared_exr_assets(bad_foam_dir, foam_mf, require_foam=False)
        n2_failed = False
    except FileNotFoundError:
        n2_failed = True
    assert n2_failed, "Missing intermediate normal_0002.exr passed preflight!"
    (bad_foam_dir / "normal_0002.exr").write_bytes(saved_n2)

    # Wrong hoy:frame, missing hoy:generation_id, wrong hoy:channel_kind, wrong channel names
    h1_p = bad_foam_dir / "height_0001.exr"
    h1_arr, _ = exr_s.read_exr(h1_p)
    for label, attrs, ch_override in (
        ("wrong_frame", {"hoy:generator": "hoy-water-caustics", "hoy:generation_id": foam_mf["generation_id"], "hoy:channel_kind": "height", "hoy:frame": 99}, None),
        ("missing_gen", {"hoy:generator": "hoy-water-caustics", "hoy:channel_kind": "height", "hoy:frame": 1}, None),
        ("wrong_kind", {"hoy:generator": "hoy-water-caustics", "hoy:generation_id": foam_mf["generation_id"], "hoy:channel_kind": "foam", "hoy:frame": 1}, None),
        ("wrong_ch", {"hoy:generator": "hoy-water-caustics", "hoy:generation_id": foam_mf["generation_id"], "hoy:channel_kind": "height", "hoy:frame": 1}, ("X",)),
    ):
        if ch_override is None:
            exr_s.write_exr(h1_p, h1_arr, extra_attribs=attrs)
        else:
            import OpenImageIO as oiio
            sp_bad = oiio.ImageSpec(h1_arr.shape[1], h1_arr.shape[0], 1, oiio.FLOAT)
            sp_bad.channelnames = ch_override
            for ak, av in attrs.items():
                sp_bad.attribute(ak, av)
            out_bad = oiio.ImageOutput.create(str(h1_p))
            out_bad.open(str(h1_p), sp_bad)
            out_bad.write_image(np.ascontiguousarray(h1_arr, dtype=np.float32))
            out_bad.close()
        try:
            shader_nodes.validate_declared_exr_assets(bad_foam_dir, foam_mf, require_foam=False)
            bad_rejected = False
        except ValueError:
            bad_rejected = True
        assert bad_rejected, f"Preflight failed to reject {label}!"

    # (f) r5 regressions: fully rigged duplicate material restoration, direct API preflight contract,
    # idempotent repeated build_gn_ripple_rig on name collision, Solidify evaluated waterline,
    # rotated 45 deg X + nonuniform scale (1, 2, 1) exact vertical-face rejection, and loop wrap mask return.
    # f1. Fully rigged duplicate restores orig_mat (never inherits original managed mat A after detach).
    orig_w_mat = bpy.data.materials.new("OrigWaterMatR5")
    fr_orig = bpy.data.objects.new("FullRigWaterOrig", quad_mesh.copy())
    fr_orig.data.materials.append(orig_w_mat)
    scene.collection.objects.link(fr_orig)
    fr_rig_id, _ = own_mod.resolve_water_rig_id(fr_orig)
    managed_a = bpy.data.materials.new("HoY_WaterMat_A_R5")
    own_mod.bind_water_managed_material(fr_orig, managed_a)
    fr_sub = fr_orig.modifiers.new("HoY_Water_Subsurf", type="SUBSURF")
    fr_orig[own_mod.KEY_WATER_SUBSURF_UID] = int(fr_sub.persistent_uid)
    fr_img = shader_nodes.load_or_refresh_exr_sequence(
        "hoy_wc_seq_fr_orig", sentinel_dir / "foam_0001.exr", start_frame=1, num_frames=2,
        is_loop=True, kind="foam", rig_id=fr_rig_id, owner_obj=fr_orig,
    )
    gn_mod.build_gn_spray_rig(
        fr_orig, foam_img=fr_img, cx=0.0, cy=0.0, domain_size_m=4.0, mode="periodic",
        start_frame=1, num_frames=2, spray_density=2400.0, spray_threshold=0.5, launch_speed=1.5,
    )
    fr_dup = fr_orig.copy()
    fr_dup.data = fr_orig.data.copy()
    scene.collection.objects.link(fr_dup)
    bpy.context.view_layer.update()
    dup_id, was_dup_fr = own_mod.resolve_water_rig_id(fr_dup)
    assert was_dup_fr is True and dup_id != fr_rig_id
    assert fr_dup.material_slots[0].material == orig_w_mat, "Duplicate did not restore orig_w_mat!"
    assert own_mod.find_managed_spray_modifier(fr_dup) is None
    assert own_mod.find_managed_subsurf_modifier(fr_dup) is None
    # Enumerate actual modifiers (not just UID lookup helpers) to verify zero copied managed mods survived.
    assert not any(
        m.type == "SUBSURF" and m.name.startswith("HoY_Water_Subsurf") for m in fr_dup.modifiers
    ), f"Copied Subsurf modifier survived on duplicate: {[m.name for m in fr_dup.modifiers]}"
    assert not any(
        m.type == "NODES" and own_mod.is_managed_spray_group(getattr(m, "node_group", None)) for m in fr_dup.modifiers
    ), f"Copied spray modifier survived on duplicate: {[m.name for m in fr_dup.modifiers]}"
    managed_b = bpy.data.materials.new("HoY_WaterMat_B_R5")
    own_mod.bind_water_managed_material(fr_dup, managed_b)
    own_mod.detach_rig(water_obj=fr_dup, scene=scene, reconcile_orphans=False)
    assert fr_dup.material_slots[0].material == orig_w_mat, "Detached duplicate stuck on managed_a!"
    assert fr_orig.material_slots[0].material == managed_a, "Original water lost managed_a!"
    assert own_mod.find_managed_spray_modifier(fr_orig) is not None, "Original water lost spray!"
    own_mod.detach_rig(water_obj=fr_orig, scene=scene, reconcile_orphans=False)
    bpy.data.objects.remove(fr_dup, do_unlink=True)
    bpy.data.objects.remove(fr_orig, do_unlink=True)
    bpy.data.materials.remove(orig_w_mat)

    # f2. Direct apply_water_caustic_rig preflight rejects incomplete manifest/dir pair, missing gen_id, and missing direct EXR.
    missing_p = bad_foam_dir / "does_not_exist.exr"
    for case_name, kwargs in (
        ("manifest_without_dir", dict(manifest=foam_mf, seq_dir=None)),
        ("missing_direct_path", dict(manifest=None, seq_dir=None, height_pattern_first=missing_p)),
        ("missing_gen_id", dict(manifest=dict(foam_mf, generation_id=""), seq_dir=foam_bake_dir)),
        ("none_gen_id", dict(manifest=dict(foam_mf, generation_id=None), seq_dir=foam_bake_dir)),
        ("zero_num_frames", dict(manifest=dict(foam_mf, files=dict(foam_mf["files"], num_frames=0)), seq_dir=foam_bake_dir)),
        ("float_resolution", dict(manifest=dict(foam_mf, config=dict(foam_mf["config"], resolution=512.9)), seq_dir=foam_bake_dir)),
        ("zero_domain_size", dict(manifest=dict(foam_mf, config=dict(foam_mf["config"], domain_size_m=0.0)), seq_dir=foam_bake_dir)),
        ("str_bathy_flag", dict(manifest=dict(foam_mf, files=dict(foam_mf["files"], bathymetry_used="false")), seq_dir=foam_bake_dir)),
        ("mismatch_cfg_nf", dict(manifest=dict(foam_mf, config=dict(foam_mf["config"], num_frames=99)), seq_dir=foam_bake_dir)),
        ("bad_end_frame", dict(manifest=dict(foam_mf, files=dict(foam_mf["files"], end_frame=999)), seq_dir=foam_bake_dir)),
    ):
        call_kw = dict(
            height_pattern_first=foam_bake_dir / "height_0001.exr",
            normal_pattern_first=foam_bake_dir / "normal_0001.exr",
            caustics_pattern_first=foam_bake_dir / "caustics_0001.exr",
            projection_mode="SHADER_PROJECTION",
        )
        call_kw.update(kwargs)
        try:
            shader_nodes.apply_water_caustic_rig(scene, q_per, floor_a, **call_kw)
            rejected = False
        except (ValueError, FileNotFoundError):
            rejected = True
        assert rejected, f"Direct apply_water_caustic_rig failed to reject {case_name}!"

    # f3. Repeated build_gn_ripple_rig with user modifier named HoY_GN_Ripples is idempotent (1 managed mod after 2 builds).
    q_r2 = bpy.data.objects.new("QuadRippleIdemp", quad_mesh)
    scene.collection.objects.link(q_r2)
    u_r2 = q_r2.modifiers.new("HoY_GN_Ripples", type="NODES")
    u_r2.node_group = user_ng
    rm1 = gn_mod.build_gn_ripple_rig(q_r2)
    rm2 = gn_mod.build_gn_ripple_rig(q_r2)
    assert int(rm1.persistent_uid) == int(rm2.persistent_uid), "Repeated build_gn_ripple_rig stacked duplicate modifiers!"
    assert u_r2.node_group == user_ng
    bpy.data.objects.remove(q_r2, do_unlink=True)

    # f4. Solidify modifier evaluated waterline (plane at z=0 with +0.4 offset -> top_z=0.4).
    q_sol = bpy.data.objects.new("QuadSolidify", quad_mesh)
    sol_mod = q_sol.modifiers.new("Sol", type="SOLIDIFY")
    sol_mod.thickness = 0.4
    sol_mod.offset = 1.0
    scene.collection.objects.link(q_sol)
    bpy.context.view_layer.update()
    _scx, _scy, szw = shader_nodes._world_domain_center_and_z(q_sol, use_top_z=True)
    assert abs(szw - 0.4) < 1e-4, f"Evaluated Solidify waterline wrong: {szw} (expected 0.4)"
    bpy.data.objects.remove(q_sol, do_unlink=True)

    # f5. Rotated 45 deg X + nonuniform scale (1, 2, 1): vertical world-side face emits ZERO droplets.
    # Choose local normal (0, -sqrt(2), 1) tilted so inverse-transpose M^-T * n_local = (0, -1, 0) in world space.
    # Tangent in local coords along world Z: d = M^-1 * (0, 0, 1) = (0, 1/(2*sqrt(2)), 1/sqrt(2)).
    inv_rt2 = 1.0 / math.sqrt(2.0)
    vp_me = bpy.data.meshes.new("VerticalRotScaledFace")
    dy_l = 0.5 * inv_rt2
    dz_l = inv_rt2
    vp_me.from_pydata(
        [(-1.0, -dy_l, -dz_l), (1.0, -dy_l, -dz_l), (1.0, dy_l, dz_l), (-1.0, dy_l, dz_l)],
        [],
        [(0, 1, 2, 3)],
    )
    vp_me.update()
    vp_obj = bpy.data.objects.new("VerticalRotScaledFace", vp_me)
    vp_obj.rotation_euler = (math.radians(45.0), 0.0, 0.0)
    vp_obj.scale = (1.0, 2.0, 1.0)
    scene.collection.objects.link(vp_obj)
    bpy.context.view_layer.update()
    gn_mod.build_gn_spray_rig(
        vp_obj, foam_img=img_full, cx=0.0, cy=0.0, domain_size_m=4.0, mode="bounded",
        start_frame=1, num_frames=2, spray_density=8000.0, spray_threshold=0.5, launch_speed=1.5,
    )
    scene.frame_set(1)
    scene.frame_set(2)
    deps_vp = bpy.context.evaluated_depsgraph_get()
    ev_vp = vp_obj.evaluated_get(deps_vp)
    vp_cnt = sum(1 for inst in deps_vp.object_instances if inst.is_instance and inst.parent == ev_vp)
    assert vp_cnt == 0, f"Vertical world face under rot45+scale(1,2,1) erroneously emitted {vp_cnt} droplets!"
    bpy.data.objects.remove(vp_obj, do_unlink=True)
    bpy.data.meshes.remove(vp_me)

    # f6. Loop wrap returns to first spatial mask (frame 1=right, 2=left, 3=right).
    alt_dir_w = out_root / "alt_wrap"
    alt_dir_w.mkdir(parents=True, exist_ok=True)
    exr_s.write_exr(alt_dir_w / "foam_0001.exr", alt_right)
    exr_s.write_exr(alt_dir_w / "foam_0002.exr", alt_left)
    q_wr = bpy.data.objects.new("QuadWrap", quad_mesh)
    q_wr.scale = (2.0, 2.0, 1.0)
    scene.collection.objects.link(q_wr)
    bpy.context.view_layer.update()
    img_wr = shader_nodes.load_or_refresh_exr_sequence(
        "hoy_wc_seq_wrap", alt_dir_w / "foam_0001.exr", start_frame=1, num_frames=2, is_loop=True, kind="foam",
    )
    gn_mod.build_gn_spray_rig(
        q_wr, foam_img=img_wr, cx=0.0, cy=0.0, domain_size_m=4.0, mode="periodic",
        start_frame=1, num_frames=2, spray_density=4800.0, spray_threshold=0.5, launch_speed=1.5, lifetime_s=0.06,
    )
    scene.frame_start = 1
    scene.frame_end = 5
    scene.frame_set(1)
    scene.frame_set(2)
    deps_wr2 = bpy.context.evaluated_depsgraph_get()
    ev_wr2 = q_wr.evaluated_get(deps_wr2)
    pts_f2 = sorted(round(inst.matrix_world.translation.x, 4) for inst in deps_wr2.object_instances if inst.is_instance and inst.parent == ev_wr2)
    scene.frame_set(3)
    deps_wr = bpy.context.evaluated_depsgraph_get()
    ev_wr = q_wr.evaluated_get(deps_wr)
    xs_wr = [inst.matrix_world.translation.x for inst in deps_wr.object_instances if inst.is_instance and inst.parent == ev_wr]
    assert len(xs_wr) > 0 and min(xs_wr) > -0.25, f"Loop wrap did not return to right mask at frame 3: xs={xs_wr[:5]}"
    scene.frame_set(4)
    deps_wr4 = bpy.context.evaluated_depsgraph_get()
    ev_wr4 = q_wr.evaluated_get(deps_wr4)
    pts_f4 = sorted(round(inst.matrix_world.translation.x, 4) for inst in deps_wr4.object_instances if inst.is_instance and inst.parent == ev_wr4)
    assert len(pts_f2) > 0 and len(pts_f4) == len(pts_f2), f"Wrapped loop seed did not repeat droplet count: f2={len(pts_f2)} vs f4={len(pts_f4)}"
    # Verify per-droplet random scale variation (0.35x - 1.25x) produces non-uniform positive scales.
    scales_wr4 = [inst.matrix_world.to_scale().x for inst in deps_wr4.object_instances if inst.is_instance and inst.parent == ev_wr4]
    assert min(scales_wr4) > 0.1 and (max(scales_wr4) / max(min(scales_wr4), 1e-6)) > 1.25, (
        f"Expected varied droplet scales, got min={min(scales_wr4):.4f} max={max(scales_wr4):.4f}"
    )
    bpy.data.objects.remove(q_wr, do_unlink=True)

    # Stale v5 spray group is NOT reused by v6 builder.
    stale_v5 = bpy.data.node_groups.new("StaleV5Spray", "GeometryNodeTree")
    stale_v5["hoy_water_managed_ng"] = True
    stale_v5["hoy_water_group_kind"] = "spray"
    stale_v5["hoy_water_boundary_mode"] = "periodic"
    stale_v5["hoy_water_graph_version"] = 5
    assert not gn_mod._is_valid_managed_spray_group(stale_v5, "periodic"), "Stale v5 group accepted as v6!"
    bpy.data.node_groups.remove(stale_v5)

    for o in (q_per, q_bnd):
        bpy.data.objects.remove(o, do_unlink=True)
    bpy.data.meshes.remove(quad_mesh)
    bpy.data.node_groups.remove(user_ng)
    results["review_regressions_ok"] = True

use_nodes_warnings = [
    str(w.message) for w in caught if "use_nodes" in str(w.message).lower()
]
assert not use_nodes_warnings, f"Unexpected .use_nodes warnings: {use_nodes_warnings}"
results["zero_use_nodes_warnings"] = True

(out_root / "smoke_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
print("SMOKE_OK", json.dumps(results))
'''


class TestBlenderSmoke(unittest.TestCase):
    def test_extension_isolated_subprocess_smoke(self) -> None:
        blender_exe = _find_blender_exe()
        if not blender_exe.is_file():
            self.skipTest(f"Blender executable not found at {blender_exe}")

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            zip_out = tdir / "dist"
            cfg_dir = tdir / "user_config"
            ext_dir = tdir / "user_extensions"
            work_dir = tdir / "work"
            for d in (zip_out, cfg_dir, ext_dir, work_dir):
                d.mkdir(parents=True, exist_ok=True)

            ext_zip = _build_extension_zip(zip_out, blender_exe)
            self.assertTrue(ext_zip.is_file())
            env = _isolated_blender_env(cfg_dir, ext_dir)

            # Install and enable the freshly built extension zip in the isolated profile.
            _run_blender(
                blender_exe,
                [
                    "--command",
                    "extension",
                    "install-file",
                    "-r",
                    "user_default",
                    "-e",
                    str(ext_zip),
                ],
                cwd=work_dir,
                env=env,
                timeout_s=90.0,
            )

            script_path = tdir / "smoke_inner.py"
            script_path.write_text(_SMOKE_INNER_SCRIPT, encoding="utf-8", newline="\n")
            proc = _run_blender(
                blender_exe,
                ["--python", str(script_path), "--", str(work_dir)],
                cwd=work_dir,
                env=env,
                timeout_s=240.0,
            )
            self.assertIn("SMOKE_OK", proc.stdout)
            res_file = work_dir / "smoke_results.json"
            self.assertTrue(res_file.is_file())


if __name__ == "__main__":
    unittest.main()
