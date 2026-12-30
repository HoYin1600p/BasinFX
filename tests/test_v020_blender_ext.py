"""Tests for BasinFX v0.2.0 extension parity gate, RNA/UI, operators, and state transitions."""

from __future__ import annotations

import json
import os
import shutil
import subprocess  # nosec B404
import sys
import tempfile
import tomllib
import unittest
import zipfile
from pathlib import Path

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
    timeout_s: float = 240.0,
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(  # nosec B603
        [str(blender_exe), "-b", "--python-exit-code", "1", *args],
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


_INNER_V020_SCRIPT = r'''
import json
import math
from pathlib import Path
import sys
import warnings

import bpy
import numpy as np

out_root = Path(sys.argv[sys.argv.index("--") + 1])
results = {}


def _make_plane(name, *, size=4.0, loc=(0.0, 0.0, 0.0), subdiv=0, flip=False):
    import bmesh

    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=max(1, subdiv + 1), y_segments=max(1, subdiv + 1), size=size * 0.5)
    if flip:
        bmesh.ops.reverse_faces(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = loc
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _make_principled_mat(name, color=(0.55, 0.45, 0.35, 1.0), roughness=0.5):
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    if nt is None:
        mat.use_nodes = True
        nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = color
    bsdf.inputs["Roughness"].default_value = roughness
    return mat


def _find_splice_ng(rig_id, *, absorb_only=None):
    for ng in bpy.data.node_groups:
        if (
            getattr(ng, "type", "") == "SHADER"
            and bool(ng.get("hoy_water_managed_ng"))
            and ng.get("hoy_water_group_kind") == "caustic_splice"
            and str(ng.get("hoy_water_rig_id", "")) == str(rig_id)
        ):
            if absorb_only is None:
                return ng
            if bool(ng.get("hoy_water_splice_absorb_only", False)) == bool(absorb_only):
                return ng
    return None


def _has_splice_node(mat, rig_id=None):
    nt = getattr(mat, "node_tree", None)
    if nt is None:
        return False
    for nd in nt.nodes:
        if nd.type == "GROUP" and bool(nd.get("hoy_water_caustic_splice")):
            if rig_id is None or str(nd.get("hoy_water_rig_id", "")) == str(rig_id):
                return True
    return False


def _reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _expect_op_error(op_fn, expected_substr=None):
    try:
        res = op_fn()
    except RuntimeError as exc:
        if expected_substr is not None:
            assert expected_substr in str(exc), f"Expected {expected_substr!r} in {exc!r}"
        return
    assert res == {"CANCELLED"}, f"Expected CANCELLED or RuntimeError, got {res!r}"


with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always", DeprecationWarning)

    # 1. Verify v0.2.0 RNA properties and new operators exist with backwards-compatible defaults.
    scene = bpy.context.scene
    props = scene.hoy_water_caustics
    expected_defaults = {
        "caustics_max_peak": 0.0,
        "grazing_blur_scale": False,
        "use_custom_center_xy": False,
        "tile_world_xy": False,
        "offshore_fade_start_m": 0.0,
        "offshore_fade_end_m": 0.0,
        "splice_into_existing_material": False,
        "splice_apply_absorption": True,
        "splice_into_existing_water": False,
        "water_normal_blend": 0.85,
        "caustic_contrast": 1.0,
        "caustic_camera_max_peak": 0.0,
        "secondary_output_dir": "",
        "caustic_golden_mix": 0.0,
        "lighting_preset_mode": "AUTO",
        "water_shader_style": "GLASS",
        "auto_fix_open_water_normals": False,
    }
    for attr, expected in expected_defaults.items():
        assert hasattr(props, attr), f"Missing property {attr}"
        actual = getattr(props, attr)
        if isinstance(expected, float):
            assert abs(float(actual) - expected) < 1e-6, f"{attr}: {actual} != {expected}"
        else:
            assert actual == expected, f"{attr}: {actual!r} != {expected!r}"
    assert tuple(round(float(x), 6) for x in props.domain_center_xy) == (0.0, 0.0)
    assert props.receiver_collection is None
    assert hasattr(bpy.ops.hoy_water, "sync_lighting_preset")
    assert hasattr(bpy.ops.hoy_water, "fix_water_normals")

    # Preset application maps optics defaults cleanly.
    assert bpy.ops.hoy_water.apply_water_preset() == {"FINISHED"}
    assert abs(float(props.caustics_max_peak) - 0.0) < 1e-6
    assert props.grazing_blur_scale is False
    results["props_and_ops_ok"] = True

    # 2. Invalid caustics_max_peak in (0, 1.5) rejected cleanly.
    primary_dir = out_root / "primary_seq"
    props.output_dir = str(primary_dir)
    props.overwrite = True
    props.resolution = 32
    props.num_frames = 2
    props.start_frame = 1
    props.fps = 24.0
    props.mode = "periodic"
    props.domain_size_m = 4.0
    props.depth_m = 1.4
    props.warmup_frames = 4
    props.loop = True
    props.rays_per_cell_axis = 1
    props.foam_enabled = True
    props.caustics_max_peak = 0.8
    _expect_op_error(bpy.ops.hoy_water.bake_sequence, "caustics_max_peak")
    props.caustics_max_peak = 1.49
    _expect_op_error(bpy.ops.hoy_water.bake_sequence, "caustics_max_peak")
    results["invalid_peak_rejected"] = True

    # 3. Bake valid primary (with foam + caustics_max_peak + grazing_blur_scale) and secondary sequences.
    props.caustics_max_peak = 6.0
    props.grazing_blur_scale = True
    props.sun_dir = (0.20, -0.15, -0.968)
    assert bpy.ops.hoy_water.bake_sequence() == {"FINISHED"}
    primary_manifest_path = Path(props.last_manifest_path)
    primary_manifest = json.loads(primary_manifest_path.read_text(encoding="utf-8"))
    assert abs(float(primary_manifest["config"]["caustics_max_peak"]) - 6.0) < 1e-6
    assert primary_manifest["config"]["grazing_blur_scale"] is True

    secondary_dir = out_root / "secondary_seq"
    props.output_dir = str(secondary_dir)
    props.sun_dir = (0.72, -0.25, -0.648)
    props.caustics_max_peak = 0.0
    props.grazing_blur_scale = False
    assert bpy.ops.hoy_water.bake_sequence() == {"FINISHED"}
    secondary_manifest_path = Path(props.last_manifest_path)

    # Restore primary manifest as active
    props.output_dir = str(primary_dir)
    props.last_manifest_path = str(primary_manifest_path)
    props.last_generation_id = primary_manifest["generation_id"]
    results["primary_secondary_baked"] = True

    # 4. Build scene objects
    water = _make_plane("Water", size=4.0, loc=(0.0, 0.0, 0.0), subdiv=2)
    floor = _make_plane("Floor", size=6.0, loc=(0.0, 0.0, -1.4), subdiv=1)
    orig_floor_mat = _make_principled_mat("OrigFloorMat", (0.7, 0.6, 0.4, 1.0), 0.65)
    floor.data.materials.append(orig_floor_mat)
    orig_water_mat = _make_principled_mat("OrigWaterMat", (0.1, 0.3, 0.4, 1.0), 0.05)
    water.data.materials.append(orig_water_mat)

    sun_data = bpy.data.lights.new("TestSun", type="SUN")
    sun_data.energy = 4.0
    sun = bpy.data.objects.new("TestSun", sun_data)
    sun.rotation_euler = (0.3, 0.1, 0.0)
    scene.collection.objects.link(sun)

    props.water_object = water
    props.floor_object = floor
    props.sun_object = sun
    props.gobo_sun_energy = 4.0

    # 5. Invalid secondary_output_dir fails BEFORE mutating scene.
    props.secondary_output_dir = str(out_root / "does_not_exist_seq")
    props.projection_mode = "GOBO_PLUS_ABSORPTION"
    _expect_op_error(bpy.ops.hoy_water.apply_water_caustic_rig, "Secondary manifest")
    assert floor.active_material is orig_floor_mat
    assert water.active_material is orig_water_mat
    assert not any(o.get("hoy_water_gobo_rig_id") for o in bpy.data.objects)
    props.secondary_output_dir = str(secondary_dir)
    results["invalid_secondary_no_mutation"] = True

    # 6. replace -> splice -> replace on floor (GOBO_PLUS_ABSORPTION)
    props.projection_mode = "GOBO_PLUS_ABSORPTION"
    props.splice_into_existing_material = False
    props.splice_apply_absorption = True
    props.caustic_strength = 1.0
    props.caustic_contrast = 1.25
    props.caustic_camera_max_peak = 0.5  # (0,1) clamped up to 1.0 inside shader
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    rig_id = str(water["hoy_water_rig_id"])
    assert floor.active_material is not orig_floor_mat
    assert floor.active_material.name.startswith("HoY_FloorMat_")
    assert not _has_splice_node(orig_floor_mat, rig_id)

    props.splice_into_existing_material = True
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    assert floor.active_material is orig_floor_mat
    assert _has_splice_node(orig_floor_mat, rig_id)

    props.splice_into_existing_material = False
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    assert floor.active_material is not orig_floor_mat
    assert floor.active_material.name.startswith("HoY_FloorMat_")
    assert not _has_splice_node(orig_floor_mat, rig_id)
    results["replace_splice_replace_ok"] = True

    # 7. DAY -> NIGHT -> NIGHT -> DAY + NIGHT -> reapply -> DAY
    gobo = water["hoy_water_gobo_obj"]
    assert gobo is not None
    orig_gobo_energy = float(gobo.data.energy)
    assert orig_gobo_energy > 0.0

    props.lighting_preset_mode = "DAY"
    assert bpy.ops.hoy_water.sync_lighting_preset() == {"FINISHED"}
    assert abs(float(gobo.data.energy) - orig_gobo_energy) < 1e-5
    assert abs(float(gobo.data.node_tree.nodes["HoY_CausticStrength"].outputs[0].default_value) - 1.0) < 1e-5
    assert abs(float(gobo.data.node_tree.nodes["HoY_Caustic_Golden_Mix"].outputs[0].default_value) - 0.0) < 1e-5

    props.lighting_preset_mode = "GOLDEN"
    props.caustic_golden_mix = 0.0
    assert bpy.ops.hoy_water.sync_lighting_preset() == {"FINISHED"}
    assert abs(float(gobo.data.node_tree.nodes["HoY_Caustic_Golden_Mix"].outputs[0].default_value) - 1.0) < 1e-5
    assert abs(float(props.caustic_golden_mix) - 1.0) < 1e-5

    props.lighting_preset_mode = "NIGHT"
    assert bpy.ops.hoy_water.sync_lighting_preset() == {"FINISHED"}
    assert abs(float(gobo.data.energy) - 0.0) < 1e-6
    assert abs(float(gobo.data.node_tree.nodes["HoY_CausticStrength"].outputs[0].default_value) - 0.0) < 1e-6

    # Second NIGHT sync must NOT clobber saved base energy with 0.0
    assert bpy.ops.hoy_water.sync_lighting_preset() == {"FINISHED"}
    assert abs(float(gobo.data.energy) - 0.0) < 1e-6

    props.lighting_preset_mode = "DAY"
    assert bpy.ops.hoy_water.sync_lighting_preset() == {"FINISHED"}
    assert abs(float(gobo.data.energy) - orig_gobo_energy) < 1e-5
    assert abs(float(gobo.data.node_tree.nodes["HoY_CausticStrength"].outputs[0].default_value) - 1.0) < 1e-5

    # NIGHT -> reapply -> DAY keeps fresh energy
    props.lighting_preset_mode = "NIGHT"
    assert bpy.ops.hoy_water.sync_lighting_preset() == {"FINISHED"}
    assert abs(float(gobo.data.energy) - 0.0) < 1e-6
    sun_data.energy = 6.5
    props.gobo_sun_energy = 6.5
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    gobo = water["hoy_water_gobo_obj"]
    reapplied_energy = float(gobo.data.energy)
    assert reapplied_energy > orig_gobo_energy
    assert "hoy_water_gobo_base_energy" not in gobo
    props.lighting_preset_mode = "DAY"
    assert bpy.ops.hoy_water.sync_lighting_preset() == {"FINISHED"}
    assert abs(float(gobo.data.energy) - reapplied_energy) < 1e-5
    sun_data.energy = 4.0
    results["lighting_sync_cycles_ok"] = True

    # 8. Frame advancement inside HoY_CausticSplice_* with use_persistent_data=True
    props.projection_mode = "SHADER_PROJECTION"
    props.splice_into_existing_material = True
    props.caustic_golden_mix = 0.0
    props.secondary_output_dir = ""
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    splice_ng = _find_splice_ng(rig_id, absorb_only=False)
    assert splice_ng is not None
    tex_nodes = [n for n in splice_ng.nodes if n.type == "TEX_IMAGE" and n.image and n.image.source == "SEQUENCE"]
    assert tex_nodes, "Expected sequence TEX_IMAGE node inside HoY_CausticSplice_*"
    for tn in tex_nodes:
        assert tn.image_user.use_auto_refresh is True
        assert int(tn.image_user.frame_start) == 1
        assert int(tn.image_user.frame_duration) == 2
        assert tn.image_user.use_cyclic is True

    # Tiny CPU Cycles render frame 1 -> frame 2 with use_persistent_data=True
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 1
    scene.cycles.use_denoising = False
    scene.render.use_persistent_data = True
    scene.render.resolution_x = 16
    scene.render.resolution_y = 16
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "OPEN_EXR"
    cam_data = bpy.data.cameras.new("Cam")
    cam = bpy.data.objects.new("Cam", cam_data)
    cam.location = (0.0, -3.5, 2.5)
    cam.rotation_euler = (math.radians(52.0), 0.0, 0.0)
    scene.collection.objects.link(cam)
    scene.camera = cam

    # Test with floor directly visible so splice sequence frame change is exercised
    water.hide_render = True
    for fr in (1, 2):
        scene.frame_set(fr)
        scene.render.filepath = str(out_root / f"frame_{fr}.exr")
        bpy.ops.render.render(write_still=True)
        assert (out_root / f"frame_{fr}.exr").is_file()
    water.hide_render = False
    results["persistent_frame_advance_ok"] = True

    # 9. splice_into_existing_water=True + receiver_collection (nested child col) + detach clean restore
    recv_parent = bpy.data.collections.new("Receivers")
    recv_child = bpy.data.collections.new("ReceiversNested")
    recv_parent.children.link(recv_child)
    scene.collection.children.link(recv_parent)
    recv_obj = _make_plane("WallReceiver", size=2.0, loc=(0.5, 0.0, -1.0))
    recv_mat = _make_principled_mat("OrigRecvMat", (0.8, 0.8, 0.7, 1.0), 0.4)
    recv_obj.data.materials.append(recv_mat)
    # Move into nested child collection
    scene.collection.objects.unlink(recv_obj)
    recv_child.objects.link(recv_obj)

    props.splice_into_existing_water = True
    props.water_normal_blend = 0.75
    props.receiver_collection = recv_parent
    props.tile_world_xy = True
    props.offshore_fade_start_m = 1.0
    props.offshore_fade_end_m = 2.0
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    assert water.active_material is not orig_water_mat
    assert bool(water.active_material.get("hoy_water_water_splice"))
    assert _has_splice_node(recv_obj.active_material, rig_id)

    assert bpy.ops.hoy_water.detach_water_caustic_rig() == {"FINISHED"}
    assert water.active_material is orig_water_mat
    assert floor.active_material is orig_floor_mat
    assert not _has_splice_node(orig_floor_mat, rig_id)
    assert recv_obj.active_material is recv_mat
    assert not _has_splice_node(recv_mat, rig_id)
    assert _find_splice_ng(rig_id) is None
    results["water_splice_receiver_detach_ok"] = True

    # Reset splice/horizon flags
    props.splice_into_existing_water = False
    props.splice_into_existing_material = False
    props.receiver_collection = None
    props.tile_world_xy = False
    props.offshore_fade_start_m = 0.0
    props.offshore_fade_end_m = 0.0

    # 10. water_shader_style="REFRACTION" + auto_fix_open_water_normals + fix_water_normals operator
    inv_water = _make_plane("InvertedWater", size=4.0, loc=(0.0, 0.0, 0.0), flip=True)
    assert inv_water.data.polygons[0].normal.z < -0.5
    props.water_object = inv_water
    props.water_shader_style = "REFRACTION"
    props.auto_fix_open_water_normals = True
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    assert inv_water.data.polygons[0].normal.z > 0.5
    assert any(n.type == "BSDF_REFRACTION" for n in inv_water.active_material.node_tree.nodes)
    assert bpy.ops.hoy_water.detach_water_caustic_rig() == {"FINISHED"}

    # Standalone fix_water_normals operator
    inv_water2 = _make_plane("InvertedWater2", size=4.0, loc=(0.0, 0.0, 0.0), flip=True)
    props.water_object = inv_water2
    assert bpy.ops.hoy_water.fix_water_normals() == {"FINISHED"}
    assert inv_water2.data.polygons[0].normal.z > 0.5
    results["refraction_and_normals_ok"] = True

    # 11. use_custom_center_xy pass-through to bake, apply, and GN spray
    props.water_object = water
    props.use_custom_center_xy = True
    props.domain_center_xy = (1.25, -0.75)
    props.output_dir = str(out_root / "centered_seq")
    props.overwrite = True
    props.foam_enabled = True
    props.caustics_max_peak = 0.0
    props.grazing_blur_scale = False
    props.water_shader_style = "GLASS"
    props.auto_fix_open_water_normals = False
    assert bpy.ops.hoy_water.bake_sequence() == {"FINISHED"}
    assert "hoy_water_bake_center_xy" in water
    assert abs(float(water["hoy_water_bake_center_xy"][0]) - 1.25) < 1e-4
    assert abs(float(water["hoy_water_bake_center_xy"][1]) + 0.75) < 1e-4

    props.projection_mode = "GOBO_PLUS_ABSORPTION"
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    gobo_c = water["hoy_water_gobo_obj"]
    desc_c = json.loads(str(gobo_c["hoy_water_gobo_build_desc"]))
    assert abs(float(desc_c["cx"]) - 1.25) < 1e-4
    assert abs(float(desc_c["cy"]) + 0.75) < 1e-4

    assert bpy.ops.hoy_water.build_gn_spray_rig() == {"FINISHED"}
    spray_mod = next(m for m in water.modifiers if m.type == "NODES" and m.name.startswith("HoY_GN_SplashSpray"))
    spray_inputs = {
        item.name: item.identifier
        for item in spray_mod.node_group.interface.items_tree
        if getattr(item, "in_out", None) == "INPUT"
    }
    cx_val = getattr(spray_mod.properties.inputs, spray_inputs["Domain Center X"]).value
    cy_val = getattr(spray_mod.properties.inputs, spray_inputs["Domain Center Y"]).value
    assert abs(float(cx_val) - 1.25) < 1e-4
    assert abs(float(cy_val) + 0.75) < 1e-4

    assert bpy.ops.hoy_water.detach_water_caustic_rig() == {"FINISHED"}
    props.use_custom_center_xy = False
    props.domain_center_xy = (0.0, 0.0)
    results["custom_center_xy_ok"] = True

    # 12. Bathymetry rig sync keeps HoY_Caustic_Shift_X/Y == 0.0
    import bl_ext.user_default.hoy_water_caustics_ext._core_bridge as cb
    exr_mod = cb.load_exr_io_module()
    bathy_path = out_root / "bathy.exr"
    yy, xx = np.mgrid[0:32, 0:32]
    bathy_arr = (0.8 + 0.4 * (xx / 31.0)).astype(np.float32)
    exr_mod.write_exr(bathy_path, bathy_arr, bit_depth="float32", compression="zips")

    props.bathymetry_path = str(bathy_path)
    props.output_dir = str(out_root / "bathy_seq")
    props.overwrite = True
    props.foam_enabled = False
    assert bpy.ops.hoy_water.bake_sequence() == {"FINISHED"}
    props.bathymetry_path = ""

    props.projection_mode = "SHADER_PROJECTION"
    props.splice_into_existing_material = True
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    bathy_rig_id = str(water["hoy_water_rig_id"])
    bathy_ng = _find_splice_ng(bathy_rig_id, absorb_only=False)
    assert bathy_ng is not None
    for mode in ("DAY", "GOLDEN"):
        props.lighting_preset_mode = mode
        assert bpy.ops.hoy_water.sync_lighting_preset() == {"FINISHED"}
        assert abs(float(bathy_ng.nodes["HoY_Caustic_Shift_X"].outputs[0].default_value)) < 1e-7
        assert abs(float(bathy_ng.nodes["HoY_Caustic_Shift_Y"].outputs[0].default_value)) < 1e-7
    assert bpy.ops.hoy_water.detach_water_caustic_rig() == {"FINISHED"}
    results["bathymetry_shift_zero_ok"] = True

    # 13. Bake-center mismatch warning parity on apply_water_caustic_rig and build_gn_spray_rig
    centered_manifest_path = out_root / "centered_seq" / "manifest.json"
    centered_manifest = json.loads(centered_manifest_path.read_text(encoding="utf-8"))
    centered_gen_id = str(centered_manifest["generation_id"])
    props.water_object = water
    props.floor_object = floor
    props.output_dir = str(out_root / "centered_seq")
    props.last_manifest_path = str(centered_manifest_path)
    props.last_generation_id = centered_gen_id
    props.use_custom_center_xy = True
    props.projection_mode = "SHADER_PROJECTION"
    props.splice_into_existing_material = False
    props.water_shader_style = "GLASS"
    props.auto_fix_open_water_normals = False
    # Section 12 baked bathy_seq onto `water`; restore centered_seq bake provenance.
    water["hoy_water_bake_gen_id"] = centered_gen_id
    water["hoy_water_bake_center_xy"] = [1.25, -0.75]

    props.domain_center_xy = (2.5, -1.75)
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}

    props.domain_center_xy = (3.5, -2.25)
    assert bpy.ops.hoy_water.build_gn_spray_rig() == {"FINISHED"}

    # Stale bake generation must NOT emit a mismatch warning.
    water["hoy_water_bake_gen_id"] = "00000000000000000000000000000000"
    props.domain_center_xy = (4.5, -3.25)
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    assert bpy.ops.hoy_water.build_gn_spray_rig() == {"FINISHED"}
    water["hoy_water_bake_gen_id"] = centered_gen_id

    assert bpy.ops.hoy_water.detach_water_caustic_rig() == {"FINISHED"}
    props.use_custom_center_xy = False
    props.domain_center_xy = (0.0, 0.0)
    results["bake_center_mismatch_gen_id"] = centered_gen_id
    results["bake_center_mismatch_parity_ok"] = True

    # 14. Over-budget spray apply returns CANCELLED without mutating prior bindings.
    ob_water = _make_plane("OverBudgetWater", size=4.0, loc=(0.0, 0.0, 0.0), subdiv=1)
    ob_floor = _make_plane("OverBudgetFloor", size=6.0, loc=(0.0, 0.0, -1.4), subdiv=1)
    ob_orig_water_mat = _make_principled_mat("OBOrigWater", (0.1, 0.3, 0.5, 1.0), 0.1)
    ob_orig_floor_mat = _make_principled_mat("OBOrigFloor", (0.6, 0.5, 0.4, 1.0), 0.6)
    ob_water.data.materials.append(ob_orig_water_mat)
    ob_floor.data.materials.append(ob_orig_floor_mat)

    props.water_object = ob_water
    props.floor_object = ob_floor
    props.projection_mode = "GOBO_PLUS_ABSORPTION"
    props.splice_into_existing_material = False
    props.splice_into_existing_water = False
    props.water_shader_style = "GLASS"
    props.offshore_fade_end_m = 0.0
    props.tile_world_xy = False
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
    assert bpy.ops.hoy_water.build_gn_spray_rig() == {"FINISHED"}

    prev_rig_id = str(ob_water["hoy_water_rig_id"])
    prev_water_mat = ob_water.active_material
    prev_floor_mat = ob_floor.active_material
    prev_gobo = ob_water.get("hoy_water_gobo_obj")
    prev_water_slots = [s.material for s in ob_water.material_slots]
    prev_floor_slots = [s.material for s in ob_floor.material_slots]
    prev_mats = set(bpy.data.materials)
    prev_had_floor_splice = _has_splice_node(ob_orig_floor_mat, prev_rig_id)

    # Trigger candidate budget failure on existing spray modifier (400m x 400m patch)
    # while changing mode/splice/style so any premature mutation would be caught.
    ob_water.scale = (100.0, 100.0, 1.0)
    props.projection_mode = "SHADER_PROJECTION"
    props.splice_into_existing_material = True
    props.water_shader_style = "REFRACTION"
    _expect_op_error(bpy.ops.hoy_water.apply_water_caustic_rig, "GN spray candidate budget exceeded")

    assert str(ob_water.get("hoy_water_rig_id", "")) == prev_rig_id
    assert ob_water.active_material is prev_water_mat
    assert ob_floor.active_material is prev_floor_mat
    assert ob_water.get("hoy_water_gobo_obj") is prev_gobo
    assert [s.material for s in ob_water.material_slots] == prev_water_slots
    assert [s.material for s in ob_floor.material_slots] == prev_floor_slots
    assert _has_splice_node(ob_orig_floor_mat, prev_rig_id) == prev_had_floor_splice
    assert set(bpy.data.materials) == prev_mats

    ob_water.scale = (1.0, 1.0, 1.0)
    assert bpy.ops.hoy_water.detach_water_caustic_rig() == {"FINISHED"}
    props.water_object = water
    props.floor_object = floor
    props.splice_into_existing_material = False
    props.water_shader_style = "GLASS"
    results["over_budget_apply_no_mutation_ok"] = True

    # 15. sync_lighting_preset preserves stored primary & secondary IOR shifts when props.ior differs.
    ior_pri_dir = out_root / "ior_pri_seq"
    ior_sec_dir = out_root / "ior_sec_seq"
    ior_water = _make_plane("IorWater", size=4.0, loc=(0.0, 0.0, 0.0), subdiv=1)
    ior_floor = _make_plane("IorFloor", size=6.0, loc=(0.0, 0.0, -1.4), subdiv=1)
    ior_floor_mat = _make_principled_mat("IorOrigFloor", (0.65, 0.6, 0.5, 1.0), 0.5)
    ior_floor.data.materials.append(ior_floor_mat)

    props.water_object = ior_water
    props.floor_object = ior_floor
    props.sun_object = sun
    props.use_custom_center_xy = False
    props.caustics_max_peak = 0.0
    props.grazing_blur_scale = False
    props.foam_enabled = False
    props.secondary_output_dir = ""

    props.ior = 1.333
    props.sun_dir = (0.25, -0.15, -0.956)
    props.output_dir = str(ior_pri_dir)
    props.overwrite = True
    assert bpy.ops.hoy_water.bake_sequence() == {"FINISHED"}
    ior_pri_manifest_path = Path(props.last_manifest_path)

    props.ior = 1.52
    props.sun_dir = (0.68, -0.22, -0.699)
    props.output_dir = str(ior_sec_dir)
    props.overwrite = True
    assert bpy.ops.hoy_water.bake_sequence() == {"FINISHED"}
    ior_sec_manifest_path = Path(props.last_manifest_path)
    ior_sec_manifest = json.loads(ior_sec_manifest_path.read_text(encoding="utf-8"))

    props.output_dir = str(ior_pri_dir)
    props.last_manifest_path = str(ior_pri_manifest_path)
    props.last_generation_id = str(json.loads(ior_pri_manifest_path.read_text(encoding="utf-8"))["generation_id"])
    props.secondary_output_dir = str(ior_sec_dir)
    props.projection_mode = "SHADER_PROJECTION"
    props.splice_into_existing_material = True
    props.ior = 1.333
    assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}

    ior_rig_id = str(ior_water["hoy_water_rig_id"])
    ior_ng = _find_splice_ng(ior_rig_id, absorb_only=False)
    assert ior_ng is not None
    assert abs(float(ior_ng["hoy_water_ior"]) - 1.333) < 1e-5
    assert abs(float(ior_ng["hoy_water_secondary_ior"]) - 1.52) < 1e-5

    import bl_ext.user_default.hoy_water_caustics_ext.shader_nodes as sn_mod
    from mathutils import Vector

    def _expected_shift_xy(dir_xyz, eff_ior):
        dv = sn_mod._clamp_low_sun_dir(Vector((float(dir_xyz[0]), float(dir_xyz[1]), float(dir_xyz[2]))))
        t0 = sn_mod._refract_sun_dir_snell(dv, eff_ior)
        inv_neg_tz = 1.0 / max(-t0.z, 1e-5)
        return float(t0.x * inv_neg_tz), float(t0.y * inv_neg_tz)

    active_sun_dir = (sun.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
    sec_dir_stored = tuple(float(x) for x in ior_sec_manifest["config"]["sun_dir"])
    exp_sh1_x, exp_sh1_y = _expected_shift_xy(active_sun_dir, 1.333)
    exp_sh2_x, exp_sh2_y = _expected_shift_xy(sec_dir_stored, 1.52)
    wrong_sh1_x, wrong_sh1_y = _expected_shift_xy(active_sun_dir, 1.85)
    wrong_sh2_x, wrong_sh2_y = _expected_shift_xy(sec_dir_stored, 1.85)
    assert abs(exp_sh1_x - wrong_sh1_x) > 1e-3 or abs(exp_sh1_y - wrong_sh1_y) > 1e-3
    assert abs(exp_sh2_x - wrong_sh2_x) > 1e-3 or abs(exp_sh2_y - wrong_sh2_y) > 1e-3

    # Mutate props.ior away from both stored manifest IORs and sync.
    props.ior = 1.85
    props.lighting_preset_mode = "DAY"
    assert bpy.ops.hoy_water.sync_lighting_preset() == {"FINISHED"}
    got_sh1_x = float(ior_ng.nodes["HoY_Caustic_Shift_X"].outputs[0].default_value)
    got_sh1_y = float(ior_ng.nodes["HoY_Caustic_Shift_Y"].outputs[0].default_value)
    got_sh2_x = float(ior_ng.nodes["HoY_Caustic_Shift2_X"].outputs[0].default_value)
    got_sh2_y = float(ior_ng.nodes["HoY_Caustic_Shift2_Y"].outputs[0].default_value)
    assert abs(got_sh1_x - exp_sh1_x) < 1e-5 and abs(got_sh1_y - exp_sh1_y) < 1e-5, (
        f"Primary shift mismatch: got=({got_sh1_x}, {got_sh1_y}), exp=({exp_sh1_x}, {exp_sh1_y})"
    )
    assert abs(got_sh2_x - exp_sh2_x) < 1e-5 and abs(got_sh2_y - exp_sh2_y) < 1e-5, (
        f"Secondary shift mismatch: got=({got_sh2_x}, {got_sh2_y}), exp=({exp_sh2_x}, {exp_sh2_y})"
    )

    assert bpy.ops.hoy_water.detach_water_caustic_rig() == {"FINISHED"}
    props.ior = 1.333
    props.secondary_output_dir = ""
    props.water_object = water
    props.floor_object = floor
    props.splice_into_existing_material = False
    results["sync_preserves_stored_iors_ok"] = True

    # 16. Over-budget standalone build_gn_spray_rig fails BEFORE assigning rig ID or loading foam image.
    ob_fresh_spray = _make_plane("OverBudgetFreshSpray", size=400.0, loc=(0.0, 0.0, 0.0), subdiv=1)
    props.water_object = ob_fresh_spray
    props.output_dir = str(out_root / "centered_seq")
    props.last_manifest_path = str(centered_manifest_path)
    props.last_generation_id = centered_gen_id
    props.use_custom_center_xy = False
    props.offshore_fade_end_m = 0.0
    prev_imgs = set(bpy.data.images)
    _expect_op_error(bpy.ops.hoy_water.build_gn_spray_rig, "GN spray candidate budget exceeded")
    assert "hoy_water_rig_id" not in ob_fresh_spray
    assert not any(m.type == "NODES" for m in ob_fresh_spray.modifiers)
    assert set(bpy.data.images) == prev_imgs
    props.water_object = water
    results["over_budget_spray_no_mutation_ok"] = True

    use_nodes_warns = [str(w.message) for w in caught if "use_nodes" in str(w.message)]
    assert not use_nodes_warns, f"Caught use_nodes deprecation warnings: {use_nodes_warns}"
    results["zero_use_nodes_warnings"] = True

(out_root / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
'''


class TestV020BlenderExtension(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.blender_exe = _find_blender_exe()
        if not cls.blender_exe.is_file():
            raise unittest.SkipTest(f"Blender executable not found: {cls.blender_exe}")

    def test_version_parity_gate_positive_and_negative(self) -> None:
        if str(TOOLS_DIR) not in sys.path:
            sys.path.insert(0, str(TOOLS_DIR))
        import build_extension

        # Plain-Python import check: build_extension must NOT pull in hoy_water_caustics/numpy/OIIO.
        probe = subprocess.run(  # nosec B603
            [
                sys.executable,
                "-B",
                "-c",
                (
                    "import sys; sys.path.insert(0, r'" + str(TOOLS_DIR) + "'); "
                    "import build_extension; "
                    "bad = [m for m in ('hoy_water_caustics', 'numpy', 'OpenImageIO') if m in sys.modules]; "
                    "assert not bad, f'Unexpected imports: {bad}'; "
                    "print(build_extension.verify_source_version_parity())"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(probe.returncode, 0, msg=probe.stdout + "\n" + probe.stderr)
        self.assertEqual(probe.stdout.strip(), "0.2.0")

        with tempfile.TemporaryDirectory(prefix="basinfx_parity_") as tmp:
            tmp_path = Path(tmp)
            # Negative test 1: mismatched manifest version
            pp = tmp_path / "pyproject.toml"
            mf = tmp_path / "blender_manifest.toml"
            init_py = tmp_path / "__init__.py"
            pp.write_text('[project]\nversion = "0.2.0"\n', encoding="utf-8")
            mf.write_text('version = "0.1.9"\n', encoding="utf-8")
            init_py.write_text('__version__ = "0.2.0"\n', encoding="utf-8")
            with self.assertRaises(RuntimeError):
                build_extension.verify_source_version_parity(
                    pyproject_path=pp, manifest_path=mf, core_init_path=init_py
                )

            # Negative test 2: mismatched __init__.py __version__
            mf.write_text('version = "0.2.0"\n', encoding="utf-8")
            init_py.write_text('__version__ = "0.2.1"\n', encoding="utf-8")
            with self.assertRaises(RuntimeError):
                build_extension.verify_source_version_parity(
                    pyproject_path=pp, manifest_path=mf, core_init_path=init_py
                )

            # Positive build into temp dir
            dist_dir = tmp_path / "dist"
            zip_path = build_extension.build_extension_zip(dist_dir, blender_exe=self.blender_exe)
            self.assertEqual(zip_path.name, "hoy_water_caustics_ext-0.2.0.zip")
            with zipfile.ZipFile(zip_path, "r") as zf:
                mf_data = tomllib.loads(zf.read("blender_manifest.toml").decode("utf-8"))
                self.assertEqual(mf_data["version"], "0.2.0")
                init_ver = build_extension._read_init_version_text(
                    zf.read("vendor/hoy_water_caustics/__init__.py").decode("utf-8"),
                    label="zip:__init__.py",
                )
                self.assertEqual(init_ver, "0.2.0")

            # Negative test 3: tampered zip filename
            bad_name_zip = tmp_path / "hoy_water_caustics_ext-0.9.9.zip"
            shutil.copy2(zip_path, bad_name_zip)
            with self.assertRaises(RuntimeError):
                build_extension._verify_zip_contents(bad_name_zip, ["__init__.py"], "0.2.0")

            # Negative test 4: tampered embedded manifest inside zip
            bad_mf_zip = tmp_path / "hoy_water_caustics_ext-0.2.0.zip"
            with zipfile.ZipFile(zip_path, "r") as z_in, zipfile.ZipFile(bad_mf_zip, "w") as z_out:
                for item in z_in.infolist():
                    data = z_in.read(item.filename)
                    if item.filename == "blender_manifest.toml":
                        data = data.replace(b'version = "0.2.0"', b'version = "0.1.0"')
                    z_out.writestr(item, data)
            with self.assertRaises(RuntimeError):
                build_extension._verify_zip_contents(bad_mf_zip, ["__init__.py"], "0.2.0")

    def test_v020_e2e_operators_and_state_transitions(self) -> None:
        if str(TOOLS_DIR) not in sys.path:
            sys.path.insert(0, str(TOOLS_DIR))
        import build_extension

        with tempfile.TemporaryDirectory(prefix="basinfx_v020_e2e_") as tmp:
            tmp_path = Path(tmp)
            cfg_dir = tmp_path / "blender_config"
            ext_dir = tmp_path / "blender_extensions"
            dist_dir = tmp_path / "dist"
            work_dir = tmp_path / "work"
            for d in (cfg_dir, ext_dir, dist_dir, work_dir):
                d.mkdir(parents=True, exist_ok=True)

            zip_path = build_extension.build_extension_zip(dist_dir, blender_exe=self.blender_exe)
            env = _isolated_blender_env(cfg_dir, ext_dir)

            install_proc = subprocess.run(  # nosec B603
                [
                    str(self.blender_exe),
                    "--factory-startup",
                    "--command",
                    "extension",
                    "install-file",
                    str(zip_path),
                    "-r",
                    "user_default",
                    "-e",
                ],
                cwd=str(work_dir),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                install_proc.returncode,
                0,
                msg=install_proc.stdout + "\n" + install_proc.stderr,
            )

            script_path = tmp_path / "inner_v020.py"
            script_path.write_text(_INNER_V020_SCRIPT, encoding="utf-8")
            proc = _run_blender(
                self.blender_exe,
                ["--python", str(script_path), "--", str(work_dir)],
                cwd=work_dir,
                env=env,
            )

            results_path = work_dir / "results.json"
            self.assertTrue(results_path.is_file(), "results.json missing")
            results = json.loads(results_path.read_text(encoding="utf-8"))
            gen_id = results.pop("bake_center_mismatch_gen_id", "")
            self.assertTrue(gen_id, "Expected bake_center_mismatch_gen_id in results")
            combined_out = proc.stdout + "\n" + proc.stderr
            self.assertIn(
                f"Rig domain center (2.500, -1.750) differs from bake center "
                f"(1.250, -0.750) for generation {gen_id[:8]}.",
                combined_out,
            )
            self.assertIn(
                f"Spray domain center (3.500, -2.250) differs from bake center "
                f"(1.250, -0.750) for generation {gen_id[:8]}.",
                combined_out,
            )
            self.assertNotIn("(4.500, -3.250)", combined_out)
            for key, val in results.items():
                self.assertTrue(val, f"Expected {key} to be True")
            self.assertGreaterEqual(len(results), 12)


if __name__ == "__main__":
    unittest.main()
