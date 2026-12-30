"""Comprehensive Blender 5.2.2 LTS tests for BasinFX v0.2.0 shader splicing, tiling, spray, normals, and lighting sync."""

from __future__ import annotations

import json
import os
import subprocess  # nosec B404
import tempfile
import unittest
from pathlib import Path

BLENDER_EXE = Path(r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe")
REPO_ROOT = Path(__file__).resolve().parents[1]
EXT_PARENT = REPO_ROOT / "blender_ext"


def _blender_script() -> str:
    return r'''
import json
import math
import os
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import tempfile
import warnings as py_warnings

import bpy
import numpy as np
from mathutils import Vector

repo_root = Path(os.environ["HOY_REPO_ROOT"])
sys.path.insert(0, str(repo_root))
sys.path.insert(0, str(repo_root / "blender_ext"))

import hoy_water_caustics_ext.shader_nodes as sn
import hoy_water_caustics_ext._caustic_splice as cs
import hoy_water_caustics_ext._lighting_sync as ls
import hoy_water_caustics_ext._rig_ownership as own
import hoy_water_caustics_ext.gn_ripples as gn
import hoy_water_caustics_ext.fountain_rigs as fr
import hoy_water_caustics.exr_io as exr_io

py_warnings.simplefilter("always", DeprecationWarning)
captured_warnings = []
_orig_showwarning = py_warnings.showwarning

def _capture_warn(message, category, filename, lineno, file=None, line=None):
    captured_warnings.append(str(message))

py_warnings.showwarning = _capture_warn

def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.render.resolution_x = 16
    scene.render.resolution_y = 16
    scene.render.resolution_percentage = 100
    scene.cycles.samples = 4
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = False
    scene.view_settings.view_transform = "Raw"
    scene.view_settings.exposure = 0.0
    return scene

def make_plane(name, size=4.0, loc=(0, 0, 0), scale=(1, 1, 1), col=None, flip=False, subdiv=0):
    h = 0.5 * size
    mesh = bpy.data.meshes.new(name + "_Mesh")
    mesh.from_pydata([(-h, -h, 0.0), (h, -h, 0.0), (h, h, 0.0), (-h, h, 0.0)], [], [(0, 1, 2, 3)])
    uv_layer = mesh.uv_layers.new(name="UVMap")
    for li, uv in enumerate(((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))):
        uv_layer.data[li].uv = uv
    if flip:
        mesh.polygons[0].flip()
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = loc
    obj.scale = scale
    target_col = col if col is not None else bpy.context.scene.collection
    target_col.objects.link(obj)
    if subdiv > 0:
        mod = obj.modifiers.new("Subd", type="SUBSURF")
        mod.subdivision_type = "SIMPLE"
        mod.levels = subdiv
        mod.render_levels = subdiv
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.context.view_layer.update()
    return obj

def make_cube(name, size=1.0, loc=(0, 0, 0), col=None):
    h = 0.5 * size
    verts = [
        (-h, -h, -h), (h, -h, -h), (h, h, -h), (-h, h, -h),
        (-h, -h, h), (h, -h, h), (h, h, h), (-h, h, h),
    ]
    faces = [
        (0, 3, 2, 1), (4, 5, 6, 7),
        (0, 1, 5, 4), (2, 3, 7, 6),
        (1, 2, 6, 5), (3, 0, 4, 7),
    ]
    mesh = bpy.data.meshes.new(name + "_Mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = loc
    (col if col is not None else bpy.context.scene.collection).objects.link(obj)
    bpy.context.view_layer.update()
    return obj

def make_exr_seq(out_dir: Path, *, res=16, frames=(1, 2), caustic_val=2.5, foam_splash=0.0):
    out_dir.mkdir(parents=True, exist_ok=True)
    h = np.zeros((res, res), dtype=np.float32)
    n = np.zeros((res, res, 3), dtype=np.float32)
    n[..., 0] = 0.5
    n[..., 1] = 0.5
    n[..., 2] = 1.0
    for f in frames:
        c = np.full((res, res, 3), float(caustic_val) * (1.0 + 0.1 * (f - frames[0])), dtype=np.float32)
        exr_io.write_exr(out_dir / f"height_{f:04d}.exr", h)
        exr_io.write_exr(out_dir / f"normal_{f:04d}.exr", n)
        exr_io.write_exr(out_dir / f"caustics_{f:04d}.exr", c)
        if foam_splash > 0.0:
            fm = np.zeros((res, res, 3), dtype=np.float32)
            fm[..., 2] = float(foam_splash)
            exr_io.write_exr(out_dir / f"foam_{f:04d}.exr", fm)
    return (
        out_dir / f"height_{frames[0]:04d}.exr",
        out_dir / f"normal_{frames[0]:04d}.exr",
        out_dir / f"caustics_{frames[0]:04d}.exr",
        (out_dir / f"foam_{frames[0]:04d}.exr") if foam_splash > 0.0 else None,
    )

def make_manifest(seq_dir: Path, *, gen_id="gen_test_v020", res=16, start_frame=1, num_frames=2,
                  domain_size_m=4.0, depth_m=1.4, mode="periodic", loop=True,
                  bathymetry_used=False, surface_height_used=False, sun_dir=(0.25, -0.20, -0.947)):
    return {
        "schema_version": 1,
        "generation_id": gen_id,
        "config": {
            "resolution": res,
            "start_frame": start_frame,
            "num_frames": num_frames,
            "domain_size_m": domain_size_m,
            "depth_m": depth_m,
            "mode": mode,
            "loop": loop,
            "ior": 1.333,
            "sun_dir": list(sun_dir),
        },
        "files": {
            "start_frame": start_frame,
            "num_frames": num_frames,
            "end_frame": start_frame + num_frames - 1,
            "height_pattern": "height_%04d.exr",
            "normal_pattern": "normal_%04d.exr",
            "caustics_pattern": "caustics_%04d.exr",
            "bathymetry_used": bathymetry_used,
            "surface_height_used": surface_height_used,
            "foam_used": False,
        },
    }

def stamp_seq_exrs(seq_dir: Path, manifest: dict, caustic_vals=(2.0, 4.0)):
    seq_dir.mkdir(parents=True, exist_ok=True)
    res = manifest["config"]["resolution"]
    gen = manifest["generation_id"]
    sf = manifest["files"]["start_frame"]
    nf = manifest["files"]["num_frames"]
    h = np.zeros((res, res), dtype=np.float32)
    n = np.zeros((res, res, 3), dtype=np.float32)
    n[..., 0] = 0.5
    n[..., 1] = 0.5
    n[..., 2] = 1.0
    for i in range(nf):
        f = sf + i
        cv = float(caustic_vals[i % len(caustic_vals)])
        c = np.full((res, res, 3), cv, dtype=np.float32)
        exr_io.write_exr(seq_dir / f"height_{f:04d}.exr", h, extra_attribs={"hoy:generation_id": gen, "hoy:channel_kind": "height", "hoy:frame": f})
        exr_io.write_exr(seq_dir / f"normal_{f:04d}.exr", n, extra_attribs={"hoy:generation_id": gen, "hoy:channel_kind": "normal", "hoy:frame": f})
        exr_io.write_exr(seq_dir / f"caustics_{f:04d}.exr", c, extra_attribs={"hoy:generation_id": gen, "hoy:channel_kind": "caustics", "hoy:frame": f})

def render_topdown_pixel(scene, cam_loc, target_obj=None):
    cam_data = bpy.data.cameras.new("ProbeCam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = 0.2
    cam_obj = bpy.data.objects.new("ProbeCam", cam_data)
    cam_obj.location = cam_loc
    cam_obj.rotation_euler = (0.0, 0.0, 0.0)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    scene.render.resolution_x = 4
    scene.render.resolution_y = 4
    scene.cycles.samples = 4
    scene.render.image_settings.file_format = "OPEN_EXR"
    with tempfile.NamedTemporaryFile(suffix=".exr", delete=False) as tf:
        out_p = Path(tf.name)
    try:
        scene.render.filepath = str(out_p)
        bpy.ops.render.render(write_still=True)
        arr, _meta = exr_io.read_exr(out_p)
        return np.mean(arr[..., :3], axis=(0, 1))
    finally:
        bpy.data.objects.remove(cam_obj, do_unlink=True)
        bpy.data.cameras.remove(cam_data)
        if out_p.exists():
            out_p.unlink()

results = {}
with tempfile.TemporaryDirectory() as td:
    tmp = Path(td)

    # ------------------------------------------------------------------
    # 1. F2/F10: Splice linked triplanar-style tree, unclipped HDR, idempotency,
    #    restore preserving user edits, manual disconnect, nested user group skip,
    #    replace->splice->replace toggle, and live Cycles dry/wet/cap bake.
    # ------------------------------------------------------------------
    scene = reset_scene()
    h1, n1, c1, _ = make_exr_seq(tmp / "seq_hdr", caustic_val=6.0)
    water = make_plane("Water", size=4.0, loc=(0, 0, 0.0))
    floor = make_plane("Floor", size=4.0, loc=(0, 0, -1.0))

    mat_tri = bpy.data.materials.new("M_Terrain_Triplanar")
    nt_tri = sn._ensure_node_tree(mat_tri)
    nt_tri.nodes.clear()
    out_n = nt_tri.nodes.new("ShaderNodeOutputMaterial")
    bsdf_n = nt_tri.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf_n.inputs["Roughness"].default_value = 0.8
    # Linked texture-like RGB -> Reroute -> Base Color
    rgb_src = nt_tri.nodes.new("ShaderNodeRGB")
    rgb_src.outputs[0].default_value = (0.5, 0.5, 0.5, 1.0)
    rer = nt_tri.nodes.new("NodeReroute")
    nt_tri.links.new(rgb_src.outputs[0], rer.inputs[0])
    nt_tri.links.new(rer.outputs[0], bsdf_n.inputs["Base Color"])
    nt_tri.links.new(bsdf_n.outputs["BSDF"], out_n.inputs["Surface"])
    floor.data.materials.append(mat_tri)

    # Nested user node group material (must be skipped safely, never mutated!)
    mat_nested = bpy.data.materials.new("M_Nested_Group")
    nt_nest = sn._ensure_node_tree(mat_nested)
    nt_nest.nodes.clear()
    user_grp_tree = bpy.data.node_groups.new("UserCustomBSDF", "ShaderNodeTree")
    user_grp_tree.interface.new_socket("Shader", in_out="OUTPUT", socket_type="NodeSocketShader")
    u_bsdf = user_grp_tree.nodes.new("ShaderNodeBsdfPrincipled")
    u_out = user_grp_tree.nodes.new("NodeGroupOutput")
    user_grp_tree.links.new(u_bsdf.outputs["BSDF"], u_out.inputs["Shader"])
    ng_node = nt_nest.nodes.new("ShaderNodeGroup")
    ng_node.node_tree = user_grp_tree
    out_nest = nt_nest.nodes.new("ShaderNodeOutputMaterial")
    nt_nest.links.new(ng_node.outputs["Shader"], out_nest.inputs["Surface"])
    orig_user_node_count = len(user_grp_tree.nodes)

    res1 = sn.apply_water_caustic_rig(
        scene, water, floor,
        height_pattern_first=h1, normal_pattern_first=n1, caustics_pattern_first=c1,
        start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.0,
        projection_mode="SHADER_PROJECTION",
        splice_into_existing_material=True,
        splice_apply_absorption=True,
        target_materials=[mat_nested],
        caustic_contrast=1.25,
        caustic_camera_max_peak=0.0,
    )
    assert res1["spliced_materials_count"] == 1
    assert len(user_grp_tree.nodes) == orig_user_node_count, "User node group was mutated!"
    assert any("no reachable top-level BSDF" in w for w in res1["warnings"])
    assert floor.active_material is mat_tri, "Exclusive floor material must splice in-place!"

    rig_id = res1["rig_id"]
    splice_ng = bpy.data.node_groups[f"HoY_CausticSplice_{rig_id[:8]}"]
    # Verify standardized Value nodes & unclipped HDR multiply.
    for nm in (
        sn.NODE_WATER_CAUSTIC_STRENGTH,
        sn.NODE_CAUSTIC_GOLDEN_MIX,
        sn.NODE_CAUSTIC_CONTRAST,
        sn.NODE_CAUSTIC_CAMERA_MAX_PEAK,
        sn.NODE_CAUSTIC_SHIFT_X,
        sn.NODE_CAUSTIC_SHIFT_Y,
    ):
        assert splice_ng.nodes.get(nm) is not None, f"Missing {nm} on splice group!"
    mul_nodes = [n for n in splice_ng.nodes if n.type == "MIX" and n.data_type == "RGBA" and n.blend_type == "MULTIPLY"]
    assert mul_nodes and all(not n.clamp_result for n in mul_nodes), "HDR multiply must have clamp_result=False!"

    # Idempotency check: re-applying does NOT stack splice groups.
    sn.apply_water_caustic_rig(
        scene, water, floor,
        height_pattern_first=h1, normal_pattern_first=n1, caustics_pattern_first=c1,
        start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.0,
        projection_mode="SHADER_PROJECTION",
        splice_into_existing_material=True,
    )
    splice_nodes = [n for n in nt_tri.nodes if n.type == "GROUP" and n.get("hoy_water_caustic_splice")]
    assert len(splice_nodes) == 1, f"Expected 1 splice group node, got {len(splice_nodes)}"

    # Replace user's upstream link while spliced -> detach MUST preserve the user's new link!
    rgb_edit = nt_tri.nodes.new("ShaderNodeRGB")
    rgb_edit.outputs[0].default_value = (0.1, 0.9, 0.2, 1.0)
    nt_tri.links.new(rgb_edit.outputs[0], splice_nodes[0].inputs["Base Color"])
    det1 = own.detach_rig(water, scene=scene)
    assert det1["materials_unspliced"] == 1
    assert bsdf_n.inputs["Base Color"].links[0].from_node == rgb_edit, "Detach lost user edit made while spliced!"
    assert "splashes_removed" in own.reconcile_orphaned_rigs(scene=scene)

    # Unlinked manual disconnect test: restore warns safely without crashing or re-wiring stale socket.
    res_un = sn.apply_water_caustic_rig(
        scene, water, floor,
        height_pattern_first=h1, normal_pattern_first=n1, caustics_pattern_first=c1,
        start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.0,
        projection_mode="SHADER_PROJECTION",
        splice_into_existing_material=True,
    )
    sp_nd = [n for n in nt_tri.nodes if n.type == "GROUP" and n.get("hoy_water_caustic_splice")][0]
    nt_tri.links.remove(sp_nd.inputs["Base Color"].links[0])
    det_disc = own.detach_rig(water, scene=scene)
    assert any("manually disconnected" in w for w in det_disc["warnings"])

    # Replace -> splice -> replace toggle safety
    res_rep = sn.apply_water_caustic_rig(
        scene, water, floor,
        height_pattern_first=h1, normal_pattern_first=n1, caustics_pattern_first=c1,
        start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.0,
        projection_mode="SHADER_PROJECTION",
        splice_into_existing_material=False,
    )
    assert floor.active_material.name.startswith("HoY_FloorMat_")
    res_sp2 = sn.apply_water_caustic_rig(
        scene, water, floor,
        height_pattern_first=h1, normal_pattern_first=n1, caustics_pattern_first=c1,
        start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.0,
        projection_mode="SHADER_PROJECTION",
        splice_into_existing_material=True,
    )
    assert floor.active_material is mat_tri, "Toggle replace -> splice did not restore original floor material!"
    res_rep2 = sn.apply_water_caustic_rig(
        scene, water, floor,
        height_pattern_first=h1, normal_pattern_first=n1, caustics_pattern_first=c1,
        start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.0,
        projection_mode="SHADER_PROJECTION",
        splice_into_existing_material=False,
    )
    assert floor.active_material.name.startswith("HoY_FloorMat_")
    assert not any(n.get("hoy_water_caustic_splice") for n in nt_tri.nodes)
    own.detach_rig(water, scene=scene)
    results["f2_f10_splice_ok"] = True

    # ------------------------------------------------------------------
    # 2. REAL CPU CYCLES BAKE: Dry/wet neutrality & F6/F11 Camera Peak Cap
    #    (cap 0.0 -> uncapped 6.0; cap 0.5 -> clamped to 1.0 wet, 1.0 dry!; cap 3.0 -> 3.0 wet!)
    # ------------------------------------------------------------------
    scene = reset_scene()
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.render.use_persistent_data = True
    h_c, n_c, c_c, _ = make_exr_seq(tmp / "seq_cap", frames=(1, 2), caustic_val=6.0)
    w_cap = make_plane("WaterCap", size=4.0, loc=(0, 0, 0.0))
    f_wet = make_plane("FloorWet", size=4.0, loc=(0, 0, -1.0))
    f_dry = make_plane("FloorDry", size=4.0, loc=(0, 0, 0.5))
    mat_eval = bpy.data.materials.new("M_Eval")
    nt_e = sn._ensure_node_tree(mat_eval)
    nt_e.nodes.clear()
    out_e = nt_e.nodes.new("ShaderNodeOutputMaterial")
    em_e = nt_e.nodes.new("ShaderNodeEmission")
    bsdf_e = nt_e.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf_e.inputs["Base Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    nt_e.links.new(bsdf_e.outputs["BSDF"], out_e.inputs["Surface"])
    f_wet.data.materials.append(mat_eval)
    f_dry.data.materials.append(mat_eval)

    r_cap = sn.apply_water_caustic_rig(
        scene, w_cap, f_wet,
        height_pattern_first=h_c, normal_pattern_first=n_c, caustics_pattern_first=c_c,
        start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.0,
        projection_mode="SHADER_PROJECTION",
        splice_into_existing_material=True,
        splice_apply_absorption=False,
        target_materials=[mat_eval],
        caustic_camera_max_peak=0.0,
        apply_h3_cycles_preset=False,
    )
    sp_cap_nd = [n for n in nt_e.nodes if n.type == "GROUP" and n.get("hoy_water_caustic_splice")][0]
    sp_cap_ng = sp_cap_nd.node_tree
    # Route splice Color directly to Emission to read exact linear shader multiplier via Cycles!
    nt_e.links.new(sp_cap_nd.outputs["Color"], em_e.inputs["Color"])
    nt_e.links.new(em_e.outputs["Emission"], out_e.inputs["Surface"])
    w_cap.hide_render = True

    # Test uncapped (0.0) -> wet ~= 6.0, dry == 1.0
    scene.frame_set(1)
    px_wet_0 = render_topdown_pixel(scene, (0, 0, -0.5))
    f_wet.hide_render = True
    px_dry_0 = render_topdown_pixel(scene, (0, 0, 1.0))
    f_wet.hide_render = False
    assert np.allclose(px_wet_0, 6.0, atol=0.1), f"Uncapped wet expected ~6.0, got {px_wet_0}"
    assert np.allclose(px_dry_0, 1.0, atol=0.02), f"Dry expected 1.0, got {px_dry_0}"

    # Test cap = 0.5 -> clamped up to 1.0 wet AND dry stays 1.0 (never darkened!)
    sp_cap_ng.nodes[sn.NODE_CAUSTIC_CAMERA_MAX_PEAK].outputs[0].default_value = 0.5
    px_wet_05 = render_topdown_pixel(scene, (0, 0, -0.5))
    f_wet.hide_render = True
    px_dry_05 = render_topdown_pixel(scene, (0, 0, 1.0))
    f_wet.hide_render = False
    assert np.allclose(px_wet_05, 1.0, atol=0.05), f"Cap 0.5 wet expected 1.0, got {px_wet_05}"
    assert np.allclose(px_dry_05, 1.0, atol=0.02), f"Cap 0.5 dry MUST stay 1.0, got {px_dry_05}"

    # Test cap = 3.0 -> wet ~= 3.0
    sp_cap_ng.nodes[sn.NODE_CAUSTIC_CAMERA_MAX_PEAK].outputs[0].default_value = 3.0
    px_wet_3 = render_topdown_pixel(scene, (0, 0, -0.5))
    assert np.allclose(px_wet_3, 3.0, atol=0.1), f"Cap 3.0 wet expected ~3.0, got {px_wet_3}"

    # Confirm image sequence advances across frames inside splice group with persistent data!
    sp_cap_ng.nodes[sn.NODE_CAUSTIC_CAMERA_MAX_PEAK].outputs[0].default_value = 0.0
    scene.frame_set(2)
    px_wet_f2 = render_topdown_pixel(scene, (0, 0, -0.5))
    assert np.allclose(px_wet_f2, 6.6, atol=0.15), f"Frame 2 sequence did not advance: {px_wet_f2}"
    results["f6_f11_cycles_cap_and_anim_ok"] = True

    # ------------------------------------------------------------------
    # 3. F3: 34 km horizon ocean center_xy, tile_world_xy, fade, gobo clearance clamp,
    #    spliced water fresh copy + _ImpactCopy safety + diffuse bypass, bounded GN spray.
    # ------------------------------------------------------------------
    scene = reset_scene()
    h_o, n_o, c_o, f_o = make_exr_seq(tmp / "seq_ocean", caustic_val=2.0, foam_splash=0.8)
    ocean = make_plane("Ocean34km", size=34000.0, loc=(0, 0, 0.0))
    cove_floor = make_plane("CoveFloor", size=34000.0, loc=(0, 0, -2.0))
    ocean_mat = bpy.data.materials.new("M_Ocean_Macro")
    nt_o = sn._ensure_node_tree(ocean_mat)
    bsdf_o = next(n for n in nt_o.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf_o.inputs["Base Color"].default_value = (0.02, 0.1, 0.2, 1.0)
    ocean.data.materials.append(ocean_mat)

    # Verify custom center_xy resolution
    cx_o, cy_o, cz_o = sn.resolve_domain_center_and_z(ocean, center_xy=(1200.0, -800.0))
    assert abs(cx_o - 1200.0) < 1e-4 and abs(cy_o + 800.0) < 1e-4 and abs(cz_o) < 1e-4

    # Verify gobo clearance_corners clamp excludes huge ocean & clamps floor corners!
    clr, rcv = sn._collect_gobo_scene_corners(
        scene, cove_floor, cx=1200.0, cy=-800.0, z_water=0.0,
        domain_size_m=20.0, depth_m=2.0, offshore_fade_end_m=50.0, water_obj=ocean,
    )
    assert max(abs(p.x - 1200.0) for p in rcv) <= 50.0 + 1e-3
    assert max(abs(p.x - 1200.0) for p in clr) <= 50.0 + 1e-3

    # Verify bounded GN spray refuses 34 km single-quad ocean (even with small fade radius!)
    foam_img = sn.load_or_refresh_exr_sequence("test_foam_ocean", f_o, start_frame=1, num_frames=2, is_loop=True, kind="foam")
    spray_refused = False
    try:
        gn.build_gn_spray_rig(ocean, foam_img=foam_img, cx=1200.0, cy=-800.0, domain_size_m=20.0, offshore_fade_end_m=50.0)
    except ValueError as exc:
        spray_refused = "budget exceeded" in str(exc).lower()
    assert spray_refused, "GN spray MUST refuse 34 km giant ocean face!"

    # Verify tile_world_xy warning on mode='bounded' + spliced water material fresh copy & diffuse bypass
    res_oc = sn.apply_water_caustic_rig(
        scene, ocean, cove_floor,
        height_pattern_first=h_o, normal_pattern_first=n_o, caustics_pattern_first=c_o,
        foam_pattern_first=f_o, foam_used=True,
        start_frame=1, num_frames=2, domain_size_m=20.0, depth_m=2.0, mode="bounded",
        center_xy=(1200.0, -800.0), tile_world_xy=True,
        offshore_fade_start_m=20.0, offshore_fade_end_m=50.0,
        splice_into_existing_water=True, water_normal_blend=0.75,
        projection_mode="SHADER_PROJECTION",
        apply_h3_cycles_preset=False,
    )
    assert any("tile_world_xy=True" in w for w in res_oc["warnings"])
    wm = res_oc["water_mat"]
    assert wm is not ocean_mat and wm.get("hoy_water_water_splice") is True
    assert all(n.extension == "REPEAT" for n in wm.node_tree.nodes if n.type == "TEX_IMAGE")
    assert any(n.type == "MAP_RANGE" and n.interpolation_type == "SMOOTHSTEP" for n in wm.node_tree.nodes)
    # Check max(shadow, diffuse) -> Transparent bypass!
    lp_nodes = [n for n in wm.node_tree.nodes if n.type == "LIGHT_PATH"]
    assert lp_nodes and any(lk.from_socket.name == "Is Diffuse Ray" for lk in lp_nodes[0].outputs["Is Diffuse Ray"].links)

    # Re-apply spliced water -> creates fresh copy, removes displaced copy, never leaks .001 names
    res_oc2 = sn.apply_water_caustic_rig(
        scene, ocean, cove_floor,
        height_pattern_first=h_o, normal_pattern_first=n_o, caustics_pattern_first=c_o,
        start_frame=1, num_frames=2, domain_size_m=20.0, depth_m=2.0, mode="periodic",
        center_xy=(1200.0, -800.0), tile_world_xy=True,
        use_true_displacement=True,
        splice_into_existing_water=True,
        projection_mode="SHADER_PROJECTION",
        apply_h3_cycles_preset=False,
    )
    assert res_oc2["water_mat"].displacement_method == "DISPLACEMENT"
    disp_nodes = [n for n in res_oc2["water_mat"].node_tree.nodes if n.type == "VECTOR_DISPLACEMENT"]
    assert len(disp_nodes) == 1 and disp_nodes[0].space == "WORLD"

    # Real CPU Cycles diffuse bypass verification on spliced water material:
    # A white emissive slab under a black-colored spliced water sheet MUST be visible to diffuse probes!
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    em_floor = bpy.data.materials.new("M_EmFloor")
    nt_ef = sn._ensure_node_tree(em_floor)
    nt_ef.nodes.clear()
    o_ef = nt_ef.nodes.new("ShaderNodeOutputMaterial")
    e_ef = nt_ef.nodes.new("ShaderNodeEmission")
    e_ef.inputs["Color"].default_value = (1.0, 0.8, 0.2, 1.0)
    e_ef.inputs["Strength"].default_value = 1.0
    nt_ef.links.new(e_ef.outputs["Emission"], o_ef.inputs["Surface"])
    cove_floor.data.materials.clear()
    cove_floor.data.materials.append(em_floor)
    cove_floor.location = (0, 0, -0.5)
    # Create a matte receiver above water looking down at the emissive floor through spliced water;
    # if Is Diffuse Ray bypass were missing, the opaque ocean shader would block bounce light.
    sky_bg = bpy.data.worlds.new("DarkWorld")
    scene.world = sky_bg
    nt_w = sn._ensure_node_tree(sky_bg)
    nt_w.nodes["Background"].inputs["Strength"].default_value = 0.0
    # Switch spliced water to a pure black diffuse base so ONLY diffuse bypass transmits light.
    bsdf_o.inputs["Base Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    res_blk = sn.apply_water_caustic_rig(
        scene, ocean, None,
        height_pattern_first=h_o, normal_pattern_first=n_o, caustics_pattern_first=c_o,
        start_frame=1, num_frames=2, domain_size_m=20.0, depth_m=0.5, mode="periodic",
        center_xy=(0.0, 0.0), tile_world_xy=True,
        splice_into_existing_water=True,
        projection_mode="SHADER_PROJECTION",
        apply_h3_cycles_preset=False,
    )
    ocean.location = (0, 0, 0.0)
    ceil_recv = make_plane("CeilRecv", size=4.0, loc=(0, 0, 0.5), flip=True)
    m_ceil = bpy.data.materials.new("M_Ceil")
    nt_cl = sn._ensure_node_tree(m_ceil)
    nt_cl.nodes["Principled BSDF"].inputs["Base Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    ceil_recv.data.materials.append(m_ceil)
    # Render camera located just under ceil_recv looking up at ceil_recv? Simpler: bake diffuse irradiance.
    bpy.ops.object.select_all(action="DESELECT")
    ceil_recv.select_set(True)
    bpy.context.view_layer.objects.active = ceil_recv
    bake_img = bpy.data.images.new("DiffBypassBake", 4, 4, float_buffer=True)
    img_nd = nt_cl.nodes.new("ShaderNodeTexImage")
    img_nd.image = bake_img
    nt_cl.nodes.active = img_nd
    bpy.ops.object.bake(type="DIFFUSE", pass_filter={"DIRECT", "INDIRECT"})
    px_diff = np.array(bake_img.pixels[:], dtype=np.float32).reshape(4, 4, 4)[..., :3].mean(axis=(0, 1))
    assert px_diff[0] > 0.2, f"Spliced water blocked diffuse bounce (missing diffuse bypass!): {px_diff}"
    bpy.data.images.remove(bake_img)
    results["f3_horizon_water_splice_and_spray_ok"] = True

    # ------------------------------------------------------------------
    # 4. F4: 4 submerged props + shared material isolation + GOBO_PLUS_ABSORPTION floor
    #    absorb-only vs props full + orphan reconcile/detach + duplicate safety.
    # ------------------------------------------------------------------
    scene = reset_scene()
    h4, n4, c4, _ = make_exr_seq(tmp / "seq_f4", caustic_val=2.0)
    w4 = make_plane("Water4", size=4.0, loc=(0, 0, 0.0))
    f4 = make_plane("Floor4", size=4.0, loc=(0, 0, -1.5))
    sun_data = bpy.data.lights.new("Sun4", type="SUN")
    sun_data.energy = 3.0
    sun4 = bpy.data.objects.new("Sun4", sun_data)
    sun4.rotation_euler = (math.radians(35.0), 0.0, math.radians(20.0))
    scene.collection.objects.link(sun4)

    props_col = bpy.data.collections.new("SubmergedProps")
    scene.collection.children.link(props_col)
    shared_mat = bpy.data.materials.new("M_Shared_Prop")
    sn._ensure_node_tree(shared_mat)
    dry_outside = make_cube("DryOutside", size=0.4, loc=(5.0, 0.0, 1.0))
    dry_outside.data.materials.append(shared_mat)
    f4.data.materials.append(shared_mat)
    sub_props = []
    for i in range(4):
        p = make_cube(f"Prop_{i}", size=0.4, loc=(-0.8 + 0.5 * i, 0.0, -0.8), col=props_col)
        p.data.materials.append(shared_mat)
        sub_props.append(p)

    res_f4 = sn.apply_water_caustic_rig(
        scene, w4, f4,
        height_pattern_first=h4, normal_pattern_first=n4, caustics_pattern_first=c4,
        start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.5,
        sun_obj=sun4, projection_mode="GOBO_PLUS_ABSORPTION",
        splice_into_existing_material=True, receiver_collection=props_col,
    )
    assert res_f4["spliced_materials_count"] == 5
    # Original shared_mat on dry_outside MUST remain untouched!
    assert dry_outside.active_material is shared_mat
    assert not any(n.get("hoy_water_caustic_splice") for n in shared_mat.node_tree.nodes)
    # Floor uses absorb-only group; props use full projection group.
    f4_sp = [n for n in f4.active_material.node_tree.nodes if n.get("hoy_water_caustic_splice")][0]
    p0_sp = [n for n in sub_props[0].active_material.node_tree.nodes if n.get("hoy_water_caustic_splice")][0]
    assert f4_sp.node_tree.get("hoy_water_splice_absorb_only") is True
    assert p0_sp.node_tree.get("hoy_water_splice_absorb_only") is False
    assert f4_sp.node_tree.nodes[sn.NODE_WATER_CAUSTIC_STRENGTH].outputs[0].default_value == 0.0
    assert p0_sp.node_tree.nodes[sn.NODE_WATER_CAUSTIC_STRENGTH].outputs[0].default_value == 1.0

    # Duplicate water object must NOT steal original rig's splices!
    w4_dup = w4.copy()
    w4_dup.data = w4.data.copy()
    scene.collection.objects.link(w4_dup)
    dup_id, was_dup = own.resolve_water_rig_id(w4_dup)
    assert was_dup is True and dup_id != res_f4["rig_id"]
    own.detach_rig(w4_dup, scene=scene)
    assert f4.active_material.name.startswith("M_Shared_Prop_HoYCaustic_")

    # Delete original water -> has_orphaned_rigs() detects splice-only orphans & reconcile cleans up!
    bpy.data.objects.remove(w4, do_unlink=True)
    assert own.has_orphaned_rigs() is True
    rec = own.reconcile_orphaned_rigs(scene=scene)
    assert rec["materials_unspliced"] >= 1
    assert "splashes_removed" in rec
    assert f4.active_material is shared_mat
    assert all(p.active_material is shared_mat for p in sub_props)
    assert not any(m.get("hoy_water_caustic_isolated_copy") for m in bpy.data.materials)
    assert not any(ng.get("hoy_water_group_kind") == "caustic_splice" for ng in bpy.data.node_groups)
    results["f4_multi_receiver_and_orphan_ok"] = True

    # ------------------------------------------------------------------
    # 5. F9: Real CPU Cycles True Normal bake on mirrored sheets (-1,1,1) & (1,1,-1),
    #    mixed closed+open component, singular transform, REFRACTION BSDF!
    # ------------------------------------------------------------------
    scene = reset_scene()
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"

    def bake_true_normal_z(obj):
        m = bpy.data.materials.new("M_BakeTN")
        nt_b = sn._ensure_node_tree(m)
        nt_b.nodes.clear()
        g = nt_b.nodes.new("ShaderNodeNewGeometry")
        em = nt_b.nodes.new("ShaderNodeEmission")
        out_b = nt_b.nodes.new("ShaderNodeOutputMaterial")
        nt_b.links.new(g.outputs["True Normal"], em.inputs["Color"])
        nt_b.links.new(em.outputs["Emission"], out_b.inputs["Surface"])
        img = bpy.data.images.new("TNBake", 4, 4, float_buffer=True)
        tn = nt_b.nodes.new("ShaderNodeTexImage")
        tn.image = img
        nt_b.nodes.active = tn
        obj.data.materials.clear()
        obj.data.materials.append(m)
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.bake(type="EMIT")
        val = float(np.array(img.pixels[:], dtype=np.float32).reshape(4, 4, 4)[..., 2].mean())
        bpy.data.images.remove(img)
        bpy.data.materials.remove(m)
        return val

    p_mx = make_plane("MirrorX", size=2.0, scale=(-1.0, 1.0, 1.0))
    tn_mx = bake_true_normal_z(p_mx)
    chk_mx = sn.ensure_open_water_upward_normals(p_mx, fix=True)
    assert tn_mx > 0.9 and not chk_mx["had_downward_normals"] and chk_mx["flipped_polygons"] == 0, \
        f"(-1,1,1) mirrored plane was wrongly flagged! tn_z={tn_mx}, chk={chk_mx}"

    p_mz = make_plane("MirrorZ", size=2.0, scale=(1.0, 1.0, -1.0))
    tn_mz_before = bake_true_normal_z(p_mz)
    chk_mz = sn.ensure_open_water_upward_normals(p_mz, fix=True)
    tn_mz_after = bake_true_normal_z(p_mz)
    assert tn_mz_before < -0.9 and chk_mz["had_downward_normals"] and chk_mz["flipped_polygons"] == 1 and tn_mz_after > 0.9, \
        f"(1,1,-1) mirrored plane fix failed! before={tn_mz_before}, after={tn_mz_after}, chk={chk_mz}"

    # Mixed closed cube + inverted open sheet: ONLY the open sheet flips!
    mix_mesh = bpy.data.meshes.new("MixedMesh")
    c_verts = [
        (-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, 0.5, -0.5), (-0.5, 0.5, -0.5),
        (-0.5, -0.5, 0.5), (0.5, -0.5, 0.5), (0.5, 0.5, 0.5), (-0.5, 0.5, 0.5),
    ]
    c_faces = [
        (0, 3, 2, 1), (4, 5, 6, 7),
        (0, 1, 5, 4), (2, 3, 7, 6),
        (1, 2, 6, 5), (3, 0, 4, 7),
    ]
    s_verts = [(2.0, -1.0, 0.0), (4.0, -1.0, 0.0), (4.0, 1.0, 0.0), (2.0, 1.0, 0.0)]
    s_faces = [(8, 11, 10, 9)]  # inverted (-Z)
    mix_mesh.from_pydata(c_verts + s_verts, [], c_faces + s_faces)
    mix_mesh.update()
    mix_obj = bpy.data.objects.new("MixedObj", mix_mesh)
    scene.collection.objects.link(mix_obj)
    chk_mix = sn.ensure_open_water_upward_normals(mix_obj, fix=True)
    assert chk_mix["flipped_polygons"] == 1, f"Expected only 1 open sheet poly flipped, got {chk_mix}"
    assert mix_obj.data.polygons[0].normal.z < -0.9, "Closed cube bottom face was wrongly flipped!"
    assert mix_obj.data.polygons[6].normal.z > 0.9, "Open sheet was not flipped to +Z!"

    # Singular transform check
    p_sing = make_plane("SingPlane", size=2.0, scale=(0.0, 1.0, 1.0))
    chk_sing = sn.ensure_open_water_upward_normals(p_sing, fix=True)
    assert chk_sing["flipped_polygons"] == 0 and chk_sing["warning"] is not None

    # REFRACTION BSDF water style check
    h9, n9, c9, _ = make_exr_seq(tmp / "seq_f9", caustic_val=1.5)
    w_ref = make_plane("WaterRef", size=4.0, loc=(0, 0, 0.0))
    res_ref = sn.apply_water_caustic_rig(
        scene, w_ref, None,
        height_pattern_first=h9, normal_pattern_first=n9, caustics_pattern_first=c9,
        start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.0,
        projection_mode="SHADER_PROJECTION",
        water_shader_style="REFRACTION",
        apply_h3_cycles_preset=False,
    )
    assert any(n.type == "BSDF_REFRACTION" for n in res_ref["water_mat"].node_tree.nodes)
    lp_ref = [n for n in res_ref["water_mat"].node_tree.nodes if n.type == "LIGHT_PATH"]
    assert lp_ref and any(lk.from_socket.name == "Is Diffuse Ray" for lk in lp_ref[0].outputs["Is Diffuse Ray"].links)

    # Mirrored (-1,1,1) and fixed (1,1,-1) water sheets both emit GN spray droplets!
    _hf, _nf, _cf, f_sp9 = make_exr_seq(tmp / "seq_f9_sp", caustic_val=1.0, foam_splash=0.9)
    fm_img9 = sn.load_or_refresh_exr_sequence("test_foam_f9", f_sp9, start_frame=1, num_frames=2, is_loop=True, kind="foam")
    for mir_obj, label in ((p_mx, "(-1,1,1)"), (p_mz, "(1,1,-1)_fixed")):
        mir_obj.data.materials.clear()
        gn.build_gn_spray_rig(
            mir_obj, foam_img=fm_img9, cx=0.0, cy=0.0, domain_size_m=4.0,
            mode="periodic", start_frame=1, num_frames=2, spray_density=2400.0, spray_threshold=0.5,
        )
        scene.frame_set(1)
        scene.frame_set(2)
        deps_m = bpy.context.evaluated_depsgraph_get()
        ev_m = mir_obj.evaluated_get(deps_m)
        cnt_m = sum(1 for inst in deps_m.object_instances if inst.is_instance and inst.parent == ev_m)
        assert cnt_m > 0, f"Mirrored water {label} emitted 0 GN spray droplets!"
    results["f9_normals_and_refraction_ok"] = True

    # ------------------------------------------------------------------
    # 6. F5: Secondary sequence validation + Shift2 + lighting preset sync
    #    (DAY -> NIGHT -> NIGHT -> DAY, rebuild clears base energy, bathymetry shift=0,
    #    atomic gobo rebuild on sun dir change).
    # ------------------------------------------------------------------
    scene = reset_scene()
    s1_dir = tmp / "sec1"
    s2_dir = tmp / "sec2"
    m1 = make_manifest(s1_dir, gen_id="g1", res=16, depth_m=1.5, bathymetry_used=True)
    m2 = make_manifest(s2_dir, gen_id="g2", res=16, depth_m=1.5, bathymetry_used=True, sun_dir=(-0.98, 0.14, -0.13))
    stamp_seq_exrs(s1_dir, m1, (2.0, 2.2))
    stamp_seq_exrs(s2_dir, m2, (5.0, 5.5))

    w5 = make_plane("Water5", size=4.0, loc=(0, 0, 0.0))
    f5 = make_plane("Floor5", size=4.0, loc=(0, 0, -1.5))
    mat_f5 = bpy.data.materials.new("M_F5")
    sn._ensure_node_tree(mat_f5)
    f5.data.materials.append(mat_f5)

    # Reject mismatched secondary domain_size_m BEFORE mutation
    m2_bad = make_manifest(s2_dir, gen_id="g2", res=16, domain_size_m=8.0, depth_m=1.5, bathymetry_used=True)
    bad_rejected = False
    try:
        sn.apply_water_caustic_rig(
            scene, w5, f5,
            height_pattern_first=s1_dir / "height_0001.exr",
            normal_pattern_first=s1_dir / "normal_0001.exr",
            caustics_pattern_first=s1_dir / "caustics_0001.exr",
            manifest=m1, seq_dir=s1_dir,
            secondary_manifest=m2_bad, secondary_seq_dir=s2_dir,
            projection_mode="SHADER_PROJECTION",
            splice_into_existing_material=True,
        )
    except ValueError:
        bad_rejected = True
    assert bad_rejected, "Mismatched secondary sequence domain_size_m must be rejected!"

    # Bathymetry rig sync keeps Shift_X/Y == 0.0!
    res_bathy = sn.apply_water_caustic_rig(
        scene, w5, f5,
        height_pattern_first=s1_dir / "height_0001.exr",
        normal_pattern_first=s1_dir / "normal_0001.exr",
        caustics_pattern_first=s1_dir / "caustics_0001.exr",
        manifest=m1, seq_dir=s1_dir,
        secondary_manifest=m2, secondary_seq_dir=s2_dir,
        projection_mode="SHADER_PROJECTION",
        splice_into_existing_material=True,
    )
    sp_b_ng = bpy.data.node_groups[f"HoY_CausticSplice_{res_bathy['rig_id'][:8]}"]
    assert sp_b_ng.nodes.get(sn.NODE_CAUSTIC_SHIFT2_X) is not None
    sync_g = sn.sync_caustic_lighting_controls(scene, preset="GOLDEN", water_obj=w5, sun_elevation_deg=8.0, sun_rotation_deg=90.0)
    assert sync_g["effective_preset"] == "GOLDEN" and sync_g["golden_mix"] == 1.0
    assert sp_b_ng.nodes[sn.NODE_CAUSTIC_SHIFT_X].outputs[0].default_value == 0.0
    assert sp_b_ng.nodes[sn.NODE_CAUSTIC_SHIFT_Y].outputs[0].default_value == 0.0
    assert sp_b_ng.nodes[sn.NODE_CAUSTIC_SHIFT2_X].outputs[0].default_value == 0.0
    own.detach_rig(w5, scene=scene)

    # Gobo DAY -> NIGHT -> NIGHT -> DAY energy preservation & atomic rebuild on sun change!
    sun_d = bpy.data.lights.new("Sun5", type="SUN")
    sun_d.energy = 4.0
    sun5 = bpy.data.objects.new("Sun5", sun_d)
    sun5.rotation_euler = (math.radians(30.0), 0.0, math.radians(15.0))
    scene.collection.objects.link(sun5)
    h5, n5, c5, _ = make_exr_seq(tmp / "seq_gobo", caustic_val=2.0)
    res_g = sn.apply_water_caustic_rig(
        scene, w5, f5,
        height_pattern_first=h5, normal_pattern_first=n5, caustics_pattern_first=c5,
        start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.5,
        sun_obj=sun5, projection_mode="GOBO_PLUS_ABSORPTION",
    )
    gobo = res_g["gobo_obj"]
    orig_energy = float(gobo.data.energy)
    orig_mat_w = gobo.matrix_world.copy()
    assert orig_energy > 0.0

    sn.sync_caustic_lighting_controls(scene, preset="NIGHT", water_obj=w5)
    assert gobo.data.energy == 0.0
    sn.sync_caustic_lighting_controls(scene, preset="NIGHT", water_obj=w5)
    assert float(gobo[ls.KEY_GOBO_BASE_ENERGY]) == orig_energy, "Second NIGHT sync overwrote base energy with 0.0!"
    sn.sync_caustic_lighting_controls(scene, preset="DAY", water_obj=w5, sun_obj=sun5)
    assert abs(gobo.data.energy - orig_energy) < 1e-4, f"DAY did not restore gobo energy: {gobo.data.energy} vs {orig_energy}"

    # Rotate sun5 -> sync must rebuild gobo atomically (transform changes!)
    sun5.rotation_euler = (math.radians(55.0), 0.0, math.radians(110.0))
    bpy.context.view_layer.update()
    sn.sync_caustic_lighting_controls(scene, preset="DAY", water_obj=w5, sun_obj=sun5)
    assert (gobo.matrix_world.translation - orig_mat_w.translation).length > 0.1, "Gobo was not rebuilt on sun change!"

    # NIGHT -> re-apply -> DAY clears stale base energy
    sn.sync_caustic_lighting_controls(scene, preset="NIGHT", water_obj=w5)
    assert ls.KEY_GOBO_BASE_ENERGY in gobo
    sn.apply_water_caustic_rig(
        scene, w5, f5,
        height_pattern_first=h5, normal_pattern_first=n5, caustics_pattern_first=c5,
        start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.5,
        sun_obj=sun5, projection_mode="GOBO_PLUS_ABSORPTION",
    )
    assert ls.KEY_GOBO_BASE_ENERGY not in gobo

    # Verify SINGLE_SCATTERING world sky node auto-detection without touching world.use_nodes.
    world_sky = bpy.data.worlds.new("SkyTestWorld")
    scene.world = world_sky
    nt_ws = sn._ensure_node_tree(world_sky)
    nt_ws.nodes.clear()
    out_ws = nt_ws.nodes.new("ShaderNodeOutputWorld")
    bg_ws = nt_ws.nodes.new("ShaderNodeBackground")
    sky_ws = nt_ws.nodes.new("ShaderNodeTexSky")
    sky_ws.sky_type = "SINGLE_SCATTERING"
    sky_ws.sun_elevation = math.radians(7.5)
    sky_ws.sun_rotation = math.radians(98.0)
    nt_ws.links.new(sky_ws.outputs["Color"], bg_ws.inputs["Color"])
    nt_ws.links.new(bg_ws.outputs["Background"], out_ws.inputs["Surface"])
    sun5.hide_render = True
    res_sky = sn.sync_caustic_lighting_controls(scene, preset="AUTO", water_obj=w5)
    assert res_sky["effective_preset"] == "GOLDEN", f"Expected GOLDEN from SkyTexture 7.5 deg, got {res_sky}"
    assert abs(res_sky["sun_elevation_deg"] - 7.5) < 0.05
    results["f5_secondary_and_lighting_sync_ok"] = True

    # ------------------------------------------------------------------
    # 7. Round 1 Regression Tests (Items 1-14)
    # ------------------------------------------------------------------
    # 7a. Planar splice sync updates BOTH nonzero Shift_X and Shift_Y (no short-circuit!).
    scene = reset_scene()
    h7, n7, c7, f7 = make_exr_seq(tmp / "seq_r1", caustic_val=3.0, foam_splash=0.9)
    w7 = make_plane("WaterR1", size=4.0, loc=(0, 0, 0.0))
    f7_obj = make_plane("FloorR1", size=4.0, loc=(0, 0, -1.0))
    m_r1 = bpy.data.materials.new("M_R1")
    sn._ensure_node_tree(m_r1)
    f7_obj.data.materials.append(m_r1)
    r_r1 = sn.apply_water_caustic_rig(
        scene, w7, f7_obj,
        height_pattern_first=h7, normal_pattern_first=n7, caustics_pattern_first=c7,
        start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.0,
        projection_mode="SHADER_PROJECTION", splice_into_existing_material=True,
        sun_dir=(0.0, 0.0, -1.0), apply_h3_cycles_preset=False,
    )
    sp_r1_ng = bpy.data.node_groups[f"HoY_CausticSplice_{r_r1['rig_id'][:8]}"]
    sync_xy = sn.sync_caustic_lighting_controls(
        scene, preset="DAY", water_obj=w7, sun_dir=(0.35, -0.45, -0.82)
    )
    shx_val = sp_r1_ng.nodes[sn.NODE_CAUSTIC_SHIFT_X].outputs[0].default_value
    shy_val = sp_r1_ng.nodes[sn.NODE_CAUSTIC_SHIFT_Y].outputs[0].default_value
    assert abs(shx_val) > 0.1 and abs(shy_val) > 0.1, f"Shift_X/Y short-circuited: ({shx_val}, {shy_val})"
    assert abs(shx_val - sync_xy["shift_xy"][0]) < 1e-5
    assert abs(shy_val - sync_xy["shift_xy"][1]) < 1e-5
    own.detach_rig(w7, scene=scene)
    results["r1_shift_xy_both_updated_ok"] = True

    # 7b. Physical projection lower-angle limit parity with core 0.05 (~2.866 deg).
    low_d = sn._clamp_low_sun_dir(Vector((0.8, 0.6, -0.01)))
    assert abs(low_d.z - (-0.05)) < 1e-5, f"Expected z=-0.05, got {low_d.z}"
    results["r1_lower_angle_parity_ok"] = True

    # 7c. Bounded splice raised prop near shifted edge does NOT blacken (real CPU Cycles render).
    scene = reset_scene()
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    hb, nb, cb, _ = make_exr_seq(tmp / "seq_bounded_edge", caustic_val=2.0)
    wb = make_plane("WaterBnd", size=4.0, loc=(0, 0, 0.0))
    prop_edge = make_plane("PropEdge", size=0.4, loc=(1.85, 0.0, -0.05))
    mat_edge = bpy.data.materials.new("M_Edge")
    nt_ed = sn._ensure_node_tree(mat_edge)
    nt_ed.nodes.clear()
    out_ed = nt_ed.nodes.new("ShaderNodeOutputMaterial")
    em_ed = nt_ed.nodes.new("ShaderNodeEmission")
    bsdf_ed = nt_ed.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf_ed.inputs["Base Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    nt_ed.links.new(bsdf_ed.outputs["BSDF"], out_ed.inputs["Surface"])
    prop_edge.data.materials.append(mat_edge)
    sn.apply_water_caustic_rig(
        scene, wb, prop_edge,
        height_pattern_first=hb, normal_pattern_first=nb, caustics_pattern_first=cb,
        start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.5,
        mode="bounded", sun_dir=(0.6, 0.0, -0.8),
        projection_mode="SHADER_PROJECTION",
        splice_into_existing_material=True,
        splice_apply_absorption=False,
        apply_h3_cycles_preset=False,
    )
    sp_ed_nd = [n for n in nt_ed.nodes if n.type == "GROUP" and n.get("hoy_water_caustic_splice")][0]
    nt_ed.links.new(sp_ed_nd.outputs["Color"], em_ed.inputs["Color"])
    nt_ed.links.new(em_ed.outputs["Emission"], out_ed.inputs["Surface"])
    wb.hide_render = True
    # At x=1.85, z=-0.05, depth_m=1.5: h_bed=+1.45, shifted x > 2.0 (u1 > 1.0), unshifted u0 < 1.0!
    px_edge = render_topdown_pixel(scene, (1.85, 0.0, 0.5))
    assert np.allclose(px_edge, 1.0, atol=0.05), f"Bounded splice raised prop blackened at shifted edge: {px_edge}"
    own.detach_rig(wb, scene=scene)
    results["r1_bounded_edge_no_black_ok"] = True

    # 7d. 3 consecutive splice_into_existing_water=True from an empty slot never stack wrappers.
    scene = reset_scene()
    w_emp = make_plane("WaterEmpty", size=4.0, loc=(0, 0, 0.0))
    assert w_emp.active_material is None
    for _pass in range(3):
        sn.apply_water_caustic_rig(
            scene, w_emp, None,
            height_pattern_first=h7, normal_pattern_first=n7, caustics_pattern_first=c7,
            start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.0,
            projection_mode="SHADER_PROJECTION",
            splice_into_existing_water=True,
            apply_h3_cycles_preset=False,
        )
        lp_cnt = sum(1 for n in w_emp.active_material.node_tree.nodes if n.type == "LIGHT_PATH")
        assert lp_cnt == 1, f"Wrapper stacked on pass {_pass + 1}: {lp_cnt} LightPath nodes!"
        assert not bool(w_emp.active_material.get("hoy_water_water_splice")), "Empty slot water must not become recursive splice copy!"
    own.detach_rig(w_emp, scene=scene)
    results["r1_empty_water_no_stack_ok"] = True

    # 7e. Two live rigs sharing one material + detach in both orders cleanly isolates/restores.
    for detach_first in ("A", "B"):
        scene = reset_scene()
        wA = make_plane("WaterA", size=4.0, loc=(-5, 0, 0))
        wB = make_plane("WaterB", size=4.0, loc=(5, 0, 0))
        fA = make_plane("FloorA", size=4.0, loc=(-5, 0, -1))
        fB = make_plane("FloorB", size=4.0, loc=(5, 0, -1))
        m_sh = bpy.data.materials.new("M_TwoRigs")
        nt_sh = sn._ensure_node_tree(m_sh)
        bsdf_sh = next(n for n in nt_sh.nodes if n.type == "BSDF_PRINCIPLED")
        bsdf_sh.inputs["Base Color"].default_value = (0.2, 0.4, 0.6, 1.0)
        fA.data.materials.append(m_sh)
        fB.data.materials.append(m_sh)
        rA = sn.apply_water_caustic_rig(
            scene, wA, fA,
            height_pattern_first=h7, normal_pattern_first=n7, caustics_pattern_first=c7,
            start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.0,
            projection_mode="SHADER_PROJECTION", splice_into_existing_material=True,
            target_materials=[m_sh], apply_h3_cycles_preset=False,
        )
        rB = sn.apply_water_caustic_rig(
            scene, wB, fB,
            height_pattern_first=h7, normal_pattern_first=n7, caustics_pattern_first=c7,
            start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.0,
            projection_mode="SHADER_PROJECTION", splice_into_existing_material=True,
            apply_h3_cycles_preset=False,
        )
        # fB MUST have an isolated copy with ZERO splice nodes belonging to rig A!
        assert fB.active_material is not m_sh
        fb_sp = [n for n in fB.active_material.node_tree.nodes if n.get("hoy_water_caustic_splice")]
        assert len(fb_sp) == 1 and fb_sp[0].get(own.KEY_WATER_RIG_ID) == rB["rig_id"], \
            f"Cross-rig splice leak detected on fB! nodes={[(n.name, n.get(own.KEY_WATER_RIG_ID)) for n in fb_sp]}"
        if detach_first == "A":
            own.detach_rig(wA, scene=scene)
            assert len([n for n in fB.active_material.node_tree.nodes if n.get("hoy_water_caustic_splice")]) == 1
            own.detach_rig(wB, scene=scene)
        else:
            own.detach_rig(wB, scene=scene)
            assert len([n for n in fA.active_material.node_tree.nodes if n.get("hoy_water_caustic_splice")]) == 1
            own.detach_rig(wA, scene=scene)
        assert fA.active_material is m_sh and fB.active_material is m_sh
        assert not any(n.get("hoy_water_caustic_splice") for n in m_sh.node_tree.nodes)
        assert not any(m.get("hoy_water_caustic_isolated_copy") for m in bpy.data.materials)
    results["r1_two_rig_isolation_both_orders_ok"] = True

    # 7f. NIGHT -> DAY -> manual energy edit -> NIGHT -> DAY respects edited energy;
    #     user-replaced gobo.data prevents NIGHT from zeroing unrelated light;
    #     camera_max_peak persists in gobo descriptor;
    #     sun_obj switch through sync updates Light Linking & pointers;
    #     MULTIPLE_SCATTERING sky detection.
    scene = reset_scene()
    w_g = make_plane("WaterG", size=4.0, loc=(0, 0, 0.0))
    f_g = make_plane("FloorG", size=4.0, loc=(0, 0, -1.5))
    s_d1 = bpy.data.lights.new("SunG1", type="SUN")
    s_d1.energy = 3.0
    sun_g1 = bpy.data.objects.new("SunG1", s_d1)
    sun_g1.rotation_euler = (math.radians(35.0), 0.0, math.radians(15.0))
    scene.collection.objects.link(sun_g1)
    s_d2 = bpy.data.lights.new("SunG2", type="SUN")
    s_d2.energy = 5.0
    sun_g2 = bpy.data.objects.new("SunG2", s_d2)
    sun_g2.rotation_euler = (math.radians(35.0), 0.0, math.radians(15.0))
    scene.collection.objects.link(sun_g2)

    rg = sn.apply_water_caustic_rig(
        scene, w_g, f_g,
        height_pattern_first=h7, normal_pattern_first=n7, caustics_pattern_first=c7,
        start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.5,
        sun_obj=sun_g1, projection_mode="GOBO_PLUS_ABSORPTION",
        apply_h3_cycles_preset=False,
    )
    gb = rg["gobo_obj"]
    e0 = float(gb.data.energy)
    sn.sync_caustic_lighting_controls(scene, preset="NIGHT", water_obj=w_g)
    assert gb.data.energy == 0.0
    sn.sync_caustic_lighting_controls(scene, preset="DAY", water_obj=w_g, sun_obj=sun_g1, camera_max_peak=4.5)
    assert abs(gb.data.energy - e0) < 1e-4
    assert ls.KEY_GOBO_BASE_ENERGY not in gb, "DAY restore must delete KEY_GOBO_BASE_ENERGY!"
    # Confirm camera_max_peak persisted in descriptor!
    desc_g = json.loads(str(gb[ls.KEY_GOBO_BUILD_DESC]))
    assert abs(desc_g["caustic_camera_max_peak"] - 4.5) < 1e-5
    # Manual energy edit -> NIGHT -> DAY respects edited energy!
    gb.data.energy = e0 + 777.0
    sn.sync_caustic_lighting_controls(scene, preset="NIGHT", water_obj=w_g)
    assert gb.data.energy == 0.0
    sn.sync_caustic_lighting_controls(scene, preset="DAY", water_obj=w_g, sun_obj=sun_g1)
    assert abs(gb.data.energy - (e0 + 777.0)) < 1e-3, f"Edited energy lost: {gb.data.energy}"

    # Switch sun_obj through sync (same direction) updates LL & stored pointers!
    sn.sync_caustic_lighting_controls(scene, preset="DAY", water_obj=w_g, sun_obj=sun_g2)
    assert gb.get(own.KEY_GOBO_SUN_OBJ) is sun_g2
    assert w_g.get(own.KEY_WATER_SUN_OBJ) is sun_g2
    assert f_g.get(own.KEY_FLOOR_SUN_OBJ) is sun_g2
    assert sun_g1.light_linking.receiver_collection is None
    assert sun_g2.light_linking.receiver_collection is not None

    # Replace gobo.data with unrelated user light -> NIGHT sync MUST NOT zero it!
    user_light = bpy.data.lights.new("UserUnrelatedArea", type="AREA")
    user_light.energy = 420.0
    orig_managed_data = gb.data
    gb.data = user_light
    res_skip = sn.sync_caustic_lighting_controls(scene, preset="NIGHT", water_obj=w_g)
    assert user_light.energy == 420.0, "NIGHT sync zeroed an unrelated user light!"
    assert any("does not match" in w for w in res_skip["warnings"])
    gb.data = orig_managed_data
    bpy.data.lights.remove(user_light)

    # Failed atomic gobo rebuild must NOT count in updated_rigs!
    orig_build_gobo = sn.build_or_update_gobo_light
    def _boom_gobo(*a, **kw):
        raise RuntimeError("injected gobo rebuild failure")
    sn.build_or_update_gobo_light = _boom_gobo
    try:
        res_fail = sn.sync_caustic_lighting_controls(
            scene, preset="DAY", water_obj=w_g, sun_dir=(-0.6, 0.3, -0.74)
        )
        assert res_fail["updated_rigs"] == 0, f"Failed rebuild counted in updated_rigs: {res_fail}"
        assert len(res_fail["failed_rebuilds"]) == 1
    finally:
        sn.build_or_update_gobo_light = orig_build_gobo

    # MULTIPLE_SCATTERING sky texture detection
    w_sky2 = bpy.data.worlds.new("MultiScatterWorld")
    scene.world = w_sky2
    nt_ws2 = sn._ensure_node_tree(w_sky2)
    nt_ws2.nodes.clear()
    out_ws2 = nt_ws2.nodes.new("ShaderNodeOutputWorld")
    bg_ws2 = nt_ws2.nodes.new("ShaderNodeBackground")
    sky_ws2 = nt_ws2.nodes.new("ShaderNodeTexSky")
    sky_ws2.sky_type = "MULTIPLE_SCATTERING"
    sky_ws2.sun_elevation = math.radians(6.0)
    sky_ws2.sun_rotation = math.radians(45.0)
    nt_ws2.links.new(sky_ws2.outputs["Color"], bg_ws2.inputs["Color"])
    nt_ws2.links.new(bg_ws2.outputs["Background"], out_ws2.inputs["Surface"])
    sun_g2.hide_render = True
    res_ms = sn.sync_caustic_lighting_controls(scene, preset="AUTO", water_obj=w_g)
    assert res_ms["effective_preset"] == "GOLDEN" and abs(res_ms["sun_elevation_deg"] - 6.0) < 0.05
    own.detach_rig(w_g, scene=scene)
    results["r1_gobo_energy_sun_guard_sky_ok"] = True

    # 7g. High-density spray refresh (40000) & upstream Array trigger budget refusal,
    #     and over-budget apply leaves prior water/Subsurf/material state 100% unchanged!
    scene = reset_scene()
    w_sp = make_plane("WaterSprayBudget", size=20.0, loc=(0, 0, 0.0))
    orig_w_sp_mat = bpy.data.materials.new("M_OrigWaterBudget")
    sn._ensure_node_tree(orig_w_sp_mat)
    w_sp.data.materials.append(orig_w_sp_mat)
    fm_img_sp = sn.load_or_refresh_exr_sequence("test_foam_budget", f7, start_frame=1, num_frames=2, is_loop=True, kind="foam")
    # 20x20=400 m^2 * 40000 / 24 = 666,667 > 500,000; first build with valid density 2400:
    sp_mod = gn.build_gn_spray_rig(
        w_sp, foam_img=fm_img_sp, cx=0.0, cy=0.0, domain_size_m=20.0, spray_density=2400.0
    )
    # Manually crank Spray Density to 40000 on modifier via Blender 5.2 API:
    sd_ident = next(it.identifier for it in sp_mod.node_group.interface.items_tree if it.in_out == "INPUT" and it.name == "Spray Density")
    getattr(sp_mod.properties.inputs, sd_ident).value = 40000.0
    refused_density = False
    try:
        sn.apply_water_caustic_rig(
            scene, w_sp, None,
            height_pattern_first=h7, normal_pattern_first=n7, caustics_pattern_first=c7,
            foam_pattern_first=f7, foam_used=True,
            start_frame=1, num_frames=2, domain_size_m=20.0, depth_m=1.0,
            use_true_displacement=True, projection_mode="SHADER_PROJECTION",
            apply_h3_cycles_preset=False,
        )
    except ValueError as exc:
        refused_density = "budget exceeded" in str(exc).lower()
    assert refused_density, "High-density spray refresh (40000) did not trigger budget refusal!"
    assert w_sp.active_material is orig_w_sp_mat, "Over-budget apply mutated water material!"
    assert own.find_managed_subsurf_modifier(w_sp) is None, "Over-budget apply added HoY_Water_Subsurf!"

    # Upstream Array modifier multiplying area past budget (even at default 2400 density!).
    getattr(sp_mod.properties.inputs, sd_ident).value = 2400.0
    arr_mod = w_sp.modifiers.new("UpstreamArray", type="ARRAY")
    arr_mod.count = 20  # 20 * 400 m^2 = 8000 m^2 * 2400 / 24 = 800,000 > 500,000!
    w_sp.modifiers.move(w_sp.modifiers.find(arr_mod.name), 0)
    refused_array = False
    try:
        sn.apply_water_caustic_rig(
            scene, w_sp, None,
            height_pattern_first=h7, normal_pattern_first=n7, caustics_pattern_first=c7,
            foam_pattern_first=f7, foam_used=True,
            start_frame=1, num_frames=2, domain_size_m=20.0, depth_m=1.0,
            use_true_displacement=True, projection_mode="SHADER_PROJECTION",
            apply_h3_cycles_preset=False,
        )
    except ValueError as exc:
        refused_array = "budget exceeded" in str(exc).lower()
    assert refused_array, "Upstream Array modifier did not trigger spray budget refusal!"
    assert w_sp.active_material is orig_w_sp_mat
    assert own.find_managed_subsurf_modifier(w_sp) is None
    results["r1_spray_budget_preflight_ok"] = True

    # 7h. Injected exception on 2nd BSDF insertion & slot assignment rolls back cleanly with 0 leaked copies.
    scene = reset_scene()
    w_tx = make_plane("WaterTx", size=4.0, loc=(0, 0, 0.0))
    f_tx = make_plane("FloorTx", size=4.0, loc=(0, 0, -1.0))
    dry_tx = make_cube("DryTx", size=0.5, loc=(6, 0, 1))
    m_2b = bpy.data.materials.new("M_TwoBSDF")
    nt_2b = sn._ensure_node_tree(m_2b)
    nt_2b.nodes.clear()
    out_2b = nt_2b.nodes.new("ShaderNodeOutputMaterial")
    mix_2b = nt_2b.nodes.new("ShaderNodeMixShader")
    b1 = nt_2b.nodes.new("ShaderNodeBsdfPrincipled")
    b1.inputs["Base Color"].default_value = (0.1, 0.2, 0.3, 1.0)
    b2 = nt_2b.nodes.new("ShaderNodeBsdfDiffuse")
    b2.inputs["Color"].default_value = (0.7, 0.8, 0.9, 1.0)
    nt_2b.links.new(b1.outputs["BSDF"], mix_2b.inputs[1])
    nt_2b.links.new(b2.outputs["BSDF"], mix_2b.inputs[2])
    nt_2b.links.new(mix_2b.outputs["Shader"], out_2b.inputs["Surface"])
    f_tx.data.materials.append(m_2b)
    dry_tx.data.materials.append(m_2b)
    orig_find_targets = cs.find_active_surface_bsdf_targets
    orig_splice_one = cs.splice_caustics_into_material
    # Part 1: Inject exception on 2nd BSDF node insertion inside splice_caustics_into_material!
    def _wrap_nodes_new_fail_2nd(nt_obj):
        real_new = nt_obj.nodes.new
        cnt = {"grp": 0}
        def _fake_new(bl_idname):
            if bl_idname == "ShaderNodeGroup":
                cnt["grp"] += 1
                if cnt["grp"] == 2:
                    raise RuntimeError("injected 2nd BSDF insertion failure")
            return real_new(bl_idname)
        return real_new, _fake_new

    m_2b_solo = bpy.data.materials.new("M_TwoBSDF_Solo")
    nt_2bs = sn._ensure_node_tree(m_2b_solo)
    nt_2bs.nodes.clear()
    o_2bs = nt_2bs.nodes.new("ShaderNodeOutputMaterial")
    mx_2bs = nt_2bs.nodes.new("ShaderNodeMixShader")
    bs1 = nt_2bs.nodes.new("ShaderNodeBsdfPrincipled")
    bs1.inputs["Base Color"].default_value = (0.11, 0.22, 0.33, 1.0)
    bs2 = nt_2bs.nodes.new("ShaderNodeBsdfDiffuse")
    bs2.inputs["Color"].default_value = (0.77, 0.88, 0.99, 1.0)
    nt_2bs.links.new(bs1.outputs["BSDF"], mx_2bs.inputs[1])
    nt_2bs.links.new(bs2.outputs["BSDF"], mx_2bs.inputs[2])
    nt_2bs.links.new(mx_2bs.outputs["Shader"], o_2bs.inputs["Surface"])
    # Wrap _find_existing_splice_upstream on the 2nd BSDF call to raise mid-loop.
    orig_find_existing = cs._find_existing_splice_upstream
    fe_cnt = {"n": 0}
    def _boom_on_2nd_bsdf(sock, rid):
        fe_cnt["n"] += 1
        if fe_cnt["n"] == 2:
            raise RuntimeError("injected 2nd BSDF insertion failure")
        return orig_find_existing(sock, rid)
    cs._find_existing_splice_upstream = _boom_on_2nd_bsdf
    dummy_ng = bpy.data.node_groups.new("DummySpliceForRollback", "ShaderNodeTree")
    dummy_ng.interface.new_socket("Base Color", in_out="INPUT", socket_type="NodeSocketColor")
    dummy_ng.interface.new_socket("Color", in_out="OUTPUT", socket_type="NodeSocketColor")
    try:
        bsdf2_failed = False
        try:
            cs.splice_caustics_into_material(m_2b_solo, dummy_ng, rig_id="deadbeef1234", owner_obj=w_tx)
        except RuntimeError:
            bsdf2_failed = True
        assert bsdf2_failed
    finally:
        cs._find_existing_splice_upstream = orig_find_existing
        bpy.data.node_groups.remove(dummy_ng)
    assert not any(n.get("hoy_water_caustic_splice") for n in nt_2bs.nodes), "Leaked 1st BSDF splice node on 2nd BSDF failure!"
    assert not bs1.inputs["Base Color"].is_linked and not bs2.inputs["Color"].is_linked

    # Part 2: Inject exception during isolated slot splice in full apply_water_caustic_rig!
    def _fail_slot_splice(mat, splice_ng, *, rig_id, owner_obj):
        raise RuntimeError("injected slot splice failure")
    cs.splice_caustics_into_material = _fail_slot_splice
    try:
        tx_failed = False
        try:
            sn.apply_water_caustic_rig(
                scene, w_tx, f_tx,
                height_pattern_first=h7, normal_pattern_first=n7, caustics_pattern_first=c7,
                start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.0,
                projection_mode="SHADER_PROJECTION", splice_into_existing_material=True,
                apply_h3_cycles_preset=False,
            )
        except RuntimeError:
            tx_failed = True
        assert tx_failed
    finally:
        cs.splice_caustics_into_material = orig_splice_one
    assert f_tx.active_material is m_2b, "Rollback did not restore f_tx material!"
    assert not any(m.get("hoy_water_caustic_isolated_copy") for m in bpy.data.materials), "Leaked isolated copy on rollback!"
    assert not any(n.get("hoy_water_caustic_splice") for n in m_2b.node_tree.nodes), "Leaked splice node on rollback!"
    results["r1_tx_rollback_zero_leaks_ok"] = True

    # 7i. Manual disconnect with edited constant color preserves that color on unsplice.
    scene = reset_scene()
    w_md = make_plane("WaterMD", size=4.0, loc=(0, 0, 0.0))
    f_md = make_plane("FloorMD", size=4.0, loc=(0, 0, -1.0))
    m_md = bpy.data.materials.new("M_ManDisc")
    nt_md = sn._ensure_node_tree(m_md)
    nt_md.nodes.clear()
    out_md = nt_md.nodes.new("ShaderNodeOutputMaterial")
    bsdf_md = nt_md.nodes.new("ShaderNodeBsdfPrincipled")
    rgb_md = nt_md.nodes.new("ShaderNodeRGB")
    rgb_md.outputs[0].default_value = (0.1, 0.1, 0.1, 1.0)
    nt_md.links.new(rgb_md.outputs[0], bsdf_md.inputs["Base Color"])
    nt_md.links.new(bsdf_md.outputs["BSDF"], out_md.inputs["Surface"])
    f_md.data.materials.append(m_md)
    sn.apply_water_caustic_rig(
        scene, w_md, f_md,
        height_pattern_first=h7, normal_pattern_first=n7, caustics_pattern_first=c7,
        start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.0,
        projection_mode="SHADER_PROJECTION", splice_into_existing_material=True,
        apply_h3_cycles_preset=False,
    )
    sp_md = [n for n in nt_md.nodes if n.get("hoy_water_caustic_splice")][0]
    nt_md.links.remove(sp_md.inputs["Base Color"].links[0])
    sp_md.inputs["Base Color"].default_value = (0.85, 0.25, 0.15, 1.0)
    det_md = own.detach_rig(w_md, scene=scene)
    assert any("manually disconnected" in w for w in det_md["warnings"])
    col_after = tuple(round(float(c), 3) for c in bsdf_md.inputs["Base Color"].default_value[:3])
    assert col_after == (0.85, 0.25, 0.15), f"Edited constant lost on manual disconnect: {col_after}"
    results["r1_manual_disconnect_const_ok"] = True

    # 7j. Secondary bathymetry hash mismatch rejected; secondary IOR drives Shift2_X/Y.
    scene = reset_scene()
    s1_h = tmp / "sec_h1"
    s2_h = tmp / "sec_h2"
    m_h1 = make_manifest(s1_h, gen_id="gh1", res=16, depth_m=1.5, bathymetry_used=True)
    m_h2 = make_manifest(s2_h, gen_id="gh2", res=16, depth_m=1.5, bathymetry_used=True)
    m_h1["files"]["bathymetry_sha256"] = "a" * 64
    m_h2["files"]["bathymetry_sha256"] = "b" * 64
    stamp_seq_exrs(s1_h, m_h1, (2.0, 2.2))
    stamp_seq_exrs(s2_h, m_h2, (4.0, 4.4))
    w_sh = make_plane("WaterSH", size=4.0, loc=(0, 0, 0.0))
    f_sh = make_plane("FloorSH", size=4.0, loc=(0, 0, -1.5))
    sha_rejected = False
    try:
        sn.apply_water_caustic_rig(
            scene, w_sh, f_sh,
            height_pattern_first=s1_h / "height_0001.exr",
            normal_pattern_first=s1_h / "normal_0001.exr",
            caustics_pattern_first=s1_h / "caustics_0001.exr",
            manifest=m_h1, seq_dir=s1_h,
            secondary_manifest=m_h2, secondary_seq_dir=s2_h,
            projection_mode="SHADER_PROJECTION", apply_h3_cycles_preset=False,
        )
    except ValueError as exc:
        sha_rejected = "bathymetry_sha256" in str(exc)
    assert sha_rejected, "Secondary bathymetry_sha256 mismatch must be rejected!"

    # Secondary IOR drives Shift2_X/Y
    s1_ior = tmp / "sec_i1"
    s2_ior = tmp / "sec_i2"
    m_i1 = make_manifest(s1_ior, gen_id="gi1", res=16, depth_m=1.5, bathymetry_used=False, sun_dir=(0.4, -0.2, -0.894))
    m_i2 = make_manifest(s2_ior, gen_id="gi2", res=16, depth_m=1.5, bathymetry_used=False, sun_dir=(0.4, -0.2, -0.894))
    m_i1["config"]["ior"] = 1.333
    m_i2["config"]["ior"] = 1.80
    stamp_seq_exrs(s1_ior, m_i1, (2.0, 2.2))
    stamp_seq_exrs(s2_ior, m_i2, (4.0, 4.4))
    m_fi = bpy.data.materials.new("M_SecIOR")
    sn._ensure_node_tree(m_fi)
    f_sh.data.materials.append(m_fi)
    r_ior = sn.apply_water_caustic_rig(
        scene, w_sh, f_sh,
        height_pattern_first=s1_ior / "height_0001.exr",
        normal_pattern_first=s1_ior / "normal_0001.exr",
        caustics_pattern_first=s1_ior / "caustics_0001.exr",
        manifest=m_i1, seq_dir=s1_ior,
        secondary_manifest=m_i2, secondary_seq_dir=s2_ior,
        projection_mode="SHADER_PROJECTION", splice_into_existing_material=True,
        apply_h3_cycles_preset=False,
    )
    sp_ior_ng = bpy.data.node_groups[f"HoY_CausticSplice_{r_ior['rig_id'][:8]}"]
    sh1x = sp_ior_ng.nodes[sn.NODE_CAUSTIC_SHIFT_X].outputs[0].default_value
    sh2x = sp_ior_ng.nodes[sn.NODE_CAUSTIC_SHIFT2_X].outputs[0].default_value
    assert abs(sh2x) < abs(sh1x) - 0.05, f"Higher secondary IOR did not reduce refraction shift: sh1x={sh1x}, sh2x={sh2x}"
    own.detach_rig(w_sh, scene=scene)
    results["r1_secondary_sha_and_ior_ok"] = True

    # 7k. Offshore fade on oversized floor in gobo mode falls back to SHADER_PROJECTION;
    #     within-bounds gobo has smoothstep radial fade.
    scene = reset_scene()
    w_fd = make_plane("WaterFD", size=4.0, loc=(0, 0, 0.0))
    f_big = make_plane("FloorBig", size=40.0, loc=(0, 0, -1.5))
    f_small = make_plane("FloorSmall", size=4.0, loc=(0, 0, -1.5))
    s_fd = bpy.data.lights.new("SunFD", type="SUN")
    sun_fd = bpy.data.objects.new("SunFD", s_fd)
    sun_fd.rotation_euler = (math.radians(30.0), 0.0, 0.0)
    scene.collection.objects.link(sun_fd)
    r_fb = sn.apply_water_caustic_rig(
        scene, w_fd, f_big,
        height_pattern_first=h7, normal_pattern_first=n7, caustics_pattern_first=c7,
        start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.5,
        sun_obj=sun_fd, projection_mode="GOBO_PLUS_ABSORPTION",
        offshore_fade_start_m=2.0, offshore_fade_end_m=5.0,
        apply_h3_cycles_preset=False,
    )
    assert r_fb["effective_projection_mode"] == "SHADER_PROJECTION"
    assert any("offshore_fade_end_m" in w for w in r_fb["warnings"])
    own.detach_rig(w_fd, scene=scene)

    r_fs = sn.apply_water_caustic_rig(
        scene, w_fd, f_small,
        height_pattern_first=h7, normal_pattern_first=n7, caustics_pattern_first=c7,
        start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.5,
        sun_obj=sun_fd, projection_mode="GOBO_PLUS_ABSORPTION",
        offshore_fade_start_m=1.5, offshore_fade_end_m=3.0,
        apply_h3_cycles_preset=False,
    )
    assert r_fs["effective_projection_mode"] == "GOBO_PLUS_ABSORPTION"
    g_nt = r_fs["gobo_obj"].data.node_tree
    assert any(n.type == "MAP_RANGE" and n.interpolation_type == "SMOOTHSTEP" and n.clamp for n in g_nt.nodes), \
        "Within-bounds gobo missing smoothstep radial offshore fade!"
    own.detach_rig(w_fd, scene=scene)
    results["r1_gobo_offshore_fade_ok"] = True

    # ------------------------------------------------------------------
    # 8. Round 3 Regression Tests
    # ------------------------------------------------------------------
    # 8a. Floor slot 0 (shared A) + slot 1 (B), replace on slot 0, switch active to slot 1,
    #     reapply splice -> slot 1 preserves B (never confused with KEY_FLOOR_ORIG_MAT A!).
    scene = reset_scene()
    hr3, nr3, cr3, fr3 = make_exr_seq(tmp / "seq_r3", caustic_val=2.5, foam_splash=0.9)
    w_ms = make_plane("WaterMultiSlot", size=4.0, loc=(0, 0, 0.0))
    f_ms = make_plane("FloorMultiSlot", size=4.0, loc=(0, 0, -1.0))
    dry_ms = make_cube("DryMultiSlot", size=0.5, loc=(5.0, 0.0, 0.5))
    mat_a = bpy.data.materials.new("M_SlotA_Shared")
    nt_a = sn._ensure_node_tree(mat_a)
    next(n for n in nt_a.nodes if n.type == "BSDF_PRINCIPLED").inputs["Base Color"].default_value = (0.8, 0.2, 0.1, 1.0)
    mat_b = bpy.data.materials.new("M_SlotB_Unique")
    nt_b = sn._ensure_node_tree(mat_b)
    next(n for n in nt_b.nodes if n.type == "BSDF_PRINCIPLED").inputs["Base Color"].default_value = (0.1, 0.3, 0.9, 1.0)
    f_ms.data.materials.append(mat_a)
    f_ms.data.materials.append(mat_b)
    dry_ms.data.materials.append(mat_a)
    f_ms.active_material_index = 0
    sn.apply_water_caustic_rig(
        scene, w_ms, f_ms,
        height_pattern_first=hr3, normal_pattern_first=nr3, caustics_pattern_first=cr3,
        start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.0,
        projection_mode="SHADER_PROJECTION", splice_into_existing_material=False,
        apply_h3_cycles_preset=False,
    )
    assert f_ms.material_slots[0].material.name.startswith("HoY_FloorMat_")
    assert f_ms.material_slots[1].material is mat_b
    # Switch active slot to 1 and reapply splice
    f_ms.active_material_index = 1
    sn.apply_water_caustic_rig(
        scene, w_ms, f_ms,
        height_pattern_first=hr3, normal_pattern_first=nr3, caustics_pattern_first=cr3,
        start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.0,
        projection_mode="SHADER_PROJECTION", splice_into_existing_material=True,
        apply_h3_cycles_preset=False,
    )
    assert f_ms.material_slots[0].material is mat_a, f"Slot 0 should restore A, got {f_ms.material_slots[0].material}"
    assert f_ms.material_slots[1].material is mat_b, f"Slot 1 MUST preserve B, got {f_ms.material_slots[1].material}"
    assert any(n.get("hoy_water_caustic_splice") for n in mat_b.node_tree.nodes), "Slot 1 B should be spliced!"
    assert not any(n.get("hoy_water_caustic_splice") for n in mat_a.node_tree.nodes), "Shared A should NOT be spliced!"
    own.detach_rig(w_ms, scene=scene)
    assert f_ms.material_slots[0].material is mat_a and f_ms.material_slots[1].material is mat_b
    results["r3_per_slot_canonical_mat_ok"] = True

    # 8b. Reapply 3x with shared floor material in BOTH SHADER_PROJECTION and
    #     GOBO_PLUS_ABSORPTION + receiver_collection (floor keeps splice all 3 passes, zero double caustics!).
    scene = reset_scene()
    w_re = make_plane("WaterRe3", size=4.0, loc=(0, 0, 0.0))
    f_re = make_plane("FloorRe3", size=4.0, loc=(0, 0, -1.5))
    dry_re = make_cube("DryRe3", size=0.4, loc=(6.0, 0.0, 1.0))
    col_re = bpy.data.collections.new("Re3Props")
    scene.collection.children.link(col_re)
    p_re = make_cube("PropRe3", size=0.4, loc=(0.0, 0.0, -0.8), col=col_re)
    m_re = bpy.data.materials.new("M_Re3_Shared")
    sn._ensure_node_tree(m_re)
    f_re.data.materials.append(m_re)
    p_re.data.materials.append(m_re)
    dry_re.data.materials.append(m_re)
    for pass_i in range(3):
        res_sp = sn.apply_water_caustic_rig(
            scene, w_re, f_re,
            height_pattern_first=hr3, normal_pattern_first=nr3, caustics_pattern_first=cr3,
            start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.5,
            projection_mode="SHADER_PROJECTION", splice_into_existing_material=True,
            apply_h3_cycles_preset=False,
        )
        assert res_sp["spliced_materials_count"] == 1, f"SHADER_PROJECTION pass {pass_i+1} lost floor splice!"
        f_sps = [n for n in f_re.active_material.node_tree.nodes if n.get("hoy_water_caustic_splice")]
        assert len(f_sps) == 1, f"SHADER_PROJECTION pass {pass_i+1} expected 1 splice on floor, got {len(f_sps)}"
        assert f_sps[0].node_tree.get("hoy_water_splice_absorb_only") is False
        assert not any(n.get("hoy_water_caustic_splice") for n in m_re.node_tree.nodes)

    s_re_d = bpy.data.lights.new("SunRe3", type="SUN")
    s_re_d.energy = 3.0
    sun_re = bpy.data.objects.new("SunRe3", s_re_d)
    sun_re.rotation_euler = (math.radians(35.0), 0.0, math.radians(20.0))
    scene.collection.objects.link(sun_re)
    for pass_i in range(3):
        res_ga = sn.apply_water_caustic_rig(
            scene, w_re, f_re,
            height_pattern_first=hr3, normal_pattern_first=nr3, caustics_pattern_first=cr3,
            start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.5,
            sun_obj=sun_re, projection_mode="GOBO_PLUS_ABSORPTION",
            splice_into_existing_material=True, receiver_collection=col_re,
            apply_h3_cycles_preset=False,
        )
        assert res_ga["spliced_materials_count"] == 2, f"GOBO_PLUS_ABSORPTION pass {pass_i+1} lost splice!"
        f_sps = [n for n in f_re.active_material.node_tree.nodes if n.get("hoy_water_caustic_splice")]
        p_sps = [n for n in p_re.active_material.node_tree.nodes if n.get("hoy_water_caustic_splice")]
        assert len(f_sps) == 1 and f_sps[0].node_tree.get("hoy_water_splice_absorb_only") is True, \
            f"Pass {pass_i+1} floor MUST stay absorb-only (zero double caustics)!"
        assert f_sps[0].node_tree.nodes[sn.NODE_WATER_CAUSTIC_STRENGTH].outputs[0].default_value == 0.0
        assert len(p_sps) == 1 and p_sps[0].node_tree.get("hoy_water_splice_absorb_only") is False, \
            f"Pass {pass_i+1} prop MUST stay full projection!"
        assert p_sps[0].node_tree.nodes[sn.NODE_WATER_CAUSTIC_STRENGTH].outputs[0].default_value == 1.0
        assert not any(n.get("hoy_water_caustic_splice") for n in m_re.node_tree.nodes)
    own.detach_rig(w_re, scene=scene)
    results["r3_reapply_3x_both_modes_ok"] = True

    # 8c. Apply new rig to floor whose previous water object was deleted (WITHOUT calling reconcile first)
    #     -> zero ReferenceError!
    scene = reset_scene()
    w_old = make_plane("WaterOldDel", size=4.0, loc=(0, 0, 0.0))
    f_orph = make_plane("FloorOrph", size=4.0, loc=(0, 0, -1.0))
    dry_orph = make_cube("DryOrph", size=0.4, loc=(6.0, 0.0, 1.0))
    m_orph = bpy.data.materials.new("M_Orph_Shared")
    sn._ensure_node_tree(m_orph)
    f_orph.data.materials.append(m_orph)
    dry_orph.data.materials.append(m_orph)
    sn.apply_water_caustic_rig(
        scene, w_old, f_orph,
        height_pattern_first=hr3, normal_pattern_first=nr3, caustics_pattern_first=cr3,
        start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.0,
        projection_mode="SHADER_PROJECTION", splice_into_existing_material=True,
        apply_h3_cycles_preset=False,
    )
    # Delete old water object directly without calling reconcile_orphaned_rigs()!
    bpy.data.objects.remove(w_old, do_unlink=True)
    w_new = make_plane("WaterNewTakeover", size=4.0, loc=(0, 0, 0.0))
    res_takeover = sn.apply_water_caustic_rig(
        scene, w_new, f_orph,
        height_pattern_first=hr3, normal_pattern_first=nr3, caustics_pattern_first=cr3,
        start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.0,
        projection_mode="SHADER_PROJECTION", splice_into_existing_material=True,
        apply_h3_cycles_preset=False,
    )
    assert res_takeover["spliced_materials_count"] == 1
    assert f_orph.active_material is not m_orph
    assert any(n.get("hoy_water_caustic_splice") for n in f_orph.active_material.node_tree.nodes)
    assert not any(n.get("hoy_water_caustic_splice") for n in m_orph.node_tree.nodes)
    own.detach_rig(w_new, scene=scene)
    results["r3_deleted_water_no_referror_ok"] = True

    # 8d. Fail a 2nd apply after a good 1st apply -> floor, props, and Light Linking remain intact!
    scene = reset_scene()
    w_def = make_plane("WaterDef", size=4.0, loc=(0, 0, 0.0))
    f_def = make_plane("FloorDef", size=4.0, loc=(0, 0, -1.5))
    dry_def = make_cube("DryDef", size=0.4, loc=(6.0, 0.0, 1.0))
    col_def = bpy.data.collections.new("DefProps")
    scene.collection.children.link(col_def)
    p_def = make_cube("PropDef", size=0.4, loc=(0.0, 0.0, -0.8), col=col_def)
    m_def = bpy.data.materials.new("M_Def_Shared")
    sn._ensure_node_tree(m_def)
    f_def.data.materials.append(m_def)
    p_def.data.materials.append(m_def)
    dry_def.data.materials.append(m_def)
    s_def_d = bpy.data.lights.new("SunDef", type="SUN")
    s_def_d.energy = 3.0
    sun_def = bpy.data.objects.new("SunDef", s_def_d)
    sun_def.rotation_euler = (math.radians(35.0), 0.0, math.radians(15.0))
    scene.collection.objects.link(sun_def)
    res_good1 = sn.apply_water_caustic_rig(
        scene, w_def, f_def,
        height_pattern_first=hr3, normal_pattern_first=nr3, caustics_pattern_first=cr3,
        start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.5,
        sun_obj=sun_def, projection_mode="GOBO_PLUS_ABSORPTION",
        splice_into_existing_material=True, receiver_collection=col_def,
        apply_h3_cycles_preset=False,
    )
    f_mat_1 = f_def.active_material
    p_mat_1 = p_def.active_material
    gobo_1 = res_good1["gobo_obj"]
    sun_ll_1 = sun_def.light_linking.receiver_collection
    gobo_ll_1 = gobo_1.light_linking.receiver_collection
    assert sun_ll_1 is not None and gobo_ll_1 is not None and f_def in list(gobo_ll_1.objects)
    # Fail 2nd apply inside apply_receiver_splices (after Phase 2 retirement!)
    orig_apply_recv = cs.apply_receiver_splices
    def _boom_apply_recv(*a, **kw):
        raise RuntimeError("injected 2nd apply receiver splice failure")
    cs.apply_receiver_splices = _boom_apply_recv
    try:
        second_failed = False
        try:
            sn.apply_water_caustic_rig(
                scene, w_def, f_def,
                height_pattern_first=hr3, normal_pattern_first=nr3, caustics_pattern_first=cr3,
                start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.5,
                sun_obj=sun_def, projection_mode="SHADER_PROJECTION",
                splice_into_existing_material=True, receiver_collection=col_def,
                apply_h3_cycles_preset=False,
            )
        except RuntimeError:
            second_failed = True
        assert second_failed
    finally:
        cs.apply_receiver_splices = orig_apply_recv
    assert f_def.active_material is f_mat_1, "2nd apply rollback lost 1st rig floor material!"
    assert p_def.active_material is p_mat_1, "2nd apply rollback lost 1st rig prop material!"
    assert any(n.get("hoy_water_caustic_splice") for n in f_mat_1.node_tree.nodes), "Floor splice lost on rollback!"
    assert any(n.get("hoy_water_caustic_splice") for n in p_mat_1.node_tree.nodes), "Prop splice lost on rollback!"
    assert sun_def.light_linking.receiver_collection is sun_ll_1, "Sun LL lost on rollback!"
    assert gobo_1.light_linking.receiver_collection is gobo_ll_1 and f_def in list(gobo_ll_1.objects), \
        "Gobo LL lost on rollback!"
    own.detach_rig(w_def, scene=scene)
    results["r3_deferred_cleanup_rollback_ok"] = True

    # 8e. Shared-mesh water_obj rollback -> zero leaked HoY_WaterMat_*!
    scene = reset_scene()
    w_sh1 = make_plane("WaterShared1", size=4.0, loc=(0, 0, 0.0))
    orig_w_sh_mat = bpy.data.materials.new("M_OrigSharedWater")
    sn._ensure_node_tree(orig_w_sh_mat)
    w_sh1.data.materials.append(orig_w_sh_mat)
    w_sh2 = bpy.data.objects.new("WaterShared2", w_sh1.data)
    scene.collection.objects.link(w_sh2)
    assert w_sh1.data.users == 2
    orig_ensure_sub = sn._ensure_water_subsurf
    def _boom_sub(*a, **kw):
        raise RuntimeError("injected subsurf failure for shared-mesh rollback")
    sn._ensure_water_subsurf = _boom_sub
    try:
        sh_failed = False
        try:
            sn.apply_water_caustic_rig(
                scene, w_sh1, None,
                height_pattern_first=hr3, normal_pattern_first=nr3, caustics_pattern_first=cr3,
                start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.0,
                projection_mode="SHADER_PROJECTION", apply_h3_cycles_preset=False,
            )
        except RuntimeError:
            sh_failed = True
        assert sh_failed
    finally:
        sn._ensure_water_subsurf = orig_ensure_sub
    leaked_wm = [m.name for m in bpy.data.materials if m.name.startswith("HoY_WaterMat_")]
    assert not leaked_wm, f"Shared-mesh rollback leaked HoY_WaterMat_*: {leaked_wm}"
    assert w_sh1.material_slots[0].link == "DATA" and w_sh1.material_slots[0].material is orig_w_sh_mat
    assert w_sh2.material_slots[0].material is orig_w_sh_mat
    results["r3_shared_mesh_rollback_zero_leaks_ok"] = True

    # 8f. Late gobo rebuild failure after persist_gobo_build_descriptor -> hoy_water_gobo_sun_dir
    #     rolls back, retry succeeds, and receiver collection membership restored!
    scene = reset_scene()
    w_gl = make_plane("WaterGoboLate", size=4.0, loc=(0, 0, 0.0))
    f_gl = make_plane("FloorGoboLate", size=4.0, loc=(0, 0, -1.5))
    s_gl_d = bpy.data.lights.new("SunGL", type="SUN")
    s_gl_d.energy = 3.0
    sun_gl = bpy.data.objects.new("SunGL", s_gl_d)
    sun_gl.rotation_euler = (math.radians(30.0), 0.0, math.radians(10.0))
    scene.collection.objects.link(sun_gl)
    r_gl = sn.apply_water_caustic_rig(
        scene, w_gl, f_gl,
        height_pattern_first=hr3, normal_pattern_first=nr3, caustics_pattern_first=cr3,
        start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.5,
        sun_obj=sun_gl, projection_mode="GOBO_PLUS_ABSORPTION",
        apply_h3_cycles_preset=False,
    )
    gb_gl = r_gl["gobo_obj"]
    orig_sd_gl = list(gb_gl[ls.KEY_GOBO_SUN_DIR])
    orig_rc_gl = gb_gl.light_linking.receiver_collection
    orig_rc_members = list(orig_rc_gl.objects)
    assert f_gl in orig_rc_members
    orig_attach = sn.ll_mod.attach_gobo_floor_inclusion
    def _boom_attach(g_obj, f_obj, rid):
        # Simulate member unlink before failure to verify membership rollback!
        rc = g_obj.light_linking.receiver_collection
        if rc is not None:
            for ob in list(rc.objects):
                rc.objects.unlink(ob)
        raise RuntimeError("injected late gobo LL failure")
    sn.ll_mod.attach_gobo_floor_inclusion = _boom_attach
    try:
        gl_failed = False
        try:
            sn.build_or_update_gobo_light(
                scene, w_gl, f_gl, r_gl["rig_id"],
                caustics_img=bpy.data.images[f"{sn._MANAGED_IMG_PREFIX}caustics_{r_gl['rig_id'][:8]}"],
                cx=0.0, cy=0.0, z_water=0.0, domain_size_m=4.0, depth_m=1.5, dx_m=0.25,
                mode="periodic", sun_obj=sun_gl,
                sun_dir_unit=Vector((-0.5, 0.3, -0.81)).normalized(),
                gobo_sun_energy=3.0, gobo_spread_deg=0.5, gobo_auto_sharpness=True,
                start_frame=1, num_frames=2, is_loop=True, caustic_strength=1.0,
            )
        except RuntimeError:
            gl_failed = True
        assert gl_failed
    finally:
        sn.ll_mod.attach_gobo_floor_inclusion = orig_attach
    rolled_sd = list(gb_gl[ls.KEY_GOBO_SUN_DIR])
    assert all(abs(a - b) < 1e-5 for a, b in zip(rolled_sd, orig_sd_gl)), \
        f"hoy_water_gobo_sun_dir did NOT roll back! got={rolled_sd}, expected={orig_sd_gl}"
    assert gb_gl.light_linking.receiver_collection is orig_rc_gl
    assert list(orig_rc_gl.objects) == orig_rc_members, \
        f"Receiver collection members not restored! got={list(orig_rc_gl.objects)}"
    # Retry succeeds and updates sun direction cleanly
    new_sd_retry = Vector((-0.5, 0.3, -0.81)).normalized()
    sn.sync_caustic_lighting_controls(scene, preset="DAY", water_obj=w_gl, sun_dir=tuple(new_sd_retry))
    assert all(abs(a - b) < 1e-4 for a, b in zip(list(gb_gl[ls.KEY_GOBO_SUN_DIR]), list(new_sd_retry)))
    own.detach_rig(w_gl, scene=scene)
    results["r3_gobo_late_rollback_and_retry_ok"] = True

    # 8g. Switching to a different sun with SAME angle and energy 3.0 -> 9.0 updates gobo energy!
    scene = reset_scene()
    w_se = make_plane("WaterSunE", size=4.0, loc=(0, 0, 0.0))
    f_se = make_plane("FloorSunE", size=4.0, loc=(0, 0, -1.5))
    sd_a = bpy.data.lights.new("SunE_A", type="SUN")
    sd_a.energy = 3.0
    sun_a = bpy.data.objects.new("SunE_A", sd_a)
    sun_a.rotation_euler = (math.radians(35.0), 0.0, math.radians(20.0))
    scene.collection.objects.link(sun_a)
    sd_b = bpy.data.lights.new("SunE_B", type="SUN")
    sd_b.energy = 9.0
    sun_b = bpy.data.objects.new("SunE_B", sd_b)
    sun_b.rotation_euler = (math.radians(35.0), 0.0, math.radians(20.0))
    scene.collection.objects.link(sun_b)
    r_se = sn.apply_water_caustic_rig(
        scene, w_se, f_se,
        height_pattern_first=hr3, normal_pattern_first=nr3, caustics_pattern_first=cr3,
        start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.5,
        sun_obj=sun_a, projection_mode="GOBO_PLUS_ABSORPTION",
        apply_h3_cycles_preset=False,
    )
    gb_se = r_se["gobo_obj"]
    e_before = float(gb_se.data.energy)
    sn.sync_caustic_lighting_controls(scene, preset="DAY", water_obj=w_se, sun_obj=sun_b, camera_max_peak=-2.0)
    e_after = float(gb_se.data.energy)
    assert abs(e_after / max(e_before, 1e-6) - 3.0) < 1e-3, \
        f"Switching sun energy 3.0->9.0 at same angle did not triple gobo energy: {e_before} -> {e_after}"
    desc_se = json.loads(str(gb_se[ls.KEY_GOBO_BUILD_DESC]))
    assert desc_se["caustic_camera_max_peak"] == 0.0, "Negative camera_max_peak was not clamped to 0.0!"
    results["r3_sun_switch_same_angle_energy_ok"] = True

    # 8h. Missing gobo image on sun direction change increments failed_rebuilds (NOT updated_rigs)!
    g_nt_se = gb_se.data.node_tree
    tex1_se = g_nt_se.nodes.get("HoY_GoboCausticsSeq1")
    tex1_se.image = None
    res_miss = sn.sync_caustic_lighting_controls(
        scene, preset="DAY", water_obj=w_se, sun_dir=(-0.55, 0.25, -0.79)
    )
    assert res_miss["updated_rigs"] == 0, f"Missing gobo image counted in updated_rigs: {res_miss}"
    assert len(res_miss["failed_rebuilds"]) == 1, f"Missing gobo image not in failed_rebuilds: {res_miss}"
    own.detach_rig(w_se, scene=scene)
    results["r3_missing_gobo_img_failed_rebuilds_ok"] = True

    # 8i. Default SHADER_PROJECTION floor (caustic_contrast=1.0) syncs contrast=1.75!
    scene = reset_scene()
    w_ct = make_plane("WaterCT", size=4.0, loc=(0, 0, 0.0))
    f_ct = make_plane("FloorCT", size=4.0, loc=(0, 0, -1.0))
    r_ct = sn.apply_water_caustic_rig(
        scene, w_ct, f_ct,
        height_pattern_first=hr3, normal_pattern_first=nr3, caustics_pattern_first=cr3,
        start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.0,
        projection_mode="SHADER_PROJECTION", caustic_contrast=1.0,
        apply_h3_cycles_preset=False,
    )
    fm_ct = r_ct["floor_mat"]
    assert fm_ct.node_tree.nodes.get(sn.NODE_CAUSTIC_CONTRAST) is not None, \
        "Default floor (caustic_contrast=1.0) is missing HoY_Caustic_Contrast node!"
    sn.sync_caustic_lighting_controls(scene, preset="DAY", water_obj=w_ct, contrast=1.75)
    ct_val = float(fm_ct.node_tree.nodes[sn.NODE_CAUSTIC_CONTRAST].outputs[0].default_value)
    assert abs(ct_val - 1.75) < 1e-5, f"Expected contrast 1.75, got {ct_val}"
    own.detach_rig(w_ct, scene=scene)
    results["r3_default_floor_contrast_sync_ok"] = True

    # 8j. Downstream geometry-removal modifier does NOT hide an upstream 100x100 m over-budget spray mesh!
    scene = reset_scene()
    w_ds = make_plane("WaterDownstream", size=100.0, loc=(0, 0, 0.0))
    fm_img_ds = sn.load_or_refresh_exr_sequence("test_foam_ds", fr3, start_frame=1, num_frames=2, is_loop=True, kind="foam")
    # Build spray on a temporary small plane then replace mesh with 100x100 m? Or add a downstream geometry-deleting GN mod!
    # Start with a 2x2 m mesh to attach the spray modifier legally:
    w_ds_small = make_plane("WaterDS_Small", size=2.0, loc=(0, 0, 0.0))
    sp_ds = gn.build_gn_spray_rig(w_ds_small, foam_img=fm_img_ds, cx=0.0, cy=0.0, domain_size_m=4.0, spray_density=2400.0)
    # Replace mesh with 100x100 m (10,000 m^2 * 2400 / 24 = 1,000,000 > 500,000!)
    w_ds_small.data = w_ds.data
    # Add a downstream GN modifier AFTER spray that deletes ALL geometry!
    del_ng = bpy.data.node_groups.new("DownstreamDeleteAll", "GeometryNodeTree")
    del_ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    del_ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    d_in = del_ng.nodes.new("NodeGroupInput")
    d_out = del_ng.nodes.new("NodeGroupOutput")
    d_del = del_ng.nodes.new("GeometryNodeDeleteGeometry")
    d_del.inputs["Selection"].default_value = True
    del_ng.links.new(d_in.outputs["Geometry"], d_del.inputs["Geometry"])
    del_ng.links.new(d_del.outputs["Geometry"], d_out.inputs["Geometry"])
    ds_mod = w_ds_small.modifiers.new("DeleteAllAfterSpray", type="NODES")
    ds_mod.node_group = del_ng
    # Downstream modifier sits AFTER spray modifier: budget check MUST still refuse!
    ds_refused = False
    try:
        gn.validate_spray_refresh_budget(w_ds_small, sp_ds, cx=0.0, cy=0.0)
    except ValueError as exc:
        ds_refused = "budget exceeded" in str(exc).lower()
    assert ds_refused, "Downstream geometry-removal modifier masked upstream 100x100m spray budget!"
    # Standalone validate_spray_budget with explicit spray_density also catches it!
    sa_refused = False
    try:
        gn.validate_spray_budget(w_ds_small, cx=0.0, cy=0.0, spray_density=2400.0, exclude_mod=sp_ds)
    except ValueError as exc:
        sa_refused = "budget exceeded" in str(exc).lower()
    assert sa_refused, "Standalone validate_spray_budget failed to catch upstream 100x100m spray budget!"
    # Also verify render-enabled-only upstream Array is caught conservatively!
    w_rnd = make_plane("WaterRenderArray", size=20.0, loc=(0, 0, 0.0))
    arr_rnd = w_rnd.modifiers.new("RenderOnlyArray", type="ARRAY")
    arr_rnd.count = 20
    arr_rnd.show_viewport = False
    arr_rnd.show_render = True
    rnd_refused = False
    try:
        gn.validate_spray_budget(w_rnd, cx=0.0, cy=0.0, spray_density=2400.0)
    except ValueError as exc:
        rnd_refused = "budget exceeded" in str(exc).lower()
    assert rnd_refused, "Render-only upstream Array was not caught conservatively!"
    results["r3_spray_prefix_and_render_flags_ok"] = True

    # === 9. Round 4 surgical regression tests ===

    # 9a. replace -> splice -> replace on unlinked red floor (0.9, 0.1, 0.05) keeps (0.9, 0.1, 0.05).
    scene = reset_scene()
    w_r4a = make_plane("WaterR4A", size=4.0, loc=(0, 0, 0.0))
    f_r4a = make_plane("FloorR4A", size=4.0, loc=(0, 0, -1.5))
    red_mat = bpy.data.materials.new("RedFloorR4A")
    red_nt = sn._ensure_node_tree(red_mat)
    red_bsdf = next(n for n in red_nt.nodes if n.type == "BSDF_PRINCIPLED")
    red_bsdf.inputs["Base Color"].default_value = (0.9, 0.1, 0.05, 1.0)
    f_r4a.data.materials.append(red_mat)
    sun_r4a_d = bpy.data.lights.new("SunR4A", type="SUN")
    sun_r4a_d.energy = 3.0
    sun_r4a = bpy.data.objects.new("SunR4A", sun_r4a_d)
    sun_r4a.rotation_euler = (math.radians(30.0), 0.0, 0.0)
    scene.collection.objects.link(sun_r4a)
    # 1) replace
    sn.apply_water_caustic_rig(
        scene, w_r4a, f_r4a,
        height_pattern_first=hr3, normal_pattern_first=nr3, caustics_pattern_first=cr3,
        start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.5,
        sun_obj=sun_r4a, projection_mode="SHADER_PROJECTION",
        splice_into_existing_material=False, apply_h3_cycles_preset=False,
    )
    # 2) splice
    sn.apply_water_caustic_rig(
        scene, w_r4a, f_r4a,
        height_pattern_first=hr3, normal_pattern_first=nr3, caustics_pattern_first=cr3,
        start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.5,
        sun_obj=sun_r4a, projection_mode="SHADER_PROJECTION",
        splice_into_existing_material=True, apply_h3_cycles_preset=False,
    )
    assert any(bool(n.get("hoy_water_caustic_splice")) for n in red_mat.node_tree.nodes)
    # 3) replace again (while red_mat is still spliced during Phase 1!)
    r_r4a_3 = sn.apply_water_caustic_rig(
        scene, w_r4a, f_r4a,
        height_pattern_first=hr3, normal_pattern_first=nr3, caustics_pattern_first=cr3,
        start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.5,
        sun_obj=sun_r4a, projection_mode="SHADER_PROJECTION",
        splice_into_existing_material=False, apply_h3_cycles_preset=False,
    )
    fm_r4a = r_r4a_3["floor_mat"]
    rgb_nodes_r4a = [n for n in fm_r4a.node_tree.nodes if n.type == "RGB"]
    assert rgb_nodes_r4a, "Expected ShaderNodeRGB for floor base color in HoY_FloorMat_*"
    bc_r4a = tuple(float(v) for v in rgb_nodes_r4a[0].outputs[0].default_value[:3])
    assert abs(bc_r4a[0] - 0.9) < 1e-3 and abs(bc_r4a[1] - 0.1) < 1e-3 and abs(bc_r4a[2] - 0.05) < 1e-3, \
        f"Unlinked red floor color lost across replace->splice->replace: {bc_r4a}"
    own.detach_rig(w_r4a, scene=scene)
    results["r4_replace_splice_replace_color_ok"] = True

    # 9b. Fail apply leaving replace mode (GOBO_PLUS_ABSORPTION -> SHADER_PROJECTION splice)
    # keeps HoY_FloorMat_* + sun exclusion intact.
    scene = reset_scene()
    w_r4b = make_plane("WaterR4B", size=4.0, loc=(0, 0, 0.0))
    f_r4b = make_plane("FloorR4B", size=4.0, loc=(0, 0, -1.5))
    fb_mat = bpy.data.materials.new("FloorOrigR4B")
    sn._ensure_node_tree(fb_mat)
    f_r4b.data.materials.append(fb_mat)
    sun_r4b_d = bpy.data.lights.new("SunR4B", type="SUN")
    sun_r4b_d.energy = 3.0
    sun_r4b = bpy.data.objects.new("SunR4B", sun_r4b_d)
    sun_r4b.rotation_euler = (math.radians(30.0), 0.0, 0.0)
    scene.collection.objects.link(sun_r4b)
    r_r4b = sn.apply_water_caustic_rig(
        scene, w_r4b, f_r4b,
        height_pattern_first=hr3, normal_pattern_first=nr3, caustics_pattern_first=cr3,
        start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.5,
        sun_obj=sun_r4b, projection_mode="GOBO_PLUS_ABSORPTION",
        splice_into_existing_material=False, apply_h3_cycles_preset=False,
    )
    orig_fm_r4b = r_r4b["floor_mat"]
    assert orig_fm_r4b is not None and f_r4b.material_slots[0].material is orig_fm_r4b
    assert sun_r4b.light_linking.receiver_collection is not None
    orig_apply_sp = cs.apply_receiver_splices
    def _boom_splice(*args, **kwargs):
        raise RuntimeError("injected Phase 2.5 splice failure")
    cs.apply_receiver_splices = _boom_splice
    r4b_failed = False
    try:
        try:
            sn.apply_water_caustic_rig(
                scene, w_r4b, f_r4b,
                height_pattern_first=hr3, normal_pattern_first=nr3, caustics_pattern_first=cr3,
                start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.5,
                sun_obj=sun_r4b, projection_mode="SHADER_PROJECTION",
                splice_into_existing_material=True, apply_h3_cycles_preset=False,
            )
        except RuntimeError:
            r4b_failed = True
    finally:
        cs.apply_receiver_splices = orig_apply_sp
    assert r4b_failed
    assert own._is_valid_datablock(orig_fm_r4b), "HoY_FloorMat_* was prematurely deleted on rollback!"
    assert f_r4b.material_slots[0].material is orig_fm_r4b, "Floor material slot was not restored to HoY_FloorMat_*!"
    assert f_r4b.get(own.KEY_FLOOR_SUN_OBJ) is sun_r4b, "Floor sun LL pointer lost on rollback!"
    sun_rc_b = sun_r4b.light_linking.receiver_collection
    assert sun_rc_b is not None
    f_idx_b = next(i for i, o in enumerate(sun_rc_b.objects) if o is f_r4b)
    assert str(sun_rc_b.collection_objects[f_idx_b].light_linking.link_state) == "EXCLUDE", \
        "Sun Light Linking exclusion was prematurely released on rollback!"
    own.detach_rig(w_r4b, scene=scene)
    results["r4_fail_leave_replace_keeps_floor_and_sun_ok"] = True

    # 9c. Late Phase 3 failure (reassign_rig_sun raises) on first apply leaves zero splices,
    # isolated copies, or HoY_CausticSplice_* node groups.
    scene = reset_scene()
    w_r4c = make_plane("WaterR4C", size=4.0, loc=(0, 0, 0.0))
    f_r4c = make_plane("FloorR4C", size=4.0, loc=(0, 0, -1.5))
    ext_r4c = make_plane("OutsideR4C", size=2.0, loc=(10, 0, -1.5))
    shared_r4c = bpy.data.materials.new("SharedR4C")
    sn._ensure_node_tree(shared_r4c)
    f_r4c.data.materials.append(shared_r4c)
    ext_r4c.data.materials.append(shared_r4c)
    in_place_r4c = bpy.data.materials.new("ExplicitR4C")
    sn._ensure_node_tree(in_place_r4c)
    sun_r4c_d = bpy.data.lights.new("SunR4C", type="SUN")
    sun_r4c_d.energy = 3.0
    sun_r4c = bpy.data.objects.new("SunR4C", sun_r4c_d)
    sun_r4c.rotation_euler = (math.radians(30.0), 0.0, 0.0)
    scene.collection.objects.link(sun_r4c)
    orig_reassign = ls.reassign_rig_sun
    def _boom_reassign(*args, **kwargs):
        raise RuntimeError("injected Phase 3 reassign failure")
    ls.reassign_rig_sun = _boom_reassign
    r4c_failed = False
    try:
        try:
            sn.apply_water_caustic_rig(
                scene, w_r4c, f_r4c,
                height_pattern_first=hr3, normal_pattern_first=nr3, caustics_pattern_first=cr3,
                start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.5,
                sun_obj=sun_r4c, projection_mode="GOBO_PLUS_ABSORPTION",
                splice_into_existing_material=True, target_materials=[in_place_r4c],
                apply_h3_cycles_preset=False,
            )
        except RuntimeError:
            r4c_failed = True
    finally:
        ls.reassign_rig_sun = orig_reassign
    assert r4c_failed
    assert not any(bool(n.get("hoy_water_caustic_splice")) for n in in_place_r4c.node_tree.nodes), \
        "In-place splice node survived Phase 3 failure on first apply!"
    assert not any(bool(n.get("hoy_water_caustic_splice")) for n in shared_r4c.node_tree.nodes), \
        "Shared material splice node survived Phase 3 failure!"
    assert f_r4c.material_slots[0].material is shared_r4c and f_r4c.material_slots[0].link == "DATA", \
        "Floor isolated copy was not rolled back on Phase 3 failure!"
    assert own.KEY_RECV_SLOT_COUNT not in f_r4c, "Floor recv slot metadata leaked after Phase 3 failure!"
    assert not [m for m in bpy.data.materials if bool(m.get(own.KEY_MAT_ISOLATED_COPY))], \
        "Isolated copy material leaked after Phase 3 failure!"
    assert not [
        ng for ng in bpy.data.node_groups
        if bool(ng.get("hoy_water_managed_ng")) and ng.get("hoy_water_group_kind") == "caustic_splice"
    ], "HoY_CausticSplice_* node group leaked after Phase 3 failure!"
    results["r4_phase3_fail_first_apply_clean_ok"] = True

    # 9d. Multi-slot shared DATA mesh rollback preserves untouched slot 1 on other mesh user.
    scene = reset_scene()
    w_r4d = make_plane("WaterR4D", size=4.0, loc=(0, 0, 0.0))
    f_r4d_a = make_plane("FloorR4D_A", size=4.0, loc=(0, 0, -1.5))
    f_r4d_b = bpy.data.objects.new("FloorR4D_B", f_r4d_a.data)
    f_r4d_b.location = (6, 0, -1.5)
    scene.collection.objects.link(f_r4d_b)
    mat_s0 = bpy.data.materials.new("SharedSlot0")
    mat_s1 = bpy.data.materials.new("SharedSlot1")
    sn._ensure_node_tree(mat_s0)
    sn._ensure_node_tree(mat_s1)
    f_r4d_a.data.materials.append(mat_s0)
    f_r4d_a.data.materials.append(mat_s1)
    f_r4d_a.active_material_index = 0
    assert f_r4d_a.data.users == 2
    orig_reassign = ls.reassign_rig_sun
    def _boom_r4d(*args, **kwargs):
        raise RuntimeError("injected rollback trigger")
    ls.reassign_rig_sun = _boom_r4d
    r4d_failed = False
    try:
        try:
            sn.apply_water_caustic_rig(
                scene, w_r4d, f_r4d_a,
                height_pattern_first=hr3, normal_pattern_first=nr3, caustics_pattern_first=cr3,
                start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.5,
                projection_mode="SHADER_PROJECTION",
                splice_into_existing_material=False, apply_h3_cycles_preset=False,
            )
        except RuntimeError:
            r4d_failed = True
    finally:
        ls.reassign_rig_sun = orig_reassign
    # Also trigger failure via GOBO_PLUS_ABSORPTION with a sun so reassign_rig_sun definitely fires.
    if not r4d_failed:
        sun_r4d_d = bpy.data.lights.new("SunR4D", type="SUN")
        sun_r4d = bpy.data.objects.new("SunR4D", sun_r4d_d)
        sun_r4d.rotation_euler = (math.radians(30.0), 0.0, 0.0)
        scene.collection.objects.link(sun_r4d)
        ls.reassign_rig_sun = _boom_r4d
        try:
            try:
                sn.apply_water_caustic_rig(
                    scene, w_r4d, f_r4d_a,
                    height_pattern_first=hr3, normal_pattern_first=nr3, caustics_pattern_first=cr3,
                    start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.5,
                    sun_obj=sun_r4d, projection_mode="GOBO_PLUS_ABSORPTION",
                    splice_into_existing_material=False, apply_h3_cycles_preset=False,
                )
            except RuntimeError:
                r4d_failed = True
        finally:
            ls.reassign_rig_sun = orig_reassign
    assert r4d_failed
    assert f_r4d_a.data.materials[0] is mat_s0, "Shared DATA slot 0 was cleared during rollback!"
    assert f_r4d_a.data.materials[1] is mat_s1, "Shared DATA slot 1 was cleared during rollback!"
    assert f_r4d_b.material_slots[0].material is mat_s0, "Other mesh user slot 0 lost!"
    assert f_r4d_b.material_slots[1].material is mat_s1, "Other mesh user slot 1 lost!"
    results["r4_shared_data_multislot_rollback_ok"] = True

    # 9e. Missing-UID disabled spray + downstream 20x Array refuses 800,000 > 500,000.
    scene = reset_scene()
    w_r4e = make_plane("WaterR4E", size=20.0, loc=(0, 0, 0.0))  # 400 m^2
    fm_img_r4e = sn.load_or_refresh_exr_sequence("test_foam_r4e", fr3, start_frame=1, num_frames=2, is_loop=True, kind="foam")
    sp_r4e = gn.build_gn_spray_rig(w_r4e, foam_img=fm_img_r4e, cx=0.0, cy=0.0, domain_size_m=40.0, spray_density=2400.0)
    sp_r4e.show_viewport = False
    sp_r4e.show_render = False
    arr_r4e = w_r4e.modifiers.new("ArrayAfterSpray", type="ARRAY")
    arr_r4e.count = 20  # 400 * 20 = 8000 m^2 -> 8000 * 2400 / 24 = 800,000 > 500,000!
    r4e_refused = False
    try:
        gn.validate_spray_budget(w_r4e, cx=0.0, cy=0.0, spray_density=2400.0, exclude_mod=None)
    except ValueError as exc:
        r4e_refused = "budget exceeded" in str(exc).lower()
    assert r4e_refused, "Missing-UID disabled spray with downstream 20x Array was NOT refused!"
    results["r4_spray_missing_uid_array_refused_ok"] = True

    # 9f. NIGHT sun switch (3.0 -> 9.0) -> DAY gets ~286.45 energy; failed gobo rebuild leaves
    # shader controls unchanged (0.75, not 0.25); failed reassign_rig_sun after old release restores old sun linking.
    scene = reset_scene()
    w_r4f = make_plane("WaterR4F", size=4.0, loc=(0, 0, 0.0))
    f_r4f = make_plane("FloorR4F", size=4.0, loc=(0, 0, -1.5))
    sun_3_d = bpy.data.lights.new("SunR4F_3", type="SUN")
    sun_3_d.energy = 3.0
    sun_3 = bpy.data.objects.new("SunR4F_3", sun_3_d)
    sun_3.rotation_euler = (math.radians(35.0), 0.0, math.radians(20.0))
    scene.collection.objects.link(sun_3)
    sun_9_d = bpy.data.lights.new("SunR4F_9", type="SUN")
    sun_9_d.energy = 9.0
    sun_9 = bpy.data.objects.new("SunR4F_9", sun_9_d)
    sun_9.rotation_euler = (math.radians(35.0), 0.0, math.radians(20.0))
    scene.collection.objects.link(sun_9)
    r_r4f = sn.apply_water_caustic_rig(
        scene, w_r4f, f_r4f,
        height_pattern_first=hr3, normal_pattern_first=nr3, caustics_pattern_first=cr3,
        start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.5,
        sun_obj=sun_3, projection_mode="GOBO_PLUS_ABSORPTION",
        apply_h3_cycles_preset=False,
    )
    gb_r4f = r_r4f["gobo_obj"]
    e_r4f_3 = float(gb_r4f.data.energy)
    # Switch sun 3.0 -> 9.0 during NIGHT, then transition to DAY.
    sn.sync_caustic_lighting_controls(scene, preset="NIGHT", water_obj=w_r4f, sun_obj=sun_9)
    assert float(gb_r4f.data.energy) == 0.0
    assert bool(gb_r4f.get(ls.KEY_GOBO_PENDING_REBUILD, False))
    sn.sync_caustic_lighting_controls(scene, preset="DAY", water_obj=w_r4f, sun_obj=sun_9)
    e_r4f_9 = float(gb_r4f.data.energy)
    assert abs(e_r4f_9 / max(e_r4f_3, 1e-6) - 3.0) < 1e-3, f"NIGHT sun switch energy mismatch: {e_r4f_3} -> {e_r4f_9}"
    assert abs(e_r4f_9 - 286.45) < 5.0, f"Expected ~286.45 energy for 9.0 sun, got {e_r4f_9}"
    assert ls.KEY_GOBO_PENDING_REBUILD not in gb_r4f

    # Failed gobo rebuild leaves shader controls unchanged (0.75, not 0.25) AND updated_rigs == 0.
    sp_ng_r4f = bpy.data.node_groups.new("HoY_TestCtrlSplice", "ShaderNodeTree")
    sp_ng_r4f["hoy_water_managed_ng"] = True
    sp_ng_r4f["hoy_water_group_kind"] = "caustic_splice"
    sp_ng_r4f[own.KEY_WATER_RIG_ID] = r_r4f["rig_id"]
    sp_ng_r4f["hoy_water_owner_obj"] = w_r4f
    sp_ng_r4f["hoy_water_shader_projection_enabled"] = True
    cs_ctrl = sp_ng_r4f.nodes.new("ShaderNodeValue")
    cs_ctrl.name = sn.NODE_WATER_CAUSTIC_STRENGTH
    cs_ctrl.outputs[0].default_value = 0.75
    tex1_r4f = gb_r4f.data.node_tree.nodes.get("HoY_GoboCausticsSeq1")
    saved_img_r4f = tex1_r4f.image
    tex1_r4f.image = None
    res_fail_ctrl = sn.sync_caustic_lighting_controls(
        scene, preset="DAY", water_obj=w_r4f, sun_dir=(-0.55, 0.25, -0.79), day_strength=0.25
    )
    assert res_fail_ctrl["updated_rigs"] == 0, f"Failed rebuild counted updated_rigs: {res_fail_ctrl}"
    assert abs(float(cs_ctrl.outputs[0].default_value) - 0.75) < 1e-6, \
        f"Shader control mutated on failed gobo rebuild: {cs_ctrl.outputs[0].default_value}"
    tex1_r4f.image = saved_img_r4f
    bpy.data.node_groups.remove(sp_ng_r4f)

    # Failed reassign_rig_sun after old sun release restores old sun Light Linking completely.
    sun_9_rc_before = sun_9.light_linking.receiver_collection
    assert sun_9_rc_before is not None
    orig_attach_sun = ls.own_mod.ll_mod.attach_sun_floor_exclusion
    def _boom_attach_sun(*args, **kwargs):
        raise RuntimeError("injected attach_sun_floor_exclusion failure")
    ls.own_mod.ll_mod.attach_sun_floor_exclusion = _boom_attach_sun
    reassign_failed = False
    try:
        try:
            ls.reassign_rig_sun(w_r4f, gb_r4f, f_r4f, r_r4f["rig_id"], sun_3, old_sun_obj=sun_9)
        except RuntimeError:
            reassign_failed = True
    finally:
        ls.own_mod.ll_mod.attach_sun_floor_exclusion = orig_attach_sun
    assert reassign_failed
    sun_9_rc_after = sun_9.light_linking.receiver_collection
    assert sun_9_rc_after is not None, "Old sun receiver_collection was cleared on failed reassign!"
    assert sun_9.get(ls.own_mod.ll_mod.KEY_SUN_MANAGED_LL_COL) is sun_9_rc_after
    f_idx_9 = next((i for i, o in enumerate(sun_9_rc_after.objects) if o is f_r4f), None)
    assert f_idx_9 is not None, "Old sun lost floor object entry on failed reassign!"
    assert str(sun_9_rc_after.collection_objects[f_idx_9].light_linking.link_state) == "EXCLUDE"
    assert f_r4f.get(own.KEY_FLOOR_SUN_OBJ) is sun_9
    assert gb_r4f.get(own.KEY_GOBO_SUN_OBJ) is sun_9
    assert w_r4f.get(own.KEY_WATER_SUN_OBJ) is sun_9
    own.detach_rig(w_r4f, scene=scene)
    results["r4_night_sun_switch_and_atomic_sync_ok"] = True

    # 9g. Replacement-to-replacement slot switch uses consistent slot (KEY_FLOOR_ORIG_SLOT_IDX)
    # for extraction & binding even when active_material_index changes. Also check empty-slot guard.
    scene = reset_scene()
    w_r4g = make_plane("WaterR4G", size=4.0, loc=(0, 0, 0.0))
    f_r4g = make_plane("FloorR4G", size=4.0, loc=(0, 0, -1.5))
    slot0_green = bpy.data.materials.new("Slot0Green")
    s0_nt = sn._ensure_node_tree(slot0_green)
    next(n for n in s0_nt.nodes if n.type == "BSDF_PRINCIPLED").inputs["Base Color"].default_value = (0.1, 0.85, 0.2, 1.0)
    slot1_blue = bpy.data.materials.new("Slot1Blue")
    s1_nt = sn._ensure_node_tree(slot1_blue)
    next(n for n in s1_nt.nodes if n.type == "BSDF_PRINCIPLED").inputs["Base Color"].default_value = (0.05, 0.1, 0.95, 1.0)
    f_r4g.data.materials.append(slot0_green)
    f_r4g.data.materials.append(slot1_blue)
    f_r4g.active_material_index = 0
    sn.apply_water_caustic_rig(
        scene, w_r4g, f_r4g,
        height_pattern_first=hr3, normal_pattern_first=nr3, caustics_pattern_first=cr3,
        start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.5,
        projection_mode="SHADER_PROJECTION",
        splice_into_existing_material=False, apply_h3_cycles_preset=False,
    )
    # Change active_material_index to slot 1 (blue), re-apply replace -> must extract & bind slot 0 (green)!
    f_r4g.active_material_index = 1
    r_r4g_2 = sn.apply_water_caustic_rig(
        scene, w_r4g, f_r4g,
        height_pattern_first=hr3, normal_pattern_first=nr3, caustics_pattern_first=cr3,
        start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.5,
        projection_mode="SHADER_PROJECTION",
        splice_into_existing_material=False, apply_h3_cycles_preset=False,
    )
    assert f_r4g.material_slots[0].material is r_r4g_2["floor_mat"]
    assert f_r4g.material_slots[1].material is slot1_blue
    fm_r4g = r_r4g_2["floor_mat"]
    rgb_nodes_r4g = [n for n in fm_r4g.node_tree.nodes if n.type == "RGB"]
    assert rgb_nodes_r4g, "Expected ShaderNodeRGB for floor base color in HoY_FloorMat_*"
    bc_r4g = tuple(float(v) for v in rgb_nodes_r4g[0].outputs[0].default_value[:3])
    assert abs(bc_r4g[0] - 0.1) < 1e-3 and abs(bc_r4g[1] - 0.85) < 1e-3 and abs(bc_r4g[2] - 0.2) < 1e-3, \
        f"Slot mismatch on replace->replace: expected slot 0 green, got {bc_r4g}"
    own.detach_rig(w_r4g, scene=scene)

    # Empty-slot guard in _resolve_slot_original_material
    f_emp = make_plane("FloorEmptyGuard", size=4.0, loc=(0, 0, -1.5))
    w_emp = make_plane("WaterEmptyGuard", size=4.0, loc=(0, 0, 0.0))
    r_emp = sn.apply_water_caustic_rig(
        scene, w_emp, f_emp,
        height_pattern_first=hr3, normal_pattern_first=nr3, caustics_pattern_first=cr3,
        start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.5,
        projection_mode="SHADER_PROJECTION",
        splice_into_existing_material=False, apply_h3_cycles_preset=False,
    )
    assert f_emp.get(own.KEY_FLOOR_ORIG_SLOT_WAS_EMPTY) is True
    assert cs._resolve_slot_original_material(f_emp, 0, r_emp["floor_mat"], r_emp["rig_id"]) is None, \
        "_resolve_slot_original_material fell through to HoY_FloorMat_* on originally empty slot!"
    own.detach_rig(w_emp, scene=scene)
    results["r4_replace_to_replace_slot_consistency_ok"] = True

    # 9h. Explicit orphaned isolated target_materials entry rejected cleanly with ValueError (no ReferenceError).
    scene = reset_scene()
    w_r4h = make_plane("WaterR4H", size=4.0, loc=(0, 0, 0.0))
    orphan_iso = bpy.data.materials.new("OrphanIso_HoYCaustic_deadbeef")
    orphan_iso[own.KEY_MAT_MANAGED] = True
    orphan_iso[own.KEY_MAT_ISOLATED_COPY] = True
    assert orphan_iso.users == 0
    r4h_val_err = False
    try:
        sn.apply_water_caustic_rig(
            scene, w_r4h, None,
            height_pattern_first=hr3, normal_pattern_first=nr3, caustics_pattern_first=cr3,
            start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.5,
            projection_mode="SHADER_PROJECTION",
            target_materials=[orphan_iso], apply_h3_cycles_preset=False,
        )
    except ValueError as exc:
        r4h_val_err = "target_materials" in str(exc)
    assert r4h_val_err, "Explicit orphaned isolated target_materials entry did not raise ValueError!"
    results["r4_explicit_orphan_target_mat_rejected_ok"] = True

    # ------------------------------------------------------------------
    # 10. Round 5 surgical regressions:
    #     10a: Simultaneous floor A -> B + sun S1 -> S2 / S1 -> None
    #     10b: Same-sun, diff-sun, and late Phase 3 failure rollback
    #     10c: Failed NIGHT sun reassignment preserves strength (0.75) & gobo energy (3.0)
    #     10d: Originally shared zero-slot floor rollback restores isolated managed slot
    #     10e: Genuine missing-UID spray rebuild via build_gn_spray_rig refuses over-budget
    # ------------------------------------------------------------------
    ll_mod = own.ll_mod

    # 10a. Simultaneous floor A -> floor B + sun S1 -> S2 AND S1 -> None.
    for p_mode, sp_floor in (("GOBO_PLUS_ABSORPTION", False), ("GOBO_PLUS_ABSORPTION", True), ("LIGHT_GOBO", False)):
        for target_kind in ("S2", "NONE"):
            scene = reset_scene()
            w_r5a = make_plane("WaterR5A", size=4.0, loc=(0, 0, 0.0))
            f_a = make_plane("FloorR5A_A", size=4.0, loc=(0, 0, -1.5))
            f_b = make_plane("FloorR5A_B", size=4.0, loc=(0, 0, -2.0))
            mat_a = bpy.data.materials.new("MatR5A_A")
            sn._ensure_node_tree(mat_a)
            f_a.data.materials.append(mat_a)
            mat_b = bpy.data.materials.new("MatR5A_B")
            sn._ensure_node_tree(mat_b)
            f_b.data.materials.append(mat_b)
            orig_col_s1 = bpy.data.collections.new("OrigLL_S1")
            s1_d = bpy.data.lights.new("SunR5A_1", type="SUN")
            s1 = bpy.data.objects.new("SunR5A_1", s1_d)
            s1.rotation_euler = (math.radians(35.0), 0.0, math.radians(15.0))
            s1.light_linking.receiver_collection = orig_col_s1
            scene.collection.objects.link(s1)
            s2_d = bpy.data.lights.new("SunR5A_2", type="SUN")
            s2 = bpy.data.objects.new("SunR5A_2", s2_d)
            s2.rotation_euler = (math.radians(40.0), 0.0, math.radians(-20.0))
            scene.collection.objects.link(s2)

            sn.apply_water_caustic_rig(
                scene, w_r5a, f_a,
                height_pattern_first=hr3, normal_pattern_first=nr3, caustics_pattern_first=cr3,
                start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.5,
                sun_obj=s1, projection_mode=p_mode,
                splice_into_existing_material=sp_floor,
                apply_h3_cycles_preset=False,
            )
            assert ll_mod._get_obj_link_state(s1.light_linking.receiver_collection, f_a) == "EXCLUDE"
            assert f_a.get(own.KEY_FLOOR_SUN_OBJ) is s1

            new_sun = s2 if target_kind == "S2" else None
            sn.apply_water_caustic_rig(
                scene, w_r5a, f_b,
                height_pattern_first=hr3, normal_pattern_first=nr3, caustics_pattern_first=cr3,
                start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=2.0,
                sun_obj=new_sun, projection_mode=p_mode,
                splice_into_existing_material=sp_floor,
                apply_h3_cycles_preset=False,
            )
            tag = f"{p_mode}/splice={sp_floor}/{target_kind}"
            assert s1.light_linking.receiver_collection is orig_col_s1, f"[{tag}] S1 original collection not restored!"
            assert ll_mod.KEY_SUN_ORIG_LL_COL not in s1, f"[{tag}] S1 kept KEY_SUN_ORIG_LL_COL!"
            assert ll_mod.KEY_SUN_MANAGED_LL_COL not in s1, f"[{tag}] S1 kept KEY_SUN_MANAGED_LL_COL!"
            assert ll_mod._get_obj_link_state(s1.light_linking.receiver_collection, f_a) != "EXCLUDE", f"[{tag}] S1 still excludes floor A!"
            for k in own._FLOOR_LL_KEYS:
                assert k not in f_a, f"[{tag}] floor A retained stale LL key {k}!"
            if target_kind == "S2":
                assert ll_mod._get_obj_link_state(s2.light_linking.receiver_collection, f_b) == "EXCLUDE", f"[{tag}] S2 did not exclude floor B!"
            else:
                assert s2.light_linking.receiver_collection is None
            own.detach_rig(w_r5a, scene=scene)
            assert s1.light_linking.receiver_collection is orig_col_s1, f"[{tag}] S1 dirty after detach!"
            assert s2.light_linking.receiver_collection is None, f"[{tag}] S2 dirty after detach!"
            assert ll_mod.KEY_SUN_MANAGED_LL_COL not in s1 and ll_mod.KEY_SUN_MANAGED_LL_COL not in s2
            for k in own._FLOOR_LL_KEYS:
                assert k not in f_a and k not in f_b, f"[{tag}] stale floor LL key {k} after detach!"
    results["r5_simul_floor_sun_switch_ok"] = True

    # 10b. Same-sun, diff-sun, and late outer Phase 3 failure rollback keep S1 excluding floor A.
    scene = reset_scene()
    w_r5b = make_plane("WaterR5B", size=4.0, loc=(0, 0, 0.0))
    f_r5b_a = make_plane("FloorR5B_A", size=4.0, loc=(0, 0, -1.5))
    f_r5b_b = make_plane("FloorR5B_B", size=4.0, loc=(0, 0, -2.0))
    s1_b_d = bpy.data.lights.new("SunR5B_1", type="SUN")
    s1_b = bpy.data.objects.new("SunR5B_1", s1_b_d)
    s1_b.rotation_euler = (math.radians(35.0), 0.0, math.radians(10.0))
    scene.collection.objects.link(s1_b)
    s2_b_d = bpy.data.lights.new("SunR5B_2", type="SUN")
    s2_b = bpy.data.objects.new("SunR5B_2", s2_b_d)
    s2_b.rotation_euler = (math.radians(40.0), 0.0, math.radians(-10.0))
    scene.collection.objects.link(s2_b)

    sn.apply_water_caustic_rig(
        scene, w_r5b, f_r5b_a,
        height_pattern_first=hr3, normal_pattern_first=nr3, caustics_pattern_first=cr3,
        start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.5,
        sun_obj=s1_b, projection_mode="GOBO_PLUS_ABSORPTION",
        apply_h3_cycles_preset=False,
    )
    assert ll_mod._get_obj_link_state(s1_b.light_linking.receiver_collection, f_r5b_a) == "EXCLUDE"

    orig_attach_r5b = ll_mod.attach_sun_floor_exclusion
    # Same-sun failure: mutate receiver_collection before raising to prove rollback restores S1.
    def _boom_same_sun(sun_o, floor_o, rid, *, owner_obj=None):
        orig_attach_r5b(sun_o, floor_o, rid, owner_obj=owner_obj)
        ll_mod._set_obj_link_state(sun_o.light_linking.receiver_collection, f_r5b_a, "ABSENT")
        raise RuntimeError("injected same-sun post-attach failure")
    ll_mod.attach_sun_floor_exclusion = _boom_same_sun
    failed_same = False
    try:
        try:
            sn.apply_water_caustic_rig(
                scene, w_r5b, f_r5b_b,
                height_pattern_first=hr3, normal_pattern_first=nr3, caustics_pattern_first=cr3,
                start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=2.0,
                sun_obj=s1_b, projection_mode="GOBO_PLUS_ABSORPTION",
                apply_h3_cycles_preset=False,
            )
        except RuntimeError as exc:
            failed_same = "same-sun" in str(exc)
    finally:
        ll_mod.attach_sun_floor_exclusion = orig_attach_r5b
    assert failed_same
    assert ll_mod._get_obj_link_state(s1_b.light_linking.receiver_collection, f_r5b_a) == "EXCLUDE", \
        "Same-sun rollback lost S1 exclusion of floor A!"
    assert ll_mod._get_obj_link_state(s1_b.light_linking.receiver_collection, f_r5b_b) != "EXCLUDE", \
        "Same-sun rollback left floor B excluded on S1!"
    assert f_r5b_a.get(own.KEY_FLOOR_SUN_OBJ) is s1_b
    assert w_r5b.get(own.KEY_WATER_SUN_OBJ) is s1_b
    assert w_r5b.get(own.KEY_WATER_FLOOR_OBJ) is f_r5b_a

    # Diff-sun failure: release_sun_floors_batch on S1 runs first, then attach on S2 raises.
    def _boom_diff_sun(sun_o, floor_o, rid, *, owner_obj=None):
        orig_attach_r5b(sun_o, floor_o, rid, owner_obj=owner_obj)
        raise RuntimeError("injected diff-sun post-attach failure")
    ll_mod.attach_sun_floor_exclusion = _boom_diff_sun
    failed_diff = False
    try:
        try:
            sn.apply_water_caustic_rig(
                scene, w_r5b, f_r5b_b,
                height_pattern_first=hr3, normal_pattern_first=nr3, caustics_pattern_first=cr3,
                start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=2.0,
                sun_obj=s2_b, projection_mode="GOBO_PLUS_ABSORPTION",
                apply_h3_cycles_preset=False,
            )
        except RuntimeError as exc:
            failed_diff = "diff-sun" in str(exc)
    finally:
        ll_mod.attach_sun_floor_exclusion = orig_attach_r5b
    assert failed_diff
    assert ll_mod._get_obj_link_state(s1_b.light_linking.receiver_collection, f_r5b_a) == "EXCLUDE", \
        "Diff-sun rollback lost S1 exclusion of floor A!"
    assert s2_b.light_linking.receiver_collection is None, "Diff-sun rollback leaked S2 managed collection!"
    assert f_r5b_a.get(own.KEY_FLOOR_SUN_OBJ) is s1_b
    for k in own._FLOOR_LL_KEYS:
        assert k not in f_r5b_b, f"Diff-sun rollback left {k} on floor B!"
    assert w_r5b.get(own.KEY_WATER_SUN_OBJ) is s1_b
    assert w_r5b.get(own.KEY_WATER_FLOOR_OBJ) is f_r5b_a

    # Late outer Phase 3 failure AFTER reassign_rig_sun succeeded (raises during release_sun_floor_exclusion
    # on a deferred extra floor sun).
    s3_b_d = bpy.data.lights.new("SunR5B_3", type="SUN")
    s3_b = bpy.data.objects.new("SunR5B_3", s3_b_d)
    s3_b.rotation_euler = (math.radians(42.0), 0.0, math.radians(-5.0))
    scene.collection.objects.link(s3_b)
    # Give f_r5b_a a different sun_obj record so deferred_floor_releases invokes _release_once(s3_b, ...)
    # after reassign_rig_sun(s1_b -> s2_b) has already returned cleanly.
    f_r5b_a[own.KEY_FLOOR_SUN_OBJ] = s3_b
    orig_release_r5b = ll_mod.release_sun_floor_exclusion
    def _boom_late_release(sun_o, *args, **kwargs):
        if sun_o is s3_b:
            raise RuntimeError("injected late Phase 3 failure")
        return orig_release_r5b(sun_o, *args, **kwargs)
    ll_mod.release_sun_floor_exclusion = _boom_late_release
    failed_late = False
    try:
        try:
            sn.apply_water_caustic_rig(
                scene, w_r5b, f_r5b_b,
                height_pattern_first=hr3, normal_pattern_first=nr3, caustics_pattern_first=cr3,
                start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=2.0,
                sun_obj=s2_b, projection_mode="GOBO_PLUS_ABSORPTION",
                apply_h3_cycles_preset=False,
            )
        except RuntimeError as exc:
            failed_late = "late Phase 3" in str(exc)
    finally:
        ll_mod.release_sun_floor_exclusion = orig_release_r5b
    assert failed_late
    assert ll_mod._get_obj_link_state(s1_b.light_linking.receiver_collection, f_r5b_a) == "EXCLUDE", \
        "Late outer Phase 3 rollback lost S1 exclusion of floor A!"
    assert s2_b.light_linking.receiver_collection is None, "Late outer Phase 3 rollback leaked S2 managed collection!"
    f_r5b_a[own.KEY_FLOOR_SUN_OBJ] = s1_b
    own.detach_rig(w_r5b, scene=scene)
    results["r5_phase3_post_attach_rollback_ok"] = True

    # 10c. Failed NIGHT sun reassignment leaves receiver shader strength (0.75) and gobo energy (3.0) unchanged.
    scene = reset_scene()
    w_r5c = make_plane("WaterR5C", size=4.0, loc=(0, 0, 0.0))
    f_r5c = make_plane("FloorR5C", size=4.0, loc=(0, 0, -1.5))
    s_r5c_3_d = bpy.data.lights.new("SunR5C_3", type="SUN")
    s_r5c_3_d.energy = 3.0
    s_r5c_3 = bpy.data.objects.new("SunR5C_3", s_r5c_3_d)
    s_r5c_3.rotation_euler = (math.radians(35.0), 0.0, math.radians(20.0))
    scene.collection.objects.link(s_r5c_3)
    s_r5c_9_d = bpy.data.lights.new("SunR5C_9", type="SUN")
    s_r5c_9_d.energy = 9.0
    s_r5c_9 = bpy.data.objects.new("SunR5C_9", s_r5c_9_d)
    s_r5c_9.rotation_euler = (math.radians(35.0), 0.0, math.radians(20.0))
    scene.collection.objects.link(s_r5c_9)
    r_r5c = sn.apply_water_caustic_rig(
        scene, w_r5c, f_r5c,
        height_pattern_first=hr3, normal_pattern_first=nr3, caustics_pattern_first=cr3,
        start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.5,
        sun_obj=s_r5c_3, projection_mode="GOBO_PLUS_ABSORPTION",
        apply_h3_cycles_preset=False,
    )
    gb_r5c = r_r5c["gobo_obj"]
    gb_r5c.data.energy = 3.0
    sp_ng_r5c = bpy.data.node_groups.new("HoY_R5C_Splice", "ShaderNodeTree")
    sp_ng_r5c["hoy_water_managed_ng"] = True
    sp_ng_r5c["hoy_water_group_kind"] = "caustic_splice"
    sp_ng_r5c[own.KEY_WATER_RIG_ID] = r_r5c["rig_id"]
    sp_ng_r5c["hoy_water_owner_obj"] = w_r5c
    sp_ng_r5c["hoy_water_shader_projection_enabled"] = True
    cs_r5c = sp_ng_r5c.nodes.new("ShaderNodeValue")
    cs_r5c.name = sn.NODE_WATER_CAUSTIC_STRENGTH
    cs_r5c.outputs[0].default_value = 0.75

    orig_attach_r5c = ll_mod.attach_sun_floor_exclusion
    def _boom_night_attach(*args, **kwargs):
        raise RuntimeError("injected NIGHT reassign failure")
    ll_mod.attach_sun_floor_exclusion = _boom_night_attach
    night_failed = False
    try:
        try:
            sn.sync_caustic_lighting_controls(scene, preset="NIGHT", water_obj=w_r5c, sun_obj=s_r5c_9)
        except RuntimeError as exc:
            night_failed = "NIGHT reassign" in str(exc)
    finally:
        ll_mod.attach_sun_floor_exclusion = orig_attach_r5c
    assert night_failed
    assert abs(float(cs_r5c.outputs[0].default_value) - 0.75) < 1e-6, \
        f"Failed NIGHT reassign mutated shader strength: {cs_r5c.outputs[0].default_value}"
    assert abs(float(gb_r5c.data.energy) - 3.0) < 1e-6, \
        f"Failed NIGHT reassign mutated gobo energy: {gb_r5c.data.energy}"
    assert ls.KEY_GOBO_PENDING_REBUILD not in gb_r5c
    assert ls.KEY_GOBO_BASE_ENERGY not in gb_r5c
    assert ll_mod._get_obj_link_state(s_r5c_3.light_linking.receiver_collection, f_r5c) == "EXCLUDE"
    assert gb_r5c.get(own.KEY_GOBO_SUN_OBJ) is s_r5c_3
    assert w_r5c.get(own.KEY_WATER_SUN_OBJ) is s_r5c_3
    bpy.data.node_groups.remove(sp_ng_r5c)
    own.detach_rig(w_r5c, scene=scene)
    results["r5_failed_night_reassign_leaves_state_unchanged_ok"] = True

    # 10d. Originally shared zero-slot floor rollback restores the isolated managed slot (not 0 slots).
    scene = reset_scene()
    w_r5d = make_plane("WaterR5D", size=4.0, loc=(0, 0, 0.0))
    f_r5d_a = make_plane("FloorR5D_A", size=4.0, loc=(0, 0, -1.5))
    shared_zero_mesh = f_r5d_a.data
    assert len(shared_zero_mesh.materials) == 0
    f_r5d_b = bpy.data.objects.new("FloorR5D_B", shared_zero_mesh)
    scene.collection.objects.link(f_r5d_b)
    assert shared_zero_mesh.users == 2
    s_r5d_d = bpy.data.lights.new("SunR5D", type="SUN")
    s_r5d = bpy.data.objects.new("SunR5D", s_r5d_d)
    s_r5d.rotation_euler = (math.radians(35.0), 0.0, math.radians(10.0))
    scene.collection.objects.link(s_r5d)

    r_r5d = sn.apply_water_caustic_rig(
        scene, w_r5d, f_r5d_a,
        height_pattern_first=hr3, normal_pattern_first=nr3, caustics_pattern_first=cr3,
        start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.5,
        sun_obj=s_r5d, projection_mode="GOBO_PLUS_ABSORPTION",
        splice_into_existing_material=False, apply_h3_cycles_preset=False,
    )
    assert f_r5d_a.data is not shared_zero_mesh
    assert f_r5d_a.get(own.KEY_FLOOR_COPIED_MESH) is f_r5d_a.data
    assert f_r5d_a.data.users == 2  # ob.data + KEY_FLOOR_COPIED_MESH
    assert len(f_r5d_a.material_slots) == 1
    old_fmat_r5d = f_r5d_a.material_slots[0].material
    assert old_fmat_r5d is r_r5d["floor_mat"]

    # Switch to splice mode so Phase 2 genuinely calls restore_floor_binding() which deletes
    # KEY_FLOOR_COPIED_MESH and clears the isolated single-user mesh to 0 slots; then fail in Phase 3.
    orig_reassign_r5d = ls.reassign_rig_sun
    def _boom_r5d(*args, **kwargs):
        assert len(f_r5d_a.material_slots) == 0, "Expected restore_floor_binding to clear isolated zero-slot mesh!"
        assert f_r5d_a.data.users == 1
        raise RuntimeError("injected R5D zero-slot rollback failure")
    ls.reassign_rig_sun = _boom_r5d
    failed_r5d = False
    try:
        try:
            sn.apply_water_caustic_rig(
                scene, w_r5d, f_r5d_a,
                height_pattern_first=hr3, normal_pattern_first=nr3, caustics_pattern_first=cr3,
                start_frame=1, num_frames=2, domain_size_m=4.0, depth_m=1.5,
                sun_obj=s_r5d, projection_mode="GOBO_PLUS_ABSORPTION",
                splice_into_existing_material=True, apply_h3_cycles_preset=False,
            )
        except RuntimeError as exc:
            failed_r5d = "R5D zero-slot" in str(exc)
    finally:
        ls.reassign_rig_sun = orig_reassign_r5d
    assert failed_r5d
    assert len(f_r5d_a.material_slots) == 1, f"Zero-slot floor rollback left {len(f_r5d_a.material_slots)} slots!"
    assert f_r5d_a.material_slots[0].material is old_fmat_r5d, "Zero-slot floor rollback did not restore managed mat!"
    assert f_r5d_a.get(own.KEY_FLOOR_MANAGED_MAT) is old_fmat_r5d
    assert f_r5d_a.get(own.KEY_FLOOR_COPIED_MESH) is f_r5d_a.data
    assert f_r5d_b.data is shared_zero_mesh and len(f_r5d_b.material_slots) == 0
    own.detach_rig(w_r5d, scene=scene)
    results["r5_shared_zero_slot_floor_rollback_ok"] = True

    # 10e. Genuine missing-UID spray rebuild test (deleting KEY_WATER_SPRAY_UID without passing exclude_mod).
    scene = reset_scene()
    w_r5e = make_plane("WaterR5E", size=20.0, loc=(0, 0, 0.0))  # 400 m^2
    fm_img_r5e = sn.load_or_refresh_exr_sequence("test_foam_r5e", fr3, start_frame=1, num_frames=2, is_loop=True, kind="foam")
    sp_r5e = gn.build_gn_spray_rig(w_r5e, foam_img=fm_img_r5e, cx=0.0, cy=0.0, domain_size_m=40.0, spray_density=2400.0)
    sp_r5e.show_viewport = False
    sp_r5e.show_render = False
    arr_r5e = w_r5e.modifiers.new("ArrayAfterSpray", type="ARRAY")
    arr_r5e.count = 20  # 400 * 20 = 8000 m^2 -> 800,000 > 500,000!
    assert own.KEY_WATER_SPRAY_UID in w_r5e
    del w_r5e[own.KEY_WATER_SPRAY_UID]
    r5e_refused = False
    try:
        gn.build_gn_spray_rig(w_r5e, foam_img=fm_img_r5e, cx=0.0, cy=0.0, domain_size_m=40.0, spray_density=2400.0)
    except ValueError as exc:
        r5e_refused = "budget exceeded" in str(exc).lower()
    assert r5e_refused, "Genuine missing-UID spray rebuild with downstream 20x Array was NOT refused!"
    results["r5_spray_genuine_missing_uid_rebuild_ok"] = True

# Ensure zero use_nodes deprecation warnings!
use_nodes_warns = [w for w in captured_warnings if "use_nodes" in w]
assert not use_nodes_warns, f"Unexpected use_nodes warnings: {use_nodes_warns}"
results["zero_use_nodes_warnings"] = True

print("V020_SHADER_SPLICE_RESULTS:" + json.dumps(results))
'''


class TestV020ShaderSplice(unittest.TestCase):
    def test_blender_v020_shader_splice_suite(self) -> None:
        if not BLENDER_EXE.is_file():
            self.skipTest(f"Blender executable not found at {BLENDER_EXE}")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPYCACHEPREFIX"] = str(Path(tempfile.gettempdir()) / "hoy-water-caustics-pycache")
        env["HOY_REPO_ROOT"] = str(REPO_ROOT)

        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8", newline="\n") as tf:
            tf.write(_blender_script())
            script_path = Path(tf.name)
        try:
            proc = subprocess.run(  # nosec B603
                [str(BLENDER_EXE), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(script_path)],
                env=env,
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
            )
            if proc.returncode != 0 or "V020_SHADER_SPLICE_RESULTS:" not in proc.stdout:
                self.fail(
                    f"Blender v0.2.0 shader splice test failed (rc={proc.returncode}):\n"
                    f"--- STDOUT ---\n{proc.stdout[-4000:]}\n--- STDERR ---\n{proc.stderr[-4000:]}"
                )
            line = next(
                ln for ln in proc.stdout.splitlines() if ln.startswith("V020_SHADER_SPLICE_RESULTS:")
            )
            data = json.loads(line.split(":", 1)[1])
            for key, val in data.items():
                self.assertTrue(val, f"Assertion key {key} was falsy: {data}")
        finally:
            if script_path.exists():
                script_path.unlink()


if __name__ == "__main__":
    unittest.main()
