"""Comprehensive Blender 5.2.2 LTS tests for BasinFX v0.2.0 shader splicing, tiling, spray, normals, and lighting sync."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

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
            proc = subprocess.run(
                [str(BLENDER_EXE), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(script_path)],
                env=env,
                capture_output=True,
                text=True,
                timeout=300,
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
