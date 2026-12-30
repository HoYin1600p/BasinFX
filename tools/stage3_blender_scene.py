"""Headless Blender 5.2.2 LTS RTX 5080 OptiX verification scene runner for Stage 3."""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import json
import math
from pathlib import Path

import bpy
from mathutils import Vector
import numpy as np


def _parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Stage 3 GPU verification scene.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--run-id", default="")
    parser.add_argument("--samples", type=int, default=160)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--calib-resolution", type=int, default=256)
    parser.add_argument("--num-frames", type=int, default=56)
    parser.add_argument("--with-luxcore-calibration", action="store_true")
    args, _unknown = parser.parse_known_args(argv)
    return args


def _configure_optix_rtx5080(scene: bpy.types.Scene, samples: int) -> str:
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    enabled_names: list[str] = []
    for dev in prefs.devices:
        name_u = dev.name.upper()
        is_target = (dev.type == "OPTIX") and ("RTX 5080" in name_u)
        dev.use = bool(is_target)
        if is_target:
            enabled_names.append(f"{dev.name} ({dev.type})")
    if len(enabled_names) != 1:
        raise RuntimeError(
            f"Expected exactly 1 RTX 5080 OPTIX device, found {enabled_names} "
            f"(available={[f'{d.name}:{d.type}' for d in prefs.devices]})"
        )
    scene.cycles.device = "GPU"
    scene.cycles.samples = int(samples)
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.denoising_prefilter = "FAST"
    scene.cycles.denoising_use_gpu = True
    scene.cycles.caustics_reflective = False
    scene.cycles.caustics_refractive = False
    bpy.context.view_layer.cycles.use_denoising = True
    return enabled_names[0]


def _setup_raw_exr_compositor(
    scene: bpy.types.Scene,
    out_dir: Path,
    prefix: str = "linear_raw_",
) -> bpy.types.Node:
    """Create single-layer 32-bit OPEN_EXR ZIPS Output File wired from Render Layers['Noisy Image']."""
    if hasattr(scene, "compositing_node_group"):
        if scene.compositing_node_group is None:
            scene.compositing_node_group = bpy.data.node_groups.new(
                "Stage3Comp", "CompositorNodeTree"
            )
        nt = scene.compositing_node_group
    else:
        nt = scene.node_tree

    nt.nodes.clear()
    rl = nt.nodes.new("CompositorNodeRLayers")
    fo = nt.nodes.new("CompositorNodeOutputFile")
    if hasattr(fo.format, "media_type"):
        fo.format.media_type = "IMAGE"
    fo.format.file_format = "OPEN_EXR"
    fo.format.color_depth = "32"
    if hasattr(fo.format, "exr_codec"):
        fo.format.exr_codec = "ZIPS"
    if hasattr(fo, "file_name"):
        fo.file_name = ""
    if hasattr(fo, "directory"):
        fo.directory = str(out_dir)
    else:
        fo.base_path = str(out_dir)

    if hasattr(fo, "file_output_items"):
        fo.file_output_items.clear()
        item = fo.file_output_items.new("RGBA", prefix)
        item.save_as_render = False
        dst_sock = fo.inputs[0]
    else:
        fo.file_slots.clear()
        slot = fo.file_slots.new(prefix)
        slot.use_node_format = True
        slot.save_as_render = False
        dst_sock = fo.inputs[0]

    src_sock = rl.outputs.get("Noisy Image")
    if src_sock is None:
        raise RuntimeError(
            "Render Layers node has no 'Noisy Image' output; refusing to fall back to denoised 'Image'."
        )
    nt.links.new(src_sock, dst_sock)
    return fo


def _clear_scene() -> bpy.types.Scene:
    scene = bpy.context.scene
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    return scene


def _make_camera(
    scene: bpy.types.Scene,
    loc: tuple[float, float, float],
    rot_deg: tuple[float, float, float],
    *,
    ortho_scale: float | None = None,
    lens: float = 35.0,
) -> bpy.types.Object:
    cam_d = bpy.data.cameras.new("Stage3Cam")
    if ortho_scale is not None:
        cam_d.type = "ORTHO"
        cam_d.ortho_scale = float(ortho_scale)
    else:
        cam_d.type = "PERSP"
        cam_d.lens = float(lens)
    cam_o = bpy.data.objects.new("Stage3Cam", cam_d)
    scene.collection.objects.link(cam_o)
    cam_o.location = loc
    cam_o.rotation_euler = tuple(math.radians(a) for a in rot_deg)
    scene.camera = cam_o
    return cam_o


def _make_quad(name: str, half_w: float, z: float, scene: bpy.types.Scene) -> bpy.types.Object:
    me = bpy.data.meshes.new(name)
    me.from_pydata(
        [(-half_w, -half_w, z), (half_w, -half_w, z), (half_w, half_w, z), (-half_w, half_w, z)],
        [],
        [(0, 1, 2, 3)],
    )
    me.update()
    ob = bpy.data.objects.new(name, me)
    scene.collection.objects.link(ob)
    return ob


def _make_principled_mat(
    name: str,
    base_color: tuple[float, float, float, float],
    *,
    roughness: float = 1.0,
    specular: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF") or nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Roughness"].default_value = roughness
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = specular
    return mat


def _assign_mat(obj: bpy.types.Object, mat: bpy.types.Material) -> None:
    obj.data.materials.clear()
    obj.data.materials.append(mat)


def _assign_emissive_mat(obj: bpy.types.Object, color_rgb: tuple[float, float, float]) -> None:
    mat = bpy.data.materials.new(f"Emit_{obj.name}")
    nt = mat.node_tree
    nt.nodes.clear()
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (color_rgb[0], color_rgb[1], color_rgb[2], 1.0)
    em.inputs["Strength"].default_value = 1.0
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    _assign_mat(obj, mat)


def _make_black_world(scene: bpy.types.Scene, strength: float = 0.0) -> bpy.types.Node:
    world = bpy.data.worlds.new("Stage3World")
    scene.world = world
    nt = world.node_tree
    bg = nt.nodes.get("Background") or nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bg.inputs["Strength"].default_value = float(strength)
    out = nt.nodes.get("World Output") or nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    return bg


def _make_pool_sky_world(scene: bpy.types.Scene, strength: float = 0.35) -> None:
    world = bpy.data.worlds.new("PoolWorld")
    scene.world = world
    nt = world.node_tree
    nt.nodes.clear()
    sky = nt.nodes.new("ShaderNodeTexSky")
    sky.sky_type = "MULTIPLE_SCATTERING"
    sky.sun_disc = False
    sky.sun_elevation = math.radians(45.0)
    sky.sun_rotation = math.radians(15.0)
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = float(strength)
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


_CYCLES_REPORT_COUNT: int = 0


def _render_raw_exr(scene: bpy.types.Scene, path: Path, *, seed: int = 101) -> None:
    """Render an un-denoised, un-composited 32-bit raw linear OpenEXR."""
    global _CYCLES_REPORT_COUNT
    vl = bpy.context.view_layer
    prev_scene_den = bool(scene.cycles.use_denoising)
    prev_vl_den = bool(vl.cycles.use_denoising)
    prev_comp = bool(scene.render.use_compositing)
    try:
        scene.cycles.use_denoising = False
        vl.cycles.use_denoising = False
        scene.render.use_compositing = False
        scene.cycles.seed = int(seed)
        img_s = scene.render.image_settings
        if hasattr(img_s, "media_type"):
            img_s.media_type = "IMAGE"
        img_s.file_format = "OPEN_EXR"
        img_s.color_depth = "32"
        if hasattr(img_s, "exr_codec"):
            img_s.exr_codec = "ZIPS"
        scene.view_settings.view_transform = "Raw"
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        _CYCLES_REPORT_COUNT += 1
    finally:
        scene.cycles.use_denoising = prev_scene_den
        vl.cycles.use_denoising = prev_vl_den
        scene.render.use_compositing = prev_comp


def _read_exr_median_rgb(path: Path) -> list[float]:
    img = bpy.data.images.load(str(path), check_existing=False)
    try:
        w, h = img.size
        px = np.array(img.pixels[:], dtype=np.float32).reshape((h, w, 4))
        med = np.median(px[..., :3].reshape(-1, 3), axis=0)
        return [float(v) for v in med]
    finally:
        bpy.data.images.remove(img)


def _find_managed_gobo(water_obj: bpy.types.Object) -> bpy.types.Object:
    gobos = [
        o
        for o in bpy.data.objects
        if o.type == "LIGHT" and o.get("hoy_water_owner_obj") == water_obj
    ]
    if len(gobos) != 1:
        raise RuntimeError(f"Expected 1 managed gobo light for {water_obj.name}, got {len(gobos)}")
    return gobos[0]


def _set_gobo_tex_image(gobo_obj: bpy.types.Object, image: bpy.types.Image) -> None:
    nt = gobo_obj.data.node_tree
    tex_nodes = [n for n in nt.nodes if n.type == "TEX_IMAGE"]
    if not tex_nodes:
        raise RuntimeError("No TEX_IMAGE node found on gobo light node tree")
    for n in tex_nodes:
        n.image = image
        n.extension = "CLIP"
    nt.update_tag()
    gobo_obj.data.update_tag()


def _save_and_load_linear_exr(
    name: str,
    rgba_bottom_up: np.ndarray,
    path: Path,
) -> bpy.types.Image:
    h, w, _c = rgba_bottom_up.shape
    tmp = bpy.data.images.new(name, width=w, height=h, float_buffer=True)
    tmp.pixels.foreach_set(rgba_bottom_up.astype(np.float32).ravel())
    tmp.filepath_raw = str(path)
    tmp.file_format = "OPEN_EXR"
    tmp.save()
    bpy.data.images.remove(tmp)

    img = bpy.data.images.load(str(path), check_existing=False)
    img.source = "FILE"
    try:
        img.colorspace_settings.name = "Linear Rec.709"
    except TypeError:
        img.colorspace_settings.name = "Non-Color"
    return img


def _make_stepped_beach(scene: bpy.types.Scene) -> bpy.types.Object:
    """Create 4 separated flat horizontal strips along X with vertical +Z normals."""
    strips = [
        (-2.0, -1.0, 0.25),
        (-1.0, 0.0, -0.5),
        (0.0, 1.0, -1.0),
        (1.0, 2.0, -1.8),
    ]
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int, int]] = []
    for x0, x1, z in strips:
        base = len(verts)
        verts.extend([(x0, -2.0, z), (x1, -2.0, z), (x1, 2.0, z), (x0, 2.0, z)])
        faces.append((base, base + 1, base + 2, base + 3))
    me = bpy.data.meshes.new("SteppedBeach")
    me.from_pydata(verts, [], faces)
    me.update()
    ob = bpy.data.objects.new("SteppedBeach", me)
    scene.collection.objects.link(ob)
    _assign_mat(ob, _make_principled_mat("BeachMat", (0.8, 0.8, 0.8, 1.0)))
    return ob


def _make_pool_basin(scene: bpy.types.Scene) -> bpy.types.Object:
    """Submerged pool floor + 4 inward-facing walls strictly below z=0.0 (z in [-1.4, -0.005])."""
    z_bot = -1.4
    z_top = -0.005
    h = 2.0
    verts = [
        # Floor (0..3)
        (-h, -h, z_bot), (h, -h, z_bot), (h, h, z_bot), (-h, h, z_bot),
        # Top inner rim (4..7)
        (-h, -h, z_top), (h, -h, z_top), (h, h, z_top), (-h, h, z_top),
    ]
    faces = [
        (0, 1, 2, 3),  # floor (+Z)
        (0, 4, 5, 1),  # south wall (+Y inward)
        (1, 5, 6, 2),  # east wall (-X inward)
        (2, 6, 7, 3),  # north wall (-Y inward)
        (3, 7, 4, 0),  # west wall (+X inward)
    ]
    me = bpy.data.meshes.new("PoolBasin")
    me.from_pydata(verts, [], faces)
    me.update()
    ob = bpy.data.objects.new("PoolBasin", me)
    scene.collection.objects.link(ob)
    _assign_mat(ob, _make_principled_mat("PoolPlaster", (0.82, 0.86, 0.88, 1.0), roughness=0.55, specular=0.25))
    return ob


def _make_box_verts_faces(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    base: int,
) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int, int]]]:
    v = [
        (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
        (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
    ]
    f = [
        (base + 0, base + 3, base + 2, base + 1),
        (base + 4, base + 5, base + 6, base + 7),
        (base + 0, base + 1, base + 5, base + 4),
        (base + 1, base + 2, base + 6, base + 5),
        (base + 2, base + 3, base + 7, base + 6),
        (base + 3, base + 0, base + 4, base + 7),
    ]
    return v, f


def _make_pool_coping(scene: bpy.types.Scene) -> bpy.types.Object:
    """Separate dry travertine coping deck above z=0.0, outer skirt, and sunward pillar."""
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int, int]] = []
    boxes = [
        # Coping deck slabs (z in [0.005, 0.18])
        (-4.5, 4.5, -4.5, -2.0, 0.005, 0.18),   # south deck
        (-4.5, 4.5, 2.0, 4.5, 0.005, 0.18),     # north deck
        (-4.5, -2.0, -2.0, 2.0, 0.005, 0.18),   # west deck
        (2.0, 4.5, -2.0, 2.0, 0.005, 0.18),     # east deck
        # Opaque outer skirts (z in [-1.5, 0.005]) at ±2.01 preventing sky leaks
        (-2.15, 2.15, -2.15, -2.01, -1.5, 0.005),
        (-2.15, 2.15, 2.01, 2.15, -1.5, 0.005),
        (-2.15, -2.01, -2.01, 2.01, -1.5, 0.005),
        (2.01, 2.15, -2.01, 2.01, -1.5, 0.005),
        # Sunward right travertine pillar casting diagonal shadow across right edge
        (1.9, 2.5, -2.4, -1.2, 0.18, 1.35),
    ]
    for box in boxes:
        bv, bf = _make_box_verts_faces(*box, len(verts))
        verts.extend(bv)
        faces.extend(bf)
    me = bpy.data.meshes.new("PoolCoping")
    me.from_pydata(verts, [], faces)
    me.update()
    ob = bpy.data.objects.new("PoolCoping", me)
    scene.collection.objects.link(ob)
    _assign_mat(ob, _make_principled_mat("Travertine", (0.72, 0.67, 0.58, 1.0), roughness=0.72, specular=0.25))
    return ob


def _encode_vse_mp4(png_dir: Path, out_mp4: Path, num_frames: int, *, size: int, fps: int = 24) -> None:
    vse_scene = bpy.data.scenes.new("Stage3VSE")
    vse_scene.render.fps = fps
    vse_scene.render.resolution_x = int(size)
    vse_scene.render.resolution_y = int(size)
    vse_scene.render.resolution_percentage = 100
    vse_scene.frame_start = 1
    vse_scene.frame_end = num_frames

    seq = vse_scene.sequence_editor_create()
    strips = seq.strips if hasattr(seq, "strips") else seq.sequences
    first_png = png_dir / "frame_0001.png"
    strip = strips.new_image("PoolSeq", str(first_png), channel=1, frame_start=1)
    for idx in range(2, num_frames + 1):
        strip.elements.append(f"frame_{idx:04d}.png")

    img_s = vse_scene.render.image_settings
    if hasattr(img_s, "media_type"):
        img_s.media_type = "VIDEO"
    img_s.file_format = "FFMPEG"
    vse_scene.render.ffmpeg.format = "MPEG4"
    vse_scene.render.ffmpeg.codec = "H264"
    vse_scene.render.ffmpeg.constant_rate_factor = "CUSTOM"
    vse_scene.render.ffmpeg.custom_constant_rate_factor = 16
    vse_scene.render.filepath = str(out_mp4)
    prev = bpy.context.window.scene if bpy.context.window else None
    if bpy.context.window:
        bpy.context.window.scene = vse_scene
    try:
        bpy.ops.render.render(animation=True, scene=vse_scene.name)
    finally:
        if bpy.context.window and prev is not None:
            bpy.context.window.scene = prev
        bpy.data.scenes.remove(vse_scene)


def _require_finished(result: set[str], label: str) -> None:
    if result != {"FINISHED"}:
        raise RuntimeError(f"{label} did not finish")


def main() -> int:
    global _CYCLES_REPORT_COUNT
    _CYCLES_REPORT_COUNT = 0
    args = _parse_args()
    out_dir: Path = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    scene = _clear_scene()
    dev_name = _configure_optix_rtx5080(scene, args.samples)
    scene.render.resolution_x = args.calib_resolution
    scene.render.resolution_y = args.calib_resolution
    scene.render.resolution_percentage = 100
    scene.render.fps = 24
    meta: dict[str, object] = {
        "run_id": str(args.run_id),
        "optix_device": dev_name,
        "resolution": int(args.resolution),
        "calib_resolution": int(args.calib_resolution),
        "samples": int(args.samples),
        "num_frames": int(args.num_frames),
        "pool_roi_box": [0.32, 0.68, 0.22, 0.60],
        "shader_proj_absorption": {
            "rgb": [0.22, 0.055, 0.035],
            "density": 1.0,
            "depths_m": [0.5, 1.0, 1.8],
        },
    }

    # Section 1: FP32 exact patch (0.25, 1.50049, 7.25) un-denoised.
    _make_camera(scene, (0.0, 0.0, 2.0), (0.0, 0.0, 0.0))
    patch_plane = _make_quad("FP32Patch", 4.0, 0.0, scene)
    _assign_emissive_mat(patch_plane, (0.25, 1.50049, 7.25))
    _render_raw_exr(scene, out_dir / "fp32_patch.exr", seed=101)
    meta["fp32_patch_median"] = _read_exr_median_rgb(out_dir / "fp32_patch.exr")

    # Section 2: Principled vs Diffuse HDR swatches [0.25..32.0] un-denoised.
    swatches = [0.25, 1.0, 4.0, 16.0, 32.0]
    p_vals: list[float] = []
    d_vals: list[float] = []
    bg = _make_black_world(scene, strength=0.0)
    for strength in swatches:
        bg.inputs["Strength"].default_value = strength
        mat_p = _make_principled_mat(f"SwatchP_{strength}", (0.8, 0.8, 0.8, 1.0))
        _assign_mat(patch_plane, mat_p)
        tmp_p = out_dir / f"swatch_p_{strength:.2f}.exr"
        _render_raw_exr(scene, tmp_p, seed=101)
        p_vals.append(_read_exr_median_rgb(tmp_p)[1])

        mat_d = bpy.data.materials.new(f"SwatchD_{strength}")
        nt_d = mat_d.node_tree
        nt_d.nodes.clear()
        diff_d = nt_d.nodes.new("ShaderNodeBsdfDiffuse")
        diff_d.inputs["Color"].default_value = (0.8, 0.8, 0.8, 1.0)
        out_d = nt_d.nodes.new("ShaderNodeOutputMaterial")
        nt_d.links.new(diff_d.outputs["BSDF"], out_d.inputs["Surface"])
        _assign_mat(patch_plane, mat_d)
        tmp_d = out_dir / f"swatch_d_{strength:.2f}.exr"
        _render_raw_exr(scene, tmp_d, seed=101)
        d_vals.append(_read_exr_median_rgb(tmp_d)[1])
    meta["hdr_swatches"] = {"levels": swatches, "principled": p_vals, "diffuse": d_vals}

    # Section 3: Optical Calibration Suite on RTX 5080 OptiX (calib_resolution, un-denoised).
    scene = _clear_scene()
    scene.render.resolution_x = args.calib_resolution
    scene.render.resolution_y = args.calib_resolution
    bg = _make_black_world(scene, strength=0.0)
    _make_camera(scene, (0.0, 0.0, 2.0), (0.0, 0.0, 0.0), ortho_scale=4.0)

    cal_floor = _make_quad("PoolFloor", 2.0, -1.4, scene)
    _assign_mat(cal_floor, _make_principled_mat("CalFloorMat", (0.8, 0.8, 0.8, 1.0)))
    cal_water = _make_quad("PoolWater", 2.0, 0.0, scene)
    sun_d = bpy.data.lights.new("PoolSun", type="SUN")
    sun_d.energy = 5.0
    sun_d.use_temperature = True
    sun_d.temperature = 4200.0
    sun_o = bpy.data.objects.new("PoolSun", sun_d)
    scene.collection.objects.link(sun_o)
    sun_o.rotation_euler = (math.radians(45.0), 0.0, math.radians(15.0))

    props = scene.hoy_water_caustics
    bake_dir = out_dir / "baked_caustics"
    props.output_dir = str(bake_dir)
    props.overwrite = True
    props.resolution = int(args.resolution)
    props.num_frames = int(args.num_frames)
    props.start_frame = 1
    props.fps = 24.0
    props.mode = "periodic"
    props.loop = True
    props.warmup_frames = 72
    props.dispersion = True
    props.dispersion_delta = 0.006
    props.rays_per_cell_axis = 2
    props.spectrum_enabled = True
    props.rain_enabled = True
    props.water_object = cal_water
    props.floor_object = cal_floor
    props.sun_object = sun_o
    props.projection_mode = "GOBO_PLUS_ABSORPTION"
    props.absorption_density = 0.0
    props.caustic_strength = 0.0
    props.gobo_auto_sharpness = True
    props.gobo_spread_deg = 0.25
    props.apply_h3_cycles_preset = False

    if bpy.ops.hoy_water.bake_sequence() != {"FINISHED"}:
        raise RuntimeError("bake_sequence did not finish")
    _require_finished(bpy.ops.hoy_water.apply_water_caustic_rig(), "apply_water_caustic_rig")

    # 3a. Flat-water irradiance parity.
    cal_water.hide_render = True
    gobo_obj = _find_managed_gobo(cal_water)
    _render_raw_exr(scene, out_dir / "flat_parity_gobo.exr", seed=101)
    saved_sun_ll = sun_o.light_linking.receiver_collection
    gobo_obj.hide_render = True
    sun_o.light_linking.receiver_collection = None
    _render_raw_exr(scene, out_dir / "flat_parity_sun.exr", seed=101)
    sun_o.light_linking.receiver_collection = saved_sun_ll
    gobo_obj.hide_render = False

    # 3b. High-frequency MTF (28 cycles/domain).
    n_tex = 256
    xs = (np.arange(n_tex, dtype=np.float64) + 0.5) / n_tex
    sin_wave = 1.0 + 0.5 * np.sin(2.0 * math.pi * 28.0 * xs)
    mtf_arr = np.broadcast_to(sin_wave.astype(np.float32)[None, :, None], (n_tex, n_tex, 4)).copy()
    mtf_arr[..., 3] = 1.0
    mtf_img = _save_and_load_linear_exr("Stage3MTFGobo", mtf_arr, out_dir / "mtf_gobo_pattern.exr")
    props.caustic_strength = 1.0
    _require_finished(bpy.ops.hoy_water.apply_water_caustic_rig(), "apply_water_caustic_rig")
    gobo_obj = _find_managed_gobo(cal_water)
    orig_gobo_images = [
        (n, n.image, n.extension) for n in gobo_obj.data.node_tree.nodes if n.type == "TEX_IMAGE"
    ]
    _set_gobo_tex_image(gobo_obj, mtf_img)
    _render_raw_exr(scene, out_dir / "mtf_rendered.exr", seed=101)

    # 3c. Asymmetric L-marker orientation.
    l_px = np.full((n_tex, n_tex, 4), 0.2, dtype=np.float32)
    l_px[32:224, 40:80, :3] = 2.0
    l_px[32:72, 40:192, :3] = 2.0
    l_px[..., 3] = 1.0
    l_img = _save_and_load_linear_exr("LMarker", l_px, out_dir / "l_marker_expected.exr")
    _set_gobo_tex_image(gobo_obj, l_img)
    _render_raw_exr(scene, out_dir / "l_marker_rendered.exr", seed=101)
    for n, im, ext in orig_gobo_images:
        n.image = im
        n.extension = ext
    gobo_obj.data.node_tree.update_tag()
    gobo_obj.data.update_tag()

    # 3d. Paired coping-shaded ROI check (GOBO_PLUS_ABSORPTION).
    bpy.context.view_layer.update()
    sun_dir = (sun_o.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
    blocker_center = Vector((0.8, 0.0, -1.4)) - (2.0 / (-sun_dir.z)) * sun_dir
    blocker = _make_quad("CopingBlocker", 0.7, 0.0, scene)
    blocker.location = blocker_center
    _assign_mat(blocker, _make_principled_mat("BlockerMat", (0.1, 0.1, 0.1, 1.0)))

    bg.inputs["Strength"].default_value = 0.0
    cal_water.hide_render = True
    props.caustic_strength = 0.0
    props.absorption_density = 0.0
    _require_finished(bpy.ops.hoy_water.apply_water_caustic_rig(), "apply_water_caustic_rig")
    _render_raw_exr(scene, out_dir / "paired_sun_mask_ref.exr", seed=101)

    bg.inputs["Strength"].default_value = 0.15
    cal_water.hide_render = False
    props.caustic_strength = 1.0
    _require_finished(bpy.ops.hoy_water.apply_water_caustic_rig(), "apply_water_caustic_rig")
    _render_raw_exr(scene, out_dir / "paired_caustic_on.exr", seed=101)
    _render_raw_exr(scene, out_dir / "paired_seed202.exr", seed=202)
    _render_raw_exr(scene, out_dir / "paired_seed303.exr", seed=303)

    props.caustic_strength = 0.0
    _require_finished(bpy.ops.hoy_water.apply_water_caustic_rig(), "apply_water_caustic_rig")
    _render_raw_exr(scene, out_dir / "paired_caustic_off.exr", seed=101)
    bpy.data.objects.remove(blocker, do_unlink=True)

    # 3e. SHADER_PROJECTION flat-water parity, projected L-marker, and Beer-Lambert + dry-beach check.
    # 3e-1. Planar flat-water parity (SHADER_PROJECTION vs direct SUN).
    bg.inputs["Strength"].default_value = 0.0
    cal_water.hide_render = True
    cal_floor.hide_render = False
    props.floor_object = cal_floor
    props.projection_mode = "SHADER_PROJECTION"
    props.absorption_density = 0.0
    props.caustic_strength = 0.0
    _require_finished(bpy.ops.hoy_water.apply_water_caustic_rig(), "apply_water_caustic_rig")
    _render_raw_exr(scene, out_dir / "shader_proj_parity_rig.exr", seed=101)
    _require_finished(bpy.ops.hoy_water.detach_water_caustic_rig(), "detach_water_caustic_rig")
    _render_raw_exr(scene, out_dir / "shader_proj_parity_sun.exr", seed=101)

    # 3e-2. Projected asymmetric L-marker (vertical sun so projection centers on [-2,+2]^2).
    saved_sun_rot = tuple(sun_o.rotation_euler)
    sun_o.rotation_euler = (0.0, 0.0, 0.0)
    props.projection_mode = "SHADER_PROJECTION"
    props.absorption_density = 0.0
    props.caustic_strength = 1.0
    _require_finished(bpy.ops.hoy_water.apply_water_caustic_rig(), "apply_water_caustic_rig")
    floor_mat_sp = cal_floor.material_slots[0].material
    sp_tex_nodes = [n for n in floor_mat_sp.node_tree.nodes if n.type == "TEX_IMAGE"]
    if not sp_tex_nodes:
        raise RuntimeError("No TEX_IMAGE node found on SHADER_PROJECTION floor material")
    orig_sp_imgs = [(n, n.image, n.extension) for n in sp_tex_nodes]
    for n in sp_tex_nodes:
        n.image = l_img
        n.extension = "CLIP"
    floor_mat_sp.node_tree.update_tag()
    floor_mat_sp.update_tag()
    _render_raw_exr(scene, out_dir / "shader_proj_lmarker_rendered.exr", seed=101)
    for n, im, ext in orig_sp_imgs:
        n.image = im
        n.extension = ext
    floor_mat_sp.node_tree.update_tag()
    floor_mat_sp.update_tag()
    sun_o.rotation_euler = saved_sun_rot
    _require_finished(bpy.ops.hoy_water.detach_water_caustic_rig(), "detach_water_caustic_rig")

    # 3e-2b. Oblique-sun shallow-plane depth-shift check (z=-0.7 m under 45 deg sun).
    shallow_floor = _make_quad("ShallowShiftFloor", 2.0, -0.7, scene)
    _assign_mat(shallow_floor, _make_principled_mat("ShallowShiftMat", (0.8, 0.8, 0.8, 1.0)))
    cal_floor.hide_render = True
    sun_o.rotation_euler = (math.radians(45.0), 0.0, 0.0)
    props.floor_object = shallow_floor
    props.projection_mode = "SHADER_PROJECTION"
    props.absorption_density = 0.0
    props.caustic_strength = 1.0
    _require_finished(bpy.ops.hoy_water.apply_water_caustic_rig(), "apply_water_caustic_rig")
    sh_mat = shallow_floor.material_slots[0].material if shallow_floor.material_slots else None
    if sh_mat is None or sh_mat.node_tree is None:
        raise RuntimeError("Missing SHADER_PROJECTION floor material node_tree for oblique shallow check")
    sh_tex_nodes = [n for n in sh_mat.node_tree.nodes if n.type == "TEX_IMAGE"]
    if not sh_tex_nodes:
        raise RuntimeError("No TEX_IMAGE node found on SHADER_PROJECTION oblique shallow floor material")
    for n in sh_tex_nodes:
        n.image = l_img
        n.extension = "CLIP"
    sh_mat.node_tree.update_tag()
    sh_mat.update_tag()
    bpy.context.view_layer.update()
    s_ob = (sun_o.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
    eta = 1.0 / 1.333
    t_x = eta * s_ob.x
    t_y = eta * s_ob.y
    t_z = -math.sqrt(max(0.0, 1.0 - t_x * t_x - t_y * t_y))
    d_minus_d = 1.4 - 0.7
    shift_x_m = d_minus_d * (t_x / max(-t_z, 1e-5))
    shift_y_m = d_minus_d * (t_y / max(-t_z, 1e-5))
    px_per_m = float(args.calib_resolution) / 4.0
    # Top-down EXR: +X right, +row down (-Y), and shader samples (p_rel + shift), so image shifts by -shift_x, +shift_y.
    meta["oblique_expected_shift_px"] = [-shift_x_m * px_per_m, shift_y_m * px_per_m]
    _render_raw_exr(scene, out_dir / "shader_proj_oblique_shallow.exr", seed=101)
    _require_finished(bpy.ops.hoy_water.detach_water_caustic_rig(), "detach_water_caustic_rig")
    bpy.data.objects.remove(shallow_floor, do_unlink=True)
    sun_o.rotation_euler = saved_sun_rot
    cal_floor.hide_render = False
    meta["shader_proj_oblique_depth_m"] = 0.7

    # 3e-3. Stepped 4-tier Beer-Lambert + dry-beach check.
    stepped_beach = _make_stepped_beach(scene)
    props.floor_object = stepped_beach
    props.projection_mode = "GOBO_PLUS_ABSORPTION"
    props.allow_planar_gobo_on_bathymetry = False
    props.absorption_rgb = (0.22, 0.055, 0.035)
    props.absorption_density = 1.0
    props.caustic_strength = 0.0
    bg.inputs["Strength"].default_value = 0.2
    cal_water.hide_render = True
    cal_floor.hide_render = True
    _require_finished(bpy.ops.hoy_water.apply_water_caustic_rig(), "apply_water_caustic_rig")
    remaining_gobos = [
        o for o in bpy.data.objects if o.type == "LIGHT" and o.get("hoy_water_owner_obj") == cal_water
    ]
    if remaining_gobos:
        raise RuntimeError(f"Expected auto-switch to SHADER_PROJECTION, found gobos {remaining_gobos}")
    _render_raw_exr(scene, out_dir / "shader_proj_beach.exr", seed=101)

    props.absorption_density = 0.0
    _require_finished(bpy.ops.hoy_water.apply_water_caustic_rig(), "apply_water_caustic_rig")
    _render_raw_exr(scene, out_dir / "shader_proj_dry_ref.exr", seed=101)
    _require_finished(bpy.ops.hoy_water.detach_water_caustic_rig(), "detach_water_caustic_rig")
    bpy.data.objects.remove(stepped_beach, do_unlink=True)
    scene.frame_set(1)

    # Section 4: 56-frame procedural architectural pool proof sequence (args.resolution).
    scene = _clear_scene()
    scene.render.resolution_x = int(args.resolution)
    scene.render.resolution_y = int(args.resolution)
    scene.render.resolution_percentage = 100
    scene.render.fps = 24
    _make_pool_sky_world(scene, strength=0.04)
    _make_camera(scene, (0.0, -4.3, 3.35), (49.0, 0.0, 0.0), lens=35.0)

    basin = _make_pool_basin(scene)
    _make_pool_coping(scene)
    water = _make_quad("PoolWater", 2.0, 0.0, scene)
    pool_sun_d = bpy.data.lights.new("PoolSun", type="SUN")
    pool_sun_d.energy = 3.5
    pool_sun_d.use_temperature = True
    pool_sun_d.temperature = 5200.0
    pool_sun_o = bpy.data.objects.new("PoolSun", pool_sun_d)
    scene.collection.objects.link(pool_sun_o)
    pool_sun_o.rotation_euler = (math.radians(45.0), 0.0, math.radians(15.0))

    props = scene.hoy_water_caustics
    props.output_dir = str(bake_dir)
    props.last_manifest_path = str(bake_dir / "manifest.json")
    props.water_object = water
    props.floor_object = basin
    props.sun_object = pool_sun_o
    props.projection_mode = "GOBO_PLUS_ABSORPTION"
    props.caustic_strength = 1.0
    props.absorption_rgb = (0.22, 0.055, 0.035)
    props.absorption_density = 1.0
    props.gobo_auto_sharpness = True
    props.gobo_spread_deg = 0.25
    props.apply_h3_cycles_preset = True
    _require_finished(bpy.ops.hoy_water.apply_water_caustic_rig(), "apply_water_caustic_rig")
    pool_gobo = _find_managed_gobo(water)
    meta["gobo_spread_deg_actual"] = math.degrees(float(pool_gobo.data.spread))

    # 3-seed Frame-1 noise renders (un-denoised, compositor off).
    scene.frame_set(1)
    for seed in (101, 202, 303):
        _render_raw_exr(scene, out_dir / f"frame1_seed{seed}.exr", seed=seed)

    # Full 56-frame animation: raw linear EXR via compositor + AgX 8-bit PNG main output.
    scene.render.use_compositing = True
    _setup_raw_exr_compositor(scene, out_dir, prefix="linear_raw_")
    scene.cycles.use_denoising = True
    scene.cycles.denoising_use_gpu = True
    scene.cycles.denoising_prefilter = "FAST"
    bpy.context.view_layer.cycles.use_denoising = True
    scene.render.use_persistent_data = True
    img_s = scene.render.image_settings
    if hasattr(img_s, "media_type"):
        img_s.media_type = "IMAGE"
    img_s.file_format = "PNG"
    img_s.color_depth = "8"
    scene.view_settings.view_transform = "AgX"
    scene.frame_start = 1
    scene.frame_end = int(args.num_frames)
    scene.render.filepath = str(out_dir / "frame_")
    bpy.ops.render.render(animation=True)
    _CYCLES_REPORT_COUNT += int(args.num_frames)

    # Frame-28 shadow-bypass A/B (un-denoised, compositor off).
    scene.render.use_compositing = False
    scene.frame_set(min(28, int(args.num_frames)))
    water_mat = water.material_slots[0].material if water.material_slots else None
    if water_mat is None or water_mat.node_tree is None:
        raise RuntimeError("Missing water material node_tree for shadow-bypass A/B")
    bypass_node = water_mat.node_tree.nodes.get("HoY_ShadowBypassEnable")
    if bypass_node is None:
        raise RuntimeError("Missing HoY_ShadowBypassEnable node on water material")
    bypass_node.outputs[0].default_value = 1.0
    water_mat.node_tree.update_tag()
    water_mat.update_tag()
    _render_raw_exr(scene, out_dir / "frame28_shadow_bypass_on.exr", seed=101)
    bypass_node.outputs[0].default_value = 0.0
    water_mat.node_tree.update_tag()
    water_mat.update_tag()
    _render_raw_exr(scene, out_dir / "frame28_shadow_bypass_off.exr", seed=101)
    bypass_node.outputs[0].default_value = 1.0
    water_mat.node_tree.update_tag()
    water_mat.update_tag()

    _encode_vse_mp4(
        out_dir,
        out_dir / "stage3_pool_56f.mp4",
        int(args.num_frames),
        size=int(args.resolution),
        fps=24,
    )

    meta["expected_cycles_reports"] = int(_CYCLES_REPORT_COUNT)
    (out_dir / "stage3_scene_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8", newline="\n"
    )
    print("STAGE3_SCENE_OK", json.dumps(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
