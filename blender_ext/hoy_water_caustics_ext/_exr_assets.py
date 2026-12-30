"""EXR sequence loading, OpenImageIO manifest preflight, and water surface height sampling."""

from __future__ import annotations

import logging
import math
from pathlib import Path

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np

_log = logging.getLogger(__name__)

_KEY_IMG_RIG_ID = "hoy_water_rig_id"
_LEGACY_RIPPLE_INPUTS = frozenset({
    "Geometry",
    "Stiffness",
    "Damping",
    "Drop Amplitude",
    "Drop Radius",
    "Pulse Freq Hz",
    "Use Ambient Pulse",
    "Emitter Object",
})


def _set_colorspace(img, preferred: str, fallback: str = "Non-Color") -> None:
    cs = img.colorspace_settings
    try:
        cs.name = preferred
    except (TypeError, ValueError):
        try:
            cs.name = fallback
        except (TypeError, ValueError) as exc:
            _log.debug("Failed setting image colorspace '%s'/'%s': %s", preferred, fallback, exc)


def configure_image_user(
    image_user,
    *,
    start_frame: int,
    num_frames: int,
    is_loop: bool,
) -> None:
    image_user.frame_start = int(start_frame)
    image_user.frame_offset = int(start_frame) - 1
    image_user.frame_duration = int(num_frames)
    image_user.use_auto_refresh = True
    image_user.use_cyclic = bool(is_loop)


def _load_or_refresh_exr_image(
    image_name: str,
    filepath: str,
    *,
    source: str,
    colorspace: str,
    kind: str,
    rig_id: str | None = None,
    owner_obj=None,
):
    existing = bpy.data.images.get(image_name)
    can_reuse = (
        existing is not None
        and bool(existing.get("hoy_water_managed_seq"))
        and (rig_id is None or existing.get(_KEY_IMG_RIG_ID) == str(rig_id))
        and (owner_obj is None or existing.get("hoy_water_owner_obj") in (None, owner_obj))
    )
    if can_reuse:
        img = existing
        img.filepath = filepath
    else:
        img = bpy.data.images.load(filepath, check_existing=False)
        img.name = image_name

    img.source = source
    _set_colorspace(img, colorspace, "Non-Color")
    img["hoy_water_managed_seq"] = True
    img["hoy_water_seq_kind"] = str(kind)
    if rig_id is not None:
        img[_KEY_IMG_RIG_ID] = str(rig_id)
    if owner_obj is not None:
        img["hoy_water_owner_obj"] = owner_obj
    img.reload()
    return img


def load_or_refresh_exr_sequence(
    image_name: str,
    first_frame_path: str | Path,
    *,
    start_frame: int,
    num_frames: int,
    is_loop: bool,
    kind: str = "caustics",
    rig_id: str | None = None,
    owner_obj=None,
):
    """Load or refresh a managed EXR image sequence datablock."""
    del start_frame, num_frames, is_loop
    colorspace = "Non-Color" if kind in ("height", "normal", "foam") else "Linear Rec.709"
    return _load_or_refresh_exr_image(
        image_name,
        str(Path(first_frame_path).resolve()),
        source="SEQUENCE",
        colorspace=colorspace,
        kind=kind,
        rig_id=rig_id,
        owner_obj=owner_obj,
    )


def load_or_refresh_exr_single(
    image_name: str,
    filepath: str | Path,
    *,
    kind: str = "surface_height",
    rig_id: str | None = None,
    owner_obj=None,
):
    """Load or refresh a managed static single-frame EXR image datablock."""
    return _load_or_refresh_exr_image(
        image_name,
        str(Path(filepath).resolve()),
        source="FILE",
        colorspace="Non-Color",
        kind=kind,
        rig_id=rig_id,
        owner_obj=owner_obj,
    )


def reload_managed_sequence_images() -> int:
    """Reload all managed EXR sequence datablocks after a rebake."""
    count = 0
    for img in bpy.data.images:
        if img.get("hoy_water_managed_seq"):
            try:
                img.reload()
                count += 1
            except RuntimeError as exc:
                _log.debug("Failed reloading managed image '%s': %s", img.name, exc)
    return count


def _catmull_rom_weights(t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t2 = t * t
    t3 = t2 * t
    w0 = 0.5 * (-t + 2.0 * t2 - t3)
    w1 = 0.5 * (2.0 - 5.0 * t2 + 3.0 * t3)
    w2 = 0.5 * (t + 4.0 * t2 - 3.0 * t3)
    w3 = 0.5 * (-t2 + t3)
    return w0, w1, w2, w3


def _extrapolate_ghost_side(
    arr: np.ndarray,
    vals: np.ndarray,
    idx: np.ndarray,
    mask: np.ndarray,
    n: int,
    *,
    axis: int,
    high_side: bool,
) -> None:
    if not np.any(mask) or n < 2:
        return
    if high_side:
        v0 = np.take(arr, n - 1, axis=axis)
        v1 = np.take(arr, n - 2, axis=axis)
        v2 = np.take(arr, n - 3, axis=axis) if n >= 3 else None
    else:
        v0 = np.take(arr, 0, axis=axis)
        v1 = np.take(arr, 1, axis=axis)
        v2 = np.take(arr, 2, axis=axis) if n >= 3 else None

    s0 = v1 - v0
    if v2 is None:
        for pos in np.nonzero(mask)[0]:
            x = float(idx[pos] - (n - 1)) if high_side else float(idx[pos])
            slc = [slice(None)] * arr.ndim
            slc[axis] = pos
            vals[tuple(slc)] = v0 + x * s0
        return

    s1 = v2 - v1
    a0 = np.abs(s0)
    a1 = np.abs(s1)
    jump_col0 = (a0 > 0.05) & (a0 > 3.0 * a1)
    jump_col1 = (~jump_col0) & (a1 > 0.05) & (a1 > 3.0 * a0)
    c1 = -1.5 * v0 + 2.0 * v1 - 0.5 * v2
    c2 = 0.5 * v0 - v1 + 0.5 * v2
    for pos in np.nonzero(mask)[0]:
        x = float((n - 1) - idx[pos]) if high_side else float(idx[pos])
        quad_val = v0 + x * c1 + (x * x) * c2
        lin_val = v0 + x * s0
        out_slice = np.where(jump_col0, v0, np.where(jump_col1, lin_val, quad_val))
        slc = [slice(None)] * arr.ndim
        slc[axis] = pos
        vals[tuple(slc)] = out_slice


def _sample_ghost_1d(arr: np.ndarray, idx: np.ndarray, n: int, *, axis: int, periodic: bool) -> np.ndarray:
    if periodic:
        return np.take(arr, idx % n, axis=axis)
    clamped = np.clip(idx, 0, n - 1)
    vals = np.take(arr, clamped, axis=axis)
    _extrapolate_ghost_side(arr, vals, idx, idx < 0, n, axis=axis, high_side=False)
    _extrapolate_ghost_side(arr, vals, idx, idx >= n, n, axis=axis, high_side=True)
    return vals


def _bicubic_upsample_2d(src: np.ndarray, out_r: int, *, mode: str = "bounded") -> np.ndarray:
    sr, sc = src.shape
    if sr == out_r and sc == out_r:
        return src.astype(np.float32, copy=False)
    periodic = mode == "periodic"
    coords = (np.arange(out_r, dtype=np.float64) + 0.5) * (float(sr) / float(out_r)) - 0.5
    i_base = np.floor(coords).astype(np.int64)
    t = coords - i_base
    w0, w1, w2, w3 = _catmull_rom_weights(t)
    s64 = src.astype(np.float64, copy=False)

    r0 = _sample_ghost_1d(s64, i_base - 1, sr, axis=0, periodic=periodic)
    r1 = _sample_ghost_1d(s64, i_base, sr, axis=0, periodic=periodic)
    r2 = _sample_ghost_1d(s64, i_base + 1, sr, axis=0, periodic=periodic)
    r3 = _sample_ghost_1d(s64, i_base + 2, sr, axis=0, periodic=periodic)
    row_interp = r0 * w0[:, None] + r1 * w1[:, None] + r2 * w2[:, None] + r3 * w3[:, None]

    c0 = _sample_ghost_1d(row_interp, i_base - 1, sc, axis=1, periodic=periodic)
    c1 = _sample_ghost_1d(row_interp, i_base, sc, axis=1, periodic=periodic)
    c2 = _sample_ghost_1d(row_interp, i_base + 1, sc, axis=1, periodic=periodic)
    c3 = _sample_ghost_1d(row_interp, i_base + 2, sc, axis=1, periodic=periodic)
    out = c0 * w0[None, :] + c1 * w1[None, :] + c2 * w2[None, :] + c3 * w3[None, :]
    return out.astype(np.float32)


def _is_exact_int(val) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_finite_real(val) -> bool:
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(float(val))
    )


def _validate_manifest_config(cfg: dict, start_frame: int, num_frames: int) -> int:
    raw_res = cfg.get("resolution")
    if not _is_exact_int(raw_res) or raw_res <= 0:
        raise ValueError(f"Manifest config.resolution must be a positive integer (got {raw_res!r}).")
    if "domain_size_m" in cfg and (
        not _is_finite_real(cfg.get("domain_size_m")) or float(cfg["domain_size_m"]) <= 0.0
    ):
        raise ValueError(
            f"Manifest config.domain_size_m must be finite and > 0 (got {cfg.get('domain_size_m')!r})."
        )
    if "sun_dir" in cfg:
        raw_sd = cfg.get("sun_dir")
        if (
            not isinstance(raw_sd, (list, tuple))
            or len(raw_sd) != 3
            or any(not _is_finite_real(c) for c in raw_sd)
        ):
            raise ValueError(f"Manifest config.sun_dir must be a 3-element finite vector (got {raw_sd!r}).")
    if "start_frame" in cfg and (
        not _is_exact_int(cfg["start_frame"]) or int(cfg["start_frame"]) != start_frame
    ):
        raise ValueError(f"Manifest config.start_frame ({cfg['start_frame']!r}) != files.start_frame ({start_frame}).")
    if "num_frames" in cfg and (
        not _is_exact_int(cfg["num_frames"]) or int(cfg["num_frames"]) != num_frames
    ):
        raise ValueError(f"Manifest config.num_frames ({cfg['num_frames']!r}) != files.num_frames ({num_frames}).")
    return int(raw_res)


def _validate_manifest_header(manifest: dict) -> tuple[str, int, int, int, int, dict]:
    if not isinstance(manifest, dict):
        raise ValueError("Manifest must be a dict.")
    files = manifest.get("files")
    cfg = manifest.get("config")
    if not isinstance(files, dict) or not isinstance(cfg, dict):
        raise ValueError("Manifest must contain dict 'files' and 'config' sections.")
    raw_gen = manifest.get("generation_id")
    if not isinstance(raw_gen, str) or not raw_gen.strip():
        raise ValueError("Manifest is missing required non-empty string generation_id.")
    raw_sf = files.get("start_frame")
    raw_nf = files.get("num_frames")
    if not _is_exact_int(raw_sf):
        raise ValueError("Manifest files.start_frame must be an integer.")
    if not _is_exact_int(raw_nf) or raw_nf < 1:
        raise ValueError(f"Manifest files.num_frames must be an integer >= 1 (got {raw_nf!r}).")
    start_frame = int(raw_sf)
    num_frames = int(raw_nf)
    end_frame = start_frame + num_frames - 1
    if "end_frame" in files and (
        not _is_exact_int(files["end_frame"]) or int(files["end_frame"]) != end_frame
    ):
        raise ValueError(f"Manifest files.end_frame ({files['end_frame']!r}) != {end_frame}.")
    for bool_key in ("bathymetry_used", "surface_height_used", "foam_used"):
        if bool_key in files and not isinstance(files[bool_key], bool):
            raise ValueError(f"Manifest files.{bool_key} must be a boolean (got {files[bool_key]!r}).")
    res = _validate_manifest_config(cfg, start_frame, num_frames)
    return raw_gen.strip(), res, start_frame, num_frames, end_frame, files


def _validate_exr_file(
    oiio,
    path: Path,
    *,
    res: int,
    gen_id: str,
    expected_ch: int,
    expected_names: tuple[str, ...],
    expected_kind: str,
    expected_frame: int | None = None,
) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Declared EXR asset is missing: {path}")
    inp = oiio.ImageInput.open(str(path))
    if inp is None:
        raise RuntimeError(f"Unreadable EXR asset {path}: {oiio.geterror() or 'open failed'}")
    try:
        if inp.format_name() != "openexr":
            raise ValueError(f"Asset {path} must be OpenEXR (got {inp.format_name()!r}).")
        spec = inp.spec()
        if res > 0 and (int(spec.width) != res or int(spec.height) != res):
            raise ValueError(f"EXR asset {path} dimensions {spec.width}x{spec.height} != {res}x{res}.")
        if int(spec.nchannels) != expected_ch:
            raise ValueError(f"EXR asset {path} has {spec.nchannels} channel(s); expected {expected_ch}.")
        ch_names = tuple(spec.channelnames)
        if ch_names != expected_names:
            raise ValueError(f"EXR asset {path} channels {ch_names!r} != expected {expected_names!r}.")
        file_gen = spec.get_string_attribute("hoy:generation_id")
        if not file_gen or (gen_id and file_gen != gen_id):
            raise ValueError(f"EXR asset {path} generation_id {file_gen!r} != manifest {gen_id!r}.")
        file_kind = spec.get_string_attribute("hoy:channel_kind")
        if file_kind != expected_kind:
            raise ValueError(f"EXR asset {path} channel_kind {file_kind!r} != expected {expected_kind!r}.")
        if expected_frame is not None:
            frame_param = next((p for p in spec.extra_attribs if p.name == "hoy:frame"), None)
            if frame_param is None or frame_param.type != oiio.INT:
                raise ValueError(
                    f"EXR asset {path} missing integer hoy:frame attribute (expected {expected_frame})."
                )
            file_frame = int(frame_param.value)
            if file_frame != int(expected_frame):
                raise ValueError(f"EXR asset {path} hoy:frame {file_frame} != expected {expected_frame}.")
    finally:
        inp.close()


def validate_declared_exr_assets(
    seq_dir: str | Path,
    manifest: dict,
    *,
    require_foam: bool = False,
) -> None:
    """Read-only OpenImageIO preflight validating all declared EXR assets before scene mutation."""
    import OpenImageIO as oiio

    root = Path(seq_dir)
    gen_id, res, start_frame, _num_frames, end_frame, files = _validate_manifest_header(manifest)

    for fr in range(start_frame, end_frame + 1):
        _validate_exr_file(
            oiio, root / (files["height_pattern"] % fr),
            res=res, gen_id=gen_id, expected_ch=1, expected_names=("Y",),
            expected_kind="height", expected_frame=fr,
        )
        _validate_exr_file(
            oiio, root / (files["normal_pattern"] % fr),
            res=res, gen_id=gen_id, expected_ch=3, expected_names=("R", "G", "B"),
            expected_kind="normal", expected_frame=fr,
        )
        _validate_exr_file(
            oiio, root / (files["caustics_pattern"] % fr),
            res=res, gen_id=gen_id, expected_ch=3, expected_names=("R", "G", "B"),
            expected_kind="caustics", expected_frame=fr,
        )

    if files.get("surface_height_used"):
        sh_name = files.get("surface_height_file")
        if not sh_name:
            raise ValueError("Manifest sets surface_height_used=true with no surface_height_file.")
        _validate_exr_file(
            oiio, root / sh_name,
            res=res, gen_id=gen_id, expected_ch=1, expected_names=("Y",),
            expected_kind="surface_height", expected_frame=None,
        )

    foam_used = bool(files.get("foam_used", False))
    if require_foam and not foam_used:
        raise ValueError("Selected bake manifest has no foam sequence; enable Foam and rebake first.")
    if foam_used:
        foam_pat = files.get("foam_pattern")
        if not foam_pat:
            raise ValueError("Manifest sets foam_used=true with no foam_pattern.")
        for fr in range(start_frame, end_frame + 1):
            _validate_exr_file(
                oiio, root / (foam_pat % fr),
                res=res, gen_id=gen_id, expected_ch=3, expected_names=("R", "G", "B"),
                expected_kind="foam", expected_frame=fr,
            )


def _is_managed_or_legacy_gn_group(ng) -> bool:
    if ng is None:
        return False
    if bool(ng.get("hoy_water_managed_ng")):
        return True
    name = str(getattr(ng, "name", ""))
    if name == "HoY_GN_Ripples" or name.startswith("HoY_GN_Ripples."):
        in_names = {
            item.name
            for item in ng.interface.items_tree
            if getattr(item, "in_out", None) == "INPUT"
        }
        return _LEGACY_RIPPLE_INPUTS.issubset(in_names)
    return False


def _eval_surface_bvh(water_obj, center_xy, depsgraph, sn):
    hidden_mods: list[tuple[object, bool]] = []
    try:
        for mod in water_obj.modifiers:
            ng = getattr(mod, "node_group", None)
            if mod.type == "NODES" and _is_managed_or_legacy_gn_group(ng) and mod.show_viewport:
                hidden_mods.append((mod, True))
                mod.show_viewport = False

        if hidden_mods or depsgraph is None:
            if getattr(bpy.context, "view_layer", None) is not None:
                bpy.context.view_layer.update()
            depsgraph = bpy.context.evaluated_depsgraph_get()
        if center_xy is not None:
            cx, cy, z_water = sn.resolve_domain_center_and_z(
                water_obj, center_xy=center_xy, depsgraph=depsgraph
            )
        else:
            cx, cy, z_water = sn._world_domain_center_and_z(water_obj)
        eval_obj = water_obj.evaluated_get(depsgraph)
        mesh = eval_obj.to_mesh()
        try:
            if len(mesh.vertices) == 0:
                return None, cx, cy, z_water, 0.0
            mw = eval_obj.matrix_world
            world_verts = [mw @ v.co for v in mesh.vertices]
            z_vals = [v.z for v in world_verts]
            z_min, z_max = min(z_vals), max(z_vals)
            if (z_max - z_min) <= 1e-3:
                return None, cx, cy, z_water, z_max
            polys = [tuple(p.vertices) for p in mesh.polygons]
            if not polys:
                raise ValueError(f"Non-planar water mesh '{water_obj.name}' has no polygons to sample.")
            return BVHTree.FromPolygons(world_verts, polys), cx, cy, z_water, z_max
        finally:
            eval_obj.to_mesh_clear()
    finally:
        for mod, prev_vis in hidden_mods:
            mod.show_viewport = prev_vis
        if hidden_mods and getattr(bpy.context, "view_layer", None) is not None:
            bpy.context.view_layer.update()


def _sample_bvh_grid(bvh, sample_r: int, cx: float, cy: float, z_water: float, z_max: float, domain_l: float):
    sampled = np.zeros((sample_r, sample_r), dtype=np.float32)
    hit_zs: list[float] = []
    origin_z = z_max + 1.0
    ray_dir = Vector((0.0, 0.0, -1.0))
    half_l = 0.5 * domain_l
    inv_sr = 1.0 / float(sample_r)
    for row in range(sample_r):
        y_w = cy + (0.5 - (row + 0.5) * inv_sr) * domain_l
        for col in range(sample_r):
            x_w = cx + (-half_l + (col + 0.5) * inv_sr * domain_l)
            hit_loc, _hn, _hi, _hd = bvh.ray_cast(Vector((x_w, y_w, origin_z)), ray_dir)
            if hit_loc is not None:
                z_off = float(hit_loc.z - z_water)
                sampled[row, col] = z_off
                hit_zs.append(z_off)
            else:
                nearest_loc, _nn, _ni, _nd = bvh.find_nearest(Vector((x_w, y_w, z_max)))
                if nearest_loc is not None:
                    sampled[row, col] = float(nearest_loc.z - z_water)
    return sampled, hit_zs


def sample_mesh_surface_height(
    water_obj,
    *,
    resolution: int,
    domain_size_m: float,
    mode: str = "bounded",
    center_xy: tuple[float, float] | None = None,
    depsgraph=None,
) -> tuple[np.ndarray, float, float, float, bool]:
    """Sample world-space Z elevation offsets relative to waterline on the (R, R) grid."""
    from . import shader_nodes as sn

    r = int(resolution)
    if r <= 0:
        raise ValueError(f"resolution must be positive, got {resolution!r}")
    domain_l = float(domain_size_m)
    if not math.isfinite(domain_l) or domain_l <= 0.0:
        raise ValueError(f"domain_size_m must be finite and positive, got {domain_size_m!r}")
    if water_obj is None or water_obj.type != "MESH":
        raise ValueError("water_obj must be a valid Mesh object.")

    bvh, cx, cy, z_water, z_max = _eval_surface_bvh(water_obj, center_xy, depsgraph, sn)
    if bvh is None:
        return np.zeros((r, r), dtype=np.float32), cx, cy, z_water, False

    sampled, hit_zs = _sample_bvh_grid(bvh, min(r, 256), cx, cy, z_water, z_max, domain_l)
    if hit_zs:
        if (max(hit_zs) - min(hit_zs)) <= 1e-3:
            return np.zeros((r, r), dtype=np.float32), cx, cy, z_water + max(hit_zs), False
        return _bicubic_upsample_2d(sampled, r, mode=mode), cx, cy, z_water, True

    if float(np.max(sampled) - np.min(sampled)) <= 1e-3:
        return np.zeros((r, r), dtype=np.float32), cx, cy, z_water + float(np.max(sampled)), False
    return _bicubic_upsample_2d(sampled, r, mode=mode), cx, cy, z_water, True
