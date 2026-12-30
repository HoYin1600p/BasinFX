"""Cycles water shader, sharp adaptive AREA gobo, Beer-Lambert floor, and rig assembly."""

from __future__ import annotations

import math
from pathlib import Path

import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
import numpy as np

from . import _light_linking as ll_mod
from . import _rig_ownership as own_mod

NODE_SHADOW_BYPASS = "HoY_ShadowBypassEnable"
NODE_CAUSTIC_STRENGTH = "HoY_CausticStrength"
NODE_WATER_CAUSTIC_STRENGTH = "HoY_Water_Caustic_Strength"
NODE_CAUSTIC_GOLDEN_MIX = "HoY_Caustic_Golden_Mix"
NODE_CAUSTIC_SHIFT_X = "HoY_Caustic_Shift_X"
NODE_CAUSTIC_SHIFT_Y = "HoY_Caustic_Shift_Y"
NODE_CAUSTIC_SHIFT2_X = "HoY_Caustic_Shift2_X"
NODE_CAUSTIC_SHIFT2_Y = "HoY_Caustic_Shift2_Y"
NODE_CAUSTIC_CONTRAST = "HoY_Caustic_Contrast"
NODE_CAUSTIC_CAMERA_MAX_PEAK = "HoY_Caustic_Camera_Max_Peak"
NODE_ABSORPTION_RGB = "HoY_AbsorptionRGB"
NODE_ABSORPTION_DENSITY = "HoY_AbsorptionDensity"
MIN_GPU_SAFE_SPREAD_DEG = 0.25
_MIN_NEG_SZ = 0.05  # Matches hoy_water_caustics.config._MIN_SUN_NEG_Z (~2.866 deg).
_GOBO_MIN_NEG_SZ = 0.05  # Numerical denominator floor for gobo distance/spread projection.
_MAX_XY_LEN = math.sqrt(1.0 - _MIN_NEG_SZ * _MIN_NEG_SZ)
_KEY_MAT_RIG_ID = "hoy_water_rig_id"
_KEY_IMG_RIG_ID = "hoy_water_rig_id"

_MANAGED_IMG_PREFIX = "hoy_wc_seq_"
_PROJECTION_MODES = ("GOBO_PLUS_ABSORPTION", "LIGHT_GOBO", "SHADER_PROJECTION")
_WATER_SHADER_STYLES = ("GLASS", "REFRACTION")


def resolve_domain_center_and_z(
    water_obj,
    *,
    center_xy: tuple[float, float] | None = None,
    use_top_z: bool = False,
    depsgraph=None,
) -> tuple[float, float, float]:
    """Resolve world (cx, cy, z_water), optionally overriding (cx, cy) via vertical ray cast."""
    from . import _caustic_splice as cs_mod

    return cs_mod.resolve_domain_center_and_z(
        water_obj, center_xy=center_xy, use_top_z=use_top_z, depsgraph=depsgraph
    )


def ensure_open_water_upward_normals(water_obj, *, fix: bool = False) -> dict:
    """Detect (and optionally flip) inverted open-sheet water components to +Z world normal."""
    from . import _caustic_splice as cs_mod

    return cs_mod.ensure_open_water_upward_normals(water_obj, fix=fix)


def build_spliced_water_material(*args, **kwargs):
    """Clone canonical water material and splice BasinFX normals/displacement/foam/bypass."""
    from . import _caustic_splice as cs_mod

    return cs_mod.build_spliced_water_material(*args, **kwargs)


def sync_caustic_lighting_controls(*args, **kwargs) -> dict:
    """Synchronize managed caustic rig controls & gobos to a lighting preset."""
    from . import _lighting_sync as ls_mod

    return ls_mod.sync_caustic_lighting_controls(*args, **kwargs)


def _ensure_node_tree(id_block):
    """Return node_tree without accessing .use_nodes when node_tree already exists."""
    nt = getattr(id_block, "node_tree", None)
    if nt is not None:
        return nt
    if hasattr(id_block, "use_nodes"):
        id_block.use_nodes = True
    return id_block.node_tree


def _clear_node_tree(nt) -> None:
    nt.nodes.clear()


def _sock_by_name_type(sockets, name: str, sock_type: str):
    for s in sockets:
        if s.name == name and s.type == sock_type:
            return s
    for s in sockets:
        if s.name == name:
            return s
    raise KeyError(f"Socket '{name}' ({sock_type}) not found")


def _new_math(nt, op: str, *, location=(0, 0), clamp: bool = False):
    node = nt.nodes.new("ShaderNodeMath")
    node.operation = op
    node.use_clamp = clamp
    node.location = location
    return node


def _new_mix_rgba(nt, *, location=(0, 0), clamp_factor: bool = True):
    node = nt.nodes.new("ShaderNodeMix")
    node.data_type = "RGBA"
    node.clamp_factor = clamp_factor
    node.location = location
    return node


def _set_colorspace(img, preferred: str, fallback: str = "Non-Color") -> None:
    cs = img.colorspace_settings
    try:
        cs.name = preferred
    except (TypeError, ValueError):
        try:
            cs.name = fallback
        except (TypeError, ValueError):
            pass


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


def _get_or_create_managed_material(existing_mat, fallback_name: str, rig_id: str | None):
    """Reuse existing_mat only when owned by rig_id; never clobber user datablocks by name."""
    if existing_mat is not None:
        if rig_id is None or existing_mat.get(_KEY_MAT_RIG_ID) == rig_id:
            if rig_id is not None:
                existing_mat[_KEY_MAT_RIG_ID] = rig_id
            return existing_mat
    mat = bpy.data.materials.new(fallback_name)
    if rig_id is not None:
        mat[_KEY_MAT_RIG_ID] = rig_id
    return mat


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
    del start_frame, num_frames, is_loop  # Applied per-node on image_user; sequence metadata lives on image.
    filepath = str(Path(first_frame_path).resolve())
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

    img.source = "SEQUENCE"
    if kind in ("height", "normal", "foam"):
        _set_colorspace(img, "Non-Color", "Non-Color")
    else:
        _set_colorspace(img, "Linear Rec.709", "Non-Color")
    img["hoy_water_managed_seq"] = True
    img["hoy_water_seq_kind"] = str(kind)
    if rig_id is not None:
        img[_KEY_IMG_RIG_ID] = str(rig_id)
    if owner_obj is not None:
        img["hoy_water_owner_obj"] = owner_obj
    img.reload()
    return img


def load_or_refresh_exr_single(
    image_name: str,
    filepath: str | Path,
    *,
    kind: str = "surface_height",
    rig_id: str | None = None,
    owner_obj=None,
):
    """Load or refresh a managed static single-frame EXR image datablock."""
    resolved = str(Path(filepath).resolve())
    existing = bpy.data.images.get(image_name)
    can_reuse = (
        existing is not None
        and bool(existing.get("hoy_water_managed_seq"))
        and (rig_id is None or existing.get(_KEY_IMG_RIG_ID) == str(rig_id))
        and (owner_obj is None or existing.get("hoy_water_owner_obj") in (None, owner_obj))
    )
    if can_reuse:
        img = existing
        img.filepath = resolved
    else:
        img = bpy.data.images.load(resolved, check_existing=False)
        img.name = image_name

    img.source = "FILE"
    _set_colorspace(img, "Non-Color", "Non-Color")
    img["hoy_water_managed_seq"] = True
    img["hoy_water_seq_kind"] = str(kind)
    if rig_id is not None:
        img[_KEY_IMG_RIG_ID] = str(rig_id)
    if owner_obj is not None:
        img["hoy_water_owner_obj"] = owner_obj
    img.reload()
    return img


def _catmull_rom_weights(t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t2 = t * t
    t3 = t2 * t
    w0 = 0.5 * (-t + 2.0 * t2 - t3)
    w1 = 0.5 * (2.0 - 5.0 * t2 + 3.0 * t3)
    w2 = 0.5 * (t + 4.0 * t2 - 3.0 * t3)
    w3 = 0.5 * (-t2 + t3)
    return w0, w1, w2, w3


def _sample_ghost_1d(arr: np.ndarray, idx: np.ndarray, n: int, *, axis: int, periodic: bool) -> np.ndarray:
    if periodic:
        return np.take(arr, idx % n, axis=axis)
    # Discontinuity-aware quadratic Lagrange ghost extrapolation past outermost coarse pixel
    # centers: uses a 3-sample stencil + absolute jump floor so smooth extrema (phase-shifted
    # wave crests/troughs) stay quadratic while sharp edge steps (0, 0.30, 0.30 or 0, 0.30, 0.34)
    # fall back cleanly without manufacturing dry borders.
    lo_mask = idx < 0
    hi_mask = idx >= n
    clamped = np.clip(idx, 0, n - 1)
    vals = np.take(arr, clamped, axis=axis)
    if np.any(lo_mask) and n >= 2:
        v0 = np.take(arr, 0, axis=axis)
        v1 = np.take(arr, 1, axis=axis)
        if n >= 3:
            v2 = np.take(arr, 2, axis=axis)
            s0 = v1 - v0
            s1 = v2 - v1
            a0 = np.abs(s0)
            a1 = np.abs(s1)
            jump_col0 = (a0 > 0.05) & (a0 > 3.0 * a1)
            jump_col1 = (~jump_col0) & (a1 > 0.05) & (a1 > 3.0 * a0)
            c1 = -1.5 * v0 + 2.0 * v1 - 0.5 * v2
            c2 = 0.5 * v0 - v1 + 0.5 * v2
            for pos in np.nonzero(lo_mask)[0]:
                x = float(idx[pos])
                quad_val = v0 + x * c1 + (x * x) * c2
                lin_val = v0 + x * s0
                out_slice = np.where(jump_col0, v0, np.where(jump_col1, lin_val, quad_val))
                slc = [slice(None)] * arr.ndim
                slc[axis] = pos
                vals[tuple(slc)] = out_slice
        else:
            slope_lo = v1 - v0
            for pos in np.nonzero(lo_mask)[0]:
                slc = [slice(None)] * arr.ndim
                slc[axis] = pos
                vals[tuple(slc)] = v0 + float(idx[pos]) * slope_lo
    if np.any(hi_mask) and n >= 2:
        vn1 = np.take(arr, n - 1, axis=axis)
        vn2 = np.take(arr, n - 2, axis=axis)
        if n >= 3:
            vn3 = np.take(arr, n - 3, axis=axis)
            s0 = vn2 - vn1
            s1 = vn3 - vn2
            a0 = np.abs(s0)
            a1 = np.abs(s1)
            jump_col0 = (a0 > 0.05) & (a0 > 3.0 * a1)
            jump_col1 = (~jump_col0) & (a1 > 0.05) & (a1 > 3.0 * a0)
            c1 = -1.5 * vn1 + 2.0 * vn2 - 0.5 * vn3
            c2 = 0.5 * vn1 - vn2 + 0.5 * vn3
            for pos in np.nonzero(hi_mask)[0]:
                x = float((n - 1) - idx[pos])
                quad_val = vn1 + x * c1 + (x * x) * c2
                lin_val = vn1 + x * s0
                out_slice = np.where(jump_col0, vn1, np.where(jump_col1, lin_val, quad_val))
                slc = [slice(None)] * arr.ndim
                slc[axis] = pos
                vals[tuple(slc)] = out_slice
        else:
            slope_hi = vn1 - vn2
            for pos in np.nonzero(hi_mask)[0]:
                slc = [slice(None)] * arr.ndim
                slc[axis] = pos
                vals[tuple(slc)] = vn1 + float(idx[pos] - (n - 1)) * slope_hi
    return vals


def _bicubic_upsample_2d(src: np.ndarray, out_r: int, *, mode: str = "bounded") -> np.ndarray:
    sr, sc = src.shape
    if sr == out_r and sc == out_r:
        return src.astype(np.float32, copy=False)
    periodic = mode == "periodic"
    # Pixel-center mapping preserves exact affine planes without flattening borders.
    coords = (np.arange(out_r, dtype=np.float64) + 0.5) * (float(sr) / float(out_r)) - 0.5
    i_base = np.floor(coords).astype(np.int64)
    t = coords - i_base
    w0, w1, w2, w3 = _catmull_rom_weights(t)
    s64 = src.astype(np.float64, copy=False)

    # Interpolate along rows (axis=0)
    r0 = _sample_ghost_1d(s64, i_base - 1, sr, axis=0, periodic=periodic)
    r1 = _sample_ghost_1d(s64, i_base, sr, axis=0, periodic=periodic)
    r2 = _sample_ghost_1d(s64, i_base + 1, sr, axis=0, periodic=periodic)
    r3 = _sample_ghost_1d(s64, i_base + 2, sr, axis=0, periodic=periodic)
    row_interp = (
        r0 * w0[:, None] + r1 * w1[:, None] + r2 * w2[:, None] + r3 * w3[:, None]
    )

    # Interpolate along columns (axis=1)
    c0 = _sample_ghost_1d(row_interp, i_base - 1, sc, axis=1, periodic=periodic)
    c1 = _sample_ghost_1d(row_interp, i_base, sc, axis=1, periodic=periodic)
    c2 = _sample_ghost_1d(row_interp, i_base + 1, sc, axis=1, periodic=periodic)
    c3 = _sample_ghost_1d(row_interp, i_base + 2, sc, axis=1, periodic=periodic)
    out = c0 * w0[None, :] + c1 * w1[None, :] + c2 * w2[None, :] + c3 * w3[None, :]
    # Intentionally do NOT hard-clamp to coarse stencil min/max: caustics depend on
    # second derivatives (d^2z/dx^2), and clamping flattens smooth wave crests/troughs
    # into C^0 kinks (~0.19 caustic spike at 1024^2).
    return out.astype(np.float32)


def validate_declared_exr_assets(
    seq_dir: str | Path,
    manifest: dict,
    *,
    require_foam: bool = False,
) -> None:
    """Read-only OpenImageIO preflight validating all declared EXR assets before scene mutation."""
    import OpenImageIO as oiio

    root = Path(seq_dir)
    if not isinstance(manifest, dict):
        raise ValueError("Manifest must be a dict.")
    files = manifest.get("files")
    cfg = manifest.get("config")
    if not isinstance(files, dict) or not isinstance(cfg, dict):
        raise ValueError("Manifest must contain dict 'files' and 'config' sections.")
    raw_gen = manifest.get("generation_id")
    if not isinstance(raw_gen, str) or not raw_gen.strip():
        raise ValueError("Manifest is missing required non-empty string generation_id.")
    gen_id = raw_gen.strip()
    raw_res = cfg.get("resolution")
    if not isinstance(raw_res, int) or isinstance(raw_res, bool) or raw_res <= 0:
        raise ValueError(f"Manifest config.resolution must be a positive integer (got {raw_res!r}).")
    res = int(raw_res)
    if "domain_size_m" in cfg:
        raw_dom = cfg.get("domain_size_m")
        if not isinstance(raw_dom, (int, float)) or isinstance(raw_dom, bool) or not math.isfinite(float(raw_dom)) or float(raw_dom) <= 0.0:
            raise ValueError(f"Manifest config.domain_size_m must be finite and > 0 (got {raw_dom!r}).")
    if "sun_dir" in cfg:
        raw_sd = cfg.get("sun_dir")
        if (
            not isinstance(raw_sd, (list, tuple))
            or len(raw_sd) != 3
            or any(not isinstance(c, (int, float)) or isinstance(c, bool) or not math.isfinite(float(c)) for c in raw_sd)
        ):
            raise ValueError(f"Manifest config.sun_dir must be a 3-element finite vector (got {raw_sd!r}).")
    raw_sf = files.get("start_frame")
    raw_nf = files.get("num_frames")
    if not isinstance(raw_sf, int) or isinstance(raw_sf, bool):
        raise ValueError("Manifest files.start_frame must be an integer.")
    if not isinstance(raw_nf, int) or isinstance(raw_nf, bool) or raw_nf < 1:
        raise ValueError(f"Manifest files.num_frames must be an integer >= 1 (got {raw_nf!r}).")
    start_frame = int(raw_sf)
    num_frames = int(raw_nf)
    end_frame = start_frame + num_frames - 1
    if "end_frame" in files:
        raw_ef = files.get("end_frame")
        if not isinstance(raw_ef, int) or isinstance(raw_ef, bool) or int(raw_ef) != end_frame:
            raise ValueError(f"Manifest files.end_frame ({raw_ef!r}) != {end_frame}.")
    if "start_frame" in cfg and (not isinstance(cfg["start_frame"], int) or isinstance(cfg["start_frame"], bool) or int(cfg["start_frame"]) != start_frame):
        raise ValueError(f"Manifest config.start_frame ({cfg['start_frame']!r}) != files.start_frame ({start_frame}).")
    if "num_frames" in cfg and (not isinstance(cfg["num_frames"], int) or isinstance(cfg["num_frames"], bool) or int(cfg["num_frames"]) != num_frames):
        raise ValueError(f"Manifest config.num_frames ({cfg['num_frames']!r}) != files.num_frames ({num_frames}).")
    for bool_key in ("bathymetry_used", "surface_height_used", "foam_used"):
        if bool_key in files and not isinstance(files[bool_key], bool):
            raise ValueError(f"Manifest files.{bool_key} must be a boolean (got {files[bool_key]!r}).")

    def _check_one(
        path: Path,
        expected_ch: int,
        expected_names: tuple[str, ...],
        expected_kind: str,
        *,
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
                raise ValueError(
                    f"EXR asset {path} dimensions {spec.width}x{spec.height} != {res}x{res}."
                )
            if int(spec.nchannels) != expected_ch:
                raise ValueError(
                    f"EXR asset {path} has {spec.nchannels} channel(s); expected {expected_ch}."
                )
            ch_names = tuple(spec.channelnames)
            if ch_names != expected_names:
                raise ValueError(
                    f"EXR asset {path} channels {ch_names!r} != expected {expected_names!r}."
                )
            file_gen = spec.get_string_attribute("hoy:generation_id")
            if not file_gen or (gen_id and file_gen != gen_id):
                raise ValueError(
                    f"EXR asset {path} generation_id {file_gen!r} != manifest {gen_id!r}."
                )
            file_kind = spec.get_string_attribute("hoy:channel_kind")
            if file_kind != expected_kind:
                raise ValueError(
                    f"EXR asset {path} channel_kind {file_kind!r} != expected {expected_kind!r}."
                )
            if expected_frame is not None:
                frame_param = next(
                    (p for p in spec.extra_attribs if p.name == "hoy:frame"),
                    None,
                )
                if frame_param is None or frame_param.type != oiio.INT:
                    raise ValueError(
                        f"EXR asset {path} missing integer hoy:frame attribute (expected {expected_frame})."
                    )
                file_frame = int(frame_param.value)
                if file_frame != int(expected_frame):
                    raise ValueError(
                        f"EXR asset {path} hoy:frame {file_frame} != expected {expected_frame}."
                    )
        finally:
            inp.close()

    # Validate every declared sequence frame for height/normal/caustics.
    for fr in range(start_frame, end_frame + 1):
        _check_one(root / (files["height_pattern"] % fr), 1, ("Y",), "height", expected_frame=fr)
        _check_one(root / (files["normal_pattern"] % fr), 3, ("R", "G", "B"), "normal", expected_frame=fr)
        _check_one(root / (files["caustics_pattern"] % fr), 3, ("R", "G", "B"), "caustics", expected_frame=fr)

    if files.get("surface_height_used"):
        sh_name = files.get("surface_height_file")
        if not sh_name:
            raise ValueError("Manifest sets surface_height_used=true with no surface_height_file.")
        _check_one(root / sh_name, 1, ("Y",), "surface_height", expected_frame=None)

    foam_used = bool(files.get("foam_used", False))
    if require_foam and not foam_used:
        raise ValueError("Selected bake manifest has no foam sequence; enable Foam and rebake first.")
    if foam_used:
        foam_pat = files.get("foam_pattern")
        if not foam_pat:
            raise ValueError("Manifest sets foam_used=true with no foam_pattern.")
        for fr in range(start_frame, end_frame + 1):
            _check_one(root / (foam_pat % fr), 3, ("R", "G", "B"), "foam", expected_frame=fr)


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


def sample_mesh_surface_height(
    water_obj,
    *,
    resolution: int,
    domain_size_m: float,
    mode: str = "bounded",
    center_xy: tuple[float, float] | None = None,
    depsgraph=None,
) -> tuple[np.ndarray, float, float, float, bool]:
    """Sample world-space Z elevation offsets relative to waterline on the (R, R) grid.

    Temporarily hides positively identified managed (or legacy HoY_GN_Ripples) GN modifiers
    during evaluation, determines non-planarity strictly from ray-cast top-surface hits
    (returning the true top face waterline for flat-topped thick volumes), and caps BVH
    sampling at 256x256 with bicubic Catmull-Rom upsampling and quadratic border extrapolation.
    Returns (z_offsets_f32 (R, R), cx, cy, z_water, is_non_planar).
    """
    r = int(resolution)
    if r <= 0:
        raise ValueError(f"resolution must be positive, got {resolution!r}")
    domain_l = float(domain_size_m)
    if not math.isfinite(domain_l) or domain_l <= 0.0:
        raise ValueError(f"domain_size_m must be finite and positive, got {domain_size_m!r}")
    if water_obj is None or water_obj.type != "MESH":
        raise ValueError("water_obj must be a valid Mesh object.")

    hidden_mods: list[tuple[object, bool]] = []
    try:
        for mod in water_obj.modifiers:
            ng = getattr(mod, "node_group", None)
            if mod.type == "NODES" and _is_managed_or_legacy_gn_group(ng):
                if mod.show_viewport:
                    hidden_mods.append((mod, True))
                    mod.show_viewport = False

        if hidden_mods or depsgraph is None:
            if getattr(bpy.context, "view_layer", None) is not None:
                bpy.context.view_layer.update()
            depsgraph = bpy.context.evaluated_depsgraph_get()
        if center_xy is not None:
            cx, cy, z_water = resolve_domain_center_and_z(
                water_obj, center_xy=center_xy, depsgraph=depsgraph
            )
        else:
            cx, cy, z_water = _world_domain_center_and_z(water_obj)
        eval_obj = water_obj.evaluated_get(depsgraph)
        mesh = eval_obj.to_mesh()
        try:
            if len(mesh.vertices) == 0:
                return np.zeros((r, r), dtype=np.float32), cx, cy, z_water, False
            mw = eval_obj.matrix_world
            world_verts = [mw @ v.co for v in mesh.vertices]
            z_vals = [v.z for v in world_verts]
            z_min = min(z_vals)
            z_max = max(z_vals)
            if (z_max - z_min) <= 1e-3:
                return np.zeros((r, r), dtype=np.float32), cx, cy, z_water, False
            polys = [tuple(p.vertices) for p in mesh.polygons]
            if not polys:
                raise ValueError(f"Non-planar water mesh '{water_obj.name}' has no polygons to sample.")
            bvh = BVHTree.FromPolygons(world_verts, polys)
        finally:
            eval_obj.to_mesh_clear()
    finally:
        for mod, prev_vis in hidden_mods:
            mod.show_viewport = prev_vis
        if hidden_mods and getattr(bpy.context, "view_layer", None) is not None:
            bpy.context.view_layer.update()

    sample_r = min(r, 256)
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
            hit_loc, _hit_n, _hit_idx, _hit_dist = bvh.ray_cast(
                Vector((x_w, y_w, origin_z)), ray_dir
            )
            if hit_loc is not None:
                z_off = float(hit_loc.z - z_water)
                sampled[row, col] = z_off
                hit_zs.append(z_off)
            else:
                nearest_loc, _nn, _ni, _nd = bvh.find_nearest(Vector((x_w, y_w, z_max)))
                if nearest_loc is not None:
                    sampled[row, col] = float(nearest_loc.z - z_water)

    if hit_zs:
        top_span = max(hit_zs) - min(hit_zs)
        if top_span <= 1e-3:
            top_z = z_water + max(hit_zs)
            return np.zeros((r, r), dtype=np.float32), cx, cy, top_z, False
        out = _bicubic_upsample_2d(sampled, r, mode=mode)
        return out, cx, cy, z_water, True

    val_span = float(np.max(sampled) - np.min(sampled))
    if val_span <= 1e-3:
        top_z = z_water + float(np.max(sampled))
        return np.zeros((r, r), dtype=np.float32), cx, cy, top_z, False
    out = _bicubic_upsample_2d(sampled, r, mode=mode)
    return out, cx, cy, z_water, True


def reload_managed_sequence_images() -> int:
    """Reload all managed EXR sequence datablocks after a rebake."""
    count = 0
    for img in bpy.data.images:
        if img.get("hoy_water_managed_seq"):
            try:
                img.reload()
                count += 1
            except RuntimeError:
                pass
    return count


def configure_h3_safe_cycles(scene, *, cpu_only: bool = False) -> None:
    """Apply Cycles settings suitable for reproducible linear HDR water caustic renders."""
    scene.render.engine = "CYCLES"

    for owner in (scene.render, scene.cycles):
        if hasattr(owner, "use_texture_cache"):
            owner.use_texture_cache = False
        if hasattr(owner, "use_auto_generate_texture_cache"):
            owner.use_auto_generate_texture_cache = False
        if hasattr(owner, "use_persistent_data"):
            owner.use_persistent_data = True

    img_settings = scene.render.image_settings
    if hasattr(img_settings, "compression"):
        img_settings.compression = 0

    cycles = scene.cycles
    if hasattr(cycles, "caustics_reflective"):
        cycles.caustics_reflective = False
    if hasattr(cycles, "caustics_refractive"):
        cycles.caustics_refractive = False
    if hasattr(cycles, "use_denoising"):
        cycles.use_denoising = True
    if hasattr(cycles, "denoiser"):
        try:
            cycles.denoiser = "OPENIMAGEDENOISE"
        except (TypeError, ValueError):
            pass
    if hasattr(cycles, "denoising_prefilter"):
        try:
            cycles.denoising_prefilter = "FAST"
        except (TypeError, ValueError):
            pass
    if hasattr(cycles, "denoising_use_gpu"):
        cycles.denoising_use_gpu = not bool(cpu_only)

    try:
        scene.view_settings.view_transform = "AgX"
    except (TypeError, ValueError):
        try:
            scene.view_settings.view_transform = "Standard"
        except (TypeError, ValueError):
            pass


def _world_bbox_corners(obj) -> list[Vector]:
    mw = obj.matrix_world
    return [mw @ Vector(corner) for corner in obj.bound_box]


def _world_domain_center_and_z(water_obj, *, use_top_z: bool = False) -> tuple[float, float, float]:
    """Compute world-space domain center and waterline from evaluated mesh vertices.

    Temporarily hides positively identified managed/legacy HoY GN modifiers so ripples
    and spray droplets do not distort the rest surface bounds.
    """
    hidden_mods: list[tuple[object, bool]] = []
    try:
        mods = getattr(water_obj, "modifiers", None)
        if mods is not None:
            for mod in mods:
                ng = getattr(mod, "node_group", None)
                if getattr(mod, "type", "") == "NODES" and _is_managed_or_legacy_gn_group(ng):
                    if getattr(mod, "show_viewport", False):
                        hidden_mods.append((mod, True))
                        mod.show_viewport = False
        if getattr(water_obj, "type", None) == "MESH":
            world_verts = None
            eval_obj = None
            used_to_mesh = False
            try:
                if hasattr(bpy.context, "evaluated_depsgraph_get"):
                    if hidden_mods and getattr(bpy.context, "view_layer", None) is not None:
                        bpy.context.view_layer.update()
                    depsgraph = bpy.context.evaluated_depsgraph_get()
                    eval_obj = water_obj.evaluated_get(depsgraph)
                    eval_mesh = eval_obj.to_mesh()
                    used_to_mesh = True
                    if eval_mesh is not None and len(eval_mesh.vertices) > 0:
                        mw = eval_obj.matrix_world
                        world_verts = [mw @ v.co for v in eval_mesh.vertices]
            except Exception:  # noqa: BLE001
                world_verts = None
            finally:
                if used_to_mesh and eval_obj is not None:
                    try:
                        eval_obj.to_mesh_clear()
                    except Exception:  # noqa: BLE001
                        pass
            if world_verts is None and getattr(water_obj, "data", None) is not None:
                verts = getattr(water_obj.data, "vertices", None)
                if verts is not None and len(verts) > 0:
                    mw = water_obj.matrix_world
                    world_verts = [mw @ v.co for v in verts]
            if world_verts:
                cx = 0.5 * (min(v.x for v in world_verts) + max(v.x for v in world_verts))
                cy = 0.5 * (min(v.y for v in world_verts) + max(v.y for v in world_verts))
                if use_top_z:
                    z_water = max(v.z for v in world_verts)
                else:
                    # Use vertical bbox midpoint (independent of vertex density / Subsurf).
                    z_water = 0.5 * (min(v.z for v in world_verts) + max(v.z for v in world_verts))
                return float(cx), float(cy), float(z_water)
    finally:
        for mod, prev_vis in hidden_mods:
            mod.show_viewport = prev_vis
        if hidden_mods and getattr(bpy.context, "view_layer", None) is not None:
            bpy.context.view_layer.update()
    corners = _world_bbox_corners(water_obj)
    cx = 0.5 * (min(c.x for c in corners) + max(c.x for c in corners))
    cy = 0.5 * (min(c.y for c in corners) + max(c.y for c in corners))
    if use_top_z and corners:
        z_water = max(c.z for c in corners)
    else:
        z_water = sum(c.z for c in corners) / max(len(corners), 1)
    return float(cx), float(cy), float(z_water)


def _clamp_low_sun_dir(v: Vector) -> Vector:
    if v.length < 1e-8:
        return Vector((0.25, -0.20, -0.947)).normalized()
    v = v.normalized()
    if v.z > -_MIN_NEG_SZ:
        xy_len = math.hypot(v.x, v.y)
        if xy_len > 1e-8:
            scale = _MAX_XY_LEN / xy_len
            v = Vector((v.x * scale, v.y * scale, -_MIN_NEG_SZ))
        else:
            v = Vector((0.0, 0.0, -1.0))
    return v


def _normalize_sun_dir(raw_dir) -> Vector:
    v = Vector((float(raw_dir[0]), float(raw_dir[1]), float(raw_dir[2])))
    return _clamp_low_sun_dir(v)


def _sun_dir_from_object(sun_obj) -> Vector:
    # A Blender SUN emits along local -Z.
    direction = sun_obj.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))
    return _clamp_low_sun_dir(direction)


def _effective_sun_energy(sun_obj, fallback_energy: float) -> float:
    if sun_obj is None or sun_obj.type != "LIGHT" or sun_obj.data.type != "SUN":
        return float(fallback_energy)
    sun_data = sun_obj.data
    base_energy = float(sun_data.energy)
    nt = getattr(sun_data, "node_tree", None)
    if nt is None:
        return base_energy
    emission_scale = 1.0
    for node in nt.nodes:
        if node.type == "OUTPUT_LIGHT":
            surf = node.inputs.get("Surface")
            if surf and surf.is_linked:
                src = surf.links[0].from_node
                if src.type == "EMISSION":
                    str_sock = src.inputs.get("Strength")
                    if str_sock is not None and not str_sock.is_linked:
                        emission_scale = float(str_sock.default_value)
            break
    return base_energy * emission_scale


def _refract_sun_dir_snell(s_hat: Vector, ior: float) -> Vector:
    # Air (n1=1.0) -> water (n2=ior), surface normal (0, 0, +1).
    eta = 1.0 / max(float(ior), 1.0)
    cos_i = -s_hat.z  # s_hat points downward (s_hat.z < 0)
    k = 1.0 - eta * eta * (1.0 - cos_i * cos_i)
    if k <= 0.0:
        return Vector((0.0, 0.0, -1.0))
    tx = eta * s_hat.x
    ty = eta * s_hat.y
    tz = -math.sqrt(k)
    return Vector((tx, ty, tz)).normalized()


def _orthonormal_basis_from_sun(s_hat: Vector) -> tuple[Vector, Vector, Vector]:
    """Return right-handed (e_x, e_y, e_z) with -e_z == s_hat."""
    e_z = (-s_hat).normalized()
    ref = Vector((0.0, 0.0, 1.0))
    if abs(e_z.dot(ref)) > 0.99:
        ref = Vector((0.0, 1.0, 0.0))
    e_x = ref.cross(e_z).normalized()
    e_y = e_z.cross(e_x).normalized()
    return e_x, e_y, e_z


def _check_world_sky_sun_disc(scene) -> list[str]:
    warnings: list[str] = []
    world = getattr(scene, "world", None)
    if world is None:
        return warnings
    nt = getattr(world, "node_tree", None)
    if nt is None:
        return warnings
    for node in nt.nodes:
        if node.type == "TEX_SKY" and getattr(node, "sun_disc", False):
            warnings.append(
                "World Sky Texture has sun_disc enabled; disable it to avoid double direct sun lighting."
            )
            break
    return warnings


def _collect_gobo_scene_corners(
    scene,
    floor_obj,
    *,
    cx: float,
    cy: float,
    z_water: float,
    domain_size_m: float,
    depth_m: float,
    offshore_fade_end_m: float = 0.0,
    water_obj=None,
) -> tuple[list[Vector], list[Vector]]:
    """Return (clearance_corners, receiver_corners) in world space.

    Excludes sky domes (> max(500m, 20*max(L, floor_diag))), hidden-from-render
    objects, lights, cameras, and managed gobos. When offshore_fade_end_m > 0,
    clamps BOTH receiver_corners and clearance_corners XY to the fade box and
    excludes water_obj geometry extending outside it.
    """
    half_l = 0.5 * domain_size_m
    fade_r = float(offshore_fade_end_m)
    use_fade_clamp = fade_r > 0.0
    min_x = cx - fade_r
    max_x = cx + fade_r
    min_y = cy - fade_r
    max_y = cy + fade_r

    def _clamp_pt(pt: Vector) -> Vector:
        if not use_fade_clamp:
            return pt
        return Vector((
            max(min_x, min(max_x, pt.x)),
            max(min_y, min(max_y, pt.y)),
            pt.z,
        ))

    domain_corners = [
        _clamp_pt(Vector((cx - half_l, cy - half_l, z_water))),
        _clamp_pt(Vector((cx + half_l, cy - half_l, z_water))),
        _clamp_pt(Vector((cx - half_l, cy + half_l, z_water))),
        _clamp_pt(Vector((cx + half_l, cy + half_l, z_water))),
        _clamp_pt(Vector((cx - half_l, cy - half_l, z_water - depth_m))),
        _clamp_pt(Vector((cx + half_l, cy - half_l, z_water - depth_m))),
        _clamp_pt(Vector((cx - half_l, cy + half_l, z_water - depth_m))),
        _clamp_pt(Vector((cx + half_l, cy + half_l, z_water - depth_m))),
    ]

    floor_corners = [_clamp_pt(c) for c in _world_bbox_corners(floor_obj)] if floor_obj is not None else []
    if floor_corners:
        fx_span = max(c.x for c in floor_corners) - min(c.x for c in floor_corners)
        fy_span = max(c.y for c in floor_corners) - min(c.y for c in floor_corners)
        fz_span = max(c.z for c in floor_corners) - min(c.z for c in floor_corners)
        floor_diag = math.sqrt(fx_span * fx_span + fy_span * fy_span + fz_span * fz_span)
    else:
        floor_diag = domain_size_m

    sky_threshold = max(500.0, 20.0 * max(domain_size_m, floor_diag))
    receiver_corners = list(domain_corners) + list(floor_corners)
    clearance_corners = list(receiver_corners)

    for obj in scene.objects:
        if obj.hide_render:
            continue
        if obj.type in ("LIGHT", "CAMERA", "EMPTY"):
            continue
        if obj.get(own_mod.KEY_GOBO_RIG_ID) or obj.get(own_mod.KEY_GOBO_OWNER_OBJ) is not None:
            continue
        if obj is floor_obj:
            continue
        if not hasattr(obj, "bound_box") or obj.type not in ("MESH", "CURVE", "SURFACE", "META", "FONT"):
            continue
        corners = _world_bbox_corners(obj)
        span_x = max(c.x for c in corners) - min(c.x for c in corners)
        span_y = max(c.y for c in corners) - min(c.y for c in corners)
        span_z = max(c.z for c in corners) - min(c.z for c in corners)
        if use_fade_clamp and obj is water_obj:
            # Exclude horizon water_obj geometry outside the active fade box.
            in_box = [c for c in corners if (min_x <= c.x <= max_x and min_y <= c.y <= max_y)]
            if in_box:
                clearance_corners.extend(in_box)
            continue
        if max(span_x, span_y, span_z) > sky_threshold:
            continue
        clearance_corners.extend([_clamp_pt(c) for c in corners] if use_fade_clamp else corners)

    return clearance_corners, receiver_corners


def _world_xy_uv_nodes(nt, cx: float, cy: float, domain_size_m: float, *, x_base=(-900, 0)):
    """Create world-XY UV mapping nodes returning (geo_node, sep_node, u_sock, v_sock)."""
    x0, y0 = x_base
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    geo.location = (x0, y0)
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (x0 + 180, y0)
    nt.links.new(geo.outputs["Position"], sep.inputs["Vector"])

    sub_x = _new_math(nt, "SUBTRACT", location=(x0 + 360, y0 + 100))
    sub_x.inputs[1].default_value = float(cx)
    nt.links.new(sep.outputs["X"], sub_x.inputs[0])

    div_x = _new_math(nt, "DIVIDE", location=(x0 + 520, y0 + 100))
    div_x.inputs[1].default_value = float(domain_size_m)
    nt.links.new(sub_x.outputs["Value"], div_x.inputs[0])

    add_u = _new_math(nt, "ADD", location=(x0 + 680, y0 + 100))
    add_u.inputs[1].default_value = 0.5
    nt.links.new(div_x.outputs["Value"], add_u.inputs[0])

    sub_y = _new_math(nt, "SUBTRACT", location=(x0 + 360, y0 - 80))
    sub_y.inputs[1].default_value = float(cy)
    nt.links.new(sep.outputs["Y"], sub_y.inputs[0])

    div_y = _new_math(nt, "DIVIDE", location=(x0 + 520, y0 - 80))
    div_y.inputs[1].default_value = float(domain_size_m)
    nt.links.new(sub_y.outputs["Value"], div_y.inputs[0])

    add_v = _new_math(nt, "ADD", location=(x0 + 680, y0 - 80))
    add_v.inputs[1].default_value = 0.5
    nt.links.new(div_y.outputs["Value"], add_v.inputs[0])

    return geo, sep, add_u.outputs["Value"], add_v.outputs["Value"]


def _build_in_bounds_mask(nt, u_sock, v_sock, *, location=(0, 0)):
    """Return float socket equal to 1.0 iff u in [0, 1] and v in [0, 1]."""
    x0, y0 = location
    u_ge = _new_math(nt, "GREATER_THAN", location=(x0, y0 + 80))
    u_ge.inputs[1].default_value = 0.0
    nt.links.new(u_sock, u_ge.inputs[0])

    u_le = _new_math(nt, "LESS_THAN", location=(x0, y0 - 20))
    u_le.inputs[1].default_value = 1.0
    nt.links.new(u_sock, u_le.inputs[0])

    v_ge = _new_math(nt, "GREATER_THAN", location=(x0, y0 - 120))
    v_ge.inputs[1].default_value = 0.0
    nt.links.new(v_sock, v_ge.inputs[0])

    v_le = _new_math(nt, "LESS_THAN", location=(x0, y0 - 220))
    v_le.inputs[1].default_value = 1.0
    nt.links.new(v_sock, v_le.inputs[0])

    m1 = _new_math(nt, "MULTIPLY", location=(x0 + 180, y0 + 20))
    nt.links.new(u_ge.outputs["Value"], m1.inputs[0])
    nt.links.new(u_le.outputs["Value"], m1.inputs[1])

    m2 = _new_math(nt, "MULTIPLY", location=(x0 + 180, y0 - 160))
    nt.links.new(v_ge.outputs["Value"], m2.inputs[0])
    nt.links.new(v_le.outputs["Value"], m2.inputs[1])

    m_all = _new_math(nt, "MULTIPLY", location=(x0 + 360, y0 - 70))
    nt.links.new(m1.outputs["Value"], m_all.inputs[0])
    nt.links.new(m2.outputs["Value"], m_all.inputs[1])
    return m_all.outputs["Value"]


def build_water_material(
    mat_name: str,
    *,
    height_img,
    normal_img,
    cx: float,
    cy: float,
    domain_size_m: float,
    mode: str,
    ior: float,
    start_frame: int,
    num_frames: int,
    is_loop: bool,
    use_true_displacement: bool,
    shadow_bypass_enable: float = 1.0,
    foam_img=None,
    foam_strength: float = 0.85,
    shore_foam_strength: float = 0.85,
    foam_color: tuple[float, float, float] = (0.94, 0.96, 0.98),
    foam_roughness: float = 0.45,
    water_shader_style: str = "GLASS",
    tile_world_xy: bool = False,
    offshore_fade_start_m: float = 0.0,
    offshore_fade_end_m: float = 0.0,
    existing_mat=None,
    rig_id: str | None = None,
):
    """Build or update the managed water surface Cycles material."""
    style = str(water_shader_style or "GLASS").upper()
    if style not in _WATER_SHADER_STYLES:
        raise ValueError(f"Unsupported water_shader_style {water_shader_style!r}; expected {_WATER_SHADER_STYLES}.")

    mat = _get_or_create_managed_material(existing_mat, mat_name, rig_id)
    nt = _ensure_node_tree(mat)
    _clear_node_tree(nt)

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (900, 0)

    _geo, sep, u_sock, v_sock = _world_xy_uv_nodes(nt, cx, cy, domain_size_m, x_base=(-1050, 0))
    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    comb.location = (-200, 0)
    nt.links.new(u_sock, comb.inputs["X"])
    nt.links.new(v_sock, comb.inputs["Y"])

    ext = "REPEAT" if (mode == "periodic" or tile_world_xy) else "EXTEND"

    fade_sock = None
    if float(offshore_fade_end_m) > 0.0 and float(offshore_fade_end_m) > float(offshore_fade_start_m):
        from . import _caustic_splice as cs_mod

        fade_sock = cs_mod.build_offshore_fade_mask(
            nt,
            sep.outputs["X"],
            sep.outputs["Y"],
            cx,
            cy,
            offshore_fade_start_m,
            offshore_fade_end_m,
            location=(-620, -560),
        )

    if style == "REFRACTION":
        base_bsdf = nt.nodes.new("ShaderNodeBsdfRefraction")
        base_bsdf.location = (380, 140)
        base_bsdf.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        base_bsdf.inputs["Roughness"].default_value = 0.01
        base_bsdf.inputs["IOR"].default_value = float(ior)
    else:
        base_bsdf = nt.nodes.new("ShaderNodeBsdfGlass")
        base_bsdf.location = (380, 140)
        base_bsdf.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        base_bsdf.inputs["Roughness"].default_value = 0.015
        base_bsdf.inputs["IOR"].default_value = float(ior)

    transparent = nt.nodes.new("ShaderNodeBsdfTransparent")
    transparent.location = (380, -80)
    transparent.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)

    lp = nt.nodes.new("ShaderNodeLightPath")
    lp.location = (40, 360)

    bypass_val = nt.nodes.new("ShaderNodeValue")
    bypass_val.name = NODE_SHADOW_BYPASS
    bypass_val.label = "Shadow Bypass Enable"
    bypass_val.location = (40, 220)
    bypass_val.outputs[0].default_value = float(shadow_bypass_enable)

    shadow_mul = _new_math(nt, "MULTIPLY", location=(240, 300))
    nt.links.new(lp.outputs["Is Shadow Ray"], shadow_mul.inputs[0])
    nt.links.new(bypass_val.outputs[0], shadow_mul.inputs[1])

    fac_max = _new_math(nt, "MAXIMUM", location=(420, 320), clamp=True)
    nt.links.new(shadow_mul.outputs["Value"], fac_max.inputs[0])
    nt.links.new(lp.outputs["Is Diffuse Ray"], fac_max.inputs[1])

    if foam_img is not None:
        tex_f = nt.nodes.new("ShaderNodeTexImage")
        tex_f.location = (-20, -420)
        tex_f.image = foam_img
        tex_f.extension = ext
        tex_f.interpolation = "Linear"
        configure_image_user(tex_f.image_user, start_frame=start_frame, num_frames=num_frames, is_loop=is_loop)
        nt.links.new(comb.outputs["Vector"], tex_f.inputs["Vector"])

        sep_f = nt.nodes.new("ShaderNodeSeparateXYZ")
        sep_f.location = (180, -420)
        nt.links.new(tex_f.outputs["Color"], sep_f.inputs["Vector"])

        f_crest = _new_math(nt, "MULTIPLY", location=(320, -340))
        f_crest.inputs[1].default_value = float(foam_strength)
        nt.links.new(sep_f.outputs["X"], f_crest.inputs[0])

        f_shore = _new_math(nt, "MULTIPLY", location=(320, -440))
        f_shore.inputs[1].default_value = float(shore_foam_strength)
        nt.links.new(sep_f.outputs["Y"], f_shore.inputs[0])

        f_splash = _new_math(nt, "MULTIPLY", location=(320, -540))
        f_splash.inputs[1].default_value = 0.35 * float(foam_strength)
        nt.links.new(sep_f.outputs["Z"], f_splash.inputs[0])

        f_max1 = _new_math(nt, "MAXIMUM", location=(460, -380))
        nt.links.new(f_crest.outputs["Value"], f_max1.inputs[0])
        nt.links.new(f_shore.outputs["Value"], f_max1.inputs[1])

        foam_cov = _new_math(nt, "MAXIMUM", location=(580, -440), clamp=True)
        nt.links.new(f_max1.outputs["Value"], foam_cov.inputs[0])
        nt.links.new(f_splash.outputs["Value"], foam_cov.inputs[1])
        foam_cov_sock = foam_cov.outputs["Value"]
        if fade_sock is not None:
            foam_fade = _new_math(nt, "MULTIPLY", location=(660, -440), clamp=True)
            nt.links.new(foam_cov_sock, foam_fade.inputs[0])
            nt.links.new(fade_sock, foam_fade.inputs[1])
            foam_cov_sock = foam_fade.outputs["Value"]

        foam_bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        foam_bsdf.location = (380, -240)
        foam_bsdf.inputs["Base Color"].default_value = (
            float(foam_color[0]),
            float(foam_color[1]),
            float(foam_color[2]),
            1.0,
        )
        foam_bsdf.inputs["Roughness"].default_value = float(foam_roughness)
        foam_bsdf.inputs["Metallic"].default_value = 0.0
        if "IOR" in foam_bsdf.inputs:
            foam_bsdf.inputs["IOR"].default_value = float(ior)
        if "Subsurface Weight" in foam_bsdf.inputs:
            foam_bsdf.inputs["Subsurface Weight"].default_value = 0.15

        # Shadow attenuation: dense whitewater casts soft shadows while diffuse rays stay pure white.
        t_mul = _new_math(nt, "MULTIPLY", location=(480, -560))
        t_mul.inputs[1].default_value = -0.75
        nt.links.new(foam_cov_sock, t_mul.inputs[0])

        t_add = _new_math(nt, "ADD", location=(600, -560), clamp=True)
        t_add.inputs[1].default_value = 1.0
        nt.links.new(t_mul.outputs["Value"], t_add.inputs[0])

        t_floor = _new_math(nt, "MAXIMUM", location=(720, -560), clamp=True)
        t_floor.inputs[1].default_value = 0.25
        nt.links.new(t_add.outputs["Value"], t_floor.inputs[0])

        t_rgb = nt.nodes.new("ShaderNodeCombineXYZ")
        t_rgb.location = (840, -560)
        nt.links.new(t_floor.outputs["Value"], t_rgb.inputs["X"])
        nt.links.new(t_floor.outputs["Value"], t_rgb.inputs["Y"])
        nt.links.new(t_floor.outputs["Value"], t_rgb.inputs["Z"])

        t_shadow_mix = _new_mix_rgba(nt, location=(980, -480), clamp_factor=True)
        nt.links.new(shadow_mul.outputs["Value"], _sock_by_name_type(t_shadow_mix.inputs, "Factor", "VALUE"))
        _sock_by_name_type(t_shadow_mix.inputs, "A", "RGBA").default_value = (1.0, 1.0, 1.0, 1.0)
        nt.links.new(t_rgb.outputs["Vector"], _sock_by_name_type(t_shadow_mix.inputs, "B", "RGBA"))
        nt.links.new(_sock_by_name_type(t_shadow_mix.outputs, "Result", "RGBA"), transparent.inputs["Color"])

        mix_foam = nt.nodes.new("ShaderNodeMixShader")
        mix_foam.location = (560, 120)
        nt.links.new(foam_cov_sock, mix_foam.inputs["Fac"])
        nt.links.new(base_bsdf.outputs["BSDF"], mix_foam.inputs[1])
        nt.links.new(foam_bsdf.outputs["BSDF"], mix_foam.inputs[2])
        water_surface_sock = mix_foam.outputs["Shader"]
    else:
        foam_bsdf = None
        water_surface_sock = base_bsdf.outputs["BSDF"]

    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    mix_sh.location = (740, 80)
    nt.links.new(fac_max.outputs["Value"], mix_sh.inputs["Fac"])
    nt.links.new(water_surface_sock, mix_sh.inputs[1])
    nt.links.new(transparent.outputs["BSDF"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])

    if use_true_displacement:
        mat.displacement_method = "DISPLACEMENT"
        tex_h = nt.nodes.new("ShaderNodeTexImage")
        tex_h.location = (20, -240)
        tex_h.image = height_img
        tex_h.extension = ext
        tex_h.interpolation = "Linear"
        configure_image_user(tex_h.image_user, start_frame=start_frame, num_frames=num_frames, is_loop=is_loop)
        nt.links.new(comb.outputs["Vector"], tex_h.inputs["Vector"])

        sep_h = nt.nodes.new("ShaderNodeSeparateXYZ")
        sep_h.location = (300, -240)
        nt.links.new(tex_h.outputs["Color"], sep_h.inputs["Vector"])

        eta_sock = sep_h.outputs["X"]
        if fade_sock is not None:
            eta_f = _new_math(nt, "MULTIPLY", location=(390, -240))
            nt.links.new(eta_sock, eta_f.inputs[0])
            nt.links.new(fade_sock, eta_f.inputs[1])
            eta_sock = eta_f.outputs["Value"]

        # Displace strictly along world Z (0, 0, eta) so tilted surfaces stay registered.
        disp_vec = nt.nodes.new("ShaderNodeCombineXYZ")
        disp_vec.location = (460, -240)
        disp_vec.inputs["X"].default_value = 0.0
        disp_vec.inputs["Y"].default_value = 0.0
        nt.links.new(eta_sock, disp_vec.inputs["Z"])

        disp = nt.nodes.new("ShaderNodeVectorDisplacement")
        disp.space = "WORLD"
        disp.location = (620, -220)
        disp.inputs["Midlevel"].default_value = 0.0
        disp.inputs["Scale"].default_value = 1.0
        nt.links.new(disp_vec.outputs["Vector"], disp.inputs["Vector"])
        nt.links.new(disp.outputs["Displacement"], out.inputs["Displacement"])
    else:
        mat.displacement_method = "BUMP"
        tex_n = nt.nodes.new("ShaderNodeTexImage")
        tex_n.location = (-20, -20)
        tex_n.image = normal_img
        tex_n.extension = ext
        tex_n.interpolation = "Linear"
        configure_image_user(tex_n.image_user, start_frame=start_frame, num_frames=num_frames, is_loop=is_loop)
        nt.links.new(comb.outputs["Vector"], tex_n.inputs["Vector"])

        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.space = "WORLD"
        nmap.location = (200, -20)
        if fade_sock is not None:
            nt.links.new(fade_sock, nmap.inputs["Strength"])
        else:
            nmap.inputs["Strength"].default_value = 1.0
        nt.links.new(tex_n.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], base_bsdf.inputs["Normal"])
        if foam_bsdf is not None:
            nt.links.new(nmap.outputs["Normal"], foam_bsdf.inputs["Normal"])

    mat["hoy_water_managed_mat"] = True
    return mat


def _extract_orig_base_and_roughness(orig_mat) -> tuple[tuple[float, float, float, float], float]:
    default_color = (0.65, 0.72, 0.75, 1.0)
    default_rough = 0.65
    if orig_mat is None:
        return default_color, default_rough
    nt = getattr(orig_mat, "node_tree", None)
    if nt is None:
        dc = getattr(orig_mat, "diffuse_color", default_color)
        return (float(dc[0]), float(dc[1]), float(dc[2]), float(dc[3])), float(getattr(orig_mat, "roughness", default_rough))
    for node in nt.nodes:
        if node.type == "BSDF_PRINCIPLED":
            bc_sock = node.inputs.get("Base Color")
            rg_sock = node.inputs.get("Roughness")
            bc = default_color
            rg = default_rough
            if bc_sock is not None:
                if not bc_sock.is_linked:
                    v = bc_sock.default_value
                    bc = (float(v[0]), float(v[1]), float(v[2]), float(v[3]))
                else:
                    # Unwrap managed caustic splice group(s) so unlinked floor colors survive replace -> splice -> replace.
                    cur_sock = bc_sock
                    seen_nodes: set = set()
                    while cur_sock is not None and cur_sock.is_linked:
                        active_lk = next(
                            (
                                lk
                                for lk in cur_sock.links
                                if not getattr(lk, "is_muted", False)
                                and getattr(lk, "is_valid", True) is not False
                            ),
                            None,
                        )
                        if active_lk is None:
                            cur_sock = None
                            break
                        up_node = active_lk.from_node
                        if (
                            up_node is None
                            or up_node in seen_nodes
                            or not bool(own_mod._get_prop(up_node, "hoy_water_caustic_splice"))
                        ):
                            cur_sock = None
                            break
                        seen_nodes.add(up_node)
                        in_bc = up_node.inputs.get("Base Color")
                        if in_bc is None:
                            cur_sock = None
                            break
                        cur_sock = in_bc
                    if cur_sock is not None and not cur_sock.is_linked:
                        v = cur_sock.default_value
                        bc = (float(v[0]), float(v[1]), float(v[2]), float(v[3]))
            if rg_sock is not None and not rg_sock.is_linked:
                rg = float(rg_sock.default_value)
            return bc, rg
    return default_color, default_rough


def build_floor_material(
    mat_name: str,
    *,
    orig_mat,
    caustics_img,
    cx: float,
    cy: float,
    z_water: float,
    domain_size_m: float,
    depth_m: float,
    mode: str,
    sun_dir_unit: Vector,
    ior: float,
    start_frame: int,
    num_frames: int,
    is_loop: bool,
    bathymetry_used: bool,
    caustic_strength: float,
    absorption_rgb: tuple[float, float, float],
    absorption_density: float,
    shader_projection_enabled: bool,
    surface_height_img=None,
    secondary_caustics_img=None,
    secondary_sun_dir_unit: Vector | None = None,
    secondary_ior: float | None = None,
    caustic_golden_mix: float = 0.0,
    caustic_contrast: float = 1.0,
    caustic_camera_max_peak: float = 0.0,
    tile_world_xy: bool = False,
    offshore_fade_start_m: float = 0.0,
    offshore_fade_end_m: float = 0.0,
    projection_mode: str = "SHADER_PROJECTION",
    owner_obj=None,
    existing_mat=None,
    rig_id: str | None = None,
):
    """Build or update managed floor material (Beer-Lambert + optional SHADER_PROJECTION)."""
    mat = _get_or_create_managed_material(existing_mat, mat_name, rig_id)
    mat["hoy_water_bathymetry_used"] = bool(bathymetry_used)
    mat["hoy_water_projection_mode"] = str(projection_mode)
    mat["hoy_water_ior"] = float(ior)
    eff_secondary_ior = float(ior) if secondary_ior is None else float(secondary_ior)
    mat["hoy_water_depth_m"] = float(depth_m)
    mat["hoy_water_shader_projection_enabled"] = bool(shader_projection_enabled)
    if secondary_sun_dir_unit is not None or secondary_caustics_img is not None:
        mat["hoy_water_secondary_ior"] = eff_secondary_ior
    if secondary_sun_dir_unit is not None:
        mat["hoy_water_secondary_sun_dir"] = [
            float(secondary_sun_dir_unit.x),
            float(secondary_sun_dir_unit.y),
            float(secondary_sun_dir_unit.z),
        ]
    if owner_obj is not None:
        mat["hoy_water_owner_obj"] = owner_obj

    nt = _ensure_node_tree(mat)
    _clear_node_tree(nt)

    base_col, rough = _extract_orig_base_and_roughness(orig_mat)

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (1200, 0)

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (900, 0)
    bsdf.inputs["Metallic"].default_value = 0.0
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = rough
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    geo = nt.nodes.new("ShaderNodeNewGeometry")
    geo.location = (-1200, 0)
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-1020, 0)
    nt.links.new(geo.outputs["Position"], sep.inputs["Vector"])

    fade_sock = None
    if float(offshore_fade_end_m) > 0.0 and float(offshore_fade_end_m) > float(offshore_fade_start_m):
        from . import _caustic_splice as cs_mod

        fade_sock = cs_mod.build_offshore_fade_mask(
            nt,
            sep.outputs["X"],
            sep.outputs["Y"],
            cx,
            cy,
            offshore_fade_start_m,
            offshore_fade_end_m,
            location=(-840, -680),
        )

    if surface_height_img is not None:
        # Sample world-XY rest surface offset relative to z_water.
        sx_rel = _new_math(nt, "SUBTRACT", location=(-1180, -340))
        sx_rel.inputs[1].default_value = float(cx)
        nt.links.new(sep.outputs["X"], sx_rel.inputs[0])
        su_div = _new_math(nt, "DIVIDE", location=(-1040, -340))
        su_div.inputs[1].default_value = float(domain_size_m)
        nt.links.new(sx_rel.outputs["Value"], su_div.inputs[0])
        su_add = _new_math(nt, "ADD", location=(-900, -340))
        su_add.inputs[1].default_value = 0.5
        nt.links.new(su_div.outputs["Value"], su_add.inputs[0])

        sy_rel = _new_math(nt, "SUBTRACT", location=(-1180, -500))
        sy_rel.inputs[1].default_value = float(cy)
        nt.links.new(sep.outputs["Y"], sy_rel.inputs[0])
        sv_div = _new_math(nt, "DIVIDE", location=(-1040, -500))
        sv_div.inputs[1].default_value = float(domain_size_m)
        nt.links.new(sy_rel.outputs["Value"], sv_div.inputs[0])
        sv_add = _new_math(nt, "ADD", location=(-900, -500))
        sv_add.inputs[1].default_value = 0.5
        nt.links.new(sv_div.outputs["Value"], sv_add.inputs[0])

        s_uv = nt.nodes.new("ShaderNodeCombineXYZ")
        s_uv.location = (-760, -420)
        nt.links.new(su_add.outputs["Value"], s_uv.inputs["X"])
        nt.links.new(sv_add.outputs["Value"], s_uv.inputs["Y"])

        tex_surf = nt.nodes.new("ShaderNodeTexImage")
        tex_surf.location = (-1040, -700)
        tex_surf.image = surface_height_img
        tex_surf.extension = "REPEAT" if (mode == "periodic" or tile_world_xy) else "EXTEND"
        tex_surf.interpolation = "Linear"
        nt.links.new(s_uv.outputs["Vector"], tex_surf.inputs["Vector"])

        sep_surf = nt.nodes.new("ShaderNodeSeparateXYZ")
        sep_surf.location = (-780, -700)
        nt.links.new(tex_surf.outputs["Color"], sep_surf.inputs["Vector"])

        z_surf_world = _new_math(nt, "ADD", location=(-960, -240))
        z_surf_world.inputs[0].default_value = float(z_water)
        nt.links.new(sep_surf.outputs["X"], z_surf_world.inputs[1])
        z_surf_sock = z_surf_world.outputs["Value"]
    else:
        z_surf_sock = None

    # Depth below water: d = max(0, z_surf_world - P_z)
    sub_d = _new_math(nt, "SUBTRACT", location=(-820, -240))
    if z_surf_sock is not None:
        nt.links.new(z_surf_sock, sub_d.inputs[0])
    else:
        sub_d.inputs[0].default_value = float(z_water)
    nt.links.new(sep.outputs["Z"], sub_d.inputs[1])

    d_node = _new_math(nt, "MAXIMUM", location=(-660, -240))
    d_node.inputs[1].default_value = 0.0
    nt.links.new(sub_d.outputs["Value"], d_node.inputs[0])
    d_eff_sock = d_node.outputs["Value"]
    if fade_sock is not None:
        d_f = _new_math(nt, "MULTIPLY", location=(-560, -240))
        nt.links.new(d_eff_sock, d_f.inputs[0])
        nt.links.new(fade_sock, d_f.inputs[1])
        d_eff_sock = d_f.outputs["Value"]

    # Beer-Lambert: T_c = exp(-rho * sigma_c * d)
    sigma_node = nt.nodes.new("ShaderNodeCombineXYZ")
    sigma_node.name = NODE_ABSORPTION_RGB
    sigma_node.label = "Absorption RGB"
    sigma_node.location = (-820, -440)
    sigma_node.inputs["X"].default_value = float(absorption_rgb[0])
    sigma_node.inputs["Y"].default_value = float(absorption_rgb[1])
    sigma_node.inputs["Z"].default_value = float(absorption_rgb[2])

    rho_node = nt.nodes.new("ShaderNodeValue")
    rho_node.name = NODE_ABSORPTION_DENSITY
    rho_node.label = "Absorption Density"
    rho_node.location = (-820, -580)
    rho_node.outputs[0].default_value = float(absorption_density)

    neg_rho = _new_math(nt, "MULTIPLY", location=(-640, -580))
    neg_rho.inputs[1].default_value = -1.0
    nt.links.new(rho_node.outputs[0], neg_rho.inputs[0])

    neg_rho_d = _new_math(nt, "MULTIPLY", location=(-480, -440))
    nt.links.new(neg_rho.outputs["Value"], neg_rho_d.inputs[0])
    nt.links.new(d_eff_sock, neg_rho_d.inputs[1])

    att_vec = nt.nodes.new("ShaderNodeVectorMath")
    att_vec.operation = "SCALE"
    att_vec.location = (-320, -440)
    nt.links.new(sigma_node.outputs["Vector"], att_vec.inputs[0])
    nt.links.new(neg_rho_d.outputs["Value"], att_vec.inputs["Scale"])

    sep_att = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep_att.location = (-160, -440)
    nt.links.new(att_vec.outputs["Vector"], sep_att.inputs["Vector"])

    exp_r = _new_math(nt, "EXPONENT", location=(0, -340))
    nt.links.new(sep_att.outputs["X"], exp_r.inputs[0])
    exp_g = _new_math(nt, "EXPONENT", location=(0, -440))
    nt.links.new(sep_att.outputs["Y"], exp_g.inputs[0])
    exp_b = _new_math(nt, "EXPONENT", location=(0, -540))
    nt.links.new(sep_att.outputs["Z"], exp_b.inputs[0])

    comb_t = nt.nodes.new("ShaderNodeCombineXYZ")
    comb_t.location = (180, -440)
    nt.links.new(exp_r.outputs["Value"], comb_t.inputs["X"])
    nt.links.new(exp_g.outputs["Value"], comb_t.inputs["Y"])
    nt.links.new(exp_b.outputs["Value"], comb_t.inputs["Z"])

    # Base color * Beer-Lambert transmittance
    base_node = nt.nodes.new("ShaderNodeRGB")
    base_node.location = (180, -240)
    base_node.outputs[0].default_value = base_col

    base_att = nt.nodes.new("ShaderNodeVectorMath")
    base_att.operation = "MULTIPLY"
    base_att.location = (400, -300)
    nt.links.new(base_node.outputs[0], base_att.inputs[0])
    nt.links.new(comb_t.outputs["Vector"], base_att.inputs[1])

    # Always create standardized control nodes on floor trees (single authoritative strength: HoY_CausticStrength).
    cs_node = nt.nodes.new("ShaderNodeValue")
    cs_node.name = NODE_CAUSTIC_STRENGTH
    cs_node.label = "Caustic Strength"
    cs_node.location = (-200, 220)
    cs_node.outputs[0].default_value = float(caustic_strength) if shader_projection_enabled else 0.0

    gm_node = nt.nodes.new("ShaderNodeValue")
    gm_node.name = NODE_CAUSTIC_GOLDEN_MIX
    gm_node.label = "Caustic Golden Mix"
    gm_node.location = (-200, 340)
    gm_node.outputs[0].default_value = max(0.0, min(1.0, float(caustic_golden_mix)))

    pk_node = nt.nodes.new("ShaderNodeValue")
    pk_node.name = NODE_CAUSTIC_CAMERA_MAX_PEAK
    pk_node.label = "Caustic Camera Max Peak"
    pk_node.location = (-200, 460)
    pk_node.outputs[0].default_value = max(0.0, float(caustic_camera_max_peak))

    if bathymetry_used:
        sx_slope = 0.0
        sy_slope = 0.0
        sx2_slope = 0.0
        sy2_slope = 0.0
    else:
        t0 = _refract_sun_dir_snell(sun_dir_unit, ior)
        inv_neg_tz = 1.0 / max(-t0.z, 1e-5)
        sx_slope = float(t0.x * inv_neg_tz)
        sy_slope = float(t0.y * inv_neg_tz)
        if secondary_sun_dir_unit is not None:
            t1 = _refract_sun_dir_snell(secondary_sun_dir_unit, eff_secondary_ior)
            inv_neg_t1z = 1.0 / max(-t1.z, 1e-5)
            sx2_slope = float(t1.x * inv_neg_t1z)
            sy2_slope = float(t1.y * inv_neg_t1z)
        else:
            sx2_slope = sx_slope
            sy2_slope = sy_slope

    shx_node = nt.nodes.new("ShaderNodeValue")
    shx_node.name = NODE_CAUSTIC_SHIFT_X
    shx_node.label = "Caustic Shift X"
    shx_node.location = (-520, 260)
    shx_node.outputs[0].default_value = sx_slope

    shy_node = nt.nodes.new("ShaderNodeValue")
    shy_node.name = NODE_CAUSTIC_SHIFT_Y
    shy_node.label = "Caustic Shift Y"
    shy_node.location = (-520, 160)
    shy_node.outputs[0].default_value = sy_slope

    if not shader_projection_enabled:
        nt.links.new(base_att.outputs["Vector"], bsdf.inputs["Base Color"])
        mat["hoy_water_managed_mat"] = True
        return mat

    ext = "REPEAT" if (mode == "periodic" or tile_world_xy) else "CLIP"

    # Flat-bed underwater refracted beam shift (zeroed when bathymetry_used=True)
    px_rel = _new_math(nt, "SUBTRACT", location=(-520, 140))
    px_rel.inputs[1].default_value = float(cx)
    nt.links.new(sep.outputs["X"], px_rel.inputs[0])

    py_rel = _new_math(nt, "SUBTRACT", location=(-520, 0))
    py_rel.inputs[1].default_value = float(cy)
    nt.links.new(sep.outputs["Y"], py_rel.inputs[0])

    D_minus_d = _new_math(nt, "SUBTRACT", location=(-520, -140))
    nt.links.new(sep.outputs["Z"], D_minus_d.inputs[0])
    D_minus_d.inputs[1].default_value = float(z_water) - float(depth_m)

    def _build_floor_uv(sx_nd, sy_nd, y_off: int = 0):
        sh_x = _new_math(nt, "MULTIPLY", location=(-360, 80 + y_off))
        nt.links.new(D_minus_d.outputs["Value"], sh_x.inputs[0])
        nt.links.new(sx_nd.outputs[0], sh_x.inputs[1])
        sh_y = _new_math(nt, "MULTIPLY", location=(-360, -60 + y_off))
        nt.links.new(D_minus_d.outputs["Value"], sh_y.inputs[0])
        nt.links.new(sy_nd.outputs[0], sh_y.inputs[1])

        dx_w = _new_math(nt, "ADD", location=(-200, 120 + y_off))
        nt.links.new(px_rel.outputs["Value"], dx_w.inputs[0])
        nt.links.new(sh_x.outputs["Value"], dx_w.inputs[1])
        dy_w = _new_math(nt, "ADD", location=(-200, -20 + y_off))
        nt.links.new(py_rel.outputs["Value"], dy_w.inputs[0])
        nt.links.new(sh_y.outputs["Value"], dy_w.inputs[1])

        div_u = _new_math(nt, "DIVIDE", location=(-40, 120 + y_off))
        div_u.inputs[1].default_value = float(domain_size_m)
        nt.links.new(dx_w.outputs["Value"], div_u.inputs[0])
        u_nd = _new_math(nt, "ADD", location=(100, 120 + y_off))
        u_nd.inputs[1].default_value = 0.5
        nt.links.new(div_u.outputs["Value"], u_nd.inputs[0])

        div_v = _new_math(nt, "DIVIDE", location=(-40, -20 + y_off))
        div_v.inputs[1].default_value = float(domain_size_m)
        nt.links.new(dy_w.outputs["Value"], div_v.inputs[0])
        v_nd = _new_math(nt, "ADD", location=(100, -20 + y_off))
        v_nd.inputs[1].default_value = 0.5
        nt.links.new(div_v.outputs["Value"], v_nd.inputs[0])

        uv_comb = nt.nodes.new("ShaderNodeCombineXYZ")
        uv_comb.location = (240, 60 + y_off)
        nt.links.new(u_nd.outputs["Value"], uv_comb.inputs["X"])
        nt.links.new(v_nd.outputs["Value"], uv_comb.inputs["Y"])
        return uv_comb.outputs["Vector"], u_nd.outputs["Value"], v_nd.outputs["Value"]

    uv1_sock, u_sock, v_sock = _build_floor_uv(shx_node, shy_node, 0)

    tex_c = nt.nodes.new("ShaderNodeTexImage")
    tex_c.location = (380, 160)
    tex_c.image = caustics_img
    tex_c.extension = ext
    tex_c.interpolation = "Linear"
    configure_image_user(tex_c.image_user, start_frame=start_frame, num_frames=num_frames, is_loop=is_loop)
    nt.links.new(uv1_sock, tex_c.inputs["Vector"])

    bounded_no_tile = (mode == "bounded" and not tile_world_xy)
    in_bounds_1 = _build_in_bounds_mask(nt, u_sock, v_sock, location=(120, -120)) if bounded_no_tile else None
    in_bounds_2 = None

    if secondary_caustics_img is not None:
        shx2_node = nt.nodes.new("ShaderNodeValue")
        shx2_node.name = NODE_CAUSTIC_SHIFT2_X
        shx2_node.label = "Caustic Shift2 X"
        shx2_node.location = (-520, 420)
        shx2_node.outputs[0].default_value = sx2_slope

        shy2_node = nt.nodes.new("ShaderNodeValue")
        shy2_node.name = NODE_CAUSTIC_SHIFT2_Y
        shy2_node.label = "Caustic Shift2 Y"
        shy2_node.location = (-520, 340)
        shy2_node.outputs[0].default_value = sy2_slope

        uv2_sock, u2_sock, v2_sock = _build_floor_uv(shx2_node, shy2_node, 260)

        tex_c2 = nt.nodes.new("ShaderNodeTexImage")
        tex_c2.location = (380, 420)
        tex_c2.image = secondary_caustics_img
        tex_c2.extension = ext
        tex_c2.interpolation = "Linear"
        configure_image_user(tex_c2.image_user, start_frame=start_frame, num_frames=num_frames, is_loop=is_loop)
        nt.links.new(uv2_sock, tex_c2.inputs["Vector"])

        c1_sock = tex_c.outputs["Color"]
        c2_sock = tex_c2.outputs["Color"]
        if bounded_no_tile:
            in_bounds_2 = _build_in_bounds_mask(nt, u2_sock, v2_sock, location=(120, 420))
            m1_gate = _new_mix_rgba(nt, location=(440, 160), clamp_factor=True)
            m1_gate.clamp_result = False
            nt.links.new(in_bounds_1, _sock_by_name_type(m1_gate.inputs, "Factor", "VALUE"))
            _sock_by_name_type(m1_gate.inputs, "A", "RGBA").default_value = (1.0, 1.0, 1.0, 1.0)
            nt.links.new(c1_sock, _sock_by_name_type(m1_gate.inputs, "B", "RGBA"))
            c1_sock = _sock_by_name_type(m1_gate.outputs, "Result", "RGBA")

            m2_gate = _new_mix_rgba(nt, location=(440, 420), clamp_factor=True)
            m2_gate.clamp_result = False
            nt.links.new(in_bounds_2, _sock_by_name_type(m2_gate.inputs, "Factor", "VALUE"))
            _sock_by_name_type(m2_gate.inputs, "A", "RGBA").default_value = (1.0, 1.0, 1.0, 1.0)
            nt.links.new(c2_sock, _sock_by_name_type(m2_gate.inputs, "B", "RGBA"))
            c2_sock = _sock_by_name_type(m2_gate.outputs, "Result", "RGBA")

        mix_seq = _new_mix_rgba(nt, location=(500, 280), clamp_factor=True)
        mix_seq.clamp_result = False
        nt.links.new(gm_node.outputs[0], _sock_by_name_type(mix_seq.inputs, "Factor", "VALUE"))
        nt.links.new(c1_sock, _sock_by_name_type(mix_seq.inputs, "A", "RGBA"))
        nt.links.new(c2_sock, _sock_by_name_type(mix_seq.inputs, "B", "RGBA"))
        c_raw_sock = _sock_by_name_type(mix_seq.outputs, "Result", "RGBA")
    else:
        c_raw_sock = tex_c.outputs["Color"]

    # Unconditional contrast power: max(C, 0)^gamma (gamma=1.0 is identity).
    from . import _caustic_splice as cs_mod

    ct_node = nt.nodes.new("ShaderNodeValue")
    ct_node.name = NODE_CAUSTIC_CONTRAST
    ct_node.label = "Caustic Contrast"
    ct_node.location = (380, -40)
    ct_node.outputs[0].default_value = max(0.1, float(caustic_contrast))
    c_raw_sock = cs_mod._build_contrast_power(nt, c_raw_sock, ct_node, location=(420, -40))

    # Apply camera peak cap (>= 1.0 when > 0.0) BEFORE mixing with neutral white (1, 1, 1)!
    c_capped_sock = cs_mod._build_camera_cap_and_diffuse_clamp(
        nt, c_raw_sock, pk_node, location=(420, 40)
    )

    # r_focus = clamp(d / max(0.05, 0.15 * D), 0, 1) * (P_z < z_water)
    div_f = _new_math(nt, "DIVIDE", location=(-200, -180), clamp=True)
    div_f.inputs[1].default_value = max(0.05, 0.15 * float(depth_m))
    nt.links.new(d_node.outputs["Value"], div_f.inputs[0])

    under_water = _new_math(nt, "LESS_THAN", location=(-200, -290))
    if z_surf_sock is not None:
        nt.links.new(z_surf_sock, under_water.inputs[1])
    else:
        under_water.inputs[1].default_value = float(z_water)
    nt.links.new(sep.outputs["Z"], under_water.inputs[0])

    r_focus = _new_math(nt, "MULTIPLY", location=(-20, -210))
    nt.links.new(div_f.outputs["Value"], r_focus.inputs[0])
    nt.links.new(under_water.outputs["Value"], r_focus.inputs[1])

    eff_fac = _new_math(nt, "MULTIPLY", location=(200, 260))
    nt.links.new(cs_node.outputs[0], eff_fac.inputs[0])
    nt.links.new(r_focus.outputs["Value"], eff_fac.inputs[1])
    fac_sock = eff_fac.outputs["Value"]

    if bounded_no_tile:
        if in_bounds_2 is not None:
            ib_any = _new_math(nt, "MAXIMUM", location=(260, 320), clamp=True)
            nt.links.new(in_bounds_1, ib_any.inputs[0])
            nt.links.new(in_bounds_2, ib_any.inputs[1])
            floor_ib = ib_any.outputs["Value"]
        else:
            floor_ib = in_bounds_1
        eff_fac_bounded = _new_math(nt, "MULTIPLY", location=(360, 320))
        nt.links.new(fac_sock, eff_fac_bounded.inputs[0])
        nt.links.new(floor_ib, eff_fac_bounded.inputs[1])
        fac_sock = eff_fac_bounded.outputs["Value"]

    if fade_sock is not None:
        eff_fac_faded = _new_math(nt, "MULTIPLY", location=(460, 320))
        nt.links.new(fac_sock, eff_fac_faded.inputs[0])
        nt.links.new(fade_sock, eff_fac_faded.inputs[1])
        fac_sock = eff_fac_faded.outputs["Value"]

    mix_c = _new_mix_rgba(nt, location=(600, 220), clamp_factor=True)
    mix_c.clamp_result = False
    nt.links.new(fac_sock, _sock_by_name_type(mix_c.inputs, "Factor", "VALUE"))
    _sock_by_name_type(mix_c.inputs, "A", "RGBA").default_value = (1.0, 1.0, 1.0, 1.0)
    nt.links.new(c_capped_sock, _sock_by_name_type(mix_c.inputs, "B", "RGBA"))

    # Clamp C_eff <= 1.0 when Is Diffuse Ray > 0 to avoid indirect fireflies.
    lp = nt.nodes.new("ShaderNodeLightPath")
    lp.location = (420, 440)

    c_res = _sock_by_name_type(mix_c.outputs, "Result", "RGBA")
    sep_c = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep_c.location = (600, 40)
    nt.links.new(c_res, sep_c.inputs["Vector"])

    cl_r = _new_math(nt, "MINIMUM", location=(660, -20))
    cl_r.inputs[1].default_value = 1.0
    nt.links.new(sep_c.outputs["X"], cl_r.inputs[0])
    cl_g = _new_math(nt, "MINIMUM", location=(660, -100))
    cl_g.inputs[1].default_value = 1.0
    nt.links.new(sep_c.outputs["Y"], cl_g.inputs[0])
    cl_b = _new_math(nt, "MINIMUM", location=(660, -180))
    cl_b.inputs[1].default_value = 1.0
    nt.links.new(sep_c.outputs["Z"], cl_b.inputs[0])

    comb_cl = nt.nodes.new("ShaderNodeCombineXYZ")
    comb_cl.location = (740, -100)
    nt.links.new(cl_r.outputs["Value"], comb_cl.inputs["X"])
    nt.links.new(cl_g.outputs["Value"], comb_cl.inputs["Y"])
    nt.links.new(cl_b.outputs["Value"], comb_cl.inputs["Z"])

    mix_diff = _new_mix_rgba(nt, location=(760, 200), clamp_factor=True)
    mix_diff.clamp_result = False
    nt.links.new(lp.outputs["Is Diffuse Ray"], _sock_by_name_type(mix_diff.inputs, "Factor", "VALUE"))
    nt.links.new(c_res, _sock_by_name_type(mix_diff.inputs, "A", "RGBA"))
    nt.links.new(comb_cl.outputs["Vector"], _sock_by_name_type(mix_diff.inputs, "B", "RGBA"))

    final_mul = nt.nodes.new("ShaderNodeVectorMath")
    final_mul.operation = "MULTIPLY"
    final_mul.location = (760, -280)
    nt.links.new(base_att.outputs["Vector"], final_mul.inputs[0])
    nt.links.new(_sock_by_name_type(mix_diff.outputs, "Result", "RGBA"), final_mul.inputs[1])
    nt.links.new(final_mul.outputs["Vector"], bsdf.inputs["Base Color"])

    mat["hoy_water_managed_mat"] = True
    return mat


def _copy_idprop_value(v):
    """Return a detached copy of an IDProperty value (handling IDPropertyArray/Group)."""
    if hasattr(v, "to_list"):
        return [_copy_idprop_value(item) for item in v.to_list()]
    if hasattr(v, "to_dict"):
        return {k: _copy_idprop_value(val) for k, val in v.to_dict().items()}
    if isinstance(v, list):
        return [_copy_idprop_value(item) for item in v]
    if isinstance(v, dict):
        return {k: _copy_idprop_value(val) for k, val in v.items()}
    return v


def _snapshot_gobo_state(gobo_obj, scene) -> dict | None:
    """Capture gobo datablock, transform, visibility, Light Linking membership, and IDProps."""
    if gobo_obj is None:
        return None
    from . import _lighting_sync as ls_mod

    idprop_keys = (
        own_mod.KEY_GOBO_RIG_ID,
        own_mod.KEY_GOBO_OWNER_OBJ,
        own_mod.KEY_GOBO_FLOOR_OBJ,
        own_mod.KEY_GOBO_SUN_OBJ,
        own_mod.KEY_GOBO_MANAGED_DATA,
        ls_mod.KEY_GOBO_BUILD_DESC,
        ls_mod.KEY_GOBO_SUN_DIR,
        ls_mod.KEY_GOBO_BASE_ENERGY,
        ls_mod.KEY_GOBO_PENDING_REBUILD,
        ll_mod.KEY_GOBO_MANAGED_LL_COL,
    )
    ll = getattr(gobo_obj, "light_linking", None)
    rc = ll.receiver_collection if ll is not None else None
    bc = ll.blocker_collection if ll is not None else None
    rc_members = None
    if rc is not None:
        try:
            rc_members = [
                (ob, str(rc.collection_objects[i].light_linking.link_state))
                for i, ob in enumerate(rc.objects)
            ]
        except Exception:  # noqa: BLE001
            rc_members = [(ob, "INCLUDE") for ob in list(getattr(rc, "objects", ()))]
    return {
        "data": gobo_obj.data,
        "matrix_world": gobo_obj.matrix_world.copy(),
        "visible_camera": gobo_obj.visible_camera,
        "visible_glossy": gobo_obj.visible_glossy,
        "visible_transmission": gobo_obj.visible_transmission,
        "visible_volume_scatter": gobo_obj.visible_volume_scatter,
        "visible_diffuse": gobo_obj.visible_diffuse,
        "visible_shadow": getattr(gobo_obj, "visible_shadow", None),
        "receiver_collection": rc,
        "receiver_collection_members": rc_members,
        "blocker_collection": bc,
        "idprops": {k: _copy_idprop_value(gobo_obj[k]) for k in idprop_keys if k in gobo_obj},
        "was_unlinked": (len(gobo_obj.users_scene) == 0),
    }


def _restore_gobo_state(gobo_obj, prev_state: dict | None, scene) -> None:
    """Restore a gobo object captured by _snapshot_gobo_state (including receiver_collection members)."""
    if gobo_obj is None or prev_state is None:
        return
    try:
        gobo_obj.data = prev_state["data"]
        gobo_obj.matrix_world = prev_state["matrix_world"]
        gobo_obj.visible_camera = prev_state["visible_camera"]
        gobo_obj.visible_glossy = prev_state["visible_glossy"]
        gobo_obj.visible_transmission = prev_state["visible_transmission"]
        gobo_obj.visible_volume_scatter = prev_state["visible_volume_scatter"]
        gobo_obj.visible_diffuse = prev_state["visible_diffuse"]
        if prev_state["visible_shadow"] is not None and hasattr(gobo_obj, "visible_shadow"):
            gobo_obj.visible_shadow = prev_state["visible_shadow"]
        if hasattr(gobo_obj, "light_linking"):
            rc = prev_state["receiver_collection"]
            gobo_obj.light_linking.receiver_collection = rc
            gobo_obj.light_linking.blocker_collection = prev_state["blocker_collection"]
            if rc is not None and prev_state.get("receiver_collection_members") is not None:
                kept_objs = set()
                for m_obj, m_state in prev_state["receiver_collection_members"]:
                    if own_mod._is_valid_datablock(m_obj):
                        ll_mod._set_obj_link_state(rc, m_obj, m_state)
                        kept_objs.add(m_obj)
                for cur_ob in list(rc.objects):
                    if cur_ob not in kept_objs:
                        rc.objects.unlink(cur_ob)
        for k in (
            own_mod.KEY_GOBO_RIG_ID,
            own_mod.KEY_GOBO_OWNER_OBJ,
            own_mod.KEY_GOBO_FLOOR_OBJ,
            own_mod.KEY_GOBO_SUN_OBJ,
            own_mod.KEY_GOBO_MANAGED_DATA,
            "hoy_water_gobo_build_desc",
            "hoy_water_gobo_sun_dir",
            "hoy_water_gobo_base_energy",
            "hoy_water_gobo_pending_rebuild",
            ll_mod.KEY_GOBO_MANAGED_LL_COL,
        ):
            if k in prev_state["idprops"]:
                gobo_obj[k] = _copy_idprop_value(prev_state["idprops"][k])
            elif k in gobo_obj:
                del gobo_obj[k]
        if prev_state["was_unlinked"] and scene is not None and gobo_obj.name in scene.collection.objects:
            scene.collection.objects.unlink(gobo_obj)
    except Exception:  # noqa: BLE001
        pass


def build_or_update_gobo_light(
    scene,
    water_obj,
    floor_obj,
    rig_id: str,
    *,
    caustics_img,
    cx: float,
    cy: float,
    z_water: float,
    domain_size_m: float,
    depth_m: float,
    dx_m: float,
    mode: str,
    sun_obj,
    sun_dir_unit: Vector,
    gobo_sun_energy: float,
    gobo_spread_deg: float,
    gobo_auto_sharpness: bool,
    start_frame: int,
    num_frames: int,
    is_loop: bool,
    caustic_strength: float,
    secondary_caustics_img=None,
    caustic_golden_mix: float = 0.0,
    caustic_camera_max_peak: float = 0.0,
    tile_world_xy: bool = False,
    offshore_fade_start_m: float = 0.0,
    offshore_fade_end_m: float = 0.0,
    old_data_out: list | None = None,
):
    """Create or update the sharp adaptive collimated AREA gobo light for rig_id atomically."""
    fade_start = float(offshore_fade_start_m)
    fade_end = float(offshore_fade_end_m)
    if fade_end > 0.0 and fade_end <= fade_start:
        raise ValueError(
            f"offshore_fade_end_m ({fade_end}) must be greater than "
            f"offshore_fade_start_m ({fade_start}) when enabled."
        )

    warnings: list[str] = []
    warnings.extend(_check_world_sky_sun_disc(scene))

    e_x, e_y, e_z = _orthonormal_basis_from_sun(sun_dir_unit)
    neg_sz = max(-sun_dir_unit.z, _GOBO_MIN_NEG_SZ)

    p_floor_center = Vector((cx, cy, z_water - depth_m))
    clearance_corners, receiver_corners = _collect_gobo_scene_corners(
        scene,
        floor_obj,
        cx=cx,
        cy=cy,
        z_water=z_water,
        domain_size_m=domain_size_m,
        depth_m=depth_m,
        offshore_fade_end_m=fade_end,
        water_obj=water_obj,
    )

    max_along_neg_s = max((-(pt - p_floor_center).dot(sun_dir_unit) for pt in clearance_corners), default=0.0)
    t0 = max(
        max_along_neg_s + 2.0,
        max(4.0, 1.5 * domain_size_m) / neg_sz,
    )
    p_light = p_floor_center - t0 * sun_dir_unit

    min_safe_rad = math.radians(MIN_GPU_SAFE_SPREAD_DEG)
    req_rad = math.radians(float(gobo_spread_deg))
    if gobo_auto_sharpness:
        target_rad = 2.0 * math.atan(0.5 * float(dx_m) * neg_sz / max(t0, 1.0))
        spread_rad = max(min_safe_rad, min(req_rad, target_rad))
        if target_rad < min_safe_rad and req_rad >= min_safe_rad:
            blur_texels = (2.0 * t0 * math.tan(0.5 * spread_rad) / neg_sz) / max(float(dx_m), 1e-6)
            warnings.append(
                f"GPU-safe gobo spread floor ({MIN_GPU_SAFE_SPREAD_DEG:.2f} deg) overrode "
                f"auto-sharpness target ({math.degrees(target_rad):.3f} deg); "
                f"estimated blur is {blur_texels:.2f} texels."
            )
    else:
        spread_rad = req_rad
        if spread_rad < min_safe_rad:
            warnings.append(
                f"gobo_spread_deg={float(gobo_spread_deg):.3f} deg is below "
                f"{MIN_GPU_SAFE_SPREAD_DEG:.2f} deg; Cycles GPU fast_acosf attenuates "
                "narrow AREA spreads (>5% energy loss below 0.25 deg, zero below ~0.035 deg)."
            )
    spread_rad = max(0.0, min(math.pi, spread_rad))

    spread_pad = 2.0 * t0 * math.tan(0.5 * spread_rad) + max(0.1, 2.0 * float(dx_m))
    max_abs_px = max((abs((pt - p_light).dot(e_x)) for pt in receiver_corners), default=0.5 * domain_size_m)
    max_abs_py = max((abs((pt - p_light).dot(e_y)) for pt in receiver_corners), default=0.5 * domain_size_m)
    size_x = max(0.1, 2.0 * max_abs_px + spread_pad)
    size_y = max(0.1, 2.0 * max_abs_py + spread_pad)

    # Reuse existing gobo owned by water_obj for this rig_id if present.
    gobo_obj = None
    for obj in bpy.data.objects:
        if obj.get(own_mod.KEY_GOBO_RIG_ID) == rig_id and obj.get(own_mod.KEY_GOBO_OWNER_OBJ) is water_obj:
            gobo_obj = obj
            break

    # Build replacement light datablock completely off-object before mutating gobo_obj.
    light_data = bpy.data.lights.new(f"HoY_Gobo_{water_obj.name}", type="AREA")
    light_data[_KEY_MAT_RIG_ID] = rig_id
    created_new_gobo = False
    prev_state = None
    old_managed_data = None
    try:
        light_data.shape = "RECTANGLE"
        light_data.size = float(size_x)
        light_data.size_y = float(size_y)
        if hasattr(light_data, "spread"):
            light_data.spread = float(spread_rad)
        if hasattr(light_data, "normalize"):
            light_data.normalize = True

        # Copy sun appearance / color temperature.
        e_sun_eff = _effective_sun_energy(sun_obj, gobo_sun_energy)
        if sun_obj is not None and sun_obj.type == "LIGHT" and sun_obj.data.type == "SUN":
            src = sun_obj.data
            light_data.color = tuple(src.color)
            if hasattr(light_data, "exposure") and hasattr(src, "exposure"):
                light_data.exposure = float(src.exposure)
            if hasattr(light_data, "use_temperature") and hasattr(src, "use_temperature"):
                light_data.use_temperature = bool(src.use_temperature)
            if hasattr(light_data, "temperature") and hasattr(src, "temperature"):
                light_data.temperature = float(src.temperature)
        else:
            light_data.color = (1.0, 1.0, 1.0)
            if hasattr(light_data, "exposure"):
                light_data.exposure = 0.0
            if hasattr(light_data, "use_temperature"):
                light_data.use_temperature = False

        light_data.energy = float(e_sun_eff) * float(size_x) * float(size_y)

        # Build frozen M_2x2^-1 gobo shader node tree.
        det = e_x.x * e_y.y - e_x.y * e_y.x
        if abs(det) < 1e-6:
            det = 1e-6 if det >= 0.0 else -1e-6
        inv_00 = e_y.y / det
        inv_01 = -e_x.y / det
        inv_10 = -e_y.x / det
        inv_11 = e_x.x / det

        nt = _ensure_node_tree(light_data)
        _clear_node_tree(nt)

        out = nt.nodes.new("ShaderNodeOutputLight")
        out.location = (900, 0)

        em = nt.nodes.new("ShaderNodeEmission")
        em.location = (660, 0)
        em.inputs["Strength"].default_value = 1.0
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])

        geo = nt.nodes.new("ShaderNodeNewGeometry")
        geo.location = (-1000, 0)
        sep_p = nt.nodes.new("ShaderNodeSeparateXYZ")
        sep_p.location = (-820, 0)
        nt.links.new(geo.outputs["Parametric"], sep_p.inputs["Vector"])

        # l_x = (p_u - 0.5) * size_x, l_y = (p_v - 0.5) * size_y
        pu_c = _new_math(nt, "SUBTRACT", location=(-640, 120))
        pu_c.inputs[1].default_value = 0.5
        nt.links.new(sep_p.outputs["X"], pu_c.inputs[0])
        lx = _new_math(nt, "MULTIPLY", location=(-480, 120))
        lx.inputs[1].default_value = float(size_x)
        nt.links.new(pu_c.outputs["Value"], lx.inputs[0])

        pv_c = _new_math(nt, "SUBTRACT", location=(-640, -100))
        pv_c.inputs[1].default_value = 0.5
        nt.links.new(sep_p.outputs["Y"], pv_c.inputs[0])
        ly = _new_math(nt, "MULTIPLY", location=(-480, -100))
        ly.inputs[1].default_value = float(size_y)
        nt.links.new(pv_c.outputs["Value"], ly.inputs[0])

        # (dX, dY)^T = M_2x2^-1 (l_x, l_y)^T
        m00 = _new_math(nt, "MULTIPLY", location=(-300, 200))
        m00.inputs[1].default_value = float(inv_00)
        nt.links.new(lx.outputs["Value"], m00.inputs[0])
        m01 = _new_math(nt, "MULTIPLY", location=(-300, 80))
        m01.inputs[1].default_value = float(inv_01)
        nt.links.new(ly.outputs["Value"], m01.inputs[0])
        dx_w = _new_math(nt, "ADD", location=(-140, 140))
        nt.links.new(m00.outputs["Value"], dx_w.inputs[0])
        nt.links.new(m01.outputs["Value"], dx_w.inputs[1])

        m10 = _new_math(nt, "MULTIPLY", location=(-300, -60))
        m10.inputs[1].default_value = float(inv_10)
        nt.links.new(lx.outputs["Value"], m10.inputs[0])
        m11 = _new_math(nt, "MULTIPLY", location=(-300, -180))
        m11.inputs[1].default_value = float(inv_11)
        nt.links.new(ly.outputs["Value"], m11.inputs[0])
        dy_w = _new_math(nt, "ADD", location=(-140, -120))
        nt.links.new(m10.outputs["Value"], dy_w.inputs[0])
        nt.links.new(m11.outputs["Value"], dy_w.inputs[1])

        u_div = _new_math(nt, "DIVIDE", location=(20, 140))
        u_div.inputs[1].default_value = float(domain_size_m)
        nt.links.new(dx_w.outputs["Value"], u_div.inputs[0])
        u_val = _new_math(nt, "ADD", location=(160, 140))
        u_val.inputs[1].default_value = 0.5
        nt.links.new(u_div.outputs["Value"], u_val.inputs[0])

        v_div = _new_math(nt, "DIVIDE", location=(20, -120))
        v_div.inputs[1].default_value = float(domain_size_m)
        nt.links.new(dy_w.outputs["Value"], v_div.inputs[0])
        v_val = _new_math(nt, "ADD", location=(160, -120))
        v_val.inputs[1].default_value = 0.5
        nt.links.new(v_div.outputs["Value"], v_val.inputs[0])

        uv_comb = nt.nodes.new("ShaderNodeCombineXYZ")
        uv_comb.location = (300, 10)
        nt.links.new(u_val.outputs["Value"], uv_comb.inputs["X"])
        nt.links.new(v_val.outputs["Value"], uv_comb.inputs["Y"])

        ext = "REPEAT" if (mode == "periodic" or tile_world_xy) else "CLIP"

        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.name = "HoY_GoboCausticsSeq1"
        tex.location = (220, 320)
        tex.image = caustics_img
        tex.extension = ext
        tex.interpolation = "Linear"
        configure_image_user(tex.image_user, start_frame=start_frame, num_frames=num_frames, is_loop=is_loop)
        nt.links.new(uv_comb.outputs["Vector"], tex.inputs["Vector"])

        # Always create standardized control nodes on gobo trees (single authoritative strength: HoY_CausticStrength).
        cs_val = nt.nodes.new("ShaderNodeValue")
        cs_val.name = NODE_CAUSTIC_STRENGTH
        cs_val.label = "Caustic Strength"
        cs_val.location = (220, -240)
        cs_val.outputs[0].default_value = float(caustic_strength)

        gm_val = nt.nodes.new("ShaderNodeValue")
        gm_val.name = NODE_CAUSTIC_GOLDEN_MIX
        gm_val.label = "Caustic Golden Mix"
        gm_val.location = (220, -120)
        gm_val.outputs[0].default_value = max(0.0, min(1.0, float(caustic_golden_mix)))

        pk_val = nt.nodes.new("ShaderNodeValue")
        pk_val.name = NODE_CAUSTIC_CAMERA_MAX_PEAK
        pk_val.label = "Caustic Camera Max Peak"
        pk_val.location = (220, -360)
        pk_val.outputs[0].default_value = max(0.0, float(caustic_camera_max_peak))

        if secondary_caustics_img is not None:
            tex2 = nt.nodes.new("ShaderNodeTexImage")
            tex2.name = "HoY_GoboCausticsSeq2"
            tex2.location = (220, 560)
            tex2.image = secondary_caustics_img
            tex2.extension = ext
            tex2.interpolation = "Linear"
            configure_image_user(tex2.image_user, start_frame=start_frame, num_frames=num_frames, is_loop=is_loop)
            nt.links.new(uv_comb.outputs["Vector"], tex2.inputs["Vector"])

            mix_seq = _new_mix_rgba(nt, location=(360, 420), clamp_factor=True)
            mix_seq.clamp_result = False
            nt.links.new(gm_val.outputs[0], _sock_by_name_type(mix_seq.inputs, "Factor", "VALUE"))
            nt.links.new(tex.outputs["Color"], _sock_by_name_type(mix_seq.inputs, "A", "RGBA"))
            nt.links.new(tex2.outputs["Color"], _sock_by_name_type(mix_seq.inputs, "B", "RGBA"))
            c_raw_sock = _sock_by_name_type(mix_seq.outputs, "Result", "RGBA")
        else:
            c_raw_sock = tex.outputs["Color"]

        # Apply camera peak cap (>= 1.0 when > 0.0) BEFORE mixing with neutral white (1, 1, 1).
        from . import _caustic_splice as cs_mod

        c_capped_sock = cs_mod._build_camera_cap_and_diffuse_clamp(
            nt, c_raw_sock, pk_val, location=(360, 120)
        )

        if mode == "bounded" and not tile_world_xy:
            in_bounds = _build_in_bounds_mask(nt, u_val.outputs["Value"], v_val.outputs["Value"], location=(300, -340))
            eff_fac = _new_math(nt, "MULTIPLY", location=(460, -180))
            nt.links.new(cs_val.outputs[0], eff_fac.inputs[0])
            nt.links.new(in_bounds, eff_fac.inputs[1])
            fac_sock = eff_fac.outputs["Value"]
        else:
            fac_sock = cs_val.outputs[0]

        if fade_end > 0.0:
            fade_sock = cs_mod.build_offshore_fade_mask(
                nt,
                dx_w.outputs["Value"],
                dy_w.outputs["Value"],
                0.0,
                0.0,
                fade_start,
                fade_end,
                location=(320, -560),
            )
            eff_fade = _new_math(nt, "MULTIPLY", location=(560, -240))
            nt.links.new(fac_sock, eff_fade.inputs[0])
            nt.links.new(fade_sock, eff_fade.inputs[1])
            fac_sock = eff_fade.outputs["Value"]

        mix_col = _new_mix_rgba(nt, location=(680, 120), clamp_factor=True)
        mix_col.clamp_result = False
        nt.links.new(fac_sock, _sock_by_name_type(mix_col.inputs, "Factor", "VALUE"))
        _sock_by_name_type(mix_col.inputs, "A", "RGBA").default_value = (1.0, 1.0, 1.0, 1.0)
        nt.links.new(c_capped_sock, _sock_by_name_type(mix_col.inputs, "B", "RGBA"))
        nt.links.new(_sock_by_name_type(mix_col.outputs, "Result", "RGBA"), em.inputs["Color"])

        # Validate complete light node tree before swapping onto gobo_obj.
        if out.inputs.get("Surface") is None or not out.inputs["Surface"].is_linked:
            raise RuntimeError("Built gobo light node tree is missing a linked Surface output.")

        from . import _lighting_sync as ls_mod

        if gobo_obj is None:
            gobo_obj = bpy.data.objects.new(f"HoY_Gobo_{water_obj.name}", light_data)
            scene.collection.objects.link(gobo_obj)
            created_new_gobo = True
        else:
            old_managed_data = gobo_obj.get(own_mod.KEY_GOBO_MANAGED_DATA)
            prev_state = _snapshot_gobo_state(gobo_obj, scene)
            if gobo_obj.name not in scene.collection.objects and len(gobo_obj.users_scene) == 0:
                scene.collection.objects.link(gobo_obj)
            gobo_obj.data = light_data

        # Transform matrix: columns are (e_x, e_y, e_z) with -e_z == s_hat.
        gobo_obj.matrix_world = Matrix(
            (
                (e_x.x, e_y.x, e_z.x, p_light.x),
                (e_x.y, e_y.y, e_z.y, p_light.y),
                (e_x.z, e_y.z, e_z.z, p_light.z),
                (0.0, 0.0, 0.0, 1.0),
            )
        )

        # Ray visibility flags.
        gobo_obj.visible_camera = False
        gobo_obj.visible_glossy = False
        gobo_obj.visible_transmission = False
        gobo_obj.visible_volume_scatter = False
        gobo_obj.visible_diffuse = True
        if hasattr(gobo_obj, "visible_shadow"):
            gobo_obj.visible_shadow = False

        gobo_obj[own_mod.KEY_GOBO_RIG_ID] = rig_id
        gobo_obj[own_mod.KEY_GOBO_OWNER_OBJ] = water_obj
        gobo_obj[own_mod.KEY_GOBO_FLOOR_OBJ] = floor_obj
        gobo_obj[own_mod.KEY_GOBO_SUN_OBJ] = sun_obj
        gobo_obj[own_mod.KEY_GOBO_MANAGED_DATA] = light_data

        # Persist gobo build descriptor & clear stale NIGHT base energy so sync rebuilds atomically.
        ls_mod.persist_gobo_build_descriptor(
            gobo_obj,
            cx=cx,
            cy=cy,
            z_water=z_water,
            domain_size_m=domain_size_m,
            depth_m=depth_m,
            dx_m=dx_m,
            mode=mode,
            sun_dir_unit=sun_dir_unit,
            gobo_sun_energy=gobo_sun_energy,
            gobo_spread_deg=gobo_spread_deg,
            gobo_auto_sharpness=gobo_auto_sharpness,
            start_frame=start_frame,
            num_frames=num_frames,
            is_loop=is_loop,
            caustic_strength=caustic_strength,
            caustic_golden_mix=caustic_golden_mix,
            caustic_camera_max_peak=caustic_camera_max_peak,
            tile_world_xy=tile_world_xy,
            offshore_fade_start_m=fade_start,
            offshore_fade_end_m=fade_end,
        )

        warnings.extend(ll_mod.attach_gobo_floor_inclusion(gobo_obj, floor_obj, rig_id))
    except Exception:
        if created_new_gobo and gobo_obj is not None:
            try:
                ll_mod.release_gobo_light_linking(gobo_obj)
                bpy.data.objects.remove(gobo_obj, do_unlink=True)
            except ReferenceError:
                pass
        elif prev_state is not None and gobo_obj is not None:
            _restore_gobo_state(gobo_obj, prev_state, scene)
        try:
            if light_data.users == 0:
                bpy.data.lights.remove(light_data)
        except ReferenceError:
            pass
        raise

    # Swap succeeded: defer or immediately retire old managed light datablock.
    if (
        old_managed_data is not None
        and old_managed_data is not light_data
        and old_managed_data.get(_KEY_MAT_RIG_ID) == rig_id
    ):
        if old_data_out is not None:
            old_data_out.append((old_managed_data, rig_id))
        else:
            try:
                if old_managed_data.users == 0:
                    bpy.data.lights.remove(old_managed_data)
            except ReferenceError:
                pass

    return gobo_obj, warnings


_MAX_WATER_SUBDIV_FACES = 250_000


def _same_mod(a, b) -> bool:
    """Compare two Blender modifier RNA wrappers reliably."""
    if a is None or b is None:
        return False
    if a == b:
        return True
    try:
        return int(a.persistent_uid) == int(b.persistent_uid)
    except Exception:  # noqa: BLE001
        return False


def _ensure_water_subsurf(water_obj, *, enabled: bool) -> str | None:
    if not enabled:
        own_mod.remove_managed_subsurf_modifier(water_obj)
        return None
    from . import fountain_rigs

    fountain_rigs.persist_legacy_impact_uids(water_obj)
    mod = own_mod.find_managed_subsurf_modifier(water_obj)
    if (
        mod is None
        and own_mod.has_stored_uid(water_obj, own_mod.KEY_WATER_SUBSURF_UID)
        and own_mod.has_water_subsurf_candidate(water_obj)
    ):
        return (
            f"Skipped creating HoY_Water_Subsurf on '{water_obj.name}' because "
            f"'{own_mod.KEY_WATER_SUBSURF_UID}' is unresolved alongside an existing "
            f"HoY_Water_Subsurf Simple Subsurf modifier; remove or rename it manually before rebuilding."
        )
    impact_sub = fountain_rigs._find_managed_impact_subdiv(water_obj)
    base_faces = max(1, len(water_obj.data.polygons))
    other_lvl = 0
    for m in water_obj.modifiers:
        if m.type != "SUBSURF" or not (m.show_viewport or m.show_render):
            continue
        if _same_mod(m, mod) or _same_mod(m, impact_sub):
            continue
        other_lvl += max(int(m.levels), int(m.render_levels))
    best_lvl = 0
    for lvl in range(0, 6):
        if fountain_rigs.estimate_subdiv_faces(water_obj.data, other_lvl + lvl) <= _MAX_WATER_SUBDIV_FACES:
            best_lvl = lvl
        else:
            break
    warnings_out: list[str] = []
    # Pre-clamp managed impact subdivision BEFORE raising water subdivision so combined faces never spike!
    if impact_sub is not None:
        imp_req = max(int(impact_sub.levels), int(impact_sub.render_levels))
        imp_best = 0
        for lvl in range(0, imp_req + 1):
            if fountain_rigs.estimate_subdiv_faces(water_obj.data, other_lvl + best_lvl + lvl) <= _MAX_WATER_SUBDIV_FACES:
                imp_best = lvl
            else:
                break
        if imp_best == 0:
            water_obj.modifiers.remove(impact_sub)
            if fountain_rigs.KEY_IMPACT_SUBDIV_UID in water_obj:
                del water_obj[fountain_rigs.KEY_IMPACT_SUBDIV_UID]
            warnings_out.append(
                f"Removed managed HoY_ImpactSubdiv on '{water_obj.name}' before applying water subdivision "
                f"to stay within {_MAX_WATER_SUBDIV_FACES:,}-face budget."
            )
        elif imp_best < imp_req:
            impact_sub.levels = imp_best
            impact_sub.render_levels = imp_best
            warnings_out.append(
                f"Pre-clamped HoY_ImpactSubdiv from {imp_req} to {imp_best} on '{water_obj.name}' "
                f"for combined {_MAX_WATER_SUBDIV_FACES:,}-face budget."
            )
    if best_lvl == 0:
        if mod is not None:
            own_mod.remove_managed_subsurf_modifier(water_obj)
        warnings_out.append(
            f"Skipped managed HoY_Water_Subsurf on '{water_obj.name}' to stay within "
            f"{_MAX_WATER_SUBDIV_FACES:,}-face budget (base_faces={base_faces}, existing_subsurf={other_lvl})."
        )
        return " ".join(warnings_out)
    if mod is None:
        mod = water_obj.modifiers.new("HoY_Water_Subsurf", type="SUBSURF")
        water_obj[own_mod.KEY_WATER_SUBSURF_UID] = int(mod.persistent_uid)
    mod.subdivision_type = "SIMPLE"
    mod.render_levels = best_lvl
    mod.levels = min(4, best_lvl)
    if best_lvl < 5:
        warnings_out.append(
            f"Clamped HoY_Water_Subsurf render level from 5 to {best_lvl} on '{water_obj.name}' "
            f"(base_faces={base_faces}, existing_subsurf={other_lvl}, budget={_MAX_WATER_SUBDIV_FACES:,})."
        )
    # Keep managed water subdivision strictly BEFORE managed impact ripples and managed spray (even if renamed).
    sub_idx = water_obj.modifiers.find(mod.name)
    earliest = len(water_obj.modifiers)
    spray_mod = own_mod.find_managed_spray_modifier(water_obj)
    rip_mod = fountain_rigs._find_managed_impact_ripples(water_obj)
    for blocker in (spray_mod, rip_mod):
        if blocker is not None:
            b_idx = water_obj.modifiers.find(blocker.name)
            if b_idx >= 0:
                earliest = min(earliest, b_idx)
    if earliest < sub_idx:
        water_obj.modifiers.move(sub_idx, earliest)
    return " ".join(warnings_out) if warnings_out else None


def apply_water_caustic_rig(
    scene,
    water_obj,
    floor_obj,
    *,
    height_pattern_first: str | Path,
    normal_pattern_first: str | Path,
    caustics_pattern_first: str | Path,
    start_frame: int = 1,
    num_frames: int = 56,
    is_loop: bool = True,
    domain_size_m: float = 4.0,
    depth_m: float = 1.4,
    dx_m: float | None = None,
    mode: str = "periodic",
    ior: float = 1.333,
    sun_obj=None,
    sun_dir: tuple[float, float, float] = (0.25, -0.20, -0.947),
    gobo_sun_energy: float = 5.0,
    gobo_spread_deg: float = MIN_GPU_SAFE_SPREAD_DEG,
    gobo_auto_sharpness: bool = True,
    projection_mode: str = "GOBO_PLUS_ABSORPTION",
    allow_planar_gobo_on_bathymetry: bool = False,
    bathymetry_used: bool = False,
    surface_height_path: str | Path | None = None,
    surface_height_used: bool = False,
    foam_pattern_first: str | Path | None = None,
    foam_used: bool = False,
    foam_strength: float = 0.85,
    shore_foam_strength: float = 0.85,
    foam_color: tuple[float, float, float] = (0.94, 0.96, 0.98),
    foam_roughness: float = 0.45,
    use_true_displacement: bool = False,
    caustic_strength: float = 1.0,
    absorption_rgb: tuple[float, float, float] = (0.22, 0.055, 0.035),
    absorption_density: float = 1.0,
    apply_h3_cycles_preset: bool = True,
    cpu_only: bool = False,
    manifest: dict | None = None,
    seq_dir: str | Path | None = None,
    # v0.2.0 backwards-compatible additions
    splice_into_existing_material: bool = False,
    splice_apply_absorption: bool = True,
    splice_into_existing_water: bool = False,
    water_normal_blend: float = 0.85,
    water_shader_style: str = "GLASS",
    center_xy: tuple[float, float] | None = None,
    tile_world_xy: bool = False,
    offshore_fade_start_m: float = 0.0,
    offshore_fade_end_m: float = 0.0,
    target_materials=None,
    receiver_collection=None,
    secondary_caustics_pattern_first: str | Path | None = None,
    secondary_manifest: dict | None = None,
    secondary_seq_dir: str | Path | None = None,
    caustic_golden_mix: float = 0.0,
    caustic_contrast: float = 1.0,
    caustic_camera_max_peak: float = 0.0,
    fix_open_sheet_normals: bool = False,
) -> dict:
    """Assemble or update the complete managed water caustic rig."""
    if water_obj is None or water_obj.type != "MESH":
        raise ValueError("water_obj must be a valid Mesh object.")
    if projection_mode not in _PROJECTION_MODES:
        raise ValueError(f"Unsupported projection_mode: {projection_mode}")
    style_u = str(water_shader_style or "GLASS").upper()
    if style_u not in _WATER_SHADER_STYLES:
        raise ValueError(f"Unsupported water_shader_style: {water_shader_style!r}")
    if floor_obj is not None and floor_obj is water_obj:
        raise ValueError(
            f"projection_mode '{projection_mode}' requires floor_obj to be distinct from water_obj."
        )

    if float(offshore_fade_end_m) > 0.0 and float(offshore_fade_end_m) <= float(offshore_fade_start_m):
        raise ValueError(
            f"offshore_fade_end_m ({float(offshore_fade_end_m)}) must be greater than "
            f"offshore_fade_start_m ({float(offshore_fade_start_m)}) when enabled."
        )
    target_materials = list(target_materials) if target_materials is not None else None

    if getattr(bpy.context, "view_layer", None) is not None:
        bpy.context.view_layer.update()

    # Preflight declared EXR assets BEFORE reconciling orphans, resolving IDs, or mutating scene.
    # Enforce single authoritative asset descriptor when manifest/seq_dir are provided.
    if (manifest is None) != (seq_dir is None):
        raise ValueError("manifest and seq_dir must both be supplied together (or both omitted).")
    primary_res_mf: int | None = None
    if manifest is not None and seq_dir is not None:
        validate_declared_exr_assets(seq_dir, manifest, require_foam=False)
        mf_files = manifest["files"]
        mf_cfg = manifest["config"]
        seq_root = Path(seq_dir)
        start_frame = int(mf_files["start_frame"])
        num_frames = int(mf_files["num_frames"])
        is_loop = bool(mf_cfg.get("loop", True))
        mode = str(mf_cfg.get("mode", mode))
        domain_size_m = float(mf_cfg.get("domain_size_m", domain_size_m))
        depth_m = float(mf_cfg.get("depth_m", depth_m))
        ior = float(mf_cfg.get("ior", ior))
        res_mf = int(mf_cfg["resolution"])
        primary_res_mf = res_mf
        dx_m = domain_size_m / float(res_mf)
        if sun_obj is None and isinstance(mf_cfg.get("sun_dir"), (list, tuple)) and len(mf_cfg["sun_dir"]) == 3:
            sd = mf_cfg["sun_dir"]
            sun_dir = (float(sd[0]), float(sd[1]), float(sd[2]))
        bathymetry_used = bool(mf_files.get("bathymetry_used", False))
        height_pattern_first = seq_root / (mf_files["height_pattern"] % start_frame)
        normal_pattern_first = seq_root / (mf_files["normal_pattern"] % start_frame)
        caustics_pattern_first = seq_root / (mf_files["caustics_pattern"] % start_frame)
        surface_height_used = bool(mf_files.get("surface_height_used", False))
        surface_height_path = (
            (seq_root / mf_files["surface_height_file"]) if surface_height_used else None
        )
        foam_used = bool(mf_files.get("foam_used", False))
        foam_pattern_first = (
            (seq_root / (mf_files["foam_pattern"] % start_frame)) if foam_used else None
        )
    else:
        import OpenImageIO as oiio

        def _check_direct_exr(p: str | Path | None, label: str) -> None:
            if p is None or not Path(p).is_file():
                raise FileNotFoundError(f"Declared {label} EXR asset is missing: {p}")
            inp = oiio.ImageInput.open(str(p))
            if inp is None:
                raise RuntimeError(f"Unreadable {label} EXR asset {p}: {oiio.geterror() or 'open failed'}")
            try:
                if inp.format_name() != "openexr":
                    raise ValueError(f"{label} asset {p} must be OpenEXR (got {inp.format_name()!r}).")
            finally:
                inp.close()

        _check_direct_exr(height_pattern_first, "height")
        _check_direct_exr(normal_pattern_first, "normal")
        _check_direct_exr(caustics_pattern_first, "caustics")
        if surface_height_used or surface_height_path is not None:
            _check_direct_exr(surface_height_path, "surface_height")
        if foam_used or foam_pattern_first is not None:
            _check_direct_exr(foam_pattern_first, "foam")

    # Preflight secondary sequence completely BEFORE any scene mutation.
    if (secondary_manifest is None) != (secondary_seq_dir is None):
        raise ValueError("secondary_manifest and secondary_seq_dir must both be supplied together (or both omitted).")
    secondary_sun_dir_unit: Vector | None = None
    secondary_ior: float | None = None
    if secondary_manifest is not None and secondary_seq_dir is not None:
        validate_declared_exr_assets(secondary_seq_dir, secondary_manifest, require_foam=False)
        sf_files = secondary_manifest["files"]
        sf_cfg = secondary_manifest["config"]
        sec_sf = int(sf_files["start_frame"])
        sec_nf = int(sf_files["num_frames"])
        sec_res = int(sf_cfg["resolution"])
        sec_dom = float(sf_cfg.get("domain_size_m", domain_size_m))
        sec_mode = str(sf_cfg.get("mode", mode))
        sec_loop = bool(sf_cfg.get("loop", is_loop))
        sec_depth = float(sf_cfg.get("depth_m", depth_m))
        sec_bathy = bool(sf_files.get("bathymetry_used", False))
        sec_surf = bool(sf_files.get("surface_height_used", False))
        if sec_sf != int(start_frame) or sec_nf != int(num_frames):
            raise ValueError(
                f"Secondary sequence frame range ({sec_sf}, {sec_nf}) != primary ({start_frame}, {num_frames})."
            )
        if primary_res_mf is not None and sec_res != primary_res_mf:
            raise ValueError(
                f"Secondary sequence resolution ({sec_res}) != primary ({primary_res_mf})."
            )
        if abs(sec_dom - float(domain_size_m)) > 1e-6:
            raise ValueError(
                f"Secondary sequence domain_size_m ({sec_dom}) != primary ({domain_size_m})."
            )
        if sec_mode != str(mode):
            raise ValueError(f"Secondary sequence mode ({sec_mode!r}) != primary ({mode!r}).")
        if sec_loop != bool(is_loop):
            raise ValueError(f"Secondary sequence loop ({sec_loop}) != primary ({is_loop}).")
        if abs(sec_depth - float(depth_m)) > 1e-6:
            raise ValueError(
                f"Secondary sequence depth_m ({sec_depth}) != primary ({depth_m})."
            )
        if sec_bathy != bool(bathymetry_used):
            raise ValueError(
                f"Secondary sequence bathymetry_used ({sec_bathy}) != primary ({bathymetry_used})."
            )
        if sec_surf != bool(surface_height_used):
            raise ValueError(
                f"Secondary sequence surface_height_used ({sec_surf}) != primary ({surface_height_used})."
            )
        pri_bathy_sha = manifest["files"].get("bathymetry_sha256") if manifest is not None else None
        sec_bathy_sha = sf_files.get("bathymetry_sha256")
        if pri_bathy_sha is not None and sec_bathy_sha is not None and str(pri_bathy_sha) != str(sec_bathy_sha):
            raise ValueError(
                f"Secondary sequence bathymetry_sha256 ({sec_bathy_sha!r}) != primary ({pri_bathy_sha!r})."
            )
        secondary_ior = float(sf_cfg.get("ior", ior))
        if isinstance(sf_cfg.get("sun_dir"), (list, tuple)) and len(sf_cfg["sun_dir"]) == 3:
            sd2 = sf_cfg["sun_dir"]
            secondary_sun_dir_unit = _normalize_sun_dir((float(sd2[0]), float(sd2[1]), float(sd2[2])))
        secondary_caustics_pattern_first = Path(secondary_seq_dir) / (sf_files["caustics_pattern"] % sec_sf)
    elif secondary_caustics_pattern_first is not None:
        import OpenImageIO as oiio

        sec_p = Path(secondary_caustics_pattern_first)
        if not sec_p.is_file():
            raise FileNotFoundError(f"Declared secondary caustics EXR asset is missing: {sec_p}")
        inp = oiio.ImageInput.open(str(sec_p))
        if inp is None:
            raise RuntimeError(f"Unreadable secondary caustics EXR {sec_p}: {oiio.geterror() or 'open failed'}")
        try:
            if inp.format_name() != "openexr":
                raise ValueError(f"Secondary caustics asset {sec_p} must be OpenEXR (got {inp.format_name()!r}).")
        finally:
            inp.close()

    # Validate floor requirements & ownership BEFORE mutating the scene.
    if projection_mode in ("GOBO_PLUS_ABSORPTION", "LIGHT_GOBO"):
        if not own_mod.is_obj_live(floor_obj) or floor_obj.type != "MESH":
            raise ValueError(
                f"projection_mode '{projection_mode}' requires a distinct, live Mesh floor_obj."
            )
    if floor_obj is not None:
        own_mod.check_floor_owner_conflict(floor_obj, water_obj)

    # Read-only effective projection mode, domain center, and spray/receiver preflight
    # BEFORE reconciling orphans, resolving IDs, or mutating any scene datablock.
    from . import _caustic_splice as cs_mod

    non_planar_water = bool(surface_height_used or surface_height_path is not None)
    cx, cy, z_water = cs_mod.resolve_domain_center_and_z(
        water_obj, center_xy=center_xy, use_top_z=(not non_planar_water)
    )
    if dx_m is None:
        dx_m = float(domain_size_m) / 512.0

    effective_mode = projection_mode
    mode_warnings: list[str] = []
    if floor_obj is not None and effective_mode in ("GOBO_PLUS_ABSORPTION", "LIGHT_GOBO"):
        floor_corners = _world_bbox_corners(floor_obj)
        floor_max_z = max((c.z for c in floor_corners), default=z_water - depth_m)
        emergent = floor_max_z > (z_water + 1e-3)
        fade_oversized = (
            float(offshore_fade_end_m) > 0.0
            and any(
                math.hypot(c.x - cx, c.y - cy) > float(offshore_fade_end_m) + 1e-3
                for c in floor_corners
            )
        )
        if fade_oversized:
            effective_mode = "SHADER_PROJECTION"
            mode_warnings.append(
                f"Auto-switched projection_mode from '{projection_mode}' to 'SHADER_PROJECTION' "
                f"because floor '{floor_obj.name}' extends beyond offshore_fade_end_m="
                f"{float(offshore_fade_end_m):.2f}m (prevents dark cutoffs outside the gobo fade box)."
            )
        elif (bathymetry_used or emergent or non_planar_water) and not allow_planar_gobo_on_bathymetry:
            effective_mode = "SHADER_PROJECTION"
            if bathymetry_used:
                reason = "bathymetry"
            elif non_planar_water:
                reason = "non-planar water surface"
            else:
                reason = "emergent floor geometry above water plane"
            mode_warnings.append(
                f"Auto-switched projection_mode from '{projection_mode}' to 'SHADER_PROJECTION' "
                f"due to {reason}. Set allow_planar_gobo_on_bathymetry=True to override."
            )

    wants_splice = bool(
        splice_into_existing_material
        or receiver_collection is not None
        or bool(target_materials)
    )
    existing_rig_id_for_preflight = water_obj.get(own_mod.KEY_WATER_RIG_ID)
    splice_floor_now = bool(splice_into_existing_material and effective_mode != "LIGHT_GOBO")
    floor_proj_en = (effective_mode == "SHADER_PROJECTION")
    receiver_assignments = None
    receiver_plan_warnings: list[str] = []
    if wants_splice:
        receiver_assignments, receiver_plan_warnings = cs_mod._plan_receiver_assignments(
            water_obj=water_obj,
            floor_obj=floor_obj,
            splice_floor=splice_floor_now,
            floor_shader_projection=floor_proj_en,
            receiver_collection=receiver_collection,
            target_materials=target_materials,
            rig_id=str(existing_rig_id_for_preflight or ""),
        )

    # Preflight spray ownership AND candidate budget BEFORE any scene mutation.
    if foam_pattern_first is not None and Path(foam_pattern_first).is_file():
        from . import gn_ripples

        preflight_spray_mod = gn_ripples.resolve_spray_modifier_for_rebuild(water_obj)
        if preflight_spray_mod is not None:
            gn_ripples.validate_spray_refresh_budget(
                water_obj,
                preflight_spray_mod,
                cx=cx,
                cy=cy,
                offshore_fade_end_m=offshore_fade_end_m,
            )

    # Reconcile orphaned rigs now that ALL read-only preflight passed.
    own_mod.reconcile_orphaned_rigs(scene=scene)

    if target_materials:
        for m in target_materials:
            if m is not None and not own_mod._is_valid_datablock(m):
                raise ValueError(
                    "An explicit target_materials entry is no longer valid after orphan "
                    "reconciliation (it may have been an orphaned managed material copy)."
                )

    warnings: list[str] = list(mode_warnings)
    if tile_world_xy and mode == "bounded":
        warnings.append(
            "tile_world_xy=True with mode='bounded' forces REPEAT extension and disables "
            "the [0,1]^2 bounds mask; use mode='periodic' for seamless tile edges."
        )

    # Check (and optionally fix) open-sheet +Z water normals.
    norm_res = cs_mod.ensure_open_water_upward_normals(water_obj, fix=bool(fix_open_sheet_normals))
    if norm_res.get("warning"):
        warnings.append(norm_res["warning"])

    rig_id, was_duplicate = own_mod.resolve_water_rig_id(water_obj)
    if was_duplicate:
        warnings.append(
            f"Detected duplicate water object '{water_obj.name}'; assigned fresh rig ID."
        )
        # Re-resolve authoritative receiver plan if duplicate minted a fresh rig ID.
        if wants_splice:
            receiver_assignments, receiver_plan_warnings = cs_mod._plan_receiver_assignments(
                water_obj=water_obj,
                floor_obj=floor_obj,
                splice_floor=splice_floor_now,
                floor_shader_projection=floor_proj_en,
                receiver_collection=receiver_collection,
                target_materials=target_materials,
                rig_id=rig_id,
            )

    sun_dir_unit = _sun_dir_from_object(sun_obj) if sun_obj is not None else _normalize_sun_dir(sun_dir)
    if secondary_sun_dir_unit is None:
        secondary_sun_dir_unit = sun_dir_unit
    if secondary_ior is None:
        secondary_ior = float(ior)

    # Snapshot pre-mutation state for transactional rollback on unexpected failure.
    def _snap_obj_state(ob):
        if ob is None:
            return None
        slots = [(i, str(s.link), s.material) for i, s in enumerate(getattr(ob, "material_slots", ()))]
        data = getattr(ob, "data", None)
        data_mats = list(data.materials) if (data is not None and hasattr(data, "materials")) else None
        idprops = {k: _copy_idprop_value(ob[k]) for k in list(ob.keys()) if str(k).startswith("hoy_water_")}
        return {"obj": ob, "slots": slots, "data": data, "data_mats": data_mats, "idprops": idprops}

    def _restore_obj_state(snap):
        if snap is None:
            return
        ob = snap["obj"]
        try:
            # Restore mesh/slots BEFORE idprops so restoring KEY_*_COPIED_MESH does not
            # artificially inflate ob.data.users above 1 during single-user slot restoration.
            if snap["data"] is not None and getattr(ob, "data", None) is not snap["data"]:
                ob.data = snap["data"]
            if (
                snap["data_mats"] is not None
                and snap["data"] is not None
                and getattr(snap["data"], "users", 1) == 1
            ):
                while len(snap["data"].materials) > len(snap["data_mats"]):
                    snap["data"].materials.pop()
                while len(snap["data"].materials) < len(snap["data_mats"]):
                    snap["data"].materials.append(None)
                for di, dm in enumerate(snap["data_mats"]):
                    if di < len(snap["data"].materials):
                        if dm is not None and not own_mod._is_valid_datablock(dm):
                            continue
                        snap["data"].materials[di] = dm
            cur_data = getattr(ob, "data", None)
            if (
                cur_data is not None
                and hasattr(cur_data, "materials")
                and getattr(cur_data, "users", 1) == 1
                and len(ob.material_slots) < len(snap["slots"])
            ):
                while len(ob.material_slots) < len(snap["slots"]):
                    cur_data.materials.append(None)
            for si, slink, smat in snap["slots"]:
                if si < len(ob.material_slots):
                    slot = ob.material_slots[si]
                    if smat is not None and not own_mod._is_valid_datablock(smat):
                        fallback = None
                        for mk, ik in (
                            (own_mod.KEY_FLOOR_ORIG_MAT, own_mod.KEY_FLOOR_ORIG_SLOT_IDX),
                            (own_mod.KEY_WATER_ORIG_MAT, own_mod.KEY_WATER_SLOT_IDX),
                        ):
                            if si == int(snap["idprops"].get(ik, -1)):
                                cand = snap["idprops"].get(mk)
                                if cand is not None and own_mod._is_valid_datablock(cand):
                                    fallback = cand
                                    break
                        smat = fallback
                    if slink == "DATA":
                        if slot.link == "OBJECT":
                            slot.material = None
                        slot.link = "DATA"
                        if getattr(ob.data, "users", 1) == 1:
                            slot.material = smat
                        else:
                            data_mat = ob.data.materials[si] if si < len(ob.data.materials) else None
                            if data_mat is not smat:
                                slot.link = "OBJECT"
                                slot.material = smat
                    else:
                        slot.link = slink
                        slot.material = smat
            for k in [k for k in list(ob.keys()) if str(k).startswith("hoy_water_")]:
                if k not in snap["idprops"]:
                    del ob[k]
            for k, v in snap["idprops"].items():
                try:
                    ob[k] = _copy_idprop_value(v)
                except Exception:  # noqa: BLE001
                    pass
        except Exception:  # noqa: BLE001
            pass

    prev_sun = water_obj.get(own_mod.KEY_WATER_SUN_OBJ)
    prev_floor = water_obj.get(own_mod.KEY_WATER_FLOOR_OBJ)
    prev_gobo = water_obj.get(own_mod.KEY_WATER_GOBO_OBJ)
    existing_water_mat = water_obj.get(own_mod.KEY_WATER_MANAGED_MAT)
    existing_floor_mat = None
    if floor_obj is not None and floor_obj.get(own_mod.KEY_FLOOR_RIG_ID) == rig_id and floor_obj.get(own_mod.KEY_FLOOR_OWNER_OBJ) is water_obj:
        existing_floor_mat = floor_obj.get(own_mod.KEY_FLOOR_MANAGED_MAT)

    tx_water_snap = _snap_obj_state(water_obj)
    tx_floor_snap = _snap_obj_state(floor_obj)
    tx_prev_floor_snap = _snap_obj_state(prev_floor) if (prev_floor is not None and prev_floor is not floor_obj) else None
    tx_gobo_snap = _snapshot_gobo_state(prev_gobo, scene) if (prev_gobo is not None and own_mod._is_valid_datablock(prev_gobo)) else None
    tx_objs_before = set(bpy.data.objects)
    tx_lights_before = set(bpy.data.lights)
    tx_mats_before = set(bpy.data.materials)
    tx_ngs_before = set(bpy.data.node_groups)
    old_water_splice_mat = (
        existing_water_mat
        if (existing_water_mat is not None and bool(existing_water_mat.get("hoy_water_water_splice")))
        else None
    )
    prev_freed_recv: list = []
    prev_freed_floor_mats: list = []
    deferred_floor_releases: list[tuple[object, object]] = []
    prev_recv_snaps: list = []
    prev_spliced_mat_state: list[tuple[object, object]] = []
    tx_sun_ll_snaps: dict[int, dict] = {}
    tx_floor_ll_snaps: list[tuple[object, dict]] = []
    splice_journal: dict = {}
    gobos_to_remove: list = []
    old_gobo_data_to_remove: list = []
    staged_splice_ngs: list[tuple[object, str, object | None]] = []  # (new_ng, canon_name, old_ng)
    gobo_obj = None
    floor_mat = None

    try:
        # Load/refresh managed EXR sequences.
        height_img = load_or_refresh_exr_sequence(
            f"{_MANAGED_IMG_PREFIX}height_{rig_id[:8]}",
            height_pattern_first,
            start_frame=start_frame,
            num_frames=num_frames,
            is_loop=is_loop,
            kind="height",
            rig_id=rig_id,
            owner_obj=water_obj,
        )
        normal_img = load_or_refresh_exr_sequence(
            f"{_MANAGED_IMG_PREFIX}normal_{rig_id[:8]}",
            normal_pattern_first,
            start_frame=start_frame,
            num_frames=num_frames,
            is_loop=is_loop,
            kind="normal",
            rig_id=rig_id,
            owner_obj=water_obj,
        )
        caustics_img = load_or_refresh_exr_sequence(
            f"{_MANAGED_IMG_PREFIX}caustics_{rig_id[:8]}",
            caustics_pattern_first,
            start_frame=start_frame,
            num_frames=num_frames,
            is_loop=is_loop,
            kind="caustics",
            rig_id=rig_id,
            owner_obj=water_obj,
        )
        secondary_caustics_img = None
        if secondary_caustics_pattern_first is not None:
            secondary_caustics_img = load_or_refresh_exr_sequence(
                f"{_MANAGED_IMG_PREFIX}caustics2_{rig_id[:8]}",
                secondary_caustics_pattern_first,
                start_frame=start_frame,
                num_frames=num_frames,
                is_loop=is_loop,
                kind="caustics",
                rig_id=rig_id,
                owner_obj=water_obj,
            )
        surface_height_img = None
        if surface_height_path is not None:
            sh_p = Path(surface_height_path)
            if sh_p.is_file():
                surface_height_img = load_or_refresh_exr_single(
                    f"{_MANAGED_IMG_PREFIX}surface_height_{rig_id[:8]}",
                    sh_p,
                    kind="surface_height",
                    rig_id=rig_id,
                    owner_obj=water_obj,
                )
        foam_img = None
        if foam_pattern_first is not None:
            fp = Path(foam_pattern_first)
            if fp.is_file():
                foam_img = load_or_refresh_exr_sequence(
                    f"{_MANAGED_IMG_PREFIX}foam_{rig_id[:8]}",
                    fp,
                    start_frame=start_frame,
                    num_frames=num_frames,
                    is_loop=is_loop,
                    kind="foam",
                    rig_id=rig_id,
                    owner_obj=water_obj,
                )

        # Water surface material & optional true displacement subsurf.
        if splice_into_existing_water:
            orig_water_mat = cs_mod.resolve_canonical_water_source_material(water_obj)
            if orig_water_mat is None or getattr(orig_water_mat, "node_tree", None) is None:
                warnings.append(
                    f"Water '{water_obj.name}' has no node-based source material to splice; "
                    "falling back to generated water material."
                )
                water_mat = build_water_material(
                    f"HoY_WaterMat_{rig_id[:8]}",
                    height_img=height_img,
                    normal_img=normal_img,
                    cx=cx,
                    cy=cy,
                    domain_size_m=domain_size_m,
                    mode=mode,
                    ior=ior,
                    start_frame=start_frame,
                    num_frames=num_frames,
                    is_loop=is_loop,
                    use_true_displacement=use_true_displacement,
                    foam_img=foam_img,
                    foam_strength=foam_strength,
                    shore_foam_strength=shore_foam_strength,
                    foam_color=foam_color,
                    foam_roughness=foam_roughness,
                    water_shader_style=style_u,
                    tile_world_xy=tile_world_xy,
                    offshore_fade_start_m=offshore_fade_start_m,
                    offshore_fade_end_m=offshore_fade_end_m,
                    existing_mat=(None if old_water_splice_mat is not None else existing_water_mat),
                    rig_id=rig_id,
                )
            else:
                water_mat = cs_mod.build_spliced_water_material(
                    f"HoY_WaterSplice_{rig_id[:8]}",
                    orig_water_mat=orig_water_mat,
                    height_img=height_img,
                    normal_img=normal_img,
                    cx=cx,
                    cy=cy,
                    domain_size_m=domain_size_m,
                    mode=mode,
                    ior=ior,
                    start_frame=start_frame,
                    num_frames=num_frames,
                    is_loop=is_loop,
                    use_true_displacement=use_true_displacement,
                    water_normal_blend=water_normal_blend,
                    foam_img=foam_img,
                    foam_strength=foam_strength,
                    shore_foam_strength=shore_foam_strength,
                    foam_color=foam_color,
                    foam_roughness=foam_roughness,
                    tile_world_xy=tile_world_xy,
                    offshore_fade_start_m=offshore_fade_start_m,
                    offshore_fade_end_m=offshore_fade_end_m,
                    rig_id=rig_id,
                )
        else:
            water_mat = build_water_material(
                f"HoY_WaterMat_{rig_id[:8]}",
                height_img=height_img,
                normal_img=normal_img,
                cx=cx,
                cy=cy,
                domain_size_m=domain_size_m,
                mode=mode,
                ior=ior,
                start_frame=start_frame,
                num_frames=num_frames,
                is_loop=is_loop,
                use_true_displacement=use_true_displacement,
                foam_img=foam_img,
                foam_strength=foam_strength,
                shore_foam_strength=shore_foam_strength,
                foam_color=foam_color,
                foam_roughness=foam_roughness,
                water_shader_style=style_u,
                tile_world_xy=tile_world_xy,
                offshore_fade_start_m=offshore_fade_start_m,
                offshore_fade_end_m=offshore_fade_end_m,
                existing_mat=(None if old_water_splice_mat is not None else existing_water_mat),
                rig_id=rig_id,
            )
        own_mod.bind_water_managed_material(water_obj, water_mat)

        subsurf_warn = _ensure_water_subsurf(water_obj, enabled=use_true_displacement)
        if subsurf_warn:
            warnings.append(subsurf_warn)

        # Refresh or retire any existing managed spray modifier so rebakes stay consistent.
        if foam_img is not None:
            from . import fountain_rigs, gn_ripples

            existing_spray_mod = gn_ripples.resolve_spray_modifier_for_rebuild(water_obj)
            if existing_spray_mod is not None:
                water_obj[own_mod.KEY_WATER_SPRAY_UID] = int(existing_spray_mod.persistent_uid)
                gn_ripples.refresh_gn_spray_rig_inputs(
                    water_obj,
                    existing_spray_mod,
                    foam_img=foam_img,
                    cx=cx,
                    cy=cy,
                    domain_size_m=domain_size_m,
                    mode=mode,
                    start_frame=start_frame,
                    num_frames=num_frames,
                    is_loop=is_loop,
                    offshore_fade_end_m=offshore_fade_end_m,
                    tile_world_xy=tile_world_xy,
                )
                fountain_rigs._position_impact_ripples_modifier(water_obj)
        else:
            existing_spray_mod = own_mod.find_managed_spray_modifier(water_obj)
            if existing_spray_mod is not None:
                own_mod.remove_managed_spray_modifier(water_obj)
                warnings.append(
                    f"Removed managed spray modifier on '{water_obj.name}' because the applied bake has no foam sequence."
                )
            elif (
                own_mod.has_stored_uid(water_obj, own_mod.KEY_WATER_SPRAY_UID)
                and own_mod.has_managed_spray_candidate(water_obj)
            ):
                warnings.append(
                    f"Retained managed spray modifier on '{water_obj.name}' because "
                    f"'{own_mod.KEY_WATER_SPRAY_UID}' is unresolved and the applied bake has no foam sequence; "
                    f"remove or rebuild the spray rig manually."
                )

        from . import _lighting_sync as ls_mod

        def _stage_splice_ng(canon_name: str, **ng_kwargs):
            existing_ng = bpy.data.node_groups.get(canon_name)
            if existing_ng is not None:
                new_ng = cs_mod.build_caustic_splice_node_group(
                    f"{canon_name}_staging", force_new=True, **ng_kwargs
                )
                staged_splice_ngs.append((new_ng, canon_name, existing_ng))
                return new_ng
            new_ng = cs_mod.build_caustic_splice_node_group(canon_name, **ng_kwargs)
            return new_ng

        # Phase 1: Build and validate new gobo, floor material, and splice node groups
        # BEFORE retiring any pre-existing receiver splices, slots, floor bindings, or Light Linking.
        if effective_mode in ("LIGHT_GOBO", "GOBO_PLUS_ABSORPTION"):
            gobo_obj, g_warns = build_or_update_gobo_light(
                scene,
                water_obj,
                floor_obj,
                rig_id,
                caustics_img=caustics_img,
                secondary_caustics_img=secondary_caustics_img,
                cx=cx,
                cy=cy,
                z_water=z_water,
                domain_size_m=domain_size_m,
                depth_m=depth_m,
                dx_m=dx_m,
                mode=mode,
                sun_obj=sun_obj,
                sun_dir_unit=sun_dir_unit,
                gobo_sun_energy=gobo_sun_energy,
                gobo_spread_deg=gobo_spread_deg,
                gobo_auto_sharpness=gobo_auto_sharpness,
                start_frame=start_frame,
                num_frames=num_frames,
                is_loop=is_loop,
                caustic_strength=caustic_strength,
                caustic_golden_mix=caustic_golden_mix,
                caustic_camera_max_peak=caustic_camera_max_peak,
                tile_world_xy=tile_world_xy,
                offshore_fade_start_m=offshore_fade_start_m,
                offshore_fade_end_m=offshore_fade_end_m,
                old_data_out=old_gobo_data_to_remove,
            )
            warnings.extend(g_warns)

        if (
            effective_mode in ("GOBO_PLUS_ABSORPTION", "SHADER_PROJECTION")
            and floor_obj is not None
            and floor_obj.type == "MESH"
            and not splice_into_existing_material
        ):
            if (
                floor_obj.get(own_mod.KEY_FLOOR_RIG_ID) == rig_id
                and floor_obj.get(own_mod.KEY_FLOOR_OWNER_OBJ) is water_obj
            ):
                f_slot_idx = max(
                    0,
                    min(
                        int(own_mod._get_prop(floor_obj, own_mod.KEY_FLOOR_ORIG_SLOT_IDX, 0)),
                        max(0, len(floor_obj.material_slots) - 1),
                    ),
                )
            else:
                f_slot_idx = max(
                    0,
                    min(
                        int(getattr(floor_obj, "active_material_index", 0)),
                        max(0, len(floor_obj.material_slots) - 1),
                    ),
                )
            f_slot_mat = floor_obj.material_slots[f_slot_idx].material if len(floor_obj.material_slots) > 0 else None
            orig_floor_mat = cs_mod._resolve_slot_original_material(floor_obj, f_slot_idx, f_slot_mat, rig_id)
            floor_mat = build_floor_material(
                f"HoY_FloorMat_{rig_id[:8]}",
                orig_mat=orig_floor_mat,
                caustics_img=caustics_img,
                secondary_caustics_img=secondary_caustics_img,
                secondary_sun_dir_unit=secondary_sun_dir_unit,
                secondary_ior=secondary_ior,
                cx=cx,
                cy=cy,
                z_water=z_water,
                domain_size_m=domain_size_m,
                depth_m=depth_m,
                mode=mode,
                sun_dir_unit=sun_dir_unit,
                ior=ior,
                start_frame=start_frame,
                num_frames=num_frames,
                is_loop=is_loop,
                bathymetry_used=bathymetry_used,
                caustic_strength=(caustic_strength if effective_mode == "SHADER_PROJECTION" else 0.0),
                caustic_golden_mix=caustic_golden_mix,
                caustic_contrast=caustic_contrast,
                caustic_camera_max_peak=caustic_camera_max_peak,
                absorption_rgb=absorption_rgb,
                absorption_density=absorption_density,
                shader_projection_enabled=(effective_mode == "SHADER_PROJECTION"),
                surface_height_img=surface_height_img,
                tile_world_xy=tile_world_xy,
                offshore_fade_start_m=offshore_fade_start_m,
                offshore_fade_end_m=offshore_fade_end_m,
                projection_mode=effective_mode,
                owner_obj=water_obj,
                existing_mat=existing_floor_mat,
                rig_id=rig_id,
            )

        splice_ng_full = None
        splice_ng_absorb = None
        if wants_splice:
            need_full = bool(
                (splice_into_existing_material and floor_proj_en)
                or receiver_collection is not None
                or bool(target_materials)
            )
            need_absorb = bool(splice_into_existing_material and effective_mode == "GOBO_PLUS_ABSORPTION")

            if need_full:
                splice_ng_full = _stage_splice_ng(
                    f"HoY_CausticSplice_{rig_id[:8]}",
                    rig_id=rig_id,
                    owner_obj=water_obj,
                    caustics_img=caustics_img,
                    secondary_caustics_img=secondary_caustics_img,
                    cx=cx,
                    cy=cy,
                    z_water=z_water,
                    domain_size_m=domain_size_m,
                    depth_m=depth_m,
                    mode=mode,
                    sun_dir_unit=sun_dir_unit,
                    secondary_sun_dir_unit=secondary_sun_dir_unit,
                    ior=ior,
                    secondary_ior=secondary_ior,
                    start_frame=start_frame,
                    num_frames=num_frames,
                    is_loop=is_loop,
                    bathymetry_used=bathymetry_used,
                    projection_mode=effective_mode,
                    caustic_strength=caustic_strength,
                    caustic_golden_mix=caustic_golden_mix,
                    caustic_contrast=caustic_contrast,
                    caustic_camera_max_peak=caustic_camera_max_peak,
                    absorption_rgb=absorption_rgb,
                    absorption_density=absorption_density,
                    splice_apply_absorption=splice_apply_absorption,
                    shader_projection_enabled=True,
                    surface_height_img=surface_height_img,
                    tile_world_xy=tile_world_xy,
                    offshore_fade_start_m=offshore_fade_start_m,
                    offshore_fade_end_m=offshore_fade_end_m,
                )

            if need_absorb:
                splice_ng_absorb = _stage_splice_ng(
                    f"HoY_CausticAbsorbSplice_{rig_id[:8]}",
                    rig_id=rig_id,
                    owner_obj=water_obj,
                    caustics_img=caustics_img,
                    secondary_caustics_img=secondary_caustics_img,
                    cx=cx,
                    cy=cy,
                    z_water=z_water,
                    domain_size_m=domain_size_m,
                    depth_m=depth_m,
                    mode=mode,
                    sun_dir_unit=sun_dir_unit,
                    secondary_sun_dir_unit=secondary_sun_dir_unit,
                    ior=ior,
                    secondary_ior=secondary_ior,
                    start_frame=start_frame,
                    num_frames=num_frames,
                    is_loop=is_loop,
                    bathymetry_used=bathymetry_used,
                    projection_mode=effective_mode,
                    caustic_strength=0.0,  # Single modulation rule!
                    caustic_golden_mix=caustic_golden_mix,
                    caustic_contrast=caustic_contrast,
                    caustic_camera_max_peak=caustic_camera_max_peak,
                    absorption_rgb=absorption_rgb,
                    absorption_density=absorption_density,
                    splice_apply_absorption=splice_apply_absorption,
                    shader_projection_enabled=False,
                    surface_height_img=surface_height_img,
                    tile_world_xy=tile_world_xy,
                    offshore_fade_start_m=offshore_fade_start_m,
                    offshore_fade_end_m=offshore_fade_end_m,
                )

        # Phase 2: Now that new resources are built and validated, snapshot & retire previous
        # receiver splices/slots, then rebuild authoritative receiver assignments cleanly.
        for obj in list(bpy.data.objects):
            if own_mod.KEY_RECV_SLOT_COUNT in obj or own_mod.KEY_RECV_RIG_ID in obj:
                if obj is not water_obj and obj is not floor_obj and obj is not prev_floor:
                    prev_recv_snaps.append(_snap_obj_state(obj))
                _cnt, fm, w_r = own_mod.restore_receiver_slots(obj, rig_id=rig_id, owner_obj=water_obj)
                prev_freed_recv.extend(fm)
                warnings.extend(w_r)
        for mat in list(bpy.data.materials):
            if (
                str(mat.get(own_mod.KEY_MAT_SPLICE_RIG_ID, "")) == rig_id
                and mat.get(own_mod.KEY_MAT_SPLICE_OWNER) is water_obj
            ):
                nt_old = getattr(mat, "node_tree", None)
                if nt_old is not None:
                    prev_ng_ref = next(
                        (
                            nd.node_tree
                            for nd in nt_old.nodes
                            if cs_mod._is_splice_group_node(nd, rig_id=rig_id) and getattr(nd, "node_tree", None) is not None
                        ),
                        None,
                    )
                    if prev_ng_ref is not None:
                        prev_spliced_mat_state.append((mat, prev_ng_ref))
                _u, w_u = cs_mod.unsplice_caustics_from_material(
                    mat, rig_id=rig_id, owner_obj=water_obj, check_owner=True
                )
                warnings.extend(w_u)

        released_pairs: set[tuple[int, int]] = set()

        def _release_once(s_obj, f_obj=None, excl_gobo=None) -> None:
            if s_obj is None:
                return
            pair_key = (id(s_obj), id(f_obj) if f_obj is not None else 0)
            if pair_key in released_pairs:
                return
            released_pairs.add(pair_key)
            warnings.extend(
                ll_mod.release_sun_floor_exclusion(
                    s_obj,
                    floor_obj=f_obj,
                    owner_obj=water_obj,
                    rig_id=rig_id,
                    exclude_gobo=excl_gobo,
                )
            )

        if effective_mode == "LIGHT_GOBO":
            if prev_floor is not None:
                if prev_floor.get(own_mod.KEY_FLOOR_RIG_ID) == rig_id and prev_floor.get(own_mod.KEY_FLOOR_OWNER_OBJ) is water_obj:
                    recorded_sun = prev_floor.get(own_mod.KEY_FLOOR_SUN_OBJ)
                    _restored, w_list = own_mod.restore_floor_binding(
                        prev_floor,
                        defer_sun_release=True,
                        freed_mats_out=prev_freed_floor_mats,
                    )
                    warnings.extend(w_list)
                    if prev_floor is not floor_obj and recorded_sun is not None:
                        deferred_floor_releases.append((prev_floor, recorded_sun))
                elif prev_floor is not floor_obj:
                    f_sun = prev_floor.get(own_mod.KEY_FLOOR_SUN_OBJ)
                    if f_sun is not None:
                        deferred_floor_releases.append((prev_floor, f_sun))
        elif effective_mode == "GOBO_PLUS_ABSORPTION":
            if prev_floor is not None and prev_floor is not floor_obj:
                if prev_floor.get(own_mod.KEY_FLOOR_RIG_ID) == rig_id and prev_floor.get(own_mod.KEY_FLOOR_OWNER_OBJ) is water_obj:
                    recorded_sun = prev_floor.get(own_mod.KEY_FLOOR_SUN_OBJ)
                    _r, w_list = own_mod.restore_floor_binding(
                        prev_floor,
                        defer_sun_release=True,
                        freed_mats_out=prev_freed_floor_mats,
                    )
                    warnings.extend(w_list)
                    if recorded_sun is not None:
                        deferred_floor_releases.append((prev_floor, recorded_sun))
                else:
                    f_sun = prev_floor.get(own_mod.KEY_FLOOR_SUN_OBJ)
                    if f_sun is not None:
                        deferred_floor_releases.append((prev_floor, f_sun))
            if floor_obj is not None and floor_obj.type == "MESH":
                if splice_into_existing_material:
                    if floor_obj.get(own_mod.KEY_FLOOR_RIG_ID) == rig_id and floor_obj.get(own_mod.KEY_FLOOR_OWNER_OBJ) is water_obj:
                        _r, w_list = own_mod.restore_floor_binding(
                            floor_obj,
                            defer_sun_release=True,
                            freed_mats_out=prev_freed_floor_mats,
                        )
                        warnings.extend(w_list)
                else:
                    warnings.extend(own_mod.bind_floor_managed_material(floor_obj, water_obj, rig_id, floor_mat))
        else:  # SHADER_PROJECTION
            if prev_gobo is not None and prev_gobo.get(own_mod.KEY_GOBO_OWNER_OBJ) is water_obj:
                gobos_to_remove.append(prev_gobo)
            _floors_old, gobos_old = own_mod.find_rig_objects_for_id(rig_id)
            for g_old in gobos_old:
                if g_old.get(own_mod.KEY_GOBO_OWNER_OBJ) is water_obj and g_old not in gobos_to_remove:
                    gobos_to_remove.append(g_old)
            if prev_floor is not None and prev_floor is not floor_obj:
                if prev_floor.get(own_mod.KEY_FLOOR_RIG_ID) == rig_id and prev_floor.get(own_mod.KEY_FLOOR_OWNER_OBJ) is water_obj:
                    recorded_sun = prev_floor.get(own_mod.KEY_FLOOR_SUN_OBJ)
                    _r, w_list = own_mod.restore_floor_binding(
                        prev_floor,
                        defer_sun_release=True,
                        freed_mats_out=prev_freed_floor_mats,
                    )
                    warnings.extend(w_list)
                    if recorded_sun is not None:
                        deferred_floor_releases.append((prev_floor, recorded_sun))
            if floor_obj is not None and floor_obj.type == "MESH":
                if splice_into_existing_material:
                    if floor_obj.get(own_mod.KEY_FLOOR_RIG_ID) == rig_id and floor_obj.get(own_mod.KEY_FLOOR_OWNER_OBJ) is water_obj:
                        recorded_sun = floor_obj.get(own_mod.KEY_FLOOR_SUN_OBJ)
                        _r, w_list = own_mod.restore_floor_binding(
                            floor_obj,
                            defer_sun_release=True,
                            freed_mats_out=prev_freed_floor_mats,
                        )
                        warnings.extend(w_list)
                        if recorded_sun is not None:
                            deferred_floor_releases.append((floor_obj, recorded_sun))
                else:
                    warnings.extend(own_mod.bind_floor_managed_material(floor_obj, water_obj, rig_id, floor_mat))
            else:
                warnings.append(
                    f"No Floor object set for SHADER_PROJECTION on '{water_obj.name}'; applied water shader only (no floor caustics created)."
                )

        # Rebuild authoritative receiver assignments AFTER orphan reconciliation, floor restore,
        # and receiver cleanup so deleted orphan materials never cause ReferenceError and
        # re-applied isolated floors always bind the new splice.
        spliced_materials_count = 0
        if wants_splice:
            receiver_assignments, receiver_plan_warnings = cs_mod._plan_receiver_assignments(
                water_obj=water_obj,
                floor_obj=floor_obj,
                splice_floor=splice_floor_now,
                floor_shader_projection=floor_proj_en,
                receiver_collection=receiver_collection,
                target_materials=target_materials,
                rig_id=rig_id,
            )
            spliced_materials_count, sp_warns = cs_mod.apply_receiver_splices(
                water_obj=water_obj,
                floor_obj=floor_obj,
                rig_id=rig_id,
                splice_floor=splice_floor_now,
                floor_shader_projection=floor_proj_en,
                receiver_collection=receiver_collection,
                target_materials=target_materials,
                splice_ng_full=splice_ng_full,
                splice_ng_absorb=splice_ng_absorb,
                assignments=receiver_assignments,
                plan_warnings=receiver_plan_warnings,
                journal_out=splice_journal,
            )
            warnings.extend(sp_warns)

        # Phase 3: Update sun Light Linking only after splices succeed.
        def _snap_phase3_sun(s_obj) -> None:
            if s_obj is None or id(s_obj) in tx_sun_ll_snaps:
                return
            snap_s = ls_mod._snapshot_sun_ll(s_obj)
            if snap_s is not None:
                tx_sun_ll_snaps[id(s_obj)] = snap_s

        def _snap_phase3_floor_ll(f_obj) -> None:
            if f_obj is None or any(f_obj is prev_f for prev_f, _ in tx_floor_ll_snaps):
                return
            tx_floor_ll_snaps.append((f_obj, {k: f_obj[k] for k in own_mod._FLOOR_LL_KEYS if k in f_obj}))

        _snap_phase3_sun(prev_sun)
        _snap_phase3_sun(sun_obj)
        _snap_phase3_floor_ll(prev_floor)
        _snap_phase3_floor_ll(floor_obj)
        for df_obj, df_sun in deferred_floor_releases:
            _snap_phase3_sun(df_sun)
            _snap_phase3_floor_ll(df_obj)

        if effective_mode in ("LIGHT_GOBO", "GOBO_PLUS_ABSORPTION"):
            old_floor_arg = prev_floor if prev_floor is not floor_obj else None
            warnings.extend(
                ls_mod.reassign_rig_sun(
                    water_obj,
                    gobo_obj,
                    floor_obj,
                    rig_id,
                    sun_obj,
                    old_sun_obj=(prev_sun if prev_sun is not sun_obj else None),
                    old_floor_obj=old_floor_arg,
                )
            )
            if prev_sun is not None and not ls_mod._is_same_id(prev_sun, sun_obj):
                if old_floor_arg is not None:
                    released_pairs.add((id(prev_sun), id(old_floor_arg)))
                if floor_obj is not None:
                    released_pairs.add((id(prev_sun), id(floor_obj)))
            for df_obj, df_sun in deferred_floor_releases:
                if df_obj is None or df_obj is floor_obj or df_sun is None:
                    continue
                if df_sun is sun_obj:
                    # Keep sun_obj's managed LL collection alive for the active gobo backing floor_obj;
                    # revert only df_obj's entry without retiring (rig_id, water_obj).
                    pair_key = (id(df_sun), id(df_obj))
                    if pair_key in released_pairs:
                        continue
                    released_pairs.add(pair_key)
                    managed_col = own_mod._get_prop(df_sun, ll_mod.KEY_SUN_MANAGED_LL_COL)
                    rec_sun = own_mod._get_prop(df_obj, own_mod.KEY_FLOOR_SUN_OBJ)
                    prev_state = own_mod._get_prop(df_obj, own_mod.KEY_FLOOR_SUN_PREV_STATE)
                    rec_owner = own_mod._get_prop(df_obj, own_mod.KEY_FLOOR_LL_OWNER_OBJ)
                    rec_rig = own_mod._get_prop(df_obj, own_mod.KEY_FLOOR_LL_RIG_ID)
                    if (
                        managed_col is not None
                        and rec_sun is df_sun
                        and prev_state is not None
                        and rec_owner in (None, water_obj)
                        and (rec_rig is None or str(rec_rig) == str(rig_id))
                    ):
                        cur_state = ll_mod._get_obj_link_state(managed_col, df_obj)
                        if cur_state == ll_mod._STATE_EXCLUDE:
                            ll_mod._set_obj_link_state(managed_col, df_obj, str(prev_state))
                        elif cur_state != str(prev_state):
                            warnings.append(
                                f"Preserved manual Light Linking edit for '{df_obj.name}' on sun '{df_sun.name}'."
                            )
                        own_mod._del_keys(df_obj, own_mod._FLOOR_LL_KEYS)
                else:
                    _release_once(df_sun, df_obj, None)
        else:
            for df_obj, df_sun in deferred_floor_releases:
                _release_once(df_sun, df_obj, prev_gobo)
            if prev_sun is not None:
                _release_once(prev_sun, prev_floor, prev_gobo)

        water_obj[own_mod.KEY_WATER_FLOOR_OBJ] = floor_obj
        water_obj[own_mod.KEY_WATER_GOBO_OBJ] = gobo_obj
        water_obj[own_mod.KEY_WATER_SUN_OBJ] = sun_obj if effective_mode != "SHADER_PROJECTION" else None
    except Exception:
        # Transactional rollback: undo newly applied splices FIRST, then restore snapshots and purge unused datablocks.
        cs_mod.rollback_receiver_splice_journal(
            splice_journal, rig_id=rig_id, owner_obj=water_obj
        )
        if tx_sun_ll_snaps:
            from . import _lighting_sync as _ls_rb
            for sun_snap in tx_sun_ll_snaps.values():
                _ls_rb._restore_sun_ll(sun_snap)
        for f_ob, had_floor_ll in tx_floor_ll_snaps:
            if own_mod._is_valid_datablock(f_ob):
                for k in own_mod._FLOOR_LL_KEYS:
                    if k in had_floor_ll:
                        f_ob[k] = had_floor_ll[k]
                    elif k in f_ob:
                        del f_ob[k]
        _restore_obj_state(tx_water_snap)
        _restore_obj_state(tx_floor_snap)
        _restore_obj_state(tx_prev_floor_snap)
        if tx_gobo_snap is not None and prev_gobo is not None and own_mod._is_valid_datablock(prev_gobo):
            _restore_gobo_state(prev_gobo, tx_gobo_snap, scene)
        for r_snap in prev_recv_snaps:
            _restore_obj_state(r_snap)
        for prev_mat, prev_ng in prev_spliced_mat_state:
            try:
                if own_mod._is_valid_datablock(prev_mat) and own_mod._is_valid_datablock(prev_ng):
                    cs_mod.splice_caustics_into_material(
                        prev_mat, prev_ng, rig_id=rig_id, owner_obj=water_obj
                    )
            except Exception:  # noqa: BLE001
                pass
        for ob in list(bpy.data.objects):
            if ob not in tx_objs_before and ob.get(own_mod.KEY_GOBO_RIG_ID) == rig_id:
                own_mod._remove_obj_and_light(ob)
        for ld in list(bpy.data.lights):
            if ld not in tx_lights_before and ld.get(_KEY_MAT_RIG_ID) == rig_id:
                try:
                    if ld.users == 0:
                        bpy.data.lights.remove(ld)
                except ReferenceError:
                    pass
        for mat in list(bpy.data.materials):
            if mat not in tx_mats_before and bool(mat.get(own_mod.KEY_MAT_MANAGED)):
                try:
                    if mat.users == 0:
                        bpy.data.materials.remove(mat)
                except ReferenceError:
                    pass
        for ng in list(bpy.data.node_groups):
            if ng not in tx_ngs_before:
                own_mod._remove_ng_if_unused(ng)
        raise

    # Commit phase: clean up superseded gobos, old gobo light datablocks, materials,
    # unused splice node groups, and promote staged splice groups to canonical names.
    for g_old in gobos_to_remove:
        own_mod._remove_obj_and_light(g_old)
    cur_gobo_data = getattr(gobo_obj, "data", None) if gobo_obj is not None else None
    for old_ld, old_rid in old_gobo_data_to_remove:
        if (
            old_ld is not None
            and old_ld is not cur_gobo_data
            and old_ld.get(_KEY_MAT_RIG_ID) == old_rid
        ):
            try:
                if old_ld.users == 0:
                    bpy.data.lights.remove(old_ld)
            except ReferenceError:
                pass
    if old_water_splice_mat is not None and old_water_splice_mat is not water_mat:
        try:
            if old_water_splice_mat.users == 0:
                bpy.data.materials.remove(old_water_splice_mat)
                if splice_into_existing_water and water_mat.name != f"HoY_WaterSplice_{rig_id[:8]}":
                    if bpy.data.materials.get(f"HoY_WaterSplice_{rig_id[:8]}") is None:
                        water_mat.name = f"HoY_WaterSplice_{rig_id[:8]}"
        except ReferenceError:
            pass
    for mat in prev_freed_floor_mats:
        own_mod._remove_mat_if_unused(mat)
    for mat in prev_freed_recv:
        try:
            if bool(mat.get(own_mod.KEY_MAT_MANAGED)) and mat.users == 0:
                bpy.data.materials.remove(mat)
        except ReferenceError:
            pass
    for new_ng, canon_name, old_ng in staged_splice_ngs:
        if old_ng is not None and old_ng is not new_ng:
            own_mod._remove_ng_if_unused(old_ng)
        try:
            if own_mod._is_valid_datablock(new_ng) and bpy.data.node_groups.get(canon_name) is None:
                new_ng.name = canon_name
        except ReferenceError:
            pass
    for ng in list(bpy.data.node_groups):
        own_mod._remove_ng_if_unused(ng)

    from . import fountain_rigs

    _clamp_warn = fountain_rigs.reclamp_impact_subdiv_budget(water_obj)
    if _clamp_warn:
        warnings.append(_clamp_warn)
    _rehooked, _rh_warn = fountain_rigs.rehook_impact_foam_after_caustic_rig(scene, water_obj)
    if _rh_warn:
        warnings.append(_rh_warn)

    if apply_h3_cycles_preset:
        configure_h3_safe_cycles(scene, cpu_only=cpu_only)

    return {
        "rig_id": rig_id,
        "effective_projection_mode": effective_mode,
        "water_mat": water_mat,
        "floor_mat": floor_mat,
        "gobo_obj": gobo_obj,
        "spliced_materials_count": spliced_materials_count,
        "warnings": warnings,
    }
