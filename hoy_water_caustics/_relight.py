"""Resumable RelightSession reusing baked heights (and optional foam) without PDE/foam."""

from __future__ import annotations

import copy
import json
import stat
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import OpenImageIO as oiio

from ._exr_session_common import (
    BaseSequenceSession,
    append_all_zero_foam_warning,
    append_low_cap_warning,
    estimate_optics_and_write_units,
    write_frame_channel_exr,
)
from ._manifest import (
    FOAM_PATTERN,
    HEIGHT_PATTERN,
    SURFACE_HEIGHT_FILENAME,
    build_frame_stats_entry,
    derive_canonical_sequence_files,
    reconstruct_loop_diagnostics,
    validate_existing_manifest,
)
from ._recovery import (
    LOCK_SUFFIX,
    canonicalize_no_blocked_reparse,
    dir_identity,
    list_dir_regular_entries,
    lstat_no_blocked_reparse,
    paths_equal,
    paths_overlap,
    release_lock,
    try_acquire_lock,
)
from .caustics import FrameOpticsStepper, prepare_bathymetry
from .config import (
    VERIFY_FILES_PER_UNIT,
    ConfigValidationError,
    ExrIOError,
    OutputDirectoryLockedError,
    OutputDirectoryUnsafeError,
    SimulationConfig,
    config_from_dict,
    config_to_dict,
)
from .output_tx import OutputTransaction

_RELIGHT_ALLOWED_OVERRIDE_KEYS: frozenset[str] = frozenset({
    "sun_dir",
    "depth_m",
    "ior",
    "rays_per_cell_axis",
    "dispersion",
    "dispersion_delta",
    "blur_px",
    "caustics_max_peak",
    "grazing_blur_scale",
    "bit_depth",
    "compression",
    "max_dda_steps",
})


def _read_manifest_via_exr_io(path: Path) -> dict[str, Any]:
    from . import exr_io

    return exr_io.read_and_validate_manifest_file(path)


def _validate_relight_header(
    spec: Any,
    path: Path,
    *,
    expected_resolution: int,
    expected_channels: int,
    expected_channel_names: tuple[str, ...],
    expected_gen_id: str,
    expected_kind: str,
    expected_frame: int | None,
) -> None:
    width, height, nchannels = int(spec.width), int(spec.height), int(spec.nchannels)
    if width != expected_resolution or height != expected_resolution:
        raise OutputDirectoryUnsafeError(
            f"Source EXR {path} has dimensions {width}x{height}; expected {expected_resolution}x{expected_resolution}"
        )
    if nchannels != expected_channels:
        raise OutputDirectoryUnsafeError(
            f"Source EXR {path} has {nchannels} channel(s); expected {expected_channels}"
        )
    ch_names = tuple(spec.channelnames)
    if ch_names != expected_channel_names:
        raise OutputDirectoryUnsafeError(
            f"Source EXR channel names mismatch for {path}: expected {expected_channel_names!r}, got {ch_names!r}"
        )
    for attr_name, expected_val, desc in (
        ("hoy:generation_id", expected_gen_id, "ownership"),
        ("hoy:channel_kind", expected_kind, "channel kind"),
    ):
        actual = spec.get_string_attribute(attr_name)
        if actual != expected_val:
            raise OutputDirectoryUnsafeError(
                f"Source EXR {desc} mismatch for {path}: expected {attr_name}={expected_val!r}, got {actual!r}"
            )
    if expected_frame is None:
        return
    frame_param = next((p for p in spec.extra_attribs if p.name == "hoy:frame"), None)
    if frame_param is None or frame_param.type != oiio.INT:
        got_desc = "missing" if frame_param is None else f"{frame_param.value!r} ({frame_param.type})"
        raise OutputDirectoryUnsafeError(
            f"Source EXR {path} missing integer hoy:frame attribute (expected {expected_frame}, got {got_desc})"
        )
    raw_frame = frame_param.value
    if isinstance(raw_frame, bool) or not isinstance(raw_frame, int) or raw_frame != int(expected_frame):
        raise OutputDirectoryUnsafeError(
            f"Source EXR frame mismatch for {path}: expected hoy:frame={expected_frame}, got {raw_frame!r}"
        )


def _read_relight_exr_strict(
    path: Path,
    *,
    expected_resolution: int,
    expected_channels: int,
    expected_channel_names: tuple[str, ...] | None = None,
    expected_gen_id: str,
    expected_kind: str,
    expected_frame: int | None,
) -> np.ndarray:
    """Read and strictly validate a source EXR frame for relighting; closes handle before return."""
    if expected_channel_names is None:
        expected_channel_names = ("Y",) if expected_channels == 1 else ("R", "G", "B")

    st = lstat_no_blocked_reparse(path)
    if st is None or not stat.S_ISREG(st.st_mode):
        raise OutputDirectoryUnsafeError(f"Expected regular source EXR at {path}")

    inp = oiio.ImageInput.open(str(path))
    if inp is None:
        raise ExrIOError(f"Failed to open source EXR {path}: {oiio.geterror() or 'ImageInput.open returned None'}")
    try:
        fmt_name = inp.format_name()
        if fmt_name != "openexr":
            raise OutputDirectoryUnsafeError(f"Source file {path} must be OpenEXR format, got {fmt_name!r}")
        _validate_relight_header(
            inp.spec(), path,
            expected_resolution=expected_resolution,
            expected_channels=expected_channels,
            expected_channel_names=expected_channel_names,
            expected_gen_id=expected_gen_id,
            expected_kind=expected_kind,
            expected_frame=expected_frame,
        )
        data = inp.read_image(oiio.FLOAT)
        if data is None:
            raise ExrIOError(f"Failed to read source EXR pixels from {path}: {inp.geterror() or oiio.geterror() or 'read_image returned None'}")
    finally:
        inp.close()

    arr = np.ascontiguousarray(data, dtype=np.float32)
    if expected_channels == 1 and arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.ascontiguousarray(arr[:, :, 0], dtype=np.float32)
    if not bool(np.all(np.isfinite(arr))):
        raise ExrIOError(f"Source EXR contains NaN or Inf values: {path}")
    return arr


def _parse_relight_overrides(
    sun_dir: Sequence[float] | None,
    overrides: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if overrides is None:
        override_dict: dict[str, Any] = {}
    else:
        if not isinstance(overrides, Mapping):
            raise ConfigValidationError(f"overrides must be a mapping (got {type(overrides).__name__}).")
        bad_keys = sorted(k for k in overrides if not isinstance(k, str) or k not in _RELIGHT_ALLOWED_OVERRIDE_KEYS)
        if bad_keys:
            raise ConfigValidationError(
                f"Disallowed wave/domain/emitter/unknown override(s) for relight: {bad_keys}. "
                f"Allowed optics overrides: {sorted(_RELIGHT_ALLOWED_OVERRIDE_KEYS)}."
            )
        override_dict = dict(overrides)

    if sun_dir is not None and "sun_dir" in override_dict:
        raise ConfigValidationError("Cannot supply both sun_dir argument and overrides['sun_dir'].")
    if sun_dir is not None:
        if not isinstance(sun_dir, (tuple, list)) or len(sun_dir) != 3:
            raise ConfigValidationError("sun_dir must be a 3-element tuple/list.")
        override_dict["sun_dir"] = [sun_dir[0], sun_dir[1], sun_dir[2]]
    return override_dict


def _load_and_verify_source_dir(
    src_canonical: Path,
) -> tuple[dict[str, Any], SimulationConfig, Any, list[Mapping[str, Any]], Mapping[str, Any] | None, int]:
    manifest_path = src_canonical / "manifest.json"
    if not manifest_path.exists():
        raise OutputDirectoryUnsafeError(f"Relight source directory is missing manifest.json: {src_canonical}")
    src_manifest = _read_manifest_via_exr_io(manifest_path)
    src_files = src_manifest["files"]
    src_cfg = config_from_dict(src_manifest["config"])
    expected_exrs = derive_canonical_sequence_files(
        src_files["start_frame"],
        src_files["num_frames"],
        include_surface_height=bool(src_files.get("surface_height_used", False)),
        include_foam=bool(src_files.get("foam_used", False)),
    )
    src_actual = {p.name for p in list_dir_regular_entries(src_canonical)}
    src_required = expected_exrs | {"manifest.json"}
    if src_actual != src_required:
        raise OutputDirectoryUnsafeError(
            f"Relight source directory contents do not match manifest "
            f"(extra={sorted(src_actual - src_required)[:5]}, missing={sorted(src_required - src_actual)[:5]}): {src_canonical}"
        )
    src_stats = src_manifest.get("stats")
    if not isinstance(src_stats, Mapping):
        raise OutputDirectoryUnsafeError("Relight source manifest is missing stats object.")
    loop_diag = reconstruct_loop_diagnostics(src_stats.get("loop_diagnostics"), src_cfg.loop)
    src_frames = src_stats.get("frames")
    if not isinstance(src_frames, list) or len(src_frames) != src_cfg.num_frames:
        raise OutputDirectoryUnsafeError("Relight source manifest stats.frames length does not match num_frames.")
    foam_diag = (
        dict(src_stats["foam_loop_diagnostics"])
        if isinstance(src_stats.get("foam_loop_diagnostics"), Mapping)
        else None
    )
    raw_stepping = src_manifest.get("stepping")
    r_events = raw_stepping.get("realized_rain_events", 0) if isinstance(raw_stepping, Mapping) else 0
    if isinstance(r_events, bool) or not isinstance(r_events, int) or r_events < 0:
        raise OutputDirectoryUnsafeError(
            f"Source manifest stepping.realized_rain_events must be a non-negative int, got {r_events!r}"
        )
    return src_manifest, src_cfg, loop_diag, list(src_frames), foam_diag, int(r_events)


def _merge_relight_config(
    src_cfg: SimulationConfig,
    src_bathy_used: bool,
    src_foam_used: bool,
    override_dict: dict[str, Any],
    include_foam: bool | None,
    warn_list: list[str],
) -> tuple[SimulationConfig, bool]:
    if include_foam is not None and not isinstance(include_foam, bool):
        raise ConfigValidationError("include_foam must be a bool or None.")
    if include_foam is True and not src_foam_used:
        raise ConfigValidationError(
            "Cannot enable --foam during --relight-from because source bake has files.foam_used=false."
        )
    keep_foam = src_foam_used if include_foam is None else bool(include_foam)
    if "depth_m" in override_dict and float(override_dict["depth_m"]) != float(src_cfg.depth_m):
        if src_bathy_used:
            raise ConfigValidationError(
                "Cannot override --depth when source bake used bathymetry (files.bathymetry_used=true)."
            )
        if keep_foam:
            raise ConfigValidationError(
                "Cannot override --depth while retaining depth-dependent foam; "
                "pass --no-foam to drop foam when changing planar depth."
            )
    merged = config_to_dict(src_cfg)
    merged.update(override_dict)
    merged["foam"] = {**merged["foam"], "enabled": bool(keep_foam)}
    cfg = config_from_dict(merged)
    if src_cfg.bit_depth == "float16":
        warn_list.append(
            "Source bake uses float16 precision; relighting float16 heights may introduce "
            "curvature noise compared to float32."
        )
    if cfg.bit_depth == "float16" and src_cfg.bit_depth == "float32":
        raise ConfigValidationError(
            "Refusing lossy float32 -> float16 precision narrowing during --relight-from; "
            "keep bit_depth='float32' to preserve exact copied height/foam pixels."
        )
    return cfg, keep_foam


def _prepare_relight_bathymetry(
    src_bathy_used: bool,
    src_bathy_sha: str | None,
    bathymetry_path: Path | None,
    cfg: SimulationConfig,
    warn_list: list[str],
) -> tuple[Any, str | None]:
    if src_bathy_used and bathymetry_path is None:
        raise ConfigValidationError(
            "--relight-from source bake used bathymetry (files.bathymetry_used=true); "
            "pass the matching --bathymetry <exr> path."
        )
    if not src_bathy_used and bathymetry_path is not None:
        raise ConfigValidationError(
            "Source bake did not use bathymetry; omit --bathymetry for --relight-from."
        )
    if not src_bathy_used or bathymetry_path is None:
        return None, None
    from . import exr_io

    bathy_arr, sha = exr_io._snapshot_hash_and_load_bathymetry_exr(
        bathymetry_path, cfg.resolution, expected_sha256=src_bathy_sha, warn_list=warn_list
    )
    if src_bathy_sha is None:
        warn_list.append(
            "Source manifest has no bathymetry_sha256 (legacy v0.1.0 bake); "
            "cannot verify bathymetry content identity."
        )
    return prepare_bathymetry(bathy_arr, cfg.mode), sha


class RelightSession(BaseSequenceSession):
    """Resumable unit-stepped relighter reusing baked heights (and optional foam) without PDE/foam."""

    _session_label: str = "RelightSession"

    def __init__(
        self,
        src_dir: str | Path,
        out_dir: str | Path,
        *,
        sun_dir: Sequence[float] | None = None,
        overrides: Mapping[str, Any] | None = None,
        overwrite: bool = False,
        allow_in_place: bool = False,
        bathymetry_path: str | Path | None = None,
        include_foam: bool | None = None,
    ) -> None:
        self._warnings = []
        self._overwrite = bool(overwrite)
        self._allow_in_place = bool(allow_in_place)

        src_canonical = canonicalize_no_blocked_reparse(src_dir, label="src_dir")
        out_canonical = canonicalize_no_blocked_reparse(out_dir, label="out_dir")
        src_id = dir_identity(src_canonical)
        if src_id is None:
            raise OutputDirectoryUnsafeError(f"Relight source directory does not exist: {src_canonical}")
        self._src_dir, self._src_dir_id, self._out_dir = src_canonical, src_id, out_canonical
        self._in_place = paths_equal(src_canonical, out_canonical)
        if self._in_place and not (self._allow_in_place and self._overwrite):
            raise OutputDirectoryUnsafeError(
                "Refusing to clobber --relight-from source directory with --out; "
                "choose a distinct --out directory or pass --allow-in-place-relight --overwrite."
            )
        if not self._in_place and paths_overlap(src_canonical, out_canonical):
            raise OutputDirectoryUnsafeError(
                f"Output directory {out_canonical} must not be nested inside or contain "
                f"relight source directory {src_canonical}"
            )
        self._bathymetry_path = (
            canonicalize_no_blocked_reparse(bathymetry_path, label="bathymetry_path")
            if bathymetry_path is not None
            else None
        )
        override_dict = _parse_relight_overrides(sun_dir, overrides)
        src_manifest, src_cfg, loop_diag, src_frames, foam_diag, r_events = _load_and_verify_source_dir(src_canonical)
        self._src_manifest = copy.deepcopy(src_manifest)
        self._src_manifest_canonical = json.dumps(self._src_manifest, sort_keys=True, allow_nan=False, ensure_ascii=False)
        self._src_gen_id = str(src_manifest["generation_id"])
        self._loop_diagnostics = loop_diag
        self._src_frame_stats = src_frames
        self._src_foam_loop_diag = foam_diag
        self._realized_rain_events = r_events

        src_files = src_manifest["files"]
        src_bathy_used = bool(src_files.get("bathymetry_used", False))
        self._src_surf_used = bool(src_files.get("surface_height_used", False))
        self._config, self._keep_foam = _merge_relight_config(
            src_cfg, src_bathy_used, bool(src_files.get("foam_used", False)),
            override_dict, include_foam, self._warnings,
        )
        self._bathy_accel, self._bathymetry_sha256 = _prepare_relight_bathymetry(
            src_bathy_used, src_files.get("bathymetry_sha256"), self._bathymetry_path, self._config, self._warnings
        )
        self._surface_height_arr = None
        self._surface_height_min_m = None
        self._surface_height_max_m = None
        uses_bathy = self._bathy_accel is not None
        self._stepping = self._config.validate(uses_bathymetry=uses_bathy, uses_surface_height=self._src_surf_used)
        self._resources = self._config.estimate_resources(uses_bathymetry=uses_bathy, uses_surface_height=self._src_surf_used)
        append_low_cap_warning(self._config, self._warnings)

        forbidden = [p for p in (None if self._in_place else src_canonical, self._bathymetry_path) if p is not None]
        self._tx = OutputTransaction(
            self._out_dir, overwrite=self._overwrite,
            required_disk_bytes=self._resources.estimated_disk_bytes,
            forbidden_aliases=forbidden, manifest_validator=validate_existing_manifest,
        )
        self._src_lock_fh: BinaryIO | None = None
        self._src_manifest_stat: tuple[int, int, int, int] | None = None
        self._init_common_state()
        self._frame_offset = 0
        self._cur_height: np.ndarray | None = None
        self._cur_foam: np.ndarray | None = None
        self._expected_exr_names = derive_canonical_sequence_files(
            self._config.start_frame, self._config.num_frames,
            include_surface_height=self._src_surf_used, include_foam=self._keep_foam,
        )
        optics_units, write_units = estimate_optics_and_write_units(self._config, include_foam=self._keep_foam)
        self._total_units = 2 + self._config.num_frames * (1 + optics_units + write_units) + 2

    @staticmethod
    def _manifest_stat_sig(manifest_path: Path) -> tuple[int, int, int, int]:
        st = lstat_no_blocked_reparse(manifest_path)
        if st is None or not stat.S_ISREG(st.st_mode):
            raise OutputDirectoryUnsafeError(f"Relight source manifest is missing or not a regular file: {manifest_path}")
        return (int(st.st_dev), int(st.st_ino), int(st.st_size), int(st.st_mtime_ns))

    def _revalidate_source_manifest(self) -> None:
        if dir_identity(self._src_dir) != self._src_dir_id:
            raise OutputDirectoryUnsafeError(f"Relight source directory identity changed: {self._src_dir}")
        manifest_path = self._src_dir / "manifest.json"
        sig_before = self._manifest_stat_sig(manifest_path)
        cur_manifest = _read_manifest_via_exr_io(manifest_path)
        if str(cur_manifest["generation_id"]) != self._src_gen_id:
            raise OutputDirectoryUnsafeError(
                f"Relight source generation_id changed: expected {self._src_gen_id!r}, got {cur_manifest['generation_id']!r}"
            )
        cur_canonical = json.dumps(cur_manifest, sort_keys=True, allow_nan=False, ensure_ascii=False)
        if cur_canonical != self._src_manifest_canonical:
            raise OutputDirectoryUnsafeError(f"Relight source manifest contents changed during relight: {manifest_path}")
        sig_after = self._manifest_stat_sig(manifest_path)
        if sig_after != sig_before:
            raise OutputDirectoryUnsafeError(f"Relight source manifest changed during validation: {manifest_path}")
        self._src_manifest_stat = sig_after

    def _check_source_manifest_unchanged(self) -> None:
        if dir_identity(self._src_dir) != self._src_dir_id:
            raise OutputDirectoryUnsafeError(f"Relight source directory identity changed: {self._src_dir}")
        cur_sig = self._manifest_stat_sig(self._src_dir / "manifest.json")
        if self._src_manifest_stat is None or cur_sig != self._src_manifest_stat:
            self._revalidate_source_manifest()

    def _complete_frame(self, frame_num: int, frame_offset: int) -> None:
        if self._cur_height is None or self._cur_optics is None:
            raise RuntimeError("RelightSession frame state missing height or optics output.")
        h_rms = float(np.sqrt(np.mean(np.square(self._cur_height.astype(np.float64)))))
        foam_stats: dict[str, float] | None = None
        if self._keep_foam:
            src_f = self._src_frame_stats[frame_offset]
            if int(src_f.get("frame", frame_num)) != frame_num:
                raise OutputDirectoryUnsafeError(
                    f"Source manifest frame stat mismatch at offset {frame_offset}: "
                    f"expected frame {frame_num}, got {src_f.get('frame')!r}"
                )
            if self._cur_foam is not None:
                foam_stats = {
                    "crest_max": float(src_f.get("foam_crest_max", float(np.max(self._cur_foam[..., 0])))),
                    "shore_max": float(src_f.get("foam_shore_max", float(np.max(self._cur_foam[..., 1])))),
                    "splash_max": float(src_f.get("foam_splash_max", float(np.max(self._cur_foam[..., 2])))),
                    "mean_foam": float(src_f.get("foam_mean", float(np.mean(self._cur_foam, dtype=np.float64)))),
                }
        self._frame_stats.append(
            build_frame_stats_entry(
                frame_num, h_rms, self._cur_optics,
                foam_stats=foam_stats,
                include_soft_knee=(self._config.caustics_max_peak is not None),
            )
        )
        self._cur_height = self._cur_foam = self._cur_optics = None
        self._write_idx = 0
        self._frame_offset = frame_offset + 1
        if self._frame_offset >= self._config.num_frames:
            self._state, self._stage_label = "FINALIZE", "Finalizing relight manifest"
        else:
            self._state = "READ"
            self._stage_label = f"Reading frame {self._frame_offset + 1}/{self._config.num_frames}"

    def _step_new(self) -> None:
        self._start_time_s = time.monotonic()
        self._stage_label = "Preparing relight"
        if not self._in_place:
            src_lock_path = self._src_dir.parent / f".{self._src_dir.name}{LOCK_SUFFIX}"
            fh = try_acquire_lock(src_lock_path)
            if fh is None:
                raise OutputDirectoryLockedError(f"Relight source directory is locked by another writer: {self._src_dir}")
            self._src_lock_fh = fh
            self._revalidate_source_manifest()
        self._tx.__enter__()
        self._tx_entered = True
        if self._tx.warnings:
            self._warnings.extend(self._tx.warnings)
        if self._in_place and (self._tx.orig_target_kind != "OWNED" or self._tx.prev_generation_id != self._src_gen_id):
            raise OutputDirectoryUnsafeError(
                f"In-place relight source generation changed during lock acquisition: "
                f"expected {self._src_gen_id!r}, got {self._tx.prev_generation_id!r}"
            )
        self._state = "PREFLIGHT"

    def _step_preflight(self) -> None:
        self._stage_label = "Verifying existing files"
        if self._tx.step_preflight(max_files=VERIFY_FILES_PER_UNIT):
            return
        self._revalidate_source_manifest()
        if self._src_surf_used:
            surf_arr = _read_relight_exr_strict(
                self._src_dir / SURFACE_HEIGHT_FILENAME,
                expected_resolution=self._config.resolution,
                expected_channels=1, expected_channel_names=("Y",),
                expected_gen_id=self._src_gen_id, expected_kind="surface_height", expected_frame=None,
            )
            self._surface_height_arr = surf_arr
            self._surface_height_min_m = float(np.min(surf_arr))
            self._surface_height_max_m = float(np.max(surf_arr))
        self._frame_offset = 0
        self._state = "READ"
        self._stage_label = f"Reading frame 1/{self._config.num_frames}"

    def _step_read(self) -> None:
        frame_num = self._config.start_frame + self._frame_offset
        self._check_source_manifest_unchanged()
        h_arr = _read_relight_exr_strict(
            self._src_dir / (HEIGHT_PATTERN % frame_num),
            expected_resolution=self._config.resolution,
            expected_channels=1, expected_channel_names=("Y",),
            expected_gen_id=self._src_gen_id, expected_kind="height", expected_frame=frame_num,
        )
        foam_arr = (
            _read_relight_exr_strict(
                self._src_dir / (FOAM_PATTERN % frame_num),
                expected_resolution=self._config.resolution,
                expected_channels=3, expected_channel_names=("R", "G", "B"),
                expected_gen_id=self._src_gen_id, expected_kind="foam", expected_frame=frame_num,
            )
            if self._keep_foam
            else None
        )
        self._cur_height, self._cur_foam = h_arr, foam_arr
        self._height_min_m = min(self._height_min_m, float(np.min(h_arr)))
        self._height_max_m = max(self._height_max_m, float(np.max(h_arr)))
        self._optics = FrameOpticsStepper(h_arr, self._config, self._bathy_accel, surface_height_m=self._surface_height_arr)
        self._state = "OPTICS"
        self._stage_label = f"Tracing caustics {self._frame_offset + 1}/{self._config.num_frames}"

    def _step_write(self) -> None:
        if self._cur_height is None or self._cur_optics is None:
            raise RuntimeError("Relight WRITE entered without prepared height/optics buffers.")
        frame_num = self._config.start_frame + self._frame_offset
        if self._write_idx >= 3 and self._cur_foam is None:
            raise RuntimeError("Foam buffer must be available when writing foam EXR")
        done = write_frame_channel_exr(
            self._tx.stage_dir, self._tx.generation_id, frame_num, self._config,
            self._write_idx, self._cur_height, self._cur_optics,
            self._cur_foam if self._keep_foam else None,
        )
        if not done:
            self._write_idx += 1
        else:
            self._complete_frame(frame_num, self._frame_offset)

    def _step_finalize(self) -> None:
        from . import exr_io

        self._revalidate_source_manifest()
        if self._keep_foam:
            append_all_zero_foam_warning(self._config, self._frame_stats, self._warnings)
        self._finalize_manifest_common(
            generator_version=exr_io._get_generator_version(),
            realized_rain_events=self._realized_rain_events,
            foam_used=self._keep_foam,
            foam_loop_diagnostics=self._src_foam_loop_diag if self._keep_foam else None,
            loop_diagnostics=self._loop_diagnostics,
            commit_label="Committing relight",
            relight_source_generation_id=self._src_gen_id,
        )

    def _step_optics(self) -> None:
        self._step_optics_common(self._frame_offset + 1)

    def _step_commit(self) -> bool:
        self._commit_tx_common(pre_swap_check=self._revalidate_source_manifest)
        self.close()
        return False

    def _dispatch_state(self) -> bool | None:
        handlers: dict[str, Callable[[], bool | None]] = {
            "NEW": self._step_new,
            "PREFLIGHT": self._step_preflight,
            "READ": self._step_read,
            "OPTICS": self._step_optics,
            "WRITE": self._step_write,
            "FINALIZE": self._step_finalize,
            "COMMIT": self._step_commit,
        }
        handler = handlers.get(self._state)
        if handler is None:
            raise ExrIOError(f"Unknown RelightSession state: {self._state!r}")
        return handler()

    def close(self) -> None:
        """Idempotently release locks and clean uncommitted stage."""
        if self._closed:
            return
        try:
            if self._tx_entered:
                self._tx.close()
        finally:
            if self._src_lock_fh is not None:
                try:
                    release_lock(self._src_lock_fh)
                finally:
                    self._src_lock_fh = None
            self._closed = True
            self._cur_height = self._cur_foam = self._cur_optics = self._optics = None


def relight_sequence_from_dir(
    src_dir: str | Path,
    out_dir: str | Path,
    *,
    sun_dir: Sequence[float] | None = None,
    overrides: Mapping[str, Any] | None = None,
    overwrite: bool = False,
    allow_in_place: bool = False,
    bathymetry_path: str | Path | None = None,
    include_foam: bool | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    warnings_out: list[str] | None = None,
) -> dict[str, Any]:
    """Convenience wrapper running RelightSession.run_all()."""
    session = RelightSession(
        src_dir, out_dir, sun_dir=sun_dir, overrides=overrides,
        overwrite=overwrite, allow_in_place=allow_in_place,
        bathymetry_path=bathymetry_path, include_foam=include_foam,
    )
    try:
        return session.run_all(progress_cb=progress_cb, cancel_check=cancel_check)
    finally:
        if warnings_out is not None:
            warnings_out.extend(session.warnings)
