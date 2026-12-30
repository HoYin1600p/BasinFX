"""OpenImageIO FP32/HALF EXR I/O, strict JSON re-exports, and resumable BakeSession."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import os
import stat
import tempfile
import time
import uuid
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import OpenImageIO as oiio

from ._manifest import (
    CAUSTICS_PATTERN,
    FOAM_PATTERN,
    GENERATOR_NAME,
    HEIGHT_PATTERN,
    NORMAL_PATTERN,
    SURFACE_HEIGHT_FILENAME,
    build_frame_stats_entry,
    build_manifest,
    derive_canonical_sequence_files,
    dumps_strict_json,
    loads_strict_json,
    read_and_validate_manifest_file,
    reconstruct_loop_diagnostics,
    validate_existing_manifest,
    write_json_atomic,
)
from ._recovery import (
    LOCK_SUFFIX,
    STAGE_MARKER_FILENAME,
    TX_JOURNAL_SUFFIX,
    canonicalize_no_blocked_reparse,
    dir_identity,
    list_dir_regular_entries,
    lstat_no_blocked_reparse,
    paths_equal,
    paths_overlap,
    release_lock,
    try_acquire_lock,
)
from .caustics import _TIMED_SUBBATCH_MAX_RAYS, FrameOpticsStepper, prepare_bathymetry
from .config import (
    CAUSTICS_MAX_PEAK_WARN_LOW,
    MAX_DDA_ITERS_PER_UNIT,
    MAX_SUBSTEPS_PER_UNIT,
    VALID_BIT_DEPTHS,
    VALID_COMPRESSIONS,
    VERIFY_FILES_PER_UNIT,
    BakeCancelledError,
    ConfigValidationError,
    ExrIOError,
    OutputDirectoryExistsError,
    OutputDirectoryInUseError,
    OutputDirectoryLockedError,
    OutputDirectoryRecoveryError,
    OutputDirectoryUnsafeError,
    SimulationConfig,
    StrictJsonError,
    config_from_dict,
    config_to_dict,
)
from .output_tx import OutputTransaction
from .foam import FoamAccumulator, FoamFrameResult
from .solver import IncrementalWaveSimulator

FLOAT16_MAX: float = 65504.0
_log = logging.getLogger(__name__)

__all__ = [
    "StrictJsonError",
    "ExrIOError",
    "OutputDirectoryExistsError",
    "OutputDirectoryUnsafeError",
    "OutputDirectoryLockedError",
    "OutputDirectoryInUseError",
    "OutputDirectoryRecoveryError",
    "BakeCancelledError",
    "STAGE_MARKER_FILENAME",
    "TX_JOURNAL_SUFFIX",
    "loads_strict_json",
    "dumps_strict_json",
    "write_json_atomic",
    "read_and_validate_manifest_file",
    "validate_existing_manifest",
    "derive_canonical_sequence_files",
    "write_exr",
    "read_exr",
    "load_bathymetry_exr",
    "load_surface_height_exr",
    "BakeSession",
    "bake_sequence_to_dir",
    "RelightSession",
    "relight_sequence_from_dir",
]


def _get_generator_version() -> str:
    try:
        from . import __version__

        return str(__version__)
    except Exception:
        return "0.2.0"


def _append_low_cap_warning(config: SimulationConfig, warn_list: list[str]) -> None:
    if config.caustics_max_peak is not None and float(config.caustics_max_peak) < CAUSTICS_MAX_PEAK_WARN_LOW:
        warn_list.append(
            f"caustics_max_peak={config.caustics_max_peak:.2f} is below {CAUSTICS_MAX_PEAK_WARN_LOW:.1f}; "
            "low soft-knee caps lift dark areas strongly or may leave residual energy below 1.0."
        )


def _append_all_zero_foam_warning(
    config: SimulationConfig,
    frame_stats: Sequence[Mapping[str, Any]],
    warn_list: list[str],
) -> None:
    if not frame_stats:
        return
    if all(
        float(f.get("foam_crest_max", 0.0)) == 0.0
        and float(f.get("foam_shore_max", 0.0)) == 0.0
        and float(f.get("foam_splash_max", 0.0)) == 0.0
        for f in frame_stats
    ):
        warn_list.append(
            f"Foam pass produced 0.0 across all frames and RGB channels "
            f"(steepness_threshold={config.foam.steepness_threshold}, "
            f"curvature_threshold={config.foam.curvature_threshold}, shoreline contact=0.0); "
            "lower foam thresholds or pass --no-foam to save bake time and disk space."
        )


def write_exr(
    path: str | Path,
    array: np.ndarray,
    *,
    bit_depth: str = "float32",
    compression: str = "zips",
    extra_attribs: Mapping[str, str | int | float] | None = None,
) -> None:
    """Write a 1-channel (Y) or 3-channel (R,G,B) linear OpenEXR atomically."""
    if bit_depth not in VALID_BIT_DEPTHS:
        raise ExrIOError(f"Invalid EXR bit_depth {bit_depth!r}; expected one of {VALID_BIT_DEPTHS}")
    if compression not in VALID_COMPRESSIONS:
        raise ExrIOError(
            f"Invalid EXR compression {compression!r}; expected one of {VALID_COMPRESSIONS}"
        )

    arr = np.asarray(array)
    if arr.ndim == 2:
        height, width = arr.shape
        nchannels = 1
        channel_names = ("Y",)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        height, width, _ = arr.shape
        nchannels = 1
        channel_names = ("Y",)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        height, width, _ = arr.shape
        nchannels = 3
        channel_names = ("R", "G", "B")
    else:
        raise ExrIOError(
            f"Unsupported EXR array shape {arr.shape}; expected (H,W), (H,W,1), or (H,W,3)"
        )

    if height <= 0 or width <= 0:
        raise ExrIOError(f"EXR dimensions must be positive, got ({height}, {width})")

    # Cast to contiguous float32 FIRST, then verify finiteness to catch float64->float32 overflow
    buf = np.ascontiguousarray(arr, dtype=np.float32)
    if not bool(np.all(np.isfinite(buf))):
        raise ExrIOError(f"EXR data contains NaN or Inf after float32 cast: {path}")

    if bit_depth == "float16":
        max_abs = float(np.max(np.abs(buf)))
        if not math.isfinite(max_abs) or max_abs > FLOAT16_MAX:
            raise ExrIOError(
                f"EXR float16 overflow risk for {path}: max(|value|) = {max_abs} > {FLOAT16_MAX}"
            )
        pixel_type = oiio.HALF
    else:
        pixel_type = oiio.FLOAT

    if buf.ndim == 2:
        buf_to_write = buf.reshape((height, width, 1))
    else:
        buf_to_write = buf

    spec = oiio.ImageSpec(int(width), int(height), int(nchannels), pixel_type)
    spec.channelnames = channel_names
    spec.attribute("oiio:ColorSpace", "Linear")
    spec.attribute("compression", compression)

    if extra_attribs is not None:
        for key, value in extra_attribs.items():
            if not isinstance(key, str) or not key:
                raise ExrIOError(f"EXR attribute key must be a non-empty str, got {key!r}")
            if isinstance(value, bool):
                raise ExrIOError(
                    f"EXR attribute {key!r} must be str, int, or finite float (not bool)"
                )
            if isinstance(value, float):
                if not math.isfinite(value):
                    raise ExrIOError(f"EXR attribute {key!r} must be finite, got {value!r}")
                spec.attribute(key, value)
            elif isinstance(value, (int, str)):
                spec.attribute(key, value)
            else:
                raise ExrIOError(
                    f"EXR attribute {key!r} has unsupported type {type(value).__name__}"
                )

    target = Path(path)
    tmp_name = f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:12]}.tmp.exr"
    tmp_path = target.parent / tmp_name

    out = None
    try:
        out = oiio.ImageOutput.create(str(tmp_path))
        if out is None:
            err = oiio.geterror() or "ImageOutput.create returned None"
            raise ExrIOError(f"Failed to create OpenEXR writer for {tmp_path}: {err}")
        if not out.open(str(tmp_path), spec):
            err = out.geterror() or oiio.geterror() or "open() returned False"
            raise ExrIOError(f"Failed to open OpenEXR {tmp_path}: {err}")
        if not out.write_image(buf_to_write):
            err = out.geterror() or oiio.geterror() or "write_image() returned False"
            raise ExrIOError(f"Failed to write OpenEXR pixels to {tmp_path}: {err}")
        if not out.close():
            err = out.geterror() or oiio.geterror() or "close() returned False"
            raise ExrIOError(f"Failed to close OpenEXR {tmp_path}: {err}")
        out = None
        os.replace(tmp_path, target)
    except BaseException:
        if out is not None:
            try:
                out.close()
            except Exception:
                _log.debug(
                    "Failed to close OpenEXR writer for %s during cleanup",
                    tmp_path,
                    exc_info=True,
                )
        try:
            if tmp_path.exists():
                os.unlink(tmp_path)
        except OSError:
            pass
        raise


def read_exr(path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Read an OpenEXR image via OpenImageIO, returning (float32_array, meta_dict).

    Returns shape (H, W) for 1-channel images and (H, W, C) for multi-channel images.
    """
    src = Path(path)
    if not src.exists():
        raise ExrIOError(f"EXR file does not exist: {src}")

    inp = oiio.ImageInput.open(str(src))
    if inp is None:
        err = oiio.geterror() or "ImageInput.open returned None"
        raise ExrIOError(f"Failed to open EXR {src}: {err}")
    try:
        spec = inp.spec()
        data = inp.read_image(oiio.FLOAT)
        if data is None:
            err = inp.geterror() or oiio.geterror() or "read_image returned None"
            raise ExrIOError(f"Failed to read EXR pixels from {src}: {err}")
        meta: dict[str, Any] = {
            "width": int(spec.width),
            "height": int(spec.height),
            "nchannels": int(spec.nchannels),
            "channelnames": tuple(spec.channelnames),
            "format": str(spec.format),
        }
        for attr in spec.extra_attribs:
            meta[attr.name] = attr.value
    finally:
        inp.close()

    arr = np.ascontiguousarray(data, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.ascontiguousarray(arr[:, :, 0], dtype=np.float32)
    elif arr.ndim == 2 and meta["nchannels"] == 1:
        arr = np.ascontiguousarray(arr, dtype=np.float32)
    return arr, meta


def _load_bathymetry_exr_internal(
    path: str | Path,
    expected_resolution: int,
    warn_list: list[str] | None = None,
    *,
    display_path: str | Path | None = None,
) -> np.ndarray:
    if isinstance(expected_resolution, bool) or not isinstance(expected_resolution, int) or expected_resolution <= 0:
        raise ExrIOError(f"expected_resolution must be a positive int, got {expected_resolution!r}")

    src = Path(path)
    label = Path(display_path) if display_path is not None else src
    if not src.exists():
        raise ExrIOError(f"Bathymetry EXR file does not exist: {label}")

    inp = oiio.ImageInput.open(str(src))
    if inp is None:
        err = oiio.geterror() or "ImageInput.open returned None"
        raise ExrIOError(f"Failed to open bathymetry EXR {label}: {err}")
    try:
        fmt_name = inp.format_name()
        if fmt_name != "openexr":
            raise ExrIOError(
                f"Bathymetry file {label} must be OpenEXR format, got {fmt_name!r}"
            )
        spec = inp.spec()
        width = int(spec.width)
        height = int(spec.height)
        nchannels = int(spec.nchannels)
        if width != expected_resolution or height != expected_resolution:
            raise ExrIOError(
                f"Bathymetry EXR {label} has dimensions {width}x{height}; "
                f"expected square {expected_resolution}x{expected_resolution}"
            )
        if nchannels not in (1, 3, 4):
            raise ExrIOError(
                f"Bathymetry EXR {label} has unsupported channel count {nchannels}; "
                "expected 1, 3, or 4 channels"
            )
        data = inp.read_image(oiio.FLOAT)
        if data is None:
            err = inp.geterror() or oiio.geterror() or "read_image returned None"
            raise ExrIOError(f"Failed to read bathymetry EXR pixels from {label}: {err}")
    finally:
        inp.close()

    arr = np.ascontiguousarray(data, dtype=np.float32)
    if arr.ndim == 2:
        depth = arr
    elif arr.ndim == 3 and arr.shape[2] == 1:
        depth = arr[:, :, 0]
    elif arr.ndim == 3 and arr.shape[2] in (3, 4):
        msg = (
            f"Bathymetry EXR {label} has {arr.shape[2]} channels; "
            "using channel 0 as downward rest depth (meters)"
        )
        warnings.warn(msg, UserWarning, stacklevel=3)
        if warn_list is not None:
            warn_list.append(msg)
        depth = arr[:, :, 0]
    else:
        raise ExrIOError(
            f"Bathymetry EXR {label} has unsupported array shape {arr.shape}; "
            "expected 1, 3, or 4 channels"
        )

    depth = np.ascontiguousarray(depth, dtype=np.float32)
    if not bool(np.all(np.isfinite(depth))):
        raise ExrIOError(f"Bathymetry EXR {label} contains NaN or Inf values")
    min_val = float(np.min(depth))
    if min_val < 0.0:
        raise ExrIOError(
            f"Bathymetry EXR {label} contains negative rest depth (min={min_val}); "
            "convention requires downward depth D >= 0.0 m"
        )
    return depth


def _snapshot_hash_and_load_bathymetry_exr(
    path: str | Path,
    expected_resolution: int,
    *,
    expected_sha256: str | None = None,
    warn_list: list[str] | None = None,
) -> tuple[np.ndarray, str]:
    """Read bathymetry EXR once into a private temp snapshot, hash those exact bytes, and decode it."""
    src = Path(path)
    try:
        st_before = os.stat(src)
    except FileNotFoundError as exc:
        raise ExrIOError(f"Bathymetry EXR file does not exist: {src}") from exc
    except OSError as exc:
        raise ExrIOError(f"Cannot stat bathymetry EXR {src}: {exc}") from exc
    if not stat.S_ISREG(st_before.st_mode):
        raise ExrIOError(f"Bathymetry EXR path is not a regular file: {src}")

    tmp_path: Path | None = None
    digest = hashlib.sha256()
    total_bytes = 0
    try:
        with open(src, "rb") as fh:
            st_open = os.fstat(fh.fileno())
            if not stat.S_ISREG(st_open.st_mode):
                raise ExrIOError(f"Bathymetry EXR path is not a regular file: {src}")
            sig_open = (st_open.st_size, st_open.st_mtime_ns, st_open.st_ino)

            with tempfile.NamedTemporaryFile(
                prefix="hoy_bathy_",
                suffix=".exr",
                delete=False,
            ) as tmp_fh:
                tmp_path = Path(tmp_fh.name)
                while True:
                    chunk = fh.read(1024 * 1024)
                    if not chunk:
                        break
                    digest.update(chunk)
                    tmp_fh.write(chunk)
                    total_bytes += len(chunk)

            st_after = os.fstat(fh.fileno())
            sig_after = (st_after.st_size, st_after.st_mtime_ns, st_after.st_ino)
            if sig_after != sig_open or total_bytes != st_open.st_size:
                raise ExrIOError(f"Bathymetry EXR file changed while reading snapshot: {src}")

        digest_hex = digest.hexdigest()
        if expected_sha256 is not None and digest_hex != expected_sha256:
            raise ConfigValidationError(
                f"Bathymetry SHA-256 mismatch: source manifest expects {expected_sha256}, "
                f"got {digest_hex}."
            )
        depth = _load_bathymetry_exr_internal(
            tmp_path,
            expected_resolution,
            warn_list=warn_list,
            display_path=src,
        )
        return depth, digest_hex
    except (ExrIOError, ConfigValidationError):
        raise
    except OSError as exc:
        raise ExrIOError(f"Failed to read bathymetry EXR {src}: {exc}") from exc
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def load_bathymetry_exr(path: str | Path, expected_resolution: int) -> np.ndarray:
    """Load and validate a positive-downward rest water depth EXR (D >= 0.0 m)."""
    return _load_bathymetry_exr_internal(path, expected_resolution, warn_list=None)


def _load_surface_height_exr_internal(
    path: str | Path,
    expected_resolution: int,
    warn_list: list[str] | None = None,
) -> np.ndarray:
    if isinstance(expected_resolution, bool) or not isinstance(expected_resolution, int) or expected_resolution <= 0:
        raise ExrIOError(f"expected_resolution must be a positive int, got {expected_resolution!r}")

    src = Path(path)
    if not src.exists():
        raise ExrIOError(f"Surface height EXR file does not exist: {src}")

    inp = oiio.ImageInput.open(str(src))
    if inp is None:
        err = oiio.geterror() or "ImageInput.open returned None"
        raise ExrIOError(f"Failed to open surface height EXR {src}: {err}")
    try:
        fmt_name = inp.format_name()
        if fmt_name != "openexr":
            raise ExrIOError(
                f"Surface height file {src} must be OpenEXR format, got {fmt_name!r}"
            )
        spec = inp.spec()
        width = int(spec.width)
        height = int(spec.height)
        nchannels = int(spec.nchannels)
        if width != expected_resolution or height != expected_resolution:
            raise ExrIOError(
                f"Surface height EXR {src} has dimensions {width}x{height}; "
                f"expected square {expected_resolution}x{expected_resolution}"
            )
        if nchannels not in (1, 3, 4):
            raise ExrIOError(
                f"Surface height EXR {src} has unsupported channel count {nchannels}; "
                "expected 1, 3, or 4 channels"
            )
        data = inp.read_image(oiio.FLOAT)
        if data is None:
            err = inp.geterror() or oiio.geterror() or "read_image returned None"
            raise ExrIOError(f"Failed to read surface height EXR pixels from {src}: {err}")
    finally:
        inp.close()

    arr = np.ascontiguousarray(data, dtype=np.float32)
    if arr.ndim == 2:
        surf = arr
    elif arr.ndim == 3 and arr.shape[2] == 1:
        surf = arr[:, :, 0]
    elif arr.ndim == 3 and arr.shape[2] in (3, 4):
        msg = (
            f"Surface height EXR {src} has {arr.shape[2]} channels; "
            "using channel 0 as signed rest surface elevation offset (meters)"
        )
        warnings.warn(msg, UserWarning, stacklevel=3)
        if warn_list is not None:
            warn_list.append(msg)
        surf = arr[:, :, 0]
    else:
        raise ExrIOError(
            f"Surface height EXR {src} has unsupported array shape {arr.shape}; "
            "expected 1, 3, or 4 channels"
        )

    surf = np.ascontiguousarray(surf, dtype=np.float32)
    if not bool(np.all(np.isfinite(surf))):
        raise ExrIOError(f"Surface height EXR {src} contains NaN or Inf values")
    return surf


def load_surface_height_exr(path: str | Path, expected_resolution: int) -> np.ndarray:
    """Load and validate a signed rest surface elevation offset EXR (meters relative to z=0)."""
    return _load_surface_height_exr_internal(path, expected_resolution, warn_list=None)


class BakeSession:
    """Resumable unit-stepped sequence baker over a transactional output directory.

    State graph:
        NEW -> PREFLIGHT -> [FOAM_WARMUP] -> WARMUP -> ALIGN -> SIMULATE -> OPTICS
            -> WRITE (1 EXR/unit) -> (loop SIMULATE | FINALIZE) -> COMMIT -> COMPLETE
        Any pre-COMMIT cancel/failure -> CANCELLED | FAILED (with stage cleanup).
    """

    def __init__(
        self,
        config: SimulationConfig,
        out_dir: str | Path,
        *,
        overwrite: bool = False,
        bathymetry_path: str | Path | None = None,
        surface_height_path: str | Path | None = None,
        config_source_path: str | Path | None = None,
    ) -> None:
        self._config = config
        self._out_dir = Path(out_dir)
        self._overwrite = bool(overwrite)
        self._bathymetry_path = Path(bathymetry_path) if bathymetry_path is not None else None
        self._surface_height_path = (
            Path(surface_height_path) if surface_height_path is not None else None
        )
        self._config_source_path = Path(config_source_path) if config_source_path is not None else None

        uses_bathy = self._bathymetry_path is not None
        uses_surf = self._surface_height_path is not None
        self._stepping = self._config.validate(
            uses_bathymetry=uses_bathy,
            uses_surface_height=uses_surf,
        )
        self._resources = self._config.estimate_resources(
            uses_bathymetry=uses_bathy,
            uses_surface_height=uses_surf,
        )

        self._warnings: list[str] = []
        _append_low_cap_warning(self._config, self._warnings)
        self._bathy_accel = None
        self._bathymetry_sha256: str | None = None
        if self._bathymetry_path is not None:
            bathy_arr, self._bathymetry_sha256 = _snapshot_hash_and_load_bathymetry_exr(
                self._bathymetry_path,
                config.resolution,
                warn_list=self._warnings,
            )
            self._bathy_accel = prepare_bathymetry(bathy_arr, config.mode)

        self._surface_height_arr: np.ndarray | None = None
        self._surface_height_min_m: float | None = None
        self._surface_height_max_m: float | None = None
        if self._surface_height_path is not None:
            surf_arr = _load_surface_height_exr_internal(
                self._surface_height_path,
                config.resolution,
                warn_list=self._warnings,
            )
            self._surface_height_arr = surf_arr
            self._surface_height_min_m = float(np.min(surf_arr))
            self._surface_height_max_m = float(np.max(surf_arr))
            if config.mode == "periodic":
                seam_row = float(np.max(np.abs(surf_arr[0, :] - surf_arr[-1, :])))
                seam_col = float(np.max(np.abs(surf_arr[:, 0] - surf_arr[:, -1])))
                seam_max = max(seam_row, seam_col)
                if seam_max > max(0.02, 2.0 * self._stepping.dx_m):
                    self._warnings.append(
                        f"Non-planar surface_height EXR has periodic seam jump {seam_max:.4f} m; "
                        "consider mode='bounded' for non-periodic sloped or stepped water surfaces."
                    )

        forbidden: list[Path] = []
        if self._bathymetry_path is not None:
            forbidden.append(self._bathymetry_path)
        if self._surface_height_path is not None:
            forbidden.append(self._surface_height_path)
        if self._config_source_path is not None:
            forbidden.append(self._config_source_path)

        self._tx = OutputTransaction(
            self._out_dir,
            overwrite=self._overwrite,
            required_disk_bytes=self._resources.estimated_disk_bytes,
            forbidden_aliases=forbidden,
            manifest_validator=validate_existing_manifest,
        )

        self._state: str = "NEW"
        self._stage_label: str = "Ready"
        self._cancel_requested: bool = False
        self._closed: bool = False
        self._tx_entered: bool = False
        self._start_time_s: float | None = None
        self._result_manifest: dict[str, Any] | None = None

        self._sim: IncrementalWaveSimulator | None = None
        self._optics: FrameOpticsStepper | None = None
        self._foam: FoamAccumulator | None = (
            FoamAccumulator(
                self._config,
                self._stepping,
                bathy=self._bathy_accel,
                surface_height_m=self._surface_height_arr,
            )
            if self._config.foam.enabled
            else None
        )
        self._cur_frame: Any = None
        self._cur_optics: Any = None
        self._cur_foam: FoamFrameResult | None = None
        self._write_idx: int = 0
        self._loop_diagnostics: Any = None

        self._height_min_m: float = math.inf
        self._height_max_m: float = -math.inf
        self._fully_wet: bool = True
        self._wet_area_fraction: float = 1.0
        self._frame_stats: list[dict[str, Any]] = []
        self._expected_exr_names: set[str] = derive_canonical_sequence_files(
            self._config.start_frame,
            self._config.num_frames,
            include_surface_height=(self._surface_height_arr is not None),
            include_foam=bool(self._config.foam.enabled),
        )

        # Conservative initial progress estimate
        has_forced = self._config.has_active_forced_emitters()
        warmup_est = (
            max(1, math.ceil(self._stepping.warmup_substeps / MAX_SUBSTEPS_PER_UNIT))
            if (has_forced and self._stepping.warmup_substeps > 0)
            else 0
        )
        align_est = (
            max(1, math.ceil(self._stepping.cycle_substeps / MAX_SUBSTEPS_PER_UNIT))
            if (has_forced and self._config.loop)
            else 0
        )
        sim_per_frame = (
            max(
                1,
                math.ceil(
                    self._stepping.effective_substeps
                    / (MAX_SUBSTEPS_PER_UNIT // 2 if self._config.loop else MAX_SUBSTEPS_PER_UNIT)
                ),
            )
            if has_forced
            else 1
        )
        total_rays = self._config.resolution * self._config.resolution * (self._config.rays_per_cell_axis ** 2)
        chunks_per_ch = max(1, math.ceil(total_rays / _TIMED_SUBBATCH_MAX_RAYS))
        active_channels = 3 if self._config.dispersion else 1
        optics_per_frame = active_channels * chunks_per_ch
        write_units_per_frame = 4 if self._config.foam.enabled else 3
        _needed_warm = max(
            8,
            math.ceil(
                5.0 / max(self._config.foam.decay_per_s * self._stepping.dt_frame_s, 1e-4)
            ),
        )
        foam_warm_est = (
            (min(4 * self._config.num_frames, _needed_warm) if self._config.loop else _needed_warm)
            if (self._config.foam.enabled and not has_forced)
            else 0
        )
        self._completed_units: int = 0
        self._total_units: int = (
            2
            + warmup_est
            + align_est
            + foam_warm_est
            + self._config.num_frames * (sim_per_frame + optics_per_frame + write_units_per_frame)
            + 2
        )

    @property
    def state(self) -> str:
        return self._state

    @property
    def stage_label(self) -> str:
        return self._stage_label

    @property
    def completed_units(self) -> int:
        return self._completed_units

    @property
    def total_units(self) -> int:
        return self._total_units

    @property
    def result_manifest(self) -> dict[str, Any] | None:
        return self._result_manifest

    @property
    def warnings(self) -> tuple[str, ...]:
        return tuple(self._warnings)

    def _is_cancelled(self) -> bool:
        return self._cancel_requested

    def request_cancel(self) -> None:
        """Request cooperative cancellation before COMMIT."""
        self._cancel_requested = True

    def _tick_progress(self) -> None:
        self._completed_units += 1
        if self._completed_units >= self._total_units:
            self._total_units = self._completed_units + 1

    def _abort_cancelled(self) -> None:
        self._state = "CANCELLED"
        self._stage_label = "Cancelled"
        self._cur_frame = None
        self._cur_optics = None
        self._cur_foam = None
        self._optics = None
        self._foam = None
        self._sim = None
        self.close()

    def _complete_frame(self, frame_num: int, foam_stats: dict[str, float] | None = None) -> None:
        if self._cur_frame is None or self._cur_optics is None:
            raise RuntimeError("Current frame and optics results must be set before completing frame")
        h_rms = float(np.sqrt(np.mean(np.square(self._cur_frame.height_m.astype(np.float64)))))
        self._frame_stats.append(
            build_frame_stats_entry(
                frame_num,
                h_rms,
                self._cur_optics,
                foam_stats=foam_stats,
                include_soft_knee=(self._config.caustics_max_peak is not None),
            )
        )
        frame_offset = self._cur_frame.frame_offset
        self._cur_frame = None
        self._cur_optics = None
        self._cur_foam = None
        self._write_idx = 0
        if frame_offset == self._config.num_frames - 1:
            self._state = "FINALIZE"
            self._stage_label = "Finalizing manifest"
        else:
            self._state = "SIMULATE"
            self._stage_label = f"Simulating frame {frame_offset + 2}/{self._config.num_frames}"

    def _abort_failed(self) -> None:
        self._state = "FAILED"
        self._stage_label = "Failed"
        self._cur_frame = None
        self._cur_optics = None
        self._cur_foam = None
        self._optics = None
        self._foam = None
        self._sim = None
        self.close()

    def step_unit(self) -> bool:
        """Execute one bounded unit of work.

        Returns True while active, and False once terminal (COMPLETE, CANCELLED, FAILED).
        Subsequent calls after reaching a terminal state return False without mutating state.
        """
        if self._state in ("COMPLETE", "CANCELLED", "FAILED"):
            return False
        if self._closed:
            raise RuntimeError("BakeSession is closed")

        # Cooperative cancel check for all pre-COMMIT states
        if self._cancel_requested and self._state != "COMMIT":
            self._abort_cancelled()
            return False

        try:
            if self._state == "NEW":
                self._start_time_s = time.monotonic()
                self._stage_label = "Preparing output"
                self._tx.__enter__()
                self._tx_entered = True
                if self._tx.warnings:
                    self._warnings.extend(self._tx.warnings)
                self._state = "PREFLIGHT"
                self._tick_progress()
                return True

            if self._state == "PREFLIGHT":
                self._stage_label = "Verifying existing files"
                more = self._tx.step_preflight(max_files=VERIFY_FILES_PER_UNIT)
                if not more:
                    self._sim = IncrementalWaveSimulator(
                        self._config,
                        cancel_check=self._is_cancelled,
                        align_frame_cb=(
                            self._foam.observe_warmup_frame
                            if (self._foam is not None and self._config.loop)
                            else None
                        ),
                        warmup_frame_cb=(
                            self._foam.observe_warmup_frame
                            if (self._foam is not None and not self._config.loop)
                            else None
                        ),
                    )
                    if (
                        self._foam is not None
                        and not self._config.has_active_forced_emitters()
                    ):
                        self._foam.prepare_ambient_warmup(
                            self._sim.schedule,
                            self._sim.x_grid,
                            self._sim.y_grid,
                            loop=self._config.loop,
                        )
                        self._state = "FOAM_WARMUP"
                        self._stage_label = "Warming up foam"
                    else:
                        self._state = self._sim.phase
                        if self._state == "WARMUP":
                            self._stage_label = "Warming up waves"
                        elif self._state == "ALIGN":
                            self._stage_label = "Aligning loop"
                        else:
                            self._stage_label = f"Simulating frame 1/{self._config.num_frames}"
                self._tick_progress()
                return True

            if self._state == "FOAM_WARMUP":
                if self._foam is None or self._sim is None:
                    raise RuntimeError(
                        "Foam accumulator and wave simulator must be initialized in FOAM_WARMUP"
                    )
                more_warm, stepped = self._foam.step_ambient_warmup(max_elapsed_s=0.08)
                self._completed_units += max(1, int(stepped))
                if self._completed_units >= self._total_units:
                    self._total_units = self._completed_units + 1
                if not more_warm:
                    self._state = self._sim.phase
                    if self._state == "WARMUP":
                        self._stage_label = "Warming up waves"
                    elif self._state == "ALIGN":
                        self._stage_label = "Aligning loop"
                    else:
                        self._stage_label = f"Simulating frame 1/{self._config.num_frames}"
                return True

            if self._state in ("WARMUP", "ALIGN", "SIMULATE"):
                if self._sim is None:
                    raise RuntimeError("Wave simulator must be initialized before stepping")
                frame = self._sim.step_unit(max_elapsed_s=0.08)
                if frame is None:
                    sim_phase = self._sim.phase
                    if sim_phase == "WARMUP":
                        self._state = "WARMUP"
                        self._stage_label = "Warming up waves"
                    elif sim_phase == "ALIGN":
                        self._state = "ALIGN"
                        self._stage_label = "Aligning loop"
                    elif sim_phase == "SIMULATE":
                        self._state = "SIMULATE"
                        next_idx = len(self._frame_stats) + 1
                        self._stage_label = f"Simulating frame {next_idx}/{self._config.num_frames}"
                    else:
                        raise ExrIOError(
                            f"Wave simulator reached phase {sim_phase!r} before emitting frame "
                            f"{len(self._frame_stats) + 1}/{self._config.num_frames}"
                        )
                    self._tick_progress()
                    return True

                self._cur_frame = frame
                h_arr = frame.height_m
                self._height_min_m = min(self._height_min_m, float(np.min(h_arr)))
                self._height_max_m = max(self._height_max_m, float(np.max(h_arr)))
                if frame.loop_diagnostics is not None:
                    self._loop_diagnostics = frame.loop_diagnostics
                    if frame.loop_diagnostics.warning:
                        self._warnings.append(frame.loop_diagnostics.warning)

                # Compute foam BEFORE constructing FrameOpticsStepper to reduce peak RAM.
                if self._foam is not None:
                    self._cur_foam = self._foam.step_frame(h_arr)
                else:
                    self._cur_foam = None

                self._optics = FrameOpticsStepper(
                    h_arr,
                    self._config,
                    self._bathy_accel,
                    surface_height_m=self._surface_height_arr,
                )
                self._state = "OPTICS"
                self._stage_label = (
                    f"Tracing caustics {frame.frame_offset + 1}/{self._config.num_frames}"
                )
                self._tick_progress()
                return True

            if self._state == "OPTICS":
                if self._optics is None or self._cur_frame is None:
                    raise RuntimeError(
                        "Optics stepper and current frame must be initialized in OPTICS"
                    )
                more = self._optics.step_chunk(
                    max_dda_iters=MAX_DDA_ITERS_PER_UNIT,
                    max_elapsed_s=0.10,
                )
                if not more:
                    self._cur_optics = self._optics.finalize()
                    self._optics = None
                    self._fully_wet = bool(self._cur_optics.fully_wet)
                    self._wet_area_fraction = float(self._cur_optics.wet_area_fraction)
                    self._write_idx = 0
                    self._state = "WRITE"
                    self._stage_label = (
                        f"Writing frame {self._cur_frame.frame_offset + 1}/{self._config.num_frames}"
                    )
                self._tick_progress()
                return True

            if self._state == "WRITE":
                assert self._cur_frame is not None and self._cur_optics is not None
                frame_num = self._config.start_frame + self._cur_frame.frame_offset
                stage_dir = self._tx.stage_dir
                gen_id = self._tx.generation_id
                base_attribs = {
                    "hoy:generator": GENERATOR_NAME,
                    "hoy:generation_id": gen_id,
                    "hoy:frame": int(frame_num),
                }

                if self._write_idx == 0:
                    out_p = stage_dir / (HEIGHT_PATTERN % frame_num)
                    attribs = dict(base_attribs, **{"hoy:channel_kind": "height"})
                    write_exr(
                        out_p,
                        self._cur_frame.height_m,
                        bit_depth=self._config.bit_depth,
                        compression=self._config.compression,
                        extra_attribs=attribs,
                    )
                    self._write_idx = 1
                elif self._write_idx == 1:
                    out_p = stage_dir / (NORMAL_PATTERN % frame_num)
                    attribs = dict(base_attribs, **{"hoy:channel_kind": "normal"})
                    write_exr(
                        out_p,
                        self._cur_optics.normal_exr,
                        bit_depth=self._config.bit_depth,
                        compression=self._config.compression,
                        extra_attribs=attribs,
                    )
                    self._write_idx = 2
                elif self._write_idx == 2:
                    out_p = stage_dir / (CAUSTICS_PATTERN % frame_num)
                    attribs = dict(base_attribs, **{"hoy:channel_kind": "caustics"})
                    write_exr(
                        out_p,
                        self._cur_optics.caustics_rgb,
                        bit_depth=self._config.bit_depth,
                        compression=self._config.compression,
                        extra_attribs=attribs,
                    )
                    if self._cur_foam is not None:
                        self._write_idx = 3
                    else:
                        self._complete_frame(frame_num, foam_stats=None)
                else:
                    if self._cur_foam is None:
                        raise RuntimeError(
                            "Current foam result must be available when writing foam EXR"
                        )
                    out_p = stage_dir / (FOAM_PATTERN % frame_num)
                    attribs = dict(base_attribs, **{"hoy:channel_kind": "foam"})
                    write_exr(
                        out_p,
                        self._cur_foam.foam_rgb,
                        bit_depth=self._config.bit_depth,
                        compression=self._config.compression,
                        extra_attribs=attribs,
                    )
                    foam_stats = {
                        "crest_max": self._cur_foam.crest_max,
                        "shore_max": self._cur_foam.shore_max,
                        "splash_max": self._cur_foam.splash_max,
                        "mean_foam": self._cur_foam.mean_foam,
                    }
                    self._complete_frame(frame_num, foam_stats=foam_stats)
                self._tick_progress()
                return True

            if self._state == "FINALIZE":
                assert self._sim is not None
                elapsed = 0.0 if self._start_time_s is None else max(0.0, time.monotonic() - self._start_time_s)
                final_loop_diag = self._loop_diagnostics
                if final_loop_diag is None:
                    final_loop_diag = self._sim.loop_diagnostics
                bathy_used = self._bathy_accel is not None
                surf_used = self._surface_height_arr is not None
                stage_dir = self._tx.stage_dir
                if surf_used and self._surface_height_arr is not None:
                    write_exr(
                        stage_dir / SURFACE_HEIGHT_FILENAME,
                        self._surface_height_arr,
                        bit_depth="float32",
                        compression=self._config.compression,
                        extra_attribs={
                            "hoy:generator": GENERATOR_NAME,
                            "hoy:generation_id": self._tx.generation_id,
                            "hoy:channel_kind": "surface_height",
                        },
                    )
                foam_loop_diag = None
                if self._foam is not None:
                    foam_loop_diag = self._foam.build_loop_diagnostics()
                    if foam_loop_diag.get("warning"):
                        self._warnings.append(str(foam_loop_diag["warning"]))
                    _append_all_zero_foam_warning(self._config, self._frame_stats, self._warnings)
                manifest = build_manifest(
                    generation_id=self._tx.generation_id,
                    generator_version=_get_generator_version(),
                    config=self._config,
                    stepping=self._stepping,
                    resources=self._resources,
                    realized_rain_events=self._sim.realized_rain_events,
                    bake_elapsed_s=elapsed,
                    bathymetry_used=bathy_used,
                    bathymetry_min_depth_m=float(self._bathy_accel.min_depth_m) if bathy_used else None,
                    bathymetry_max_depth_m=float(self._bathy_accel.max_depth_m) if bathy_used else None,
                    bathymetry_sha256=self._bathymetry_sha256 if bathy_used else None,
                    surface_height_used=surf_used,
                    surface_height_min_m=self._surface_height_min_m if surf_used else None,
                    surface_height_max_m=self._surface_height_max_m if surf_used else None,
                    foam_used=bool(self._config.foam.enabled),
                    foam_loop_diagnostics=foam_loop_diag,
                    height_min_m=0.0 if not math.isfinite(self._height_min_m) else self._height_min_m,
                    height_max_m=0.0 if not math.isfinite(self._height_max_m) else self._height_max_m,
                    fully_wet=self._fully_wet,
                    wet_area_fraction=self._wet_area_fraction,
                    loop_diagnostics=final_loop_diag,
                    frame_stats=self._frame_stats,
                )
                peak_warn = manifest["stats"].get("peak_warning")
                if peak_warn:
                    self._warnings.append(str(peak_warn))
                # Write manifest.json BEFORE removing .hoy_wc_stage.json
                write_json_atomic(stage_dir / "manifest.json", manifest)
                marker_path = stage_dir / STAGE_MARKER_FILENAME
                if lstat_no_blocked_reparse(marker_path) is not None:
                    os.unlink(marker_path)
                self._result_manifest = manifest
                self._state = "COMMIT"
                self._stage_label = "Committing output"
                self._tick_progress()
                return True

            if self._state == "COMMIT":
                prev_warn_count = len(self._tx.warnings)
                self._tx.commit(self._expected_exr_names)
                if len(self._tx.warnings) > prev_warn_count:
                    self._warnings.extend(self._tx.warnings[prev_warn_count:])
                self._sim = None
                self._foam = None
                self._cur_foam = None
                self._cur_optics = None
                self._cur_frame = None
                self._state = "COMPLETE"
                self._stage_label = "Complete"
                self._completed_units = self._total_units
                self._tx.close()
                self._closed = True
                return False

            raise ExrIOError(f"Unknown BakeSession state: {self._state!r}")

        except BakeCancelledError:
            self._abort_cancelled()
            return False
        except BaseException:
            self._abort_failed()
            raise

    def run_all(
        self,
        *,
        progress_cb: Callable[[int, int], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Run the session to completion, always calling close() in finally."""
        try:
            if cancel_check is not None and cancel_check():
                self.request_cancel()
            while self.step_unit():
                if cancel_check is not None and cancel_check():
                    self.request_cancel()
                if progress_cb is not None:
                    progress_cb(self.completed_units, self.total_units)
            if self._state == "CANCELLED":
                raise BakeCancelledError("Bake cancelled prior to commit.")
            if self._state != "COMPLETE" or self._result_manifest is None:
                raise ExrIOError(f"Bake ended in unexpected state: {self._state!r}")
            if progress_cb is not None:
                progress_cb(self.total_units, self.total_units)
            return self._result_manifest
        finally:
            self.close()

    def close(self) -> None:
        """Idempotently release locks and clean uncommitted stage (never touches committed output)."""
        if self._closed:
            return
        try:
            if self._tx_entered:
                self._tx.close()
        finally:
            self._closed = True
            self._cur_frame = None
            self._cur_optics = None
            self._cur_foam = None
            self._optics = None
            self._foam = None
            self._sim = None


def bake_sequence_to_dir(
    config: SimulationConfig,
    out_dir: str | Path,
    *,
    overwrite: bool = False,
    bathymetry_path: str | Path | None = None,
    surface_height_path: str | Path | None = None,
    config_source_path: str | Path | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    warnings_out: list[str] | None = None,
) -> dict[str, Any]:
    """Convenience wrapper running BakeSession.run_all()."""
    session = BakeSession(
        config,
        out_dir,
        overwrite=overwrite,
        bathymetry_path=bathymetry_path,
        surface_height_path=surface_height_path,
        config_source_path=config_source_path,
    )
    try:
        return session.run_all(progress_cb=progress_cb, cancel_check=cancel_check)
    finally:
        if warnings_out is not None:
            warnings_out.extend(session.warnings)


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
        err = oiio.geterror() or "ImageInput.open returned None"
        raise ExrIOError(f"Failed to open source EXR {path}: {err}")
    try:
        fmt_name = inp.format_name()
        if fmt_name != "openexr":
            raise OutputDirectoryUnsafeError(
                f"Source file {path} must be OpenEXR format, got {fmt_name!r}"
            )
        spec = inp.spec()
        width = int(spec.width)
        height = int(spec.height)
        nchannels = int(spec.nchannels)
        if width != expected_resolution or height != expected_resolution:
            raise OutputDirectoryUnsafeError(
                f"Source EXR {path} has dimensions {width}x{height}; "
                f"expected {expected_resolution}x{expected_resolution}"
            )
        if nchannels != expected_channels:
            raise OutputDirectoryUnsafeError(
                f"Source EXR {path} has {nchannels} channel(s); expected {expected_channels}"
            )
        ch_names = tuple(spec.channelnames)
        if ch_names != expected_channel_names:
            raise OutputDirectoryUnsafeError(
                f"Source EXR channel names mismatch for {path}: "
                f"expected {expected_channel_names!r}, got {ch_names!r}"
            )
        actual_gen = spec.get_string_attribute("hoy:generation_id")
        if actual_gen != expected_gen_id:
            raise OutputDirectoryUnsafeError(
                f"Source EXR ownership mismatch for {path}: "
                f"expected hoy:generation_id={expected_gen_id!r}, got {actual_gen!r}"
            )
        actual_kind = spec.get_string_attribute("hoy:channel_kind")
        if actual_kind != expected_kind:
            raise OutputDirectoryUnsafeError(
                f"Source EXR channel kind mismatch for {path}: "
                f"expected {expected_kind!r}, got {actual_kind!r}"
            )
        if expected_frame is not None:
            frame_param = next(
                (p for p in spec.extra_attribs if p.name == "hoy:frame"),
                None,
            )
            if frame_param is None or frame_param.type != oiio.INT:
                got_desc = (
                    "missing"
                    if frame_param is None
                    else f"{frame_param.value!r} ({frame_param.type})"
                )
                raise OutputDirectoryUnsafeError(
                    f"Source EXR {path} missing integer hoy:frame attribute "
                    f"(expected {expected_frame}, got {got_desc})"
                )
            raw_frame = frame_param.value
            if isinstance(raw_frame, bool) or not isinstance(raw_frame, int) or raw_frame != int(expected_frame):
                raise OutputDirectoryUnsafeError(
                    f"Source EXR frame mismatch for {path}: "
                    f"expected hoy:frame={expected_frame}, got {raw_frame!r}"
                )
        data = inp.read_image(oiio.FLOAT)
        if data is None:
            err = inp.geterror() or oiio.geterror() or "read_image returned None"
            raise ExrIOError(f"Failed to read source EXR pixels from {path}: {err}")
    finally:
        inp.close()

    arr = np.ascontiguousarray(data, dtype=np.float32)
    if expected_channels == 1 and arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.ascontiguousarray(arr[:, :, 0], dtype=np.float32)
    if not bool(np.all(np.isfinite(arr))):
        raise ExrIOError(f"Source EXR contains NaN or Inf values: {path}")
    return arr


class RelightSession:
    """Resumable unit-stepped relighter reusing baked heights (and optional foam) without PDE/foam.

    State graph:
        NEW -> PREFLIGHT -> READ -> OPTICS -> WRITE (1 EXR/unit)
            -> (loop READ | FINALIZE) -> COMMIT -> COMPLETE
        Any pre-COMMIT cancel/failure -> CANCELLED | FAILED (with stage cleanup).
    """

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
        self._warnings: list[str] = []
        self._overwrite = bool(overwrite)
        self._allow_in_place = bool(allow_in_place)

        src_canonical = canonicalize_no_blocked_reparse(src_dir, label="src_dir")
        out_canonical = canonicalize_no_blocked_reparse(out_dir, label="out_dir")
        src_id = dir_identity(src_canonical)
        if src_id is None:
            raise OutputDirectoryUnsafeError(
                f"Relight source directory does not exist: {src_canonical}"
            )
        self._src_dir = src_canonical
        self._src_dir_id: tuple[int, int] = src_id
        self._out_dir = out_canonical

        self._in_place = paths_equal(src_canonical, out_canonical)
        if self._in_place:
            if not (self._allow_in_place and self._overwrite):
                raise OutputDirectoryUnsafeError(
                    "Refusing to clobber --relight-from source directory with --out; "
                    "choose a distinct --out directory or pass --allow-in-place-relight --overwrite."
                )
        elif paths_overlap(src_canonical, out_canonical):
            raise OutputDirectoryUnsafeError(
                f"Output directory {out_canonical} must not be nested inside or contain "
                f"relight source directory {src_canonical}"
            )

        self._bathymetry_path: Path | None = None
        if bathymetry_path is not None:
            self._bathymetry_path = canonicalize_no_blocked_reparse(
                bathymetry_path, label="bathymetry_path"
            )

        if overrides is not None:
            if not isinstance(overrides, Mapping):
                raise ConfigValidationError(
                    f"overrides must be a mapping (got {type(overrides).__name__})."
                )
            bad_keys = sorted(
                k for k in overrides if not isinstance(k, str) or k not in _RELIGHT_ALLOWED_OVERRIDE_KEYS
            )
            if bad_keys:
                raise ConfigValidationError(
                    f"Disallowed wave/domain/emitter/unknown override(s) for relight: {bad_keys}. "
                    f"Allowed optics overrides: {sorted(_RELIGHT_ALLOWED_OVERRIDE_KEYS)}."
                )
            override_dict = dict(overrides)
        else:
            override_dict = {}

        if sun_dir is not None and "sun_dir" in override_dict:
            raise ConfigValidationError(
                "Cannot supply both sun_dir argument and overrides['sun_dir']."
            )
        if sun_dir is not None:
            if not isinstance(sun_dir, (tuple, list)) or len(sun_dir) != 3:
                raise ConfigValidationError("sun_dir must be a 3-element tuple/list.")
            override_dict["sun_dir"] = [sun_dir[0], sun_dir[1], sun_dir[2]]

        # Validate source manifest and directory structure.
        manifest_path = src_canonical / "manifest.json"
        if not manifest_path.exists():
            raise OutputDirectoryUnsafeError(
                f"Relight source directory is missing manifest.json: {src_canonical}"
            )
        src_manifest = read_and_validate_manifest_file(manifest_path)
        self._src_manifest: dict[str, Any] = copy.deepcopy(src_manifest)
        self._src_manifest_canonical: str = json.dumps(
            self._src_manifest,
            sort_keys=True,
            allow_nan=False,
            ensure_ascii=False,
        )
        self._src_gen_id: str = str(src_manifest["generation_id"])
        src_files = src_manifest["files"]
        src_cfg = config_from_dict(src_manifest["config"])
        self._src_bit_depth: str = str(src_cfg.bit_depth)

        # Verify source directory has exact expected canonical files.
        src_bathy_used = bool(src_files.get("bathymetry_used", False))
        src_surf_used = bool(src_files.get("surface_height_used", False))
        src_foam_used = bool(src_files.get("foam_used", False))
        src_expected_exrs = derive_canonical_sequence_files(
            src_files["start_frame"],
            src_files["num_frames"],
            include_surface_height=src_surf_used,
            include_foam=src_foam_used,
        )
        src_entries = list_dir_regular_entries(src_canonical)
        src_actual = {p.name for p in src_entries}
        src_required = src_expected_exrs | {"manifest.json"}
        if src_actual != src_required:
            extra = sorted(src_actual - src_required)
            missing = sorted(src_required - src_actual)
            raise OutputDirectoryUnsafeError(
                f"Relight source directory contents do not match manifest "
                f"(extra={extra[:5]}, missing={missing[:5]}): {src_canonical}"
            )

        # Reconstruct real LoopDiagnostics and validate source stepping metadata.
        src_stats = src_manifest.get("stats")
        if not isinstance(src_stats, Mapping):
            raise OutputDirectoryUnsafeError("Relight source manifest is missing stats object.")
        self._loop_diagnostics = reconstruct_loop_diagnostics(
            src_stats.get("loop_diagnostics"), src_cfg.loop
        )
        src_frames = src_stats.get("frames")
        if not isinstance(src_frames, list) or len(src_frames) != src_cfg.num_frames:
            raise OutputDirectoryUnsafeError(
                "Relight source manifest stats.frames length does not match num_frames."
            )
        self._src_frame_stats: list[Mapping[str, Any]] = list(src_frames)
        self._src_foam_loop_diag: Mapping[str, Any] | None = (
            dict(src_stats["foam_loop_diagnostics"])
            if isinstance(src_stats.get("foam_loop_diagnostics"), Mapping)
            else None
        )
        raw_stepping = src_manifest.get("stepping")
        if isinstance(raw_stepping, Mapping) and "realized_rain_events" in raw_stepping:
            r_events = raw_stepping["realized_rain_events"]
            if isinstance(r_events, bool) or not isinstance(r_events, int) or r_events < 0:
                raise OutputDirectoryUnsafeError(
                    f"Source manifest stepping.realized_rain_events must be a non-negative int, got {r_events!r}"
                )
            self._realized_rain_events = int(r_events)
        else:
            self._realized_rain_events = 0

        # Foam retention policy.
        if include_foam is not None and not isinstance(include_foam, bool):
            raise ConfigValidationError("include_foam must be a bool or None.")
        if include_foam is True and not src_foam_used:
            raise ConfigValidationError(
                "Cannot enable --foam during --relight-from because source bake has files.foam_used=false."
            )
        self._keep_foam: bool = src_foam_used if include_foam is None else bool(include_foam)

        # Depth override safety check.
        if "depth_m" in override_dict and float(override_dict["depth_m"]) != float(src_cfg.depth_m):
            if src_bathy_used:
                raise ConfigValidationError(
                    "Cannot override --depth when source bake used bathymetry (files.bathymetry_used=true)."
                )
            if self._keep_foam:
                raise ConfigValidationError(
                    "Cannot override --depth while retaining depth-dependent foam; "
                    "pass --no-foam to drop foam when changing planar depth."
                )

        # Merge allowed overrides onto source config.
        merged_cfg_dict = config_to_dict(src_cfg)
        for k, v in override_dict.items():
            merged_cfg_dict[k] = v
        merged_cfg_dict["foam"] = dict(merged_cfg_dict["foam"])
        merged_cfg_dict["foam"]["enabled"] = bool(self._keep_foam)
        self._config = config_from_dict(merged_cfg_dict)

        # Precision preservation policy.
        if self._src_bit_depth == "float16":
            self._warnings.append(
                "Source bake uses float16 precision; relighting float16 heights may introduce "
                "curvature noise compared to float32."
            )
        if self._config.bit_depth == "float16" and self._src_bit_depth == "float32":
            raise ConfigValidationError(
                "Refusing lossy float32 -> float16 precision narrowing during --relight-from; "
                "keep bit_depth='float32' to preserve exact copied height/foam pixels."
            )

        # Bathymetry preflight & SHA-256 verification.
        if src_bathy_used and self._bathymetry_path is None:
            raise ConfigValidationError(
                "--relight-from source bake used bathymetry (files.bathymetry_used=true); "
                "pass the matching --bathymetry <exr> path."
            )
        if not src_bathy_used and self._bathymetry_path is not None:
            raise ConfigValidationError(
                "Source bake did not use bathymetry; omit --bathymetry for --relight-from."
            )

        self._bathy_accel = None
        self._bathymetry_sha256: str | None = None
        if src_bathy_used and self._bathymetry_path is not None:
            src_bathy_sha = src_files.get("bathymetry_sha256")
            bathy_arr, self._bathymetry_sha256 = _snapshot_hash_and_load_bathymetry_exr(
                self._bathymetry_path,
                self._config.resolution,
                expected_sha256=src_bathy_sha,
                warn_list=self._warnings,
            )
            if src_bathy_sha is None:
                self._warnings.append(
                    "Source manifest has no bathymetry_sha256 (legacy v0.1.0 bake); "
                    "cannot verify bathymetry content identity."
                )
            self._bathy_accel = prepare_bathymetry(bathy_arr, self._config.mode)

        self._src_surf_used: bool = src_surf_used
        self._surface_height_arr: np.ndarray | None = None
        self._surface_height_min_m: float | None = None
        self._surface_height_max_m: float | None = None

        self._stepping = self._config.validate(
            uses_bathymetry=(self._bathy_accel is not None),
            uses_surface_height=src_surf_used,
        )
        self._resources = self._config.estimate_resources(
            uses_bathymetry=(self._bathy_accel is not None),
            uses_surface_height=src_surf_used,
        )
        _append_low_cap_warning(self._config, self._warnings)

        forbidden: list[Path] = []
        if not self._in_place:
            forbidden.append(src_canonical)
        if self._bathymetry_path is not None:
            forbidden.append(self._bathymetry_path)

        self._tx = OutputTransaction(
            self._out_dir,
            overwrite=self._overwrite,
            required_disk_bytes=self._resources.estimated_disk_bytes,
            forbidden_aliases=forbidden,
            manifest_validator=validate_existing_manifest,
        )
        self._src_lock_fh: BinaryIO | None = None
        self._src_manifest_stat: tuple[int, int, int, int] | None = None

        self._state: str = "NEW"
        self._stage_label: str = "Ready"
        self._cancel_requested: bool = False
        self._closed: bool = False
        self._tx_entered: bool = False
        self._start_time_s: float | None = None
        self._result_manifest: dict[str, Any] | None = None

        self._frame_offset: int = 0
        self._cur_height: np.ndarray | None = None
        self._cur_foam: np.ndarray | None = None
        self._cur_optics: Any = None
        self._optics: FrameOpticsStepper | None = None
        self._write_idx: int = 0

        self._height_min_m: float = math.inf
        self._height_max_m: float = -math.inf
        self._fully_wet: bool = True
        self._wet_area_fraction: float = 1.0
        self._frame_stats: list[dict[str, Any]] = []
        self._expected_exr_names: set[str] = derive_canonical_sequence_files(
            self._config.start_frame,
            self._config.num_frames,
            include_surface_height=src_surf_used,
            include_foam=self._keep_foam,
        )

        total_rays = (
            self._config.resolution
            * self._config.resolution
            * (self._config.rays_per_cell_axis ** 2)
        )
        chunks_per_ch = max(1, math.ceil(total_rays / _TIMED_SUBBATCH_MAX_RAYS))
        active_channels = 3 if self._config.dispersion else 1
        write_units = 4 if self._keep_foam else 3
        self._completed_units: int = 0
        self._total_units: int = (
            2
            + self._config.num_frames * (1 + active_channels * chunks_per_ch + write_units)
            + 2
        )

    @property
    def state(self) -> str:
        return self._state

    @property
    def stage_label(self) -> str:
        return self._stage_label

    @property
    def completed_units(self) -> int:
        return self._completed_units

    @property
    def total_units(self) -> int:
        return self._total_units

    @property
    def result_manifest(self) -> dict[str, Any] | None:
        return self._result_manifest

    @property
    def warnings(self) -> tuple[str, ...]:
        return tuple(self._warnings)

    def request_cancel(self) -> None:
        """Request cooperative cancellation before COMMIT."""
        self._cancel_requested = True

    def _tick_progress(self) -> None:
        self._completed_units += 1
        if self._completed_units >= self._total_units:
            self._total_units = self._completed_units + 1

    @staticmethod
    def _manifest_stat_sig(manifest_path: Path) -> tuple[int, int, int, int]:
        st = lstat_no_blocked_reparse(manifest_path)
        if st is None or not stat.S_ISREG(st.st_mode):
            raise OutputDirectoryUnsafeError(
                f"Relight source manifest is missing or not a regular file: {manifest_path}"
            )
        return (int(st.st_dev), int(st.st_ino), int(st.st_size), int(st.st_mtime_ns))

    def _revalidate_source_manifest(self) -> None:
        cur_id = dir_identity(self._src_dir)
        if cur_id != self._src_dir_id:
            raise OutputDirectoryUnsafeError(
                f"Relight source directory identity changed: {self._src_dir}"
            )
        manifest_path = self._src_dir / "manifest.json"
        sig_before = self._manifest_stat_sig(manifest_path)
        cur_manifest = read_and_validate_manifest_file(manifest_path)
        if str(cur_manifest["generation_id"]) != self._src_gen_id:
            raise OutputDirectoryUnsafeError(
                f"Relight source generation_id changed: expected {self._src_gen_id!r}, "
                f"got {cur_manifest['generation_id']!r}"
            )
        cur_canonical = json.dumps(
            cur_manifest,
            sort_keys=True,
            allow_nan=False,
            ensure_ascii=False,
        )
        if cur_canonical != self._src_manifest_canonical:
            raise OutputDirectoryUnsafeError(
                f"Relight source manifest contents changed during relight: {manifest_path}"
            )
        sig_after = self._manifest_stat_sig(manifest_path)
        if sig_after != sig_before:
            raise OutputDirectoryUnsafeError(
                f"Relight source manifest changed during validation: {manifest_path}"
            )
        self._src_manifest_stat = sig_after

    def _check_source_manifest_unchanged(self) -> None:
        """Cheap per-frame source change detection; falls back to full validation on stat change."""
        cur_id = dir_identity(self._src_dir)
        if cur_id != self._src_dir_id:
            raise OutputDirectoryUnsafeError(
                f"Relight source directory identity changed: {self._src_dir}"
            )
        manifest_path = self._src_dir / "manifest.json"
        cur_sig = self._manifest_stat_sig(manifest_path)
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
                frame_num,
                h_rms,
                self._cur_optics,
                foam_stats=foam_stats,
                include_soft_knee=(self._config.caustics_max_peak is not None),
            )
        )
        self._cur_height = None
        self._cur_foam = None
        self._cur_optics = None
        self._write_idx = 0
        self._frame_offset = frame_offset + 1
        if self._frame_offset >= self._config.num_frames:
            self._state = "FINALIZE"
            self._stage_label = "Finalizing relight manifest"
        else:
            self._state = "READ"
            self._stage_label = f"Reading frame {self._frame_offset + 1}/{self._config.num_frames}"

    def _abort_cancelled(self) -> None:
        self._state = "CANCELLED"
        self._stage_label = "Cancelled"
        self.close()

    def _abort_failed(self) -> None:
        self._state = "FAILED"
        self._stage_label = "Failed"
        self.close()

    def step_unit(self) -> bool:
        """Execute one bounded relight unit; returns True while active."""
        if self._state in ("COMPLETE", "CANCELLED", "FAILED"):
            return False
        if self._closed:
            raise RuntimeError("RelightSession is closed")

        if self._cancel_requested and self._state != "COMMIT":
            self._abort_cancelled()
            return False

        try:
            if self._state == "NEW":
                self._start_time_s = time.monotonic()
                self._stage_label = "Preparing relight"
                if not self._in_place:
                    src_lock_path = self._src_dir.parent / f".{self._src_dir.name}{LOCK_SUFFIX}"
                    fh = try_acquire_lock(src_lock_path)
                    if fh is None:
                        raise OutputDirectoryLockedError(
                            f"Relight source directory is locked by another writer: {self._src_dir}"
                        )
                    self._src_lock_fh = fh
                    self._revalidate_source_manifest()

                self._tx.__enter__()
                self._tx_entered = True
                if self._tx.warnings:
                    self._warnings.extend(self._tx.warnings)
                if self._in_place and (
                    self._tx.orig_target_kind != "OWNED"
                    or self._tx.prev_generation_id != self._src_gen_id
                ):
                    raise OutputDirectoryUnsafeError(
                        f"In-place relight source generation changed during lock acquisition: "
                        f"expected {self._src_gen_id!r}, got {self._tx.prev_generation_id!r}"
                    )
                self._state = "PREFLIGHT"
                self._tick_progress()
                return True

            if self._state == "PREFLIGHT":
                self._stage_label = "Verifying existing files"
                more = self._tx.step_preflight(max_files=VERIFY_FILES_PER_UNIT)
                if not more:
                    self._revalidate_source_manifest()
                    if self._src_surf_used:
                        surf_arr = _read_relight_exr_strict(
                            self._src_dir / SURFACE_HEIGHT_FILENAME,
                            expected_resolution=self._config.resolution,
                            expected_channels=1,
                            expected_channel_names=("Y",),
                            expected_gen_id=self._src_gen_id,
                            expected_kind="surface_height",
                            expected_frame=None,
                        )
                        self._surface_height_arr = surf_arr
                        self._surface_height_min_m = float(np.min(surf_arr))
                        self._surface_height_max_m = float(np.max(surf_arr))
                    self._frame_offset = 0
                    self._state = "READ"
                    self._stage_label = f"Reading frame 1/{self._config.num_frames}"
                self._tick_progress()
                return True

            if self._state == "READ":
                frame_num = self._config.start_frame + self._frame_offset
                self._check_source_manifest_unchanged()
                h_arr = _read_relight_exr_strict(
                    self._src_dir / (HEIGHT_PATTERN % frame_num),
                    expected_resolution=self._config.resolution,
                    expected_channels=1,
                    expected_channel_names=("Y",),
                    expected_gen_id=self._src_gen_id,
                    expected_kind="height",
                    expected_frame=frame_num,
                )
                foam_arr: np.ndarray | None = None
                if self._keep_foam:
                    foam_arr = _read_relight_exr_strict(
                        self._src_dir / (FOAM_PATTERN % frame_num),
                        expected_resolution=self._config.resolution,
                        expected_channels=3,
                        expected_channel_names=("R", "G", "B"),
                        expected_gen_id=self._src_gen_id,
                        expected_kind="foam",
                        expected_frame=frame_num,
                    )
                self._cur_height = h_arr
                self._cur_foam = foam_arr
                self._height_min_m = min(self._height_min_m, float(np.min(h_arr)))
                self._height_max_m = max(self._height_max_m, float(np.max(h_arr)))
                self._optics = FrameOpticsStepper(
                    h_arr,
                    self._config,
                    self._bathy_accel,
                    surface_height_m=self._surface_height_arr,
                )
                self._state = "OPTICS"
                self._stage_label = (
                    f"Tracing caustics {self._frame_offset + 1}/{self._config.num_frames}"
                )
                self._tick_progress()
                return True

            if self._state == "OPTICS":
                if self._optics is None:
                    raise RuntimeError("RelightSession optics stepper is not initialized.")
                more = self._optics.step_chunk(
                    max_dda_iters=MAX_DDA_ITERS_PER_UNIT,
                    max_elapsed_s=0.10,
                )
                if not more:
                    self._cur_optics = self._optics.finalize()
                    self._optics = None
                    self._fully_wet = bool(self._cur_optics.fully_wet)
                    self._wet_area_fraction = float(self._cur_optics.wet_area_fraction)
                    self._write_idx = 0
                    self._state = "WRITE"
                    self._stage_label = (
                        f"Writing frame {self._frame_offset + 1}/{self._config.num_frames}"
                    )
                self._tick_progress()
                return True

            if self._state == "WRITE":
                if self._cur_height is None or self._cur_optics is None:
                    raise RuntimeError("Relight WRITE entered without prepared height/optics buffers.")
                frame_num = self._config.start_frame + self._frame_offset
                stage_dir = self._tx.stage_dir
                gen_id = self._tx.generation_id
                base_attribs = {
                    "hoy:generator": GENERATOR_NAME,
                    "hoy:generation_id": gen_id,
                    "hoy:frame": int(frame_num),
                }
                if self._write_idx == 0:
                    write_exr(
                        stage_dir / (HEIGHT_PATTERN % frame_num),
                        self._cur_height,
                        bit_depth=self._config.bit_depth,
                        compression=self._config.compression,
                        extra_attribs=dict(base_attribs, **{"hoy:channel_kind": "height"}),
                    )
                    self._write_idx = 1
                elif self._write_idx == 1:
                    write_exr(
                        stage_dir / (NORMAL_PATTERN % frame_num),
                        self._cur_optics.normal_exr,
                        bit_depth=self._config.bit_depth,
                        compression=self._config.compression,
                        extra_attribs=dict(base_attribs, **{"hoy:channel_kind": "normal"}),
                    )
                    self._write_idx = 2
                elif self._write_idx == 2:
                    write_exr(
                        stage_dir / (CAUSTICS_PATTERN % frame_num),
                        self._cur_optics.caustics_rgb,
                        bit_depth=self._config.bit_depth,
                        compression=self._config.compression,
                        extra_attribs=dict(base_attribs, **{"hoy:channel_kind": "caustics"}),
                    )
                    if self._keep_foam:
                        self._write_idx = 3
                    else:
                        self._complete_frame(frame_num, self._frame_offset)
                else:
                    assert self._cur_foam is not None
                    write_exr(
                        stage_dir / (FOAM_PATTERN % frame_num),
                        self._cur_foam,
                        bit_depth=self._config.bit_depth,
                        compression=self._config.compression,
                        extra_attribs=dict(base_attribs, **{"hoy:channel_kind": "foam"}),
                    )
                    self._complete_frame(frame_num, self._frame_offset)
                self._tick_progress()
                return True

            if self._state == "FINALIZE":
                elapsed = 0.0 if self._start_time_s is None else max(0.0, time.monotonic() - self._start_time_s)
                self._revalidate_source_manifest()
                stage_dir = self._tx.stage_dir
                bathy_used = self._bathy_accel is not None
                surf_used = self._surface_height_arr is not None
                if surf_used and self._surface_height_arr is not None:
                    write_exr(
                        stage_dir / SURFACE_HEIGHT_FILENAME,
                        self._surface_height_arr,
                        bit_depth="float32",
                        compression=self._config.compression,
                        extra_attribs={
                            "hoy:generator": GENERATOR_NAME,
                            "hoy:generation_id": self._tx.generation_id,
                            "hoy:channel_kind": "surface_height",
                        },
                    )
                if self._keep_foam:
                    _append_all_zero_foam_warning(self._config, self._frame_stats, self._warnings)
                manifest = build_manifest(
                    generation_id=self._tx.generation_id,
                    generator_version=_get_generator_version(),
                    config=self._config,
                    stepping=self._stepping,
                    resources=self._resources,
                    realized_rain_events=self._realized_rain_events,
                    bake_elapsed_s=elapsed,
                    bathymetry_used=bathy_used,
                    bathymetry_min_depth_m=float(self._bathy_accel.min_depth_m) if bathy_used else None,
                    bathymetry_max_depth_m=float(self._bathy_accel.max_depth_m) if bathy_used else None,
                    bathymetry_sha256=self._bathymetry_sha256 if bathy_used else None,
                    surface_height_used=surf_used,
                    surface_height_min_m=self._surface_height_min_m if surf_used else None,
                    surface_height_max_m=self._surface_height_max_m if surf_used else None,
                    foam_used=self._keep_foam,
                    foam_loop_diagnostics=self._src_foam_loop_diag if self._keep_foam else None,
                    relight_source_generation_id=self._src_gen_id,
                    height_min_m=0.0 if not math.isfinite(self._height_min_m) else self._height_min_m,
                    height_max_m=0.0 if not math.isfinite(self._height_max_m) else self._height_max_m,
                    fully_wet=self._fully_wet,
                    wet_area_fraction=self._wet_area_fraction,
                    loop_diagnostics=self._loop_diagnostics,
                    frame_stats=self._frame_stats,
                )
                peak_warn = manifest["stats"].get("peak_warning")
                if peak_warn:
                    self._warnings.append(str(peak_warn))
                write_json_atomic(stage_dir / "manifest.json", manifest)
                marker_path = stage_dir / STAGE_MARKER_FILENAME
                if lstat_no_blocked_reparse(marker_path) is not None:
                    os.unlink(marker_path)
                self._result_manifest = manifest
                self._state = "COMMIT"
                self._stage_label = "Committing relight"
                self._tick_progress()
                return True

            if self._state == "COMMIT":
                prev_warn_count = len(self._tx.warnings)
                self._tx.commit(
                    self._expected_exr_names,
                    pre_swap_check=self._revalidate_source_manifest,
                )
                if len(self._tx.warnings) > prev_warn_count:
                    self._warnings.extend(self._tx.warnings[prev_warn_count:])
                self._state = "COMPLETE"
                self._stage_label = "Complete"
                self._completed_units = self._total_units
                self.close()
                return False

            raise ExrIOError(f"Unknown RelightSession state: {self._state!r}")

        except BakeCancelledError:
            self._abort_cancelled()
            return False
        except BaseException:
            self._abort_failed()
            raise

    def run_all(
        self,
        *,
        progress_cb: Callable[[int, int], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Run the relight session to completion, always calling close() in finally."""
        try:
            if cancel_check is not None and cancel_check():
                self.request_cancel()
            while self.step_unit():
                if cancel_check is not None and cancel_check():
                    self.request_cancel()
                if progress_cb is not None:
                    progress_cb(self.completed_units, self.total_units)
            if self._state == "CANCELLED":
                raise BakeCancelledError("Relight cancelled prior to commit.")
            if self._state != "COMPLETE" or self._result_manifest is None:
                raise ExrIOError(f"Relight ended in unexpected state: {self._state!r}")
            if progress_cb is not None:
                progress_cb(self.total_units, self.total_units)
            return self._result_manifest
        finally:
            self.close()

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
            self._cur_height = None
            self._cur_foam = None
            self._cur_optics = None
            self._optics = None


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
        src_dir,
        out_dir,
        sun_dir=sun_dir,
        overrides=overrides,
        overwrite=overwrite,
        allow_in_place=allow_in_place,
        bathymetry_path=bathymetry_path,
        include_foam=include_foam,
    )
    try:
        return session.run_all(progress_cb=progress_cb, cancel_check=cancel_check)
    finally:
        if warnings_out is not None:
            warnings_out.extend(session.warnings)
