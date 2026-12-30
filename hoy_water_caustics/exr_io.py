"""OpenImageIO FP32/HALF EXR I/O, strict JSON re-exports, and resumable BakeSession."""

from __future__ import annotations

import math
import os
import time
import uuid
import warnings
from pathlib import Path
from typing import Any, Callable, Mapping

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
    validate_existing_manifest,
    write_json_atomic,
)
from ._recovery import STAGE_MARKER_FILENAME, TX_JOURNAL_SUFFIX, lstat_no_blocked_reparse
from .caustics import _TIMED_SUBBATCH_MAX_RAYS, FrameOpticsStepper, prepare_bathymetry
from .config import (
    MAX_DDA_ITERS_PER_UNIT,
    MAX_RAYS_PER_CHUNK,
    MAX_SUBSTEPS_PER_UNIT,
    VALID_BIT_DEPTHS,
    VALID_COMPRESSIONS,
    VERIFY_FILES_PER_UNIT,
    BakeCancelledError,
    ExrIOError,
    OutputDirectoryExistsError,
    OutputDirectoryInUseError,
    OutputDirectoryLockedError,
    OutputDirectoryRecoveryError,
    OutputDirectoryUnsafeError,
    SimulationConfig,
    StrictJsonError,
)
from .output_tx import OutputTransaction
from .foam import FoamAccumulator, FoamFrameResult
from .solver import IncrementalWaveSimulator

FLOAT16_MAX: float = 65504.0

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
]


def _get_generator_version() -> str:
    try:
        from . import __version__

        return str(__version__)
    except Exception:
        return "0.1.0"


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
                pass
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
) -> np.ndarray:
    if isinstance(expected_resolution, bool) or not isinstance(expected_resolution, int) or expected_resolution <= 0:
        raise ExrIOError(f"expected_resolution must be a positive int, got {expected_resolution!r}")

    src = Path(path)
    if not src.exists():
        raise ExrIOError(f"Bathymetry EXR file does not exist: {src}")

    inp = oiio.ImageInput.open(str(src))
    if inp is None:
        err = oiio.geterror() or "ImageInput.open returned None"
        raise ExrIOError(f"Failed to open bathymetry EXR {src}: {err}")
    try:
        fmt_name = inp.format_name()
        if fmt_name != "openexr":
            raise ExrIOError(
                f"Bathymetry file {src} must be OpenEXR format, got {fmt_name!r}"
            )
        spec = inp.spec()
        width = int(spec.width)
        height = int(spec.height)
        nchannels = int(spec.nchannels)
        if width != expected_resolution or height != expected_resolution:
            raise ExrIOError(
                f"Bathymetry EXR {src} has dimensions {width}x{height}; "
                f"expected square {expected_resolution}x{expected_resolution}"
            )
        if nchannels not in (1, 3, 4):
            raise ExrIOError(
                f"Bathymetry EXR {src} has unsupported channel count {nchannels}; "
                "expected 1, 3, or 4 channels"
            )
        data = inp.read_image(oiio.FLOAT)
        if data is None:
            err = inp.geterror() or oiio.geterror() or "read_image returned None"
            raise ExrIOError(f"Failed to read bathymetry EXR pixels from {src}: {err}")
    finally:
        inp.close()

    arr = np.ascontiguousarray(data, dtype=np.float32)
    if arr.ndim == 2:
        depth = arr
    elif arr.ndim == 3 and arr.shape[2] == 1:
        depth = arr[:, :, 0]
    elif arr.ndim == 3 and arr.shape[2] in (3, 4):
        msg = (
            f"Bathymetry EXR {src} has {arr.shape[2]} channels; "
            "using channel 0 as downward rest depth (meters)"
        )
        warnings.warn(msg, UserWarning, stacklevel=3)
        if warn_list is not None:
            warn_list.append(msg)
        depth = arr[:, :, 0]
    else:
        raise ExrIOError(
            f"Bathymetry EXR {src} has unsupported array shape {arr.shape}; "
            "expected 1, 3, or 4 channels"
        )

    depth = np.ascontiguousarray(depth, dtype=np.float32)
    if not bool(np.all(np.isfinite(depth))):
        raise ExrIOError(f"Bathymetry EXR {src} contains NaN or Inf values")
    min_val = float(np.min(depth))
    if min_val < 0.0:
        raise ExrIOError(
            f"Bathymetry EXR {src} contains negative rest depth (min={min_val}); "
            "convention requires downward depth D >= 0.0 m"
        )
    return depth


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
        self._bathy_accel = None
        if self._bathymetry_path is not None:
            bathy_arr = _load_bathymetry_exr_internal(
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
        assert self._cur_frame is not None and self._cur_optics is not None
        h_rms = float(np.sqrt(np.mean(np.square(self._cur_frame.height_m.astype(np.float64)))))
        self._frame_stats.append(
            build_frame_stats_entry(frame_num, h_rms, self._cur_optics, foam_stats=foam_stats)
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
                assert self._foam is not None and self._sim is not None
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
                assert self._sim is not None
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
                assert self._optics is not None and self._cur_frame is not None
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
                    assert self._cur_foam is not None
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
