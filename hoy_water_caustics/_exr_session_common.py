"""Shared OpenEXR helpers and base session machinery for BakeSession and RelightSession."""

from __future__ import annotations

import logging
import math
import os
import time
import uuid
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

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
    write_json_atomic,
)
from ._recovery import STAGE_MARKER_FILENAME, lstat_no_blocked_reparse
from .caustics import _TIMED_SUBBATCH_MAX_RAYS, FrameOpticsStepper
from .config import (
    CAUSTICS_MAX_PEAK_WARN_LOW,
    MAX_DDA_ITERS_PER_UNIT,
    VALID_BIT_DEPTHS,
    VALID_COMPRESSIONS,
    BakeCancelledError,
    ExrIOError,
    SimulationConfig,
)
from .output_tx import OutputTransaction

FLOAT16_MAX: float = 65504.0
_log = logging.getLogger(__name__)


def append_low_cap_warning(config: SimulationConfig, warn_list: list[str]) -> None:
    if config.caustics_max_peak is not None and float(config.caustics_max_peak) < CAUSTICS_MAX_PEAK_WARN_LOW:
        warn_list.append(
            f"caustics_max_peak={config.caustics_max_peak:.2f} is below {CAUSTICS_MAX_PEAK_WARN_LOW:.1f}; "
            "low soft-knee caps lift dark areas strongly or may leave residual energy below 1.0."
        )


def append_all_zero_foam_warning(
    config: SimulationConfig,
    frame_stats: Sequence[Mapping[str, Any]],
    warn_list: list[str],
) -> None:
    if frame_stats and all(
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


def normalize_exr_buffer(
    path: str | Path,
    array: np.ndarray,
    bit_depth: str,
    compression: str,
) -> tuple[np.ndarray, int, int, int, tuple[str, ...], Any]:
    """Validate EXR parameters/shape/finiteness and return contiguous float32 buffer."""
    if bit_depth not in VALID_BIT_DEPTHS:
        raise ExrIOError(f"Invalid EXR bit_depth {bit_depth!r}; expected one of {VALID_BIT_DEPTHS}")
    if compression not in VALID_COMPRESSIONS:
        raise ExrIOError(
            f"Invalid EXR compression {compression!r}; expected one of {VALID_COMPRESSIONS}"
        )

    arr = np.asarray(array)
    if arr.ndim == 2 or (arr.ndim == 3 and arr.shape[2] == 1):
        height, width = arr.shape[:2]
        nchannels, channel_names = 1, ("Y",)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        height, width, _ = arr.shape
        nchannels, channel_names = 3, ("R", "G", "B")
    else:
        raise ExrIOError(
            f"Unsupported EXR array shape {arr.shape}; expected (H,W), (H,W,1), or (H,W,3)"
        )
    if height <= 0 or width <= 0:
        raise ExrIOError(f"EXR dimensions must be positive, got ({height}, {width})")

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

    buf_to_write = buf.reshape((height, width, 1)) if buf.ndim == 2 else buf
    return buf_to_write, int(width), int(height), int(nchannels), channel_names, pixel_type


def build_exr_spec(
    width: int,
    height: int,
    nchannels: int,
    channel_names: tuple[str, ...],
    pixel_type: Any,
    compression: str,
    extra_attribs: Mapping[str, str | int | float] | None,
) -> Any:
    """Create and validate an OIIO ImageSpec with linear colorspace and extra attributes."""
    spec = oiio.ImageSpec(width, height, nchannels, pixel_type)
    spec.channelnames = channel_names
    spec.attribute("oiio:ColorSpace", "Linear")
    spec.attribute("compression", compression)
    if extra_attribs is None:
        return spec
    for key, value in extra_attribs.items():
        if not isinstance(key, str) or not key:
            raise ExrIOError(f"EXR attribute key must be a non-empty str, got {key!r}")
        if isinstance(value, bool):
            raise ExrIOError(
                f"EXR attribute {key!r} must be str, int, or finite float (not bool)"
            )
        if isinstance(value, float) and not math.isfinite(value):
            raise ExrIOError(f"EXR attribute {key!r} must be finite, got {value!r}")
        if not isinstance(value, (int, float, str)):
            raise ExrIOError(
                f"EXR attribute {key!r} has unsupported type {type(value).__name__}"
            )
        spec.attribute(key, value)
    return spec


def write_exr_atomic(
    path: str | Path,
    array: np.ndarray,
    *,
    bit_depth: str = "float32",
    compression: str = "zips",
    extra_attribs: Mapping[str, str | int | float] | None = None,
) -> None:
    """Write a 1-channel (Y) or 3-channel (R,G,B) linear OpenEXR atomically."""
    buf_to_write, width, height, nchannels, channel_names, pixel_type = normalize_exr_buffer(
        path, array, bit_depth, compression
    )
    spec = build_exr_spec(
        width, height, nchannels, channel_names, pixel_type, compression, extra_attribs
    )
    target = Path(path)
    tmp_path = target.parent / f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:12]}.tmp.exr"
    out = None
    try:
        out = oiio.ImageOutput.create(str(tmp_path))
        if out is None:
            raise ExrIOError(
                f"Failed to create OpenEXR writer for {tmp_path}: {oiio.geterror() or 'ImageOutput.create returned None'}"
            )
        for step_name, ok in (
            ("open", out.open(str(tmp_path), spec)),
            ("write_image", out.write_image(buf_to_write)),
            ("close", out.close()),
        ):
            if not ok:
                err = out.geterror() or oiio.geterror() or f"{step_name}() returned False"
                raise ExrIOError(f"Failed to {step_name} OpenEXR {tmp_path}: {err}")
        out = None
        os.replace(tmp_path, target)
    except BaseException:
        if out is not None:
            try:
                out.close()
            except Exception:  # noqa: BLE001
                _log.debug("Failed to close OpenEXR writer for %s during cleanup", tmp_path, exc_info=True)
        try:
            if tmp_path.exists():
                os.unlink(tmp_path)
        except OSError:
            _log.debug("Failed to unlink temp EXR %s during cleanup", tmp_path, exc_info=True)
        raise


def read_square_field_exr(
    path: str | Path,
    expected_resolution: int,
    *,
    field_label: str,
    channel_desc: str,
    warn_list: list[str] | None = None,
    display_path: str | Path | None = None,
    reject_negative: bool = False,
) -> np.ndarray:
    """Load and validate a square float32 OpenEXR scalar field (1, 3, or 4 channels)."""
    if isinstance(expected_resolution, bool) or not isinstance(expected_resolution, int) or expected_resolution <= 0:
        raise ExrIOError(f"expected_resolution must be a positive int, got {expected_resolution!r}")

    src = Path(path)
    label = Path(display_path) if display_path is not None else src
    if not src.exists():
        raise ExrIOError(f"{field_label} EXR file does not exist: {label}")

    inp = oiio.ImageInput.open(str(src))
    if inp is None:
        err = oiio.geterror() or "ImageInput.open returned None"
        raise ExrIOError(f"Failed to open {field_label.lower()} EXR {label}: {err}")
    try:
        fmt_name = inp.format_name()
        if fmt_name != "openexr":
            raise ExrIOError(
                f"{field_label} file {label} must be OpenEXR format, got {fmt_name!r}"
            )
        spec = inp.spec()
        width, height, nchannels = int(spec.width), int(spec.height), int(spec.nchannels)
        if width != expected_resolution or height != expected_resolution:
            raise ExrIOError(
                f"{field_label} EXR {label} has dimensions {width}x{height}; "
                f"expected square {expected_resolution}x{expected_resolution}"
            )
        if nchannels not in (1, 3, 4):
            raise ExrIOError(
                f"{field_label} EXR {label} has unsupported channel count {nchannels}; "
                "expected 1, 3, or 4 channels"
            )
        data = inp.read_image(oiio.FLOAT)
        if data is None:
            err = inp.geterror() or oiio.geterror() or "read_image returned None"
            raise ExrIOError(f"Failed to read {field_label.lower()} EXR pixels from {label}: {err}")
    finally:
        inp.close()

    arr = np.ascontiguousarray(data, dtype=np.float32)
    if arr.ndim == 2:
        field = arr
    elif arr.ndim == 3 and arr.shape[2] == 1:
        field = arr[:, :, 0]
    elif arr.ndim == 3 and arr.shape[2] in (3, 4):
        msg = f"{field_label} EXR {label} has {arr.shape[2]} channels; using channel 0 as {channel_desc}"
        warnings.warn(msg, UserWarning, stacklevel=4)
        if warn_list is not None:
            warn_list.append(msg)
        field = arr[:, :, 0]
    else:
        raise ExrIOError(
            f"{field_label} EXR {label} has unsupported array shape {arr.shape}; "
            "expected 1, 3, or 4 channels"
        )

    field = np.ascontiguousarray(field, dtype=np.float32)
    if not bool(np.all(np.isfinite(field))):
        raise ExrIOError(f"{field_label} EXR {label} contains NaN or Inf values")
    if reject_negative:
        min_val = float(np.min(field))
        if min_val < 0.0:
            raise ExrIOError(
                f"{field_label} EXR {label} contains negative rest depth (min={min_val}); "
                "convention requires downward depth D >= 0.0 m"
            )
    return field


def estimate_optics_and_write_units(config: SimulationConfig, include_foam: bool) -> tuple[int, int]:
    """Return (optics_units_per_frame, write_units_per_frame) for progress estimation."""
    total_rays = config.resolution * config.resolution * (config.rays_per_cell_axis ** 2)
    chunks_per_ch = max(1, math.ceil(total_rays / _TIMED_SUBBATCH_MAX_RAYS))
    active_channels = 3 if config.dispersion else 1
    return active_channels * chunks_per_ch, (4 if include_foam else 3)


def write_frame_channel_exr(
    stage_dir: Path,
    gen_id: str,
    frame_num: int,
    config: SimulationConfig,
    write_idx: int,
    height_arr: np.ndarray,
    optics_res: Any,
    foam_rgb: np.ndarray | None,
) -> bool:
    """Write one frame channel EXR by write_idx (0..3). Returns True when frame writing is done."""
    if write_idx == 0:
        out_p, arr, kind = stage_dir / (HEIGHT_PATTERN % frame_num), height_arr, "height"
    elif write_idx == 1:
        out_p, arr, kind = stage_dir / (NORMAL_PATTERN % frame_num), optics_res.normal_exr, "normal"
    elif write_idx == 2:
        out_p, arr, kind = stage_dir / (CAUSTICS_PATTERN % frame_num), optics_res.caustics_rgb, "caustics"
    else:
        if foam_rgb is None:
            raise RuntimeError("Foam buffer must be available when writing foam EXR")
        out_p, arr, kind = stage_dir / (FOAM_PATTERN % frame_num), foam_rgb, "foam"

    write_exr_atomic(
        out_p,
        arr,
        bit_depth=config.bit_depth,
        compression=config.compression,
        extra_attribs={
            "hoy:generator": GENERATOR_NAME,
            "hoy:generation_id": gen_id,
            "hoy:frame": int(frame_num),
            "hoy:channel_kind": kind,
        },
    )
    return write_idx >= (3 if foam_rgb is not None else 2)


class BaseSequenceSession:
    """Shared state, progress, OPTICS, manifest finalization, and run_all helpers."""

    _session_label: str = "Session"
    _STATE_METHODS: ClassVar[dict[str, str]] = {}
    _config: SimulationConfig
    _stepping: Any
    _resources: Any
    _warnings: list[str]
    _bathy_accel: Any
    _bathymetry_sha256: str | None
    _surface_height_arr: np.ndarray | None
    _surface_height_min_m: float | None
    _surface_height_max_m: float | None
    _tx: OutputTransaction
    _state: str
    _stage_label: str
    _cancel_requested: bool
    _closed: bool
    _tx_entered: bool
    _start_time_s: float | None
    _result_manifest: dict[str, Any] | None
    _optics: FrameOpticsStepper | None
    _cur_optics: Any
    _write_idx: int
    _loop_diagnostics: Any
    _height_min_m: float
    _height_max_m: float
    _fully_wet: bool
    _wet_area_fraction: float
    _frame_stats: list[dict[str, Any]]
    _expected_exr_names: set[str]
    _completed_units: int
    _total_units: int

    def _init_common_state(self) -> None:
        self._state = "NEW"
        self._stage_label = "Ready"
        self._cancel_requested = False
        self._closed = False
        self._tx_entered = False
        self._start_time_s = None
        self._result_manifest = None
        self._optics = None
        self._cur_optics = None
        self._write_idx = 0
        self._height_min_m = math.inf
        self._height_max_m = -math.inf
        self._fully_wet = True
        self._wet_area_fraction = 1.0
        self._frame_stats = []
        self._completed_units = 0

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

    def _step_optics_common(self, frame_idx_1based: int) -> None:
        if self._optics is None:
            raise RuntimeError(f"{self._session_label} optics stepper is not initialized.")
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
            self._stage_label = f"Writing frame {frame_idx_1based}/{self._config.num_frames}"

    def _finalize_manifest_common(
        self,
        *,
        generator_version: str,
        realized_rain_events: int,
        foam_used: bool,
        foam_loop_diagnostics: Mapping[str, Any] | None,
        loop_diagnostics: Any,
        commit_label: str,
        relight_source_generation_id: str | None = None,
    ) -> None:
        elapsed = 0.0 if self._start_time_s is None else max(0.0, time.monotonic() - self._start_time_s)
        stage_dir = self._tx.stage_dir
        bathy_used = self._bathy_accel is not None
        surf_used = self._surface_height_arr is not None
        if surf_used and self._surface_height_arr is not None:
            write_exr_atomic(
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
        manifest = build_manifest(
            generation_id=self._tx.generation_id,
            generator_version=generator_version,
            config=self._config,
            stepping=self._stepping,
            resources=self._resources,
            realized_rain_events=realized_rain_events,
            bake_elapsed_s=elapsed,
            bathymetry_used=bathy_used,
            bathymetry_min_depth_m=float(self._bathy_accel.min_depth_m) if bathy_used else None,
            bathymetry_max_depth_m=float(self._bathy_accel.max_depth_m) if bathy_used else None,
            bathymetry_sha256=self._bathymetry_sha256 if bathy_used else None,
            surface_height_used=surf_used,
            surface_height_min_m=self._surface_height_min_m if surf_used else None,
            surface_height_max_m=self._surface_height_max_m if surf_used else None,
            foam_used=foam_used,
            foam_loop_diagnostics=foam_loop_diagnostics,
            relight_source_generation_id=relight_source_generation_id,
            height_min_m=0.0 if not math.isfinite(self._height_min_m) else self._height_min_m,
            height_max_m=0.0 if not math.isfinite(self._height_max_m) else self._height_max_m,
            fully_wet=self._fully_wet,
            wet_area_fraction=self._wet_area_fraction,
            loop_diagnostics=loop_diagnostics,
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
        self._stage_label = commit_label

    def _commit_tx_common(self, *, pre_swap_check: Callable[[], None] | None = None) -> None:
        prev_warn_count = len(self._tx.warnings)
        if pre_swap_check is None:
            self._tx.commit(self._expected_exr_names)
        else:
            self._tx.commit(self._expected_exr_names, pre_swap_check=pre_swap_check)
        if len(self._tx.warnings) > prev_warn_count:
            self._warnings.extend(self._tx.warnings[prev_warn_count:])
        self._state = "COMPLETE"
        self._stage_label = "Complete"
        self._completed_units = self._total_units

    def _init_tx_and_expected(
        self,
        out_dir: Path,
        overwrite: bool,
        forbidden: list[Path],
        *,
        include_surface_height: bool,
        include_foam: bool,
        manifest_validator: Callable[[Path], Any],
    ) -> None:
        self._tx = OutputTransaction(
            out_dir,
            overwrite=overwrite,
            required_disk_bytes=self._resources.estimated_disk_bytes,
            forbidden_aliases=forbidden,
            manifest_validator=manifest_validator,
        )
        self._init_common_state()
        self._expected_exr_names = derive_canonical_sequence_files(
            self._config.start_frame,
            self._config.num_frames,
            include_surface_height=include_surface_height,
            include_foam=include_foam,
        )

    def _record_frame_stats(
        self,
        frame_num: int,
        height_arr: np.ndarray,
        *,
        foam_stats: dict[str, float] | None = None,
    ) -> None:
        if self._cur_optics is None:
            raise RuntimeError(f"{self._session_label} optics output missing when recording frame stats.")
        h_rms = float(np.sqrt(np.mean(np.square(height_arr.astype(np.float64)))))
        self._frame_stats.append(
            build_frame_stats_entry(
                frame_num, h_rms, self._cur_optics,
                foam_stats=foam_stats,
                include_soft_knee=(self._config.caustics_max_peak is not None),
            )
        )

    def _run_with_warnings(
        self,
        *,
        progress_cb: Callable[[int, int], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
        warnings_out: list[str] | None = None,
    ) -> dict[str, Any]:
        try:
            return self.run_all(progress_cb=progress_cb, cancel_check=cancel_check)
        finally:
            if warnings_out is not None:
                warnings_out.extend(self.warnings)

    def _close_tx_common(self) -> None:
        if self._tx_entered:
            self._tx.close()

    def _pre_swap_check_hook(self) -> Callable[[], None] | None:
        return None

    def _on_close_cleanup(self) -> None:
        return None

    def _step_commit(self) -> bool:
        self._commit_tx_common(pre_swap_check=self._pre_swap_check_hook())
        self.close()
        return False

    def _dispatch_state(self) -> bool | None:
        method_name = self._STATE_METHODS.get(self._state)
        if method_name is None:
            raise ExrIOError(f"Unknown {self._session_label} state: {self._state!r}")
        return getattr(self, method_name)()

    def step_unit(self) -> bool:
        """Execute one bounded unit of work; returns True while active."""
        if self._state in ("COMPLETE", "CANCELLED", "FAILED"):
            return False
        if self._closed:
            raise RuntimeError(f"{self._session_label} is closed")
        if self._cancel_requested and self._state != "COMMIT":
            self._state, self._stage_label = "CANCELLED", "Cancelled"
            self.close()
            return False
        try:
            outcome = self._dispatch_state()
            if outcome is False:
                return False
            if outcome is None:
                self._tick_progress()
            return True
        except BakeCancelledError:
            self._state, self._stage_label = "CANCELLED", "Cancelled"
            self.close()
            return False
        except BaseException:
            self._state, self._stage_label = "FAILED", "Failed"
            self.close()
            raise

    def close(self) -> None:
        """Idempotently release locks and clean uncommitted stage."""
        if self._closed:
            return
        try:
            self._close_tx_common()
        finally:
            try:
                self._on_close_cleanup()
            finally:
                self._closed = True

    def run_all(
        self,
        *,
        progress_cb: Callable[[int, int], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Run the session to completion, always calling close() in finally."""
        verb = "Relight" if self._session_label == "RelightSession" else "Bake"
        try:
            if cancel_check is not None and cancel_check():
                self.request_cancel()
            while self.step_unit():
                if cancel_check is not None and cancel_check():
                    self.request_cancel()
                if progress_cb is not None:
                    progress_cb(self.completed_units, self.total_units)
            if self._state == "CANCELLED":
                raise BakeCancelledError(f"{verb} cancelled prior to commit.")
            if self._state != "COMPLETE" or self._result_manifest is None:
                raise ExrIOError(f"{verb} ended in unexpected state: {self._state!r}")
            if progress_cb is not None:
                progress_cb(self.total_units, self.total_units)
            return self._result_manifest
        finally:
            self.close()
