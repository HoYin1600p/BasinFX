"""OpenImageIO FP32/HALF EXR I/O, strict JSON re-exports, and resumable BakeSession."""

from __future__ import annotations

import hashlib
import logging
import math
import os
import stat
import tempfile
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import OpenImageIO as oiio

from ._exr_session_common import (
    BaseSequenceSession,
    append_all_zero_foam_warning,
    append_low_cap_warning,
    estimate_optics_and_write_units,
    read_square_field_exr,
    write_exr_atomic,
    write_frame_channel_exr,
)
from ._manifest import (
    build_frame_stats_entry,
    derive_canonical_sequence_files,
    dumps_strict_json,
    loads_strict_json,
    read_and_validate_manifest_file,
    validate_existing_manifest,
    write_json_atomic,
)
from ._recovery import STAGE_MARKER_FILENAME, TX_JOURNAL_SUFFIX
from ._relight import RelightSession, relight_sequence_from_dir
from .caustics import FrameOpticsStepper, prepare_bathymetry
from .config import (
    MAX_SUBSTEPS_PER_UNIT,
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
)
from .foam import FoamAccumulator, FoamFrameResult
from .output_tx import OutputTransaction
from .solver import IncrementalWaveSimulator

_log = logging.getLogger(__name__)

__all__ = [
    "STAGE_MARKER_FILENAME",
    "TX_JOURNAL_SUFFIX",
    "BakeCancelledError",
    "BakeSession",
    "ExrIOError",
    "OutputDirectoryExistsError",
    "OutputDirectoryInUseError",
    "OutputDirectoryLockedError",
    "OutputDirectoryRecoveryError",
    "OutputDirectoryUnsafeError",
    "RelightSession",
    "StrictJsonError",
    "bake_sequence_to_dir",
    "derive_canonical_sequence_files",
    "dumps_strict_json",
    "load_bathymetry_exr",
    "load_surface_height_exr",
    "loads_strict_json",
    "read_and_validate_manifest_file",
    "read_exr",
    "relight_sequence_from_dir",
    "validate_existing_manifest",
    "write_exr",
    "write_json_atomic",
]


def _get_generator_version() -> str:
    try:
        from . import __version__

        return str(__version__)
    except (ImportError, AttributeError):
        return "0.2.0"


def write_exr(
    path: str | Path,
    array: np.ndarray,
    *,
    bit_depth: str = "float32",
    compression: str = "zips",
    extra_attribs: Mapping[str, str | int | float] | None = None,
) -> None:
    """Write a 1-channel (Y) or 3-channel (R,G,B) linear OpenEXR atomically."""
    write_exr_atomic(
        path,
        array,
        bit_depth=bit_depth,
        compression=compression,
        extra_attribs=extra_attribs,
    )


def read_exr(path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Read an OpenEXR image via OpenImageIO, returning (float32_array, meta_dict)."""
    src = Path(path)
    if not src.exists():
        raise ExrIOError(f"EXR file does not exist: {src}")

    inp = oiio.ImageInput.open(str(src))
    if inp is None:
        raise ExrIOError(f"Failed to open EXR {src}: {oiio.geterror() or 'ImageInput.open returned None'}")
    try:
        spec = inp.spec()
        data = inp.read_image(oiio.FLOAT)
        if data is None:
            raise ExrIOError(f"Failed to read EXR pixels from {src}: {inp.geterror() or oiio.geterror() or 'read_image returned None'}")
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
    return arr, meta


def _load_bathymetry_exr_internal(
    path: str | Path,
    expected_resolution: int,
    warn_list: list[str] | None = None,
    *,
    display_path: str | Path | None = None,
) -> np.ndarray:
    return read_square_field_exr(
        path,
        expected_resolution,
        field_label="Bathymetry",
        channel_desc="downward rest depth (meters)",
        warn_list=warn_list,
        display_path=display_path,
        reject_negative=True,
    )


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
            with tempfile.NamedTemporaryFile(prefix="hoy_bathy_", suffix=".exr", delete=False) as tmp_fh:
                tmp_path = Path(tmp_fh.name)
                while chunk := fh.read(1024 * 1024):
                    digest.update(chunk)
                    tmp_fh.write(chunk)
                    total_bytes += len(chunk)
            st_after = os.fstat(fh.fileno())
            if (st_after.st_size, st_after.st_mtime_ns, st_after.st_ino) != sig_open or total_bytes != st_open.st_size:
                raise ExrIOError(f"Bathymetry EXR file changed while reading snapshot: {src}")

        digest_hex = digest.hexdigest()
        if expected_sha256 is not None and digest_hex != expected_sha256:
            raise ConfigValidationError(
                f"Bathymetry SHA-256 mismatch: source manifest expects {expected_sha256}, got {digest_hex}."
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
                _log.debug("Failed to unlink bathymetry snapshot %s", tmp_path, exc_info=True)


def load_bathymetry_exr(path: str | Path, expected_resolution: int) -> np.ndarray:
    """Load and validate a positive-downward rest water depth EXR (D >= 0.0 m)."""
    return _load_bathymetry_exr_internal(path, expected_resolution, warn_list=None)


def _load_surface_height_exr_internal(
    path: str | Path,
    expected_resolution: int,
    warn_list: list[str] | None = None,
) -> np.ndarray:
    return read_square_field_exr(
        path,
        expected_resolution,
        field_label="Surface height",
        channel_desc="signed rest surface elevation offset (meters)",
        warn_list=warn_list,
    )


def load_surface_height_exr(path: str | Path, expected_resolution: int) -> np.ndarray:
    """Load and validate a signed rest surface elevation offset EXR (meters relative to z=0)."""
    return _load_surface_height_exr_internal(path, expected_resolution, warn_list=None)


def _phase_stage_label(phase: str, num_frames: int) -> str:
    if phase == "WARMUP":
        return "Warming up waves"
    if phase == "ALIGN":
        return "Aligning loop"
    return f"Simulating frame 1/{num_frames}"


def _estimate_bake_total_units(config: SimulationConfig, stepping: Any) -> int:
    has_forced = config.has_active_forced_emitters()
    warmup_est = (
        max(1, math.ceil(stepping.warmup_substeps / MAX_SUBSTEPS_PER_UNIT))
        if (has_forced and stepping.warmup_substeps > 0)
        else 0
    )
    align_est = (
        max(1, math.ceil(stepping.cycle_substeps / MAX_SUBSTEPS_PER_UNIT))
        if (has_forced and config.loop)
        else 0
    )
    sim_cap = MAX_SUBSTEPS_PER_UNIT // 2 if config.loop else MAX_SUBSTEPS_PER_UNIT
    sim_per_frame = max(1, math.ceil(stepping.effective_substeps / sim_cap)) if has_forced else 1
    optics_per_frame, write_per_frame = estimate_optics_and_write_units(
        config, include_foam=bool(config.foam.enabled)
    )
    needed_warm = max(8, math.ceil(5.0 / max(config.foam.decay_per_s * stepping.dt_frame_s, 1e-4)))
    foam_warm_est = (
        (min(4 * config.num_frames, needed_warm) if config.loop else needed_warm)
        if (config.foam.enabled and not has_forced)
        else 0
    )
    return 2 + warmup_est + align_est + foam_warm_est + config.num_frames * (sim_per_frame + optics_per_frame + write_per_frame) + 2


class BakeSession(BaseSequenceSession):
    """Resumable unit-stepped sequence baker over a transactional output directory."""

    _session_label: str = "BakeSession"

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
        self._surface_height_path = Path(surface_height_path) if surface_height_path is not None else None
        self._config_source_path = Path(config_source_path) if config_source_path is not None else None

        uses_bathy = self._bathymetry_path is not None
        uses_surf = self._surface_height_path is not None
        self._stepping = self._config.validate(uses_bathymetry=uses_bathy, uses_surface_height=uses_surf)
        self._resources = self._config.estimate_resources(uses_bathymetry=uses_bathy, uses_surface_height=uses_surf)

        self._warnings = []
        append_low_cap_warning(self._config, self._warnings)
        self._bathy_accel = None
        self._bathymetry_sha256 = None
        if self._bathymetry_path is not None:
            bathy_arr, self._bathymetry_sha256 = _snapshot_hash_and_load_bathymetry_exr(
                self._bathymetry_path, config.resolution, warn_list=self._warnings
            )
            self._bathy_accel = prepare_bathymetry(bathy_arr, config.mode)

        self._surface_height_arr = None
        self._surface_height_min_m = None
        self._surface_height_max_m = None
        if self._surface_height_path is not None:
            self._init_surface_height()

        forbidden = [p for p in (self._bathymetry_path, self._surface_height_path, self._config_source_path) if p is not None]
        self._tx = OutputTransaction(
            self._out_dir,
            overwrite=self._overwrite,
            required_disk_bytes=self._resources.estimated_disk_bytes,
            forbidden_aliases=forbidden,
            manifest_validator=validate_existing_manifest,
        )
        self._init_common_state()
        self._sim: IncrementalWaveSimulator | None = None
        self._foam: FoamAccumulator | None = (
            FoamAccumulator(self._config, self._stepping, bathy=self._bathy_accel, surface_height_m=self._surface_height_arr)
            if self._config.foam.enabled
            else None
        )
        self._cur_frame: Any = None
        self._cur_foam: FoamFrameResult | None = None
        self._loop_diagnostics = None
        self._expected_exr_names = derive_canonical_sequence_files(
            self._config.start_frame,
            self._config.num_frames,
            include_surface_height=(self._surface_height_arr is not None),
            include_foam=bool(self._config.foam.enabled),
        )
        self._total_units = _estimate_bake_total_units(self._config, self._stepping)

    def _init_surface_height(self) -> None:
        if self._surface_height_path is None:
            return
        surf_arr = _load_surface_height_exr_internal(
            self._surface_height_path, self._config.resolution, warn_list=self._warnings
        )
        self._surface_height_arr = surf_arr
        self._surface_height_min_m = float(np.min(surf_arr))
        self._surface_height_max_m = float(np.max(surf_arr))
        if self._config.mode == "periodic":
            seam_max = max(
                float(np.max(np.abs(surf_arr[0, :] - surf_arr[-1, :]))),
                float(np.max(np.abs(surf_arr[:, 0] - surf_arr[:, -1]))),
            )
            if seam_max > max(0.02, 2.0 * self._stepping.dx_m):
                self._warnings.append(
                    f"Non-planar surface_height EXR has periodic seam jump {seam_max:.4f} m; "
                    "consider mode='bounded' for non-periodic sloped or stepped water surfaces."
                )

    def _is_cancelled(self) -> bool:
        return self._cancel_requested

    def _abort(self, state: str, label: str) -> None:
        self._state = state
        self._stage_label = label
        self.close()

    def _complete_frame(self, frame_num: int, foam_stats: dict[str, float] | None = None) -> None:
        if self._cur_frame is None or self._cur_optics is None:
            raise RuntimeError("Current frame and optics results must be set before completing frame")
        h_rms = float(np.sqrt(np.mean(np.square(self._cur_frame.height_m.astype(np.float64)))))
        self._frame_stats.append(
            build_frame_stats_entry(
                frame_num, h_rms, self._cur_optics,
                foam_stats=foam_stats,
                include_soft_knee=(self._config.caustics_max_peak is not None),
            )
        )
        frame_offset = self._cur_frame.frame_offset
        self._cur_frame = self._cur_optics = self._cur_foam = None
        self._write_idx = 0
        if frame_offset == self._config.num_frames - 1:
            self._state, self._stage_label = "FINALIZE", "Finalizing manifest"
        else:
            self._state = "SIMULATE"
            self._stage_label = f"Simulating frame {frame_offset + 2}/{self._config.num_frames}"

    def _step_new(self) -> None:
        self._start_time_s = time.monotonic()
        self._stage_label = "Preparing output"
        self._tx.__enter__()
        self._tx_entered = True
        if self._tx.warnings:
            self._warnings.extend(self._tx.warnings)
        self._state = "PREFLIGHT"

    def _step_preflight(self) -> None:
        self._stage_label = "Verifying existing files"
        if self._tx.step_preflight(max_files=VERIFY_FILES_PER_UNIT):
            return
        cb = self._foam.observe_warmup_frame if self._foam is not None else None
        self._sim = IncrementalWaveSimulator(
            self._config,
            cancel_check=self._is_cancelled,
            align_frame_cb=cb if self._config.loop else None,
            warmup_frame_cb=cb if not self._config.loop else None,
        )
        if self._foam is not None and not self._config.has_active_forced_emitters():
            self._foam.prepare_ambient_warmup(self._sim.schedule, self._sim.x_grid, self._sim.y_grid, loop=self._config.loop)
            self._state, self._stage_label = "FOAM_WARMUP", "Warming up foam"
        else:
            self._state = self._sim.phase
            self._stage_label = _phase_stage_label(self._state, self._config.num_frames)

    def _step_sim(self) -> None:
        if self._sim is None:
            raise RuntimeError("Wave simulator must be initialized before stepping")
        frame = self._sim.step_unit(max_elapsed_s=0.08)
        if frame is None:
            sim_phase = self._sim.phase
            if sim_phase not in ("WARMUP", "ALIGN", "SIMULATE"):
                raise ExrIOError(
                    f"Wave simulator reached phase {sim_phase!r} before emitting frame "
                    f"{len(self._frame_stats) + 1}/{self._config.num_frames}"
                )
            self._state = sim_phase
            self._stage_label = (
                f"Simulating frame {len(self._frame_stats) + 1}/{self._config.num_frames}"
                if sim_phase == "SIMULATE"
                else _phase_stage_label(sim_phase, self._config.num_frames)
            )
            return

        self._cur_frame = frame
        h_arr = frame.height_m
        self._height_min_m = min(self._height_min_m, float(np.min(h_arr)))
        self._height_max_m = max(self._height_max_m, float(np.max(h_arr)))
        if frame.loop_diagnostics is not None:
            self._loop_diagnostics = frame.loop_diagnostics
            if frame.loop_diagnostics.warning:
                self._warnings.append(frame.loop_diagnostics.warning)
        self._cur_foam = self._foam.step_frame(h_arr) if self._foam is not None else None
        self._optics = FrameOpticsStepper(h_arr, self._config, self._bathy_accel, surface_height_m=self._surface_height_arr)
        self._state = "OPTICS"
        self._stage_label = f"Tracing caustics {frame.frame_offset + 1}/{self._config.num_frames}"

    def _step_write(self) -> None:
        if self._cur_frame is None or self._cur_optics is None:
            raise RuntimeError("Current frame and optics results must be available in WRITE state")
        frame_num = self._config.start_frame + self._cur_frame.frame_offset
        foam_rgb = self._cur_foam.foam_rgb if self._cur_foam is not None else None
        done = write_frame_channel_exr(
            self._tx.stage_dir, self._tx.generation_id, frame_num, self._config,
            self._write_idx, self._cur_frame.height_m, self._cur_optics, foam_rgb,
        )
        if not done:
            self._write_idx += 1
            return
        foam_stats = (
            {
                "crest_max": self._cur_foam.crest_max,
                "shore_max": self._cur_foam.shore_max,
                "splash_max": self._cur_foam.splash_max,
                "mean_foam": self._cur_foam.mean_foam,
            }
            if self._cur_foam is not None
            else None
        )
        self._complete_frame(frame_num, foam_stats=foam_stats)

    def _step_finalize(self) -> None:
        if self._sim is None:
            raise RuntimeError("Wave simulator must be initialized in FINALIZE state")
        foam_loop_diag = None
        if self._foam is not None:
            foam_loop_diag = self._foam.build_loop_diagnostics()
            if foam_loop_diag.get("warning"):
                self._warnings.append(str(foam_loop_diag["warning"]))
            append_all_zero_foam_warning(self._config, self._frame_stats, self._warnings)
        final_loop_diag = self._loop_diagnostics if self._loop_diagnostics is not None else self._sim.loop_diagnostics
        self._finalize_manifest_common(
            generator_version=_get_generator_version(),
            realized_rain_events=self._sim.realized_rain_events,
            foam_used=bool(self._config.foam.enabled),
            foam_loop_diagnostics=foam_loop_diag,
            loop_diagnostics=final_loop_diag,
            commit_label="Committing output",
        )

    def _step_foam_warmup(self) -> bool:
        if self._foam is None or self._sim is None:
            raise RuntimeError("Foam accumulator and wave simulator must be initialized in FOAM_WARMUP")
        more_warm, stepped = self._foam.step_ambient_warmup(max_elapsed_s=0.08)
        self._completed_units += max(1, int(stepped))
        self._total_units = max(self._total_units, self._completed_units + 1)
        if not more_warm:
            self._state = self._sim.phase
            self._stage_label = _phase_stage_label(self._state, self._config.num_frames)
        return True

    def _step_optics(self) -> None:
        if self._cur_frame is None:
            raise RuntimeError("Current frame must be initialized in OPTICS")
        self._step_optics_common(self._cur_frame.frame_offset + 1)

    def _step_commit(self) -> bool:
        self._commit_tx_common()
        self.close()
        return False

    def _dispatch_state(self) -> bool | None:
        handlers: dict[str, Callable[[], bool | None]] = {
            "NEW": self._step_new,
            "PREFLIGHT": self._step_preflight,
            "FOAM_WARMUP": self._step_foam_warmup,
            "WARMUP": self._step_sim,
            "ALIGN": self._step_sim,
            "SIMULATE": self._step_sim,
            "OPTICS": self._step_optics,
            "WRITE": self._step_write,
            "FINALIZE": self._step_finalize,
            "COMMIT": self._step_commit,
        }
        handler = handlers.get(self._state)
        if handler is None:
            raise ExrIOError(f"Unknown BakeSession state: {self._state!r}")
        return handler()

    def close(self) -> None:
        """Idempotently release locks and clean uncommitted stage."""
        if self._closed:
            return
        try:
            if self._tx_entered:
                self._tx.close()
        finally:
            self._closed = True
            self._cur_frame = self._cur_optics = self._cur_foam = None
            self._optics = self._foam = self._sim = None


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
        config, out_dir, overwrite=overwrite,
        bathymetry_path=bathymetry_path,
        surface_height_path=surface_height_path,
        config_source_path=config_source_path,
    )
    try:
        return session.run_all(progress_cb=progress_cb, cancel_check=cancel_check)
    finally:
        if warnings_out is not None:
            warnings_out.extend(session.warnings)
