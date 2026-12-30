"""Breaking-wave crest foam, shoreline/wall contact foam, and splash emitter masks."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Iterable

import numpy as np

from ._splat import bilinear_sample_2d, gaussian_blur_2d
from .caustics import BathymetryAcceleration, compute_normals_and_gradients, prepare_bathymetry
from .config import (
    ConfigValidationError,
    ExrIOError,
    ResolvedStepping,
    SimulationConfig,
    SolverNumericalError,
)
from .solver import laplacian_9pt

__all__ = [
    "FoamFrameResult",
    "FoamAccumulator",
    "compute_foam_sequence",
]

_WET_DEPTH_EPS: float = 1e-4
_MAX_ADVECT_CELLS: float = 4.0
_FOAM_DIFFUSIVITY_M2_S: float = 5e-4
_FOAM_INJECT_RATE_PER_S: float = 6.0
_SEAM_RATIO_WARN_THRESHOLD: float = 2.5
_SEAM_ABS_WARN_THRESHOLD: float = 0.02


@dataclass(frozen=True)
class FoamFrameResult:
    foam_rgb: np.ndarray
    crest_max: float
    shore_max: float
    splash_max: float
    mean_foam: float


class FoamAccumulator:
    """Streaming single-surface whitewater, shoreline contact, and splash mask generator.

    Output channels (linear float32 in [0.0, 1.0]):
      - R: crest_foam  (advected & diffused breaking-crest whitewater with exponential decay)
      - G: shore_foam  (shallow shoreline and bounded-wall contact foam modulated by agitation)
      - B: splash_mask (instantaneous breaking/impact emitter mask for spray particles)
    """

    def __init__(
        self,
        config: SimulationConfig,
        stepping: ResolvedStepping | None = None,
        *,
        bathy: BathymetryAcceleration | None = None,
        surface_height_m: np.ndarray | None = None,
    ) -> None:
        self._config = config
        validated = config.validate(
            uses_bathymetry=(bathy is not None),
            uses_surface_height=(surface_height_m is not None),
        )
        self._stepping = stepping if stepping is not None else validated
        self._foam_cfg = config.foam
        r = int(config.resolution)
        self._r = r
        self._mode = config.mode
        self._dx = float(self._stepping.dx_m)
        self._dt_frame = float(self._stepping.dt_frame_s)
        self._decay = math.exp(-float(self._foam_cfg.decay_per_s) * self._dt_frame)
        self._blur_sigma_px = min(
            2.0,
            math.sqrt(2.0 * _FOAM_DIFFUSIVITY_M2_S * self._dt_frame) / self._dx,
        )

        surf_f64: np.ndarray | None = None
        if surface_height_m is not None:
            s_arr = np.asarray(surface_height_m)
            if s_arr.ndim != 2 or s_arr.shape != (r, r):
                raise ConfigValidationError(
                    f"surface_height_m shape {s_arr.shape} does not match config.resolution={r}."
                )
            surf_f64 = np.asarray(s_arr, dtype=np.float64)
            if not bool(np.all(np.isfinite(surf_f64))):
                raise ExrIOError("surface_height_m contains NaN or Inf values.")

        if bathy is not None:
            if bathy.bathymetry_m.shape != (r, r):
                raise ConfigValidationError(
                    f"bathy shape {bathy.bathymetry_m.shape} does not match config.resolution={r}."
                )
            col_depth = bathy.bathymetry_m.astype(np.float64)
            if surf_f64 is not None:
                col_depth = col_depth + surf_f64
        else:
            col_depth = np.full((r, r), float(config.depth_m), dtype=np.float64)
            if surf_f64 is not None:
                col_depth = col_depth + surf_f64

        self._col_depth = col_depth
        self._wet_mask = col_depth > _WET_DEPTH_EPS

        # Precompute pixel-center grid coordinates for semi-Lagrangian advection.
        idx = np.arange(r, dtype=np.float64)
        self._gx_grid = np.broadcast_to(idx[None, :], (r, r)).copy()
        self._gy_grid = np.broadcast_to(idx[:, None], (r, r)).copy()

        # Precompute shallow shoreline / bounded-wall contact proximity in [0, 1].
        shore_d = float(self._foam_cfg.shore_depth_m)
        if shore_d > 0.0:
            depth_prox = np.clip(1.0 - np.maximum(0.0, self._col_depth) / shore_d, 0.0, 1.0)
            if self._mode == "bounded":
                dist_x = np.minimum(idx + 0.5, (float(r) - idx) - 0.5) * self._dx
                dist_y = np.minimum(idx + 0.5, (float(r) - idx) - 0.5) * self._dx
                wall_dist = np.minimum(dist_y[:, None], dist_x[None, :])
                wall_prox = np.clip(1.0 - wall_dist / shore_d, 0.0, 1.0)
                self._shore_prox = np.maximum(depth_prox, wall_prox)
            else:
                self._shore_prox = depth_prox
            self._shore_prox[~self._wet_mask] = 0.0
        else:
            self._shore_prox = np.zeros((r, r), dtype=np.float64)

        self._crest_foam = np.zeros((r, r), dtype=np.float64)
        self._crest_has_energy: bool = False
        self._cycle_had_injection: bool = False
        self._warmup_skipped_subthreshold: bool = False
        self._prev_height: np.ndarray | None = None
        self._pad_buf = np.empty((r + 2, r + 2), dtype=np.float64)
        self._lap_buf = np.empty((r, r), dtype=np.float64)
        self._slope_buf = np.empty((r, r), dtype=np.float64)
        self._tmp_buf = np.empty((r, r), dtype=np.float64)

        # Streaming loop diagnostics (constant O(R^2) memory).
        self._first_crest: np.ndarray | None = None
        self._prev_crest: np.ndarray | None = None
        self._interior_step_rms: list[float] = []

        # Incremental ambient warmup cursor state.
        self._warm_schedule: Any = None
        self._warm_x_grid: np.ndarray | None = None
        self._warm_y_grid: np.ndarray | None = None
        self._warm_buf: np.ndarray | None = None
        self._warm_step: int = 0
        self._warm_total: int = 0
        self._warm_loop: bool = bool(config.loop)

    def _step_internal(self, height_m: np.ndarray, *, build_output: bool) -> FoamFrameResult | None:
        h_arr = np.asarray(height_m, dtype=np.float64)
        if h_arr.shape != (self._r, self._r):
            raise ConfigValidationError(
                f"height_m shape {h_arr.shape} does not match resolution={self._r}."
            )
        # Reject invalid input BEFORE mutating accumulator state.
        if not bool(np.all(np.isfinite(h_arr))):
            raise SolverNumericalError("FoamAccumulator received non-finite height_m values.")

        _normal_signed, dh_dx, dh_dy = compute_normals_and_gradients(h_arr, self._dx, self._mode)
        np.multiply(dh_dx, dh_dx, out=self._slope_buf)
        np.multiply(dh_dy, dh_dy, out=self._tmp_buf)
        self._slope_buf += self._tmp_buf
        np.sqrt(self._slope_buf, out=self._slope_buf)
        slope_mag = self._slope_buf

        laplacian_9pt(h_arr, self._dx, self._mode, self._pad_buf, self._lap_buf)
        # Positive concavity marks wave crests (downward curvature).
        np.negative(self._lap_buf, out=self._lap_buf)
        np.maximum(self._lap_buf, 0.0, out=self._lap_buf)
        crest_concavity = self._lap_buf

        if self._prev_height is None:
            v_vert = np.zeros((self._r, self._r), dtype=np.float64)
        else:
            np.subtract(h_arr, self._prev_height, out=self._tmp_buf)
            np.abs(self._tmp_buf, out=self._tmp_buf)
            self._tmp_buf /= self._dt_frame
            v_vert = self._tmp_buf
        self._prev_height = h_arr.copy()

        steep_th = float(self._foam_cfg.steepness_threshold)
        curv_th = float(self._foam_cfg.curvature_threshold)
        splash_th = float(self._foam_cfg.splash_threshold)
        advect_s = float(self._foam_cfg.advect_strength)

        steep_norm = np.maximum(0.0, (slope_mag - steep_th) / max(steep_th, 1e-6))
        curv_norm = np.maximum(0.0, (crest_concavity - curv_th) / max(curv_th, 1e-6))

        # Framerate-invariant breaking-crest injection rate (1/s -> per-frame probability).
        inj_rate = _FOAM_INJECT_RATE_PER_S * (0.65 * steep_norm + 0.35 * curv_norm)
        crest_inj = 1.0 - np.exp(-inj_rate * self._dt_frame)
        crest_inj[~self._wet_mask] = 0.0

        inj_any = bool(np.any(crest_inj > 0.0))
        if inj_any:
            self._cycle_had_injection = True

        # Exact zero-state advection/blur fast-path: identical to advecting & blurring zeros.
        if not self._crest_has_energy and not inj_any:
            pass
        else:
            # Semi-Lagrangian advection down local slope (clamped to +/- 4 cells).
            if advect_s > 0.0:
                shift_x_cells = np.clip(
                    (-dh_dx * advect_s * self._dt_frame) / self._dx,
                    -_MAX_ADVECT_CELLS,
                    _MAX_ADVECT_CELLS,
                )
                shift_y_cells = np.clip(
                    (dh_dy * advect_s * self._dt_frame) / self._dx,
                    -_MAX_ADVECT_CELLS,
                    _MAX_ADVECT_CELLS,
                )
                src_gx = self._gx_grid - shift_x_cells
                src_gy = self._gy_grid - shift_y_cells
                advected = bilinear_sample_2d(
                    self._crest_foam,
                    src_gx.ravel(),
                    src_gy.ravel(),
                    self._mode,
                ).reshape((self._r, self._r))
            else:
                advected = self._crest_foam

            diffused = gaussian_blur_2d(advected, self._blur_sigma_px, self._mode)
            self._crest_foam = np.clip(self._decay * diffused + crest_inj, 0.0, 1.0)
            self._crest_foam[~self._wet_mask] = 0.0
            self._crest_has_energy = bool(np.any(self._crest_foam > 0.0))

        if not build_output:
            return None

        # Track crest loop-continuity metrics during emitted frame sequence.
        if self._config.loop and self._config.num_frames >= 2:
            cur_c = self._crest_foam.astype(np.float32, copy=True)
            if self._first_crest is None:
                self._first_crest = cur_c
            else:
                if self._prev_crest is None:
                    raise RuntimeError(
                        "Previous crest foam frame must be recorded before step RMS diff"
                    )
                diff = cur_c.astype(np.float64) - self._prev_crest.astype(np.float64)
                self._interior_step_rms.append(math.sqrt(float(np.mean(diff * diff))))
            self._prev_crest = cur_c

        # Shoreline & bounded-wall contact foam modulated by local wave agitation.
        slope_ratio = slope_mag / max(steep_th, 1e-6)
        agitation = np.clip(0.25 + 0.75 * np.clip(slope_ratio, 0.0, 1.0), 0.0, 1.0)
        motion_gate = np.clip((slope_mag + 0.05 * v_vert) / max(0.05 * steep_th, 1e-4), 0.0, 1.0)
        shore_foam = np.clip(self._shore_prox * agitation * motion_gate, 0.0, 1.0)
        shore_foam[~self._wet_mask] = 0.0

        # Instantaneous splash emitter mask combining steepness, crest concavity, and vertical speed.
        vel_norm = v_vert / max(float(self._config.wave_speed_m_s), 1e-4)
        splash_energy = (
            0.45 * (slope_mag / max(steep_th, 1e-6))
            + 0.35 * (crest_concavity / max(curv_th, 1e-6))
            + 0.55 * vel_norm
        )
        splash_mask = np.clip(
            (splash_energy - (1.0 + splash_th)) / max(splash_th, 0.25),
            0.0,
            1.0,
        )
        splash_mask[~self._wet_mask] = 0.0

        foam_rgb = np.empty((self._r, self._r, 3), dtype=np.float32)
        foam_rgb[..., 0] = self._crest_foam.astype(np.float32)
        foam_rgb[..., 1] = shore_foam.astype(np.float32)
        foam_rgb[..., 2] = splash_mask.astype(np.float32)

        return FoamFrameResult(
            foam_rgb=foam_rgb,
            crest_max=float(np.max(foam_rgb[..., 0])),
            shore_max=float(np.max(foam_rgb[..., 1])),
            splash_max=float(np.max(foam_rgb[..., 2])),
            mean_foam=float(np.mean(foam_rgb, dtype=np.float64)),
        )

    def build_loop_diagnostics(self) -> dict[str, Any]:
        """Return foam loop continuity diagnostics and any non-fatal seam warning."""
        if not self._config.loop or self._first_crest is None or self._prev_crest is None:
            return {
                "enabled": bool(self._config.loop),
                "seam_rms": None,
                "median_step_rms": None,
                "seam_ratio": None,
                "warning": None,
            }
        seam_diff = self._first_crest.astype(np.float64) - self._prev_crest.astype(np.float64)
        seam_rms = math.sqrt(float(np.mean(seam_diff * seam_diff)))
        median_step = (
            float(np.median(np.asarray(self._interior_step_rms, dtype=np.float64)))
            if self._interior_step_rms
            else 0.0
        )
        seam_ratio = (seam_rms / median_step) if median_step > 1e-12 else None
        warning = None
        if seam_rms > _SEAM_ABS_WARN_THRESHOLD and (
            seam_ratio is None or seam_ratio > _SEAM_RATIO_WARN_THRESHOLD
        ):
            ratio_txt = "inf" if seam_ratio is None else f"{seam_ratio:.2f}x"
            warning = (
                f"Foam crest loop seam jump (seam_rms={seam_rms:.4f}, "
                f"ratio={ratio_txt} median step); consider increasing decay_per_s "
                f"or num_frames for smoother loop wrapping."
            )
        return {
            "enabled": True,
            "seam_rms": seam_rms,
            "median_step_rms": median_step,
            "seam_ratio": seam_ratio,
            "warning": warning,
        }

    def observe_warmup_frame(self, height_m: np.ndarray) -> None:
        """Advance internal crest foam state during warmup/align without emitting output."""
        self._step_internal(height_m, build_output=False)

    @property
    def warm_step(self) -> int:
        return self._warm_step

    @property
    def warm_total(self) -> int:
        return self._warm_total

    def prepare_ambient_warmup(
        self,
        schedule: Any,
        x_grid: np.ndarray,
        y_grid: np.ndarray,
        *,
        loop: bool | None = None,
    ) -> int:
        """Initialize incremental ambient foam warmup cursor; returns total warmup frames."""
        use_loop = bool(self._config.loop) if loop is None else bool(loop)
        n = int(self._config.num_frames)
        self._cycle_had_injection = False
        self._warmup_skipped_subthreshold = False
        if n <= 0:
            self._warm_total = 0
            self._warm_step = 0
            self._warm_loop = use_loop
            return 0

        # Conservative analytical upper-bound skip for a fresh ambient-only accumulator.
        # Always seed _prev_height at the exact final warmup timestamp (T_clip or 0.0)
        # so frame-1 vertical speed, splash, and shore agitation match full warmup bit-for-bit.
        if (
            schedule is not None
            and hasattr(schedule, "ambient_foam_bounds")
            and not self._config.has_active_forced_emitters()
            and not self._crest_has_energy
            and self._prev_height is None
        ):
            max_slope, max_concavity, _max_v = schedule.ambient_foam_bounds()
            steep_th = float(self._foam_cfg.steepness_threshold)
            curv_th = float(self._foam_cfg.curvature_threshold)
            if max_slope < steep_th and max_concavity < curv_th:
                t_end = float(n) * self._dt_frame if use_loop else 0.0
                prev_buf = np.empty((self._r, self._r), dtype=np.float64)
                schedule.evaluate_ambient(t_end, x_grid, y_grid, out=prev_buf)
                self._prev_height = prev_buf
                self._warm_schedule = None
                self._warm_x_grid = None
                self._warm_y_grid = None
                self._warm_buf = None
                self._warm_step = 0
                self._warm_total = 0
                self._warm_loop = use_loop
                self._warmup_skipped_subthreshold = True
                return 0

        decay_rate_frame = float(self._foam_cfg.decay_per_s) * self._dt_frame
        needed = int(math.ceil(5.0 / max(decay_rate_frame, 1e-4)))
        warm_count = min(4 * n, max(8, needed)) if use_loop else max(8, needed)
        self._warm_schedule = schedule
        self._warm_x_grid = x_grid
        self._warm_y_grid = y_grid
        self._warm_buf = np.empty((self._r, self._r), dtype=np.float64)
        self._warm_step = 0
        self._warm_total = warm_count
        self._warm_loop = use_loop
        return warm_count

    def step_ambient_warmup(self, *, max_elapsed_s: float | None = 0.08) -> tuple[bool, int]:
        """Advance incremental ambient foam warmup; returns (more_remaining, frames_stepped)."""
        if self._warm_step >= self._warm_total or self._warm_schedule is None:
            self._warm_schedule = None
            self._warm_buf = None
            return False, 0
        if self._warm_x_grid is None or self._warm_y_grid is None or self._warm_buf is None:
            raise RuntimeError("Ambient foam warmup grids and buffer must be initialized")
        deadline = None if max_elapsed_s is None else (time.perf_counter() + float(max_elapsed_s))
        n = int(self._config.num_frames)
        stepped = 0
        while self._warm_step < self._warm_total:
            if self._warm_loop:
                k = (n - self._warm_total + self._warm_step) % n
                t_frame = float(k + 1) * self._dt_frame
            else:
                # Non-loop ambient warmup ends at t = 0.0 right before output frame 0 (t = dt_frame).
                t_frame = float(self._warm_step + 1 - self._warm_total) * self._dt_frame
            self._warm_schedule.evaluate_ambient(
                t_frame, self._warm_x_grid, self._warm_y_grid, out=self._warm_buf
            )
            self._step_internal(self._warm_buf, build_output=False)
            self._warm_step += 1
            stepped += 1
            # Periodic 1-cycle early exit: if a full cycle had zero crest injection and zero
            # crest energy, all subsequent cycles are identically zero; still seed _prev_height
            # at exact final warmup timestamp T_clip so frame-1 vertical speed matches full warmup.
            if (
                self._warm_loop
                and self._warm_step >= n
                and self._warm_step < self._warm_total
                and not self._cycle_had_injection
                and not self._crest_has_energy
            ):
                t_end = float(n) * self._dt_frame
                self._warm_schedule.evaluate_ambient(
                    t_end, self._warm_x_grid, self._warm_y_grid, out=self._warm_buf
                )
                self._prev_height = self._warm_buf.copy()
                self._warm_step = self._warm_total
                self._warm_schedule = None
                self._warm_buf = None
                return False, stepped
            if deadline is not None and self._warm_step < self._warm_total and time.perf_counter() >= deadline:
                return True, stepped
        self._warm_schedule = None
        self._warm_buf = None
        return False, stepped

    def warmup_ambient_loop(self, schedule: Any, x_grid: np.ndarray, y_grid: np.ndarray) -> None:
        """Warm up foam state across exact periodic ambient timestamps ending at frame N-1."""
        self.prepare_ambient_warmup(schedule, x_grid, y_grid, loop=True)
        while self.step_ambient_warmup(max_elapsed_s=None)[0]:
            pass

    def step_frame(self, height_m: np.ndarray) -> FoamFrameResult:
        """Advance one frame and return the packed linear RGB foam/splash mask."""
        res = self._step_internal(height_m, build_output=True)
        if res is None:
            raise RuntimeError("Expected foam frame result when build_output=True")
        return res


def compute_foam_sequence(
    heights: Iterable[np.ndarray],
    config: SimulationConfig,
    *,
    bathymetry_m: np.ndarray | None = None,
    surface_height_m: np.ndarray | None = None,
) -> list[FoamFrameResult]:
    """Compute foam/splash frames for an iterable of heightfields."""
    uses_bathy = bathymetry_m is not None
    stepping = config.validate(
        uses_bathymetry=uses_bathy,
        uses_surface_height=(surface_height_m is not None),
    )
    bathy = prepare_bathymetry(bathymetry_m, config.mode) if uses_bathy else None
    acc = FoamAccumulator(
        config,
        stepping,
        bathy=bathy,
        surface_height_m=surface_height_m,
    )
    return [acc.step_frame(h) for h in heights]
