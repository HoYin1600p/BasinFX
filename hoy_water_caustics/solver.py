"""In-place 9-point damped wave PDE solver and bounded-unit loop simulator."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
import math
import time

import numpy as np

from .config import (
    MAX_SUBSTEPS_PER_UNIT,
    VALID_MODES,
    BakeCancelledError,
    ConfigValidationError,
    SimulationConfig,
    SolverNumericalError,
)
from .emitters import EmitterSchedule

__all__ = [
    "SIM_PHASES",
    "LoopDiagnostics",
    "SimulatedFrame",
    "WaveSolver",
    "IncrementalWaveSimulator",
    "laplacian_9pt",
    "simulate_height_frames",
]

SIM_PHASES: tuple[str, ...] = ("WARMUP", "ALIGN", "SIMULATE", "DONE")

_FORCED_REL_DIFF_THRESHOLD: float = 0.35
_FORCED_ABS_RMS_THRESHOLD: float = 1e-5
_FORCED_REL_DIFF_FLOOR: float = 1e-6


@dataclass(frozen=True)
class LoopDiagnostics:
    enabled: bool
    forced_state_rel_diff: float | None
    forced_state_abs_rms: float | None
    forced_converged: bool
    warning: str | None
    total_midpoint_rms_ratio: float | None
    seam_step_ratio: float | None


@dataclass(frozen=True)
class SimulatedFrame:
    frame_offset: int
    height_m: np.ndarray
    loop_diagnostics: LoopDiagnostics | None


def _build_grid(resolution: int, domain_size_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Build half-pixel-center (x_grid, y_grid) arrays of shape (R, R) in float64."""
    dx_m = float(domain_size_m) / float(resolution)
    half = 0.5 * float(domain_size_m)
    idx = np.arange(resolution, dtype=np.float64) + 0.5
    x_1d = -half + idx * dx_m
    y_1d = half - idx * dx_m
    x_grid = np.broadcast_to(x_1d[None, :], (resolution, resolution)).copy()
    y_grid = np.broadcast_to(y_1d[:, None], (resolution, resolution)).copy()
    return x_grid, y_grid


def laplacian_9pt(
    h: np.ndarray,
    dx_m: float,
    mode: str,
    pad_buf: np.ndarray | None = None,
    out_buf: np.ndarray | None = None,
) -> np.ndarray:
    """Compute the 9-point Mehrstellen Laplacian (0.5 axial, 0.25 diagonal, -3.0 center) / dx^2."""
    if mode not in VALID_MODES:
        raise ConfigValidationError(f"mode must be one of {VALID_MODES} (got {mode!r}).")
    if h.ndim != 2 or h.shape[0] != h.shape[1]:
        raise ConfigValidationError(f"h must be a square 2D array (got shape {h.shape}).")
    r = h.shape[0]
    if pad_buf is None:
        pad = np.empty((r + 2, r + 2), dtype=np.float64)
    else:
        pad = pad_buf
    if out_buf is None:
        out = np.empty((r, r), dtype=np.float64)
    else:
        out = out_buf

    pad[1:-1, 1:-1] = h
    if mode == "periodic":
        pad[0, 1:-1] = h[-1, :]
        pad[-1, 1:-1] = h[0, :]
        pad[1:-1, 0] = h[:, -1]
        pad[1:-1, -1] = h[:, 0]
        pad[0, 0] = h[-1, -1]
        pad[0, -1] = h[-1, 0]
        pad[-1, 0] = h[0, -1]
        pad[-1, -1] = h[0, 0]
    else:
        pad[0, 1:-1] = h[0, :]
        pad[-1, 1:-1] = h[-1, :]
        pad[1:-1, 0] = h[:, 0]
        pad[1:-1, -1] = h[:, -1]
        pad[0, 0] = h[0, 0]
        pad[0, -1] = h[0, -1]
        pad[-1, 0] = h[-1, 0]
        pad[-1, -1] = h[-1, -1]

    inv_dx2 = 1.0 / (float(dx_m) * float(dx_m))
    np.multiply(pad[1:-1, 1:-1], -3.0, out=out)
    out += 0.5 * (pad[0:-2, 1:-1] + pad[2:, 1:-1] + pad[1:-1, 0:-2] + pad[1:-1, 2:])
    out += 0.25 * (pad[0:-2, 0:-2] + pad[0:-2, 2:] + pad[2:, 0:-2] + pad[2:, 2:])
    out *= inv_dx2
    return out


class WaveSolver:
    """Symplectic semi-implicit velocity-damped 2D linear wave PDE solver."""

    def __init__(
        self,
        config: SimulationConfig,
        schedule: EmitterSchedule | None = None,
        *,
        zero_mean_projection: bool = True,
        include_initial_spectrum: bool = True,
        _shared_grid: tuple[np.ndarray, np.ndarray] | None = None,
        _initial_state: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        self._config = config
        self._stepping = config.validate()
        self._schedule = schedule if schedule is not None else EmitterSchedule(config, self._stepping)
        self._zero_mean_projection = bool(zero_mean_projection)
        self._include_initial_spectrum = bool(include_initial_spectrum)

        r = int(config.resolution)
        if _shared_grid is None:
            self._x_grid, self._y_grid = _build_grid(r, config.domain_size_m)
        else:
            self._x_grid, self._y_grid = _shared_grid

        if _initial_state is not None:
            self._h = _initial_state[0].copy()
            self._v = _initial_state[1].copy()
        elif self._include_initial_spectrum:
            self._h, self._v = self._schedule.initial_pde_state(self._x_grid, self._y_grid)
        else:
            self._h = np.zeros((r, r), dtype=np.float64)
            self._v = np.zeros((r, r), dtype=np.float64)

        self._pad_buf = np.empty((r + 2, r + 2), dtype=np.float64)
        self._lap_buf = np.empty((r, r), dtype=np.float64)
        self._accel_buf = np.empty((r, r), dtype=np.float64)

        dt_sub = float(self._stepping.dt_sub_s)
        self._dt_sub = dt_sub
        self._c_sq = float(config.wave_speed_m_s) ** 2
        self._d = math.exp(-float(config.damping_per_s) * dt_sub)
        self._dx = float(self._stepping.dx_m)
        self._mode = config.mode
        self._substeps_per_frame = int(self._stepping.effective_substeps)

    @property
    def height_m(self) -> np.ndarray:
        return self._h

    @property
    def velocity_m_s(self) -> np.ndarray:
        return self._v

    def clone(self) -> "WaveSolver":
        return WaveSolver(
            self._config,
            self._schedule,
            zero_mean_projection=self._zero_mean_projection,
            include_initial_spectrum=self._include_initial_spectrum,
            _shared_grid=(self._x_grid, self._y_grid),
            _initial_state=(self._h, self._v),
        )

    def _check_finite(self, substep_idx: int) -> None:
        if not (bool(np.all(np.isfinite(self._h))) and bool(np.all(np.isfinite(self._v)))):
            raise SolverNumericalError(
                f"Non-finite wave state detected at substep {substep_idx}."
            )

    def step_substep(self, substep_idx: int) -> None:
        laplacian_9pt(self._h, self._dx, self._mode, self._pad_buf, self._lap_buf)
        self._lap_buf *= self._c_sq
        has_accel = self._schedule.eval_continuous_accel_inplace(
            substep_idx, self._accel_buf, self._x_grid, self._y_grid
        )
        if has_accel:
            self._lap_buf += self._accel_buf
        self._lap_buf *= self._dt_sub

        self._v *= self._d
        self._v += self._lap_buf
        self._schedule.add_rain_impulses_inplace(substep_idx, self._v, self._x_grid, self._y_grid)

        np.multiply(self._v, self._dt_sub, out=self._lap_buf)
        self._h += self._lap_buf

        if self._zero_mean_projection:
            self._h -= float(np.mean(self._h))
            self._v -= float(np.mean(self._v))

        self._check_finite(substep_idx)

    def step_substeps(
        self,
        start_substep_idx: int,
        count: int,
        *,
        max_elapsed_s: float | None = None,
    ) -> int:
        """Advance up to ``count`` substeps starting at ``start_substep_idx``.

        When ``max_elapsed_s`` is provided, yields after the current substep once elapsed
        wall time reaches that budget (always executing at least 1 substep when ``count > 0``).
        Returns the actual number of substeps executed.
        """
        n = int(count)
        if n <= 0:
            return 0
        deadline = _resolve_deadline(max_elapsed_s)
        executed = 0
        base = int(start_substep_idx)
        for offset in range(n):
            self.step_substep(base + offset)
            executed += 1
            if deadline is not None and executed < n and time.perf_counter() >= deadline:
                break
        return executed

    def step_frame(self, frame_idx_from_zero: int) -> np.ndarray:
        start_q = int(frame_idx_from_zero) * self._substeps_per_frame
        self.step_substeps(start_q, self._substeps_per_frame)
        return self._h.astype(np.float32, copy=True)


def _resolve_deadline(max_elapsed_s: float | None) -> float | None:
    if max_elapsed_s is None:
        return None
    if (
        isinstance(max_elapsed_s, bool)
        or not isinstance(max_elapsed_s, (int, float))
        or not math.isfinite(float(max_elapsed_s))
        or float(max_elapsed_s) <= 0.0
    ):
        raise ConfigValidationError(
            f"max_elapsed_s must be finite and > 0 (got {max_elapsed_s!r})."
        )
    return time.perf_counter() + float(max_elapsed_s)


def _rms(arr: np.ndarray) -> float:
    return math.sqrt(float(np.mean(arr * arr, dtype=np.float64)))


class IncrementalWaveSimulator:
    """Bounded-unit wave simulator shared by simulate_height_frames() and BakeSession."""

    def __init__(
        self,
        config: SimulationConfig,
        *,
        cancel_check: Callable[[], bool] | None = None,
        align_frame_cb: Callable[[np.ndarray], None] | None = None,
        warmup_frame_cb: Callable[[np.ndarray], None] | None = None,
    ) -> None:
        self._config = config
        self._stepping = config.validate()
        self._cancel_check = cancel_check
        self._align_frame_cb = align_frame_cb
        self._warmup_frame_cb = warmup_frame_cb
        self._schedule = EmitterSchedule(config, self._stepping)
        self._loop = bool(config.loop)
        self._has_forced = config.has_active_forced_emitters()
        self._n_frames = int(config.num_frames)
        self._substeps_per_frame = int(self._stepping.effective_substeps)
        self._dt_frame = float(self._stepping.dt_frame_s)
        self._r = int(config.resolution)
        self._m_warm = int(self._stepping.warmup_substeps)
        self._m_cycle = int(self._stepping.cycle_substeps)

        self._x_grid, self._y_grid = _build_grid(self._r, config.domain_size_m)
        self._h_ambient = np.empty((self._r, self._r), dtype=np.float64)

        # Forced solvers always start at zero with include_initial_spectrum=False.
        self._solver_c1: WaveSolver | None = None
        self._solver_c2: WaveSolver | None = None
        if self._has_forced:
            self._solver_c1 = WaveSolver(
                config,
                self._schedule,
                zero_mean_projection=True,
                include_initial_spectrum=False,
                _shared_grid=(self._x_grid, self._y_grid),
            )

        self._completed_units = 0
        self._loop_diagnostics: LoopDiagnostics | None = None

        # Sub-batch cursors.
        self._warm_cursor = -self._m_warm
        self._align_cursor = 0
        self._frame_idx = 0
        self._frame_sub_cursor = 0

        # Streaming loop diagnostics accumulators (constant memory O(R^2)).
        self._e_diff = 0.0
        self._e_1 = 0.0
        self._e_2 = 0.0
        self._mid_rms_total: float | None = None
        self._mid_rms_b1: float | None = None
        self._mid_rms_b2: float | None = None
        self._h_first: np.ndarray | None = None
        self._h_prev: np.ndarray | None = None
        self._interior_step_rms: list[float] = []

        # Compute exact monotonic unit budget.
        self._per_solver_sim_cap = MAX_SUBSTEPS_PER_UNIT // 2 if self._loop else MAX_SUBSTEPS_PER_UNIT
        if self._has_forced:
            warm_units = math.ceil(self._m_warm / MAX_SUBSTEPS_PER_UNIT) if self._m_warm > 0 else 0
            align_units = (
                math.ceil(self._m_cycle / MAX_SUBSTEPS_PER_UNIT)
                if (self._loop and self._m_cycle > 0)
                else 0
            )
            sim_units_per_frame = max(1, math.ceil(self._substeps_per_frame / self._per_solver_sim_cap))
        else:
            warm_units = 0
            align_units = 0
            sim_units_per_frame = 1

        self._warm_units = warm_units
        self._align_units = align_units
        self._sim_units_per_frame = sim_units_per_frame
        self._total_units = warm_units + align_units + self._n_frames * sim_units_per_frame

        if self._has_forced and self._m_warm > 0:
            self._phase = "WARMUP"
        elif self._has_forced and self._loop and self._m_cycle > 0:
            self._solver_c2 = self._solver_c1.clone()  # type: ignore[union-attr]
            self._phase = "ALIGN"
        else:
            if self._has_forced and self._loop:
                self._solver_c2 = self._solver_c1.clone()  # type: ignore[union-attr]
            self._phase = "SIMULATE"

    @property
    def phase(self) -> str:
        return self._phase

    @property
    def completed_units(self) -> int:
        return self._completed_units

    @property
    def total_units(self) -> int:
        return self._total_units

    @property
    def realized_rain_events(self) -> int:
        return self._schedule.realized_rain_events

    @property
    def loop_diagnostics(self) -> LoopDiagnostics | None:
        return self._loop_diagnostics

    @property
    def schedule(self) -> EmitterSchedule:
        return self._schedule

    @property
    def x_grid(self) -> np.ndarray:
        return self._x_grid

    @property
    def y_grid(self) -> np.ndarray:
        return self._y_grid

    def _check_cancel(self) -> None:
        if self._cancel_check is not None and self._cancel_check():
            raise BakeCancelledError("Wave simulation cancelled.")

    def _build_final_diagnostics(self) -> LoopDiagnostics:
        if not self._loop:
            return LoopDiagnostics(
                enabled=False,
                forced_state_rel_diff=None,
                forced_state_abs_rms=None,
                forced_converged=True,
                warning=None,
                total_midpoint_rms_ratio=None,
                seam_step_ratio=None,
            )

        if not self._has_forced:
            rel_diff = 0.0
            abs_rms = 0.0
            converged = True
            warning = None
        else:
            denom_n = 2.0 * float(self._n_frames) * float(self._r * self._r)
            sqrt_n = math.sqrt(denom_n)
            abs_rms = math.sqrt(self._e_diff / denom_n)
            rel_denom = max(
                math.sqrt(self._e_1),
                math.sqrt(self._e_2),
                _FORCED_REL_DIFF_FLOOR * sqrt_n,
            )
            rel_diff = math.sqrt(self._e_diff) / rel_denom
            converged = (
                rel_diff <= _FORCED_REL_DIFF_THRESHOLD
                or abs_rms <= _FORCED_ABS_RMS_THRESHOLD
            )
            if converged:
                warning = None
            else:
                warning = (
                    f"Forced loop state did not fully converge "
                    f"(rel_diff={rel_diff:.4f} > {_FORCED_REL_DIFF_THRESHOLD}, "
                    f"abs_rms={abs_rms:.6g} > {_FORCED_ABS_RMS_THRESHOLD}); "
                    f"consider increasing warmup_frames or damping_per_s."
                )

        if (
            self._n_frames < 2
            or self._mid_rms_total is None
            or self._mid_rms_b1 is None
            or self._mid_rms_b2 is None
        ):
            mid_ratio: float | None = None
        else:
            mid_denom = 0.5 * (self._mid_rms_b1 + self._mid_rms_b2)
            mid_ratio = (self._mid_rms_total / mid_denom) if mid_denom > 1e-12 else None

        if (
            self._n_frames < 2
            or self._h_first is None
            or self._h_prev is None
            or not self._interior_step_rms
        ):
            seam_ratio: float | None = None
        else:
            median_step = float(np.median(np.asarray(self._interior_step_rms, dtype=np.float64)))
            if median_step > 1e-12:
                seam_diff = self._h_first.astype(np.float64) - self._h_prev.astype(np.float64)
                seam_ratio = _rms(seam_diff) / median_step
            else:
                seam_ratio = None

        return LoopDiagnostics(
            enabled=True,
            forced_state_rel_diff=rel_diff,
            forced_state_abs_rms=abs_rms,
            forced_converged=converged,
            warning=warning,
            total_midpoint_rms_ratio=mid_ratio,
            seam_step_ratio=seam_ratio,
        )

    def _finish_frame(self) -> SimulatedFrame:
        k = self._frame_idx
        t_frame = float(k + 1) * self._dt_frame
        self._schedule.evaluate_ambient(t_frame, self._x_grid, self._y_grid, out=self._h_ambient)

        if not self._has_forced:
            h_total_f64 = self._h_ambient
            h_total = h_total_f64.astype(np.float32, copy=True)
            if self._loop:
                if k == self._n_frames // 2:
                    r_val = _rms(h_total_f64)
                    self._mid_rms_total = r_val
                    self._mid_rms_b1 = r_val
                    self._mid_rms_b2 = r_val
                if self._n_frames >= 2:
                    if k == 0:
                        self._h_first = h_total.copy()
                    else:
                        step_diff = h_total.astype(np.float64) - self._h_prev.astype(np.float64)  # type: ignore[union-attr]
                        self._interior_step_rms.append(_rms(step_diff))
                    self._h_prev = h_total.copy()
        elif not self._loop:
            if self._solver_c1 is None:
                raise RuntimeError(
                    "Primary wave solver must be initialized when forced emitters are active"
                )
            h_total = (self._h_ambient + self._solver_c1.height_m).astype(np.float32, copy=True)
        else:
            if self._solver_c1 is None or self._solver_c2 is None:
                raise RuntimeError(
                    "Primary and secondary wave solvers must be initialized for looping forced emitters"
                )
            h_c1 = self._solver_c1.height_m
            v_c1 = self._solver_c1.velocity_m_s
            h_c2 = self._solver_c2.height_m
            v_c2 = self._solver_c2.velocity_m_s

            u = float(k) / float(self._n_frames)
            s = u * u * (3.0 - 2.0 * u)
            h_forced = (1.0 - s) * h_c2 + s * h_c1
            h_total_f64 = self._h_ambient + h_forced
            h_total = h_total_f64.astype(np.float32, copy=True)

            # Accumulate forced state energy norms over (h, v * dt_frame).
            dh = h_c1 - h_c2
            dv = (v_c1 - v_c2) * self._dt_frame
            v1_s = v_c1 * self._dt_frame
            v2_s = v_c2 * self._dt_frame
            self._e_diff += float(np.sum(dh * dh) + np.sum(dv * dv))
            self._e_1 += float(np.sum(h_c1 * h_c1) + np.sum(v1_s * v1_s))
            self._e_2 += float(np.sum(h_c2 * h_c2) + np.sum(v2_s * v2_s))

            if k == self._n_frames // 2:
                self._mid_rms_total = _rms(h_total_f64)
                self._mid_rms_b1 = _rms(self._h_ambient + h_c1)
                self._mid_rms_b2 = _rms(self._h_ambient + h_c2)

            if self._n_frames >= 2:
                if k == 0:
                    self._h_first = h_total.copy()
                else:
                    step_diff = h_total.astype(np.float64) - self._h_prev.astype(np.float64)  # type: ignore[union-attr]
                    self._interior_step_rms.append(_rms(step_diff))
                self._h_prev = h_total.copy()

        self._frame_idx += 1
        self._frame_sub_cursor = 0

        diag: LoopDiagnostics | None = None
        if self._frame_idx >= self._n_frames:
            diag = self._build_final_diagnostics()
            self._loop_diagnostics = diag
            self._phase = "DONE"
            self._h_first = None
            self._h_prev = None

        return SimulatedFrame(
            frame_offset=k,
            height_m=h_total,
            loop_diagnostics=diag,
        )

    def step_unit(self, *, max_elapsed_s: float | None = None) -> SimulatedFrame | None:
        """Advance at most MAX_SUBSTEPS_PER_UNIT (32) PDE substeps and return a frame when complete.

        When ``max_elapsed_s`` is provided, yields after the current substep once elapsed
        wall time reaches that budget while preserving resumable state (always executing
        at least 1 substep per call).
        """
        if self._phase == "DONE":
            return None
        self._check_cancel()
        deadline = _resolve_deadline(max_elapsed_s)

        if self._phase == "WARMUP":
            if self._solver_c1 is None:
                raise RuntimeError("Primary wave solver must be initialized in WARMUP phase")
            batch = min(MAX_SUBSTEPS_PER_UNIT, -self._warm_cursor)
            if self._warmup_frame_cb is None:
                executed = self._solver_c1.step_substeps(
                    self._warm_cursor, batch, max_elapsed_s=max_elapsed_s
                )
                self._warm_cursor += executed
            else:
                executed = 0
                spf = self._substeps_per_frame
                while executed < batch and self._warm_cursor < 0:
                    rem_in_frame = spf - (self._warm_cursor % spf)
                    step_n = min(batch - executed, rem_in_frame, -self._warm_cursor)
                    rem_budget = (
                        None if deadline is None else max(1e-4, deadline - time.perf_counter())
                    )
                    done_n = self._solver_c1.step_substeps(
                        self._warm_cursor, step_n, max_elapsed_s=rem_budget
                    )
                    self._warm_cursor += done_n
                    executed += done_n
                    if (self._warm_cursor % spf) == 0:
                        t_warm = float(self._warm_cursor // spf) * self._dt_frame
                        self._schedule.evaluate_ambient(
                            t_warm, self._x_grid, self._y_grid, out=self._h_ambient
                        )
                        self._warmup_frame_cb(self._h_ambient + self._solver_c1.height_m)
                    if deadline is not None and time.perf_counter() >= deadline:
                        break
            warm_done = self._m_warm + self._warm_cursor
            if self._warm_cursor >= 0:
                self._completed_units = self._warm_units
                if self._loop:
                    self._solver_c2 = self._solver_c1.clone()
                    self._phase = "ALIGN" if self._m_cycle > 0 else "SIMULATE"
                else:
                    self._phase = "SIMULATE"
            else:
                self._completed_units = min(self._warm_units, warm_done // MAX_SUBSTEPS_PER_UNIT)
            return None

        if self._phase == "ALIGN":
            if self._solver_c2 is None:
                raise RuntimeError("Secondary wave solver must be initialized in ALIGN phase")
            batch = min(MAX_SUBSTEPS_PER_UNIT, self._m_cycle - self._align_cursor)
            if self._align_frame_cb is None:
                executed = self._solver_c2.step_substeps(
                    self._align_cursor, batch, max_elapsed_s=max_elapsed_s
                )
                self._align_cursor += executed
            else:
                executed = 0
                spf = self._substeps_per_frame
                while executed < batch and self._align_cursor < self._m_cycle:
                    rem_in_frame = spf - (self._align_cursor % spf)
                    step_n = min(batch - executed, rem_in_frame)
                    rem_budget = (
                        None if deadline is None else max(1e-4, deadline - time.perf_counter())
                    )
                    done_n = self._solver_c2.step_substeps(
                        self._align_cursor, step_n, max_elapsed_s=rem_budget
                    )
                    self._align_cursor += done_n
                    executed += done_n
                    if (self._align_cursor % spf) == 0:
                        k_align = (self._align_cursor // spf) - 1
                        t_align = float(k_align + 1) * self._dt_frame
                        self._schedule.evaluate_ambient(
                            t_align, self._x_grid, self._y_grid, out=self._h_ambient
                        )
                        self._align_frame_cb(self._h_ambient + self._solver_c2.height_m)
                    if deadline is not None and time.perf_counter() >= deadline:
                        break
            if self._align_cursor >= self._m_cycle:
                self._completed_units = self._warm_units + self._align_units
                self._phase = "SIMULATE"
            else:
                self._completed_units = self._warm_units + min(
                    self._align_units, self._align_cursor // MAX_SUBSTEPS_PER_UNIT
                )
            return None

        # SIMULATE phase.
        if not self._has_forced:
            self._completed_units += 1
            return self._finish_frame()

        if self._solver_c1 is None:
            raise RuntimeError("Primary wave solver must be initialized in SIMULATE phase")
        batch = min(self._per_solver_sim_cap, self._substeps_per_frame - self._frame_sub_cursor)
        q_base_c1 = self._frame_idx * self._substeps_per_frame + self._frame_sub_cursor
        executed = 0
        if self._loop:
            if self._solver_c2 is None:
                raise RuntimeError("Secondary wave solver must be initialized for loop simulation")
            q_base_c2 = self._m_cycle + q_base_c1
            for offset in range(batch):
                self._solver_c1.step_substep(q_base_c1 + offset)
                self._solver_c2.step_substep(q_base_c2 + offset)
                executed += 1
                if deadline is not None and executed < batch and time.perf_counter() >= deadline:
                    break
        else:
            executed = self._solver_c1.step_substeps(
                q_base_c1, batch, max_elapsed_s=max_elapsed_s
            )

        self._frame_sub_cursor += executed
        sim_base = self._warm_units + self._align_units + self._frame_idx * self._sim_units_per_frame
        if self._frame_sub_cursor >= self._substeps_per_frame:
            self._completed_units = sim_base + self._sim_units_per_frame
            return self._finish_frame()
        self._completed_units = sim_base + min(
            self._sim_units_per_frame, self._frame_sub_cursor // self._per_solver_sim_cap
        )
        return None

    def iter_frames(self) -> Iterator[SimulatedFrame]:
        while self._phase != "DONE":
            frame = self.step_unit()
            if frame is not None:
                yield frame


def simulate_height_frames(
    config: SimulationConfig,
    *,
    cancel_check: Callable[[], bool] | None = None,
) -> Iterator[SimulatedFrame]:
    """Stream simulated height frames via IncrementalWaveSimulator."""
    sim = IncrementalWaveSimulator(config, cancel_check=cancel_check)
    yield from sim.iter_frames()
