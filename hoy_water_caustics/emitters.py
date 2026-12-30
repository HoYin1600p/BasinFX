"""Deterministic wave emitters: ambient spectrum, rain, jet, and moving wake."""

from __future__ import annotations

import math

import numpy as np

from ._spectrum import AmbientSpectrum
from .config import (
    MAX_RAIN_EVENTS,
    ConfigValidationError,
    ResolvedStepping,
    SimulationConfig,
)

__all__ = ["EmitterSchedule"]


def _wrap_signed(delta: float, domain: float) -> float:
    """Wrap scalar delta into (-domain/2, +domain/2]."""
    half = 0.5 * domain
    out = ((delta + half) % domain) - half
    if out <= -half:
        out += domain
    return out


def _wrap_signed_array(delta: np.ndarray, domain: float) -> np.ndarray:
    """Wrap array delta into (-domain/2, +domain/2]."""
    half = 0.5 * domain
    out = ((delta + half) % domain) - half
    return np.where(out <= -half, out + domain, out)


def _local_axis_indices(
    center: float,
    radius: float,
    axis_1d: np.ndarray,
    dx_m: float,
    domain: float,
    mode: str,
    *,
    is_y: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (grid_indices, signed_deltas) for 1D samples within radius of center."""
    r_grid = axis_1d.shape[0]
    half = 0.5 * domain
    if mode == "periodic":
        reach = min(r_grid, 2 * int(math.ceil(radius / dx_m)) + 3)
        if reach >= r_grid:
            idx = np.arange(r_grid, dtype=np.int64)
            delta = _wrap_signed_array(axis_1d - center, domain)
            return idx, delta
        if is_y:
            c_idx = int(round((half - center) / dx_m - 0.5))
        else:
            c_idx = int(round((center + half) / dx_m - 0.5))
        half_span = int(math.ceil(radius / dx_m)) + 1
        raw_idx = np.arange(c_idx - half_span, c_idx + half_span + 1, dtype=np.int64)
        idx = raw_idx % r_grid
        # Deduplicate only if wrapping overlaps (already prevented by reach >= r_grid).
        delta = _wrap_signed_array(axis_1d[idx] - center, domain)
        return idx, delta

    if is_y:
        c_pos = (half - center) / dx_m - 0.5
    else:
        c_pos = (center + half) / dx_m - 0.5
    half_span = radius / dx_m
    lo = max(0, int(math.floor(c_pos - half_span)) - 1)
    hi = min(r_grid - 1, int(math.ceil(c_pos + half_span)) + 1)
    if lo > hi:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    idx = np.arange(lo, hi + 1, dtype=np.int64)
    delta = axis_1d[idx] - center
    return idx, delta


class EmitterSchedule:
    """Immutable deterministic schedule built from 4 independent PCG64 streams."""

    def __init__(self, config: SimulationConfig, stepping: ResolvedStepping) -> None:
        self._config = config
        self._stepping = stepping
        self._mode = config.mode
        self._domain = float(config.domain_size_m)
        self._dx = float(stepping.dx_m)
        self._loop = bool(config.loop)
        self._cycle_substeps = int(stepping.cycle_substeps)
        self._warmup_substeps = int(stepping.warmup_substeps)
        self._dt_sub = float(stepping.dt_sub_s)
        self._t_clip = float(config.num_frames) * float(stepping.dt_frame_s)
        self._wave_speed = float(config.wave_speed_m_s)

        # Spawn 4 strictly independent PCG64 streams: (spectrum, rain, jet, wake).
        ss_spec, ss_rain, ss_jet, ss_wake = np.random.SeedSequence(int(config.seed)).spawn(4)
        rng_spec = np.random.Generator(np.random.PCG64(ss_spec))
        rng_rain = np.random.Generator(np.random.PCG64(ss_rain))
        _rng_jet = np.random.Generator(np.random.PCG64(ss_jet))
        _rng_wake = np.random.Generator(np.random.PCG64(ss_wake))
        del _rng_jet, _rng_wake

        self._spectrum = AmbientSpectrum(config, stepping, rng_spec)

        # Rain integer-substep scheduling with strict pre-allocation cap.
        rain = config.rain
        self._rain_enabled = bool(rain.enabled) and float(rain.rate_hz) > 0.0
        self._rain_radius = float(rain.radius_m)
        self._rain_amp = float(rain.amplitude_m)
        if self._rain_enabled:
            if self._loop:
                q_lo = 0
                q_hi = self._cycle_substeps
            else:
                q_lo = -self._warmup_substeps
                q_hi = self._cycle_substeps
            n_substeps = q_hi - q_lo
            t_sched = float(n_substeps) * self._dt_sub
            if n_substeps > 0 and t_sched > 0.0:
                realized = int(rng_rain.poisson(float(rain.rate_hz) * t_sched))
            else:
                realized = 0
            if realized > MAX_RAIN_EVENTS:
                raise ConfigValidationError(
                    f"Realized rain event count ({realized}) exceeds MAX_RAIN_EVENTS={MAX_RAIN_EVENTS}."
                )
            self._realized_rain_events = realized
            if realized > 0:
                q_arr = rng_rain.integers(q_lo, q_hi, size=realized, dtype=np.int64)
                half = 0.5 * self._domain
                x_arr = rng_rain.uniform(-half, half, size=realized).astype(np.float64)
                y_arr = rng_rain.uniform(-half, half, size=realized).astype(np.float64)
                order = np.argsort(q_arr, kind="stable")
                self._rain_q = q_arr[order]
                self._rain_x = x_arr[order]
                self._rain_y = y_arr[order]
            else:
                self._rain_q = np.empty(0, dtype=np.int64)
                self._rain_x = np.empty(0, dtype=np.float64)
                self._rain_y = np.empty(0, dtype=np.float64)
        else:
            self._realized_rain_events = 0
            self._rain_q = np.empty(0, dtype=np.int64)
            self._rain_x = np.empty(0, dtype=np.float64)
            self._rain_y = np.empty(0, dtype=np.float64)

        # Jet configuration (quantized to clip harmonic when looping).
        jet = config.jet
        self._jet_enabled = bool(jet.enabled) and float(jet.amplitude_m) > 0.0
        self._jet_x = float(jet.x_m)
        self._jet_y = float(jet.y_m)
        self._jet_radius = float(jet.radius_m)
        self._jet_amp = float(jet.amplitude_m)
        self._jet_phase = float(jet.phase_rad)
        if self._loop and self._t_clip > 0.0:
            k_harm = max(1, round(float(jet.freq_hz) * self._t_clip))
            self._jet_freq = float(k_harm) / self._t_clip
        else:
            self._jet_freq = float(jet.freq_hz)

        # Wake configuration.
        wake = config.wake
        self._wake_enabled = (
            bool(wake.enabled)
            and float(wake.amplitude_m) > 0.0
            and len(wake.waypoints) >= 2
        )
        self._wake_radius = float(wake.radius_m)
        self._wake_amp = float(wake.amplitude_m)
        self._wake_t = np.array([float(wp.time_norm) for wp in wake.waypoints], dtype=np.float64)
        self._wake_x = np.array([float(wp.x_m) for wp in wake.waypoints], dtype=np.float64)
        self._wake_y = np.array([float(wp.y_m) for wp in wake.waypoints], dtype=np.float64)

    @property
    def realized_rain_events(self) -> int:
        return self._realized_rain_events

    def ambient_foam_bounds(self) -> tuple[float, float, float]:
        """Return conservative triangle-inequality bounds (max_slope, max_concavity, max_vert_speed)."""
        spec = self._spectrum
        if not getattr(spec, "_enabled", False) or spec.num_modes == 0:
            return (0.0, 0.0, 0.0)
        abs_amp = np.abs(spec.amp)
        kx = spec.kx
        ky = spec.ky
        max_slope = float(np.sum(np.hypot(kx, ky) * abs_amp))
        max_concavity = float(np.sum((kx * kx + ky * ky) * abs_amp))
        max_vert_speed = float(np.sum(np.abs(spec.omega) * abs_amp))
        return (max_slope, max_concavity, max_vert_speed)

    def initial_pde_state(
        self,
        x_grid: np.ndarray,
        y_grid: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        return self._spectrum.initial_state(x_grid, y_grid)

    def evaluate_ambient(
        self,
        t_s: float,
        x_grid: np.ndarray,
        y_grid: np.ndarray,
        *,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        return self._spectrum.evaluate(t_s, x_grid, y_grid, out=out)

    def add_rain_impulses_inplace(
        self,
        substep_idx: int,
        v_out: np.ndarray,
        x_grid: np.ndarray,
        y_grid: np.ndarray,
    ) -> None:
        if not self._rain_enabled or self._rain_amp <= 0.0 or self._realized_rain_events == 0:
            return
        if self._loop:
            if self._cycle_substeps <= 0:
                return
            key = int(substep_idx) % self._cycle_substeps
        else:
            key = int(substep_idx)

        lo = int(np.searchsorted(self._rain_q, key, side="left"))
        hi = int(np.searchsorted(self._rain_q, key, side="right"))
        if lo >= hi:
            return

        x_1d = x_grid[0, :]
        y_1d = y_grid[:, 0]
        r_m = self._rain_radius
        amp = self._rain_amp
        n_cells = float(v_out.shape[0] * v_out.shape[1])
        global_offset = 0.0

        for idx in range(lo, hi):
            cx = float(self._rain_x[idx])
            cy = float(self._rain_y[idx])
            col_idx, dx_1d = _local_axis_indices(cx, r_m, x_1d, self._dx, self._domain, self._mode, is_y=False)
            row_idx, dy_1d = _local_axis_indices(cy, r_m, y_1d, self._dx, self._domain, self._mode, is_y=True)
            if col_idx.size == 0 or row_idx.size == 0:
                continue
            rad = np.hypot(dy_1d[:, None], dx_1d[None, :])
            mask = rad < r_m
            if not np.any(mask):
                continue
            arg = (math.pi / r_m) * rad
            k_loc = np.zeros_like(rad, dtype=np.float64)
            cos_arg = np.cos(arg[mask])
            k_loc[mask] = 0.5 * (1.0 + cos_arg) * cos_arg
            k_mean = float(np.sum(k_loc)) / n_cells
            v_out[np.ix_(row_idx, col_idx)] -= amp * k_loc
            global_offset += amp * k_mean

        if global_offset != 0.0:
            v_out += global_offset

    def _add_zero_mean_patch(
        self,
        a_out: np.ndarray,
        row_idx: np.ndarray,
        col_idx: np.ndarray,
        patch: np.ndarray,
        scale: float,
    ) -> None:
        mean_val = float(np.sum(patch)) / float(a_out.shape[0] * a_out.shape[1])
        a_out[np.ix_(row_idx, col_idx)] += scale * patch
        if mean_val != 0.0:
            a_out -= scale * mean_val

    def _local_disk_mask(
        self,
        cx: float,
        cy: float,
        r_m: float,
        x_1d: np.ndarray,
        y_1d: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        col_idx, dx_1d = _local_axis_indices(cx, r_m, x_1d, self._dx, self._domain, self._mode, is_y=False)
        row_idx, dy_1d = _local_axis_indices(cy, r_m, y_1d, self._dx, self._domain, self._mode, is_y=True)
        if col_idx.size == 0 or row_idx.size == 0:
            return None
        rad = np.hypot(dy_1d[:, None], dx_1d[None, :])
        mask = rad < r_m
        if not np.any(mask):
            return None
        return row_idx, col_idx, dx_1d, dy_1d, rad, mask

    def _eval_jet_inplace(
        self,
        t_mid: float,
        a_out: np.ndarray,
        x_1d: np.ndarray,
        y_1d: np.ndarray,
    ) -> None:
        drive = self._jet_amp * math.sin(2.0 * math.pi * self._jet_freq * t_mid + self._jet_phase)
        if drive == 0.0:
            return
        r_m = self._jet_radius
        hit = self._local_disk_mask(self._jet_x, self._jet_y, r_m, x_1d, y_1d)
        if hit is None:
            return
        row_idx, col_idx, _dx_1d, _dy_1d, rad, mask = hit
        bell = np.zeros_like(rad, dtype=np.float64)
        bell[mask] = 0.5 * (1.0 + np.cos((math.pi / r_m) * rad[mask]))
        self._add_zero_mean_patch(a_out, row_idx, col_idx, bell, drive)

    def _eval_wake_inplace(
        self,
        substep_idx: int,
        t_mid: float,
        a_out: np.ndarray,
        x_1d: np.ndarray,
        y_1d: np.ndarray,
    ) -> None:
        if not self._loop and substep_idx < 0:
            return
        if self._t_clip <= 0.0:
            return
        s = (t_mid / self._t_clip) % 1.0 if self._loop else (t_mid / self._t_clip)
        if not self._loop and (s < 0.0 or s > 1.0):
            return

        seg = int(np.searchsorted(self._wake_t, s, side="right")) - 1
        seg = max(0, min(seg, self._wake_t.shape[0] - 2))
        t0 = float(self._wake_t[seg])
        t1 = float(self._wake_t[seg + 1])
        dt_seg_norm = t1 - t0
        if dt_seg_norm <= 0.0:
            return
        alpha = max(0.0, min(1.0, (s - t0) / dt_seg_norm))

        x0 = float(self._wake_x[seg])
        y0 = float(self._wake_y[seg])
        seg_dx = float(self._wake_x[seg + 1]) - x0
        seg_dy = float(self._wake_y[seg + 1]) - y0
        if self._mode == "periodic":
            seg_dx = _wrap_signed(seg_dx, self._domain)
            seg_dy = _wrap_signed(seg_dy, self._domain)

        seg_len = math.hypot(seg_dx, seg_dy)
        dt_seg_s = dt_seg_norm * self._t_clip
        speed = seg_len / dt_seg_s
        if speed <= 1e-9 or seg_len <= 1e-12:
            return

        ux = seg_dx / seg_len
        uy = seg_dy / seg_len
        speed_factor = min(1.0, speed / self._wave_speed)
        scale = self._wake_amp * speed_factor

        wx = x0 + alpha * seg_dx
        wy = y0 + alpha * seg_dy
        if self._mode == "periodic":
            wx = _wrap_signed(wx, self._domain)
            wy = _wrap_signed(wy, self._domain)

        r_m = self._wake_radius
        hit = self._local_disk_mask(wx, wy, r_m, x_1d, y_1d)
        if hit is None:
            return
        row_idx, col_idx, dx_1d, dy_1d, rad, mask = hit
        proj = (dx_1d[None, :] * ux + dy_1d[:, None] * uy) / r_m
        dipole = np.zeros_like(rad, dtype=np.float64)
        dipole[mask] = proj[mask] * 0.5 * (1.0 + np.cos((math.pi / r_m) * rad[mask]))
        self._add_zero_mean_patch(a_out, row_idx, col_idx, dipole, scale)

    def eval_continuous_accel_inplace(
        self,
        substep_idx: int,
        a_out: np.ndarray,
        x_grid: np.ndarray,
        y_grid: np.ndarray,
    ) -> bool:
        """Write continuous emitter acceleration (jet + wake) into a_out.

        Returns True if any active continuous emitter was evaluated (a_out overwritten),
        or False if neither jet nor wake applies.
        """
        if not self._jet_enabled and not self._wake_enabled:
            return False
        a_out.fill(0.0)
        t_mid = (float(substep_idx) + 0.5) * self._dt_sub
        x_1d = x_grid[0, :]
        y_1d = y_grid[:, 0]
        if self._jet_enabled:
            self._eval_jet_inplace(t_mid, a_out, x_1d, y_1d)
        if self._wake_enabled:
            self._eval_wake_inplace(int(substep_idx), t_mid, a_out, x_1d, y_1d)
        return True
