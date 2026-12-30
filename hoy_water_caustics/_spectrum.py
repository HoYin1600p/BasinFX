"""Analytic ambient wave spectrum generation and separable evaluation."""

from __future__ import annotations

import math

import numpy as np

from .config import ConfigValidationError, ResolvedStepping, SimulationConfig

__all__ = ["AmbientSpectrum"]


def _enumerate_wavevectors(max_wavenumber: int, mode: str) -> np.ndarray:
    """Return canonical sorted integer wavevectors of shape (M, 2)."""
    vecs: list[tuple[int, int, int]] = []
    k_sq = max_wavenumber * max_wavenumber
    if mode == "periodic":
        for nx in range(-max_wavenumber, max_wavenumber + 1):
            max_ny = math.isqrt(k_sq - nx * nx)
            for ny in range(-max_ny, max_ny + 1):
                if nx == 0 and ny == 0:
                    continue
                vecs.append((nx * nx + ny * ny, nx, ny))
    else:
        for nx in range(0, max_wavenumber + 1):
            max_ny = math.isqrt(k_sq - nx * nx)
            for ny in range(0, max_ny + 1):
                if nx == 0 and ny == 0:
                    continue
                vecs.append((nx * nx + ny * ny, nx, ny))
    vecs.sort()
    return np.array([(nx, ny) for _, nx, ny in vecs], dtype=np.int64)


class AmbientSpectrum:
    """RMS-normalized analytic ambient wave modes on periodic or Neumann domains."""

    def __init__(
        self,
        config: SimulationConfig,
        stepping: ResolvedStepping,
        rng: np.random.Generator,
    ) -> None:
        self._mode = config.mode
        self._domain = float(config.domain_size_m)
        self._loop = bool(config.loop)
        self._t_clip = float(config.num_frames) * float(stepping.dt_frame_s)
        self._enabled = bool(config.initial_spectrum.enabled) and float(config.initial_spectrum.amplitude_m) > 0.0

        if not self._enabled:
            empty = np.empty(0, dtype=np.float64)
            self.nx = np.empty(0, dtype=np.int64)
            self.ny = np.empty(0, dtype=np.int64)
            self.kx = empty
            self.ky = empty
            self.omega = empty
            self.amp = empty
            self.phase = empty
            return

        resolved_k = config.initial_spectrum.resolved_max_wavenumber(config.resolution)
        candidates = _enumerate_wavevectors(resolved_k, self._mode)
        num_modes = int(config.initial_spectrum.num_modes)
        if num_modes > len(candidates):
            raise ConfigValidationError(
                f"initial_spectrum.num_modes={num_modes} exceeds available modes ({len(candidates)})."
            )

        selected_idx = rng.choice(len(candidates), size=num_modes, replace=False)
        selected = candidates[selected_idx]
        self.nx = selected[:, 0].astype(np.int64, copy=True)
        self.ny = selected[:, 1].astype(np.int64, copy=True)

        k_scale = (2.0 * math.pi / self._domain) if self._mode == "periodic" else (math.pi / self._domain)
        self.kx = self.nx.astype(np.float64) * k_scale
        self.ky = self.ny.astype(np.float64) * k_scale

        c = float(config.wave_speed_m_s)
        k_mag = np.hypot(self.kx, self.ky)
        omega_phys = c * k_mag
        if self._loop and self._t_clip > 0.0:
            n_harm = np.maximum(1.0, np.rint(omega_phys * self._t_clip / (2.0 * math.pi)))
            self.omega = n_harm * (2.0 * math.pi / self._t_clip)
        else:
            self.omega = omega_phys

        n_mag = np.hypot(self.nx.astype(np.float64), self.ny.astype(np.float64))
        weights = 1.0 / n_mag

        # Exact time-averaged spatial mean-square factor per mode.
        if self._mode == "periodic":
            ms_factor = np.full(num_modes, 0.5, dtype=np.float64)
        else:
            fx = np.where(self.nx == 0, 1.0, 0.5)
            fy = np.where(self.ny == 0, 1.0, 0.5)
            ms_factor = 0.5 * fx * fy

        rms_raw = math.sqrt(float(np.sum(ms_factor * weights * weights)))
        self.amp = weights * (float(config.initial_spectrum.amplitude_m) / rms_raw)
        self.phase = rng.uniform(0.0, 2.0 * math.pi, size=num_modes).astype(np.float64)

    @property
    def num_modes(self) -> int:
        return int(self.amp.shape[0])

    def evaluate(
        self,
        t_s: float,
        x_grid: np.ndarray,
        y_grid: np.ndarray,
        *,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        """Evaluate ambient height field h(x, y, t_s) using separable 1D trig."""
        if out is None:
            result = np.zeros(x_grid.shape, dtype=np.float64)
        else:
            result = out
            result.fill(0.0)
        if not self._enabled or self.num_modes == 0:
            return result

        t_val = float(t_s)
        if self._mode == "periodic":
            x_1d = x_grid[0, :]
            y_1d = y_grid[:, 0]
            for m in range(self.num_modes):
                ang_x = self.kx[m] * x_1d + (self.phase[m] - self.omega[m] * t_val)
                ang_y = self.ky[m] * y_1d
                amp_m = float(self.amp[m])
                cx = np.cos(ang_x)
                sx = np.sin(ang_x)
                cy = np.cos(ang_y)
                sy = np.sin(ang_y)
                result += amp_m * (cy[:, None] * cx[None, :] - sy[:, None] * sx[None, :])
        else:
            u_1d = x_grid[0, :] + 0.5 * self._domain
            v_1d = y_grid[:, 0] + 0.5 * self._domain
            for m in range(self.num_modes):
                scale = float(self.amp[m]) * math.cos(float(self.omega[m]) * t_val + float(self.phase[m]))
                if scale == 0.0:
                    continue
                cu = np.cos(self.kx[m] * u_1d)
                cv = np.cos(self.ky[m] * v_1d)
                result += scale * (cv[:, None] * cu[None, :])
        return result

    def initial_state(
        self,
        x_grid: np.ndarray,
        y_grid: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (h0, v0) at t=0.0 matching exact analytic time derivative."""
        h0 = self.evaluate(0.0, x_grid, y_grid)
        v0 = np.zeros(x_grid.shape, dtype=np.float64)
        if not self._enabled or self.num_modes == 0:
            return h0, v0

        if self._mode == "periodic":
            x_1d = x_grid[0, :]
            y_1d = y_grid[:, 0]
            for m in range(self.num_modes):
                ang_x = self.kx[m] * x_1d + self.phase[m]
                ang_y = self.ky[m] * y_1d
                scale = float(self.amp[m]) * float(self.omega[m])
                cx = np.cos(ang_x)
                sx = np.sin(ang_x)
                cy = np.cos(ang_y)
                sy = np.sin(ang_y)
                v0 += scale * (cy[:, None] * sx[None, :] + sy[:, None] * cx[None, :])
        else:
            u_1d = x_grid[0, :] + 0.5 * self._domain
            v_1d = y_grid[:, 0] + 0.5 * self._domain
            for m in range(self.num_modes):
                scale = -float(self.amp[m]) * float(self.omega[m]) * math.sin(float(self.phase[m]))
                if scale == 0.0:
                    continue
                cu = np.cos(self.kx[m] * u_1d)
                cv = np.cos(self.ky[m] * v_1d)
                v0 += scale * (cv[:, None] * cu[None, :])
        return h0, v0
