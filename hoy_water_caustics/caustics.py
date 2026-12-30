"""Surface normals, Snell refraction, bathymetry DDA, splatting, and caustic diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np

from ._dda import _DDACursor
from ._splat import bilinear_sample_2d, bilinear_splat_add, gaussian_blur_2d
from .config import (
    MAX_DDA_ITERS_PER_UNIT,
    MAX_DDA_STEPS,
    MAX_RAYS_PER_CHUNK,
    VALID_MODES,
    ConfigValidationError,
    ExrIOError,
    SimulationConfig,
    WaterCausticsError,
)

__all__ = [
    "ChannelRayDiagnostics",
    "CausticsResult",
    "BathymetryAcceleration",
    "prepare_bathymetry",
    "compute_normals_and_gradients",
    "compute_normals",
    "encode_opengl_normal",
    "decode_opengl_normal",
    "refract_snell",
    "trace_bathymetry_dda",
    "gaussian_blur_2d",
    "effective_caustics_blur_px",
    "apply_soft_knee_cap",
    "FrameOpticsStepper",
    "compute_frame_optics",
]

_WET_DEPTH_EPS: float = 1e-4
_TILE_SIZE: int = 16
_MIN_COS_I: float = 1e-6
_MIN_NEG_TZ: float = 1e-5
_LIT_GREEN_THRESHOLD: float = 0.05
_TIMED_SUBBATCH_MAX_RAYS: int = 65_536


# ---------------------------------------------------------------------------
# Public dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChannelRayDiagnostics:
    ior: float
    raw_mean_irradiance: float
    normalization_gain: float
    valid_ray_fraction: float
    dry_origin_fraction: float
    dry_hit_fraction: float
    invalid_refract_fraction: float
    escaped_ray_fraction: float
    unconverged_ray_fraction: float
    bathymetry_max_residual_m: float
    soft_knee_lift_alpha: float = 0.0
    soft_knee_residual_energy: float = 0.0


@dataclass(frozen=True)
class CausticsResult:
    normal_signed: np.ndarray
    normal_exr: np.ndarray
    caustics_rgb: np.ndarray
    incident_flux: float
    raw_mean_irradiance: float
    normalization_gain: float
    mean_irradiance: float
    fully_wet: bool
    wet_area_fraction: float
    wet_mean_irradiance: float | None
    lit_mean_irradiance: float | None
    min_irradiance: float
    max_irradiance: float
    min_valid_ray_fraction: float
    max_escaped_ray_fraction: float
    max_unconverged_ray_fraction: float
    bathymetry_max_residual_m: float
    channels: tuple[ChannelRayDiagnostics, ChannelRayDiagnostics, ChannelRayDiagnostics]
    soft_knee_lift_alpha: float = 0.0
    soft_knee_residual_energy: float = 0.0


@dataclass(frozen=True)
class BathymetryAcceleration:
    bathymetry_m: np.ndarray
    min_depth_m: float
    max_depth_m: float
    tile_size: int
    tile_min_depth_m: np.ndarray
    mode: str


# ---------------------------------------------------------------------------
# Section 1: Metric gradients, normals, and Snell refraction
# ---------------------------------------------------------------------------


def compute_normals_and_gradients(
    height_m: np.ndarray,
    dx_m: float,
    mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (normal_signed float32 (R,R,3), dh_dx float64 (R,R), dh_dy float64 (R,R))."""
    if mode not in VALID_MODES:
        raise ConfigValidationError(f"mode must be one of {VALID_MODES} (got {mode!r}).")
    if height_m.ndim != 2 or height_m.shape[0] != height_m.shape[1]:
        raise ConfigValidationError(f"height_m must be square 2D (got shape {height_m.shape}).")
    if isinstance(dx_m, bool) or not isinstance(dx_m, (int, float)) or not math.isfinite(float(dx_m)) or float(dx_m) <= 0.0:
        raise ConfigValidationError(f"dx_m must be finite and > 0 (got {dx_m!r}).")

    h = np.asarray(height_m, dtype=np.float64)
    pad_mode = "wrap" if mode == "periodic" else "edge"
    padded = np.pad(h, ((1, 1), (1, 1)), mode=pad_mode)
    inv_2dx = 0.5 / float(dx_m)

    # Column +1 is +X; row -1 is +Y (row 0 is top / +L/2).
    dh_dx = (padded[1:-1, 2:] - padded[1:-1, :-2]) * inv_2dx
    dh_dy = (padded[:-2, 1:-1] - padded[2:, 1:-1]) * inv_2dx

    nx = -dh_dx
    ny = -dh_dy
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + 1.0)
    normal_signed = np.empty((h.shape[0], h.shape[1], 3), dtype=np.float32)
    normal_signed[..., 0] = (nx * inv_len).astype(np.float32)
    normal_signed[..., 1] = (ny * inv_len).astype(np.float32)
    normal_signed[..., 2] = inv_len.astype(np.float32)
    return normal_signed, dh_dx, dh_dy


def compute_normals(height_m: np.ndarray, dx_m: float, mode: str) -> np.ndarray:
    normal_signed, _, _ = compute_normals_and_gradients(height_m, dx_m, mode)
    return normal_signed


def encode_opengl_normal(normal_signed: np.ndarray) -> np.ndarray:
    return (0.5 * np.asarray(normal_signed, dtype=np.float32) + 0.5).astype(np.float32, copy=False)


def decode_opengl_normal(normal_exr: np.ndarray) -> np.ndarray:
    vec = 2.0 * np.asarray(normal_exr, dtype=np.float64) - 1.0
    norm = np.linalg.norm(vec, axis=-1, keepdims=True)
    safe_norm = np.where(norm > 1e-12, norm, 1.0)
    return (vec / safe_norm).astype(np.float32)


def refract_snell(
    sun_dir_unit: tuple[float, float, float],
    normal_signed: np.ndarray,
    ior: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute air->water Snell refraction vectors and validity mask.

    Returns (refracted_dirs float64 (*shape[:-1], 3), valid_mask bool (*shape[:-1])).
    Invalid entries receive deterministic placeholder (0.0, 0.0, -1.0).
    """
    n_arr = np.asarray(normal_signed, dtype=np.float64)
    if n_arr.ndim < 1 or n_arr.shape[-1] != 3:
        raise ConfigValidationError(f"normal_signed must end with axis of size 3 (got {n_arr.shape}).")
    n_len = np.linalg.norm(n_arr, axis=-1, keepdims=True)
    n_safe = n_arr / np.where(n_len > 1e-12, n_len, 1.0)

    sx, sy, sz = float(sun_dir_unit[0]), float(sun_dir_unit[1]), float(sun_dir_unit[2])
    s_len = math.sqrt(sx * sx + sy * sy + sz * sz)
    if s_len <= 1e-12:
        raise ConfigValidationError("sun_dir_unit must have non-zero length.")
    ix, iy, iz = sx / s_len, sy / s_len, sz / s_len
    eta = 1.0 / float(ior)

    cos_i = -(n_safe[..., 0] * ix + n_safe[..., 1] * iy + n_safe[..., 2] * iz)
    k = 1.0 - eta * eta * (1.0 - cos_i * cos_i)
    pre_valid = (cos_i > _MIN_COS_I) & (k > 0.0)

    k_safe = np.where(pre_valid, k, 1.0)
    c_safe = np.where(pre_valid, cos_i, 1.0)
    coeff = eta * c_safe - np.sqrt(k_safe)

    tx = eta * ix + coeff * n_safe[..., 0]
    ty = eta * iy + coeff * n_safe[..., 1]
    tz = eta * iz + coeff * n_safe[..., 2]

    t_len = np.sqrt(tx * tx + ty * ty + tz * tz)
    t_len_safe = np.where(pre_valid & (t_len > 1e-12), t_len, 1.0)
    tx = tx / t_len_safe
    ty = ty / t_len_safe
    tz = tz / t_len_safe

    valid_mask = pre_valid & (tz < -_MIN_NEG_TZ)

    out = np.empty(n_arr.shape, dtype=np.float64)
    out[..., 0] = np.where(valid_mask, tx, 0.0)
    out[..., 1] = np.where(valid_mask, ty, 0.0)
    out[..., 2] = np.where(valid_mask, tz, -1.0)
    return out, valid_mask


# ---------------------------------------------------------------------------
# Section 2: Bathymetry preparation and 2D DDA entry point
# ---------------------------------------------------------------------------


def prepare_bathymetry(bathymetry_m: np.ndarray, mode: str) -> BathymetryAcceleration:
    """Validate downward depth map (meters >= 0) and build 1-cell haloed 16x16 min tiles."""
    if mode not in VALID_MODES:
        raise ConfigValidationError(f"mode must be one of {VALID_MODES} (got {mode!r}).")
    arr = np.asarray(bathymetry_m)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] < 1:
        raise ExrIOError(f"Bathymetry must be a non-empty square 2D array (got shape {arr.shape}).")
    bathy_f32 = np.array(arr, dtype=np.float32, copy=True, order="C")
    if not bool(np.all(np.isfinite(bathy_f32))):
        raise ExrIOError("Bathymetry contains NaN or Inf values.")
    if float(np.min(bathy_f32)) < 0.0:
        raise ExrIOError(
            f"Bathymetry depth must be >= 0.0 m everywhere (got min={float(np.min(bathy_f32))})."
        )
    bathy_f32.setflags(write=False)

    r = bathy_f32.shape[0]
    nt = (r + _TILE_SIZE - 1) // _TILE_SIZE
    tile_min = np.empty((nt, nt), dtype=np.float32)

    for ty in range(nt):
        r0 = ty * _TILE_SIZE
        r1 = min((ty + 1) * _TILE_SIZE, r)
        if mode == "periodic":
            rows = np.arange(r0 - 1, r1 + 1, dtype=np.int64) % r
        else:
            rows = np.arange(max(0, r0 - 1), min(r, r1 + 1), dtype=np.int64)
        row_band = bathy_f32[rows, :]
        for tx in range(nt):
            c0 = tx * _TILE_SIZE
            c1 = min((tx + 1) * _TILE_SIZE, r)
            if mode == "periodic":
                cols = np.arange(c0 - 1, c1 + 1, dtype=np.int64) % r
            else:
                cols = np.arange(max(0, c0 - 1), min(r, c1 + 1), dtype=np.int64)
            tile_min[ty, tx] = float(np.min(row_band[:, cols]))

    tile_min.setflags(write=False)
    return BathymetryAcceleration(
        bathymetry_m=bathy_f32,
        min_depth_m=float(np.min(bathy_f32)),
        max_depth_m=float(np.max(bathy_f32)),
        tile_size=_TILE_SIZE,
        tile_min_depth_m=tile_min,
        mode=mode,
    )


def trace_bathymetry_dda(
    gx0: np.ndarray,
    gy0: np.ndarray,
    z0: np.ndarray,
    ray_dir: np.ndarray,
    bathy: BathymetryAcceleration,
    dx_m: float,
    mode: str,
    *,
    max_dda_steps: int = MAX_DDA_STEPS,
    use_acceleration: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Trace M active wet-origin downward rays against a bilinear bathymetry field."""
    if mode not in VALID_MODES:
        raise ConfigValidationError(f"mode must be one of {VALID_MODES} (got {mode!r}).")
    if bathy.mode != mode:
        raise ConfigValidationError(
            f"Bathymetry acceleration mode ({bathy.mode!r}) does not match requested mode ({mode!r})."
        )
    cursor = _DDACursor(
        gx0=gx0,
        gy0=gy0,
        z0=z0,
        ray_dir=ray_dir,
        bathymetry_m=bathy.bathymetry_m,
        tile_min_depth_m=bathy.tile_min_depth_m,
        tile_size=bathy.tile_size,
        min_depth_m=bathy.min_depth_m,
        max_depth_m=bathy.max_depth_m,
        dx_m=dx_m,
        mode=mode,
        max_dda_steps=max_dda_steps,
        use_acceleration=use_acceleration,
    )
    while cursor.step(max_dda_steps + 1):
        pass
    return cursor.results()


def effective_caustics_blur_px(config: SimulationConfig) -> float:
    """Return effective Gaussian splat blur sigma (px), optionally scaled at grazing sun angles."""
    base_blur = float(config.blur_px)
    if not config.grazing_blur_scale or base_blur <= 0.0:
        return base_blur
    _sx, _sy, sz = config.normalized_sun_dir()
    scale = math.sqrt(max(1.0, math.sin(math.radians(45.0)) / max(abs(sz), 0.05)))
    return min(16.0, base_blur * scale)


def apply_soft_knee_cap(
    plane: np.ndarray,
    cap: float,
    *,
    preserve_mean: bool = False,
    wet_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float]:
    """Apply C1 rational soft-knee HDR peak compression to a non-negative caustic plane.

    Returns ``(capped_f64, soft_knee_lift_alpha, residual_energy)``.
    Knee onset is ``K = max(1.0, 0.75 * M)`` with headroom ``H = M - K``.
    When ``preserve_mean=True`` on a fully-wet field with ``mean(z) < 1.0 < M``,
    applies the exact closed-form convex lift ``y = z + ((1 - mu_z)/(M - mu_z)) * (M - z)``
    and clips to ``[0.0, M]``.
    """
    if isinstance(cap, bool) or not isinstance(cap, (int, float)):
        raise ConfigValidationError(
            f"caustics soft-knee cap must be a finite number (got {type(cap).__name__})."
        )
    m = float(cap)
    if not math.isfinite(m) or m <= 1.0:
        raise ConfigValidationError(
            f"caustics soft-knee cap must be finite and > 1.0 (got {cap!r})."
        )

    x = np.maximum(np.asarray(plane, dtype=np.float64), 0.0)
    mask: np.ndarray | None = None
    fully_wet = True
    if wet_mask is not None:
        mask = np.asarray(wet_mask, dtype=bool)
        if mask.shape != x.shape:
            raise ConfigValidationError(
                f"wet_mask shape {mask.shape} does not match plane shape {x.shape}."
            )
        x = np.where(mask, x, 0.0)
        fully_wet = bool(np.all(mask))

    k = max(1.0, 0.75 * m)
    h = m - k
    excess = np.maximum(x - k, 0.0)
    z = np.where(x <= k, x, k + h * (excess / (excess + h)))
    if mask is not None:
        z = np.where(mask, z, 0.0)

    lift_alpha = 0.0
    residual_energy = 0.0
    if preserve_mean and fully_wet:
        mu_z = float(np.mean(z, dtype=np.float64))
        if mu_z < 1.0 < m:
            alpha = (1.0 - mu_z) / (m - mu_z)
            y = z + alpha * (m - z)
            y = np.clip(y, 0.0, m)
            lift_alpha = float(alpha)
            residual_energy = float(1.0 - float(np.mean(y, dtype=np.float64)))
        else:
            y = np.clip(z, 0.0, m)
            if mu_z > 1.0:
                residual_energy = float(1.0 - float(np.mean(y, dtype=np.float64)))
    else:
        y = np.clip(z, 0.0, m)
        if mask is not None:
            y = np.where(mask, y, 0.0)
    return y, lift_alpha, residual_energy


# ---------------------------------------------------------------------------
# Sections 3–5: Chunked resumable optics stepper, blur, and diagnostics
# ---------------------------------------------------------------------------


class FrameOpticsStepper:
    """Resumable chunked optics evaluator executing bounded DDA work per call."""

    def __init__(
        self,
        height_m: np.ndarray,
        config: SimulationConfig,
        bathy: BathymetryAcceleration | None = None,
        *,
        surface_height_m: np.ndarray | None = None,
    ) -> None:
        stepping = config.validate(
            uses_bathymetry=(bathy is not None),
            uses_surface_height=(surface_height_m is not None),
        )
        r = int(config.resolution)
        if height_m.shape != (r, r):
            raise ConfigValidationError(
                f"height_m shape {height_m.shape} does not match config.resolution={r}."
            )
        if bathy is not None and bathy.bathymetry_m.shape != (r, r):
            raise ConfigValidationError(
                f"bathy shape {bathy.bathymetry_m.shape} does not match config.resolution={r}."
            )
        if bathy is not None and bathy.mode != config.mode:
            raise ConfigValidationError(
                f"Bathymetry acceleration mode ({bathy.mode!r}) does not match config.mode ({config.mode!r})."
            )
        if surface_height_m is not None:
            s_arr = np.asarray(surface_height_m)
            if s_arr.ndim != 2 or s_arr.shape != (r, r):
                raise ConfigValidationError(
                    f"surface_height_m shape {s_arr.shape} does not match config.resolution={r}."
                )
            surf_f64 = np.asarray(s_arr, dtype=np.float64)
            if not bool(np.all(np.isfinite(surf_f64))):
                raise ExrIOError("surface_height_m contains NaN or Inf values.")
            self._surface_height: np.ndarray | None = surf_f64
        else:
            self._surface_height = None

        self._config = config
        self._r = r
        self._s = int(config.rays_per_cell_axis)
        self._mode = config.mode
        self._dx = float(stepping.dx_m)
        self._flat_depth = float(config.depth_m)
        self._bathy = bathy
        self._sun_dir = config.normalized_sun_dir()
        self._channel_iors = config.channel_iors()
        self._identical_iors = (
            self._channel_iors[0] == self._channel_iors[1] == self._channel_iors[2]
        )
        self._active_channels = 1 if self._identical_iors else 3
        self._max_dda_steps = int(config.max_dda_steps)

        self._height = np.asarray(height_m, dtype=np.float64)
        self._total_height = (
            self._height
            if self._surface_height is None
            else (self._height + self._surface_height)
        )
        if self._surface_height is not None and self._mode == "bounded" and r >= 2:
            # Keep exact full slope on bounded borders using one-sided differences for z_surf.
            _n_eta, deta_dx, deta_dy = compute_normals_and_gradients(
                self._height, self._dx, self._mode
            )
            s = self._surface_height
            inv_dx = 1.0 / self._dx
            inv_2dx = 0.5 * inv_dx
            dzs_dx = np.empty((r, r), dtype=np.float64)
            dzs_dx[:, 1:-1] = (s[:, 2:] - s[:, :-2]) * inv_2dx
            dzs_dx[:, 0] = (s[:, 1] - s[:, 0]) * inv_dx
            dzs_dx[:, -1] = (s[:, -1] - s[:, -2]) * inv_dx
            # Row 0 is top (+Y), so +Y points toward decreasing row index.
            dzs_dy = np.empty((r, r), dtype=np.float64)
            dzs_dy[1:-1, :] = (s[:-2, :] - s[2:, :]) * inv_2dx
            dzs_dy[0, :] = (s[0, :] - s[1, :]) * inv_dx
            dzs_dy[-1, :] = (s[-2, :] - s[-1, :]) * inv_dx

            self._dh_dx = deta_dx + dzs_dx
            self._dh_dy = deta_dy + dzs_dy
            nx = -self._dh_dx
            ny = -self._dh_dy
            inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + 1.0)
            n_signed = np.empty((r, r, 3), dtype=np.float32)
            n_signed[..., 0] = (nx * inv_len).astype(np.float32)
            n_signed[..., 1] = (ny * inv_len).astype(np.float32)
            n_signed[..., 2] = inv_len.astype(np.float32)
            self._normal_signed = n_signed
            del _n_eta, deta_dx, deta_dy, dzs_dx, dzs_dy
        else:
            self._normal_signed, self._dh_dx, self._dh_dy = compute_normals_and_gradients(
                self._total_height, self._dx, self._mode
            )
        self._normal_exr = encode_opengl_normal(self._normal_signed)

        if bathy is None:
            if self._surface_height is None:
                self._wet_mask = np.ones((r, r), dtype=bool)
            else:
                self._wet_mask = (self._surface_height + self._flat_depth) > _WET_DEPTH_EPS
        else:
            if self._surface_height is None:
                self._wet_mask = bathy.bathymetry_m > _WET_DEPTH_EPS
            else:
                self._wet_mask = (
                    bathy.bathymetry_m.astype(np.float64) + self._surface_height
                ) > _WET_DEPTH_EPS
        self._fully_wet = bool(np.all(self._wet_mask))
        self._wet_area_fraction = float(np.mean(self._wet_mask))

        self._total_rays_per_channel = r * r * self._s * self._s
        self._num_chunks_per_channel = max(
            1, (self._total_rays_per_channel + MAX_RAYS_PER_CHUNK - 1) // MAX_RAYS_PER_CHUNK
        )
        self._total_chunks = self._active_channels * self._num_chunks_per_channel

        self._accum = [np.zeros((r, r), dtype=np.float64) for _ in range(3)]
        self._valid_count = [0, 0, 0]
        self._dry_origin_count = [0, 0, 0]
        self._dry_hit_count = [0, 0, 0]
        self._invalid_refract_count = [0, 0, 0]
        self._escaped_count = [0, 0, 0]
        self._unconverged_count = [0, 0, 0]
        self._max_residual = [0.0, 0.0, 0.0]

        self._incident_flux_sum = 0.0
        self._wet_origin_total_ch0 = 0

        self._ch_cursor = 0
        self._chunk_cursor = 0
        self._chunk_ray_offset = 0
        self._complete = False

        # Active chunk cursor state when bathymetry DDA spans multiple step_chunk() calls.
        self._active_cursor: _DDACursor | None = None
        self._active_weights: np.ndarray | None = None

    @property
    def total_chunks(self) -> int:
        return self._total_chunks

    def _chunk_span(self, chunk_idx: int) -> tuple[int, int]:
        start_ray = chunk_idx * MAX_RAYS_PER_CHUNK
        end_ray = min(self._total_rays_per_channel, start_ray + MAX_RAYS_PER_CHUNK)
        return start_ray, end_ray

    def _prepare_chunk(
        self,
        ch: int,
        chunk_idx: int,
        *,
        max_rays: int | None = None,
    ) -> None:
        r = self._r
        s = self._s
        s_sq = s * s
        chunk_start, chunk_end = self._chunk_span(chunk_idx)
        start_ray = chunk_start + self._chunk_ray_offset
        if max_rays is None:
            end_ray = chunk_end
        else:
            end_ray = min(chunk_end, start_ray + max_rays)
        self._chunk_ray_offset = end_ray - chunk_start

        flat_idx = np.arange(start_ray, end_ray, dtype=np.int64)
        cell_idx = flat_idx // s_sq
        sub_idx = flat_idx % s_sq
        row = cell_idx // r
        col = cell_idx % r
        sy_i = sub_idx // s
        sx_i = sub_idx % s

        gx0 = col.astype(np.float64) - 0.5 + (sx_i.astype(np.float64) + 0.5) / float(s)
        gy0 = row.astype(np.float64) - 0.5 + (sy_i.astype(np.float64) + 0.5) / float(s)

        z0 = bilinear_sample_2d(self._total_height, gx0, gy0, self._mode)
        dh_dx_sub = bilinear_sample_2d(self._dh_dx, gx0, gy0, self._mode)
        dh_dy_sub = bilinear_sample_2d(self._dh_dy, gx0, gy0, self._mode)

        if self._bathy is None:
            if self._surface_height is None:
                wet_orig = (z0 + self._flat_depth) > 0.0
            else:
                zs_orig = bilinear_sample_2d(self._surface_height, gx0, gy0, self._mode)
                wet_orig = ((zs_orig + self._flat_depth) > _WET_DEPTH_EPS) & (
                    (z0 + self._flat_depth) > 0.0
                )
        else:
            d_orig = bilinear_sample_2d(self._bathy.bathymetry_m, gx0, gy0, self._mode)
            if self._surface_height is None:
                wet_orig = (d_orig > _WET_DEPTH_EPS) & ((z0 + d_orig) > 0.0)
            else:
                zs_orig = bilinear_sample_2d(self._surface_height, gx0, gy0, self._mode)
                wet_orig = ((d_orig + zs_orig) > _WET_DEPTH_EPS) & ((z0 + d_orig) > 0.0)

        dry_orig_count = int(flat_idx.shape[0] - int(np.sum(wet_orig)))
        self._dry_origin_count[ch] += dry_orig_count

        if not np.any(wet_orig):
            self._active_cursor = None
            self._active_weights = None
            return

        gx_w = gx0[wet_orig]
        gy_w = gy0[wet_orig]
        z_w = z0[wet_orig]
        dx_w = dh_dx_sub[wet_orig]
        dy_w = dh_dy_sub[wet_orig]

        sx, sy, sz = self._sun_dir
        inv_s2 = 1.0 / float(s_sq)
        w_all = inv_s2 * np.maximum(0.0, 1.0 + (sx * dx_w + sy * dy_w) / (-sz))

        if ch == 0:
            self._incident_flux_sum += float(np.sum(w_all))
            self._wet_origin_total_ch0 += int(gx_w.shape[0])

        nx_w = -dx_w
        ny_w = -dy_w
        inv_len = 1.0 / np.sqrt(nx_w * nx_w + ny_w * ny_w + 1.0)
        n_sub = np.empty((gx_w.shape[0], 3), dtype=np.float64)
        n_sub[:, 0] = nx_w * inv_len
        n_sub[:, 1] = ny_w * inv_len
        n_sub[:, 2] = inv_len

        refr_dir, refr_valid = refract_snell(self._sun_dir, n_sub, self._channel_iors[ch])
        invalid_refract = int(gx_w.shape[0] - int(np.sum(refr_valid)))
        self._invalid_refract_count[ch] += invalid_refract

        if not np.any(refr_valid):
            self._active_cursor = None
            self._active_weights = None
            return

        gx_r = gx_w[refr_valid]
        gy_r = gy_w[refr_valid]
        z_r = z_w[refr_valid]
        dir_r = refr_dir[refr_valid]
        w_r = w_all[refr_valid]

        if self._bathy is None:
            # Closed-form flat bed intersection.
            tau = (-self._flat_depth - z_r) / dir_r[:, 2]
            gx_hit = gx_r + tau * (dir_r[:, 0] / self._dx)
            gy_hit = gy_r + tau * (-dir_r[:, 1] / self._dx)
            res = np.abs(z_r + tau * dir_r[:, 2] + self._flat_depth)
            if self._mode == "bounded":
                hi = float(r) - 0.5
                escaped = (gx_hit < -0.5) | (gx_hit > hi) | (gy_hit < -0.5) | (gy_hit > hi)
                esc_n = int(np.sum(escaped))
                self._escaped_count[ch] += esc_n
                keep = ~escaped
            else:
                keep = np.ones(gx_r.shape[0], dtype=bool)
            if np.any(keep):
                gx_k = gx_hit[keep]
                gy_k = gy_hit[keep]
                w_k = w_r[keep]
                res_k = res[keep]
                if self._surface_height is not None and not self._fully_wet:
                    zs_hit = bilinear_sample_2d(self._surface_height, gx_k, gy_k, self._mode)
                    wet_hit = (zs_hit + self._flat_depth) > _WET_DEPTH_EPS
                    wet_n = int(np.sum(wet_hit))
                    self._dry_hit_count[ch] += int(gx_k.shape[0] - wet_n)
                    if wet_n > 0:
                        bilinear_splat_add(
                            self._accum[ch], gx_k[wet_hit], gy_k[wet_hit], w_k[wet_hit], self._mode
                        )
                        self._valid_count[ch] += wet_n
                        self._max_residual[ch] = max(
                            self._max_residual[ch], float(np.max(res_k[wet_hit]))
                        )
                else:
                    bilinear_splat_add(self._accum[ch], gx_k, gy_k, w_k, self._mode)
                    self._valid_count[ch] += int(gx_k.shape[0])
                    self._max_residual[ch] = max(self._max_residual[ch], float(np.max(res_k)))
            self._active_cursor = None
            self._active_weights = None
        else:
            self._active_cursor = _DDACursor(
                gx0=gx_r,
                gy0=gy_r,
                z0=z_r,
                ray_dir=dir_r,
                bathymetry_m=self._bathy.bathymetry_m,
                tile_min_depth_m=self._bathy.tile_min_depth_m,
                tile_size=self._bathy.tile_size,
                min_depth_m=self._bathy.min_depth_m,
                max_depth_m=self._bathy.max_depth_m,
                dx_m=self._dx,
                mode=self._mode,
                max_dda_steps=self._max_dda_steps,
                use_acceleration=True,
            )
            self._active_weights = w_r

    def _commit_active_cursor(self, ch: int) -> None:
        if self._active_cursor is None or self._active_weights is None:
            raise RuntimeError("Active optics cursor and weights must be initialized before commit")
        if self._bathy is None:
            raise RuntimeError("Bathymetry accelerator must be initialized before commit")
        gx_hit, gy_hit, converged, escaped, unconverged, max_res = self._active_cursor.results()
        w_r = self._active_weights

        self._escaped_count[ch] += int(np.sum(escaped))
        self._unconverged_count[ch] += int(np.sum(unconverged))
        self._max_residual[ch] = max(self._max_residual[ch], float(max_res))

        if np.any(converged):
            gx_c = gx_hit[converged]
            gy_c = gy_hit[converged]
            w_c = w_r[converged]
            d_hit = bilinear_sample_2d(self._bathy.bathymetry_m, gx_c, gy_c, self._mode)
            if self._surface_height is None:
                wet_hit = d_hit > _WET_DEPTH_EPS
            else:
                zs_hit = bilinear_sample_2d(self._surface_height, gx_c, gy_c, self._mode)
                wet_hit = (d_hit + zs_hit) > _WET_DEPTH_EPS
            wet_n = int(np.sum(wet_hit))
            dry_n = int(gx_c.shape[0] - wet_n)
            self._valid_count[ch] += wet_n
            self._dry_hit_count[ch] += dry_n
            if wet_n > 0:
                bilinear_splat_add(self._accum[ch], gx_c[wet_hit], gy_c[wet_hit], w_c[wet_hit], self._mode)

        self._active_cursor = None
        self._active_weights = None

    def _advance_chunk_cursor(self) -> None:
        chunk_start, chunk_end = self._chunk_span(self._chunk_cursor)
        if self._chunk_ray_offset < (chunk_end - chunk_start):
            return
        self._chunk_ray_offset = 0
        self._chunk_cursor += 1
        if self._chunk_cursor >= self._num_chunks_per_channel:
            self._chunk_cursor = 0
            self._ch_cursor += 1
            if self._ch_cursor >= self._active_channels:
                self._complete = True

    def step_chunk(
        self,
        max_dda_iters: int = MAX_DDA_ITERS_PER_UNIT,
        *,
        max_elapsed_s: float | None = None,
    ) -> bool:
        """Advance bounded optics work; returns True while work remains, False when ready for finalize().

        When ``max_elapsed_s`` is provided, caps newly prepared sub-batches to 65,536 rays and
        yields cleanly at prep/DDA/commit boundaries once elapsed wall time reaches the budget
        while keeping the cursor resumable.
        """
        if self._complete:
            return False

        iters = max(1, int(max_dda_iters))
        deadline: float | None = None
        max_rays: int | None = None
        if max_elapsed_s is not None:
            if (
                isinstance(max_elapsed_s, bool)
                or not isinstance(max_elapsed_s, (int, float))
                or not math.isfinite(float(max_elapsed_s))
                or float(max_elapsed_s) <= 0.0
            ):
                raise ConfigValidationError(f"max_elapsed_s must be finite and > 0 (got {max_elapsed_s!r}).")
            deadline = time.perf_counter() + float(max_elapsed_s)
            max_rays = _TIMED_SUBBATCH_MAX_RAYS

        if self._active_cursor is None:
            self._prepare_chunk(self._ch_cursor, self._chunk_cursor, max_rays=max_rays)
            if self._active_cursor is None:
                self._advance_chunk_cursor()
                return not self._complete
            if deadline is not None and time.perf_counter() >= deadline:
                return True

        still_running = self._active_cursor.step(iters, deadline=deadline)
        if not still_running:
            self._commit_active_cursor(self._ch_cursor)
            self._advance_chunk_cursor()

        return not self._complete

    def finalize(self) -> CausticsResult:
        if not self._complete:
            raise WaterCausticsError("FrameOpticsStepper.finalize() called before step_chunk() finished.")

        r = self._r
        total_rays = float(self._total_rays_per_channel)
        caustics_rgb = np.empty((r, r, 3), dtype=np.float32)
        channel_diags: list[ChannelRayDiagnostics] = []

        blur_sigma = effective_caustics_blur_px(self._config)
        cap = self._config.caustics_max_peak

        if self._identical_iors:
            # RGB IOR-offset dispersion disabled: trace once and replicate channel 0 to 1 and 2.
            plane = self._accum[0]
            plane[~self._wet_mask] = 0.0
            raw_mean = float(np.mean(plane))
            blurred = gaussian_blur_2d(plane, blur_sigma, self._mode)
            blurred[~self._wet_mask] = 0.0
            mean_after_blur = float(np.mean(blurred))

            if self._mode == "periodic" and self._fully_wet and mean_after_blur > 1e-12:
                gain = 1.0 / mean_after_blur
                blurred *= gain
            else:
                gain = 1.0

            lift_alpha = 0.0
            residual_energy = 0.0
            if cap is not None:
                blurred, lift_alpha, residual_energy = apply_soft_knee_cap(
                    blurred,
                    cap,
                    preserve_mean=(
                        self._mode == "periodic" and self._fully_wet and mean_after_blur > 1e-12
                    ),
                    wet_mask=self._wet_mask,
                )

            ch0_f32 = np.maximum(blurred, 0.0).astype(np.float32)
            for ch in range(3):
                caustics_rgb[..., ch] = ch0_f32
                channel_diags.append(
                    ChannelRayDiagnostics(
                        ior=float(self._channel_iors[ch]),
                        raw_mean_irradiance=raw_mean,
                        normalization_gain=gain,
                        valid_ray_fraction=float(self._valid_count[0]) / total_rays,
                        dry_origin_fraction=float(self._dry_origin_count[0]) / total_rays,
                        dry_hit_fraction=float(self._dry_hit_count[0]) / total_rays,
                        invalid_refract_fraction=float(self._invalid_refract_count[0]) / total_rays,
                        escaped_ray_fraction=float(self._escaped_count[0]) / total_rays,
                        unconverged_ray_fraction=float(self._unconverged_count[0]) / total_rays,
                        bathymetry_max_residual_m=float(self._max_residual[0]),
                        soft_knee_lift_alpha=lift_alpha,
                        soft_knee_residual_energy=residual_energy,
                    )
                )
        else:
            for ch in range(3):
                plane = self._accum[ch]
                plane[~self._wet_mask] = 0.0
                raw_mean = float(np.mean(plane))
                blurred = gaussian_blur_2d(plane, blur_sigma, self._mode)
                blurred[~self._wet_mask] = 0.0
                mean_after_blur = float(np.mean(blurred))

                if self._mode == "periodic" and self._fully_wet and mean_after_blur > 1e-12:
                    gain = 1.0 / mean_after_blur
                    blurred *= gain
                else:
                    gain = 1.0

                lift_alpha = 0.0
                residual_energy = 0.0
                if cap is not None:
                    blurred, lift_alpha, residual_energy = apply_soft_knee_cap(
                        blurred,
                        cap,
                        preserve_mean=(
                            self._mode == "periodic" and self._fully_wet and mean_after_blur > 1e-12
                        ),
                        wet_mask=self._wet_mask,
                    )

                caustics_rgb[..., ch] = np.maximum(blurred, 0.0).astype(np.float32)

                channel_diags.append(
                    ChannelRayDiagnostics(
                        ior=float(self._channel_iors[ch]),
                        raw_mean_irradiance=raw_mean,
                        normalization_gain=gain,
                        valid_ray_fraction=float(self._valid_count[ch]) / total_rays,
                        dry_origin_fraction=float(self._dry_origin_count[ch]) / total_rays,
                        dry_hit_fraction=float(self._dry_hit_count[ch]) / total_rays,
                        invalid_refract_fraction=float(self._invalid_refract_count[ch]) / total_rays,
                        escaped_ray_fraction=float(self._escaped_count[ch]) / total_rays,
                        unconverged_ray_fraction=float(self._unconverged_count[ch]) / total_rays,
                        bathymetry_max_residual_m=float(self._max_residual[ch]),
                        soft_knee_lift_alpha=lift_alpha,
                        soft_knee_residual_energy=residual_energy,
                    )
                )

        ch_tuple = (channel_diags[0], channel_diags[1], channel_diags[2])
        if self._wet_origin_total_ch0 > 0:
            incident_flux = float(self._s * self._s) * self._incident_flux_sum / float(self._wet_origin_total_ch0)
        else:
            incident_flux = 0.0

        raw_mean_avg = float(sum(c.raw_mean_irradiance for c in ch_tuple) / 3.0)
        gain_avg = float(sum(c.normalization_gain for c in ch_tuple) / 3.0)
        lift_alpha_avg = float(sum(c.soft_knee_lift_alpha for c in ch_tuple) / 3.0)
        residual_energy_avg = float(sum(c.soft_knee_residual_energy for c in ch_tuple) / 3.0)
        mean_irr = float(np.mean(caustics_rgb, dtype=np.float64))
        min_irr = float(np.min(caustics_rgb))
        max_irr = float(np.max(caustics_rgb))

        if self._wet_area_fraction > 0.0:
            wet_mean_irr: float | None = float(np.mean(caustics_rgb[self._wet_mask], dtype=np.float64))
            lit_mask = self._wet_mask & (caustics_rgb[..., 1] > _LIT_GREEN_THRESHOLD)
            if bool(np.any(lit_mask)):
                lit_mean_irr: float | None = float(np.mean(caustics_rgb[lit_mask], dtype=np.float64))
            else:
                lit_mean_irr = None
        else:
            wet_mean_irr = None
            lit_mean_irr = None

        return CausticsResult(
            normal_signed=self._normal_signed,
            normal_exr=self._normal_exr,
            caustics_rgb=caustics_rgb,
            incident_flux=incident_flux,
            raw_mean_irradiance=raw_mean_avg,
            normalization_gain=gain_avg,
            mean_irradiance=mean_irr,
            fully_wet=self._fully_wet,
            wet_area_fraction=self._wet_area_fraction,
            wet_mean_irradiance=wet_mean_irr,
            lit_mean_irradiance=lit_mean_irr,
            min_irradiance=min_irr,
            max_irradiance=max_irr,
            min_valid_ray_fraction=min(c.valid_ray_fraction for c in ch_tuple),
            max_escaped_ray_fraction=max(c.escaped_ray_fraction for c in ch_tuple),
            max_unconverged_ray_fraction=max(c.unconverged_ray_fraction for c in ch_tuple),
            bathymetry_max_residual_m=max(c.bathymetry_max_residual_m for c in ch_tuple),
            channels=ch_tuple,
            soft_knee_lift_alpha=lift_alpha_avg,
            soft_knee_residual_energy=residual_energy_avg,
        )


def compute_frame_optics(
    height_m: np.ndarray,
    config: SimulationConfig,
    bathymetry_m: np.ndarray | None = None,
    *,
    surface_height_m: np.ndarray | None = None,
) -> CausticsResult:
    """Compute normals and HDR caustics for a single heightfield frame."""
    uses_bathy = bathymetry_m is not None
    config.validate(
        uses_bathymetry=uses_bathy,
        uses_surface_height=(surface_height_m is not None),
    )
    expected_shape = (int(config.resolution), int(config.resolution))
    h_arr = np.asarray(height_m)
    if h_arr.shape != expected_shape:
        raise ConfigValidationError(
            f"height_m shape {h_arr.shape} does not match config.resolution={config.resolution}."
        )
    if uses_bathy:
        b_arr = np.asarray(bathymetry_m)
        if b_arr.shape != expected_shape:
            raise ConfigValidationError(
                f"bathymetry_m shape {b_arr.shape} does not match config.resolution={config.resolution}."
            )
    if surface_height_m is not None:
        s_arr = np.asarray(surface_height_m)
        if s_arr.ndim != 2 or s_arr.shape != expected_shape:
            raise ConfigValidationError(
                f"surface_height_m shape {s_arr.shape} does not match config.resolution={config.resolution}."
            )
        if not bool(np.all(np.isfinite(np.asarray(s_arr, dtype=np.float64)))):
            raise ExrIOError("surface_height_m contains NaN or Inf values.")
    bathy = prepare_bathymetry(bathymetry_m, config.mode) if uses_bathy else None
    stepper = FrameOpticsStepper(
        height_m,
        config,
        bathy=bathy,
        surface_height_m=surface_height_m,
    )
    while stepper.step_chunk(MAX_DDA_ITERS_PER_UNIT):
        pass
    return stepper.finalize()
