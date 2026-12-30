"""Configuration dataclasses, exceptions, validation, and resource estimates."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

__all__ = [
    "WaterCausticsError",
    "ConfigValidationError",
    "StrictJsonError",
    "ExrIOError",
    "OutputDirectoryExistsError",
    "OutputDirectoryUnsafeError",
    "OutputDirectoryLockedError",
    "OutputDirectoryInUseError",
    "OutputDirectoryRecoveryError",
    "SolverNumericalError",
    "BakeCancelledError",
    "MAX_COURANT",
    "MAX_SUBSTEPS",
    "MAX_FRAMES",
    "MAX_RAIN_EVENTS",
    "MAX_RAYS_PER_CHUNK",
    "MAX_DDA_STEPS",
    "MAX_DDA_ITERS_PER_UNIT",
    "MAX_SUBSTEPS_PER_UNIT",
    "VERIFY_FILES_PER_UNIT",
    "DEFAULT_MAX_DISK_BYTES",
    "DEFAULT_MAX_RAM_BYTES",
    "MIN_SUN_ELEVATION_DEG",
    "CAUSTICS_MAX_PEAK_MIN",
    "CAUSTICS_MAX_PEAK_WARN_LOW",
    "CAUSTICS_PEAK_WARN_THRESHOLD",
    "VALID_MODES",
    "VALID_BIT_DEPTHS",
    "VALID_COMPRESSIONS",
    "count_available_spectrum_modes",
    "sun_dir_from_sky_angles",
    "sky_angles_from_sun_dir",
    "InitialSpectrumConfig",
    "EmitterRainConfig",
    "EmitterJetConfig",
    "EmitterWakeWaypoint",
    "EmitterWakeConfig",
    "FoamConfig",
    "ResolvedStepping",
    "ResourceEstimate",
    "SimulationConfig",
    "config_to_dict",
    "config_from_dict",
]


# ---------------------------------------------------------------------------
# Exception hierarchy (single authoritative definition point)
# ---------------------------------------------------------------------------


class WaterCausticsError(Exception):
    """Root exception for all hoy-water-caustics errors."""


class ConfigValidationError(WaterCausticsError, ValueError):
    """Invalid configuration value, type, key, or physical/budget constraint."""


class StrictJsonError(WaterCausticsError, ValueError):
    """Invalid UTF-8, BOM, NaN/Infinity, overflow, or duplicate key in JSON."""


class ExrIOError(WaterCausticsError, RuntimeError):
    """OpenImageIO read/write error or invalid EXR/bathymetry contents."""


class OutputDirectoryExistsError(ExrIOError):
    """Target output directory already exists and is non-empty with overwrite=False."""


class OutputDirectoryUnsafeError(ExrIOError):
    """Unsafe output path, reparse point, foreign files, or invalid manifest."""


class OutputDirectoryLockedError(ExrIOError):
    """Another process currently holds the sibling output lock."""


class OutputDirectoryInUseError(ExrIOError):
    """OS sharing or access violation while swapping the output directory."""


class OutputDirectoryRecoveryError(ExrIOError):
    """Directory swap and automatic backup rollback both failed; evidence kept."""


class SolverNumericalError(WaterCausticsError, RuntimeError):
    """Non-finite height or velocity detected during PDE integration."""


class BakeCancelledError(WaterCausticsError, RuntimeError):
    """Cooperative cancellation requested before publication commit."""


# ---------------------------------------------------------------------------
# Frozen solver and resource constants
# ---------------------------------------------------------------------------

MAX_COURANT: float = 0.65
MAX_SUBSTEPS: int = 256
MAX_FRAMES: int = 10_000
MAX_RAIN_EVENTS: int = 2_000_000
MAX_RAYS_PER_CHUNK: int = 131_072
MAX_DDA_STEPS: int = 65_536
MAX_DDA_ITERS_PER_UNIT: int = 512
MAX_SUBSTEPS_PER_UNIT: int = 32
VERIFY_FILES_PER_UNIT: int = 256
DEFAULT_MAX_DISK_BYTES: int = 16 * (1024 ** 3)
DEFAULT_MAX_RAM_BYTES: int = 4 * (1024 ** 3)

VALID_MODES: tuple[str, ...] = ("periodic", "bounded")
VALID_BIT_DEPTHS: tuple[str, ...] = ("float32", "float16")
VALID_COMPRESSIONS: tuple[str, ...] = ("zips", "zip")

_MIN_RES: int = 16
_MAX_RES: int = 4096
_MAX_START_FRAME: int = 1_000_000
_MIN_FPS: float = 0.01
_MAX_FPS: float = 240.0
_MAX_SEED: int = (1 << 63) - 1
_MIN_IOR: float = 1.0
_MAX_IOR: float = 2.5
_MIN_SUN_NEG_Z: float = -0.05
MIN_SUN_ELEVATION_DEG: float = math.degrees(math.asin(0.05))
CAUSTICS_MAX_PEAK_MIN: float = 1.5
CAUSTICS_MAX_PEAK_WARN_LOW: float = 4.0
CAUSTICS_PEAK_WARN_THRESHOLD: float = 25.0
_MIN_DDA_STEPS: int = 64
_RAM_OVERHEAD_BYTES: int = 32 * (1024 ** 2)
_DISK_OVERHEAD_BYTES: int = 262_144


# ---------------------------------------------------------------------------
# Strict type/range validation helpers
# ---------------------------------------------------------------------------


def _require_int(name: str, value: Any, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigValidationError(f"{name} must be an int (got {type(value).__name__}).")
    if value < lo or value > hi:
        raise ConfigValidationError(f"{name} must be in [{lo}, {hi}] (got {value}).")
    return value


def _require_float(
    name: str,
    value: Any,
    lo: float,
    hi: float,
    *,
    lo_inclusive: bool = True,
    hi_inclusive: bool = True,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigValidationError(f"{name} must be a finite number (got {type(value).__name__}).")
    try:
        fval = float(value)
    except (OverflowError, ValueError) as exc:
        raise ConfigValidationError(f"{name} must be convertible to a finite float ({exc}).") from exc
    if not math.isfinite(fval):
        raise ConfigValidationError(f"{name} must be finite (got {value!r}).")
    if (fval < lo) or (not lo_inclusive and fval == lo):
        op = ">=" if lo_inclusive else ">"
        raise ConfigValidationError(f"{name} must be {op} {lo} (got {fval}).")
    if (fval > hi) or (not hi_inclusive and fval == hi):
        op = "<=" if hi_inclusive else "<"
        raise ConfigValidationError(f"{name} must be {op} {hi} (got {fval}).")
    return fval


def _require_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ConfigValidationError(f"{name} must be a bool (got {type(value).__name__}).")
    return value


def _require_choice(name: str, value: Any, choices: tuple[str, ...]) -> str:
    if not isinstance(value, str) or value not in choices:
        raise ConfigValidationError(f"{name} must be one of {choices} (got {value!r}).")
    return value


def _require_mapping_keys(name: str, data: Mapping[str, Any], allowed: frozenset[str]) -> None:
    if not isinstance(data, Mapping):
        raise ConfigValidationError(f"{name} must be a mapping (got {type(data).__name__}).")
    unknown = sorted(k for k in data.keys() if not isinstance(k, str) or k not in allowed)
    if unknown:
        raise ConfigValidationError(f"Unknown key(s) in {name}: {unknown}.")


def sun_dir_from_sky_angles(
    elevation_deg: float,
    rotation_deg: float = 0.0,
) -> tuple[float, float, float]:
    """Convert Cycles SkyTexture angles (degrees) into downward unit light travel vector.

    Matches Blender 5.2 ``ShaderNodeTexSky`` (``SINGLE_SCATTERING`` / ``MULTIPLE_SCATTERING``):
    ``(-cos(e) * sin(r), -cos(e) * cos(r), -sin(e))``, returning exact ``(0.0, 0.0, -1.0)``
    at zenith (``elevation_deg == 90.0``).
    """
    elev = _require_float(
        "sun_elevation_deg",
        elevation_deg,
        MIN_SUN_ELEVATION_DEG,
        90.0,
        lo_inclusive=False,
        hi_inclusive=True,
    )
    rot = _require_float("sun_rotation_deg", rotation_deg, -1e6, 1e6)
    if elev == 90.0:
        return (0.0, 0.0, -1.0)
    e_rad = math.radians(elev)
    r_rad = math.radians(rot)
    ce = math.cos(e_rad)
    sx = -ce * math.sin(r_rad)
    sy = -ce * math.cos(r_rad)
    sz = -math.sin(e_rad)
    norm = math.sqrt(sx * sx + sy * sy + sz * sz)
    ux, uy, uz = sx / norm, sy / norm, sz / norm
    if uz >= _MIN_SUN_NEG_Z:
        raise ConfigValidationError(
            f"sun_elevation_deg={elev} produces normalized z={uz:.6f} >= {_MIN_SUN_NEG_Z}."
        )
    return (ux, uy, uz)


def sky_angles_from_sun_dir(sun_dir: Sequence[float]) -> tuple[float, float]:
    """Invert a downward sun travel vector to ``(elevation_deg, rotation_deg)``.

    Returns signed elevation in ``[-90.0, 90.0]`` (so night vectors remain inspectable)
    and rotation in ``[0.0, 360.0)``.
    """
    if not isinstance(sun_dir, (tuple, list)) or len(sun_dir) != 3:
        raise ConfigValidationError("sun_dir must be a 3-element tuple/list.")
    sx = _require_float("sun_dir[0]", sun_dir[0], -1e9, 1e9)
    sy = _require_float("sun_dir[1]", sun_dir[1], -1e9, 1e9)
    sz = _require_float("sun_dir[2]", sun_dir[2], -1e9, 1e9)
    norm = math.sqrt(sx * sx + sy * sy + sz * sz)
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ConfigValidationError("sun_dir must have non-zero finite length.")
    ux, uy, uz = sx / norm, sy / norm, sz / norm
    elev = math.degrees(math.asin(max(-1.0, min(1.0, -uz))))
    if elev == 0.0:
        elev = 0.0
    if math.hypot(ux, uy) <= 1e-12:
        rot = 0.0
    else:
        rot = math.degrees(math.atan2(-ux, -uy)) % 360.0
        if rot >= 360.0 or rot == 0.0:
            rot = 0.0
    return (elev, rot)


def count_available_spectrum_modes(max_wavenumber: int, mode: str) -> int:
    """Count unique canonical integer wavevectors with 1 <= hypot(nx, ny) <= max_wavenumber.

    - ``periodic``: signed ``(nx, ny) != (0, 0)`` (4 at k=1, 48 at k=4, 316 at k=10).
    - ``bounded``: non-negative ``(nx >= 0, ny >= 0) != (0, 0)`` (2 at k=1, 16 at k=4, 89 at k=10).
    """
    k = _require_int("max_wavenumber", max_wavenumber, 1, 1_000_000)
    mode_val = _require_choice("mode", mode, VALID_MODES)
    k_sq = k * k
    if mode_val == "periodic":
        total = 2 * k
        for nx in range(1, k + 1):
            max_ny = math.isqrt(k_sq - nx * nx)
            total += 2 * (2 * max_ny + 1)
        return total
    total = k
    for nx in range(1, k + 1):
        max_ny = math.isqrt(k_sq - nx * nx)
        total += max_ny + 1
    return total


# ---------------------------------------------------------------------------
# Public frozen configuration dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InitialSpectrumConfig:
    enabled: bool = True
    num_modes: int = 16
    max_wavenumber: int | None = None
    amplitude_m: float = 0.015

    def resolved_max_wavenumber(self, resolution: int) -> int:
        res = _require_int("resolution", resolution, _MIN_RES, _MAX_RES)
        nyquist = max(1, res // 4)
        if self.max_wavenumber is None:
            return min(10, nyquist)
        return _require_int("initial_spectrum.max_wavenumber", self.max_wavenumber, 1, nyquist)


@dataclass(frozen=True)
class EmitterRainConfig:
    enabled: bool = True
    rate_hz: float = 6.0
    radius_m: float = 0.09
    amplitude_m: float = 0.18


@dataclass(frozen=True)
class EmitterJetConfig:
    enabled: bool = False
    x_m: float = 0.0
    y_m: float = 0.0
    radius_m: float = 0.14
    amplitude_m: float = 0.15
    freq_hz: float = 2.0
    phase_rad: float = 0.0


@dataclass(frozen=True)
class EmitterWakeWaypoint:
    time_norm: float
    x_m: float
    y_m: float


@dataclass(frozen=True)
class EmitterWakeConfig:
    enabled: bool = False
    radius_m: float = 0.20
    amplitude_m: float = 0.25
    waypoints: tuple[EmitterWakeWaypoint, ...] = (
        EmitterWakeWaypoint(0.0, -0.8, 0.0),
        EmitterWakeWaypoint(0.5, 0.8, 0.0),
        EmitterWakeWaypoint(1.0, -0.8, 0.0),
    )


@dataclass(frozen=True)
class FoamConfig:
    enabled: bool = False
    steepness_threshold: float = 0.25
    curvature_threshold: float = 8.0
    decay_per_s: float = 1.4
    shore_depth_m: float = 0.18
    splash_threshold: float = 0.45
    advect_strength: float = 0.25


@dataclass(frozen=True)
class ResolvedStepping:
    dx_m: float
    dt_frame_s: float
    effective_substeps: int
    dt_sub_s: float
    courant: float
    cycle_substeps: int
    warmup_substeps: int


@dataclass(frozen=True)
class ResourceEstimate:
    """Conservative preflight RAM/disk budget."""

    expected_rain_events: int
    grid_state_bytes: int
    optics_chunk_bytes: int
    schedule_bytes: int
    stats_bytes: int
    estimated_ram_bytes: int
    raw_pixel_bytes: int
    estimated_disk_bytes: int


@dataclass(frozen=True)
class SimulationConfig:
    resolution: int = 512
    num_frames: int = 56
    start_frame: int = 1
    fps: float = 24.0
    mode: str = "periodic"
    domain_size_m: float = 4.0
    depth_m: float = 1.4
    wave_speed_m_s: float = 1.1
    damping_per_s: float = 0.65
    substeps: int = 2
    auto_substep: bool = True
    loop: bool = True
    warmup_frames: int = 72
    seed: int = 42
    ior: float = 1.333
    rays_per_cell_axis: int = 2
    dispersion: bool = False
    dispersion_delta: float = 0.004
    sun_dir: tuple[float, float, float] = (0.25, -0.20, -0.947)
    blur_px: float = 0.65
    bit_depth: str = "float32"
    compression: str = "zips"
    max_dda_steps: int = MAX_DDA_STEPS
    max_disk_bytes: int | None = DEFAULT_MAX_DISK_BYTES
    max_ram_bytes: int | None = DEFAULT_MAX_RAM_BYTES
    initial_spectrum: InitialSpectrumConfig = field(default_factory=InitialSpectrumConfig)
    rain: EmitterRainConfig = field(default_factory=EmitterRainConfig)
    jet: EmitterJetConfig = field(default_factory=EmitterJetConfig)
    wake: EmitterWakeConfig = field(default_factory=EmitterWakeConfig)
    foam: FoamConfig = field(default_factory=FoamConfig)
    caustics_max_peak: float | None = None
    grazing_blur_scale: bool = False

    def channel_iors(self) -> tuple[float, float, float]:
        """Return per-channel IORs (RGB IOR-offset dispersion when dispersion=True)."""
        if self.dispersion:
            return (
                float(self.ior) - float(self.dispersion_delta),
                float(self.ior),
                float(self.ior) + float(self.dispersion_delta),
            )
        ior_f = float(self.ior)
        return (ior_f, ior_f, ior_f)

    def has_active_forced_emitters(self) -> bool:
        rain_active = (
            self.rain.enabled
            and float(self.rain.rate_hz) > 0.0
            and float(self.rain.amplitude_m) > 0.0
        )
        jet_active = self.jet.enabled and float(self.jet.amplitude_m) > 0.0
        wake_active = (
            self.wake.enabled
            and float(self.wake.amplitude_m) > 0.0
            and len(self.wake.waypoints) >= 2
        )
        return bool(rain_active or jet_active or wake_active)

    def normalized_sun_dir(self) -> tuple[float, float, float]:
        if not isinstance(self.sun_dir, (tuple, list)) or len(self.sun_dir) != 3:
            raise ConfigValidationError("sun_dir must be a 3-element tuple/list.")
        sx = _require_float("sun_dir[0]", self.sun_dir[0], -1e9, 1e9)
        sy = _require_float("sun_dir[1]", self.sun_dir[1], -1e9, 1e9)
        sz = _require_float("sun_dir[2]", self.sun_dir[2], -1e9, 1e9)
        norm = math.sqrt(sx * sx + sy * sy + sz * sz)
        if not math.isfinite(norm) or norm <= 1e-12:
            raise ConfigValidationError("sun_dir must have non-zero finite length.")
        ux, uy, uz = sx / norm, sy / norm, sz / norm
        if uz >= _MIN_SUN_NEG_Z:
            raise ConfigValidationError(
                f"Normalized sun_dir z component must be < {_MIN_SUN_NEG_Z} (got {uz:.6f})."
            )
        return (ux, uy, uz)

    def _validate_core_fields(self) -> None:
        _require_int("resolution", self.resolution, _MIN_RES, _MAX_RES)
        _require_int("num_frames", self.num_frames, 1, MAX_FRAMES)
        _require_int("start_frame", self.start_frame, 0, _MAX_START_FRAME)
        _require_float("fps", self.fps, _MIN_FPS, _MAX_FPS)
        _require_choice("mode", self.mode, VALID_MODES)
        domain = _require_float("domain_size_m", self.domain_size_m, 0.05, 1000.0, lo_inclusive=False)
        _require_float("depth_m", self.depth_m, 0.01, 200.0, lo_inclusive=False)
        _require_float("wave_speed_m_s", self.wave_speed_m_s, 0.01, 100.0, lo_inclusive=False)
        damping = _require_float("damping_per_s", self.damping_per_s, 0.0, 50.0)
        _require_int("substeps", self.substeps, 1, MAX_SUBSTEPS)
        _require_bool("auto_substep", self.auto_substep)
        loop = _require_bool("loop", self.loop)
        _require_int("warmup_frames", self.warmup_frames, 0, 2000)
        _require_int("seed", self.seed, 0, _MAX_SEED)
        ior = _require_float("ior", self.ior, _MIN_IOR, _MAX_IOR)
        _require_int("rays_per_cell_axis", self.rays_per_cell_axis, 1, 4)
        dispersion = _require_bool("dispersion", self.dispersion)
        disp_delta = _require_float("dispersion_delta", self.dispersion_delta, 0.0, 0.1, lo_inclusive=False)
        if dispersion:
            ior_lo = ior - disp_delta
            ior_hi = ior + disp_delta
            if ior_lo < _MIN_IOR or ior_hi > _MAX_IOR:
                raise ConfigValidationError(
                    f"RGB IOR-offset dispersion channel IORs [{ior_lo:.6f}, {ior_hi:.6f}] must lie within "
                    f"[{_MIN_IOR}, {_MAX_IOR}]."
                )
        self.normalized_sun_dir()
        _require_float("blur_px", self.blur_px, 0.0, 16.0)
        _require_choice("bit_depth", self.bit_depth, VALID_BIT_DEPTHS)
        _require_choice("compression", self.compression, VALID_COMPRESSIONS)
        _require_int("max_dda_steps", self.max_dda_steps, _MIN_DDA_STEPS, MAX_DDA_STEPS)

        if self.max_disk_bytes is not None:
            _require_int("max_disk_bytes", self.max_disk_bytes, 1, 1 << 62)
        if self.max_ram_bytes is not None:
            _require_int("max_ram_bytes", self.max_ram_bytes, 1, 1 << 62)

        if not isinstance(self.initial_spectrum, InitialSpectrumConfig):
            raise ConfigValidationError("initial_spectrum must be an InitialSpectrumConfig.")
        spec = self.initial_spectrum
        _require_bool("initial_spectrum.enabled", spec.enabled)
        _require_int("initial_spectrum.num_modes", spec.num_modes, 1, 128)
        resolved_k = spec.resolved_max_wavenumber(self.resolution)
        _require_float("initial_spectrum.amplitude_m", spec.amplitude_m, 0.0, 0.5)
        if spec.enabled:
            available = count_available_spectrum_modes(resolved_k, self.mode)
            if spec.num_modes > available:
                raise ConfigValidationError(
                    f"initial_spectrum.num_modes={spec.num_modes} exceeds available "
                    f"unique wavevectors ({available}) for mode={self.mode!r}, "
                    f"max_wavenumber={resolved_k}."
                )

        if not isinstance(self.rain, EmitterRainConfig):
            raise ConfigValidationError("rain must be an EmitterRainConfig.")
        rain = self.rain
        _require_bool("rain.enabled", rain.enabled)
        _require_float("rain.rate_hz", rain.rate_hz, 0.0, 500.0)
        _require_float("rain.amplitude_m", rain.amplitude_m, 0.0, 2.0)
        if rain.enabled:
            _require_float("rain.radius_m", rain.radius_m, 0.0, 0.5 * domain, lo_inclusive=False)
        else:
            _require_float("rain.radius_m", rain.radius_m, 0.0, 1000.0, lo_inclusive=False)

        if not isinstance(self.jet, EmitterJetConfig):
            raise ConfigValidationError("jet must be an EmitterJetConfig.")
        jet = self.jet
        _require_bool("jet.enabled", jet.enabled)
        _require_float("jet.amplitude_m", jet.amplitude_m, 0.0, 10.0)
        _require_float("jet.phase_rad", jet.phase_rad, -1e6, 1e6)
        if jet.enabled:
            _require_float("jet.x_m", jet.x_m, -0.5 * domain, 0.5 * domain)
            _require_float("jet.y_m", jet.y_m, -0.5 * domain, 0.5 * domain)
            _require_float("jet.radius_m", jet.radius_m, 0.0, 0.5 * domain, lo_inclusive=False)
            _require_float("jet.freq_hz", jet.freq_hz, 0.0, 60.0, lo_inclusive=False)
        else:
            _require_float("jet.x_m", jet.x_m, -1000.0, 1000.0)
            _require_float("jet.y_m", jet.y_m, -1000.0, 1000.0)
            _require_float("jet.radius_m", jet.radius_m, 0.0, 1000.0, lo_inclusive=False)
            _require_float("jet.freq_hz", jet.freq_hz, 0.0, 60.0)

        if not isinstance(self.wake, EmitterWakeConfig):
            raise ConfigValidationError("wake must be an EmitterWakeConfig.")
        wake = self.wake
        _require_bool("wake.enabled", wake.enabled)
        _require_float("wake.amplitude_m", wake.amplitude_m, 0.0, 10.0)
        if not isinstance(wake.waypoints, (tuple, list)):
            raise ConfigValidationError("wake.waypoints must be a tuple or list.")
        if wake.enabled:
            _require_float("wake.radius_m", wake.radius_m, 0.0, 0.5 * domain, lo_inclusive=False)
            if len(wake.waypoints) < 2:
                raise ConfigValidationError("wake.waypoints must contain at least 2 waypoints when enabled.")
        else:
            _require_float("wake.radius_m", wake.radius_m, 0.0, 1000.0, lo_inclusive=False)

        prev_t: float | None = None
        for idx, wp in enumerate(wake.waypoints):
            if not isinstance(wp, EmitterWakeWaypoint):
                raise ConfigValidationError(f"wake.waypoints[{idx}] must be an EmitterWakeWaypoint.")
            t_norm = _require_float(f"wake.waypoints[{idx}].time_norm", wp.time_norm, 0.0, 1.0)
            if prev_t is not None and t_norm <= prev_t:
                raise ConfigValidationError(
                    f"wake.waypoints time_norm must be strictly increasing "
                    f"(index {idx}: {t_norm} <= {prev_t})."
                )
            prev_t = t_norm
            if wake.enabled:
                _require_float(f"wake.waypoints[{idx}].x_m", wp.x_m, -0.5 * domain, 0.5 * domain)
                _require_float(f"wake.waypoints[{idx}].y_m", wp.y_m, -0.5 * domain, 0.5 * domain)
            else:
                _require_float(f"wake.waypoints[{idx}].x_m", wp.x_m, -1000.0, 1000.0)
                _require_float(f"wake.waypoints[{idx}].y_m", wp.y_m, -1000.0, 1000.0)

        if loop and wake.enabled:
            first_wp = wake.waypoints[0]
            last_wp = wake.waypoints[-1]
            if abs(float(first_wp.time_norm) - 0.0) > 1e-9 or abs(float(last_wp.time_norm) - 1.0) > 1e-9:
                raise ConfigValidationError(
                    "Looping wake waypoints must start at time_norm=0.0 and end at time_norm=1.0."
                )
            ddx = float(last_wp.x_m) - float(first_wp.x_m)
            ddy = float(last_wp.y_m) - float(first_wp.y_m)
            if self.mode == "periodic":
                ddx -= domain * round(ddx / domain)
                ddy -= domain * round(ddy / domain)
            dist = math.hypot(ddx, ddy)
            if dist > 1e-6 * max(1.0, domain):
                raise ConfigValidationError(
                    f"Looping wake waypoints must form a closed path (endpoint gap {dist:.6g} m)."
                )

        if loop and self.has_active_forced_emitters() and damping <= 0.0:
            raise ConfigValidationError(
                "damping_per_s must be > 0.0 when loop=True and forced emitters are active."
            )

        if not isinstance(self.foam, FoamConfig):
            raise ConfigValidationError("foam must be a FoamConfig.")
        foam = self.foam
        _require_bool("foam.enabled", foam.enabled)
        _require_float("foam.steepness_threshold", foam.steepness_threshold, 0.0, 10.0, lo_inclusive=False)
        _require_float("foam.curvature_threshold", foam.curvature_threshold, 0.0, 1000.0, lo_inclusive=False)
        _require_float("foam.decay_per_s", foam.decay_per_s, 0.0, 50.0, lo_inclusive=False)
        _require_float("foam.shore_depth_m", foam.shore_depth_m, 0.0, 50.0)
        _require_float("foam.splash_threshold", foam.splash_threshold, 0.0, 10.0, lo_inclusive=False)
        _require_float("foam.advect_strength", foam.advect_strength, 0.0, 5.0)

        if self.caustics_max_peak is not None:
            _require_float(
                "caustics_max_peak",
                self.caustics_max_peak,
                CAUSTICS_MAX_PEAK_MIN,
                10_000.0,
                lo_inclusive=True,
                hi_inclusive=True,
            )
        _require_bool("grazing_blur_scale", self.grazing_blur_scale)

    def resolve_stepping(self) -> ResolvedStepping:
        _require_int("resolution", self.resolution, _MIN_RES, _MAX_RES)
        _require_int("num_frames", self.num_frames, 1, MAX_FRAMES)
        _require_float("fps", self.fps, _MIN_FPS, _MAX_FPS)
        _require_float("domain_size_m", self.domain_size_m, 0.05, 1000.0, lo_inclusive=False)
        _require_float("wave_speed_m_s", self.wave_speed_m_s, 0.01, 100.0, lo_inclusive=False)
        _require_int("substeps", self.substeps, 1, MAX_SUBSTEPS)
        _require_bool("auto_substep", self.auto_substep)
        _require_int("warmup_frames", self.warmup_frames, 0, 2000)

        dx_m = float(self.domain_size_m) / float(self.resolution)
        dt_frame_s = 1.0 / float(self.fps)
        c = float(self.wave_speed_m_s)

        if self.auto_substep:
            raw_needed = (c * dt_frame_s) / (MAX_COURANT * dx_m)
            needed = max(1, math.ceil(raw_needed - 1e-12))
            eff = max(int(self.substeps), needed)
            if eff > MAX_SUBSTEPS:
                raise ConfigValidationError(
                    f"Required substeps ({eff}) for Courant <= {MAX_COURANT} exceeds "
                    f"MAX_SUBSTEPS={MAX_SUBSTEPS}."
                )
            while c * (dt_frame_s / eff) / dx_m > MAX_COURANT:
                eff += 1
                if eff > MAX_SUBSTEPS:
                    raise ConfigValidationError(
                        f"Required substeps ({eff}) for Courant <= {MAX_COURANT} exceeds "
                        f"MAX_SUBSTEPS={MAX_SUBSTEPS}."
                    )
        else:
            eff = int(self.substeps)
            courant_check = c * (dt_frame_s / eff) / dx_m
            if courant_check > MAX_COURANT:
                raise ConfigValidationError(
                    f"Courant number {courant_check:.4f} exceeds MAX_COURANT={MAX_COURANT} "
                    f"with auto_substep=False and substeps={eff}."
                )

        dt_sub_s = dt_frame_s / eff
        courant = c * dt_sub_s / dx_m
        cycle_substeps = int(self.num_frames) * eff
        warmup_substeps = int(self.warmup_frames) * eff
        return ResolvedStepping(
            dx_m=dx_m,
            dt_frame_s=dt_frame_s,
            effective_substeps=eff,
            dt_sub_s=dt_sub_s,
            courant=courant,
            cycle_substeps=cycle_substeps,
            warmup_substeps=warmup_substeps,
        )

    def estimate_resources(
        self,
        *,
        uses_bathymetry: bool = False,
        uses_surface_height: bool = False,
    ) -> ResourceEstimate:
        _require_int("resolution", self.resolution, _MIN_RES, _MAX_RES)
        _require_int("num_frames", self.num_frames, 1, MAX_FRAMES)
        _require_float("fps", self.fps, _MIN_FPS, _MAX_FPS)
        _require_int("warmup_frames", self.warmup_frames, 0, 2000)
        _require_int("rays_per_cell_axis", self.rays_per_cell_axis, 1, 4)
        _require_choice("bit_depth", self.bit_depth, VALID_BIT_DEPTHS)

        r = int(self.resolution)
        r_sq = r * r
        n = int(self.num_frames)
        s = int(self.rays_per_cell_axis)

        if self.rain.enabled and float(self.rain.rate_hz) > 0.0:
            if self.loop:
                t_sched = float(n) / float(self.fps)
            else:
                t_sched = float(int(self.warmup_frames) + n) / float(self.fps)
            expected_rain = int(math.ceil(float(self.rain.rate_hz) * t_sched))
        else:
            expected_rain = 0

        grid_state_bytes = (352 if uses_bathymetry else 240) * r_sq
        if uses_surface_height:
            grid_state_bytes += 128 * r_sq
        if self.foam.enabled:
            grid_state_bytes += 336 * r_sq
        optics_chunk_bytes = 640 * min(r_sq * s * s, MAX_RAYS_PER_CHUNK)
        schedule_bytes = 64 * expected_rain
        stats_bytes = 4096 * n
        estimated_ram_bytes = (
            grid_state_bytes
            + optics_chunk_bytes
            + schedule_bytes
            + stats_bytes
            + _RAM_OVERHEAD_BYTES
        )

        bytes_per_scalar = 2 if self.bit_depth == "float16" else 4
        channels_per_frame = 10 if self.foam.enabled else 7
        exrs_per_frame = 4 if self.foam.enabled else 3
        raw_pixel_bytes = n * r_sq * channels_per_frame * bytes_per_scalar
        extra_disk_bytes = 0
        if uses_surface_height:
            raw_pixel_bytes += 4 * r_sq
            extra_disk_bytes += max(16_384, 16 * r)
        estimated_disk_bytes = (
            raw_pixel_bytes
            + n * exrs_per_frame * max(16_384, 16 * r)
            + extra_disk_bytes
            + _DISK_OVERHEAD_BYTES
        )

        return ResourceEstimate(
            expected_rain_events=expected_rain,
            grid_state_bytes=grid_state_bytes,
            optics_chunk_bytes=optics_chunk_bytes,
            schedule_bytes=schedule_bytes,
            stats_bytes=stats_bytes,
            estimated_ram_bytes=estimated_ram_bytes,
            raw_pixel_bytes=raw_pixel_bytes,
            estimated_disk_bytes=estimated_disk_bytes,
        )

    def validate(
        self,
        *,
        uses_bathymetry: bool = False,
        uses_surface_height: bool = False,
    ) -> ResolvedStepping:
        self._validate_core_fields()
        stepping = self.resolve_stepping()
        resources = self.estimate_resources(
            uses_bathymetry=uses_bathymetry,
            uses_surface_height=uses_surface_height,
        )

        if resources.expected_rain_events > MAX_RAIN_EVENTS:
            raise ConfigValidationError(
                f"Expected rain events ({resources.expected_rain_events}) exceeds "
                f"MAX_RAIN_EVENTS={MAX_RAIN_EVENTS}."
            )
        if self.max_ram_bytes is not None and resources.estimated_ram_bytes > self.max_ram_bytes:
            raise ConfigValidationError(
                f"Estimated RAM ({resources.estimated_ram_bytes} bytes) exceeds "
                f"max_ram_bytes ({self.max_ram_bytes} bytes)."
            )
        if self.max_disk_bytes is not None and resources.estimated_disk_bytes > self.max_disk_bytes:
            raise ConfigValidationError(
                f"Estimated disk ({resources.estimated_disk_bytes} bytes) exceeds "
                f"max_disk_bytes ({self.max_disk_bytes} bytes)."
            )
        return stepping


# ---------------------------------------------------------------------------
# Strict dictionary serialization
# ---------------------------------------------------------------------------

_TOP_LEVEL_KEYS = frozenset({
    "resolution",
    "num_frames",
    "start_frame",
    "fps",
    "mode",
    "domain_size_m",
    "depth_m",
    "wave_speed_m_s",
    "damping_per_s",
    "substeps",
    "auto_substep",
    "loop",
    "warmup_frames",
    "seed",
    "ior",
    "rays_per_cell_axis",
    "dispersion",
    "dispersion_delta",
    "sun_dir",
    "blur_px",
    "bit_depth",
    "compression",
    "max_dda_steps",
    "max_disk_bytes",
    "max_ram_bytes",
    "initial_spectrum",
    "rain",
    "jet",
    "wake",
    "foam",
    "caustics_max_peak",
    "grazing_blur_scale",
})
_SPECTRUM_KEYS = frozenset({"enabled", "num_modes", "max_wavenumber", "amplitude_m"})
_RAIN_KEYS = frozenset({"enabled", "rate_hz", "radius_m", "amplitude_m"})
_JET_KEYS = frozenset({"enabled", "x_m", "y_m", "radius_m", "amplitude_m", "freq_hz", "phase_rad"})
_WAKE_KEYS = frozenset({"enabled", "radius_m", "amplitude_m", "waypoints"})
_WAYPOINT_KEYS = frozenset({"time_norm", "x_m", "y_m"})
_FOAM_KEYS = frozenset({
    "enabled",
    "steepness_threshold",
    "curvature_threshold",
    "decay_per_s",
    "shore_depth_m",
    "splash_threshold",
    "advect_strength",
})


def config_to_dict(config: SimulationConfig) -> dict[str, Any]:
    """Serialize a SimulationConfig into a strict JSON-compatible dictionary."""
    return {
        "resolution": int(config.resolution),
        "num_frames": int(config.num_frames),
        "start_frame": int(config.start_frame),
        "fps": float(config.fps),
        "mode": str(config.mode),
        "domain_size_m": float(config.domain_size_m),
        "depth_m": float(config.depth_m),
        "wave_speed_m_s": float(config.wave_speed_m_s),
        "damping_per_s": float(config.damping_per_s),
        "substeps": int(config.substeps),
        "auto_substep": bool(config.auto_substep),
        "loop": bool(config.loop),
        "warmup_frames": int(config.warmup_frames),
        "seed": int(config.seed),
        "ior": float(config.ior),
        "rays_per_cell_axis": int(config.rays_per_cell_axis),
        "dispersion": bool(config.dispersion),
        "dispersion_delta": float(config.dispersion_delta),
        "sun_dir": [float(config.sun_dir[0]), float(config.sun_dir[1]), float(config.sun_dir[2])],
        "blur_px": float(config.blur_px),
        "bit_depth": str(config.bit_depth),
        "compression": str(config.compression),
        "max_dda_steps": int(config.max_dda_steps),
        "max_disk_bytes": None if config.max_disk_bytes is None else int(config.max_disk_bytes),
        "max_ram_bytes": None if config.max_ram_bytes is None else int(config.max_ram_bytes),
        "initial_spectrum": {
            "enabled": bool(config.initial_spectrum.enabled),
            "num_modes": int(config.initial_spectrum.num_modes),
            "max_wavenumber": (
                None
                if config.initial_spectrum.max_wavenumber is None
                else int(config.initial_spectrum.max_wavenumber)
            ),
            "amplitude_m": float(config.initial_spectrum.amplitude_m),
        },
        "rain": {
            "enabled": bool(config.rain.enabled),
            "rate_hz": float(config.rain.rate_hz),
            "radius_m": float(config.rain.radius_m),
            "amplitude_m": float(config.rain.amplitude_m),
        },
        "jet": {
            "enabled": bool(config.jet.enabled),
            "x_m": float(config.jet.x_m),
            "y_m": float(config.jet.y_m),
            "radius_m": float(config.jet.radius_m),
            "amplitude_m": float(config.jet.amplitude_m),
            "freq_hz": float(config.jet.freq_hz),
            "phase_rad": float(config.jet.phase_rad),
        },
        "wake": {
            "enabled": bool(config.wake.enabled),
            "radius_m": float(config.wake.radius_m),
            "amplitude_m": float(config.wake.amplitude_m),
            "waypoints": [
                {
                    "time_norm": float(wp.time_norm),
                    "x_m": float(wp.x_m),
                    "y_m": float(wp.y_m),
                }
                for wp in config.wake.waypoints
            ],
        },
        "foam": {
            "enabled": bool(config.foam.enabled),
            "steepness_threshold": float(config.foam.steepness_threshold),
            "curvature_threshold": float(config.foam.curvature_threshold),
            "decay_per_s": float(config.foam.decay_per_s),
            "shore_depth_m": float(config.foam.shore_depth_m),
            "splash_threshold": float(config.foam.splash_threshold),
            "advect_strength": float(config.foam.advect_strength),
        },
        "caustics_max_peak": (
            None if config.caustics_max_peak is None else float(config.caustics_max_peak)
        ),
        "grazing_blur_scale": bool(config.grazing_blur_scale),
    }


def config_from_dict(data: Mapping[str, Any]) -> SimulationConfig:
    """Deserialize and strictly validate a SimulationConfig from a mapping."""
    _require_mapping_keys("config", data, _TOP_LEVEL_KEYS)
    defaults = SimulationConfig()

    def _get(key: str, default: Any) -> Any:
        return data[key] if key in data else default

    if "initial_spectrum" in data:
        s_raw = data["initial_spectrum"]
        _require_mapping_keys("initial_spectrum", s_raw, _SPECTRUM_KEYS)
        s_def = defaults.initial_spectrum
        spectrum = InitialSpectrumConfig(
            enabled=s_raw.get("enabled", s_def.enabled),
            num_modes=s_raw.get("num_modes", s_def.num_modes),
            max_wavenumber=s_raw.get("max_wavenumber", s_def.max_wavenumber),
            amplitude_m=s_raw.get("amplitude_m", s_def.amplitude_m),
        )
    else:
        spectrum = defaults.initial_spectrum

    if "rain" in data:
        r_raw = data["rain"]
        _require_mapping_keys("rain", r_raw, _RAIN_KEYS)
        r_def = defaults.rain
        rain = EmitterRainConfig(
            enabled=r_raw.get("enabled", r_def.enabled),
            rate_hz=r_raw.get("rate_hz", r_def.rate_hz),
            radius_m=r_raw.get("radius_m", r_def.radius_m),
            amplitude_m=r_raw.get("amplitude_m", r_def.amplitude_m),
        )
    else:
        rain = defaults.rain

    if "jet" in data:
        j_raw = data["jet"]
        _require_mapping_keys("jet", j_raw, _JET_KEYS)
        j_def = defaults.jet
        jet = EmitterJetConfig(
            enabled=j_raw.get("enabled", j_def.enabled),
            x_m=j_raw.get("x_m", j_def.x_m),
            y_m=j_raw.get("y_m", j_def.y_m),
            radius_m=j_raw.get("radius_m", j_def.radius_m),
            amplitude_m=j_raw.get("amplitude_m", j_def.amplitude_m),
            freq_hz=j_raw.get("freq_hz", j_def.freq_hz),
            phase_rad=j_raw.get("phase_rad", j_def.phase_rad),
        )
    else:
        jet = defaults.jet

    if "wake" in data:
        w_raw = data["wake"]
        _require_mapping_keys("wake", w_raw, _WAKE_KEYS)
        w_def = defaults.wake
        if "waypoints" in w_raw:
            raw_wps = w_raw["waypoints"]
            if not isinstance(raw_wps, (list, tuple)):
                raise ConfigValidationError("wake.waypoints must be a list of waypoint mappings.")
            wps: list[EmitterWakeWaypoint] = []
            for idx, item in enumerate(raw_wps):
                _require_mapping_keys(f"wake.waypoints[{idx}]", item, _WAYPOINT_KEYS)
                for req_key in ("time_norm", "x_m", "y_m"):
                    if req_key not in item:
                        raise ConfigValidationError(f"wake.waypoints[{idx}] missing required key {req_key!r}.")
                wps.append(
                    EmitterWakeWaypoint(
                        time_norm=item["time_norm"],
                        x_m=item["x_m"],
                        y_m=item["y_m"],
                    )
                )
            waypoints = tuple(wps)
        else:
            waypoints = w_def.waypoints
        wake = EmitterWakeConfig(
            enabled=w_raw.get("enabled", w_def.enabled),
            radius_m=w_raw.get("radius_m", w_def.radius_m),
            amplitude_m=w_raw.get("amplitude_m", w_def.amplitude_m),
            waypoints=waypoints,
        )
    else:
        wake = defaults.wake

    if "foam" in data:
        f_raw = data["foam"]
        _require_mapping_keys("foam", f_raw, _FOAM_KEYS)
        f_def = defaults.foam
        foam = FoamConfig(
            enabled=f_raw.get("enabled", f_def.enabled),
            steepness_threshold=f_raw.get("steepness_threshold", f_def.steepness_threshold),
            curvature_threshold=f_raw.get("curvature_threshold", f_def.curvature_threshold),
            decay_per_s=f_raw.get("decay_per_s", f_def.decay_per_s),
            shore_depth_m=f_raw.get("shore_depth_m", f_def.shore_depth_m),
            splash_threshold=f_raw.get("splash_threshold", f_def.splash_threshold),
            advect_strength=f_raw.get("advect_strength", f_def.advect_strength),
        )
    else:
        foam = defaults.foam

    raw_sun = _get("sun_dir", defaults.sun_dir)
    if not isinstance(raw_sun, (list, tuple)) or len(raw_sun) != 3:
        raise ConfigValidationError("sun_dir must be a 3-element list or tuple.")
    sun_dir = (raw_sun[0], raw_sun[1], raw_sun[2])

    cfg = SimulationConfig(
        resolution=_get("resolution", defaults.resolution),
        num_frames=_get("num_frames", defaults.num_frames),
        start_frame=_get("start_frame", defaults.start_frame),
        fps=_get("fps", defaults.fps),
        mode=_get("mode", defaults.mode),
        domain_size_m=_get("domain_size_m", defaults.domain_size_m),
        depth_m=_get("depth_m", defaults.depth_m),
        wave_speed_m_s=_get("wave_speed_m_s", defaults.wave_speed_m_s),
        damping_per_s=_get("damping_per_s", defaults.damping_per_s),
        substeps=_get("substeps", defaults.substeps),
        auto_substep=_get("auto_substep", defaults.auto_substep),
        loop=_get("loop", defaults.loop),
        warmup_frames=_get("warmup_frames", defaults.warmup_frames),
        seed=_get("seed", defaults.seed),
        ior=_get("ior", defaults.ior),
        rays_per_cell_axis=_get("rays_per_cell_axis", defaults.rays_per_cell_axis),
        dispersion=_get("dispersion", defaults.dispersion),
        dispersion_delta=_get("dispersion_delta", defaults.dispersion_delta),
        sun_dir=sun_dir,
        blur_px=_get("blur_px", defaults.blur_px),
        bit_depth=_get("bit_depth", defaults.bit_depth),
        compression=_get("compression", defaults.compression),
        max_dda_steps=_get("max_dda_steps", defaults.max_dda_steps),
        max_disk_bytes=_get("max_disk_bytes", defaults.max_disk_bytes),
        max_ram_bytes=_get("max_ram_bytes", defaults.max_ram_bytes),
        initial_spectrum=spectrum,
        rain=rain,
        jet=jet,
        wake=wake,
        foam=foam,
        caustics_max_peak=_get("caustics_max_peak", defaults.caustics_max_peak),
        grazing_blur_scale=_get("grazing_blur_scale", defaults.grazing_blur_scale),
    )
    cfg.validate()
    return cfg
