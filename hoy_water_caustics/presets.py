"""Curated named water simulation and Cycles lookdev presets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .config import (
    ConfigValidationError,
    EmitterJetConfig,
    EmitterRainConfig,
    EmitterWakeConfig,
    EmitterWakeWaypoint,
    FoamConfig,
    InitialSpectrumConfig,
    SimulationConfig,
    config_to_dict,
)

__all__ = [
    "LookdevPreset",
    "WaterPreset",
    "PRESET_NAMES",
    "list_presets",
    "get_preset",
    "lookdev_to_dict",
    "preset_to_dict",
    "preset_config_dict",
]


@dataclass(frozen=True)
class LookdevPreset:
    """Blender Cycles shader and gobo lookdev defaults paired with a simulation preset."""

    projection_mode: str = "GOBO_PLUS_ABSORPTION"
    caustic_strength: float = 1.0
    absorption_rgb: tuple[float, float, float] = (0.22, 0.055, 0.035)
    absorption_density: float = 1.0
    use_true_displacement: bool = False
    gobo_spread_deg: float = 0.25
    gobo_auto_sharpness: bool = True


@dataclass(frozen=True)
class WaterPreset:
    """Named water preset bundling a validated SimulationConfig and LookdevPreset."""

    name: str
    label: str
    description: str
    config: SimulationConfig
    lookdev: LookdevPreset


_PRESETS: tuple[WaterPreset, ...] = (
    WaterPreset(
        name="calm_pool",
        label="Calm Pool",
        description="Gentle periodic swimming pool shimmer with crisp unclipped caustics.",
        config=SimulationConfig(
            mode="periodic",
            domain_size_m=4.0,
            depth_m=1.4,
            wave_speed_m_s=1.1,
            damping_per_s=0.65,
            dispersion=False,
            initial_spectrum=InitialSpectrumConfig(
                enabled=True,
                num_modes=16,
                amplitude_m=0.010,
            ),
            rain=EmitterRainConfig(enabled=False),
        ),
        lookdev=LookdevPreset(
            projection_mode="GOBO_PLUS_ABSORPTION",
            caustic_strength=1.0,
            absorption_rgb=(0.22, 0.055, 0.035),
            absorption_density=1.0,
            use_true_displacement=False,
            gobo_spread_deg=0.25,
            gobo_auto_sharpness=True,
        ),
    ),
    WaterPreset(
        name="tropical_lagoon",
        label="Tropical Lagoon",
        description="Wider turquoise lagoon swells with gentle RGB IOR-offset caustic dispersion.",
        config=SimulationConfig(
            mode="periodic",
            domain_size_m=8.0,
            depth_m=1.8,
            wave_speed_m_s=1.35,
            damping_per_s=0.45,
            dispersion=True,
            dispersion_delta=0.0045,
            blur_px=0.55,
            initial_spectrum=InitialSpectrumConfig(
                enabled=True,
                num_modes=24,
                amplitude_m=0.022,
            ),
            rain=EmitterRainConfig(enabled=False),
            foam=FoamConfig(
                enabled=False,
                steepness_threshold=0.14,
                curvature_threshold=0.85,
                decay_per_s=1.5,
                shore_depth_m=0.22,
                splash_threshold=0.25,
            ),
        ),
        lookdev=LookdevPreset(
            projection_mode="GOBO_PLUS_ABSORPTION",
            caustic_strength=1.0,
            absorption_rgb=(0.30, 0.065, 0.045),
            absorption_density=0.85,
            use_true_displacement=False,
            gobo_spread_deg=0.25,
            gobo_auto_sharpness=True,
        ),
    ),
    WaterPreset(
        name="rainstorm",
        label="Rainstorm",
        description="Dense overlapping raindrop impacts on a darker periodic pool surface.",
        config=SimulationConfig(
            mode="periodic",
            domain_size_m=4.0,
            depth_m=1.2,
            wave_speed_m_s=1.15,
            damping_per_s=0.85,
            dispersion=False,
            initial_spectrum=InitialSpectrumConfig(
                enabled=True,
                num_modes=10,
                amplitude_m=0.008,
            ),
            rain=EmitterRainConfig(
                enabled=True,
                rate_hz=18.0,
                radius_m=0.075,
                amplitude_m=0.22,
            ),
            foam=FoamConfig(
                enabled=False,
                steepness_threshold=0.09,
                curvature_threshold=2.0,
                decay_per_s=1.6,
                shore_depth_m=0.15,
                splash_threshold=0.18,
            ),
        ),
        lookdev=LookdevPreset(
            projection_mode="GOBO_PLUS_ABSORPTION",
            caustic_strength=0.95,
            absorption_rgb=(0.26, 0.12, 0.09),
            absorption_density=1.1,
            use_true_displacement=False,
            gobo_spread_deg=0.25,
            gobo_auto_sharpness=True,
        ),
    ),
    WaterPreset(
        name="fountain_plunge",
        label="Fountain & Plunge Basin",
        description="Bounded reflecting basin driven by a central oscillating fountain jet.",
        config=SimulationConfig(
            mode="bounded",
            domain_size_m=3.2,
            depth_m=1.1,
            wave_speed_m_s=1.05,
            damping_per_s=0.75,
            dispersion=True,
            dispersion_delta=0.004,
            initial_spectrum=InitialSpectrumConfig(
                enabled=True,
                num_modes=8,
                amplitude_m=0.006,
            ),
            rain=EmitterRainConfig(enabled=False),
            jet=EmitterJetConfig(
                enabled=True,
                x_m=0.0,
                y_m=0.0,
                radius_m=0.14,
                amplitude_m=0.22,
                freq_hz=2.5,
                phase_rad=0.0,
            ),
            foam=FoamConfig(
                enabled=False,
                steepness_threshold=0.04,
                curvature_threshold=0.8,
                decay_per_s=1.4,
                shore_depth_m=0.18,
                splash_threshold=0.15,
            ),
        ),
        lookdev=LookdevPreset(
            projection_mode="GOBO_PLUS_ABSORPTION",
            caustic_strength=1.0,
            absorption_rgb=(0.20, 0.055, 0.035),
            absorption_density=1.05,
            use_true_displacement=False,
            gobo_spread_deg=0.25,
            gobo_auto_sharpness=True,
        ),
    ),
    WaterPreset(
        name="hot_tub",
        label="Hot Tub / Spa",
        description="Lively bounded spa combining bubbly rain-like agitation with a side jet.",
        config=SimulationConfig(
            mode="bounded",
            domain_size_m=2.2,
            depth_m=0.95,
            wave_speed_m_s=1.0,
            damping_per_s=0.95,
            dispersion=False,
            initial_spectrum=InitialSpectrumConfig(
                enabled=True,
                num_modes=14,
                amplitude_m=0.014,
            ),
            rain=EmitterRainConfig(
                enabled=True,
                rate_hz=12.0,
                radius_m=0.06,
                amplitude_m=0.14,
            ),
            jet=EmitterJetConfig(
                enabled=True,
                x_m=0.35,
                y_m=-0.25,
                radius_m=0.12,
                amplitude_m=0.18,
                freq_hz=3.2,
                phase_rad=0.0,
            ),
            foam=FoamConfig(
                enabled=False,
                steepness_threshold=0.14,
                curvature_threshold=3.0,
                decay_per_s=1.4,
                shore_depth_m=0.18,
                splash_threshold=0.22,
            ),
        ),
        lookdev=LookdevPreset(
            projection_mode="GOBO_PLUS_ABSORPTION",
            caustic_strength=0.95,
            absorption_rgb=(0.18, 0.06, 0.045),
            absorption_density=0.95,
            use_true_displacement=False,
            gobo_spread_deg=0.25,
            gobo_auto_sharpness=True,
        ),
    ),
    WaterPreset(
        name="swimmer_wake",
        label="Swimmer Wake",
        description="Looping S-curve wake moving cleanly through calm periodic pool water.",
        config=SimulationConfig(
            mode="periodic",
            domain_size_m=6.0,
            depth_m=1.5,
            wave_speed_m_s=1.15,
            damping_per_s=0.60,
            dispersion=False,
            initial_spectrum=InitialSpectrumConfig(
                enabled=True,
                num_modes=12,
                amplitude_m=0.008,
            ),
            rain=EmitterRainConfig(enabled=False),
            wake=EmitterWakeConfig(
                enabled=True,
                radius_m=0.22,
                amplitude_m=0.26,
                waypoints=(
                    EmitterWakeWaypoint(0.0, -1.8, -0.3),
                    EmitterWakeWaypoint(0.25, 0.0, 0.35),
                    EmitterWakeWaypoint(0.5, 1.8, -0.25),
                    EmitterWakeWaypoint(0.75, 0.0, -0.35),
                    EmitterWakeWaypoint(1.0, -1.8, -0.3),
                ),
            ),
            foam=FoamConfig(
                enabled=False,
                steepness_threshold=0.06,
                curvature_threshold=1.0,
                decay_per_s=1.2,
                shore_depth_m=0.15,
                splash_threshold=0.20,
            ),
        ),
        lookdev=LookdevPreset(
            projection_mode="GOBO_PLUS_ABSORPTION",
            caustic_strength=1.0,
            absorption_rgb=(0.22, 0.055, 0.035),
            absorption_density=1.0,
            use_true_displacement=False,
            gobo_spread_deg=0.25,
            gobo_auto_sharpness=True,
        ),
    ),
    WaterPreset(
        name="shallow_cove",
        label="Shallow Sandy Cove",
        description="Bright shallow shoreline shimmer with dispersive shader-projected caustics.",
        config=SimulationConfig(
            mode="periodic",
            domain_size_m=5.0,
            depth_m=0.65,
            wave_speed_m_s=0.90,
            damping_per_s=0.50,
            dispersion=True,
            dispersion_delta=0.005,
            blur_px=0.50,
            initial_spectrum=InitialSpectrumConfig(
                enabled=True,
                num_modes=20,
                amplitude_m=0.014,
            ),
            rain=EmitterRainConfig(enabled=False),
            foam=FoamConfig(
                enabled=False,
                steepness_threshold=0.14,
                curvature_threshold=1.35,
                decay_per_s=1.6,
                shore_depth_m=0.25,
                splash_threshold=0.25,
            ),
        ),
        lookdev=LookdevPreset(
            projection_mode="SHADER_PROJECTION",
            caustic_strength=1.0,
            absorption_rgb=(0.18, 0.05, 0.04),
            absorption_density=0.75,
            use_true_displacement=False,
            gobo_spread_deg=0.25,
            gobo_auto_sharpness=True,
        ),
    ),
    WaterPreset(
        name="murky_pond",
        label="Murky Garden Pond",
        description="Softly damped bounded pond with olive-green absorption and light drizzle.",
        config=SimulationConfig(
            mode="bounded",
            domain_size_m=5.0,
            depth_m=1.6,
            wave_speed_m_s=0.75,
            damping_per_s=0.90,
            dispersion=False,
            blur_px=1.2,
            initial_spectrum=InitialSpectrumConfig(
                enabled=True,
                num_modes=12,
                amplitude_m=0.009,
            ),
            rain=EmitterRainConfig(
                enabled=True,
                rate_hz=2.5,
                radius_m=0.10,
                amplitude_m=0.12,
            ),
            foam=FoamConfig(
                enabled=False,
                steepness_threshold=0.14,
                curvature_threshold=2.0,
                decay_per_s=1.5,
                shore_depth_m=0.16,
                splash_threshold=0.28,
            ),
        ),
        lookdev=LookdevPreset(
            projection_mode="GOBO_PLUS_ABSORPTION",
            caustic_strength=0.45,
            absorption_rgb=(0.48, 0.28, 0.55),
            absorption_density=1.8,
            use_true_displacement=False,
            gobo_spread_deg=0.35,
            gobo_auto_sharpness=True,
        ),
    ),
)

_PRESETS_BY_NAME: dict[str, WaterPreset] = {p.name: p for p in _PRESETS}
PRESET_NAMES: tuple[str, ...] = tuple(p.name for p in _PRESETS)


def list_presets() -> tuple[WaterPreset, ...]:
    """Return all built-in water presets in canonical display order."""
    return _PRESETS


def get_preset(name: str) -> WaterPreset:
    """Look up a built-in preset by name (trimmed, case-insensitive)."""
    if not isinstance(name, str):
        raise ConfigValidationError(
            f"Preset name must be a string (got {type(name).__name__})."
        )
    key = name.strip().lower()
    preset = _PRESETS_BY_NAME.get(key)
    if preset is None:
        valid = ", ".join(PRESET_NAMES)
        raise ConfigValidationError(f"Unknown water preset {name!r}. Valid presets: {valid}.")
    return preset


def lookdev_to_dict(lookdev: LookdevPreset) -> dict[str, Any]:
    """Convert a LookdevPreset to a strict JSON-serializable dictionary."""
    return {
        "projection_mode": lookdev.projection_mode,
        "caustic_strength": float(lookdev.caustic_strength),
        "absorption_rgb": [float(c) for c in lookdev.absorption_rgb],
        "absorption_density": float(lookdev.absorption_density),
        "use_true_displacement": bool(lookdev.use_true_displacement),
        "gobo_spread_deg": float(lookdev.gobo_spread_deg),
        "gobo_auto_sharpness": bool(lookdev.gobo_auto_sharpness),
    }


def preset_config_dict(name: str) -> dict[str, Any]:
    """Return a mutable strict-JSON config dict for the named preset."""
    return config_to_dict(get_preset(name).config)


def preset_to_dict(name: str) -> dict[str, Any]:
    """Return full preset metadata, simulation config, and lookdev defaults as a dict."""
    preset = get_preset(name)
    return {
        "name": preset.name,
        "label": preset.label,
        "description": preset.description,
        "config": config_to_dict(preset.config),
        "lookdev": lookdev_to_dict(preset.lookdev),
    }
