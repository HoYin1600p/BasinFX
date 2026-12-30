"""Non-exiting CPU command-line interface for hoy-water-caustics."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

sys.dont_write_bytecode = True

from .config import (
    BakeCancelledError,
    ConfigValidationError,
    ExrIOError,
    SimulationConfig,
    SolverNumericalError,
    StrictJsonError,
    WaterCausticsError,
    config_from_dict,
    config_to_dict,
    sun_dir_from_sky_angles,
)
from .exr_io import (
    bake_sequence_to_dir,
    dumps_strict_json,
    loads_strict_json,
    relight_sequence_from_dir,
    write_json_atomic,
)
from .presets import (
    PRESET_NAMES,
    preset_config_dict,
    preset_to_dict,
)


class _CliParseError(Exception):
    """Internal exception raised by the non-exiting argument parser."""


class _NonExitingArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # type: ignore[override]
        raise _CliParseError(message)

    def exit(self, status: int = 0, message: str | None = None) -> None:  # type: ignore[override]
        if message:
            stream = sys.stdout if status == 0 else sys.stderr
            stream.write(message)
        raise _CliParseError(f"__EXIT__:{status}")


def _parse_sun_dir(raw: str) -> list[float]:
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 3:
        raise ConfigValidationError(
            f"--sun-dir must be 3 comma-separated numbers (sx,sy,sz), got {raw!r}"
        )
    try:
        vals = [float(p) for p in parts]
    except ValueError as exc:
        raise ConfigValidationError(f"Invalid float in --sun-dir {raw!r}: {exc}") from exc
    return vals


def _build_parser() -> _NonExitingArgumentParser:
    parser = _NonExitingArgumentParser(
        prog="hoy-water-caustics",
        description="Bake animated water ripples and linear HDR OpenEXR caustics on CPU.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list-presets", help="List built-in water presets as strict JSON.")
    p_list.add_argument("--names-only", action="store_true", help="Output only preset names.")

    p_dump = sub.add_parser("dump-default-config", help="Print or write default config JSON.")
    p_dump.add_argument("--preset", default=None, help="Optional built-in preset name.")
    p_dump.add_argument("--out", default=None, help="Optional destination JSON path.")

    p_val = sub.add_parser("validate-config", help="Validate a config JSON file.")
    p_val.add_argument("--config", required=True, help="Path to config JSON file.")

    p_bake = sub.add_parser("bake", help="Bake height, normal, and caustics EXR sequences.")
    p_bake.add_argument("--config", default=None, help="Optional base config JSON path.")
    p_bake.add_argument("--preset", default=None, help="Optional built-in preset name.")
    p_bake.add_argument(
        "--relight-from",
        default=None,
        help="Relight an existing bake directory with new sun/optics without re-running wave PDE or foam.",
    )
    p_bake.add_argument(
        "--allow-in-place-relight",
        action="store_true",
        help="Allow --relight-from to target the same directory as --out (also requires --overwrite).",
    )
    p_bake.add_argument("--out", required=True, help="Output directory path.")
    p_bake.add_argument("--overwrite", action="store_true", help="Overwrite owned output dir.")
    p_bake.add_argument("--bathymetry", default=None, help="Optional downward depth EXR path.")
    p_bake.add_argument(
        "--surface-height",
        default=None,
        help="Optional signed rest water surface elevation offset EXR path (meters relative to z=0).",
    )
    p_bake.add_argument("--quiet", action="store_true", help="Suppress progress output.")

    p_bake.add_argument("--resolution", type=int, default=None)
    p_bake.add_argument("--num-frames", type=int, default=None)
    p_bake.add_argument("--start-frame", type=int, default=None)
    p_bake.add_argument("--fps", type=float, default=None)
    p_bake.add_argument("--mode", choices=("periodic", "bounded"), default=None)
    p_bake.add_argument("--domain-size", type=float, default=None)
    p_bake.add_argument("--depth", type=float, default=None)
    p_bake.add_argument("--wave-speed", type=float, default=None)
    p_bake.add_argument("--damping", type=float, default=None)
    p_bake.add_argument("--substeps", type=int, default=None)
    p_bake.add_argument("--auto-substep", action=argparse.BooleanOptionalAction, default=None)
    p_bake.add_argument("--loop", action=argparse.BooleanOptionalAction, default=None)
    p_bake.add_argument("--warmup-frames", type=int, default=None)
    p_bake.add_argument("--seed", type=int, default=None)
    p_bake.add_argument("--ior", type=float, default=None)
    p_bake.add_argument("--rays-per-cell", type=int, default=None)
    p_bake.add_argument("--dispersion", action=argparse.BooleanOptionalAction, default=None)
    p_bake.add_argument("--dispersion-delta", type=float, default=None)
    p_bake.add_argument(
        "--sun-dir",
        default=None,
        help="Comma-separated sx,sy,sz downward ray direction (use --sun-dir=-0.61,-0.33,-0.72 with '=' when sx < 0).",
    )
    p_bake.add_argument(
        "--sun-elevation",
        type=float,
        default=None,
        help="Sun elevation in degrees (> 2.866 to 90.0; matches Cycles SkyTexture sun_elevation).",
    )
    p_bake.add_argument(
        "--sun-rotation",
        type=float,
        default=None,
        help="Sun rotation in degrees (matches Cycles SkyTexture sun_rotation; requires --sun-elevation, defaults to 0.0).",
    )
    p_bake.add_argument("--blur-px", type=float, default=None)
    p_bake.add_argument(
        "--caustics-max-peak",
        type=float,
        default=None,
        help="Optional soft-knee HDR caustic peak cap (>= 1.5, e.g. 12.0 for low grazing sun).",
    )
    p_bake.add_argument(
        "--no-caustics-max-peak",
        action="store_true",
        help="Disable/clear any inherited caustics_max_peak soft-knee cap.",
    )
    p_bake.add_argument(
        "--grazing-blur-scale",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Auto-scale Gaussian splat blur_px at low sun elevations (< 45 deg).",
    )
    p_bake.add_argument("--bit-depth", choices=("float32", "float16"), default=None)
    p_bake.add_argument("--compression", choices=("zips", "zip"), default=None)
    p_bake.add_argument("--max-dda-steps", type=int, default=None)

    p_bake.add_argument("--spectrum", action=argparse.BooleanOptionalAction, default=None)
    p_bake.add_argument("--spectrum-modes", type=int, default=None)
    p_bake.add_argument("--spectrum-max-k", type=int, default=None)
    p_bake.add_argument("--spectrum-amp", type=float, default=None)

    p_bake.add_argument("--rain", action=argparse.BooleanOptionalAction, default=None)
    p_bake.add_argument("--rain-rate", type=float, default=None)
    p_bake.add_argument("--rain-radius", type=float, default=None)
    p_bake.add_argument("--rain-amp", type=float, default=None)

    p_bake.add_argument("--jet", action=argparse.BooleanOptionalAction, default=None)
    p_bake.add_argument("--jet-x", type=float, default=None)
    p_bake.add_argument("--jet-y", type=float, default=None)
    p_bake.add_argument("--jet-radius", type=float, default=None)
    p_bake.add_argument("--jet-amp", type=float, default=None)
    p_bake.add_argument("--jet-freq", type=float, default=None)
    p_bake.add_argument("--jet-phase", type=float, default=None)

    p_bake.add_argument("--no-wake", action="store_true", help="Disable wake emitter.")
    p_bake.add_argument(
        "--wake-json",
        default=None,
        help="Strict JSON array of [time_norm, x_m, y_m] or waypoint objects; enables wake.",
    )
    p_bake.add_argument("--wake-radius", type=float, default=None)
    p_bake.add_argument("--wake-amp", type=float, default=None)

    p_bake.add_argument("--foam", action=argparse.BooleanOptionalAction, default=None)
    p_bake.add_argument("--foam-steepness", type=float, default=None)
    p_bake.add_argument("--foam-curvature", type=float, default=None)
    p_bake.add_argument("--foam-decay", type=float, default=None)
    p_bake.add_argument("--foam-shore-depth", type=float, default=None)
    p_bake.add_argument("--foam-splash-threshold", type=float, default=None)
    p_bake.add_argument("--foam-advect", type=float, default=None)

    return parser


def _load_config_file(path: str | Path) -> dict[str, Any]:
    src = Path(path)
    if not src.exists():
        raise ConfigValidationError(f"Config file not found: {src}")
    data = loads_strict_json(src.read_bytes())
    if not isinstance(data, dict):
        raise ConfigValidationError(f"Config JSON root must be an object: {src}")
    return data


def _parse_wake_waypoints(raw_json: str) -> list[dict[str, float]]:
    parsed = loads_strict_json(raw_json)
    if not isinstance(parsed, list):
        raise ConfigValidationError("--wake-json must be a JSON array of waypoints")
    waypoints: list[dict[str, float]] = []
    for idx, item in enumerate(parsed):
        if isinstance(item, list) and len(item) == 3:
            waypoints.append(
                {
                    "time_norm": item[0],
                    "x_m": item[1],
                    "y_m": item[2],
                }
            )
        elif isinstance(item, dict):
            waypoints.append(item)
        else:
            raise ConfigValidationError(
                f"Invalid wake waypoint at index {idx}: expected [t, x, y] or object"
            )
    return waypoints


def _resolve_sun_dir_args(args: argparse.Namespace) -> list[float] | None:
    has_vec = args.sun_dir is not None
    has_elev = args.sun_elevation is not None
    has_rot = args.sun_rotation is not None
    if has_vec and (has_elev or has_rot):
        raise ConfigValidationError(
            "Cannot combine --sun-dir with --sun-elevation or --sun-rotation."
        )
    if has_rot and not has_elev:
        raise ConfigValidationError("--sun-rotation requires --sun-elevation.")
    if has_vec:
        return _parse_sun_dir(args.sun_dir)
    if has_elev:
        rot = 0.0 if args.sun_rotation is None else args.sun_rotation
        return list(sun_dir_from_sky_angles(args.sun_elevation, rot))
    return None


_RELIGHT_DISALLOWED_FLAGS: tuple[tuple[str, str], ...] = (
    ("preset", "--preset"),
    ("config", "--config"),
    ("surface_height", "--surface-height"),
    ("resolution", "--resolution"),
    ("num_frames", "--num-frames"),
    ("start_frame", "--start-frame"),
    ("fps", "--fps"),
    ("mode", "--mode"),
    ("domain_size", "--domain-size"),
    ("wave_speed", "--wave-speed"),
    ("damping", "--damping"),
    ("substeps", "--substeps"),
    ("auto_substep", "--auto-substep"),
    ("loop", "--loop"),
    ("warmup_frames", "--warmup-frames"),
    ("seed", "--seed"),
    ("spectrum", "--spectrum"),
    ("spectrum_modes", "--spectrum-modes"),
    ("spectrum_max_k", "--spectrum-max-k"),
    ("spectrum_amp", "--spectrum-amp"),
    ("rain", "--rain"),
    ("rain_rate", "--rain-rate"),
    ("rain_radius", "--rain-radius"),
    ("rain_amp", "--rain-amp"),
    ("jet", "--jet"),
    ("jet_x", "--jet-x"),
    ("jet_y", "--jet-y"),
    ("jet_radius", "--jet-radius"),
    ("jet_amp", "--jet-amp"),
    ("jet_freq", "--jet-freq"),
    ("jet_phase", "--jet-phase"),
    ("wake_json", "--wake-json"),
    ("wake_radius", "--wake-radius"),
    ("wake_amp", "--wake-amp"),
    ("foam_steepness", "--foam-steepness"),
    ("foam_curvature", "--foam-curvature"),
    ("foam_decay", "--foam-decay"),
    ("foam_shore_depth", "--foam-shore-depth"),
    ("foam_splash_threshold", "--foam-splash-threshold"),
    ("foam_advect", "--foam-advect"),
)


def _apply_bake_overrides(base: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    cfg = dict(base)
    for section in ("initial_spectrum", "rain", "jet", "wake", "foam"):
        if section in cfg:
            sub = cfg[section]
            if not isinstance(sub, Mapping):
                raise ConfigValidationError(
                    f"Config section {section!r} must be a JSON object, got {type(sub).__name__}"
                )
            cfg[section] = dict(sub)
        else:
            cfg[section] = {}

    scalar_map = {
        "resolution": "resolution",
        "num_frames": "num_frames",
        "start_frame": "start_frame",
        "fps": "fps",
        "mode": "mode",
        "domain_size": "domain_size_m",
        "depth": "depth_m",
        "wave_speed": "wave_speed_m_s",
        "damping": "damping_per_s",
        "substeps": "substeps",
        "auto_substep": "auto_substep",
        "loop": "loop",
        "warmup_frames": "warmup_frames",
        "seed": "seed",
        "ior": "ior",
        "rays_per_cell": "rays_per_cell_axis",
        "dispersion": "dispersion",
        "dispersion_delta": "dispersion_delta",
        "blur_px": "blur_px",
        "caustics_max_peak": "caustics_max_peak",
        "grazing_blur_scale": "grazing_blur_scale",
        "bit_depth": "bit_depth",
        "compression": "compression",
        "max_dda_steps": "max_dda_steps",
    }
    for attr, key in scalar_map.items():
        val = getattr(args, attr)
        if val is not None:
            cfg[key] = val

    if args.caustics_max_peak is not None and args.no_caustics_max_peak:
        raise ConfigValidationError(
            "Cannot combine --caustics-max-peak with --no-caustics-max-peak."
        )
    if args.no_caustics_max_peak:
        cfg["caustics_max_peak"] = None

    resolved_sun = _resolve_sun_dir_args(args)
    if resolved_sun is not None:
        cfg["sun_dir"] = resolved_sun

    if args.spectrum is not None:
        cfg["initial_spectrum"]["enabled"] = bool(args.spectrum)
    if args.spectrum_modes is not None:
        cfg["initial_spectrum"]["num_modes"] = args.spectrum_modes
    if args.spectrum_max_k is not None:
        cfg["initial_spectrum"]["max_wavenumber"] = args.spectrum_max_k
    if args.spectrum_amp is not None:
        cfg["initial_spectrum"]["amplitude_m"] = args.spectrum_amp

    if args.rain is not None:
        cfg["rain"]["enabled"] = bool(args.rain)
    if args.rain_rate is not None:
        cfg["rain"]["rate_hz"] = args.rain_rate
    if args.rain_radius is not None:
        cfg["rain"]["radius_m"] = args.rain_radius
    if args.rain_amp is not None:
        cfg["rain"]["amplitude_m"] = args.rain_amp

    if args.jet is not None:
        cfg["jet"]["enabled"] = bool(args.jet)
    if args.jet_x is not None:
        cfg["jet"]["x_m"] = args.jet_x
    if args.jet_y is not None:
        cfg["jet"]["y_m"] = args.jet_y
    if args.jet_radius is not None:
        cfg["jet"]["radius_m"] = args.jet_radius
    if args.jet_amp is not None:
        cfg["jet"]["amplitude_m"] = args.jet_amp
    if args.jet_freq is not None:
        cfg["jet"]["freq_hz"] = args.jet_freq
    if args.jet_phase is not None:
        cfg["jet"]["phase_rad"] = args.jet_phase

    if args.wake_json is not None and args.no_wake:
        raise ConfigValidationError("Cannot combine --wake-json with --no-wake")
    if args.no_wake:
        cfg["wake"]["enabled"] = False
    if args.wake_json is not None:
        cfg["wake"]["waypoints"] = _parse_wake_waypoints(args.wake_json)
        cfg["wake"]["enabled"] = True
    if args.wake_radius is not None:
        cfg["wake"]["radius_m"] = args.wake_radius
    if args.wake_amp is not None:
        cfg["wake"]["amplitude_m"] = args.wake_amp

    if args.foam is not None:
        cfg["foam"]["enabled"] = bool(args.foam)
    if args.foam_steepness is not None:
        cfg["foam"]["steepness_threshold"] = args.foam_steepness
    if args.foam_curvature is not None:
        cfg["foam"]["curvature_threshold"] = args.foam_curvature
    if args.foam_decay is not None:
        cfg["foam"]["decay_per_s"] = args.foam_decay
    if args.foam_shore_depth is not None:
        cfg["foam"]["shore_depth_m"] = args.foam_shore_depth
    if args.foam_splash_threshold is not None:
        cfg["foam"]["splash_threshold"] = args.foam_splash_threshold
    if args.foam_advect is not None:
        cfg["foam"]["advect_strength"] = args.foam_advect

    return cfg


def main(argv: Sequence[str] | None = None) -> int:
    """Execute CLI subcommand and return exact process exit code (0, 1, 2, 3, 4, 130)."""
    # Restrict GPU visibility strictly during CLI execution (never on module import)
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

    parser = _build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except _CliParseError as exc:
        msg = str(exc)
        if msg.startswith("__EXIT__:"):
            code = int(msg.split(":", 1)[1])
            return 0 if code == 0 else 2
        print(f"CLI error: {msg}", file=sys.stderr)
        return 2

    try:
        if args.command == "list-presets":
            payload: Any = (
                list(PRESET_NAMES)
                if args.names_only
                else [preset_to_dict(name) for name in PRESET_NAMES]
            )
            sys.stdout.write(dumps_strict_json(payload) + "\n")
            return 0

        if args.command == "dump-default-config":
            default_dict = (
                preset_config_dict(args.preset)
                if args.preset is not None
                else config_to_dict(SimulationConfig())
            )
            if args.out is not None:
                write_json_atomic(args.out, default_dict)
            else:
                sys.stdout.write(dumps_strict_json(default_dict) + "\n")
            return 0

        if args.command == "validate-config":
            raw_dict = _load_config_file(args.config)
            cfg = config_from_dict(raw_dict)
            stepping = cfg.validate()
            est = cfg.estimate_resources()
            summary = {
                "valid": True,
                "stepping": {
                    "dx_m": stepping.dx_m,
                    "dt_frame_s": stepping.dt_frame_s,
                    "effective_substeps": stepping.effective_substeps,
                    "dt_sub_s": stepping.dt_sub_s,
                    "courant": stepping.courant,
                    "cycle_substeps": stepping.cycle_substeps,
                    "warmup_substeps": stepping.warmup_substeps,
                },
                "resources": {
                    "expected_rain_events": est.expected_rain_events,
                    "estimated_ram_bytes": est.estimated_ram_bytes,
                    "raw_pixel_bytes": est.raw_pixel_bytes,
                    "estimated_disk_bytes": est.estimated_disk_bytes,
                },
            }
            sys.stdout.write(dumps_strict_json(summary) + "\n")
            return 0

        if args.command == "bake":
            progress_cb = None
            if not args.quiet:
                last_pct = [-1]

                def _progress(done: int, total: int) -> None:
                    pct = int((100 * done) / max(1, total))
                    if pct >= last_pct[0] + 10 or done >= total:
                        last_pct[0] = pct
                        print(f"[{pct:3d}%] {done}/{total}", file=sys.stderr, flush=True)

                progress_cb = _progress

            warnings_out: list[str] = []
            if args.relight_from is not None:
                bad_flags: list[str] = []
                for attr, flag in _RELIGHT_DISALLOWED_FLAGS:
                    val = getattr(args, attr)
                    if val is not None:
                        if val is False and flag.startswith("--"):
                            bad_flags.append(f"--no-{flag[2:]}")
                        else:
                            bad_flags.append(flag)
                if args.no_wake:
                    bad_flags.append("--no-wake")
                if bad_flags:
                    raise ConfigValidationError(
                        f"Cannot combine --relight-from with wave/domain/emitter/config flag(s): "
                        f"{', '.join(bad_flags)}."
                    )
                if args.caustics_max_peak is not None and args.no_caustics_max_peak:
                    raise ConfigValidationError(
                        "Cannot combine --caustics-max-peak with --no-caustics-max-peak."
                    )
                resolved_sun = _resolve_sun_dir_args(args)
                relight_overrides: dict[str, Any] = {}
                relight_map = {
                    "depth": "depth_m",
                    "ior": "ior",
                    "rays_per_cell": "rays_per_cell_axis",
                    "dispersion": "dispersion",
                    "dispersion_delta": "dispersion_delta",
                    "blur_px": "blur_px",
                    "caustics_max_peak": "caustics_max_peak",
                    "grazing_blur_scale": "grazing_blur_scale",
                    "bit_depth": "bit_depth",
                    "compression": "compression",
                    "max_dda_steps": "max_dda_steps",
                }
                for attr, key in relight_map.items():
                    val = getattr(args, attr)
                    if val is not None:
                        relight_overrides[key] = val
                if args.no_caustics_max_peak:
                    relight_overrides["caustics_max_peak"] = None
                manifest = relight_sequence_from_dir(
                    args.relight_from,
                    args.out,
                    sun_dir=resolved_sun,
                    overrides=relight_overrides or None,
                    overwrite=bool(args.overwrite),
                    allow_in_place=bool(args.allow_in_place_relight),
                    bathymetry_path=args.bathymetry,
                    include_foam=args.foam,
                    progress_cb=progress_cb,
                    warnings_out=warnings_out,
                )
            else:
                if args.allow_in_place_relight:
                    raise ConfigValidationError(
                        "--allow-in-place-relight requires --relight-from."
                    )
                if args.preset is not None and args.config is not None:
                    raise ConfigValidationError(
                        "Cannot combine --preset with --config; use --preset with CLI flag overrides, "
                        "or export a base JSON via dump-default-config --preset."
                    )
                if args.preset is not None:
                    base_dict = preset_config_dict(args.preset)
                elif args.config is not None:
                    base_dict = _load_config_file(args.config)
                else:
                    base_dict = config_to_dict(SimulationConfig())
                merged = _apply_bake_overrides(base_dict, args)
                cfg = config_from_dict(merged)
                manifest = bake_sequence_to_dir(
                    cfg,
                    args.out,
                    overwrite=bool(args.overwrite),
                    bathymetry_path=args.bathymetry,
                    surface_height_path=args.surface_height,
                    config_source_path=args.config,
                    progress_cb=progress_cb,
                    warnings_out=warnings_out,
                )

            for w in warnings_out:
                print(f"Warning: {w}", file=sys.stderr, flush=True)
            if not args.quiet:
                sys.stdout.write(
                    dumps_strict_json(
                        {
                            "generation_id": manifest["generation_id"],
                            "out_dir": str(Path(args.out).resolve()),
                            "num_frames": manifest["files"]["num_frames"],
                        }
                    )
                    + "\n"
                )
            return 0

        print(f"Unknown command: {args.command!r}", file=sys.stderr)
        return 2

    except BakeCancelledError as exc:
        print(f"Cancelled: {exc}", file=sys.stderr)
        return 130
    except KeyboardInterrupt:
        print("Cancelled by keyboard interrupt.", file=sys.stderr)
        return 130
    except (ConfigValidationError, StrictJsonError) as exc:
        print(f"Validation error: {exc}", file=sys.stderr)
        return 2
    except ExrIOError as exc:
        print(f"I/O error: {exc}", file=sys.stderr)
        return 3
    except SolverNumericalError as exc:
        print(f"Numerical error: {exc}", file=sys.stderr)
        return 4
    except WaterCausticsError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Unexpected error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
