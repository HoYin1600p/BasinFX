"""Strict RFC-8259 JSON utilities and versioned manifest handling."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import uuid
from pathlib import Path
from typing import Any, Mapping, Sequence

from .config import (
    CAUSTICS_PEAK_WARN_THRESHOLD,
    MAX_FRAMES,
    ExrIOError,
    OutputDirectoryUnsafeError,
    ResourceEstimate,
    ResolvedStepping,
    SimulationConfig,
    StrictJsonError,
    config_to_dict,
)

GENERATOR_NAME: str = "hoy-water-caustics"
MANIFEST_SCHEMA_VERSION: str = "1.0"
MAX_MANIFEST_BYTES: int = 32 * 1024 * 1024
MAX_START_FRAME: int = 1_000_000
HEIGHT_PATTERN: str = "height_%04d.exr"
NORMAL_PATTERN: str = "normal_%04d.exr"
CAUSTICS_PATTERN: str = "caustics_%04d.exr"
FOAM_PATTERN: str = "foam_%04d.exr"
SURFACE_HEIGHT_FILENAME: str = "surface_height.exr"

_UTF8_BOM_BYTES: bytes = b"\xef\xbb\xbf"
_HEX32_RE = re.compile(r"^[0-9a-f]{32}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_IO_REPARSE_TAG_SYMLINK = 0xA000000C
_IO_REPARSE_TAG_MOUNT_POINT = 0xA0000003
_FILE_ATTRIBUTE_REPARSE_POINT = 0x0400


def compute_file_sha256(path: str | Path) -> str:
    """Return lowercase hex SHA-256 digest of a regular file, raising ExrIOError on I/O errors."""
    src = Path(path)
    try:
        st_before = os.stat(src)
    except OSError as exc:
        raise ExrIOError(f"Cannot stat file for SHA-256: {src}: {exc}") from exc
    if not stat.S_ISREG(st_before.st_mode):
        raise ExrIOError(f"Path for SHA-256 is not a regular file: {src}")

    digest = hashlib.sha256()
    total_bytes = 0
    try:
        with open(src, "rb") as fh:
            st_open = os.fstat(fh.fileno())
            if not stat.S_ISREG(st_open.st_mode):
                raise ExrIOError(f"Path for SHA-256 is not a regular file: {src}")
            sig_open = (st_open.st_size, st_open.st_mtime_ns, st_open.st_ino)
            while True:
                chunk = fh.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
                total_bytes += len(chunk)
            st_after = os.fstat(fh.fileno())
            sig_after = (st_after.st_size, st_after.st_mtime_ns, st_after.st_ino)
    except ExrIOError:
        raise
    except OSError as exc:
        raise ExrIOError(f"Failed to read file for SHA-256: {src}: {exc}") from exc

    if sig_after != sig_open or total_bytes != st_open.st_size:
        raise ExrIOError(f"File changed while computing SHA-256: {src}")
    return digest.hexdigest()


def reconstruct_loop_diagnostics(raw: Mapping[str, Any] | None, loop_enabled: bool) -> Any:
    """Rebuild a real LoopDiagnostics dataclass instance from a manifest dict."""
    from .solver import LoopDiagnostics

    if raw is None:
        return LoopDiagnostics(
            enabled=bool(loop_enabled),
            forced_state_rel_diff=None,
            forced_state_abs_rms=None,
            forced_converged=True,
            warning=None,
            total_midpoint_rms_ratio=None,
            seam_step_ratio=None,
        )
    if not isinstance(raw, Mapping):
        raise OutputDirectoryUnsafeError(
            f"Manifest stats.loop_diagnostics must be an object, got {type(raw).__name__}"
        )
    enabled = raw.get("enabled", loop_enabled)
    forced_converged = raw.get("forced_converged", True)
    if not isinstance(enabled, bool):
        raise OutputDirectoryUnsafeError(
            f"loop_diagnostics.enabled must be bool, got {enabled!r}"
        )
    if not isinstance(forced_converged, bool):
        raise OutputDirectoryUnsafeError(
            f"loop_diagnostics.forced_converged must be bool, got {forced_converged!r}"
        )
    warning_val = raw.get("warning")
    if warning_val is not None and not isinstance(warning_val, str):
        raise OutputDirectoryUnsafeError(
            f"loop_diagnostics.warning must be str or null, got {type(warning_val).__name__}"
        )

    def _opt_f(key: str) -> float | None:
        val = raw.get(key)
        if val is None:
            return None
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise OutputDirectoryUnsafeError(
                f"loop_diagnostics.{key} must be finite number or null, got {val!r}"
            )
        return float(val)

    return LoopDiagnostics(
        enabled=enabled,
        forced_state_rel_diff=_opt_f("forced_state_rel_diff"),
        forced_state_abs_rms=_opt_f("forced_state_abs_rms"),
        forced_converged=forced_converged,
        warning=warning_val,
        total_midpoint_rms_ratio=_opt_f("total_midpoint_rms_ratio"),
        seam_step_ratio=_opt_f("seam_step_ratio"),
    )


def _reject_constant(token: str) -> Any:
    raise StrictJsonError(f"Non-standard JSON constant is forbidden: {token!r}")


def _parse_finite_float(token: str) -> float:
    try:
        value = float(token)
    except ValueError as exc:
        raise StrictJsonError(f"Invalid JSON float token: {token!r}") from exc
    if not math.isfinite(value):
        raise StrictJsonError(f"JSON float overflows to non-finite value: {token!r}")
    return value


def _no_duplicate_keys_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise StrictJsonError(f"Duplicate JSON object key: {key!r}")
        obj[key] = value
    return obj


def loads_strict_json(raw: str | bytes, *, max_bytes: int = MAX_MANIFEST_BYTES) -> Any:
    """Parse strict RFC-8259 JSON rejecting BOM, NaN/Inf, float overflow, and duplicate keys."""
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
        raise StrictJsonError(f"max_bytes must be a positive int, got {max_bytes!r}")

    if isinstance(raw, (bytes, bytearray, memoryview)):
        raw_bytes = bytes(raw)
        if len(raw_bytes) > max_bytes:
            raise StrictJsonError(
                f"JSON payload size {len(raw_bytes)} exceeds limit {max_bytes}"
            )
        if raw_bytes.startswith(_UTF8_BOM_BYTES):
            raise StrictJsonError("UTF-8 BOM is forbidden in strict JSON")
        try:
            text = raw_bytes.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise StrictJsonError(f"Invalid UTF-8 in JSON payload: {exc}") from exc
    elif isinstance(raw, str):
        if raw.startswith("\ufeff"):
            raise StrictJsonError("UTF-8 BOM is forbidden in strict JSON")
        encoded_len = len(raw.encode("utf-8", errors="surrogatepass"))
        if encoded_len > max_bytes:
            raise StrictJsonError(
                f"JSON payload size {encoded_len} exceeds limit {max_bytes}"
            )
        text = raw
    else:
        raise StrictJsonError(
            f"Expected str or bytes for strict JSON input, got {type(raw).__name__}"
        )

    try:
        return json.loads(
            text,
            parse_float=_parse_finite_float,
            parse_constant=_reject_constant,
            object_pairs_hook=_no_duplicate_keys_hook,
        )
    except StrictJsonError:
        raise
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        raise StrictJsonError(f"Invalid JSON syntax: {exc}") from exc


def dumps_strict_json(obj: Any, *, indent: int | None = 2) -> str:
    """Serialize an object to strict RFC-8259 JSON with allow_nan=False."""
    try:
        return json.dumps(obj, indent=indent, allow_nan=False, ensure_ascii=False)
    except (ValueError, TypeError) as exc:
        raise StrictJsonError(f"Failed to serialize strict JSON: {exc}") from exc


def write_json_atomic(path: str | Path, obj: Any, *, indent: int | None = 2) -> None:
    """Write strict JSON atomically using sibling temp file, fsync, and os.replace."""
    target = Path(path)
    payload = (dumps_strict_json(obj, indent=indent) + "\n").encode("utf-8")
    tmp_name = f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:12]}.tmp"
    tmp_path = target.parent / tmp_name
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    fd: int | None = None
    try:
        fd = os.open(tmp_path, flags, 0o644)
        with os.fdopen(fd, "wb") as fh:
            fd = None
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _clean_float(value: float | int, label: str) -> float:
    if isinstance(value, bool):
        raise StrictJsonError(f"{label} must be numeric, got bool")
    fval = float(value)
    if not math.isfinite(fval):
        raise StrictJsonError(f"{label} must be finite, got {value!r}")
    return fval


def _clean_opt_float(value: float | int | None, label: str) -> float | None:
    if value is None:
        return None
    return _clean_float(value, label)


def derive_canonical_sequence_files(
    start_frame: int,
    num_frames: int,
    *,
    include_surface_height: bool = False,
    include_foam: bool = False,
) -> set[str]:
    """Build the canonical set of sequence EXR basenames (plus optional foam & surface_height.exr)."""
    if not _is_strict_int(start_frame) or not (0 <= start_frame <= MAX_START_FRAME):
        raise OutputDirectoryUnsafeError(
            f"Invalid start_frame {start_frame!r}; expected int in [0, {MAX_START_FRAME}]"
        )
    if not _is_strict_int(num_frames) or not (1 <= num_frames <= MAX_FRAMES):
        raise OutputDirectoryUnsafeError(
            f"Invalid num_frames {num_frames!r}; expected int in [1, {MAX_FRAMES}]"
        )
    names: set[str] = set()
    for frame in range(start_frame, start_frame + num_frames):
        names.add(HEIGHT_PATTERN % frame)
        names.add(NORMAL_PATTERN % frame)
        names.add(CAUSTICS_PATTERN % frame)
        if include_foam:
            names.add(FOAM_PATTERN % frame)
    if include_surface_height:
        names.add(SURFACE_HEIGHT_FILENAME)
    return names


def _check_regular_manifest_file(manifest_path: Path) -> int:
    import stat

    try:
        st = os.lstat(manifest_path)
    except OSError as exc:
        raise OutputDirectoryUnsafeError(
            f"Cannot lstat manifest {manifest_path}: {exc}"
        ) from exc
    if stat.S_ISLNK(st.st_mode):
        raise OutputDirectoryUnsafeError(f"Manifest path is a symlink: {manifest_path}")
    file_attrs = getattr(st, "st_file_attributes", 0)
    reparse_tag = getattr(st, "st_reparse_tag", 0)
    if (file_attrs & _FILE_ATTRIBUTE_REPARSE_POINT) and reparse_tag in (
        _IO_REPARSE_TAG_SYMLINK,
        _IO_REPARSE_TAG_MOUNT_POINT,
    ):
        raise OutputDirectoryUnsafeError(
            f"Manifest path has blocked reparse tag {hex(reparse_tag)}: {manifest_path}"
        )
    if not stat.S_ISREG(st.st_mode):
        raise OutputDirectoryUnsafeError(
            f"Manifest path is not a regular file: {manifest_path}"
        )
    if st.st_size <= 0 or st.st_size > MAX_MANIFEST_BYTES:
        raise OutputDirectoryUnsafeError(
            f"Manifest size {st.st_size} out of bounds (1..{MAX_MANIFEST_BYTES}): {manifest_path}"
        )
    return st.st_size


def read_and_validate_manifest_file(manifest_path: Path) -> dict[str, Any]:
    """Read (bounded, single snapshot) and strictly validate a manifest.json file."""
    _check_regular_manifest_file(manifest_path)
    try:
        with open(manifest_path, "rb") as fh:
            raw_bytes = fh.read(MAX_MANIFEST_BYTES + 1)
    except OSError as exc:
        raise OutputDirectoryUnsafeError(
            f"Failed to read manifest {manifest_path}: {exc}"
        ) from exc
    if len(raw_bytes) == 0:
        raise OutputDirectoryUnsafeError(f"Manifest file is empty: {manifest_path}")
    if len(raw_bytes) > MAX_MANIFEST_BYTES:
        raise OutputDirectoryUnsafeError(
            f"Manifest size grew past limit {MAX_MANIFEST_BYTES}: {manifest_path}"
        )

    try:
        data = loads_strict_json(raw_bytes, max_bytes=MAX_MANIFEST_BYTES)
    except StrictJsonError as exc:
        raise OutputDirectoryUnsafeError(
            f"Manifest {manifest_path} failed strict JSON validation: {exc}"
        ) from exc

    if not isinstance(data, dict):
        raise OutputDirectoryUnsafeError(f"Manifest root must be a JSON object: {manifest_path}")

    if data.get("generator") != GENERATOR_NAME:
        raise OutputDirectoryUnsafeError(
            f"Manifest generator mismatch: expected {GENERATOR_NAME!r}, got {data.get('generator')!r}"
        )
    if data.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise OutputDirectoryUnsafeError(
            f"Manifest schema_version mismatch: expected {MANIFEST_SCHEMA_VERSION!r}, got {data.get('schema_version')!r}"
        )

    gen_id = data.get("generation_id")
    if not isinstance(gen_id, str) or not _HEX32_RE.fullmatch(gen_id):
        raise OutputDirectoryUnsafeError(
            f"Manifest generation_id must be 32 lowercase hex characters, got {gen_id!r}"
        )

    cfg = data.get("config")
    files = data.get("files")
    if not isinstance(cfg, dict) or not isinstance(files, dict):
        raise OutputDirectoryUnsafeError(
            "Manifest must contain object 'config' and 'files' sections"
        )

    c_start = cfg.get("start_frame")
    c_num = cfg.get("num_frames")
    f_start = files.get("start_frame")
    f_num = files.get("num_frames")
    f_end = files.get("end_frame")

    if not (_is_strict_int(c_start) and _is_strict_int(c_num)):
        raise OutputDirectoryUnsafeError(
            "Manifest config start_frame and num_frames must be integers"
        )
    if not (_is_strict_int(f_start) and _is_strict_int(f_num) and _is_strict_int(f_end)):
        raise OutputDirectoryUnsafeError(
            "Manifest files start_frame, num_frames, and end_frame must be integers"
        )

    if not (0 <= f_start <= MAX_START_FRAME):
        raise OutputDirectoryUnsafeError(
            f"Manifest start_frame {f_start} out of range [0, {MAX_START_FRAME}]"
        )
    if not (1 <= f_num <= MAX_FRAMES):
        raise OutputDirectoryUnsafeError(
            f"Manifest num_frames {f_num} out of range [1, {MAX_FRAMES}]"
        )
    if f_end != f_start + f_num - 1:
        raise OutputDirectoryUnsafeError(
            f"Manifest end_frame {f_end} != start_frame ({f_start}) + num_frames ({f_num}) - 1"
        )
    if c_start != f_start or c_num != f_num:
        raise OutputDirectoryUnsafeError(
            "Manifest config and files disagree on start_frame / num_frames"
        )

    if "height_pattern" in files and files["height_pattern"] != HEIGHT_PATTERN:
        raise OutputDirectoryUnsafeError(
            f"Non-canonical height_pattern in manifest: {files['height_pattern']!r}"
        )
    if "normal_pattern" in files and files["normal_pattern"] != NORMAL_PATTERN:
        raise OutputDirectoryUnsafeError(
            f"Non-canonical normal_pattern in manifest: {files['normal_pattern']!r}"
        )
    if "caustics_pattern" in files and files["caustics_pattern"] != CAUSTICS_PATTERN:
        raise OutputDirectoryUnsafeError(
            f"Non-canonical caustics_pattern in manifest: {files['caustics_pattern']!r}"
        )

    if "surface_height_used" in files and not isinstance(files["surface_height_used"], bool):
        raise OutputDirectoryUnsafeError(
            f"Manifest files.surface_height_used must be bool, got {files['surface_height_used']!r}"
        )
    sh_used = bool(files.get("surface_height_used", False))
    if "surface_height_file" in files and files["surface_height_file"] is not None:
        if files["surface_height_file"] != SURFACE_HEIGHT_FILENAME:
            raise OutputDirectoryUnsafeError(
                f"Non-canonical surface_height_file in manifest: {files['surface_height_file']!r}"
            )
    if sh_used and files.get("surface_height_file") != SURFACE_HEIGHT_FILENAME:
        raise OutputDirectoryUnsafeError(
            f"Manifest with surface_height_used=true must set surface_height_file={SURFACE_HEIGHT_FILENAME!r}"
        )
    for key in ("surface_height_min_m", "surface_height_max_m"):
        if key in files and files[key] is not None:
            val = files[key]
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise OutputDirectoryUnsafeError(
                    f"Manifest files.{key} must be null or finite number, got {val!r}"
                )

    if "foam_used" in files and not isinstance(files["foam_used"], bool):
        raise OutputDirectoryUnsafeError(
            f"Manifest files.foam_used must be bool, got {files['foam_used']!r}"
        )
    foam_used = bool(files.get("foam_used", False))
    if "foam_pattern" in files and files["foam_pattern"] is not None:
        if files["foam_pattern"] != FOAM_PATTERN:
            raise OutputDirectoryUnsafeError(
                f"Non-canonical foam_pattern in manifest: {files['foam_pattern']!r}"
            )
    if foam_used and files.get("foam_pattern") != FOAM_PATTERN:
        raise OutputDirectoryUnsafeError(
            f"Manifest with foam_used=true must set foam_pattern={FOAM_PATTERN!r}"
        )

    if "bathymetry_sha256" in files and files["bathymetry_sha256"] is not None:
        b_sha = files["bathymetry_sha256"]
        if not isinstance(b_sha, str) or not _HEX64_RE.fullmatch(b_sha):
            raise OutputDirectoryUnsafeError(
                f"Manifest files.bathymetry_sha256 must be 64 lowercase hex chars or null, got {b_sha!r}"
            )

    if "relight_source_generation_id" in data and data["relight_source_generation_id"] is not None:
        r_gen = data["relight_source_generation_id"]
        if not isinstance(r_gen, str) or not _HEX32_RE.fullmatch(r_gen):
            raise OutputDirectoryUnsafeError(
                f"Manifest relight_source_generation_id must be 32 lowercase hex chars, got {r_gen!r}"
            )

    derive_canonical_sequence_files(
        f_start,
        f_num,
        include_surface_height=(sh_used and files.get("surface_height_file") == SURFACE_HEIGHT_FILENAME),
        include_foam=(foam_used and files.get("foam_pattern") == FOAM_PATTERN),
    )
    return data


def validate_existing_manifest(manifest_path: Path) -> tuple[str, set[str]]:
    """Validate an existing manifest.json and return (generation_id, canonical_exr_files)."""
    data = read_and_validate_manifest_file(manifest_path)
    files = data["files"]
    include_sh = bool(
        files.get("surface_height_used", False)
        and files.get("surface_height_file") == SURFACE_HEIGHT_FILENAME
    )
    include_foam = bool(
        files.get("foam_used", False)
        and files.get("foam_pattern") == FOAM_PATTERN
    )
    expected_exrs = derive_canonical_sequence_files(
        files["start_frame"],
        files["num_frames"],
        include_surface_height=include_sh,
        include_foam=include_foam,
    )
    return data["generation_id"], expected_exrs


def _underwater_sun_dir(air_unit: tuple[float, float, float], ior: float) -> list[float]:
    ax, ay, az = air_unit
    eta = 1.0 / float(ior)
    tx = eta * ax
    ty = eta * ay
    sin2_t = tx * tx + ty * ty
    cos_t = math.sqrt(max(0.0, 1.0 - sin2_t))
    tz = -cos_t
    return [_clean_float(tx, "underwater_sun_dir.x"), _clean_float(ty, "underwater_sun_dir.y"), _clean_float(tz, "underwater_sun_dir.z")]


def _serialize_loop_diagnostics(loop_diag: Any, loop_enabled: bool) -> dict[str, Any]:
    if loop_diag is None:
        return {
            "enabled": bool(loop_enabled),
            "forced_state_rel_diff": None,
            "forced_state_abs_rms": None,
            "forced_converged": True,
            "warning": None,
            "total_midpoint_rms_ratio": None,
            "seam_step_ratio": None,
        }
    return {
        "enabled": bool(loop_diag.enabled),
        "forced_state_rel_diff": _clean_opt_float(
            loop_diag.forced_state_rel_diff, "loop_diagnostics.forced_state_rel_diff"
        ),
        "forced_state_abs_rms": _clean_opt_float(
            loop_diag.forced_state_abs_rms, "loop_diagnostics.forced_state_abs_rms"
        ),
        "forced_converged": bool(loop_diag.forced_converged),
        "warning": None if loop_diag.warning is None else str(loop_diag.warning),
        "total_midpoint_rms_ratio": _clean_opt_float(
            loop_diag.total_midpoint_rms_ratio, "loop_diagnostics.total_midpoint_rms_ratio"
        ),
        "seam_step_ratio": _clean_opt_float(
            loop_diag.seam_step_ratio, "loop_diagnostics.seam_step_ratio"
        ),
    }


def _serialize_channel_diag(ch: Any, *, include_soft_knee: bool = False) -> dict[str, Any]:
    out: dict[str, Any] = {
        "ior": _clean_float(ch.ior, "channel.ior"),
        "raw_mean_irradiance": _clean_float(ch.raw_mean_irradiance, "channel.raw_mean_irradiance"),
        "normalization_gain": _clean_float(ch.normalization_gain, "channel.normalization_gain"),
        "valid_ray_fraction": _clean_float(ch.valid_ray_fraction, "channel.valid_ray_fraction"),
        "dry_origin_fraction": _clean_float(ch.dry_origin_fraction, "channel.dry_origin_fraction"),
        "dry_hit_fraction": _clean_float(ch.dry_hit_fraction, "channel.dry_hit_fraction"),
        "invalid_refract_fraction": _clean_float(
            ch.invalid_refract_fraction, "channel.invalid_refract_fraction"
        ),
        "escaped_ray_fraction": _clean_float(ch.escaped_ray_fraction, "channel.escaped_ray_fraction"),
        "unconverged_ray_fraction": _clean_float(
            ch.unconverged_ray_fraction, "channel.unconverged_ray_fraction"
        ),
        "bathymetry_max_residual_m": _clean_float(
            ch.bathymetry_max_residual_m, "channel.bathymetry_max_residual_m"
        ),
    }
    lift = float(getattr(ch, "soft_knee_lift_alpha", 0.0))
    res = float(getattr(ch, "soft_knee_residual_energy", 0.0))
    if include_soft_knee or lift != 0.0 or res != 0.0:
        out["soft_knee_lift_alpha"] = _clean_float(lift, "channel.soft_knee_lift_alpha")
        out["soft_knee_residual_energy"] = _clean_float(res, "channel.soft_knee_residual_energy")
    return out


def build_frame_stats_entry(
    frame_number: int,
    height_rms_m: float,
    optics: Any,
    foam_stats: Mapping[str, float] | None = None,
    *,
    include_soft_knee: bool = False,
) -> dict[str, Any]:
    """Build a single frame stats dictionary matching §1.6 schema."""
    show_sk = bool(include_soft_knee) or any(
        float(getattr(ch, "soft_knee_lift_alpha", 0.0)) != 0.0
        or float(getattr(ch, "soft_knee_residual_energy", 0.0)) != 0.0
        for ch in optics.channels
    )
    channels = [_serialize_channel_diag(ch, include_soft_knee=show_sk) for ch in optics.channels]
    if len(channels) != 3:
        raise StrictJsonError(f"Expected 3 channel diagnostics, got {len(channels)}")
    entry: dict[str, Any] = {
        "frame": int(frame_number),
        "height_rms_m": _clean_float(height_rms_m, "frame.height_rms_m"),
        "incident_flux": _clean_float(optics.incident_flux, "frame.incident_flux"),
        "raw_mean_irradiance": _clean_float(
            optics.raw_mean_irradiance, "frame.raw_mean_irradiance"
        ),
        "normalization_gain": _clean_float(
            optics.normalization_gain, "frame.normalization_gain"
        ),
        "caustics_mean": _clean_float(optics.mean_irradiance, "frame.caustics_mean"),
        "wet_mean_irradiance": _clean_opt_float(
            optics.wet_mean_irradiance, "frame.wet_mean_irradiance"
        ),
        "caustics_lit_mean": _clean_opt_float(
            optics.lit_mean_irradiance, "frame.caustics_lit_mean"
        ),
        "caustics_min": _clean_float(optics.min_irradiance, "frame.caustics_min"),
        "caustics_max": _clean_float(optics.max_irradiance, "frame.caustics_max"),
        "min_valid_ray_fraction": _clean_float(
            optics.min_valid_ray_fraction, "frame.min_valid_ray_fraction"
        ),
        "max_escaped_ray_fraction": _clean_float(
            optics.max_escaped_ray_fraction, "frame.max_escaped_ray_fraction"
        ),
        "max_unconverged_ray_fraction": _clean_float(
            optics.max_unconverged_ray_fraction, "frame.max_unconverged_ray_fraction"
        ),
        "bathymetry_max_residual_m": _clean_float(
            optics.bathymetry_max_residual_m, "frame.bathymetry_max_residual_m"
        ),
        "channels": channels,
    }
    if show_sk:
        entry["soft_knee_lift_alpha"] = _clean_float(
            float(getattr(optics, "soft_knee_lift_alpha", 0.0)),
            "frame.soft_knee_lift_alpha",
        )
        entry["soft_knee_residual_energy"] = _clean_float(
            float(getattr(optics, "soft_knee_residual_energy", 0.0)),
            "frame.soft_knee_residual_energy",
        )
    if foam_stats is not None:
        entry["foam_crest_max"] = _clean_float(foam_stats["crest_max"], "frame.foam_crest_max")
        entry["foam_shore_max"] = _clean_float(foam_stats["shore_max"], "frame.foam_shore_max")
        entry["foam_splash_max"] = _clean_float(foam_stats["splash_max"], "frame.foam_splash_max")
        entry["foam_mean"] = _clean_float(foam_stats["mean_foam"], "frame.foam_mean")
    return entry


def build_manifest(
    *,
    generation_id: str,
    generator_version: str,
    config: SimulationConfig,
    stepping: ResolvedStepping,
    resources: ResourceEstimate,
    realized_rain_events: int,
    bake_elapsed_s: float,
    bathymetry_used: bool,
    bathymetry_min_depth_m: float | None,
    bathymetry_max_depth_m: float | None,
    bathymetry_sha256: str | None = None,
    surface_height_used: bool = False,
    surface_height_min_m: float | None = None,
    surface_height_max_m: float | None = None,
    foam_used: bool = False,
    foam_loop_diagnostics: Mapping[str, Any] | None = None,
    relight_source_generation_id: str | None = None,
    height_min_m: float,
    height_max_m: float,
    fully_wet: bool,
    wet_area_fraction: float,
    loop_diagnostics: Any,
    frame_stats: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Assemble a complete schema_version '1.0' manifest dictionary."""
    if not _HEX32_RE.fullmatch(generation_id):
        raise StrictJsonError(f"generation_id must be 32 lowercase hex chars, got {generation_id!r}")
    if relight_source_generation_id is not None and not _HEX32_RE.fullmatch(relight_source_generation_id):
        raise StrictJsonError(
            f"relight_source_generation_id must be 32 lowercase hex chars, got {relight_source_generation_id!r}"
        )
    if bathymetry_sha256 is not None and not _HEX64_RE.fullmatch(bathymetry_sha256):
        raise StrictJsonError(
            f"bathymetry_sha256 must be 64 lowercase hex chars, got {bathymetry_sha256!r}"
        )
    if len(frame_stats) != config.num_frames:
        raise StrictJsonError(
            f"stats.frames length {len(frame_stats)} != num_frames {config.num_frames}"
        )

    raw_means = [_clean_float(f["raw_mean_irradiance"], "raw_mean_irradiance") for f in frame_stats]
    c_means = [_clean_float(f["caustics_mean"], "caustics_mean") for f in frame_stats]
    wet_means = [f["wet_mean_irradiance"] for f in frame_stats if f["wet_mean_irradiance"] is not None]
    lit_means = [f["caustics_lit_mean"] for f in frame_stats if f["caustics_lit_mean"] is not None]
    c_maxes = [_clean_float(f["caustics_max"], "caustics_max") for f in frame_stats]
    c_mins = [_clean_float(f["caustics_min"], "caustics_min") for f in frame_stats]
    valid_fracs = [_clean_float(f["min_valid_ray_fraction"], "min_valid_ray_fraction") for f in frame_stats]
    escaped_fracs = [_clean_float(f["max_escaped_ray_fraction"], "max_escaped_ray_fraction") for f in frame_stats]
    unconv_fracs = [_clean_float(f["max_unconverged_ray_fraction"], "max_unconverged_ray_fraction") for f in frame_stats]
    residuals = [_clean_float(f["bathymetry_max_residual_m"], "bathymetry_max_residual_m") for f in frame_stats]

    air_unit = config.normalized_sun_dir()
    underwater_unit = _underwater_sun_dir(air_unit, config.ior)
    resolved_max_k = config.initial_spectrum.resolved_max_wavenumber(config.resolution)

    wet_mean_avg = None if not wet_means else _clean_float(sum(wet_means) / len(wet_means), "wet_mean_irradiance_avg")
    lit_mean_avg = None if not lit_means else _clean_float(sum(lit_means) / len(lit_means), "caustics_lit_mean_avg")

    conventions: dict[str, Any] = {
        "grid_origin": "top_left_pixel_center_x_right_y_up",
        "frame_sampling": "post_step_end_of_frame",
        "normal_encoding": "world_xyz_0_1",
        "dispersion_model": "three_ior_rgb_offset",
        "colorspace": "Linear",
        "height_channels": ["Y"],
        "normal_channels": ["R", "G", "B"],
        "caustics_channels": ["R", "G", "B"],
        "air_sun_dir_unit": [_clean_float(c, "air_sun_dir_unit") for c in air_unit],
        "underwater_sun_dir_unit": underwater_unit,
    }
    if foam_used:
        conventions["foam_channels"] = ["R", "G", "B"]

    manifest: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "generator": GENERATOR_NAME,
        "generator_version": str(generator_version),
        "generation_id": generation_id,
    }
    if relight_source_generation_id is not None:
        manifest["relight_source_generation_id"] = relight_source_generation_id
    manifest["config"] = config_to_dict(config)
    manifest["stepping"] = {
            "dx_m": _clean_float(stepping.dx_m, "stepping.dx_m"),
            "dt_frame_s": _clean_float(stepping.dt_frame_s, "stepping.dt_frame_s"),
            "effective_substeps": int(stepping.effective_substeps),
            "dt_sub_s": _clean_float(stepping.dt_sub_s, "stepping.dt_sub_s"),
            "courant": _clean_float(stepping.courant, "stepping.courant"),
            "cycle_substeps": int(stepping.cycle_substeps),
            "warmup_substeps": int(stepping.warmup_substeps),
            "resolved_max_wavenumber": int(resolved_max_k),
            "realized_rain_events": int(realized_rain_events),
    }
    manifest["resources"] = {
            "estimated_ram_bytes": int(resources.estimated_ram_bytes),
            "raw_pixel_bytes": int(resources.raw_pixel_bytes),
            "estimated_disk_bytes": int(resources.estimated_disk_bytes),
            "bake_elapsed_s": _clean_float(bake_elapsed_s, "resources.bake_elapsed_s"),
    }
    manifest["conventions"] = conventions
    files_block: dict[str, Any] = {
            "start_frame": int(config.start_frame),
            "end_frame": int(config.start_frame + config.num_frames - 1),
            "num_frames": int(config.num_frames),
            "height_pattern": HEIGHT_PATTERN,
            "normal_pattern": NORMAL_PATTERN,
            "caustics_pattern": CAUSTICS_PATTERN,
            "bathymetry_used": bool(bathymetry_used),
            "bathymetry_min_depth_m": _clean_opt_float(
                bathymetry_min_depth_m, "files.bathymetry_min_depth_m"
            ),
            "bathymetry_max_depth_m": _clean_opt_float(
                bathymetry_max_depth_m, "files.bathymetry_max_depth_m"
            ),
            "surface_height_used": bool(surface_height_used),
            "surface_height_file": SURFACE_HEIGHT_FILENAME if surface_height_used else None,
            "surface_height_min_m": _clean_opt_float(
                surface_height_min_m, "files.surface_height_min_m"
            ),
            "surface_height_max_m": _clean_opt_float(
                surface_height_max_m, "files.surface_height_max_m"
            ),
            "foam_used": bool(foam_used),
            "foam_pattern": FOAM_PATTERN if foam_used else None,
    }
    if bathymetry_used and bathymetry_sha256 is not None:
        files_block["bathymetry_sha256"] = bathymetry_sha256
    manifest["files"] = files_block
    stats_block: dict[str, Any] = {
        "height_min_m": _clean_float(height_min_m, "stats.height_min_m"),
        "height_max_m": _clean_float(height_max_m, "stats.height_max_m"),
        "raw_mean_irradiance_min": min(raw_means),
        "raw_mean_irradiance_max": max(raw_means),
        "caustics_mean_min": min(c_means),
        "caustics_mean_max": max(c_means),
        "fully_wet": bool(fully_wet),
        "wet_area_fraction": _clean_float(wet_area_fraction, "stats.wet_area_fraction"),
        "wet_mean_irradiance_avg": wet_mean_avg,
        "caustics_lit_mean_avg": lit_mean_avg,
        "caustics_peak_max": max(c_maxes),
        "caustics_min": min(c_mins),
        "min_valid_ray_fraction": min(valid_fracs),
        "max_escaped_ray_fraction": max(escaped_fracs),
        "max_unconverged_ray_fraction": max(unconv_fracs),
        "bathymetry_max_residual_m": max(residuals),
        "loop_diagnostics": _serialize_loop_diagnostics(loop_diagnostics, config.loop),
        "frames": [dict(entry) for entry in frame_stats],
    }
    if foam_used and foam_loop_diagnostics is not None:
        stats_block["foam_loop_diagnostics"] = {
            "enabled": bool(foam_loop_diagnostics.get("enabled", config.loop)),
            "seam_rms": _clean_opt_float(
                foam_loop_diagnostics.get("seam_rms"), "foam_loop_diagnostics.seam_rms"
            ),
            "median_step_rms": _clean_opt_float(
                foam_loop_diagnostics.get("median_step_rms"),
                "foam_loop_diagnostics.median_step_rms",
            ),
            "seam_ratio": _clean_opt_float(
                foam_loop_diagnostics.get("seam_ratio"), "foam_loop_diagnostics.seam_ratio"
            ),
            "warning": (
                None
                if foam_loop_diagnostics.get("warning") is None
                else str(foam_loop_diagnostics["warning"])
            ),
        }

    peak_max = max(c_maxes)
    if peak_max > CAUSTICS_PEAK_WARN_THRESHOLD:
        stats_block["peak_warning"] = (
            f"High caustic HDR peak detected (caustics_peak_max={peak_max:.2f}x > "
            f"{CAUSTICS_PEAK_WARN_THRESHOLD:.1f}x, typical of low grazing sun); "
            "consider --caustics-max-peak 12.0, --grazing-blur-scale, or Cycles "
            "Caustic Camera Max Peak (e.g. 8.0) to avoid sparkle aliasing."
        )

    manifest["stats"] = stats_block
    return manifest
