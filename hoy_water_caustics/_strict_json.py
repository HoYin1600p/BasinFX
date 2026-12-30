"""Strict RFC-8259 JSON parsing/serialization and SHA-256 hashing utilities."""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import uuid
from pathlib import Path
from typing import Any

from .config import ExrIOError, StrictJsonError

_UTF8_BOM_BYTES: bytes = b"\xef\xbb\xbf"
MAX_MANIFEST_BYTES: int = 32 * 1024 * 1024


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
