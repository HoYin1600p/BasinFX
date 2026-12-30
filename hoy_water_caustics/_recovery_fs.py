"""Low-level path safety guards, reparse checks, OS locks, and EXR header probing."""

from __future__ import annotations

import errno
import logging
import os
import re
import stat
from collections.abc import Iterable
from pathlib import Path
from typing import Any, BinaryIO

import OpenImageIO as oiio

from ._manifest import loads_strict_json
from .config import (
    ExrIOError,
    OutputDirectoryInUseError,
    OutputDirectoryUnsafeError,
    StrictJsonError,
)

if os.name == "nt":
    import msvcrt
else:
    import fcntl

STAGE_MARKER_FILENAME: str = ".hoy_wc_stage.json"
TX_JOURNAL_SUFFIX: str = ".hoy_wc_tx.json"
LOCK_SUFFIX: str = ".hoy_wc.lock"
LOCK_OFFSET: int = 1 << 30

IO_REPARSE_TAG_SYMLINK: int = 0xA000000C
IO_REPARSE_TAG_MOUNT_POINT: int = 0xA0000003
BLOCKED_REPARSE_TAGS: frozenset[int] = frozenset(
    {IO_REPARSE_TAG_SYMLINK, IO_REPARSE_TAG_MOUNT_POINT}
)
FILE_ATTRIBUTE_REPARSE_POINT: int = 0x0400

STAGE_FILE_RE = re.compile(
    r"^(?:"
    r"manifest\.json"
    r"|\.hoy_wc_stage\.json"
    r"|(?:height|normal|caustics|foam)_\d+\.exr"
    r"|surface_height\.exr"
    r"|\..*\.tmp\.exr"
    r"|\.manifest\.json\.\d+\.[0-9a-f]+\.tmp"
    r"|\.{1,2}hoy_wc_stage\.json\.\d+\.[0-9a-f]+\.tmp"
    r"|\.stage_marker\.json\.\d+\.[0-9a-f]+\.tmp"
    r")$"
)
EXR_FILE_RE = re.compile(r"^(?:(?:height|normal|caustics|foam)_\d+|surface_height)\.exr$")
HEX32_RE = re.compile(r"^[0-9a-f]{32}$")

_PACKAGE_DIR: Path = Path(__file__).resolve().parent
_REPO_ROOT: Path = _PACKAGE_DIR.parent
_log = logging.getLogger(__name__)


def is_sharing_or_access_error(exc: OSError) -> bool:
    """Return True if an OSError represents an OS sharing/access violation."""
    winerr = getattr(exc, "winerror", None)
    return winerr in (5, 32, 33) or exc.errno in (errno.EACCES, errno.EBUSY)


def is_blocked_reparse(st: os.stat_result) -> bool:
    """Return True for symlinks or Windows mount-point junctions (allowing benign OneDrive tags)."""
    if stat.S_ISLNK(st.st_mode):
        return True
    file_attrs = getattr(st, "st_file_attributes", 0)
    reparse_tag = getattr(st, "st_reparse_tag", 0)
    return bool((file_attrs & FILE_ATTRIBUTE_REPARSE_POINT) and reparse_tag in BLOCKED_REPARSE_TAGS)


def lstat_no_blocked_reparse(path: Path) -> os.stat_result | None:
    """Call os.lstat(path), returning None if missing and rejecting symlinks/mount-points."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise OutputDirectoryUnsafeError(
            f"Cannot lstat path {path}: {exc}"
        ) from exc
    if is_blocked_reparse(st):
        reparse_tag = getattr(st, "st_reparse_tag", 0)
        raise OutputDirectoryUnsafeError(
            f"Blocked symlink or mount-point reparse tag ({hex(reparse_tag)}) at {path}"
        )
    return st


def dir_identity(path: Path) -> tuple[int, int] | None:
    """Return (st_dev, st_ino) for a non-reparse directory, or None if missing."""
    st = lstat_no_blocked_reparse(path)
    if st is None:
        return None
    if not stat.S_ISDIR(st.st_mode):
        raise OutputDirectoryUnsafeError(f"Expected directory but found non-directory: {path}")
    return (int(st.st_dev), int(st.st_ino))


def _norm_path_key(path: str | Path) -> str:
    return os.path.normcase(os.path.normpath(os.fspath(path)))


def _is_same_or_descendant(child: Path, parent: Path) -> bool:
    c_key = _norm_path_key(child)
    p_key = _norm_path_key(parent)
    if c_key == p_key:
        return True
    if not p_key.endswith(os.sep):
        p_key += os.sep
    return c_key.startswith(p_key)


def paths_equal(a: Path, b: Path) -> bool:
    """Return True if two resolved paths refer to the same location (handles case/hardlinks)."""
    if _norm_path_key(a) == _norm_path_key(b):
        return True
    try:
        return bool(a.exists() and b.exists() and os.path.samefile(a, b))
    except OSError:
        _log.debug("os.path.samefile failed comparing %s and %s", a, b, exc_info=True)
        return False


def paths_overlap(a: Path, b: Path) -> bool:
    """Return True if two paths are equal or one is an ancestor/descendant of the other."""
    return paths_equal(a, b) or _is_same_or_descendant(a, b) or _is_same_or_descendant(b, a)


def inspect_unresolved_ancestors(raw_path: str | Path) -> None:
    """Inspect every existing component of the original unresolved path from volume root down."""
    text = os.fspath(raw_path)
    if not text or "\x00" in text:
        raise OutputDirectoryUnsafeError("Output path must be non-empty and contain no NUL bytes")

    expanded = os.path.expanduser(text)
    if not os.path.isabs(expanded):
        expanded = os.path.join(os.getcwd(), expanded)

    drive, tail = os.path.splitdrive(expanded)
    root = (drive + os.sep) if drive else os.sep
    parts = [p for p in re.split(r"[\\/]+", tail) if p and p != "."]

    current = root
    for part in parts:
        if part == "..":
            current = os.path.dirname(current.rstrip("\\/"))
            if drive and not os.path.splitdrive(current)[1]:
                current = drive + os.sep
            elif not current:
                current = root
            continue
        current = os.path.join(current, part)
        if lstat_no_blocked_reparse(Path(current)) is None:
            break


def canonicalize_no_blocked_reparse(path: str | Path, *, label: str = "path") -> Path:
    """Check unresolved and resolved ancestors for blocked reparse tags and return canonical Path."""
    raw_str = os.fspath(path)
    if not raw_str or not raw_str.strip() or "\x00" in raw_str:
        raise OutputDirectoryUnsafeError(f"{label} is empty or invalid")
    inspect_unresolved_ancestors(raw_str)
    abs_str = os.path.abspath(os.path.expanduser(raw_str))
    inspect_unresolved_ancestors(abs_str)
    canonical = Path(abs_str).resolve(strict=False)
    inspect_unresolved_ancestors(canonical)
    return canonical


def _reject_unsafe_roots(canonical: Path) -> None:
    anchor = canonical.anchor
    if not anchor or _norm_path_key(canonical) == _norm_path_key(anchor) or not canonical.name:
        raise OutputDirectoryUnsafeError(
            f"Refusing to use volume root as output directory: {canonical}"
        )
    try:
        home_resolved = Path.home().resolve(strict=False)
    except RuntimeError:
        home_resolved = None
    if home_resolved is not None and _norm_path_key(canonical) == _norm_path_key(home_resolved):
        raise OutputDirectoryUnsafeError(
            f"Refusing to use user home directory as output directory: {canonical}"
        )
    if _is_same_or_descendant(_REPO_ROOT, canonical):
        raise OutputDirectoryUnsafeError(
            f"Refusing to target tool repository root or its ancestor: {canonical}"
        )
    if _is_same_or_descendant(canonical, _PACKAGE_DIR):
        raise OutputDirectoryUnsafeError(
            f"Refusing to target inside package source directory: {canonical}"
        )


def _reject_forbidden_aliases(canonical: Path, forbidden_aliases: Iterable[str | Path]) -> None:
    for alias in forbidden_aliases:
        alias_str = os.fspath(alias) if alias is not None else ""
        if not alias_str:
            continue
        alias_resolved = Path(os.path.abspath(os.path.expanduser(alias_str))).resolve(strict=False)
        if _is_same_or_descendant(canonical, alias_resolved) or _is_same_or_descendant(
            alias_resolved, canonical
        ):
            raise OutputDirectoryUnsafeError(
                f"Output directory {canonical} conflicts with protected path {alias_resolved}"
            )


def validate_target_path(
    out_dir: str | Path,
    forbidden_aliases: Iterable[str | Path] = (),
) -> tuple[Path, Path]:
    """Validate original unresolved path and canonical target against reparse & unsafe roots."""
    raw_str = os.fspath(out_dir)
    if not raw_str or not raw_str.strip() or "\x00" in raw_str:
        raise OutputDirectoryUnsafeError("Output directory path is empty or invalid")

    inspect_unresolved_ancestors(raw_str)
    abs_str = os.path.abspath(os.path.expanduser(raw_str))
    inspect_unresolved_ancestors(abs_str)

    unresolved_abs = Path(abs_str)
    canonical = unresolved_abs.resolve(strict=False)
    inspect_unresolved_ancestors(canonical)
    _reject_unsafe_roots(canonical)
    _reject_forbidden_aliases(canonical, forbidden_aliases)

    st = lstat_no_blocked_reparse(canonical)
    if st is not None and not stat.S_ISDIR(st.st_mode):
        raise OutputDirectoryUnsafeError(
            f"Output path exists and is not a directory: {canonical}"
        )
    return unresolved_abs, canonical


def _lock_handle(fh: BinaryIO) -> bool:
    if os.name == "nt":
        fh.seek(LOCK_OFFSET)
        try:
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            return False
        return True
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def try_acquire_lock(lock_path: Path) -> BinaryIO | None:
    """Open sibling lock file without truncating and take a non-blocking OS lock."""
    st = lstat_no_blocked_reparse(lock_path)
    if st is not None and not stat.S_ISREG(st.st_mode):
        raise OutputDirectoryUnsafeError(
            f"Sibling lock path is not a regular file: {lock_path}"
        )

    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(lock_path, flags, 0o666)
    except OSError as exc:
        if is_sharing_or_access_error(exc):
            raise OutputDirectoryInUseError(
                f"Cannot open sibling lock file {lock_path}: {exc}"
            ) from exc
        raise OutputDirectoryUnsafeError(
            f"Failed to open sibling lock file {lock_path}: {exc}"
        ) from exc

    try:
        fh: BinaryIO = os.fdopen(fd, "r+b", buffering=0)
    except Exception:
        os.close(fd)
        raise

    try:
        if not _lock_handle(fh):
            fh.close()
            return None
        return fh
    except Exception:
        fh.close()
        raise


def release_lock(fh: BinaryIO) -> None:
    """Release OS byte-range/flock lock and close handle without unlinking the file."""
    try:
        if os.name == "nt":
            try:
                fh.seek(LOCK_OFFSET)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            except OSError:
                _log.debug("Failed to unlock Windows lock handle", exc_info=True)
        else:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                _log.debug("Failed to unlock POSIX lock handle", exc_info=True)
    finally:
        fh.close()


def read_exr_generation_id(path: Path) -> str | None:
    """Inspect hoy:generation_id strictly via OpenImageIO structured attribute parsing."""
    st = lstat_no_blocked_reparse(path)
    if st is None or not stat.S_ISREG(st.st_mode):
        raise OutputDirectoryUnsafeError(f"Expected regular EXR file at {path}")

    inp = oiio.ImageInput.open(str(path))
    if inp is None:
        err = oiio.geterror() or "unknown OpenImageIO error"
        raise ExrIOError(f"Failed to open EXR header for {path}: {err}")
    try:
        gen_id = inp.spec().get_string_attribute("hoy:generation_id")
    finally:
        inp.close()

    if not isinstance(gen_id, str) or not gen_id:
        return None
    return gen_id


def discover_siblings(parent: Path, name: str) -> tuple[list[Path], list[Path], list[Path]]:
    """Discover and reparse-check sibling .stage.*, .backup.*, and .trash.* directories."""
    prefixes: tuple[tuple[str, list[Path]], ...] = (
        (f".{name}.stage.", []),
        (f".{name}.backup.", []),
        (f".{name}.trash.", []),
    )
    try:
        with os.scandir(parent) as it:
            for entry in it:
                bucket = next((b for pref, b in prefixes if entry.name.startswith(pref)), None)
                if bucket is None:
                    continue
                epath = parent / entry.name
                st = lstat_no_blocked_reparse(epath)
                if st is None:
                    continue
                if not stat.S_ISDIR(st.st_mode):
                    raise OutputDirectoryUnsafeError(
                        f"Expected directory at sibling path {epath}, found non-directory"
                    )
                bucket.append(epath)
    except OSError as exc:
        raise OutputDirectoryUnsafeError(
            f"Failed scanning sibling directories in {parent}: {exc}"
        ) from exc

    return prefixes[0][1], prefixes[1][1], prefixes[2][1]


def list_dir_regular_entries(directory: Path) -> list[Path]:
    """List direct entries of directory, rejecting non-regular files and blocked reparse points."""
    st_dir = lstat_no_blocked_reparse(directory)
    if st_dir is None or not stat.S_ISDIR(st_dir.st_mode):
        raise OutputDirectoryUnsafeError(f"Expected directory at {directory}")
    results: list[Path] = []
    try:
        with os.scandir(directory) as it:
            for entry in it:
                epath = directory / entry.name
                st = lstat_no_blocked_reparse(epath)
                if st is None:
                    continue
                if not stat.S_ISREG(st.st_mode):
                    raise OutputDirectoryUnsafeError(
                        f"Directory {directory} contains non-regular entry: {epath.name}"
                    )
                results.append(epath)
    except OSError as exc:
        raise OutputDirectoryUnsafeError(f"Failed listing directory {directory}: {exc}") from exc
    return results


def _require_hex32(val: Any, label: str) -> str:
    if not isinstance(val, str) or not HEX32_RE.fullmatch(val):
        raise OutputDirectoryUnsafeError(f"Invalid {label}: {val!r}")
    return val


def read_stage_marker(marker_path: Path) -> dict[str, Any]:
    """Read and validate .hoy_wc_stage.json."""
    st = lstat_no_blocked_reparse(marker_path)
    if st is None or not stat.S_ISREG(st.st_mode):
        raise OutputDirectoryUnsafeError(f"Stage marker is missing or invalid: {marker_path}")
    if st.st_size <= 0 or st.st_size > 65536:
        raise OutputDirectoryUnsafeError(f"Stage marker size {st.st_size} out of bounds: {marker_path}")
    try:
        data = loads_strict_json(marker_path.read_bytes(), max_bytes=65536)
    except (OSError, StrictJsonError) as exc:
        raise OutputDirectoryUnsafeError(f"Invalid stage marker {marker_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise OutputDirectoryUnsafeError(f"Stage marker root must be an object: {marker_path}")
    _require_hex32(data.get("generation_id"), "stage marker generation_id")
    c_target = data.get("canonical_target")
    if not isinstance(c_target, str) or not c_target:
        raise OutputDirectoryUnsafeError(f"Invalid stage marker canonical_target: {c_target!r}")
    for key in ("tx_id", "transaction_id"):
        if key in data:
            _require_hex32(data[key], f"stage marker {key}")
    return data
