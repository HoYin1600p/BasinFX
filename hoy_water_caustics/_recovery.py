"""Path safety guards, OS handle locks, OIIO ownership checks, and journal recovery."""

from __future__ import annotations

import errno
import os
import re
import stat
from pathlib import Path
from typing import Any, BinaryIO, Callable, Iterable

import OpenImageIO as oiio

from ._manifest import (
    loads_strict_json,
    write_json_atomic,
)
from .config import (
    ExrIOError,
    OutputDirectoryInUseError,
    OutputDirectoryUnsafeError,
    StrictJsonError,
    WaterCausticsError,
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

VALID_JOURNAL_PHASES: tuple[str, ...] = ("STAGING", "SWAP_BACKUP", "SWAP_LIVE", "TRASH")
VALID_ORIG_TARGET_KINDS: tuple[str, ...] = ("ABSENT", "EMPTY", "OWNED")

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

_MAX_JOURNAL_BYTES: int = 1024 * 1024
_PACKAGE_DIR: Path = Path(__file__).resolve().parent
_REPO_ROOT: Path = _PACKAGE_DIR.parent


def is_sharing_or_access_error(exc: OSError) -> bool:
    """Return True if an OSError represents an OS sharing/access violation."""
    winerr = getattr(exc, "winerror", None)
    if winerr in (5, 32, 33):
        return True
    return exc.errno in (errno.EACCES, errno.EBUSY)


def is_blocked_reparse(st: os.stat_result) -> bool:
    """Return True for symlinks or Windows mount-point junctions (allowing benign OneDrive tags)."""
    if stat.S_ISLNK(st.st_mode):
        return True
    file_attrs = getattr(st, "st_file_attributes", 0)
    reparse_tag = getattr(st, "st_reparse_tag", 0)
    if (file_attrs & FILE_ATTRIBUTE_REPARSE_POINT) and (
        reparse_tag in BLOCKED_REPARSE_TAGS
    ):
        return True
    return False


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
    sep = os.sep
    if not p_key.endswith(sep):
        p_key += sep
    return c_key.startswith(p_key)


def paths_equal(a: Path, b: Path) -> bool:
    """Return True if two resolved paths refer to the same location (handles case/hardlinks)."""
    if _norm_path_key(a) == _norm_path_key(b):
        return True
    try:
        if a.exists() and b.exists() and os.path.samefile(a, b):
            return True
    except OSError:
        pass
    return False


def paths_overlap(a: Path, b: Path) -> bool:
    """Return True if two paths are equal or one is an ancestor/descendant of the other."""
    return paths_equal(a, b) or _is_same_or_descendant(a, b) or _is_same_or_descendant(b, a)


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


def inspect_unresolved_ancestors(raw_path: str | Path) -> None:
    """Inspect every existing component of the original unresolved path from volume root down."""
    text = os.fspath(raw_path)
    if not text or "\x00" in text:
        raise OutputDirectoryUnsafeError("Output path must be non-empty and contain no NUL bytes")

    expanded = os.path.expanduser(text)
    if not os.path.isabs(expanded):
        expanded = os.path.join(os.getcwd(), expanded)

    # Walk raw segments (without calling resolve() or prematurely collapsing '..')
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
        st = lstat_no_blocked_reparse(Path(current))
        if st is None:
            break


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

    # Also verify canonical target itself has no blocked reparse component
    inspect_unresolved_ancestors(canonical)

    # Reject volume root
    anchor = canonical.anchor
    if not anchor or _norm_path_key(canonical) == _norm_path_key(anchor) or not canonical.name:
        raise OutputDirectoryUnsafeError(
            f"Refusing to use volume root as output directory: {canonical}"
        )

    # Reject user home directory
    try:
        home_resolved = Path.home().resolve(strict=False)
    except RuntimeError:
        home_resolved = None
    if home_resolved is not None and _norm_path_key(canonical) == _norm_path_key(home_resolved):
        raise OutputDirectoryUnsafeError(
            f"Refusing to use user home directory as output directory: {canonical}"
        )

    # Reject tool repository root, its ancestors, and its package directory
    if _is_same_or_descendant(_REPO_ROOT, canonical):
        raise OutputDirectoryUnsafeError(
            f"Refusing to target tool repository root or its ancestor: {canonical}"
        )
    if _is_same_or_descendant(canonical, _PACKAGE_DIR):
        raise OutputDirectoryUnsafeError(
            f"Refusing to target inside package source directory: {canonical}"
        )

    # Reject forbidden input/config aliases (equal, ancestor, or descendant)
    for alias in forbidden_aliases:
        if alias is None:
            continue
        alias_str = os.fspath(alias)
        if not alias_str:
            continue
        alias_resolved = Path(os.path.abspath(os.path.expanduser(alias_str))).resolve(strict=False)
        if _is_same_or_descendant(canonical, alias_resolved) or _is_same_or_descendant(
            alias_resolved, canonical
        ):
            raise OutputDirectoryUnsafeError(
                f"Output directory {canonical} conflicts with protected path {alias_resolved}"
            )

    # Reject if target already exists as a non-directory
    st = lstat_no_blocked_reparse(canonical)
    if st is not None and not stat.S_ISDIR(st.st_mode):
        raise OutputDirectoryUnsafeError(
            f"Output path exists and is not a directory: {canonical}"
        )

    return unresolved_abs, canonical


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
        if os.name == "nt":
            fh.seek(LOCK_OFFSET)
            try:
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                fh.close()
                return None
        else:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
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
                pass
        else:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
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
        spec = inp.spec()
        gen_id = spec.get_string_attribute("hoy:generation_id")
    finally:
        inp.close()

    if not isinstance(gen_id, str) or not gen_id:
        return None
    return gen_id


def read_journal(
    journal_path: Path, canonical_target: Path, target_name: str
) -> dict[str, Any] | None:
    """Read and strictly validate a sibling recovery journal if present."""
    st = lstat_no_blocked_reparse(journal_path)
    if st is None:
        return None
    if not stat.S_ISREG(st.st_mode):
        raise OutputDirectoryUnsafeError(
            f"Recovery journal is not a regular file: {journal_path}"
        )
    if st.st_size <= 0 or st.st_size > _MAX_JOURNAL_BYTES:
        raise OutputDirectoryUnsafeError(
            f"Recovery journal size {st.st_size} out of bounds: {journal_path}"
        )

    try:
        data = loads_strict_json(journal_path.read_bytes(), max_bytes=_MAX_JOURNAL_BYTES)
    except (OSError, StrictJsonError) as exc:
        raise OutputDirectoryUnsafeError(
            f"Invalid recovery journal {journal_path}: {exc}"
        ) from exc

    if not isinstance(data, dict):
        raise OutputDirectoryUnsafeError(f"Recovery journal root must be an object: {journal_path}")

    tx_id = data.get("tx_id")
    j_target = data.get("canonical_target")
    orig_kind = data.get("orig_target_kind")
    prev_gen = data.get("prev_generation_id")
    new_gen = data.get("new_generation_id")
    stage_name = data.get("stage_dir_name")
    backup_name = data.get("backup_dir_name")
    trash_name = data.get("trash_dir_name")
    phase = data.get("phase")

    if not isinstance(tx_id, str) or not HEX32_RE.fullmatch(tx_id):
        raise OutputDirectoryUnsafeError(f"Invalid journal tx_id: {tx_id!r}")
    if not isinstance(j_target, str) or _norm_path_key(j_target) != _norm_path_key(canonical_target):
        raise OutputDirectoryUnsafeError(
            f"Journal canonical_target {j_target!r} does not match {str(canonical_target)!r}"
        )
    if orig_kind not in VALID_ORIG_TARGET_KINDS:
        raise OutputDirectoryUnsafeError(f"Invalid journal orig_target_kind: {orig_kind!r}")
    if prev_gen is not None and (not isinstance(prev_gen, str) or not HEX32_RE.fullmatch(prev_gen)):
        raise OutputDirectoryUnsafeError(f"Invalid journal prev_generation_id: {prev_gen!r}")
    if not isinstance(new_gen, str) or not HEX32_RE.fullmatch(new_gen):
        raise OutputDirectoryUnsafeError(f"Invalid journal new_generation_id: {new_gen!r}")
    if orig_kind == "OWNED" and prev_gen is None:
        raise OutputDirectoryUnsafeError("Journal orig_target_kind=='OWNED' requires prev_generation_id")
    if orig_kind in ("ABSENT", "EMPTY") and prev_gen is not None:
        raise OutputDirectoryUnsafeError(
            f"Journal orig_target_kind=={orig_kind!r} must have null prev_generation_id"
        )
    expected_stage_name = f".{target_name}.stage.{new_gen}"
    bak_tag = prev_gen if prev_gen is not None else tx_id
    expected_backup_name = f".{target_name}.backup.{bak_tag}"
    expected_trash_name = f".{target_name}.trash.{bak_tag}"
    if stage_name != expected_stage_name:
        raise OutputDirectoryUnsafeError(
            f"Journal stage_dir_name {stage_name!r} does not match canonical {expected_stage_name!r}"
        )
    if backup_name != expected_backup_name:
        raise OutputDirectoryUnsafeError(
            f"Journal backup_dir_name {backup_name!r} does not match canonical {expected_backup_name!r}"
        )
    if trash_name != expected_trash_name:
        raise OutputDirectoryUnsafeError(
            f"Journal trash_dir_name {trash_name!r} does not match canonical {expected_trash_name!r}"
        )
    if phase not in VALID_JOURNAL_PHASES:
        raise OutputDirectoryUnsafeError(f"Invalid journal phase: {phase!r}")

    return data


def write_journal(journal_path: Path, record: dict[str, Any]) -> None:
    """Persist recovery journal atomically via temp file + fsync + replace."""
    lstat_no_blocked_reparse(journal_path)
    write_json_atomic(journal_path, record)


def discover_siblings(parent: Path, name: str) -> tuple[list[Path], list[Path], list[Path]]:
    """Discover and reparse-check sibling .stage.*, .backup.*, and .trash.* directories."""
    stage_prefix = f".{name}.stage."
    backup_prefix = f".{name}.backup."
    trash_prefix = f".{name}.trash."
    stages: list[Path] = []
    backups: list[Path] = []
    trashes: list[Path] = []

    try:
        with os.scandir(parent) as it:
            for entry in it:
                ename = entry.name
                bucket: list[Path] | None = None
                if ename.startswith(stage_prefix):
                    bucket = stages
                elif ename.startswith(backup_prefix):
                    bucket = backups
                elif ename.startswith(trash_prefix):
                    bucket = trashes
                if bucket is None:
                    continue
                epath = parent / ename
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

    return stages, backups, trashes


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
    gen_id = data.get("generation_id")
    c_target = data.get("canonical_target")
    if not isinstance(gen_id, str) or not HEX32_RE.fullmatch(gen_id):
        raise OutputDirectoryUnsafeError(f"Invalid stage marker generation_id: {gen_id!r}")
    if not isinstance(c_target, str) or not c_target:
        raise OutputDirectoryUnsafeError(f"Invalid stage marker canonical_target: {c_target!r}")
    if "tx_id" in data and (not isinstance(data["tx_id"], str) or not HEX32_RE.fullmatch(data["tx_id"])):
        raise OutputDirectoryUnsafeError(f"Invalid stage marker tx_id: {data['tx_id']!r}")
    if "transaction_id" in data and (
        not isinstance(data["transaction_id"], str) or not HEX32_RE.fullmatch(data["transaction_id"])
    ):
        raise OutputDirectoryUnsafeError(
            f"Invalid stage marker transaction_id: {data['transaction_id']!r}"
        )
    return data


def verify_stage_dir_safe(
    stage_dir: Path,
    *,
    canonical_target: Path,
    expected_gen_id: str | None,
    expected_tx_id: str | None = None,
    require_marker: bool,
) -> list[Path]:
    """Verify a stage directory holds only valid stage files and matches owner identity."""
    entries = list_dir_regular_entries(stage_dir)
    for epath in entries:
        if not STAGE_FILE_RE.fullmatch(epath.name):
            raise OutputDirectoryUnsafeError(
                f"Stage directory {stage_dir} contains foreign file: {epath.name}"
            )

    marker_path = stage_dir / STAGE_MARKER_FILENAME
    has_marker = marker_path.exists()
    if require_marker and not has_marker:
        raise OutputDirectoryUnsafeError(
            f"Stage directory {stage_dir} is missing required marker {STAGE_MARKER_FILENAME}"
        )
    if has_marker:
        marker = read_stage_marker(marker_path)
        if _norm_path_key(marker["canonical_target"]) != _norm_path_key(canonical_target):
            raise OutputDirectoryUnsafeError(
                f"Stage marker target mismatch in {stage_dir}: {marker['canonical_target']!r}"
            )
        if expected_gen_id is not None and marker["generation_id"] != expected_gen_id:
            raise OutputDirectoryUnsafeError(
                f"Stage marker generation_id mismatch in {stage_dir}: "
                f"expected {expected_gen_id!r}, got {marker['generation_id']!r}"
            )
        expected_stage_name = f".{canonical_target.name}.stage.{marker['generation_id']}"
        if stage_dir.name != expected_stage_name:
            raise OutputDirectoryUnsafeError(
                f"Stage directory basename {stage_dir.name!r} does not match canonical "
                f"{expected_stage_name!r}"
            )
        if expected_tx_id is not None:
            marker_tx = marker.get("tx_id") if "tx_id" in marker else marker.get("transaction_id")
            if marker_tx is not None and marker_tx != expected_tx_id:
                raise OutputDirectoryUnsafeError(
                    f"Stage marker transaction id mismatch in {stage_dir}: "
                    f"expected {expected_tx_id!r}, got {marker_tx!r}"
                )
    return entries


def remove_stage_dir_safe(
    stage_dir: Path,
    *,
    canonical_target: Path,
    expected_gen_id: str | None,
    expected_tx_id: str | None = None,
    require_marker: bool,
) -> None:
    """Safely reclaim a verified stage directory (EXR/tmp first, manifest next, marker last)."""
    if lstat_no_blocked_reparse(stage_dir) is None:
        return
    entries = verify_stage_dir_safe(
        stage_dir,
        canonical_target=canonical_target,
        expected_gen_id=expected_gen_id,
        expected_tx_id=expected_tx_id,
        require_marker=require_marker,
    )
    # Ordered removal: temp/EXRs first, manifest next, stage marker last
    other_files = [
        p for p in entries if p.name not in ("manifest.json", STAGE_MARKER_FILENAME)
    ]
    for p in other_files:
        os.unlink(p)
    manifest_p = stage_dir / "manifest.json"
    if manifest_p.exists():
        os.unlink(manifest_p)
    marker_p = stage_dir / STAGE_MARKER_FILENAME
    if marker_p.exists():
        os.unlink(marker_p)
    os.rmdir(stage_dir)


def _verify_target_matches_prev(
    target_dir: Path,
    orig_kind: str,
    prev_gen_id: str | None,
    manifest_validator: Callable[[Path], tuple[str, set[str]]],
) -> None:
    entries = list_dir_regular_entries(target_dir)
    if orig_kind == "EMPTY":
        if entries:
            raise OutputDirectoryUnsafeError(
                f"Expected empty directory at {target_dir} during recovery, found {len(entries)} entries"
            )
        return
    if orig_kind == "OWNED":
        manifest_p = target_dir / "manifest.json"
        if not manifest_p.exists():
            raise OutputDirectoryUnsafeError(
                f"Expected owned manifest.json at {target_dir} during recovery"
            )
        gen_id, expected_exrs = manifest_validator(manifest_p)
        if gen_id != prev_gen_id:
            raise OutputDirectoryUnsafeError(
                f"Target generation_id {gen_id!r} != expected {prev_gen_id!r} at {target_dir}"
            )
        actual_names = {p.name for p in entries}
        expected_names = expected_exrs | {"manifest.json"}
        if actual_names != expected_names:
            raise OutputDirectoryUnsafeError(
                f"Target file set mismatch at {target_dir} during recovery"
            )
        return
    raise OutputDirectoryUnsafeError(
        f"Unexpected existing directory at {target_dir} with orig_target_kind={orig_kind!r}"
    )


def _verify_target_matches_new(
    target_dir: Path,
    new_gen_id: str,
    manifest_validator: Callable[[Path], tuple[str, set[str]]],
) -> None:
    entries = list_dir_regular_entries(target_dir)
    manifest_p = target_dir / "manifest.json"
    if not manifest_p.exists():
        raise OutputDirectoryUnsafeError(
            f"Expected new generation manifest.json at {target_dir} during recovery"
        )
    gen_id, expected_exrs = manifest_validator(manifest_p)
    if gen_id != new_gen_id:
        raise OutputDirectoryUnsafeError(
            f"Target generation_id {gen_id!r} != expected new generation {new_gen_id!r}"
        )
    actual_names = {p.name for p in entries}
    expected_names = expected_exrs | {"manifest.json"}
    if actual_names != expected_names:
        raise OutputDirectoryUnsafeError(
            f"New target file set mismatch at {target_dir} during recovery"
        )
    # Verify every new EXR header belongs to new_gen_id before retiring any backup.
    for epath in entries:
        if epath.name == "manifest.json":
            continue
        exr_gen = read_exr_generation_id(epath)
        if exr_gen != new_gen_id:
            raise OutputDirectoryUnsafeError(
                f"New target EXR ownership mismatch for {epath}: "
                f"expected hoy:generation_id={new_gen_id!r}, got {exr_gen!r}"
            )


def cleanup_trash_dir_nonfatal(
    trash_dir: Path,
    expected_gen_id: str,
    manifest_validator: Callable[[Path], tuple[str, set[str]]],
    warnings: list[str],
) -> bool:
    """Non-fatally delete subset of verified owned files from .trash.<gen> (EXRs first, manifest last).

    Returns True if the trash directory was completely removed, False otherwise.
    """
    try:
        if lstat_no_blocked_reparse(trash_dir) is None:
            return True
        entries = list_dir_regular_entries(trash_dir)
        manifest_p = trash_dir / "manifest.json"
        exr_files: list[Path] = []
        for epath in entries:
            if epath.name == "manifest.json":
                continue
            if not EXR_FILE_RE.fullmatch(epath.name):
                warnings.append(
                    f"Skipping trash cleanup of {trash_dir}: unexpected file {epath.name!r}"
                )
                return False
            exr_files.append(epath)

        if manifest_p.exists():
            gen_id, _ = manifest_validator(manifest_p)
            if gen_id != expected_gen_id:
                warnings.append(
                    f"Skipping trash cleanup of {trash_dir}: manifest generation_id "
                    f"{gen_id!r} != {expected_gen_id!r}"
                )
                return False

        # Verify every EXR's OIIO generation_id BEFORE deleting any file
        for exr_p in exr_files:
            gen_id = read_exr_generation_id(exr_p)
            if gen_id != expected_gen_id:
                warnings.append(
                    f"Skipping trash cleanup of {trash_dir}: {exr_p.name} generation_id "
                    f"{gen_id!r} != {expected_gen_id!r}"
                )
                return False

        for exr_p in exr_files:
            os.unlink(exr_p)
        if manifest_p.exists():
            os.unlink(manifest_p)
        os.rmdir(trash_dir)
        return True
    except (OSError, WaterCausticsError) as exc:
        warnings.append(f"Non-fatal trash cleanup warning for {trash_dir}: {exc}")
        return False


def _unlink_journal_nonfatal(journal_path: Path, warnings: list[str]) -> bool:
    """Best-effort unlink of recovery journal; returns True iff journal no longer exists."""
    try:
        if lstat_no_blocked_reparse(journal_path) is not None:
            os.unlink(journal_path)
        return True
    except (OSError, WaterCausticsError) as exc:
        warnings.append(f"Non-fatal journal cleanup warning for {journal_path}: {exc}")
        return False


def decide_recovery_action(
    *,
    journal: dict[str, Any] | None,
    target_exists: bool,
    stage_count: int,
    backup_count: int,
    trash_count: int,
    stage_matches_journal: bool = True,
    backup_matches_journal: bool = True,
    trash_matches_journal: bool = True,
) -> str:
    """Pure recovery state classifier returning an explicit action token with no I/O."""
    if stage_count > 1 or backup_count > 1 or trash_count > 1:
        return "UNSAFE_MULTIPLE_SIBLINGS"

    has_stage = stage_count == 1
    has_backup = backup_count == 1
    has_trash = trash_count == 1

    if journal is None:
        if has_backup or has_trash:
            return "UNSAFE_UNJOURNALED_SIBLING"
        if has_stage:
            return "RECLAIM_ORPHAN_STAGE"
        return "NONE"

    if has_stage and not stage_matches_journal:
        return "UNSAFE_SIBLING_MISMATCH"
    if has_backup and not backup_matches_journal:
        return "UNSAFE_SIBLING_MISMATCH"
    if has_trash and not trash_matches_journal:
        return "UNSAFE_SIBLING_MISMATCH"
    if has_backup and has_trash:
        return "UNSAFE_CONTRADICTORY"

    orig_kind: str = journal["orig_target_kind"]
    prev_gen: str | None = journal["prev_generation_id"]
    phase: str = journal["phase"]

    # State 1: Old target intact + optional matching stage (pre-backup or pre-rename SWAP_BACKUP)
    if target_exists and not has_backup and not has_trash and phase in ("STAGING", "SWAP_BACKUP"):
        if orig_kind in ("EMPTY", "OWNED"):
            return "KEEP_TARGET_RECLAIM_STAGE"
        return "UNSAFE_CONTRADICTORY"

    # State 2: Missing target + matching backup (no trash)
    if not target_exists and has_backup and not has_trash:
        if orig_kind in ("EMPTY", "OWNED"):
            return "RESTORE_BACKUP"
        return "UNSAFE_CONTRADICTORY"

    # State 3: New target + matching old backup (no trash)
    if target_exists and has_backup and not has_trash:
        if orig_kind in ("EMPTY", "OWNED"):
            return "RETIRE_BACKUP"
        return "UNSAFE_CONTRADICTORY"

    # State 4: New target + partial trash (no backup)
    if target_exists and not has_backup and has_trash:
        if prev_gen is not None and orig_kind == "OWNED":
            return "RESUME_TRASH"
        return "UNSAFE_CONTRADICTORY"

    # State 4b: SWAP_LIVE with target present and no backup/trash (publish or rollback completed)
    if target_exists and not has_backup and not has_trash and phase == "SWAP_LIVE":
        return "VERIFY_SWAP_LIVE_TARGET"

    # State 4c: TRASH with target present and no backup/trash (crash before journal unlink)
    if target_exists and not has_backup and not has_trash and phase == "TRASH":
        return "VERIFY_TRASH_COMPLETE"

    # State 5: Missing target + optional stage + no prior gen (ABSENT target)
    if (
        not target_exists
        and not has_backup
        and not has_trash
        and prev_gen is None
        and orig_kind == "ABSENT"
    ):
        return "RECLAIM_ABSENT_TARGET_STAGE"

    return "UNSAFE_CONTRADICTORY"


def reconcile_recovery_state(
    canonical_target: Path,
    journal_path: Path,
    manifest_validator: Callable[[Path], tuple[str, set[str]]],
    warnings: list[str],
) -> bool:
    """Reconcile all 6 journal/sibling recovery states under an active OS lock.

    Returns True iff recovery fully completed and no journal remains on disk.
    Returns False when non-fatal cleanup warnings left an unresolved journal on disk.
    """
    parent = canonical_target.parent
    name = canonical_target.name
    journal = read_journal(journal_path, canonical_target, name)
    stages, backups, trashes = discover_siblings(parent, name)
    target_exists = dir_identity(canonical_target) is not None

    stage_matches = True
    backup_matches = True
    trash_matches = True
    if journal is not None:
        j_stage = parent / journal["stage_dir_name"]
        j_backup = parent / journal["backup_dir_name"]
        j_trash = parent / journal["trash_dir_name"]
        stage_matches = (not stages) or (_norm_path_key(stages[0]) == _norm_path_key(j_stage))
        backup_matches = (not backups) or (_norm_path_key(backups[0]) == _norm_path_key(j_backup))
        trash_matches = (not trashes) or (_norm_path_key(trashes[0]) == _norm_path_key(j_trash))

    action = decide_recovery_action(
        journal=journal,
        target_exists=target_exists,
        stage_count=len(stages),
        backup_count=len(backups),
        trash_count=len(trashes),
        stage_matches_journal=stage_matches,
        backup_matches_journal=backup_matches,
        trash_matches_journal=trash_matches,
    )

    if action == "NONE":
        return True

    if action == "RECLAIM_ORPHAN_STAGE":
        remove_stage_dir_safe(
            stages[0],
            canonical_target=canonical_target,
            expected_gen_id=None,
            require_marker=True,
        )
        return True

    if action.startswith("UNSAFE_"):
        raise OutputDirectoryUnsafeError(
            f"Unrecognized or contradictory recovery state ({action}) for {canonical_target}; "
            "preserving all data"
        )

    if journal is None:
        raise RuntimeError(
            f"Missing recovery journal for action {action!r} on {canonical_target}"
        )
    tx_id: str = journal["tx_id"]
    j_stage = parent / journal["stage_dir_name"]
    j_backup = parent / journal["backup_dir_name"]
    j_trash = parent / journal["trash_dir_name"]
    orig_kind: str = journal["orig_target_kind"]
    prev_gen: str | None = journal["prev_generation_id"]
    new_gen: str = journal["new_generation_id"]
    has_stage = bool(stages)

    # State 1: Old target + matching stage (STAGING or pre-rename SWAP_BACKUP)
    if action == "KEEP_TARGET_RECLAIM_STAGE":
        _verify_target_matches_prev(canonical_target, orig_kind, prev_gen, manifest_validator)
        if has_stage:
            remove_stage_dir_safe(
                j_stage,
                canonical_target=canonical_target,
                expected_gen_id=new_gen,
                expected_tx_id=tx_id,
                require_marker=False,
            )
        os.unlink(journal_path)
        return True

    # State 2: Missing target + matching backup (no trash)
    if action == "RESTORE_BACKUP":
        _verify_target_matches_prev(j_backup, orig_kind, prev_gen, manifest_validator)
        if has_stage:
            verify_stage_dir_safe(
                j_stage,
                canonical_target=canonical_target,
                expected_gen_id=new_gen,
                expected_tx_id=tx_id,
                require_marker=False,
            )
        try:
            os.rename(j_backup, canonical_target)
        except OSError as exc:
            if is_sharing_or_access_error(exc):
                raise OutputDirectoryInUseError(
                    f"Cannot restore backup {j_backup} -> {canonical_target}: {exc}"
                ) from exc
            raise OutputDirectoryUnsafeError(
                f"Failed restoring backup {j_backup} -> {canonical_target}: {exc}"
            ) from exc
        if has_stage:
            remove_stage_dir_safe(
                j_stage,
                canonical_target=canonical_target,
                expected_gen_id=new_gen,
                expected_tx_id=tx_id,
                require_marker=False,
            )
        os.unlink(journal_path)
        return True

    # State 3: New target + matching old backup (no trash)
    if action == "RETIRE_BACKUP":
        _verify_target_matches_new(canonical_target, new_gen, manifest_validator)
        _verify_target_matches_prev(j_backup, orig_kind, prev_gen, manifest_validator)
        if has_stage:
            remove_stage_dir_safe(
                j_stage,
                canonical_target=canonical_target,
                expected_gen_id=new_gen,
                expected_tx_id=tx_id,
                require_marker=False,
            )
        if orig_kind == "EMPTY":
            try:
                os.rmdir(j_backup)
            except OSError as exc:
                warnings.append(f"Non-fatal empty backup cleanup warning for {j_backup}: {exc}")
                return False
            return _unlink_journal_nonfatal(journal_path, warnings)
        # OWNED: move backup -> trash, update journal to TRASH, run subset cleanup
        try:
            os.rename(j_backup, j_trash)
            updated = dict(journal)
            updated["phase"] = "TRASH"
            write_journal(journal_path, updated)
        except (OSError, WaterCausticsError) as exc:
            warnings.append(f"Non-fatal backup retirement warning for {j_backup}: {exc}")
            return False
        if cleanup_trash_dir_nonfatal(j_trash, prev_gen or "", manifest_validator, warnings):
            return _unlink_journal_nonfatal(journal_path, warnings)
        return False

    # State 4: New target + partial trash (no backup)
    if action == "RESUME_TRASH":
        _verify_target_matches_new(canonical_target, new_gen, manifest_validator)
        if has_stage:
            remove_stage_dir_safe(
                j_stage,
                canonical_target=canonical_target,
                expected_gen_id=new_gen,
                expected_tx_id=tx_id,
                require_marker=False,
            )
        if cleanup_trash_dir_nonfatal(j_trash, prev_gen or "", manifest_validator, warnings):
            return _unlink_journal_nonfatal(journal_path, warnings)
        return False

    # State 4b: SWAP_LIVE with target present and no backup/trash (publish OR rollback completed)
    if action == "VERIFY_SWAP_LIVE_TARGET":
        matched = False
        try:
            _verify_target_matches_new(canonical_target, new_gen, manifest_validator)
            matched = True
        except OutputDirectoryUnsafeError:
            if orig_kind in ("EMPTY", "OWNED"):
                _verify_target_matches_prev(
                    canonical_target, orig_kind, prev_gen, manifest_validator
                )
                matched = True
            else:
                raise
        if not matched:
            raise OutputDirectoryUnsafeError(
                f"Target {canonical_target} matches neither new nor previous generation"
            )
        if has_stage:
            remove_stage_dir_safe(
                j_stage,
                canonical_target=canonical_target,
                expected_gen_id=new_gen,
                expected_tx_id=tx_id,
                require_marker=False,
            )
        return _unlink_journal_nonfatal(journal_path, warnings)

    # State 4c: TRASH with target present and no backup/trash (crash before journal unlink)
    if action == "VERIFY_TRASH_COMPLETE":
        _verify_target_matches_new(canonical_target, new_gen, manifest_validator)
        if has_stage:
            remove_stage_dir_safe(
                j_stage,
                canonical_target=canonical_target,
                expected_gen_id=new_gen,
                expected_tx_id=tx_id,
                require_marker=False,
            )
        return _unlink_journal_nonfatal(journal_path, warnings)

    # State 5: Missing target + stage (or pre-mkdir journal) + no prior gen
    if action == "RECLAIM_ABSENT_TARGET_STAGE":
        if has_stage:
            remove_stage_dir_safe(
                j_stage,
                canonical_target=canonical_target,
                expected_gen_id=new_gen,
                expected_tx_id=tx_id,
                require_marker=False,
            )
        os.unlink(journal_path)
        return True

    raise OutputDirectoryUnsafeError(
        f"Unhandled recovery action {action!r} for {canonical_target}; preserving all data"
    )
