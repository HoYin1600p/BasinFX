"""Journal validation, stage verification, trash cleanup, and crash recovery."""

from __future__ import annotations

import os
import stat
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ._manifest import (
    loads_strict_json,
    write_json_atomic,
)
from ._recovery_fs import (
    BLOCKED_REPARSE_TAGS,
    EXR_FILE_RE,
    FILE_ATTRIBUTE_REPARSE_POINT,
    HEX32_RE,
    IO_REPARSE_TAG_MOUNT_POINT,
    IO_REPARSE_TAG_SYMLINK,
    LOCK_OFFSET,
    LOCK_SUFFIX,
    STAGE_FILE_RE,
    STAGE_MARKER_FILENAME,
    TX_JOURNAL_SUFFIX,
    _norm_path_key,
    _require_hex32,
    canonicalize_no_blocked_reparse,
    dir_identity,
    discover_siblings,
    inspect_unresolved_ancestors,
    is_blocked_reparse,
    is_sharing_or_access_error,
    list_dir_regular_entries,
    lstat_no_blocked_reparse,
    paths_equal,
    paths_overlap,
    read_exr_generation_id,
    read_stage_marker,
    release_lock,
    try_acquire_lock,
    validate_target_path,
)
from .config import (
    OutputDirectoryInUseError,
    OutputDirectoryUnsafeError,
    StrictJsonError,
    WaterCausticsError,
)

VALID_JOURNAL_PHASES: tuple[str, ...] = ("STAGING", "SWAP_BACKUP", "SWAP_LIVE", "TRASH")
VALID_ORIG_TARGET_KINDS: tuple[str, ...] = ("ABSENT", "EMPTY", "OWNED")
_MAX_JOURNAL_BYTES: int = 1024 * 1024

__all__ = [
    "STAGE_MARKER_FILENAME",
    "TX_JOURNAL_SUFFIX",
    "LOCK_SUFFIX",
    "LOCK_OFFSET",
    "IO_REPARSE_TAG_SYMLINK",
    "IO_REPARSE_TAG_MOUNT_POINT",
    "BLOCKED_REPARSE_TAGS",
    "FILE_ATTRIBUTE_REPARSE_POINT",
    "VALID_JOURNAL_PHASES",
    "VALID_ORIG_TARGET_KINDS",
    "STAGE_FILE_RE",
    "EXR_FILE_RE",
    "HEX32_RE",
    "is_sharing_or_access_error",
    "is_blocked_reparse",
    "lstat_no_blocked_reparse",
    "dir_identity",
    "paths_equal",
    "paths_overlap",
    "canonicalize_no_blocked_reparse",
    "inspect_unresolved_ancestors",
    "validate_target_path",
    "try_acquire_lock",
    "release_lock",
    "read_exr_generation_id",
    "discover_siblings",
    "list_dir_regular_entries",
    "read_journal",
    "write_journal",
    "read_stage_marker",
    "verify_stage_dir_safe",
    "remove_stage_dir_safe",
    "cleanup_trash_dir_nonfatal",
    "decide_recovery_action",
    "reconcile_recovery_state",
]


def _validate_journal_fields(
    data: dict[str, Any], canonical_target: Path, target_name: str
) -> None:
    tx_id = _require_hex32(data.get("tx_id"), "journal tx_id")
    j_target = data.get("canonical_target")
    if not isinstance(j_target, str) or _norm_path_key(j_target) != _norm_path_key(canonical_target):
        raise OutputDirectoryUnsafeError(
            f"Journal canonical_target {j_target!r} does not match {str(canonical_target)!r}"
        )
    orig_kind = data.get("orig_target_kind")
    if orig_kind not in VALID_ORIG_TARGET_KINDS:
        raise OutputDirectoryUnsafeError(f"Invalid journal orig_target_kind: {orig_kind!r}")
    prev_gen = data.get("prev_generation_id")
    if prev_gen is not None:
        _require_hex32(prev_gen, "journal prev_generation_id")
    new_gen = _require_hex32(data.get("new_generation_id"), "journal new_generation_id")
    if (orig_kind == "OWNED") != (prev_gen is not None):
        raise OutputDirectoryUnsafeError(
            f"Journal orig_target_kind=={orig_kind!r} conflicts with prev_generation_id={prev_gen!r}"
        )
    bak_tag = prev_gen if prev_gen is not None else tx_id
    expected_names = (
        ("stage_dir_name", f".{target_name}.stage.{new_gen}"),
        ("backup_dir_name", f".{target_name}.backup.{bak_tag}"),
        ("trash_dir_name", f".{target_name}.trash.{bak_tag}"),
    )
    for key, expected in expected_names:
        actual = data.get(key)
        if actual != expected:
            raise OutputDirectoryUnsafeError(
                f"Journal {key} {actual!r} does not match canonical {expected!r}"
            )
    phase = data.get("phase")
    if phase not in VALID_JOURNAL_PHASES:
        raise OutputDirectoryUnsafeError(f"Invalid journal phase: {phase!r}")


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
    _validate_journal_fields(data, canonical_target, target_name)
    return data


def write_journal(journal_path: Path, record: dict[str, Any]) -> None:
    """Persist recovery journal atomically via temp file + fsync + replace."""
    lstat_no_blocked_reparse(journal_path)
    write_json_atomic(journal_path, record)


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
    for p in entries:
        if p.name not in ("manifest.json", STAGE_MARKER_FILENAME):
            os.unlink(p)
    for name in ("manifest.json", STAGE_MARKER_FILENAME):
        path = stage_dir / name
        if path.exists():
            os.unlink(path)
    os.rmdir(stage_dir)


def _verify_manifest_dir(
    target_dir: Path,
    expected_gen_id: str | None,
    manifest_validator: Callable[[Path], tuple[str, set[str]]],
    *,
    label: str,
) -> list[Path]:
    entries = list_dir_regular_entries(target_dir)
    manifest_p = target_dir / "manifest.json"
    if not manifest_p.exists():
        raise OutputDirectoryUnsafeError(
            f"Expected {label} manifest.json at {target_dir} during recovery"
        )
    gen_id, expected_exrs = manifest_validator(manifest_p)
    if gen_id != expected_gen_id:
        raise OutputDirectoryUnsafeError(
            f"Target generation_id {gen_id!r} != expected {expected_gen_id!r} at {target_dir}"
        )
    if {p.name for p in entries} != (expected_exrs | {"manifest.json"}):
        raise OutputDirectoryUnsafeError(
            f"{label.capitalize()} file set mismatch at {target_dir} during recovery"
        )
    return entries


def _verify_target_matches_prev(
    target_dir: Path,
    orig_kind: str,
    prev_gen_id: str | None,
    manifest_validator: Callable[[Path], tuple[str, set[str]]],
) -> None:
    if orig_kind == "EMPTY":
        entries = list_dir_regular_entries(target_dir)
        if entries:
            raise OutputDirectoryUnsafeError(
                f"Expected empty directory at {target_dir} during recovery, found {len(entries)} entries"
            )
        return
    if orig_kind == "OWNED":
        _verify_manifest_dir(target_dir, prev_gen_id, manifest_validator, label="owned")
        return
    raise OutputDirectoryUnsafeError(
        f"Unexpected existing directory at {target_dir} with orig_target_kind={orig_kind!r}"
    )


def _verify_target_matches_new(
    target_dir: Path,
    new_gen_id: str,
    manifest_validator: Callable[[Path], tuple[str, set[str]]],
) -> None:
    entries = _verify_manifest_dir(
        target_dir, new_gen_id, manifest_validator, label="new generation"
    )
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
    """Non-fatally delete subset of verified owned files from .trash.<gen> (EXRs first, manifest last)."""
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
    if max(stage_count, backup_count, trash_count) > 1:
        return "UNSAFE_MULTIPLE_SIBLINGS"

    has_stage, has_backup, has_trash = stage_count == 1, backup_count == 1, trash_count == 1
    if journal is None:
        if has_backup or has_trash:
            return "UNSAFE_UNJOURNALED_SIBLING"
        return "RECLAIM_ORPHAN_STAGE" if has_stage else "NONE"

    if (
        (has_stage and not stage_matches_journal)
        or (has_backup and not backup_matches_journal)
        or (has_trash and not trash_matches_journal)
    ):
        return "UNSAFE_SIBLING_MISMATCH"
    if has_backup and has_trash:
        return "UNSAFE_CONTRADICTORY"

    orig_kind: str = journal["orig_target_kind"]
    prev_gen: str | None = journal["prev_generation_id"]
    phase: str = journal["phase"]
    is_prior_dir = orig_kind in ("EMPTY", "OWNED")

    action_table: dict[tuple[bool, bool, bool], str | None] = {
        (True, False, False): (
            "KEEP_TARGET_RECLAIM_STAGE" if phase in ("STAGING", "SWAP_BACKUP") and is_prior_dir
            else "VERIFY_SWAP_LIVE_TARGET" if phase == "SWAP_LIVE"
            else "VERIFY_TRASH_COMPLETE" if phase == "TRASH"
            else None
        ),
        (False, True, False): "RESTORE_BACKUP" if is_prior_dir else None,
        (True, True, False): "RETIRE_BACKUP" if is_prior_dir else None,
        (True, False, True): "RESUME_TRASH" if prev_gen is not None and orig_kind == "OWNED" else None,
        (False, False, False): "RECLAIM_ABSENT_TARGET_STAGE" if prev_gen is None and orig_kind == "ABSENT" else None,
    }
    action = action_table.get((target_exists, has_backup, has_trash))
    return action if action is not None else "UNSAFE_CONTRADICTORY"


def _cleanup_stage_if_present(
    has_stage: bool, j_stage: Path, target: Path, new_gen: str, tx_id: str
) -> None:
    if has_stage:
        remove_stage_dir_safe(
            j_stage,
            canonical_target=target,
            expected_gen_id=new_gen,
            expected_tx_id=tx_id,
            require_marker=False,
        )


def _apply_restore_backup(
    target: Path,
    journal_path: Path,
    j_stage: Path,
    j_backup: Path,
    orig_kind: str,
    prev_gen: str | None,
    new_gen: str,
    tx_id: str,
    has_stage: bool,
    manifest_validator: Callable[[Path], tuple[str, set[str]]],
) -> bool:
    _verify_target_matches_prev(j_backup, orig_kind, prev_gen, manifest_validator)
    if has_stage:
        verify_stage_dir_safe(
            j_stage,
            canonical_target=target,
            expected_gen_id=new_gen,
            expected_tx_id=tx_id,
            require_marker=False,
        )
    try:
        os.rename(j_backup, target)
    except OSError as exc:
        if is_sharing_or_access_error(exc):
            raise OutputDirectoryInUseError(
                f"Cannot restore backup {j_backup} -> {target}: {exc}"
            ) from exc
        raise OutputDirectoryUnsafeError(
            f"Failed restoring backup {j_backup} -> {target}: {exc}"
        ) from exc
    _cleanup_stage_if_present(has_stage, j_stage, target, new_gen, tx_id)
    os.unlink(journal_path)
    return True


def _apply_retire_backup(
    target: Path,
    journal_path: Path,
    journal: dict[str, Any],
    j_stage: Path,
    j_backup: Path,
    j_trash: Path,
    orig_kind: str,
    prev_gen: str | None,
    new_gen: str,
    tx_id: str,
    has_stage: bool,
    manifest_validator: Callable[[Path], tuple[str, set[str]]],
    warnings: list[str],
) -> bool:
    _verify_target_matches_new(target, new_gen, manifest_validator)
    _verify_target_matches_prev(j_backup, orig_kind, prev_gen, manifest_validator)
    _cleanup_stage_if_present(has_stage, j_stage, target, new_gen, tx_id)
    if orig_kind == "EMPTY":
        try:
            os.rmdir(j_backup)
        except OSError as exc:
            warnings.append(f"Non-fatal empty backup cleanup warning for {j_backup}: {exc}")
            return False
        return _unlink_journal_nonfatal(journal_path, warnings)
    try:
        os.rename(j_backup, j_trash)
        write_journal(journal_path, {**journal, "phase": "TRASH"})
    except (OSError, WaterCausticsError) as exc:
        warnings.append(f"Non-fatal backup retirement warning for {j_backup}: {exc}")
        return False
    if cleanup_trash_dir_nonfatal(j_trash, prev_gen or "", manifest_validator, warnings):
        return _unlink_journal_nonfatal(journal_path, warnings)
    return False


def _verify_swap_live_target(
    target: Path,
    orig_kind: str,
    prev_gen: str | None,
    new_gen: str,
    manifest_validator: Callable[[Path], tuple[str, set[str]]],
) -> None:
    try:
        _verify_target_matches_new(target, new_gen, manifest_validator)
    except OutputDirectoryUnsafeError:
        if orig_kind in ("EMPTY", "OWNED"):
            _verify_target_matches_prev(target, orig_kind, prev_gen, manifest_validator)
        else:
            raise


def reconcile_recovery_state(
    canonical_target: Path,
    journal_path: Path,
    manifest_validator: Callable[[Path], tuple[str, set[str]]],
    warnings: list[str],
) -> bool:
    """Reconcile all journal/sibling recovery states under an active OS lock."""
    parent, name = canonical_target.parent, canonical_target.name
    journal = read_journal(journal_path, canonical_target, name)
    stages, backups, trashes = discover_siblings(parent, name)
    target_exists = dir_identity(canonical_target) is not None

    def _matches(found: list[Path], key: str) -> bool:
        return journal is None or (not found) or _norm_path_key(found[0]) == _norm_path_key(parent / journal[key])

    action = decide_recovery_action(
        journal=journal,
        target_exists=target_exists,
        stage_count=len(stages),
        backup_count=len(backups),
        trash_count=len(trashes),
        stage_matches_journal=_matches(stages, "stage_dir_name"),
        backup_matches_journal=_matches(backups, "backup_dir_name"),
        trash_matches_journal=_matches(trashes, "trash_dir_name"),
    )
    if action == "NONE":
        return True
    if action == "RECLAIM_ORPHAN_STAGE":
        remove_stage_dir_safe(stages[0], canonical_target=canonical_target, expected_gen_id=None, require_marker=True)
        return True
    if action.startswith("UNSAFE_"):
        raise OutputDirectoryUnsafeError(
            f"Unrecognized or contradictory recovery state ({action}) for {canonical_target}; preserving all data"
        )
    if journal is None:
        raise RuntimeError(f"Missing recovery journal for action {action!r} on {canonical_target}")

    tx_id: str = journal["tx_id"]
    j_stage = parent / journal["stage_dir_name"]
    j_backup = parent / journal["backup_dir_name"]
    j_trash = parent / journal["trash_dir_name"]
    orig_kind: str = journal["orig_target_kind"]
    prev_gen: str | None = journal["prev_generation_id"]
    new_gen: str = journal["new_generation_id"]
    has_stage = bool(stages)

    if action == "RESTORE_BACKUP":
        return _apply_restore_backup(
            canonical_target, journal_path, j_stage, j_backup, orig_kind, prev_gen, new_gen, tx_id, has_stage, manifest_validator
        )
    if action == "RETIRE_BACKUP":
        return _apply_retire_backup(
            canonical_target, journal_path, journal, j_stage, j_backup, j_trash, orig_kind, prev_gen, new_gen, tx_id, has_stage, manifest_validator, warnings
        )
    if action == "KEEP_TARGET_RECLAIM_STAGE":
        _verify_target_matches_prev(canonical_target, orig_kind, prev_gen, manifest_validator)
        _cleanup_stage_if_present(has_stage, j_stage, canonical_target, new_gen, tx_id)
        os.unlink(journal_path)
        return True
    if action == "RECLAIM_ABSENT_TARGET_STAGE":
        _cleanup_stage_if_present(has_stage, j_stage, canonical_target, new_gen, tx_id)
        os.unlink(journal_path)
        return True
    if action == "RESUME_TRASH":
        _verify_target_matches_new(canonical_target, new_gen, manifest_validator)
        _cleanup_stage_if_present(has_stage, j_stage, canonical_target, new_gen, tx_id)
        return cleanup_trash_dir_nonfatal(j_trash, prev_gen or "", manifest_validator, warnings) and _unlink_journal_nonfatal(journal_path, warnings)
    if action == "VERIFY_SWAP_LIVE_TARGET":
        _verify_swap_live_target(canonical_target, orig_kind, prev_gen, new_gen, manifest_validator)
        _cleanup_stage_if_present(has_stage, j_stage, canonical_target, new_gen, tx_id)
        return _unlink_journal_nonfatal(journal_path, warnings)
    if action == "VERIFY_TRASH_COMPLETE":
        _verify_target_matches_new(canonical_target, new_gen, manifest_validator)
        _cleanup_stage_if_present(has_stage, j_stage, canonical_target, new_gen, tx_id)
        return _unlink_journal_nonfatal(journal_path, warnings)

    raise OutputDirectoryUnsafeError(
        f"Unhandled recovery action {action!r} for {canonical_target}; preserving all data"
    )
