"""Transactional staged output directory writer with durable sibling journal recovery."""

from __future__ import annotations

import os
import shutil
import uuid
from pathlib import Path
from typing import BinaryIO, Callable, Iterable

from ._manifest import write_json_atomic
from ._recovery import (
    LOCK_SUFFIX,
    STAGE_MARKER_FILENAME,
    TX_JOURNAL_SUFFIX,
    cleanup_trash_dir_nonfatal,
    dir_identity,
    discover_siblings,
    is_sharing_or_access_error,
    list_dir_regular_entries,
    lstat_no_blocked_reparse,
    reconcile_recovery_state,
    read_exr_generation_id,
    release_lock,
    remove_stage_dir_safe,
    try_acquire_lock,
    validate_target_path,
    write_journal,
)
from .config import (
    VERIFY_FILES_PER_UNIT,
    ExrIOError,
    OutputDirectoryExistsError,
    OutputDirectoryInUseError,
    OutputDirectoryLockedError,
    OutputDirectoryRecoveryError,
    OutputDirectoryUnsafeError,
    WaterCausticsError,
)
from ._manifest import derive_canonical_sequence_files

__all__ = [
    "STAGE_MARKER_FILENAME",
    "TX_JOURNAL_SUFFIX",
    "ExrIOError",
    "OutputDirectoryExistsError",
    "OutputDirectoryUnsafeError",
    "OutputDirectoryLockedError",
    "OutputDirectoryInUseError",
    "OutputDirectoryRecoveryError",
    "derive_canonical_sequence_files",
    "OutputTransaction",
]


class OutputTransaction:
    """Atomic two-rename directory transaction guarded by a sibling OS lock and journal."""

    def __init__(
        self,
        out_dir: str | Path,
        *,
        overwrite: bool,
        required_disk_bytes: int,
        forbidden_aliases: Iterable[str | Path] = (),
        manifest_validator: Callable[[Path], tuple[str, set[str]]],
    ) -> None:
        self._raw_out_dir = Path(out_dir)
        self._overwrite = bool(overwrite)
        self._required_disk_bytes = int(required_disk_bytes)
        self._forbidden_aliases = tuple(forbidden_aliases)
        self._manifest_validator = manifest_validator

        self._tx_id: str = uuid.uuid4().hex
        self._generation_id: str = uuid.uuid4().hex
        self._canonical_target: Path | None = None
        self._lock_path: Path | None = None
        self._journal_path: Path | None = None
        self._stage_dir: Path | None = None
        self._backup_dir: Path | None = None
        self._trash_dir: Path | None = None
        self._lock_fh: BinaryIO | None = None

        self._orig_target_kind: str = "ABSENT"
        self._orig_target_id: tuple[int, int] | None = None
        self._stage_dir_id: tuple[int, int] | None = None
        self._prev_generation_id: str | None = None
        self._journal_record: dict[str, object] | None = None
        self._pending_verify: list[tuple[Path, str]] = []

        self._entered: bool = False
        self._committed: bool = False
        self._closed: bool = False
        self._preserve_recovery_evidence: bool = False
        self._warnings: list[str] = []

    @property
    def generation_id(self) -> str:
        return self._generation_id

    @property
    def stage_dir(self) -> Path:
        if self._stage_dir is None:
            raise OutputDirectoryUnsafeError("OutputTransaction has not been entered")
        return self._stage_dir

    @property
    def target_dir(self) -> Path:
        if self._canonical_target is None:
            _, canonical = validate_target_path(self._raw_out_dir, self._forbidden_aliases)
            return canonical
        return self._canonical_target

    @property
    def warnings(self) -> tuple[str, ...]:
        return tuple(self._warnings)

    @property
    def prev_generation_id(self) -> str | None:
        return self._prev_generation_id

    @property
    def orig_target_kind(self) -> str:
        return self._orig_target_kind

    def __enter__(self) -> "OutputTransaction":
        if self._entered:
            raise OutputDirectoryUnsafeError("OutputTransaction cannot be entered twice")
        _, canonical = validate_target_path(self._raw_out_dir, self._forbidden_aliases)
        self._canonical_target = canonical
        parent = canonical.parent
        name = canonical.name

        if not parent.exists():
            parent.mkdir(parents=True, exist_ok=True)
        # Re-verify parent is not a blocked reparse point
        parent_id = dir_identity(parent)
        if parent_id is None:
            raise OutputDirectoryUnsafeError(f"Parent directory unavailable: {parent}")

        self._lock_path = parent / f".{name}{LOCK_SUFFIX}"
        self._journal_path = parent / f".{name}{TX_JOURNAL_SUFFIX}"

        fh = try_acquire_lock(self._lock_path)
        if fh is None:
            raise OutputDirectoryLockedError(
                f"Output directory is locked by another writer: {canonical}"
            )
        self._lock_fh = fh

        try:
            # Verify journal path safety before reading
            lstat_no_blocked_reparse(self._journal_path)

            # Reconcile all 6 recovery states under the OS lock
            fully_resolved = reconcile_recovery_state(
                canonical,
                self._journal_path,
                self._manifest_validator,
                self._warnings,
            )
            if not fully_resolved or lstat_no_blocked_reparse(self._journal_path) is not None:
                rem_parts: list[str] = []
                try:
                    rem_stages, rem_backups, rem_trashes = discover_siblings(parent, name)
                    rem_paths = [str(p) for p in (*rem_stages, *rem_backups, *rem_trashes)]
                    if rem_paths:
                        rem_parts.append(f"unresolved siblings: {', '.join(rem_paths)}")
                except (OSError, WaterCausticsError) as scan_exc:
                    rem_parts.append(f"sibling scan error: {scan_exc}")
                if self._warnings:
                    rem_parts.append(f"warnings: {'; '.join(self._warnings)}")
                detail = f" ({'; '.join(rem_parts)})" if rem_parts else ""
                raise OutputDirectoryInUseError(
                    f"Previous transaction recovery for {canonical} is still incomplete "
                    f"(journal preserved at {self._journal_path}){detail}; close locked files and retry"
                )

            # Inspect current target state
            self._orig_target_id = dir_identity(canonical)
            self._pending_verify.clear()

            if self._orig_target_id is None:
                self._orig_target_kind = "ABSENT"
                self._prev_generation_id = None
            else:
                entries = list_dir_regular_entries(canonical)
                if not entries:
                    self._orig_target_kind = "EMPTY"
                    self._prev_generation_id = None
                else:
                    if not self._overwrite:
                        raise OutputDirectoryExistsError(
                            f"Output directory is non-empty (pass overwrite=True to replace): {canonical}"
                        )
                    manifest_p = canonical / "manifest.json"
                    if not manifest_p.exists():
                        raise OutputDirectoryUnsafeError(
                            f"Refusing to overwrite directory without manifest.json: {canonical}"
                        )
                    prev_gen, expected_exrs = self._manifest_validator(manifest_p)
                    actual_names = {p.name for p in entries}
                    expected_names = expected_exrs | {"manifest.json"}
                    extra = sorted(actual_names - expected_names)
                    missing = sorted(expected_names - actual_names)
                    if extra or missing:
                        raise OutputDirectoryUnsafeError(
                            f"Existing output directory contents do not match manifest "
                            f"(extra={extra[:5]}, missing={missing[:5]}): {canonical}"
                        )
                    self._orig_target_kind = "OWNED"
                    self._prev_generation_id = prev_gen
                    for exr_name in sorted(expected_exrs):
                        self._pending_verify.append((canonical / exr_name, prev_gen))

            # Disk space check
            if self._required_disk_bytes > 0:
                free_bytes = shutil.disk_usage(parent).free
                if free_bytes < self._required_disk_bytes:
                    raise ExrIOError(
                        f"Insufficient disk space at {parent}: need {self._required_disk_bytes} bytes, "
                        f"have {free_bytes} bytes"
                    )

            # Derived sibling basenames
            stage_name = f".{name}.stage.{self._generation_id}"
            bak_tag = self._prev_generation_id or self._tx_id
            backup_name = f".{name}.backup.{bak_tag}"
            trash_name = f".{name}.trash.{bak_tag}"

            self._stage_dir = parent / stage_name
            self._backup_dir = parent / backup_name
            self._trash_dir = parent / trash_name

            for sib in (self._stage_dir, self._backup_dir, self._trash_dir):
                if lstat_no_blocked_reparse(sib) is not None:
                    raise OutputDirectoryUnsafeError(
                        f"Refusing to overwrite unexpected existing sibling path: {sib}"
                    )

            # Persist STAGING journal BEFORE os.mkdir(stage_dir)
            record: dict[str, object] = {
                "tx_id": self._tx_id,
                "canonical_target": str(canonical),
                "orig_target_kind": self._orig_target_kind,
                "prev_generation_id": self._prev_generation_id,
                "new_generation_id": self._generation_id,
                "stage_dir_name": stage_name,
                "backup_dir_name": backup_name,
                "trash_dir_name": trash_name,
                "phase": "STAGING",
            }
            write_journal(self._journal_path, record)
            self._journal_record = record

            os.mkdir(self._stage_dir)
            self._stage_dir_id = dir_identity(self._stage_dir)

            # Write stage identity marker
            marker_payload = {
                "tx_id": self._tx_id,
                "canonical_target": str(canonical),
                "generation_id": self._generation_id,
            }
            write_json_atomic(self._stage_dir / STAGE_MARKER_FILENAME, marker_payload)

            self._entered = True
            return self
        except BaseException:
            self._cleanup_failed_enter()
            raise

    def _cleanup_failed_enter(self) -> None:
        try:
            if (
                self._stage_dir is not None
                and self._canonical_target is not None
                and self._stage_dir_id is not None
            ):
                try:
                    if dir_identity(self._stage_dir) == self._stage_dir_id:
                        remove_stage_dir_safe(
                            self._stage_dir,
                            canonical_target=self._canonical_target,
                            expected_gen_id=self._generation_id,
                            expected_tx_id=self._tx_id,
                            require_marker=False,
                        )
                except (OSError, WaterCausticsError) as exc:
                    self._warnings.append(f"Stage cleanup warning during failed enter: {exc}")
            if (
                self._journal_record is not None
                and self._journal_path is not None
                and self._canonical_target is not None
            ):
                try:
                    backup_present = (
                        self._backup_dir is not None
                        and lstat_no_blocked_reparse(self._backup_dir) is not None
                    )
                    target_ok = (
                        dir_identity(self._canonical_target) is None
                        if self._orig_target_kind == "ABSENT"
                        else dir_identity(self._canonical_target) == self._orig_target_id
                    )
                    stage_gone = (
                        self._stage_dir is None
                        or lstat_no_blocked_reparse(self._stage_dir) is None
                    )
                    if not backup_present and target_ok and stage_gone:
                        if lstat_no_blocked_reparse(self._journal_path) is not None:
                            os.unlink(self._journal_path)
                except (OSError, WaterCausticsError) as exc:
                    self._warnings.append(f"Journal cleanup warning during failed enter: {exc}")
        finally:
            if self._lock_fh is not None:
                release_lock(self._lock_fh)
                self._lock_fh = None
            self._closed = True

    def step_preflight(self, max_files: int = VERIFY_FILES_PER_UNIT) -> bool:
        """Incrementally verify existing target EXR OIIO generation_id headers.

        Returns True while more files remain to be verified, False once complete.
        """
        if not self._entered or self._closed:
            raise OutputDirectoryUnsafeError("step_preflight() called on inactive transaction")
        if max_files <= 0:
            raise ValueError("max_files must be positive")
        if not self._pending_verify:
            return False

        batch = self._pending_verify[:max_files]
        del self._pending_verify[:max_files]
        for exr_path, expected_gen in batch:
            actual_gen = read_exr_generation_id(exr_path)
            if actual_gen != expected_gen:
                raise OutputDirectoryUnsafeError(
                    f"Existing EXR ownership mismatch for {exr_path}: "
                    f"expected hoy:generation_id={expected_gen!r}, got {actual_gen!r}"
                )
        return bool(self._pending_verify)

    def _update_journal_phase(self, phase: str) -> None:
        if self._journal_record is None or self._journal_path is None:
            raise RuntimeError("Transaction journal record and path must be initialized")
        updated = dict(self._journal_record)
        updated["phase"] = phase
        write_journal(self._journal_path, updated)
        self._journal_record = updated

    def commit(
        self,
        expected_filenames: set[str],
        *,
        pre_swap_check: Callable[[], None] | None = None,
    ) -> None:
        """Atomically publish stage_dir -> target_dir via durable two-rename swap."""
        if not self._entered or self._closed:
            raise OutputDirectoryUnsafeError("commit() called on inactive transaction")
        if self._committed:
            raise OutputDirectoryUnsafeError("OutputTransaction already committed")

        if self._canonical_target is None:
            raise RuntimeError("Transaction canonical target must be initialized before commit")
        if self._stage_dir is None:
            raise RuntimeError("Transaction stage directory must be initialized before commit")
        if self._backup_dir is None:
            raise RuntimeError("Transaction backup directory must be initialized before commit")
        if self._trash_dir is None:
            raise RuntimeError("Transaction trash directory must be initialized before commit")
        if self._journal_path is None:
            raise RuntimeError("Transaction journal path must be initialized before commit")

        # Ensure all prior-target EXR ownership headers were verified
        while self.step_preflight():
            pass

        # Validate stage manifest exists before removing stage marker
        manifest_p = self._stage_dir / "manifest.json"
        if not manifest_p.exists():
            raise OutputDirectoryUnsafeError(
                f"Cannot commit: missing manifest.json in stage directory {self._stage_dir}"
            )
        stage_gen, stage_manifest_exrs = self._manifest_validator(manifest_p)
        if stage_gen != self._generation_id:
            raise OutputDirectoryUnsafeError(
                f"Stage manifest generation_id {stage_gen!r} != tx generation_id {self._generation_id!r}"
            )

        # Remove stage marker if caller did not already remove it in FINALIZE
        marker_p = self._stage_dir / STAGE_MARKER_FILENAME
        if lstat_no_blocked_reparse(marker_p) is not None:
            os.unlink(marker_p)

        # Verify exact staged file set
        expected_exrs = set(expected_filenames) - {"manifest.json"}
        if expected_exrs != stage_manifest_exrs:
            raise OutputDirectoryUnsafeError(
                "Expected commit filenames do not match staged manifest canonical EXR set"
            )
        stage_entries = list_dir_regular_entries(self._stage_dir)
        actual_names = {p.name for p in stage_entries}
        required_names = expected_exrs | {"manifest.json"}
        if actual_names != required_names:
            extra = sorted(actual_names - required_names)
            missing = sorted(required_names - actual_names)
            raise OutputDirectoryUnsafeError(
                f"Staged directory contents mismatch at commit (extra={extra[:5]}, missing={missing[:5]})"
            )

        # Verify every staged EXR header matches this transaction's generation_id before swap.
        for epath in stage_entries:
            if epath.name == "manifest.json":
                continue
            exr_gen = read_exr_generation_id(epath)
            if exr_gen != self._generation_id:
                raise OutputDirectoryUnsafeError(
                    f"Staged EXR ownership mismatch for {epath}: "
                    f"expected hoy:generation_id={self._generation_id!r}, got {exr_gen!r}"
                )

        # Revalidate directory identities immediately before swap
        if dir_identity(self._stage_dir) != self._stage_dir_id:
            raise OutputDirectoryUnsafeError(
                f"Stage directory identity changed prior to commit: {self._stage_dir}"
            )
        if self._orig_target_kind == "ABSENT":
            if dir_identity(self._canonical_target) is not None:
                raise OutputDirectoryUnsafeError(
                    f"Target directory appeared unexpectedly prior to commit: {self._canonical_target}"
                )
        else:
            if dir_identity(self._canonical_target) != self._orig_target_id:
                raise OutputDirectoryUnsafeError(
                    f"Target directory identity changed prior to commit: {self._canonical_target}"
                )

        if lstat_no_blocked_reparse(self._backup_dir) is not None:
            raise OutputDirectoryUnsafeError(
                f"Backup path appeared unexpectedly prior to commit: {self._backup_dir}"
            )
        if lstat_no_blocked_reparse(self._trash_dir) is not None:
            raise OutputDirectoryUnsafeError(
                f"Trash path appeared unexpectedly prior to commit: {self._trash_dir}"
            )

        if pre_swap_check is not None:
            pre_swap_check()

        # Critical two-rename publication section (catches BaseException incl. KeyboardInterrupt)
        if self._orig_target_kind == "ABSENT":
            self._update_journal_phase("SWAP_LIVE")
            try:
                os.rename(self._stage_dir, self._canonical_target)
            except OSError as exc:
                if is_sharing_or_access_error(exc):
                    raise OutputDirectoryInUseError(
                        f"Cannot publish stage directory {self._stage_dir} -> {self._canonical_target}: {exc}"
                    ) from exc
                raise
            self._committed = True
        else:
            self._update_journal_phase("SWAP_BACKUP")
            try:
                os.rename(self._canonical_target, self._backup_dir)
            except BaseException as exc:
                # If target stayed intact, revert journal to STAGING so close() can clean stage
                try:
                    if dir_identity(self._canonical_target) == self._orig_target_id:
                        self._update_journal_phase("STAGING")
                except (OSError, WaterCausticsError):
                    pass
                if isinstance(exc, OSError) and is_sharing_or_access_error(exc):
                    raise OutputDirectoryInUseError(
                        f"Cannot move existing target {self._canonical_target} aside: {exc}"
                    ) from exc
                raise

            try:
                self._update_journal_phase("SWAP_LIVE")
                os.rename(self._stage_dir, self._canonical_target)
            except BaseException as step2_exc:
                # Roll back backup -> target
                try:
                    os.rename(self._backup_dir, self._canonical_target)
                except BaseException as rollback_exc:
                    # Double failure: preserve BOTH backup_dir, stage_dir, and journal!
                    self._preserve_recovery_evidence = True
                    raise OutputDirectoryRecoveryError(
                        f"Commit step-2 failed ({step2_exc}) AND rollback failed ({rollback_exc}); "
                        f"preserving {self._backup_dir}, {self._stage_dir}, and {self._journal_path}"
                    ) from step2_exc

                # Rollback succeeded -> revert journal to STAGING so close() cleans up stage
                try:
                    self._update_journal_phase("STAGING")
                except (OSError, WaterCausticsError):
                    pass
                if isinstance(step2_exc, OSError) and is_sharing_or_access_error(step2_exc):
                    raise OutputDirectoryInUseError(
                        f"Cannot publish stage {self._stage_dir} -> {self._canonical_target} "
                        f"(rolled back safely): {step2_exc}"
                    ) from step2_exc
                raise

            self._committed = True

        # Post-publication non-fatal cleanup (OUTSIDE publication critical section)
        if self._orig_target_kind == "ABSENT":
            try:
                if lstat_no_blocked_reparse(self._journal_path) is not None:
                    os.unlink(self._journal_path)
            except (OSError, WaterCausticsError) as exc:
                self._warnings.append(f"Non-fatal journal cleanup warning: {exc}")
        elif self._orig_target_kind == "EMPTY":
            try:
                if lstat_no_blocked_reparse(self._backup_dir) is not None:
                    os.rmdir(self._backup_dir)
                if lstat_no_blocked_reparse(self._journal_path) is not None:
                    os.unlink(self._journal_path)
            except (OSError, WaterCausticsError) as exc:
                self._warnings.append(f"Non-fatal empty backup cleanup warning: {exc}")
        else:
            # OWNED: rename backup -> trash, mark journal TRASH, delete EXRs first / manifest last
            try:
                os.rename(self._backup_dir, self._trash_dir)
                self._update_journal_phase("TRASH")
            except (OSError, WaterCausticsError) as exc:
                self._warnings.append(
                    f"Non-fatal backup retirement warning for {self._backup_dir}: {exc}"
                )
                return
            if cleanup_trash_dir_nonfatal(
                self._trash_dir,
                self._prev_generation_id or "",
                self._manifest_validator,
                self._warnings,
            ):
                try:
                    if lstat_no_blocked_reparse(self._journal_path) is not None:
                        os.unlink(self._journal_path)
                except (OSError, WaterCausticsError) as exc:
                    self._warnings.append(f"Non-fatal journal cleanup warning: {exc}")

    def close(self) -> None:
        """Idempotently release the lock and clean uncommitted stage (preserving recovery evidence)."""
        if self._closed:
            return
        try:
            if (
                not self._preserve_recovery_evidence
                and not self._committed
                and self._entered
                and self._stage_dir is not None
                and self._canonical_target is not None
                and self._journal_path is not None
                and self._backup_dir is not None
            ):
                try:
                    if (
                        self._stage_dir_id is not None
                        and dir_identity(self._stage_dir) == self._stage_dir_id
                    ):
                        remove_stage_dir_safe(
                            self._stage_dir,
                            canonical_target=self._canonical_target,
                            expected_gen_id=self._generation_id,
                            require_marker=False,
                        )
                except (OSError, WaterCausticsError) as exc:
                    self._warnings.append(f"Stage cleanup warning: {exc}")

                # Only unlink journal if backup does not exist and target matches original state
                try:
                    backup_present = lstat_no_blocked_reparse(self._backup_dir) is not None
                    target_ok = (
                        dir_identity(self._canonical_target) is None
                        if self._orig_target_kind == "ABSENT"
                        else dir_identity(self._canonical_target) == self._orig_target_id
                    )
                    stage_gone = lstat_no_blocked_reparse(self._stage_dir) is None
                    if not backup_present and target_ok and stage_gone:
                        if lstat_no_blocked_reparse(self._journal_path) is not None:
                            os.unlink(self._journal_path)
                except (OSError, WaterCausticsError) as exc:
                    self._warnings.append(f"Journal cleanup warning: {exc}")
        finally:
            if self._lock_fh is not None:
                release_lock(self._lock_fh)
                self._lock_fh = None
            self._closed = True

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
