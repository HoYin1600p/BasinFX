"""Unit tests for hoy_water_caustics.output_tx 6-state journaled recovery matrix."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.dont_write_bytecode = True

from hoy_water_caustics.config import (
    EmitterRainConfig,
    InitialSpectrumConfig,
    SimulationConfig,
)
from hoy_water_caustics.exr_io import (
    bake_sequence_to_dir,
    validate_existing_manifest,
    write_exr,
    write_json_atomic,
)
from hoy_water_caustics.output_tx import (
    STAGE_MARKER_FILENAME,
    TX_JOURNAL_SUFFIX,
    OutputDirectoryExistsError,
    OutputDirectoryLockedError,
    OutputDirectoryRecoveryError,
    OutputDirectoryUnsafeError,
    OutputTransaction,
)


def _tiny_cfg(**overrides) -> SimulationConfig:
    params = dict(
        resolution=16,
        num_frames=2,
        start_frame=1,
        fps=24.0,
        mode="periodic",
        loop=True,
        warmup_frames=2,
        seed=42,
        rays_per_cell_axis=1,
        initial_spectrum=InitialSpectrumConfig(enabled=True, num_modes=2, max_wavenumber=1, amplitude_m=0.01),
        rain=EmitterRainConfig(enabled=False),
    )
    params.update(overrides)
    return SimulationConfig(**params)


def _journal_path(target: Path) -> Path:
    return target.parent / f".{target.name}{TX_JOURNAL_SUFFIX}"


class TestOutputTransactionRecoveryMatrix(unittest.TestCase):
    def test_absent_empty_and_owned_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Absent target.
            t_abs = root / "absent"
            m1 = bake_sequence_to_dir(_tiny_cfg(), t_abs, overwrite=False)
            self.assertTrue((t_abs / "manifest.json").is_file())

            # Empty existing target.
            t_emp = root / "empty"
            t_emp.mkdir()
            bake_sequence_to_dir(_tiny_cfg(), t_emp, overwrite=False)
            self.assertTrue((t_emp / "manifest.json").is_file())

            # Non-empty owned target with overwrite=False raises.
            with self.assertRaises(OutputDirectoryExistsError):
                bake_sequence_to_dir(_tiny_cfg(), t_abs, overwrite=False)

            # Owned target with overwrite=True succeeds cleanly.
            m2 = bake_sequence_to_dir(_tiny_cfg(), t_abs, overwrite=True)
            self.assertNotEqual(m1["generation_id"], m2["generation_id"])
            self.assertFalse(_journal_path(t_abs).exists())

    def test_mkdir_to_marker_crash_and_truncated_stage_exr_recovered(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "out"
            m_old = bake_sequence_to_dir(_tiny_cfg(), target, overwrite=False)
            old_gen = m_old["generation_id"]
            new_gen = "b" * 32
            stage = root / f".out.stage.{new_gen}"
            stage.mkdir()
            # Simulate crash between mkdir(stage_dir) and writing stage marker.
            write_json_atomic(
                _journal_path(target),
                {
                    "tx_id": "1" * 32,
                    "canonical_target": str(target.resolve()),
                    "orig_target_kind": "OWNED",
                    "prev_generation_id": old_gen,
                    "new_generation_id": new_gen,
                    "stage_dir_name": stage.name,
                    "backup_dir_name": f".out.backup.{old_gen}",
                    "trash_dir_name": f".out.trash.{old_gen}",
                    "phase": "STAGING",
                },
            )
            # Also drop a truncated EXR inside stage.
            (stage / "height_0001.exr").write_bytes(b"TRUNCATED")
            bake_sequence_to_dir(_tiny_cfg(), target, overwrite=True)
            self.assertFalse(stage.exists())
            self.assertTrue((target / "manifest.json").is_file())

    def test_failed_enter_releases_lock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "out_lock"
            target.mkdir()
            (target / "foreign.txt").write_text("not mine", encoding="utf-8")
            with self.assertRaises((OutputDirectoryExistsError, OutputDirectoryUnsafeError)):
                with OutputTransaction(
                    target,
                    overwrite=True,
                    required_disk_bytes=1024,
                    manifest_validator=validate_existing_manifest,
                ):
                    pass
            # Lock must have been released so a new transaction on another state can enter.
            (target / "foreign.txt").unlink()
            with OutputTransaction(
                target,
                overwrite=True,
                required_disk_bytes=1024,
                manifest_validator=validate_existing_manifest,
            ) as tx:
                self.assertTrue(tx.stage_dir.is_dir())

    def test_journal_linked_backup_restore_and_unrelated_backup_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "pool"
            m_old = bake_sequence_to_dir(_tiny_cfg(), target, overwrite=False)
            old_gen = m_old["generation_id"]
            bak = root / f".pool.backup.{old_gen}"
            os.rename(target, bak)
            new_gen = "c" * 32
            stage = root / f".pool.stage.{new_gen}"
            stage.mkdir()
            (stage / STAGE_MARKER_FILENAME).write_text(
                json.dumps(
                    {
                        "canonical_target": str(target.resolve()),
                        "generation_id": new_gen,
                    }
                ),
                encoding="utf-8",
            )
            write_json_atomic(
                _journal_path(target),
                {
                    "tx_id": "2" * 32,
                    "canonical_target": str(target.resolve()),
                    "orig_target_kind": "OWNED",
                    "prev_generation_id": old_gen,
                    "new_generation_id": new_gen,
                    "stage_dir_name": stage.name,
                    "backup_dir_name": bak.name,
                    "trash_dir_name": f".pool.trash.{old_gen}",
                    "phase": "SWAP_BACKUP",
                },
            )
            # Recovery must restore backup -> target and reclaim stage.
            m_new = bake_sequence_to_dir(_tiny_cfg(), target, overwrite=True)
            self.assertNotEqual(m_new["generation_id"], old_gen)
            self.assertFalse(bak.exists())
            self.assertFalse(stage.exists())

            # Unrelated backup (no journal link) MUST raise and remain untouched.
            unrel_bak = root / ".pool.backup.deadbeefdeadbeefdeadbeefdeadbeef"
            unrel_bak.mkdir()
            (unrel_bak / "precious.txt").write_text("keep me", encoding="utf-8")
            with self.assertRaises(OutputDirectoryUnsafeError):
                bake_sequence_to_dir(_tiny_cfg(), target, overwrite=True)
            self.assertTrue((unrel_bak / "precious.txt").is_file())

    def test_partial_trash_cleanup_resumes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "trash_test"
            m_old = bake_sequence_to_dir(_tiny_cfg(), target, overwrite=False)
            old_gen = m_old["generation_id"]
            m_new = bake_sequence_to_dir(_tiny_cfg(), target, overwrite=True)
            new_gen = m_new["generation_id"]

            trash = root / f".trash_test.trash.{old_gen}"
            trash.mkdir()
            arr = np.zeros((16, 16), dtype=np.float32)
            write_exr(
                trash / "height_0001.exr",
                arr,
                extra_attribs={"hoy:generation_id": old_gen},
            )
            write_json_atomic(
                trash / "manifest.json",
                {
                    **m_old,
                    "generation_id": old_gen,
                },
            )
            write_json_atomic(
                _journal_path(target),
                {
                    "tx_id": "3" * 32,
                    "canonical_target": str(target.resolve()),
                    "orig_target_kind": "OWNED",
                    "prev_generation_id": old_gen,
                    "new_generation_id": new_gen,
                    "stage_dir_name": f".trash_test.stage.{new_gen}",
                    "backup_dir_name": f".trash_test.backup.{old_gen}",
                    "trash_dir_name": trash.name,
                    "phase": "TRASH",
                },
            )
            bake_sequence_to_dir(_tiny_cfg(), target, overwrite=True)
            self.assertFalse(trash.exists())

    def test_double_failure_preserves_evidence_and_keyboard_interrupt_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "swap_fail"
            m_old = bake_sequence_to_dir(_tiny_cfg(), target, overwrite=False)
            old_gen = m_old["generation_id"]

            real_rename = os.rename
            rename_calls: list[tuple[str, str]] = []

            def _double_fail(src, dst):
                s_str, d_str = os.fspath(src), os.fspath(dst)
                rename_calls.append((s_str, d_str))
                if ".backup." in d_str and s_str == str(target):
                    return real_rename(src, dst)
                if ".stage." in s_str and d_str == str(target):
                    raise OSError("Simulated Step-2 failure")
                if ".backup." in s_str and d_str == str(target):
                    raise OSError("Simulated rollback failure")
                return real_rename(src, dst)

            with mock.patch("os.rename", side_effect=_double_fail):
                with self.assertRaises(OutputDirectoryRecoveryError):
                    bake_sequence_to_dir(_tiny_cfg(), target, overwrite=True)

            backups = list(root.glob(".swap_fail.backup.*"))
            stages = list(root.glob(".swap_fail.stage.*"))
            self.assertEqual(len(backups), 1)
            self.assertEqual(len(stages), 1)
            self.assertTrue(_journal_path(target).is_file())

            # Clean manually to test KeyboardInterrupt rollback path.
            for p in backups:
                os.rename(p, target)
            import shutil

            for p in stages:
                shutil.rmtree(p)
            _journal_path(target).unlink()

            def _kbd_interrupt(src, dst):
                s_str, d_str = os.fspath(src), os.fspath(dst)
                if ".stage." in s_str and d_str == str(target):
                    raise KeyboardInterrupt("Simulated interrupt during swap")
                return real_rename(src, dst)

            with mock.patch("os.rename", side_effect=_kbd_interrupt):
                with self.assertRaises(KeyboardInterrupt):
                    bake_sequence_to_dir(_tiny_cfg(), target, overwrite=True)

            # Target MUST have been rolled back intact to old_gen.
            restored_gen, _ = validate_existing_manifest(target / "manifest.json")
            self.assertEqual(restored_gen, old_gen)

    def test_cross_temp_lock_contention(self) -> None:
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            target = Path(tmp1) / "shared_out"
            with OutputTransaction(
                target,
                overwrite=False,
                required_disk_bytes=1024,
                manifest_validator=validate_existing_manifest,
            ):
                repo_root = Path(__file__).resolve().parents[1]
                env = {
                    **os.environ,
                    "TEMP": tmp2,
                    "TMP": tmp2,
                    "PYTHONDONTWRITEBYTECODE": "1",
                }
                code = (
                    "import sys\n"
                    "sys.dont_write_bytecode = True\n"
                    "from pathlib import Path\n"
                    "from hoy_water_caustics.output_tx import OutputTransaction, OutputDirectoryLockedError\n"
                    "from hoy_water_caustics.exr_io import validate_existing_manifest\n"
                    f"t = Path({str(target)!r})\n"
                    "try:\n"
                    "    with OutputTransaction(t, overwrite=True, required_disk_bytes=1024, manifest_validator=validate_existing_manifest):\n"
                    "        pass\n"
                    "except OutputDirectoryLockedError:\n"
                    "    sys.exit(0)\n"
                    "sys.exit(9)\n"
                )
                proc = subprocess.run(
                    [sys.executable, "-B", "-c", code],
                    cwd=str(repo_root),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=15.0,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout!r} stderr={proc.stderr!r}")

    def test_malicious_num_frames_and_foreign_exr_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "mal"
            m_ok = bake_sequence_to_dir(_tiny_cfg(), target, overwrite=False)

            # Malicious num_frames > 10_000 in manifest rejected.
            bad_m = dict(m_ok)
            bad_m["files"] = dict(m_ok["files"], num_frames=999999, end_frame=999999)
            bad_m["config"] = dict(m_ok["config"], num_frames=999999)
            write_json_atomic(target / "manifest.json", bad_m)
            with self.assertRaises(OutputDirectoryUnsafeError):
                validate_existing_manifest(target / "manifest.json")

            # Restore valid manifest, then replace one EXR with a foreign generation_id.
            write_json_atomic(target / "manifest.json", m_ok)
            write_exr(
                target / "height_0001.exr",
                np.zeros((16, 16), dtype=np.float32),
                extra_attribs={"hoy:generation_id": "f" * 32},
            )
            with self.assertRaises(OutputDirectoryUnsafeError):
                bake_sequence_to_dir(_tiny_cfg(), target, overwrite=True)

    def test_swap_backup_crash_interrupted_rollback_and_atomic_tmp_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "rec"
            m_old = bake_sequence_to_dir(_tiny_cfg(), target, overwrite=False)
            old_gen = m_old["generation_id"]
            new_gen = "1" * 32
            stage = root / f".rec.stage.{new_gen}"
            stage.mkdir()
            (stage / STAGE_MARKER_FILENAME).write_text(
                json.dumps({"canonical_target": str(target.resolve()), "generation_id": new_gen}),
                encoding="utf-8",
            )
            # Atomic JSON temp file written mid-crash inside stage.
            (stage / ".manifest.json.1234.abcdef12.tmp").write_text("{", encoding="utf-8")

            # 1. Pre-rename SWAP_BACKUP crash (old target intact, stage present, no backup/trash).
            write_json_atomic(
                _journal_path(target),
                {
                    "tx_id": "a" * 32,
                    "canonical_target": str(target.resolve()),
                    "orig_target_kind": "OWNED",
                    "prev_generation_id": old_gen,
                    "new_generation_id": new_gen,
                    "stage_dir_name": stage.name,
                    "backup_dir_name": f".rec.backup.{old_gen}",
                    "trash_dir_name": f".rec.trash.{old_gen}",
                    "phase": "SWAP_BACKUP",
                },
            )
            m_rec1 = bake_sequence_to_dir(_tiny_cfg(), target, overwrite=True)
            self.assertFalse(stage.exists())
            self.assertNotEqual(m_rec1["generation_id"], old_gen)

            # 2. Interrupted rollback (SWAP_LIVE + intact prev_gen target + stage present).
            cur_gen = m_rec1["generation_id"]
            new_gen2 = "2" * 32
            stage2 = root / f".rec.stage.{new_gen2}"
            stage2.mkdir()
            (stage2 / STAGE_MARKER_FILENAME).write_text(
                json.dumps({"canonical_target": str(target.resolve()), "generation_id": new_gen2}),
                encoding="utf-8",
            )
            write_json_atomic(
                _journal_path(target),
                {
                    "tx_id": "b" * 32,
                    "canonical_target": str(target.resolve()),
                    "orig_target_kind": "OWNED",
                    "prev_generation_id": cur_gen,
                    "new_generation_id": new_gen2,
                    "stage_dir_name": stage2.name,
                    "backup_dir_name": f".rec.backup.{cur_gen}",
                    "trash_dir_name": f".rec.trash.{cur_gen}",
                    "phase": "SWAP_LIVE",
                },
            )
            m_rec2 = bake_sequence_to_dir(_tiny_cfg(), target, overwrite=True)
            self.assertFalse(stage2.exists())
            self.assertNotEqual(m_rec2["generation_id"], cur_gen)

            # 3. Non-canonical sibling stage suffix (.rec.stage.archive) rejected.
            bogus_stage = root / ".rec.stage.archive"
            bogus_stage.mkdir()
            (bogus_stage / "note.txt").write_text("keep", encoding="utf-8")
            with self.assertRaises(OutputDirectoryUnsafeError):
                bake_sequence_to_dir(_tiny_cfg(), target, overwrite=True)
            self.assertTrue((bogus_stage / "note.txt").is_file())

    def test_failed_swap_live_journal_write_rolls_back_backup(self) -> None:
        from hoy_water_caustics.output_tx import OutputTransaction

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "swap_live_fail"
            m_old = bake_sequence_to_dir(_tiny_cfg(), target, overwrite=False)
            old_gen = m_old["generation_id"]

            orig_update = OutputTransaction._update_journal_phase

            def _boom(self, phase: str):
                if phase == "SWAP_LIVE":
                    raise OSError("Simulated SWAP_LIVE journal write failure")
                return orig_update(self, phase)

            with mock.patch.object(OutputTransaction, "_update_journal_phase", _boom):
                with self.assertRaises(OSError):
                    bake_sequence_to_dir(_tiny_cfg(), target, overwrite=True)

            # Backup MUST have been rolled back intact to target.
            restored_gen, _ = validate_existing_manifest(target / "manifest.json")
            self.assertEqual(restored_gen, old_gen)

    def test_unresolved_trash_blocks_journal_overwrite(self) -> None:
        from hoy_water_caustics.output_tx import OutputDirectoryInUseError

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "locked_trash"
            m_old = bake_sequence_to_dir(_tiny_cfg(), target, overwrite=False)
            old_gen = m_old["generation_id"]
            m_new = bake_sequence_to_dir(_tiny_cfg(), target, overwrite=True)
            new_gen = m_new["generation_id"]

            trash = root / f".locked_trash.trash.{old_gen}"
            trash.mkdir()
            write_exr(
                trash / "height_0001.exr",
                np.zeros((16, 16), dtype=np.float32),
                extra_attribs={"hoy:generation_id": old_gen},
            )
            write_json_atomic(trash / "manifest.json", {**m_old, "generation_id": old_gen})
            jpath = _journal_path(target)
            write_json_atomic(
                jpath,
                {
                    "tx_id": "d" * 32,
                    "canonical_target": str(target.resolve()),
                    "orig_target_kind": "OWNED",
                    "prev_generation_id": old_gen,
                    "new_generation_id": new_gen,
                    "stage_dir_name": f".locked_trash.stage.{new_gen}",
                    "backup_dir_name": f".locked_trash.backup.{old_gen}",
                    "trash_dir_name": trash.name,
                    "phase": "TRASH",
                },
            )
            real_unlink = os.unlink

            def _fail_trash_unlink(p):
                if ".trash." in os.fspath(p):
                    raise PermissionError("Locked trash file")
                return real_unlink(p)

            with mock.patch("os.unlink", side_effect=_fail_trash_unlink):
                with self.assertRaises(OutputDirectoryInUseError) as ctx:
                    bake_sequence_to_dir(_tiny_cfg(), target, overwrite=True)
            # Exception message must include unresolved path/warning details, and journal stays preserved.
            msg = str(ctx.exception)
            self.assertTrue("trash" in msg.lower() or "unresolved" in msg.lower(), msg)
            self.assertTrue(jpath.is_file())

    def test_failed_enter_stage_cleanup_preserves_journal_and_unjournaled_renamed_stage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Unjournaled renamed stage directory is rejected (name != .<target>.stage.<marker_gen>).
            target_u = root / "unjournaled"
            target_u.mkdir()
            renamed_stage = root / f".unjournaled.stage.{'e' * 32}"
            renamed_stage.mkdir()
            (renamed_stage / STAGE_MARKER_FILENAME).write_text(
                json.dumps(
                    {
                        "canonical_target": str(target_u.resolve()),
                        "generation_id": "f" * 32,
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(OutputDirectoryUnsafeError):
                bake_sequence_to_dir(_tiny_cfg(), target_u, overwrite=True)
            self.assertTrue(renamed_stage.is_dir())

            # 2. Failed marker write + locked stage-cleanup failure in _cleanup_failed_enter preserves journal.
            target_f = root / "enter_fail"
            real_rmdir = os.rmdir

            def _fail_stage_rmdir(p):
                if ".stage." in os.fspath(p):
                    raise PermissionError("Locked stage directory")
                return real_rmdir(p)

            with mock.patch(
                "hoy_water_caustics.output_tx.write_json_atomic",
                side_effect=OSError("Simulated marker write failure"),
            ), mock.patch("os.rmdir", side_effect=_fail_stage_rmdir):
                with self.assertRaises(OSError):
                    with OutputTransaction(
                        target_f,
                        overwrite=False,
                        required_disk_bytes=1024,
                        manifest_validator=validate_existing_manifest,
                    ):
                        pass
            self.assertTrue(_journal_path(target_f).is_file())


if __name__ == "__main__":
    unittest.main()
