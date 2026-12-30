"""Unit tests for canonical tools/gpu_lease.py and tools/win_job_runner.py."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import subprocess  # nosec B404
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import gpu_lease  # noqa: E402
import win_job_runner  # noqa: E402

EXPECTED_GPU_LEASE_SHA256 = "62CF4467E927229B5FF721DF6467353872447042F49FD23D38383CFAC5052EF0"


class TestGpuLeaseAndJobRunner(unittest.TestCase):
    def test_canonical_gpu_lease_sha256(self) -> None:
        path = TOOLS_DIR / "gpu_lease.py"
        self.assertTrue(path.is_file(), f"Missing canonical {path}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest().upper()
        self.assertEqual(digest, EXPECTED_GPU_LEASE_SHA256)

    def test_temp_lock_contention_exit_75(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lock_path = Path(tmp) / "isolated_gpu.lock"
            with mock.patch.dict(os.environ, {"HOY_GPU_LOCK_PATH": str(lock_path)}):
                with gpu_lease.acquire_gpu_lease(
                    "holder",
                    check_external=False,
                    force=False,
                    allow_parent_pid=False,
                ) as info:
                    self.assertTrue(info["owns_lock"])
                    self.assertEqual(Path(str(info["lock_path"])), lock_path)
                    # Contending subprocess must exit 75 without touching production lock.
                    proc = subprocess.run(  # nosec B603
                        [
                            sys.executable,
                            "-B",
                            str(TOOLS_DIR / "gpu_lease.py"),
                            "--label",
                            "contender",
                            "--no-external-check",
                        ],
                        capture_output=True,
                        text=True,
                        env={**os.environ, "HOY_GPU_LOCK_PATH": str(lock_path)},
                        timeout=15.0,
                        check=False,
                    )
                    self.assertEqual(proc.returncode, 75, f"stderr={proc.stderr!r}")
                    self.assertIn("GPU_BUSY", proc.stderr)
                # Lock file is never unlinked and is reusable immediately after release.
                self.assertTrue(lock_path.is_file())
                with gpu_lease.acquire_gpu_lease(
                    "reacquire",
                    check_external=False,
                    force=False,
                    allow_parent_pid=False,
                ) as info2:
                    self.assertTrue(info2["owns_lock"])

    def test_mock_probe_failures_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lock_path = Path(tmp) / "probe_fail.lock"
            with mock.patch.object(
                gpu_lease,
                "find_external_blender_pids",
                return_value=[12345],
            ):
                with self.assertRaises(gpu_lease.GpuBusyError) as ctx:
                    with gpu_lease.acquire_gpu_lease(
                        "ext_blender", lock_path=lock_path, check_external=True
                    ):
                        pass
                self.assertEqual(ctx.exception.exit_code, 75)

            with mock.patch.object(
                gpu_lease,
                "find_external_blender_pids",
                return_value=[],
            ), mock.patch.object(
                gpu_lease,
                "query_nvidia_smi",
                side_effect=gpu_lease.GpuBusyError("nvidia-smi failed"),
            ):
                with self.assertRaises(gpu_lease.GpuBusyError) as ctx:
                    with gpu_lease.acquire_gpu_lease(
                        "smi_fail", lock_path=lock_path, check_external=True
                    ):
                        pass
                self.assertEqual(ctx.exception.exit_code, 75)

            with mock.patch.object(
                gpu_lease,
                "find_external_blender_pids",
                return_value=[],
            ), mock.patch.object(
                gpu_lease,
                "query_nvidia_smi",
                return_value=[{"util_pct": 85.0, "used_mib": 1000.0, "total_mib": 16384.0}],
            ):
                with self.assertRaises(gpu_lease.GpuBusyError):
                    with gpu_lease.acquire_gpu_lease(
                        "gpu_busy", lock_path=lock_path, check_external=True
                    ):
                        pass

            # Strict CSV parsing rejects [N/A], NaN, negative, and non-positive VRAM.
            for bad_csv in ("0, [N/A], 16384", "nan, 100, 16384", "-1, 100, 16384", "0, 100, 0"):
                with self.assertRaises(gpu_lease.GpuBusyError):
                    gpu_lease.parse_nvidia_smi_csv(bad_csv, strict=True)

            if os.name == "nt":
                # Tasklist empty/malformed/nonzero fail closed.
                for fake_proc in (
                    subprocess.CompletedProcess([], 1, "", "boom"),
                    subprocess.CompletedProcess([], 0, "", ""),
                    subprocess.CompletedProcess([], 0, "BADROW", ""),
                ):
                    with mock.patch.object(gpu_lease.subprocess, "run", return_value=fake_proc):
                        with self.assertRaises(gpu_lease.GpuBusyError):
                            gpu_lease.find_external_blender_pids()
            else:
                # POSIX pgrep: rc=1 (no match) and empty stdout return empty set; rc>=2 and bad rows fail closed.
                for ok_proc in (
                    subprocess.CompletedProcess([], 1, "", ""),
                    subprocess.CompletedProcess([], 0, "", ""),
                ):
                    with mock.patch.object(gpu_lease.subprocess, "run", return_value=ok_proc):
                        self.assertEqual(gpu_lease.find_external_blender_pids(), [])
                for bad_proc in (
                    subprocess.CompletedProcess([], 2, "", "pgrep error"),
                    subprocess.CompletedProcess([], 0, "BADROW", ""),
                ):
                    with mock.patch.object(gpu_lease.subprocess, "run", return_value=bad_proc):
                        with self.assertRaises(gpu_lease.GpuBusyError):
                            gpu_lease.find_external_blender_pids()

    @unittest.skipUnless(os.name == "nt", "Windows Job Object runner test")
    def test_win_job_runner_constants_and_basic_io(self) -> None:
        self.assertEqual(win_job_runner.CREATE_SUSPENDED, 0x00000004)
        self.assertEqual(win_job_runner.CREATE_NEW_PROCESS_GROUP, 0x00000200)
        code = (
            "import sys; "
            "sys.stdout.write('OUT:' + ('A' * 100000)); sys.stdout.flush(); "
            "sys.stderr.write('ERR:' + ('B' * 80000)); sys.stderr.flush(); "
            "sys.exit(7)"
        )
        res = win_job_runner.run_in_job([sys.executable, "-B", "-c", code], timeout_s=15.0)
        self.assertEqual(res.returncode, 7)
        self.assertFalse(res.timed_out)
        self.assertEqual(res.active_processes_after, 0)
        self.assertEqual(
            res.states,
            ("CREATED_SUSPENDED", "ASSIGNED", "RESUMED", "EXITED", "DRAINED"),
        )
        self.assertEqual(len(res.stdout), 4 + 100000)
        self.assertEqual(len(res.stderr), 4 + 80000)

    @unittest.skipUnless(os.name == "nt", "Windows Job Object runner test")
    def test_win_job_runner_assignment_failure_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "should_not_exist.txt"
            real_k32 = win_job_runner._load_kernel32()
            calls: dict[str, int] = {"assign": 0, "term_proc": 0, "wait_proc": 0}

            class _FailingAssignK32:
                def __getattr__(self, name: str):
                    if name == "AssignProcessToJobObject":
                        def _fail(_job: int, _proc: int) -> int:
                            calls["assign"] += 1
                            return 0
                        return _fail
                    if name == "TerminateProcess":
                        def _term(proc: int, code: int) -> int:
                            calls["term_proc"] += 1
                            return int(real_k32.TerminateProcess(proc, code))
                        return _term
                    if name == "WaitForSingleObject":
                        def _wait(handle: int, ms: int) -> int:
                            calls["wait_proc"] += 1
                            return int(real_k32.WaitForSingleObject(handle, ms))
                        return _wait
                    return getattr(real_k32, name)

            with mock.patch.object(
                win_job_runner, "_load_kernel32", return_value=_FailingAssignK32()
            ):
                with self.assertRaises(win_job_runner.JobRunnerError):
                    win_job_runner.run_in_job(
                        [
                            sys.executable,
                            "-B",
                            "-c",
                            f"open({str(marker)!r}, 'w').write('ran')",
                        ],
                        timeout_s=10.0,
                    )
            self.assertEqual(calls["assign"], 1)
            self.assertGreaterEqual(calls["term_proc"], 1)
            self.assertGreaterEqual(calls["wait_proc"], 1)
            self.assertFalse(marker.exists(), "Suspended child must never resume on assign failure")

    @unittest.skipUnless(os.name == "nt", "Windows Job Object runner test")
    def test_win_job_runner_timeout_terminates_process(self) -> None:
        t0 = time.monotonic()
        res = win_job_runner.run_in_job(
            [sys.executable, "-B", "-c", "import time; time.sleep(30)"],
            timeout_s=0.4,
            drain_timeout_s=5.0,
        )
        elapsed = time.monotonic() - t0
        self.assertTrue(res.timed_out)
        self.assertEqual(res.active_processes_after, 0)
        self.assertIn("DRAINED", res.states)
        self.assertLess(elapsed, 8.0)

    @unittest.skipUnless(os.name == "nt", "Windows Job Object runner test")
    def test_win_job_runner_kills_surviving_grandchild(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pid_file = Path(tmp) / "grandchild.pid"
            child_script = (
                "import subprocess, sys, time; "
                f"p = subprocess.Popen([sys.executable, '-B', '-c', 'import time; time.sleep(60)']); "
                f"open({str(pid_file)!r}, 'w').write(str(p.pid)); "
                "time.sleep(0.05)"
            )
            res = win_job_runner.run_in_job(
                [sys.executable, "-B", "-c", child_script],
                timeout_s=10.0,
                drain_timeout_s=5.0,
            )
            self.assertEqual(res.returncode, 0)
            self.assertEqual(res.active_processes_after, 0)
            self.assertTrue(pid_file.is_file())
            grandchild_pid = int(pid_file.read_text(encoding="utf-8").strip())
            # Give OS a brief beat if handle teardown is asynchronous.
            deadline = time.monotonic() + 3.0
            while gpu_lease.is_pid_alive(grandchild_pid) and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertFalse(
                gpu_lease.is_pid_alive(grandchild_pid),
                f"Surviving grandchild PID {grandchild_pid} must be killed by Job Object",
            )

    @unittest.skipUnless(os.name == "nt", "Stage 3 runner requires Windows (Win32 Job Objects)")
    def test_verify_stage3_fail_closed_guards(self) -> None:
        import verify_stage3_gpu  # noqa: E402

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            # 1. Failed parent-PID lookup fails closed with exit 75.
            with mock.patch.object(
                verify_stage3_gpu, "_get_parent_image_name", return_value=None
            ):
                self.assertEqual(verify_stage3_gpu.main(["--out-dir", str(out_dir)]), 75)

            # 2. --with-luxcore-calibration with missing profile fails closed (exit 1).
            with mock.patch.object(
                verify_stage3_gpu, "_get_parent_image_name", return_value="python.exe"
            ):
                rc = verify_stage3_gpu.main(
                    [
                        "--out-dir",
                        str(out_dir),
                        "--with-luxcore-calibration",
                        "--luxcore-profile",
                        str(Path(tmp) / "does_not_exist"),
                    ]
                )
                self.assertEqual(rc, 1)

            # 3. Nonzero/negative active_processes_after fails closed before lease release.
            fake_bad_drain = win_job_runner.JobRunResult(
                returncode=0,
                stdout="",
                stderr="",
                timed_out=False,
                active_processes_after=2,
                elapsed_s=0.1,
                states=("CREATED_SUSPENDED", "ASSIGNED", "RESUMED", "EXITED"),
            )
            fake_zip = Path(tmp) / "ext.zip"
            fake_zip.write_bytes(b"zip")
            with mock.patch.object(
                verify_stage3_gpu, "_get_parent_image_name", return_value="python.exe"
            ), mock.patch.object(
                verify_stage3_gpu.gpu_lease, "acquire_gpu_lease"
            ) as mock_lease, mock.patch(
                "build_extension.build_extension_zip", return_value=fake_zip
            ), mock.patch.object(
                verify_stage3_gpu.win_job_runner, "run_in_job", return_value=fake_bad_drain
            ):
                mock_lease.return_value.__enter__.return_value = {"owns_lock": True}
                rc_drain = verify_stage3_gpu.main(["--out-dir", str(out_dir)])
                self.assertEqual(rc_drain, 1)

            # 4. JobDrainError raised INSIDE acquire_gpu_lease context before lease exits.
            events: list[str] = []

            class _FakeLease:
                def __enter__(self_inner):
                    events.append("lease_enter")
                    return {"owns_lock": True}

                def __exit__(self_inner, exc_type, exc, tb):
                    events.append("lease_exit")
                    return False

            def _raise_drain(*_a, **_kw):
                events.append("drain_error")
                raise win_job_runner.JobDrainError("ActiveProcesses=1")

            with mock.patch.object(
                verify_stage3_gpu, "_get_parent_image_name", return_value="python.exe"
            ), mock.patch.object(
                verify_stage3_gpu.gpu_lease, "acquire_gpu_lease", return_value=_FakeLease()
            ), mock.patch(
                "build_extension.build_extension_zip", return_value=fake_zip
            ), mock.patch.object(
                verify_stage3_gpu.win_job_runner, "run_in_job", side_effect=_raise_drain
            ):
                rc_jd = verify_stage3_gpu.main(["--out-dir", str(out_dir)])
                self.assertEqual(rc_jd, 1)
                self.assertEqual(events, ["lease_enter", "drain_error", "lease_exit"])

    @unittest.skipUnless(os.name == "nt", "Windows Job Object runner test")
    def test_win_job_runner_unstarted_thread_exception_safety(self) -> None:
        with mock.patch.object(
            win_job_runner.threading.Thread,
            "start",
            side_effect=RuntimeError("Simulated thread start failure"),
        ), mock.patch.object(win_job_runner.os, "close", wraps=win_job_runner.os.close) as spy_close:
            with self.assertRaises(RuntimeError):
                win_job_runner.run_in_job(
                    [sys.executable, "-B", "-c", "print('never')"],
                    timeout_s=5.0,
                )
            # Both unhanded CRT fds (out_fd, err_fd) MUST be closed on thread start failure.
            self.assertGreaterEqual(spy_close.call_count, 2)

    @unittest.skipUnless(os.name == "nt", "Windows Job Object runner test")
    def test_terminate_and_drain_retries_transient_query_error(self) -> None:
        class _FakeK32:
            def TerminateJobObject(self, _j, _c):
                return 1

        with mock.patch.object(
            win_job_runner,
            "_query_active_processes",
            side_effect=[
                win_job_runner.JobRunnerError("transient 1"),
                win_job_runner.JobRunnerError("transient 2"),
                0,
            ],
        ) as spy_q:
            active = win_job_runner._terminate_and_drain_job(
                _FakeK32(), 123, force_terminate=False, drain_timeout_s=1.0
            )
            self.assertEqual(active, 0)
            self.assertGreaterEqual(spy_q.call_count, 3)

    @unittest.skipUnless(os.name == "nt", "Stage 3 runner requires Windows (Win32 Job Objects)")
    def test_verify_stage3_creates_exclusive_run_dir_preserving_existing_files(self) -> None:
        import verify_stage3_gpu  # noqa: E402

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "stage3_out"
            out_dir.mkdir()
            keep_png = out_dir / "precious.png"
            keep_exr = out_dir / "precious.exr"
            keep_mp4 = out_dir / "precious.mp4"
            for p in (keep_png, keep_exr, keep_mp4):
                p.write_bytes(b"KEEP_ME")

            fake_zip = Path(tmp) / "ext.zip"
            fake_zip.write_bytes(b"zip")
            ok_res = win_job_runner.JobRunResult(
                returncode=0,
                stdout="",
                stderr="",
                timed_out=False,
                active_processes_after=0,
                elapsed_s=0.1,
                states=("CREATED_SUSPENDED", "ASSIGNED", "RESUMED", "EXITED", "DRAINED"),
            )
            with mock.patch.object(
                verify_stage3_gpu, "_get_parent_image_name", return_value="python.exe"
            ), mock.patch.object(
                verify_stage3_gpu.gpu_lease, "acquire_gpu_lease"
            ) as mock_lease, mock.patch(
                "build_extension.build_extension_zip", return_value=fake_zip
            ), mock.patch.object(
                verify_stage3_gpu.win_job_runner, "run_in_job", return_value=ok_res
            ), mock.patch.object(
                verify_stage3_gpu.stage3_analyze, "analyze_stage3_dir", return_value={"all_ok": True}
            ):
                mock_lease.return_value.__enter__.return_value = {"owns_lock": True}
                rc = verify_stage3_gpu.main(["--out-dir", str(out_dir)])
                self.assertEqual(rc, 0)

            # Pre-existing files in --out-dir must remain 100% untouched.
            for p in (keep_png, keep_exr, keep_mp4):
                self.assertEqual(p.read_bytes(), b"KEEP_ME")
            # Exclusive run_<id> dir + latest_run.json pointer created.
            run_dirs = list(out_dir.glob("run_*"))
            self.assertEqual(len(run_dirs), 1)
            self.assertTrue((out_dir / "latest_run.json").is_file())

    @unittest.skipUnless(os.name == "nt", "Windows Job Object runner test")
    def test_win_job_runner_second_open_osfhandle_failure_no_double_close(self) -> None:
        real_open = win_job_runner.msvcrt.open_osfhandle
        real_close = win_job_runner.os.close
        call_n = {"n": 0}
        opened_fds: list[int] = []
        closed_fds: list[int] = []

        def _fail_second(handle, flags):
            call_n["n"] += 1
            if call_n["n"] == 2:
                raise OSError("Simulated second open_osfhandle failure")
            fd = real_open(handle, flags)
            opened_fds.append(fd)
            return fd

        def _track_close(fd):
            closed_fds.append(fd)
            return real_close(fd)

        with mock.patch.object(
            win_job_runner.msvcrt, "open_osfhandle", side_effect=_fail_second
        ), mock.patch.object(win_job_runner.os, "close", side_effect=_track_close):
            with self.assertRaises(OSError):
                win_job_runner.run_in_job(
                    [sys.executable, "-B", "-c", "print('never')"],
                    timeout_s=5.0,
                )
        # Exact fd opened by first open_osfhandle must be closed strictly once.
        self.assertEqual(len(opened_fds), 1)
        self.assertEqual(closed_fds, opened_fds)

    @unittest.skipUnless(os.name == "nt", "Stage 3 runner requires Windows (Win32 Job Objects)")
    def test_verify_stage3_redacts_user_home_and_username_in_luxcore_outputs(self) -> None:
        import json
        import verify_stage3_gpu  # noqa: E402

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out_redact"
            out_dir.mkdir()
            fake_lux = Path(tmp) / "lux_prof"
            fake_lux.mkdir()
            (fake_lux / "cfg.txt").write_text("x", encoding="utf-8")
            fake_zip = Path(tmp) / "ext.zip"
            fake_zip.write_bytes(b"zip")
            home_str = str(Path.home())
            leaky_res = win_job_runner.JobRunResult(
                returncode=0,
                stdout=f"Loaded profile from {home_str}\\lux_prof",
                stderr="",
                timed_out=False,
                active_processes_after=0,
                elapsed_s=0.1,
                states=("CREATED_SUSPENDED", "ASSIGNED", "RESUMED", "EXITED", "DRAINED"),
            )
            with mock.patch.object(
                verify_stage3_gpu, "_get_parent_image_name", return_value="python.exe"
            ), mock.patch.object(
                verify_stage3_gpu.gpu_lease, "acquire_gpu_lease"
            ) as mock_lease, mock.patch(
                "build_extension.build_extension_zip", return_value=fake_zip
            ), mock.patch.object(
                verify_stage3_gpu.win_job_runner, "run_in_job", return_value=leaky_res
            ), mock.patch.object(
                verify_stage3_gpu.stage3_analyze, "analyze_stage3_dir", return_value={"all_ok": True}
            ):
                mock_lease.return_value.__enter__.return_value = {"owns_lock": True}
                rc = verify_stage3_gpu.main(
                    [
                        "--out-dir",
                        str(out_dir),
                        "--with-luxcore-calibration",
                        "--luxcore-profile",
                        str(fake_lux),
                    ]
                )
                self.assertEqual(rc, 0)
            run_dir = next(out_dir.glob("run_*"))
            lux_log = (run_dir / "blender_luxcore_calib.log").read_text(encoding="utf-8")
            self.assertNotIn(home_str, lux_log)
            self.assertIn("<USER_HOME>", lux_log)
            params = json.loads((run_dir / "luxcore_calibration_params.json").read_text(encoding="utf-8"))
            self.assertEqual(params["disposable_profile_dir"], "<TEMP_LUXCORE_COPY>")
            # latest_run.json stores portable relative run_dir name (no absolute profile path).
            latest = json.loads((out_dir / "latest_run.json").read_text(encoding="utf-8"))
            self.assertEqual(latest["run_dir"], run_dir.name)
            self.assertNotIn(home_str, json.dumps(latest))

    def test_redact_private_paths_env_user_cross_platform(self) -> None:
        import verify_stage3_gpu  # noqa: E402

        with mock.patch.object(
            verify_stage3_gpu.Path, "home", return_value=Path("/home/ProfileDir") if os.name != "nt" else Path(r"C:\Users\ProfileDir")
        ), mock.patch.dict(os.environ, {"USER": "OtherLogin", "USERNAME": ""}):
            sep = "/" if os.name != "nt" else "\\"
            sample = f"/tmp/OtherLogin/item{sep}file"  # nosec B108
            redacted = verify_stage3_gpu._redact_private_paths(sample)
            self.assertNotIn("OtherLogin", redacted)
            self.assertIn("<USER>", redacted)

    @unittest.skipUnless(os.name == "nt", "Stage 3 runner requires Windows (Win32 Job Objects)")
    def test_verify_stage3_non_windows_rejected_before_lock(self) -> None:
        import verify_stage3_gpu  # noqa: E402

        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "should_not_exist"
            with mock.patch.object(verify_stage3_gpu.os, "name", "posix"):
                rc = verify_stage3_gpu.main(["--out-dir", str(missing)])
            self.assertEqual(rc, 2)
            self.assertFalse(missing.exists())

    @unittest.skipUnless(os.name == "nt", "Windows path redaction and Stage 3 main() checks")
    def test_redact_sibling_prefix_install_log_and_atomic_json_failure(self) -> None:
        import io
        import json
        import verify_stage3_gpu  # noqa: E402

        # (a) Fail-closed redaction: strictly longer alphanumeric sibling (Alice) preserved;
        # dotted profiles, timestamped filenames, punctuation, and relative filenames redacted.
        with mock.patch.object(
            verify_stage3_gpu.Path, "home", return_value=Path(r"C:\Users\Ali")
        ), mock.patch.dict(os.environ, {"USERNAME": "Ali"}):
            cases = [
                (r"C:\Users\Alice\x", r"C:\Users\Alice\x"),
                (r"C:\Users\Ali\data", r"<USER_HOME>\data"),
                (r"C:/Users/Ali/data", r"<USER_HOME>/data"),
                (r"<C:\Users\Ali>", r"<<USER_HOME>>"),
                (r"[C:\Users\Ali]", r"[<USER_HOME>]"),
                (r"C:\Users\Ali.", r"<USER_HOME>."),
                (r"C:\Users\Ali.DOMAIN\cache", r"<USER_HOME>.DOMAIN\cache"),
                (r"D:\locks\Ali.lock", r"D:\locks\<USER>.lock"),
                (r"D:\locks\Ali.20261229-161200.lock", r"D:\locks\<USER>.20261229-161200.lock"),
                (r"D:\locks\Ali.lock+tmp", r"D:\locks\<USER>.lock+tmp"),
                (r"Could not open D:\locks\Ali.lock.", r"Could not open D:\locks\<USER>.lock."),
                (r"Lock busy at D:\locks\Ali.lock.", r"Lock busy at D:\locks\<USER>.lock."),
                (r"D:\out\Ali.log=x", r"D:\out\<USER>.log=x"),
                (r"D:\out\Ali.log|y", r"D:\out\<USER>.log|y"),
                (r"copy D:\out\Ali.log out\x", r"copy D:\out\<USER>.log out\x"),
                (r"Ali.lock", r"<USER>.lock"),
                (r".\Ali.lock", r".\<USER>.lock"),
                (r"Lock busy: Ali.lock.", r"Lock busy: <USER>.lock."),
                (r'lock_path="Ali.lock"', r'lock_path="<USER>.lock"'),
                (r"Ali\gpu.lock", r"<USER>\gpu.lock"),
                (r".\Ali\gpu.lock", r".\<USER>\gpu.lock"),
                (r"gpu.Ali.lock", r"gpu.<USER>.lock"),
                (r"Ali..lock", r"<USER>..lock"),
                (r".Ali.lock", r".<USER>.lock"),
                (r"backup-Ali.log", r"backup-<USER>.log"),
            ]
            for raw, expected in cases:
                got = verify_stage3_gpu._redact_private_paths(raw)
                self.assertEqual(got, expected, f"raw={raw!r} got={got!r}")

        # Non-ASCII synthetic username redacted BEFORE json.dumps escapes \u00c9; ÉlodieX preserved.
        with mock.patch.object(
            verify_stage3_gpu.Path, "home", return_value=Path(r"C:\Users\Élodie")
        ), mock.patch.dict(os.environ, {"USERNAME": "Élodie"}):
            self.assertEqual(
                verify_stage3_gpu._redact_private_paths(r"C:\Users\ÉlodieX\x"),
                r"C:\Users\ÉlodieX\x",
            )
            redacted_struct = verify_stage3_gpu._redact_structured(
                {"lock_path": r"C:\Users\Élodie\gpu.lock"}
            )
            dumped = json.dumps(redacted_struct)
            self.assertEqual(redacted_struct["lock_path"], r"<USER_HOME>\gpu.lock")
            self.assertNotIn(r"\u00c9", dumped)
            self.assertNotIn("Élodie", dumped)

        # Unicode adjacency: C:\Users\AliΩ\x preserved while C:\Users\Ali\x redacted.
        with mock.patch.object(
            verify_stage3_gpu.Path, "home", return_value=Path(r"C:\Users\Ali")
        ), mock.patch.dict(os.environ, {"USERNAME": "Ali"}):
            self.assertEqual(
                verify_stage3_gpu._redact_private_paths(r"C:\Users\AliΩ\x"),
                r"C:\Users\AliΩ\x",
            )
            self.assertEqual(
                verify_stage3_gpu._redact_private_paths(r"C:\Users\Ali\x"),
                r"<USER_HOME>\x",
            )

        # Colliding usernames ("Denoising", "OptiX", "Time") must NOT break raw_log_text Cycles parsing.
        import stage3_analyze  # noqa: E402

        hybrid_log = (
            "00:01.812  cycles           | Full path tracing report:\n"
            "                            | Path tracing on: NVIDIA GeForce RTX 5080 (OptiX)\n"
            "                            | Denoising on: CPU\n"
            "                            | Time (in seconds):\n"
            "                            |           Path Tracing             0.012000             0.000375\n"
        )
        valid_log = (
            "00:01.812  cycles           | Full path tracing report:\n"
            "                            | Path tracing on: NVIDIA GeForce RTX 5080 (OptiX)\n"
            "                            | Denoising on: NVIDIA GeForce RTX 5080 (OptiX)\n"
            "                            | Time (in seconds):\n"
            "                            |           Path Tracing             0.012000             0.000375\n"
        )
        with tempfile.TemporaryDirectory() as tmp_col:
            cdir = Path(tmp_col)
            (cdir / "stage3_scene_meta.json").write_text(
                json.dumps({"run_id": "r1", "expected_cycles_reports": 1}),
                encoding="utf-8",
            )
            with mock.patch.object(
                verify_stage3_gpu.Path, "home", return_value=Path(r"C:\Users\Denoising")
            ), mock.patch.dict(os.environ, {"USERNAME": "Denoising"}):
                # Write redacted log to disk, pass raw_log_text in memory -> STILL rejects hybrid CPU denoising!
                (cdir / "blender_stage3.log").write_text(
                    verify_stage3_gpu._redact_private_paths(hybrid_log), encoding="utf-8"
                )
                rep_hyb = stage3_analyze.analyze_stage3_dir(
                    cdir, log_path=cdir / "blender_stage3.log", raw_log_text=hybrid_log, expected_run_id="r1"
                )
                self.assertFalse(rep_hyb["cycles_device"]["ok"])
                self.assertTrue(rep_hyb["cycles_device"]["has_cpu"])

            for tok in ("OptiX", "Time"):
                with mock.patch.object(
                    verify_stage3_gpu.Path, "home", return_value=Path(rf"C:\Users\{tok}")
                ), mock.patch.dict(os.environ, {"USERNAME": tok}):
                    (cdir / "blender_stage3.log").write_text(
                        verify_stage3_gpu._redact_private_paths(valid_log), encoding="utf-8"
                    )
                    rep_ok = stage3_analyze.analyze_stage3_dir(
                        cdir, log_path=cdir / "blender_stage3.log", raw_log_text=valid_log, expected_run_id="r1"
                    )
                    self.assertTrue(rep_ok["cycles_device"]["ok"], f"tok={tok}: {rep_ok['cycles_device']}")

        # Colliding usernames ("true", "lock", "User") must NOT corrupt === LEASE === JSON syntax/keys.
        for bad_tok in ("true", "lock", "User"):
            with tempfile.TemporaryDirectory() as tmp_j:
                fake_zip = Path(tmp_j) / "ext.zip"
                fake_zip.write_bytes(b"zip")
                ok_res = win_job_runner.JobRunResult(
                    returncode=0,
                    stdout="ok",
                    stderr="",
                    timed_out=False,
                    active_processes_after=0,
                    elapsed_s=0.1,
                    states=("CREATED_SUSPENDED", "ASSIGNED", "RESUMED", "EXITED", "DRAINED"),
                )
                with mock.patch.object(
                    verify_stage3_gpu, "_get_parent_image_name", return_value="python.exe"
                ), mock.patch.object(
                    verify_stage3_gpu.Path, "home", return_value=Path(rf"C:\Users\{bad_tok}")
                ), mock.patch.dict(os.environ, {"USERNAME": bad_tok}), mock.patch.object(
                    verify_stage3_gpu.gpu_lease, "acquire_gpu_lease"
                ) as mock_lease, mock.patch(
                    "build_extension.build_extension_zip", return_value=fake_zip
                ), mock.patch.object(
                    verify_stage3_gpu.win_job_runner, "run_in_job", return_value=ok_res
                ), mock.patch.object(
                    verify_stage3_gpu.stage3_analyze, "analyze_stage3_dir", return_value={"all_ok": True}
                ):
                    mock_lease.return_value.__enter__.return_value = {
                        "owns_lock": True,
                        "lock_path": rf"C:\Users\{bad_tok}\gpu.lock",
                    }
                    out_j = Path(tmp_j) / "out_j"
                    out_j.mkdir()
                    self.assertEqual(verify_stage3_gpu.main(["--out-dir", str(out_j)]), 0)
                rdir_j = next(out_j.glob("run_*"))
                text_j = (rdir_j / "blender_stage3.log").read_text(encoding="utf-8")
                lease_block = text_j.split("=== LEASE ===\n", 1)[1].split("\n=== STDOUT ===", 1)[0]
                parsed_lease = json.loads(lease_block)
                self.assertIs(parsed_lease["owns_lock"], True)
                self.assertIn("lock_path", parsed_lease)
                expected_lp = r"<USER_HOME>\gpu.<USER>" if bad_tok == "lock" else r"<USER_HOME>\gpu.lock"
                self.assertEqual(parsed_lease["lock_path"], expected_lp)

        # (a3) Relative/timestamped lock_path redacted in BOTH === LEASE === and GpuBusyError stderr.
        with tempfile.TemporaryDirectory() as tmp_rel:
            fake_zip = Path(tmp_rel) / "ext.zip"
            fake_zip.write_bytes(b"zip")
            ok_res = win_job_runner.JobRunResult(
                returncode=0,
                stdout="ok",
                stderr="",
                timed_out=False,
                active_processes_after=0,
                elapsed_s=0.1,
                states=("CREATED_SUSPENDED", "ASSIGNED", "RESUMED", "EXITED", "DRAINED"),
            )
            with mock.patch.object(
                verify_stage3_gpu, "_get_parent_image_name", return_value="python.exe"
            ), mock.patch.object(
                verify_stage3_gpu.Path, "home", return_value=Path(r"C:\Users\Ali")
            ), mock.patch.dict(os.environ, {"USERNAME": "Ali"}), mock.patch.object(
                verify_stage3_gpu.gpu_lease, "acquire_gpu_lease"
            ) as mock_lease, mock.patch(
                "build_extension.build_extension_zip", return_value=fake_zip
            ), mock.patch.object(
                verify_stage3_gpu.win_job_runner, "run_in_job", return_value=ok_res
            ), mock.patch.object(
                verify_stage3_gpu.stage3_analyze, "analyze_stage3_dir", return_value={"all_ok": True}
            ):
                mock_lease.return_value.__enter__.return_value = {
                    "owns_lock": True,
                    "lock_path": r"Ali.20261229-161200.lock",
                }
                out_lease = Path(tmp_rel) / "out_lease"
                out_lease.mkdir()
                rc_l = verify_stage3_gpu.main(["--out-dir", str(out_lease)])
                self.assertEqual(rc_l, 0)
            rdir = next(out_lease.glob("run_*"))
            s3_log = (rdir / "blender_stage3.log").read_text(encoding="utf-8")
            self.assertIn("<USER>.20261229-161200.lock", s3_log)
            self.assertNotIn("Ali.20261229-161200.lock", s3_log)

            with mock.patch.object(
                verify_stage3_gpu, "_get_parent_image_name", return_value="python.exe"
            ), mock.patch.object(
                verify_stage3_gpu.Path, "home", return_value=Path(r"C:\Users\Ali")
            ), mock.patch.dict(os.environ, {"USERNAME": "Ali"}), mock.patch.object(
                verify_stage3_gpu.gpu_lease,
                "acquire_gpu_lease",
                side_effect=gpu_lease.GpuBusyError("Lock busy: Ali.lock."),
            ):
                rel_buf = io.StringIO()
                with mock.patch.object(sys, "stderr", rel_buf):
                    rc_rel = verify_stage3_gpu.main(["--out-dir", str(Path(tmp_rel) / "out")])
                self.assertEqual(rc_rel, 75)
                self.assertIn("Lock busy: <USER>.lock.", rel_buf.getvalue())
                self.assertNotIn("Ali.lock", rel_buf.getvalue())

        if os.name == "nt":
            with mock.patch.object(
                verify_stage3_gpu.Path, "home", return_value=Path(r"C:\Users\ProfileDir")
            ), mock.patch.dict(os.environ, {"USERNAME": "OtherLogin"}):
                sample2 = r"C:\Users\ProfileDir\a D:\x\ProfileDir\b D:\y\OtherLogin\c"
                redacted2 = verify_stage3_gpu._redact_private_paths(sample2)
                self.assertIn(r"<USER_HOME>\a", redacted2)
                self.assertIn(r"D:\x\<USER>\b", redacted2)
                self.assertIn(r"D:\y\<USER>\c", redacted2)
        else:
            with mock.patch.object(
                verify_stage3_gpu.Path, "home", return_value=Path("/home/ProfileDir")
            ), mock.patch.dict(os.environ, {"USER": "OtherLogin"}):
                sample2 = "/home/ProfileDir/a /tmp/ProfileDir/b /tmp/OtherLogin/c"
                redacted2 = verify_stage3_gpu._redact_private_paths(sample2)
                self.assertIn("<USER_HOME>/a", redacted2)
                self.assertIn("/tmp/<USER>/b", redacted2)  # nosec B108
                self.assertIn("/tmp/<USER>/c", redacted2)  # nosec B108

        # (a2) Busy custom lock path inside mocked Path.home() is redacted in stderr.
        with tempfile.TemporaryDirectory() as tmp_busy:
            with mock.patch.object(
                verify_stage3_gpu, "_get_parent_image_name", return_value="python.exe"
            ), mock.patch.object(
                verify_stage3_gpu.Path, "home", return_value=Path(r"C:\Users\ProfileDir")
            ), mock.patch.dict(os.environ, {"USERNAME": "OtherLogin"}), mock.patch.object(
                verify_stage3_gpu.gpu_lease,
                "acquire_gpu_lease",
                side_effect=gpu_lease.GpuBusyError(r"Lock busy at C:\Users\ProfileDir\gpu.lock"),
            ):
                busy_buf = io.StringIO()
                with mock.patch.object(sys, "stderr", busy_buf):
                    rc_busy = verify_stage3_gpu.main(
                        [
                            "--out-dir",
                            str(Path(tmp_busy) / "out"),
                            "--allow-custom-lock-path",
                            "--lock-path",
                            r"C:\Users\ProfileDir\gpu.lock",
                        ]
                    )
                self.assertEqual(rc_busy, 75)
                self.assertIn("<USER_HOME>", busy_buf.getvalue())
                self.assertNotIn(r"C:\Users\ProfileDir", busy_buf.getvalue())

        # (b) Failed extension install redacts blender_install.log AND stderr log path.
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out_inst_fail"
            out_dir.mkdir()
            fake_zip = Path(tmp) / "ext.zip"
            fake_zip.write_bytes(b"zip")
            home_str = str(Path.home())
            fail_res = win_job_runner.JobRunResult(
                returncode=1,
                stdout=f"Installing from {home_str}\\cache\\ext.zip",
                stderr="Boom",
                timed_out=False,
                active_processes_after=0,
                elapsed_s=0.1,
                states=("CREATED_SUSPENDED", "ASSIGNED", "RESUMED", "EXITED", "DRAINED"),
            )
            err_buf = io.StringIO()
            with mock.patch.object(
                verify_stage3_gpu, "_get_parent_image_name", return_value="python.exe"
            ), mock.patch.object(
                verify_stage3_gpu.gpu_lease, "acquire_gpu_lease"
            ) as mock_lease, mock.patch(
                "build_extension.build_extension_zip", return_value=fake_zip
            ), mock.patch.object(
                verify_stage3_gpu.win_job_runner, "run_in_job", return_value=fail_res
            ), mock.patch.object(sys, "stderr", err_buf):
                mock_lease.return_value.__enter__.return_value = {"owns_lock": True}
                rc = verify_stage3_gpu.main(["--out-dir", str(out_dir)])
                self.assertEqual(rc, 1)
            run_dir = next(out_dir.glob("run_*"))
            inst_log = (run_dir / "blender_install.log").read_text(encoding="utf-8")
            self.assertNotIn(home_str, inst_log)
            self.assertIn("<USER_HOME>", inst_log)
            self.assertNotIn(home_str, err_buf.getvalue())

            # (c) _write_json_atomic replacement failure preserves existing valid latest_run.json and removes .tmp.
            target_json = out_dir / "latest_run.json"
            target_json.write_text('{"ok": true}', encoding="utf-8", newline="\n")
            with mock.patch.object(
                verify_stage3_gpu.os, "replace", side_effect=OSError("replace failed")
            ):
                with self.assertRaises(OSError):
                    verify_stage3_gpu._write_json_atomic(target_json, {"ok": False})
            self.assertEqual(json.loads(target_json.read_text(encoding="utf-8")), {"ok": True})
            self.assertEqual(list(out_dir.glob(".latest_run.json.*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
