"""Windows Job Object subprocess supervisor with strict process-tree containment.

Creates the child process suspended with explicit ``CREATE_SUSPENDED`` (``0x4``)
and ``EXTENDED_STARTUPINFO_PRESENT`` + ``PROC_THREAD_ATTRIBUTE_HANDLE_LIST`` so
only the child stdout/stderr/stdin handles are inherited, assigns the child to a
non-inheritable Job Object configured with ``JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE``
before resuming, drains stdout/stderr concurrently, and guarantees
``TerminateJobObject`` + ``ActiveProcesses == 0`` drain in a single unified
``try/finally`` scope.
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import os
import subprocess  # nosec B404
import threading
import time
from typing import Mapping, Sequence

if os.name == "nt":
    import _winapi
    import msvcrt

# Explicit Win32 process creation flags (do not rely on undocumented aliases).
CREATE_SUSPENDED: int = 0x00000004
CREATE_NEW_PROCESS_GROUP: int = 0x00000200
CREATE_UNICODE_ENVIRONMENT: int = 0x00000400
EXTENDED_STARTUPINFO_PRESENT: int = 0x00080000
STARTF_USESTDHANDLES: int = 0x00000100
PROC_THREAD_ATTRIBUTE_HANDLE_LIST: int = 0x00020002

# Job Object constants.
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: int = 0x00002000
JobObjectBasicAccountingInformation: int = 1
JobObjectExtendedLimitInformation: int = 9

# Wait constants.
WAIT_OBJECT_0: int = 0x00000000
WAIT_TIMEOUT: int = 0x00000102
INFINITE: int = 0xFFFFFFFF

# Handle duplication constants.
DUPLICATE_SAME_ACCESS: int = 0x00000002


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", _IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class _JOBOBJECT_BASIC_ACCOUNTING_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("TotalUserTime", ctypes.c_int64),
        ("TotalKernelTime", ctypes.c_int64),
        ("ThisPeriodTotalUserTime", ctypes.c_int64),
        ("ThisPeriodTotalKernelTime", ctypes.c_int64),
        ("TotalPageFaultCount", wintypes.DWORD),
        ("TotalProcesses", wintypes.DWORD),
        ("ActiveProcesses", wintypes.DWORD),
        ("TotalTerminatedProcesses", wintypes.DWORD),
    ]


class _STARTUPINFOW(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("lpReserved", wintypes.LPWSTR),
        ("lpDesktop", wintypes.LPWSTR),
        ("lpTitle", wintypes.LPWSTR),
        ("dwX", wintypes.DWORD),
        ("dwY", wintypes.DWORD),
        ("dwXSize", wintypes.DWORD),
        ("dwYSize", wintypes.DWORD),
        ("dwXCountChars", wintypes.DWORD),
        ("dwYCountChars", wintypes.DWORD),
        ("dwFillAttribute", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("wShowWindow", wintypes.WORD),
        ("cbReserved2", wintypes.WORD),
        ("lpReserved2", ctypes.c_void_p),
        ("hStdInput", ctypes.c_void_p),
        ("hStdOutput", ctypes.c_void_p),
        ("hStdError", ctypes.c_void_p),
    ]


class _STARTUPINFOEXW(ctypes.Structure):
    _fields_ = [
        ("StartupInfo", _STARTUPINFOW),
        ("lpAttributeList", ctypes.c_void_p),
    ]


class _PROCESS_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("hProcess", ctypes.c_void_p),
        ("hThread", ctypes.c_void_p),
        ("dwProcessId", wintypes.DWORD),
        ("dwThreadId", wintypes.DWORD),
    ]


class JobRunnerError(RuntimeError):
    """Raised when Job Object setup, assignment, or child launch fails."""


class JobDrainError(RuntimeError):
    """Raised when Job Object termination cannot be confirmed (ActiveProcesses != 0)."""


@dataclass(frozen=True)
class JobRunResult:
    """Result captured from a Job Object supervised subprocess run."""

    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    active_processes_after: int
    elapsed_s: float
    states: tuple[str, ...]
    stdout_bytes: bytes = b""
    stderr_bytes: bytes = b""


def _load_kernel32() -> ctypes.WinDLL:
    if os.name != "nt":
        raise JobRunnerError("win_job_runner requires Windows")
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)

    k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    k32.CreateJobObjectW.restype = ctypes.c_void_p

    k32.SetInformationJobObject.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    k32.SetInformationJobObject.restype = wintypes.BOOL

    k32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    k32.AssignProcessToJobObject.restype = wintypes.BOOL

    k32.ResumeThread.argtypes = [ctypes.c_void_p]
    k32.ResumeThread.restype = wintypes.DWORD

    k32.TerminateJobObject.argtypes = [ctypes.c_void_p, wintypes.UINT]
    k32.TerminateJobObject.restype = wintypes.BOOL

    k32.QueryInformationJobObject.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    k32.QueryInformationJobObject.restype = wintypes.BOOL

    k32.TerminateProcess.argtypes = [ctypes.c_void_p, wintypes.UINT]
    k32.TerminateProcess.restype = wintypes.BOOL

    k32.WaitForSingleObject.argtypes = [ctypes.c_void_p, wintypes.DWORD]
    k32.WaitForSingleObject.restype = wintypes.DWORD

    k32.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD)]
    k32.GetExitCodeProcess.restype = wintypes.BOOL

    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    k32.CloseHandle.restype = wintypes.BOOL

    k32.InitializeProcThreadAttributeList.argtypes = [
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    k32.InitializeProcThreadAttributeList.restype = wintypes.BOOL

    k32.UpdateProcThreadAttribute.argtypes = [
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    k32.UpdateProcThreadAttribute.restype = wintypes.BOOL

    k32.DeleteProcThreadAttributeList.argtypes = [ctypes.c_void_p]
    k32.DeleteProcThreadAttributeList.restype = None

    k32.CreateProcessW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.LPWSTR,
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.BOOL,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.LPCWSTR,
        ctypes.c_void_p,
        ctypes.POINTER(_PROCESS_INFORMATION),
    ]
    k32.CreateProcessW.restype = wintypes.BOOL

    return k32


def _make_inheritable_pipe_pair() -> tuple[int, int]:
    """Create a pipe whose read end is non-inheritable and write end is inheritable."""
    read_h, write_h_raw = _winapi.CreatePipe(None, 0)
    cur_proc = _winapi.GetCurrentProcess()
    try:
        write_h_inh = _winapi.DuplicateHandle(
            cur_proc,
            write_h_raw,
            cur_proc,
            0,
            True,
            DUPLICATE_SAME_ACCESS,
        )
    except BaseException:
        _winapi.CloseHandle(read_h)
        _winapi.CloseHandle(write_h_raw)
        raise
    _winapi.CloseHandle(write_h_raw)
    return read_h, write_h_inh


def _query_active_processes(k32: ctypes.WinDLL, job_handle: int) -> int:
    info = _JOBOBJECT_BASIC_ACCOUNTING_INFORMATION()
    ret_len = wintypes.DWORD(0)
    ok = k32.QueryInformationJobObject(
        job_handle,
        JobObjectBasicAccountingInformation,
        ctypes.byref(info),
        ctypes.sizeof(info),
        ctypes.byref(ret_len),
    )
    if not ok:
        err = ctypes.get_last_error()
        raise JobRunnerError(f"QueryInformationJobObject failed (winerror={err})")
    return int(info.ActiveProcesses)


def _create_kill_on_close_job(k32: ctypes.WinDLL) -> int:
    job_handle = k32.CreateJobObjectW(None, None)
    if not job_handle:
        err = ctypes.get_last_error()
        raise JobRunnerError(f"CreateJobObjectW failed (winerror={err})")
    ext = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    ext.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    ok = k32.SetInformationJobObject(
        job_handle,
        JobObjectExtendedLimitInformation,
        ctypes.byref(ext),
        ctypes.sizeof(ext),
    )
    if not ok:
        err = ctypes.get_last_error()
        k32.CloseHandle(job_handle)
        raise JobRunnerError(f"SetInformationJobObject failed (winerror={err})")
    return int(job_handle)


def _build_unicode_env_block(env: Mapping[str, str] | None) -> ctypes.Array[ctypes.c_wchar] | None:
    if env is None:
        return None
    items = sorted((str(k), str(v)) for k, v in env.items())
    joined = "\0".join(f"{k}={v}" for k, v in items) + "\0\0"
    return ctypes.create_unicode_buffer(joined)


def _drain_fd_to_chunks(fd: int, chunks: list[bytes]) -> None:
    try:
        while True:
            data = os.read(fd, 65536)
            if not data:
                break
            chunks.append(data)
    except OSError:
        pass
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def _close_winapi_handle_safe(handle: int | None) -> None:
    if handle is None or handle == 0:
        return
    try:
        _winapi.CloseHandle(handle)
    except OSError:
        pass


def _close_k32_handle_safe(k32: ctypes.WinDLL, handle: int | None) -> None:
    if handle is None or handle == 0:
        return
    try:
        k32.CloseHandle(handle)
    except OSError:
        pass


def _terminate_and_wait_process(k32: ctypes.WinDLL, hp: int, wait_ms: int = 5000) -> None:
    k32.TerminateProcess(hp, 1)
    k32.WaitForSingleObject(hp, wait_ms)


def _terminate_and_drain_job(
    k32: ctypes.WinDLL,
    job_handle: int,
    *,
    force_terminate: bool,
    drain_timeout_s: float,
) -> int:
    """Terminate remaining job processes (if needed) and poll until ActiveProcesses == 0."""
    try:
        active = _query_active_processes(k32, job_handle)
    except JobRunnerError:
        active = -1

    if force_terminate or active != 0:
        k32.TerminateJobObject(job_handle, 1)

    deadline = time.monotonic() + max(0.5, drain_timeout_s)
    last_active = active
    while True:
        try:
            active = _query_active_processes(k32, job_handle)
            last_active = active
            if active == 0:
                return 0
        except JobRunnerError:
            # Retry transient QueryInformationJobObject errors until retry deadline expires.
            last_active = -1
        if time.monotonic() >= deadline:
            return last_active
        k32.TerminateJobObject(job_handle, 1)
        time.sleep(0.02)


def _open_nul_inheritable_read(k32: ctypes.WinDLL) -> int:
    k32.CreateFileW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
    ]
    k32.CreateFileW.restype = ctypes.c_void_p

    GENERIC_READ = 0x80000000
    FILE_SHARE_READ = 0x00000001
    FILE_SHARE_WRITE = 0x00000002
    OPEN_EXISTING = 3
    INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

    raw = k32.CreateFileW(
        "NUL",
        GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE,
        None,
        OPEN_EXISTING,
        0,
        None,
    )
    if not raw or raw == INVALID_HANDLE_VALUE:
        err = ctypes.get_last_error()
        raise JobRunnerError(f"Failed to open NUL for child stdin (winerror={err})")
    cur_proc = _winapi.GetCurrentProcess()
    try:
        inh = _winapi.DuplicateHandle(
            cur_proc,
            int(raw),
            cur_proc,
            0,
            True,
            DUPLICATE_SAME_ACCESS,
        )
    finally:
        k32.CloseHandle(raw)
    return int(inh)


def run_in_job(
    args: Sequence[str],
    *,
    cwd: str | os.PathLike[str] | None = None,
    env: Mapping[str, str] | None = None,
    timeout_s: float | None = None,
    drain_timeout_s: float = 10.0,
    encoding: str = "utf-8",
    errors: str = "replace",
) -> JobRunResult:
    """Run ``args`` inside a dedicated Windows Job Object and wait for full tree drain.

    Uses ``STARTUPINFOEXW`` + ``PROC_THREAD_ATTRIBUTE_HANDLE_LIST`` so only the
    redirected stdio handles are inherited by the child. State transitions tracked
    in ``JobRunResult.states``:
    ``CREATED_SUSPENDED -> ASSIGNED -> RESUMED -> EXITED -> DRAINED``.
    """
    if not args:
        raise ValueError("args must be non-empty")

    k32 = _load_kernel32()
    cmdline_buf = ctypes.create_unicode_buffer(subprocess.list2cmdline([str(a) for a in args]))
    cwd_str = os.fspath(cwd) if cwd is not None else None
    env_buf = _build_unicode_env_block(env)

    states: list[str] = []
    start_t = time.monotonic()
    timed_out = False
    returncode = -1
    active_after = -1
    assigned = False

    job_handle: int | None = None
    hp: int | None = None
    ht: int | None = None
    stdin_r: int | None = None
    stdout_r: int | None = None
    stdout_w: int | None = None
    stderr_r: int | None = None
    stderr_w: int | None = None
    attr_list_buf = None
    attr_list_initialized = False
    stdout_chunks: list[bytes] = []
    stderr_chunks: list[bytes] = []
    t_out: threading.Thread | None = None
    t_err: threading.Thread | None = None
    t_out_started = False
    t_err_started = False
    out_fd: int | None = None
    err_fd: int | None = None
    drain_error: JobDrainError | None = None

    # Single unified exception-safe try/finally covering create -> assign -> resume -> drain.
    try:
        job_handle = _create_kill_on_close_job(k32)
        stdin_r = _open_nul_inheritable_read(k32)
        stdout_r, stdout_w = _make_inheritable_pipe_pair()
        stderr_r, stderr_w = _make_inheritable_pipe_pair()

        attr_size = ctypes.c_size_t(0)
        k32.InitializeProcThreadAttributeList(None, 1, 0, ctypes.byref(attr_size))
        if attr_size.value == 0:
            err = ctypes.get_last_error()
            raise JobRunnerError(f"InitializeProcThreadAttributeList sizing failed (winerror={err})")
        attr_list_buf = ctypes.create_string_buffer(attr_size.value)
        if not k32.InitializeProcThreadAttributeList(attr_list_buf, 1, 0, ctypes.byref(attr_size)):
            err = ctypes.get_last_error()
            raise JobRunnerError(f"InitializeProcThreadAttributeList failed (winerror={err})")
        attr_list_initialized = True

        inherit_list = (ctypes.c_void_p * 3)(stdin_r, stdout_w, stderr_w)
        if not k32.UpdateProcThreadAttribute(
            attr_list_buf,
            0,
            PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
            inherit_list,
            ctypes.sizeof(inherit_list),
            None,
            None,
        ):
            err = ctypes.get_last_error()
            raise JobRunnerError(f"UpdateProcThreadAttribute failed (winerror={err})")

        siex = _STARTUPINFOEXW()
        siex.StartupInfo.cb = ctypes.sizeof(_STARTUPINFOEXW)
        siex.StartupInfo.dwFlags = STARTF_USESTDHANDLES
        siex.StartupInfo.hStdInput = stdin_r
        siex.StartupInfo.hStdOutput = stdout_w
        siex.StartupInfo.hStdError = stderr_w
        siex.lpAttributeList = ctypes.cast(attr_list_buf, ctypes.c_void_p)

        pi = _PROCESS_INFORMATION()
        creation_flags = (
            CREATE_SUSPENDED
            | CREATE_NEW_PROCESS_GROUP
            | EXTENDED_STARTUPINFO_PRESENT
            | (CREATE_UNICODE_ENVIRONMENT if env_buf is not None else 0)
        )
        created = k32.CreateProcessW(
            None,
            cmdline_buf,
            None,
            None,
            True,
            creation_flags,
            env_buf,
            cwd_str,
            ctypes.byref(siex),
            ctypes.byref(pi),
        )
        if not created:
            err = ctypes.get_last_error()
            raise JobRunnerError(f"CreateProcessW failed (winerror={err})")
        hp = int(pi.hProcess)
        ht = int(pi.hThread)
        states.append("CREATED_SUSPENDED")

        # Close parent copies of child pipe write ends and stdin read end immediately.
        _close_winapi_handle_safe(stdin_r)
        stdin_r = None
        _close_winapi_handle_safe(stdout_w)
        stdout_w = None
        _close_winapi_handle_safe(stderr_w)
        stderr_w = None

        ok = k32.AssignProcessToJobObject(job_handle, hp)
        if not ok:
            err = ctypes.get_last_error()
            _terminate_and_wait_process(k32, hp)
            raise JobRunnerError(f"AssignProcessToJobObject failed (winerror={err})")
        assigned = True
        states.append("ASSIGNED")

        # Start concurrent drain threads before resuming child to prevent pipe deadlock.
        # Outer finally closes out_fd/err_fd strictly once if open_osfhandle or Thread.start fails.
        out_fd = msvcrt.open_osfhandle(stdout_r, os.O_RDONLY)
        stdout_r = None
        err_fd = msvcrt.open_osfhandle(stderr_r, os.O_RDONLY)
        stderr_r = None

        t_out = threading.Thread(
            target=_drain_fd_to_chunks,
            args=(out_fd, stdout_chunks),
            daemon=True,
        )
        t_err = threading.Thread(
            target=_drain_fd_to_chunks,
            args=(err_fd, stderr_chunks),
            daemon=True,
        )
        t_out.start()
        t_out_started = True
        out_fd = None  # Owned by started drain thread.
        t_err.start()
        t_err_started = True
        err_fd = None  # Owned by started drain thread.

        prev_suspend = k32.ResumeThread(ht)
        if prev_suspend == 0xFFFFFFFF:
            err = ctypes.get_last_error()
            raise JobRunnerError(f"ResumeThread failed (winerror={err})")
        states.append("RESUMED")

        if timeout_s is None:
            wait_rc = k32.WaitForSingleObject(hp, INFINITE)
        else:
            remaining_ms = max(0, int(timeout_s * 1000.0))
            wait_rc = k32.WaitForSingleObject(hp, remaining_ms)
            if wait_rc == WAIT_TIMEOUT:
                timed_out = True
        if wait_rc == WAIT_OBJECT_0:
            code = wintypes.DWORD(0)
            if k32.GetExitCodeProcess(hp, ctypes.byref(code)):
                raw_code = int(code.value)
                returncode = raw_code - 0x100000000 if raw_code >= 0x80000000 else raw_code
            states.append("EXITED")
        elif timed_out:
            pass
        else:
            err = ctypes.get_last_error()
            raise JobRunnerError(f"WaitForSingleObject failed (rc={wait_rc}, winerror={err})")
    finally:
        try:
            if attr_list_initialized and attr_list_buf is not None:
                k32.DeleteProcThreadAttributeList(attr_list_buf)
        finally:
            try:
                _close_winapi_handle_safe(stdin_r)
            finally:
                try:
                    _close_winapi_handle_safe(stdout_w)
                finally:
                    try:
                        _close_winapi_handle_safe(stderr_w)
                    finally:
                        try:
                            if hp is not None and not assigned:
                                _terminate_and_wait_process(k32, hp)
                            if job_handle is not None and assigned:
                                active_after = _terminate_and_drain_job(
                                    k32,
                                    job_handle,
                                    force_terminate=(timed_out or "EXITED" not in states),
                                    drain_timeout_s=drain_timeout_s,
                                )
                                if active_after != 0:
                                    # Extended TerminateJobObject + 5s retry before surfacing JobDrainError.
                                    active_after = _terminate_and_drain_job(
                                        k32,
                                        job_handle,
                                        force_terminate=True,
                                        drain_timeout_s=5.0,
                                    )
                                if active_after == 0:
                                    states.append("DRAINED")
                                else:
                                    drain_error = JobDrainError(
                                        f"Job Object drain unconfirmed (ActiveProcesses={active_after})"
                                    )
                            if hp is not None and timed_out:
                                k32.WaitForSingleObject(hp, 5000)
                                code = wintypes.DWORD(0)
                                if k32.GetExitCodeProcess(hp, ctypes.byref(code)):
                                    raw_code = int(code.value)
                                    returncode = (
                                        raw_code - 0x100000000
                                        if raw_code >= 0x80000000
                                        else raw_code
                                    )
                            if t_out_started and t_out is not None:
                                t_out.join(timeout=5.0)
                            if t_err_started and t_err is not None:
                                t_err.join(timeout=5.0)
                        finally:
                            for fd_rem in (out_fd, err_fd):
                                if fd_rem is not None:
                                    try:
                                        os.close(fd_rem)
                                    except OSError:
                                        pass
                            try:
                                _close_winapi_handle_safe(stdout_r)
                            finally:
                                try:
                                    _close_winapi_handle_safe(stderr_r)
                                finally:
                                    try:
                                        _close_k32_handle_safe(k32, ht)
                                    finally:
                                        try:
                                            _close_k32_handle_safe(k32, hp)
                                        finally:
                                            _close_k32_handle_safe(k32, job_handle)
        if drain_error is not None:
            raise drain_error

    stdout_bytes = b"".join(stdout_chunks)
    stderr_bytes = b"".join(stderr_chunks)
    elapsed_s = time.monotonic() - start_t
    return JobRunResult(
        returncode=returncode,
        stdout=stdout_bytes.decode(encoding, errors=errors),
        stderr=stderr_bytes.decode(encoding, errors=errors),
        timed_out=timed_out,
        active_processes_after=active_after,
        elapsed_s=elapsed_s,
        states=tuple(states),
        stdout_bytes=stdout_bytes,
        stderr_bytes=stderr_bytes,
    )
