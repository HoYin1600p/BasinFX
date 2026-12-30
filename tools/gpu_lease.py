"""Machine-wide GPU exclusivity lease helper for local RTX 5080 rendering.

Canonical shared implementation across ``hoy-photoreal`` skills:
- Default lock path: ``H:\\Blender\\gpu_render.lock`` (override via ``HOY_GPU_LOCK_PATH``).
- Exit code when busy or when external probes fail: ``EXIT_GPU_BUSY = 75``.
- OS-handle byte-range locking (``msvcrt.locking`` on Windows, ``fcntl.flock`` on POSIX);
  the lock file is never unlinked so Windows create/delete races cannot occur.
- Fail-closed probes: if ``nvidia-smi`` or ``tasklist``/``pgrep`` fails, raises ``GpuBusyError``.
"""

from __future__ import annotations

import csv
import ctypes
import datetime as _dt
import io
import json
import math
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO, Iterable, Iterator

if os.name == "nt":
    import msvcrt
else:
    import fcntl

DEFAULT_LOCK_PATH = Path(r"H:\Blender\gpu_render.lock")
LOCK_OFFSET = 1 << 30
EXIT_GPU_BUSY = 75
DEFAULT_MAX_UTIL_PCT = 25.0
DEFAULT_MAX_USED_MIB = 4096.0

_NA_TOKENS = {"", "N/A", "[N/A]"}


class GpuBusyError(RuntimeError):
    """Raised when the GPU lease cannot be acquired safely or a probe fails."""

    exit_code: int = EXIT_GPU_BUSY


def resolve_lock_path(lock_path: str | os.PathLike[str] | None = None) -> Path:
    """Resolve the GPU lock path from argument, ``HOY_GPU_LOCK_PATH``, or default."""
    if lock_path is not None:
        return Path(lock_path)
    env_path = os.environ.get("HOY_GPU_LOCK_PATH", "").strip()
    if env_path:
        return Path(env_path)
    return DEFAULT_LOCK_PATH


def _parse_float_token(token: str, strict: bool = False) -> float:
    cleaned = token.strip()
    if cleaned.upper() in _NA_TOKENS:
        if strict:
            raise GpuBusyError(
                f"Unavailable/empty nvidia-smi telemetry token: {token!r}"
            )
        return 0.0
    try:
        value = float(cleaned)
    except ValueError as exc:
        if strict:
            raise GpuBusyError(
                f"Malformed nvidia-smi telemetry token: {token!r}"
            ) from exc
        raise
    if strict and (not math.isfinite(value) or value < 0.0):
        raise GpuBusyError(
            f"Invalid nvidia-smi telemetry value: {value!r} (from {token!r})"
        )
    return value


def parse_nvidia_smi_csv(text: str, strict: bool = False) -> list[dict[str, float]]:
    """Parse output of:
    ``nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits``

    Returns dicts with canonical keys ``{"util_pct", "used_mib", "total_mib"}``.

    When ``strict=False`` (default, permissive parsing for offline helpers/tests),
    ``N/A``/``[N/A]``/empty tokens map to ``0.0`` and malformed rows are skipped.
    When ``strict=True`` (used by ``query_nvidia_smi``), any ``[N/A]``, ``N/A``,
    ``NaN``, ``inf``, negative metric, ``total_mib <= 0``, missing/extra column,
    or malformed row raises ``GpuBusyError`` (``exit_code = 75``).
    """
    results: list[dict[str, float]] = []
    if not text:
        return results
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            if strict:
                raise GpuBusyError(
                    f"nvidia-smi row has fewer than 3 columns: {line!r}"
                )
            continue
        if strict and len(parts) != 3:
            raise GpuBusyError(
                f"nvidia-smi row has unexpected column count ({len(parts)}): {line!r}"
            )
        try:
            util = _parse_float_token(parts[0], strict=strict)
            used = _parse_float_token(parts[1], strict=strict)
            total = _parse_float_token(parts[2], strict=strict)
        except GpuBusyError:
            raise
        except ValueError:
            continue
        if strict and total <= 0.0:
            raise GpuBusyError(
                f"nvidia-smi reported non-positive total VRAM ({total!r} MiB): {line!r}"
            )
        results.append(
            {
                "util_pct": util,
                "used_mib": used,
                "total_mib": total,
            }
        )
    return results


def is_gpu_busy_from_stats(
    stats: Iterable[dict[str, float]],
    max_util_pct: float = DEFAULT_MAX_UTIL_PCT,
    max_used_mib: float = DEFAULT_MAX_USED_MIB,
) -> tuple[bool, str]:
    """Return ``(busy, reason)`` given parsed ``nvidia-smi`` GPU rows.

    Fail-closed: treats any ``NaN``, ``inf``, negative ``util_pct``/``used_mib``/``total_mib``,
    ``total_mib <= 0``, or missing/non-numeric required field as busy.
    """
    for idx, row in enumerate(stats):
        try:
            util = float(row["util_pct"])
            used = float(row["used_mib"])
            total = float(row["total_mib"])
        except (KeyError, TypeError, ValueError) as exc:
            return True, f"GPU {idx} telemetry missing or invalid ({exc})"
        if not (math.isfinite(util) and math.isfinite(used) and math.isfinite(total)):
            return (
                True,
                f"GPU {idx} telemetry contains non-finite value (util={util!r}, used={used!r}, total={total!r})",
            )
        if util < 0.0 or used < 0.0 or total <= 0.0:
            return (
                True,
                f"GPU {idx} telemetry out of valid range (util={util!r}, used={used!r}, total={total!r})",
            )
        if util > max_util_pct:
            return (
                True,
                f"GPU {idx} utilization {util:.1f}% exceeds threshold {max_util_pct:.1f}%",
            )
        if used > max_used_mib:
            return (
                True,
                f"GPU {idx} VRAM used {used:.0f} MiB / {total:.0f} MiB exceeds threshold {max_used_mib:.0f} MiB",
            )
    return False, "idle"


def is_pid_alive(pid: int) -> bool:
    """Check whether a process ID is currently alive (Windows-safe, fail-closed).

    On Windows, uses ``kernel32`` via ``ctypes.WinDLL('kernel32', use_last_error=True)``
    with explicit ``argtypes``/``restype`` (``ctypes.c_void_p`` for ``HANDLE``).
    Never calls ``os.kill(pid, 0)`` on Windows.
    """
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return False
    if pid == os.getpid():
        return True

    if os.name == "nt":
        from ctypes import wintypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        ERROR_INVALID_PARAMETER = 87

        try:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            kernel32.OpenProcess.restype = ctypes.c_void_p
            kernel32.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD)]
            kernel32.GetExitCodeProcess.restype = wintypes.BOOL
            kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
            kernel32.CloseHandle.restype = wintypes.BOOL

            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
            if not handle:
                err = ctypes.get_last_error()
                if err == ERROR_INVALID_PARAMETER:
                    return False
                # ERROR_ACCESS_DENIED or any unexpected error -> fail closed.
                return True
            try:
                exit_code = wintypes.DWORD(0)
                ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
                if not ok:
                    return True
                return exit_code.value == STILL_ACTIVE
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return True

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return True
    return True


def find_external_blender_pids(exclude_pids: Iterable[int] = ()) -> list[int]:
    """Return running Blender PIDs excluding current/parent/specified PIDs.

    Fail-closed: raises ``GpuBusyError`` if ``tasklist``/``pgrep`` fails, times out,
    is missing, exits unexpectedly, or emits malformed output.
    """
    excluded = {os.getpid(), os.getppid(), *(int(p) for p in exclude_pids)}

    if os.name == "nt":
        try:
            proc = subprocess.run(
                ["tasklist", "/FI", "IMAGENAME eq blender.exe", "/FO", "CSV", "/NH"],
                capture_output=True,
                text=True,
                timeout=10.0,
                check=False,
            )
        except (FileNotFoundError, OSError, subprocess.SubprocessError) as exc:
            raise GpuBusyError(
                f"Failed to probe running blender.exe processes via tasklist: {exc}"
            ) from exc
        if proc.returncode != 0:
            raise GpuBusyError(
                f"tasklist probe exited with code {proc.returncode}: {(proc.stderr or proc.stdout).strip()}"
            )
        out = (proc.stdout or "").strip()
        if not out:
            raise GpuBusyError(
                "tasklist probe returned empty stdout while probing blender.exe (ambiguous)"
            )
        if out.startswith("INFO:"):
            return []
        found: list[int] = []
        parsed_any_row = False
        for row in csv.reader(io.StringIO(out)):
            if not row:
                continue
            if len(row) < 2 or not row[1].strip().isdigit():
                raise GpuBusyError(f"Malformed tasklist CSV row while probing blender.exe: {row!r}")
            parsed_any_row = True
            image_name = row[0].strip().lower()
            pid = int(row[1].strip())
            if image_name == "blender.exe" and pid not in excluded:
                found.append(pid)
        if not parsed_any_row:
            raise GpuBusyError(f"Unexpected empty/malformed tasklist output: {out!r}")
        return sorted(set(found))

    try:
        proc = subprocess.run(
            ["pgrep", "-x", "blender"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (FileNotFoundError, OSError, subprocess.SubprocessError) as exc:
        raise GpuBusyError(f"Failed to probe running blender processes via pgrep: {exc}") from exc
    if proc.returncode == 1:
        return []
    if proc.returncode != 0:
        raise GpuBusyError(
            f"pgrep probe exited with code {proc.returncode}: {(proc.stderr or proc.stdout).strip()}"
        )
    found_posix: list[int] = []
    for line in (proc.stdout or "").splitlines():
        token = line.strip()
        if not token:
            continue
        if not token.isdigit():
            raise GpuBusyError(f"Malformed pgrep output line while probing blender: {token!r}")
        pid = int(token)
        if pid not in excluded:
            found_posix.append(pid)
    return sorted(set(found_posix))


def query_nvidia_smi(timeout: float = 10.0) -> list[dict[str, float]]:
    """Query local NVIDIA GPUs via ``nvidia-smi``.

    Fail-closed: raises ``GpuBusyError`` on missing binary, timeout, OS error,
    non-zero exit code, or malformed/empty output.
    """
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (FileNotFoundError, OSError, subprocess.SubprocessError) as exc:
        raise GpuBusyError(f"Failed to query GPU state via nvidia-smi: {exc}") from exc
    if proc.returncode != 0:
        raise GpuBusyError(
            f"nvidia-smi exited with code {proc.returncode}: {(proc.stderr or proc.stdout).strip()}"
        )
    stats = parse_nvidia_smi_csv(proc.stdout or "", strict=True)
    if not stats:
        raise GpuBusyError(
            f"nvidia-smi returned no valid GPU rows: {(proc.stdout or '').strip()!r}"
        )
    return stats


def _read_lock_payload_safe(path: Path) -> dict[str, object]:
    """Best-effort read of lock metadata stored at offset 0 (outside Windows LOCK_OFFSET)."""
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
        if isinstance(data, dict):
            return data
    except (OSError, ValueError):
        pass
    return {}


def _matches_parent_lease_owner(existing: dict[str, object]) -> bool:
    """Return True iff ``HOY_GPU_LEASE_OWNER_PID`` matches ``os.getppid()``, live parent, and holder metadata."""
    raw = os.environ.get("HOY_GPU_LEASE_OWNER_PID", "").strip()
    if not raw or not raw.isdigit():
        return False
    owner_pid = int(raw)
    if owner_pid <= 0 or owner_pid != os.getppid():
        return False
    holder_pid = existing.get("pid")
    if isinstance(holder_pid, bool) or not isinstance(holder_pid, int) or holder_pid != owner_pid:
        return False
    return is_pid_alive(owner_pid)


def _try_lock_handle(path: Path) -> BinaryIO | None:
    """Open ``path`` without truncating and attempt a non-blocking OS handle lock.

    On Windows, locks a single byte at ``LOCK_OFFSET`` (1 GiB, beyond EOF) so metadata
    at offset 0 remains cleanly readable without mandatory-lock contention and no
    pre-lock padding byte is written. Returns the open locked file handle on success,
    or ``None`` if actively held by another handle/process. Never unlinks ``path``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags, 0o666)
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


def _unlock_and_close_handle(fh: BinaryIO) -> None:
    """Release the OS handle lock and close ``fh`` without unlinking the lock file."""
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


@contextmanager
def acquire_gpu_lease(
    label: str,
    lock_path: str | os.PathLike[str] | None = None,
    force: bool = False,
    check_external: bool = True,
    max_util_pct: float = DEFAULT_MAX_UTIL_PCT,
    max_used_mib: float = DEFAULT_MAX_USED_MIB,
    exclude_pids: Iterable[int] = (),
    allow_parent_pid: bool = False,
) -> Iterator[dict[str, object]]:
    """Context manager enforcing machine-wide GPU exclusivity via OS handle locking.

    Yields a dict containing:
    ``{"owns_lock": bool, "inherited_from_parent": bool, "forced": bool, "lock_path": str, "pid": int | None, "label": str | None, "started_utc": str | None}``.

    When ``allow_parent_pid=True`` AND ``HOY_GPU_LEASE_OWNER_PID`` is set to a live
    ``os.getppid()`` that matches the active lock holder's PID, the child recognizes
    parent ownership without self-deadlock (yielding ``owns_lock=False``,
    ``inherited_from_parent=True``) and never unlocks or unlinks the parent's lock.
    Default behavior stays strict (``allow_parent_pid=False``).

    Raises ``GpuBusyError`` (``exit_code = 75``) if another lease holder holds the lock,
    if external ``blender.exe`` processes are active, if ``nvidia-smi`` reports the GPU
    is busy, or if external probes fail (unless ``force=True``).
    The lock file is never unlinked on release or when forced.
    """
    resolved = resolve_lock_path(lock_path)
    fh = _try_lock_handle(resolved)

    if fh is None:
        existing = _read_lock_payload_safe(resolved)
        if allow_parent_pid and _matches_parent_lease_owner(existing):
            yield {
                "owns_lock": False,
                "inherited_from_parent": True,
                "forced": False,
                "lock_path": str(resolved),
                "pid": existing.get("pid"),
                "label": existing.get("label"),
                "started_utc": existing.get("started_utc"),
            }
            return
        if force:
            yield {
                "owns_lock": False,
                "inherited_from_parent": False,
                "forced": True,
                "lock_path": str(resolved),
                "pid": existing.get("pid"),
                "label": existing.get("label"),
                "started_utc": existing.get("started_utc"),
            }
            return
        holder_pid = existing.get("pid", "unknown")
        holder_label = existing.get("label", "unknown")
        raise GpuBusyError(
            f"GPU lease lock already held at {resolved} by PID {holder_pid} ({holder_label}). "
            "Wait for it to exit or pass --force-gpu to override."
        )

    payload: dict[str, object] = {
        "pid": os.getpid(),
        "label": str(label),
        "started_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
    }
    try:
        encoded = json.dumps(payload, indent=2).encode("utf-8")
        fh.seek(0)
        fh.truncate(0)
        fh.write(encoded)
        fh.flush()

        if check_external and not force:
            blender_pids = find_external_blender_pids(exclude_pids=exclude_pids)
            if blender_pids:
                raise GpuBusyError(
                    f"External blender.exe process(es) running: {blender_pids}. "
                    "Close/wait for them or pass --force-gpu to override."
                )
            stats = query_nvidia_smi()
            busy, reason = is_gpu_busy_from_stats(
                stats,
                max_util_pct=max_util_pct,
                max_used_mib=max_used_mib,
            )
            if busy:
                raise GpuBusyError(
                    f"GPU appears busy ({reason}). Wait until idle or pass --force-gpu to override."
                )

        yield {
            "owns_lock": True,
            "inherited_from_parent": False,
            "forced": bool(force),
            "lock_path": str(resolved),
            "pid": payload["pid"],
            "label": payload["label"],
            "started_utc": payload["started_utc"],
        }
    finally:
        _unlock_and_close_handle(fh)


def _main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Check or test GPU lease status.")
    parser.add_argument("--label", default="cli_check")
    parser.add_argument("--lock-path", default=None)
    parser.add_argument("--force-gpu", action="store_true")
    parser.add_argument("--no-external-check", action="store_true")
    parser.add_argument("--allow-parent-pid", action="store_true")
    args = parser.parse_args(argv)

    try:
        with acquire_gpu_lease(
            args.label,
            lock_path=args.lock_path,
            force=args.force_gpu,
            check_external=not args.no_external_check,
            allow_parent_pid=args.allow_parent_pid,
        ) as info:
            print(json.dumps(info, indent=2))
    except GpuBusyError as exc:
        print(f"GPU_BUSY: {exc}", file=sys.stderr)
        return EXIT_GPU_BUSY
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
