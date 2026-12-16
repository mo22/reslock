from __future__ import annotations

import os
import sys
from datetime import datetime

from reslock.models import Lease, QueueEntry, State

BOOT_TIME_MARGIN_SEC = 60.0
"""How far before the boot a timestamp must lie to count as a previous boot.

The kernel derives the boot time from the *current* wall clock, so a forward
clock step after boot (first NTP sync) moves it forward too, past leases that
were stamped before the step. Dropping a live lease hands its VRAM out twice,
keeping a stale one for longer does not, hence the margin.
"""

if sys.platform == "win32":
    import ctypes

    # Windows: os.kill(pid, 0) doesn't behave like POSIX "signal 0 probe" — it
    # routes to TerminateProcess with exit-code 0 and raises WinError 87. Use
    # OpenProcess + GetExitCodeProcess instead.
    _PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    _STILL_ACTIVE = 259
    _ERROR_ACCESS_DENIED = 5

    def is_pid_alive(pid: int) -> bool:
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            # ACCESS_DENIED → PID exists but we can't query it; treat as alive
            # (matches the POSIX PermissionError branch).
            return kernel32.GetLastError() == _ERROR_ACCESS_DENIED
        try:
            exit_code = ctypes.c_ulong()
            if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)) == 0:
                return False
            return exit_code.value == _STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)

else:

    def is_pid_alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            pass  # exists, but belongs to another user
        # On Linux the probe also succeeds for thread ids, which share the
        # number space with PIDs. Leases only ever record processes, so a
        # thread id means the PID was reused.
        return not _is_thread_id(pid)


def _is_thread_id(pid: int) -> bool:
    """True only if procfs positively says ``pid`` is a non-leader thread.

    Anything that cannot be determined (no procfs, hidepid, a race with the
    process exiting) is False, i.e. the signal probe's verdict stands.
    """
    try:
        # A /proc mounted from another PID namespace numbers processes
        # differently than os.kill() does, so it says nothing about `pid`.
        if os.readlink("/proc/self") != str(os.getpid()):
            return False
        with open(f"/proc/{pid}/status", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("Tgid:"):
                    return int(line.split()[1]) != pid
    except (OSError, IndexError, ValueError):
        pass
    return False


def _boot_time() -> float | None:
    """Boot time as a Unix timestamp, or None where procfs doesn't provide it.

    Not cached: the value follows wall-clock adjustments, and so must we.
    """
    try:
        with open("/proc/stat", encoding="utf-8") as f:
            for line in f:
                if line.startswith("btime "):
                    return float(line.split()[1])
    except (OSError, IndexError, ValueError):
        pass
    return None


def _from_previous_boot(stamp: datetime, boot_time: float | None) -> bool:
    """True if ``stamp`` predates the boot: no process from then can be alive."""
    return boot_time is not None and stamp.timestamp() < boot_time - BOOT_TIME_MARGIN_SEC


def _check_pid(pid: int, host_pid: int | None) -> bool:
    """Check if a process is alive, preferring host_pid for cross-namespace checks."""
    check = host_pid if host_pid is not None else pid
    return is_pid_alive(check)


def _lease_alive(lease: Lease, boot_time: float | None) -> bool:
    """A lease is alive if its owner OR any tracked child PID is still running.

    Callers can register subprocess PIDs via ``handle.update(pids=[...])`` to
    protect the lease from premature reclaim when the owner dies but its
    children (e.g. an llama-server spawned from a Python parent) are still
    holding the actual resource. Child PIDs are always checked as-is — they
    are assumed to be in the same PID namespace as the caller.

    The state file survives a reboot, the processes don't: a lease acquired
    before the boot is dead whatever now runs under its PIDs.
    """
    if _from_previous_boot(lease.acquired_at, boot_time):
        return False
    if _check_pid(lease.pid, lease.host_pid):
        return True
    return any(is_pid_alive(child_pid) for child_pid in lease.pids)


def _queue_entry_alive(entry: QueueEntry, boot_time: float | None) -> bool:
    if _from_previous_boot(entry.queued_at, boot_time):
        return False
    return _check_pid(entry.pid, entry.host_pid)


def has_dead_processes(state: State) -> bool:
    """Check if any leases or queue entries reference dead processes."""
    boot_time = _boot_time()
    return any(not _lease_alive(ls, boot_time) for ls in state.leases) or any(
        not _queue_entry_alive(e, boot_time) for e in state.queue
    )


def remove_dead_processes(state: State) -> None:
    boot_time = _boot_time()
    state.leases = [ls for ls in state.leases if _lease_alive(ls, boot_time)]
    state.queue = [e for e in state.queue if _queue_entry_alive(e, boot_time)]
