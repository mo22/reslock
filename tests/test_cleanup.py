from __future__ import annotations

import os
import sys
import threading
import time
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from reslock import cleanup
from reslock.cleanup import has_dead_processes, is_pid_alive, remove_dead_processes
from reslock.models import Lease, QueueEntry, State
from reslock.state import read_state, read_state_clean, write_state

linux_only = pytest.mark.skipif(sys.platform != "linux", reason="needs Linux procfs")


def test_current_pid_is_alive() -> None:
    assert is_pid_alive(os.getpid())


def test_dead_pid() -> None:
    assert not is_pid_alive(999999999)


def test_remove_dead_processes() -> None:
    state = State(
        resources={"vram_mb": 8000},
        leases=[
            Lease(pid=os.getpid(), resources={"vram_mb": 4000}),
            Lease(pid=999999999, resources={"vram_mb": 2000}),
        ],
        queue=[
            QueueEntry(pid=os.getpid(), resources={"vram_mb": 1000}),
            QueueEntry(pid=999999999, resources={"vram_mb": 1000}),
        ],
    )
    remove_dead_processes(state)
    assert len(state.leases) == 1
    assert state.leases[0].pid == os.getpid()
    assert len(state.queue) == 1
    assert state.queue[0].pid == os.getpid()


def test_lease_with_live_child_survives_dead_owner() -> None:
    """A lease whose owner is dead but whose tracked child PID is still alive
    must be preserved — the child is still holding the actual resource.

    This is the scenario that caused SCRIBA-283/284: aiserver's Python parent
    died but its spawned llama-server children kept holding GPU VRAM.
    """
    state = State(
        resources={"vram_mb": 8000},
        leases=[
            Lease(
                pid=999999999,  # dead owner
                resources={"vram_mb": 4000},
                pids=[os.getpid()],  # live child
            ),
        ],
    )
    assert not has_dead_processes(state)
    remove_dead_processes(state)
    assert len(state.leases) == 1


def test_lease_with_all_dead_pids_is_removed() -> None:
    """A lease is reclaimed only when its owner AND every tracked child PID
    are all dead."""
    state = State(
        resources={"vram_mb": 8000},
        leases=[
            Lease(
                pid=999999999,
                resources={"vram_mb": 4000},
                pids=[999999998, 999999997],
            ),
        ],
    )
    assert has_dead_processes(state)
    remove_dead_processes(state)
    assert state.leases == []


def test_lease_with_live_owner_and_dead_child_is_kept() -> None:
    """Dead child PIDs do not invalidate an otherwise-live lease. The owner
    may spawn new children later."""
    state = State(
        resources={"vram_mb": 8000},
        leases=[
            Lease(
                pid=os.getpid(),
                resources={"vram_mb": 4000},
                pids=[999999999],  # dead
            ),
        ],
    )
    assert not has_dead_processes(state)
    remove_dead_processes(state)
    assert len(state.leases) == 1


# --- PID reuse by a thread, and leases from before a reboot (kirk, 2026-12-16) ---


@pytest.fixture
def thread_id() -> Iterator[int]:
    """Kernel id of a live non-leader thread of this process."""
    stop = threading.Event()
    thread = threading.Thread(target=stop.wait, daemon=True)
    thread.start()
    assert thread.native_id is not None
    yield thread.native_id
    stop.set()
    thread.join()


@linux_only
def test_thread_id_is_not_a_live_process(thread_id: int) -> None:
    assert thread_id != os.getpid()
    os.kill(thread_id, 0)  # the trap: the signal probe accepts a thread id
    assert not is_pid_alive(thread_id)


@linux_only
def test_thread_id_does_not_keep_lease_or_entry_alive(thread_id: int) -> None:
    """Owner PID, host_pid, child PIDs and queue entries share the same check."""
    state = State(
        leases=[
            Lease(pid=thread_id, resources={"x": 1}),
            Lease(pid=os.getpid(), host_pid=thread_id, resources={"x": 1}),
            Lease(pid=999999999, pids=[thread_id], resources={"x": 1}),
            Lease(pid=os.getpid(), pids=[thread_id], resources={"x": 1}, label="live"),
        ],
        queue=[QueueEntry(pid=thread_id), QueueEntry(pid=os.getpid(), label="live")],
    )
    assert has_dead_processes(state)
    remove_dead_processes(state)
    assert [ls.label for ls in state.leases] == ["live"]
    assert [e.label for e in state.queue] == ["live"]


@linux_only
def test_foreign_proc_mount_is_not_trusted(thread_id: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """With /proc from another PID namespace the signal probe decides alone."""

    def foreign_self(_path: str) -> str:
        return "999999999"

    monkeypatch.setattr(os, "readlink", foreign_self)
    assert is_pid_alive(thread_id)


@linux_only
def test_boot_time_is_read_from_procfs() -> None:
    boot = cleanup._boot_time()  # pyright: ignore[reportPrivateUsage]
    assert boot is not None
    assert abs((time.time() - time.clock_gettime(time.CLOCK_BOOTTIME)) - boot) < 5


def _simulate_boot(monkeypatch: pytest.MonkeyPatch, when: datetime | None) -> None:
    def fake_boot_time() -> float | None:
        return None if when is None else when.timestamp()

    monkeypatch.setattr(cleanup, "_boot_time", fake_boot_time)


def test_leases_and_entries_from_previous_boot_are_removed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """All PIDs here are alive, i.e. reused after the reboot."""
    boot = datetime.now(timezone.utc) - timedelta(hours=1)
    before, after = boot - timedelta(hours=2), boot + timedelta(minutes=5)
    _simulate_boot(monkeypatch, boot)
    me = os.getpid()
    path = tmp_path / "state.json"
    write_state(
        path,
        State(
            resources={"x": 8},
            leases=[
                Lease(pid=me, resources={"x": 1}, acquired_at=before),
                Lease(pid=999999999, pids=[me], resources={"x": 1}, acquired_at=before),
                Lease(pid=me, resources={"x": 1}, acquired_at=after, label="live"),
            ],
            queue=[
                QueueEntry(pid=me, queued_at=before),
                QueueEntry(pid=me, queued_at=after, label="live"),
            ],
        ),
    )
    state = read_state_clean(path)
    assert [ls.label for ls in state.leases] == ["live"]
    assert [e.label for e in state.queue] == ["live"]
    assert read_state(path) == state  # persisted, not only filtered
    assert state.resources == {"x": 8}


def test_lease_just_before_apparent_boot_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    """A small forward clock step after boot must not drop a live lease."""
    boot = datetime.now(timezone.utc)
    _simulate_boot(monkeypatch, boot)
    state = State(
        leases=[Lease(pid=os.getpid(), resources={}, acquired_at=boot - timedelta(seconds=30))]
    )
    assert not has_dead_processes(state)


def test_unknown_boot_time_keeps_old_lease(monkeypatch: pytest.MonkeyPatch) -> None:
    """macOS/Windows have no procfs: PID liveness decides alone."""
    _simulate_boot(monkeypatch, None)
    old = datetime.now(timezone.utc) - timedelta(days=365)
    state = State(leases=[Lease(pid=os.getpid(), resources={}, acquired_at=old)])
    assert not has_dead_processes(state)
