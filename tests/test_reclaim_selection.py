"""How many idle leases a waiter marks for reclaim.

Up to 0.12.4 a GPU waiter marked every idle lease on every short card: the
simulated eviction was compared with an NVML reading that did not rise with it.
Measured on kirk (2026-12-17): asks of 10, 4 and 1 cards each marked 11 of 11.

``Host`` simulates cards whose driver reading follows what the models really
use, and a clock, so each poll tick is explicit. The ticks go through
``_enqueue`` / ``_try_promote`` because that is how aiserver and scriba wait.
"""

from __future__ import annotations

import multiprocessing
import os
import sys
import time
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from reslock import ResourcePool, nvml
from reslock.detect import gpu_vram_key
from reslock.models import Lease, QueueEntry, State
from reslock.pool import LeaseHandle
from reslock.state import transact

CAPACITY = 24124  # registered per 24576 MB card on kirk


def _uuid(card: int) -> str:
    return f"GPU-{card}"


class Host:
    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cards: int) -> None:
        self.cards = cards
        self.external = [0] * cards
        self.real: dict[str, dict[int, int]] = {}
        self.frozen_nvml: dict[str, int] | None = None
        self.elapsed = 0.0
        self.pool = ResourcePool(tmp_path / "state.json")
        self.pool.set_resources({gpu_vram_key(_uuid(i)): CAPACITY for i in range(cards)})
        start = datetime.now(timezone.utc)
        monkeypatch.setattr("reslock.pool._utcnow", lambda: start + timedelta(seconds=self.elapsed))
        monkeypatch.setattr(
            "reslock.pool.time",
            types.SimpleNamespace(monotonic=lambda: self.elapsed, sleep=time.sleep),
        )
        monkeypatch.setattr("reslock.pool.nvml_free_vram_mb", self.nvml_free)

    def nvml_free(self) -> dict[str, int]:
        if self.frozen_nvml is not None:
            return dict(self.frozen_nvml)
        return {
            _uuid(i): max(
                0, CAPACITY - self.external[i] - sum(use.get(i, 0) for use in self.real.values())
            )
            for i in range(self.cards)
        }

    def idle(
        self, name: str, leased: dict[int, int], *, priority: int = 0, real: int | None = None
    ) -> None:
        """An idle model worker; *real* is what it uses per card, if not what it leased."""
        lease = Lease(
            id=name,
            pid=os.getpid(),
            resources={gpu_vram_key(_uuid(i)): mb for i, mb in leased.items()},
            priority=priority,
            reclaimable=True,
        )
        transact(self.pool._path, lambda st: st.leases.append(lease))  # pyright: ignore[reportPrivateUsage]
        self.real[name] = {i: mb if real is None else real for i, mb in leased.items()}

    def unload(self, name: str) -> None:
        def _drop(st: State) -> None:
            st.leases = [ls for ls in st.leases if ls.id != name]

        del self.real[name]
        transact(self.pool._path, _drop)  # pyright: ignore[reportPrivateUsage]

    def waiter(self, mb: int, num_gpus: int, priority: int = 0) -> QueueEntry:
        return self.pool._enqueue(  # pyright: ignore[reportPrivateUsage]
            vram_mb=None,
            vram_mb_each=mb,
            num_gpus=num_gpus,
            non_gpu={},
            priority=priority,
            reclaimable=True,
            label="waiter",
            estimated_seconds=None,
        )

    def tick(self, entry: QueueEntry, after: float = 1.0) -> LeaseHandle | None:
        self.elapsed += after
        handle = self.pool._try_promote(entry, None, True)  # pyright: ignore[reportPrivateUsage]
        if handle is not None:
            self.real[handle.id] = {int(u.removeprefix("GPU-")): 0 for u in handle.gpu_uuids}
        return handle

    def marked(self) -> set[str]:
        return {ls.id for ls in self.pool.status().leases if ls.reclaim_requested}

    def wait_cooperatively(self, entry: QueueEntry, ticks: int = 60) -> tuple[LeaseHandle, int]:
        """Tick until granted; marked holders unload one tick later. Returns evictions too."""
        evictions = 0
        for _ in range(ticks):
            leaving = self.marked()
            handle = self.tick(entry)
            if handle is not None:
                return handle, evictions
            for name in leaving:
                self.unload(name)
                evictions += 1
        raise AssertionError(f"not granted after {ticks} ticks, marked={self.marked()}")


# kirk, 2026-12-17: driver free per card, and the 11 idle leases (priority, card -> MB).
KIRK_NVML_FREE = [8885, 4291, 9854, 6595, 10402, 4613, 6188, 15354, 10761, 12017]
KIRK_LEASES: list[tuple[str, int, dict[int, int]]] = [
    ("llm-4-cards", -10, {5: 19794, 0: 19794, 3: 19794, 1: 19794}),
    ("ocr", 0, {7: 8000}),
    ("speaker-a", -5, {4: 1500}),
    ("speaker-b", -5, {2: 1500}),
    ("whisper-a", 0, {6: 3000}),
    ("whisper-b", 0, {9: 3000}),
    ("llm-2-cards-a", 0, {4: 14964, 2: 14964}),
    ("llm-2-cards-b", 0, {6: 14964, 8: 14964}),
    ("whisper-c", 0, {9: 3000}),
    ("embeddings", 0, {7: 2000}),
    ("whisper-d", 0, {9: 3000}),
]


@pytest.mark.parametrize(
    ("num_gpus", "expected"),
    [
        # The small leases on cards 2, 4, 6 and 7 fit beside 20784 MB and stay.
        (
            10,
            {
                "llm-4-cards",
                "llm-2-cards-a",
                "llm-2-cards-b",
                "ocr",
                "whisper-b",
                "whisper-c",
                "whisper-d",
            },
        ),
        (4, {"llm-4-cards"}),
        (1, {"llm-4-cards"}),
    ],
)
def test_measured_kirk_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, num_gpus: int, expected: set[str]
) -> None:
    host = Host(tmp_path, monkeypatch, cards=10)
    for name, priority, leased in KIRK_LEASES:
        host.idle(name, leased, priority=priority)
    host.frozen_nvml = {_uuid(i): mb for i, mb in enumerate(KIRK_NVML_FREE)}

    entry = host.waiter(20784, num_gpus)
    for _ in range(5):
        assert host.tick(entry) is None
        assert host.marked() == expected


def test_only_the_cards_needed_are_cleared(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two leases per card, interleaved in the file: whole cards, not halves of many."""
    host = Host(tmp_path, monkeypatch, cards=5)
    for half in ("a", "b"):
        for card in range(5):
            host.idle(f"{card}{half}", {card: 10000})

    entry = host.waiter(20784, 2)
    assert host.tick(entry) is None
    marked = host.marked()
    assert len(marked) == 4
    assert len({name[0] for name in marked}) == 2

    _, evictions = host.wait_cooperatively(entry)
    assert evictions == 4


def test_low_priority_leases_go_first(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    host = Host(tmp_path, monkeypatch, cards=3)
    host.idle("important", {0: 15000}, priority=5)
    host.idle("background", {1: 20000}, priority=-5)
    host.idle("normal", {2: 15000})

    assert host.tick(host.waiter(20784, 1)) is None
    assert host.marked() == {"background"}


def test_later_ticks_do_not_mark_more_while_holders_unload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = Host(tmp_path, monkeypatch, cards=4)
    for card in range(4):
        host.idle(f"m{card}", {card: 20000})
    entry = host.waiter(20784, 1)

    assert host.tick(entry) is None
    first = host.marked()
    assert len(first) == 1
    for _ in range(8):
        assert host.tick(entry) is None
        assert host.marked() == first

    # The holder is gone, but the waiter's driver reading is still the old one
    # (1 s cache, read before the file lock).
    host.frozen_nvml = host.nvml_free()
    host.unload(first.pop())
    for _ in range(3):
        assert host.tick(entry, after=0.4) is None
        assert host.marked() == set()

    host.frozen_nvml = None
    assert host.tick(entry) is not None


def test_holder_that_never_leaves_does_not_starve_the_waiter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = Host(tmp_path, monkeypatch, cards=3)
    for card in range(3):
        host.idle(f"m{card}", {card: 20000})
    entry = host.waiter(20784, 1)

    assert host.tick(entry) is None
    (stuck,) = host.marked()
    granted_after = None
    for second in range(1, 30):
        for name in host.marked() - {stuck}:
            host.unload(name)
        if host.tick(entry) is not None:
            granted_after = second
            break

    # scriba gives up after 30 s, so the detour has to fit well inside that.
    assert granted_after is not None and granted_after <= 15
    assert len(host.pool.status().leases) == 3  # stuck one, untouched one, our grant


def test_under_declared_leases_are_topped_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whisper: 3000 MB leased, 4020 MB used. By declaration no card gets free enough."""
    host = Host(tmp_path, monkeypatch, cards=3)
    for card in range(3):
        for n in range(4):
            host.idle(f"{card}-{n}", {card: 3000}, real=4020)
    entry = host.waiter(20784, 1)

    assert host.tick(entry) is None
    assert len(host.marked()) == 4
    assert len({name[0] for name in host.marked()}) == 1

    _, evictions = host.wait_cooperatively(entry)
    assert evictions == 4


def test_external_consumer_moves_the_waiter_to_another_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Card 0 looks best by what the lease declares, but an external process sits on it."""
    host = Host(tmp_path, monkeypatch, cards=3)
    host.external[0] = 12000
    host.idle("over-declared", {0: 20000}, real=4000)
    host.idle("m1", {1: 20000})
    host.idle("m2", {2: 20000})

    entry = host.waiter(20784, 1)
    assert host.tick(entry) is None
    assert host.marked() == {"over-declared"}

    _, evictions = host.wait_cooperatively(entry)
    assert evictions == 2


def test_unservable_request_still_collects_idle_leases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kept from before: while something outside blocks, every candidate is marked."""
    host = Host(tmp_path, monkeypatch, cards=3)
    host.external = [8000, 8000, 8000]
    for card in range(3):
        host.idle(f"m{card}", {card: 15000})
    entry = host.waiter(20784, 1)

    for _ in range(40):
        for name in host.marked():
            host.unload(name)
        assert host.tick(entry) is None
    assert host.pool.status().leases == []

    host.external[2] = 0
    assert host.tick(entry) is not None


def test_concurrent_waiters_are_all_served(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    host = Host(tmp_path, monkeypatch, cards=3)
    for card in range(3):
        host.idle(f"m{card}", {card: 20000})
    waiting = [host.waiter(20784, 1), host.waiter(20784, 1)]

    for _ in range(30):
        leaving = host.marked()
        for entry in list(waiting):
            if host.tick(entry, after=0.5) is not None:
                waiting.remove(entry)
        for name in leaving:
            host.unload(name)
    assert waiting == []
    assert sum(ls.id.startswith("m") for ls in host.pool.status().leases) == 1


def test_leases_on_cards_the_driver_does_not_show_are_left_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A container that sees only some GPUs cannot use room on the others."""
    host = Host(tmp_path, monkeypatch, cards=2)
    host.idle("invisible", {0: 20000}, priority=-10)
    host.idle("visible", {1: 20000})
    host.frozen_nvml = {_uuid(1): CAPACITY - 20000}

    assert host.tick(host.waiter(20784, 1)) is None
    assert host.marked() == {"visible"}


def test_ram_waiter_does_not_mark_more_on_the_next_tick(tmp_path: Path) -> None:
    pool = ResourcePool(tmp_path / "state.json")
    pool.set_resources({"ram_mb": 30000})
    holders = [pool.try_acquire(ram_mb=10000, reclaimable=True) for _ in range(3)]
    entry = pool._enqueue(  # pyright: ignore[reportPrivateUsage]
        vram_mb=None,
        vram_mb_each=None,
        num_gpus=0,
        non_gpu={"ram_mb": 10000},
        priority=0,
        reclaimable=False,
        label=None,
        estimated_seconds=None,
    )
    for _ in range(3):
        assert pool._try_promote(entry, None, False) is None  # pyright: ignore[reportPrivateUsage]
        assert sum(h is not None and h.reclaim_requested for h in holders) == 1


# --- two real processes ---


def _card_handle(index: int) -> int:
    return index


def _file_backed_pynvml(vram_dir: Path, cards: int) -> Any:
    """Driver reading from files ``<card>.<mb>``: unlinking one frees that VRAM."""
    module: Any = types.ModuleType("pynvml")

    def _mem(card: int) -> types.SimpleNamespace:
        used = sum(int(p.name.split(".")[1]) for p in vram_dir.glob(f"{card}.*"))
        return types.SimpleNamespace(
            total=CAPACITY * 1024 * 1024, free=(CAPACITY - used) * 1024 * 1024
        )

    module.nvmlInit = lambda: None
    module.nvmlDeviceGetCount = lambda: cards
    module.nvmlDeviceGetHandleByIndex = _card_handle
    module.nvmlDeviceGetUUID = _uuid
    module.nvmlDeviceGetMemoryInfo = _mem
    return module


def _holder_process(state_path: Path, vram_dir: Path, cards: int, ready: Any, stop: Any) -> None:
    """Model server: one idle worker per card, unloads for 1.5 s when asked to."""
    sys.modules["pynvml"] = _file_backed_pynvml(vram_dir, cards)
    pool = ResourcePool(state_path)
    loaded: dict[Path, LeaseHandle] = {}
    for _ in range(cards):
        handle = pool.try_acquire(vram_mb_each=20000, num_gpus=1, reclaimable=True, label="idle")
        assert handle is not None
        vram = vram_dir / f"{handle.gpu_uuids[0].removeprefix('GPU-')}.20000"
        vram.touch()
        loaded[vram] = handle
    ready.set()
    while not stop.is_set():
        for vram, handle in list(loaded.items()):
            if handle.reclaim_requested:
                time.sleep(1.5)
                vram.unlink()
                handle.release()
                del loaded[vram]
        time.sleep(0.05)


def test_two_processes_evict_one_lease_for_one_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real poll loop, real clock, real 1 s NVML cache, holder in another process."""
    cards = 4
    vram_dir = tmp_path / "vram"
    vram_dir.mkdir()
    state_path = tmp_path / "state.json"
    pool = ResourcePool(state_path)
    pool.set_resources({gpu_vram_key(_uuid(i)): CAPACITY for i in range(cards)})

    ctx = multiprocessing.get_context("spawn")
    ready, stop = ctx.Event(), ctx.Event()
    holder = ctx.Process(target=_holder_process, args=(state_path, vram_dir, cards, ready, stop))
    holder.start()
    try:
        assert ready.wait(20)
        monkeypatch.setitem(sys.modules, "pynvml", _file_backed_pynvml(vram_dir, cards))
        nvml.reset_for_test()
        with pool.acquire(vram_mb_each=20784, num_gpus=1, poll_interval=0.1) as lease:
            assert lease.wait_sec is not None and lease.wait_sec < 8
            time.sleep(0.5)
            others = [ls for ls in pool.status().leases if ls.id != lease.id]
            assert len(others) == cards - 1
            assert not any(ls.reclaim_requested for ls in others)
            assert all(ls.pid == holder.pid for ls in others)
    finally:
        stop.set()
        holder.join(10)
        if holder.is_alive():
            holder.terminate()
        nvml.reset_for_test()
