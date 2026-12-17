# A GPU waiter marks every idle lease on every short card, whatever it asks for

**Status (2026-12-17):** fixed in code as 0.12.5, pushed to main. **Not released (no tag, no PyPI) and not
deployed**; both need Moritz's OK.

## Finding

`_request_reclaim_to_resolve` (`src/reslock/pool.py`) adds candidates one by one and stops when
`_resolves_with(evicted)` is true. `_resolves_with` drops the evicted leases from the internal
accounting but passes the **unchanged** `nvml_free`, and placement uses `min(internal_free, nvml_free)`.
Idle model workers really hold their VRAM, so NVML free is the binding side, the test never becomes
true, and with NVML data present the loop then marks all candidates.

Measured with reslock 0.12.4 on a copy of kirk's live `state.json` + `nvidia-smi` free values
(2026-12-17, 11 idle reclaimable leases): asks of 10, 4 and 1 GPUs at 20784 MB each marked 11 of 11.
One card's worth of leases would have been enough for the last one.

Effect on kirk: each cold model load that has to wait unloads all idle workers of aiserver prod and
dev, including whisper (next dictation pays a ~4 s load).

## Suggested fix (SUPERSEDED by the result below)

In `_resolves_with`, credit the evicted leases' GPU reservations back to the NVML reading (capped at the
card's capacity). Keep the partial behaviour for a gap that stays open (external consumers). Open points:

- Leases under-declare (whisper: 3000 MB leased, ~4020 MB real), so the credit is an estimate; a short
  eviction must be topped up on the next poll tick, which already happens since the function runs per tick.
  But leases marked earlier and not yet gone must count as evicted there, or the next tick (1 s later)
  marks more while the first ones are still unloading.
- Candidates are walked by priority only; leases on different cards can be marked without completing any
  card. Choosing per card would evict fewer.

## Result (2026-12-17)

Diagnosis confirmed in the code. `_request_reclaim_to_resolve` in `src/reslock/pool.py` rewritten, schema stays 5.
How it works and why: `AGENTS.md`, bullet "A waiter marks about as many idle leases as it needs".

Replay of the same kirk data (driver free values and 11 idle leases, now a fixture in the tests), 20784 MB per card:

| Ask | Marked by 0.12.4 | Marked by 0.12.5 |
|---|---|---|
| 10 cards | 11 | 7 (the four small leases on cards 2, 4, 6, 7 fit beside it) |
| 4 cards | 11 | 1 (the idle 4-card LLM, lowest priority) |
| 1 card | 11 | 1 (same) |

Checked, all on the Mac with a simulated driver reading:

- `tests/test_reclaim_selection.py`: 14 tests, 13 fail on 0.12.4; the other pins behaviour kept on purpose. Includes
  many ticks while a holder unloads, a holder that never leaves, under-declared leases, an external process, two
  waiters, and a holder in a second real process.
- 1500 random hosts with one waiter (stuck, busy, under- and over-declared holders, external VRAM, stale readings):
  1232 could be served, all were, with both versions; leases marked 1915 before, 1134 after; longest wait 45 and 48 s.
- 0.12.4 and 0.12.5 as holder and waiter in separate processes on one state file, in both directions.

Not tested: a real GPU, the real aiserver and scriba unload paths, Linux, Windows.

Open:

1. Release 0.12.5, then roll out to kirk. No lockstep needed, but every waiter still on 0.12.4 keeps marking everything.
2. A request that cannot be served right now (busy or pinned leases, external process) still marks every idle lease on
   the short cards. Kept on purpose, see `AGENTS.md`; narrowing it needs a rule that does not starve a waiter behind
   leases that are busy in turn, and scriba's 30 s budget has to be looked at with it.
3. Two waiters at the same time count the same leaving lease, so the second one starts its own eviction only after the
   first is served. Costs the second one unload time, nobody starves.
4. Selection is minimal in the sense that no marked lease is superfluous, not the smallest possible number. Priority
   decides first: one low-priority lease over 4 cards goes before a single-card lease of higher priority.

## Linked items

(none)
