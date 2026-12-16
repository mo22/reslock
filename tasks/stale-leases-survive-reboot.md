# Leases survive a reboot when their PID is reused by a thread

Found 2026-12-16 on kirk (isidore `reslock-reclaim-stuck`, event `isidore:fleet:7d10ade8...`), reslock 0.12.3.
**Status: released as v0.12.4 on 2026-12-16 (PyPI artifact verified on Linux). Not rolled out; kirk still runs 0.12.3.**

- `/var/lib/reslock/state.json` is persistent. After the 18:24:55 CET reboot it still held 9 leases (83348 MB) acquired
  09:46-16:12 UTC by the pre-boot aiserver, pid 13750.
- After the boot 13750 is a THREAD id (Tgid 11974, container `multirec`). `os.kill(tid, 0)` also succeeds (or raises
  PermissionError) for thread ids, so `is_pid_alive` (`src/reslock/cleanup.py`) says alive. A reclaim request can never be answered.
- Plain PID reuse has the same effect without a reboot.

SUPERSEDED by the result below. Proposed fix: store boot id (`/proc/sys/kernel/random/boot_id`) and process start time (`/proc/<pid>/stat` field 22) with the lease;
a lease with another boot id or start time is dead. On Linux also require Tgid == Pid in `/proc/<pid>/status`.
Old state entries without these fields: treat as dead if `acquired_at` is before boot time. Test with a real thread id.

## Result (2026-12-16)

Implemented without a schema change (schema stays 5), in `src/reslock/cleanup.py`:

1. `is_pid_alive`: on Linux an id whose `Tgid` differs from it is not a live process. Applies to owner, `host_pid`,
   child PIDs and queue entries.
2. A lease (`acquired_at`) or queue entry (`queued_at`) from more than 60 s before `btime` (`/proc/stat`) is dead,
   whatever runs under its PIDs.

Either check alone covers the kirk case: acquired 09:46-16:12 UTC, boot 17:24:55 UTC, 13750 a thread.
Without procfs (macOS, Windows) the behaviour is unchanged, so stale leases after a reboot remain possible there.

Tested in a Linux container (Python 3.10): full suite 200 passed, including a real thread id and a simulated earlier
boot; cleanup tests also with `--pid=host`; `reslock status` as another user (EPERM) against a live thread id:
0.12.3 keeps all stale leases, the fix keeps only the live one. No real reboot was tested.
Kirk's clock at this boot (read-only check): RTC in UTC, chrony logged no step, so the 60 s margin holds there.

Open:

- Rollout to kirk (aiserver, scriba images), needs Moritz's OK. State-compatible with 0.12.x, so no lockstep is needed;
  stale leases go as soon as one updated consumer touches the file.
- Moritz: PID reuse by another process within the same boot is NOT covered. It needs the start time on the lease,
  i.e. schema 6 (all consumers at once, plus isidore's `expect_schema_version: 5`). Recommendation: no bump for this
  alone, add it with the next bump that is due anyway (kirk's `pid_max` is 4194304, so reuse within a boot is rare).
