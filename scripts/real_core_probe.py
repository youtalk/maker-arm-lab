"""What kept a real-time thread from its core: read from outside, while it runs.

    python3 scripts/real_core_probe.py sample --pid 12345 --out /tmp/run/core.jsonl \\
        --watch 23456 --watch 34567 &
    python3 scripts/real_core_probe.py report --samples /tmp/run/core.jsonl \\
        --telemetry /tmp/run/arm.jsonl
    python3 scripts/real_core_probe.py report --samples /tmp/run/core.jsonl --at 09:42:15.03

The arm's daemon runs its 200 Hz loop in one thread with a real-time priority on a core of its
own. Its telemetry file says when a period came late, and not why. The kernel keeps, for every
thread, the time it spent on a core, the time it was ready and had to wait for one, and its page
faults; and for every core the counts of each interrupt and of each kind of deferred interrupt
work. ``sample`` writes these down every ``--period_s``, ``report`` lays them beside the late
periods.

``sample`` takes the daemon's ``--pid`` and finds its real-time thread (the one with the highest
real-time priority; ``--tid`` names another) and that thread's core (``--cpu`` names another). It
only reads ``/proc`` and ``/sys``: the thread's ``stat``, ``schedstat`` and ``status``, and
``softirqs`` and ``interrupts``. An interrupt that rose on the core is noted with its rise on
every core: a call that a driver makes on all cores shows on all of them, a wake-up of one thread
on one. With ``--watch PID`` it also reads the ``stat`` of each thread of that process (the
policy server, the perception worker, the client) and notes the ones whose last core is the
daemon's, with the time they ran, how often they got the core and how long they waited for it;
the core's own kernel threads (``ksoftirqd/5``, ``kworker/5:1H``, ``migration/5``) and the clock
governor's (``sugov:4``) are noted the same way. Of the core's clock it notes the frequency and the count of its changes
(``scaling_cur_freq`` and ``stats/total_trans`` of its cpufreq policy; never ``cpuinfo_cur_freq``,
which asks the core itself). Where the kernel has ``/proc/schedstat``, it notes the core's own
line too: the time that tasks of any kind had the core, and how often. That time less the
thread's own is what the core gave to others, watched or not (and, on a kernel that keeps
interrupt time apart from a task's, the interrupts that cut into the thread). The files of
threads stay open and are read again from their start, one call a reading. It takes itself off
the daemon's core as soon as it knows that core (start it under ``taskset`` to keep its start-up
off it too), sends no signal, changes no setting, and ends by itself: when the thread is gone,
after ``--seconds``, or on SIGINT or SIGTERM. ``--out`` is one file of JSON lines, a header and
one line a sample, and is never overwritten. Every sample carries what it cost (``cost_ms``) and
how late the sampler itself woke (``late_ms``).

``--cpu`` can name a core that is not the thread's: the one that takes a device's interrupts,
when what the thread waits for comes through that device (a motor's reply through a USB
adapter). The record then holds that core's interrupts, deferred work, kernel threads and clock
beside the thread's own counters, and the sampler keeps off both cores. ``report`` says so, and
counts all of that core's task time as given to others.

``report`` first prints what reached the core over the whole record: every interrupt and every
kind of deferred interrupt work that rose there, with its rate and its most in one sample, the
other threads seen there with their time, the time the core gave to others, and the clock's
changes. That names what shares the core, also in a record with no late period in it.

It then takes the events from ``--at`` (epoch seconds, ``HH:MM:SS.fff`` of the record's day in
local time, or an ISO date and time) and from ``--telemetry``, the daemon's own file, where an
event is a loop period over ``--late_ms``. With neither it takes the ``--top`` samples where the
thread waited longest. For the samples within ``--window_s`` of an event it prints what the
thread's counters did beside what they usually do in as long a time (the record's median rate),
and reads them, a time counting from ``--stands_out_ms`` over the usual:

- ``waited``: the thread was ready and kept off its core. Something the scheduler puts first had
  the core: the kernel's interrupt work, or a task of a higher class. The interrupt counts that
  rose in the same samples name the candidates.
- ``ran long``: its own time on the core was longer. The tick itself took longer: a slow call, a
  cold cache, a lower clock, or interrupt work on a kernel that charges it to the thread it
  interrupted (one with ``CONFIG_IRQ_TIME_ACCOUNTING`` does not).
- ``major faults``: its memory was not resident and came from the disk.
- ``no trace``: the thread's counters look as always. Then the wake-up itself came late
  (interrupts held off on the core, or its timer), or the thread slept in a call inside its tick
  (a reply that came late). The two cannot be told apart from outside.

It judges nothing but its own reading: PROBE_FAIL means that a file could not be read, that the
process has no such thread, or that a record holds fewer than two samples. Standard library
only, for the system's python3. Prints PROBE_OK or PROBE_FAIL with a JSON summary on every exit
path and exits through os._exit.
"""

from __future__ import annotations

import argparse
import datetime
import itertools
import json
import math
import os
import signal
import statistics
import time
import traceback
from pathlib import Path

POLICIES = {0: "OTHER", 1: "FIFO", 2: "RR", 3: "BATCH", 5: "IDLE", 6: "DEADLINE"}
REAL_TIME = (1, 2)
KEPT_OPEN = 800
"""Files of threads kept open at most; past it a file is opened for each reading."""
KTHREADD = 2
"""The parent of every kernel thread."""
RESCAN_S = 5.0
"""The core's kernel threads are listed anew this often: workers come and go."""
SHOWN = 6
"""Rows of each list under an event."""
LISTED = 12
"""Other threads listed for the whole record; the rest is summed."""


class TokenArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        print("PROBE_FAIL " + json.dumps({"reason": f"usage: {message}"}), flush=True)
        os._exit(2)


def read(path) -> str | None:
    """The file's text, or None when it is gone or empty: threads end between two readings."""
    try:
        with open(path) as f:
            return f.read() or None
    except OSError:
        return None


def parse_stat(text: str | None) -> dict | None:
    """What this script reads of a ``stat`` line. The name is between the first "(" and the last
    ")", and may hold both characters itself."""
    if not text or "(" not in text or ")" not in text:
        return None
    rest = text[text.rindex(")") + 2 :].split()  # rest[0] is field 3, the state
    if len(rest) < 39:
        return None
    return {
        "name": text[text.index("(") + 1 : text.rindex(")")],
        "parent": int(rest[1]),  # field 4
        "minflt": int(rest[7]),  # field 10
        "majflt": int(rest[9]),  # field 12
        "core": int(rest[36]),  # field 39: the core it last ran on
        "rt_priority": int(rest[37]),  # field 40
        "policy": int(rest[38]),  # field 41
    }


class Files:
    """The small files of threads, read many times over. With ``keep_open`` a file stays open
    and is read again from its start, one call a reading in place of three: procfs writes a
    file's text anew at each such reading. A file whose thread is gone reads as None and is
    closed. A tree of regular files (a test's) must not be kept open: a file replaced there
    would go on reading as its old text."""

    def __init__(self, keep_open: bool):
        self.keep_open, self.fds = keep_open, {}

    def read(self, path) -> str | None:
        if not self.keep_open:
            return read(path)
        key = str(path)
        fd = self.fds.get(key)
        kept = fd is not None
        try:
            if not kept:
                fd = os.open(key, os.O_RDONLY)
                if len(self.fds) < KEPT_OPEN:
                    self.fds[key] = fd
                    kept = True
            try:
                return os.pread(fd, 4096, 0).decode(errors="replace") or None
            finally:
                if not kept:
                    os.close(fd)
        except OSError:
            self.forget(path)
            return None

    def forget(self, path) -> None:
        fd = self.fds.pop(str(path), None)
        if fd is not None:
            os.close(fd)


def last_core(text: str | None) -> int | None:
    """The core a thread last ran on, from its ``stat`` line: all that a look at the many
    threads of the watched processes needs of most of them."""
    try:
        return int(text[text.rindex(")") + 2 :].split(None, 37)[36])
    except (AttributeError, ValueError, IndexError):
        return None


def counters(task: Path, files: Files) -> dict | None:
    """One thread's counters, or None once the thread is gone. ``run_ns`` is its time on a core,
    ``wait_ns`` its time ready and waiting for one, ``slices`` how often it got one."""
    stat, sched = parse_stat(files.read(task / "stat")), files.read(task / "schedstat")
    if stat is None or sched is None:
        return None
    run_ns, wait_ns, slices = (int(x) for x in sched.split()[:3])
    out = {"run_ns": run_ns, "wait_ns": wait_ns, "slices": slices, "core": stat["core"]}
    out.update(minflt=stat["minflt"], majflt=stat["majflt"])
    for line in (files.read(task / "status") or "").splitlines():
        if line.startswith("voluntary_ctxt_switches:"):
            out["vol"] = int(line.split()[1])
        elif line.startswith("nonvoluntary_ctxt_switches:"):
            out["invol"] = int(line.split()[1])
    return out


def tasks(proc: Path, pid: int) -> list[Path]:
    home = proc / str(pid) / "task"
    try:
        return [home / name for name in sorted(os.listdir(home), key=int)]
    except (OSError, ValueError):
        return []


def rt_thread(proc: Path, pid: int) -> int:
    """The thread of the process with the highest real-time priority."""
    best = None
    for task in tasks(proc, pid):
        stat = parse_stat(read(task / "stat"))
        if stat is None or stat["policy"] not in REAL_TIME:
            continue
        if best is None or stat["rt_priority"] > best[0]:
            best = (stat["rt_priority"], int(task.name))
    if best is None:
        raise ValueError(f"process {pid} has no real-time thread: name one with --tid")
    return best[1]


def core_table(text: str | None) -> tuple[list[int], dict]:
    """``/proc/interrupts`` or ``/proc/softirqs``: the cores of the columns, as the header names
    them, and each row's counts on those cores by the row's name (its label and, for an
    interrupt, what it is). Rows with fewer counts than cores (ERR, MIS) are left out."""
    lines = (text or "").splitlines()
    if not lines:
        raise ValueError("no interrupt counts to read")
    header = lines[0].split()
    rows = {}
    for line in lines[1:]:
        label, colon, rest = line.partition(":")
        fields = rest.split()
        if not colon or len(fields) < len(header):
            continue
        if not all(x.isdigit() for x in fields[: len(header)]):
            continue
        counts = [int(x) for x in fields[: len(header)]]
        rows[" ".join([label.strip(), *fields[len(header) :]])] = counts
    return [int(x[3:]) for x in header], rows


def column_of(cores: list[int], cpu: int) -> int:
    if cpu not in cores:
        raise ValueError(f"no column of CPU{cpu}: the core is not online")
    return cores.index(cpu)


def core_column(text: str | None, cpu: int) -> dict:
    """One core's counts of such a file, by the row's name."""
    cores, rows = core_table(text)
    column = column_of(cores, cpu)
    return {name: counts[column] for name, counts in rows.items()}


def risen(before: dict, after: dict) -> dict:
    return {k: n - before.get(k, 0) for k, n in after.items() if n != before.get(k, 0)}


def risen_on(before: dict, after: dict, column: int) -> tuple[dict, dict]:
    """The rows of an interrupt table that rose on one column since ``before``: their rise
    there, and their rise on every column."""
    here, everywhere = {}, {}
    for name, counts in after.items():
        was = before.get(name) or [0] * len(counts)
        if len(was) == len(counts) and counts[column] != was[column]:
            here[name] = counts[column] - was[column]
            everywhere[name] = [n - w for n, w in zip(counts, was, strict=True)]
    return here, everywhere


def core_sched(text: str | None, cpu: int) -> dict:
    """One core's line of ``/proc/schedstat``: the time tasks had the core (``core_run_ns``),
    the time they were ready and waited for it (``core_wait_ns``), and how often one got it
    (``core_slices``). The idle task is in none of them. {} where the kernel has no such file
    or the line is not laid out as since the file's version 15."""
    for line in (text or "").splitlines():
        if line.startswith(f"cpu{cpu} "):
            fields = line.split()
            if len(fields) >= 10 and all(x.isdigit() for x in fields[7:10]):
                run_ns, wait_ns, slices = (int(x) for x in fields[7:10])
                return {"core_run_ns": run_ns, "core_wait_ns": wait_ns, "core_slices": slices}
    return {}


def clock_of(sys_root: Path, cpu: int) -> tuple[Path | None, dict | None]:
    """The cpufreq policy of a core: its folder, and its driver, its governor and the cores
    that share its clock. (None, None) where the core has none."""
    policy = sys_root / "devices" / "system" / "cpu" / f"cpu{cpu}" / "cpufreq"
    driver = read(policy / "scaling_driver")
    if driver is None:
        return None, None
    facts = {"driver": driver.strip()}
    facts["governor"] = (read(policy / "scaling_governor") or "").strip()
    facts["cpus"] = (read(policy / "related_cpus") or "").strip()
    return policy, facts


def clock_now(policy: Path | None) -> dict:
    """The clock's frequency and the count of its changes so far, where the policy shows them."""
    out = {}
    if policy is not None:
        for key, name in (("khz", "scaling_cur_freq"), ("trans", "stats/total_trans")):
            text = (read(policy / name) or "").strip()
            if text.isdigit():
                out[key] = int(text)
    return out


def of_core(name: str, cpu: int) -> bool:
    """True for a kernel thread that is one core's by its name: ``ksoftirqd/5``,
    ``kworker/5:1H-kblockd``. ``kworker/u28:3`` and ``irq/5-name`` are no core's. True also for
    the clock governor's threads (``sugov:4``): they run in a class above the real-time ones,
    on the cores of their clock, and a look keeps only the threads whose last core is ours."""
    _, slash, tail = name.rpartition("/")
    if name.startswith("sugov:"):
        return True
    return bool(slash) and (tail == str(cpu) or tail.startswith(f"{cpu}:"))


def core_kthreads(proc: Path, cpu: int) -> list[int]:
    out = []
    for entry in os.scandir(proc):
        if entry.name.isdigit():
            stat = parse_stat(read(os.path.join(entry.path, "stat")))
            if stat and stat["parent"] == KTHREADD and of_core(stat["name"], cpu):
                out.append(int(entry.name))
    return sorted(out)


class Others:
    """The threads beside the probed one that run on its core: those of the watched processes
    and the core's kernel threads. A look lists each that ran there since the look before, as
    [pid, tid, name, ms, turns, waited ms]: the time it ran, how often it got the core, and the
    time it was ready and waited for it. The three are None at the first sight of a thread on
    the core."""

    def __init__(self, proc: Path, watch: list[int], cpu: int, skip: int, files: Files):
        self.proc, self.watch, self.cpu, self.skip, self.files = proc, watch, cpu, skip, files
        self.kthreads: list[int] = []
        self.ran: dict = {}
        self.seen: dict = {}

    def rescan(self) -> None:
        self.kthreads = core_kthreads(self.proc, self.cpu)

    def look(self) -> list:
        rows: list = []
        for pid in self.watch:
            home = f"{self.proc}/{pid}/task"
            try:
                now = os.listdir(home)
            except OSError:
                now = []
            for name in self.seen.get(pid, set()).difference(now):
                self.files.forget(f"{home}/{name}/stat")  # the thread has ended
                self.files.forget(f"{home}/{name}/schedstat")
            self.seen[pid] = set(now)
            for name in sorted(now, key=int):
                self._one(rows, pid, int(name), f"{home}/{name}")
        for pid in self.kthreads:
            self._one(rows, pid, pid, f"{self.proc}/{pid}")
        return rows

    def _one(self, rows: list, pid: int, tid: int, where: str) -> None:
        # Paths are plain strings here: this runs for every thread of every watched process.
        stat = self.files.read(where + "/stat") if tid != self.skip else None
        sched = self.files.read(where + "/schedstat") if last_core(stat) == self.cpu else None
        if sched is None:
            self.ran.pop(tid, None)  # elsewhere, or gone: its time there is not this core's
            return
        run_ns, wait_ns, turns = (int(x) for x in sched.split()[:3])
        before = self.ran.get(tid)
        self.ran[tid] = (run_ns, turns, wait_ns)
        if before is None:
            rows.append([pid, tid, parse_stat(stat)["name"], None, None, None])
        elif run_ns > before[0]:
            ms = round((run_ns - before[0]) * 1e-6, 3)
            waited = round((wait_ns - before[2]) * 1e-6, 3)
            rows.append([pid, tid, parse_stat(stat)["name"], ms, turns - before[1], waited])


def leave_core(*cpus: int) -> list[int]:
    """Takes this process off the cores, and says where it may run."""
    allowed = os.sched_getaffinity(0)
    rest = allowed - set(cpus)
    if not rest:
        named = ", ".join(f"CPU{cpu}" for cpu in sorted(set(cpus)))
        raise ValueError(f"this process may run on {named} only: start it on another core")
    if rest != allowed:
        os.sched_setaffinity(0, rest)
    return sorted(rest)


def sample(args) -> dict:
    proc, out = Path(args.proc), Path(args.out).expanduser()
    if not (proc / str(args.pid)).is_dir():
        raise ValueError(f"no process {args.pid}")
    tid = args.tid if args.tid is not None else rt_thread(proc, args.pid)
    task = proc / str(args.pid) / "task" / str(tid)
    stat = parse_stat(read(task / "stat"))
    if stat is None:
        raise ValueError(f"process {args.pid} has no thread {tid}")
    cpu = args.cpu if args.cpu is not None else stat["core"]
    sampler_cpus = leave_core(cpu, stat["core"])  # the watched core, and the thread's own
    files = Files(keep_open=proc.resolve() == Path("/proc"))
    if counters(task, files) is None:
        raise ValueError(f"no schedstat of thread {tid}: this kernel keeps no such statistics")
    softirq = core_column(read(proc / "softirqs"), cpu)
    cores, irq = core_table(read(proc / "interrupts"))
    column = column_of(cores, cpu)
    policy, clock_facts = clock_of(Path(args.sys), cpu)
    others = Others(proc, args.watch, cpu, skip=tid, files=files)
    header = {
        "k": "header",
        "version": 4,
        "pid": args.pid,
        "tid": tid,
        "name": stat["name"],
        "policy": POLICIES.get(stat["policy"], str(stat["policy"])),
        "rt_priority": stat["rt_priority"],
        "cpu": cpu,
        "cpus": cores,
        "clock": clock_facts,
        "period_s": args.period_s,
        "watch": args.watch,
        "sampler_cpus": sampler_cpus,
        "t": time.time(),
    }
    ended: list = []
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, lambda n, _frame: ended.append(signal.Signals(n).name))
    out.parent.mkdir(parents=True, exist_ok=True)
    samples = 0
    with open(out, "x", buffering=1) as f:  # a line a sample, written as it is taken
        f.write(json.dumps(header) + "\n")
        start = due = time.monotonic()
        scanned = -math.inf
        while not ended:
            now = time.monotonic()
            if now < due:
                time.sleep(due - now)
                continue
            if now - scanned >= RESCAN_S:
                others.rescan()
                scanned = now = time.monotonic()
            row = counters(task, files)
            stamp = time.time()
            if row is None:
                ended.append("thread gone")
                break
            soft_now = core_column(read(proc / "softirqs"), cpu)
            irq_now = core_table(read(proc / "interrupts"))[1]
            here, everywhere = risen_on(irq, irq_now, column)
            row.update(softirq=risen(softirq, soft_now), irq=here, irq_cores=everywhere)
            row.update(clock_now(policy))
            row.update(core_sched(read(proc / "schedstat"), cpu))
            row["others"] = others.look()
            softirq, irq = soft_now, irq_now
            done = time.monotonic()
            times = {"k": "s", "t": round(stamp, 6), "late_ms": round((now - due) * 1e3, 3)}
            f.write(json.dumps({**times, "cost_ms": round((done - now) * 1e3, 3), **row}) + "\n")
            samples += 1
            due = max(due + args.period_s, done)  # a missed sample is dropped, not made up for
            if args.seconds is not None and done - start >= args.seconds:
                ended.append("seconds")
    return {
        "passed": samples >= 2,
        "out": str(out),
        "samples": samples,
        "seconds": round(time.monotonic() - start, 1),
        "ended": ended[0],
        "pid": args.pid,
        "tid": tid,
        "cpu": cpu,
    }


def load_samples(path: Path) -> tuple[dict, list[dict]]:
    """The header and the samples of a record. A last line that the sampler's end cut is
    dropped; any other bad line raises ValueError with its number."""
    header, rows = None, []
    lines = path.read_text().splitlines()
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as err:
            if number == len(lines):
                break
            raise ValueError(f"{path}: line {number} is not JSON ({err})") from err
        if row.get("k") == "header":
            header = row
        elif row.get("k") == "s":
            rows.append(row)
    if header is None:
        raise ValueError(f"{path}: no header line")
    if len(rows) < 2:
        raise ValueError(f"{path}: fewer than two samples")
    return header, rows


def intervals(rows: list[dict], cpu: int | None = None) -> list[dict]:
    """What happened between each sample and the one before. ``cpu`` is the core the record
    watches (None: the thread's own): only there is the thread's time part of the core's."""
    out = []
    for a, b in itertools.pairwise(rows):
        step = {"t0": a["t"], "t1": b["t"], "s": max(b["t"] - a["t"], 1e-6), "core": b["core"]}
        step["wait_ms"] = (b["wait_ns"] - a["wait_ns"]) * 1e-6
        step["run_ms"] = (b["run_ns"] - a["run_ns"]) * 1e-6
        for key in ("slices", "minflt", "majflt", "vol", "invol"):
            step[key] = b.get(key, 0) - a.get(key, 0)
        step.update(softirq=b.get("softirq", {}), irq=b.get("irq", {}), others=b.get("others", []))
        step["irq_cores"] = b.get("irq_cores", {})
        step["trans"] = b["trans"] - a["trans"] if "trans" in a and "trans" in b else None
        step["khz"] = b.get("khz")
        step["beside_ms"] = step["beside_turns"] = None
        if "core_run_ns" in a and "core_run_ns" in b:
            own = cpu is None or b["core"] == cpu
            step["beside_ms"] = (b["core_run_ns"] - a["core_run_ns"]) * 1e-6
            step["beside_turns"] = b["core_slices"] - a["core_slices"]
            if own:
                step["beside_ms"] -= step["run_ms"]
                step["beside_turns"] -= step["slices"]
        out.append(step)
    return out


def quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))]


def parse_at(text: str, day: float) -> float:
    """An event's time as epoch seconds: epoch seconds, ``HH:MM:SS.fff`` in local time on the
    day of ``day``, or an ISO date and time."""
    try:
        return float(text)
    except ValueError:
        pass
    parts = text.split(":")
    if len(parts) == 3 and "-" not in text and "T" not in text:
        date = time.localtime(day)
        midnight = time.mktime((date.tm_year, date.tm_mon, date.tm_mday, 0, 0, 0, 0, 0, -1))
        return midnight + 3600 * int(parts[0]) + 60 * int(parts[1]) + float(parts[2])
    return datetime.datetime.fromisoformat(text).timestamp()


def late_periods(path: Path, late_ms: float) -> tuple[list[tuple[float, float]], int]:
    """The loop periods over ``late_ms`` in the daemon's telemetry file, each as (epoch seconds
    of the tick that came late, the period in ms), and the number of loop rows. A period is the
    time between two rows of neighbouring ticks: across dropped rows there is none. The loop's
    clock becomes wall time by the smallest difference over the file's drain lines, each of
    which is written just after its last row."""
    loop, offsets = [], []
    with open(path) as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # the line that the daemon's exit cut
            if row.get("k") == "l":
                loop.append((row["tick"], row["t"]))
            elif row.get("k") == "d" and row.get("t") is not None:
                offsets.append(row["unix_ns"] * 1e-9 - row["t"])
    if not offsets:
        raise ValueError(f"{path}: no drain line carries a clock pair")
    late = []
    for (tick0, t0), (tick1, t1) in itertools.pairwise(loop):
        if tick1 == tick0 + 1 and (t1 - t0) * 1e3 > late_ms:
            late.append((min(offsets) + t1, (t1 - t0) * 1e3))
    return late, len(loop)


class Usual:
    """What a counter usually does in a second: the median over the record's samples of its
    rise by the sample's length. Kept per counter, since many events ask for the same ones."""

    def __init__(self, every: list[dict]):
        self.every, self.rates = every, {}

    def rate(self, key: str, name: str | None = None) -> float:
        if (key, name) not in self.rates:
            values = ((s[key] or 0) if name is None else s[key].get(name, 0) for s in self.every)
            self.rates[key, name] = statistics.median(
                value / s["s"] for value, s in zip(values, self.every)
            )
        return self.rates[key, name]


def elsewhere(steps: list[dict], name: str, header: dict) -> dict | None:
    """How one interrupt rose on the other cores over ``steps``: the median over those cores,
    and the most with its core. On all cores alike it is a call made on every core, on ours
    alone it follows something on our core. None where the record does not hold it."""
    cores, totals = header.get("cpus") or [], None
    for step in steps:
        rise = step["irq_cores"].get(name)
        if rise is not None and len(rise) == len(cores):
            totals = rise if totals is None else [a + b for a, b in zip(totals, rise, strict=True)]
    rest = [(n, core) for n, core in zip(totals or [], cores) if core != header["cpu"]]
    if not rest:
        return None
    most, core = max(rest)
    return {"median": statistics.median(n for n, _ in rest), "most": most, "cpu": core}


def risen_most(steps: list[dict], usual: Usual, key: str, header: dict) -> list[dict]:
    """The counts of ``key`` (softirq or irq) over ``steps``, beside the usual count of as long
    a time, those first that rose most over it. An interrupt also says how it rose elsewhere."""
    rows, seconds = [], sum(step["s"] for step in steps)
    for name in {name for step in steps for name in step[key]}:
        count = sum(step[key].get(name, 0) for step in steps)
        row = {"name": name, "count": count, "usual": round(usual.rate(key, name) * seconds)}
        if key == "irq":
            row["elsewhere"] = elsewhere(steps, name, header)
        rows.append(row)
    return sorted(rows, key=lambda row: (row["usual"] - row["count"], row["name"]))[:SHOWN]


def ran_there(steps: list[dict], limit: int | None = SHOWN) -> list[dict]:
    """The other threads seen on the core over ``steps``, with the time they ran there, how
    often they got the core, and how long they waited for it (in all, and at most in one
    sample). All are None for a thread only just seen there, and the wait in a record of an
    earlier sampler."""
    rows: dict = {}
    for step in steps:
        for pid, tid, name, ms, *more in step["others"]:
            blank = {"pid": pid, "tid": tid, "name": name, "ms": None, "turns": None}
            row = rows.setdefault(tid, {**blank, "waited_ms": None, "waited_most_ms": None})
            if ms is not None:
                row["ms"] = round((row["ms"] or 0.0) + ms, 3)
            if more and more[0] is not None:
                row["turns"] = (row["turns"] or 0) + more[0]
            if len(more) > 1 and more[1] is not None:
                row["waited_ms"] = round((row["waited_ms"] or 0.0) + more[1], 3)
                row["waited_most_ms"] = max(row["waited_most_ms"] or 0.0, more[1])
    return sorted(rows.values(), key=lambda row: (-(row["ms"] or 0.0), row["tid"]))[:limit]


def clock_there(steps: list[dict], usual: Usual) -> dict | None:
    """The core's clock over ``steps``: how often it changed, beside the usual of as long a
    time, and the lowest and highest frequency seen. None where the record holds neither."""
    changes = [s["trans"] for s in steps if s["trans"] is not None]
    khz = [s["khz"] for s in steps if s["khz"] is not None]
    if not changes and not khz:
        return None
    out = {"changes": None, "usual": None, "khz": [min(khz), max(khz)] if khz else None}
    if changes:
        seconds = sum(s["s"] for s in steps)
        out.update(changes=sum(changes), usual=round(usual.rate("trans") * seconds))
    return out


def beside_there(steps: list[dict], usual: Usual) -> dict | None:
    """The time the core gave to others over ``steps``, beside the usual of as long a time, and
    their turns. None where the record does not hold the core's own counts."""
    held = [s for s in steps if s["beside_ms"] is not None]
    if not held:
        return None
    seconds = sum(s["s"] for s in held)
    return {
        "ms": round(sum(s["beside_ms"] for s in held), 3),
        "usual_ms": round(usual.rate("beside_ms") * seconds, 3),
        "turns": sum(s["beside_turns"] for s in held),
    }


def whole(every: list[dict], header: dict) -> dict:
    """What reached the core over the whole record: each interrupt and each kind of deferred
    interrupt work that rose there (its count, its most in one sample, and for an interrupt its
    rise on the other cores in the same samples), every other thread seen there, the time the
    core gave to others with its longest sample, and the clock."""
    out: dict = {"seconds": sum(s["s"] for s in every)}
    out["run_ms"] = sum(s["run_ms"] for s in every)
    out["wait_ms"] = sum(s["wait_ms"] for s in every)
    held = [s for s in every if s["beside_ms"] is not None]
    out["beside"] = None
    if held:
        most = max(held, key=lambda s: s["beside_ms"])
        out["beside"] = {
            "ms": round(sum(s["beside_ms"] for s in held), 3),
            "turns": sum(s["beside_turns"] for s in held),
            "most_ms": round(most["beside_ms"], 3),
            "at": most["t1"],
        }
    for key in ("irq", "softirq"):
        rows = []
        for name in {name for s in every for name in s[key]}:
            counts = [s[key].get(name, 0) for s in every]
            row = {"name": name, "count": sum(counts), "most": max(counts)}
            if key == "irq":
                row["elsewhere"] = elsewhere(every, name, header)
            rows.append(row)
        out[key] = sorted(rows, key=lambda row: (-row["count"], row["name"]))
    out["others"] = ran_there(every, limit=None)
    changes = [s["trans"] for s in every if s["trans"] is not None]
    khz = sorted(s["khz"] for s in every if s["khz"] is not None)
    out["clock"] = None
    if changes or khz:
        out["clock"] = {
            "changes": sum(changes) if changes else None,
            "khz": [khz[0], khz[len(khz) // 2], khz[-1]] if khz else None,
        }
    return out


def read_event(
    usual: Usual, at: float, window_s: float, stands_out_ms: float, header: dict
) -> dict | None:
    """What the samples within ``window_s`` of ``at`` show, or None when the record does not
    reach that time."""
    every = usual.every
    steps = [s for s in every if s["t1"] > at - window_s and s["t0"] < at + window_s]
    if not steps or not every[0]["t0"] <= at <= every[-1]["t1"]:
        return None
    seconds = sum(s["s"] for s in steps)
    out = {"samples": len(steps), "cores": sorted({s["core"] for s in steps})}
    for key in ("wait_ms", "run_ms"):
        out[key] = round(sum(s[key] for s in steps), 3)
        out[key.replace("_ms", "_extra_ms")] = round(out[key] - usual.rate(key) * seconds, 3)
    for key in ("slices", "minflt", "majflt", "vol", "invol"):
        out[key] = sum(s[key] for s in steps)
    out["beside"] = beside_there(steps, usual)
    out["softirq"] = risen_most(steps, usual, "softirq", header)
    out["irq"] = risen_most(steps, usual, "irq", header)
    out["others"] = ran_there(steps)
    out["clock"] = clock_there(steps, usual)
    reading = []
    if out["wait_extra_ms"] >= stands_out_ms:
        reading.append("waited")
    if out["run_extra_ms"] >= stands_out_ms:
        reading.append("ran long")
    if out["majflt"]:
        reading.append("major faults")
    out["reading"] = reading or ["no trace"]
    return out


def clock(t: float) -> str:
    """Local time of day, to the millisecond."""
    ms = round(t * 1e3)
    return time.strftime("%H:%M:%S", time.localtime(ms // 1000)) + f".{ms % 1000:03d}"


def counted(row: dict) -> str:
    """One softirq or interrupt of an event, as the report prints it."""
    text = f"{row['name']} {row['count']} (usual {row['usual']}"
    rest = row.get("elsewhere")
    if rest:
        text += (
            f"; other cores {rest['median']:g} at the median, {rest['most']} on CPU{rest['cpu']}"
        )
    return text + ")"


def ran(row: dict) -> str:
    """One other thread of an event, as the report prints it."""
    text = f"{row['name']} [{row['pid']}/{row['tid']}]"
    if row["ms"] is None:
        return text + " first seen there"
    text += f" {row['ms']:g} ms" + ("" if row["turns"] is None else f" in {row['turns']} turns")
    if row.get("waited_ms"):
        text += f", waited {row['waited_ms']:g} ms ({row['waited_most_ms']:g} at most in a sample)"
    return text


def show(label: str, event: dict, cpu: int, own: bool = True) -> None:
    print(f"{label}: {', '.join(event['reading'])}  (samples: {event['samples']})")
    print(
        f"  waited {event['wait_ms']:.3f} ms ({event['wait_extra_ms']:+.3f} beside usual), "
        f"ran {event['run_ms']:.3f} ms ({event['run_extra_ms']:+.3f}), "
        f"faults {event['minflt']} minor {event['majflt']} major, "
        f"switches {event['vol']} by itself {event['invol']} forced, cores {event['cores']}"
    )
    beside = event.get("beside")
    if beside:
        start = f"  beside it, CPU{cpu} gave others" if own else f"  meanwhile CPU{cpu} gave tasks"
        print(
            f"{start} {beside['ms']:.3f} ms "
            f"(usual {beside['usual_ms']:.3f}) in {beside['turns']} turns"
        )
    for key, title in (("softirq", "deferred interrupt work"), ("irq", "interrupts")):
        rows = "; ".join(counted(r) for r in event[key])
        print(f"  {title} on CPU{cpu}: {rows or 'none'}")
    print(f"  ran on CPU{cpu}: {'; '.join(ran(r) for r in event['others']) or 'none seen'}")
    beat = event["clock"]
    if beat:
        changes = (
            "" if beat["changes"] is None else f"{beat['changes']} changes (usual {beat['usual']})"
        )
        span = (
            ""
            if beat["khz"] is None
            else f"{beat['khz'][0] // 1000} to {beat['khz'][1] // 1000} MHz"
        )
        print(f"  the core's clock: {', '.join(x for x in (changes, span) if x)}")


def show_whole(all_of_it: dict, cpu: int, own: bool = True) -> None:
    seconds = all_of_it["seconds"]
    print(f"over the record, on CPU{cpu}:")
    print(
        f"  the thread{'' if own else ', on its own core,'} ran {all_of_it['run_ms']:.1f} ms "
        f"({all_of_it['run_ms'] / seconds / 10:.2f} % of the time) "
        f"and waited {all_of_it['wait_ms']:.3f} ms"
    )
    beside = all_of_it["beside"]
    if beside:
        start = "  beside it, the core gave others" if own else "  the core gave tasks"
        print(
            f"{start} {beside['ms']:.1f} ms in {beside['turns']} turns, "
            f"at most {beside['most_ms']:.3f} ms in a sample (at {clock(beside['at'])})"
        )
        named = sum(row["ms"] or 0.0 for row in all_of_it["others"])
        print(f"  of that, the threads named below had {named:.1f} ms")
    else:
        print("  the core's own task time is not in this record (no /proc/schedstat, or an")
        print("  earlier sampler): time given to a thread that is not watched does not show")
    for key, title in (("irq", "interrupts"), ("softirq", "deferred interrupt work")):
        print(f"  {title}:" + ("" if all_of_it[key] else " none"))
        for row in all_of_it[key]:
            text = (
                f"    {row['name']}: {row['count']} ({row['count'] / seconds:.1f} a second), "
                f"at most {row['most']} in a sample"
            )
            rest = row.get("elsewhere")
            if rest:
                text += (
                    f"; other cores then {rest['median']:g} at the median, "
                    f"{rest['most']} on CPU{rest['cpu']}"
                )
            print(text)
    others = all_of_it["others"]
    print("  ran there:" + ("" if others else " none seen"))
    for row in others[:LISTED]:
        print(f"    {ran(row)}")
    if len(others) > LISTED:
        rest = sum(row["ms"] or 0.0 for row in others[LISTED:])
        print(f"    and {len(others) - LISTED} more, {rest:g} ms together")
    beat = all_of_it["clock"]
    if beat:
        parts = []
        if beat["changes"] is not None:
            parts.append(f"{beat['changes']} changes ({beat['changes'] / seconds:.1f} a second)")
        if beat["khz"]:
            low, middle, high = (x // 1000 for x in beat["khz"])
            parts.append(f"{low} to {high} MHz, {middle} at the median")
        print(f"  its clock: {', '.join(parts)}")


def report(args) -> dict:
    header, rows = load_samples(Path(args.samples).expanduser())
    home = statistics.mode(r["core"] for r in rows)  # the thread's own core
    own = home == header["cpu"]
    every = intervals(rows, header["cpu"])
    usual = Usual(every)
    events = [(f"at {text}", parse_at(text, rows[0]["t"])) for text in args.at]
    summary = {"samples": len(rows), "seconds": round(rows[-1]["t"] - rows[0]["t"], 1)}
    if args.telemetry:
        late, ticks = late_periods(Path(args.telemetry).expanduser(), args.late_ms)
        events += [(f"period of {ms:.2f} ms at {clock(t)}", t) for t, ms in late]
        summary.update(late_periods=len(late), loop_rows=ticks)
    window_s = args.window_s
    if not events:
        longest = sorted((s for s in every if s["wait_ms"] > 0), key=lambda s: -s["wait_ms"])
        longest = longest[: args.top]
        events = [(f"longest wait, at {clock(s['t1'])}", (s["t0"] + s["t1"]) / 2) for s in longest]
        window_s = 0.0
    waits, runs = [s["wait_ms"] for s in every], [s["run_ms"] for s in every]
    print(
        f"{header['name']} [{header['pid']}/{header['tid']}] {header['policy']} "
        f"{header['rt_priority']} on CPU{home}: {len(rows)} samples over "
        f"{summary['seconds']} s from {clock(rows[0]['t'])}"
    )
    if not own:
        print(
            f"  the record watches CPU{header['cpu']}, not the thread's core: the interrupts, "
            f"the deferred work, the other threads and the clock below are CPU{header['cpu']}'s"
        )
    for title, values in (("waited", waits), ("ran", runs)):
        print(
            f"  in a sample it {title} {statistics.median(values):.3f} ms at the median, "
            f"{quantile(values, 0.99):.3f} at p99, {max(values):.3f} at most"
        )
    print(
        f"  the sampler: {statistics.median(r['cost_ms'] for r in rows):.2f} ms a sample, "
        f"woke {max(r['late_ms'] for r in rows):.2f} ms late at most, "
        f"faults of the thread {sum(s['minflt'] for s in every)} minor "
        f"{sum(s['majflt'] for s in every)} major"
    )
    beat = header.get("clock")
    if beat:
        print(f"  its clock: CPUs {beat['cpus']}, {beat['driver']}, {beat['governor']}")
    if not any(runs):
        print("  the thread never ran in this record")
    elif not any(waits):
        print("  it never waited for its core (or this kernel does not count the wait)")
    all_of_it = whole(every, header)
    show_whole(all_of_it, header["cpu"], own)
    if all_of_it["beside"]:
        summary.update(
            beside_ms=all_of_it["beside"]["ms"], beside_most_ms=all_of_it["beside"]["most_ms"]
        )
    readings: dict = {}
    covered = 0
    for label, at in events:
        event = read_event(usual, at, window_s, args.stands_out_ms, header)
        if event is None:
            print(f"{label}: outside the record")
            continue
        covered += 1
        show(label, event, header["cpu"], own)
        for name in event["reading"]:
            readings[name] = readings.get(name, 0) + 1
    summary.update(passed=True, events=len(events), covered=covered, readings=readings)
    summary.update(cpu=header["cpu"], thread_cpu=home)
    summary.update(wait_p99_ms=round(quantile(waits, 0.99), 3), wait_max_ms=round(max(waits), 3))
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = TokenArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("sample")
    sub.add_argument("--pid", type=int, required=True, help="the daemon's process")
    sub.add_argument("--tid", type=int, help="the thread (default: its real-time thread)")
    sub.add_argument("--cpu", type=int, help="the core (default: the thread's)")
    sub.add_argument("--watch", type=int, action="append", default=[], metavar="PID")
    sub.add_argument("--period_s", type=float, default=0.1)
    sub.add_argument("--seconds", type=float, help="end after this long (default: with the thread)")
    sub.add_argument("--out", required=True, help="the record, JSON lines; never overwritten")
    sub.add_argument("--proc", default="/proc")
    sub.add_argument("--sys", default="/sys")
    sub = commands.add_parser("report")
    sub.add_argument("--samples", required=True, help="a record of `sample`")
    sub.add_argument("--at", action="append", default=[], metavar="TIME")
    sub.add_argument("--telemetry", help="the daemon's telemetry file: its late periods")
    sub.add_argument("--late_ms", type=float, default=5.5)
    sub.add_argument("--window_s", type=float, default=0.15)
    sub.add_argument("--stands_out_ms", type=float, default=0.5)
    sub.add_argument("--top", type=int, default=5)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "sample":
        if args.period_s <= 0:
            parser.error("--period_s must be over 0")
        if args.seconds is not None and args.seconds <= 0:
            parser.error("--seconds must be over 0")
    elif args.window_s < 0 or args.late_ms <= 0 or args.stands_out_ms <= 0 or args.top < 1:
        parser.error("--window_s must not be negative, --late_ms, --stands_out_ms, --top over 0")
    try:
        summary = sample(args) if args.command == "sample" else report(args)
        passed = summary.pop("passed")
        if not passed:
            summary["reason"] = "fewer than two samples"
        print(("PROBE_OK " if passed else "PROBE_FAIL ") + json.dumps(summary), flush=True)
        return 0 if passed else 1
    except Exception as exc:  # noqa: BLE001 -- every failure must still print a token
        print("PROBE_FAIL " + json.dumps({"reason": f"{type(exc).__name__}: {exc}"}), flush=True)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    os._exit(main())
