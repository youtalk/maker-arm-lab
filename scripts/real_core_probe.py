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
only reads ``/proc``: the thread's ``stat``, ``schedstat`` and ``status``, and ``softirqs`` and
``interrupts``. With ``--watch PID`` it also reads the ``stat`` of each thread of that process
(the policy server, the perception worker, the client) and notes the ones whose last core is the
daemon's, with the time they ran; the core's own kernel threads (``ksoftirqd/5``,
``kworker/5:1H``, ``migration/5``) are noted the same way. It takes itself off the daemon's core
as soon as it knows that core (start it under ``taskset`` to keep its start-up off it too), sends
no signal, changes no setting, and ends by itself: when the thread is gone, after ``--seconds``,
or on SIGINT or SIGTERM. ``--out`` is one file of JSON lines, a header and one line a sample, and
is never overwritten. Every sample carries what it cost (``cost_ms``) and how late the sampler
itself woke (``late_ms``).

``report`` takes the events from ``--at`` (epoch seconds, ``HH:MM:SS.fff`` of the record's day in
local time, or an ISO date and time) and from ``--telemetry``, the daemon's own file, where an
event is a loop period over ``--late_ms``. With neither it takes the ``--top`` samples where the
thread waited longest. For the samples within ``--window_s`` of an event it prints what the
thread's counters did beside what they usually do in as long a time (the record's median rate),
and reads them, a time counting from ``--stands_out_ms`` over the usual:

- ``waited``: the thread was ready and kept off its core. Something the scheduler puts first had
  the core: the kernel's interrupt work, or a task of a higher class. The interrupt counts that
  rose in the same samples name the candidates.
- ``ran long``: its own time on the core was longer. The tick itself took longer, by a slow call
  or by interrupt work that the kernel charges to the thread it interrupted.
- ``major faults``: its memory was not resident and came from the disk.
- ``no trace``: the thread's counters look as always. Then the wake-up itself came late
  (interrupts held off on the core, or its timer), or the thread slept in a call inside its tick.
  The two cannot be told apart from outside.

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

REAL_TIME = {1: "FIFO", 2: "RR"}
KTHREADD = 2
"""The parent of every kernel thread."""
RESCAN_S = 5.0
"""The core's kernel threads are listed anew this often: workers come and go."""
SHOWN = 6
"""Rows of each list under an event."""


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


def counters(task: Path) -> dict | None:
    """One thread's counters, or None once the thread is gone. ``run_ns`` is its time on a core,
    ``wait_ns`` its time ready and waiting for one, ``slices`` how often it got one."""
    stat, sched = parse_stat(read(task / "stat")), read(task / "schedstat")
    if stat is None or sched is None:
        return None
    run_ns, wait_ns, slices = (int(x) for x in sched.split()[:3])
    out = {"run_ns": run_ns, "wait_ns": wait_ns, "slices": slices, "core": stat["core"]}
    out.update(minflt=stat["minflt"], majflt=stat["majflt"])
    for line in (read(task / "status") or "").splitlines():
        if line.startswith("voluntary_ctxt_switches:"):
            out["vol"] = int(line.split()[1])
        elif line.startswith("nonvoluntary_ctxt_switches:"):
            out["invol"] = int(line.split()[1])
    return out


def tasks(proc: Path, pid: int) -> list[Path]:
    try:
        return sorted((proc / str(pid) / "task").iterdir())
    except OSError:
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


def core_column(text: str | None, cpu: int) -> dict:
    """One core's counts in ``/proc/interrupts`` or ``/proc/softirqs``, by the row's name (its
    label and, for an interrupt, what it is). The header names the cores of the columns. Rows
    with fewer counts than cores (ERR, MIS) are left out."""
    lines = (text or "").splitlines()
    if not lines:
        raise ValueError("no interrupt counts to read")
    header = lines[0].split()
    if f"CPU{cpu}" not in header:
        raise ValueError(f"no column of CPU{cpu}: the core is not online")
    column = header.index(f"CPU{cpu}")
    out = {}
    for line in lines[1:]:
        label, colon, rest = line.partition(":")
        fields = rest.split()
        if not colon or len(fields) < len(header):
            continue
        if not all(x.isdigit() for x in fields[: len(header)]):
            continue
        out[" ".join([label.strip(), *fields[len(header) :]])] = int(fields[column])
    return out


def risen(before: dict, after: dict) -> dict:
    return {k: n - before.get(k, 0) for k, n in after.items() if n != before.get(k, 0)}


def of_core(name: str, cpu: int) -> bool:
    """True for a kernel thread that is one core's by its name: ``ksoftirqd/5``,
    ``kworker/5:1H-kblockd``. ``kworker/u28:3`` and ``irq/5-name`` are no core's."""
    _, slash, tail = name.rpartition("/")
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
    [pid, tid, name, ms]; the time is None at the first sight of a thread on the core."""

    def __init__(self, proc: Path, watch: list[int], cpu: int, skip: int):
        self.proc, self.watch, self.cpu, self.skip = proc, watch, cpu, skip
        self.kthreads: list[int] = []
        self.ran: dict = {}

    def rescan(self) -> None:
        self.kthreads = core_kthreads(self.proc, self.cpu)

    def look(self) -> list:
        rows: list = []
        for pid in self.watch:
            for task in tasks(self.proc, pid):
                self._one(rows, pid, int(task.name), task)
        for pid in self.kthreads:
            self._one(rows, pid, pid, self.proc / str(pid))
        return rows

    def _one(self, rows: list, pid: int, tid: int, where: Path) -> None:
        stat = parse_stat(read(where / "stat")) if tid != self.skip else None
        sched = read(where / "schedstat") if stat and stat["core"] == self.cpu else None
        if sched is None:
            self.ran.pop(tid, None)  # elsewhere, or gone: its time there is not this core's
            return
        run_ns = int(sched.split()[0])
        before = self.ran.get(tid)
        self.ran[tid] = run_ns
        if before is None:
            rows.append([pid, tid, stat["name"], None])
        elif run_ns > before:
            rows.append([pid, tid, stat["name"], round((run_ns - before) * 1e-6, 3)])


def leave_core(cpu: int) -> list[int]:
    """Takes this process off the core, and says where it may run."""
    allowed = os.sched_getaffinity(0)
    rest = allowed - {cpu}
    if not rest:
        raise ValueError(f"this process may run on CPU{cpu} only: start it on another core")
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
    sampler_cpus = leave_core(cpu)
    if counters(task) is None:
        raise ValueError(f"no schedstat of thread {tid}: this kernel keeps no such statistics")
    softirq = core_column(read(proc / "softirqs"), cpu)
    irq = core_column(read(proc / "interrupts"), cpu)
    others = Others(proc, args.watch, cpu, skip=tid)
    header = {
        "k": "header",
        "version": 1,
        "pid": args.pid,
        "tid": tid,
        "name": stat["name"],
        "policy": REAL_TIME.get(stat["policy"], str(stat["policy"])),
        "rt_priority": stat["rt_priority"],
        "cpu": cpu,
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
            row = counters(task)
            stamp = time.time()
            if row is None:
                ended.append("thread gone")
                break
            soft_now = core_column(read(proc / "softirqs"), cpu)
            irq_now = core_column(read(proc / "interrupts"), cpu)
            row.update(softirq=risen(softirq, soft_now), irq=risen(irq, irq_now))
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


def intervals(rows: list[dict]) -> list[dict]:
    """What happened between each sample and the one before."""
    out = []
    for a, b in itertools.pairwise(rows):
        step = {"t0": a["t"], "t1": b["t"], "s": max(b["t"] - a["t"], 1e-6), "core": b["core"]}
        step["wait_ms"] = (b["wait_ns"] - a["wait_ns"]) * 1e-6
        step["run_ms"] = (b["run_ns"] - a["run_ns"]) * 1e-6
        for key in ("slices", "minflt", "majflt", "vol", "invol"):
            step[key] = b.get(key, 0) - a.get(key, 0)
        step.update(softirq=b.get("softirq", {}), irq=b.get("irq", {}), others=b.get("others", []))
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
            values = (s[key] if name is None else s[key].get(name, 0) for s in self.every)
            self.rates[key, name] = statistics.median(
                value / s["s"] for value, s in zip(values, self.every)
            )
        return self.rates[key, name]


def risen_most(steps: list[dict], usual: Usual, key: str) -> list[dict]:
    """The counts of ``key`` (softirq or irq) over ``steps``, beside the usual count of as long
    a time, those first that rose most over it."""
    rows, seconds = [], sum(step["s"] for step in steps)
    for name in {name for step in steps for name in step[key]}:
        count = sum(step[key].get(name, 0) for step in steps)
        rows.append({"name": name, "count": count, "usual": round(usual.rate(key, name) * seconds)})
    return sorted(rows, key=lambda row: (row["usual"] - row["count"], row["name"]))[:SHOWN]


def ran_there(steps: list[dict]) -> list[dict]:
    """The other threads seen on the core over ``steps``, with the time they ran there."""
    rows: dict = {}
    for step in steps:
        for pid, tid, name, ms in step["others"]:
            row = rows.setdefault(tid, {"pid": pid, "tid": tid, "name": name, "ms": 0.0})
            row["ms"] = round(row["ms"] + (ms or 0.0), 3)
    return sorted(rows.values(), key=lambda row: (-row["ms"], row["tid"]))[:SHOWN]


def read_event(usual: Usual, at: float, window_s: float, stands_out_ms: float) -> dict | None:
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
    out["softirq"] = risen_most(steps, usual, "softirq")
    out["irq"] = risen_most(steps, usual, "irq")
    out["others"] = ran_there(steps)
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


def show(label: str, event: dict, cpu: int) -> None:
    print(f"{label}: {', '.join(event['reading'])}  (samples: {event['samples']})")
    print(
        f"  waited {event['wait_ms']:.3f} ms ({event['wait_extra_ms']:+.3f} beside usual), "
        f"ran {event['run_ms']:.3f} ms ({event['run_extra_ms']:+.3f}), "
        f"faults {event['minflt']} minor {event['majflt']} major, "
        f"switches {event['vol']} by itself {event['invol']} forced, cores {event['cores']}"
    )
    for key, title in (("softirq", "deferred interrupt work"), ("irq", "interrupts")):
        rows = ", ".join(f"{r['name']} {r['count']} (usual {r['usual']})" for r in event[key])
        print(f"  {title} on CPU{cpu}: {rows or 'none'}")
    rows = ", ".join(f"{r['name']} [{r['pid']}/{r['tid']}] {r['ms']:g} ms" for r in event["others"])
    print(f"  ran on CPU{cpu}: {rows or 'none seen'}")


def report(args) -> dict:
    header, rows = load_samples(Path(args.samples).expanduser())
    every = intervals(rows)
    usual = Usual(every)
    events = [(f"at {text}", parse_at(text, rows[0]["t"])) for text in args.at]
    summary = {"samples": len(rows), "seconds": round(rows[-1]["t"] - rows[0]["t"], 1)}
    if args.telemetry:
        late, ticks = late_periods(Path(args.telemetry).expanduser(), args.late_ms)
        events += [(f"period of {ms:.2f} ms at {clock(t)}", t) for t, ms in late]
        summary.update(late_periods=len(late), loop_rows=ticks)
    window_s = args.window_s
    if not events:
        longest = sorted(every, key=lambda s: -s["wait_ms"])[: args.top]
        events = [(f"longest wait, at {clock(s['t1'])}", (s["t0"] + s["t1"]) / 2) for s in longest]
        window_s = 0.0
    waits, runs = [s["wait_ms"] for s in every], [s["run_ms"] for s in every]
    print(
        f"{header['name']} [{header['pid']}/{header['tid']}] {header['policy']} "
        f"{header['rt_priority']} on CPU{header['cpu']}: {len(rows)} samples over "
        f"{summary['seconds']} s from {clock(rows[0]['t'])}"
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
    if not any(waits):
        print("  the wait never moved: this kernel may not count it, so 'waited' cannot show")
    readings: dict = {}
    covered = 0
    for label, at in events:
        event = read_event(usual, at, window_s, args.stands_out_ms)
        if event is None:
            print(f"{label}: outside the record")
            continue
        covered += 1
        show(label, event, header["cpu"])
        for name in event["reading"]:
            readings[name] = readings.get(name, 0) + 1
    summary.update(passed=True, events=len(events), covered=covered, readings=readings)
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
