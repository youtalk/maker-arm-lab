"""Which core each thread of the real loop runs on, and which interrupts land where.

Standard library only, so it runs under the system python3 of the Jetson Thor while the loop
runs (a rehearsal on the simulated arm is enough):

    python3 scripts/real_core_table.py --match 'maker-arm-cli serve' --match pi05_server \\
        --match perception --match real_eval_heap --rt_cpu 5 --seconds 10 \\
        --out ~/data/maker-arm-rig-view/loop/cores.json

It only reads ``/proc`` and ``/sys``. For every process whose command line holds one of the
``--match`` texts it lists each thread: its name, its scheduling class and real-time priority,
the cores it may run on, the cores it was seen on in ``--samples`` looks over ``--seconds``, and
the CPU time it used in that window. From two readings of ``/proc/interrupts`` it lists the
interrupts that fired in the window, per core. With ``--rt_cpu N`` it also lists every thread of
the whole system that was last seen on core N and used CPU time there, and the interrupts that
fired on it: what shares the core of the daemon's loop.

It judges nothing but its own reading: CORES_FAIL means that a ``--match`` found no process or
that a file could not be read. Prints CORES_OK or CORES_FAIL with a JSON summary on every exit
path and exits through os._exit. ``--out`` gets the whole table; the token line holds the counts.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from pathlib import Path

POLICIES = {0: "OTHER", 1: "FIFO", 2: "RR", 3: "BATCH", 5: "IDLE", 6: "DEADLINE"}
COMMAND_CHARS = 160
"""Of a process's command line in the table."""


class TokenArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        print("CORES_FAIL " + json.dumps({"reason": f"usage: {message}"}), flush=True)
        os._exit(2)


def parse_stat(text: str) -> dict:
    """What this script reads of a ``/proc/<pid>/task/<tid>/stat`` line. The name is between
    the first "(" and the last ")", and may hold both characters itself."""
    name = text[text.index("(") + 1 : text.rindex(")")]
    rest = text[text.rindex(")") + 2 :].split()  # rest[0] is field 3, the state
    return {
        "name": name,
        "ticks": int(rest[11]) + int(rest[12]),  # fields 14 and 15: utime and stime
        "core": int(rest[36]),  # field 39: the core it last ran on
        "rt_priority": int(rest[37]),  # field 40
        "policy": POLICIES.get(int(rest[38]), rest[38]),  # field 41
    }


def parse_interrupts(text: str) -> dict:
    """``/proc/interrupts`` as {irq: (counts per listed core, description)}. Rows with fewer
    counts than cores (ERR, MIS) keep what they have."""
    lines = text.splitlines()
    cores = len(lines[0].split())
    out = {}
    for line in lines[1:]:
        irq, _, rest = line.partition(":")
        fields = rest.split()
        counts = []
        while fields and len(counts) < cores and fields[0].isdigit():
            counts.append(int(fields.pop(0)))
        out[irq.strip()] = (counts, " ".join(fields))
    return out


def interrupt_deltas(before: dict, after: dict) -> list[dict]:
    """The interrupts that fired between two readings: per irq the count on each core that had
    one, most active first."""
    out = []
    for irq, (counts, what) in after.items():
        was = before.get(irq, ([0] * len(counts), ""))[0]
        fired = {
            str(core): n - (was[core] if core < len(was) else 0) for core, n in enumerate(counts)
        }
        fired = {core: n for core, n in fired.items() if n > 0}
        if fired:
            out.append({"irq": irq, "what": what, "fired": fired, "total": sum(fired.values())})
    return sorted(out, key=lambda row: -row["total"])


def read(path: Path) -> str | None:
    """The file's text, or None when it is gone: threads end between two readings."""
    try:
        return path.read_text()
    except OSError:
        return None


def threads_of(proc: Path, pid: str) -> dict:
    """{tid: parse_stat} of the threads of ``pid`` that are there now."""
    out = {}
    try:
        tids = [p.name for p in (proc / pid / "task").iterdir()]
    except OSError:
        return out
    for tid in tids:
        text = read(proc / pid / "task" / tid / "stat")
        if text:
            out[tid] = parse_stat(text)
    return out


def pids(proc: Path) -> list[str]:
    return sorted((p.name for p in proc.iterdir() if p.name.isdigit()), key=int)


def command(proc: Path, pid: str) -> str:
    return (read(proc / pid / "cmdline") or "").replace("\0", " ").strip()


def allowed(proc: Path, pid: str, tid: str) -> str:
    text = read(proc / pid / "task" / tid / "status") or ""
    for line in text.splitlines():
        if line.startswith("Cpus_allowed_list:"):
            return line.split(":", 1)[1].strip()
    return ""


def system_facts(proc: Path, sys_root: Path) -> dict:
    """The settings that decide where threads and interrupts may go."""
    cpu = sys_root / "devices" / "system" / "cpu"
    governors = {}
    for policy in sorted(cpu.glob("cpufreq/policy*")):
        governors[policy.name] = (read(policy / "scaling_governor") or "").strip()
    return {
        "kernel": (read(proc / "sys" / "kernel" / "osrelease") or "").strip(),
        "cmdline": (read(proc / "cmdline") or "").strip(),
        "online": (read(cpu / "online") or "").strip(),
        "isolated": (read(cpu / "isolated") or "").strip(),
        "realtime_kernel": (read(sys_root / "kernel" / "realtime") or "0").strip() == "1",
        "sched_rt_runtime_us": (
            read(proc / "sys" / "kernel" / "sched_rt_runtime_us") or ""
        ).strip(),
        "governors": governors,
    }


def table(args, sleep=time.sleep) -> dict:
    proc, sys_root = Path(args.proc), Path(args.sys)
    tick_ms = 1000.0 / os.sysconf("SC_CLK_TCK")
    commands = {pid: command(proc, pid) for pid in pids(proc)}
    matched = {
        pid: text
        for pid, text in commands.items()
        if any(m in text for m in args.match) and pid != str(os.getpid())
    }
    missing = [m for m in args.match if not any(m in text for text in matched.values())]

    first_all = {pid: threads_of(proc, pid) for pid in commands}
    irq_before = parse_interrupts(read(proc / "interrupts") or "CPU0\n")
    seen: dict[tuple[str, str], list[int]] = {}
    for look in range(args.samples):
        for pid in matched:
            for tid, stat in threads_of(proc, pid).items():
                seen.setdefault((pid, tid), []).append(stat["core"])
        if look < args.samples - 1:
            sleep(args.seconds / (args.samples - 1))
    irq_after = parse_interrupts(read(proc / "interrupts") or "CPU0\n")
    last_all = {pid: threads_of(proc, pid) for pid in pids(proc)}

    def used_ms(pid: str, tid: str) -> float:
        before = first_all.get(pid, {}).get(tid)
        ticks = last_all[pid][tid]["ticks"] - (before["ticks"] if before else 0)
        return round(ticks * tick_ms, 1)

    processes = []
    for pid, text in matched.items():
        rows = []
        for tid, stat in sorted(last_all.get(pid, {}).items(), key=lambda kv: int(kv[0])):
            cores = seen.get((pid, tid), [])
            rows.append(
                {
                    "tid": int(tid),
                    "name": stat["name"],
                    "policy": stat["policy"],
                    "rt_priority": stat["rt_priority"],
                    "allowed": allowed(proc, pid, tid),
                    "seen_on": {str(c): cores.count(c) for c in sorted(set(cores))},
                    "cpu_ms": used_ms(pid, tid),
                }
            )
        processes.append({"pid": int(pid), "command": text[:COMMAND_CHARS], "threads": rows})

    interrupts = interrupt_deltas(irq_before, irq_after)
    out = {
        "seconds": args.seconds,
        "samples": args.samples,
        "label": args.label,
        "system": system_facts(proc, sys_root),
        "processes": processes,
        "interrupts": interrupts,
    }
    if args.rt_cpu is not None:
        sharing = []
        for pid, threads in last_all.items():
            for tid, stat in threads.items():
                ms = used_ms(pid, tid)
                if stat["core"] == args.rt_cpu and ms > 0:
                    row = {"pid": int(pid), "tid": int(tid), "name": stat["name"], "cpu_ms": ms}
                    sharing.append({**row, "policy": stat["policy"]})
        core = str(args.rt_cpu)
        out["rt_cpu"] = {
            "cpu": args.rt_cpu,
            "threads": sorted(sharing, key=lambda row: -row["cpu_ms"]),
            "interrupts": [
                {"irq": row["irq"], "what": row["what"], "fired": row["fired"][core]}
                for row in interrupts
                if core in row["fired"]
            ],
        }
    out["pass"] = not missing
    if missing:
        out["reason"] = "no process matches " + ", ".join(repr(m) for m in missing)
    return out


def counts(summary: dict) -> dict:
    """The token line's short form of the table."""
    out = {
        "pass": summary["pass"],
        "processes": len(summary["processes"]),
        "threads": sum(len(p["threads"]) for p in summary["processes"]),
        "realtime_threads": sum(
            t["policy"] in ("FIFO", "RR") for p in summary["processes"] for t in p["threads"]
        ),
        "interrupts": len(summary["interrupts"]),
    }
    if "rt_cpu" in summary:
        out["rt_cpu_threads"] = len(summary["rt_cpu"]["threads"])
        out["rt_cpu_interrupts"] = len(summary["rt_cpu"]["interrupts"])
    if "reason" in summary:
        out["reason"] = summary["reason"]
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = TokenArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--match", action="append", required=True, help="text of a command line")
    parser.add_argument("--rt_cpu", type=int, help="the core of the daemon's loop")
    parser.add_argument("--seconds", type=float, default=10.0, help="the window")
    parser.add_argument("--samples", type=int, default=50, help="looks at the threads' cores")
    parser.add_argument("--label", default="", help="free text for the record")
    parser.add_argument("--out", help="JSON file with the whole table")
    parser.add_argument("--proc", default="/proc", help="for tests")
    parser.add_argument("--sys", default="/sys", help="for tests")
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.seconds <= 0 or args.samples < 2:
        parser.error("--seconds must be over 0 and --samples at least 2")
    try:
        summary = table(args)
        if args.out:
            out = Path(args.out).expanduser()
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(summary, indent=2))
        token = "CORES_OK " if summary["pass"] else "CORES_FAIL "
        print(token + json.dumps(counts(summary)), flush=True)
        return 0 if summary["pass"] else 1
    except KeyboardInterrupt:
        print("CORES_FAIL " + json.dumps({"reason": "interrupted"}), flush=True)
        return 1
    except Exception as exc:  # noqa: BLE001 -- every failure must still print a token
        print("CORES_FAIL " + json.dumps({"reason": f"{type(exc).__name__}: {exc}"}), flush=True)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    os._exit(main())
