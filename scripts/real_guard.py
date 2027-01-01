"""Keep the processes of a rehearsal on a list, and take them all down when an arm's daemon
that is not on the list appears.

    python3 scripts/real_guard.py add --pids /tmp/run/pids.jsonl 12345 12346
    python3 scripts/real_guard.py watch --pids /tmp/run/pids.jsonl &
    python3 scripts/real_guard.py stop --pids /tmp/run/pids.jsonl

A rehearsal on the simulated arm shares its machine with the real arm. Its simulated daemon has
the real daemon's core and real-time priority, its policy server the GPU. When the real arm's
daemon starts, all of that has to be gone at once, whether or not a message to stop has
arrived. On 2027-01-01 a simulated daemon ran for 52 s beside the real one: the rehearsal's
script had stopped itself and left the daemon, which it had started in a session of its own.

``add`` notes each PID with its start time, so that a PID the kernel gave out again is never
signalled. Start every process of the rehearsal in a session of its own (``setsid -f``) and
add it: the list then covers the process, its descendants and every process of its session,
also after the process itself has ended. ``add`` refuses a daemon on a CAN interface: the real
arm is never a rehearsal's.

``watch`` reads the list and the process table every ``--period_s``. A ``maker-arm-cli serve``
that is not the list's is another arm's daemon, real or simulated: the watch then stops
everything of the list and ends. It also ends, with nothing stopped, on SIGINT or SIGTERM.

``stop`` takes the list down: SIGINT to every process, the daemons first; a simulated daemon
that is still there after a second is killed (it holds no arm); the others get SIGTERM after
``--grace_s`` and SIGKILL after as long again. A daemon on a CAN interface is never signalled.

Standard library only, for the system's python3. Prints GUARD_OK or GUARD_FAIL with a JSON
summary on every exit path and exits through os._exit.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import time
import traceback
from pathlib import Path

DAEMON = "maker-arm-cli"
DAEMON_KILL_S = 1.0
"""A simulated daemon that outlasts its SIGINT by this long is killed."""


class TokenArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        print("GUARD_FAIL " + json.dumps({"reason": f"usage: {message}"}), flush=True)
        os._exit(2)


def build_parser() -> argparse.ArgumentParser:
    parser = TokenArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("add", "watch", "stop"):
        sub = commands.add_parser(name)
        sub.add_argument("--pids", required=True, help="the list file, JSON lines")
        if name == "add":
            sub.add_argument("pid", type=int, nargs="+")
        else:
            sub.add_argument("--grace_s", type=float, default=5.0)
        if name == "watch":
            sub.add_argument("--period_s", type=float, default=0.25)
    return parser


def process(pid: int, proc: Path = Path("/proc")) -> dict | None:
    """One process of the table: its parent, session, start time (clock ticks since the boot)
    and command line. None once it is gone, or has ended and only waits for its parent to
    ask (a zombie: it runs nothing and takes no signal)."""
    try:
        stat = (proc / str(pid) / "stat").read_text()
        argv = (proc / str(pid) / "cmdline").read_bytes().split(b"\0")
    except OSError:
        return None
    # The name in brackets may hold spaces and brackets: the fields start after the last one.
    fields = stat[stat.rindex(")") + 2 :].split()
    if fields[0] in ("Z", "X"):
        return None
    return {
        "pid": pid,
        "ppid": int(fields[1]),
        "sid": int(fields[3]),
        "start": int(fields[19]),
        "argv": [a.decode(errors="replace") for a in argv if a],
    }


def table(proc: Path = Path("/proc")) -> dict[int, dict]:
    found = (process(int(p.name), proc) for p in proc.iterdir() if p.name.isdigit())
    return {p["pid"]: p for p in found if p is not None}


def interface(argv: list[str]) -> str | None:
    """The interface of an arm's daemon (``maker-arm-cli ... serve``), None for any other
    command line. ``sim`` for the simulated arm, ``?`` where the line does not say."""
    if not any(Path(a).name == DAEMON for a in argv[:2]) or "serve" not in argv:
        return None
    for flag in ("--interface", "--can"):
        for i, a in enumerate(argv):
            if a == flag and i + 1 < len(argv):
                return argv[i + 1]
            if a.startswith(flag + "="):
                return a.partition("=")[2]
    return "sim" if "--sim" in argv else "?"


def on_can(argv: list[str]) -> bool:
    name = interface(argv)
    return name is not None and name not in ("sim", "?") and not name.startswith("vcan")


def read_list(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def add(path: Path, pids: list[int]) -> dict:
    entries = []
    for pid in pids:
        p = process(pid)
        if p is None:
            raise ValueError(f"no process {pid}")
        if on_can(p["argv"]):
            raise ValueError(f"process {pid} is a daemon on {interface(p['argv'])}: not added")
        entries.append({"pid": pid, "start": p["start"], "argv": p["argv"]})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as out:
        out.write("".join(json.dumps(e) + "\n" for e in entries))
    return {"added": [e["pid"] for e in entries], "listed": len(read_list(path))}


def owned(entries: list[dict], procs: dict[int, dict]) -> tuple[set[int], list[int]]:
    """The processes the list covers, and the PIDs of its entries that another process has now
    (stale: nothing of them is touched). An entry covers its process, that process's
    descendants and its session. A session's id stays taken while one member lives, so the
    members of an entry whose process has ended are still the entry's."""
    roots, stale = set(), []
    for e in entries:
        p = procs.get(e["pid"])
        if p is not None and p["start"] != e["start"]:
            stale.append(e["pid"])
        else:
            roots.add(e["pid"])
    own = {pid for pid in roots if pid in procs}
    own |= {p["pid"] for p in procs.values() if p["sid"] in roots}
    grew = True
    while grew:  # descendants, also of a session's members
        more = {p["pid"] for p in procs.values() if p["ppid"] in own} - own
        own, grew = own | more, bool(more)
    own.discard(os.getpid())
    return own, stale


def foreign_daemons(procs: dict[int, dict], own: set[int]) -> list[dict]:
    return [
        {"pid": p["pid"], "interface": interface(p["argv"]), "argv": p["argv"]}
        for p in procs.values()
        if p["pid"] not in own and interface(p["argv"]) is not None
    ]


def _send(pids, sig) -> None:
    for pid in pids:
        try:
            os.kill(pid, sig)
        except OSError:
            pass  # gone, or not ours to signal: the next look at the table says which


def stop(path: Path, grace_s: float, sleep=time.sleep) -> dict:
    """Takes the list down and says what is left. ``alive`` must be empty for a pass."""
    began = time.monotonic()
    signalled: set[int] = set()
    stale: list[int] = []

    def look() -> tuple[set[int], set[int], set[int]]:
        nonlocal stale
        procs = table()
        own, stale = owned(read_list(path), procs)
        real = {pid for pid in own if on_can(procs[pid]["argv"])}
        daemons = {pid for pid in own - real if interface(procs[pid]["argv"]) is not None}
        return own - real, daemons, real

    def wait(until: float) -> set[int]:
        while True:
            own, _, _ = look()
            if not own or time.monotonic() >= until:
                return own
            sleep(0.05)

    own, daemons, real = look()
    _send(daemons, signal.SIGINT)
    _send(own - daemons, signal.SIGINT)
    signalled |= own
    wait(began + min(DAEMON_KILL_S, grace_s))
    own, daemons, real = look()
    _send(daemons, signal.SIGKILL)
    for sig in (signal.SIGTERM, signal.SIGKILL):
        own = wait(time.monotonic() + grace_s)
        if not own:
            break
        _send(own, sig)
        signalled |= own
    own = wait(time.monotonic() + 1.0)
    return {
        "signalled": len(signalled),
        "alive": sorted(own),
        "stale": sorted(stale),
        "can_daemons_left_alone": sorted(real),
        "down_s": round(time.monotonic() - began, 2),
    }


def watch(path: Path, period_s: float, grace_s: float) -> dict:
    ended = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda number, frame: ended.append(number))
    looks = 0
    while not ended:
        procs = table()
        own, _ = owned(read_list(path), procs)
        seen = foreign_daemons(procs, own)
        looks += 1
        if seen:
            return {"tripped": seen, "looks": looks, **stop(path, grace_s)}
        time.sleep(period_s)
    return {"tripped": None, "looks": looks, "ended": signal.Signals(ended[0]).name, "alive": []}


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command != "add" and args.grace_s < 0:
        parser.error("--grace_s must not be negative")
    if args.command == "watch" and args.period_s <= 0:
        parser.error("--period_s must be over 0")
    try:
        path = Path(args.pids).expanduser()
        if args.command == "add":
            summary = add(path, args.pid)
        elif args.command == "stop":
            summary = stop(path, args.grace_s)
        else:
            summary = watch(path, args.period_s, args.grace_s)
        passed = not summary.get("alive")
        print(("GUARD_OK " if passed else "GUARD_FAIL ") + json.dumps(summary), flush=True)
        return 0 if passed else 1
    except Exception as exc:  # noqa: BLE001 -- every failure must still print a token
        print("GUARD_FAIL " + json.dumps({"reason": f"{type(exc).__name__}: {exc}"}), flush=True)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    os._exit(main())
