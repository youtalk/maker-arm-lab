"""Why a period of the arm daemon's 200 Hz loop came late: read from its own telemetry file.

    python3 scripts/real_tick_times.py --telemetry /tmp/run/arm.jsonl
    python3 scripts/real_tick_times.py --telemetry a.jsonl --telemetry b.jsonl \\
        --wait_ms 1.2 --wait_ms 1.5 --out /tmp/run/ticks.json

The daemon (``maker-arm-cli serve`` of maker-arm-rs) runs one tick every 5 ms. A tick sends one
frame to each motor and waits for that motor's reply before it sends the next: every motor
replies on the same CAN id, so only one frame may be on the bus at a time. The telemetry file
has one row a tick. A row of a daemon that writes them ends with three times, in seconds:
``late``, how long after its deadline the tick started; ``work``, how long the tick took; and
``reply``, how long each motor's reply took (null where none came within the wait).

For every period over ``--late_ms`` the script says which of two things happened:

- ``ran long``: the tick before it ended after the deadline. The replies of that tick that took
  ``--slow_ms`` longer than the motor's usual time (its median over the file), or did not
  come, are named. So is the rest of the tick when it took that much longer than usual: the
  time that is in ``work`` and in no reply. Some ticks also ask one motor for its faults and
  wait for that reply (each motor about four times a second): that wait is part of the rest.
- ``woke late``: the tick before it ended in time, and the loop's thread started this one late
  all the same. Something kept the thread from its core; ``real_core_probe.py`` reads what.

It also prints the periods (median, p99, the longest, how many over ``--late_ms`` and over the
bar ``--bar_ms``), the ticks that took longer than a period, and each motor's reply times. A
file of a daemon without the three times has its periods only, and the script says so.

A daemon started with ``serve --stamps`` also writes when each reply was where: ``reply_hw``, by
the CAN adapter's own clock; ``reply_sw``, when the kernel's network stack had the frame; and
``reply_seen``, when the loop had it. With them a reply's time is split into three parts:

- ``on the bus``: from the loop's send until the adapter had the reply. The command's way
  out, the motor and the bus.
- ``adapter to kernel``: the adapter's transfer, its interrupt and the deferred work behind it,
  on the core that serves the adapter.
- ``kernel to loop``: until the loop's thread ran again and read the frame, on its own core.

The adapter's clock is not the system's and drifts against it, so ``adapter to kernel`` is not
a difference of two clocks: it is how much longer a reply took there than the quickest reply
within ``--clock_s`` seconds of it. ``on the bus`` is what is left of the reply's time, so it
holds that quickest transfer too. Each slow reply is printed with the three parts and the part that
held it: the one furthest over its usual time. An adapter with no clock of its own leaves two
parts, ``up to the kernel`` and ``kernel to loop``.

``--wait_ms W`` asks what a shorter wait for one reply would have done (the daemon's
``reply_wait_us``; ``--reply_wait_ms`` is the value the file was written with). The model takes
each slow reply as held up on the host's side, between the adapter and the loop: the motor
answered in its usual time, and no reply of that tick could be seen before the slow one was.
With a wait of W the tick goes on to the next motor after W, and the motors behind the hold-up
wait in turn. It says how many ticks would still have taken longer than a period, and the
longest. The rest of the tick stays as measured, a slow reply to a fault query too. A motor
that itself answers late is not in this model: its reply would meet the next motor's on the
bus, so W must stay well over every motor's own time. The model is of a wait that ends at W.
A wait on a socket's receive timeout does not: the kernel counts that timeout in its own ticks
(4 ms at 250 Hz), so such a wait ends at the first kernel tick after W. For the same reason a
row does not say how long the wait for a silent motor took, and the rest of such a tick is not
read.

It judges nothing but its own reading: TICKS_FAIL means that a file could not be read or holds
fewer than two loop rows. Standard library only, for the system's python3. Prints TICKS_OK or
TICKS_FAIL with a JSON summary on every exit path and exits through os._exit. ``--out`` gets
every late period and every number; it is never overwritten.
"""

from __future__ import annotations

import argparse
import collections
import itertools
import json
import math
import os
import statistics
import time
import traceback
from pathlib import Path

TOL_MS = 0.1
"""A time under this is not read as late: the loop's own sleep is this exact."""
SHOWN = 40
"""Late periods printed for a file; ``--out`` holds all of them."""
PARTS = {
    "bus": "on the bus",
    "to_kernel": "adapter to kernel",
    "before_kernel": "up to the kernel",
    "to_loop": "kernel to loop",
}
"""The parts of a reply's time, and how each is printed."""


class TokenArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        print("TICKS_FAIL " + json.dumps({"reason": f"usage: {message}"}), flush=True)
        os._exit(2)


def ms(seconds) -> float | None:
    """Seconds as milliseconds; None for a value that is missing or not a number."""
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
        return None
    return seconds * 1e3 if math.isfinite(seconds) else None


def times(values) -> list | None:
    """One of a row's three lists of times, in seconds; None where a reply has none."""
    if not isinstance(values, list):
        return None
    return [None if ms(x) is None else x for x in values]


def read_rows(path: Path) -> tuple[list[dict], float | None, int]:
    """The loop rows of the daemon's file in its order, the difference between wall time and
    the loop's clock (None when no drain line carries a clock pair), and the rows the daemon
    dropped. A row keeps its tick, its start ``t`` in seconds, and ``late``, ``work`` and
    ``reply`` in milliseconds, each None where the file does not say it; ``hw``, ``sw`` and
    ``seen`` are the three times of each reply in seconds, None in a file without them. The
    line that the daemon's exit cut is left out."""
    rows, offsets, dropped = [], [], 0
    with open(path) as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, dict):
                continue
            if row.get("k") == "l":
                reply = row.get("reply")
                rows.append(
                    {
                        "tick": row["tick"],
                        "t": row["t"],
                        "late": ms(row.get("late")),
                        "work": ms(row.get("work")),
                        "reply": None if reply is None else [ms(x) for x in reply],
                        "hw": times(row.get("reply_hw")),
                        "sw": times(row.get("reply_sw")),
                        "seen": times(row.get("reply_seen")),
                    }
                )
            elif row.get("k") == "d":
                dropped += int(row.get("dropped_loop") or 0)
                if row.get("t") is not None and row.get("unix_ns") is not None:
                    offsets.append(row["unix_ns"] * 1e-9 - row["t"])
    return rows, (min(offsets) if offsets else None), dropped


def quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def spread(values: list[float]) -> dict | None:
    if not values:
        return None
    return {
        "median": round(statistics.median(values), 3),
        "p99": round(quantile(values, 0.99), 3),
        "most": round(max(values), 3),
    }


def usual_replies(rows: list[dict]) -> list[float | None]:
    """Each motor's usual reply time: its median over the file, None where none ever came."""
    width = max((len(r["reply"]) for r in rows if r["reply"]), default=0)
    usual: list[float | None] = []
    for i in range(width):
        took = [r["reply"][i] for r in rows if r["reply"] and r["reply"][i] is not None]
        usual.append(statistics.median(took) if took else None)
    return usual


def clock_zero(rows: list[dict], span_s: float) -> list[float | None]:
    """For each row, the smallest ``sw - hw`` of the replies within ``span_s`` of it, in
    seconds: what the adapter's clock is behind the system's there, and the quickest transfer.
    None where no reply that near has both times."""
    least: list[float | None] = []
    for row in rows:
        pairs = zip(row["sw"] or [], row["hw"] or [], strict=False)
        gaps = [sw - hw for sw, hw in pairs if sw is not None and hw is not None]
        least.append(min(gaps) if gaps else None)
    out: list[float | None] = []
    window: collections.deque = collections.deque()  # (row, gap), the gaps rising
    ahead = 0
    for row in rows:
        while ahead < len(rows) and rows[ahead]["t"] <= row["t"] + span_s:
            gap = least[ahead]
            if gap is not None:
                while window and window[-1][1] >= gap:
                    window.pop()
                window.append((ahead, gap))
            ahead += 1
        while window and rows[window[0][0]]["t"] < row["t"] - span_s:
            window.popleft()
        out.append(window[0][1] if window else None)
    return out


def reply_parts(row: dict, zero: float | None) -> list | None:
    """Where each reply of one tick spent its time, in milliseconds: ``to_loop`` from the
    kernel's time to the loop's, ``before_kernel`` the rest of the reply's time, and that rest
    split into ``bus`` and ``to_kernel`` where the adapter gave its time and ``zero`` is known.
    None for a reply with no times, and for a row with none at all."""
    if not row["reply"] or not row["sw"] or not row["seen"]:
        return None
    out: list[dict | None] = []
    for i, took in enumerate(row["reply"]):
        sw = row["sw"][i] if i < len(row["sw"]) else None
        seen = row["seen"][i] if i < len(row["seen"]) else None
        if took is None or sw is None or seen is None:
            out.append(None)
            continue
        to_loop = (seen - sw) * 1e3
        part = {"bus": None, "to_kernel": None, "before_kernel": took - to_loop, "to_loop": to_loop}
        hw = row["hw"][i] if row["hw"] and i < len(row["hw"]) else None
        if hw is not None and zero is not None:
            part["to_kernel"] = (sw - hw - zero) * 1e3
            part["bus"] = part["before_kernel"] - part["to_kernel"]
        out.append(part)
    return out if any(out) else None


def usual_parts(rows: list[dict]) -> list[dict]:
    """Each motor's usual time in each part: the median over the file, None where unknown."""
    width = max((len(r["parts"]) for r in rows if r.get("parts")), default=0)
    usual = []
    for i in range(width):
        parts = [r["parts"][i] for r in rows if r.get("parts") and i < len(r["parts"])]
        one = {}
        for name in PARTS:
            took = [p[name] for p in parts if p and p[name] is not None]
            one[name] = statistics.median(took) if took else None
        usual.append(one)
    return usual


def held_in(part: dict, usual: dict | None) -> str:
    """The part of a reply's time that is furthest over its usual time."""
    names = (
        ("bus", "to_kernel", "to_loop") if part["bus"] is not None else ("before_kernel", "to_loop")
    )
    return max(names, key=lambda name: part[name] - ((usual or {}).get(name) or 0.0))


def slow_replies(
    reply: list | None,
    usual: list,
    slow_ms: float,
    parts: list | None = None,
    usual_part: list | None = None,
) -> list[dict]:
    """The replies of one tick that took ``slow_ms`` over the motor's usual time, or did not
    come (``ms`` None), each with its motor counted from 1. With the tick's ``parts`` a slow
    reply also has its ``parts`` and the one that ``held`` it."""
    out = []
    for i, took in enumerate(reply or []):
        base = usual[i] if i < len(usual) else None
        if took is None:
            out.append({"motor": i + 1, "ms": None, "usual_ms": base})
        elif base is not None and took > base + slow_ms:
            row = {"motor": i + 1, "ms": round(took, 3), "usual_ms": round(base, 3)}
            part = parts[i] if parts and i < len(parts) else None
            if part:
                row["parts"] = {k: None if v is None else round(v, 3) for k, v in part.items()}
                row["held"] = held_in(part, usual_part[i] if usual_part else None)
            out.append(row)
    return out


def rest_of(row: dict, reply_wait_ms: float) -> float | None:
    """The part of a tick's time that is in no reply: the state it read, the controller, and
    the fault query of the ticks that send one. None where the row does not say: a row says
    only the least that the wait for a silent motor took (the module text has why)."""
    if row["work"] is None or not row["reply"] or None in row["reply"]:
        return None
    return row["work"] - sum(row["reply"])


def read_late(
    before: dict,
    row: dict,
    period_ms: float,
    usual: list,
    slow_ms: float,
    rest: tuple[float | None, float | None] = (None, None),
    usual_part: list | None = None,
) -> dict:
    """What the two rows around a late period say. ``ran_past_ms`` is how long after this
    tick's deadline the tick before it ended, ``late_ms`` how long after the deadline this tick
    started. ``rest`` is the rest of the tick before and the usual rest: it is kept, as
    ``rest``, where it took ``slow_ms`` longer than usual."""
    out: dict = {"late_ms": row["late"], "work_before_ms": before["work"], "rest": None}
    if row["late"] is None or before["work"] is None or before["late"] is None:
        return {**out, "reading": ["not said"], "ran_past_ms": None, "slow": []}
    ran_past = before["late"] + before["work"] - period_ms
    reading = []
    if ran_past > TOL_MS:
        reading.append("ran long")
    if row["late"] - max(ran_past, 0.0) > TOL_MS:
        reading.append("woke late")
    out.update(ran_past_ms=round(ran_past, 3), reading=reading or ["no trace"])
    out["slow"] = []
    if ran_past > TOL_MS:
        parts = before.get("parts")
        out["slow"] = slow_replies(before["reply"], usual, slow_ms, parts, usual_part)
    took, base = rest
    if ran_past > TOL_MS and took is not None and base is not None and took > base + slow_ms:
        out["rest"] = {"ms": round(took, 3), "usual_ms": round(base, 3)}
    return out


def with_wait(
    reply: list, usual: list, slow_ms: float, wait_ms: float, reply_wait_ms: float
) -> tuple[float, float]:
    """The time one tick spent on its replies, as measured and as it would have been with a
    wait of ``wait_ms``: the module text has the model. A reply that never came is taken as a
    silent motor, which costs the whole wait either way."""
    measured = modelled = held_until = 0.0
    for i, took in enumerate(reply):
        base = usual[i] if i < len(usual) and usual[i] is not None else 0.0
        if took is None:
            measured += reply_wait_ms
            modelled += wait_ms
            continue
        own = took
        if took > base + slow_ms:
            own = base
            held_until = max(held_until, measured + took)  # the hold-up ended with this reply
        seen = max(modelled + own, held_until)
        modelled += min(seen - modelled, wait_ms)
        measured += took
    return measured, modelled


def read_stamps(
    rows: list[dict], usual: list, usual_part: list, offset: float | None, slow_ms: float
) -> dict | None:
    """What the three times of the replies say over a whole file: how long a reply spent in
    each part, and every slow reply with the part that held it. None for a file without them."""
    parts = [p for r in rows if r["parts"] for p in r["parts"] if p]
    if not parts:
        return None
    out: dict = {"replies": len(parts), "adapter": sum(p["bus"] is not None for p in parts)}
    out["parts"] = {n: spread([p[n] for p in parts if p[n] is not None]) for n in PARTS}
    out["slow"], out["held"], out["unread"] = [], {}, 0
    for row in rows:
        for one in slow_replies(row["reply"], usual, slow_ms, row["parts"], usual_part):
            if one["ms"] is None:
                continue
            if "held" not in one:
                out["unread"] += 1
                continue
            unix = None if offset is None else round(offset + row["t"], 6)
            out["slow"].append({"tick": row["tick"], "t": row["t"], "unix": unix, **one})
            by_motor = out["held"].setdefault(one["held"], {})
            by_motor[f"J{one['motor']}"] = by_motor.get(f"J{one['motor']}", 0) + 1
    return out


def read_file(path: Path, args) -> dict:
    rows, offset, dropped = read_rows(path)
    if len(rows) < 2:
        raise ValueError(f"{path}: fewer than two loop rows")
    usual = usual_replies(rows)
    for row, zero in zip(rows, clock_zero(rows, args.clock_s), strict=True):
        row["parts"] = reply_parts(row, zero)
    usual_part = usual_parts(rows)
    timed = [r for r in rows if r["work"] is not None]
    rests = [x for x in (rest_of(r, args.reply_wait_ms) for r in timed) if x is not None]
    usual_rest = statistics.median(rests) if rests else None
    out: dict = {"file": str(path), "rows": len(rows), "dropped": dropped, "timed": len(timed)}
    out["seconds"] = round(rows[-1]["t"] - rows[0]["t"], 3)
    periods, late = [], []
    for before, row in itertools.pairwise(rows):
        if row["tick"] != before["tick"] + 1:
            continue  # across dropped rows there is no period
        period = (row["t"] - before["t"]) * 1e3
        periods.append(period)
        if period > args.late_ms:
            event = {"tick": row["tick"], "t": row["t"], "period_ms": round(period, 3)}
            event["unix"] = None if offset is None else round(offset + row["t"], 6)
            rest = (rest_of(before, args.reply_wait_ms), usual_rest)
            event.update(
                read_late(before, row, args.period_ms, usual, args.slow_ms, rest, usual_part)
            )
            late.append(event)
    if not periods:
        raise ValueError(f"{path}: no two rows of neighbouring ticks")
    out["periods"] = {**spread(periods), "count": len(periods)}
    out["over_bar"] = sum(p > args.bar_ms for p in periods)
    out["late"] = late
    readings: dict = {}
    for event in late:
        for name in event["reading"]:
            readings[name] = readings.get(name, 0) + 1
    out["readings"] = readings
    out["work"] = spread([r["work"] for r in timed])
    out["long_ticks"] = sum(r["work"] > args.period_ms for r in timed)
    out["replies"] = []
    for i, base in enumerate(usual):
        took = [r["reply"][i] for r in rows if r["reply"] and i < len(r["reply"])]
        came = [x for x in took if x is not None]
        row = {"motor": i + 1, "none": len(took) - len(came), **(spread(came) or {})}
        row["slow"] = sum(x > base + args.slow_ms for x in came) if base is not None else 0
        out["replies"].append(row)
    out["stamps"] = read_stamps(rows, usual, usual_part, offset, args.slow_ms)
    out["waits"] = []
    for wait in args.wait_ms:
        long_ticks, longest = 0, 0.0
        for r in timed:
            if not r["reply"]:
                continue
            measured, modelled = with_wait(
                r["reply"], usual, args.slow_ms, wait, args.reply_wait_ms
            )
            work = r["work"] - measured + modelled
            long_ticks += work > args.period_ms
            longest = max(longest, work)
        tight = [m["motor"] for m in out["replies"] if m.get("p99") and m["p99"] > wait]
        out["waits"].append(
            {
                "wait_ms": wait,
                "long_ticks": long_ticks,
                "longest_ms": round(longest, 3),
                "under_p99_of": tight,
            }
        )
    return out


def clock(unix: float | None, t: float) -> str:
    """Local time of day, to the millisecond; the loop's own clock where the file has no pair."""
    if unix is None:
        return f"t={t:.3f}"
    whole = round(unix * 1e3)
    return time.strftime("%H:%M:%S", time.localtime(whole // 1000)) + f".{whole % 1000:03d}"


def motors(slow: list[dict], rest: dict | None = None) -> str:
    parts = []
    for row in slow:
        if row["ms"] is None:
            parts.append(f"J{row['motor']} none")
        elif "held" in row:
            split = ", ".join(
                f"{PARTS[name]} {took:.2f}"
                for name, took in row["parts"].items()
                if took is not None and (name != "before_kernel" or row["parts"]["bus"] is None)
            )
            parts.append(
                f"J{row['motor']} {row['ms']:.2f} ms (usual {row['usual_ms']:.2f}), "
                f"held {PARTS[row['held']]} ({split})"
            )
        else:
            parts.append(f"J{row['motor']} {row['ms']:.2f} ms (usual {row['usual_ms']:.2f})")
    if rest:
        parts.append(f"the rest of the tick {rest['ms']:.2f} ms (usual {rest['usual_ms']:.2f})")
    return ", ".join(parts) or "no reply stands out"


def show_stamps(stamps: dict | None, args) -> None:
    if stamps is None:
        return
    clock = "with the adapter's own clock"
    if stamps["adapter"] < stamps["replies"]:
        clock = f"{stamps['adapter']} of them with the adapter's own clock"
    print(f"  where a reply spent its time ({stamps['replies']} replies with times, {clock}):")
    for name, text in PARTS.items():
        took = stamps["parts"][name]
        if took is None or (name == "before_kernel" and stamps["adapter"] == stamps["replies"]):
            continue
        print(
            f"    {text}: {took['median']:.3f} ms at the median, {took['p99']:.3f} at p99, "
            f"{took['most']:.3f} at most"
        )
    if not stamps["adapter"]:
        print("    the adapter gave no time of its own: bus and adapter are not told apart")
    held = []
    for name, text in PARTS.items():
        by_motor = stamps["held"].get(name)
        if by_motor:
            names = ", ".join(f"{motor} {n}" for motor, n in sorted(by_motor.items()))
            held.append(f"{text} {sum(by_motor.values())} ({names})")
    text = f"  the replies over the usual by {args.slow_ms:g} ms were held: "
    text += "; ".join(held) or "none"
    if stamps["unread"]:
        text += f"; {stamps['unread']} more have no times"
    print(text)


def show(one: dict, args) -> None:
    spans = one["periods"]
    print(f"{one['file']}: {one['rows']} loop rows over {one['seconds']} s")
    if one["dropped"]:
        print(f"  the daemon dropped {one['dropped']} rows: no period is read across them")
    print(
        f"  periods: {spans['median']:.3f} ms at the median, {spans['p99']:.3f} at p99, "
        f"{spans['most']:.3f} at most; {len(one['late'])} over {args.late_ms:g} ms, "
        f"{one['over_bar']} over the bar of {args.bar_ms:g} ms"
    )
    if not one["timed"]:
        print("  this file has no `late`, `work` and `reply`: a daemon before those fields.")
        print("  Why a period was late is not in it.")
    else:
        work = one["work"]
        print(
            f"  a tick took {work['median']:.3f} ms at the median, {work['p99']:.3f} at p99, "
            f"{work['most']:.3f} at most; {one['long_ticks']} took longer than a period"
        )
        for row in one["replies"]:
            if "median" not in row:
                print(f"  J{row['motor']}: no reply in this file")
                continue
            print(
                f"  J{row['motor']} replied in {row['median']:.3f} ms at the median, "
                f"{row['p99']:.3f} at p99, {row['most']:.3f} at most; "
                f"{row['slow']} over the usual by {args.slow_ms:g} ms, {row['none']} not at all"
            )
        show_stamps(one["stamps"], args)
        counts = ", ".join(f"{name} {n}" for name, n in sorted(one["readings"].items()))
        print(f"  the late periods: {counts or 'none'}")
    for event in one["late"][:SHOWN]:
        text = f"  {clock(event['unix'], event['t'])} tick {event['tick']}: "
        text += f"{event['period_ms']:.2f} ms, {' and '.join(event['reading'])}"
        if event["ran_past_ms"] is not None:
            text += f" (started {event['late_ms']:.2f} ms late; the tick before took "
            text += f"{event['work_before_ms']:.2f} ms"
            if "ran long" in event["reading"]:
                text += f": {motors(event['slow'], event['rest'])}"
            text += ")"
        print(text)
    if len(one["late"]) > SHOWN:
        print(f"  and {len(one['late']) - SHOWN} more late periods")
    if one["waits"]:
        print("  a shorter wait, if it ended exactly at its time (the module text has the model):")
    for row in one["waits"]:
        text = (
            f"  with a wait of {row['wait_ms']:g} ms: {row['long_ticks']} ticks longer than a "
            f"period (measured {one['long_ticks']}), the longest {row['longest_ms']:.3f} ms"
        )
        if row["under_p99_of"]:
            names = ", ".join(f"J{m}" for m in row["under_p99_of"])
            text += f"; UNDER the p99 of {names}: too short"
        print(text)


def run(args) -> dict:
    files = [read_file(Path(p).expanduser(), args) for p in args.telemetry]
    for one in files:
        show(one, args)
    readings: dict = {}
    held: dict = {}
    for one in files:
        for name, n in one["readings"].items():
            readings[name] = readings.get(name, 0) + n
        for name, by_motor in ((one["stamps"] or {}).get("held") or {}).items():
            held[name] = held.get(name, 0) + sum(by_motor.values())
    summary = {
        "files": len(files),
        "rows": sum(one["rows"] for one in files),
        "late": sum(len(one["late"]) for one in files),
        "over_bar": sum(one["over_bar"] for one in files),
        "longest_ms": max(one["periods"]["most"] for one in files),
        "long_ticks": sum(one["long_ticks"] for one in files),
        "readings": readings,
        "held": held,
    }
    if args.out:
        out = Path(args.out).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "x") as f:
            json.dump({"summary": summary, "files": files}, f, indent=1)
        summary["out"] = str(out)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = TokenArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--telemetry", action="append", required=True, metavar="FILE")
    parser.add_argument("--period_ms", type=float, default=5.0, help="the loop's period")
    parser.add_argument("--late_ms", type=float, default=5.5, help="a period over this is late")
    parser.add_argument("--bar_ms", type=float, default=7.5, help="the bar for a period")
    parser.add_argument("--slow_ms", type=float, default=1.0, help="a reply this much over usual")
    parser.add_argument("--wait_ms", type=float, action="append", default=[], metavar="W")
    parser.add_argument("--reply_wait_ms", type=float, default=3.0, help="the file's own wait")
    parser.add_argument(
        "--clock_s",
        type=float,
        default=1.0,
        help="the adapter's clock is set against the system's over this long each side",
    )
    parser.add_argument("--out", help="every late period and number, JSON; never overwritten")
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    positive = (args.period_ms, args.late_ms, args.bar_ms, args.slow_ms, args.reply_wait_ms)
    positive += (args.clock_s,)
    if min(positive) <= 0 or any(w <= 0 for w in args.wait_ms):
        parser.error("every time must be over 0")
    try:
        print("TICKS_OK " + json.dumps(run(args)), flush=True)
        return 0
    except Exception as exc:  # noqa: BLE001 -- every failure must still print a token
        print("TICKS_FAIL " + json.dumps({"reason": f"{type(exc).__name__}: {exc}"}), flush=True)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    os._exit(main())
