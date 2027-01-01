"""The inference delay that the forwards of a rehearsal ask for, from the policy server's log.

Standard library only:

    python3 scripts/real_delay_rule.py --log ~/data/.../server.log --rows_per_s 15

The pi0.5 server prints a line "FORWARD ... rows=N ms=T ..." for every forward: fields of
``name=value``, of which this read needs ``rows`` and ``ms``, in any place (a server may put
the time of day before them as ``t=``, which the summary hands on). Under ``--background`` a
chunk is due ``--infer_delay`` D calls after its observation, and a forward that takes longer
makes the arm stand until it is done. The rule for D: the longest forward of at least
``--min_forwards`` (500), plus ``--margin_ms`` (30), in whole rows of the loop's rate
(``--rows_per_s``: the control rate times the dilation), and never under ``--min_rows`` (3).

Every FORWARD line of every ``--log`` counts but the first ``--skip`` of each file (for a
server whose log starts with a warm-up). ``--rows N`` then keeps only the forwards of N rows:
the arm's loop forwards one row, and a log that a simulator read shared holds forwards of
several, which take longer and say nothing about the arm. ``by_rows`` in the summary counts
the forwards of each size before that choice. A forward that ran beside a perception call is
in the log too and is slower. The arm stands during such a call and the chunk waits for it,
so these forwards need no longer delay; they make this read err towards a longer one. The
summary lists the five longest with their file and line, to tell such a forward from the rest.

Prints DELAY_OK or DELAY_FAIL with a JSON summary on every exit path and exits through
os._exit. DELAY_FAIL means too few forwards, or a log that could not be read; the summary then
still holds the delay that the forwards it found ask for.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import traceback
from pathlib import Path

FORWARD = "FORWARD"


class TokenArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        print("DELAY_FAIL " + json.dumps({"reason": f"usage: {message}"}), flush=True)
        os._exit(2)


def build_parser() -> argparse.ArgumentParser:
    parser = TokenArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--log", action="append", required=True, help="a policy server's log")
    parser.add_argument("--rows_per_s", type=float, required=True)
    parser.add_argument("--margin_ms", type=float, default=30.0)
    parser.add_argument("--min_rows", type=int, default=3)
    parser.add_argument("--min_forwards", type=int, default=500)
    parser.add_argument("--skip", type=int, default=0, help="FORWARD lines to leave out per file")
    parser.add_argument("--rows", type=int, default=None, help="count only forwards of N rows")
    parser.add_argument("--out", default=None)
    return parser


def forward_of(line: str) -> tuple[int, float, str | None] | None:
    """(rows, ms, the server's time or None) of a FORWARD line, None for any other line."""
    words = line.split()
    if not words or words[0] != FORWARD:
        return None
    fields = dict(word.split("=", 1) for word in words[1:] if "=" in word)
    try:
        rows, ms = int(fields["rows"]), float(fields["ms"])
    except (KeyError, ValueError):
        return None
    if rows < 1 or not math.isfinite(ms) or ms < 0:
        return None
    return rows, ms, fields.get("t")


def forwards(text: str) -> list[tuple[int, int, float, str | None]]:
    """(line number from 1, rows, ms, time) of every FORWARD line of a server's log."""
    found = []
    for number, line in enumerate(text.splitlines(), start=1):
        forward = forward_of(line)
        if forward is not None:
            found.append((number, *forward))
    return found


def percentile(values, q: float) -> float:
    xs = sorted(values)
    pos = (len(xs) - 1) * q / 100.0
    lo = math.floor(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def delay_rows(longest_ms: float, rows_per_s: float, margin_ms: float, min_rows: int) -> int:
    """The rule: the longest forward plus the margin, in whole rows, at least ``min_rows``."""
    rows = math.ceil((longest_ms + margin_ms) * rows_per_s / 1e3 - 1e-9)
    return max(int(min_rows), rows)


def longest(forward) -> dict:
    log, line, rows, ms, at = forward
    entry = {"log": log, "line": line, "rows": rows, "ms": ms}
    return entry if at is None else {**entry, "t": at}


def read(args) -> dict:
    found = []
    for path in args.log:
        text = Path(path).expanduser().read_text(errors="replace")
        found += [(str(path), *forward) for forward in forwards(text)[args.skip :]]
    by_rows: dict[str, int] = {}
    for forward in found:
        by_rows[str(forward[2])] = by_rows.get(str(forward[2]), 0) + 1
    if args.rows is not None:
        found = [forward for forward in found if forward[2] == args.rows]
    ms = [forward[3] for forward in found]
    summary = {
        "logs": len(args.log),
        "forwards": len(ms),
        "min_forwards": args.min_forwards,
        "rows_per_s": args.rows_per_s,
        "margin_ms": args.margin_ms,
        "rows": args.rows,
        "by_rows": dict(sorted(by_rows.items(), key=lambda item: int(item[0]))),
        "ms": None,
        "delay_rows": None,
        "delay_ms": None,
        "longest": [longest(forward) for forward in sorted(found, key=lambda f: -f[3])[:5]],
    }
    if ms:
        summary["ms"] = {
            "p50": round(percentile(ms, 50), 1),
            "p99": round(percentile(ms, 99), 1),
            "max": round(max(ms), 1),
        }
        rows = delay_rows(max(ms), args.rows_per_s, args.margin_ms, args.min_rows)
        summary["delay_rows"] = rows
        summary["delay_ms"] = round(1e3 * rows / args.rows_per_s, 1)
    summary["pass"] = len(ms) >= args.min_forwards
    if not summary["pass"]:
        summary["reason"] = f"{len(ms)} forwards, the rule asks for {args.min_forwards}"
    return summary


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.rows_per_s <= 0 or args.margin_ms < 0 or args.min_rows < 0 or args.skip < 0:
        parser.error("--rows_per_s must be over 0; --margin_ms, --min_rows, --skip not negative")
    if args.min_forwards < 1:
        parser.error("--min_forwards must be at least 1")
    if args.rows is not None and args.rows < 1:
        parser.error("--rows must be at least 1")
    try:
        summary = read(args)
        if args.out:
            out = Path(args.out).expanduser()
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(summary, indent=2))
        token = "DELAY_OK " if summary["pass"] else "DELAY_FAIL "
        print(token + json.dumps(summary), flush=True)
        return 0 if summary["pass"] else 1
    except KeyboardInterrupt:
        print("DELAY_FAIL " + json.dumps({"reason": "interrupted"}), flush=True)
        return 1
    except Exception as exc:  # noqa: BLE001 -- every failure must still print a token
        print("DELAY_FAIL " + json.dumps({"reason": f"{type(exc).__name__}: {exc}"}), flush=True)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    os._exit(main())
