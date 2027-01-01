"""The picture age of the rows a real run played, from its loop record.

    PYTHONPATH=$PWD/source .venv/bin/python scripts/real_loop_age.py \\
        --record ~/data/maker-arm-rig-view/usb_cam/run9/first/loop.jsonl \\
        --bar_first_s 0.50 --bar_last_s 0.80 --out /tmp/age.json

The picture age of a played row is the time from the capture of the frames behind the row's
chunk to the moment the arm's plan reaches the row (``maker_arm_lab.real.loop_record``). A
record is what ``scripts/real_eval_heap.py --loop_record`` writes, on the real arm or on the
simulated one. Several ``--record`` files are read as one set of rows, each joined on its own.

The read is over the rows with no perception call between the observation and the row: the
ages of the first and of the last row of every chunk, and of all rows, each for the older of the
two frames (``oldest``) and per camera. It also says how evenly the rows went out
(``push_gap_s``, ``push_off_ms``), how evenly they are due in the plan (``due_gap_s``,
``due_off_ms``: the same numbers unless the run had ``--row_grid``) and which calls waited
for a late forward.

A frame's arrival stamp is behind its capture by its camera's time: the rig's measured 52 ms for
the overhead camera and 36 ms for the wrist camera (``loop_record.CAMERA_S``). ``--camera_ms``
sets it for both cameras and ``--wrist_camera_ms`` for the wrist camera alone. ``--lead_ms`` is
what the arm's client plays a row behind its due time (the default is the record's own, or
40 ms).

With ``--bar_first_s`` or ``--bar_last_s`` the 95th percentile of the oldest frame's age at the
first or the last rows must not be over the bar. Prints AGE_OK or AGE_FAIL with a JSON summary
on every exit path and exits through os._exit. ``--out`` gets the summary and every aged row.
"""

from __future__ import annotations

import argparse
import json
import os
import traceback
from pathlib import Path


class TokenArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        print("AGE_FAIL " + json.dumps({"reason": f"usage: {message}"}), flush=True)
        os._exit(2)


def build_parser() -> argparse.ArgumentParser:
    parser = TokenArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--record", action="append", required=True, help="a loop record file")
    parser.add_argument("--camera_ms", type=float, default=None, help="both cameras")
    parser.add_argument("--wrist_camera_ms", type=float, default=None, help="the wrist camera")
    parser.add_argument("--lead_ms", type=float, default=None)
    parser.add_argument("--bar_first_s", type=float, default=None)
    parser.add_argument("--bar_last_s", type=float, default=None)
    parser.add_argument("--out", default=None)
    return parser


def judge(summary: dict, bar_first_s: float | None, bar_last_s: float | None) -> list[str]:
    """Why the read fails, in words: no aged row, or a bar that the 95th percentile is over."""
    reasons = []
    if not summary["aged"]:
        reasons.append("no row has an age: " + json.dumps(summary["skipped"]))
    for name, bar in (("first_row_s", bar_first_s), ("last_row_s", bar_last_s)):
        if bar is None:
            continue
        p95 = summary[name]["oldest"]["p95"]
        if p95 is None:
            reasons.append(f"{name} has no row to hold to its bar of {bar:.2f} s")
        elif p95 > bar:
            reasons.append(f"{name} p95 {p95:.3f} s is over its bar of {bar:.2f} s")
    return reasons


def run(args) -> tuple[dict, list[dict]]:
    from maker_arm_lab.real import loop_record

    camera_s = loop_record.camera_times(None if args.camera_ms is None else args.camera_ms / 1e3)
    if args.wrist_camera_ms is not None:
        camera_s["wrist"] = args.wrist_camera_ms / 1e3
    aged: list[dict] = []
    skipped: dict = {}
    leads, periods = [], set()
    for path in args.record:
        header, rows = loop_record.read(path)
        lead_s = header.get("lead_s") if args.lead_ms is None else args.lead_ms / 1e3
        lead_s = loop_record.LEAD_S if lead_s is None else lead_s
        leads.append(lead_s)
        periods.add(header.get("period_s"))
        part, left = loop_record.ages(rows, lead_s=lead_s, camera_s=camera_s)
        aged += [{"record": str(path), **a} for a in part]
        for key, n in left.items():
            skipped[key] = skipped.get(key, 0) + n
    # Records of different loop rates have no one period to hold the pushes to.
    period_s = periods.pop() if len(periods) == 1 else None
    summary = loop_record.summary(aged, skipped, period_s)
    summary["period_s"] = period_s
    summary["records"] = len(args.record)
    summary["camera_s"], summary["lead_s"] = camera_s, sorted(set(leads))
    summary["bars_s"] = {"first_row": args.bar_first_s, "last_row": args.bar_last_s}
    summary["fails"] = judge(summary, args.bar_first_s, args.bar_last_s)
    summary["pass"] = not summary["fails"]
    return summary, aged


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    for name in ("camera_ms", "wrist_camera_ms", "lead_ms", "bar_first_s", "bar_last_s"):
        value = getattr(args, name)
        if value is not None and value < 0:
            parser.error(f"--{name} must not be negative")
    try:
        summary, aged = run(args)
        if args.out:
            out = Path(args.out).expanduser()
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({**summary, "aged_rows": aged}, indent=2))
        token = "AGE_OK " if summary["pass"] else "AGE_FAIL "
        print(token + json.dumps(summary), flush=True)
        return 0 if summary["pass"] else 1
    except KeyboardInterrupt:
        print("AGE_FAIL " + json.dumps({"reason": "interrupted"}), flush=True)
        return 1
    except Exception as exc:  # noqa: BLE001 -- every failure must still print a token
        print("AGE_FAIL " + json.dumps({"reason": f"{type(exc).__name__}: {exc}"}), flush=True)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    os._exit(main())
