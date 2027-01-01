"""What the picture age of a played row needs, noted by the real loop, and the age itself.

The policy plans from a picture, and the arm plays the plan later. The picture age of a played
row is the time from the capture of the frames behind the row's chunk to the moment the arm's
plan reaches the row. It is the loop's control delay as the arm sees it, in one number: the
camera, the frame's way to the policy call, the calls the chunk waits for its forward, and the
row's way to the arm all add to it.

``LoopRecord`` keeps one row per policy call. The real env and the policy's wrapper note, on
the client's monotonic clock:

- ``seen``: the arrival stamps of the two frames the next call reads;
- ``called``: the call's start and end, the server's time in it and ``obs_calls``, the calls
  since the observation behind the served action (``DelayLine.obs_calls`` of the policy
  server);
- ``pushed``: when the call's row went out, how far ahead of the arm's clock it is due, and
  that due time on the arm's clock (what the plan holds);
- ``ticked``: the tick's duration and whether a perception call ran in it.

``ages`` joins the rows: row i plays a chunk forwarded from the frames of row i - obs_calls.
The age is taken per camera and for the older of the two frames (``oldest``), each camera with
its own time from the capture to the arrival stamp (``CAMERA_S``). A chunk is a run
of rows whose ``obs_calls`` counts up by one; its first row is the youngest it plays and its
last row the oldest. A row whose span holds a perception call stands apart (``look``): the arm
stands still then, and the chunk in flight waits the whole look.

Stdlib only, and nothing here reads a clock.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from maker_arm_lab.real.latency import percentile

VERSION = 1
CAMERA_S = {"overhead": 0.052, "wrist": 0.036}
"""From the kernel's stamp of a frame to its arrival stamp, after the decoding, at p50 on the
Jetson Thor (MJPG at 30 Hz), each camera at the size the loop opens it with: 52 ms for the
overhead camera's 1080p frame (57 ms at p99, 2026-12-31) and 36 ms for the wrist camera's
640x480 frame (40 ms at p99, 2027-01-01). ``scripts/real_camera_stamps.py --size`` measures
it again."""
LEAD_S = 0.04
"""What a record without its own ``lead_s`` is read with: ``real.arm.STREAM_LEAD_S`` of the
daemon's client, which plays every row this much after its due time."""
WAIT_MS = 2.0
"""A call that took the server longer waited for a forward (``real.pacing.FORWARD_MS``)."""
CAMERAS = ("overhead", "wrist")


class LoopRecord:
    """One row per policy call of a run, kept in memory. ``write`` saves them as JSON lines."""

    def __init__(self, period_s: float, lead_s: float | None = None):
        self.header = {
            "type": "loop_record",
            "version": VERSION,
            "period_s": float(period_s),
            "lead_s": None if lead_s is None else float(lead_s),
        }
        self.rows: list[dict] = []
        self._seen: tuple[int | None, int | None] = (None, None)

    def seen(self, overhead_ns: int, wrist_ns: int) -> None:
        """The arrival stamps of the frames now in the observation. The last one before a call
        is the call's."""
        self._seen = (int(overhead_ns), int(wrist_ns))

    def called(
        self, start_ns: int, end_ns: int, policy_ms: float | None, obs_calls: int | None
    ) -> None:
        """A policy call that came back: a new row."""
        self.rows.append(
            {
                "start_ns": int(start_ns),
                "end_ns": int(end_ns),
                "overhead_ns": self._seen[0],
                "wrist_ns": self._seen[1],
                "policy_ms": None if policy_ms is None else float(policy_ms),
                "obs_calls": None if obs_calls is None else int(obs_calls),
                "push_ns": None,
                "ahead_s": None,
                "due_s": None,
                "tick_s": None,
                "look": None,
            }
        )

    def pushed(self, push_ns: int, ahead_s: float, due_s: float | None = None) -> None:
        """The last call's row went out at ``push_ns``, due ``ahead_s`` after the arm's clock
        at that moment, which is ``due_s`` on that clock. A push with no call before it (the
        teacher drives) is no row's."""
        row = self.rows[-1] if self.rows else None
        if row is not None and row["push_ns"] is None:
            row["push_ns"], row["ahead_s"] = int(push_ns), float(ahead_s)
            row["due_s"] = None if due_s is None else float(due_s)

    def ticked(self, duration_s: float, look: bool) -> None:
        """The tick that held the last call is over. A perception call in it ran before the
        call: the loop looks, then asks the policy, then steps."""
        if self.rows and self.rows[-1]["tick_s"] is None:
            self.rows[-1]["tick_s"], self.rows[-1]["look"] = float(duration_s), bool(look)

    def write(self, path) -> Path:
        path = Path(path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(self.header), *(json.dumps(row) for row in self.rows)]
        path.write_text("\n".join(lines) + "\n")
        return path


def read(path) -> tuple[dict, list[dict]]:
    """The header and the rows of a record file. ValueError on another kind of file."""
    lines = [line for line in Path(path).expanduser().read_text().splitlines() if line.strip()]
    header = json.loads(lines[0]) if lines else {}
    if header.get("type") != "loop_record" or header.get("version") != VERSION:
        raise ValueError(f"{path} is no loop record of version {VERSION}")
    return header, [json.loads(line) for line in lines[1:]]


def camera_times(camera_s: float | Mapping[str, float] | None = None) -> dict[str, float]:
    """Each camera's time from the capture to the arrival stamp: ``CAMERA_S``, one number for
    both cameras, or a table by camera (a camera it leaves out keeps its own of ``CAMERA_S``)."""
    if camera_s is None:
        return dict(CAMERA_S)
    if isinstance(camera_s, Mapping):
        unknown = sorted(set(camera_s) - set(CAMERAS))
        if unknown:
            raise ValueError(f"no camera of the loop is called {', '.join(unknown)}")
        return {name: float(camera_s.get(name, CAMERA_S[name])) for name in CAMERAS}
    return {name: float(camera_s) for name in CAMERAS}


def ages(
    rows: Sequence[dict],
    lead_s: float = LEAD_S,
    camera_s: float | Mapping[str, float] | None = None,
) -> tuple[list[dict], dict]:
    """The picture age of every row that can have one, and the count of those that cannot.

    ``camera_s`` is what ``camera_times`` reads: nothing for the rig's measured times, one
    number for both cameras, or a table by camera.

    Each aged row is {"row", "obs_calls", "policy_ms", "first", "last", "look", "push_gap_s",
    "due_gap_s", "age_s": {camera: s}, "oldest": camera, "parts_s": {...}}. ``push_gap_s`` is
    the time since the push of the call before, None after a call with no push and on a tick
    with a perception call; ``due_gap_s`` is the same between the two rows' due times, which
    is what the plan holds: on the arm's clock where the record has ``due_s``, and else from
    the pushes and how far ahead each row was due (the arm's clock is read with an error of
    some ms at each push, which only the first of the two sees).
    ``age_s`` holds each camera's and ``oldest``, the age of the frame captured first, which
    the row's ``oldest`` names (the overhead camera's where both are as old). ``parts_s``
    splits that frame's age: ``camera`` (its camera's time), ``frame`` (the frame's arrival to
    the start of its call), ``delay`` (that call's start to the start of this row's call) and
    ``row`` (this call's start to the row's due time, ``lead_s`` included).

    Left out and counted: ``no_reply`` (the server did not say ``obs_calls``), ``no_chunk``
    (before a row's first chunk), ``no_push`` (no row went out after the call) and
    ``no_source`` (the call of the observation is not in the record, or has no frame stamp)."""
    out: list[dict] = []
    skipped = {"no_reply": 0, "no_chunk": 0, "no_push": 0, "no_source": 0}
    camera = camera_times(camera_s)
    for i, row in enumerate(rows):
        k = row.get("obs_calls")
        if k is None:
            skipped["no_reply"] += 1
            continue
        if k < 0:
            skipped["no_chunk"] += 1
            continue
        if row.get("push_ns") is None:
            skipped["no_push"] += 1
            continue
        source = rows[i - k] if i - k >= 0 else None
        if source is None or any(source.get(f"{name}_ns") is None for name in CAMERAS):
            skipped["no_source"] += 1
            continue
        due_ns = row["push_ns"] + 1e9 * (row["ahead_s"] + lead_s)
        age = {name: (due_ns - source[f"{name}_ns"]) / 1e9 + camera[name] for name in CAMERAS}
        oldest = max(CAMERAS, key=age.get)
        age["oldest"] = age[oldest]
        before = rows[i - 1].get("obs_calls") if i else None
        pushed = rows[i - 1].get("push_ns") if i else None
        gap = None if pushed is None or row.get("look") else (row["push_ns"] - pushed) / 1e9
        due_gap = None if gap is None else _due_gap(rows[i - 1], row, gap)
        out.append(
            {
                "row": i,
                "obs_calls": k,
                "policy_ms": row.get("policy_ms"),
                "first": before is None or before < 0 or k != before + 1,
                "last": False,
                # Rows i - k + 1 to i ran between the observation and this row.
                "look": any(bool(r.get("look")) for r in rows[i - k + 1 : i + 1]),
                "push_gap_s": gap,
                "due_gap_s": due_gap,
                "age_s": age,
                "oldest": oldest,
                "parts_s": {
                    "camera": camera[oldest],
                    "frame": (source["start_ns"] - source[f"{oldest}_ns"]) / 1e9,
                    "delay": (row["start_ns"] - source["start_ns"]) / 1e9,
                    "row": (due_ns - row["start_ns"]) / 1e9,
                },
            }
        )
    for aged, after in zip(out, [*out[1:], None]):
        aged["last"] = after is None or after["first"] or after["row"] != aged["row"] + 1
    return out, skipped


def _due_gap(before: dict, row: dict, push_gap: float) -> float:
    if before.get("due_s") is not None and row.get("due_s") is not None:
        return row["due_s"] - before["due_s"]
    return push_gap + row["ahead_s"] - before["ahead_s"]


def _block(values: Sequence[float], digits: int = 3) -> dict:
    if not values:
        return {"n": 0, "p50": None, "p95": None, "p99": None, "max": None}
    return {
        "n": len(values),
        "p50": round(percentile(values, 50), digits),
        "p95": round(percentile(values, 95), digits),
        "p99": round(percentile(values, 99), digits),
        "max": round(max(values), digits),
    }


def _ages_block(aged: Sequence[dict]) -> dict:
    return {name: _block([a["age_s"][name] for a in aged]) for name in ("oldest", *CAMERAS)}


def summary(aged: Sequence[dict], skipped: dict, period_s: float | None = None) -> dict:
    """The read of a record: the ages of the first and of the last row of every chunk and of
    all rows, in s, over the rows with no look in their span; the same first rows with a look
    apart; ``obs_calls`` of the first and last rows (the delay as served, in calls); the
    median of each part of a first row's age, and how many first rows had each camera's frame
    as their oldest (``first_row_oldest``); ``push_gap_s``, the time from one row's push to
    the next on the ticks with no perception call, and with ``period_s`` how far that is off
    the period (``push_off_ms``); ``due_gap_s`` and ``due_off_ms``, the same between the rows'
    due times (equal to the pushes' where each row is due one period after its push, and what
    bar A3 of the loop design reads); and the calls that waited for a forward, in ms of
    the server's time: ``late_forward_ms`` at the first row of a chunk that was due some calls
    after its observation (the delay was too short for that forward, and the arm stood for
    it), ``at_once_ms`` at a chunk taken in its own call (the first after a reset)."""
    moving = [a for a in aged if not a["look"]]
    first = [a for a in moving if a["first"]]
    last = [a for a in moving if a["last"]]
    waited = [a for a in aged if a["first"] and (a["policy_ms"] or 0.0) > WAIT_MS]
    gaps = [a["push_gap_s"] for a in aged if a["push_gap_s"] is not None]
    dues = [a["due_gap_s"] for a in aged if a["due_gap_s"] is not None]
    return {
        "rows": len(aged) + sum(skipped.values()),
        "aged": len(aged),
        "skipped": dict(skipped),
        "chunks": sum(a["first"] for a in aged),
        "first_row_s": _ages_block(first),
        "last_row_s": _ages_block(last),
        "all_rows_s": _ages_block(moving),
        "first_row_after_look_s": _ages_block([a for a in aged if a["look"] and a["first"]]),
        "obs_calls": {
            "first": _block([a["obs_calls"] for a in first], 1),
            "last": _block([a["obs_calls"] for a in last], 1),
        },
        "push_gap_s": _block(gaps, 4),
        "push_off_ms": (
            None if period_s is None else _block([1e3 * abs(g - period_s) for g in gaps], 2)
        ),
        "due_gap_s": _block(dues, 4),
        "due_off_ms": (
            None if period_s is None else _block([1e3 * abs(g - period_s) for g in dues], 2)
        ),
        "late_forward_ms": _block([a["policy_ms"] for a in waited if a["obs_calls"] > 0], 1),
        "at_once_ms": _block([a["policy_ms"] for a in waited if a["obs_calls"] == 0], 1),
        "first_row_parts_s": {
            part: (round(percentile([a["parts_s"][part] for a in first], 50), 3) if first else None)
            for part in ("camera", "frame", "delay", "row")
        },
        "first_row_oldest": {name: sum(a["oldest"] == name for a in first) for name in CAMERAS},
    }
