"""A run through ``maker-arm-cli serve --telemetry`` as a session log.

On the real arm the tracking controller runs inside the serve daemon, under ROS 2, and the lab
never opens the bus. The daemon writes every tick of its loop and of the controller as JSON
Lines (maker-arm-rs ``crates/maker-arm-cli/src/telemetry.rs``): a header, then ``l`` (a loop
tick), ``t`` (a tracking tick), ``d`` (one drain: a clock pair and both rings' dropped counts)
and ``m`` (a mode change). The run script writes a marks file beside it: one row per plan
segment with its start and end in ``time.time_ns()``, the clock of the daemon's pairs.

``convert`` joins the two into the HDF5 log of ``real.telemetry.TelemetryLog``, column for
column what ``scripts/real_session.py`` writes, so the identification, the motion read and
the residual training read a daemon run with no change. Differences a reader can see:

- ``clock_pairs`` holds (unix ns, SDK ``t``), not (monotonic ns, ``t``), and the ``clock``
  attr says ``unix``.
- The segments are on the SDK clock through the smallest (unix - ``t``) of the drains: a
  pair is written after its drain, so the smallest one has the least delay.
- ``sdk_revision`` is the daemon's version and digest: the header carries no git commit.
- ``late_ticks`` counts steps over 1.5 nominal periods as in every session log. On the real
  bus the loop runs under its nominal rate (seven serial round trips per tick), so that
  count is a report, not a bar (owner decision 2026-11-29).

numpy, h5py and the stdlib only.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from maker_arm_lab.real.telemetry import TelemetryLog

ROW = 7
"""Motors in a loop row: six arm joints and the gripper."""
CHUNK_TICKS = 200
"""Loop ticks per ``TelemetryLog.append``: one clock pair a second, as the session runner."""
SCALAR_LOOP = ("t", "tick", "clamped", "late", "work")
"""What a loop row holds once. ``late`` and ``work`` (how long after its deadline the tick
started, and how long it took, in seconds) came with maker-arm-rs 66, so an older file has
neither. Every other key holds one value per motor."""
SCALAR_TRK = ("tick_t", "gate", "residual_skips")
FAULT_MASK = 0xFFFF
"""The session log keeps ``fault_bits`` as uint16."""
SEGMENT_KINDS = ("hold", "traj", "prompt", "approach")


def _wide(rows: list[dict], key: str, width: int) -> np.ndarray:
    """One (N, width) float column. A missing entry (a null, or a short row: a released
    gripper has no command) is NaN."""
    out = np.full((len(rows), width), np.nan)
    for k, row in enumerate(rows):
        values = row.get(key) or []
        for j, v in enumerate(values[:width]):
            if v is not None:
                out[k, j] = v
    return out


def read_telemetry(path) -> dict:
    """The daemon's telemetry file: ``header``, ``loop`` and ``trk`` (the rows as written),
    ``drains`` (each with ``loop_rows`` and ``trk_rows``, the row counts when it was written)
    and ``modes``. A last line that the daemon's exit cut is dropped; any other bad line
    raises ValueError with its number."""
    out = {"header": None, "loop": [], "trk": [], "drains": [], "modes": []}
    lines = Path(path).read_text().splitlines()
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as err:
            if number == len(lines):
                break
            raise ValueError(f"{path}: line {number} is not JSON ({err})") from err
        kind = row.get("k") if isinstance(row, dict) else None
        if kind == "header":
            out["header"] = row
        elif kind == "l":
            out["loop"].append(row)
        elif kind == "t":
            out["trk"].append(row)
        elif kind == "d":
            out["drains"].append(
                {**row, "loop_rows": len(out["loop"]), "trk_rows": len(out["trk"])}
            )
        elif kind == "m":
            out["modes"].append(row)
        else:
            raise ValueError(f"{path}: line {number} has no known kind (k = {kind!r})")
    if out["header"] is None:
        raise ValueError(f"{path}: no header line")
    if not out["loop"]:
        raise ValueError(f"{path}: no loop tick")
    return out


def clock_offset(drains: list[dict]) -> tuple[float, float]:
    """(offset, spread) in seconds: unix time less the SDK ``t``, the smallest over the
    drains, and how far the largest lies above it."""
    pairs = [(d["unix_ns"] * 1e-9, d["t"]) for d in drains if d.get("t") is not None]
    if not pairs:
        raise ValueError("no drain carries a clock pair")
    diff = np.array([u - t for u, t in pairs])
    return float(diff.min()), float(diff.max() - diff.min())


def _loop_columns(rows: list[dict]) -> dict:
    cols = {
        "t": np.array([r["t"] for r in rows], dtype=np.float64),
        "tick": np.array([r["tick"] for r in rows], dtype=np.int64),
        "clamped": np.array([bool(r["clamped"]) for r in rows]),
    }
    for key in ("late", "work"):
        if key in rows[0]:
            cols[key] = np.array([r[key] for r in rows], dtype=np.float64)
    for key in rows[0]:
        if key in ("k", *SCALAR_LOOP):
            continue
        col = _wide(rows, key, ROW)
        if key == "fault_bits":
            col = np.nan_to_num(col).astype(np.int64) & FAULT_MASK
        cols[key] = col
    return cols


def _trk_columns(rows: list[dict]) -> dict:
    if not rows:
        return {}
    cols = {}
    for key in rows[0]:
        if key == "k":
            continue
        if key in SCALAR_TRK:
            cols[key] = np.array([r[key] for r in rows], dtype=np.float64)
        else:
            cols[key] = _wide(rows, key, len(rows[0][key]))
    return cols


def convert(telemetry_path, marks_path, out_path, attrs: dict | None = None) -> dict:
    """Write the session log ``out_path`` (which must not exist) from one telemetry file and
    its marks file; ``attrs`` are added to the log's (``lab_revision``, ...). Returns the
    counts: ``ticks``, ``trk``, ``segments``, ``dropped``, ``late_ticks``,
    ``max_interval_s``, ``clock_spread_s`` and ``cut`` (the marks' cut reason, or None).

    Raises ValueError for a pair of files that do not belong together (a segment outside the
    telemetry's span, or marks whose ``profile`` is not the daemon's), FileExistsError for an
    existing ``out_path``."""
    telemetry_path, marks_path, out_path = Path(telemetry_path), Path(marks_path), Path(out_path)
    tel = read_telemetry(telemetry_path)
    marks = json.loads(marks_path.read_text())
    header = tel["header"]
    loop, trk = _loop_columns(tel["loop"]), _trk_columns(tel["trk"])
    offset, spread = clock_offset(tel["drains"])
    t0, t1 = float(loop["t"][0]), float(loop["t"][-1])
    segments = []
    for k, seg in enumerate(marks.get("segments", [])):
        kind = seg.get("kind")
        if kind not in SEGMENT_KINDS:
            raise ValueError(f"{marks_path}: segment {k} has kind {kind!r}")
        start = seg["start_unix_ns"] * 1e-9 - offset
        end = seg["end_unix_ns"] * 1e-9 - offset
        if not (t0 - 1.0 <= start <= end <= t1 + 1.0):
            raise ValueError(
                f"{marks_path}: segment {k} ({seg.get('label', '')}) runs {start:.2f} to "
                f"{end:.2f} s on the daemon's clock, outside its ticks ({t0:.2f} to {t1:.2f} s): "
                "the marks are not this telemetry's"
            )
        segments.append((start, end, kind, str(seg.get("label", ""))))
    profile = header.get("profile") or {}
    if marks.get("profile") is not None and marks["profile"] != profile:
        raise ValueError(
            f"{marks_path}: the plan was checked against another profile than the daemon ran"
        )
    period = 1.0 / float(profile.get("control_rate_hz", 200.0))
    provenance = header.get("dynamics_provenance") or {}
    log_attrs = {
        "source": "daemon",
        "telemetry_path": str(telemetry_path),
        "marks_path": str(marks_path),
        "plan_path": str(marks.get("plan", "")),
        "interface": str(header.get("interface", "")),
        "controller": "tracking",
        "tracking_params": header.get("params") or {},
        "profile": profile,
        "dynamics": str(provenance.get("source", "")),
        "dynamics_provenance": provenance,
        "dynamics_path": str(header.get("dynamics_path", "")),
        "residual": str(header.get("residual_path") or ""),
        "rt": bool(header.get("rt", False)),
        "control_hz": 1.0 / period,
        "sdk_revision": f"maker-arm-cli {header.get('maker_arm_cli', '')} "
        f"digest {header.get('digest', '')}",
        "clock": "unix",
        "clock_spread_s": spread,
        "modes": [{"mode": m["mode"], "t": m["unix_ns"] * 1e-9 - offset} for m in tel["modes"]],
        "cut": marks.get("cut"),
        **(attrs or {}),
    }
    with TelemetryLog(out_path, log_attrs, period_s=period) as log:
        a = b = 0  # the loop and tracking rows already written
        pair = None  # the unix ns of the newest drain with rows
        dropped_loop = dropped_trk = 0
        for i, drain in enumerate(tel["drains"]):
            dropped_loop += int(drain.get("dropped_loop", 0))
            dropped_trk += int(drain.get("dropped_trk", 0))
            if drain.get("t") is not None:
                pair = drain["unix_ns"]
            last = i == len(tel["drains"]) - 1
            # The last chunk takes every row left: a cut file can end on rows with no drain.
            n = len(tel["loop"]) if last else drain["loop_rows"]
            m = len(tel["trk"]) if last else drain["trk_rows"]
            if pair is None or (n - a < CHUNK_TICKS and not last):
                continue
            ticks = {k: v[a:n] for k, v in loop.items()} | {"dropped": dropped_loop}
            rows = {k: v[b:m] for k, v in trk.items()} | {"dropped": dropped_trk}
            log.append(ticks, rows, mono_ns=pair)
            a, b, dropped_loop, dropped_trk = n, m, 0, 0
        for start, end, kind, label in segments:
            log.add_segment(start, end, kind, label)
        for label, text in (marks.get("records") or {}).items():
            log.record(label, text)
        summary = {
            "ticks": log.ticks,
            "trk": int(trk["tick_t"].shape[0]) if trk else 0,
            "segments": len(segments),
            "dropped": log.dropped,
            "late_ticks": log.late_ticks,
            "max_interval_s": log.max_interval_s,
            "clock_spread_s": spread,
            "cut": (marks.get("cut") or {}).get("reason"),
        }
    return summary
