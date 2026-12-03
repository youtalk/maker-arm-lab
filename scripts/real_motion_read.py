"""The motion reads of one session log (MS5 control plan task 9): jitter, sway, yield and flex,
the numbers the pre-registered adoption rules are judged on.

    .venv/bin/python scripts/real_motion_read.py --log ~/data/maker-arm-ms5/logs/s4.h5 \\
        --tag_log ~/data/maker-arm-ms5/tags/s4.jsonl --latency_ms 91 \\
        --rig ~/data/maker-arm-ms5/rig.json --pairs_out ~/data/maker-arm-ms5/s4_pairs.json \\
        --out ~/data/maker-arm-ms5/s4_motion.json

``--log`` is a session log of ``scripts/real_session.py``. ``--tag_log`` is the overhead
camera's gripper-tag log (``scripts/real_tag_log.py`` of the sensing plan) and
``--latency_ms`` (required with it) the sensing ledger's stamp p50: a frame's host time is its
``arrival_mono_ns`` less it. ``--rig`` is read as a plain JSON object, not through
``RigConfig``, for ``tag_offset`` (the tag centre in the ``grasp_center`` frame, m) and the
registered ``overhead_pos`` / ``overhead_quat`` (world from camera, (w, x, y, z)). With both
overhead keys the tag's world position is its ``cam_pos`` through that pose; otherwise the
logged ``pos``. The tip-side metrics (``tip_sway``, ``flex_share``) need a tag log and a rig
with ``tag_offset``; without one the read reports the motor side only and says why under
``tip_side``. ``--pairs_out`` writes the hold pairs (``real.motion.hold_pairs``) whenever a
tag log is given, ``{"schema", "log", "tag_log", "latency_ms", "pairs": [{"q", "tag_cam",
"start_t", "end_t", "label", "n_q", "n_tag"}]}``, the input of the sensing plan's
``register_base``. No output file is ever overwritten.

The output JSON (``--out``, schema ``maker-arm-lab/motion-read/4``; /3 adds ``hold_drift``,
/4 ``slow_pulse``):

- ``metrics``: name -> ``{"joints": [6] | null, "tip": float | null, "count": int,
  "excluded": int}`` for ``tracking_rms``, ``stop_sway``, ``hold_jitter``, ``hold_drift``
  (the largest over the holds: the bring-up's 2 mrad rule), ``free_residual_rms``,
  ``slow_pulse`` (the largest over the slow sweeps, per swept joint: the tracking error at
  the motor's torque ripple lines), ``yield_free_mm`` (transports, stops and holds: must read 0),
  ``yield_push_mm`` (prompts, the push tests), ``drag_free``, ``drag_push``, ``tip_sway`` and
  ``flex_share``. ``joints`` is one value per arm joint in URDF order (``link_002_joint`` ..
  ``link_007_joint``), ``tip`` the value pooled at the tip, ``count`` the segments behind it
  (the free rows, for ``free_residual_rms``), ``excluded`` the segments left out (a stop with
  a gap past ``max_gap_s``; for ``flex_share`` also a stop under the tag variance floor). A
  null is a value with no data (an empty window, or a metric without that side).
  ``flex_share`` pools as the sum of the stops' residual variances over the sum of their tag
  variances.
- ``units``: name -> ``{"joints": unit | null, "tip": unit | null}`` (rad, mm, N m, fraction).
- ``pooling``: name -> how ``metrics`` pools the segments (rms over rows, mean, max, sum).
- ``limits``: ``max_gap_s``, ``flex_tag_var_floor_mm2``, ``stop_window_s``, ``settle_s``,
  ``drift_window_s``.
- ``segments``: one entry per read window in time order, ``{"index", "kind", "label",
  "start_t", "end_t", "rows", "tracked_rows", "missing_ticks", "max_gap_s", "gap_excluded",
  "reads": {name: {"joints", "tip"}}}``, plus ``"flex": {"resid_var_mm2", "tag_var_mm2"}`` on
  a stop with the tip side. ``kind`` is ``traj``, ``stop``, ``hold`` or ``prompt``,
  ``index`` the row in the log's ``segments`` (a stop: its transport's). Every segment reads
  ``yield_mm`` and ``drag_resistance``; a transport ``tracking_rms`` (and ``slow_pulse``
  when its label starts with ``slow_``); a stop ``stop_sway``
  and the tip side's ``tip_sway`` and ``flex_share``; a hold ``hold_jitter`` and
  ``hold_drift``.
- ``tip_side``: ``{"available", "reason", "tag_world"}``; ``tag_world`` is ``rig_overhead``
  or ``logged_pos``.
- ``overhead_pose``: ``{"pos", "quat"}`` the read used (``rig_overhead``), else null.
- ``pairs``: null without a tag log, else ``{"holds", "pairs", "out"}``.
- ``log_meta``: the session log's attrs (JSON attrs decoded): what the session ran with.
- ``unix_offset_s``: unix time less the log's ``t`` (``real.motion.unix_offset``), null for a
  log that does not carry the unix clock. A segment time plus it is a wall time.
- ``log``, ``tag_log``, ``rig``, ``latency_ms``, ``tag_frames``, ``joint_names``.

Several ``--log`` files read as one set (``docs/ms5-foundations.md`` section 7.7: the fixed
set runs as more than one run): every metric pools the segments of all of them
(``real.motion.read_many``), each segment entry carries ``log`` (the index of its log), and
``log``, ``log_meta`` and ``unix_offset_s`` are lists. That read is the motor side only: a tag log belongs to
one session, so ``--tag_log`` and ``--pairs_out`` need a single ``--log``.

It prints exactly one ``MOTION_READ_OK {out, metrics: {name: {joints, tip}}, tip_side}`` or
``MOTION_READ_FAIL {reason, detail}`` line on every exit path and exits through
``os._exit``.
"""

import argparse
import json
import math
import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))


class Failure(Exception):
    def __init__(self, reason: str, detail: str):
        super().__init__(f"{reason}: {detail}")
        self.reason, self.detail = reason, detail


def _fail_usage(message: str) -> None:
    print("MOTION_READ_FAIL " + json.dumps({"reason": "usage", "detail": message}), flush=True)
    os._exit(2)


class TokenArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        _fail_usage(message)


def _latency(text: str) -> float:
    value = float(text)
    if not (math.isfinite(value) and value >= 0.0):
        raise argparse.ArgumentTypeError("latency_ms is a finite number >= 0")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = TokenArgumentParser(description=__doc__)
    parser.add_argument(
        "--log", required=True, nargs="+",
        help="the session log (HDF5); several logs read as one set, motor side only",
    )  # fmt: skip
    parser.add_argument("--tag_log", help="the gripper-tag log (JSONL)")
    parser.add_argument("--latency_ms", type=_latency, help="the tag stamp latency, ms")
    parser.add_argument("--rig", help="the rig JSON, for tag_offset and the overhead pose")
    parser.add_argument("--pairs_out", help="the hold pairs JSON to create")
    parser.add_argument("--out", required=True, help="the read JSON to create")
    return parser


def _read_tag_log(path: Path) -> list[dict]:
    lines = []
    with open(path) as f:
        for k, raw in enumerate(f, 1):
            if not raw.strip():
                continue
            try:
                line = json.loads(raw)
            except json.JSONDecodeError as err:
                raise Failure("tag_log", f"{path} line {k}: {err}") from err
            if not isinstance(line, dict) or "arrival_mono_ns" not in line:
                raise Failure("tag_log", f"{path} line {k}: no arrival_mono_ns")
            lines.append(line)
    return lines


def _rig(path: Path | None):
    """``tag_offset`` and the overhead pose, or None, from the rig JSON as a plain dict (ruling
    R7: it must read the same before and after ``RigConfig`` gains ``tag_offset``)."""
    if path is None:
        return None, None
    if not path.is_file():
        raise Failure("rig", f"no such rig: {path}")
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError as err:
        raise Failure("rig", f"{path}: {err}") from err
    if not isinstance(data, dict):
        raise Failure("rig", f"{path} is not a JSON object")
    offset = data.get("tag_offset")
    if offset is not None:
        offset = [float(v) for v in offset]
        if len(offset) != 3 or not all(math.isfinite(v) for v in offset):
            raise Failure("rig", f"tag_offset must be three finite numbers, got {offset}")
    pose = None
    if data.get("overhead_pos") is not None and data.get("overhead_quat") is not None:
        from maker_arm_lab.real.camera_model import quat_matrix

        pos = [float(v) for v in data["overhead_pos"]]
        quat = [float(v) for v in data["overhead_quat"]]
        if len(pos) != 3 or len(quat) != 4:
            raise Failure("rig", "overhead_pos is 3 numbers and overhead_quat 4")
        pose = (pos, quat_matrix(quat), quat)
    return offset, pose


def run(args) -> dict:
    log_paths = [Path(p).expanduser() for p in args.log]
    log_path = log_paths[0]
    if len(log_paths) > 1 and (args.tag_log or args.pairs_out):
        raise Failure("usage", "a tag log belongs to one session: give one --log with it")
    out = Path(args.out).expanduser()
    pairs_out = Path(args.pairs_out).expanduser() if args.pairs_out else None
    taken = [str(p) for p in (out, pairs_out) if p is not None and p.exists()]
    if taken:
        raise Failure("exists", f"{taken} exist; a read is never overwritten")
    for path in log_paths:
        if not path.is_file():
            raise Failure("log", f"no such log: {path}")
    tag_path = Path(args.tag_log).expanduser() if args.tag_log else None
    if tag_path is not None and not tag_path.is_file():
        raise Failure("tag_log", f"no such tag log: {tag_path}")
    rig_path = Path(args.rig).expanduser() if args.rig else None
    tag_offset, pose = _rig(rig_path)

    from maker_arm_lab.assets.urdf_prep import ARM_JOINT_NAMES
    from maker_arm_lab.core.global_ik import GlobalIK
    from maker_arm_lab.real import motion

    logs = []
    for path in log_paths:
        try:
            logs.append(motion.load_log(path))
        except (OSError, KeyError) as err:
            raise Failure("log", f"{path}: {err}") from err
    tag_lines = _read_tag_log(tag_path) if tag_path is not None else None
    if len(logs) > 1:
        body = motion.read_many(logs, GlobalIK())
    else:
        body = motion.read(
            logs[0],
            GlobalIK(),
            tag_lines=tag_lines,
            latency_ms=args.latency_ms,
            tag_offset=tag_offset,
            world_from_cam=None if pose is None else pose[:2],
        )
    pairs = body.pop("pairs_list")
    body["pairs"] = None
    if pairs is not None:
        holds = sum(1 for s in body["segments"] if s["kind"] == "hold")
        body["pairs"] = {"holds": holds, "pairs": len(pairs), "out": str(pairs_out or "")}
    body.update(
        log=str(log_path) if len(log_paths) == 1 else [str(p) for p in log_paths],
        tag_log=None if tag_path is None else str(tag_path),
        rig=None if rig_path is None else str(rig_path),
        latency_ms=args.latency_ms,
        joint_names=list(ARM_JOINT_NAMES),
        overhead_pose=(
            {"pos": pose[0], "quat": pose[2]}
            if body["tip_side"]["tag_world"] == "rig_overhead"
            else None
        ),
    )
    if pairs is not None and pairs_out is not None:
        pairs_out.parent.mkdir(parents=True, exist_ok=True)
        with open(pairs_out, "x") as f:
            json.dump(
                {
                    "schema": "maker-arm-lab/hold-pairs/1",
                    "log": str(log_path),
                    "tag_log": str(tag_path),
                    "latency_ms": args.latency_ms,
                    "pairs": pairs,
                },
                f,
                indent=2,
            )
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x") as f:
        json.dump(body, f, indent=2)
    return {
        "out": str(out),
        "metrics": {
            k: {"joints": v["joints"], "tip": v["tip"]} for k, v in body["metrics"].items()
        },
        "tip_side": body["tip_side"],
    }


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.tag_log and args.latency_ms is None:
        _fail_usage("--tag_log needs --latency_ms (the sensing ledger's stamp p50)")
    try:
        token, code = "MOTION_READ_OK " + json.dumps(run(args)), 0
    except Failure as err:
        token = "MOTION_READ_FAIL " + json.dumps({"reason": err.reason, "detail": err.detail})
        code = 1
    except KeyboardInterrupt:
        token, code = "MOTION_READ_FAIL " + json.dumps({"reason": "interrupted", "detail": ""}), 1
    except Exception as err:  # noqa: BLE001 -- any uncaught error must still print a token
        detail = f"{err}\n{traceback.format_exc()}"
        token, code = "MOTION_READ_FAIL " + json.dumps({"reason": "exception", "detail": detail}), 1
    print(token, flush=True)
    return code


if __name__ == "__main__":
    os._exit(main())
