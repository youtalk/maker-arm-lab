"""The verdict of one correction layer under the revised A/B rule (``docs/ms5-foundations.md``
section 7.15), from the motion reads of five sets of the fixed trajectory set.

    python3 scripts/real_layer_read.py --reference r1.json r2.json r3.json \\
        --layer l1.json l2.json --aim slow_tracking [--session other1.json other2.json] \\
        --targets ~/data/maker-arm-ms5/control/targets.json --out .../layer_friction.json

A set is one run A and one run B. Each input is the ``scripts/real_motion_read.py`` output of
the logs of one set (schema ``maker-arm-lab/motion-read/4``): three sets of the reference arm
and two of the arm with the layer. ``--targets`` is the file of ``scripts/real_ab_read.py``:
``{"targets": {metric: number}, "bars": {"yield_free_max_mm", "yield_push_min_mm"}}``.

The session must be the registered one, or the read refuses (``session``): every set holds
the same trajectory labels, the sets ran in the order reference, layer, reference, layer,
reference, and no pause between two runs is over ``MAX_PAUSE_S``. A segment time is on the
clock of its run, so the wall time of a run is its segment times plus ``unix_offset_s`` of
its log. A read without that offset is refused. ``--session`` names the motion
reads of the other sets of the same session (the sets of a second layer that shares the
reference sets, section 7.16). They enter the label and the pause checks and nothing else.

The compared value of a metric for one set:

- ``tracking_rms`` and ``stop_sway``: the pooled tip value, mm.
- ``slow_pulse``: the largest joint value, rad (the largest sweep of the set).
- ``slow_tracking``: the RMS, over the slow sweeps of the set, of ``tracking_rms`` of the
  swept joint over its sweep, rad. The swept joint is the one with a ``slow_pulse`` value.
- ``free_residual_rms``: the RMS over the six joints, N m.

The value of an arm is the mean over its sets. The tolerance of a metric is the larger of
the range over the three reference sets and ``SHARES[metric]`` times the value of the
reference arm. The layer is ``worse`` when its value is above the reference value by more
than the tolerance, ``better`` when it is below by more than the tolerance, else ``same``.

The layer is adopted when every check passes:

- ``aim``: the layer is ``better`` on ``--aim``.
- ``guard``: the layer is not ``worse`` on each of ``GUARDS``.
- ``target``: per target, the mean over the layer's sets of the target value is at most the
  target. The target value of a set is its largest joint value.
- ``free_yield`` and ``push_yield``: in every set of the layer, ``yield_free_mm`` is at most
  ``yield_free_max_mm`` and ``yield_push_mm`` is at least ``yield_push_min_mm``. With
  ``--no_push`` the session did not push (section 7.16: the script answered the prompts), so
  ``push_yield`` is left out and the output holds ``"push": "not read"``.

A missing value fails its check with the reason ``missing``. A layer that is not adopted is
a result and still ends in ``LAYER_READ_OK``.

The output JSON (``--out``, never overwritten, schema ``maker-arm-lab/layer-read/1``):
``inputs``, ``aim``, ``targets``, ``bars``, ``session`` (``order``, the reference and layer
sets by start time, and ``largest_pause_s``), ``sets`` (arm -> per set its compared values), ``metrics`` (metric
-> ``reference``, ``layer``, ``range``, ``tolerance``, ``outcome``), ``checks`` (``{"check",
"metric", "value", "ref", "pass", "reason"}``) and ``adopted``.

It prints exactly one ``LAYER_READ_OK {out, adopted, failed}`` or ``LAYER_READ_FAIL {reason,
detail}`` line on every exit path, argparse errors included, and exits through ``os._exit``.
Stdlib only.
"""

import argparse
import itertools
import json
import math
import os
import sys
import traceback
from pathlib import Path

IN_SCHEMA = "maker-arm-lab/motion-read/4"
OUT_SCHEMA = "maker-arm-lab/layer-read/1"
SHARES = {
    "tracking_rms": 0.03,
    "stop_sway": 0.10,
    "slow_pulse": 0.36,
    "slow_tracking": 0.13,
    "free_residual_rms": 0.07,
}
"""The floor of a tolerance as a share of the reference value: the largest range one arm
showed between its own sets in the repeat study of section 7.15."""
GUARDS = ("tracking_rms", "stop_sway", "slow_pulse", "slow_tracking")
AIMS = ("slow_pulse", "slow_tracking", "free_residual_rms")
ORDER = ("reference", "layer", "reference", "layer", "reference")
MAX_PAUSE_S = 3600.0  # INITIAL: section 7.15
SLOW_PREFIX = "slow_"


class Failure(Exception):
    def __init__(self, reason: str, detail: str):
        super().__init__(f"{reason}: {detail}")
        self.reason, self.detail = reason, detail


class TokenArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        print("LAYER_READ_FAIL " + json.dumps({"reason": "usage", "detail": message}), flush=True)
        os._exit(2)


def build_parser() -> argparse.ArgumentParser:
    parser = TokenArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, nargs=3, help="three reference sets")
    parser.add_argument("--layer", required=True, nargs=2, help="two sets with the layer")
    parser.add_argument("--aim", required=True, choices=AIMS, help="the aim of the layer")
    parser.add_argument("--session", nargs="+", default=[], help="other sets of the session")
    parser.add_argument("--no_push", action="store_true", help="the session did not push")
    parser.add_argument("--targets", required=True, help="the targets and bars (JSON)")
    parser.add_argument("--out", required=True, help="the verdict JSON to create")
    return parser


def _finite(value) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _load(path: Path, what: str):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as err:
        raise Failure(what, f"{path}: {err}") from err


def load_read(path: Path, what: str) -> dict:
    data = _load(path, what)
    if not isinstance(data, dict) or data.get("schema") != IN_SCHEMA:
        raise Failure(what, f"{path} is not a {IN_SCHEMA} read")
    if not isinstance(data.get("metrics"), dict) or not isinstance(data.get("segments"), list):
        raise Failure(what, f"{path} has no metrics or no segments")
    return data


def load_targets(path: Path) -> tuple[dict, dict]:
    data = _load(path, "targets")
    try:
        targets, bars = data["targets"], data["bars"]
        bars = {k: float(bars[k]) for k in ("yield_free_max_mm", "yield_push_min_mm")}
        targets = {str(k): float(v) for k, v in targets.items()}
    except (KeyError, TypeError, ValueError, AttributeError) as err:
        raise Failure("targets", f"{path}: {err!r}") from err
    if not all(map(math.isfinite, [*targets.values(), *bars.values()])):
        raise Failure("targets", f"{path}: every target and bar must be finite")
    return targets, bars


def _joints(read: dict, metric: str) -> list[float]:
    """The joint values of ``metric`` that are finite."""
    joints = read["metrics"].get(metric, {}).get("joints") or []
    return [float(v) for v in joints if _finite(v)]


def _tip(read: dict, metric: str) -> float | None:
    tip = read["metrics"].get(metric, {}).get("tip")
    return float(tip) if _finite(tip) else None


def _rms(values: list[float]) -> float:
    return math.sqrt(sum(v * v for v in values) / len(values))


def slow_tracking(read: dict) -> float | None:
    """The RMS over the slow sweeps of the tracking error of the swept joint, None when the
    set has no slow sweep or a sweep has no swept joint."""
    per_sweep = []
    for seg in read["segments"]:
        if seg.get("kind") != "traj" or not str(seg.get("label", "")).startswith(SLOW_PREFIX):
            continue
        reads = seg.get("reads") or {}
        pulse = (reads.get("slow_pulse") or {}).get("joints") or []
        track = (reads.get("tracking_rms") or {}).get("joints") or []
        swept = [j for j, v in enumerate(pulse) if _finite(v)]
        if len(swept) != 1 or len(track) <= swept[0] or not _finite(track[swept[0]]):
            return None
        per_sweep.append(float(track[swept[0]]))
    return _rms(per_sweep) if per_sweep else None


def compared(read: dict) -> dict:
    """metric -> the compared value of one set (the module docstring), None when missing."""
    pulse, residual = _joints(read, "slow_pulse"), _joints(read, "free_residual_rms")
    return {
        "tracking_rms": _tip(read, "tracking_rms"),
        "stop_sway": _tip(read, "stop_sway"),
        "slow_pulse": max(pulse) if pulse else None,
        "slow_tracking": slow_tracking(read),
        "free_residual_rms": _rms(residual) if len(residual) == 6 else None,
    }


def _mean(values: list) -> float | None:
    return None if not values or None in values else sum(values) / len(values)


def runs_of(read: dict) -> list[tuple[float, float]]:
    """(start, end) of each run of a set as unix times: its segment times plus the unix
    offset of its log. Empty when a log has no offset."""
    offsets = read.get("unix_offset_s")
    offsets = offsets if isinstance(offsets, list) else [offsets]
    spans: dict[int, list[float]] = {}
    for seg in read["segments"]:
        log = int(seg.get("log", 0))
        if log >= len(offsets) or not _finite(offsets[log]):
            return []
        if _finite(seg.get("start_t")) and _finite(seg.get("end_t")):
            span = spans.setdefault(log, [math.inf, -math.inf])
            span[0] = min(span[0], seg["start_t"] + offsets[log])
            span[1] = max(span[1], seg["end_t"] + offsets[log])
    return [(a, b) for a, b in spans.values()]


def labels_of(read: dict) -> list[str]:
    return sorted(str(s.get("label")) for s in read["segments"] if s.get("kind") == "traj")


def session(sets: list[tuple[str, dict]]) -> dict:
    """The order of the reference and layer sets by start time and the largest pause between
    two runs of the session (``other`` sets included). Failure when the sets differ in their
    labels, have no unix times, are out of the registered order or pause too long."""
    if len({tuple(labels_of(read)) for _, read in sets}) != 1:
        raise Failure("session", "the sets do not hold the same trajectory labels")
    timed = []
    for arm, read in sets:
        runs = runs_of(read)
        if not runs:
            raise Failure("session", "a set has no unix offset: the order is not known")
        timed.append((min(a for a, _ in runs), arm, runs))
    timed.sort(key=lambda item: item[0])
    order = [arm for _, arm, _ in timed if arm != "other"]
    if tuple(order) != ORDER:
        raise Failure("session", f"the sets ran in the order {order}, not {list(ORDER)}")
    runs = sorted(run for _, _, set_runs in timed for run in set_runs)
    pause = max((b[0] - a[1] for a, b in itertools.pairwise(runs)), default=0.0)
    if pause > MAX_PAUSE_S:
        raise Failure("session", f"a pause of {pause:.0f} s is over {MAX_PAUSE_S:.0f} s")
    return {"order": order, "largest_pause_s": pause}


def _check(check: str, metric: str, value, ref, ok) -> dict:
    if value is None or ref is None:
        passed, reason = False, "missing"
    else:
        passed = bool(ok)
        reason = "met" if passed else "failed"
    return {
        "check": check,
        "metric": metric,
        "value": value,
        "ref": ref,
        "pass": passed,
        "reason": reason,
    }


def judge(reference, layer, aim: str, targets: dict, bars: dict, push: bool = True):
    """``(sets, metrics, checks)`` of the rule of section 7.15."""
    sets = {"reference": [compared(r) for r in reference], "layer": [compared(r) for r in layer]}
    metrics, checks = {}, []
    for metric, share in SHARES.items():
        ref_sets = [s[metric] for s in sets["reference"]]
        ref, val = _mean(ref_sets), _mean([s[metric] for s in sets["layer"]])
        entry = {"reference": ref, "layer": val, "range": None, "tolerance": None, "outcome": None}
        if ref is not None and val is not None:
            entry["range"] = max(ref_sets) - min(ref_sets)
            entry["tolerance"] = max(entry["range"], share * ref)
            gap = val - ref
            entry["outcome"] = (
                "worse" if gap > entry["tolerance"]
                else "better" if gap < -entry["tolerance"]
                else "same"
            )  # fmt: skip
        metrics[metric] = entry
    aimed = metrics[aim]
    checks.append(_check("aim", aim, aimed["layer"], aimed["reference"],
                         aimed["outcome"] == "better"))  # fmt: skip
    for metric in GUARDS:
        m = metrics[metric]
        checks.append(_check("guard", metric, m["layer"], m["reference"], m["outcome"] != "worse"))
    for metric, target in targets.items():
        per_set = [max(j) if (j := _joints(r, metric)) else None for r in layer]
        value = _mean(per_set)
        checks.append(
            _check("target", metric, value, target, value is not None and value <= target)
        )
    free = [_tip(r, "yield_free_mm") for r in layer]
    pushes = [_tip(r, "yield_push_mm") for r in layer]
    worst_free = None if None in free else max(free)
    worst_push = None if None in pushes else min(pushes)
    limit = bars["yield_free_max_mm"]
    checks.append(_check("free_yield", "yield_free_mm", worst_free, limit,
                         worst_free is not None and worst_free <= limit))  # fmt: skip
    if push:
        limit = bars["yield_push_min_mm"]
        checks.append(_check("push_yield", "yield_push_mm", worst_push, limit,
                             worst_push is not None and worst_push >= limit))  # fmt: skip
    return sets, metrics, checks


def run(args) -> dict:
    out = Path(args.out).expanduser()
    if out.exists():
        raise Failure("exists", f"{out} exists; nothing is ever overwritten")
    targets, bars = load_targets(Path(args.targets).expanduser())
    reference = [load_read(Path(p).expanduser(), "reference") for p in args.reference]
    layer = [load_read(Path(p).expanduser(), "layer") for p in args.layer]
    others = [load_read(Path(p).expanduser(), "session") for p in args.session]
    where = session(
        [("reference", r) for r in reference]
        + [("layer", r) for r in layer]
        + [("other", r) for r in others]
    )
    sets, metrics, checks = judge(reference, layer, args.aim, targets, bars, not args.no_push)
    adopted = all(c["pass"] for c in checks)
    body = {
        "schema": OUT_SCHEMA,
        "inputs": {
            "reference": args.reference,
            "layer": args.layer,
            "session": args.session,
            "targets": args.targets,
        },
        "aim": args.aim,
        "targets": targets,
        "bars": bars,
        "session": where,
        "push": "not read" if args.no_push else "read",
        "sets": sets,
        "metrics": metrics,
        "checks": checks,
        "adopted": adopted,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x") as f:
        json.dump(body, f, indent=1)
    failed = [f"{c['check']}:{c['metric']}" for c in checks if not c["pass"]]
    return {"out": str(out), "adopted": adopted, "failed": failed}


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        token, code = "LAYER_READ_OK " + json.dumps(run(args)), 0
    except Failure as err:
        token = "LAYER_READ_FAIL " + json.dumps({"reason": err.reason, "detail": err.detail})
        code = 1
    except KeyboardInterrupt:
        token, code = "LAYER_READ_FAIL " + json.dumps({"reason": "interrupted", "detail": ""}), 1
    except Exception as err:  # noqa: BLE001 -- any uncaught error must still print a token
        detail = f"{err}\n{traceback.format_exc()}"
        token, code = "LAYER_READ_FAIL " + json.dumps({"reason": "exception", "detail": detail}), 1
    print(token, flush=True)
    return code


if __name__ == "__main__":
    sys.stdout.flush()
    os._exit(main())
