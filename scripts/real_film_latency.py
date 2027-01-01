"""The wrist camera's latency from a filmed run: when its picture moved, against when the arm did.

Runs under the lab's uv venv with the ``real`` group, on the records of a run that
``scripts/real_steps/film.py`` filmed. Nothing moves and no camera is opened:

    uv run python scripts/real_film_latency.py --film RUN.film --telemetry RUN.jsonl \\
        --out ~/data/maker-arm-rig-view/loop/film_latency.json

The wrist camera rides on the hand, so its picture changes while the arm moves and stands while
the arm stands. The film holds about five frames a second, each named by its arrival on the
monotonic clock. The daemon's telemetry holds the joint angles at 200 Hz on the daemon's clock,
and a clock pair with the wall clock at every drain; the film's first line pairs the wall clock
with the monotonic one. So both are put on the monotonic clock, and for every latency of
``--grid`` the change between two frames in a row is compared with the way the joints went
between the two moments that those frames would show at that latency. The latency whose
comparison fits best (the rank correlation) is the answer. Its spread comes from drawing the
frame pairs again, ``--draws`` times.

It is the time from the light to the arrival, the camera's own part included, which the kernel's
stamps (``real_camera_stamps.py``) cannot see. With five frames a second it is coarse: trust the
interval, not the single value. Prints FILMLAT_OK or FILMLAT_FAIL with a JSON summary on every
exit path and exits through os._exit. It fails when the film and the telemetry do not overlap,
when fewer than ``--min_pairs`` frame pairs are left, or when the best correlation is under
``--min_corr``: then the run does not hold enough starts and stops to tell.
"""

from __future__ import annotations

import argparse
import json
import os
import traceback
from itertools import pairwise
from pathlib import Path

import numpy as np

PAIR_MAX_S = 0.35
"""Two frames further apart than this are not a pair: the film dropped a frame between them."""
ARM_JOINTS = 6
"""The joints that move the camera: the telemetry's first six. The jaw does not."""
SMALL = (160, 90)
"""px: the size at which two frames are compared."""


class TokenArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        print("FILMLAT_FAIL " + json.dumps({"reason": f"usage: {message}"}), flush=True)
        os._exit(2)


def grid(text: str) -> np.ndarray:
    try:
        low, high, step = (float(x) for x in text.split(":"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not LOW:HIGH:STEP in ms") from None
    if not (step > 0 and high > low):
        raise argparse.ArgumentTypeError(f"{text!r}: want HIGH over LOW and STEP over 0")
    return np.arange(low, high + step / 2, step)


def read_telemetry(path: Path) -> tuple[np.ndarray, np.ndarray, float]:
    """(t, q, offset) of a ``serve --telemetry`` file: the loop rows' daemon time in s and joint
    angles, and what to add to a daemon time to get the wall clock in s. A drain is written a
    moment after its last row, so the smallest difference of all drains is the tightest."""
    t, q, offsets = [], [], []
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            if row.get("k") == "l":
                t.append(row["t"])
                q.append(row["q"][:ARM_JOINTS])
            elif row.get("k") == "d" and row.get("t") is not None:
                offsets.append(row["unix_ns"] / 1e9 - row["t"])
    if not t or not offsets:
        raise ValueError(f"{path} holds no loop rows or no drain")
    return np.array(t), np.array(q, dtype=np.float64), float(min(offsets))


def read_film(film: Path, camera: str) -> tuple[np.ndarray, list[Path], float]:
    """(arrival times on the monotonic clock in s, the frames' files, wall clock minus monotonic
    clock in s) of one camera of a film, in the order of the arrivals."""
    with open(film / "calls.jsonl") as f:
        first = json.loads(f.readline())
    files = sorted(film.glob(f"{camera}_*.jpg"), key=lambda p: int(p.stem.rsplit("_", 1)[1]))
    arrivals = np.array([int(p.stem.rsplit("_", 1)[1]) / 1e9 for p in files])
    return arrivals, files, (first["unix_ns"] - first["mono_ns"]) / 1e9


def picture_change(files: list[Path]) -> np.ndarray:
    """(n - 1,) the mean absolute difference of each frame to the one before it, on small grey
    pictures with their mean brightness taken out, so a change of the exposure is no motion."""
    import cv2

    def small(path: Path) -> np.ndarray:
        grey = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if grey is None:
            raise ValueError(f"cannot read {path}")
        grey = cv2.resize(grey, SMALL, interpolation=cv2.INTER_AREA).astype(np.float64)
        return grey - grey.mean()

    pictures = [small(p) for p in files]
    return np.array([np.abs(b - a).mean() for a, b in pairwise(pictures)])


def path_length(t: np.ndarray, q: np.ndarray) -> np.ndarray:
    """(n,) the way the joints have gone up to each row, in rad: the sum of the steps' lengths."""
    steps = np.linalg.norm(np.diff(q, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(steps)])


def ranks(x: np.ndarray) -> np.ndarray:
    """The ranks of ``x``, equal values sharing their mean rank."""
    order = np.argsort(x, kind="stable")
    rank = np.empty(len(x))
    rank[order] = np.arange(len(x), dtype=np.float64)
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    return np.bincount(inverse, rank)[inverse] / counts[inverse]


def rank_correlation(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = ranks(a) - (len(a) - 1) / 2, ranks(b) - (len(b) - 1) / 2
    norm = np.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / norm) if norm > 0 else 0.0


def fit(change, first, second, t, way, latencies_ms, draws: int, seed: int) -> dict:
    """The latency at which the pictures' ``change`` (n,) fits the joints' way best. ``first``
    and ``second`` (n,) are the arrivals of each pair's two frames and ``t``, ``way`` the
    telemetry's time and path length, all on one clock in s."""
    moved = np.stack(
        [
            np.interp(second - ms / 1000.0, t, way) - np.interp(first - ms / 1000.0, t, way)
            for ms in latencies_ms
        ]
    )  # (latencies, pairs)
    curve = np.array([rank_correlation(change, row) for row in moved])
    best = int(np.argmax(curve))
    rng = np.random.default_rng(seed)
    again = []
    for _ in range(draws):
        pick = rng.integers(0, len(change), len(change))
        again.append(
            latencies_ms[
                int(np.argmax([rank_correlation(change[pick], row[pick]) for row in moved]))
            ]
        )
    low, high = np.percentile(again, [2.5, 97.5]) if draws else (np.nan, np.nan)
    return {
        "latency_ms": float(latencies_ms[best]),
        "interval95_ms": [float(low), float(high)],
        "corr": round(float(curve[best]), 3),
        "at_grid_edge": best in (0, len(curve) - 1),
        "curve": {"latency_ms": latencies_ms.tolist(), "corr": np.round(curve, 3).tolist()},
    }


def run(args) -> dict:
    film = Path(args.film).expanduser()
    t, q, to_wall = read_telemetry(Path(args.telemetry).expanduser())
    arrivals, files, wall_minus_mono = read_film(film, args.camera)
    t = t + to_wall - wall_minus_mono  # the daemon's rows on the monotonic clock
    out = {
        "film": str(film),
        "camera": args.camera,
        "frames": len(files),
        "telemetry_s": [round(float(t[0]), 3), round(float(t[-1]), 3)],
        "label": args.label,
    }
    if len(files) < 2:
        return {**out, "pass": False, "reason": f"the film holds no {args.camera} frames"}
    change = picture_change(files)
    first, second = arrivals[:-1], arrivals[1:]
    margin = args.grid[-1] / 1000.0
    keep = (second - first <= PAIR_MAX_S) & (first - margin >= t[0]) & (second <= t[-1])
    out["pairs"] = int(keep.sum())
    if out["pairs"] < args.min_pairs:
        reason = f"{out['pairs']} frame pairs inside the telemetry, want {args.min_pairs}"
        return {**out, "pass": False, "reason": reason}
    way = path_length(t, q)
    out.update(
        fit(change[keep], first[keep], second[keep], t, way, args.grid, args.draws, args.seed)
    )
    reasons = []
    if out["corr"] < args.min_corr:
        reasons.append(f"the best correlation {out['corr']} is under {args.min_corr}")
    if out["at_grid_edge"]:
        reasons.append("the best latency is at the edge of --grid")
    out["pass"] = not reasons
    if reasons:
        out["reason"] = "; ".join(reasons)
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = TokenArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--film", required=True, help="the directory that film.py wrote")
    parser.add_argument("--telemetry", required=True, help="the daemon's --telemetry file")
    parser.add_argument("--camera", default="wrist", help="the frames' name in the film")
    parser.add_argument("--grid", type=grid, default=grid("0:400:5"), help="LOW:HIGH:STEP in ms")
    parser.add_argument("--draws", type=int, default=300, help="for the interval")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min_pairs", type=int, default=50)
    parser.add_argument("--min_corr", type=float, default=0.5)
    parser.add_argument("--label", default="", help="free text for the record")
    parser.add_argument("--out", help="JSON file with the summary and the curve")
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.draws < 0 or args.min_pairs < 3:
        parser.error("--draws must be at least 0 and --min_pairs at least 3")
    try:
        summary = run(args)
        if args.out:
            out = Path(args.out).expanduser()
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(summary, indent=2))
        short = {k: v for k, v in summary.items() if k != "curve"}
        print(
            ("FILMLAT_OK " if summary["pass"] else "FILMLAT_FAIL ") + json.dumps(short), flush=True
        )
        return 0 if summary["pass"] else 1
    except KeyboardInterrupt:
        print("FILMLAT_FAIL " + json.dumps({"reason": "interrupted"}), flush=True)
        return 1
    except Exception as exc:  # noqa: BLE001 -- every failure must still print a token
        print("FILMLAT_FAIL " + json.dumps({"reason": f"{type(exc).__name__}: {exc}"}), flush=True)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    os._exit(main())
