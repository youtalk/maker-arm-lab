"""How old a USB camera's frame is when the loop gets it: the kernel's stamp against the arrival.

Runs under the lab's uv venv with the ``real`` group, while no other program reads the camera:

    uv run python scripts/real_camera_stamps.py \\
        --device /dev/v4l/by-path/<the camera>-video-index0 --size 1920x1080 --fourcc MJPG \\
        --seconds 60 --out ~/data/maker-arm-rig-view/loop/stamps_overhead.json

It opens the device as ``real.uvc.UvcReader`` does (the same format, size and buffer count, and
the same lock) and reads three times for every frame, all on the monotonic clock:

- ``kernel``: the stamp of the V4L2 buffer. The USB video driver takes it from the camera's own
  clock fields when the camera sends them, and else from the start of the frame's transfer.
- ``grabbed``: the buffer has left the driver's queue.
- ``arrival``: the picture is decoded. The loop stamps its frames here.

``age`` is arrival minus kernel, ``wait`` is grabbed minus kernel and ``decode`` is arrival minus
grabbed, in ms. The age is a lower bound of the time from the light to the arrival: what the
camera does before its stamp (the exposure, and its encoder when its stamp is the transfer's)
is not in it. The flags of the stamp are in ``v4l2-ctl -d DEVICE --stream-mmap --stream-count=5
--verbose`` (``ts-monotonic``, ``ts-src-soe``).

OpenCV gives the kernel's stamp in whole ms, so every value has that grain. Prints STAMPS_OK or
STAMPS_FAIL with a JSON summary on every exit path and exits through os._exit. It fails when
the camera gives no frames, when the kernel's stamps are not on the monotonic clock, and with
``--bar_ms`` when the age's p99 is over it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))

SETTLE_S = 1.0
"""Dropped at the start, as ``real.uvc`` drops it: a camera's first frames can be broken."""
DEAD_READS = 5
"""Grabs in a row with no frame before the camera counts as gone."""
CLOCK_MAX_MS = 5000.0
"""A median age outside 0 to this is no age: the kernel's stamps are on another clock."""
LATE = 1.5
"""A gap between two frames of over this many periods counts as a frame that was lost."""


class TokenArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        print("STAMPS_FAIL " + json.dumps({"reason": f"usage: {message}"}), flush=True)
        os._exit(2)


def size(text: str) -> tuple[int, int]:
    try:
        width, height = (int(x) for x in text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not WIDTHxHEIGHT") from None
    return width, height


def spread(values) -> dict:
    """p50, p90, p99 and max of ``values``, in their unit."""
    p50, p90, p99 = np.percentile(values, [50, 90, 99])
    return {
        "p50": round(float(p50), 2),
        "p90": round(float(p90), 2),
        "p99": round(float(p99), 2),
        "max": round(float(np.max(values)), 2),
    }


def summarise(kernel_ms, grabbed_ns, arrival_ns, hz: float) -> dict:
    """The summary of one camera's frames: ``kernel_ms`` (n,) is the driver's stamp of each
    frame, ``grabbed_ns`` and ``arrival_ns`` (n,) this process's two readings. ``hz`` is the
    camera's nominal rate, which a lost frame is judged against. ``clock_ok`` is False when
    the stamps cannot be on the monotonic clock, and the ages are then left out."""
    kernel = np.asarray(kernel_ms, dtype=np.float64)
    grabbed = np.asarray(grabbed_ns, dtype=np.float64) / 1e6
    arrival = np.asarray(arrival_ns, dtype=np.float64) / 1e6
    out = {"frames": len(kernel), "nominal_hz": hz}
    if len(kernel) < 2:
        return {**out, "clock_ok": False}
    age = arrival - kernel
    out["clock_ok"] = bool(0.0 <= np.median(age) <= CLOCK_MAX_MS)
    interval = np.diff(kernel) if out["clock_ok"] else np.diff(arrival)
    out["rate_hz"] = round(float((len(kernel) - 1) * 1000.0 / interval.sum()), 2)
    out["interval_ms"] = spread(interval)
    out["lost"] = int((interval > LATE * 1000.0 / hz).sum())
    out["decode_ms"] = spread(arrival - grabbed)
    if out["clock_ok"]:
        out["wait_ms"] = spread(grabbed - kernel)
        out["age_ms"] = spread(age)
    return out


def read_frames(device: str, wanted: tuple[int, int], fourcc: str | None, seconds: float):
    """(kernel_ms, grabbed_ns, arrival_ns, the frames' (width, height)) of ``seconds`` of frames,
    after the settle time."""
    import cv2

    from maker_arm_lab.real import uvc, view

    lock = view.claim(device)
    end = time.monotonic() + uvc.OPEN_TIMEOUT_S
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    while not cap.isOpened() and time.monotonic() < end:
        # The viewer lets go of the camera within a second of the claim, as for real.uvc.
        cap.release()
        time.sleep(uvc.REOPEN_S)
        cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    try:
        if not cap.isOpened():
            raise RuntimeError(f"cannot open the camera {device}")
        if fourcc is not None:  # before the size, as real.uvc sets it
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, wanted[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, wanted[1])
        cap.set(cv2.CAP_PROP_BUFFERSIZE, uvc.BUFFERS)
        kernel, grabbed, arrival, got, misses = [], [], [], None, 0
        start = time.monotonic() + SETTLE_S
        while time.monotonic() < start + seconds:
            if not cap.grab():
                misses += 1
                if misses >= DEAD_READS:
                    raise RuntimeError(f"the camera {device} gave no frame")
                time.sleep(0.005)
                continue
            at = time.monotonic_ns()
            stamp = cap.get(cv2.CAP_PROP_POS_MSEC)
            ok, bgr = cap.retrieve()
            done = time.monotonic_ns()
            if not ok:
                misses += 1
                continue
            misses = 0
            if time.monotonic() < start:
                continue
            kernel.append(stamp)
            grabbed.append(at)
            arrival.append(done)
            got = (int(bgr.shape[1]), int(bgr.shape[0]))
        return kernel, grabbed, arrival, got
    finally:
        cap.release()
        lock.close()


def run(args) -> dict:
    kernel, grabbed, arrival, got = read_frames(args.device, args.size, args.fourcc, args.seconds)
    out = summarise(kernel, grabbed, arrival, args.hz)
    out.update(device=args.device, size=got, fourcc=args.fourcc, seconds=args.seconds)
    out["label"], out["bar_ms"] = args.label, args.bar_ms
    reasons = []
    if out["frames"] < 2:
        reasons.append("the camera gave no frames")
    elif not out["clock_ok"]:
        reasons.append("the kernel's stamps are not on the monotonic clock")
    elif args.bar_ms is not None and out["age_ms"]["p99"] > args.bar_ms:
        reasons.append(f"the age's p99 {out['age_ms']['p99']} ms is over {args.bar_ms} ms")
    if got is not None and got != args.size:
        reasons.append(f"the camera gives {got[0]}x{got[1]}, not {args.size[0]}x{args.size[1]}")
    out["pass"] = not reasons
    if reasons:
        out["reason"] = "; ".join(reasons)
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = TokenArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--device", required=True, help="the V4L2 device, by its path")
    parser.add_argument("--size", type=size, default=(1920, 1080), help="WIDTHxHEIGHT")
    parser.add_argument("--fourcc", default="MJPG", help="the pixel format, or '' for the camera's")
    parser.add_argument("--hz", type=float, default=30.0, help="the camera's nominal rate")
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--label", default="", help="free text for the record")
    parser.add_argument("--bar_ms", type=float, help="fail when the age's p99 is over it")
    parser.add_argument("--out", help="JSON file with the summary")
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.seconds <= 0 or args.hz <= 0:
        parser.error("--seconds and --hz must be over 0")
    args.fourcc = args.fourcc or None
    if args.fourcc is not None and len(args.fourcc) != 4:
        parser.error(f"--fourcc takes four letters, got {args.fourcc!r}")
    try:
        summary = run(args)
        if args.out:
            out = Path(args.out).expanduser()
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(summary, indent=2))
        token = "STAMPS_OK " if summary["pass"] else "STAMPS_FAIL "
        print(token + json.dumps(summary), flush=True)
        return 0 if summary["pass"] else 1
    except KeyboardInterrupt:
        print("STAMPS_FAIL " + json.dumps({"reason": "interrupted"}), flush=True)
        return 1
    except Exception as exc:  # noqa: BLE001 -- every failure must still print a token
        print("STAMPS_FAIL " + json.dumps({"reason": f"{type(exc).__name__}: {exc}"}), flush=True)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    os._exit(main())
