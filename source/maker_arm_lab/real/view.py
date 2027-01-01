"""What a person watches of the rig from another process, with no way to hold up the loop.

Two rules, both for the program that reads a camera (``real.uvc.UvcReader``):

- ``claim`` locks the device, so a second reader gets an error and never reaches the camera. The
  viewer (``scripts/real_view.py``) opens the cameras only while nobody holds that lock, and closes
  them when somebody takes it.
- ``put`` leaves a small copy of a frame in ``VIEW_DIR`` for the viewer, which sends it on. The
  viewer makes that folder, so without a viewer nothing is written. A write replaces a file in
  memory: it waits for nobody, and an error is dropped. ``put_scene`` does the same with what the
  perception found.

Numpy and the standard library only, and OpenCV inside ``put``.
"""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

VIEW_DIR = Path("/dev/shm/maker_arm_view")
LOCK_DIR = Path("/dev/shm")
PERIOD_NS = 200_000_000
"""Between two copies of one camera's frames: 5 a second."""
FULL_WIDTH = 1000
"""px: a wider frame is copied at half its size."""


def lock_path(device: str) -> Path:
    return LOCK_DIR / f"maker_arm_camera_{Path(device).name}.lock"


def claim(device: str, timeout_s: float = 0.5):
    """The open lock file of ``device``: closing it, or the end of the process, gives the lock back.
    RuntimeError when another program has it. The viewer holds it only for the moment of
    ``claimed``, which ``timeout_s`` waits out."""
    path = lock_path(device)
    end = time.monotonic() + timeout_s
    file = open(path, "a")  # noqa: SIM115 -- the caller keeps it open
    while True:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return file
        except BlockingIOError:
            if time.monotonic() > end:
                file.close()
                raise RuntimeError(f"another program reads {device} ({path})") from None
            time.sleep(0.01)


def claimed(device: str) -> bool:
    """Whether a program holds the lock of ``device``."""
    try:
        claim(device, 0.0).close()
    except RuntimeError:
        return True
    return False


def _replace(name: str, write) -> None:
    """Replace ``VIEW_DIR/<name>`` by what ``write(file)`` writes, if there is a viewer. It never
    raises."""
    if not VIEW_DIR.is_dir():
        return
    tmp = VIEW_DIR / f"{name}.tmp"
    try:
        with open(tmp, "wb") as file:
            write(file)
        os.replace(tmp, VIEW_DIR / name)
    except (OSError, TypeError, ValueError):
        pass  # it costs the viewer a picture, never the caller


def _read(name: str, read, after_ns: int):
    try:
        with open(VIEW_DIR / name, "rb") as file:
            at = os.fstat(file.fileno()).st_mtime_ns
            return (read(file), at) if at > after_ns else None
    except (OSError, ValueError):
        return None


def put(name: str, bgr: np.ndarray) -> None:
    """Leave a copy of a camera's frame. It never raises."""

    def write(file) -> None:
        small = bgr
        if bgr.shape[1] > FULL_WIDTH:  # the pixels of bgr[::2, ::2], which takes 6 ms on the Thor
            import cv2

            h, w = bgr.shape[:2]
            small = cv2.resize(bgr, (w // 2, h // 2), interpolation=cv2.INTER_NEAREST)
        np.save(file, small)

    _replace(f"{name}.npy", write)


def get(name: str, after_ns: int = 0) -> tuple[np.ndarray, int] | None:
    """The newest copy and its time (``time.time_ns``), or None with none after ``after_ns``."""
    return _read(f"{name}.npy", np.load, after_ns)


def put_scene(parts, boxes) -> None:
    """Leave what the perception found: ``parts`` with ``centre``, ``quat`` (w, x, y, z), ``size``
    and ``cls`` (``core.perception.Detection``), and the ``boxes`` as (x, y, yaw). Heights count
    from the desk. It never raises."""
    _replace(
        "scene.json",
        lambda file: file.write(
            json.dumps(
                {
                    "parts": [
                        {"centre": p.centre, "quat": p.quat, "size": p.size, "cls": p.cls}
                        for p in parts
                    ],
                    "boxes": [list(b) for b in boxes],
                }
            ).encode()
        ),
    )


def get_scene(after_ns: int = 0) -> tuple[dict, int] | None:
    """``put_scene``'s newest dict and its time, or None with none after ``after_ns``."""
    return _read("scene.json", json.load, after_ns)


def remove_folder() -> None:
    """Remove ``VIEW_DIR``, so the readers stop their copies. It never raises. The folder is renamed
    first: a reader that writes at this moment would keep it from being removed."""
    old = VIEW_DIR.with_suffix(".old")
    shutil.rmtree(old, ignore_errors=True)
    try:
        os.replace(VIEW_DIR, old)
    except OSError:
        pass  # no folder
    shutil.rmtree(old, ignore_errors=True)
