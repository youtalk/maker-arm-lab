"""Runs a script unchanged and films it from the frames that it reads itself.

    FILM=DIR python film.py SCRIPT ARGS...

No second camera handle and no GPU: five frames a second per camera go as JPEG files to DIR
(``NAME_TIME.jpg``, the time in monotonic ns), on a thread of their own that drops a frame when it is
late. Every answer of the perception worker goes to ``DIR/calls.jsonl``. SCRIPT may be another program
of this kind. A fault of the film is a line on stderr and never ends the run.
"""

import json
import os
import queue
import runpy
import sys
import threading
import time
from pathlib import Path

import cv2

from maker_arm_lab.real import perceive, uvc

PERIOD_NS = 200_000_000
WIDE_PX, FILM_SIZE = 1000, (960, 540)
"""A wider frame is made smaller before it is written."""


class Film:
    def __init__(self, folder: Path):
        folder.mkdir(parents=True)
        self.folder, self.last = folder, {}
        self.queue = queue.Queue(6)
        self.calls = open(folder / "calls.jsonl", "w", buffering=1)  # noqa: SIM115 -- to the end
        self.line({"mono_ns": time.monotonic_ns(), "unix_ns": time.time_ns()})
        threading.Thread(target=self._write, daemon=True).start()

    def line(self, row: dict) -> None:
        try:
            self.calls.write(json.dumps(row, default=str) + "\n")
        except Exception as err:  # noqa: BLE001
            print("film:", err, file=sys.stderr)

    def frame(self, name: str, bgr, t_ns: int) -> None:
        if t_ns - self.last.get(name, 0) < PERIOD_NS:
            return
        self.last[name] = t_ns
        try:
            self.queue.put_nowait((name, t_ns, bgr))
        except queue.Full:
            pass

    def _write(self) -> None:
        while True:
            name, t_ns, bgr = self.queue.get()
            try:
                if bgr.shape[1] > WIDE_PX:
                    bgr = cv2.resize(bgr, FILM_SIZE, interpolation=cv2.INTER_AREA)
                path = str(self.folder / f"{name}_{t_ns}.jpg")
                cv2.imwrite(path, bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
            except Exception as err:  # noqa: BLE001
                print("film:", err, file=sys.stderr)


def install(film: Film) -> None:
    """Every camera reader and every worker client made from here on also feeds the film."""
    open_reader, ask = uvc.UvcReader.__init__, perceive.WorkerClient.call

    def reader(self, device, size, on_frame, *args, **kwargs):
        name = kwargs.get("name", args[1] if len(args) > 1 else "camera")

        def both(bgr, t_ns):
            on_frame(bgr, t_ns)
            film.frame(name, bgr, t_ns)

        open_reader(self, device, size, both, *args, **kwargs)

    def call(self, kind, *args, **kwargs):
        t_ns = time.monotonic_ns()
        reply = ask(self, kind, *args, **kwargs)
        ms = round((time.monotonic_ns() - t_ns) / 1e6)
        film.line({"t": t_ns, "kind": kind, "ms": ms, "reply": reply[0]})
        return reply

    uvc.UvcReader.__init__, perceive.WorkerClient.call = reader, call


if __name__ == "__main__":
    install(Film(Path(os.environ["FILM"])))
    sys.argv = sys.argv[1:]
    sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))
    runpy.run_path(sys.argv[0], run_name="__main__")
