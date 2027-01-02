"""The steps of the arm's script (``real_steps/arm.sh``) as buttons in Conduit.

    source /opt/ros/jazzy/setup.bash
    ROS_DOMAIN_ID=123 PYTHONPATH=$PWD/source:$PYTHONPATH \\
        .venv/bin/python scripts/real_buttons.py --script ~/arm --arm_if sim

It serves ``/arm/<step>`` (``std_srvs/Trigger``) on the router of ``real_router.py``, which lets the
network call them only with ``--buttons``. Nothing proves who presses: every device on that network
can. ``halt`` is no e-stop: the arm holds with its torque on, and a lost Wi-Fi takes the button away.
A person stands at the red button from ``serve`` to the end of ``home``.

- ``status`` and ``look`` move nothing. ``halt`` ends the motion and the arm holds. It asks nothing
  and waits for no other button.
- ``serve``, ``go`` and ``home`` ask, and only ``confirm`` within ``CONFIRM_S`` starts them. ``serve``
  first loads the client, about a minute, and asks when the script does: with the torque still off.
- ``--script`` may be a link to the version in use. Each press follows it anew, and the question names
  the version that ``confirm`` starts.
- One step runs at a time, one from a terminal counts too. A step is a process of its own, so a lost
  phone, or the end of this program, neither stops it nor drops the arm.

What a step says goes to ``/arm/state`` and the ROS log. The newest line comes again every second with
the time, so a clock that stands still says that no button works. This program runs until SIGINT or SIGTERM.
It prints ``BUTTONS_READY`` and exactly one ``BUTTONS_OK`` or ``BUTTONS_FAIL {reason}`` line.
"""

import argparse
import json
import os
import pty
import signal
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))

STEPS = ("status", "look", "halt", "serve", "go", "home", "confirm")
CONFIRM_S = 30.0
ANSWER_S = 4.0
"""For an answer with a result. Conduit gives up after 5 s."""
QUESTION = "Type yes"
"""In the script's question before the torque comes on."""
ASKS = {"serve": "serve: TORQUE goes ON", "go": "go: the arm MOVES", "home": "home: the arm MOVES"}
HOLDS = ("HALT: the arm HOLDS", "Torque is still ON", "Danger? RED button!")
"""Short lines: a log panel as wide as an iPhone shows about 30 characters, one of half the width 12."""
MOVING = "^bash [^ ]*real_steps/arm.sh (check|serve|walk|jaws|client|up|back|go|home)"
"""A running step, as ``pgrep -f`` finds it."""
NOT_THE_ARMS = ("ROS_", "AMENT_", "RMW_", "ZENOH_", "PYTHON", "LD_")
"""The start of environment variables that the script does not get: a login shell has none."""


class TokenArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        print("BUTTONS_FAIL " + json.dumps({"reason": "usage", "detail": message}), flush=True)
        os._exit(2)


def build_parser() -> argparse.ArgumentParser:
    p = TokenArgumentParser(description=__doc__)
    p.add_argument("--script", required=True, help="the arm's script, called with one step")
    p.add_argument("--arm_if", required=True, help="ARM_IF of the script: sim, or the arm's CAN")
    p.add_argument("--logs", default="~/data/conduit-view/steps", help="what each step said")
    return p


class Steps:
    """Runs the script's steps, one at a time. ``press`` may be called from several threads.
    ``poll``, a few times a second, hands each line that a step says to ``say``."""

    def __init__(self, script: Path, env: dict, logs: Path, say):
        self._script, self._env, self._logs, self._say = script, env, logs, say
        self._lock = threading.Lock()
        self._reading = threading.Lock()  # one `status` at a time, so `halt` always finds a thread
        self._step, self._child, self._out = "", None, None
        self._version = script  # of the running step
        self._rest = b""  # of a line
        self._asks = None  # the step that waits for `confirm`, until when, and its script
        self._tty = None  # our end of serve's terminal
        self._answered = False

    def press(self, step: str) -> tuple[bool, str]:
        ok, lines = self._press(step)
        for line in lines:
            self._say(line)
        return ok, ". ".join(lines)

    def _press(self, step: str) -> tuple[bool, list[str]]:
        if step == "status":
            if not self._reading.acquire(blocking=False):
                return False, ["the last status still runs"]
            try:
                return self._now("status")
            finally:
                self._reading.release()
        if step == "halt":
            with self._lock:
                self._asks = None
                self._answer("no")
            ok, now = self._now("halt")
            return ok, now if "no daemon" in now[0] else [*now, *HOLDS]
        with self._lock:
            if step == "confirm":
                return self._confirm()
            if busy := self.busy():
                return False, [f"NO: {busy}"]
            self._asks = None
            script = self._script.resolve()  # a script looks for its own folder
            if step in ("go", "home"):
                return True, self._ask(step, script)
            child, log = self._start(step, script)
        if step == "serve":
            return True, ["serve: loads ~1 min", "Torque is still OFF"]
        try:
            child.wait(timeout=ANSWER_S)
        except subprocess.TimeoutExpired:
            return True, [f"{step} runs, wait"]
        self.poll()  # so that the next press finds no step that runs
        return child.returncode == 0, [_last_line(log.read_text(errors="replace"))]

    def _ask(self, step: str, script: Path) -> list[str]:
        """Wait for ``confirm``. What the person reads before it, the newest line last."""
        self._asks = (step, time.monotonic() + CONFIRM_S, script)
        version, question = f"version: {script.name}", f"CONFIRM {step}? ({CONFIRM_S:.0f} s)"
        return [ASKS[step], version, "Person at RED button?", "Shelf clear?", question]

    def busy(self) -> str:
        if self._child is not None:
            return f"{self._step} still runs" if self._asks is None else "press CONFIRM"
        seen = subprocess.run(["pgrep", "-f", MOVING], capture_output=True, check=False).stdout
        return "a terminal's step runs" if seen else ""

    def _now(self, step: str) -> tuple[bool, list[str]]:
        """A step that ends at once, beside whatever runs."""
        out = subprocess.run(
            ["bash", self._script.resolve(), step], env=self._env, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=ANSWER_S,
            check=False,
        )  # fmt: skip
        return out.returncode == 0, [" ".join(out.stdout.split()) or "no answer"]

    def _start(self, step: str, script: Path) -> tuple[subprocess.Popen, Path]:
        self._logs.mkdir(parents=True, exist_ok=True)
        path = self._logs / f"{time.strftime('%Y%m%d_%H%M%S')}.{step}.log"
        stdin = subprocess.DEVNULL
        if step == "serve":  # a question needs a terminal, and the heat warning writes to it later
            if self._tty is not None:
                os.close(self._tty)
            self._tty, stdin = pty.openpty()
            os.set_blocking(self._tty, False)
            self._answered = False
        with open(path, "wb") as log:
            self._child = subprocess.Popen(
                ["bash", script, step], env=self._env, stdin=stdin, stdout=log,
                stderr=subprocess.STDOUT, start_new_session=True,
            )  # fmt: skip
        if step == "serve":
            os.close(stdin)
        self._step, self._out, self._rest = step, open(path, "rb"), b""  # noqa: SIM115
        self._version = script
        return self._child, path

    def _answer(self, word: str) -> None:
        """Answer serve's question, once. The word waits in the terminal until the script reads it."""
        if self._child is not None and self._step == "serve" and not self._answered:
            self._answered = True
            os.write(self._tty, f"{word}\n".encode())

    def _confirm(self) -> tuple[bool, list[str]]:
        asks, self._asks = self._asks, None
        if asks is None or time.monotonic() > asks[1]:
            if asks is not None and asks[0] == "serve":
                self._answer("no")
            return False, ["NO: nothing to CONFIRM"]
        if asks[0] == "serve":
            self._answer("yes")
            return True, ["TORQUE comes ON"]
        if busy := self.busy():
            return False, [f"NO: {busy}"]
        self._start(asks[0], asks[2])
        return True, [f"{asks[0]} starts"]

    def poll(self) -> None:
        said, asking = [], []
        with self._lock:
            if self._tty is not None:
                try:
                    said += os.read(self._tty, 4096).decode(errors="replace").splitlines()
                except OSError:  # nothing there, or nobody has the terminal open
                    pass
            if self._child is not None:
                ended = self._child.poll()  # before the last read: nothing comes after it
                *lines, self._rest = (self._rest + self._out.read()).split(b"\n")
                text = [line.decode(errors="replace") for line in lines]
                asked = self._step == "serve" and QUESTION.encode() in self._rest
                if asked and not self._answered and self._asks is None:
                    asking = self._ask("serve", self._version)
                if ended is not None:
                    text += [self._rest.decode(errors="replace"), f"ended ({ended})"]
                    self._out.close()
                    self._child = None
                    if self._asks is not None and self._asks[0] == "serve":
                        self._asks = None
                said += [f"{self._step}: {line}" for line in text if line.strip()] + asking
            if self._asks is not None and time.monotonic() > self._asks[1]:
                said.append(f"{self._asks[0]}: too late, not started")
                if self._asks[0] == "serve":
                    self._answer("no")
                self._asks = None
        for line in said:
            if line.strip():
                self._say(line.strip())


def _last_line(text: str) -> str:
    return next((x for x in reversed(text.splitlines()) if x.strip()), "no answer").strip()


def _run(args) -> tuple[str, int]:
    script = Path(args.script).expanduser().absolute()
    if not script.exists():
        return "BUTTONS_FAIL " + json.dumps({"reason": f"no script {script}"}), 1
    env = {k: v for k, v in os.environ.items() if not k.startswith(NOT_THE_ARMS)}
    env["ARM_IF"] = args.arm_if
    os.environ["RMW_IMPLEMENTATION"] = "rmw_zenoh_cpp"  # rclpy's import loads the one named here
    from maker_arm_lab.real import ros

    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    server = None
    steps = Steps(script, env, Path(args.logs).expanduser(), lambda line: server.say(line))
    server = ros.ButtonServer(STEPS, steps.press)
    try:
        server.say(f"{steps.busy() or 'ready'}, on {args.arm_if}")
        print("BUTTONS_READY", flush=True)
        beat = 0.0
        while not stop.wait(0.2):
            steps.poll()
            if time.monotonic() > beat:
                beat = time.monotonic() + 1.0
                server.beat()
    finally:
        server.close()
    return "BUTTONS_OK", 0


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        token, code = _run(args)
    except Exception as err:  # noqa: BLE001 -- any uncaught error must still print a token
        detail = f"{err}\n{traceback.format_exc()}"
        token, code = "BUTTONS_FAIL " + json.dumps({"reason": "exception", "detail": detail}), 1
    print(token, flush=True)
    return code


if __name__ == "__main__":
    os._exit(main())
