"""``scripts/real_buttons.py``: a press starts nothing that moves the arm without its ``confirm``."""

import os
import subprocess
import sys
import threading
import time

import pytest

from helpers import load_script

SCRIPT = """
echo "$1" >> "$SEEN"
case $1 in
  status) echo "  the arm is at its rest  " ;;
  halt) touch "$SEEN.halt"; echo "the arm holds" ;;
  look) echo "4 boxes"; echo "no brick"; exit 1 ;;
  serve)
    echo loads
    read -r -p "Is a person there? Type yes: " ANSWER
    [ "$ANSWER" = yes ] || { echo "NO: nothing started"; exit 1; }
    echo torque >> "$SEEN"; T=$(tty); (sleep 0.5; echo "THE SHOULDER IS HOT" > "$T") > /dev/null 2>&1 & echo "GOOD serve"; sleep 1 ;;
  go) until [ -e "$SEEN.halt" ]; do sleep 0.02; done; echo "$ARM_IF holds"; exit 3 ;;
  home) echo "GOOD home" ;;
esac
"""


@pytest.fixture
def arm(tmp_path, monkeypatch):
    """(steps, what they said, what the script did), and nothing of it runs on after the test."""
    module = load_script("real_buttons")
    (tmp_path / "arm.v1").write_text(SCRIPT)
    (tmp_path / "arm").symlink_to("arm.v1")
    monkeypatch.setattr(module, "MOVING", "no such step runs")
    said, seen = [], tmp_path / "seen"
    env = {**os.environ, "SEEN": str(seen), "ARM_IF": "sim"}
    steps = module.Steps(tmp_path / "arm", env, tmp_path / "logs", said.append)
    stop = threading.Event()

    def run():
        while not stop.wait(0.02):
            steps.poll()

    thread = threading.Thread(target=run)
    thread.start()
    yield Arm(module, steps, said, lambda: seen.read_text().split() if seen.exists() else [])
    (tmp_path / "seen.halt").touch()
    steps.press("halt")
    stop.set()
    thread.join()


class Arm:
    def __init__(self, module, steps, said, did):
        self.module, self.press, self.said, self.did = module, steps.press, said, did

    def hears(self, text, timeout_s=5.0):
        end = time.monotonic() + timeout_s
        while not any(text in line for line in self.said):
            assert time.monotonic() < end, (text, self.said)
            time.sleep(0.01)


def test_what_moves_nothing_answers_at_once(arm):
    assert arm.press("status") == (True, "the arm is at its rest")
    assert arm.press("look") == (False, "no brick")
    assert arm.said[-2:] == ["look: ended (1)", "no brick"]
    assert arm.press("confirm")[0] is False


@pytest.mark.parametrize("step", ["go", "home"])
def test_a_motion_waits_for_its_confirm(arm, step):
    ok, question = arm.press(step)
    assert ok and "the arm MOVES. version: arm.v1. Person at RED" in question and arm.did() == []
    assert arm.said[-1] == f"CONFIRM {step}? (30 s)" and max(map(len, arm.said)) <= 22
    assert arm.press("confirm")[0]
    arm.press("halt")
    arm.hears(f"{step}: ended")
    assert arm.did().count(step) == 1
    assert arm.press("confirm")[0] is False  # one confirm, one motion


def test_a_new_version_behind_the_link_is_used_and_named(arm, tmp_path):
    def link(version):
        (tmp_path / version).write_text(f"echo {version} $1 >> $SEEN\n" + SCRIPT)
        (tmp_path / "arm").unlink()
        (tmp_path / "arm").symlink_to(version)

    link("arm.v2")
    assert "version: arm.v2" in arm.press("home")[1]
    link("arm.v3")  # after the question: the person confirms the version that it named
    arm.press("confirm")
    arm.hears("home: ended (0)")
    assert arm.did() == ["arm.v2", "home", "home"]
    arm.press("serve")
    arm.hears("version: arm.v3")


def test_a_confirm_that_comes_late_starts_nothing(arm, monkeypatch):
    monkeypatch.setattr(arm.module, "CONFIRM_S", 0.1)
    arm.press("go")
    arm.hears("go: too late")
    assert arm.press("confirm")[0] is False and arm.did() == []
    arm.press("serve")
    arm.hears("serve: too late")
    arm.hears("NO: nothing started")
    assert "torque" not in arm.did()


def test_the_torque_waits_for_the_confirm_of_the_scripts_own_question(arm):
    assert arm.press("serve")[0]
    arm.hears("CONFIRM serve?")
    assert "torque" not in arm.did()
    assert arm.press("go") == arm.press("serve") == (False, "NO: press CONFIRM")
    assert arm.press("confirm")[0]
    assert arm.press("go") == (False, "NO: serve still runs")
    arm.hears("serve: ended (0)")
    assert "torque" in arm.did()
    arm.hears("THE SHOULDER IS HOT")  # heat.py writes to serve's terminal


def test_halt_works_beside_a_step_and_takes_back_a_question(arm):
    arm.press("go")
    arm.press("halt")
    assert arm.press("confirm")[0] is False
    arm.press("serve")
    ok, says = arm.press("halt")  # before the question came
    assert ok and says.startswith("the arm holds") and says.endswith("RED button!")
    arm.hears("NO: nothing started")
    assert "torque" not in arm.did() and "go" not in arm.did()


def test_a_step_in_a_terminal_counts(arm, monkeypatch):
    arm.press("go")
    monkeypatch.setattr(arm.module, "MOVING", f"^{sys.executable}")
    assert arm.press("confirm") == (False, "NO: a terminal's step runs")
    assert arm.press("home")[0] is False and arm.did() == []


def test_a_running_step_is_found_by_the_arms_script(tmp_path):
    moving = load_script("real_buttons").MOVING
    path = tmp_path / "real_steps" / "arm.sh"
    path.parent.mkdir()
    path.write_text("sleep 5; true")
    found = lambda: (
        str(step.pid)
        in subprocess.run(
            ["pgrep", "-f", moving], capture_output=True, text=True, check=False
        ).stdout.split()
    )
    for word, moves in (("go", True), ("status", False)):
        step = subprocess.Popen(["bash", str(path), word], start_new_session=True)
        time.sleep(0.2)
        try:
            assert found() is moves
        finally:
            os.killpg(step.pid, 9)
            step.wait()


def test_a_usage_error_prints_the_fail_token():
    out = subprocess.run(
        [sys.executable, "scripts/real_buttons.py", "--script", "arm"],  # no default for the arm
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode == 2 and out.stdout.startswith("BUTTONS_FAIL ")
