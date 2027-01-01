"""real_guard.py on processes of its own: the list, the stop, the watch and the token contract."""

import json
import os
import signal
import subprocess
import sys
import time

import pytest

from helpers import ROOT, load_script

SCRIPT = ROOT / "scripts" / "real_guard.py"
guard = load_script(SCRIPT)

pytestmark = pytest.mark.skipif(not os.path.isdir("/proc/self"), reason="needs Linux's /proc")

SLEEP = "import time; time.sleep(120)"
# A parent that starts a child, says its PID and waits for a line before it ends.
PARENT = (
    "import subprocess, sys; "
    f"c = subprocess.Popen([sys.executable, '-c', {SLEEP!r}]); "
    "print(c.pid, flush=True); sys.stdin.readline()"
)


@pytest.fixture
def started():
    """Starts processes in sessions of their own and ends them all after the test."""
    procs = []

    def start(*argv, **kwargs):
        procs.append(subprocess.Popen(list(argv), start_new_session=True, **kwargs))
        return procs[-1]

    yield start
    for p in procs:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except OSError:
            pass
        p.wait(timeout=10)


def sleeper(started):
    return started(sys.executable, "-c", SLEEP)


def daemon(started, tmp_path, name):
    """A process whose command line is an arm's daemon on ``name``."""
    fake = tmp_path / "bin" / "maker-arm-cli"
    fake.parent.mkdir(exist_ok=True)
    fake.write_text(SLEEP)
    return started(sys.executable, str(fake), "serve", "--interface", name)


def alive(pid):
    return guard.process(pid) is not None


def gone(*pids, within=5.0):
    until = time.monotonic() + within
    while any(alive(pid) for pid in pids) and time.monotonic() < until:
        time.sleep(0.02)
    return not any(alive(pid) for pid in pids)


def test_an_arms_daemon_is_told_by_its_command_line():
    assert (
        guard.interface(["/home/x/.cargo/bin/maker-arm-cli", "serve", "--interface", "can4"])
        == "can4"
    )
    assert guard.interface(["maker-arm-cli", "--sim", "serve"]) == "sim"
    assert guard.interface(["maker-arm-cli", "--can=can0", "serve"]) == "can0"
    assert guard.interface(["python3", "/tmp/maker-arm-cli", "serve"]) == "?"
    assert guard.interface(["maker-arm-cli", "release", "--interface", "can4"]) is None
    assert guard.interface(["python3", "real_eval_heap.py", "--serve"]) is None
    assert guard.on_can(["maker-arm-cli", "serve", "--interface", "can4"])
    for name in ("sim", "vcan0"):
        assert not guard.on_can(["maker-arm-cli", "serve", "--interface", name])


def test_stop_takes_down_a_listed_process_its_child_and_nothing_else(started, tmp_path):
    parent = started(sys.executable, "-c", PARENT, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    child = int(parent.stdout.readline())
    other = sleeper(started)
    pids = tmp_path / "deep" / "pids.jsonl"
    assert guard.add(pids, [parent.pid]) == {"added": [parent.pid], "listed": 1}
    summary = guard.stop(pids, grace_s=2.0)
    assert summary["alive"] == [] and summary["signalled"] == 2 and summary["stale"] == []
    assert gone(parent.pid, child) and alive(other.pid)


def test_the_session_of_a_listed_process_that_has_ended_is_still_the_lists(started, tmp_path):
    parent = started(sys.executable, "-c", PARENT, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    child = int(parent.stdout.readline())
    pids = tmp_path / "pids.jsonl"
    guard.add(pids, [parent.pid])
    parent.stdin.write(b"\n")
    parent.stdin.flush()
    parent.wait(timeout=10)
    assert alive(child)
    assert guard.stop(pids, grace_s=2.0)["alive"] == [] and gone(child)


def test_a_pid_that_another_process_has_now_is_never_signalled(started, tmp_path):
    other = sleeper(started)
    pids = tmp_path / "pids.jsonl"
    entry = {"pid": other.pid, "start": guard.process(other.pid)["start"] - 1, "argv": ["gone"]}
    pids.write_text(json.dumps(entry) + "\n")
    summary = guard.stop(pids, grace_s=0.2)
    assert summary["stale"] == [other.pid] and summary["signalled"] == 0 and alive(other.pid)


def test_a_process_that_ignores_the_first_signals_is_killed(started, tmp_path):
    deaf = started(
        sys.executable,
        "-c",
        "import signal, time; signal.signal(signal.SIGINT, signal.SIG_IGN); "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); print(1, flush=True); time.sleep(120)",
        stdout=subprocess.PIPE,
    )
    deaf.stdout.readline()
    pids = tmp_path / "pids.jsonl"
    guard.add(pids, [deaf.pid])
    summary = guard.stop(pids, grace_s=0.3)
    assert summary["alive"] == [] and gone(deaf.pid)


def test_a_daemon_on_a_can_interface_is_not_added_and_never_signalled(started, tmp_path):
    real = daemon(started, tmp_path, "can9")
    pids = tmp_path / "pids.jsonl"
    with pytest.raises(ValueError, match="can9"):
        guard.add(pids, [real.pid])
    assert guard.read_list(pids) == []
    # Even on the list by another way, it is left alone and named.
    pids.write_text(json.dumps({"pid": real.pid, "start": guard.process(real.pid)["start"]}) + "\n")
    summary = guard.stop(pids, grace_s=0.2)
    assert summary["can_daemons_left_alone"] == [real.pid] and summary["signalled"] == 0
    assert alive(real.pid)


def _watch(tmp_path, pids, *more):
    return subprocess.Popen(
        [sys.executable, str(SCRIPT), "watch", "--pids", str(pids), "--period_s", "0.05", *more],
        stdout=subprocess.PIPE,
        text=True,
    )


def _token(watch, timeout=20):
    out, _ = watch.communicate(timeout=timeout)
    lines = [x for x in out.splitlines() if x.startswith("GUARD_")]
    assert len(lines) == 1
    return lines[0].partition(" ")[0], json.loads(lines[0].partition(" ")[2])


def test_the_watch_takes_the_list_down_when_another_arms_daemon_appears(started, tmp_path):
    mine, simulated = sleeper(started), daemon(started, tmp_path, "sim")
    pids = tmp_path / "pids.jsonl"
    guard.add(pids, [mine.pid, simulated.pid])
    watch = _watch(tmp_path, pids, "--grace_s", "2")
    time.sleep(0.5)  # the list's own simulated daemon does not trip it
    assert watch.poll() is None and alive(mine.pid)
    late = sleeper(started)  # a process added while the watch runs is the list's too
    guard.add(pids, [late.pid])
    real = daemon(started, tmp_path, "can9")
    token, summary = _token(watch)
    assert token == "GUARD_OK" and watch.returncode == 0
    assert [d["pid"] for d in summary["tripped"]] == [real.pid]
    assert summary["tripped"][0]["interface"] == "can9" and summary["alive"] == []
    assert gone(mine.pid, simulated.pid, late.pid) and alive(real.pid)
    assert summary["down_s"] < 2.0


def test_the_watch_ends_on_a_signal_with_nothing_stopped(started, tmp_path):
    mine = sleeper(started)
    pids = tmp_path / "pids.jsonl"
    guard.add(pids, [mine.pid])
    watch = _watch(tmp_path, pids)
    time.sleep(0.4)
    watch.send_signal(signal.SIGTERM)
    token, summary = _token(watch)
    assert token == "GUARD_OK" and summary["tripped"] is None and summary["ended"] == "SIGTERM"
    assert alive(mine.pid)


def test_the_script_honours_the_token_contract():
    text = SCRIPT.read_text()
    assert "GUARD_OK " in text and "GUARD_FAIL " in text and "os._exit(main())" in text


def _run(*argv):
    out = subprocess.run(
        [sys.executable, str(SCRIPT), *argv],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    return out.returncode, [x for x in out.stdout.splitlines() if x.startswith("GUARD_")]


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["add", "--pids", "x"],
        ["stop", "--pids", "x", "--grace_s", "-1"],
        ["watch", "--pids", "x", "--period_s", "0"],
    ],
)
def test_a_usage_error_prints_one_failing_token(argv):
    code, lines = _run(*argv)
    assert code == 2 and len(lines) == 1
    assert json.loads(lines[0].partition(" ")[2])["reason"].startswith("usage: ")


def test_each_exit_path_prints_one_token(started, tmp_path):
    mine = sleeper(started)
    pids = tmp_path / "pids.jsonl"
    code, lines = _run("add", "--pids", str(pids), str(mine.pid))
    assert code == 0 and len(lines) == 1 and lines[0].startswith("GUARD_OK ")
    code, lines = _run("add", "--pids", str(pids), "999999999")
    assert code == 1 and len(lines) == 1 and "no process" in lines[0]
    code, lines = _run("stop", "--pids", str(pids), "--grace_s", "1")
    assert code == 0 and len(lines) == 1 and lines[0].startswith("GUARD_OK ")
    assert gone(mine.pid)
    code, lines = _run("stop", "--pids", str(tmp_path / "none.jsonl"))
    assert code == 0 and json.loads(lines[0].partition(" ")[2])["signalled"] == 0
