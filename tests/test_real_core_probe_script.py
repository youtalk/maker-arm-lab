"""real_core_probe.py on a made-up /proc and on a process of its own: the readings, the record,
the report and the token contract."""

import ast
import json
import os
import shutil
import signal
import subprocess
import sys
import time

import pytest

from helpers import ROOT, load_script

SCRIPT = ROOT / "scripts" / "real_core_probe.py"
probe = load_script(SCRIPT)

SOFTIRQS = """                    CPU0       CPU4       CPU5
          HI:          0          0          0
       TIMER:        100        200       {timer}
      NET_RX:          5          6       {net_rx}
"""
INTERRUPTS = """           CPU0       CPU4       CPU5
 17:        900        800       {timer}     GICv3  27 Level     arch_timer
 95:          0         10          3     GICv3 120 Level     xhci-hcd:usb1
IPI0:        10         20          7       Rescheduling interrupts
ERR:          0
"""


def put(path, text):
    """Replaces a file at once, as the kernel's files change: no reader sees half of it."""
    new = path.with_name(path.name + ".new")
    new.write_text(text)
    os.replace(new, path)


def stat(tid, name, parent=1, minflt=0, majflt=0, core=0, rt_priority=0, policy=0):
    fields = ["0"] * 50  # fields 3 to 52 of the line
    fields[0], fields[1] = "S", str(parent)
    fields[7], fields[9] = str(minflt), str(majflt)
    fields[36], fields[37], fields[38] = str(core), str(rt_priority), str(policy)
    return f"{tid} ({name}) " + " ".join(fields) + "\n"


def thread(proc, pid, tid, name, run_ns=0, wait_ns=0, slices=0, vol=0, **kwargs):
    """A thread of the made-up /proc. A process's first thread also gets the process's own
    files, where the kernel threads are looked up."""
    homes = [proc / str(pid) / "task" / str(tid)] + ([proc / str(pid)] if pid == tid else [])
    for home in homes:
        home.mkdir(parents=True, exist_ok=True)
        put(home / "stat", stat(tid, name, **kwargs))
        put(home / "schedstat", f"{run_ns} {wait_ns} {slices}\n")
        put(
            home / "status",
            f"Name:\t{name}\nvoluntary_ctxt_switches:\t{vol}\nnonvoluntary_ctxt_switches:\t0\n",
        )


def counts(proc, timer=1000, net_rx=50):
    put(proc / "softirqs", SOFTIRQS.format(timer=timer, net_rx=net_rx))
    put(proc / "interrupts", INTERRUPTS.format(timer=timer))


@pytest.fixture
def machine(tmp_path):
    """A /proc with the daemon (pid 100, its loop thread 101 at FIFO 80 on core 5), a worker
    (pid 200, one thread on core 5) and kernel threads, two of them core 5's."""
    proc = tmp_path / "proc"
    thread(proc, 100, 100, "maker-arm-cli", core=2)
    thread(proc, 100, 101, "arm loop (rt)", core=5, rt_priority=80, policy=1)
    thread(proc, 100, 102, "helper", core=3, rt_priority=10, policy=2)
    thread(proc, 200, 200, "python", core=7)
    thread(proc, 200, 201, "worker", core=5)
    thread(proc, 2, 2, "kthreadd", parent=0)
    thread(proc, 30, 30, "ksoftirqd/5", parent=2, core=5)
    thread(proc, 31, 31, "kworker/5:1H-kblockd", parent=2, core=5)
    thread(proc, 32, 32, "kworker/u28:3", parent=2, core=5)
    thread(proc, 33, 33, "ksoftirqd/15", parent=2, core=5)
    thread(proc, 34, 34, "user/5", parent=1, core=5)
    counts(proc)
    return proc


def test_a_stat_line_is_read_past_a_name_with_spaces_and_brackets():
    line = stat(7, "arm (loop) x", parent=3, minflt=11, majflt=2, core=5, rt_priority=80, policy=1)
    assert probe.parse_stat(line) == {
        "name": "arm (loop) x",
        "parent": 3,
        "minflt": 11,
        "majflt": 2,
        "core": 5,
        "rt_priority": 80,
        "policy": 1,
    }
    for text in (None, "", "7 (cut"):
        assert probe.parse_stat(text) is None


def test_one_cores_counts_are_found_by_the_header():
    assert probe.core_column(SOFTIRQS.format(timer=9, net_rx=4), 5) == {
        "HI": 0,
        "TIMER": 9,
        "NET_RX": 4,
    }
    assert probe.core_column(INTERRUPTS.format(timer=9), 4) == {
        "17 GICv3 27 Level arch_timer": 800,
        "95 GICv3 120 Level xhci-hcd:usb1": 10,
        "IPI0 Rescheduling interrupts": 20,
    }
    with pytest.raises(ValueError, match="CPU1"):
        probe.core_column(SOFTIRQS.format(timer=9, net_rx=4), 1)
    with pytest.raises(ValueError, match="no interrupt counts"):
        probe.core_column(None, 5)
    assert probe.risen({"a": 1, "b": 5}, {"a": 1, "b": 7, "c": 2}) == {"b": 2, "c": 2}


def test_the_threads_counters_are_read_and_a_thread_that_is_gone_reads_as_none(machine):
    thread(machine, 100, 101, "arm loop (rt)", 5000, 700, 3, vol=3, minflt=4, majflt=1, core=5)
    assert probe.counters(machine / "100" / "task" / "101") == {
        "run_ns": 5000,
        "wait_ns": 700,
        "slices": 3,
        "core": 5,
        "minflt": 4,
        "majflt": 1,
        "vol": 3,
        "invol": 0,
    }
    assert probe.counters(machine / "100" / "task" / "999") is None


def test_the_real_time_thread_is_the_one_with_the_highest_priority(machine):
    assert probe.rt_thread(machine, 100) == 101
    with pytest.raises(ValueError, match="no real-time thread"):
        probe.rt_thread(machine, 200)


def test_a_cores_kernel_threads_are_told_by_their_names(machine):
    assert probe.core_kthreads(machine, 5) == [30, 31]
    assert probe.of_core("migration/5", 5) and probe.of_core("kworker/5:2-events", 5)
    for name in ("kworker/u28:3", "ksoftirqd/15", "irq/5-name", "kworker/15:0", "python"):
        assert not probe.of_core(name, 5)


def test_the_others_on_the_core_are_listed_with_the_time_they_ran(machine):
    others = probe.Others(machine, [100, 200], 5, skip=101)
    others.rescan()
    first = [[200, 201, "worker", None], [30, 30, "ksoftirqd/5", None]]
    assert others.look() == [*first, [31, 31, "kworker/5:1H-kblockd", None]]
    thread(machine, 200, 201, "worker", run_ns=2_000_000, core=5)
    thread(machine, 30, 30, "ksoftirqd/5", run_ns=500_000, parent=2, core=5)
    assert others.look() == [[200, 201, "worker", 2.0], [30, 30, "ksoftirqd/5", 0.5]]
    assert others.look() == []
    thread(machine, 200, 201, "worker", run_ns=9_000_000, core=7)  # it ran on another core
    assert others.look() == []
    thread(machine, 200, 201, "worker", run_ns=9_500_000, core=5)
    assert others.look() == [[200, 201, "worker", None]]


def _run(*argv):
    out = subprocess.run(
        [sys.executable, str(SCRIPT), *argv],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    return out.returncode, [x for x in out.stdout.splitlines() if x.startswith("PROBE_")], out


def _token(line):
    return json.loads(line.partition(" ")[2])


def _rows(path, at_least, within=20.0):
    """The record's samples, once it holds ``at_least`` whole lines of them."""
    until = time.monotonic() + within
    while True:
        lines = path.read_text().splitlines(keepends=True) if path.exists() else []
        rows = [json.loads(x) for x in lines if x.endswith("\n")]
        if len(rows) > at_least or time.monotonic() > until:
            assert len(rows) > at_least, "the sampler wrote too few samples"
            return rows[0], rows[1:]
        time.sleep(0.02)


@pytest.fixture
def sampler(machine, tmp_path):
    """Starts the sampler on the made-up /proc and ends it after the test."""
    out = tmp_path / "rec" / "core.jsonl"
    argv = ["sample", "--proc", str(machine), "--pid", "100", "--watch", "200", "--out", str(out)]
    proc = subprocess.Popen(
        [sys.executable, str(SCRIPT), *argv, "--period_s", "0.05"],
        stdout=subprocess.PIPE,
        text=True,
    )
    yield proc, out
    if proc.poll() is None:
        proc.kill()
    proc.wait(timeout=10)


def test_the_sampler_writes_what_rose_and_ends_with_the_thread(machine, sampler):
    proc, out = sampler
    header, rows = _rows(out, 2)
    assert {k: header[k] for k in ("pid", "tid", "name", "policy", "rt_priority", "cpu")} == {
        "pid": 100,
        "tid": 101,
        "name": "arm loop (rt)",
        "policy": "FIFO",
        "rt_priority": 80,
        "cpu": 5,
    }
    assert 5 not in header["sampler_cpus"] and header["watch"] == [200]
    quiet = len(rows)
    thread(machine, 100, 101, "arm loop (rt)", 0, 3_000_000, 1, core=5, rt_priority=80, policy=1)
    thread(machine, 200, 201, "worker", run_ns=2_000_000, core=5)
    counts(machine, timer=1000, net_rx=90)
    _, rows = _rows(out, quiet + 3)
    shutil.rmtree(machine / "100" / "task" / "101")
    text = proc.communicate(timeout=20)[0]
    lines = [x for x in text.splitlines() if x.startswith("PROBE_")]
    assert proc.returncode == 0 and len(lines) == 1 and lines[0].startswith("PROBE_OK ")
    summary = _token(lines[0])
    assert summary["ended"] == "thread gone" and summary["tid"] == 101 and summary["cpu"] == 5
    _, rows = _rows(out, 0)
    assert summary["samples"] == len(rows)
    assert all(r["softirq"] == {} and r["wait_ns"] == 0 for r in rows[:quiet])
    assert [r["softirq"] for r in rows if r["softirq"]] == [{"NET_RX": 40}]
    assert [r["others"] for r in rows if any(o[3] for o in r["others"])] == [
        [[200, 201, "worker", 2.0]]
    ]
    assert rows[-1]["wait_ns"] == 3_000_000 and all(r["irq"] == {} for r in rows)
    assert all(r["cost_ms"] >= 0 and r["late_ms"] >= 0 and r["k"] == "s" for r in rows)
    code, lines, shown = _run("report", "--samples", str(out), "--top", "1")
    assert code == 0 and _token(lines[0])["readings"] == {"waited": 1}
    assert "NET_RX 40 (usual 0)" in shown.stdout and "worker [200/201] 2 ms" in shown.stdout


def test_the_sampler_ends_on_a_signal_and_keeps_its_record(sampler):
    proc, out = sampler
    _rows(out, 2)
    proc.send_signal(signal.SIGTERM)
    text = proc.communicate(timeout=20)[0]
    lines = [x for x in text.splitlines() if x.startswith("PROBE_")]
    assert proc.returncode == 0 and len(lines) == 1
    assert _token(lines[0])["ended"] == "SIGTERM" and _token(lines[0])["samples"] >= 2


@pytest.mark.skipif(
    not os.path.exists("/proc/self/schedstat") or len(os.sched_getaffinity(0)) < 2,
    reason="needs Linux's scheduling statistics and a second core",
)
def test_the_sampler_reads_a_live_process_from_another_core(tmp_path):
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        out = tmp_path / "live.jsonl"
        pid = str(child.pid)
        code, lines, _ = _run("sample", "--pid", pid, "--out", str(out), "--seconds", "0.3")
        assert code == 1 and "no real-time thread" in lines[0]
        timing = ["--seconds", "0.4", "--period_s", "0.05"]
        code, lines, _ = _run("sample", "--pid", pid, "--tid", pid, "--out", str(out), *timing)
        assert code == 0 and len(lines) == 1 and _token(lines[0])["ended"] == "seconds"
        header, rows = _rows(out, 2)
        assert header["cpu"] not in header["sampler_cpus"] and header["tid"] == child.pid
        assert all(r["run_ns"] >= 0 and r["wait_ns"] >= 0 and "vol" in r for r in rows)
        code, lines, _ = _run("sample", "--pid", pid, "--tid", pid, "--out", str(out), *timing)
        assert code == 1 and "FileExistsError" in lines[0]
    finally:
        child.kill()
        child.wait(timeout=10)


T0 = 1_800_000_000.0


def record(path, n=50, changes=None):
    """A record of ``n`` samples 0.1 s apart. Each sample the thread runs 3 ms and waits
    0.05 ms more; ``changes`` adds to single samples."""
    changes = changes or {}
    lines = [{"k": "header", "version": 1, "pid": 100, "tid": 101, "name": "arm loop (rt)"}]
    lines[0].update(policy="FIFO", rt_priority=80, cpu=5, period_s=0.1, watch=[200], t=T0)
    total = {"run_ns": 0, "wait_ns": 0, "slices": 0, "minflt": 0, "majflt": 0, "vol": 0}
    for k in range(n):
        more = changes.get(k, {})
        total["run_ns"] += 3_000_000 + more.get("run_ns", 0)
        total["wait_ns"] += 50_000 + more.get("wait_ns", 0)
        total["majflt"] += more.get("majflt", 0)
        total["slices"] += 20
        total["vol"] += 20
        row = {"k": "s", "t": T0 + 0.1 * k, "late_ms": 0.1, "cost_ms": 0.8, **total, "core": 5}
        row.update(invol=0, softirq={"TIMER": 25, **more.get("softirq", {})})
        row.update(irq={"17 arch_timer": 25}, others=more.get("others", []))
        lines.append(row)
    path.write_text("".join(json.dumps(x) + "\n" for x in lines))
    return path


CHANGES = {
    20: {"wait_ns": 3_000_000, "softirq": {"NET_RX": 400}, "others": [[200, 201, "worker", 40.0]]},
    30: {"run_ns": 4_000_000, "majflt": 1},
}


def test_an_event_is_read_from_the_samples_around_it(tmp_path):
    _, rows = probe.load_samples(record(tmp_path / "core.jsonl", changes=CHANGES))
    usual = probe.Usual(probe.intervals(rows))
    assert usual.rate("wait_ms") == pytest.approx(0.5) and usual.rate("run_ms") == pytest.approx(30)
    waited = probe.read_event(usual, T0 + 1.97, 0.15, 0.5)
    assert waited["reading"] == ["waited"] and waited["samples"] == 4
    assert waited["wait_ms"] == pytest.approx(3.2) and waited["wait_extra_ms"] == pytest.approx(3.0)
    assert waited["softirq"][:2] == [
        {"name": "NET_RX", "count": 400, "usual": 0},
        {"name": "TIMER", "count": 100, "usual": 100},
    ]
    assert waited["irq"] == [{"name": "17 arch_timer", "count": 100, "usual": 100}]
    assert waited["others"] == [{"pid": 200, "tid": 201, "name": "worker", "ms": 40.0}]
    assert waited["cores"] == [5] and waited["vol"] == 80
    long = probe.read_event(usual, T0 + 2.95, 0.15, 0.5)
    assert long["reading"] == ["ran long", "major faults"] and long["majflt"] == 1
    assert long["run_extra_ms"] == pytest.approx(4.0) and long["others"] == []
    assert probe.read_event(usual, T0 + 4.0, 0.15, 0.5)["reading"] == ["no trace"]
    assert probe.read_event(usual, T0 + 1.97, 0.15, 3.5)["reading"] == ["no trace"]
    assert probe.read_event(usual, T0 + 100.0, 0.15, 0.5) is None
    assert probe.read_event(usual, T0 - 1.0, 0.15, 0.5) is None


def test_a_record_cut_at_its_end_is_read_and_a_broken_one_is_not(tmp_path):
    path = record(tmp_path / "core.jsonl", n=5)
    path.write_text(path.read_text() + '{"k": "s", "t": 18')
    assert len(probe.load_samples(path)[1]) == 5
    path.write_text("not json\n" + path.read_text())
    with pytest.raises(ValueError, match="line 1 is not JSON"):
        probe.load_samples(path)
    with pytest.raises(ValueError, match="fewer than two samples"):
        probe.load_samples(record(tmp_path / "one.jsonl", n=1))


def test_an_events_time_is_epoch_seconds_a_time_of_the_records_day_or_a_date_and_time():
    day = time.mktime((2027, 1, 1, 3, 0, 0, 0, 0, -1))
    at = time.mktime((2027, 1, 1, 9, 42, 15, 0, 0, -1)) + 0.03
    assert probe.parse_at("1798825335.25", day) == 1798825335.25
    assert probe.parse_at("09:42:15.03", day) == pytest.approx(at)
    assert probe.parse_at("2027-01-01T09:42:15.030", day) == pytest.approx(at)
    assert probe.clock(at) == "09:42:15.030"
    with pytest.raises(ValueError):
        probe.parse_at("soon", day)


def telemetry(path, first_unix):
    """The daemon's file: ticks 0 to 9 at 5 ms with one period of 8 ms before tick 5, two
    dropped rows, ticks 12 and 13, and a last line that the exit cut."""
    t, lines = 2.0, ['{"k": "header", "version": 1}', '{"k": "m", "mode": "hold", "unix_ns": 1}']
    for tick in [*range(10), 12, 13]:
        t += 0.008 if tick == 5 else 0.015 if tick == 12 else 0.005
        lines.append(json.dumps({"k": "l", "t": t, "tick": tick, "clamped": False}))
        if tick in (4, 9):
            late = 0.004 if tick == 4 else 0.001  # how long after its last row a drain is written
            unix_ns = round((first_unix - 2.005 + t + late) * 1e9)
            lines.append(json.dumps({"k": "d", "unix_ns": unix_ns, "t": t, "dropped_loop": 0}))
    path.write_text("\n".join(lines) + '\n{"k": "l", "t": 2.')
    return path


def test_late_periods_are_found_in_the_daemons_file_at_their_wall_time(tmp_path):
    late, rows = probe.late_periods(telemetry(tmp_path / "arm.jsonl", 5000.0), 5.5)
    assert rows == 12 and len(late) == 1
    assert late[0][0] == pytest.approx(5000.0 + 0.001 + 0.028, abs=1e-6)
    assert late[0][1] == pytest.approx(8.0)
    assert probe.late_periods(tmp_path / "arm.jsonl", 9.0)[0] == []
    (tmp_path / "bare.jsonl").write_text('{"k": "l", "t": 1.0, "tick": 0}\n')
    with pytest.raises(ValueError, match="no drain line"):
        probe.late_periods(tmp_path / "bare.jsonl", 5.5)


def test_the_report_reads_the_daemons_late_periods_and_given_times(tmp_path):
    samples = record(tmp_path / "core.jsonl", changes=CHANGES)
    arm = telemetry(tmp_path / "arm.jsonl", T0 + 1.97 - 0.029)
    argv = ["report", "--samples", str(samples), "--telemetry", str(arm)]
    code, lines, shown = _run(*argv, "--at", str(T0 + 2.95), "--at", str(T0 + 60))
    assert code == 0 and len(lines) == 1
    assert _token(lines[0]) == {
        "samples": 50,
        "seconds": 4.9,
        "late_periods": 1,
        "loop_rows": 12,
        "events": 3,
        "covered": 2,
        "readings": {"ran long": 1, "major faults": 1, "waited": 1},
        "wait_p99_ms": 3.05,
        "wait_max_ms": 3.05,
    }
    assert "period of 8.00 ms at " in shown.stdout and ": outside the record" in shown.stdout
    assert "NET_RX 400 (usual 0)" in shown.stdout
    code, lines, shown = _run("report", "--samples", str(samples), "--top", "2")
    assert code == 0 and _token(lines[0])["events"] == 2
    assert _token(lines[0])["readings"] == {"waited": 1, "no trace": 1}
    assert shown.stdout.count("longest wait, at ") == 2


def test_the_script_is_standard_library_only_and_honours_the_token_contract():
    text = SCRIPT.read_text()
    assert "PROBE_OK " in text and "PROBE_FAIL " in text and "os._exit(main())" in text
    body = ast.parse(text).body
    top = {a.name.split(".")[0] for n in body if isinstance(n, ast.Import) for a in n.names}
    top |= {n.module.split(".")[0] for n in body if isinstance(n, ast.ImportFrom) and n.module}
    assert top <= set(sys.stdlib_module_names) | {"__future__"}
    assert "kill(" not in text and "sched_setscheduler" not in text  # it signals and sets nothing


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["sample", "--out", "x"],
        ["sample", "--pid", "1", "--out", "x", "--period_s", "0"],
        ["sample", "--pid", "1", "--out", "x", "--seconds", "-1"],
        ["report", "--samples", "x", "--top", "0"],
        ["report", "--samples", "x", "--window_s", "-1"],
    ],
)
def test_a_usage_error_prints_one_failing_token(argv):
    code, lines, _ = _run(*argv)
    assert code == 2 and len(lines) == 1
    assert _token(lines[0])["reason"].startswith("usage: ")


def test_each_failing_path_prints_one_token(machine, tmp_path):
    out = str(tmp_path / "core.jsonl")
    code, lines, _ = _run("sample", "--proc", str(machine), "--pid", "999", "--out", out)
    assert code == 1 and len(lines) == 1 and "no process 999" in lines[0]
    argv = ["sample", "--proc", str(machine), "--pid", "100", "--out", out]
    code, lines, _ = _run(*argv, "--tid", "999")
    assert code == 1 and len(lines) == 1 and "no thread 999" in lines[0]
    code, lines, _ = _run(*argv, "--cpu", "1")
    assert code == 1 and len(lines) == 1 and "no column of CPU1" in lines[0]
    code, lines, _ = _run("report", "--samples", str(tmp_path / "none.jsonl"))
    assert code == 1 and len(lines) == 1 and "FileNotFoundError" in lines[0]
    code, lines, _ = _run("report", "--samples", str(record(tmp_path / "one.jsonl", n=1)))
    assert code == 1 and len(lines) == 1 and "fewer than two samples" in lines[0]
