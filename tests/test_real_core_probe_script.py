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
IPI1:        10         {call4}          {call5}       Function call interrupts
ERR:          0
"""
SCHEDSTAT = """version 15
timestamp 4295000000
cpu50 0 0 0 0 0 0 1 2 3
cpu0 0 0 0 0 0 0 900 800 7
domain0 0000ffff 0 0 0
cpu5 0 0 0 0 0 0 {run_ns} {wait_ns} {slices}
domain0 0000ffff 0 0 0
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


def counts(proc, timer=1000, net_rx=50, call4=20, call5=7):
    put(proc / "softirqs", SOFTIRQS.format(timer=timer, net_rx=net_rx))
    put(proc / "interrupts", INTERRUPTS.format(timer=timer, call4=call4, call5=call5))


def core_time(proc, run_ns=0, wait_ns=0, slices=0):
    put(proc / "schedstat", SCHEDSTAT.format(run_ns=run_ns, wait_ns=wait_ns, slices=slices))


def clock(sys_root, khz=1242000, changes=100):
    """The cpufreq policy of core 5 in a made-up /sys."""
    policy = sys_root / "devices" / "system" / "cpu" / "cpu5" / "cpufreq"
    (policy / "stats").mkdir(parents=True, exist_ok=True)
    put(policy / "scaling_driver", "tegra194\n")
    put(policy / "scaling_governor", "schedutil\n")
    put(policy / "related_cpus", "4 5\n")
    put(policy / "scaling_cur_freq", f"{khz}\n")
    put(policy / "stats" / "total_trans", f"{changes}\n")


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
    thread(proc, 35, 35, "sugov:4", parent=2, core=4)
    counts(proc)
    core_time(proc)
    clock(tmp_path / "sys")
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
    assert probe.last_core(line) == 5
    for text in (None, "", "7 (cut"):
        assert probe.parse_stat(text) is None and probe.last_core(text) is None


def test_one_cores_counts_are_found_by_the_header():
    assert probe.core_column(SOFTIRQS.format(timer=9, net_rx=4), 5) == {
        "HI": 0,
        "TIMER": 9,
        "NET_RX": 4,
    }
    text = INTERRUPTS.format(timer=9, call4=20, call5=7)
    assert probe.core_column(text, 4) == {
        "17 GICv3 27 Level arch_timer": 800,
        "95 GICv3 120 Level xhci-hcd:usb1": 10,
        "IPI1 Function call interrupts": 20,
    }
    assert probe.core_table(text) == (
        [0, 4, 5],
        {
            "17 GICv3 27 Level arch_timer": [900, 800, 9],
            "95 GICv3 120 Level xhci-hcd:usb1": [0, 10, 3],
            "IPI1 Function call interrupts": [10, 20, 7],
        },
    )
    with pytest.raises(ValueError, match="CPU1"):
        probe.core_column(SOFTIRQS.format(timer=9, net_rx=4), 1)
    with pytest.raises(ValueError, match="no interrupt counts"):
        probe.core_column(None, 5)
    assert probe.risen({"a": 1, "b": 5}, {"a": 1, "b": 7, "c": 2}) == {"b": 2, "c": 2}


def test_an_interrupt_that_rose_on_the_core_is_kept_with_its_rise_on_every_core():
    before = {"timer": [900, 800, 9], "call": [10, 20, 7], "usb": [0, 10, 3]}
    after = {"timer": [950, 850, 9], "call": [10, 22, 47], "usb": [0, 10, 4], "new": [0, 0, 2]}
    assert probe.risen_on(before, after, 2) == (
        {"call": 40, "usb": 1, "new": 2},
        {"call": [0, 2, 40], "usb": [0, 0, 1], "new": [0, 0, 2]},
    )
    assert probe.risen_on(before, before, 2) == ({}, {})


def test_the_cores_own_line_is_read_from_the_scheduler_statistics():
    text = SCHEDSTAT.format(run_ns=123, wait_ns=45, slices=6)
    assert probe.core_sched(text, 5) == {"core_run_ns": 123, "core_wait_ns": 45, "core_slices": 6}
    assert probe.core_sched(text, 0) == {"core_run_ns": 900, "core_wait_ns": 800, "core_slices": 7}
    assert probe.core_sched(text, 1) == {} and probe.core_sched(None, 5) == {}
    assert probe.core_sched("cpu5 0 0 0\n", 5) == {}
    assert probe.core_sched("cpu5 0 0 0 0 0 0 1 x 3\n", 5) == {}


def test_the_cores_clock_is_read_from_its_policy_and_may_be_missing(tmp_path):
    clock(tmp_path, khz=2592000, changes=7)
    policy, facts = probe.clock_of(tmp_path, 5)
    assert facts == {"driver": "tegra194", "governor": "schedutil", "cpus": "4 5"}
    assert probe.clock_now(policy) == {"khz": 2592000, "trans": 7}
    (policy / "stats" / "total_trans").unlink()
    assert probe.clock_now(policy) == {"khz": 2592000}
    assert probe.clock_of(tmp_path, 6) == (None, None) and probe.clock_now(None) == {}


def test_the_threads_counters_are_read_and_a_thread_that_is_gone_reads_as_none(machine):
    thread(machine, 100, 101, "arm loop (rt)", 5000, 700, 3, vol=3, minflt=4, majflt=1, core=5)
    files = probe.Files(keep_open=False)
    assert probe.counters(machine / "100" / "task" / "101", files) == {
        "run_ns": 5000,
        "wait_ns": 700,
        "slices": 3,
        "core": 5,
        "minflt": 4,
        "majflt": 1,
        "vol": 3,
        "invol": 0,
    }
    assert probe.counters(machine / "100" / "task" / "999", files) is None


@pytest.mark.skipif(not os.path.exists("/proc/self/schedstat"), reason="needs Linux's /proc")
def test_a_file_kept_open_reads_anew_each_time_and_closes_when_its_process_is_gone():
    files = probe.Files(keep_open=True)
    first = int(files.read("/proc/self/schedstat").split()[0])
    until = time.perf_counter() + 0.02
    while time.perf_counter() < until:
        pass
    assert int(files.read("/proc/self/schedstat").split()[0]) > first and len(files.fds) == 1
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    path = f"/proc/{child.pid}/task/{child.pid}/stat"
    assert probe.parse_stat(files.read(path))["name"] and len(files.fds) == 2
    child.kill()
    child.wait(timeout=10)
    assert files.read(path) is None and list(files.fds) == ["/proc/self/schedstat"]
    assert files.read("/proc/none/stat") is None
    files.forget("/proc/self/schedstat")
    assert files.fds == {}


def test_the_real_time_thread_is_the_one_with_the_highest_priority(machine):
    assert probe.rt_thread(machine, 100) == 101
    with pytest.raises(ValueError, match="no real-time thread"):
        probe.rt_thread(machine, 200)


def test_a_cores_kernel_threads_are_told_by_their_names(machine):
    assert probe.core_kthreads(machine, 5) == [30, 31, 35]
    assert probe.of_core("migration/5", 5) and probe.of_core("kworker/5:2-events", 5)
    assert probe.of_core("sugov:4", 5)  # the clock governor's, kept while its last core is ours
    for name in ("kworker/u28:3", "ksoftirqd/15", "irq/5-name", "kworker/15:0", "python"):
        assert not probe.of_core(name, 5)


def test_the_others_on_the_core_are_listed_with_the_time_they_ran(machine):
    others = probe.Others(machine, [100, 200], 5, skip=101, files=probe.Files(keep_open=False))
    others.rescan()
    first = [[200, 201, "worker", None, None, None], [30, 30, "ksoftirqd/5", None, None, None]]
    assert others.look() == [*first, [31, 31, "kworker/5:1H-kblockd", None, None, None]]
    thread(machine, 200, 201, "worker", run_ns=2_000_000, slices=7, core=5)
    thread(machine, 30, 30, "ksoftirqd/5", 500_000, 1_500_000, 1, parent=2, core=5)
    # The kernel thread was ready for 1.5 ms before it got the core for its 0.5 ms.
    ran = [[200, 201, "worker", 2.0, 7, 0.0], [30, 30, "ksoftirqd/5", 0.5, 1, 1.5]]
    assert others.look() == ran
    assert others.look() == []
    thread(machine, 200, 201, "worker", run_ns=9_000_000, core=7)  # it ran on another core
    assert others.look() == []
    thread(machine, 200, 201, "worker", run_ns=9_500_000, core=5)
    thread(machine, 35, 35, "sugov:4", run_ns=40_000, parent=2, core=5)  # the governor came
    seen = [[200, 201, "worker", None, None, None], [35, 35, "sugov:4", None, None, None]]
    assert others.look() == seen
    shutil.rmtree(machine / "200" / "task" / "201")
    assert others.look() == []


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
    argv += ["--sys", str(tmp_path / "sys")]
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
    assert header["cpus"] == [0, 4, 5] and header["version"] == 4
    assert header["clock"] == {"driver": "tegra194", "governor": "schedutil", "cpus": "4 5"}
    quiet = len(rows)
    thread(machine, 100, 101, "arm loop (rt)", 0, 3_000_000, 1, core=5, rt_priority=80, policy=1)
    thread(machine, 200, 201, "worker", 2_000_000, 1_500_000, 7, core=5)
    counts(machine, timer=1000, net_rx=90, call4=22, call5=47)
    core_time(machine, run_ns=2_500_000, wait_ns=3_100_000, slices=9)
    clock(machine.parent / "sys", khz=2592000, changes=103)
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
        [[200, 201, "worker", 2.0, 7, 1.5]]
    ]
    call = "IPI1 Function call interrupts"
    assert [r["irq"] for r in rows if r["irq"]] == [{call: 40}]
    assert [r["irq_cores"] for r in rows if r["irq_cores"]] == [{call: [0, 2, 40]}]
    assert rows[0]["trans"] == 100 and rows[-1]["trans"] == 103 and rows[-1]["khz"] == 2592000
    assert rows[-1]["wait_ns"] == 3_000_000
    assert rows[0]["core_run_ns"] == 0 and rows[-1]["core_run_ns"] == 2_500_000
    assert rows[-1]["core_wait_ns"] == 3_100_000 and rows[-1]["core_slices"] == 9
    assert all(r["cost_ms"] >= 0 and r["late_ms"] >= 0 and r["k"] == "s" for r in rows)
    code, lines, shown = _run("report", "--samples", str(out), "--top", "1")
    assert code == 0 and _token(lines[0])["readings"] == {"waited": 1}
    assert _token(lines[0])["beside_ms"] == 2.5 and "over the record, on CPU5:" in shown.stdout
    given = "beside it, the core gave others 2.5 ms in 8 turns, at most 2.500 ms in a sample (at "
    assert given in shown.stdout
    assert f"    {call}: 40 (" in shown.stdout
    assert "at most 40 in a sample; other cores then 1 at the median, 2 on CPU4" in shown.stdout
    waited = "    worker [200/201] 2 ms in 7 turns, waited 1.5 ms (1.5 at most in a sample)"
    assert waited in shown.stdout and _token(lines[0])["thread_cpu"] == 5
    assert "the record watches" not in shown.stdout
    assert "NET_RX 40 (usual 0)" in shown.stdout
    assert f"{call} 40 (usual 0; other cores 1 at the median, 2 on CPU4)" in shown.stdout
    assert "worker [200/201] 2 ms in 7 turns" in shown.stdout
    assert "its clock: CPUs 4 5, tegra194, schedutil" in shown.stdout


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


CLOCK = {"driver": "tegra194", "governor": "schedutil", "cpus": "4 5"}


def record(
    path,
    n=50,
    changes=None,
    run_ns=3_000_000,
    wait_ns=50_000,
    first_version=False,
    core=False,
    watched=5,
):
    """A record of ``n`` samples 0.1 s apart. Each sample the thread runs 3 ms and waits
    0.05 ms more, and its clock changes once; ``changes`` adds to single samples. With
    ``first_version`` the record is as the first sampler wrote it: no rise on the other
    cores, no clock, and no count of turns. With ``core`` it holds the core's own counts, as
    the third sampler writes them: each sample the core gives others 0.1 ms in 2 turns. With
    ``watched`` the record is of another core than the thread's (which stays on core 5): that
    core's counts hold nothing of the thread."""
    changes = changes or {}
    beside_ns = beside_turns = 0
    lines = [{"k": "header", "version": 1, "pid": 100, "tid": 101, "name": "arm loop (rt)"}]
    lines[0].update(policy="FIFO", rt_priority=80, cpu=watched, period_s=0.1, watch=[200], t=T0)
    if not first_version:
        lines[0].update(version=2, cpus=[0, 4, 5], clock=CLOCK)
    total = {"run_ns": 0, "wait_ns": 0, "slices": 0, "minflt": 0, "majflt": 0, "vol": 0}
    trans = 0
    for k in range(n):
        more = changes.get(k, {})
        total["run_ns"] += run_ns + more.get("run_ns", 0)
        total["wait_ns"] += wait_ns + more.get("wait_ns", 0)
        total["majflt"] += more.get("majflt", 0)
        total["slices"] += 20
        total["vol"] += 20
        trans += 1 + more.get("trans", 0)
        row = {"k": "s", "t": T0 + 0.1 * k, "late_ms": 0.1, "cost_ms": 0.8, **total, "core": 5}
        row.update(invol=0, softirq={"TIMER": 25, **more.get("softirq", {})})
        row.update(irq={"17 arch_timer": 25, **more.get("irq", {})}, others=more.get("others", []))
        beside_ns += 100_000 + more.get("beside_ns", 0)
        beside_turns += 2 + more.get("beside_turns", 0)
        if core:
            own = watched == 5
            row.update(core_run_ns=total["run_ns"] * own + beside_ns, core_wait_ns=0)
            row["core_slices"] = total["slices"] * own + beside_turns
        if first_version:
            row["others"] = [x[:4] for x in row["others"]]
        else:
            row["irq_cores"] = {"17 arch_timer": [25, 25, 25], **more.get("irq_cores", {})}
            row.update(khz=more.get("khz", 2592000), trans=trans)
        lines.append(row)
    path.write_text("".join(json.dumps(x) + "\n" for x in lines))
    return path


CHANGES = {
    20: {
        "wait_ns": 3_000_000,
        "softirq": {"NET_RX": 400},
        "irq": {"IPI1 call": 300},
        "irq_cores": {"IPI1 call": [2, 0, 300]},
        "others": [[200, 201, "worker", 40.0, 150], [35, 35, "sugov:4", None, None]],
        "trans": 6,
        "khz": 1242000,
        "beside_ns": 41_000_000,
        "beside_turns": 152,
    },
    30: {"run_ns": 4_000_000, "majflt": 1},
}


def test_an_event_is_read_from_the_samples_around_it(tmp_path):
    header, rows = probe.load_samples(record(tmp_path / "core.jsonl", changes=CHANGES))
    usual = probe.Usual(probe.intervals(rows))
    assert usual.rate("wait_ms") == pytest.approx(0.5) and usual.rate("run_ms") == pytest.approx(30)
    waited = probe.read_event(usual, T0 + 1.97, 0.15, 0.5, header)
    assert waited["reading"] == ["waited"] and waited["samples"] == 4
    assert waited["wait_ms"] == pytest.approx(3.2) and waited["wait_extra_ms"] == pytest.approx(3.0)
    assert waited["softirq"][:2] == [
        {"name": "NET_RX", "count": 400, "usual": 0},
        {"name": "TIMER", "count": 100, "usual": 100},
    ]
    assert waited["irq"] == [
        {
            "name": "IPI1 call",
            "count": 300,
            "usual": 0,
            "elsewhere": {"median": 1.0, "most": 2, "cpu": 0},
        },
        {
            "name": "17 arch_timer",
            "count": 100,
            "usual": 100,
            "elsewhere": {"median": 100.0, "most": 100, "cpu": 4},
        },
    ]
    no_wait = {"waited_ms": None, "waited_most_ms": None}  # not in a record before the fourth
    assert waited["others"] == [
        {"pid": 200, "tid": 201, "name": "worker", "ms": 40.0, "turns": 150, **no_wait},
        {"pid": 35, "tid": 35, "name": "sugov:4", "ms": None, "turns": None, **no_wait},
    ]
    assert waited["clock"] == {"changes": 10, "usual": 4, "khz": [1242000, 2592000]}
    assert waited["cores"] == [5] and waited["vol"] == 80
    long = probe.read_event(usual, T0 + 2.95, 0.15, 0.5, header)
    assert long["reading"] == ["ran long", "major faults"] and long["majflt"] == 1
    assert long["run_extra_ms"] == pytest.approx(4.0) and long["others"] == []
    assert long["clock"] == {"changes": 4, "usual": 4, "khz": [2592000, 2592000]}
    assert probe.read_event(usual, T0 + 4.0, 0.15, 0.5, header)["reading"] == ["no trace"]
    assert probe.read_event(usual, T0 + 1.97, 0.15, 3.5, header)["reading"] == ["no trace"]
    assert probe.read_event(usual, T0 + 100.0, 0.15, 0.5, header) is None
    assert probe.read_event(usual, T0 - 1.0, 0.15, 0.5, header) is None


def test_the_whole_record_says_what_reached_the_core(tmp_path):
    path = record(tmp_path / "core.jsonl", changes=CHANGES, core=True)
    header, rows = probe.load_samples(path)
    every = probe.intervals(rows)
    all_of_it = probe.whole(every, header)
    assert all_of_it["seconds"] == pytest.approx(4.9)
    assert all_of_it["run_ms"] == pytest.approx(151.0)
    assert all_of_it["wait_ms"] == pytest.approx(5.45)
    assert all_of_it["beside"] == {
        "ms": pytest.approx(45.9),
        "turns": 250,
        "most_ms": pytest.approx(41.1),
        "at": pytest.approx(T0 + 2.0),
    }
    assert all_of_it["irq"] == [
        {
            "name": "17 arch_timer",
            "count": 1225,
            "most": 25,
            "elsewhere": {"median": 1225.0, "most": 1225, "cpu": 4},
        },
        {
            "name": "IPI1 call",
            "count": 300,
            "most": 300,
            "elsewhere": {"median": 1.0, "most": 2, "cpu": 0},
        },
    ]
    assert all_of_it["softirq"] == [
        {"name": "TIMER", "count": 1225, "most": 25},
        {"name": "NET_RX", "count": 400, "most": 400},
    ]
    no_wait = {"waited_ms": None, "waited_most_ms": None}  # not in a record before the fourth
    assert all_of_it["others"] == [
        {"pid": 200, "tid": 201, "name": "worker", "ms": 40.0, "turns": 150, **no_wait},
        {"pid": 35, "tid": 35, "name": "sugov:4", "ms": None, "turns": None, **no_wait},
    ]
    assert all_of_it["clock"] == {"changes": 55, "khz": [1242000, 2592000, 2592000]}
    event = probe.read_event(probe.Usual(every), T0 + 1.97, 0.15, 0.5, header)
    assert event["beside"] == {
        "ms": pytest.approx(41.4),
        "usual_ms": pytest.approx(0.4),
        "turns": 160,
    }
    code, lines, shown = _run("report", "--samples", str(path), "--at", str(T0 + 1.97))
    assert code == 0 and _token(lines[0])["beside_most_ms"] == pytest.approx(41.1)
    for line in (
        "over the record, on CPU5:",
        "  the thread ran 151.0 ms (3.08 % of the time) and waited 5.450 ms",
        (
            "  beside it, the core gave others 45.9 ms in 250 turns, "
            "at most 41.100 ms in a sample (at "
        ),
        (
            "    IPI1 call: 300 (61.2 a second), at most 300 in a sample; "
            "other cores then 1 at the median, 2 on CPU0"
        ),
        "  of that, the threads named below had 40.0 ms",
        "    TIMER: 1225 (250.0 a second), at most 25 in a sample",
        "    worker [200/201] 40 ms in 150 turns",
        "    sugov:4 [35/35] first seen there",
        "  its clock: 55 changes (11.2 a second), 1242 to 2592 MHz, 2592 at the median",
        "  beside it, CPU5 gave others 41.400 ms (usual 0.400) in 160 turns",
    ):
        assert line in shown.stdout, line


OTHER_CORE = {
    20: {
        "softirq": {"TASKLET": 90},
        "others": [[16, 16, "ksoftirqd/0", 1.5, 3, 4.0]],
        "beside_ns": 1_500_000,
        "beside_turns": 3,
    },
    21: {"others": [[16, 16, "ksoftirqd/0", 0.5, 1, 3.5]], "beside_ns": 500_000, "beside_turns": 1},
}


def test_a_record_of_another_core_counts_all_its_task_time_and_says_so(tmp_path):
    path = record(tmp_path / "core0.jsonl", changes=OTHER_CORE, core=True, watched=0)
    header, rows = probe.load_samples(path)
    every = probe.intervals(rows, header["cpu"])
    # Nothing of the thread's 3 ms a sample is taken off the other core's time.
    assert every[0]["beside_ms"] == pytest.approx(0.1) and every[0]["beside_turns"] == 2
    assert every[19]["beside_ms"] == pytest.approx(1.6) and every[19]["beside_turns"] == 5
    all_of_it = probe.whole(every, header)
    assert all_of_it["beside"]["ms"] == pytest.approx(6.9) and all_of_it["beside"]["turns"] == 102
    assert all_of_it["others"] == [
        {
            "pid": 16,
            "tid": 16,
            "name": "ksoftirqd/0",
            "ms": 2.0,
            "turns": 4,
            "waited_ms": 7.5,
            "waited_most_ms": 4.0,
        }
    ]
    # Read as the thread's own core, the same counts would go below zero.
    assert probe.intervals(rows)[0]["beside_ms"] == pytest.approx(-2.9)
    code, lines, shown = _run("report", "--samples", str(path), "--at", str(T0 + 1.97))
    summary = _token(lines[0])
    assert code == 0 and summary["cpu"] == 0 and summary["thread_cpu"] == 5
    for line in (
        "arm loop (rt) [100/101] FIFO 80 on CPU5: 50 samples over 4.9 s from ",
        (
            "  the record watches CPU0, not the thread's core: the interrupts, the deferred work, "
            "the other threads and the clock below are CPU0's"
        ),
        "over the record, on CPU0:",
        "  the thread, on its own core, ran 147.0 ms (3.00 % of the time) and waited 2.450 ms",
        "  the core gave tasks 6.9 ms in 102 turns, at most 1.600 ms in a sample (at ",
        "    ksoftirqd/0 [16/16] 2 ms in 4 turns, waited 7.5 ms (4 at most in a sample)",
        "  meanwhile CPU0 gave tasks 2.400 ms (usual 0.400) in 12 turns",
        "  deferred interrupt work on CPU0: TASKLET 90 (usual 0)",
        "  ran on CPU0: ksoftirqd/0 [16/16] 2 ms in 4 turns, waited 7.5 ms (4 at most in a sample)",
    ):
        assert line in shown.stdout, line
    assert "beside it" not in shown.stdout


def test_the_sampler_of_another_core_keeps_off_it_and_off_the_threads(machine, tmp_path):
    if not os.sched_getaffinity(0) - {0, 5}:
        pytest.skip("this machine has no core beside the two that the sampler leaves")
    thread(machine, 16, 16, "ksoftirqd/0", parent=2, core=0)
    out = tmp_path / "core0.jsonl"
    argv = ["sample", "--proc", str(machine), "--sys", str(tmp_path / "sys"), "--pid", "100"]
    code, lines, _ = _run(*argv, "--cpu", "0", "--out", str(out), "--seconds", "0.3")
    assert code == 0 and _token(lines[0])["cpu"] == 0 and _token(lines[0])["tid"] == 101
    header, rows = _rows(out, 1)
    assert header["cpu"] == 0 and not {0, 5} & set(header["sampler_cpus"])
    assert rows[0]["core"] == 5 and rows[0]["core_run_ns"] == 900 and rows[0]["core_slices"] == 7
    assert rows[0]["others"] == [[16, 16, "ksoftirqd/0", None, None, None]]
    assert rows[0]["irq"] == {} and rows[0]["softirq"] == {}


def test_a_record_without_the_cores_own_counts_says_so_and_sums_the_many_others(tmp_path):
    many = {10: {"others": [[200, 300 + k, f"t{k}", 1.0 + k, 1] for k in range(15)]}}
    header, rows = probe.load_samples(record(tmp_path / "core.jsonl", changes=many))
    all_of_it = probe.whole(probe.intervals(rows), header)
    assert all_of_it["beside"] is None and len(all_of_it["others"]) == 15
    code, lines, shown = _run("report", "--samples", str(tmp_path / "core.jsonl"))
    assert code == 0 and "beside_ms" not in _token(lines[0])
    assert "the core's own task time is not in this record" in shown.stdout
    assert "of that, the threads named below" not in shown.stdout
    assert "    t14 [200/314] 15 ms in 1 turns" in shown.stdout
    assert "    t2 [200/302]" not in shown.stdout
    assert "    and 3 more, 6 ms together" in shown.stdout


def test_a_record_of_the_first_sampler_is_still_read(tmp_path):
    path = record(tmp_path / "core.jsonl", changes=CHANGES, first_version=True)
    header, rows = probe.load_samples(path)
    waited = probe.read_event(probe.Usual(probe.intervals(rows)), T0 + 1.97, 0.15, 0.5, header)
    assert waited["reading"] == ["waited"] and waited["clock"] is None
    assert waited["irq"][0] == {"name": "IPI1 call", "count": 300, "usual": 0, "elsewhere": None}
    assert waited["others"][0] == {
        "pid": 200,
        "tid": 201,
        "name": "worker",
        "ms": 40.0,
        "turns": None,
        "waited_ms": None,
        "waited_most_ms": None,
    }
    code, lines, shown = _run("report", "--samples", str(path), "--at", str(T0 + 1.97))
    assert code == 0 and _token(lines[0])["readings"] == {"waited": 1}
    assert "IPI1 call 300 (usual 0)" in shown.stdout and "worker [200/201] 40 ms;" in shown.stdout
    assert "sugov:4 [35/35] first seen there" in shown.stdout and "clock" not in shown.stdout


def test_a_thread_that_never_waited_or_never_ran_is_said_so(tmp_path):
    code, lines, shown = _run("report", "--samples", str(record(tmp_path / "a.jsonl", wait_ns=0)))
    assert code == 0 and _token(lines[0])["events"] == 0
    assert "it never waited for its core" in shown.stdout and "longest wait" not in shown.stdout
    still = record(tmp_path / "b.jsonl", run_ns=0, wait_ns=0)
    code, lines, shown = _run("report", "--samples", str(still))
    assert code == 0 and "the thread never ran in this record" in shown.stdout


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
        "cpu": 5,
        "thread_cpu": 5,
    }
    assert "period of 8.00 ms at " in shown.stdout and ": outside the record" in shown.stdout
    assert "NET_RX 400 (usual 0)" in shown.stdout
    assert "IPI1 call 300 (usual 0; other cores 1 at the median, 2 on CPU0)" in shown.stdout
    assert "worker [200/201] 40 ms in 150 turns; sugov:4 [35/35] first seen there" in shown.stdout
    assert "the core's clock: 10 changes (usual 4), 1242 to 2592 MHz" in shown.stdout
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
