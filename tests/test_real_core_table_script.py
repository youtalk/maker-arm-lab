"""real_core_table.py on a made-up /proc: the threads, the interrupts and the token contract."""

import argparse
import ast
import json
import subprocess
import sys
import uuid

import pytest

from helpers import ROOT, load_script

SCRIPT = ROOT / "scripts" / "real_core_table.py"
cores = load_script(SCRIPT)


def stat(tid, name, ticks=0, core=0, rt_priority=0, policy=0):
    fields = ["0"] * 50  # fields 3 to 52 of the line
    fields[0] = "S"
    fields[11], fields[12] = str(ticks), "0"
    fields[36], fields[37], fields[38] = str(core), str(rt_priority), str(policy)
    return f"{tid} ({name}) " + " ".join(fields) + "\n"


def thread(proc, pid, tid, name, allowed="0-13", **kwargs):
    task = proc / str(pid) / "task" / str(tid)
    task.mkdir(parents=True, exist_ok=True)
    (task / "stat").write_text(stat(tid, name, **kwargs))
    (task / "status").write_text(f"Name:\t{name}\nCpus_allowed_list:\t{allowed}\n")


INTERRUPTS = """           CPU0       CPU1       CPU5
 17:        {a}          0          0     GICv3  27 Level     arch_timer
 95:          0         {b}         {c}     GICv3 120 Level     xhci-hcd:usb1
ERR:          0
"""


@pytest.fixture
def machine(tmp_path):
    """A /proc and a /sys with the daemon (pid 100), the policy server (pid 200) and one
    other program (pid 300), and ``later``, which moves them on as a window would."""
    proc, sys_root = tmp_path / "proc", tmp_path / "sys"
    for pid, command in ((100, "maker-arm-cli\0serve\0--rt"), (200, "python\0pi05_server.py")):
        (proc / str(pid)).mkdir(parents=True)
        (proc / str(pid) / "cmdline").write_text(command)
    (proc / "300").mkdir()
    (proc / "300" / "cmdline").write_text("some\0other\0program")
    thread(proc, 100, 100, "maker-arm-cli", ticks=10, core=2)
    thread(proc, 100, 101, "arm loop (rt)", "5", ticks=50, core=5, rt_priority=80, policy=1)
    thread(proc, 200, 200, "python", ticks=1000, core=7)
    thread(proc, 300, 300, "other", ticks=5, core=5)
    (proc / "interrupts").write_text(INTERRUPTS.format(a=100, b=10, c=3))
    (proc / "cmdline").write_text("root=/dev/nvme0n1p1 quiet\n")
    (proc / "sys" / "kernel").mkdir(parents=True)
    (proc / "sys" / "kernel" / "osrelease").write_text("6.8.12-tegra\n")
    (proc / "sys" / "kernel" / "sched_rt_runtime_us").write_text("950000\n")
    cpu = sys_root / "devices" / "system" / "cpu"
    (cpu / "cpufreq" / "policy0").mkdir(parents=True)
    (cpu / "cpufreq" / "policy0" / "scaling_governor").write_text("schedutil\n")
    (cpu / "online").write_text("0-13\n")
    (cpu / "isolated").write_text("\n")

    def later(_seconds):
        thread(proc, 100, 101, "arm loop (rt)", "5", ticks=80, core=5, rt_priority=80, policy=1)
        thread(proc, 200, 200, "python", ticks=1400, core=8)
        thread(proc, 200, 201, "pt_main_thread", ticks=20, core=3)  # a thread born in the window
        thread(proc, 300, 300, "other", ticks=9, core=5)
        (proc / "interrupts").write_text(INTERRUPTS.format(a=400, b=10, c=45))

    return proc, sys_root, later


def arguments(proc, sys_root, **changed):
    base = {
        "match": ["maker-arm-cli serve", "pi05_server"],
        "rt_cpu": 5,
        "seconds": 1.0,
        "samples": 2,
        "label": "test",
        "proc": str(proc),
        "sys": str(sys_root),
    }
    return argparse.Namespace(**{**base, **changed})


def test_a_stat_line_is_read_past_a_name_with_spaces_and_brackets():
    out = cores.parse_stat(stat(101, "arm (loop) x", ticks=7, core=5, rt_priority=80, policy=1))
    assert out == {
        "name": "arm (loop) x",
        "ticks": 7,
        "core": 5,
        "rt_priority": 80,
        "policy": "FIFO",
    }


def test_the_table_lists_each_matched_thread_with_its_class_cores_and_time(machine):
    proc, sys_root, later = machine
    out = cores.table(arguments(proc, sys_root), sleep=later)
    assert out["pass"] and [p["pid"] for p in out["processes"]] == [100, 200]
    tick = 1000.0 / cores.os.sysconf("SC_CLK_TCK")
    main, loop = out["processes"][0]["threads"]
    assert main["name"] == "maker-arm-cli" and main["policy"] == "OTHER" and main["cpu_ms"] == 0.0
    assert loop == {
        "tid": 101,
        "name": "arm loop (rt)",
        "policy": "FIFO",
        "rt_priority": 80,
        "allowed": "5",
        "seen_on": {"5": 2},
        "cpu_ms": round(30 * tick, 1),
    }
    server, born = out["processes"][1]["threads"]
    assert server["seen_on"] == {"7": 1, "8": 1} and server["cpu_ms"] == round(400 * tick, 1)
    assert born["name"] == "pt_main_thread" and born["cpu_ms"] == round(20 * tick, 1)
    assert out["processes"][0]["command"] == "maker-arm-cli serve --rt"


def test_the_table_lists_the_interrupts_that_fired_per_core(machine):
    proc, sys_root, later = machine
    out = cores.table(arguments(proc, sys_root), sleep=later)
    assert out["interrupts"] == [
        {"irq": "17", "what": "GICv3 27 Level arch_timer", "fired": {"0": 300}, "total": 300},
        {"irq": "95", "what": "GICv3 120 Level xhci-hcd:usb1", "fired": {"2": 42}, "total": 42},
    ]


def test_the_rt_core_lists_who_shares_it(machine):
    proc, sys_root, later = machine
    out = cores.table(arguments(proc, sys_root, rt_cpu=5), sleep=later)
    names = [(row["name"], row["policy"]) for row in out["rt_cpu"]["threads"]]
    assert names == [("arm loop (rt)", "FIFO"), ("other", "OTHER")]
    # the third column of the made-up file is "CPU5": the script counts columns, not names
    assert out["rt_cpu"]["interrupts"] == []
    out = cores.table(arguments(proc, sys_root, rt_cpu=2), sleep=lambda s: None)
    assert out["rt_cpu"]["threads"] == []


def test_the_system_facts_are_read(machine):
    proc, sys_root, later = machine
    facts = cores.table(arguments(proc, sys_root), sleep=later)["system"]
    assert facts == {
        "kernel": "6.8.12-tegra",
        "cmdline": "root=/dev/nvme0n1p1 quiet",
        "online": "0-13",
        "isolated": "",
        "realtime_kernel": False,
        "sched_rt_runtime_us": "950000",
        "governors": {"policy0": "schedutil"},
    }


def test_a_match_with_no_process_fails_and_says_which(machine):
    proc, sys_root, later = machine
    args = arguments(proc, sys_root, match=["maker-arm-cli serve", "perception"])
    out = cores.table(args, sleep=later)
    assert not out["pass"] and out["reason"] == "no process matches 'perception'"
    assert cores.counts(out)["reason"] == out["reason"]


def test_the_counts_are_the_tables_short_form(machine):
    proc, sys_root, later = machine
    out = cores.counts(cores.table(arguments(proc, sys_root), sleep=later))
    assert out == {
        "pass": True,
        "processes": 2,
        "threads": 4,
        "realtime_threads": 1,
        "interrupts": 2,
        "rt_cpu_threads": 2,
        "rt_cpu_interrupts": 0,
    }


def test_the_script_is_standard_library_only_and_honours_the_token_contract():
    text = SCRIPT.read_text()
    assert "CORES_OK " in text and "CORES_FAIL " in text and "os._exit(main())" in text
    body = ast.parse(text).body
    top = {a.name.split(".")[0] for n in body if isinstance(n, ast.Import) for a in n.names}
    top |= {n.module.split(".")[0] for n in body if isinstance(n, ast.ImportFrom) and n.module}
    assert top <= set(sys.stdlib_module_names) | {"__future__"}


def _run(*args):
    out = subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    return out.returncode, [x for x in out.stdout.splitlines() if x.startswith("CORES_")]


@pytest.mark.parametrize(
    "argv", [[], ["--match", "x", "--samples", "1"], ["--match", "x", "--seconds", "0"]]
)
def test_a_usage_error_prints_one_failing_token(argv):
    code, lines = _run(*argv)
    assert code == 2 and len(lines) == 1
    assert json.loads(lines[0].partition(" ")[2])["reason"].startswith("usage: ")


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_on_this_machine_it_finds_the_test_run_itself(tmp_path):
    out = tmp_path / "cores.json"
    code, lines = _run(
        "--match",
        "pytest",
        "--seconds",
        "0.2",
        "--samples",
        "3",
        "--rt_cpu",
        "0",
        "--out",
        str(out),
    )
    assert code == 0 and len(lines) == 1 and lines[0].startswith("CORES_OK ")
    table = json.loads(out.read_text())
    assert table["processes"] and table["processes"][0]["threads"][0]["seen_on"]
    nobody = uuid.uuid4().hex  # in no command line but the script's own, which it leaves out
    code, lines = _run("--match", nobody, "--seconds", "0.1", "--samples", "2")
    assert code == 1 and len(lines) == 1 and lines[0].startswith("CORES_FAIL ")
