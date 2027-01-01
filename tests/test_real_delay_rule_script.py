"""real_delay_rule.py on made-up server logs: the rule, what counts, and the token contract."""

import ast
import json
import subprocess
import sys

import pytest

from helpers import ROOT, load_script

SCRIPT = ROOT / "scripts" / "real_delay_rule.py"
rule = load_script(SCRIPT)

LOG = """SERVER_READY {"policy_id": "pi05:x"}
FORWARD rows=1 ms=1391.2 rtc=0:1
FORWARD rows=1 ms=412.0 rtc=12:1
 FORWARD rows=2 ms=477.5 still=1 rtc=0:1,12:1
a line about a FORWARD rows=1 ms=9999.0
FORWARD rows=1 ms=520 latched=1
FORWARD rows=1 ms=abc
"""


def args(*argv):
    return rule.build_parser().parse_args(argv)


STAMPED = """FORWARD t=01:03:09.412 rows=1 ms=639.9 rtc=0:1
FORWARD t=01:06:51.020 rows=1 ms=326.9 rtc=7:1
FORWARD t=01:06:52.100 rows=5 ms=2249.0
FORWARD rows=0 ms=10.0
FORWARD t=01:06:53.000 rows=1 ms=-1
FORWARD t=01:06:54.000 ms=300.0
FORWARD t=01:06:55.000 rows=1 ms=inf
"""


def test_every_forward_line_is_read_with_its_line_number():
    assert rule.forwards(LOG) == [
        (2, 1, 1391.2, None),
        (3, 1, 412.0, None),
        (4, 2, 477.5, None),
        (6, 1, 520.0, None),
    ]


def test_a_line_with_the_servers_time_before_the_rows_is_read_and_keeps_the_time(tmp_path):
    assert rule.forwards(STAMPED) == [
        (1, 1, 639.9, "01:03:09.412"),
        (2, 1, 326.9, "01:06:51.020"),
        (3, 5, 2249.0, "01:06:52.100"),
    ]
    log = tmp_path / "server.log"
    log.write_text(STAMPED)
    summary = rule.read(args("--log", str(log), "--rows_per_s", "15", "--min_forwards", "1"))
    assert summary["longest"][0] == {
        "log": str(log),
        "line": 3,
        "rows": 5,
        "ms": 2249.0,
        "t": "01:06:52.100",
    }


def test_rows_keeps_only_the_forwards_of_that_size_and_the_summary_counts_each(tmp_path):
    log = tmp_path / "server.log"
    log.write_text(STAMPED + LOG)
    base = ("--log", str(log), "--rows_per_s", "15", "--min_forwards", "1")
    every = rule.read(args(*base))
    assert every["rows"] is None and every["forwards"] == 7
    assert every["by_rows"] == {"1": 5, "2": 1, "5": 1}
    assert every["ms"]["max"] == 2249.0 and every["delay_rows"] == 35
    one = rule.read(args(*base, "--rows", "1", "--skip", "1"))
    assert one["rows"] == 1 and one["forwards"] == 4 and one["by_rows"] == {"1": 4, "2": 1, "5": 1}
    assert one["ms"]["max"] == 1391.2
    assert {f["rows"] for f in one["longest"]} == {1}


@pytest.mark.parametrize(
    ("longest_ms", "rows"),
    [
        (579.0, 10),  # 609 ms at 66.7 ms a row: run 8's longest
        (309.0, 6),
        (217.0, 4),
        (303.3, 5),  # 333.3 ms is five whole rows
        (303.4, 6),
        (60.0, 3),  # never under three rows
    ],
)
def test_the_rule_is_the_longest_forward_plus_the_margin_in_whole_rows(longest_ms, rows):
    assert rule.delay_rows(longest_ms, 15.0, 30.0, 3) == rows


def test_the_read_sums_the_logs_and_names_the_longest(tmp_path):
    a, b = tmp_path / "a.log", tmp_path / "b.log"
    a.write_text(LOG)
    b.write_text("".join(f"FORWARD rows=1 ms={400 + i}.0\n" for i in range(5)))
    summary = rule.read(
        args("--log", str(a), "--log", str(b), "--rows_per_s", "15", "--min_forwards", "8")
    )
    assert summary["pass"] and summary["forwards"] == 9 and summary["logs"] == 2
    assert summary["ms"] == {"p50": 404.0, "p99": 1321.5, "max": 1391.2}
    assert summary["delay_rows"] == 22 and summary["delay_ms"] == pytest.approx(1466.7)
    assert summary["longest"][0] == {"log": str(a), "line": 2, "rows": 1, "ms": 1391.2}
    assert [f["ms"] for f in summary["longest"]] == [1391.2, 520.0, 477.5, 412.0, 404.0]


def test_skip_leaves_out_the_first_forwards_of_each_file(tmp_path):
    a = tmp_path / "a.log"
    a.write_text(LOG)
    summary = rule.read(
        args("--log", str(a), "--rows_per_s", "15", "--skip", "1", "--min_forwards", "3")
    )
    assert summary["pass"] and summary["forwards"] == 3
    assert summary["ms"]["max"] == 520.0 and summary["delay_rows"] == 9


def test_too_few_forwards_fail_but_still_say_their_delay(tmp_path):
    a = tmp_path / "a.log"
    a.write_text(LOG)
    summary = rule.read(args("--log", str(a), "--rows_per_s", "15", "--skip", "1"))
    assert not summary["pass"] and summary["reason"] == "3 forwards, the rule asks for 500"
    assert summary["delay_rows"] == 9
    a.write_text("SERVER_READY\n")
    summary = rule.read(args("--log", str(a), "--rows_per_s", "15"))
    assert not summary["pass"] and summary["ms"] is None and summary["delay_rows"] is None


def test_the_script_is_standard_library_only_and_honours_the_token_contract():
    text = SCRIPT.read_text()
    assert "DELAY_OK " in text and "DELAY_FAIL " in text and "os._exit(main())" in text
    body = ast.parse(text).body
    top = {a.name.split(".")[0] for n in body if isinstance(n, ast.Import) for a in n.names}
    top |= {n.module.split(".")[0] for n in body if isinstance(n, ast.ImportFrom) and n.module}
    assert top <= set(sys.stdlib_module_names) | {"__future__"}


def _run(*argv):
    out = subprocess.run(
        [sys.executable, str(SCRIPT), *argv],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    return out.returncode, [x for x in out.stdout.splitlines() if x.startswith("DELAY_")]


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["--log", "x"],
        ["--log", "x", "--rows_per_s", "0"],
        ["--log", "x", "--rows_per_s", "15", "--min_forwards", "0"],
        ["--log", "x", "--rows_per_s", "15", "--skip", "-1"],
        ["--log", "x", "--rows_per_s", "15", "--rows", "0"],
    ],
)
def test_a_usage_error_prints_one_failing_token(argv):
    code, lines = _run(*argv)
    assert code == 2 and len(lines) == 1
    assert json.loads(lines[0].partition(" ")[2])["reason"].startswith("usage: ")


def test_each_exit_path_prints_one_token(tmp_path):
    log, out = tmp_path / "server.log", tmp_path / "deep" / "delay.json"
    log.write_text(LOG)
    base = ("--log", str(log), "--rows_per_s", "15")
    code, lines = _run(*base, "--min_forwards", "4", "--out", str(out))
    assert code == 0 and len(lines) == 1 and lines[0].startswith("DELAY_OK ")
    assert json.loads(out.read_text()) == json.loads(lines[0].partition(" ")[2])
    code, lines = _run(*base)
    assert code == 1 and len(lines) == 1 and lines[0].startswith("DELAY_FAIL ")
    code, lines = _run("--log", str(tmp_path / "missing.log"), "--rows_per_s", "15")
    assert code == 1 and len(lines) == 1
    assert "FileNotFoundError" in json.loads(lines[0].partition(" ")[2])["reason"]
