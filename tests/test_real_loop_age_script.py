"""real_loop_age.py on made-up records: the read, the bars and the token contract."""

import json
import subprocess
import sys

import pytest

from helpers import ROOT, load_script
from maker_arm_lab.real import loop_record

SCRIPT = ROOT / "scripts" / "real_loop_age.py"
age = load_script(SCRIPT)


def write(path, obs_calls, lead_s=0.04, period_ns=66_000_000):
    """One call a period: frames 20 ms before the call, the row out 2 ms after its start."""
    record = loop_record.LoopRecord(period_ns / 1e9, lead_s=lead_s)
    for i, k in enumerate(obs_calls):
        start = i * period_ns
        record.seen(start - 20_000_000, start - 20_000_000)
        record.called(start, start + 1_000_000, 0.01, k)
        record.pushed(start + 2_000_000, period_ns / 1e9)
        record.ticked(period_ns / 1e9, False)
    return str(record.write(path))


def args(*argv):
    return age.build_parser().parse_args(argv)


CHUNK = [3, 4, 5, 6, 7, 8, 9]
WAY = 0.002 + 0.066 + 0.052 + 0.020  # without the lead


def test_the_read_takes_the_lead_of_the_record(tmp_path):
    path = write(tmp_path / "a.jsonl", [*range(10), *CHUNK, *CHUNK], lead_s=0.04)
    summary, aged = age.run(args("--record", path))
    assert summary["pass"] and summary["records"] == 1 and len(aged) == 24
    assert summary["lead_s"] == [0.04]
    assert summary["camera_s"] == {"overhead": 0.052, "wrist": 0.036}
    assert summary["first_row_s"]["oldest"]["max"] == pytest.approx(3 * 0.066 + WAY + 0.04)
    assert aged[0]["record"] == path


def test_a_record_without_a_lead_is_read_with_the_daemon_clients(tmp_path):
    path = write(tmp_path / "a.jsonl", [0, 1, 2], lead_s=None)
    summary, _ = age.run(args("--record", path))
    assert summary["lead_s"] == [loop_record.LEAD_S]
    summary, _ = age.run(args("--record", path, "--lead_ms", "0", "--camera_ms", "0"))
    assert summary["all_rows_s"]["oldest"]["max"] == pytest.approx(2 * 0.066 + WAY - 0.052)


def test_the_wrist_cameras_time_can_be_named_apart(tmp_path):
    path = write(tmp_path / "a.jsonl", [0, 1, 2])
    base = 0.002 + 0.066 + 0.020 + 0.04  # both frames arrive 20 ms before the call
    summary, _ = age.run(args("--record", path))
    assert summary["all_rows_s"]["wrist"]["max"] == pytest.approx(2 * 0.066 + base + 0.036)
    summary, _ = age.run(args("--record", path, "--wrist_camera_ms", "60"))
    assert summary["camera_s"] == {"overhead": 0.052, "wrist": 0.06}
    assert summary["all_rows_s"]["oldest"]["max"] == pytest.approx(2 * 0.066 + base + 0.06)
    assert summary["first_row_oldest"] == {"overhead": 0, "wrist": 1}
    summary, _ = age.run(args("--record", path, "--camera_ms", "30", "--wrist_camera_ms", "10"))
    assert summary["camera_s"] == {"overhead": 0.03, "wrist": 0.01}
    summary, _ = age.run(args("--record", path, "--camera_ms", "30"))
    assert summary["camera_s"] == {"overhead": 0.03, "wrist": 0.03}


def test_two_records_are_joined_each_on_its_own(tmp_path):
    a = write(tmp_path / "a.jsonl", [0, 1, 2])
    b = write(tmp_path / "b.jsonl", [5, 6])  # their source would be in the other file
    summary, aged = age.run(args("--record", a, "--record", b))
    assert summary["records"] == 2 and len(aged) == 3
    assert summary["skipped"]["no_source"] == 2 and summary["rows"] == 5
    assert summary["period_s"] == 0.066 and summary["push_off_ms"]["max"] == 0.0


def test_records_of_two_rates_have_no_period_to_hold_the_pushes_to(tmp_path):
    a = write(tmp_path / "a.jsonl", [0, 1, 2])
    b = write(tmp_path / "b.jsonl", [0, 1, 2], period_ns=33_000_000)
    summary, _ = age.run(args("--record", a, "--record", b))
    assert summary["period_s"] is None and summary["push_off_ms"] is None
    assert summary["push_gap_s"]["n"] == 4


def test_a_bar_holds_the_95th_percentile_of_the_oldest_frame(tmp_path):
    path = write(tmp_path / "a.jsonl", [*range(10), *CHUNK, *CHUNK])
    first, last = 3 * 0.066 + WAY + 0.04, 9 * 0.066 + WAY + 0.04
    summary, _ = age.run(
        args("--record", path, "--bar_first_s", f"{first + 0.01}", "--bar_last_s", f"{last + 0.01}")
    )
    assert summary["pass"] and summary["fails"] == []
    summary, _ = age.run(args("--record", path, "--bar_last_s", f"{last - 0.01}"))
    assert not summary["pass"] and "last_row_s p95" in summary["fails"][0]


def test_a_read_with_no_aged_row_fails_and_says_why(tmp_path):
    path = write(tmp_path / "a.jsonl", [None, None])
    summary, _ = age.run(args("--record", path, "--bar_first_s", "0.5"))
    assert not summary["pass"] and len(summary["fails"]) == 2
    assert '"no_reply": 2' in summary["fails"][0] and "no row to hold" in summary["fails"][1]


def test_the_script_honours_the_token_contract():
    text = SCRIPT.read_text()
    assert "AGE_OK " in text and "AGE_FAIL " in text and "os._exit(main())" in text


def _run(*argv):
    out = subprocess.run(
        [sys.executable, str(SCRIPT), *argv],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    return out.returncode, [x for x in out.stdout.splitlines() if x.startswith("AGE_")]


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["--record", "x", "--lead_ms", "-1"],
        ["--record", "x", "--wrist_camera_ms", "-1"],
        ["--bar_first_s", "1"],
    ],
)
def test_a_usage_error_prints_one_failing_token(argv):
    code, lines = _run(*argv)
    assert code == 2 and len(lines) == 1
    assert json.loads(lines[0].partition(" ")[2])["reason"].startswith("usage: ")


def test_each_exit_path_prints_one_token(tmp_path):
    path = write(tmp_path / "a.jsonl", [*range(10), *CHUNK])
    out = tmp_path / "deep" / "age.json"
    code, lines = _run("--record", path, "--out", str(out))
    assert code == 0 and len(lines) == 1 and lines[0].startswith("AGE_OK ")
    saved = json.loads(out.read_text())
    assert saved["pass"] and len(saved["aged_rows"]) == 17
    assert json.loads(lines[0].partition(" ")[2])["aged"] == 17
    code, lines = _run("--record", path, "--bar_first_s", "0.1")
    assert code == 1 and len(lines) == 1 and lines[0].startswith("AGE_FAIL ")
    code, lines = _run("--record", str(tmp_path / "missing.jsonl"))
    assert code == 1 and len(lines) == 1
    assert "FileNotFoundError" in json.loads(lines[0].partition(" ")[2])["reason"]
