"""real_tick_times.py on made-up telemetry files of the arm's daemon: the reading of a late
period, the reply times, the model of a shorter wait and the token contract."""

import ast
import json
import subprocess
import sys

import pytest

from helpers import ROOT, load_script

SCRIPT = ROOT / "scripts" / "real_tick_times.py"
ticks = load_script(SCRIPT)

USUAL = [0.5, 0.4, 0.5, 0.4, 0.5, 0.4, 0.4]  # ms: seven replies end 3.1 ms after the start
T0 = 1_798_000_000.0


def daemon_file(path, events=None, n=400, timed=True, pairs=True):
    """A file of ``n`` ticks at 5 ms. ``events`` maps a tick to what happens in it: ``reply``
    (motor from 1 -> ms, or None for a reply that never comes) makes that tick longer, ``poll``
    (ms) is the time of a fault query's reply in that tick, which is in no motor's ``reply``,
    and ``wake`` (ms) makes the loop's thread start that tick late. The loop behaves as the
    daemon's: a tick starts at its deadline or when the tick before ended, whichever is later,
    and is back on the grid after it. With ``timed`` False the rows are a daemon's before the
    three times."""
    events = events or {}
    lines = [json.dumps({"k": "header", "version": 1})]
    deadline, end_before = 10.0, 0.0
    for tick in range(n):
        event = events.get(tick, {})
        start = max(deadline, end_before) + event.get("wake", 0.0) * 1e-3
        reply = list(USUAL)
        for motor, took in event.get("reply", {}).items():
            reply[motor - 1] = took
        spent = sum(3.0 if x is None else x for x in reply) + event.get("poll", 0.0)
        row = {"k": "l", "t": start, "tick": tick, "clamped": False}
        if timed:
            row.update(late=start - deadline, work=(spent + 0.03) * 1e-3)
            row["reply"] = [None if x is None else x * 1e-3 for x in reply]
        lines.append(json.dumps(row))
        end_before = start + (spent + 0.03) * 1e-3
        deadline = max(deadline + 0.005, start)
        if pairs and tick % 100 == 99:
            unix_ns = round((T0 + start + 0.002) * 1e9)
            lines.append(json.dumps({"k": "d", "unix_ns": unix_ns, "t": start, "dropped_loop": 0}))
    path.write_text("\n".join(lines) + '\n{"k": "l", "t": 12.')
    return path


def _args(*argv):
    return ticks.build_parser().parse_args(["--telemetry", "x", *argv])


def _run(*argv):
    out = subprocess.run(
        [sys.executable, str(SCRIPT), *argv],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    return out.returncode, [x for x in out.stdout.splitlines() if x.startswith("TICKS_")], out


def _token(line):
    return json.loads(line.partition(" ")[2])


EVENTS = {
    100: {"reply": {6: 3.9}},  # the reply of J6 takes 3.9 ms instead of 0.4
    200: {"wake": 2.0},  # the thread starts 2 ms late, every reply on time
    300: {"reply": {3: None}},  # J3 never answers: the whole wait of 3 ms
    350: {"reply": {6: 1.6}},  # slow, and the tick still ends in time
}


def test_a_late_period_is_read_as_a_long_tick_or_a_late_wake_up(tmp_path):
    one = ticks.read_file(daemon_file(tmp_path / "arm.jsonl", EVENTS), _args())
    assert one["rows"] == 400 and one["timed"] == 400 and one["dropped"] == 0
    assert one["periods"]["count"] == 399 and one["periods"]["median"] == pytest.approx(5.0)
    assert [e["tick"] for e in one["late"]] == [101, 200, 301]
    long_tick, woke, silent = one["late"]
    # Tick 100 took 3.13 + 3.5 ms, so tick 101 started 1.63 ms after its deadline.
    assert long_tick["reading"] == ["ran long"] and long_tick["period_ms"] == pytest.approx(6.63)
    assert long_tick["late_ms"] == pytest.approx(1.63) and long_tick["ran_past_ms"] == 1.63
    assert long_tick["slow"] == [{"motor": 6, "ms": 3.9, "usual_ms": 0.4}]
    assert long_tick["rest"] is None  # the 0.03 ms beside the replies are as always
    assert long_tick["unix"] == pytest.approx(T0 + 0.002 + long_tick["t"])
    assert woke["reading"] == ["woke late"] and woke["slow"] == []
    assert woke["late_ms"] == pytest.approx(2.0) and woke["ran_past_ms"] == pytest.approx(-1.87)
    assert silent["reading"] == ["ran long"]
    assert silent["slow"] == [{"motor": 3, "ms": None, "usual_ms": 0.5}]
    assert one["readings"] == {"ran long": 2, "woke late": 1} and one["over_bar"] == 0
    assert one["long_ticks"] == 2 and one["work"]["most"] == pytest.approx(6.63)
    sixth = one["replies"][5]
    assert sixth["motor"] == 6 and sixth["slow"] == 2 and sixth["none"] == 0
    assert sixth["median"] == 0.4 and sixth["most"] == 3.9
    assert one["replies"][2]["none"] == 1 and one["replies"][2]["slow"] == 0


def test_a_long_tick_with_no_slow_reply_names_the_rest_of_the_tick(tmp_path):
    events = {50: {"poll": 0.4}, 100: {"poll": 3.0}}  # a fault query's reply: usual, then slow
    path = daemon_file(tmp_path / "arm.jsonl", events, n=200)
    one = ticks.read_file(path, _args())
    assert [e["tick"] for e in one["late"]] == [101]
    event = one["late"][0]
    assert event["reading"] == ["ran long"] and event["slow"] == []
    assert event["rest"] == {"ms": pytest.approx(3.03), "usual_ms": pytest.approx(0.03)}
    code, lines, shown = _run("--telemetry", str(path))
    assert code == 0 and _token(lines[0])["readings"] == {"ran long": 1}
    said = "the tick before took 6.13 ms: the rest of the tick 3.03 ms (usual 0.03))"
    assert said in shown.stdout


def test_a_shorter_wait_is_modelled_as_a_hold_up_on_the_hosts_side():
    held = [0.5, 0.4, 0.5, 0.4, 0.5, 3.9, 0.4]
    # Measured: 2.3 ms to J5, then 3.9 and 0.4. With 1.5 ms the tick waits 1.5 for J6, and J7's
    # reply cannot be seen before J6's was (at 6.2 ms): it waits 1.5 too.
    assert ticks.with_wait(held, USUAL, 1.0, 1.5, 3.0) == pytest.approx((6.6, 5.3))
    assert ticks.with_wait(held, USUAL, 1.0, 1.2, 3.0) == pytest.approx((6.6, 4.7))
    # A hold-up at the second motor, over at 4.4 ms: J2, J3 and J4 wait 1.2 ms each in turn
    # (to 4.1 ms), and J5 to J7 answer as always. 0.5 + 3 * 1.2 + 0.5 + 0.4 + 0.4 = 5.4.
    early = [0.5, 3.9, 0.5, 0.4, 0.5, 0.4, 0.4]
    assert ticks.with_wait(early, USUAL, 1.0, 1.2, 3.0) == pytest.approx((6.6, 5.4))
    # A motor that never answers costs the wait either way; nothing else changes.
    silent = [0.5, 0.4, None, 0.4, 0.5, 0.4, 0.4]
    assert ticks.with_wait(silent, USUAL, 1.0, 1.2, 3.0) == pytest.approx((5.6, 3.8))
    assert ticks.with_wait(USUAL, USUAL, 1.0, 1.2, 3.0) == pytest.approx((3.1, 3.1))


def test_the_report_counts_the_ticks_a_shorter_wait_would_have_kept(tmp_path):
    path = daemon_file(tmp_path / "arm.jsonl", EVENTS)
    one = ticks.read_file(path, _args("--wait_ms", "1.5", "--wait_ms", "1.2", "--wait_ms", "0.3"))
    by_wait = {row["wait_ms"]: row for row in one["waits"]}
    # 1.5 ms: tick 100 is 2.33 + 1.5 + 1.5 = 5.33 ms, still over; the silent J3 costs 1.5.
    assert by_wait[1.5]["long_ticks"] == 1 and by_wait[1.5]["longest_ms"] == pytest.approx(5.33)
    assert by_wait[1.2]["long_ticks"] == 0 and by_wait[1.2]["longest_ms"] == pytest.approx(4.73)
    assert by_wait[1.2]["under_p99_of"] == [] and by_wait[0.3]["under_p99_of"] == [
        1,
        2,
        3,
        4,
        5,
        6,
        7,
    ]
    out = tmp_path / "out" / "ticks.json"
    code, lines, shown = _run("--telemetry", str(path), "--wait_ms", "1.2", "--out", str(out))
    assert code == 0 and len(lines) == 1
    assert _token(lines[0]) == {
        "files": 1,
        "rows": 400,
        "late": 3,
        "over_bar": 0,
        "longest_ms": 7.0,
        "long_ticks": 2,
        "readings": {"ran long": 2, "woke late": 1},
        "out": str(out),
    }
    saved = json.loads(out.read_text())
    assert saved["summary"]["late"] == 3 and len(saved["files"][0]["late"]) == 3
    for line in (
        "400 loop rows over 1.995 s",  # the loop is back on its grid after each late tick
        (
            "  periods: 5.000 ms at the median, 5.000 at p99, 7.000 at most; 3 over 5.5 ms, "
            "0 over the bar of 7.5 ms"
        ),
        (
            "  a tick took 3.130 ms at the median, 3.130 at p99, 6.630 at most; "
            "2 took longer than a period"
        ),
        (
            "  J6 replied in 0.400 ms at the median, 0.400 at p99, 3.900 at most; "
            "2 over the usual by 1 ms, 0 not at all"
        ),
        "  the late periods: ran long 2, woke late 1",
        (
            " tick 101: 6.63 ms, ran long (started 1.63 ms late; the tick before took 6.63 ms: "
            "J6 3.90 ms (usual 0.40))"
        ),
        " tick 200: 7.00 ms, woke late (started 2.00 ms late; the tick before took 3.13 ms)",
        (
            " tick 301: 5.63 ms, ran long (started 0.63 ms late; the tick before took 5.63 ms: "
            "J3 none)"
        ),
        (
            "  with a wait of 1.2 ms: 0 ticks longer than a period (measured 2), "
            "the longest 4.730 ms"
        ),
    ):
        assert line in shown.stdout, line
    code, lines, _ = _run("--telemetry", str(path), "--out", str(out))
    assert code == 1 and len(lines) == 1 and "FileExistsError" in lines[0]


def test_a_file_without_the_three_times_has_its_periods_only(tmp_path):
    path = daemon_file(tmp_path / "old.jsonl", {100: {"reply": {6: 3.9}}}, timed=False, pairs=False)
    one = ticks.read_file(path, _args("--wait_ms", "1.2"))
    assert one["timed"] == 0 and one["work"] is None and one["replies"] == []
    assert [e["reading"] for e in one["late"]] == [["not said"]] and one["late"][0]["unix"] is None
    assert one["waits"] == [
        {"wait_ms": 1.2, "long_ticks": 0, "longest_ms": 0.0, "under_p99_of": []}
    ]
    code, lines, shown = _run("--telemetry", str(path))
    assert code == 0 and _token(lines[0])["readings"] == {"not said": 1}
    assert "this file has no `late`, `work` and `reply`" in shown.stdout
    assert "  t=10.507 tick 101: 6.63 ms, not said" in shown.stdout


def test_no_period_is_read_across_dropped_rows(tmp_path):
    path = daemon_file(tmp_path / "arm.jsonl", n=50)
    rows = [json.loads(x) for x in path.read_text().splitlines()[:-1]]
    rows = [r for r in rows if r.get("tick") not in (20, 21)]  # two rows the ring dropped
    rows.append({"k": "d", "unix_ns": 1, "t": None, "dropped_loop": 2})
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    one = ticks.read_file(path, _args())
    assert one["rows"] == 48 and one["dropped"] == 2
    # 47 pairs of rows, one of them across the gap: the 15 ms there is no period.
    assert one["periods"]["count"] == 46 and one["periods"]["most"] == pytest.approx(5.0)
    assert one["late"] == []


def test_the_script_is_standard_library_only_and_honours_the_token_contract():
    text = SCRIPT.read_text()
    assert "TICKS_OK " in text and "TICKS_FAIL " in text and "os._exit(main())" in text
    body = ast.parse(text).body
    top = {a.name.split(".")[0] for n in body if isinstance(n, ast.Import) for a in n.names}
    top |= {n.module.split(".")[0] for n in body if isinstance(n, ast.ImportFrom) and n.module}
    assert top <= set(sys.stdlib_module_names) | {"__future__"}


@pytest.mark.parametrize(
    "argv",
    [[], ["--telemetry", "x", "--wait_ms", "0"], ["--telemetry", "x", "--late_ms", "-1"]],
)
def test_a_usage_error_prints_one_failing_token(argv):
    code, lines, _ = _run(*argv)
    assert code == 2 and len(lines) == 1
    assert _token(lines[0])["reason"].startswith("usage: ")


def test_each_failing_path_prints_one_token(tmp_path):
    code, lines, _ = _run("--telemetry", str(tmp_path / "none.jsonl"))
    assert code == 1 and len(lines) == 1 and "FileNotFoundError" in lines[0]
    short = tmp_path / "short.jsonl"
    short.write_text('{"k": "l", "t": 1.0, "tick": 0}\n')
    code, lines, _ = _run("--telemetry", str(short))
    assert code == 1 and len(lines) == 1 and "fewer than two loop rows" in lines[0]
