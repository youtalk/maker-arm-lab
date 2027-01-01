"""The loop record and the picture age read from it, on made-up runs."""

import json

import pytest

from maker_arm_lab.real import loop_record, pacing

PERIOD_NS = 66_000_000
AHEAD_S = 0.066
OVERHEAD_BEFORE_NS, WRIST_BEFORE_NS = 30_000_000, 10_000_000
PUSH_AFTER_NS = 4_000_000


def run(obs_calls, looks=(), pushes=None, period_ns=PERIOD_NS):
    """A record of one call a period. Call i starts at i periods, with an overhead frame that
    arrived 30 ms before and a wrist frame 10 ms before, and its row goes out 4 ms after the
    start. ``looks`` are the calls whose tick held a perception call."""
    record = loop_record.LoopRecord(period_ns / 1e9, lead_s=0.04)
    for i, k in enumerate(obs_calls):
        start = i * period_ns
        record.seen(start - OVERHEAD_BEFORE_NS, start - WRIST_BEFORE_NS)
        record.called(start, start + 1_000_000, 0.01, k)
        if pushes is None or i in pushes:
            record.pushed(start + PUSH_AFTER_NS, AHEAD_S)
        record.ticked(period_ns / 1e9, i in looks)
    return record


def test_a_row_is_as_old_as_the_frames_of_the_call_its_chunk_came_from():
    aged, skipped = loop_record.ages(run([0, 1, 2, 3]).rows, lead_s=0.04, camera_s=0.052)
    assert [a["row"] for a in aged] == [0, 1, 2, 3] and not any(skipped.values())
    # The row of call 3 is due 4 + 66 + 40 ms after its start, and its frames are call 0's.
    way = 3 * 0.066 + 0.004 + 0.066 + 0.04 + 0.052
    assert aged[3]["age_s"]["overhead"] == pytest.approx(way + 0.030)
    assert aged[3]["age_s"]["wrist"] == pytest.approx(way + 0.010)
    assert aged[3]["age_s"]["oldest"] == aged[3]["age_s"]["overhead"]
    assert aged[0]["age_s"]["wrist"] == pytest.approx(0.004 + 0.066 + 0.04 + 0.052 + 0.010)


def test_the_parts_add_up_to_the_oldest_frames_age():
    aged, _ = loop_record.ages(run([0, 1, 2, 3, 4, 2, 3]).rows)
    for a in aged:
        assert sum(a["parts_s"].values()) == pytest.approx(a["age_s"]["oldest"])
    parts = aged[5]["parts_s"]
    assert aged[5]["oldest"] == "overhead" and parts["camera"] == loop_record.CAMERA_S["overhead"]
    assert parts["frame"] == pytest.approx(0.030)
    assert parts["delay"] == pytest.approx(2 * 0.066)
    assert parts["row"] == pytest.approx(0.004 + 0.066 + loop_record.LEAD_S)


def test_each_camera_has_its_own_time_from_the_capture_to_the_arrival():
    aged, _ = loop_record.ages(run([0, 1]).rows, lead_s=0.04)
    due = 0.004 + 0.066 + 0.04  # from the call's start
    assert aged[0]["age_s"]["overhead"] == pytest.approx(due + 0.030 + 0.052)
    assert aged[0]["age_s"]["wrist"] == pytest.approx(due + 0.010 + 0.036)
    table, _ = loop_record.ages(run([0, 1]).rows, lead_s=0.04, camera_s={"wrist": 0.1})
    assert table[0]["age_s"]["overhead"] == aged[0]["age_s"]["overhead"]
    assert table[0]["age_s"]["wrist"] == pytest.approx(due + 0.010 + 0.1)
    assert table[0]["oldest"] == "wrist" and table[0]["parts_s"]["camera"] == 0.1
    assert loop_record.camera_times(0.02) == {"overhead": 0.02, "wrist": 0.02}
    assert loop_record.camera_times() == loop_record.CAMERA_S
    assert loop_record.camera_times() is not loop_record.CAMERA_S
    with pytest.raises(ValueError, match="side"):
        loop_record.camera_times({"side": 0.03})


def test_the_oldest_frame_is_the_one_captured_first_not_the_one_that_arrived_first():
    record = loop_record.LoopRecord(PERIOD_NS / 1e9, lead_s=0.04)
    # The wrist frame arrived 40 ms before the call and the overhead frame 30 ms before it, but
    # the overhead camera's frame is 52 ms on its way and the wrist camera's 36 ms.
    record.seen(-30_000_000, -40_000_000)
    record.called(0, 1_000_000, 0.01, 0)
    record.pushed(PUSH_AFTER_NS, AHEAD_S)
    record.ticked(PERIOD_NS / 1e9, False)
    (aged,), _ = loop_record.ages(record.rows)
    assert aged["oldest"] == "overhead"
    assert aged["age_s"]["oldest"] == aged["age_s"]["overhead"] > aged["age_s"]["wrist"]
    assert aged["parts_s"]["frame"] == pytest.approx(0.030)
    assert sum(aged["parts_s"].values()) == pytest.approx(aged["age_s"]["oldest"])
    # With one time for both cameras the wrist frame, which arrived first, is the oldest.
    (same,), _ = loop_record.ages(record.rows, camera_s=0.052)
    assert same["oldest"] == "wrist" and same["parts_s"]["frame"] == pytest.approx(0.040)
    assert sum(same["parts_s"].values()) == pytest.approx(same["age_s"]["oldest"])


def test_a_chunk_is_a_run_that_counts_up_and_has_a_first_and_a_last_row():
    aged, _ = loop_record.ages(run([0, 1, 2, 3, 4, 2, 3, 4, 2]).rows)
    assert [a["first"] for a in aged] == [True, 0, 0, 0, 0, True, 0, 0, True]
    assert [a["last"] for a in aged] == [0, 0, 0, 0, True, 0, 0, True, True]


def test_a_repeated_chunk_of_one_row_is_first_and_last():
    aged, _ = loop_record.ages(run([0, 0, 0]).rows)
    assert all(a["first"] and a["last"] for a in aged)


def test_a_look_between_the_observation_and_the_row_sets_the_row_apart():
    # The tick of call 4 looked: the look ran before call 4. The rows of calls 4 and 5 play a
    # chunk from call 2, so the look is in their span. Call 6 plays one from call 4 itself,
    # taken after the look.
    aged, _ = loop_record.ages(run([0, 1, 2, 3, 2, 3, 2], looks={4}).rows)
    assert [a["look"] for a in aged] == [0, 0, 0, 0, True, True, 0]


def test_what_cannot_be_aged_is_counted_by_its_reason():
    record = run([None, -1, 0, 1, 5, 2], pushes={0, 1, 2, 4, 5})
    record.rows[3]["overhead_ns"] = None  # the source of row 5
    aged, skipped = loop_record.ages(record.rows)
    assert [a["row"] for a in aged] == [2]
    assert skipped == {"no_reply": 1, "no_chunk": 1, "no_push": 1, "no_source": 2}
    assert aged[0]["first"] and aged[0]["last"]  # a row before it with no chunk starts none


def test_a_push_or_a_tick_without_a_call_is_no_rows():
    record = loop_record.LoopRecord(0.066)
    record.pushed(5, 0.066)
    record.ticked(0.066, True)
    assert record.rows == []
    record.seen(1, 2)
    record.called(10, 20, 412.5, 3)
    record.pushed(30, 0.066)
    record.pushed(99, 0.5)  # the teacher's step after it
    record.ticked(0.07, False)
    record.ticked(9.0, True)
    assert record.rows == [
        {
            "start_ns": 10,
            "end_ns": 20,
            "overhead_ns": 1,
            "wrist_ns": 2,
            "policy_ms": 412.5,
            "obs_calls": 3,
            "push_ns": 30,
            "ahead_s": 0.066,
            "due_s": None,
            "tick_s": 0.07,
            "look": False,
        }
    ]


def test_a_record_reads_back_as_written(tmp_path):
    record = run([0, 1, 2])
    path = record.write(tmp_path / "deep" / "loop.jsonl")
    header, rows = loop_record.read(path)
    assert header == {"type": "loop_record", "version": 1, "period_s": 0.066, "lead_s": 0.04}
    assert rows == record.rows and len(path.read_text().splitlines()) == 4


@pytest.mark.parametrize("text", ["", "{}\n", json.dumps({"type": "loop_record", "version": 0})])
def test_another_file_is_no_record(tmp_path, text):
    path = tmp_path / "other.jsonl"
    path.write_text(text)
    with pytest.raises(ValueError, match="no loop record"):
        loop_record.read(path)


def test_the_summary_reads_first_and_last_rows_without_the_looks():
    chunk = [3, 4, 5, 6, 7, 8, 9]
    record = run([*range(10), *chunk, *chunk, *chunk], looks={17})
    aged, skipped = loop_record.ages(record.rows)
    read = loop_record.summary(aged, skipped)
    assert read["rows"] == read["aged"] == 31 and read["chunks"] == 4
    # Call 17 starts the third chunk (from call 14): the look is in the span of all its rows.
    assert read["first_row_s"]["oldest"]["n"] == 3 and read["last_row_s"]["oldest"]["n"] == 3
    assert read["first_row_after_look_s"]["oldest"]["n"] == 1
    assert read["all_rows_s"]["oldest"]["n"] == 24
    assert read["obs_calls"]["first"] == {"n": 3, "p50": 3.0, "p95": 3.0, "p99": 3.0, "max": 3}
    assert read["obs_calls"]["last"]["max"] == 9
    way = 0.004 + 0.066 + 0.04 + 0.052
    assert read["first_row_s"]["oldest"]["max"] == pytest.approx(3 * 0.066 + way + 0.030)
    assert read["last_row_s"]["overhead"]["p50"] == pytest.approx(9 * 0.066 + way + 0.030)
    assert read["last_row_s"]["wrist"]["p50"] == pytest.approx(
        9 * 0.066 + way - 0.052 + 0.036 + 0.010
    )
    assert read["first_row_parts_s"] == {
        "camera": 0.052,
        "frame": 0.03,
        "delay": 0.198,
        "row": 0.11,
    }
    assert read["first_row_oldest"] == {"overhead": 3, "wrist": 0}


def test_a_call_that_waited_for_its_forward_is_counted_late_or_at_once():
    record = run([0, 1, 2, 3, 2, 3, 2, 3])
    for i, ms in ((0, 396.0), (4, 41.5), (5, 300.0), (6, 1.9)):
        record.rows[i]["policy_ms"] = ms
    read = loop_record.summary(*loop_record.ages(record.rows))
    assert read["at_once_ms"] == {"n": 1, "p50": 396.0, "p95": 396.0, "p99": 396.0, "max": 396.0}
    # Call 5 is no chunk's first row, and call 6 waited under the 2 ms of a queue pop.
    assert read["late_forward_ms"]["n"] == 1 and read["late_forward_ms"]["max"] == 41.5
    assert loop_record.WAIT_MS == pacing.FORWARD_MS


def test_the_gap_between_pushes_is_read_on_the_ticks_without_a_look():
    record = run([0, 1, 2, 3, 4, 5], looks={3}, pushes={0, 1, 2, 3, 5})
    record.rows[2]["push_ns"] += 5_000_000  # a late row, so the next one comes early
    aged, _ = loop_record.ages(record.rows)
    # Call 0 has no push before it, call 3's tick looked, call 4 pushed nothing, call 5
    # follows it.
    assert [a["row"] for a in aged] == [0, 1, 2, 3, 5]
    gaps = [a["push_gap_s"] for a in aged]
    assert gaps == [None, pytest.approx(0.066), pytest.approx(0.071), None, None]
    read = loop_record.summary(aged, {}, period_s=0.066)
    assert read["push_gap_s"]["n"] == 2 and read["push_gap_s"]["max"] == pytest.approx(0.071)
    assert read["push_off_ms"]["max"] == pytest.approx(5.0)
    assert read["push_off_ms"]["p50"] == pytest.approx(2.5)
    assert loop_record.summary(aged, {})["push_off_ms"] is None
    # Each of these rows is due one period after its push: the due times move with the pushes.
    assert [a["due_gap_s"] for a in aged] == [
        None,
        pytest.approx(0.066),
        pytest.approx(0.071),
        None,
        None,
    ]
    assert read["due_off_ms"] == read["push_off_ms"]
    assert loop_record.summary(aged, {})["due_off_ms"] is None


def test_the_gap_between_due_times_is_the_plans_and_leaves_the_pushes_unevenness_out():
    record = run([0, 1, 2, 3])
    record.rows[2]["push_ns"] += 5_000_000  # a late push, whose row is due on the grid
    record.rows[2]["ahead_s"] -= 0.005
    aged, _ = loop_record.ages(record.rows)
    assert [a["push_gap_s"] for a in aged[1:]] == pytest.approx([0.066, 0.071, 0.061])
    assert [a["due_gap_s"] for a in aged[1:]] == pytest.approx([0.066, 0.066, 0.066])
    read = loop_record.summary(aged, {}, period_s=0.066)
    assert read["push_off_ms"]["max"] == pytest.approx(5.0)
    assert read["due_gap_s"]["n"] == 3 and read["due_off_ms"]["max"] == pytest.approx(0.0)
    # The age ends at the due time: the late push changes nothing of it.
    way = 2 * 0.066 + 0.004 + 0.066 + 0.04 + 0.052
    assert aged[2]["age_s"]["overhead"] == pytest.approx(way + 0.030)


def test_the_due_times_on_the_arms_clock_are_read_where_the_record_has_them():
    record = run([0, 1, 2, 3])
    # The arm's clock as read at each push: off by some ms, and so is each row's due time.
    for row, due in zip(record.rows, (7.066, 7.135, 7.196, 7.264)):
        row["due_s"] = due
    aged, _ = loop_record.ages(record.rows)
    assert [a["push_gap_s"] for a in aged[1:]] == pytest.approx([0.066, 0.066, 0.066])
    assert [a["due_gap_s"] for a in aged[1:]] == pytest.approx([0.069, 0.061, 0.068])
    read = loop_record.summary(aged, {}, period_s=0.066)
    assert read["push_off_ms"]["max"] == pytest.approx(0.0)
    assert read["due_off_ms"]["max"] == pytest.approx(5.0)
    record.rows[2]["due_s"] = None  # one row without: both of its gaps fall back to the pushes
    aged, _ = loop_record.ages(record.rows)
    assert [a["due_gap_s"] for a in aged[1:]] == pytest.approx([0.069, 0.066, 0.066])


def test_a_push_notes_its_due_time_on_the_arms_clock():
    record = loop_record.LoopRecord(0.066)
    record.pushed(5, 0.066, 7.0)  # no call before it: no row's
    record.called(0, 1, 0.01, 0)
    assert record.rows[0]["due_s"] is None
    record.pushed(4_000_000, 0.066, 7.066)
    record.pushed(9_000_000, 0.050, 9.0)  # only the first push after a call is its row's
    assert (record.rows[0]["push_ns"], record.rows[0]["ahead_s"]) == (4_000_000, 0.066)
    assert record.rows[0]["due_s"] == 7.066
    record.called(2, 3, 0.01, 1)
    record.pushed(70_000_000, 0.066)
    assert record.rows[1]["due_s"] is None


def test_an_empty_read_has_no_numbers():
    read = loop_record.summary([], {"no_reply": 2, "no_chunk": 0, "no_push": 0, "no_source": 0})
    assert read["rows"] == 2 and read["aged"] == 0
    nothing = {"n": 0, "p50": None, "p95": None, "p99": None, "max": None}
    assert read["first_row_s"]["oldest"] == nothing and read["push_gap_s"] == nothing
    assert read["first_row_parts_s"]["delay"] is None and read["push_off_ms"] is None
    assert read["due_gap_s"] == nothing and read["due_off_ms"] is None
