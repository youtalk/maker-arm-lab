"""MS5 design sections 4.3 and 8: the step clock, the tick classes and their caps."""

import time

import numpy as np
import pytest

from maker_arm_lab.core.eval_loop import EvalFailure
from maker_arm_lab.real import loop_record, pacing
from real_fakes import FakeClock

PERIOD = 1.0 / 30.0


def test_an_on_time_tick_sleeps_to_the_deadline_and_keeps_the_grid():
    clock = FakeClock()
    pacer = pacing.Pacer(PERIOD, clock, clock.sleep)
    clock.advance(0.010)
    assert pacer.wait() == pytest.approx(PERIOD)
    assert clock.sleeps == [pytest.approx(PERIOD - 0.010)]
    assert pacer.wait() == pytest.approx(PERIOD)


def test_a_late_tick_does_not_sleep_and_the_next_one_is_a_full_period():
    clock = FakeClock()
    pacer = pacing.Pacer(PERIOD, clock, clock.sleep)
    clock.advance(0.080)
    assert pacer.wait() == pytest.approx(0.080) and clock.sleeps == []
    assert pacer.wait() == pytest.approx(PERIOD)


def test_a_restart_starts_a_fresh_tick_after_a_pause():
    clock = FakeClock()
    pacer = pacing.Pacer(PERIOD, clock, clock.sleep)
    clock.advance(1.5)
    pacer.restart()
    clock.advance(0.010)
    assert pacer.wait() == pytest.approx(PERIOD)


def test_the_pacer_says_when_a_ticks_work_is_past_its_deadline():
    clock = FakeClock()
    pacer = pacing.Pacer(PERIOD, clock, clock.sleep)
    clock.advance(0.010)
    assert not pacer.late()
    clock.advance(PERIOD - 0.010 + pacing.LATE_SLACK_S / 2)  # a wake-up's overshoot
    assert not pacer.late()
    clock.advance(0.010)
    assert pacer.late()
    pacer.wait()
    assert not pacer.late() and clock.sleeps == []


def test_a_pause_sleeps_to_its_end_and_starts_a_fresh_tick_there():
    clock = FakeClock()
    pacer = pacing.Pacer(PERIOD, clock, clock.sleep)
    clock.advance(1.6)
    assert pacer.wait() == pytest.approx(1.6)
    until = clock() + PERIOD
    clock.advance(0.004)
    pacer.pause(until)
    assert clock.sleeps == [pytest.approx(PERIOD - 0.004)] and clock() == pytest.approx(until)
    clock.advance(0.010)
    assert pacer.wait() == pytest.approx(PERIOD)  # the pause was no tick's work
    pacer.pause(clock() - 1.0)  # an end that has passed: no sleep, and a fresh tick now
    assert len(clock.sleeps) == 2
    clock.advance(0.010)
    assert pacer.wait() == pytest.approx(PERIOD)


ROW = 1.0 / 15.0  # the rig's rows: 30 Hz at dilation 0.5
CREEP, GAIN = pacing.GRID_CREEP * ROW, pacing.GRID_GAIN


def test_the_first_row_of_a_grid_is_due_one_period_after_its_push():
    grid = pacing.RowGrid(ROW)
    assert grid.due(5.0) == pytest.approx(5.0 + ROW)


def test_rows_pushed_unevenly_are_due_a_period_apart_within_a_tenth_of_the_scatter():
    rng = np.random.default_rng(0)
    grid, plain, dues = pacing.RowGrid(ROW), [], []
    for i in range(400):
        now = 5.0 + i * ROW + float(rng.uniform(-0.009, 0.009))  # the record's worst pushes
        plain.append(now + ROW)
        dues.append(grid.due(now))
    off_plain, off_grid = np.abs(np.diff(plain) - ROW), np.abs(np.diff(dues) - ROW)
    assert off_plain.max() > 0.012 and off_grid.max() <= CREEP + 1e-12
    assert CREEP == pytest.approx(0.002)  # under the 3 ms of the design's bar
    # A row takes up a tenth of its push's distance, so no row sits at the creep's end.
    assert GAIN == pytest.approx(0.1) and off_grid.max() < 0.0012
    assert np.median(off_grid) < 0.0005 < np.median(off_plain)
    # The grid stays with the loop: no row is due far from one period after its own push.
    assert np.abs(np.asarray(dues) - np.asarray(plain)).max() < 0.009 + 3 * CREEP


def test_with_the_whole_distance_taken_up_most_rows_sit_at_the_creeps_end():
    """What run 9 of the real arm showed (``gain`` 1 is the grid as it first was)."""
    rng = np.random.default_rng(0)
    grid, dues = pacing.RowGrid(ROW, gain=1.0), []
    for i in range(400):
        dues.append(grid.due(5.0 + i * ROW + float(rng.uniform(-0.009, 0.009))))
    off = np.abs(np.diff(dues) - ROW)
    assert np.median(off) == pytest.approx(CREEP)


def test_a_steady_offset_is_taken_up_over_some_tens_of_rows():
    grid = pacing.RowGrid(ROW)
    grid.due(5.0)
    ahead = []
    for i in range(1, 61):
        now = 5.0 + i * ROW + 0.010  # every push from here 10 ms later in its tick
        ahead.append(grid.due(now) - now)
    assert ahead[0] == pytest.approx(ROW - 0.010 * (1 - GAIN))  # due sooner than its own period
    assert ahead[:8] == pytest.approx([ROW - 0.010 * (1 - GAIN) ** k for k in range(1, 9)])
    assert ahead[-1] == pytest.approx(ROW, abs=0.00002)  # 4 s on, the offset is the grid's


def test_a_row_pushed_long_after_the_one_before_was_due_starts_a_new_grid():
    grid = pacing.RowGrid(ROW)
    first = grid.due(5.0)
    tolerance = pacing.GRID_TOLERANCE * ROW
    late = first + tolerance + 0.001  # the arm stood, or the loop fell behind
    assert grid.due(late) == pytest.approx(late + ROW)
    edge = grid.last + tolerance - 0.001
    assert grid.due(edge) == pytest.approx(edge + ROW - (1 - GAIN) * (tolerance - 0.001))


def test_a_row_pushed_early_is_never_due_closer_than_a_period_less_the_creep():
    grid = pacing.RowGrid(ROW)
    stalled = grid.due(5.0)  # the row of a step that a look held up
    early = grid.due(5.010)  # the next step's row, 10 ms later
    assert early == pytest.approx(stalled + ROW - CREEP)
    assert grid.due(5.010 + ROW) == pytest.approx(early + ROW - CREEP)  # and it comes back slowly


def test_the_tick_log_tags_one_tick_and_starts_the_next_clean():
    log = pacing.TickLog()
    log.note_perception()
    log.note_policy(12.5)
    first = log.close(0.04)
    second = log.close(0.03)
    assert (first.perception, first.policy_ms) == (True, 12.5)
    assert (second.perception, second.policy_ms) == (False, None)
    assert log.ticks == [first, second]


def test_the_caps_split_by_perception():
    assert pacing.over_cap(pacing.Tick(0.099, False, None)) is None
    assert "100 ms" in pacing.over_cap(pacing.Tick(0.101, False, None))
    assert pacing.over_cap(pacing.Tick(1.9, True, None)) is None
    assert "perception" in pacing.over_cap(pacing.Tick(2.1, True, None))


def test_a_tick_that_planned_a_leg_has_a_looks_time():
    log = pacing.TickLog()
    log.note_plan()
    planned, plain = log.close(0.704), log.close(0.101)
    assert planned.planned and not plain.planned
    assert pacing.over_cap(planned) is None
    assert pacing.over_cap(plain) == "tick of 101 ms over 100 ms"
    over = pacing.over_cap(pacing.Tick(2.1, False, None, planned=True))
    assert over == "plan tick of 2100 ms over 2000 ms"
    out = pacing.tick_summary(log.ticks)
    assert out["plan_ms"]["max"] == 704.0 and out["plain_ms"]["max"] == 101.0


def test_a_forward_tick_gets_the_policys_allowance():
    forward, pop = 150.0, 0.01
    assert "tick of 200 ms over 100 ms" == pacing.over_cap(pacing.Tick(0.2, False, forward))
    assert pacing.over_cap(pacing.Tick(0.49, False, forward), 0.4) is None
    over = pacing.over_cap(pacing.Tick(0.51, False, forward), 0.4)
    assert over == "forward tick of 510 ms over 500 ms"
    assert pacing.over_cap(pacing.Tick(2.3, True, forward), 0.4) is None
    assert "2400 ms" in pacing.over_cap(pacing.Tick(2.5, True, forward), 0.4)
    for policy_ms in (pop, None):  # no forward ran: the caps stay
        assert "over 100 ms" in pacing.over_cap(pacing.Tick(0.2, False, policy_ms), 0.4)
        assert "over 2000 ms" in pacing.over_cap(pacing.Tick(2.1, True, policy_ms), 0.4)


def test_the_summary_reads_plain_perception_and_forward_ticks_apart():
    ticks = [pacing.Tick(0.0333, False, 0.01)] * 98 + [
        pacing.Tick(0.045, False, 20.0),
        pacing.Tick(0.4, True, 0.01),
    ]
    out = pacing.tick_summary(ticks)
    assert out["plain_ms"]["n"] == 99 and out["perception_ms"]["n"] == 1
    assert out["forward_ms"]["n"] == 1 and out["forward_ms"]["max"] == 45.0
    assert out["plain_over_100ms"] == 0 and out["plain_ms"]["p50"] == pytest.approx(33.3)


class _Policy:
    context_dim = 16

    def __init__(self, fail=False):
        self.fail, self.last_policy_ms = fail, None

    def step(self, *args, **kwargs):
        if self.fail:
            raise TimeoutError("no reply")
        self.last_policy_ms = 7.5
        return "action"


def test_the_timed_policy_tags_the_tick_and_passes_the_rest_through():
    log = pacing.TickLog()
    policy = pacing.TimedPolicy(_Policy(), log, trip=None)
    assert policy.context_dim == 16 and policy.step("obs") == "action"
    assert log.close(0.03).policy_ms == 7.5


def test_the_timed_policy_notes_each_call_that_came_back_in_the_loop_record():
    record = loop_record.LoopRecord(1 / 15)
    inner = _Policy()
    policy = pacing.TimedPolicy(inner, pacing.TickLog(), trip=None, record=record)
    record.seen(11, 12)
    before = time.monotonic_ns()
    policy.step("obs")  # a server that does not say how old the observation is
    inner.last_obs_calls = [7]
    policy.step("obs")
    first, second = record.rows
    assert before <= first["start_ns"] <= first["end_ns"] <= second["start_ns"]
    assert (first["obs_calls"], second["obs_calls"]) == (None, 7)
    assert (second["overhead_ns"], second["wrist_ns"], second["policy_ms"]) == (11, 12, 7.5)
    inner.fail = True
    with pytest.raises(TimeoutError):
        pacing.TimedPolicy(inner, pacing.TickLog(), lambda *a: None, record).step("obs")
    assert len(record.rows) == 2  # a call that raised is no row


def test_a_failed_policy_step_trips():
    def trip(reason, detail):
        raise EvalFailure(f"watchdog_{reason}", detail)

    with pytest.raises(EvalFailure) as err:
        pacing.TimedPolicy(_Policy(fail=True), pacing.TickLog(), trip).step("obs")
    assert err.value.reason == "watchdog_policy" and "TimeoutError" in err.value.detail


def _rows(asked, dt=0.08):
    x, v, out = np.asarray(asked[0], float), np.zeros(6), []
    for target in asked:
        x, v = pacing.eased(x, v, target, dt)
        out.append(x)
    return np.array(out)


def test_a_gentle_move_goes_out_as_it_is():
    t = np.arange(0, 3, 0.08)[:, None]
    asked = 0.2 * (1 - np.cos(2.0 * t)) * np.array([1, -1, 0.5, 0.2, 0, 2])  # 0.4 rad/s on J1
    assert np.abs(_rows(asked) - asked).max() < 1e-9


def test_a_jump_and_a_swing_go_out_within_the_limit_and_stop_at_the_target():
    asked = np.zeros((60, 6))
    asked[5:20], asked[20:30], asked[30:] = 0.4, -0.3, 0.1
    asked[:, 1] *= 2
    rows = _rows(asked)
    accel = np.diff(rows, 2, axis=0) / 0.08**2
    assert (np.abs(accel).max(0) <= np.array(pacing.ROW_ACCEL_MAX) + 1e-6).all()
    assert np.abs(rows[-1] - asked[-1]).max() < 1e-6
    assert rows[:20].max() <= 0.8 + 1e-6  # never past what was asked
    assert np.ptp(rows[5:12, 0] / rows[5:12, 1]) < 1e-6  # the joints share one time law
