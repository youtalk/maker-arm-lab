"""``snap_measured``: the hand goes down only once the measured tip is over the part (``core.trim``)."""

import math
from collections import Counter
from itertools import pairwise

import pytest

from helpers import load_script
from maker_arm_lab.core import loop, trim
from maker_arm_lab.core.eval_loop import EvalFailure
from test_heap_loop import SPREAD, _rollout
from test_mj_heap_oracle import _place
from test_ms7f_stack import ge
from test_square_above import _RowPolicy, _scene

ROW = [0.225, 0.033, 0.0048, 1.0, 0.0, 0.0318, 0.0048]  # a 2x4 on the desk, as the rig serves it
TOP = ROW[2] + ROW[6]


def _descend(
    off, lag=1, steps=60, height=0.060, speed=0.008, lowest=0.005, up=0.0, glide=False, row=ROW
):
    """A command that goes straight down over the part to ``lowest``, and an arm that stands ``off``
    beside it and ``up`` over it and gets there over ``lag`` steps. The tip's path, the trim, and its
    counts."""
    counts = Counter()
    hand, tip, path = trim.Trim(counts, glide), (ROW[0] + off, ROW[1], height), []
    hand.sent = []
    hand.open_at = []  # the heights at which the jaws have to stay open
    for k in range(steps):
        want = (ROW[0], ROW[1], max(lowest, height - speed * k))
        x, y, z = hand(want, tip, row, True)
        hand.open_at += [tip[2]] * hand.busy
        hand.sent.append((want[0] + x, want[1] + y, want[2] + z))
        aim = (want[0] + x + off, want[1] + y, want[2] + z + up)
        tip = tuple(a + (b - a) / lag for a, b in zip(tip, aim))
        path.append(tip)
    return path, hand, counts


@pytest.mark.parametrize("lag", [1, 2, 4])
@pytest.mark.parametrize("off", [0.008, -0.010, 0.016])
def test_the_tip_is_over_the_part_before_the_hand_goes_down(off, lag):
    path, hand, counts = _descend(off, lag)
    low = [p for p in path if p[2] < TOP + trim.WAIT_ABOVE - 0.002]
    assert low and max(abs(p[0] - ROW[0]) for p in low) < trim.IN_PLACE
    assert counts["trim_waits"] == 1 and not counts["trim_timeouts"] and not counts["trim_limited"]
    assert abs(hand.x + off) < trim.IN_PLACE
    (row,) = hand.descents
    assert row["x"] == pytest.approx(1e3 * hand.x, abs=0.06) and abs(row["left_x"]) < 2.0
    assert row["y"] == row["left_y"] == 0.0 and 1 < row["steps"] <= trim.WAIT_STEPS
    assert min(hand.open_at) < 0.011 and not hand.busy  # open until it is down, and not longer


def test_an_arm_on_its_command_waits_only_to_come_to_rest():
    path, hand, counts = _descend(0.0)
    assert (hand.x, hand.y, hand.z) == (0.0, 0.0, 0.0) and not counts["trim_timeouts"]
    assert sum(p[2] == pytest.approx(TOP + trim.WAIT_ABOVE) for p in path) <= 3
    assert path[-1][2] == pytest.approx(0.005)


def test_the_wait_ends_and_the_trim_stays_in_its_limit():
    path, hand, counts = _descend(0.040, up=0.010)
    assert math.hypot(hand.x, hand.y) <= trim.LIMIT + 1e-9 and counts["trim_limited"]
    assert hand.z == -trim.LIMIT_Z and counts["trim_timeouts"] == 1
    waited = sum(p[2] == pytest.approx(TOP + trim.WAIT_ABOVE + 0.010) for p in path)
    assert trim.WAIT_STEPS - 1 <= waited <= trim.WAIT_STEPS + 1


@pytest.mark.parametrize("lowest", [0.005, 0.002, -0.004])
def test_the_tip_goes_to_the_parts_middle_and_no_lower(lowest):
    path, hand, _ = _descend(0.005, up=0.004, lowest=lowest)
    assert hand.z == pytest.approx(-0.004) and min(p[2] for p in path) == pytest.approx(ROW[2])


@pytest.mark.parametrize("lowest", [0.008, 0.005, -0.004])
@pytest.mark.parametrize(
    ("middle", "half", "grip"),
    [(0.0016, 0.0016, 0.0026), (0.0055, 0.0022, 0.0026), (-0.0010, 0.0008, 0.0026)]
    + [(0.0112, 0.0016, 0.0122)],
    ids=["tile", "read too high", "read too low", "on a brick"],
)
def test_the_hand_goes_to_the_desk_for_a_flat_part(middle, half, grip, lowest):
    row = [*ROW[:2], middle, *ROW[3:6], half]
    path, hand, _ = _descend(0.005, up=0.002, lowest=lowest, row=row)
    assert min(p[2] for p in path) == pytest.approx(grip)
    assert min(hand.open_at) < grip + 0.002  # no close on the way down


def test_the_command_stays_up_while_the_part_is_held_until_the_hand_left():
    _, hand, _ = _descend(0.0, lowest=-0.004)
    sent = []
    for z in (-0.004, -0.004, -0.002, 0.010, 0.030, 0.100, 0.001):  # a hold, a lift, a low place
        want = (ROW[0], ROW[1], z)
        sent.append(z + hand(want, (ROW[0], ROW[1], z), ROW, False)[2])
    assert min(sent[:3]) >= ROW[2] - 1e-9 and sent[5] == pytest.approx(0.100, abs=0.003)
    assert sent[6] < ROW[2] - 0.002


@pytest.mark.parametrize(("wanted", "sent"), [(0.005, -0.001), (0.002, -0.001), (-0.003, -0.001)])
def test_the_trim_takes_the_command_no_lower_than_its_floor(wanted, sent):
    # An arm that stood 6 mm high in the wait, and follows its command on the way down.
    hand, heights = trim.Trim(Counter()), []
    for _ in range(40):
        want = (ROW[0], ROW[1], wanted)
        z = hand(want, (ROW[0], ROW[1], TOP + trim.WAIT_ABOVE + 0.006), ROW, True)[2]
        heights.append(want[2] + z)
    assert hand.z == pytest.approx(-0.006) and min(heights) == pytest.approx(sent)


def test_a_policy_that_hovers_gets_the_parts_middle_for_the_time_of_a_grip():
    path, _, _ = _descend(0.005, lowest=0.012, steps=80)
    deep = [p[2] == pytest.approx(ROW[2]) for p in path]
    assert trim.GRIP_STEPS <= sum(deep) <= trim.GRIP_STEPS + 1 and path[-1][2] == pytest.approx(
        0.012
    )


def test_the_trim_freezes_on_the_way_down_and_fades_when_the_hand_leaves():
    _, hand, _ = _descend(0.008, steps=20)
    want, beside = (ROW[0], ROW[1], 0.005), (ROW[0] + 0.005, ROW[1], TOP + 0.003)
    kept = hand.x
    for _ in range(5):  # a finger on the part: the tip is off and stays off
        last = hand(want, beside, ROW, True)
        assert last[0] == kept
    fade = [hand(want, beside, ROW, False) for _ in range(10)]
    steps = [math.dist(a, b) for a, b in pairwise([last, *fade])]
    assert max(steps) == pytest.approx(math.hypot(*last) / trim.FADE_STEPS)
    assert fade[-1] == (0.0, 0.0, 0.0)


def test_a_glide_keeps_the_speed_and_comes_to_rest_in_its_goal():
    path, place, steps = [], (0.030, -0.006, 0.0), 6
    for n in range(steps, 0, -1):
        place = trim.toward(*place, 0.010, n)
        path.append(place[0])
    assert place == pytest.approx((0.010, 0.0, 0.0), abs=1e-12)
    moves = [b - a for a, b in pairwise([0.030, *path])]
    assert moves[0] == pytest.approx(-0.006, abs=0.0006) and max(moves) < 1e-4  # no way back
    still = trim.Glide()
    still.follow((0.0, 0.0, 0.1))
    still.follow((0.3, 0.0, 0.1))  # another episode: no speed from a jump
    assert still.speed == (0.0, 0.0, 0.0)


@pytest.mark.parametrize("off", [0.008, -0.010, 0.016])
def test_the_command_glides_to_the_same_places_without_jumps(off):
    _, plain, _ = _descend(off, lag=2, up=0.002, speed=0.0063)
    path, hand, counts = _descend(off, lag=2, up=0.002, speed=0.0063, glide=True)
    assert counts["trim_waits"] == 1 and not counts["trim_timeouts"] and not hand.busy
    assert (hand.x, hand.y, hand.z) == pytest.approx((plain.x, plain.y, plain.z), abs=0.0005)
    assert path[-1][2] == pytest.approx(ROW[2], abs=5e-4)
    low = [p for p in path if p[2] < TOP + trim.WAIT_ABOVE - 0.002]
    assert max(abs(p[0] - ROW[0]) for p in low) < trim.IN_PLACE and min(hand.open_at) < 0.007

    def roughest(sent):
        steps = [[b - a for a, b in zip(p, q)] for p, q in pairwise(sent)]
        return max(math.dist(a, b) for a, b in pairwise(steps))

    # m a step: from the falling speed of 6.3 mm to rest, and a trim of up to 16 mm
    assert roughest(hand.sent) < 0.0035 and roughest(plain.sent) > 0.008


def test_a_trembling_policy_does_not_keep_the_jaws_open():
    hand, tip, free = trim.Trim(Counter(), glide=True), (ROW[0], ROW[1], 0.060), None
    for k in range(40):
        shake = 0.001 * (-1) ** k
        want = (ROW[0] + shake, ROW[1] - shake, max(0.005, 0.060 - 0.0063 * k) + shake)
        tip = tuple(a + b for a, b in zip(want, hand(want, tip, ROW, True)))
        if free is None and hand.descents and not hand.busy:
            free = k
        assert free is None or not hand.busy
    assert free is not None and free < 30 and tip[:2] == pytest.approx(ROW[:2], abs=2e-4)
    assert tip[2] == pytest.approx(
        ROW[2], abs=2e-3
    )  # after the grip's time it is the policy's height


def test_the_hand_waits_over_the_part_for_a_look_on_its_way():
    hand, tip = trim.Trim(Counter(), glide=True), (ROW[0], ROW[1], 0.060)
    for k in range(20):
        hand.asked = k < 14
        want = (ROW[0], ROW[1], max(0.005, 0.060 - 0.0063 * k))
        tip = tuple(a + b for a, b in zip(want, hand(want, tip, ROW, True)))
        assert tip[2] > TOP + trim.WAIT_ABOVE - 1e-4 or k >= 14
    assert tip[2] < TOP + trim.WAIT_ABOVE - 0.002


def test_the_first_arms_error_points_outward_and_grows_on_the_way_down():
    high, low = trim.stand_off((0.2, 0.0, 0.10)), trim.stand_off((0.2, 0.0, 0.010))
    assert high[0] == pytest.approx(0.003) and low[0] == pytest.approx(0.016)
    x, y, _ = trim.stand_off((0.0, 0.2, 0.010), 0.5)
    assert y == pytest.approx(0.008) and abs(x) < 0.001


def test_the_rollout_records_the_switches_and_its_arm_stands_beside_its_command(monkeypatch):
    monkeypatch.setattr(loop, "CYCLE_STEP_BUDGET", 10)
    seen, moved = [], loop.snapped_arm

    def spy(ik, q, shift):
        seen.append(tuple(shift))
        return moved(ik, q, shift)

    monkeypatch.setattr(loop, "snapped_arm", spy)
    env, rig = _scene()
    _place(env, SPREAD)
    payload = _rollout(
        env, rig, _RowPolicy(), pick_snap=True, snap_measured=True, glide=True, arm_error=1.0
    )
    env.close()
    block = payload["inference"]["loop"]
    assert block["snap_measured"] is block["glide"] is True and block["arm_error"] == 1.0
    assert set(trim.COUNTS) <= set(payload["perception"]) and payload["trims"] == [[]]
    # A hand in the air: 3 mm outward and 3 mm up, and nothing from the rule.
    assert seen and all(math.hypot(x, y) < 0.0165 and z == trim.OFF_UP for x, y, z in seen)


@pytest.mark.parametrize(
    "switches",
    [
        {"snap_measured": True},
        {"glide": True},
        {"arm_error": -1.0},
        {"clear_enough": 0.02},
        {"clear_enough": -1.0},
        {"failed_last": True},
    ],
)
def test_a_switch_without_what_it_needs_is_refused(switches, capsys):
    env, rig = _scene()
    with pytest.raises(EvalFailure) as err:
        _rollout(env, rig, _RowPolicy(), **switches)
    env.close()
    ((name, value),) = switches.items()
    assert err.value.reason == name
    flag = f"--{name}" if value is True else f"--{name}={value}"
    with pytest.raises(SystemExit):
        load_script("mj_eval_heap").main(["--heap_k", "3", flag])
    assert f"--{name}" in capsys.readouterr().out


def test_the_supervisor_keeps_reads_with_other_switches_apart():
    flags = ["--snap_measured", "--glide", "--arm_error", "1", "--clear_enough", "0.02"]
    flags += ["--failed_last"]
    on, off = ge.loop_switches(flags), ge.loop_switches([])
    assert on["glide"] is True and off["glide"] is False
    assert (on["snap_measured"], on["arm_error"], on["clear_enough"]) == (True, 1.0, 0.02)
    assert (off["snap_measured"], off["arm_error"], off["clear_enough"]) == (False, 0.0, 0.0)
    assert (on["failed_last"], off["failed_last"]) == (True, False)
