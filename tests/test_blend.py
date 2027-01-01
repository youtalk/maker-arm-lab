"""``core.blend``: the policy's arm rows, smoothed over the rows still to come."""

import math

import numpy as np
import pytest
import torch

from helpers import load_script
from maker_arm_lab.core import blend, loop
from maker_arm_lab.core.eval_loop import EvalFailure
from test_heap_loop import SPREAD, _rollout
from test_mj_heap_oracle import _place
from test_ms7f_stack import ge
from test_square_above import _RowPolicy, _scene


def _play(path, sigma=3.0, height=0.2):
    """``path`` (n, 7) through ``Blend`` as a policy with the whole path in its queue serves it."""
    smooth = blend.Blend(sigma, lambda q: height)
    out = []
    for t in range(len(path)):
        ahead = torch.full((1, smooth.ahead, 7), math.nan)
        rest = path[t + 1 : t + 1 + smooth.ahead]
        ahead[0, : len(rest)] = rest
        out.append(smooth(path[t : t + 1], ahead)[0])
    return torch.stack(out)


def _ramp(n=60):
    path = torch.zeros(n, 7)
    path[:, 0] = torch.arange(n) * 0.01
    path[:, 6] = (torch.arange(n) > n // 2).float()
    return path


def test_an_even_move_stays_and_the_jaw_never_changes():
    path = _ramp()
    assert torch.allclose(_play(path), path, atol=1e-6)


def test_an_uneven_move_gets_smoother_and_ends_where_it_ended():
    path = _ramp()
    path[:, 0] += 0.01 * (torch.arange(60) % 2)  # every second row is long
    out = _play(path)
    jerk, was = (float(p[10:-10, 0].diff(n=3).abs().max()) for p in (out, path))
    assert jerk < 0.05 * was
    assert out[0].tolist() == path[0].tolist() and out[-1].tolist() == path[-1].tolist()
    assert float((out - path).abs().max()) < 0.011
    assert torch.equal(out[:, 6], path[:, 6])


@pytest.mark.parametrize(
    "height, share",
    [(0.02, 0.0), (blend.BLEND_LOW, 0.0), (0.065, 0.5), (blend.BLEND_HIGH, 1.0), (0.2, 1.0)],
)
def test_the_rows_near_the_desk_go_out_as_served(height, share):
    path = _ramp()
    path[30:, 0] = path[30, 0]  # it stops at once
    full, out = _play(path), _play(path, height=height)
    assert torch.allclose(out - path, share * (full - path), atol=1e-6)
    assert float((full - path).abs().max()) > 0.005


def test_a_row_far_from_the_last_starts_a_new_path():
    path = torch.zeros(20, 7)
    path[10:, 1] = blend.NEW_MOVE_RAD + 0.1
    smooth = blend.Blend(2.0, lambda q: 0.2)
    gone = torch.full((1, smooth.ahead, 7), math.nan)
    for row in path:
        assert torch.equal(smooth(row[None], gone)[0], row)
    assert len(smooth._past[0]) == smooth.ahead


def _take_over(height, at=20, left=1, sigma=1.5):
    """A chunk at an even speed, and at row ``at`` another one that goes on as fast, but 0.1 rad aside
    and with the wrist 2 rad round. The chunk before it has ``left`` rows then, as the pi0.5 server's.
    ``height`` is that of every row, or a function of it. The rows as served and as sent."""
    old, new = _ramp(at + left), _ramp(60)
    new[:, 0] = 0.3 + 0.01 * torch.arange(60)
    new[:, 5], new[:, 6] = 2.0, 1.0
    served, sent = [], []
    smooth = blend.Blend(sigma, height if callable(height) else lambda q: height)
    for t in range(at + 30):
        rest = old[t:] if t < at else new[t - at :]
        ahead = torch.full((1, smooth.ahead, 7), math.nan)
        ahead[0, : len(rest) - 1] = rest[1 : 1 + smooth.ahead]
        served.append(rest[0])
        sent.append(smooth(rest[:1], ahead)[0])
    return torch.stack(served), torch.stack(sent)


@pytest.mark.parametrize("left", [0, 1, 13])
def test_a_new_chunk_takes_over_without_a_jump_but_for_the_jaw(left):
    served, sent = _take_over(0.2, left=left)
    jump, step = (float(rows[19:21].diff(dim=0)[:, :6].abs().max()) for rows in (served, sent))
    assert jump > 1.9 and step < 0.1 * jump  # the smoothing sees the fade ahead
    # The fade's steepest row: 1.875 / 9 of the jump.
    assert float(sent[:, 5].diff().abs().max()) < 1.1 * 1.875 * 2.0 / (blend.FADE_ROWS + 1)
    speed = sent[1:, 0].diff()
    assert float(speed[12:].min()) > 0.008  # the arm never slows down for it
    assert torch.allclose(sent[:16], served[:16], atol=1e-6)
    after = 20 + blend.FADE_ROWS + blend.reach(1.5)
    assert torch.allclose(sent[after:], served[after:], atol=1e-6)
    assert torch.equal(sent[:, 6], served[:, 6])


def test_a_new_chunk_near_the_desk_goes_out_as_served():
    served, sent = _take_over(blend.BLEND_LOW)
    assert torch.equal(sent, served)


def test_a_fade_goes_on_under_the_height_where_none_starts():
    height = iter([0.2] * 23)  # one a call, one more at the take-over: from row 22 on it is low
    _, sent = _take_over(lambda q: next(height, 0.02))
    assert float(sent[:, 5].diff().abs().max()) < 1.1 * 1.875 * 2.0 / (blend.FADE_ROWS + 1)
    assert float(sent[20 + blend.FADE_ROWS, 5]) == 2.0


class _AheadPolicy(_RowPolicy):
    """Serves the arm's own place, and rows ahead a little off it."""

    def step(self, state, wrist, overhead, context=None, anchor=None, ahead=0):
        action = super().step(state, wrist, overhead, context=context)
        self.asked = ahead
        self.ahead = np.repeat(action[:, None], ahead, axis=1) + np.float32(0.01)
        return action


def test_the_rollout_asks_for_the_rows_ahead_and_records_the_blend(monkeypatch):
    seen, rule = [], blend.Blend.__call__

    def spy(self, action, ahead):
        seen.append((self.sigma, tuple(ahead.shape)))
        return rule(self, action, ahead)

    monkeypatch.setattr(blend.Blend, "__call__", spy)
    monkeypatch.setattr(loop, "CYCLE_STEP_BUDGET", 10)
    env, rig = _scene()
    _place(env, SPREAD)
    policy = _AheadPolicy()
    payload = _rollout(env, rig, policy, blend=3.0)
    env.close()
    assert set(seen) == {(3.0, (env.num_envs, blend.reach(3.0), 7))}
    assert payload["inference"]["loop"]["blend"] == 3.0


@pytest.mark.parametrize("sigma", [-1.0, math.nan, math.inf])
def test_a_sigma_off_its_range_is_refused(sigma, capsys):
    env, rig = _scene()
    with pytest.raises(EvalFailure) as err:
        _rollout(env, rig, _RowPolicy(), blend=sigma)
    env.close()
    assert err.value.reason == "blend"
    with pytest.raises(SystemExit):
        load_script("mj_eval_heap").main(["--heap_k", "3", f"--blend={sigma}"])
    assert "--blend is a sigma" in capsys.readouterr().out


def test_the_supervisor_keeps_reads_with_another_blend_apart():
    assert ge.loop_switches(["--blend", "3"])["blend"] == 3.0
    assert ge.loop_switches([])["blend"] == 0.0
