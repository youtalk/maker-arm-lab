"""``level_desk``: a policy that knows a level desk serves an arm whose desk lies lower."""

import numpy as np
import pytest
import torch

from helpers import load_script
from maker_arm_lab.core import loop
from maker_arm_lab.core.eval_loop import EvalFailure
from maker_arm_lab.core.global_ik import GlobalIK
from maker_arm_lab.core.stowed import per_brick_stowed
from maker_arm_lab.mj.stress import Stress
from maker_arm_lab.robots.frames import ARM_JOINT_NAMES, HOME_JOINT_POS
from test_heap_loop import SPREAD, _env_and_rig, _HoldPolicy, _rollout
from test_mj_heap_oracle import _place, _step

ge = load_script("run_gate_eval")
DROP = 0.044
HOME = [HOME_JOINT_POS[n] for n in ARM_JOINT_NAMES]


def _tool_z(ik, joints) -> float:
    return float(loop.commanded_pick(ik, torch.as_tensor(joints)[0, :6])[2])


def test_the_lift_waits_at_home_and_grows_to_the_drop_where_the_arm_can_follow():
    ik = GlobalIK()
    level = loop.LevelDesk(ik, DROP, 1)
    home = torch.tensor([[*HOME, 0.5]])
    for _ in range(40):
        level.state(home)
    assert 0.0 < level.lift[0] < DROP and level.unsolved == 0  # the wrist pitch meets its stop
    down = loop.snapped_arm(ik, home[0, :6], (-0.05, 0.0, -0.1))
    low, seen = torch.tensor([[*down.tolist(), 0.5]]), []
    for _ in range(30):
        seen.append(level.state(low))
    assert level.lift[0] == DROP and level.unsolved == 0
    assert _tool_z(ik, seen[-1]) - _tool_z(ik, low) == pytest.approx(DROP, abs=1e-5)
    assert float((seen[-1] - seen[-2]).abs().max()) < 0.05  # it grows, it does not jump
    assert torch.allclose(level.command(seen[-1]), low, atol=1e-5)  # the jaw column passes


def test_the_targets_of_a_level_desk_stow_the_same_parts_on_a_lower_one():
    env, rig = _env_and_rig()
    _place(env, SPREAD)
    actions = []
    for _ in range(9000):
        action, out = _step(rig)
        actions.append(action.clone())
        if bool(out["dones"][0]) or bool(out["abandoned"][0]):
            break
    env.close()
    env, rig = _env_and_rig(stress=Stress(desk_drop=DROP))
    _place(env, SPREAD)
    level, stowed = loop.LevelDesk(rig.ik, DROP, 1), 0
    for action in actions:
        level.state(env.scene["robot"].data.joint_pos.float())
        env.step(level.command(action))
        stowed = max(stowed, int(per_brick_stowed(env)[0].sum()))
    env.close()
    assert stowed >= 2 and level.unsolved == 0  # the last part falls on the reset's step


def test_the_loop_serves_the_policy_its_own_desk(monkeypatch):
    class Reader(_HoldPolicy):
        def __init__(self):
            super().__init__()
            self.context_dim, self.seen = 16, []

        def step(self, state, wrist, overhead, context=None, anchor=None):
            joints = env.scene["robot"].data.joint_pos.clone()
            self.seen.append((state.copy(), joints, context[0].copy()))
            return super().step(state, wrist, overhead)

    monkeypatch.setattr(loop, "CYCLE_STEP_BUDGET", 10)
    env, rig = _env_and_rig(context="camera_box_target", stress=Stress(desk_drop=DROP))
    _place(env, SPREAD)
    policy = Reader()
    payload = _rollout(env, rig, policy, level_desk=DROP)
    part = float(env.scene["brick_0"].data.root_pos_w[0, 2])
    env.close()
    (first, joints, row), (last, end, _) = policy.seen[0], policy.seen[9]
    assert row[11] == pytest.approx(part, abs=1e-3)
    lifts = [_tool_z(rig.ik, s) - _tool_z(rig.ik, q) for s, q in ((first, joints), (last, end))]
    assert 0.0 < lifts[0] <= loop.LEVEL_DESK_STEP + 1e-5 and lifts[1] > lifts[0]
    # The policy holds what it reads, so the arm stays where it is.
    assert float((end[:, :6] - joints[:, :6]).abs().max()) < 0.02
    assert payload["inference"]["loop"]["level_desk"] == DROP
    assert payload["level_desk_unsolved"] == 0


@pytest.mark.parametrize(
    "drop, policy", [(DROP, None), (-0.01, _HoldPolicy()), (np.nan, _HoldPolicy())]
)
def test_a_drop_without_a_policy_or_off_its_range_is_refused(drop, policy):
    env, rig = _env_and_rig()
    with pytest.raises(EvalFailure) as err:
        _rollout(env, rig, policy, level_desk=drop)
    env.close()
    assert err.value.reason == "level_desk"


def test_the_client_and_the_supervisor_know_the_drop(capsys):
    heap = ["--heap_k", "3", "--level_desk"]
    for flags in (["0.04", "--oracle_driver"], ["nan"]):
        with pytest.raises(SystemExit):
            load_script("mj_eval_heap").main(heap + flags)
        assert "--level_desk is a drop" in capsys.readouterr().out
    assert ge.loop_switches([])["level_desk"] == 0.0
    assert ge.loop_switches(["--level_desk", "0.04"])["level_desk"] == 0.04
