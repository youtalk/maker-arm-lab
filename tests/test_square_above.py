"""``square_above``: the height over the target from which ``square_wrist`` turns the wrist."""

import json

import pytest

from helpers import load_script
from maker_arm_lab.core import loop
from maker_arm_lab.core.eval_loop import EvalFailure
from test_heap_loop import SPREAD, _env_and_rig, _HoldPolicy, _rollout, _square_pose, _square_row
from test_mj_heap_oracle import _place
from test_ms7f_stack import _gate_argv, ge
from test_run_gate_eval import _heap_payload


class _RowPolicy(_HoldPolicy):
    """Holds the arm still and takes the served target row."""

    def __init__(self):
        super().__init__()
        self.context_dim, self.gripper = 16, "continuous"

    def step(self, state, wrist, overhead, context=None, anchor=None):
        return super().step(state, wrist, overhead)


def _scene():
    return _env_and_rig(context="camera_box_target", gripper_mode="continuous")


def test_the_wrist_turns_from_the_given_height_on():
    ik, q = _square_pose()
    roll, lim, row = float(q[5]), (-2.7, 2.7), _square_row(0.5)
    top = row[2] + row[6]
    for above in (loop.SQUARE_ABOVE, 0.080):
        inside, outside = (0.2, 0.0, top + above - 0.001), (0.2, 0.0, top + above)
        assert loop.squared_roll(ik, q, row, inside, roll, lim, above=above) == pytest.approx(
            roll + loop.SQUARE_MAX_STEP
        )
        assert loop.squared_roll(ik, q, row, outside, roll, lim, above=above) == roll


@pytest.mark.parametrize(
    "switches",
    [
        {"square_above": 0.080},
        {"square_above": 0.0, "square_wrist": True},
        {"square_above": float("nan"), "square_wrist": True},
    ],
)
def test_a_height_without_the_rule_or_off_its_range_is_refused(switches):
    env, rig = _scene()
    with pytest.raises(EvalFailure) as err:
        _rollout(env, rig, _RowPolicy(), **switches)
    env.close()
    assert err.value.reason == "square_above"


def test_the_rollout_hands_the_height_to_the_rule_and_records_it_off_its_default(monkeypatch):
    seen, rule = [], loop.squared_roll

    def spy(*args, **kwargs):
        seen.append(kwargs["above"])
        return rule(*args, **kwargs)

    monkeypatch.setattr(loop, "squared_roll", spy)
    monkeypatch.setattr(loop, "CYCLE_STEP_BUDGET", 10)
    for switches in ({}, {"square_above": 0.080}):
        env, rig = _scene()
        _place(env, SPREAD)
        payload = _rollout(env, rig, _RowPolicy(), square_wrist=True, **switches)
        env.close()
        assert set(seen) == {switches.get("square_above", loop.SQUARE_ABOVE)}
        block = payload["inference"]["loop"]
        assert ("square_above" in block) == bool(switches)
        seen.clear()


def test_the_client_and_the_supervisor_know_the_height(tmp_path, capsys):
    for flags in (["0.08"], ["0", "--square_wrist"], ["nan", "--square_wrist"]):
        with pytest.raises(SystemExit):
            load_script("mj_eval_heap").main(["--heap_k", "3", "--square_above", *flags])
        assert "--square_above is a height" in capsys.readouterr().out
    assert ge.LOOP_MARGINS["square_above"] == loop.SQUARE_ABOVE
    draw = ge.make_eval_draws(1, 1)[0]
    argv = _gate_argv(tmp_path) + ["--gripper", "continuous"]
    plain = ge._build_cfg(ge._parse_args([*argv, "--client_flags=--square_wrist"]))
    cfg = ge._build_cfg(
        ge._parse_args([*argv, "--client_flags=--square_wrist --square_above 0.08"])
    )
    command = ge._eval_command(cfg, draw)
    assert command[command.index("--square_above") + 1] == "0.08"
    recorded = ge.loop_switches(plain.client_flags)
    del recorded["square_above"]  # the client records it only off its default

    def hit(gate, block):
        inference = {"n_action_steps": 50, "temporal_ensemble_coeff": None, "loop": block}
        payload = _heap_payload(draw, desk_boxes=4, gripper="continuous", inference=inference)
        (tmp_path / "eval_000.json").write_text(json.dumps(payload))
        return ge._cached_payload(gate, draw) is not None

    assert hit(plain, recorded) and not hit(cfg, recorded)
    high = recorded | {"square_above": 0.08}
    assert hit(cfg, high) and not hit(plain, high)
