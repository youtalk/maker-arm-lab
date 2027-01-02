"""pi05_server.py (the shared pi0.5 server, MS7h design 7.3) with a fake model, CPU only."""

import importlib.util
import itertools
import json
import re
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import zmq

import pi05_server as ps
from derive_vla_dataset import derived_state
from policy_client import ServerPolicy

N = 50
RNG = np.random.default_rng(0)


class FakeModel:
    """chunk[r, t] = (state[r, 0], t, 0, ...): the lane marker and the time index."""

    def __init__(self, fail=False):
        self.calls, self.fail = [], fail

    def __call__(self, obs):
        self.calls.append(obs)
        if self.fail:
            raise RuntimeError("forward failed")
        chunk = np.zeros((len(obs["state"]), N, 7), np.float32)
        chunk[:, :, 0] = obs["state"][:, :1]
        chunk[:, :, 1] = np.arange(N)
        return chunk


def server(model=None, warp=1.0):
    inference = {"n_action_steps": N, "chunk_size": N, "num_inference_steps": 10}
    return ps.SharedServer(model or FakeModel(), "pi05:/ckpt", N, inference, "continuous", warp)


def step(marker, batch=1, context=True, replan=None, rng=RNG, prompt=None):
    state = rng.uniform(0, 1, (batch, 7)).astype(np.float32)
    state[:, 0] = marker
    arrays = {
        "state": state,
        "wrist": rng.integers(0, 255, (batch, 224, 224, 3), np.uint8),
        "overhead": rng.integers(0, 255, (batch, 224, 224, 3), np.uint8),
    }
    if context:
        ctx = rng.normal(size=(batch, 16)).astype(np.float32)
        ctx[:, 3] = np.pi - 0.01  # the overhead camera's roll sits near +-pi
        arrays["context"] = ctx
    if replan is not None:
        arrays["replan"] = np.asarray(replan, dtype=bool)
    if prompt is not None:
        arrays["prompt"] = np.asarray(prompt, dtype=np.int16)
    return {"type": "step", "batch": batch}, arrays


def test_the_state_is_23_wide_with_the_roll_wrapped():
    model = FakeModel()
    header, arrays = step(0.5)
    replies, _ = server(model).process([(b"a", header, arrays)])
    assert replies[0][1]["type"] == "action"
    sent = model.calls[0]
    np.testing.assert_array_equal(sent["state"], derived_state(arrays["state"], arrays["context"]))
    assert sent["state"].shape == (1, 23)
    assert abs(sent["state"][0, 10] - (-0.01)) < 1e-6  # wrap(roll - pi)
    np.testing.assert_array_equal(sent["overhead"], arrays["overhead"])


def test_a_reply_carries_the_time_of_the_forward_it_waited_for():
    """The real client reads it to tell a forward from a queue pop."""
    model, s = FakeModel(), server()

    def slow(obs):
        time.sleep(0.02)
        return model(obs)

    s._predict = slow
    times = [s.process([(b"a", *step(0.1))])[0][0][1]["policy_ms"] for _ in range(2)]
    assert times[0] >= 20.0 and times[1] == 0.0


def test_a_reply_says_how_many_calls_old_its_rows_observation_is():
    """The real client turns it into the picture's age at the arm."""
    model, s = FakeModel(), server()
    s._predict = model
    ages = [s.process([(b"a", *step(0.1))])[0][0][1]["obs_calls"] for _ in range(3)]
    assert ages == [[0], [1], [2]]


def test_lanes_with_empty_queues_share_one_forward_and_full_ones_wait_for_none():
    model, s = FakeModel(), server()
    s._predict = model
    replies, _ = s.process([(b"a", *step(0.1)), (b"b", *step(0.2))])
    assert s.forward_sizes == [2]
    assert [r[2]["action"][0, 0] for r in replies] == pytest.approx([0.1, 0.2])
    s.process([(b"a", *step(0.1)), (b"b", *step(0.2))])
    assert s.forward_sizes == [2]  # both queues still hold actions


def test_each_lane_plays_its_warped_chunk_then_refills():
    s = server(warp=1.5)
    times = [s.process([(b"a", *step(0.3))])[0][0][2]["action"][0, 1] for _ in range(34)]
    assert times[:3] == pytest.approx([0.0, 1.5, 3.0])
    assert len(s.forward_sizes) == 2 and times[33] == 0.0  # 50 actions at 1.5 play 33 steps


def test_replan_refills_only_the_flagged_row():
    s = server()
    s.process([(b"a", *step(0.4, batch=2))])
    reply = s.process([(b"a", *step(0.4, batch=2, replan=[False, True]))])[0][0]
    assert s.forward_sizes == [2, 1]
    assert reply[2]["action"][:, 1].tolist() == [1.0, 0.0]


def test_the_task_of_a_row_is_run_a_s_serving_prompt_of_its_id():
    from train_pi05 import TASK

    assert ps.tasks(None, 2) == [TASK] * 2
    assert ps.tasks(np.array([0, 3], np.int16), 2) == [
        f"{TASK}. reach the marked part. Advantage: positive",
        f"{TASK}. release it. Advantage: positive",
    ]
    assert ps.tasks(np.array([-1, 2], np.int16), 2)[0] == TASK  # a lane without the key


def test_the_prompt_ids_reach_the_forward_only_at_a_refill():
    model = FakeModel()
    s = server(model)
    s.process([(b"a", *step(0.4, batch=2, prompt=[0, 1]))])
    assert (
        model.calls[0]["prompt"].tolist() == [0, 1] and model.calls[0]["prompt"].dtype == np.int16
    )
    s.process([(b"a", *step(0.4, batch=2, prompt=[1, 2]))])  # a new id: no forward
    assert s.forward_sizes == [2]
    reply = s.process([(b"a", *step(0.4, batch=2, replan=[False, True], prompt=[1, 3]))])[0][0]
    assert s.forward_sizes == [2, 1] and model.calls[1]["prompt"].tolist() == [3]
    assert reply[2]["action"][:, 1].tolist() == [2.0, 0.0]  # row 0 plays on, row 1 refilled
    s.process([(b"b", *step(0.2)), (b"c", *step(0.3, prompt=[2]))])  # a lane without the key
    assert model.calls[2]["prompt"].tolist() == [-1, 2]
    s.process([(b"d", *step(0.1))])
    assert "prompt" not in model.calls[3]  # no lane sends it: the obs of before


def test_a_latched_chunk_plays_on_across_an_id_change_and_a_bad_id_is_refused():
    inference = {"n_action_steps": N, "chunk_size": N, "num_inference_steps": 10}
    s = ps.SharedServer(LatchModel(), "pi05:/ckpt", N, inference, "continuous", 1.5, None, 10)
    header, arrays = step(0.5, prompt=[1])
    arrays["state"][:, 6], arrays["context"][:, 14] = 1.0, 0.02  # open jaws, a 2 cm target
    served = []
    for t in range(33):
        arrays["prompt"][:] = 1 if t < 8 else 2  # grasp, then carry in the middle of the chunk
        served.append(s.process([(b"a", header, arrays)])[0][0][2]["action"][0])
    state = derived_state(arrays["state"], arrays["context"])
    latched = ps.latch_jaw(LatchModel()({"state": state}), state, 10)[0]
    np.testing.assert_array_equal(np.stack(served), ps.warp_chunk(latched, 1.5)[0])
    assert s.forward_sizes == [1]
    for bad in ([4], [-1]):
        replies, _ = s.process([(b"a", *step(0.5, prompt=bad))])
        assert replies[0][1]["error"] == "bad_obs" and "prompt ids" in replies[0][1]["message"]


def test_reset_clears_only_its_lane():
    s = server()
    s.process([(b"a", *step(0.1)), (b"b", *step(0.2))])
    replies, _ = s.process([(b"a", {"type": "reset"}, {})])
    assert replies[0][1]["type"] == "reset_ack"
    s.process([(b"a", *step(0.1)), (b"b", *step(0.2))])
    assert s.forward_sizes == [2, 1]


def test_a_bad_request_fails_alone_and_a_failed_forward_reaches_its_lanes():
    model = FakeModel()
    s = server(model)
    replies, _ = s.process([(b"a", *step(0.1, context=False)), (b"b", *step(0.2))])
    assert replies[0][1]["error"] == "bad_obs" and "context width 0" in replies[0][1]["message"]
    assert replies[1][1]["type"] == "action"
    model.fail = True
    replies, keep = s.process([(b"c", *step(0.3))])
    assert replies[0][1]["error"] == "exception" and keep


def still_step(moves, jaws):
    """A 4-row step whose model chunk moves row r's arm moves[r] rad off its state, jaw state
    jaws[r]; the move rides in context column 0 (derived state column 7)."""
    header, arrays = step(0.5, batch=len(moves))
    arrays["state"][:, 6] = jaws
    arrays["context"][:, 0] = moves
    return header, arrays


class StillModel:
    """The first forward holds each row moves[r] off its joints (jaw command 0.05 m, far from
    the jaw state); a resample (``scale`` given) returns 100 + scale everywhere."""

    def __init__(self):
        self.calls = []

    def __call__(self, obs, *scale):
        self.calls.append((obs, *scale))
        if scale:
            return np.full((len(obs["state"]), N, 7), 100 + scale[0], np.float32)
        chunk = np.zeros((len(obs["state"]), N, 7), np.float32)
        chunk[:, :, :6] = obs["state"][:, None, :6] + obs["state"][:, None, 7:8]
        chunk[:, :, 6] = 0.05
        return chunk


def test_the_still_rows_alone_are_resampled_in_one_forward_at_their_noise_scale(capsys):
    model = StillModel()
    inference = {"n_action_steps": N, "chunk_size": N, "num_inference_steps": 10}
    s = ps.SharedServer(model, "pi05:/ckpt", N, inference, "continuous", 1.0, (0.5, 0.15, 0.9))
    # moving and open, still and open, still and closed (a close), still and open
    header, arrays = still_step([0.3, 0.1, 0.1, -0.1], [1.0, 0.95, 0.5, 0.9])
    action = s.process([(b"a", header, arrays)])[0][0][2]["action"]
    (first,), (resample, scale) = model.calls
    assert scale == 0.5 and len(first["state"]) == 4
    for key in first:  # one forward over rows 1 and 3 only
        np.testing.assert_array_equal(resample[key], first[key][[1, 3]])
    assert (action[[1, 3]] == 100.5).all()
    np.testing.assert_allclose(action[[0, 2], :6], arrays["state"][[0, 2], :6] + [[0.3], [0.1]])
    assert re.fullmatch(
        r"FORWARD t=\d+\.\d{3} rows=4 ms=\d+\.\d still=2", capsys.readouterr().out.strip()
    )
    assert s.ready(0)["inference"] == {
        **inference,
        "action_warp": 1.0,
        "still_noise_scale": 0.5,
        "still_rad": 0.15,
        "still_open": 0.9,
    }
    s.process([(b"b", *still_step([0.3, 0.3, 0.1, 0.2], [1.0, 1.0, 0.0, 1.0]))])
    assert len(model.calls) == 3  # no still row, no resample
    assert capsys.readouterr().out.strip().endswith(" still=0")


def test_the_still_rule_is_off_by_default(capsys):
    s = server()  # FakeModel takes the obs alone, so a resample would fail the forward
    replies, _ = s.process([(b"a", *still_step([0.0], [1.0]))])
    assert replies[0][1]["type"] == "action"
    assert re.fullmatch(r"FORWARD t=\d+\.\d{3} rows=1 ms=\d+\.\d", capsys.readouterr().out.strip())
    assert not [k for k in s.ready(0)["inference"] if k.startswith("still")]


def test_a_retry_row_draws_its_arm_noise_at_the_retry_scale_in_a_forward_of_its_own(capsys):
    inference = {"n_action_steps": N, "chunk_size": N, "num_inference_steps": 10}
    still = (0.5, 0.15, 0.9)
    # moving, still, moving and flagged, still and flagged; every queue is empty
    header, arrays = still_step([0.3, 0.1, 0.3, 0.1], [1.0] * 4)
    flagged = arrays | {"retry": np.array([False, False, True, True])}
    for scale in (0.0, 1.0):
        model, off_model = StillModel(), StillModel()
        on = ps.SharedServer(
            model, "pi05:/ckpt", N, inference, "continuous", 1.0, still, retry_noise_scale=scale
        )
        off = ps.SharedServer(off_model, "pi05:/ckpt", N, inference, "continuous", 1.0, still)
        assert on.ready(0)["inference"]["retry_noise_scale"] == scale
        assert "retry_noise_scale" not in off.ready(0)["inference"]
        served = [s.process([(b"a", header, flagged)])[0][0][2]["action"] for s in (on, off)]
        (retried, *at), (rest, *none), (resample, *again) = model.calls
        full = off_model.calls[0][0]  # off: the old forward over all four rows
        assert (at, none, again) == ([scale], [], [0.5])
        for key in full:
            np.testing.assert_array_equal(retried[key], full[key][[2, 3]])
            np.testing.assert_array_equal(rest[key], full[key][[0, 1]])
        np.testing.assert_array_equal(resample["state"], full["state"][[1]])  # still, unflagged
        assert (served[0][[2, 3]] == 100 + scale).all() and (served[0][1] == 100.5).all()
        np.testing.assert_allclose(served[0][0, :6], arrays["state"][0, :6] + 0.3)
        assert [call[1:] for call in off_model.calls] == [(), (0.5,)]  # off: as before
        assert len(off_model.calls[1][0]["state"]) == 2 and (served[1][[1, 3]] == 100.5).all()
        assert (served[1][[0, 2]] < 100).all()
        logs = capsys.readouterr().out.strip().splitlines()
        assert [line.split(" ", 4)[4] for line in logs] == ["retry=2 still=1", "still=2"]
    # On, a step without the key or with every flag False is the old forward; every row flagged
    # runs no forward at the configured noise.
    for extra in ({}, {"retry": np.zeros(4, bool)}):
        model = StillModel()
        s = ps.SharedServer(model, "pi05:/ckpt", N, inference, "continuous", retry_noise_scale=1.0)
        s.process([(b"a", header, arrays | extra)])
        assert [call[1:] for call in model.calls] == [()] and len(model.calls[0][0]["state"]) == 4
        assert capsys.readouterr().out.strip().endswith(" retry=0")
    model = StillModel()
    s = ps.SharedServer(model, "pi05:/ckpt", N, inference, "continuous", retry_noise_scale=0.0)
    s.process([(b"a", header, arrays | {"retry": np.ones(4, bool)})])
    assert [(len(call[0]["state"]), *call[1:]) for call in model.calls] == [(4, 0.0)]
    assert capsys.readouterr().out.strip().endswith(" retry=4")


class TagModel:
    """chunk[r, t] = (state[r, 0], t, the retry noise scale or -1, 0, ...)."""

    def __call__(self, obs, *scale):
        chunk = np.zeros((len(obs["state"]), N, 7), np.float32)
        chunk[:, :, 0] = obs["state"][:, :1]
        chunk[:, :, 1] = np.arange(N)
        chunk[:, :, 2] = scale[0] if scale else -1.0
        return chunk


def test_the_pi05_server_follows_the_same_sequence():
    from policy_server import ActionQueues

    inference = {"n_action_steps": N, "chunk_size": N, "num_inference_steps": 10}
    s = ps.SharedServer(TagModel(), "pi05:/ckpt", N, inference, "continuous", 1.0, None, 0, 0.5, 3)
    assert s.ready(0)["inference"]["infer_delay"] == 3
    act = ActionQueues(TagModel(), N, delay=3)
    served, want = [], []
    for call in range(130):  # each call's state[:, 0] is the call index
        if call == 109:  # a reset drops the chunk forwarded at call 107
            assert s.process([(b"a", {"type": "reset"}, {})])[0][0][1]["type"] == "reset_ack"
            act.reset()
        flag = [call in (48, 60)]
        header, arrays = step(call, replan=flag)
        arrays["retry"] = np.array([call == 48])  # a retry forward obeys the same delay
        served.append(s.process([(b"a", header, arrays)])[0][0][2]["action"][0])
        want.append(act.step({"state": arrays["state"]}, np.array(flag))[0])
    np.testing.assert_array_equal(np.stack(served)[:, :2], np.stack(want)[:, :2])
    tags = [(int(a[0]), int(a[1])) for a in served]
    assert tags[47:52] == [(0, 47), (0, 48), (0, 49), (0, 49), (48, 3)]
    assert served[51][2] == 0.5 and served[50][2] == -1.0  # the retry chunk, 3 calls later
    assert tags[60:64] == [(48, 12), (48, 13), (48, 14), (60, 3)]
    assert tags[107:112] == [(60, 47), (60, 48), (109, 0), (109, 1), (109, 2)]  # no call-107 rows
    assert len(s.forward_sizes) == 6  # at calls 0, 47, 48, 60, 107 and 109
    ps.SharedServer(TagModel(), "pi05:/ckpt", N, inference, "continuous", 1.5, infer_delay=32)
    with pytest.raises(ValueError, match="infer_delay"):  # 50 actions at 1.5 play 33
        ps.SharedServer(TagModel(), "pi05:/ckpt", N, inference, "continuous", 1.5, infer_delay=33)


def test_hello_ack_and_shutdown():
    replies, keep = server(warp=1.5).process([(b"a", {"type": "hello", "protocol": 4}, {})])
    ack = replies[0][1]
    assert ack["policy_id"] == "pi05:/ckpt" and ack["context_dim"] == 16
    assert ack["inference"]["action_warp"] == 1.5 and ack["gripper"] == "continuous"
    replies, keep = server().process([(b"a", {"type": "shutdown"}, {})])
    assert replies[0][1]["type"] == "shutdown_ack" and not keep


def test_unchanged_clients_share_the_server_over_a_router_socket():
    s = server(warp=1.5)
    socket = zmq.Context.instance().socket(zmq.ROUTER)
    port = socket.bind_to_random_port("tcp://127.0.0.1")
    thread = threading.Thread(target=s.serve, args=(socket,), daemon=True)
    thread.start()
    results = {}

    def lane(marker):
        client = ServerPolicy(f"tcp://127.0.0.1:{port}", recv_timeout_ms=10_000)
        assert client.context_dim == 16 and client.policy_id == "pi05:/ckpt"
        actions = []
        for _ in range(40):
            _, arrays = step(marker)
            actions.append(
                client.step(
                    arrays["state"], arrays["wrist"], arrays["overhead"], context=arrays["context"]
                )
            )
        results[marker] = np.concatenate(actions)

    lanes = [threading.Thread(target=lane, args=(m,)) for m in (0.1, 0.2, 0.3)]
    for t in lanes:
        t.start()
    for t in lanes:
        t.join(timeout=30)
    for marker, actions in results.items():
        assert actions.shape == (40, 7)
        np.testing.assert_allclose(actions[:, 0], marker, rtol=1e-6)  # never another lane's
        assert actions[:3, 1].tolist() == [0.0, 1.5, 3.0]
    assert len(results) == 3 and sum(s.forward_sizes) == 6  # 40 steps = 2 forwards a lane
    stop = zmq.Context.instance().socket(zmq.REQ)
    stop.connect(f"tcp://127.0.0.1:{port}")
    stop.send_multipart(ps.encode_frames({"type": "shutdown"}))
    stop.recv_multipart()
    thread.join(timeout=10)
    assert not thread.is_alive()


def latch_state(fractions, widths):
    """A derived (n, 23) state with the jaw state's opening fraction and the target width."""
    state = np.zeros((len(fractions), 23), np.float32)
    state[:, 6], state[:, ps.TARGET_WIDTH] = fractions, widths
    return state


def jaw_chunk(*rows):
    """An (n, N, 7) chunk with the arm at its time index and each row's jaw commands."""
    chunk = np.zeros((len(rows), N, 7), np.float32)
    chunk[:, :, :6] = np.arange(N)[:, None]
    chunk[:, :, ps.JAW] = rows
    return chunk


def test_the_latch_holds_the_jaw_after_a_close_and_leaves_a_release_free():
    inside = [0.05] * 10 + [0.01] + [0.05] * 39  # a close at t = 10, then a re-open
    at_start = [0.01] + [0.08] * 49  # a close at t = 0 from an open jaw state
    release = [0.01] * 5 + [0.08] * 45  # from a closed jaw state: no close
    chunk = jaw_chunk(inside, at_start, release, inside)
    state = latch_state([1.0, 1.0, 0.1, 1.0], [0.02, 0.02, 0.02, 0.0])  # row 3: no target
    latched, changed = ps.latch_jaw(chunk, state, 5)
    assert changed == 2 and ps.JAW_FULL_GAP * 0.1 < 0.02
    np.testing.assert_array_equal(latched[:, :, :6], chunk[:, :, :6])  # the arm untouched
    assert latched[0, :, ps.JAW].tolist() == pytest.approx([0.05] * 10 + [0.01] * 6 + [0.05] * 34)
    assert latched[1, :, ps.JAW].tolist() == pytest.approx([0.01] * 6 + [0.08] * 44)
    np.testing.assert_array_equal(latched[2:], chunk[2:])
    assert ps.latch_jaw(chunk, state, 0)[1] == 0


def test_the_full_gap_is_twice_the_converter_travel():
    pytest.importorskip("h5py")
    from convert_to_lerobot import GRIPPER_TRAVEL

    assert ps.JAW_FULL_GAP == 2 * GRIPPER_TRAVEL


class LatchModel:
    """Every row closes at t = 10 and re-opens after it."""

    def __call__(self, obs):
        return jaw_chunk(*[[0.05] * 10 + [0.01] + [0.05] * 39] * len(obs["state"]))


def test_the_server_latches_each_chunk_before_the_warp(capsys):
    inference = {"n_action_steps": N, "chunk_size": N, "num_inference_steps": 10}
    s = ps.SharedServer(LatchModel(), "pi05:/ckpt", N, inference, "continuous", 1.5, None, 10)
    off = ps.SharedServer(LatchModel(), "pi05:/ckpt", N, inference, "continuous", 1.5)
    assert s.ready(0)["inference"]["jaw_latch"] == 10
    assert "jaw_latch" not in off.ready(0)["inference"]
    header, arrays = step(0.5)
    arrays["state"][:, 6], arrays["context"][:, 14] = 1.0, 0.02  # open jaws, a 2 cm target
    served = [s.process([(b"a", header, arrays)])[0][0][2]["action"][0] for _ in range(34)]
    unlatched = [off.process([(b"a", header, arrays)])[0][0][2]["action"][0] for _ in range(34)]
    state = derived_state(arrays["state"], arrays["context"])
    latched = ps.latch_jaw(LatchModel()({"state": state}), state, 10)[0]
    want = ps.warp_chunk(latched, 1.5)[0]
    np.testing.assert_array_equal(np.stack(served[:33]), want)
    np.testing.assert_array_equal(
        np.stack(unlatched[:33]), ps.warp_chunk(LatchModel()({"state": state}), 1.5)[0]
    )
    assert not np.array_equal(np.stack(unlatched[:33]), want)
    forward = capsys.readouterr().out.strip().splitlines()
    assert re.fullmatch(r"FORWARD t=\d+\.\d{3} rows=1 ms=\d+\.\d latched=1", forward[0])
    assert re.fullmatch(r"FORWARD t=\d+\.\d{3} rows=1 ms=\d+\.\d", forward[2])  # off: as before


class StandInPolicy:
    """PI05Policy's surface that load_pi05 uses; records what reaches predict_action_chunk."""

    config = SimpleNamespace(
        image_features={v: None for v in ps.IMAGE_KEYS.values()},
        robot_state_feature=SimpleNamespace(shape=(23,)),
        output_features={"action": SimpleNamespace(shape=(7,))},
        n_action_steps=N,
        chunk_size=N,
        max_action_dim=32,
        num_inference_steps=10,
    )

    def __init__(self):
        self.kwargs, self.tokenizers = [], []
        self.model = SimpleNamespace(
            sample_noise=lambda shape, device: torch.ones(shape),
            paligemma_with_expert=SimpleNamespace(precision=torch.bfloat16),
        )

    def to(self, device):
        return self

    def eval(self):
        return self

    def predict_action_chunk(self, batch, **kwargs):
        self.kwargs.append(kwargs)
        self.tasks = batch["task"]
        return torch.zeros(len(batch["task"]), N, 7)

    def init_rtc_processor(self):
        self.rtc_processor = self.config.rtc_config

    def requires_grad_(self, flag):
        self.grad = flag
        return self


@pytest.fixture
def stand_in(monkeypatch, tmp_path):
    """load_pi05 on a checkpoint dir with its marker and tokenizer step, lerobot and
    transformers replaced, so the sampling path runs on the CPU in this venv."""
    policy = StandInPolicy()
    modules = {
        "lerobot.policies.pi05.modeling_pi05": SimpleNamespace(
            PI05Policy=SimpleNamespace(from_pretrained=lambda path: policy)
        ),
        "lerobot.policies.factory": SimpleNamespace(
            make_pre_post_processors=lambda **kw: (lambda b: b, lambda c: c)
        ),
        "transformers": SimpleNamespace(
            GemmaTokenizer=SimpleNamespace(from_pretrained=policy.tokenizers.append)
        ),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    (tmp_path / "action_space.json").write_text(
        json.dumps({"action_space": "absolute", "gripper": "continuous"})
    )
    steps = [{"registry_name": ps.TOKENIZER, "config": {"tokenizer_name": "paligemma"}}]
    (tmp_path / "policy_preprocessor.json").write_text(json.dumps({"steps": steps}))
    return policy, str(tmp_path)


def forward(predict_chunk, rows=2):
    _, arrays = step(0.5, batch=rows)
    obs = {"state": derived_state(arrays["state"], arrays["context"])}
    return predict_chunk({**obs, "wrist": arrays["wrist"], "overhead": arrays["overhead"]})


def test_the_default_sampling_passes_nothing_to_the_model(stand_in):
    policy, ckpt = stand_in
    for num_steps in (None, 10):  # the checkpoint's own steps, named or not
        predict_chunk, n, inference, gripper, sampling = ps.load_pi05(ckpt, "cpu", num_steps)
        assert forward(predict_chunk).shape == (2, N, 7)
        assert policy.kwargs.pop() == {} and sampling == ""
        assert (n, gripper) == (N, "continuous")
        assert inference == {  # the block every pi05 read recorded before the switches
            "n_action_steps": N,
            "temporal_ensemble_coeff": None,
            "chunk_size": N,
            "num_inference_steps": 10,
        }


def test_the_vision_tower_serves_in_float32_as_in_the_earlier_reads(stand_in):
    policy, ckpt = stand_in
    ps.load_pi05(ckpt, "cpu")
    assert policy.model.paligemma_with_expert.precision == torch.float32
    pytest.importorskip("lerobot")
    root = importlib.util.find_spec("lerobot").submodule_search_locations[0]
    source = Path(root, "policies/pi05/modeling_pi05.py").read_text()  # read, not imported: 9 s
    assert source.count("self.precision") == 2  # set once, read by _vision_autocast alone
    assert "return not self.training and self.precision == torch.bfloat16" in source


def test_the_vision_tower_keeps_lerobots_autocast_only_when_asked(stand_in):
    policy, ckpt = stand_in
    _, _, inference, _, sampling = ps.load_pi05(ckpt, "cpu", 5, vision_autocast=True)
    assert policy.model.paligemma_with_expert.precision == torch.bfloat16
    assert sampling == "+steps5+visbf16" and inference["vision_autocast"] is True
    assert inference["num_inference_steps"] == 5


def test_the_tokenizer_comes_from_the_checkpoint_if_it_holds_one(stand_in):
    policy, ckpt = stand_in
    ps.load_pi05(ckpt, "cpu")  # a save of LeRobot 0.6: the name, read from the cache
    path = Path(ckpt, "policy_preprocessor.json")
    path.write_text(path.read_text().replace('"paligemma"', '"tokenizer"'))
    Path(ckpt, "tokenizer").mkdir()  # a save of 0.7
    ps.load_pi05(ckpt, "cpu")
    assert policy.tokenizers == ["paligemma", str(Path(ckpt, "tokenizer"))]


def test_the_model_reads_each_row_s_task_from_its_id(stand_in):
    policy, ckpt = stand_in
    predict_chunk, *_ = ps.load_pi05(ckpt, "cpu")
    _, arrays = step(0.5, batch=2)
    obs = {"state": derived_state(arrays["state"], arrays["context"])}
    obs |= {"wrist": arrays["wrist"], "overhead": arrays["overhead"]}
    predict_chunk(obs)
    assert policy.tasks == [ps.TASK] * 2
    predict_chunk({**obs, "prompt": np.array([2, 0], np.int16)})
    assert policy.tasks == ps.tasks(np.array([2, 0]), 2) and "carry it" in policy.tasks[0]


def test_the_sampling_switches_reach_sample_actions_and_name_the_policy(stand_in):
    policy, ckpt = stand_in
    predict_chunk, _, inference, _, sampling = ps.load_pi05(ckpt, "cpu", 50, 0.0)
    forward(predict_chunk, rows=3)
    sent = policy.kwargs.pop()
    assert sent.keys() == {"num_steps", "noise"} and sent["num_steps"] == 50
    assert sent["noise"].shape == (3, N, 32) and not sent["noise"].any()  # zero noise
    assert (inference["num_inference_steps"], inference["noise_scale"]) == (50, 0.0)
    assert sampling == "+steps50+noise0.0"
    predict_chunk, _, inference, _, sampling = ps.load_pi05(ckpt, "cpu", None, 0.5)
    forward(predict_chunk)
    noise = policy.kwargs.pop()["noise"]
    assert noise.dtype == torch.float32 and torch.equal(noise, torch.full((2, N, 32), 0.5))
    assert sampling == "+noise0.5" and inference["num_inference_steps"] == 10
    # A still row's resample: its own scale, and at 1.0 sample_actions' own draw.
    predict_chunk, *_ = ps.load_pi05(ckpt, "cpu", None, 0.0)
    _, arrays = step(0.5, batch=2)
    obs = {"state": derived_state(arrays["state"], arrays["context"])}
    obs |= {"wrist": arrays["wrist"], "overhead": arrays["overhead"]}
    predict_chunk(obs, 0.7)
    assert torch.equal(policy.kwargs.pop()["noise"], torch.full((2, N, 32), 0.7))
    predict_chunk(obs, 1.0)
    assert policy.kwargs.pop() == {}


def test_the_jaw_noise_scale_scales_only_the_jaw_column(stand_in):
    policy, ckpt = stand_in
    predict_chunk, _, inference, _, sampling = ps.load_pi05(ckpt, "cpu", None, 1.0, 1.0)
    forward(predict_chunk)
    assert policy.kwargs.pop() == {} and sampling == "" and "jaw_noise_scale" not in inference
    predict_chunk, _, inference, _, sampling = ps.load_pi05(ckpt, "cpu", None, 0.5, 0.25)
    assert sampling == "+noise0.5+jawnoise0.25" and inference["jaw_noise_scale"] == 0.25
    _, arrays = step(0.5, batch=2)
    obs = {"state": derived_state(arrays["state"], arrays["context"])}
    obs |= {"wrist": arrays["wrist"], "overhead": arrays["overhead"]}
    for scale in (None, 0.7, 1.0):  # the forward's own scale, then two still resamples
        predict_chunk(obs) if scale is None else predict_chunk(obs, scale)
        want = torch.full((2, N, 32), 0.5 if scale is None else scale)
        want[..., ps.JAW] *= 0.25
        assert torch.equal(policy.kwargs.pop()["noise"], want)


def test_the_absolute_jaw_noise_keeps_its_std_at_every_scale(stand_in):
    policy, ckpt = stand_in
    generator, draws = torch.Generator().manual_seed(0), []

    def sample_noise(shape, device):
        draws.append(torch.randn(shape, generator=generator))
        return draws[-1]

    policy.model.sample_noise = sample_noise
    predict_chunk, _, inference, _, sampling = ps.load_pi05(ckpt, "cpu", None, 0.0, 1.0, False, 1.0)
    assert sampling == "+noise0.0+jawabs1.0" and inference["jaw_noise_abs"] == 1.0
    _, arrays = step(0.5, batch=2)
    obs = {"state": derived_state(arrays["state"], arrays["context"])}
    obs |= {"wrist": arrays["wrist"], "overhead": arrays["overhead"]}
    arm = torch.ones(32, dtype=torch.bool)
    arm[ps.JAW] = False
    for scale in (None, 1.0):  # the forward's zero noise, then a still resample at 1.0
        predict_chunk(obs) if scale is None else predict_chunk(obs, scale)
        sent = policy.kwargs.pop()["noise"]  # the explicit noise, even at scale 1.0
        assert torch.equal(sent[..., arm], (scale or 0.0) * draws[-1][..., arm])
        assert torch.equal(sent[..., ps.JAW], draws[-1][..., ps.JAW]) and sent[..., ps.JAW].any()
    predict_chunk, *_, sampling = ps.load_pi05(ckpt, "cpu", None, 1.0, 1.0, False, 0.5)
    predict_chunk(obs)
    sent = policy.kwargs.pop()["noise"]
    assert sampling == "+jawabs0.5" and torch.equal(sent[..., ps.JAW], 0.5 * draws[-1][..., ps.JAW])


def test_the_shared_jaw_draw_holds_one_value_a_row_over_the_chunk(stand_in):
    policy, ckpt = stand_in
    generator, draws = torch.Generator().manual_seed(0), []

    def sample_noise(shape, device):
        draws.append(torch.randn(shape, generator=generator))
        return draws[-1]

    policy.model.sample_noise = sample_noise
    predict_chunk, _, inference, _, sampling = ps.load_pi05(ckpt, "cpu", None, 1.0, 1.0, True)
    forward(predict_chunk)
    assert "noise" in policy.kwargs.pop() and sampling == "+jawshared"
    assert inference["jaw_noise_shared"] is True and "jaw_noise_scale" not in inference
    predict_chunk, *_, sampling = ps.load_pi05(ckpt, "cpu", None, 0.5, 0.25, True)
    assert sampling == "+noise0.5+jawnoise0.25+jawshared"
    _, arrays = step(0.5, batch=3)
    obs = {"state": derived_state(arrays["state"], arrays["context"])}
    obs |= {"wrist": arrays["wrist"], "overhead": arrays["overhead"]}
    for scale in (None, 0.7, 1.0):  # the forward's own scale, then two still resamples
        predict_chunk(obs) if scale is None else predict_chunk(obs, scale)
        s = 0.5 if scale is None else scale
        sent, (full, jaw) = policy.kwargs.pop()["noise"], draws[-2:]
        arm = torch.ones(32, dtype=torch.bool)
        arm[ps.JAW] = False
        assert torch.equal(sent[..., arm], s * full[..., arm])  # the arm's own draw
        assert jaw.shape == (3, 1) and torch.equal(sent[..., ps.JAW], (s * jaw * 0.25).expand(3, N))
        assert len(set(sent[:, 0, ps.JAW].tolist())) == 3  # one value a row, not one a chunk


def test_the_jaw_is_the_last_of_seven_actions(stand_in, monkeypatch):
    policy, ckpt = stand_in
    assert ps.JAW == 6
    monkeypatch.setitem(policy.config.output_features, "action", SimpleNamespace(shape=(8,)))
    with pytest.raises(ValueError, match=r"an action of \(8,\)"):
        ps.load_pi05(ckpt, "cpu")


STILL_ON = ["--still_noise_scale", "0.7", "--still_rad", "0.1", "--still_open", "0.8"]


@pytest.mark.parametrize(
    "still, tail, block",
    [
        ([], "", {}),
        (["--still_rad", "0.1"], "", {}),  # E alone: the rule stays off
        (["--still_noise_scale", "1"], "+still1.0r0.15o0.9", [1.0, 0.15, 0.9]),
        (STILL_ON, "+still0.7r0.1o0.8", [0.7, 0.1, 0.8]),
        (["--jaw_noise_scale", "0", *STILL_ON], "+jawnoise0.0+still0.7r0.1o0.8", [0.7, 0.1, 0.8]),
        (
            ["--jaw_noise_scale", "0", "--jaw_noise_shared", *STILL_ON],
            "+jawnoise0.0+jawshared+still0.7r0.1o0.8",
            [0.7, 0.1, 0.8],
        ),
        (["--jaw_latch", "10", *STILL_ON], "+still0.7r0.1o0.8+latch10", [0.7, 0.1, 0.8]),
        (["--jaw_latch", "0"], "", {}),
        (["--jaw_noise_abs", "1", *STILL_ON], "+jawabs1.0+still0.7r0.1o0.8", [0.7, 0.1, 0.8]),
        (["--retry_noise_scale", "1"], "+retry1.0", {}),
        (
            ["--jaw_noise_abs", "1", "--retry_noise_scale", "1", *STILL_ON, "--jaw_latch", "10"],
            "+jawabs1.0+retry1.0+still0.7r0.1o0.8+latch10",
            [0.7, 0.1, 0.8],
        ),
        (["--infer_delay", "0"], "", {}),
        (["--jaw_latch", "10", "--infer_delay", "6"], "+latch10+delay6", {}),
        (["--infer_delay", "6", "--infer_delay_jitter", "3"], "+delay6+jitter3", {}),
        (["--infer_delay", "6", "--eager"], "+delay6+eager", {}),
        (["--infer_delay", "6", "--eager", "--play_rows", "8"], "+delay6+eager+play8", {}),
    ],
)
def test_the_policy_id_names_each_switch_off_its_default(
    stand_in, monkeypatch, capsys, still, tail, block
):
    _, ckpt = stand_in
    monkeypatch.setattr(ps.SharedServer, "serve", lambda self, socket: None)
    with socket.socket() as probe:  # a free port for the bind
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    argv = ["pi05_server.py", "--checkpoint", ckpt, "--device", "cpu", "--port", str(port)]
    argv += ["--action_warp", "1.5", "--num_steps", "50", "--noise_scale", "0", *still]
    monkeypatch.setattr(sys, "argv", argv)
    assert ps.main() == 0
    ready = json.loads(capsys.readouterr().out.split("SERVER_READY ", 1)[1].splitlines()[0])
    assert ready["policy_id"] == f"pi05:{ckpt}+warp1.5+steps50+noise0.0{tail}"
    assert ready["inference"]["num_inference_steps"] == 50
    assert ready["inference"]["noise_scale"] == 0.0
    assert ready["inference"].get("jaw_noise_scale") == (0.0 if "+jawnoise" in tail else None)
    assert ready["inference"].get("jaw_noise_shared") == (True if "+jawshared" in tail else None)
    assert ready["inference"].get("jaw_noise_abs") == (1.0 if "+jawabs" in tail else None)
    assert ready["inference"].get("jaw_latch") == (10 if "+latch" in tail else None)
    assert ready["inference"].get("retry_noise_scale") == (1.0 if "+retry" in tail else None)
    assert ready["inference"].get("infer_delay") == (6 if "+delay" in tail else None)
    assert ready["inference"].get("infer_delay_jitter") == (3 if "+jitter" in tail else None)
    assert ready["inference"].get("eager") == (True if "+eager" in tail else None)
    assert ready["inference"].get("play_rows") == (8 if "+play" in tail else None)
    names = ("still_noise_scale", "still_rad", "still_open")
    assert {k: v for k, v in ready["inference"].items() if k in names} == dict(zip(names, block))


@pytest.mark.parametrize(
    "flags",
    [
        ["--num_steps", "0"],
        ["--noise_scale", "-0.1"],
        ["--noise_scale", "nan"],
        ["--jaw_noise_scale", "-0.1"],
        ["--jaw_noise_scale", "inf"],
        ["--jaw_noise_abs", "-1"],
        ["--jaw_noise_abs", "nan"],
        ["--jaw_noise_abs", "1", "--jaw_noise_scale", "0.5"],
        ["--jaw_noise_abs", "1", "--jaw_noise_shared"],
        ["--jaw_latch", "-1"],
        ["--still_noise_scale", "-1"],
        ["--still_rad", "0"],
        ["--still_open", "1.5"],
        ["--retry_noise_scale", "-1"],
        ["--retry_noise_scale", "nan"],
        ["--infer_delay", "-1"],
        ["--background"],  # no calls for the forward to take
        ["--eager"],
        ["--play_rows", "8", "--infer_delay", "6"],  # without --eager
        ["--play_rows", "5", "--infer_delay", "6", "--eager"],  # shorter than the delay
        ["--infer_delay_jitter", "1"],  # no delay to vary
        ["--infer_delay_jitter", "3", "--infer_delay", "2"],
        ["--infer_delay_jitter", "-1", "--infer_delay", "2"],
    ],
)
def test_a_bad_sampling_value_fails_with_the_token(flags):
    here = Path(ps.__file__).parent
    result = subprocess.run(
        [sys.executable, "pi05_server.py", "--checkpoint", "/none", *flags],
        cwd=here,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 2
    line = result.stdout.strip().splitlines()[-1]
    assert line.startswith("SERVER_FAIL usage: ") and flags[0] in line


def test_a_given_noise_replaces_every_draw(stand_in):
    policy, ckpt = stand_in
    given = torch.full((2, N, 32), 3.0)
    for args in ((), (None, 0.5, 0.25, True)):  # default sampling, and every jaw switch on
        predict_chunk, *_ = ps.load_pi05(ckpt, "cpu", *args)
        _, arrays = step(0.5, batch=2)
        obs = {"state": derived_state(arrays["state"], arrays["context"])}
        obs |= {"wrist": arrays["wrist"], "overhead": arrays["overhead"]}
        predict_chunk(obs, 0.7, noise=given)
        assert policy.kwargs.pop()["noise"] is given


def rtc_stand_in(policy, monkeypatch):
    """The stand-in under --rtc: lerobot's RTCConfig stubbed, the postprocessor 2 c + 1 (the
    served actions are not the model's normalized ones), and call k's chunk 100 k + t in every
    column. Returns each call's (kwargs, inference mode on, grad on)."""
    rtc = SimpleNamespace(RTCConfig=SimpleNamespace)
    monkeypatch.setitem(sys.modules, "lerobot.policies.rtc.configuration_rtc", rtc)
    factory = SimpleNamespace(
        make_pre_post_processors=lambda **kw: (lambda b: b, lambda c: 2 * c + 1)
    )
    monkeypatch.setitem(sys.modules, "lerobot.policies.factory", factory)
    monkeypatch.setattr(policy, "config", SimpleNamespace(**vars(policy.config)))
    calls = []

    def predict_action_chunk(batch, **kwargs):
        calls.append((kwargs, torch.is_inference_mode_enabled(), torch.is_grad_enabled()))
        chunk = 100 * len(calls) + torch.arange(N, dtype=torch.float32)
        return chunk[None, :, None].expand(len(batch["task"]), N, 7).clone()

    monkeypatch.setattr(policy, "predict_action_chunk", predict_action_chunk)
    return calls


def test_rtc_passes_the_delay_and_the_normalized_leftover(stand_in, monkeypatch):
    policy, ckpt = stand_in
    calls = rtc_stand_in(policy, monkeypatch)
    predict_chunk, n, inference, gripper, _ = ps.load_pi05(ckpt, "cpu", rtc_delay=6)
    assert policy.rtc_processor == SimpleNamespace(enabled=True, execution_horizon=25)
    assert policy.grad is False  # no graph over the parameters
    s = ps.SharedServer(predict_chunk, "pi05:/ckpt", n, inference, gripper, infer_delay=6, rtc=True)
    assert s.ready(0)["inference"]["rtc"] == ps.RTC_HORIZON == 25
    served = []
    for call in range(51):  # lane b steps once, at call 25: its first chunk, no leftover
        lanes = [(b"a", *step(0.5))] + [(b"b", *step(0.2))] * (call == 25)
        served.append(s.process(lanes)[0][0][2]["action"][0, 0])
    assert s.forward_sizes == [1, 2, 1]  # at calls 0, 25 (both lanes) and 50
    assert [c[0] for c in calls[:2]] == [{}, {}]  # a's first chunk, then b's, unguided
    for (kwargs, *_), chunk in zip(calls[2:], (1, 3)):  # a at 25 and 50: its chunk's rows 25..
        assert kwargs.keys() == {"inference_delay", "execution_horizon", "prev_chunk_left_over"}
        assert (kwargs["inference_delay"], kwargs["execution_horizon"]) == (6, 25)
        left = kwargs["prev_chunk_left_over"]
        assert left.shape == (1, 25, 32) and not left[..., 7:].any()
        want = (100 * chunk + torch.arange(25, 50.0))[None, :, None].expand(1, 25, 7)
        assert torch.equal(left[..., :7], want)
    assert not any(mode or grad for _, mode, grad in calls)  # no_grad, not inference_mode
    want = [2 * (100 + t) + 1 for t in range(31)] + [2 * (300 + t) + 1 for t in range(6, 26)]
    assert served == want  # call 25's chunk plays from call 31, without its first 6 actions


@pytest.mark.parametrize("play, starts", [(None, [0, 1, 6, 11, 16]), (7, [0, 7, 14])])
def test_play_rows_sets_how_many_actions_a_chunk_plays(play, starts):
    """D = 5: a chunk's first action that plays is its sixth, whatever it plays. The first chunk comes at
    once and whole."""
    calls = []

    def predict(obs, *scale):
        calls.append(call)
        chunk = 100 * len(calls) + np.arange(N, dtype=np.float32)
        return np.broadcast_to(chunk[None, :, None], (1, N, 7))

    settings = {"infer_delay": 5, "eager": True, "play_rows": play}
    s = ps.SharedServer(predict, "pi05:/ckpt", N, {}, "continuous", **settings)
    served = []
    for call in range(20):
        served.append(int(s.process([(b"a", *step(0.5))])[0][0][2]["action"][0, 0]))
    assert calls == starts
    rows = play or 5
    first = 5 + starts[1]  # the call at which the second chunk takes over
    want = [100 + t for t in range(first)]
    for k in range(2, 6):
        want += [100 * k + 5 + t for t in range(rows)]
    assert served == want[:20]


@pytest.mark.parametrize(
    "flags",
    [
        ["--rtc"],
        ["--rtc", "--infer_delay", "6", "--action_warp", "1.5"],
        ["--rtc", "--infer_delay", "26"],  # past RTC_HORIZON, where the leftover is cut
    ],
)
def test_rtc_refuses_a_warp_or_no_delay(flags):
    test_a_bad_sampling_value_fails_with_the_token(flags)


def test_rtc_names_the_policy_last(stand_in, monkeypatch, capsys):
    policy, ckpt = stand_in
    rtc_stand_in(policy, monkeypatch)
    monkeypatch.setattr(ps.SharedServer, "serve", lambda self, socket: None)
    argv = ["pi05_server.py", "--checkpoint", ckpt, "--device", "cpu", "--port", "0"]
    monkeypatch.setattr(sys, "argv", argv + ["--jaw_latch", "10", "--infer_delay", "6", "--rtc"])
    assert ps.main() == 0
    ready = json.loads(capsys.readouterr().out.split("SERVER_READY ", 1)[1].splitlines()[0])
    assert ready["policy_id"] == f"pi05:{ckpt}+latch10+delay6+rtc"
    assert (ready["inference"]["infer_delay"], ready["inference"]["rtc"]) == (6, 25)


def processor_stand_in(policy, monkeypatch):
    """LeRobot's RTC processor as ``rtc_closed.install`` meets it: its config and its step.
    Returns the step."""

    def lerobots_step(*args, **kwargs):
        raise AssertionError("no forward runs here")

    def init_rtc_processor():
        config = policy.config.rtc_config
        policy.rtc_processor = SimpleNamespace(rtc_config=config, denoise_step=lerobots_step)

    monkeypatch.setattr(policy, "init_rtc_processor", init_rtc_processor)
    return lerobots_step


def test_rtc_closed_replaces_lerobots_step_only_when_asked(stand_in, monkeypatch):
    policy, ckpt = stand_in
    rtc_stand_in(policy, monkeypatch)
    lerobots_step = processor_stand_in(policy, monkeypatch)
    _, _, inference, _, _ = ps.load_pi05(ckpt, "cpu", rtc_delay=6)
    assert policy.rtc_processor.denoise_step is lerobots_step and "rtc_closed" not in inference
    _, _, inference, _, _ = ps.load_pi05(ckpt, "cpu", rtc_delay=6, rtc_closed=True)
    assert policy.rtc_processor.denoise_step.__module__ == "rtc_closed"
    assert inference["rtc_closed"] is True
    assert policy.grad is False  # as under --rtc alone
    with pytest.raises(ValueError, match="rtc_delay"):  # the step of a guidance that is off
        ps.load_pi05(ckpt, "cpu", rtc_closed=True)


@pytest.mark.parametrize("flags", [["--rtc_closed"], ["--rtc_closed", "--infer_delay", "6"]])
def test_rtc_closed_refuses_to_go_without_rtc(flags):
    test_a_bad_sampling_value_fails_with_the_token(flags)


def test_rtc_closed_names_the_policy_after_rtc(stand_in, monkeypatch, capsys):
    policy, ckpt = stand_in
    rtc_stand_in(policy, monkeypatch)
    processor_stand_in(policy, monkeypatch)
    monkeypatch.setattr(ps.SharedServer, "serve", lambda self, socket: None)
    argv = ["pi05_server.py", "--checkpoint", ckpt, "--device", "cpu", "--port", "0"]
    argv += ["--infer_delay", "6", "--rtc", "--rtc_closed", "--background", "--eager"]
    monkeypatch.setattr(sys, "argv", argv)
    assert ps.main() == 0
    ready = json.loads(capsys.readouterr().out.split("SERVER_READY ", 1)[1].splitlines()[0])
    assert ready["policy_id"] == f"pi05:{ckpt}+delay6+rtc+closed+bg+eager"
    assert (ready["inference"]["rtc"], ready["inference"]["rtc_closed"]) == (25, True)


def graph_stand_in(monkeypatch):
    """``pi05_graph.at_load`` replaced by a record of its calls: each (policy, forward)."""
    import pi05_graph

    calls = []

    def at_load(policy, forward):
        calls.append((policy, forward))
        return {"replays": 2, "plain": 0, "off": None, "load_max_abs": 0.0}

    monkeypatch.setattr(pi05_graph, "at_load", at_load)
    return calls


def test_cuda_graph_records_at_load_only_when_asked(stand_in, monkeypatch):
    policy, ckpt = stand_in
    forwards = rtc_stand_in(policy, monkeypatch)
    processor_stand_in(policy, monkeypatch)
    loads = graph_stand_in(monkeypatch)
    views = {name: SimpleNamespace(shape=(3, 224, 224)) for name in ps.IMAGE_KEYS.values()}
    monkeypatch.setattr(policy.config, "image_features", views)
    predict_chunk, _, inference, _, _ = ps.load_pi05(ckpt, "cpu", rtc_delay=6, rtc_closed=True)
    assert not loads and "cuda_graph" not in inference
    assert not hasattr(predict_chunk, "cuda_graph")
    predict_chunk, _, inference, _, _ = ps.load_pi05(
        ckpt, "cpu", rtc_delay=6, rtc_closed=True, cuda_graph=True
    )
    assert inference["cuda_graph"] is True and predict_chunk.cuda_graph["replays"] == 2
    ((recorded, made_up),) = loads
    assert recorded is policy and not forwards  # at_load says when its forwards run
    # what it records on: a guided forward of one row, on a noise and a leftover of the seed's
    assert [made_up(seed).shape for seed in (0, 0, 1)] == [(1, N, 14)] * 3
    (first, _, grad), (again, _, _), (other, _, _) = forwards
    assert (first["inference_delay"], first["execution_horizon"], grad) == (6, 25, False)
    assert first["prev_chunk_left_over"].shape == (1, 25, 32)
    assert first["noise"].shape == (1, N, 32)
    assert torch.equal(first["noise"], again["noise"])
    assert torch.equal(first["prev_chunk_left_over"], again["prev_chunk_left_over"])
    assert not torch.equal(first["noise"], other["noise"])
    with pytest.raises(ValueError, match="rtc_closed"):  # the graph of a forward that is off
        ps.load_pi05(ckpt, "cpu", rtc_delay=6, cuda_graph=True)


@pytest.mark.parametrize(
    "flags", [["--cuda_graph"], ["--cuda_graph", "--infer_delay", "6", "--rtc"]]
)
def test_cuda_graph_refuses_to_go_without_the_closed_step(flags):
    test_a_bad_sampling_value_fails_with_the_token(flags)


def graph_argv(ckpt):
    argv = ["pi05_server.py", "--checkpoint", ckpt, "--device", "cpu", "--port", "0"]
    argv += ["--infer_delay", "4", "--rtc", "--rtc_closed", "--cuda_graph"]
    return [*argv, "--background", "--eager", "--play_rows", "7"]


def test_cuda_graph_names_the_policy_after_closed_and_counts_at_the_end(
    stand_in, monkeypatch, capsys
):
    policy, ckpt = stand_in
    rtc_stand_in(policy, monkeypatch)
    processor_stand_in(policy, monkeypatch)
    graph_stand_in(monkeypatch)
    monkeypatch.setattr(ps.SharedServer, "serve", lambda self, socket: None)
    monkeypatch.setattr(sys, "argv", graph_argv(ckpt))
    assert ps.main() == 0
    out = capsys.readouterr().out
    ready = json.loads(out.split("SERVER_READY ", 1)[1].splitlines()[0])
    assert ready["policy_id"] == f"pi05:{ckpt}+delay4+rtc+closed+cudagraph+bg+eager+play7"
    assert (ready["inference"]["rtc_closed"], ready["inference"]["cuda_graph"]) == (True, True)
    assert out.strip().splitlines()[-1] == "GRAPH replays=2 plain=0"


def test_a_load_that_ends_without_a_graph_is_a_server_fail(stand_in, monkeypatch, capsys):
    import pi05_graph

    policy, ckpt = stand_in
    rtc_stand_in(policy, monkeypatch)
    processor_stand_in(policy, monkeypatch)

    def at_load(policy, forward):
        raise pi05_graph.NoGraph("check: RuntimeError: called a synchronizing CUDA operation")

    monkeypatch.setattr(pi05_graph, "at_load", at_load)
    monkeypatch.setattr(ps.SharedServer, "serve", lambda self, socket: pytest.fail("it served"))
    monkeypatch.setattr(sys, "argv", graph_argv(ckpt))
    assert ps.main() == 1
    out = capsys.readouterr().out
    assert "SERVER_READY" not in out  # a server of this name never serves without its graph
    assert out.strip().splitlines()[-1].startswith("SERVER_FAIL NoGraph: check: RuntimeError")


def test_rtc_under_jitter_guides_at_the_nominal_delay_and_drops_the_drawn_one(
    stand_in, monkeypatch, capsys
):
    """MS7k: the server cannot know the next delay, so RTC guides at the nominal D (a replan's
    horizon is D) while the chunk arrives d = D + its draw calls later without its first d."""
    from policy_server import JITTER_SEED

    policy, ckpt = stand_in
    calls = rtc_stand_in(policy, monkeypatch)
    predict_chunk, n, inference, gripper, _ = ps.load_pi05(ckpt, "cpu", rtc_delay=6)
    s = ps.SharedServer(
        predict_chunk,
        "pi05:/ckpt",
        n,
        inference,
        gripper,
        infer_delay=6,
        rtc=True,
        infer_delay_jitter=3,
    )
    assert s.ready(0)["inference"]["infer_delay_jitter"] == 3
    served = [
        s.process([(b"a", *step(0.5, replan=[call == 10]))])[0][0][2]["action"][0, 0]
        for call in range(25)
    ]
    assert len(calls) == 2  # the first chunk at call 0, the replan at call 10
    guide = calls[1][0]
    assert (guide["inference_delay"], guide["execution_horizon"]) == (6, 6)  # D, not d
    rng = np.random.default_rng((JITTER_SEED, 0))
    d = 6 + int(rng.integers(-3, 3, size=2, endpoint=True)[1])  # draw 0 went to the first chunk
    want = [2 * (100 + t) + 1 for t in range(10 + d)] + [2 * (200 + t) + 1 for t in range(d, 15)]
    assert served == want


def test_rtc_names_the_jitter_before_rtc(stand_in, monkeypatch, capsys):
    policy, ckpt = stand_in
    rtc_stand_in(policy, monkeypatch)
    monkeypatch.setattr(ps.SharedServer, "serve", lambda self, socket: None)
    argv = ["pi05_server.py", "--checkpoint", ckpt, "--device", "cpu", "--port", "0", "--rtc"]
    monkeypatch.setattr(sys, "argv", argv + ["--infer_delay", "6", "--infer_delay_jitter", "3"])
    assert ps.main() == 0
    ready = json.loads(capsys.readouterr().out.split("SERVER_READY ", 1)[1].splitlines()[0])
    assert ready["policy_id"] == f"pi05:{ckpt}+delay6+jitter3+rtc"


class RtcModel:
    """A 14-wide chunk, as load_pi05's under --rtc: the served actions, then the normalized
    ones (served = 2 n + 1). The arm holds the state (a still chunk), and the jaw closes at t = 30
    (0.01 m against a 2 cm target) and re-opens after it. Records each call's (leftover, scale)."""

    def __init__(self):
        self.calls = []

    def __call__(self, obs, *scale):
        self.calls.append((obs.get("leftover"), *scale))
        served = jaw_chunk(*[[0.05] * 30 + [0.01] + [0.05] * 19] * len(obs["state"]))
        served[:, :, :6] = obs["state"][:, None, :6]
        return np.concatenate([served, (served - 1) / 2], axis=-1)


def rtc_step(batch=1, retry=None):
    """A step with open jaws and a 2 cm target."""
    header, arrays = step(0.5, batch=batch)
    arrays["state"][:, 6], arrays["context"][:, 14] = 1.0, 0.02
    if retry is not None:
        arrays["retry"] = np.asarray(retry)
    return header, arrays


def test_rtc_latches_the_normalized_jaw_with_the_served_one():
    model, inference = RtcModel(), {"n_action_steps": N, "chunk_size": N, "num_inference_steps": 10}
    s = ps.SharedServer(
        model, "pi05:/ckpt", N, inference, "continuous", 1.0, None, 15, None, 6, True
    )
    served = [s.process([(b"a", *rtc_step())])[0][0][2]["action"][0] for _ in range(26)]
    assert served[25].shape == (7,)  # the served half only
    norm = (np.array([0.05] * 30 + [0.01] + [0.05] * 19, np.float32) - 1) / 2
    want = norm[25:].copy()
    want[6:21] = norm[30]  # rows 31..45 held at the close, as the served jaw is
    np.testing.assert_array_equal(model.calls[1][0][0, :, ps.JAW], want)
    assert model.calls[0][0] is None


def test_rtc_retry_and_still_forwards_carry_the_leftover():
    model, inference = RtcModel(), {"n_action_steps": N, "chunk_size": N, "num_inference_steps": 10}
    s = ps.SharedServer(
        model, "pi05:/ckpt", N, inference, "continuous", 1.0, (0.5, 0.15, 0.9), 0, 1.0, 6, True
    )
    for call in range(26):  # row 1's retry flag is set at call 25
        s.process([(b"a", *rtc_step(batch=2, retry=[False, call == 25]))])
    got = [(0 if left is None else len(left), *scale) for left, *scale in model.calls]
    # Call 0: both rows unguided, then their still resample. Call 25: the retry row, the rest,
    # then the still resample of both, each with its rows' leftovers.
    assert got == [(0,), (0, 0.5), (1, 1.0), (1,), (2, 0.5)]


def test_rtc_guides_only_the_frozen_rows_on_a_replan(stand_in, monkeypatch, capsys):
    policy, ckpt = stand_in
    calls = rtc_stand_in(policy, monkeypatch)
    predict_chunk, n, inference, gripper, _ = ps.load_pi05(ckpt, "cpu", rtc_delay=6)
    s = ps.SharedServer(predict_chunk, "pi05:/ckpt", n, inference, gripper, infer_delay=6, rtc=True)
    for call in range(26):  # row 0 replans at call 10, row 2 at 25, where rows 1 and 2 refill
        s.process([(b"a", *step(0.5, batch=3, replan=[call == 10, False, call == 25]))])
    assert s.forward_sizes == [3, 1, 2]
    kwargs = [c[0] for c in calls]
    assert kwargs[0] == {}  # call 0: no chunk yet
    for k, horizon, first in ((1, 6, 10), (2, 6, 25), (3, 25, 25)):  # replan, replan, refill
        assert (kwargs[k]["inference_delay"], kwargs[k]["execution_horizon"]) == (6, horizon)
        left = kwargs[k]["prev_chunk_left_over"]  # the first chunk's rows from the call on
        assert left.shape == (1, horizon, 32)
        want = 100 + torch.arange(first, first + horizon, dtype=torch.float32)
        assert torch.equal(left[0, :, 0], want)
    log = [line.split(" ")[-1] for line in capsys.readouterr().out.strip().splitlines()]
    assert log == ["rtc=0:3", "rtc=6:1", "rtc=6:1,25:1"]  # each horizon its own sub-batch


class RtcRecorder:
    """A 14-wide chunk of ``n`` actions whose normalized half is 1000 k + t at forward k and
    action t (served = 2 n + 1). Records each forward's (leftover, horizon)."""

    def __init__(self, n):
        self.n, self.calls = n, []

    def __call__(self, obs, *scale):
        self.calls.append((obs.get("leftover"), obs.get("horizon")))
        norm = 1000.0 * len(self.calls) + np.arange(self.n, dtype=np.float32)[None, :, None]
        norm = np.broadcast_to(norm, (len(obs["state"]), self.n, 7))
        return np.concatenate([2 * norm + 1, norm], axis=-1)


@pytest.mark.parametrize("delay, horizon", [(12, 13), (6, 19), (20, 20)])
def test_rtc_at_25_actions_guides_only_the_rows_the_line_plays(delay, horizon, capsys):
    model, inference = RtcRecorder(25), {"n_action_steps": 25, "chunk_size": N}
    s = ps.SharedServer(
        model, "pi05:/ckpt", 25, inference, "continuous", 1.0, None, 0, None, delay, True
    )
    for call in range(delay + 2):  # lane b joins at call D, so both forward at call D + 1
        s.process([(b"a", *step(0.5))] + [(b"b", *step(0.2))] * (call >= delay))
    # a: its first chunk whole, then at call 1 its 24 rows left, then at call D + 1 its second
    # chunk arrives without its first D rows and forwards at once (25 - D rows, at most 25).
    # b: its first chunk at call D, then its 24 rows left at call D + 1, in a sub-batch apart.
    horizons = [None if h is None else h.tolist() for _, h in model.calls]
    assert horizons == [None, [24], None, [horizon], [24]]
    left = model.calls[3][0]  # cut at the horizon: what the model sees
    assert left.shape == (1, horizon, 7)
    # chunk 2's rows from D on, and past its end its last row: padding up to D only (D 20: 5
    # real rows, then 15 repeats; D 12 and D 6: no padded row)
    want = 2000 + np.minimum(np.arange(delay, delay + horizon), 24)
    np.testing.assert_array_equal(left[0, :, 0], want)
    np.testing.assert_array_equal(model.calls[4][0][0, :, 0], 3000 + np.arange(1, 25))
    assert capsys.readouterr().out.splitlines()[-1].endswith(f" rtc={horizon}:1,24:1")
    assert ps.rtc_horizon(np.zeros((40, 14)), True, delay) == delay  # a replan: D, as before
    assert ps.rtc_horizon(np.zeros((1, 14)), True, delay) == delay  # an empty queue: D


def test_a_background_forward_gives_the_emulated_delays_actions_and_holds_up_no_reply():
    """The rig's server and the simulator's serve the same actions at the same calls."""

    def serve(background, calls=130):
        s = ps.SharedServer(
            TagModel(), "pi05:/ckpt", N, {}, "continuous", infer_delay=12, background=background
        )
        rng, out = np.random.default_rng(5), []
        for call in range(calls):
            replan = [call in (30, 33)]  # the second replaces a forward that still runs
            out.append(s.process([(b"a", *step(0.1, replan=replan, rng=rng))])[0][0][2]["action"])
        return np.concatenate(out), s

    emulated, _ = serve(False)
    real, s = serve(True)
    np.testing.assert_array_equal(real, emulated)
    assert s.ready(0)["inference"] == {"action_warp": 1.0, "infer_delay": 12, "background": True}


def test_a_background_forward_that_is_late_is_waited_for_and_its_wait_is_told():
    model, gate, calls = TagModel(), threading.Event(), []

    def slow(obs):
        calls.append(obs)
        if len(calls) > 1:
            gate.wait(5.0)
        return model(obs)

    s = ps.SharedServer(slow, "pi05:/ckpt", N, {}, "continuous", infer_delay=2, background=True)
    times = [s.process([(b"a", *step(0.1))])[0][0][1]["policy_ms"] for _ in range(N)]
    assert max(times[1:]) < 20.0  # the forward of call 49 still runs
    threading.Timer(0.05, gate.set).start()
    times = [s.process([(b"a", *step(0.1))])[0][0][1]["policy_ms"] for _ in range(3)]
    assert max(times) >= 20.0


def test_a_reply_says_whether_a_background_forward_still_runs():
    """A rig's wrist look waits for the end of it: both use one GPU."""
    model, gate = TagModel(), threading.Event()
    gate.set()

    def slow(obs):
        gate.wait(5.0)
        return model(obs)

    s = ps.SharedServer(slow, "pi05:/ckpt", N, {}, "continuous", infer_delay=12, background=True)

    def reply():
        return s.process([(b"a", *step(0.1))])[0][0][1]

    assert reply()["forward"] is False  # the first chunk is waited for
    gate.clear()
    told = [reply()["forward"] for _ in range(N - 10)]  # one starts when 12 actions are left
    starts = told.index(True)
    assert starts == N - 13 and all(told[starts:])
    gate.set()
    s._newest.result(5.0)
    assert reply()["forward"] is False
    assert "forward" not in server().process([(b"a", *step(0.1))])[0][0][1]  # none beside the lane


def test_a_background_forward_that_fails_reaches_its_lane():
    model = FakeModel()
    s = ps.SharedServer(model, "pi05:/ckpt", N, {}, "continuous", infer_delay=2, background=True)
    s.process([(b"a", *step(0.1))])
    model.fail = True
    for _ in range(N):
        (_, reply, _), *_ = s.process([(b"a", *step(0.1))])[0]
        if reply["type"] == "error":
            break
    assert "forward failed" in reply["message"]
    model.fail = False
    assert s.process([(b"a", *step(0.1))])[0][0][1]["type"] == "action"


@pytest.mark.parametrize("rtc", [False, True])
def test_a_step_can_ask_for_the_rows_after_its_own(rtc):
    class Model(TagModel):
        def __call__(self, obs, *scale):
            served = super().__call__(obs, *scale)
            return np.concatenate([served, served - 100.0], axis=-1) if rtc else served

    s = ps.SharedServer(Model(), "pi05:/ckpt", N, {}, "continuous", infer_delay=12, rtc=rtc)

    def ask(k):
        header, arrays = step(0.1)
        return s.process([(b"a", header | ({"ahead": k} if k else {}), arrays)])[0][0][2]

    assert "ahead" not in ask(0)
    replies = [ask(15) for _ in range(30)]  # the next chunk is not here yet
    for reply, later in itertools.pairwise(replies):
        assert reply["ahead"].shape == (1, 15, 7)
        np.testing.assert_array_equal(reply["ahead"][0, 0], later["action"][0])
    assert replies[3]["ahead"][0, :, 1].tolist() == list(range(5, 20))  # call 0 asked for none
    assert np.isnan(ask(40)["ahead"][0, N - 32 :]).all()
