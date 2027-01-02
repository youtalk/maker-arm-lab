"""time_pi05_stages.py: the clock, the arithmetic of the stages, the token, and a run on a
stand-in for the policy that has pi0.5's stages. No model and no GPU."""

import argparse
import inspect
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import pi05_server as ps
import time_pi05_stages as stages

SCRIPT = Path(__file__).with_name("time_pi05_stages.py")
N = 50
SERVES_TRAINED = "rtc_trained" in inspect.signature(ps.load_pi05).parameters
"""Whether this server serves a policy trained with its frozen rows (``--rtc trained``)."""


def test_the_clock_files_each_call_under_its_stage_and_syncs_around_it():
    events = []
    clock = stages.StageClock(lambda: events.append("sync"))
    step = clock.wrap(lambda x: events.append("step") or x + 1, "step")
    assert step(1) == 2 and step(2) == 3
    assert events == ["sync", "step", "sync", "sync", "step", "sync"]
    ns = clock.take()
    assert list(ns) == ["step"] and len(ns["step"]) == 2 and min(ns["step"]) >= 0
    assert clock.take() == {}


def test_the_clock_names_a_stage_from_the_call_and_skips_a_call_with_no_name():
    events = []
    clock = stages.StageClock(lambda: events.append("sync"))
    name = lambda k: "prefix" if k["inputs_embeds"][1] is None else None
    forward = clock.wrap(lambda **k: "out", name)
    assert forward(inputs_embeds=["prefix", None]) == "out"
    assert forward(inputs_embeds=[None, "suffix"]) == "out"
    assert list(clock.take()) == ["prefix"] and events == ["sync", "sync"]


def test_the_clock_keeps_the_reading_of_a_call_that_raises():
    clock = stages.StageClock(lambda: None)

    def broken():
        raise RuntimeError("no")

    with pytest.raises(RuntimeError):
        clock.wrap(broken, "total")()
    assert len(clock.take()["total"]) == 1


def test_derive_splits_a_forward_into_its_stages():
    ms = 1_000_000
    ns = {
        "vision": [40 * ms],
        "embed": [50 * ms],
        "prefix": [90 * ms],
        "step": [15 * ms] * 10,
        "model": [300 * ms],
        "total": [320 * ms],
    }
    out = stages.derive(ns)
    assert out == {
        "total": 320.0,
        "model": 300.0,
        "wrap": 20.0,
        "vision": 40.0,
        "language": 10.0,
        "prefix": 90.0,
        "steps": 150.0,
        "step": 15.0,
        "integrate": 10.0,
    }


def test_derive_of_a_compiled_forward_has_only_what_was_read():
    out = stages.derive({"model": [300_000_000], "total": [320_000_000]})
    assert out == {"total": 320.0, "model": 300.0, "wrap": 20.0}


def test_summary_gives_the_percentiles_of_each_stage_that_was_read():
    forwards = [{"total": float(i), "model": float(i) / 2, "wrap": 1.0} for i in range(1, 101)]
    out = stages.summary(forwards)
    assert set(out) == {"total", "model", "wrap"}
    assert out["total"] == {"p50": 50.5, "p90": 90.1, "p99": 99.01, "max": 100.0, "mean": 50.5}
    assert out["wrap"]["max"] == 1.0


@pytest.mark.parametrize(
    ("rtc", "delay", "want"), [("trained", 12, 12), ("guided", 12, 25), ("guided", 30, 20)]
)
def test_the_default_horizon_is_the_servers(rtc, delay, want):
    assert stages.default_horizon(rtc, delay, 50, 25) == want


def run(*argv):
    out = subprocess.run(
        [sys.executable, str(SCRIPT), *argv],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    lines = [x for x in out.stdout.splitlines() if x.startswith("STAGES_")]
    return out.returncode, lines


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["--checkpoint", "x", "--forwards", "0"],
        ["--checkpoint", "x", "--num_steps", "0"],
        ["--checkpoint", "x", "--horizon", "5"],
        ["--checkpoint", "x", "--rtc", "guided", "--infer_delay", "0"],
        ["--checkpoint", "x", "--rtc", "sometimes"],
        ["--checkpoint", "x", "--period_ms", "-1"],
        ["--checkpoint", "x", "--rtc_closed", "on"],
        ["--checkpoint", "x", "--rtc", "trained", "--rtc_closed", "on"],
        ["--checkpoint", "x", "--rtc", "guided", "--rtc_closed", "on", "--compile", "default"],
        ["--checkpoint", "x", "--rtc", "guided", "--rtc_closed", "sometimes"],
        ["--checkpoint", "x", "--graph", "on"],
        ["--checkpoint", "x", "--rtc", "guided", "--graph", "on", "--compile", "default"],
        ["--checkpoint", "x", "--rtc", "guided", "--rtc_closed", "on", "--same_chunks", "-1"],
    ],
)
def test_a_usage_error_prints_one_failing_token(argv):
    code, lines = run(*argv)
    assert code == 2 and len(lines) == 1
    token, _, payload = lines[0].partition(" ")
    assert token == "STAGES_FAIL" and json.loads(payload)["reason"].startswith("usage: ")


def test_a_checkpoint_that_does_not_load_prints_one_failing_token():
    code, lines = run("--checkpoint", "/nonexistent/pretrained_model", "--device", "cpu")
    assert code == 1 and len(lines) == 1 and lines[0].startswith("STAGES_FAIL ")


class Tower:
    """PaliGemmaWithExpertModel's surface: the image encoder, the two kinds of pass, the weights."""

    def __init__(self):
        self.precision = torch.bfloat16
        self.images, self.passes = 0, []
        half = lambda: torch.nn.Linear(2, 2).to(torch.bfloat16)
        layer = lambda: SimpleNamespace(mlp=SimpleNamespace(up_proj=half()))
        self.paligemma = SimpleNamespace(
            model=SimpleNamespace(
                vision_tower=torch.nn.Linear(2, 2),
                language_model=SimpleNamespace(layers=[layer()]),
            )
        )
        self.gemma_expert = SimpleNamespace(model=SimpleNamespace(layers=[layer()]))

    def embed_image(self, image):
        self.images += 1
        time.sleep(0.002)
        return image

    def forward(self, **kwargs):
        self.passes.append("prefix" if kwargs["inputs_embeds"][1] is None else "expert")
        time.sleep(0.001)
        return None, "keys and values"


class Model:
    """PI05Pytorch's surface: sample_actions calls the stages through ``self``, as LeRobot does."""

    def __init__(self):
        self.paligemma_with_expert = Tower()
        self.calls, self.steps, self.noises = [], [], []

    def sample_noise(self, shape, device):
        return torch.ones(shape)

    def embed_prefix(self):
        self.paligemma_with_expert.embed_image("both pictures")
        time.sleep(0.001)

    def denoise_step(self):
        self.paligemma_with_expert.forward(inputs_embeds=[None, "suffix"])

    def sample_actions(self, rows, num_steps=None, noise=None, **guide):
        self.calls.append({"num_steps": num_steps, **guide})
        self.steps.append(getattr(getattr(self, "rtc_processor", None), "denoise_step", None))
        self.noises.append(noise)
        self.embed_prefix()
        self.paligemma_with_expert.forward(inputs_embeds=["prefix", None], use_cache=True)
        for _ in range(num_steps or 10):
            self.denoise_step()
        return torch.zeros(rows, N, 32)


def lerobots_step():
    """Stands for ``RTCProcessor.denoise_step``: the stand-in model never calls its step."""


class Policy:
    """PI05Policy's surface that load_pi05 and the stage clock use."""

    def __init__(self):
        feature = SimpleNamespace(shape=(3, 8, 8))
        self.config = SimpleNamespace(
            image_features={v: feature for v in ps.IMAGE_KEYS.values()},
            robot_state_feature=SimpleNamespace(shape=(23,)),
            output_features={"action": SimpleNamespace(shape=(7,))},
            n_action_steps=N,
            chunk_size=N,
            max_action_dim=32,
            num_inference_steps=10,
            dtype=torch.bfloat16,
            rtc_training_max_delay=24,
        )
        self.model = Model()

    def to(self, device):
        return self

    def eval(self):
        return self

    def init_rtc_processor(self):
        config = self.config.rtc_config
        self.rtc_processor = SimpleNamespace(rtc_config=config, denoise_step=lerobots_step)
        self.model.rtc_processor = self.rtc_processor  # one processor for both, as in LeRobot

    def requires_grad_(self, flag):
        return self

    def predict_action_chunk(self, batch, **kwargs):
        assert batch["observation.images.wrist"].shape == (1, 3, 8, 8)
        return self.model.sample_actions(len(batch["task"]), **kwargs)[:, :, :7]


@pytest.fixture
def staged(monkeypatch, tmp_path):
    """(policy, the class that hands it over, a checkpoint directory): lerobot and transformers
    replaced, so ``load_pi05`` runs on the CPU here."""
    policy = Policy()

    class PI05Policy:
        @classmethod
        def from_pretrained(cls, path):
            return policy

    modules = {
        "lerobot.policies.pi05.modeling_pi05": SimpleNamespace(PI05Policy=PI05Policy),
        "lerobot.policies.factory": SimpleNamespace(
            make_pre_post_processors=lambda **kw: (lambda b: b, lambda c: c)
        ),
        "lerobot.policies.rtc.configuration_rtc": SimpleNamespace(
            RTCConfig=lambda **kw: SimpleNamespace(**kw)
        ),
        "transformers": SimpleNamespace(
            GemmaTokenizer=SimpleNamespace(from_pretrained=lambda name: name)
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
    return policy, PI05Policy, str(tmp_path)


def arguments(checkpoint, **changed):
    base = {
        "checkpoint": checkpoint,
        "device": "cpu",
        "forwards": 3,
        "warmup": 1,
        "obs": None,
        "seed": 0,
        "vision_autocast": False,
        "num_steps": None,
        "rtc": None,
        "infer_delay": 12,
        "horizon": None,
        "compile": None,
        "period_ms": 0.0,
        "rtc_closed": None,
        "graph": None,
        "same_chunks": 5,
        "label": "test",
        "bar_ms": None,
        "out": None,
    }
    return argparse.Namespace(**{**base, **changed})


def test_a_run_reads_every_stage_of_every_forward(staged, tmp_path):
    policy, handed_over, checkpoint = staged
    before = vars(handed_over)["from_pretrained"]
    out = tmp_path / "stages.json"
    ok, info = stages.run(arguments(checkpoint, num_steps=5, out=str(out)))
    assert ok and info["forwards"] == 3 and set(info["stages_ms"]) == set(stages.STAGES)
    assert vars(handed_over)["from_pretrained"] is before  # the class is as it was
    tower = policy.model.paligemma_with_expert
    assert tower.images == 4 and tower.passes == (["prefix"] + ["expert"] * 5) * 4
    assert policy.model.calls == [{"num_steps": 5}] * 4
    record = json.loads(out.read_text())
    assert len(record["per_forward_ms"]) == 3 and record["label"] == "test"
    starts = [forward["at"] for forward in record["per_forward_ms"]]  # by the wall clock
    assert starts == sorted(starts) and 0.0 <= time.time() - starts[-1] < 600.0
    for forward in record["per_forward_ms"]:
        assert 2.0 <= forward["vision"] < forward["vision"] + forward["language"]
        assert 1.0 <= forward["prefix"] and 1.0 <= forward["step"]
        assert forward["steps"] == pytest.approx(5 * forward["step"])
        assert forward["integrate"] >= 0 and forward["wrap"] >= 0
        parts = sum(forward[k] for k in ("vision", "language", "prefix", "steps", "integrate"))
        assert parts == pytest.approx(forward["model"]) and forward["model"] <= forward["total"]
    assert info["inference"]["num_inference_steps"] == 5
    assert info["dtypes"] == {
        "config": "torch.bfloat16",
        "vision": "torch.float32",
        "language": "torch.bfloat16",
        "expert": "torch.bfloat16",
        "vision_autocast": False,  # the server's float32 image encoder
    }


def test_the_vision_autocast_flag_is_the_servers(staged):
    policy, _, checkpoint = staged
    ok, info = stages.run(arguments(checkpoint, vision_autocast=True, forwards=1, warmup=0))
    assert ok and info["dtypes"]["vision_autocast"]
    assert policy.model.paligemma_with_expert.precision == torch.bfloat16


def test_the_server_hears_of_a_trained_policy_only_when_one_is_asked_for(staged, monkeypatch):
    _, _, checkpoint = staged
    named, loader = [], ps.load_pi05

    def load_pi05(*a, **k):
        named.append(k.pop("rtc_trained", None))
        return loader(*a, **k)

    monkeypatch.setattr(ps, "load_pi05", load_pi05)
    for rtc in (None, "guided", "trained"):
        assert stages.run(arguments(checkpoint, rtc=rtc, forwards=1, warmup=0))[0]
    assert named == [None, None, True]


@pytest.mark.parametrize(
    ("rtc", "horizon"),
    [
        pytest.param(
            "trained",
            12,
            marks=pytest.mark.skipif(not SERVES_TRAINED, reason="the server serves none yet"),
        ),
        ("guided", 25),
    ],
)
def test_under_rtc_each_forward_gets_the_chunk_before_it_as_its_leftover(staged, rtc, horizon):
    policy, _, checkpoint = staged
    ok, info = stages.run(arguments(checkpoint, rtc=rtc, forwards=2, warmup=0))
    assert ok and (info["rtc"], info["infer_delay"], info["horizon"]) == (rtc, 12, horizon)
    first, second = policy.model.calls
    assert "prev_chunk_left_over" not in first  # no chunk before it
    assert second["inference_delay"] == 12 and second["execution_horizon"] == horizon
    assert tuple(second["prev_chunk_left_over"].shape) == (1, horizon, 32)


def test_the_closed_step_takes_every_second_forward_and_then_the_same_noise(staged, tmp_path):
    policy, _, checkpoint = staged
    out = tmp_path / "stages.json"
    asked = {"rtc": "guided", "rtc_closed": "alternate", "forwards": 4, "warmup": 0}
    ok, info = stages.run(arguments(checkpoint, **asked, same_chunks=2, out=str(out)))
    assert ok and info["rtc_closed"] == "alternate" and info["forwards"] == 4
    model = policy.model
    closed = [step is not lerobots_step for step in model.steps]
    assert {step.__module__ for step in model.steps} == {__name__, "rtc_closed"}
    assert closed[:4] == [False, True] * 2  # the timed forwards
    assert closed[4:] == [False, False, True] * 2  # a comparison: LeRobot's twice, then ours
    assert policy.rtc_processor.denoise_step is lerobots_step  # the closed step is on a copy
    record = json.loads(out.read_text())
    assert [forward["closed"] for forward in record["per_forward_ms"]] == [False, True] * 2
    for name in ("stages_ms_lerobot_step", "stages_ms_closed_step"):
        assert set(info[name]) == set(stages.STAGES)
    assert model.noises[:4] == [None] * 4  # the timed forwards draw their own
    for first in (4, 7):
        one, two, three = model.noises[first : first + 3]
        assert tuple(one.shape) == (1, N, 32) and torch.equal(one, two) and torch.equal(one, three)
        assert all("prev_chunk_left_over" in call for call in model.calls[first : first + 3])
    assert not torch.equal(model.noises[4], model.noises[7])
    parts = ("arm_rad", "jaw", "normalized")
    names = [f"{step}_{part}_max_abs" for step in ("lerobot_twice", "closed") for part in parts]
    assert info["same_chunk"] == {"chunks": 2, **dict.fromkeys(names, 0.0)}


def test_the_closed_step_on_every_forward_leaves_no_group_of_lerobots(staged):
    policy, _, checkpoint = staged
    asked = {"rtc": "guided", "rtc_closed": "on", "forwards": 2, "warmup": 0, "same_chunks": 0}
    ok, info = stages.run(arguments(checkpoint, **asked))
    assert ok and info["stages_ms_lerobot_step"] is None
    assert set(info["stages_ms_closed_step"]) == set(stages.STAGES)
    assert all(step.__module__ == "rtc_closed" for step in policy.model.steps)
    assert info["same_chunk"] == {"chunks": 0}


def test_without_the_closed_step_the_record_names_none(staged):
    policy, _, checkpoint = staged
    ok, info = stages.run(arguments(checkpoint, rtc="guided", forwards=2, warmup=0))
    assert ok and policy.model.steps == [lerobots_step] * 2
    names = ("rtc_closed", "stages_ms_closed_step", "same_chunk")
    assert [info[name] for name in names] == [None] * 3


def test_the_replayed_forward_takes_every_third_one_and_shows_no_inner_stage(staged, monkeypatch):
    _, _, checkpoint = staged
    record = {"replays": 0, "plain": 0, "off": None, "graph": object()}

    def install(policy):
        plain = policy.model.sample_actions

        def replayed(*args, **kwargs):
            record["replays"] += 1
            return plain(*args, **kwargs)

        policy.model.sample_actions = replayed
        return record

    monkeypatch.setitem(sys.modules, "pi05_graph", SimpleNamespace(install=install))
    asked = {"rtc": "guided", "rtc_closed": "alternate", "graph": "alternate"}
    ok, info = stages.run(arguments(checkpoint, **asked, forwards=6, warmup=0, same_chunks=1))
    assert ok and info["graph"] == "alternate"
    assert info["graph_record"] == {
        "replays": 3,
        "plain": 0,
        "off": None,
    }  # two timed, one compared
    assert set(info["stages_ms_graph"]) == {"model", "wrap", "total"}
    for name in ("stages_ms_lerobot_step", "stages_ms_closed_step"):
        assert set(info[name]) == set(stages.STAGES)
    assert info["same_chunk"]["graph_arm_rad_max_abs"] == 0.0


def test_a_compiled_forward_reports_only_what_can_be_read(staged, monkeypatch):
    _, _, checkpoint = staged
    modes = []
    monkeypatch.setattr(torch, "compile", lambda call, mode: modes.append(mode) or call)
    ok, info = stages.run(arguments(checkpoint, compile="default", forwards=2, warmup=0))
    assert ok and modes == ["default"] and info["compile"] == "default"
    assert set(info["stages_ms"]) == {"model", "wrap", "total"}


def test_a_period_starts_each_forward_that_long_after_the_one_before(staged, monkeypatch):
    _, _, checkpoint = staged
    clock = {"now": 100.0, "waits": []}

    def sleep(seconds):
        clock["waits"].append(seconds)
        clock["now"] += seconds

    def monotonic():
        clock["now"] += 0.010  # what a forward and its bookkeeping take here
        return clock["now"]

    ticking = SimpleNamespace(
        sleep=sleep,
        monotonic=monotonic,
        time=lambda: clock["now"],
        perf_counter_ns=stages.time.perf_counter_ns,
    )
    monkeypatch.setattr(stages, "time", ticking)
    ok, info = stages.run(arguments(checkpoint, period_ms=467.0, forwards=2, warmup=1))
    assert ok and info["period_ms"] == 467.0
    assert clock["waits"] == pytest.approx([0.457, 0.457])  # not before the first forward
    clock["waits"].clear()
    ok, info = stages.run(arguments(checkpoint, period_ms=5.0, forwards=2, warmup=1))
    assert ok and clock["waits"] == [0.0, 0.0]  # a forward over its period: the next at once
    clock["waits"].clear()
    ok, info = stages.run(arguments(checkpoint, forwards=2, warmup=1))
    assert ok and info["period_ms"] == 0.0 and clock["waits"] == []


def test_a_total_over_the_bar_fails(staged):
    _, _, checkpoint = staged
    ok, info = stages.run(arguments(checkpoint, bar_ms=1.0, forwards=2, warmup=0))
    assert not ok and info["stages_ms"]["total"]["p99"] > 1.0


def test_recorded_observations_are_served_in_turn(staged, tmp_path):
    policy, _, checkpoint = staged
    rng = np.random.default_rng(0)
    np.savez(
        tmp_path / "obs.npz",
        state=np.zeros((2, 23), np.float32),
        wrist=rng.integers(0, 256, (2, 8, 8, 3), dtype=np.uint8),
        overhead=rng.integers(0, 256, (2, 8, 8, 3), dtype=np.uint8),
    )
    args = arguments(checkpoint, obs=str(tmp_path / "obs.npz"), forwards=3, warmup=0)
    assert stages.run(args)[0] and len(policy.model.calls) == 3
