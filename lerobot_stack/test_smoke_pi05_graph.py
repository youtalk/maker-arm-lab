"""smoke_pi05_graph.py without a GPU: the token, the power cap, the steps that need no CUDA and
the model that reads a value back to the host. The steps with a failing check and a failing
capture need a GPU and are not run here. Needs LeRobot with its pi0.5 (the pi venv)."""

import argparse
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("lerobot.policies.pi05.modeling_pi05")
pytest.importorskip("transformers")

import smoke_pi05_graph as smoke

SCRIPT = Path(__file__).with_name("smoke_pi05_graph.py")


def arguments(**changed):
    base = {
        "device": "cpu",
        "dtype": "float32",
        "depth": 2,
        "calls": 2,
        "num_steps": 5,
        "infer_delay": 6,
        "tolerance": 0.0,
        "power_cap_w": None,
        "failed_capture": False,
        "budget_s": 600.0,
        "out": None,
    }
    return argparse.Namespace(**{**base, **changed})


@pytest.fixture(scope="module")
def policy():
    return smoke.small_policy("cpu", 2, torch.float32)


@pytest.mark.parametrize(
    "argv", [["--calls", "0"], ["--infer_delay", "25"], ["--tolerance", "-1"], ["--dtype", "x"]]
)
def test_a_usage_error_prints_one_failing_token(argv):
    out = subprocess.run(
        [sys.executable, str(SCRIPT), *argv], check=False, capture_output=True, text=True
    )
    lines = [line for line in out.stdout.splitlines() if line.startswith("GRAPH_SMOKE_")]
    assert out.returncode == 2 and len(lines) == 1
    token, _, payload = lines[0].partition(" ")
    assert token == "GRAPH_SMOKE_FAIL" and json.loads(payload)["reason"].startswith("usage: ")


def test_the_power_limits_are_nvidia_smis():
    asked = []

    def run(command, **kwargs):
        asked.append(command)
        return types.SimpleNamespace(stdout="400.00\n575.00\n")

    assert smoke.power_limits_w(run) == [400.0, 575.0]
    assert asked[0][0] == "nvidia-smi" and "--query-gpu=power.limit" in asked[0]


@pytest.mark.parametrize(("limits", "starts"), [([400.0], True), ([450.0], False), ([], False)])
def test_a_power_limit_over_the_cap_starts_nothing(monkeypatch, capsys, limits, starts):
    started = []
    monkeypatch.setattr(smoke, "power_limits_w", lambda: limits)
    monkeypatch.setattr(smoke, "run", lambda args, info: started.append(1) or True)
    monkeypatch.setattr(sys, "argv", ["smoke_pi05_graph.py", "--power_cap_w", "400"])
    code = smoke.main()
    (line,) = [x for x in capsys.readouterr().out.splitlines() if x.startswith("GRAPH_SMOKE_")]
    assert bool(started) is starts and code == (0 if starts else 1)
    assert line.startswith("GRAPH_SMOKE_OK " if starts else "GRAPH_SMOKE_FAIL ")
    assert json.loads(line.partition(" ")[2])["power_limits_w"] == limits


def test_without_cuda_the_function_a_graph_records_gives_lerobots_chunk(policy, monkeypatch):
    monkeypatch.setattr(smoke, "small_policy", lambda device, depth, dtype: policy)
    info = {}
    assert smoke.run(arguments(), info) is True
    assert info["graph"] == {
        "off": None,
        "replays": 4,
        "plain": 0,
        "recorded": False,
        "replays_with_thread": 5,  # one more, from a thread that did not record
    }
    gaps = ("lerobot_twice_max_abs", "closed_max_abs", "graph_max_abs", "graph_thread_max_abs")
    assert [info[name] for name in gaps] == [0.0] * 4 and info["finite"]
    assert set(info["ms_small_model"]) == {"lerobot", "closed", "graph", "thread"}
    assert info["failed_check"] == info["failed_capture"] == "skipped: no CUDA"
    assert "sample_actions" not in vars(policy.model)  # the model itself stays LeRobot's own


def test_a_chunk_that_differs_fails_the_run(policy, monkeypatch):
    import pi05_graph

    monkeypatch.setattr(smoke, "small_policy", lambda device, depth, dtype: policy)
    install = pi05_graph.install

    def off_by_a_little(holder):
        record = install(holder)
        ours = holder.model.sample_actions
        holder.model.sample_actions = lambda *a, **k: ours(*a, **k) + 1e-3
        return record

    monkeypatch.setattr(pi05_graph, "install", off_by_a_little)
    info = {}
    assert smoke.run(arguments(calls=1), info) is False
    assert info["graph_max_abs"] == pytest.approx(1e-3, rel=1e-3)
    assert smoke.run(arguments(calls=1, tolerance=2e-3), {}) is True


def test_the_reading_copy_reads_at_every_step_and_leaves_the_model_alone(policy):
    model = policy.model
    projection = model.action_out_proj
    asked = []
    reading, reads = smoke.with_reads(model, lambda: asked.append(1) or len(asked) % 2 == 1)
    assert model.action_out_proj is projection and reading.action_out_proj is reads
    assert reading.paligemma_with_expert is model.paligemma_with_expert  # the weights are shared
    images, seen, tokens, valid, noise, guide = smoke.row(1, "cpu", 6)
    with torch.no_grad():
        want = model.sample_actions(
            images, seen, tokens, valid, noise=noise.clone(), num_steps=5, **guide
        )
        got = reading.sample_actions(
            images, seen, tokens, valid, noise=noise.clone(), num_steps=5, **guide
        )
    assert torch.equal(got, want)
    assert len(asked) == 5 and reads.reads == 3  # asked at each flow step, read when told to
