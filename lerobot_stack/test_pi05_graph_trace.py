"""What pi05_graph records, seen without a GPU: each operation that joins the host and the GPU.

Fake tensors say they are on ``cuda`` and compute nothing, so PyTorch's Python side takes the
paths it takes on a GPU (an assigned number becomes a CPU tensor, for example). A dispatch mode
below it sees every operation with the devices of its tensors. A join inside the recorded part
synchronizes the stream on a real GPU and invalidates the capture: that is how the first capture
on the Jetson Thor failed, on LeRobot's ``att_masks[0] = 1``.

The trace shows dispatcher operations only, not what a kernel does inside, and it uses private
PyTorch modules (``_subclasses``, ``_python_dispatch``): a PyTorch update can break it. It needs
LeRobot with its pi0.5 (the pi venv of ``setup_lerobot_env.sh``), and is skipped elsewhere.
"""

import collections
import contextlib
import traceback
from types import SimpleNamespace
from unittest import mock

import pytest

torch = pytest.importorskip("torch")
modeling_pi05 = pytest.importorskip("lerobot.policies.pi05.modeling_pi05")
pytest.importorskip("transformers")

from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.policies.rtc.modeling_rtc import RTCProcessor
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

import pi05_graph

READS = {torch.Tag.data_dependent_output, torch.Tag.dynamic_output_shape}  # .item(), nonzero, ...


class Joins(TorchDispatchMode):
    """Per phase: the operations, those that join host and GPU, and pi05_graph's functions."""

    def __init__(self):
        super().__init__()
        self.phase = "outside"
        self.ops = collections.defaultdict(collections.Counter)
        self.joins = collections.defaultdict(collections.Counter)
        self.inside = collections.defaultdict(set)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        tensors = [t for t in tree_leaves((args, kwargs, out)) if isinstance(t, torch.Tensor)]
        frames = traceback.extract_stack()
        self.ops[self.phase][str(func)] += 1
        self.inside[self.phase] |= {f.name for f in frames if f.filename == pi05_graph.__file__}
        if len({t.device.type for t in tensors}) > 1 or READS & set(func.tags):
            ours = ("/lerobot/", "/transformers/", pi05_graph.__file__)
            at = [f for f in frames if any(o in f.filename for o in ours)][-1]
            empty = all(t.numel() == 0 for t in tensors)  # copy_ returns before any transfer
            where = f"{at.filename.split('site-packages/')[-1]}:{at.lineno} {at.line}"
            self.joins[self.phase][(str(func), "empty" if empty else "moves", where)] += 1
        return out


def _convert(module, fn, recurse=True):
    """``nn.Module._apply`` for fake weights, which PyTorch cannot swap in place."""
    for m in module.modules():
        for name, p in m._parameters.items():
            if p is not None:
                m._parameters[name] = torch.nn.Parameter(fn(p), requires_grad=False)
        for name, b in m._buffers.items():
            if b is not None:
                m._buffers[name] = fn(b)
    return module


def trace(calls=2):
    """The joins of ``calls`` calls: the first one checks and records, the next ones replay."""
    look, config_of = Joins(), modeling_pi05.get_gemma_config

    def small(variant):
        config = config_of(variant)
        config.depth = 2
        return config

    def phase(name):
        look.phase = name

    @contextlib.contextmanager
    def recorded(graph, stream):
        look.capture_streams.append(stream)
        phase("recorded")
        yield
        phase("outside")

    def on(stream):
        look.warm_up_streams.append(stream)
        return contextlib.nullcontext()

    now = SimpleNamespace(wait_stream=lambda other: None)
    look.capture_streams, look.warm_up_streams = [], []
    gpu = {
        "CUDAGraph": lambda: SimpleNamespace(replay=lambda: None),
        "graph": recorded,
        "Stream": lambda: SimpleNamespace(wait_stream=lambda other: None),
        "current_stream": lambda: now,
        "stream": on,
        "synchronize": lambda: None,
        "get_sync_debug_mode": lambda: 0,
        "set_sync_debug_mode": lambda mode: phase("check" if mode == "error" else "outside"),
        "is_bf16_supported": lambda *a, **k: True,
    }
    with (
        mock.patch.multiple(torch.cuda, **gpu),
        mock.patch.object(torch.cuda.amp.common, "amp_definitely_not_available", lambda: False),
        mock.patch.object(torch.nn.Module, "_apply", _convert),
        mock.patch.object(modeling_pi05, "get_gemma_config", small),
        FakeTensorMode(allow_non_fake_inputs=True),
        torch.no_grad(),
    ):
        config = PI05Config(device="cpu", dtype=torch.bfloat16, chunk_size=50, n_action_steps=50)
        config.rtc_config = RTCConfig(enabled=True, execution_horizon=25)
        with torch.device("cuda"):
            model = modeling_pi05.PI05Pytorch(config, rtc_processor=RTCProcessor(config.rtc_config))
        model.eval()
        record = pi05_graph.install(SimpleNamespace(model=model))
        with look:
            for _ in range(calls):
                images = [torch.rand(1, 3, 224, 224, device="cuda") for _ in range(2)]
                seen = [torch.ones(1, dtype=torch.bool, device="cuda") for _ in images]
                tokens = torch.ones(1, 128, dtype=torch.long, device="cuda")
                model.sample_actions(
                    images,
                    seen,
                    tokens,
                    tokens > 0,
                    noise=torch.randn(1, 50, 32, device="cuda"),
                    num_steps=5,
                    inference_delay=6,
                    execution_horizon=25,
                    prev_chunk_left_over=torch.randn(1, 25, 32, device="cuda"),
                )
    return look, record


def test_the_recorded_part_moves_nothing_between_host_and_gpu():
    look, record = trace()
    assert record["off"] is None and record["replays"] == 2 and record["plain"] == 0
    assert [k for k in look.joins["recorded"] if k[1] != "empty"] == []
    assert look.ops["recorded"] and look.ops["recorded"] == look.ops["check"]
    assert look.inside["recorded"] == {"sample_actions", "capture", "_run", "velocity"}
    (warm_up,), (capture,) = look.warm_up_streams, look.capture_streams
    assert capture is warm_up  # the capture's stream has run the forward before


if __name__ == "__main__":
    look, record = trace()
    print({k: record[k] for k in ("off", "replays", "plain")})
    for name in look.ops:
        print(f"== {name}: {look.ops[name].total()} operations in {sorted(look.inside[name])}")
        for (op, kind, where), n in look.joins[name].items():
            print(f"{n:4} x {op} [{kind}] {where}")
