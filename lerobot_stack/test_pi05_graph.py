"""``pi05_graph`` against LeRobot's own guided forward, on a small random pi0.5 on the CPU.

Without CUDA ``install`` runs its ``_run`` as it stands, so these tests hold the function that
a graph records to LeRobot's ``sample_actions``: the same chunk to the bit on the same noise.
They need LeRobot with its pi0.5 (the pi venv of ``setup_lerobot_env.sh``), and are skipped
elsewhere. The graph itself needs a GPU: ``time_pi05_stages.py --graph`` compares its chunk.
"""

import copy
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("lerobot.policies.pi05.modeling_pi05")
pytest.importorskip("transformers")

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.pi05 import modeling_pi05
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.rtc.configuration_rtc import RTCConfig

import pi05_graph

TOKENS = 128
STEPS = 5


def _small(variant):
    """pi0.5's widths at a depth of 2: the forward's shape, at a size the CPU runs in a second."""
    width, mlp = (2048, 512) if variant == "gemma_2b" else (1024, 256)
    return modeling_pi05.GemmaConfig(
        width=width, depth=2, mlp_dim=mlp, num_heads=8, num_kv_heads=1, head_dim=256
    )


@pytest.fixture(scope="module")
def policy():
    before = modeling_pi05.get_gemma_config
    modeling_pi05.get_gemma_config = _small
    try:
        torch.manual_seed(0)
        config = PI05Config(
            input_features={
                "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(23,)),
                "observation.images.a": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
                "observation.images.b": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
            },
            output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))},
            device="cpu",
            tokenizer_max_length=TOKENS,
        )
        config.rtc_config = RTCConfig(enabled=True, execution_horizon=25)
        policy = modeling_pi05.PI05Policy(config)
    finally:
        modeling_pi05.get_gemma_config = before
    policy.requires_grad_(False)
    policy.eval()
    return policy


def _row(seed, valid=104, tokens=TOKENS):
    generator = torch.Generator().manual_seed(seed)
    images = [torch.rand(1, 3, 224, 224, generator=generator) * 2 - 1 for _ in range(2)]
    img_masks = [torch.ones(1, dtype=torch.bool) for _ in range(2)]
    ids = torch.randint(0, 257152, (1, tokens), generator=generator)
    masks = torch.zeros(1, tokens, dtype=torch.bool)
    masks[:, :valid] = True
    noise = torch.randn(1, 50, 32, generator=generator)
    return images, img_masks, ids, masks, noise, generator


def _pair(policy):
    """(LeRobot's ``sample_actions``, ours with its record) on the same weights."""
    assert "sample_actions" not in vars(policy.model)  # the fixture's model stays LeRobot's own
    holder = types.SimpleNamespace(model=copy.copy(policy.model))  # shares every weight
    record = pi05_graph.install(holder)
    return policy.model.sample_actions, holder.model.sample_actions, record


@pytest.mark.parametrize(
    ("delay", "horizon", "rows"), [(4, 25, 25), (6, 25, 25), (5, 25, 7), (4, 7, 25), (12, 25, 19)]
)
def test_the_chunk_is_lerobots_to_the_bit(policy, delay, horizon, rows):
    theirs, ours, record = _pair(policy)
    for seed in (1, 2, 3):  # the first call fills the fixed tensors, the next ones copy into them
        images, img_masks, ids, masks, noise, generator = _row(seed, valid=96 + 8 * seed)
        left = torch.randn(1, rows, 32, generator=generator) * 0.5
        guide = {"inference_delay": delay, "prev_chunk_left_over": left}
        if horizon != 25:
            guide["execution_horizon"] = horizon
        with torch.no_grad():
            want = theirs(
                images, img_masks, ids, masks, noise=noise.clone(), num_steps=STEPS, **guide
            )
            got = ours(images, img_masks, ids, masks, noise=noise.clone(), num_steps=STEPS, **guide)
        assert torch.equal(got, want)
    assert record["replays"] == 3 and record["plain"] == 0 and record["off"] is None


def test_a_narrow_leftover_and_the_unbatched_one(policy):
    theirs, ours, record = _pair(policy)
    images, img_masks, ids, masks, noise, generator = _row(7)
    for left in (
        torch.randn(1, 25, 7, generator=generator),
        torch.randn(25, 32, generator=generator),
    ):
        guide = {"inference_delay": 4, "prev_chunk_left_over": left}
        with torch.no_grad():
            want = theirs(
                images, img_masks, ids, masks, noise=noise.clone(), num_steps=STEPS, **guide
            )
            got = ours(images, img_masks, ids, masks, noise=noise.clone(), num_steps=STEPS, **guide)
        assert torch.equal(got, want)
    assert record["replays"] == 2


def test_it_runs_where_lerobots_step_cannot(policy):
    theirs, ours, _ = _pair(policy)
    images, img_masks, ids, masks, noise, generator = _row(8)
    guide = {
        "inference_delay": 4,
        "prev_chunk_left_over": torch.randn(1, 25, 32, generator=generator),
    }
    with torch.no_grad():
        want = theirs(images, img_masks, ids, masks, noise=noise.clone(), num_steps=STEPS, **guide)
    with torch.inference_mode():
        got = ours(images, img_masks, ids, masks, noise=noise.clone(), num_steps=STEPS, **guide)
    assert torch.equal(got, want)


def test_every_other_call_is_lerobots_own(policy):
    theirs, ours, record = _pair(policy)
    images, img_masks, ids, masks, noise, generator = _row(9)
    left = torch.randn(1, 25, 32, generator=generator)
    guided = {"inference_delay": 4, "prev_chunk_left_over": left}
    with torch.no_grad():
        # a first chunk has no leftover
        want = theirs(images, img_masks, ids, masks, noise=noise.clone(), num_steps=STEPS)
        assert torch.equal(
            ours(images, img_masks, ids, masks, noise=noise.clone(), num_steps=STEPS), want
        )
        assert (record["replays"], record["plain"]) == (0, 1)
        # the recorded forward
        want = theirs(images, img_masks, ids, masks, noise=noise.clone(), num_steps=STEPS, **guided)
        got = ours(images, img_masks, ids, masks, noise=noise.clone(), num_steps=STEPS, **guided)
        assert torch.equal(got, want)
        assert (record["replays"], record["plain"]) == (1, 1)
        # another step count
        want = theirs(images, img_masks, ids, masks, noise=noise.clone(), num_steps=3, **guided)
        assert torch.equal(
            ours(images, img_masks, ids, masks, noise=noise.clone(), num_steps=3, **guided), want
        )
        assert (record["replays"], record["plain"]) == (1, 2)
        # another prompt width
        short = (ids[:, :100], masks[:, :100])
        want = theirs(images, img_masks, *short, noise=noise.clone(), num_steps=STEPS, **guided)
        assert torch.equal(
            ours(images, img_masks, *short, noise=noise.clone(), num_steps=STEPS, **guided), want
        )
        assert (record["replays"], record["plain"]) == (1, 3)
        # and the recorded forward still replays
        got = ours(images, img_masks, ids, masks, noise=noise.clone(), num_steps=STEPS, **guided)
        want = theirs(images, img_masks, ids, masks, noise=noise.clone(), num_steps=STEPS, **guided)
        assert torch.equal(got, want)
        assert (record["replays"], record["plain"]) == (2, 3)


def test_a_failed_capture_serves_the_plain_forward(policy, monkeypatch):
    theirs, ours, record = _pair(policy)
    images, img_masks, ids, masks, noise, generator = _row(10)
    guide = {
        "inference_delay": 4,
        "prev_chunk_left_over": torch.randn(1, 25, 32, generator=generator),
    }
    record["off"] = "RuntimeError: no capture"  # what a failed capture leaves
    with torch.no_grad():
        want = theirs(images, img_masks, ids, masks, noise=noise.clone(), num_steps=STEPS, **guide)
        got = ours(images, img_masks, ids, masks, noise=noise.clone(), num_steps=STEPS, **guide)
    assert torch.equal(got, want)
    assert (record["replays"], record["plain"]) == (0, 1)


def _caller(holder, guided=True, narrow_after=None):
    """``at_load``'s ``forward``: one forward of ``holder.model`` on what the seed draws."""

    def forward(seed):
        tokens = TOKENS if narrow_after is None or seed <= narrow_after else TOKENS - 8
        images, img_masks, ids, masks, noise, generator = _row(seed, valid=96, tokens=tokens)
        guide = {}
        if guided:
            left = torch.randn(1, 25, 32, generator=generator) * 0.5
            guide = {"inference_delay": 4, "prev_chunk_left_over": left}
        with torch.no_grad():
            chunk = holder.model.sample_actions(
                images, img_masks, ids, masks, noise=noise, num_steps=STEPS, **guide
            )
        return chunk.numpy()

    return forward


def _holder(policy):
    return types.SimpleNamespace(model=copy.copy(policy.model))


def test_at_load_records_and_holds_a_replay_against_lerobots_forward(policy):
    holder = _holder(policy)
    record = pi05_graph.at_load(holder, _caller(holder))
    assert (record["replays"], record["plain"], record["off"]) == (2, 0, None)
    assert record["load_max_abs"] == 0.0
    assert holder.model.sample_actions.__module__ == "pi05_graph"  # the replay serves on


def test_at_load_refuses_a_forward_that_no_graph_replays(policy):
    holder = _holder(policy)
    with pytest.raises(pi05_graph.NoGraph, match="not one that a graph replays"):
        pi05_graph.at_load(holder, _caller(holder, guided=False))


def test_at_load_refuses_a_second_forward_of_other_shapes(policy):
    holder = _holder(policy)
    with pytest.raises(pi05_graph.NoGraph, match="was not replayed"):
        pi05_graph.at_load(holder, _caller(holder, narrow_after=0))


def test_at_load_refuses_a_replay_that_differs_from_lerobots_forward(policy):
    holder = _holder(policy)
    inner = _caller(holder)

    def bent(seed):  # as a replay that did not take its inputs from the call would be
        ours = holder.model.sample_actions.__module__ == "pi05_graph"
        return inner(seed) + (0.01 if ours else 0.0)

    with pytest.raises(pi05_graph.NoGraph, match="differs from LeRobot's forward by 0.01"):
        pi05_graph.at_load(holder, bent)
    assert holder.model.sample_actions.__module__ == "pi05_graph"


def test_at_load_raises_what_turned_the_graph_off(policy, monkeypatch):
    holder = _holder(policy)
    off = "check: RuntimeError: called a synchronizing CUDA operation"
    monkeypatch.setattr(
        pi05_graph, "install", lambda policy: {"off": off, "replays": 0, "plain": 1}
    )
    with pytest.raises(pi05_graph.NoGraph, match="synchronizing"):
        pi05_graph.at_load(holder, _caller(holder))
