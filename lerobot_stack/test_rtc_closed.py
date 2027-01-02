"""The closed guided RTC step against LeRobot's own. Needs LeRobot, so it runs in the pi venv
(lerobot_stack/.venv-pi) and is skipped where LeRobot's RTC cannot be imported."""

import copy
import inspect

import pytest

torch = pytest.importorskip("torch")
modeling_rtc = pytest.importorskip("lerobot.policies.rtc.modeling_rtc")
flow_matching = pytest.importorskip("lerobot.policies.common.flow_matching")
from lerobot.configs.types import RTCAttentionSchedule
from lerobot.policies.rtc.configuration_rtc import RTCConfig

import rtc_closed

ROWS, WIDTH = 50, 32


def processors(**config):
    config = {"enabled": True, "execution_horizon": 25, **config}
    theirs = modeling_rtc.RTCProcessor(RTCConfig(**config))
    ours = rtc_closed.install(modeling_rtc.RTCProcessor(RTCConfig(**config)))
    return theirs, ours


def denoiser(seed: int = 0):
    """A velocity that depends on x_t through frozen weights, as the served model's does."""
    mix = torch.randn(WIDTH, WIDTH, generator=torch.Generator().manual_seed(seed)) * 0.3
    return lambda x_t: torch.tanh(x_t @ mix) * 0.7


def draw(*shape, seed: int = 1):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def test_lerobots_step_computes_the_velocity_before_it_marks_x_t():
    """What the closed form stands on: v_t is a constant of the graph autograd is asked about."""
    source = inspect.getsource(modeling_rtc.RTCProcessor.denoise_step)
    velocity = source.index("v_t = original_denoise_step_partial(x_t)", source.index("enable_grad"))
    marked = source.index("x_t.requires_grad_(True)")
    asked = source.index("torch.autograd.grad(x1_t, x_t, grad_outputs")
    assert velocity < marked < asked
    assert source.count("requires_grad_") == 1 and source.count("autograd.grad") == 1
    assert "x1_t = x_t - time * v_t" in source


@pytest.mark.parametrize("schedule", list(RTCAttentionSchedule))
@pytest.mark.parametrize(("delay", "horizon"), [(4, 25), (6, 25), (4, 7), (12, 25), (5, 3)])
def test_the_closed_step_is_lerobots_to_the_bit(schedule, delay, horizon):
    theirs, ours = processors(prefix_attention_schedule=schedule)
    velocity = denoiser()
    left = draw(2, horizon, WIDTH, seed=2) * 0.5
    for steps in (5, 10):
        for step in range(steps):
            time = 1.0 - step / steps  # the first step's time of 1 takes the clamped weight
            x_t = draw(2, ROWS, WIDTH, seed=10 + step)
            with torch.no_grad():
                want = theirs.denoise_step(x_t, left, delay, time, velocity, horizon)
            with torch.inference_mode():
                got = ours.denoise_step(x_t, left, delay, time, velocity, horizon)
            assert torch.equal(got, want), (steps, step)
    plain = velocity(x_t)
    assert not torch.equal(want, plain)  # the guidance did act on the compared steps


def test_a_short_or_narrow_leftover_and_a_single_chunk_are_padded_as_lerobot_pads_them():
    theirs, ours = processors()
    velocity = denoiser(3)
    for left, x_t in (
        (draw(1, 6, 7, seed=4), draw(1, ROWS, WIDTH, seed=5)),  # fewer rows, 7 wide
        (draw(9, WIDTH, seed=6), draw(ROWS, WIDTH, seed=7)),  # both without the batch
        (draw(1, ROWS, WIDTH, seed=8), draw(1, ROWS, WIDTH, seed=9)),  # nothing to pad
    ):
        with torch.no_grad():
            want = theirs.denoise_step(x_t, left, 4, 0.6, velocity)  # the config's horizon
        got = ours.denoise_step(x_t, left, 4, 0.6, velocity)
        assert got.shape == want.shape == x_t.shape and torch.equal(got, want)


def test_without_a_leftover_the_step_is_the_plain_velocity():
    _, ours = processors()
    velocity, x_t = denoiser(), draw(1, ROWS, WIDTH)
    assert torch.equal(ours.denoise_step(x_t, None, 4, 0.8, velocity), velocity(x_t))


@pytest.mark.parametrize("steps", [5, 10])
def test_a_chunk_through_lerobots_integration_is_the_same(steps):
    theirs, ours = processors()
    velocity = denoiser(11)
    noise, left = draw(1, ROWS, WIDTH, seed=12), draw(1, 25, WIDTH, seed=13) * 0.5

    def chunk(processor):
        return flow_matching.euler_integrate(
            lambda x_t, time: velocity(x_t),
            noise.clone(),
            steps,
            rtc_processor=processor,
            rtc_enabled=True,
            inference_delay=4,
            prev_chunk_left_over=left,
            execution_horizon=25,
        )

    with torch.no_grad():
        want = chunk(theirs)
    with torch.inference_mode():  # LeRobot's own step cannot run here: it needs a graph
        got = chunk(ours)
    assert torch.equal(got, want)
    with torch.inference_mode(), pytest.raises(RuntimeError):
        chunk(theirs)


def test_a_copy_takes_the_closed_step_and_lerobots_processor_keeps_its_own():
    theirs, _ = processors()
    ours = rtc_closed.install(copy.copy(theirs))
    assert "denoise_step" not in vars(theirs)  # still the class's
    assert vars(ours)["denoise_step"].__module__ == "rtc_closed"
    assert ours.rtc_config is theirs.rtc_config


def test_the_tracker_gets_the_same_record():
    theirs, ours = processors(debug=True)
    velocity, x_t, left = denoiser(), draw(1, ROWS, WIDTH), draw(1, 25, WIDTH, seed=2)
    with torch.no_grad():
        theirs.denoise_step(x_t, left, 4, 0.4, velocity, 25)
    ours.denoise_step(x_t, left, 4, 0.4, velocity, 25)
    (want,), (got,) = theirs.tracker.get_all_steps(), ours.tracker.get_all_steps()
    for name in ("x1_t", "correction", "err", "weights", "guidance_weight"):
        assert torch.equal(
            torch.as_tensor(getattr(got, name)), torch.as_tensor(getattr(want, name))
        )
    assert (got.inference_delay, got.execution_horizon) == (want.inference_delay, 25)
