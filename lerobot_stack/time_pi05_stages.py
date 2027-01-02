"""Where the time of one pi0.5 forward goes on this host.

    env -u LD_LIBRARY_PATH lerobot_stack/.venv-pi/bin/python lerobot_stack/time_pi05_stages.py \\
        --checkpoint DIR --forwards 200 --label alone --out STAGES.json

It loads the policy through ``pi05_server.load_pi05``, as the server does, and times each stage
of ``--forwards`` forwards of one row, with the GPU's queue drained before every reading:

- ``vision``: the image encoder, both pictures.
- ``language``: the rest of the prefix's embedding (the prompt's and the state's tokens).
- ``prefix``: the language model's pass over the prefix, whose keys and values the steps reuse.
- ``steps``: the flow steps together, and ``step``: one of them.
- ``integrate``: what the integration adds around the steps. Under guided RTC that is the
  gradient of the guidance.
- ``wrap``: the pre- and postprocessors around the model.
- ``total``: one call of the server's ``predict_chunk``.

The variants are flags, so one run is one serving set:

- ``--vision_autocast`` runs the image encoder under bfloat16 autocast, as LeRobot 0.7 does by
  itself and as the server's flag of that name does. Without it the server turns that off, for
  the parity of old reads (``pi05_server.load_pi05``).
- ``--num_steps N`` sets the flow steps.
- ``--rtc guided`` and ``--rtc trained`` add real-time chunking at ``--infer_delay D``. Each
  forward then gets the chunk before it as its leftover, from row D on, ``--horizon`` rows of it
  (default: the server's RTC_HORIZON for guided, D for trained). ``trained`` is for a policy
  trained with its frozen rows and needs a server that serves one (``load_pi05(rtc_trained=)``).
- ``--rtc_closed on`` computes the guided step in closed form (``rtc_closed.py``, the server's
  ``--rtc_closed``), and ``--rtc_closed alternate`` does so on every second forward, so that both
  steps are timed in one load under the same conditions: ``stages_ms_lerobot_step`` and
  ``stages_ms_closed_step``. After the timed forwards ``--same_chunks`` chunks are compared on one
  observation, noise and leftover: LeRobot's step twice, then the closed one (``same_chunk``, the
  largest difference of the arm's rows in rad, of the jaw and of the normalized rows). On a Jetson
  Thor that difference was 0.0, and a forward of 214 ms was 8 ms shorter with the closed step.
- ``--graph on`` serves the forward that ``pi05_graph.py`` records once and replays (the server's
  ``--cuda_graph``), and ``--graph alternate`` does so on every second forward, or on every third
  one beside ``--rtc_closed alternate``: ``stages_ms_graph``, which has no inner stage, because
  none can be read inside a replay. Its chunks join the comparison of ``--same_chunks``. On a
  Jetson Thor a forward of 218 ms was 48 ms shorter replayed, with the same chunk.
- ``--compile MODE`` compiles ``sample_actions`` with ``torch.compile``. The stages inside it
  cannot be read then, so only ``model``, ``wrap`` and ``total`` are reported.
- ``--period_ms P`` starts each forward P ms after the start of the one before it, and at once
  when that one took longer. That is the loop's rhythm: under ``--background`` a forward starts
  every D rows and the GPU idles in between, where a governor may lower its clock (the Thor's
  GPU idles at 315 MHz of 1575). Without it the forwards run back to back, which keeps the
  clock up and reads faster than the loop does.

``--obs`` takes a file of ``pi05_parity.py obs``; without it the pictures are noise and the state
is zero, which costs the model the same time. ``--label`` is free text for the record, for
example ``alone`` or ``beside_sam``. To time a forward beside the perception worker, run
``perception_stack/time_segmenter.py`` at the same time.

Prints STAGES_OK or STAGES_FAIL with a JSON summary (ms: p50, p90, p99, max, mean per stage) on
every exit path and exits through os._exit. ``--bar_ms`` turns a ``total`` p99 over it into
STAGES_FAIL.
"""

import argparse
import json
import os
import time
import traceback

import numpy as np

STAGES = ("vision", "language", "prefix", "steps", "step", "integrate", "model", "wrap", "total")
RAW = ("vision", "embed", "prefix", "step", "model", "total")
"""What the clock reads: ``embed`` is the prefix's whole embedding, the image encoder included."""


class TokenArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        print("STAGES_FAIL " + json.dumps({"reason": f"usage: {message}"}), flush=True)
        os._exit(2)


class StageClock:
    """Times wrapped calls. ``sync`` drains the GPU's queue, so that a reading is the stage's
    own time and not that of work queued before it. ``take`` hands over the readings of one
    forward, in ns per stage, and starts the next."""

    def __init__(self, sync):
        self._sync, self._ns = sync, {}

    def wrap(self, call, stage):
        """``call`` timed under ``stage``: a name, or a function of the call's keyword arguments
        that gives the name, or None for a call that is not counted."""

        def timed(*args, **kwargs):
            name = stage(kwargs) if callable(stage) else stage
            if name is None:
                return call(*args, **kwargs)
            self._sync()
            start = time.perf_counter_ns()
            try:
                return call(*args, **kwargs)
            finally:
                self._sync()
                self._ns.setdefault(name, []).append(time.perf_counter_ns() - start)

        return timed

    def take(self) -> dict:
        ns, self._ns = self._ns, {}
        return ns


def derive(ns: dict) -> dict:
    """The stages of one forward in ms, from the clock's readings of it. A stage that was not
    read (under ``--compile``) is left out, and so is what would be derived from it."""
    ms = {k: sum(v) / 1e6 for k, v in ns.items()}
    out = {"total": ms["total"], "model": ms["model"], "wrap": ms["total"] - ms["model"]}
    if {"vision", "embed", "prefix", "step"} <= set(ms):
        out["vision"] = ms["vision"]
        out["language"] = ms["embed"] - ms["vision"]
        out["prefix"] = ms["prefix"]
        out["steps"] = ms["step"]
        out["step"] = ms["step"] / len(ns["step"])
        out["integrate"] = ms["model"] - ms["embed"] - ms["prefix"] - ms["step"]
    return out


def summary(forwards: list[dict]) -> dict:
    """Per stage: p50, p90, p99, max and mean over the forwards, in ms."""
    out = {}
    for stage in STAGES:
        values = np.array([f[stage] for f in forwards if stage in f])
        if len(values):
            p50, p90, p99 = np.percentile(values, [50, 90, 99])
            out[stage] = {
                "p50": round(float(p50), 2),
                "p90": round(float(p90), 2),
                "p99": round(float(p99), 2),
                "max": round(float(values.max()), 2),
                "mean": round(float(values.mean()), 2),
            }
    return out


def default_horizon(rtc: str, delay: int, chunk: int, rtc_horizon: int) -> int:
    """The leftover's rows of a forward: D for a trained model, which takes them as given, and
    the server's horizon for a guided one, cut to the rows that a chunk has past D."""
    return delay if rtc == "trained" else min(rtc_horizon, chunk - delay)


def load(args):
    """(predict, policy, inference, the server's RTC_HORIZON) of the checkpoint, with the
    flags' serving set. ``pi05_server.load_pi05`` keeps the policy to itself, so it is taken
    where LeRobot hands it over."""
    import torch
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy

    import pi05_server

    seen = []
    original = vars(PI05Policy)["from_pretrained"]

    def capture(*a, **k):
        seen.append(original.__get__(None, PI05Policy)(*a, **k))
        return seen[-1]

    PI05Policy.from_pretrained = capture
    # Named only when asked for: a server that cannot serve such a policy refuses it by name.
    trained = {"rtc_trained": True} if args.rtc == "trained" else {}
    try:
        predict, _, inference, _, _ = pi05_server.load_pi05(
            args.checkpoint,
            args.device,
            num_steps=args.num_steps,
            rtc_delay=args.infer_delay if args.rtc else 0,
            vision_autocast=args.vision_autocast,
            **trained,
        )
    finally:
        PI05Policy.from_pretrained = original
    (policy,) = seen
    if args.compile:
        policy.model.sample_actions = torch.compile(policy.model.sample_actions, mode=args.compile)
    return predict, policy, inference, pi05_server.RTC_HORIZON


def dtypes(policy) -> dict:
    """The number formats the checkpoint really runs in."""
    tower = policy.model.paligemma_with_expert
    vision = next(tower.paligemma.model.vision_tower.parameters()).dtype
    language = tower.paligemma.model.language_model.layers[0].mlp.up_proj.weight.dtype
    expert = tower.gemma_expert.model.layers[0].mlp.up_proj.weight.dtype
    return {
        "config": str(policy.config.dtype),
        "vision": str(vision),
        "language": str(language),
        "expert": str(expert),
        "vision_autocast": str(tower.precision) != "torch.float32",
    }


def observations(args, policy):
    """A function of the forward's number that gives its ``predict_chunk`` obs of one row."""
    if args.obs:
        data = np.load(args.obs)
        frames = len(data["state"])

        def recorded(i):
            row = i % frames
            return {k: data[k][row : row + 1] for k in ("state", "wrist", "overhead")}

        return recorded
    config = policy.config
    shapes = {name.rsplit(".", 1)[-1]: f.shape for name, f in config.image_features.items()}
    rng = np.random.default_rng(args.seed)
    state = np.zeros((1, *config.robot_state_feature.shape), np.float32)

    def noise(_):
        obs = {"state": state}
        for key, (channels, height, width) in shapes.items():
            obs[key] = rng.integers(0, 256, (1, height, width, channels), dtype=np.uint8)
        return obs

    return noise


def run(args) -> tuple[bool, dict]:
    import torch

    predict, policy, inference, rtc_horizon = load(args)
    cuda = args.device.startswith("cuda")
    clock = StageClock(torch.cuda.synchronize if cuda else lambda: None)
    model, tower = policy.model, policy.model.paligemma_with_expert
    graphed = {"now": False}  # no stage is read inside a forward that a graph records or replays
    if not args.compile:

        def inner(name):
            return lambda k: None if graphed["now"] else name

        tower.embed_image = clock.wrap(tower.embed_image, inner("vision"))
        model.embed_prefix = clock.wrap(model.embed_prefix, inner("embed"))
        # the steps call the same forward for the action expert alone: that is inside "step"
        tower.forward = clock.wrap(
            tower.forward,
            lambda k: None if graphed["now"] or k["inputs_embeds"][1] is not None else "prefix",
        )
        model.denoise_step = clock.wrap(model.denoise_step, inner("step"))
    steps = {}
    if args.rtc_closed:  # LeRobot's guided step and the closed form of it, to swap
        import copy

        import rtc_closed

        steps = {False: model.rtc_processor}
        steps[True] = rtc_closed.install(copy.copy(model.rtc_processor))
    replay = None
    if args.graph:  # the forward as it is, and the one that pi05_graph.py replays, to swap
        import pi05_graph

        eager = model.sample_actions
        replay = pi05_graph.install(policy)
        replayed = model.sample_actions

        def either(*a, **k):
            return (replayed if graphed["now"] else eager)(*a, **k)

        model.sample_actions = either
    model.sample_actions = clock.wrap(model.sample_actions, "model")
    predict = clock.wrap(predict, "total")

    horizon = args.horizon
    if args.rtc and horizon is None:
        horizon = default_horizon(args.rtc, args.infer_delay, inference["chunk_size"], rtc_horizon)
    width = 7  # the served action's width; under RTC the normalized twin follows it
    obs_of, forwards, left = observations(args, policy), [], None
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    period_s, started = args.period_ms / 1e3, None
    cycle = max(2, 1 + (args.rtc_closed == "alternate") + (args.graph == "alternate"))
    for i in range(args.warmup + args.forwards):
        if period_s and started is not None:
            time.sleep(max(0.0, started + period_s - time.monotonic()))
        started, at = time.monotonic(), time.time()
        obs = dict(obs_of(i))
        graphed["now"] = args.graph == "on" or (
            args.graph == "alternate" and i % cycle == cycle - 1
        )
        closed = not graphed["now"] and (
            args.rtc_closed == "on" or (args.rtc_closed == "alternate" and i % cycle == 1)
        )
        if steps:
            model.rtc_processor = steps[closed]
        if args.rtc and left is not None:
            obs["leftover"] = left[:, args.infer_delay : args.infer_delay + horizon, width:]
            obs["horizon"] = np.full(1, obs["leftover"].shape[1])
        chunk = predict(obs)
        left = chunk if args.rtc else None
        ns = clock.take()
        if i >= args.warmup:
            forwards.append({**derive(ns), "closed": closed, "graph": graphed["now"], "at": at})

    same = None
    if (steps or replay) and left is not None:  # one observation, noise and leftover to each
        draws = torch.Generator().manual_seed(args.seed)
        shape = (1, inference["chunk_size"], policy.config.max_action_dim)
        theirs = steps.get(False, model.rtc_processor)
        others = [("lerobot_twice", theirs, False)]
        if steps:
            others.append(("closed", steps[True], False))
        if replay:
            others.append(("graph", theirs, True))
        worst = {}
        for k in range(args.same_chunks):
            noise = torch.randn(shape, generator=draws).to(args.device)
            obs = dict(obs_of(k))
            obs["leftover"] = left[:, args.infer_delay : args.infer_delay + horizon, width:]
            obs["horizon"] = np.full(1, obs["leftover"].shape[1])
            model.rtc_processor, graphed["now"] = theirs, False
            first = predict(dict(obs), noise=noise.clone())
            for name, step, graph in others:
                model.rtc_processor, graphed["now"] = step, graph
                gap = np.abs(first - predict(dict(obs), noise=noise.clone()))
                parts = {"arm_rad": gap[..., :6], "jaw": gap[..., 6], "normalized": gap[..., 7:]}
                for part, values in parts.items():
                    key = f"{name}_{part}_max_abs"
                    worst[key] = max(worst.get(key, 0.0), float(values.max()))
            left = first  # the next comparison's leftover is this chunk's
        clock.take()
        same = {"chunks": args.same_chunks, **worst}
    stages = summary(forwards)
    info = {
        "label": args.label,
        "checkpoint": args.checkpoint,
        "forwards": len(forwards),
        "inference": inference,
        "rtc": args.rtc,
        "infer_delay": args.infer_delay if args.rtc else 0,
        "horizon": horizon if args.rtc else 0,
        "compile": args.compile,
        "period_ms": args.period_ms,
        "dtypes": dtypes(policy),
        "torch": torch.__version__,
        "gpu_peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None,
        "stages_ms": stages,
        "rtc_closed": args.rtc_closed,
        "stages_ms_lerobot_step": summary(
            [f for f in forwards if not f["closed"] and not f["graph"]]
        )
        or None,
        "stages_ms_closed_step": summary([f for f in forwards if f["closed"]]) or None,
        "graph": args.graph,
        "stages_ms_graph": summary([f for f in forwards if f["graph"]]) or None,
        "graph_record": {k: replay[k] for k in ("replays", "plain", "off")} if replay else None,
        "same_chunk": same,
        "bar_ms": args.bar_ms,
    }
    if args.out:
        with open(args.out, "w") as f:
            json.dump({**info, "per_forward_ms": forwards}, f)
    return args.bar_ms is None or stages["total"]["p99"] <= args.bar_ms, info


def main() -> int:
    parser = TokenArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", required=True, help="a pi05 pretrained_model directory")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--forwards", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--obs", help="a file of pi05_parity.py obs (default: noise pictures)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--vision_autocast", action="store_true")
    parser.add_argument("--num_steps", type=int, help="flow steps a forward (the checkpoint's)")
    parser.add_argument("--rtc", choices=("guided", "trained"))
    parser.add_argument("--infer_delay", type=int, default=12, help="D of --rtc")
    parser.add_argument("--horizon", type=int, help="the leftover's rows under --rtc")
    parser.add_argument("--compile", help="a torch.compile mode for sample_actions")
    parser.add_argument("--period_ms", type=float, default=0.0, help="start to start; 0: at once")
    parser.add_argument(
        "--rtc_closed",
        choices=("on", "alternate"),
        help="under --rtc guided, the step of rtc_closed.py: on every forward, or every second",
    )
    parser.add_argument(
        "--graph",
        choices=("on", "alternate"),
        help="under --rtc guided, the forward that pi05_graph.py replays: on every forward, or "
        "on every second one (every third with --rtc_closed alternate)",
    )
    parser.add_argument(
        "--same_chunks",
        type=int,
        default=5,
        help="chunks compared on one noise (--rtc_closed, --graph)",
    )
    parser.add_argument("--label", default="", help="free text for the record")
    parser.add_argument("--bar_ms", type=float, help="fail when total's p99 is over it")
    parser.add_argument(
        "--out",
        help="JSON file with the summary and every forward, each with its start as a Unix time",
    )
    args = parser.parse_args()
    if args.forwards < 1 or args.warmup < 0:
        parser.error("--forwards must be at least 1 and --warmup at least 0")
    if args.num_steps is not None and args.num_steps < 1:
        parser.error(f"--num_steps must be at least 1, got {args.num_steps}")
    if args.rtc and args.infer_delay < 1:
        parser.error(f"--rtc needs --infer_delay of at least 1, got {args.infer_delay}")
    if args.horizon is not None and (not args.rtc or args.horizon < 1):
        parser.error("--horizon goes with --rtc and is at least 1")
    if (args.rtc_closed or args.graph) and (args.rtc != "guided" or args.compile):
        parser.error("--rtc_closed and --graph go with --rtc guided and without --compile")
    if args.same_chunks < 0:
        parser.error(f"--same_chunks must not be negative, got {args.same_chunks}")
    if args.period_ms < 0:
        parser.error(f"--period_ms must not be negative, got {args.period_ms}")
    try:
        ok, info = run(args)
    except KeyboardInterrupt:
        print("STAGES_FAIL " + json.dumps({"reason": "interrupted"}), flush=True)
        return 1
    except Exception as err:  # noqa: BLE001 -- any failure must become STAGES_FAIL
        traceback.print_exc()
        reason = f"{type(err).__name__}: {err}"
        print("STAGES_FAIL " + json.dumps({"reason": reason}), flush=True)
        return 1
    print(("STAGES_OK " if ok else "STAGES_FAIL ") + json.dumps(info), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    os._exit(main())
