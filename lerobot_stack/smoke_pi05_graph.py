"""A first capture and replay of ``pi05_graph`` on a GPU, on a small random pi0.5.

    env -u LD_LIBRARY_PATH lerobot_stack/.venv-pi/bin/python lerobot_stack/smoke_pi05_graph.py \\
        --device cuda --power_cap_w 400 --failed_capture --out SMOKE.json

It loads no checkpoint and reads no picture: the model has pi0.5's widths at ``--depth`` layers
with random weights, and every input is noise. So it says nothing about a real forward's time.
It says whether a capture and a replay work on this GPU at all, whether the replayed chunk is
LeRobot's, and what a failed check and a failed capture leave behind. All in this one process:

1. LeRobot's own guided forward on ``--calls`` inputs, twice (what two runs of it differ by),
   and the same inputs with the closed step of ``rtc_closed``.
2. ``pi05_graph``: the first call checks and records, the next ones replay, two passes over the
   inputs. Each chunk is compared with LeRobot's on the same noise and leftover. Then one replay
   from another thread, as a policy server with a forward thread replays a graph that its main
   thread recorded at load (``graph_thread_max_abs``).
3. A forward whose check must fail, because its recorded part reads a value back to the host.
   The plain forward has to serve it, the graph of step 2 has to replay as before, and a forward
   that draws its own noise has to run.
4. With ``--failed_capture``, last: a capture that must fail after a clean check, because the
   read happens only while the stream records. ``CaptureFailed`` has to be raised. Then one
   plain forward and one replay of step 2's graph are tried, and what each does is recorded:
   that is what a process is left with after a failed capture. The process ends either way.

Steps 3 and 4 need CUDA and are skipped without it; steps 1 and 2 then compare ``_run`` as it
stands, as ``test_pi05_graph.py`` does.

``--power_cap_w W`` reads the GPUs' power limit from ``nvidia-smi`` first and refuses to start
over W. ``--budget_s`` ends the process after that many seconds, whatever it is doing.

Prints GRAPH_SMOKE_OK or GRAPH_SMOKE_FAIL with a JSON record on every exit path and exits
through os._exit. OK means: the graph replayed every call of step 2 with LeRobot's chunk (within
what two runs of LeRobot differ by, or ``--tolerance``), step 3 fell back and harmed nothing,
and step 4, if asked for, raised ``CaptureFailed``.
"""

import argparse
import concurrent.futures
import copy
import json
import os
import subprocess
import threading
import time
import traceback
import types

TOKENS = 128
ROWS, WIDTH, LEFT_ROWS = 50, 32, 25


class TokenArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        print("GRAPH_SMOKE_FAIL " + json.dumps({"reason": f"usage: {message}"}), flush=True)
        os._exit(2)


def power_limits_w(run=subprocess.run) -> list[float]:
    """Each GPU's power limit in W, as ``nvidia-smi`` reports it."""
    query = ["nvidia-smi", "--query-gpu=power.limit", "--format=csv,noheader,nounits"]
    out = run(query, check=True, capture_output=True, text=True, timeout=30)
    return [float(line) for line in out.stdout.split("\n") if line.strip()]


def small_policy(device: str, depth: int, dtype):
    """A PI05Policy with pi0.5's widths at ``depth`` layers, random weights, guided RTC on."""
    import torch
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.pi05 import modeling_pi05
    from lerobot.policies.pi05.configuration_pi05 import PI05Config
    from lerobot.policies.rtc.configuration_rtc import RTCConfig

    def small(variant):
        width, mlp = (2048, 512) if variant == "gemma_2b" else (1024, 256)
        return modeling_pi05.GemmaConfig(
            width=width, depth=depth, mlp_dim=mlp, num_heads=8, num_kv_heads=1, head_dim=256
        )

    before = modeling_pi05.get_gemma_config
    modeling_pi05.get_gemma_config = small
    try:
        torch.manual_seed(0)
        picture = PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224))
        config = PI05Config(
            input_features={
                "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(23,)),
                "observation.images.a": picture,
                "observation.images.b": picture,
            },
            output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))},
            device="cpu",
            tokenizer_max_length=TOKENS,
            dtype=dtype,
        )
        config.rtc_config = RTCConfig(enabled=True, execution_horizon=LEFT_ROWS)
        policy = modeling_pi05.PI05Policy(config)
    finally:
        modeling_pi05.get_gemma_config = before
    policy.requires_grad_(False)
    policy.to(device)
    policy.eval()
    return policy


def row(seed: int, device: str, delay: int):
    """One call's inputs, all noise: two pictures, a prompt of some valid tokens, the chunk's
    noise and a leftover."""
    import torch

    draws = torch.Generator().manual_seed(seed)
    images = [torch.rand(1, 3, 224, 224, generator=draws) * 2 - 1 for _ in range(2)]
    seen = [torch.ones(1, dtype=torch.bool) for _ in images]
    tokens = torch.randint(0, 257152, (1, TOKENS), generator=draws)
    valid = torch.zeros(1, TOKENS, dtype=torch.bool)
    valid[:, : 96 + 8 * (seed % 4)] = True
    noise = torch.randn(1, ROWS, WIDTH, generator=draws)
    left = torch.randn(1, LEFT_ROWS, WIDTH, generator=draws) * 0.5
    to = lambda value: value.to(device)
    guide = {"inference_delay": delay, "prev_chunk_left_over": to(left)}
    return [to(i) for i in images], [to(s) for s in seen], to(tokens), to(valid), to(noise), guide


def with_reads(model, when):
    """(a copy of ``model`` whose last projection reads a value back to the host when ``when()``
    says so, that projection). The copy has its own table of modules, so ``model`` keeps its
    own projection; every weight is shared."""
    import torch

    class Reads(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner, self.reads = inner, 0

        def forward(self, x):
            out = self.inner(x)
            if when():
                self.reads += 1
                out.float().sum().item()
            return out

    reading = copy.copy(model)
    reading._modules = dict(model._modules)
    reading.action_out_proj = Reads(model.action_out_proj)
    return reading, reading.action_out_proj


def run(args, info: dict) -> bool:
    """Fills ``info`` as it goes, so that a run cut short still reports what it saw."""
    import torch

    import pi05_graph
    import rtc_closed

    cuda = args.device.startswith("cuda")
    wait = torch.cuda.synchronize if cuda else lambda: None
    dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]
    info.update(torch=torch.__version__, device=args.device, dtype=args.dtype, depth=args.depth)
    if cuda:
        info["gpu"] = torch.cuda.get_device_name(0)
    model = small_policy(args.device, args.depth, dtype).model
    rows = [row(seed, args.device, args.infer_delay) for seed in range(1, args.calls + 1)]
    times = {}

    def forward(sample_actions, inputs, name, own_noise=False):
        images, seen, tokens, valid, noise, guide = inputs
        noise = {} if own_noise else {"noise": noise.clone()}
        wait()
        started = time.perf_counter()
        with torch.no_grad():
            chunk = sample_actions(
                images, seen, tokens, valid, num_steps=args.num_steps, **noise, **guide
            )
        wait()
        times.setdefault(name, []).append((time.perf_counter() - started) * 1e3)
        return chunk.to("cpu", torch.float32)

    def gap(ours, theirs):
        return max(float((a - b).abs().max()) for a, b in zip(ours, theirs, strict=True))

    def median_ms():
        return {name: round(sorted(ms)[len(ms) // 2], 2) for name, ms in times.items()}

    # 1. LeRobot's own forward, twice, and the closed step
    lerobots = [forward(model.sample_actions, inputs, "lerobot") for inputs in rows]
    again = [forward(model.sample_actions, inputs, "lerobot") for inputs in rows]
    closed = copy.copy(model)
    closed.rtc_processor = rtc_closed.install(copy.copy(model.rtc_processor))
    closed_chunks = [forward(closed.sample_actions, inputs, "closed") for inputs in rows]
    info["lerobot_twice_max_abs"] = gap(again, lerobots)
    info["closed_max_abs"] = gap(closed_chunks, lerobots)
    info["finite"] = all(bool(torch.isfinite(chunk).all()) for chunk in lerobots)

    # 2. the graph: the first call checks and records, the next ones replay
    graphed = copy.copy(model)
    record = pi05_graph.install(types.SimpleNamespace(model=graphed))
    state = lambda r: {"off": r["off"], "replays": r["replays"], "plain": r["plain"]}
    try:
        chunks = [forward(graphed.sample_actions, inputs, "graph") for inputs in rows]
        chunks += [forward(graphed.sample_actions, inputs, "graph") for inputs in rows]
        info["graph"] = {**state(record), "recorded": record["graph"] is not None}
        with concurrent.futures.ThreadPoolExecutor(1) as other:  # not the recording thread
            threaded = other.submit(forward, graphed.sample_actions, rows[0], "thread").result()
    finally:
        info.setdefault("graph", {**state(record), "recorded": record["graph"] is not None})
        info["graph"]["replays_with_thread"] = record["replays"]
    info["graph_max_abs"] = gap(chunks, lerobots + lerobots)
    info["graph_thread_max_abs"] = gap([threaded], lerobots[:1])
    info["ms_small_model"] = median_ms()
    allowed = max(info["lerobot_twice_max_abs"], args.tolerance)
    ok = (
        info["finite"]
        and record["off"] is None
        and record["replays"] == 2 * len(rows) + 1
        and record["plain"] == 0
        and info["graph_max_abs"] <= allowed
        and info["graph_thread_max_abs"] <= allowed
        and (record["graph"] is not None or not cuda)
    )
    if not cuda:
        info["failed_check"] = info["failed_capture"] = "skipped: no CUDA"
        return ok

    # 3. a check that must fail: the plain forward serves, and nothing else is harmed
    step = info["failed_check"] = {}
    try:
        reading, reads = with_reads(model, lambda: True)
        failed = pi05_graph.install(types.SimpleNamespace(model=reading))
        served = forward(reading.sample_actions, rows[0], "failed_check")
        step.update(state(failed), reads=reads.reads)
        step["served_max_abs"] = gap([served], lerobots[:1])
        step["sync_debug_mode_after"] = int(torch.cuda.get_sync_debug_mode())
        replayed = forward(graphed.sample_actions, rows[-1], "graph")
        step["graph_after_max_abs"] = gap([replayed], lerobots[-1:])
        own = forward(model.sample_actions, rows[0], "lerobot", own_noise=True)
        step["own_noise_finite"] = bool(torch.isfinite(own).all())
        step["ok"] = (
            str(failed["off"]).startswith("check: ")
            and failed["plain"] == 1
            and step["served_max_abs"] <= allowed
            and step["graph_after_max_abs"] <= allowed
            and step["own_noise_finite"]
            and step["sync_debug_mode_after"] == 0
        )
    except Exception as err:  # noqa: BLE001 -- the record says what this step did
        traceback.print_exc()
        step.update(error=f"{type(err).__name__}: {err}", ok=False)
    ok = ok and step["ok"]
    info["gpu_peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    if not args.failed_capture:
        info["failed_capture"] = "not asked for"
        return ok

    # 4. a capture that must fail after a clean check; the process is not served from afterwards
    step = info["failed_capture"] = {}
    try:
        recording = lambda: (
            torch.cuda.get_sync_debug_mode() == 0 and torch.cuda.is_current_stream_capturing()
        )
        reading, reads = with_reads(model, recording)
        failed = pi05_graph.install(types.SimpleNamespace(model=reading))
        try:
            forward(reading.sample_actions, rows[0], "failed_capture")
            step["raised"] = None
        except pi05_graph.CaptureFailed as err:
            step["raised"] = f"CaptureFailed: {err}"
        step.update(state(failed), reads=reads.reads)
        for name, call in (
            ("plain_forward_after", lambda: forward(model.sample_actions, rows[0], "after", True)),
            ("graph_replay_after", lambda: forward(graphed.sample_actions, rows[0], "after")),
        ):
            try:
                step[name] = "ran" if bool(torch.isfinite(call()).all()) else "ran, not finite"
            except Exception as err:  # noqa: BLE001 -- what a failed capture leaves is the finding
                step[name] = f"{type(err).__name__}: {err}"
        step["ok"] = step["raised"] is not None and str(failed["off"]).startswith("capture: ")
    except Exception as err:  # noqa: BLE001 -- the record says what this step did
        traceback.print_exc()
        step.update(error=f"{type(err).__name__}: {err}", ok=False)
    return ok and step["ok"]


def main() -> int:
    parser = TokenArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--depth", type=int, default=2, help="layers of each of the two models")
    parser.add_argument("--calls", type=int, default=3, help="inputs; each is replayed twice")
    parser.add_argument("--num_steps", type=int, default=5)
    parser.add_argument("--infer_delay", type=int, default=6)
    parser.add_argument("--tolerance", type=float, default=0.0, help="largest chunk difference")
    parser.add_argument("--power_cap_w", type=float, help="refuse a GPU power limit over it")
    parser.add_argument("--failed_capture", action="store_true", help="step 4, the last one")
    parser.add_argument("--budget_s", type=float, default=600.0, help="end the process after it")
    parser.add_argument("--out", help="JSON file with the record")
    args = parser.parse_args()
    if args.depth < 1 or args.calls < 1 or args.num_steps < 1:
        parser.error("--depth, --calls and --num_steps are at least 1")
    if not 1 <= args.infer_delay < LEFT_ROWS:
        parser.error(f"--infer_delay is in [1, {LEFT_ROWS - 1}]")
    if args.tolerance < 0 or args.budget_s <= 0:
        parser.error("--tolerance must not be negative and --budget_s must be positive")
    info = {}

    def end(token: str, code: int) -> int:
        if args.out:
            with open(args.out, "w") as f:
                json.dump(info, f)
        print(f"{token} " + json.dumps(info), flush=True)
        return code

    def out_of_time():
        info["reason"] = f"not done after {args.budget_s:g} s"
        os._exit(end("GRAPH_SMOKE_FAIL", 1))

    watch = threading.Timer(args.budget_s, out_of_time)
    watch.daemon = True
    watch.start()
    try:
        if args.power_cap_w is not None:
            info["power_limits_w"] = power_limits_w()
            if not info["power_limits_w"] or max(info["power_limits_w"]) > args.power_cap_w:
                info["reason"] = f"a GPU's power limit is over the cap of {args.power_cap_w:g} W"
                return end("GRAPH_SMOKE_FAIL", 1)
        ok = run(args, info)
    except KeyboardInterrupt:
        info["reason"] = "interrupted"
        return end("GRAPH_SMOKE_FAIL", 1)
    except Exception as err:  # noqa: BLE001 -- any failure must become GRAPH_SMOKE_FAIL
        traceback.print_exc()
        info["reason"] = f"{type(err).__name__}: {err}"
        return end("GRAPH_SMOKE_FAIL", 1)
    finally:
        watch.cancel()
    return end("GRAPH_SMOKE_OK" if ok else "GRAPH_SMOKE_FAIL", 0 if ok else 1)


if __name__ == "__main__":
    os._exit(main())
