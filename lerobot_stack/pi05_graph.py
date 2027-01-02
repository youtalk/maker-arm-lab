"""A guided pi0.5 forward replayed as one CUDA graph (LeRobot 0.7.1, ``PI05Pytorch``).

A forward of one row is some thousands of small GPU calls: the pictures through the vision
tower, the prefix through 18 layers, then every flow step through the action expert's 18. The
host launches each of them, and on a small board those launches are a large part of the forward's
time. A CUDA graph records the calls once and replays them with one launch: the same kernels on
the same values.

``install`` replaces ``policy.model.sample_actions``. A call it can replay (one row, guided RTC
with a leftover, 4D pictures, the step count and the shapes of the first such call) goes through
``_run``, which is LeRobot's ``sample_actions`` written over fixed tensors: the embedding of the
prefix without the masks that LeRobot builds on the host, the prefix pass, and the flow loop
with the guided step in the closed form of ``rtc_closed``. Every other call goes to LeRobot's
``sample_actions`` unchanged, and so does every call after a capture that failed. On a device
without CUDA ``_run`` executes as it stands, which is how the tests compare it with LeRobot.

Nothing inside ``_run`` may read a value back to the host or move one to the device: either
synchronizes the stream, and that invalidates a capture. So the masks, the positions, the
guidance weights and the noise are made before it and copied into its tensors. That holds for a
flow step's masks too: LeRobot's ``embed_suffix`` builds them from a host number in either of its
branches (``att_masks[0] = 1`` is a copy from the host as well), so ``_run`` takes from it only
the embedding and gets the step's mask and positions ready-made.

A capture that fails leaves PyTorch's allocator, its random generator and the current stream in
the capture's state, and the process is not fit to serve from any more. So ``install`` begins no
capture that it can see failing: one pass of ``_run`` goes first under
``torch.cuda.set_sync_debug_mode("error")``, which raises at a synchronizing call with that
call's own traceback and harms nothing. If that pass raises, the plain forward serves. If a
capture fails after a clean pass, ``CaptureFailed`` is raised for the caller to end the process.
Record a graph at load, never in a rollout, and before another thread uses the GPU: the check's
mode is one value for the whole process, so a thread that reads a GPU value meanwhile raises too.

``at_load`` is the way of a server: it records at once, on a forward that the server makes up,
holds one replay against LeRobot's forward, and raises where no graph serves, so that a server
named after the graph never serves without one.

``test_pi05_graph_trace.py`` lists, without a GPU, each operation of the recorded part that joins
the host and the device; it finds none but copies of empty tensors.
"""

import logging

import rtc_closed

logger = logging.getLogger(__name__)


class CaptureFailed(RuntimeError):
    """A capture failed after a clean synchronization check: end the process, do not serve on."""


class NoGraph(RuntimeError):
    """No graph serves after ``at_load``: the forward is not one that a graph replays, a call in it
    synchronizes the stream, or a replay gave another chunk than LeRobot's forward."""


WARM_UPS = 3
"""Plain passes of ``_run`` before the capture, the last two on the stream that the capture
then records on: whatever a library sets up at its first use on a stream (cuDNN, for the image
encoder's convolution) is done there before the capture begins."""


def install(policy):
    """``policy`` (a PI05Policy with guided RTC) with ``sample_actions`` replayed where it can be.
    Returns the record of the replay: the counts ``replays`` and ``plain``, and ``off``, the
    reason why no graph serves (None while one does or may)."""
    import torch
    import torch.nn.functional as F
    from lerobot.policies.common.vla_utils import (
        clone_past_key_values,
        create_sinusoidal_pos_embedding,
        make_att_2d_masks,
    )

    model = policy.model
    tower = model.paligemma_with_expert
    plain = model.sample_actions
    record = {"graph": None, "static": None, "out": None, "off": None, "replays": 0, "plain": 0}
    weights_of = {}

    def velocity(static, cache, x_t, stamp):
        """LeRobot's ``denoise_step`` with its masks and positions taken from ``static``."""
        time = create_sinusoidal_pos_embedding(
            stamp,
            model.action_in_proj.out_features,
            min_period=model.config.min_period,
            max_period=model.config.max_period,
            device=stamp.device,
        ).type(dtype=stamp.dtype)
        actions = model.action_in_proj(x_t)
        cond = F.silu(model.time_mlp_out(F.silu(model.time_mlp_in(time))))
        tower.gemma_expert.model.config._attn_implementation = "eager"
        out, _ = tower.forward(
            attention_mask=static["step_mask"],
            position_ids=static["step_positions"],
            past_key_values=clone_past_key_values(cache),
            inputs_embeds=[None, actions],
            use_cache=False,
            adarms_cond=[None, cond],
        )
        rows = out[1][:, -model.config.chunk_size :].to(dtype=torch.float32)
        return model.action_out_proj(rows)

    def _run(static, steps):
        """LeRobot's guided ``sample_actions`` over the tensors of ``static``."""
        pictures = tower.embed_image(static["pictures"])
        words = tower.embed_language_tokens(static["tokens"])
        prefix = torch.cat([*torch.chunk(pictures, record["views"], dim=0), words], dim=1)
        tower.paligemma.model.language_model.config._attn_implementation = "eager"
        _, cache = tower.forward(
            attention_mask=static["mask"],
            position_ids=static["positions"],
            past_key_values=None,
            inputs_embeds=[prefix, None],
            use_cache=True,
        )
        x_t = static["noise"]
        dt = -1.0 / steps
        for step in range(steps):
            time = 1.0 + step * dt
            stamp = torch.full((x_t.shape[0],), time, dtype=torch.float32, device=x_t.device)
            v_t = velocity(static, cache, x_t, stamp)
            x1_t = x_t - time * v_t
            err = (static["left"] - x1_t) * static["weights"]
            v_t = v_t - static["gains"][step] * err
            x_t = x_t + dt * v_t
        return x_t

    def first(images, img_masks, tokens, masks, noise, steps):
        """What the first call fixes: LeRobot's own prefix gives the widths and the mask's type,
        and its own suffix the two masks of a flow step, which are the same at every step."""
        prefix, pad, _ = model.embed_prefix(images, img_masks, tokens, masks)
        stamp = torch.ones(noise.shape[0], dtype=torch.float32, device=noise.device)
        _, suffix_pad, suffix_att, _ = model.embed_suffix(noise, stamp)
        config = model.rtc_processor.rtc_config
        times = [1.0 + step * (-1.0 / steps) for step in range(steps)]
        record.update(
            steps=steps,
            views=len(images),
            per_view=(pad.shape[1] - masks.shape[1]) // len(images),
            mask_dtype=prefix.dtype if model.use_typed_attention_masks else None,
            suffix_pad=suffix_pad,
            suffix_2d=make_att_2d_masks(suffix_pad, suffix_att),
            gains=[rtc_closed.guidance_weight(config, t).to(tokens.device) for t in times],
        )

    def values(images, img_masks, tokens, masks, noise, guide):
        """This call's values: all that the host builds for LeRobot's forward."""
        device = tokens.device
        wide = [mask[:, None].expand(mask.shape[0], record["per_view"]) for mask in img_masks]
        pad = torch.cat([*wide, masks], dim=1)
        attend = torch.zeros(pad.shape, dtype=torch.bool, device=device)
        mask = model._prepare_attention_masks_4d(
            make_att_2d_masks(pad, attend), dtype=record["mask_dtype"]
        )
        processor = model.rtc_processor
        left = guide["prev_chunk_left_over"]
        horizon = guide.get("execution_horizon")
        if horizon is None:
            horizon = processor.rtc_config.execution_horizon
        horizon = min(horizon, left.shape[-2])
        key = (guide["inference_delay"], horizon, noise.shape[1], device)
        if key not in weights_of:
            weights = processor.get_prefix_weights(
                guide["inference_delay"], horizon, noise.shape[1]
            )
            weights_of[key] = weights.to(device).unsqueeze(0).unsqueeze(-1)
        # a flow step's mask and positions, by the lines of LeRobot's ``denoise_step``
        suffix_pad, suffix_2d = record["suffix_pad"], record["suffix_2d"]
        over_prefix = pad[:, None, :].expand(pad.shape[0], suffix_pad.shape[1], pad.shape[1])
        step_mask = model._prepare_attention_masks_4d(torch.cat([over_prefix, suffix_2d], dim=2))
        step_positions = torch.sum(pad, dim=-1)[:, None] + torch.cumsum(suffix_pad, dim=1) - 1
        return {
            "pictures": torch.cat(images, dim=0),
            "tokens": tokens,
            "mask": mask,
            "positions": torch.cumsum(pad, dim=1) - 1,
            "step_mask": step_mask,
            "step_positions": step_positions,
            "noise": noise,
            "left": rtc_closed.padded_leftover(left, noise),
            "weights": weights_of[key],
        }

    def checked(static, steps):
        """One pass of ``_run`` that raises at a call which synchronizes the stream."""
        before = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            _run(static, steps)
        finally:
            torch.cuda.set_sync_debug_mode(before)

    def capture(static, steps):
        """The graph of ``_run`` and its output tensor, after the warm-up passes."""
        for _ in range(WARM_UPS - 2):
            _run(static, steps)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                _run(static, steps)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):  # not PyTorch's own, which no pass has used
            out = _run(static, steps)
        return graph, out

    def causes(err):
        """``err`` and what it was raised over: the first error of a capture is the last here."""
        chain = []
        while err is not None:
            chain.append(f"{type(err).__name__}: {err}")
            err = err.__cause__ or err.__context__
        return " <- ".join(chain)

    def sample_actions(
        images,
        img_masks,
        tokens,
        masks,
        states=None,
        state_masks=None,
        noise=None,
        num_steps=None,
        **guide,
    ):
        def as_before():
            record["plain"] += 1
            return plain(
                images, img_masks, tokens, masks, states, state_masks, noise, num_steps, **guide
            )

        steps = model.config.num_inference_steps if num_steps is None else num_steps
        processor = model.rtc_processor
        replayable = (
            record["off"] is None
            and not model.training
            and guide.get("prev_chunk_left_over") is not None
            and guide.get("inference_delay") is not None
            and processor is not None
            and model._rtc_enabled()
            and getattr(processor.rtc_config, "mode", "guided") == "guided"
            and not processor.is_debug_enabled()
            and states is None
            and getattr(model, "proprio_history_proj", None) is None
            and tokens.shape[0] == 1
            and all(image.ndim == 4 for image in images)
            and all(mask.ndim == 1 for mask in img_masks)
            and len({tuple(image.shape) for image in images}) == 1
            and record.get("steps", steps) == steps
        )
        if not replayable:
            return as_before()
        device = tokens.device
        if noise is None:
            shape = (1, model.config.chunk_size, model.config.max_action_dim)
            noise = model.sample_noise(shape, device)
        else:
            noise = noise.to(device=device, dtype=torch.float32)
        if record["static"] is None:
            first(images, img_masks, tokens, masks, noise, steps)
            now = values(images, img_masks, tokens, masks, noise, guide)
            record["static"] = {name: value.clone() for name, value in now.items()}
            record["static"]["gains"] = record["gains"]
        else:
            now = values(images, img_masks, tokens, masks, noise, guide)
            static = record["static"]
            if any(now[name].shape != static[name].shape for name in now):
                return as_before()  # another prompt width or chunk: not the recorded forward
            for name, value in now.items():
                static[name].copy_(value)
        static = record["static"]
        if device.type != "cuda":  # no graph to record: the same function, as it stands
            record["replays"] += 1
            return _run(static, steps)
        if record["graph"] is None:
            try:
                checked(static, steps)
            except Exception as err:
                record["off"] = "check: " + causes(err)
                logger.warning(
                    "pi05_graph: no graph (%s); the plain forward serves",
                    record["off"],
                    exc_info=True,
                )
                return as_before()
            try:
                record["graph"], record["out"] = capture(static, steps)
            except Exception as err:
                record["off"] = "capture: " + causes(err)
                logger.exception("pi05_graph: the capture failed (%s)", record["off"])
                raise CaptureFailed(record["off"]) from err
        record["graph"].replay()
        record["replays"] += 1
        return record["out"].clone()

    model.sample_actions = sample_actions
    return record


def at_load(policy, forward, tolerance=1e-4):
    """Records the graph now and holds one replay against LeRobot's forward. Returns ``install``'s
    record, with ``load_max_abs``.

    ``forward(seed)`` runs one guided forward of the caller, on an observation, a leftover and a
    noise that it draws from ``seed``, and returns the chunk as an array. Its first call records:
    the synchronization check, the warm-up passes, the capture and a first replay. Then a second
    observation goes through a replay and through LeRobot's ``sample_actions``, and the two chunks
    may differ by ``tolerance`` at most (they were equal to the bit on every GPU so far): a replay
    that did not take its inputs from the call would show here.

    Raises ``NoGraph`` where no graph serves or the chunks differ, and ``CaptureFailed`` passes
    through. On either the caller ends the process before it serves. Call it at load, before
    another thread uses the GPU."""
    import numpy as np

    model = policy.model
    plain = model.sample_actions
    record = install(policy)
    replayed = model.sample_actions
    forward(0)
    if record["off"] is not None:
        raise NoGraph(record["off"])
    if record["replays"] != 1:
        raise NoGraph("the forward at load is not one that a graph replays")
    ours = np.asarray(forward(1))
    if record["replays"] != 2:
        raise NoGraph("a second forward at load was not replayed: its shapes are not the first's")
    model.sample_actions = plain
    try:
        theirs = np.asarray(forward(1))
    finally:
        model.sample_actions = replayed
    record["load_max_abs"] = float(np.abs(ours - theirs).max())
    if not record["load_max_abs"] <= tolerance:
        raise NoGraph(
            f"a replay differs from LeRobot's forward by {record['load_max_abs']:.3g} at load"
        )
    return record
