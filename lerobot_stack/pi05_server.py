"""Shared pi0.5 policy server (MS7h design 7.3): one pi05 copy serves many read lanes.

The lanes are the unchanged REQ clients of the ACT server (policy_client.ServerPolicy, core.loop):
the wire format is policy_protocol.py's, on a ZMQ ROUTER socket that sees one identity a lane.
Each lane keeps its own action queue per env row and its own warp, as the ACT server's
ActionQueues does. The loop drains every request that has arrived, answers the lanes whose queue
still holds an action, and runs one forward over the rows of every lane whose queue is empty (or
whose replan flag is set), so the lanes that wait on a forward share it. The server builds the
23-wide pi05 state from the request's state and context with derive_vla_dataset.derived_state,
the camera roll wrapped exactly as the training data was, and writes derive_vla_dataset.TASK as
the prompt's task, so the clients send what they send to an ACT server with context.

Serving matches B's: the checkpoint's 50 actions a forward, open loop (no temporal ensembling),
its 10 flow steps, and --action_warp (1.5 for the reads). Two sampling switches serve the jaw
test of the MS7h pi0.5 recipe: --num_steps sets the flow steps a forward, and --noise_scale S
starts the flow from S * N(0, I), so 0 gives deterministic chunks. At their defaults (the
checkpoint's steps, 1.0) sample_actions gets no extra argument and draws its own noise. Zero
noise leaves V parked at a cycle start (h_V30kM2k_z0_a, 2026-10-08), so --still_noise_scale S2
samples each still row of a forward once more, from S2 * N(0, I), in one forward over those
rows, and serves that chunk instead (``still_rows``). Zero noise also removes V's re-open after
its own close, so --jaw_noise_scale J multiplies the jaw column of every initial noise (a
resample's too) by J and keeps the arm's noise. J = 0 never closes the jaws in the loop (a read of
2026-10-08): the jaw column's own noise, drawn anew at each of the 50 timesteps, decides each
close and each re-open, so --jaw_noise_shared draws that column once a row and holds it over the
chunk. The policy id is ``pi05:<checkpoint>`` plus ``+warp<X>``, ``+steps<N>``, ``+noise<S>``
and ``+jawnoise<J>`` for each value off its default, ``+jawshared`` with the shared jaw draw on,
and ``+still<S2>r<E>o<F>`` with the rule on, so the read cache never mixes it with an ACT read or
another sampling. The shared draw misses closes (an offline test on M2k, 2026-10-08: 0.69 of the
chunks close against 0.98), so --jaw_latch L filters each chunk instead (``latch_jaw``, before
the warp): after a close, the next L jaw commands stay at most the close's. The teacher's labels
never re-open within 10 frames of a close (0 of 46,669), and V's chunks sampled before a close
re-open within 10 actions of their own close in 29 % (29-31 % in the loop). Its policy id part
is ``+latch<L>``, after the still part. S * J ties the jaw's noise to the call's scale: at
S = 0.01 and J = 100, a still resample at S2 = 1 draws the jaw at 100. So --jaw_noise_abs A
draws the jaw column of every initial noise from A * N(0, 1), whatever the call's scale (the arm
keeps its own), with J = 1 and no shared draw. Its policy id part is ``+jawabs<A>``, after
``+jawshared``. At zero arm noise V hovers still after a missed grasp, and a one-chunk redraw
does not help: the next forward at zero
arm noise goes back to the hover. So the heap loop's ``retry_noise_at`` flags a row that started to
hover for the rest of its cycle, and --retry_noise_scale S forwards each row whose retry flag is
set with its arm noise at S in place of --noise_scale, in a forward of their own; the jaw keeps its
own rules, and the still rule and the latch apply as before. Its policy id part is ``+retry<S>``,
right after the sampling parts.
MS7j: --infer_delay D emulates the real arm's inference delay (``policy_server.DelayLine``): a
lane's chunk arrives D control steps after its observation, without its first D actions, retry
forwards and still resamples included. D must be shorter than the warped chunk. Its policy id part
is ``+delay<D>``, and the inference block gains ``infer_delay``.
MS7k: --infer_delay_jitter J (J <= D) varies each chunk's delay in D - J to D + J, from a seeded
generator per lane row (``policy_server.DelayLine``). Only the arrival and the dropped first actions
follow the drawn delay: the forward rule and the RTC guidance keep D, which is all the server can
know. Its policy id part is ``+jitter<J>``, right after ``+delay<D>``, and the inference block
gains ``infer_delay_jitter``.
MS7j: --rtc adds LeRobot's real-time chunking (RTC) under that delay, at --action_warp 1.0 only,
so a queue row is a chunk row, and with D at most RTC_HORIZON. A lane forwards once its queue
holds RTC_HORIZON actions or fewer, and the forward passes inference_delay D, an
execution_horizon H and the leftover's first H rows. The leftover is what the lane still plays
from this call on, in the model's normalized output, before the postprocessor: its queue, and on
a queue shorter than D its last action repeated up to D rows, as the line repeats it until the
next chunk arrives. H is RTC_HORIZON cut to the leftover's length (LeRobot's RTCProcessor cuts
it so), so the guidance never pulls toward a padded row that the line does not play. A forward
on a replan flag guides only the D frozen rows (H = D), so a new target or a retry does not
follow the old chunk for RTC_HORIZON rows (ruling R31). The chunk still arrives D calls later
without its first D actions. Each queue row keeps its normalized twin for this, and the latch
holds the normalized jaw with the served one. Rows without a leftover (the first chunk after a
reset) forward apart, unguided, and so do the rows of each horizon. Retry forwards and still
resamples are guided like any forward. Each FORWARD line gains " rtc=H:N,...", the rows at each
horizon H (0: unguided). Its policy id part is ``+rtc``, last, and the inference block gains
``"rtc": RTC_HORIZON``. When the warped chunk minus D is RTC_HORIZON or shorter (n_action_steps
25, for example), each chunk arrival triggers the next forward at once, so a chunk plays only D
actions (a forward every D calls), where a chunked row at the same serving plays
n_action_steps - D. Neither the policy id nor the inference block records this cadence.
At that cadence the guidance ends where the played rows begin: they follow the picture of D steps
ago alone. In run 8 of the first arm (2026-12-31, D = 12) a carry began within those D steps, the next
chunk did not know it, and the hand turned back 67 mm. --eager, below, closes that gap.
--vision_autocast leaves LeRobot's bfloat16 autocast of the vision tower on (``load_pi05`` turns it
off). The actions change a little, so it is a serving of its own: the policy id gets ``+visbf16``
after ``+steps<N>``, and the inference block ``"vision_autocast": true``.
--rtc_closed computes --rtc's guided step in closed form (``rtc_closed.py``). LeRobot calls the
model before it marks x_t for autograd, so the correction that it takes from autograd is the error
itself, and the step needs no autograd at all. The chunk is the same to the bit, and a forward is
shorter: on a Jetson Thor by 8 ms of 214. The policy id gets ``+closed`` after ``+rtc``, and the
inference block ``"rtc_closed": true``.
--cuda_graph, with --rtc_closed, replays the guided forward of one row as one CUDA graph
(``pi05_graph.py``): the same kernels on the same values with one launch, so the same chunk, and on a
Jetson Thor a forward of 218 ms took 170. The graph is recorded at load, on a made-up observation,
before SERVER_READY and before the forward thread exists, and one replay is held against LeRobot's
forward there. A load that ends without a graph, or with a replay that differs, is a SERVER_FAIL: a
server of this name never serves without its graph. A forward with no leftover (a lane's first
chunk) and one of several rows are LeRobot's own, as without the flag. The policy id gets
``+cudagraph`` after ``+closed``, and the inference block ``"cuda_graph": true``. At a shutdown
request the server prints ``GRAPH replays=<n> plain=<m>``: the forwards replayed and those that
went to LeRobot's forward.
--background makes that delay real. The forward runs in a thread of its own while the lane plays
on, and its chunk arrives at the same call as under the emulation, so the arm of a real rig moves
through a forward and the simulator's read of the same D counts for it. A forward that is not
done D calls after its observation holds up that one reply, whose policy_ms is the wait. Each reply
says whether a forward still runs (``forward``), for a client whose camera looks share the GPU. One
client only, of one env. The policy id ends in ``+bg`` and the inference block gains
``"background": true``.
--eager starts the next forward as soon as a chunk arrived, however long the queue. With a checkpoint
of n_action_steps 50 and D = 12 each chunk then plays its actions 12 to 23, as with n_action_steps 25,
but the RTC guidance covers them: H is 25 instead of 13. ``+eager``, and ``"eager": true``.
--play_rows P, with --eager, lets a chunk play P actions (P at least D) before the next one takes
over: the next forward starts P - D steps after the chunk arrived. So a short D, which makes the
picture behind a chunk younger, need not replace the chunk as often. ``+play<P>``, and ``"play_rows"``.
MS7i Run A (the heap loop's ``--pi05_prompt``) sends each env's subtask id under the wire's
optional ``prompt`` key. The server reads a row's id only when it refills that row's queue, so a
new id between two refills changes nothing and never forces a replan: the chunk in play, its
latched jaw included, plays on (MS7i review C6). A refilled row's task is Run A's serving prompt
``train_pi05.prompt(3 * id + POSITIVE)``, which always ends in "Advantage: positive"; a row
without the key keeps derive_vla_dataset.TASK, so a request without it sends the bytes it sent
before. An id outside [0, 4) is bad_obs. The policy id does not change: the client's loop block
records the switch.
2026-10-05 on Machine A's RTX 5090, shared with ACT read servers, on a 50-step dry-run checkpoint:
one forward of 1 row took 172-207 ms, 3 rows 245-291 ms and 6 rows 346 ms, at 9.4 GiB peak.
Every forward prints "FORWARD t=S rows=N ms=T", S its start in Unix seconds (plus " retry=K", the
rows forwarded at the retry noise, with --retry_noise_scale on, " still=K", the rows resampled, with
the rule on, and " latched=K", the rows the latch changed, with it on), so a log holds its batch sizes
and times.

The checkpoint is a pretrained_model directory of a pi05 fine-tune on the derived dataset; its
action_space.json marker (the same walk as policy_server's) must say "absolute" and name the
gripper contract, because a pi05 run trains on whatever the dataset holds and a missing marker
would serve a continuous jaw gap as a binary sign.

Runs in lerobot_stack/.venv-pi (load_pi05 imports lerobot's pi05, which needs transformers):
    lerobot_stack/.venv-pi/bin/python lerobot_stack/pi05_server.py \\
        --checkpoint <run>/checkpoints/last/pretrained_model --port 30500 --action_warp 1.5
-> SERVER_READY {...} once bound, SERVER_FAIL on every failure.
"""

import argparse
import json
import os
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import zmq

from derive_vla_dataset import TASK, derived_state
from policy_protocol import (
    ACTION_SHAPE,
    CONTEXT_KEY,
    PLAY_ON_KEY,
    PROMPT_KEY,
    PROTOCOL_VERSION,
    REPLAN_KEY,
    RETRY_KEY,
    decode_frames,
    encode_frames,
    hello_reply,
    validate_obs,
)
from policy_server import (
    ACTION_WARP_MAX,
    ACTION_WARP_MIN,
    DelayLine,
    _read_action_space_marker,
    check_delay,
    warp_chunk,
)
from train_pi05 import PHRASES, POSITIVE, prompt

CONTEXT_DIM = 16
TOKENIZER = "tokenizer_processor"  # the registry name of lerobot's prompt tokenizer step
IMAGE_KEYS = {"wrist": "observation.images.wrist", "overhead": "observation.images.overhead"}
STILL_RAD = 0.15
"""rad: a chunk is still when the max over its served actions (before the warp) and the 6 arm
joints of |action - q_now| is under it, q_now the request's state[:, :6] (both URDF radians).
2026-10-08, that max on recorded chunks: corpus label chunks (derived dataset files 000-001,
1.79M frames, padded past the episode end as LeRobot pads) parked at the desk-box retreat point
with open jaws p50 0.028, p92 0.15 (n 31,497), and the chunks that leave it (> 4 cm) 0.297 at the
least (n 15,468); every other open-jaw frame under 0.15 (n 20,647) sits at retreat height (pick
z >= 0.10). The in-loop V30k trace (default noise, q_now taken as the last command): parked p50
0.087, p88 0.15 (n 647), leaving 0.211 at the least (n 9); the base yaw and the wrist roll make
most of a parked chunk's motion. No zero-noise parked chunk was recorded."""
STILL_OPEN = 0.9
"""A still row also has its jaws open: the request's state[:, 6] (the left jaw's opening
fraction, 1.0 fully open) is at least this, so a close, where the teacher holds the arm still,
is never resampled. 2026-10-08: the parked frames above read 0.9615 at the least (the trace's
measured gap 0.989), the jaw test's 400 frames at a close 0.548 at the most."""
JAW = 6
"""The jaw's column of the 7 actions, which the model samples normalized (per column) and padded
at the end to max_action_dim: the derived dataset's meta/info.json names the 6 URDF joints, then
gripper_gap_m. The checkpoint config names no action column (lerobot's PolicyFeature holds
a type and a shape), so load_pi05 checks only the 7-wide action."""
TARGET_WIDTH = 21
"""The derived state's target_width column (the 7 state columns, then the 16-wide
camera_box_target context, as meta/info.json names them): the grasp width in metres along the
closing axis, which the heap loop's close rule compares the jaw gap command with (a command under
it is a close); 0 with no target."""
JAW_FULL_GAP = 2 * 0.0524125
"""m: the jaw gap at state column 6 = 1.0, that column being the left jaw's opening fraction of
convert_to_lerobot's GRIPPER_TRAVEL (both jaws move alike; a test pins the copy)."""
RTC_HORIZON = 25
"""MS7j --rtc: a lane forwards at a queue of this many actions or fewer, and the guidance toward
the leftover reaches at most this far into the next chunk (LeRobot's execution_horizon), half the
checkpoint's 50-action chunk. When the warped chunk minus D is this or shorter (n_action_steps
25, for example), each chunk arrival triggers the next forward at once, so a chunk plays only D
actions (a forward every D calls)."""


def latch_jaw(chunk: np.ndarray, state: np.ndarray, steps: int) -> tuple[np.ndarray, int]:
    """(chunk, rows changed): each row of the (n, T, 7) ``chunk`` with its jaw command held at
    most at a close's command for the ``steps`` actions after it, the arm columns untouched. A
    close is an action t whose command is under the row's target width w (``TARGET_WIDTH`` of
    the derived ``state``, w > 0) after a command at or above w at t - 1, or, at t = 0, after
    a measured gap (``JAW_FULL_GAP`` times state[:, 6]) at or above w. A chunk that starts
    under w from a gap under w has no close, so a release stays free. A 14-wide chunk (--rtc:
    the normalized actions after the served ones) holds its normalized jaw at the same steps at
    most at the close's normalized command: the unnormalizer is increasing, so the two stay one
    action. Pure."""
    out = chunk.copy()
    for row in range(len(out)):
        w, prev, left, close = state[row, TARGET_WIDTH], JAW_FULL_GAP * state[row, 6], 0, 0
        jaw = out[row, :, JAW :: ACTION_SHAPE[0]]  # a view: the jaw, and its normalized twin
        for t in range(len(jaw)):
            if left:
                jaw[t], left = np.minimum(jaw[t], jaw[close]), left - 1
            elif w > 0 and prev >= w > jaw[t, 0]:
                close, left = t, steps
            prev = jaw[t, 0]
    return out, int((out != chunk).any(axis=(1, 2)).sum())


def still_rows(chunk: np.ndarray, state: np.ndarray, rad: float, open_frac: float) -> np.ndarray:
    """Indices of the rows whose (n, n_action_steps, 7) chunk is still: every action's 6 arm
    joints within ``rad`` of the row's state[:, :6] (the jaw column does not count), with the
    jaws open (state[:, 6] >= ``open_frac``). Pure."""
    moved = np.abs(chunk[:, :, :6] - state[:, None, :6]).max(axis=(1, 2))
    return np.flatnonzero((moved < rad) & (state[:, 6] >= open_frac))


def rtc_horizon(left: np.ndarray | None, replan: bool, delay: int) -> int:
    """The RTC horizon of a row from its ``DelayLine.left``: 0 before its first chunk (``left``
    None), else at most D on a replan (ruling R31) and RTC_HORIZON on a refill, clamped to the
    rows that the line really plays, as LeRobot's RTCProcessor clamps it to the leftover's
    length. Those are the queue, and at least D rows: on a queue shorter than D the line
    repeats its last action until the next chunk arrives, D calls later."""
    if left is None:
        return 0
    return min(delay if replan else RTC_HORIZON, max(len(left), delay))


def leftover(left: np.ndarray | None, horizon: int) -> np.ndarray:
    """The (RTC_HORIZON, 7) RTC leftover of a row from its 14-wide ``DelayLine.left``: the
    normalized half's first ``horizon`` rows (``rtc_horizon``), a queue shorter than the horizon
    padded with its last row up to it, and NaN past the horizon, where ``_forward`` cuts. All NaN
    at horizon 0."""
    out = np.full((RTC_HORIZON, *ACTION_SHAPE), np.nan, np.float32)
    if horizon:
        rows = left[:horizon, ACTION_SHAPE[0] :]
        out[:horizon] = np.pad(rows, ((0, horizon - len(rows)), (0, 0)), mode="edge")
    return out


def tasks(prompts, rows: int) -> list[str]:
    """Each row's task string: TASK without ids (the key absent, bytes as before), else Run A's
    serving prompt of the row's subtask id, and TASK for an id of -1 (a lane without the key)."""
    if prompts is None:
        return [TASK] * rows
    return [TASK if p < 0 else prompt(3 * int(p) + POSITIVE) for p in prompts]


class SharedServer:
    """The protocol and the queues, with the model injected: ``predict_chunk(obs)`` takes
    {"state": (n, 23), "wrist": (n, 224, 224, 3) uint8, "overhead": ...} (and "prompt", the (n,)
    int16 subtask ids, when a lane of the forward sends them) and returns the
    unnormalized (n, n_action_steps, 7) chunk. ``process`` is socket-free for the tests. With
    ``still`` = (S2, E, F), the still rows of a forward (``still_rows`` at E and F) get
    ``predict_chunk(obs of those rows, S2)``'s chunk. ``jaw_latch`` L > 0 passes every chunk
    through ``latch_jaw`` before the warp. ``retry_noise_scale`` S forwards the rows whose retry
    flag is set with ``predict_chunk(obs of those rows, S)``, in a forward of their own.
    ``infer_delay`` D serves each lane's chunks D calls after their observation (``DelayLine``),
    whichever forward made them: a plain one, a retry, a still resample or a latched chunk.
    ``infer_delay_jitter`` J varies each chunk's delay in D - J to D + J; RTC keeps D.
    ``rtc`` (0 < D <= RTC_HORIZON, warp 1.0) adds obs["leftover"] (``leftover``) and
    obs["horizon"] (``rtc_horizon``) to each forward, which runs each horizon apart with the
    leftover cut there and drops both keys at 0, and
    ``predict_chunk`` returns the (n, n_action_steps, 14) chunk: the served actions, then the
    normalized ones, which the lines keep.
    ``background`` (needs D > 0) runs each forward but a lane's first in a thread, while the lane
    plays on."""

    def __init__(
        self,
        predict_chunk,
        policy_id: str,
        n_action_steps: int,
        inference: dict,
        gripper: str,
        action_warp: float = 1.0,
        still: tuple[float, float, float] | None = None,
        jaw_latch: int = 0,
        retry_noise_scale: float | None = None,
        infer_delay: int = 0,
        rtc: bool = False,
        infer_delay_jitter: int = 0,
        background: bool = False,
        eager: bool = False,
        play_rows: int | None = None,
    ):
        if not ACTION_WARP_MIN <= action_warp <= ACTION_WARP_MAX:
            raise ValueError(
                f"action_warp must be in [{ACTION_WARP_MIN}, {ACTION_WARP_MAX}], got {action_warp}"
            )
        check_delay(infer_delay, n_action_steps, action_warp, infer_delay_jitter)
        self._predict = predict_chunk
        self._policy_id = policy_id
        self._n = n_action_steps
        self._inference = {**inference, "action_warp": action_warp}
        if still is not None:
            names = ("still_noise_scale", "still_rad", "still_open")
            self._inference |= dict(zip(names, still))
        if retry_noise_scale is not None:
            self._inference["retry_noise_scale"] = retry_noise_scale
        if jaw_latch:
            self._inference["jaw_latch"] = jaw_latch
        if infer_delay:
            self._inference["infer_delay"] = infer_delay
        if infer_delay_jitter:
            self._inference["infer_delay_jitter"] = infer_delay_jitter
        if rtc:
            self._inference["rtc"] = RTC_HORIZON
        if background:
            if not infer_delay:
                raise ValueError(
                    "background needs an infer_delay: the calls that a forward may take"
                )
            self._inference["background"] = True
        self._thread = ThreadPoolExecutor(1) if background else None  # one forward at a time
        self._newest = None  # its last forward, which may still run
        self._still = still
        self._retry = retry_noise_scale
        self._latch = jaw_latch
        self._gripper = gripper
        self._warp = action_warp
        self._delay = infer_delay
        self._jitter = infer_delay_jitter
        self._rtc = rtc
        self._refill = self._n if eager else RTC_HORIZON if rtc else None
        if eager:
            self._inference["eager"] = True
        if play_rows is not None:
            if not (eager and infer_delay <= play_rows <= n_action_steps - infer_delay):
                raise ValueError(
                    f"play_rows is eager's, from infer_delay to n_action_steps less it, got {play_rows}"
                )
            self._refill = self._n - play_rows  # the queue left when the next forward starts
            self._inference["play_rows"] = play_rows
        self._width = ACTION_SHAPE[0] * (2 if rtc else 1)
        self._lines: dict[bytes, DelayLine] = {}  # lane identity -> its env rows' queues
        self.forward_sizes: list[int] = []  # rows of each forward, for the log and the tests

    def ready(self, port: int) -> dict:
        return {
            "port": port,
            "policy_id": self._policy_id,
            "n_action_steps": self._n,
            "protocol": PROTOCOL_VERSION,
            "inference": self._inference,
            "context_dim": CONTEXT_DIM,
            "action_space": "absolute",
            "gripper": self._gripper,
        }

    def _check_step(self, header: dict, arrays: dict) -> str | None:
        """The bad_obs message of a step request, None if it is servable."""
        try:
            validate_obs(arrays, int(header["batch"]))
        except (KeyError, ValueError) as err:
            return str(err)
        width = 0 if CONTEXT_KEY not in arrays else int(arrays[CONTEXT_KEY].shape[1])
        if width != CONTEXT_DIM:
            return f"context width {width}, this policy takes {CONTEXT_DIM}"
        ids = arrays.get(PROMPT_KEY)
        if ids is not None and not ((ids >= 0) & (ids < len(PHRASES))).all():
            return f"prompt ids {ids.tolist()}, want each in [0, {len(PHRASES)})"
        return None

    def process(self, requests: list) -> tuple[list, bool]:
        """[(lane, header, arrays)] -> ([(lane, header, arrays)], keep serving). One reply a
        request; the steps that need a forward share one."""
        replies, steps, ahead, keep = [], [], {}, True
        for lane, header, arrays in requests:
            kind = header.get("type")
            if kind == "hello":
                replies.append((lane, hello_reply(header, self.ready(0)), None))
            elif kind == "reset":
                self._lines.pop(lane, None)
                replies.append((lane, {"type": "reset_ack"}, None))
            elif kind == "step":
                problem = self._check_step(header, arrays)
                if problem is None:
                    steps.append((lane, arrays))
                    ahead[lane] = int(header.get("ahead", 0))
                else:
                    replies.append((lane, _error("bad_obs", problem), None))
            elif kind == "shutdown":
                replies.append((lane, {"type": "shutdown_ack"}, None))
                keep = False
            else:
                replies.append((lane, _error("exception", f"unknown message type {kind!r}"), None))
        if steps:
            replies.extend(self._step(steps, ahead))
        return replies, keep

    def _forward(self, obs: dict, *scale) -> np.ndarray:
        """The (n, n_action_steps, 7) chunk of ``obs``'s n rows, at the noise ``scale`` (none:
        the configured one). Under RTC it is 14 wide, and the rows of each horizon H forward
        apart with their leftover cut at H, those at 0 (no leftover) without the RTC keys."""
        rows = len(obs["state"])
        horizons = np.unique(obs["horizon"]) if "horizon" in obs else []
        if len(horizons) > 1 or 0 in horizons:
            chunk = np.empty((rows, self._n, self._width), dtype=np.float32)
            rtc = ("leftover", "horizon")
            for h in horizons:
                part = obs["horizon"] == h
                chunk[part] = self._forward(
                    {k: v[part] for k, v in obs.items() if h or k not in rtc}, *scale
                )
            return chunk
        if len(horizons):  # one horizon H: the model sees no row past it
            obs = {**obs, "leftover": obs["leftover"][:, : horizons[0]]}
        chunk = np.asarray(self._predict(obs, *scale), dtype=np.float32)
        if chunk.shape != (rows, self._n, self._width):
            want = f"({rows}, {self._n}, {self._width})"
            raise ValueError(f"predict_chunk returned {chunk.shape}, want {want}")
        return chunk

    def _chunks(self, obs: dict, retrying: list) -> np.ndarray:
        """The warped chunks of one refill: its forwards, with the retry rows apart and the still
        rows drawn again, and the latch. It prints the FORWARD line."""
        rows = len(retrying)
        at, start = time.time(), time.perf_counter()
        retried = np.flatnonzero(retrying) if self._retry is not None else []
        if len(retried):  # the retry rows' arm noise at S, in a forward of their own
            rest = np.setdiff1d(np.arange(rows), retried)
            chunk = np.empty((rows, self._n, self._width), dtype=np.float32)
            chunk[retried] = self._forward({k: v[retried] for k, v in obs.items()}, self._retry)
            if len(rest):
                chunk[rest] = self._forward({k: v[rest] for k, v in obs.items()})
        else:
            chunk = self._forward(obs)
        if self._still is not None:  # one more forward over the still rows only
            still = still_rows(chunk, obs["state"], *self._still[1:])
            if len(still):
                resample = {k: v[still] for k, v in obs.items()}
                chunk[still] = self._forward(resample, self._still[0])
        if self._latch:
            chunk, latched = latch_jaw(chunk, obs["state"], self._latch)
        self.forward_sizes.append(rows)
        ms = 1000 * (time.perf_counter() - start)
        log = f"FORWARD t={at:.3f} rows={rows} ms={ms:.1f}"  # the read's batch log
        log += "" if self._retry is None else f" retry={len(retried)}"
        log += "" if self._still is None else f" still={len(still)}"
        log += f" latched={latched}" if self._latch else ""
        if self._rtc:  # the rows at each horizon, 0 unguided
            counts = zip(*np.unique(obs["horizon"], return_counts=True))
            log += " rtc=" + ",".join(f"{h}:{n}" for h, n in counts)
        print(log, flush=True)
        return warp_chunk(chunk, self._warp)

    def _step(self, steps: list, ahead: dict) -> list:
        ms = 0.0  # the step's wait for the forwards, which each reply carries (policy_ms)
        need = []  # (lane, row) of every env row whose queue is refilled now
        retrying = []  # per need row: its retry flag is set
        replanned = []  # per need row: its replan flag is set
        for lane, arrays in steps:
            batch = int(arrays["state"].shape[0])
            replan = arrays.get(REPLAN_KEY, np.zeros(batch, dtype=bool))
            retry = arrays.get(RETRY_KEY, np.zeros(batch, dtype=bool))
            line = self._lines.setdefault(lane, DelayLine(self._delay, self._refill, self._jitter))
            start = time.perf_counter()
            try:
                due = line.due(
                    replan, arrays.get(PLAY_ON_KEY)
                )  # under background it waits for a chunk that is late
            except Exception:  # noqa: BLE001 -- the forward failed in its thread
                error = _error("exception", traceback.format_exc())
                self._lines.pop(lane, None)
                return [(name, error, None) for name, _ in steps]
            ms += 1000 * (time.perf_counter() - start) if self._thread else 0.0
            need += [(lane, i) for i in due]
            retrying += [bool(retry[i]) for i in due]
            replanned += [bool(replan[i]) for i in due]
        if need:
            rows = {lane: arrays for lane, arrays in steps}
            obs = {
                "state": derived_state(
                    np.stack([rows[lane]["state"][i] for lane, i in need]),
                    np.stack([rows[lane][CONTEXT_KEY][i] for lane, i in need]),
                ),
                **{k: np.stack([rows[lane][k][i] for lane, i in need]) for k in IMAGE_KEYS},
            }
            if any(PROMPT_KEY in rows[lane] for lane, _ in need):  # read at the refill only
                ids = [
                    rows[lane][PROMPT_KEY][i] if PROMPT_KEY in rows[lane] else -1
                    for lane, i in need
                ]
                obs["prompt"] = np.asarray(ids, dtype=np.int16)
            if self._rtc:  # MS7j: what each row still plays, and how far it guides
                lefts = [self._lines[lane].left(i) for lane, i in need]
                horizons = [
                    rtc_horizon(left, again, self._delay) for left, again in zip(lefts, replanned)
                ]
                obs["leftover"] = np.stack([leftover(*x) for x in zip(lefts, horizons)])
                obs["horizon"] = np.array(horizons)
            if self._thread and all(self._lines[lane].left(i) is not None for lane, i in need):
                self._newest = chunks = self._thread.submit(self._chunks, obs, retrying)
                for k, (lane, i) in enumerate(need):
                    self._lines[lane].put(i, lambda k=k: chunks.result()[k])
            else:
                start = time.perf_counter()
                try:
                    chunks = self._chunks(obs, retrying)
                except Exception:  # noqa: BLE001 -- every lane of the forward gets the error
                    error = _error("exception", traceback.format_exc())
                    for lane, _ in need:
                        self._lines.pop(lane, None)
                    return [(lane, error, None) for lane, _ in steps]
                ms += 1000 * (time.perf_counter() - start)
                for (lane, i), actions in zip(need, chunks):
                    self._lines[lane].put(i, actions)
        replies = []
        for lane, arrays in steps:
            action = self._lines[lane].pop()[:, : ACTION_SHAPE[0]]  # RTC: the served half
            if np.isfinite(action).all():
                header = {"type": "action", "policy_ms": round(ms, 3)}
                header["obs_calls"] = self._lines[lane].obs_calls()  # how old the rows are
                if self._thread:  # whether the GPU works on a forward now, this step's included
                    header["forward"] = self._newest is not None and not self._newest.done()
                out = {"action": action}
                if ahead[lane]:  # the rows that the client may smooth this one with
                    out["ahead"] = self._lines[lane].ahead(ahead[lane])[..., : ACTION_SHAPE[0]]
                replies.append((lane, header, out))
            else:
                message = "policy produced non-finite actions"
                replies.append((lane, _error("nan_action", message), None))
        return replies

    def serve(self, socket) -> None:
        """Block for one request, drain the rest that arrived, answer them all; until shutdown."""
        keep = True
        while keep:
            requests = []
            flags = 0
            while True:
                try:
                    frames = socket.recv_multipart(flags)
                except zmq.Again:
                    break
                flags = zmq.NOBLOCK
                lane, body = frames[0], frames[2:]  # ROUTER envelope: identity, empty delimiter
                try:
                    header, arrays = decode_frames(body)
                except Exception as err:  # noqa: BLE001 -- REQ discipline: answer every request
                    socket.send_multipart(
                        [lane, b"", *encode_frames(_error("exception", str(err)))]
                    )
                    continue
                requests.append((lane, header, arrays))
            try:
                replies, keep = self.process(requests)
            except Exception:  # noqa: BLE001 -- REQ discipline: answer every request
                error = _error("exception", traceback.format_exc())
                replies = [(lane, error, None) for lane, _, _ in requests]
            for lane, header, arrays in replies:
                socket.send_multipart([lane, b"", *encode_frames(header, arrays)])


def _error(error: str, message: str) -> dict:
    return {"type": "error", "error": error, "message": message}


def load_pi05(
    checkpoint: str,
    device: str,
    num_steps: int | None = None,
    noise_scale: float = 1.0,
    jaw_noise_scale: float = 1.0,
    jaw_noise_shared: bool = False,
    jaw_noise_abs: float | None = None,
    rtc_delay: int = 0,
    vision_autocast: bool = False,
    rtc_closed: bool = False,
    cuda_graph: bool = False,
):
    """(predict_chunk, n_action_steps, inference, gripper, sampling) of a pi05 pretrained_model
    directory. ``sampling`` is the policy id's ``+steps<N>+noise<S>+jawnoise<J>+jawshared`` and
    ``+jawabs<A>``, each part only when its value is off its default (num_steps None means the
    checkpoint's own). ``rtc_delay`` D > 0 turns on LeRobot's RTC (MS7j --rtc): a forward whose
    obs holds "leftover" (n, H, 7) and "horizon" (n,), one value H, is guided toward
    the leftover's first H rows at inference_delay D and execution_horizon H, and every forward
    returns the served chunk and then the model's normalized one, 14 wide. ``rtc_closed`` replaces
    that guidance's step by ``rtc_closed.py``'s, which gives the same chunk without autograd.
    ``cuda_graph`` records that forward now as a CUDA graph (``pi05_graph.at_load``) and raises if
    none serves after it; ``predict_chunk.cuda_graph`` is then the replay's record.

    The server reads only local files: the checkpoint and the tokenizer, in the checkpoint if
    LeRobot 0.7 saved it, else in the Hugging Face cache (the gated google/paligemma-3b-pt-224
    files). transformers 5.3's AutoTokenizer also reads the repo's config.json, which an offline
    host does not cache, so the tokenizer step gets the class that the cached
    tokenizer_config.json names, GemmaTokenizer, loaded here."""
    if rtc_closed and not rtc_delay:
        raise ValueError("rtc_closed is the step of RTC's guidance: it needs an rtc_delay")
    if cuda_graph and not rtc_closed:
        raise ValueError("cuda_graph replays the forward of rtc_closed: it needs that step")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # before lerobot imports huggingface_hub
    import torch
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    from transformers import GemmaTokenizer

    marker = _read_action_space_marker(checkpoint)
    if marker is None or marker.get("action_space") != "absolute" or "gripper" not in marker:
        raise ValueError(
            f"{checkpoint} needs an action_space.json saying the dataset's action_space "
            f"(absolute) and gripper, found {marker}"
        )
    policy = PI05Policy.from_pretrained(checkpoint)
    # LeRobot 0.7 runs the vision tower of a bfloat16 model under autocast at inference, which is
    # faster. Every read before 0.7 served it in float32, and with the autocast the MS7k policy
    # leaves the bar of pi05_parity.py on one wrist joint. This attribute only turns it off, so
    # the reads stay comparable. (Training runs the tower under autocast in every version.)
    # ``vision_autocast`` leaves it on: on a Jetson Thor the tower then takes 20 ms, not 110.
    if not vision_autocast:
        policy.model.paligemma_with_expert.precision = torch.float32
    config = policy.config
    images = sorted(config.image_features)
    state, action = config.robot_state_feature.shape, config.output_features["action"].shape
    if images != sorted(IMAGE_KEYS.values()) or state != (23,) or action != (7,):
        raise ValueError(
            f"{checkpoint} takes {images} and a state of {state} to an action of {action}, "
            f"not the derived dataset's {sorted(IMAGE_KEYS.values())}, (23,) and (7,)"
        )
    if rtc_delay:  # imported here only: the server runs without it
        from lerobot.policies.rtc.configuration_rtc import RTCConfig

        config.rtc_config = RTCConfig(enabled=True, execution_horizon=RTC_HORIZON)
        policy.init_rtc_processor()
        policy.requires_grad_(False)  # the guidance's gradient is through x_t only
        if rtc_closed:  # and not through the model: the same step with no autograd
            import rtc_closed as closed_form

            closed_form.install(policy.rtc_processor)
    policy.to(device)
    policy.eval()
    with open(os.path.join(checkpoint, "policy_preprocessor.json")) as f:
        steps = json.load(f)["steps"]
    tokenizer = next(
        s["config"]["tokenizer_name"] for s in steps if s["registry_name"] == TOKENIZER
    )
    if os.path.isdir(os.path.join(checkpoint, tokenizer)):  # LeRobot 0.7 saves a copy there
        tokenizer = os.path.join(checkpoint, tokenizer)
    pre, post = make_pre_post_processors(
        policy_cfg=config,
        pretrained_path=checkpoint,
        preprocessor_overrides={
            "device_processor": {"device": device},
            TOKENIZER: {"tokenizer": GemmaTokenizer.from_pretrained(tokenizer)},
        },
    )

    kwargs, sampling = {}, ""  # what reaches sample_actions: nothing at the defaults
    if num_steps not in (None, config.num_inference_steps):
        kwargs["num_steps"], sampling = num_steps, f"+steps{num_steps}"
    if vision_autocast:
        sampling += "+visbf16"
    if noise_scale != 1.0:
        sampling += f"+noise{noise_scale}"
    if jaw_noise_scale != 1.0:
        sampling += f"+jawnoise{jaw_noise_scale}"
    if jaw_noise_shared:
        sampling += "+jawshared"
    if jaw_noise_abs is not None:
        sampling += f"+jawabs{jaw_noise_abs}"

    def initial_noise(rows: int, scale: float):
        shape = (rows, config.chunk_size, config.max_action_dim)
        draw = policy.model.sample_noise(shape, device)
        noise = scale * draw
        if jaw_noise_shared:  # one jaw draw a row, held over every timestep of the chunk
            noise[..., JAW] = scale * policy.model.sample_noise((rows, 1), device)
        noise[..., JAW] *= jaw_noise_scale
        if jaw_noise_abs is not None:  # the jaw's own std, whatever the call's scale
            noise[..., JAW] = jaw_noise_abs * draw[..., JAW]
        return noise

    def predict_chunk(obs: dict, scale: float = noise_scale, noise=None) -> np.ndarray:
        """``noise`` (rows, chunk_size, max_action_dim) replaces every draw above, unchanged."""
        rows, noise = len(obs["state"]), {} if noise is None else {"noise": noise}
        sampled = scale != 1.0 or jaw_noise_scale != 1.0 or jaw_noise_shared
        sampled = sampled or jaw_noise_abs is not None
        if sampled and not noise:  # else the given noise, or sample_actions' own draw
            noise["noise"] = initial_noise(rows, scale)
        batch = {"observation.state": torch.from_numpy(obs["state"])}
        batch["task"] = tasks(obs.get("prompt"), rows)
        for key, name in IMAGE_KEYS.items():
            batch[name] = torch.from_numpy(obs[key]).permute(0, 3, 1, 2).to(torch.float32) / 255.0
        guide = {}
        if "leftover" in obs:  # zero padded to the model's action width, as it trains
            (horizon,) = set(obs["horizon"].tolist())  # the server forwards each one apart
            pad = config.max_action_dim - obs["leftover"].shape[-1]
            left = np.pad(obs["leftover"][:, :horizon], ((0, 0), (0, 0), (0, pad)))
            guide = {"inference_delay": rtc_delay, "execution_horizon": horizon}
            guide["prev_chunk_left_over"] = torch.from_numpy(left).to(device)
        # LeRobot's guided step turns grad on inside, which inference_mode refuses. The closed
        # one needs neither, and was timed under no_grad as well.
        with torch.no_grad() if rtc_delay else torch.inference_mode():
            chunk = policy.predict_action_chunk(pre(batch), **kwargs, **noise, **guide)
            chunk = chunk[:, : config.n_action_steps]
            served = np.asarray(post(chunk).to("cpu", torch.float32), dtype=np.float32)
        if not rtc_delay:
            return served
        return np.concatenate([served, np.asarray(chunk.to("cpu", torch.float32))], axis=-1)

    inference = {
        "n_action_steps": int(config.n_action_steps),
        "temporal_ensemble_coeff": None,
        "chunk_size": int(config.chunk_size),
        "num_inference_steps": int(kwargs.get("num_steps", config.num_inference_steps)),
        **({"vision_autocast": True} if vision_autocast else {}),
        **({"rtc_closed": True} if rtc_closed else {}),
        **({"cuda_graph": True} if cuda_graph else {}),
        **({"noise_scale": noise_scale} if noise_scale != 1.0 else {}),
        **({"jaw_noise_scale": jaw_noise_scale} if jaw_noise_scale != 1.0 else {}),
        **({"jaw_noise_shared": True} if jaw_noise_shared else {}),
        **({"jaw_noise_abs": jaw_noise_abs} if jaw_noise_abs is not None else {}),
    }
    if cuda_graph:  # now: before the server is ready, and before its forward thread exists
        import pi05_graph

        def made_up(seed: int) -> np.ndarray:
            """One guided forward of one row: its observation, leftover and noise from ``seed``."""
            draw = np.random.default_rng(seed)
            obs = {"state": 0.1 * draw.standard_normal((1, state[0])).astype(np.float32)}
            for key, name in IMAGE_KEYS.items():
                _, height, width = config.image_features[name].shape
                obs[key] = draw.integers(0, 256, (1, height, width, 3), dtype=np.uint8)
            left = draw.standard_normal((1, RTC_HORIZON, action[0])).astype(np.float32)
            obs |= {"leftover": left, "horizon": np.full(1, RTC_HORIZON)}
            shape = (1, config.chunk_size, config.max_action_dim)
            noise = torch.from_numpy(draw.standard_normal(shape).astype(np.float32))
            return predict_chunk(obs, noise=noise.to(device))

        predict_chunk.cuda_graph = pi05_graph.at_load(policy, made_up)
    return predict_chunk, int(config.n_action_steps), inference, marker["gripper"], sampling


class TokenArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        print(f"SERVER_FAIL usage: {message}", flush=True)
        os._exit(2)


def nonneg(text: str) -> float:
    """argparse type of a noise flag: a finite float, at least 0."""
    value = float(text)
    if not 0.0 <= value < float("inf"):
        raise argparse.ArgumentTypeError(f"must be finite and at least 0, got {value}")
    return value


def main() -> int:
    parser = TokenArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True, help="a pi05 pretrained_model directory")
    parser.add_argument("--port", type=int, default=5555)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--action_warp", type=float, default=1.0)
    parser.add_argument("--num_steps", type=int, help="flow steps a forward (the checkpoint's)")
    parser.add_argument("--noise_scale", type=nonneg, default=1.0, help="0: deterministic chunks")
    parser.add_argument("--jaw_noise_scale", type=nonneg, default=1.0, help="the jaw column's")
    parser.add_argument("--jaw_noise_shared", action="store_true", help="one jaw draw a chunk")
    parser.add_argument("--jaw_noise_abs", type=nonneg, help="the jaw's std at every scale")
    parser.add_argument("--retry_noise_scale", type=nonneg, help="the arm noise of a retry row")
    parser.add_argument("--still_noise_scale", type=nonneg, help="resample still rows at this")
    parser.add_argument("--still_rad", type=float, default=STILL_RAD)
    parser.add_argument("--still_open", type=float, default=STILL_OPEN)
    parser.add_argument("--jaw_latch", type=int, default=0, help="actions held after a close")
    parser.add_argument("--infer_delay", type=int, default=0, help="MS7j: steps a chunk waits")
    parser.add_argument("--infer_delay_jitter", type=int, default=0, help="MS7k: delay +- J")
    parser.add_argument("--rtc", action="store_true", help="MS7j: real-time chunking")
    parser.add_argument(
        "--rtc_closed", action="store_true", help="--rtc's step in closed form: the same chunk"
    )
    parser.add_argument(
        "--cuda_graph", action="store_true", help="--rtc_closed's forward replayed as a CUDA graph"
    )
    parser.add_argument(
        "--vision_autocast", action="store_true", help="the vision tower in bfloat16, as LeRobot"
    )
    parser.add_argument("--background", action="store_true", help="forward while the lane plays on")
    parser.add_argument("--eager", action="store_true", help="forward as soon as a chunk arrived")
    parser.add_argument("--play_rows", type=int, help="with --eager: actions that a chunk plays")
    try:
        args = parser.parse_args()
        if args.num_steps is not None and args.num_steps < 1:
            parser.error(f"--num_steps must be at least 1, got {args.num_steps}")
        jaw_abs = args.jaw_noise_abs
        if jaw_abs is not None and (args.jaw_noise_scale != 1.0 or args.jaw_noise_shared):
            parser.error("--jaw_noise_abs needs --jaw_noise_scale 1 and no --jaw_noise_shared")
        retry = args.retry_noise_scale
        scale, rad, open_frac = args.still_noise_scale, args.still_rad, args.still_open
        if not 0.0 < rad < float("inf"):
            parser.error(f"--still_rad must be finite and above 0, got {rad}")
        if not 0.0 <= open_frac <= 1.0:
            parser.error(f"--still_open must be in [0, 1], got {open_frac}")
        if args.jaw_latch < 0:
            parser.error(f"--jaw_latch must be at least 0, got {args.jaw_latch}")
        if args.infer_delay < 0:
            parser.error(f"--infer_delay must be at least 0, got {args.infer_delay}")
        jitter = args.infer_delay_jitter
        if not 0 <= jitter <= args.infer_delay:  # before the minutes of the load
            parser.error(f"--infer_delay_jitter must be in [0, --infer_delay], got {jitter}")
        if args.rtc and not (1 <= args.infer_delay <= RTC_HORIZON and args.action_warp == 1.0):
            # the leftover is cut at RTC_HORIZON, so a longer delay leaves frozen rows unguided
            parser.error(f"--rtc needs --infer_delay in [1, {RTC_HORIZON}] and --action_warp 1.0")
        if args.rtc_closed and not args.rtc:
            parser.error("--rtc_closed needs --rtc: it is the step of that guidance")
        if args.cuda_graph and not args.rtc_closed:
            parser.error("--cuda_graph needs --rtc_closed: it replays that forward")
        if args.eager and not args.infer_delay:
            parser.error("--eager needs an --infer_delay: a forward at each step otherwise")
        if args.play_rows is not None and not (args.eager and args.play_rows >= args.infer_delay):
            parser.error("--play_rows needs --eager, and --infer_delay actions at least")
        if args.background and not args.infer_delay:
            parser.error("--background needs an --infer_delay, the calls that a forward may take")
        predict_chunk, n_action_steps, inference, gripper, sampling = load_pi05(
            args.checkpoint,
            args.device,
            args.num_steps,
            args.noise_scale,
            args.jaw_noise_scale,
            args.jaw_noise_shared,
            jaw_abs,
            args.infer_delay if args.rtc else 0,
            args.vision_autocast,
            rtc_closed=args.rtc_closed,
            cuda_graph=args.cuda_graph,
        )
        policy_id = f"pi05:{args.checkpoint}" + (
            f"+warp{args.action_warp}" if args.action_warp != 1.0 else ""
        )
        still = None if scale is None else (scale, rad, open_frac)
        policy_id += sampling + ("" if retry is None else f"+retry{retry}")
        policy_id += "" if still is None else "+still{}r{}o{}".format(*still)
        policy_id += f"+latch{args.jaw_latch}" if args.jaw_latch else ""
        policy_id += f"+delay{args.infer_delay}" if args.infer_delay else ""
        policy_id += f"+jitter{args.infer_delay_jitter}" if args.infer_delay_jitter else ""
        policy_id += "+rtc" if args.rtc else ""
        policy_id += "+closed" if args.rtc_closed else ""
        policy_id += "+cudagraph" if args.cuda_graph else ""
        policy_id += "+bg" if args.background else ""
        policy_id += "+eager" if args.eager else ""
        policy_id += f"+play{args.play_rows}" if args.play_rows is not None else ""
        server = SharedServer(
            predict_chunk,
            policy_id,
            n_action_steps,
            inference,
            gripper,
            args.action_warp,
            still,
            args.jaw_latch,
            retry,
            args.infer_delay,
            args.rtc,
            args.infer_delay_jitter,
            args.background,
            args.eager,
            args.play_rows,
        )
        socket = zmq.Context.instance().socket(zmq.ROUTER)
        socket.bind(f"tcp://127.0.0.1:{args.port}")
        print("SERVER_READY " + json.dumps(server.ready(args.port)), flush=True)
        server.serve(socket)  # returns on a shutdown request, as the ACT server does
        if args.cuda_graph:
            counts = "GRAPH replays={replays} plain={plain}".format(**predict_chunk.cuda_graph)
            print(counts, flush=True)
    except Exception as exc:  # noqa: BLE001 -- any failure must become SERVER_FAIL
        traceback.print_exc()
        print(f"SERVER_FAIL {type(exc).__name__}: {exc}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    os._exit(main())
