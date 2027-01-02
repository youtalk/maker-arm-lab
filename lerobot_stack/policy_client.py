"""REQ-side client of the policy server's wire contract (numpy + zmq only, no Kit).

Split out of scripts/eval_policy.py so the handshake, the schema check and the step
round-trip have CPU tests against the real PolicyServer (lerobot_stack/test_policy_client.py);
the eval script only adds the Isaac loop around it.
"""

import time

import numpy as np
import zmq

import policy_protocol


class ServerPolicy:
    """Connects, validates the handshake against this client's schema, and resets."""

    def __init__(self, endpoint: str, recv_timeout_ms: int = 60_000):
        self._socket = zmq.Context.instance().socket(zmq.REQ)
        self._socket.setsockopt(zmq.RCVTIMEO, recv_timeout_ms)
        self._socket.setsockopt(zmq.LINGER, 0)
        self._socket.connect(endpoint)
        policy_protocol.send_message(
            self._socket, {"type": "hello", "protocol": policy_protocol.PROTOCOL_VERSION}
        )
        header, _ = policy_protocol.recv_message(self._socket)
        if header.get("type") != "hello_ack":
            raise RuntimeError(f"handshake refused: {header}")
        want = {k: [list(s), d] for k, (s, d) in policy_protocol.OBS_SCHEMA.items()}
        want_action = [list(policy_protocol.ACTION_SHAPE), policy_protocol.ACTION_DTYPE]
        if header["obs_schema"] != want or header["action"] != want_action:
            raise RuntimeError(
                f"schema mismatch: server={header['obs_schema']}/{header['action']}, "
                f"client={want}/{want_action}"
            )
        self.policy_id: str = header["policy_id"]
        self.n_action_steps: int = header["n_action_steps"]
        # What the server actually serves with (n_action_steps, temporal_ensemble_coeff,
        # chunk_size), echoed straight off the handshake so the eval payload records the
        # served config rather than the requested one. Empty from a server that predates it.
        self.inference: dict = dict(header.get("inference", {}))
        self.context_dim: int = int(header.get("context_dim", 0))
        self.action_space: str = str(header.get("action_space", "absolute"))
        self.gripper: str = str(header.get("gripper", "binary"))
        # MS5 design P1: the last step's server time in the policy call and round trip, ms.
        self.last_policy_ms: float | None = None
        self.last_rtt_ms: float | None = None
        # Per row, the calls since the observation behind the last step's action; None from a
        # server that does not say (``DelayLine.obs_calls``).
        self.last_obs_calls: list[int] | None = None
        # Whether a forward still ran in the server at the last step's reply; None from a server
        # that does not say. A caller that shares the GPU waits with its own work (a wrist look).
        self.last_forward: bool | None = None
        # the rows after the last step's own, when it asked for them
        self.ahead: np.ndarray | None = None
        self.reset()

    def reset(self) -> None:
        policy_protocol.send_message(self._socket, {"type": "reset"})
        header, _ = policy_protocol.recv_message(self._socket)
        if header.get("type") != "reset_ack":
            raise RuntimeError(f"reset refused: {header}")

    def warm_up(self, timeout_ms: int = 60_000) -> None:
        """One step on a blank observation, then a reset. A server's first forward sets up the
        GPU and is far slower than the rest, and a client with a short timeout cannot wait for it
        in its loop."""
        short = self._socket.getsockopt(zmq.RCVTIMEO)
        self._socket.setsockopt(zmq.RCVTIMEO, timeout_ms)
        try:
            blank = {
                k: np.zeros((1, *shape), dtype=dtype)
                for k, (shape, dtype) in policy_protocol.OBS_SCHEMA.items()
            }
            width = self.context_dim
            context = np.zeros((1, width), dtype=np.float32) if width else None
            self.step(**blank, context=context)
            self.reset()
        finally:
            self._socket.setsockopt(zmq.RCVTIMEO, short)

    def step(
        self,
        state: np.ndarray,
        wrist: np.ndarray,
        overhead: np.ndarray,
        context: np.ndarray | None = None,
        anchor: np.ndarray | None = None,
        replan: np.ndarray | None = None,
        retry: np.ndarray | None = None,
        prompt: np.ndarray | None = None,
        play_on: np.ndarray | None = None,
        ahead: int = 0,
    ) -> np.ndarray:
        """``replan`` is the (batch,) bool per-env replan flag of ``--replan_on_switch``,
        ``retry`` the per-env retry flag of ``--retry_noise_at``, ``prompt`` the per-env
        subtask id of ``--pi05_prompt`` and ``play_on`` the per-env flag of ``--late_look``: play the
        rows of the chunk in hand and start no forward. None leaves each off the wire, which an older
        server needs. ``ahead`` K asks for the K rows that the policy will serve after this one, which go to
        ``self.ahead``, (batch, K, 7), NaN past the last that it has."""
        arrays = {"state": state, "wrist": wrist, "overhead": overhead}
        if context is not None:
            arrays[policy_protocol.CONTEXT_KEY] = context
        if anchor is not None:
            arrays[policy_protocol.ANCHOR_KEY] = anchor
        if replan is not None:
            arrays[policy_protocol.REPLAN_KEY] = np.asarray(replan, dtype=bool)
        if retry is not None:
            arrays[policy_protocol.RETRY_KEY] = np.asarray(retry, dtype=bool)
        if prompt is not None:
            arrays[policy_protocol.PROMPT_KEY] = np.asarray(prompt, dtype=np.int16)
        if play_on is not None:
            arrays[policy_protocol.PLAY_ON_KEY] = np.asarray(play_on, dtype=bool)
        started = time.perf_counter()
        request = {"type": "step", "batch": int(state.shape[0])}
        if ahead:
            request["ahead"] = int(ahead)
        policy_protocol.send_message(self._socket, request, arrays)
        header, out = policy_protocol.recv_message(self._socket)
        self.last_rtt_ms = 1e3 * (time.perf_counter() - started)
        # Cleared before the type check, so an error reply never leaves the previous step's
        # time behind for a reader that catches the exception.
        self.last_policy_ms = self.last_obs_calls = self.last_forward = None
        if header.get("type") != "action":
            raise RuntimeError(f"server error: {header}")
        self.last_policy_ms = header.get("policy_ms")
        self.last_obs_calls = header.get("obs_calls")
        self.last_forward = header.get("forward")
        action = out["action"]
        if (
            action.shape != (state.shape[0], *policy_protocol.ACTION_SHAPE)
            or not np.isfinite(action).all()
        ):
            raise RuntimeError(f"bad action from server: shape={action.shape}")
        self.ahead = out.get("ahead")
        if ahead and (
            self.ahead is None
            or self.ahead.shape != (state.shape[0], ahead, *policy_protocol.ACTION_SHAPE)
        ):
            raise RuntimeError("the server gives no rows ahead of the one it serves")
        return action

    def close(self) -> None:
        self._socket.close(0)
