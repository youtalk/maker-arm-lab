"""A smooth arm path through the rows that a chunked policy serves.

A policy that copies short teacher moves changes its speed from row to row, and the arm follows each
change. The server holds the rows still to come, so each row can be averaged with as many rows after
it as before it: that costs no delay and leaves a straight move at an even speed as it is. The jaw
column never changes. Near the desk the rows go out as served, so a grip stays where the policy put
it.

The rows still to come do not show the next chunk. Where it takes over, its rows start at the row that
was due and lose that offset bit by bit."""

from __future__ import annotations

import math
from collections import deque

import torch

ARM = slice(0, 6)
AHEAD_SIGMAS = 2.5
"""The window reaches this many sigmas to each side."""
BLEND_LOW, BLEND_HIGH = 0.050, 0.080  # INITIAL: the rig's next runs measure them
"""m of the row's pick point over the desk: no blend under the first, all of it from the second on."""
NEW_MOVE_RAD = 0.5
"""A joint this far from the row before it starts a new path: the old rows do not count. At a new chunk
the wrist's roll is not asked, for that chunk may want the other half turn."""
FADE_ROWS = 8  # INITIAL: the rig's next runs measure it
"""The rows over which a new chunk loses its offset to the row that was due."""
SAME_ROW_RAD = 1e-5
"""A row this close to the one announced for it comes from the same chunk."""


def reach(sigma: float) -> int:
    """The rows to each side that a blend of ``sigma`` rows looks at."""
    return math.ceil(AHEAD_SIGMAS * sigma)


def blended(rows: torch.Tensor, at: int, sigma: float) -> torch.Tensor:
    """Row ``at`` of the (n, 6) path ``rows`` under a Gaussian of ``sigma`` rows. With fewer rows than
    ``reach`` on a side, the window and its sigma shrink alike on both. Pure."""
    full = reach(sigma)
    n = min(at, len(rows) - 1 - at, full)
    if n < 1:
        return rows[at]
    steps = torch.arange(-n, n + 1, dtype=rows.dtype)
    weight = torch.exp(-0.5 * (steps * full / (n * sigma)) ** 2)
    return (weight / weight.sum()) @ rows[at - n : at + n + 1]


def faded(rows: torch.Tensor, gap: torch.Tensor, age: int) -> torch.Tensor:
    """The (n, 6) path ``rows`` of a chunk that took over ``age`` rows ago, with what is left of its
    offset ``gap``. The weight is the minimum-jerk curve, so the speed has no step of the fade's own at
    either end. Pure."""
    t = (torch.arange(len(rows), dtype=rows.dtype) + age + 1).clamp(max=FADE_ROWS + 1)
    t = (t / (FADE_ROWS + 1))[:, None]
    return rows + (1.0 - t**3 * (10.0 - 15.0 * t + 6.0 * t**2)) * gap


class Blend:
    """The served rows of a batch of envs, one call a control step."""

    def __init__(self, sigma: float, height):
        """``height(q)`` is the pick point's height over the desk (m) at the arm row ``q``."""
        self.sigma, self.height, self.ahead = float(sigma), height, reach(sigma)
        self._past: list[deque] = []
        self._due: list = []  # per env: the next row as the policy announced it, and as faded
        self._fade: list = []  # per env: a fade's offset and its age in rows

    def __call__(self, action: torch.Tensor, ahead: torch.Tensor) -> torch.Tensor:
        """The (n, 7) rows to send for ``action``, with the (n, k, 7) rows after it, NaN past the
        last one that the policy has."""
        if len(self._past) != len(action):
            self._past = [deque(maxlen=self.ahead) for _ in range(len(action))]
            self._due = [(row, row) for row in action[:, ARM].double()]
            self._fade = [(torch.zeros(6), FADE_ROWS)] * len(action)
        out = action.clone()
        for i, past in enumerate(self._past):
            later = ahead[i, :, ARM].double()
            later = later[torch.isfinite(later).all(dim=1)]
            rows = raw = torch.cat([action[i : i + 1, ARM].double(), later])
            announced, due = self._due[i]
            if float((rows[0] - announced).abs().max()) > SAME_ROW_RAD:
                gap = due - rows[0]
                near = float(gap[:5].abs().max()) <= NEW_MOVE_RAD
                high = float(self.height(rows[0])) > BLEND_LOW
                self._fade[i] = gap, 0 if near and high else FADE_ROWS
            gap, age = self._fade[i]
            if age < FADE_ROWS:  # to its end, also under BLEND_LOW: a cut would be a jump
                rows = faded(rows, gap, age)
                out[i, ARM] = rows[0].to(out.dtype)
                self._fade[i] = gap, age + 1
            row = rows[0]
            if past and float((row - past[-1]).abs().max()) > NEW_MOVE_RAD:
                past.clear()
            way = (float(self.height(row)) - BLEND_LOW) / (BLEND_HIGH - BLEND_LOW)
            share = min(1.0, max(0.0, way))
            if share > 0.0:
                smooth = blended(
                    torch.cat([torch.stack([*past, row]), rows[1:]]), len(past), self.sigma
                )
                out[i, ARM] = (row + share * (smooth - row)).to(out.dtype)
            past.append(row)
            k = min(1, len(raw) - 1)  # with no row left the policy serves its last one again
            self._due[i] = raw[k], rows[k]
        return out
