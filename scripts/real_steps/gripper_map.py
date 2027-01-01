"""The gripper's numbers for the daemon and for the client.

    python3 gripper_map.py GRIPPER.json RIG_IN.json RIG_OUT.json

It prints shell assignments (``GMAP`` for ``maker-arm-cli serve --gripper_map``, and the jaw
positions ``OPEN``, ``SHUT`` and ``STEPS`` in m) and writes the rig file with the ``jaw_open`` that
fits them. ``gripper.json`` keeps two corrections apart:

- ``b_true``: ``gap = a * angle + b_true`` is what stands between the pads. The first arm's earlier
  offset of -1.733 mm read a brick 3.7 mm too wide by hand and 2.2 mm too wide under the closing
  torque. The error was the same at 15.8 and at 31.8 mm, so it is one offset (2026-12-30).
- ``sim_under``: the simulator shows a gripped part 1.4 to 1.5 mm narrower than it is, because its
  pads sink into the part (15.8 reads 14.4, 31.8 reads 30.3). The policy learned that, and it lifts
  a gripped part only when the gap reads at least 0.8 mm under the part's width.

The arm thus reports ``a * angle + b_true - sim_under``. Measure ``b_true`` again after any change
of the gripper or of its zero. ``sim_under`` belongs to the simulator's contact model.
"""

import json
import sys
from pathlib import Path

OPENING_STEPS = 5


def jaw_map(gripper: dict) -> dict:
    """``a`` and ``b`` of the gap, and one jaw's position (half the gap) shut and open, m."""
    a, b = gripper["a"], gripper["b_true"] - gripper["sim_under"]
    shut, full = ((a * gripper[k] + b) / 2 for k in ("shut_angle", "open_angle"))
    return {"a": a, "b": b, "shut": shut, "open": full}


def main() -> None:
    gripper, rig_in, rig_out = map(Path, sys.argv[1:4])
    m = jaw_map(json.loads(gripper.read_text()))
    rig = json.loads(rig_in.read_text())
    rig["jaw_open"] = round(m["open"], 5)
    rig_out.write_text(json.dumps(rig, indent=2))
    way = (m["open"] - m["shut"]) / OPENING_STEPS
    steps = " ".join(f"{m['shut'] + way * k:.4f}" for k in range(1, OPENING_STEPS))
    print(
        f"GMAP={m['a']:.6f},{m['b']:.6f}; OPEN={m['open']:.5f}; SHUT={m['shut']:.5f};"
        f" STEPS='{steps}'"
    )


if __name__ == "__main__":
    main()
