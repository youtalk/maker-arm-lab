"""Where the arm is, from the daemon's ``STATUS`` line on stdin.

    maker-arm-cli status ... | python3 where.py REST START

It prints ``PLACE MODE | a line for people``. PLACE is ``rest``, ``start``, ``between`` (on the
straight way in joint space from one to the other), ``other`` or ``none`` (no daemon answers).
"""

import json
import math
import sys

REST_RAD, START_RAD, LINE_RAD = 0.25, 0.1, 0.25
"""How far the joint that is furthest off may be from a pose, or from the way between the two."""


def off(q: list[float], pose: list[float]) -> float:
    return max(abs(a - b) for a, b in zip(q, pose, strict=True))


def place(q: list[float], rest: list[float], start: list[float]) -> str:
    if off(q, rest) < REST_RAD:
        return "rest"
    if off(q, start) < START_RAD:
        return "start"
    way = [b - a for a, b in zip(rest, start, strict=True)]
    done = sum((a - b) * c for a, b, c in zip(q, rest, way, strict=True))
    k = min(1.0, max(0.0, done / sum(c * c for c in way)))
    nearest = [a + k * c for a, c in zip(rest, way, strict=True)]
    return "between" if off(q, nearest) < LINE_RAD else "other"


def main() -> None:
    line = next((x[7:] for x in sys.stdin if x.startswith("STATUS ")), None)
    if line is None:
        print("none | no daemon")
        return
    s = json.loads(line)
    q = s["q"][:6]
    rest, start = ([float(v) for v in a.split(",")] for a in sys.argv[1:3])
    at = place(q, rest, start)
    print(
        f"{at} {s['mode']} | at: {at} | mode: {s['mode']} | fault: {s['fault']}"
        f" | off the start pose: {math.degrees(off(q, start)):.1f} deg"
        f" | jaw: {1000 * s['q'][6]:.1f} mm | hottest: {s['temp_max_c']} C | refused: {s['refused']}"
    )


if __name__ == "__main__":
    main()
