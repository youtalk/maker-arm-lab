"""Fit the low-speed term of the friction law from the slow sweeps of session logs
(``real.friction``, ``docs/ms5-foundations.md`` section 7.14) and write the dynamics file
that carries it.

    .venv/bin/python scripts/real_friction_fit.py --logs ~/data/maker-arm-ms5/control/h5/b1.h5 \\
        --dynamics ~/data/maker-arm-ms5/control/reads/dynamics.json \\
        --out ~/data/maker-arm-ms5/control/reads/dynamics_friction.json

``--logs`` are logs of run B of the fixed set (``scripts/real_fixed_set.py``): the fit reads
their ``slow_`` sweeps. ``--dynamics`` is the dynamics file of ``maker-arm-cli serve`` that
those runs used. ``--out`` is that file with the ``static`` and the ``stribeck_v`` of each
swept joint fitted, and with the fit under ``provenance.low_speed_friction``. It is never
overwritten.

It prints exactly one ``FRICTION_FIT_OK {out, joints: {name: {speed, seen, law_before,
law_after, static, stribeck_v}}}`` or ``FRICTION_FIT_FAIL {reason, detail}`` line on every
exit path and exits through ``os._exit``.
"""

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))


class Failure(Exception):
    def __init__(self, reason: str, detail: str):
        super().__init__(f"{reason}: {detail}")
        self.reason, self.detail = reason, detail


class TokenArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        print("FRICTION_FIT_FAIL " + json.dumps({"reason": "usage", "detail": message}), flush=True)
        os._exit(2)


def build_parser() -> argparse.ArgumentParser:
    parser = TokenArgumentParser(description=__doc__)
    parser.add_argument("--logs", required=True, nargs="+", help="session logs of run B to fit")
    parser.add_argument("--dynamics", required=True, help="the daemon's dynamics file (JSON)")
    parser.add_argument("--out", required=True, help="the dynamics file to create (JSON)")
    return parser


def run(args) -> dict:
    from maker_arm_lab.real import friction

    out = Path(args.out).expanduser()
    if out.exists():
        raise Failure("exists", f"{out} exists; nothing is ever overwritten")
    try:
        dynamics = json.loads(Path(args.dynamics).expanduser().read_text())
        law = dynamics["friction"]
        provenance = dict(dynamics["provenance"])
    except (OSError, ValueError, KeyError, TypeError) as err:
        raise Failure("dynamics", f"{args.dynamics}: {err!r}") from err
    logs = [str(Path(p).expanduser()) for p in args.logs]
    try:
        fitted, report = friction.fit(logs, law)
    except (OSError, ValueError, KeyError, TypeError) as err:
        raise Failure("fit", str(err)) from err
    provenance["low_speed_friction"] = {"logs": logs, "joints": report}
    with open(out, "x") as f:
        json.dump({**dynamics, "friction": fitted, "provenance": provenance}, f, indent=1)
    return {"out": str(out), "joints": report}


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        token, code = "FRICTION_FIT_OK " + json.dumps(run(args)), 0
    except Failure as err:
        token = "FRICTION_FIT_FAIL " + json.dumps({"reason": err.reason, "detail": err.detail})
        code = 1
    except KeyboardInterrupt:
        token, code = "FRICTION_FIT_FAIL " + json.dumps({"reason": "interrupted", "detail": ""}), 1
    except Exception as err:  # noqa: BLE001 -- any uncaught error must still print a token
        detail = f"{err}\n{traceback.format_exc()}"
        token, code = (
            "FRICTION_FIT_FAIL " + json.dumps({"reason": "exception", "detail": detail}),
            1,
        )
    print(token, flush=True)
    return code


if __name__ == "__main__":
    os._exit(main())
