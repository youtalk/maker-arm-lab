"""Fit the torque ripple lines of the motors from the slow sweeps of session logs
(``real.ripple``, ``docs/ms5-foundations.md`` section 7.8) and write the tracking parameters
that carry them.

    .venv/bin/python scripts/real_ripple_fit.py --logs ~/data/maker-arm-ms5/control/h5/b1.h5 \\
        [--heldout ~/data/maker-arm-ms5/control/h5/b2.h5] [--base params_arm1.json] \\
        --out ~/data/maker-arm-ms5/control/reads/params_arm1r.json

``--logs`` are logs of run B of the fixed set (``scripts/real_fixed_set.py``): the fit reads
their ``slow_`` sweeps at 0.06 rad/s or slower. ``--base`` is a tracking parameter file (the
arm before: its ``k_o``, its deadband); ``--out`` is that object with ``ripple`` and
``ripple_lead`` set, the file for ``maker-arm-cli serve --params``. It is never overwritten.
``--heldout`` logs are not fitted: the report gives the share of their torque that the lines
explain.

It prints exactly one ``RIPPLE_FIT_OK {out, joints: {name: {amp, legs, rms_before,
rms_after, heldout_explained}}}`` or ``RIPPLE_FIT_FAIL {reason, detail}`` line on every exit
path and exits through ``os._exit``.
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
        print("RIPPLE_FIT_FAIL " + json.dumps({"reason": "usage", "detail": message}), flush=True)
        os._exit(2)


def build_parser() -> argparse.ArgumentParser:
    parser = TokenArgumentParser(description=__doc__)
    parser.add_argument("--logs", required=True, nargs="+", help="session logs of run B to fit")
    parser.add_argument("--heldout", nargs="+", default=[], help="logs to judge the fit on")
    parser.add_argument("--base", help="the tracking parameters to add the lines to (JSON)")
    parser.add_argument("--out", required=True, help="the parameter file to create (JSON)")
    return parser


def run(args) -> dict:
    from maker_arm_lab.real import ripple

    out = Path(args.out).expanduser()
    if out.exists():
        raise Failure("exists", f"{out} exists; nothing is ever overwritten")
    base = {}
    if args.base is not None:
        try:
            base = json.loads(Path(args.base).expanduser().read_text())
        except (OSError, ValueError) as err:
            raise Failure("base", f"{args.base}: {err}") from err
        if not isinstance(base, dict):
            raise Failure("base", f"{args.base}: not a JSON object")
    try:
        params, report = ripple.fit(
            [Path(p).expanduser() for p in args.logs],
            [Path(p).expanduser() for p in args.heldout],
        )
    except (OSError, ValueError, KeyError) as err:
        raise Failure("fit", str(err)) from err
    with open(out, "x") as f:
        json.dump({**base, **params}, f, indent=1)
    return {"out": str(out), "joints": report}


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        token, code = "RIPPLE_FIT_OK " + json.dumps(run(args)), 0
    except Failure as err:
        token = "RIPPLE_FIT_FAIL " + json.dumps({"reason": err.reason, "detail": err.detail})
        code = 1
    except KeyboardInterrupt:
        token, code = "RIPPLE_FIT_FAIL " + json.dumps({"reason": "interrupted", "detail": ""}), 1
    except Exception as err:  # noqa: BLE001 -- any uncaught error must still print a token
        detail = f"{err}\n{traceback.format_exc()}"
        token, code = "RIPPLE_FIT_FAIL " + json.dumps({"reason": "exception", "detail": detail}), 1
    print(token, flush=True)
    return code


if __name__ == "__main__":
    os._exit(main())
