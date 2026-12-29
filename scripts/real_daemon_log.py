"""Turn one run through the serve daemon into a session log (``real.daemon_log``).

    .venv/bin/python scripts/real_daemon_log.py --telemetry ~/data/maker-arm-ms5/control/logs/s3.jsonl \\
        --marks ~/data/maker-arm-ms5/control/logs/s3.marks.json --out ~/data/maker-arm-ms5/logs/s3.h5

``--telemetry`` is the file of ``maker-arm-cli serve --telemetry`` and ``--marks`` the marks
file the run script wrote for the same run. ``--out`` is the HDF5 session log that
``scripts/real_motion_read.py`` reads. It is never overwritten. ``maker-arm-cli ident`` and
``maker-arm-cli samples`` (maker-arm-rs) read the telemetry and the marks themselves.

It prints exactly one ``DLOG_OK {ticks, trk, segments, dropped, late_ticks, max_interval_s,
clock_spread_s, cut}`` or ``DLOG_FAIL {reason, detail}`` line on every exit path and exits
through ``os._exit``. ``late_ticks`` is a report: the real loop runs under its nominal rate.
"""

import argparse
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))


def _fail_usage(message: str) -> None:
    print("DLOG_FAIL " + json.dumps({"reason": "usage", "detail": message}), flush=True)
    os._exit(2)


class TokenArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        _fail_usage(message)


def build_parser() -> argparse.ArgumentParser:
    parser = TokenArgumentParser(description=__doc__)
    parser.add_argument("--telemetry", required=True, help="the daemon's telemetry file (JSONL)")
    parser.add_argument("--marks", required=True, help="the run script's marks file (JSON)")
    parser.add_argument("--out", required=True, help="the session log to create (HDF5)")
    return parser


def lab_revision() -> str:
    """HEAD of this checkout, with ``-dirty`` for uncommitted changes to tracked files."""
    try:
        head = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout.strip()  # fmt: skip
        dirty = subprocess.run(
            ["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout.strip()  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return head + ("-dirty" if dirty else "")


def run(args) -> dict:
    from maker_arm_lab.real import daemon_log

    paths = [Path(p).expanduser() for p in (args.telemetry, args.marks, args.out)]
    return daemon_log.convert(*paths, attrs={"lab_revision": lab_revision()})


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        token, code = "DLOG_OK " + json.dumps(run(args)), 0
    except FileExistsError as err:
        token = "DLOG_FAIL " + json.dumps({"reason": "log_exists", "detail": str(err)})
        code = 1
    except (OSError, ValueError, KeyError) as err:
        token = "DLOG_FAIL " + json.dumps({"reason": "input", "detail": f"{err!r}"})
        code = 1
    except KeyboardInterrupt:
        token, code = "DLOG_FAIL " + json.dumps({"reason": "interrupted", "detail": ""}), 1
    except Exception as err:  # noqa: BLE001 -- any uncaught error must still print a token
        detail = f"{err}\n{traceback.format_exc()}"
        token, code = "DLOG_FAIL " + json.dumps({"reason": "exception", "detail": detail}), 1
    print(token, flush=True)
    return code


if __name__ == "__main__":
    os._exit(main())
