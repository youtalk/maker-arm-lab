"""The Zenoh router between the rig and Conduit, the address that a phone connects to.

    source /opt/ros/jazzy/setup.bash
    python3 scripts/real_router.py --net wlP1p1s0 tailscale0 [--buttons wlP1p1s0]

The viewer (``real_view.py``) and the buttons (``real_buttons.py``) send through it, and it goes on
when one of them ends. The default ``--port`` is not 7447, where other ROS nodes look for a router.
Devices on the network interfaces ``--net`` can only read: the router drops what they publish or call
(``router_config``). ``--buttons`` names the interfaces whose devices may also call ``/arm/...``, the
services of ``real_buttons.py``: the home network, where a person can stand at the e-stop. The others
of ``--net`` then get ``/arm/halt`` alone. It knows no other router, and it runs under SCHED_IDLE.

It runs until SIGINT, SIGTERM, or a new IPv4 address of one of ``--net``: the router knows only the
addresses of its start, and a device that comes in through another one gets nothing. An interface may
come later than the others. ``conduit-router.service`` starts the router again at once. It prints
``ROUTER_READY`` and exactly one ``ROUTER_OK`` or ``ROUTER_FAIL {reason}`` line. The standard library
only.
"""

import argparse
import fcntl
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path


class TokenArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        print("ROUTER_FAIL " + json.dumps({"reason": "usage", "detail": message}), flush=True)
        os._exit(2)


def build_parser() -> argparse.ArgumentParser:
    p = TokenArgumentParser(description=__doc__)
    p.add_argument(
        "--net", required=True, nargs="+", help="the network interfaces of the devices that watch"
    )
    p.add_argument(
        "--buttons", nargs="+", default=[], help="those of --net that may press real_buttons.py's"
    )
    p.add_argument("--port", type=int, default=7448)
    return p


def router_config(port: int, nets: list[str], buttons: list[str] = ()) -> str:
    """rmw_zenoh's ``ZENOH_CONFIG_OVERRIDE`` for the router: this host may do everything, a device on
    ``nets`` may look for topics and receive them, and everything else is refused. A device on
    ``buttons`` may also call the services ``/arm/...`` (``real_buttons.py``), and one on any of
    ``nets`` then ``/arm/halt``."""
    everything = ["put", "delete", "declare_subscriber", "query", "reply", "declare_queryable",
                  "liveliness_token", "liveliness_query", "declare_liveliness_subscriber"]  # fmt: skip
    asks = ["declare_subscriber", "liveliness_token", "liveliness_query",
            "declare_liveliness_subscriber"]  # fmt: skip
    # ``**`` leaves out names that begin with @: rmw_zenoh's graph, and its store of latched topics.
    # A service call is a query too, so the network gets no query but the store's.
    store = ["**/@adv/**"]
    keys = ["**", "@ros2_lv/**", *store]
    rule = lambda name, messages, *flows, keys=keys: {
        "id": name, "messages": messages, "flows": flows, "permission": "allow", "key_exprs": keys,
    }  # fmt: skip
    reads = ["ask", "latched", "receive"]
    access = {
        "enabled": True,
        "default_permission": "deny",
        "rules": [
            rule("all", everything, "ingress", "egress"),
            rule("ask", asks, "ingress"),
            rule("latched", ["query"], "ingress", keys=store),
            rule("receive", ["put", "delete", "reply", "liveliness_token"], "egress"),
        ],
        "subjects": [{"id": "host", "interfaces": ["lo"]}, {"id": "net", "interfaces": nets}],
        "policies": [
            {"rules": ["all"], "subjects": ["host"]},
            {"rules": reads, "subjects": ["net"]},
        ],
    }
    if buttons:
        access["subjects"].append({"id": "home", "interfaces": list(buttons)})
        for who, services in (
            ("net", ["*/arm/halt/**"]),
            ("home", ["*/arm/**"]),
        ):  # * is the domain
            access["rules"] += [
                rule(f"press_{who}", ["query"], "ingress", keys=services),
                # A device that is not told of a service sends its first call and no other.
                rule(f"offer_{who}", ["declare_queryable"], "egress", keys=services),
            ]
            rules = [f"press_{who}", f"offer_{who}"]
            access["policies"].append({"rules": rules, "subjects": [who]})
    return f'listen/endpoints=["tcp/0.0.0.0:{port}"];access_control={json.dumps(access)}'


WITH_PARENT = ("setpriv", "--pdeathsig", "TERM")
"""Before a child's command: it gets SIGTERM when this program ends in any way, SIGKILL too."""


def end(child: subprocess.Popen) -> None:
    child.terminate()
    try:
        child.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        child.kill()


def ros_program(package: str, name: str) -> Path:
    prefixes = os.environ["AMENT_PREFIX_PATH"].split(":")
    return next(p for d in prefixes if (p := Path(d, "lib", package, name)).exists())


def address(net: str) -> str | None:
    """The IPv4 address of the network interface ``net``, or None while it has none."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as any_socket:
        try:
            got = fcntl.ioctl(any_socket, 0x8915, struct.pack("256s", net.encode()))  # SIOCGIFADDR
        except OSError:
            return None
    return socket.inet_ntoa(got[20:24])


def start_router(port: int, nets: list[str], buttons: list[str]) -> subprocess.Popen:
    """The router, once it listens. It inherits the scheduling and the cores of this process."""
    env = os.environ | {"ZENOH_CONFIG_OVERRIDE": router_config(port, nets, buttons)}
    exe = ros_program("rmw_zenoh_cpp", "rmw_zenohd")
    router = subprocess.Popen([*WITH_PARENT, exe], env=env, stdout=sys.stderr)
    for _ in range(100):
        time.sleep(0.1)
        if router.poll() is not None:
            break
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", port)) == 0:
                return router
    router.kill()
    raise RuntimeError(f"the Zenoh router does not listen on port {port}")


def _run(args) -> tuple[str, int]:
    os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    if stray := set(args.buttons) - set(args.net):
        return "ROUTER_FAIL " + json.dumps({"reason": f"--buttons {stray} is not in --net"}), 2
    at = {net: address(net) for net in args.net}
    if not any(at.values()):
        reason = f"{' and '.join(at)} without an IPv4 address"
        return "ROUTER_FAIL " + json.dumps({"reason": reason}), 1
    router = start_router(args.port, args.net, args.buttons)
    try:
        print("ROUTER_READY " + " ".join(f"{a}:{args.port}" for a in at.values() if a), flush=True)
        while not stop.wait(1.0):
            if router.poll() is not None:
                reason = f"the router ended ({router.poll()})"
                return "ROUTER_FAIL " + json.dumps({"reason": reason}), 1
            for net, old in at.items():
                if address(net) not in (old, None):  # None: the Wi-Fi is away for a moment
                    reason = f"{net} has a new address, before: {old}"
                    return "ROUTER_FAIL " + json.dumps({"reason": reason}), 1
    finally:
        end(router)
    return "ROUTER_OK", 0


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        token, code = _run(args)
    except Exception as err:  # noqa: BLE001 -- any uncaught error must still print a token
        token, code = "ROUTER_FAIL " + json.dumps({"reason": f"{type(err).__name__}: {err}"}), 1
    print(token, flush=True)
    return code


if __name__ == "__main__":
    os._exit(main())
