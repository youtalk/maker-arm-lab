"""``scripts/real_router.py``: what a device on the network may do, and when the router starts anew."""

import json
import subprocess
import sys
import time
from pathlib import Path

from helpers import load_script


def test_the_router_ends_with_its_killed_program():
    code = (
        "import importlib.util, subprocess, sys, time\n"
        "s = importlib.util.spec_from_file_location('v', 'scripts/real_router.py')\n"
        "v = importlib.util.module_from_spec(s); s.loader.exec_module(v)\n"
        "c = subprocess.Popen([*v.WITH_PARENT, 'sleep', '60'])\n"
        "print(c.pid, flush=True); time.sleep(60)"
    )
    program = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    child = Path("/proc", program.stdout.readline().strip(), "stat")
    assert child.exists()
    program.kill()
    program.communicate()

    def gone():
        try:
            return child.read_text().split()[2] == "Z"
        except (FileNotFoundError, ProcessLookupError):
            return True

    end = time.monotonic() + 3.0
    while not gone():
        assert time.monotonic() < end
        time.sleep(0.01)


def test_a_new_address_ends_the_router_and_a_short_loss_of_the_network_does_not(monkeypatch):
    script = load_script("real_router")
    monkeypatch.setattr(script.os, "sched_setscheduler", lambda *_: None)
    monkeypatch.setattr(script.signal, "signal", lambda *_: None)
    args = script.build_parser().parse_args(["--net", "wlan0", "tailscale0"])
    for later, reason in (
        (
            {"wlan0": ["10.0.0.1", None, "10.0.0.2"], "tailscale0": [None]},
            "wlan0 has a new address",
        ),
        ({"wlan0": ["10.0.0.1"], "tailscale0": [None, None, "100.64.0.1"]}, "tailscale0 has a new"),
    ):
        router = subprocess.Popen(["sleep", "60"])
        monkeypatch.setattr(script, "start_router", lambda *_, router=router: router)
        address = lambda net, seen=later: seen[net].pop(0) if len(seen[net]) > 1 else seen[net][0]
        monkeypatch.setattr(script, "address", address)
        token, code = script._run(args)
        assert code == 1 and reason in token and router.poll() is not None


def test_the_address_of_an_interface():
    address = load_script("real_router").address
    assert address("lo") == "127.0.0.1" and address("no_such_net") is None


def test_a_device_on_the_network_can_only_read():
    script = load_script("real_router")
    settings = dict(
        s.split("=", 1) for s in script.router_config(7448, ["wlan0", "tailscale0"]).split(";")
    )
    assert json.loads(settings["listen/endpoints"]) == ["tcp/0.0.0.0:7448"]
    access = json.loads(settings["access_control"])
    assert access["enabled"] and access["default_permission"] == "deny"
    rules = {r["id"]: r for r in access["rules"]}
    policy = next(p for p in access["policies"] if p["subjects"] == ["net"])
    assert rules["latched"]["key_exprs"] == ["**/@adv/**"]  # no service call gets through
    policy["rules"].remove("latched")
    sends = [
        m for r in policy["rules"] if "ingress" in rules[r]["flows"] for m in rules[r]["messages"]
    ]
    assert "declare_subscriber" in sends
    assert not {"put", "delete", "query", "reply", "declare_queryable"} & set(sends)


def test_only_the_home_network_presses_the_buttons_and_the_others_halt():
    script = load_script("real_router")

    def services(nets, buttons):
        """The services that a device on each interface may call and is told of."""
        config = script.router_config(7448, nets, buttons).split("access_control=")[1]
        access = json.loads(config)
        rules = {r["id"]: r for r in access["rules"]}
        found = {}
        for net in nets:
            who = {s["id"] for s in access["subjects"] if net in s["interfaces"]}
            mine = [
                rules[r] for p in access["policies"] if who & set(p["subjects"]) for r in p["rules"]
            ]
            calls = {k for r in mine if "query" in r["messages"] for k in r["key_exprs"]}
            told = {k for r in mine if "declare_queryable" in r["messages"] for k in r["key_exprs"]}
            assert calls - {"**/@adv/**"} == told
            found[net] = told
        return found

    assert services(["wlan0", "tailscale0"], []) == {"wlan0": set(), "tailscale0": set()}
    assert services(["wlan0", "tailscale0"], ["wlan0"]) == {
        "wlan0": {"*/arm/halt/**", "*/arm/**"},
        "tailscale0": {"*/arm/halt/**"},
    }


def test_no_address_yet_is_a_fail_token():
    out = subprocess.run(
        [sys.executable, "scripts/real_router.py", "--net", "no_such_net"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode == 1 and out.stdout.startswith("ROUTER_FAIL ")
