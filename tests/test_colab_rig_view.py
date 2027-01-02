"""lerobot_stack/colab_rig_view.sh: the data step on stand-ins for the simulator and the
converters, and the refusals. The stand-in Python runs the inline scripts and fakes the rest."""

import json
import os
import subprocess
import sys
from itertools import pairwise
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "lerobot_stack/colab_rig_view.sh"
STATS = {k: {"q01": [0.0], "q99": [1.0]} for k in ("action", "observation.state")}
FAKE = f"""#!{sys.executable}
import json, os, pathlib, sys
name = pathlib.Path(sys.argv[1]).name
args = sys.argv[2:]
arg = lambda key: args[args.index(key) + 1]
if name == "mj_generate_batch.py":
    shard, seeds = arg("--shard_name"), (int(arg("--run_seed")), int(arg("--layout_seed")))
    if shard in os.environ.get("BROKEN", "").split():
        print("BATCH_FAIL")
        sys.exit(1)
    with open(os.environ["CALLS"], "a") as f:
        print(json.dumps([shard, *seeds, args]), file=f)
    for tail in ("hdf5", "meta.json"):
        (pathlib.Path(arg("--out_dir")) / (shard + "." + tail)).write_text("x")
    print("BATCH_OK")
elif name == "convert_to_lerobot.py":
    root = pathlib.Path(arg("--root")) / "episodes"
    root.parent.mkdir(exist_ok=True)
    shards = args[args.index("--shards") + 1 : args.index("--root")]
    with open(root, "a") as f:
        f.writelines(pathlib.Path(s).stem + "\\n" for s in shards)
    print("CONVERT_OK episodes=1")
elif name == "derive_vla_dataset.py":
    src, out = pathlib.Path(arg("--src")), pathlib.Path(arg("--out"))
    (out / "meta").mkdir(parents=True)
    (out / "episodes").write_text((src / "episodes").read_text())
    stats = {{k: {{"q01": [-1.0], "q99": [1.5]}} for k in ("action", "observation.state")}}
    (out / "meta/stats.json").write_text(json.dumps(stats))
    print("DERIVE_OK")
elif sys.argv[1] == "-":
    sys.argv = sys.argv[1:]
    exec(sys.stdin.read())
"""


@pytest.fixture
def run(tmp_path):
    fake = tmp_path / "python"
    fake.write_text(FAKE)
    fake.chmod(0o755)
    drive, corpus = tmp_path / "drive", tmp_path / "corpus"
    drive.mkdir()
    (corpus / "meta").mkdir(parents=True)
    (corpus / "meta/stats.json").write_text(json.dumps(STATS))
    env = {"DRIVE_DIR": drive, "CORPUS": corpus, "WORK": tmp_path / "work", "LAB_PYTHON": fake}
    env |= {"CONVERT_PYTHON": fake, "CALLS": tmp_path / "calls", "HEAPS": 10, "FEW": 2, "JOBS": 3}
    env |= {"MUJOCO_GL": "disable"}

    def call(*args, **extra):
        full = {**os.environ, **{k: str(v) for k, v in {**env, **extra}.items()}}
        out = subprocess.run(
            ["bash", SCRIPT, *args], env=full, capture_output=True, text=True, check=False
        )
        calls = tmp_path / "calls"
        rows = [json.loads(x) for x in calls.read_text().splitlines()] if calls.exists() else []
        return out.returncode, out.stdout, rows

    return call


def test_data_writes_two_nested_sets_with_the_corpus_stats(run, tmp_path):
    code, out, rows = run("data")
    assert code == 0, out
    assert out.splitlines()[-1].startswith("RIG_VIEW_OK data heaps=10 few=2 ")
    assert "leaves the corpus's by at most 1.00 of its width" in out
    episodes = {n: (tmp_path / f"drive/{n}/episodes").read_text().split() for n in ("few", "full")}
    names = [f"rig_{i:04d}" for i in range(10)]
    assert episodes == {"few": names[:2], "full": names}
    for name in episodes:
        assert json.loads((tmp_path / f"drive/{name}/meta/stats.json").read_text()) == STATS
    assert sorted(r[1:3] for r in rows) == [[20410000 + i, 20415000 + i] for i in range(10)]
    flags = rows[0][3]
    assert "--native_view" in flags and flags[flags.index("--camera_spread") + 1] == "1.5"


def test_a_second_call_records_only_the_missing_heaps(run):
    code, out, rows = run("data", BROKEN="rig_0001 rig_0004")
    assert code == 1 and len(rows) == 8
    assert (
        out.splitlines()[-1]
        == "RIG_VIEW_FAIL status=1 only 8 of 10 heaps recorded: "
        + (out.splitlines()[-1].split("recorded: ")[1])
    )
    code, out, rows = run("data")
    assert code == 0 and len(rows) == 10


def test_every_refusal_ends_in_its_token(run, tmp_path):
    for args, extra, reason in (
        ([], {}, "usage: "),
        (["data"], {"DRIVE_DIR": tmp_path / "none"}, "set DRIVE_DIR"),
        (["data"], {"CORPUS": tmp_path}, "set CORPUS"),
        (["data"], {"FEW": 10}, "want 1 <= FEW < HEAPS"),
        (["data"], {"OVERHEAD": "tripod"}, "OVERHEAD is phone, stand, left, right or"),
        (["read"], {}, "set ADAPTER"),
    ):
        code, out, _ = run(*args, **extra)
        assert code == 1 and out.splitlines()[-1].startswith(f"RIG_VIEW_FAIL status=1 {reason}")


@pytest.mark.parametrize(
    "extra, offset",
    [
        ({}, "-27.76,0,0,"),
        ({"OVERHEAD": "stand"}, "-39.95,0,0,"),
        ({"OVERHEAD": "shelf", "TEACHER": "--flow --descend_speed 2.5"}, "-10.05,-40.03,-6.5,"),
    ],
)
def test_data_records_the_view_of_the_chosen_overhead_camera(run, extra, offset):
    code, out, rows = run("data", **extra)
    assert code == 0, out
    for *_, args in rows:
        assert "--native_view" in args
        assert sum(a.startswith(f"--overhead_offset={offset}") for a in args) == 1
        # The caller's teacher stands behind the script's own flags: argparse takes the last.
        pace = [b for a, b in pairwise(args) if a == "--descend_speed"]
        assert pace == (["3.0", "2.5"] if "TEACHER" in extra else ["3.0"])
        assert ("--flow" in args) == ("TEACHER" in extra)


@pytest.mark.parametrize("scene", ["", "--wide_area", "--tray --tray_lean 45 --flat_tray"])
def test_the_recorder_takes_the_flags_of_each_scene(run, scene):
    from helpers import load_script

    code, out, rows = run("data", OVERHEAD="shelf", TEACHER="--part_looks", SCENE=scene)
    assert code == 0, out
    batch = load_script("mj_generate_batch")
    args = batch.parse_args(rows[0][3])
    assert args.tray == ("wide" not in scene) and args.deep_tray == (not scene)
    stress = batch.stress_from_args(args)
    assert (stress.wide_area, stress.flat_tray) == ("wide" in scene, "flat" in scene)


@pytest.mark.parametrize("overhead", ["phone", "stand", "shelf"])
def test_the_script_and_the_heap_clients_agree_on_the_view(overhead):
    """The views of the script parse, for the recorder and for the readiness suite."""
    import re
    import shlex

    from helpers import load_script

    text = SCRIPT.read_text()
    wrist = re.search(r'^CAMERAS="(.*)"$', text, re.MULTILINE)[1]
    cameras = shlex.split(wrist + re.search(rf'{overhead}\) CAMERAS\+="(.*)" ;;', text)[1])
    assert len(cameras) == 3
    batch, supervisor = load_script("mj_generate_batch"), load_script("run_gate_eval")
    scene = ["--out_dir", "/tmp/x", "--heap_k", "10", "--tray", "--sparse_gap", "0.035"]
    args = batch.parse_args([*scene, *cameras, "--native_view", "--camera_spread", "1.5"])
    block = batch.stress_from_args(args).block()
    assert block["native_view"] and block["camera_spread"] == 1.5
    assert supervisor.stress_block([*cameras, "--warp_back"])["warp_back"] is True
