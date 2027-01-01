"""real_film_latency.py on a made-up run: the clocks, the fit and the token contract."""

import ast
import json
import subprocess
import sys

import numpy as np
import pytest

from helpers import ROOT, load_script

SCRIPT = ROOT / "scripts" / "real_film_latency.py"
latency = load_script(SCRIPT)

HZ = 200.0
DAEMON_TO_WALL = 1.7e9  # s: the wall clock at the daemon's zero
WALL_MINUS_MONO = 1.7e9 - 5000.0  # s


def arm(seconds=60.0, seed=0):
    """(t, q) of an arm that goes and stands in turn: t (n,) in daemon seconds, q (n, 7)."""
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, seconds, 1.0 / HZ)
    speed = np.zeros((len(t), 7))
    at = 1.0
    while at < seconds - 3.0:
        move = rng.uniform(0.6, 1.8)
        on = (t >= at) & (t < at + move)
        bell = np.sin(np.pi * (t[on] - at) / move) ** 2  # a smooth start and stop
        speed[on, :6] = bell[:, None] * rng.uniform(-1.0, 1.0, 6)
        at += move + rng.uniform(0.4, 1.5)
    return t, np.cumsum(speed, axis=0) / HZ


def telemetry_file(path, t, q):
    rows = [json.dumps({"k": "header", "version": 1})]
    for i in range(len(t)):
        rows.append(json.dumps({"k": "l", "t": float(t[i]), "q": q[i].tolist()}))
        if i % 100 == 99:  # a drain, written up to 40 ms after its last row
            late = 0.002 + 0.038 * ((i // 100) % 7) / 6
            wall_ns = int((t[i] + DAEMON_TO_WALL + late) * 1e9)
            rows.append(json.dumps({"k": "d", "unix_ns": wall_ns, "t": float(t[i])}))
    path.write_text("\n".join(rows) + "\n")


def arrivals_of(t, true_ms, seed=1):
    """Arrival times (monotonic s) of about five frames a second, with a few dropped."""
    rng = np.random.default_rng(seed)
    mono0 = t[0] + DAEMON_TO_WALL - WALL_MINUS_MONO
    times = mono0 + 0.5 + np.cumsum(rng.uniform(0.2, 0.233, int((t[-1] - t[0] - 1.0) / 0.22)))
    return times[rng.random(len(times)) > 0.05], mono0, true_ms / 1000.0


def test_the_telemetry_s_clock_pair_is_the_tightest_drain(tmp_path):
    t, q = arm(10.0)
    telemetry_file(tmp_path / "run.jsonl", t, q)
    got_t, got_q, offset = latency.read_telemetry(tmp_path / "run.jsonl")
    assert got_t.shape == t.shape and got_q.shape == (len(t), 6)  # the jaw is left out
    assert offset == pytest.approx(DAEMON_TO_WALL + 0.002, abs=1e-4)


def test_the_path_length_adds_up_the_steps():
    q = np.array([[0.0, 0.0], [3.0, 4.0], [3.0, 4.0], [0.0, 0.0]])
    assert latency.path_length(np.arange(4.0), q).tolist() == [0.0, 5.0, 5.0, 10.0]


def test_equal_values_share_their_mean_rank():
    assert latency.ranks(np.array([0.0, 5.0, 0.0, 9.0, 0.0])).tolist() == [1.0, 3.0, 1.0, 4.0, 1.0]
    assert latency.rank_correlation(np.array([1.0, 2.0, 3.0]), np.array([10.0, 20.0, 90.0])) == 1.0
    assert latency.rank_correlation(np.array([1.0, 2.0, 3.0]), np.zeros(3)) == 0.0


@pytest.mark.parametrize("true_ms", [40.0, 95.0, 150.0])
def test_the_fit_finds_the_latency_of_a_picture_that_follows_the_arm(true_ms):
    t, q = arm()
    way = latency.path_length(t, q[:, :6])
    times, mono0, lag = arrivals_of(t, true_ms)
    t_mono = t - t[0] + mono0
    shown = np.interp(times - lag, t_mono, way)  # what each frame shows of the arm's way
    rng = np.random.default_rng(2)
    change = np.tanh(3.0 * np.diff(shown)) + 0.02 * rng.standard_normal(len(times) - 1)
    out = latency.fit(change, times[:-1], times[1:], t_mono, way, latency.grid("0:400:5"), 100, 0)
    assert abs(out["latency_ms"] - true_ms) <= 15.0 and out["corr"] > 0.8
    low, high = out["interval95_ms"]
    assert low - 10.0 <= true_ms <= high + 10.0 and high - low <= 100.0  # coarse: 5 frames/s
    assert not out["at_grid_edge"] and len(out["curve"]["corr"]) == 81


def film_of(tmp_path, true_ms):
    """A film and a telemetry file of one made-up run: the wrist picture is a texture that
    slides with the arm's way."""
    cv2 = pytest.importorskip("cv2")
    t, q = arm()
    telemetry_file(tmp_path / "run.jsonl", t, q)
    way = latency.path_length(t, q[:, :6])
    times, mono0, lag = arrivals_of(t, true_ms)
    film = tmp_path / "run.film"
    film.mkdir()
    pair = {"mono_ns": int(mono0 * 1e9), "unix_ns": int((mono0 + WALL_MINUS_MONO) * 1e9)}
    (film / "calls.jsonl").write_text(json.dumps(pair) + "\n")
    rng = np.random.default_rng(3)
    texture = cv2.GaussianBlur(rng.integers(0, 256, (540, 2400), dtype=np.uint8), (0, 0), 6)
    texture = cv2.normalize(texture, None, 0, 255, cv2.NORM_MINMAX)
    shown = np.interp(times - lag, t - t[0] + mono0, way)
    for at, place in zip(times, shown, strict=True):
        left = round(place * 40.0) % (2400 - 960)
        cv2.imwrite(str(film / f"wrist_{round(at * 1e9)}.jpg"), texture[:, left : left + 960])
    cv2.imwrite(str(film / f"overhead_{int(times[0] * 1e9)}.jpg"), texture[:, :960])
    return film, tmp_path / "run.jsonl"


def _run(*args):
    out = subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    return out.returncode, [x for x in out.stdout.splitlines() if x.startswith("FILMLAT_")]


def test_a_filmed_run_gives_its_latency(tmp_path):
    film, telemetry = film_of(tmp_path, 95.0)
    out = tmp_path / "latency.json"
    code, lines = _run("--film", str(film), "--telemetry", str(telemetry), "--out", str(out))
    assert code == 0 and len(lines) == 1 and lines[0].startswith("FILMLAT_OK ")
    info = json.loads(lines[0].partition(" ")[2])
    assert abs(info["latency_ms"] - 95.0) <= 20.0 and info["pairs"] > 200 and "curve" not in info
    assert len(json.loads(out.read_text())["curve"]["corr"]) == 81


def test_a_film_with_too_few_frames_fails_with_its_reason(tmp_path):
    film, telemetry = film_of(tmp_path, 95.0)
    code, lines = _run("--film", str(film), "--telemetry", str(telemetry), "--camera", "overhead")
    assert code == 1 and "no overhead frames" in json.loads(lines[0].partition(" ")[2])["reason"]


def test_the_script_honours_the_token_contract_in_its_text():
    text = SCRIPT.read_text()
    assert "FILMLAT_OK " in text and "FILMLAT_FAIL " in text and "os._exit(main())" in text
    body = ast.parse(text).body
    top = {a.name for n in body if isinstance(n, ast.Import) for a in n.names}
    top |= {n.module for n in body if isinstance(n, ast.ImportFrom) and n.module}
    assert "cv2" not in top and not any(m.startswith("maker_arm_lab") for m in top)


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["--film", "f", "--telemetry", "t", "--grid", "0:400"],
        ["--film", "f", "--telemetry", "t", "--grid", "400:0:5"],
        ["--film", "f", "--telemetry", "t", "--min_pairs", "1"],
    ],
)
def test_a_usage_error_prints_one_failing_token(argv):
    code, lines = _run(*argv)
    assert code == 2 and len(lines) == 1
    assert json.loads(lines[0].partition(" ")[2])["reason"].startswith("usage: ")


def test_records_that_are_not_there_print_one_failing_token(tmp_path):
    code, lines = _run(
        "--film", str(tmp_path / "no.film"), "--telemetry", str(tmp_path / "no.jsonl")
    )
    assert code == 1 and len(lines) == 1 and lines[0].startswith("FILMLAT_FAIL ")
