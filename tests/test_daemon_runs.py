"""The daemon-run helper: the files it writes are the files that the pinned ``maker-arm-cli``
reads, and a test without the CLI fails instead of skipping."""

import json

import numpy as np
import pytest

import daemon_runs

DT = 0.005


def _rows(path):
    lines = path.read_text().splitlines()
    return json.loads(lines[0])["header"], [json.loads(line) for line in lines[1:]]


def test_samples_reads_a_written_run(tmp_path):
    n = 400
    t = np.arange(n) * DT
    q = np.array(daemon_runs.EXCITE_CENTER) + 0.2 * np.sin(np.outer(t, np.arange(1, 7)))
    dq = 0.2 * np.arange(1, 7) * np.cos(np.outer(t, np.arange(1, 7)))
    clamped = np.zeros(n, dtype=bool)
    clamped[50] = True
    gate = np.ones(n)
    gate[100:120] = 0.0
    prompt = ("prompt", "push", t[200] - DT / 2, t[239] + DT / 2)
    run = daemon_runs.write_run(
        tmp_path, "r", t, q, dq, np.zeros((n, 6)), gate=gate, clamped=clamped, segments=[prompt]
    )
    header, rows = _rows(daemon_runs.samples([run], None, tmp_path / "s.jsonl"))
    assert header["hold_steps"] is None
    assert len(rows) == n
    not_free = {k for k, row in enumerate(rows) if not row["free"]}
    assert not_free == {50, *range(100, 120), *range(200, 240)}
    assert np.allclose([row["q"] for row in rows], q, atol=1e-12)


def test_the_helper_fails_without_the_cli(tmp_path, monkeypatch):
    monkeypatch.setenv("MAKER_ARM_CLI", str(tmp_path / "missing"))
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(pytest.fail.Exception, match="cargo install"):
        daemon_runs.samples([tmp_path / "r.jsonl"], None, tmp_path / "s.jsonl")


def test_the_helper_never_takes_the_cli_from_path(tmp_path, monkeypatch):
    # PATH can hold the arm's daemon, of another revision than the pin
    fake = tmp_path / "maker-arm-cli"
    fake.write_text("#!/bin/sh\nexit 0\n")
    fake.chmod(0o755)
    monkeypatch.delenv("MAKER_ARM_CLI", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(pytest.fail.Exception, match="MAKER_ARM_CLI"):
        daemon_runs.cli()


def test_bench_runs_are_daemon_runs(tmp_path):
    (run,) = daemon_runs.bench_runs(tmp_path, 1, 1)
    assert run.suffix == ".jsonl" and run.with_suffix(".marks.json").exists()
    _, rows = _rows(daemon_runs.samples([run], 5, tmp_path / "s.jsonl"))
    assert np.mean([row["free"] for row in rows]) >= 0.9
