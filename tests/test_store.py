import subprocess
from pathlib import Path

import pytest


def _row():
    return {
        "run_id": "r1",
        "git_sha": "abc",
        "dirty": False,
        "container_digest": None,
        "dataset": "synthetic",
        "split": "test",
        "seed": 0,
        "model": "mlp",
        "members": 5,
        "metrics": {"rmse": 0.1},
        "uq": {"coverage": 0.9, "width": 1.0, "spearman": 0.5, "ause": 0.1},
        "gate": {
            "eps": 0.1,
            "delta": 0.05,
            "eta": 0.1,
            "tau": 0.3,
            "accept_rate": 0.7,
            "risk": 0.04,
            "hours_saved": None,
        },
    }


def test_provenance_git_missing(tmp_path):
    from caetrust.store import provenance

    def run(*a, **k):
        raise FileNotFoundError("git")

    info = provenance.collect(tmp_path, 3, run=run)
    assert info["git_sha"] is None
    assert info["dirty"] is False
    assert info["seed"] == 3
    assert info["schema_version"] == 1


def test_provenance_dirty(tmp_path):
    from caetrust.store import provenance

    def run(cmd, **k):
        assert k.get("timeout") == 10
        out = "deadbeef\n" if "rev-parse" in cmd else " M file.py\n"
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    info = provenance.collect(tmp_path, 1, run=run)
    assert info["git_sha"] == "deadbeef"
    assert info["dirty"] is True
    assert set(info["packages"]) == {"numpy", "torch", "hydra-core"}


def test_roundtrip(tmp_path):
    from caetrust.store.leaderboard import append_row, read_rows

    p = tmp_path / "sub" / "lb.jsonl"
    assert read_rows(p) == []
    append_row(p, _row())
    append_row(p, _row())
    assert read_rows(p) == [_row(), _row()]


def test_missing_keys(tmp_path):
    from caetrust.store.leaderboard import append_row

    row = _row()
    del row["gate"]["tau"]
    del row["model"]
    with pytest.raises(ValueError) as e:
        append_row(Path(tmp_path) / "x.jsonl", row)
    assert "gate.tau" in str(e.value) and "model" in str(e.value)
