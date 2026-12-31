import json

import pytest


def test_hours_saved_arithmetic():
    from caetrust.report.ledger import hours_saved

    assert hours_saved(100, 40, 2.0, 0.0) == pytest.approx(120.0)
    assert hours_saved(100, 40, 2.0, 0.01) == pytest.approx(119.0)
    assert hours_saved(100, 40, 2.0, 0.0, train_h=10.0, studies=5) == pytest.approx(118.0)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_run_synthetic_acceptance(seed):
    from caetrust.bench import run_synthetic
    from caetrust.config import load

    cfg = load([f"seed={seed}"])
    row = run_synthetic(cfg)
    assert abs(row["uq"]["coverage"] - 0.90) <= 0.02
    assert row["gate"]["risk"] <= cfg.gate.delta + 0.02
    assert row["gate"]["accept_rate"] > 0
    assert row["dataset"] == "synthetic" and row["split"] == "test"
    assert row["model"] == "rff_ridge"


def test_cli_bench_writes_valid_row(tmp_path, capsys):
    from caetrust.cli import main
    from caetrust.store.leaderboard import read_rows

    out = tmp_path / "lb.jsonl"
    assert main(["bench", "synthetic", "--seed", "1", "--out", str(out)]) == 0
    rows = read_rows(out)
    assert len(rows) == 1
    assert rows[0]["seed"] == 1
    json.dumps(rows[0])
    assert capsys.readouterr().out.strip()
