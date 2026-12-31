import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from caetrust.data import bracket


@pytest.fixture
def fake(monkeypatch):
    state = {"t": 0.0, "calls": []}

    def work(args):
        state["calls"].append(args[0])
        state["t"] += 60.0
        row = {
            "id": args[0],
            "kind": args[1],
            "params": args[2],
            "mesh_size": 1.0,
            "error": None,
            "wall_s": 1.0,
        }
        if args[6] is not None:
            row["refine_size"] = args[6]
        return row

    monkeypatch.setattr(bracket, "_work", work)
    monkeypatch.setattr(bracket, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(bracket, "_clock", lambda: state["t"])
    monkeypatch.setattr(bracket, "ccx_version", lambda i: "x")
    monkeypatch.setattr(bracket, "gmsh_version", lambda i: "x")
    monkeypatch.setattr(bracket, "image_digest", lambda i: "x")
    monkeypatch.setattr(bracket, "collect", lambda r, n: {"git_sha": "x"})
    return state


def _designs(n=6):
    d = bracket.pilot_designs()
    while len(d) < n:
        d = d + d
    out = []
    for i, (_, kind, p) in enumerate(d[:n]):
        out.append((f"d{i}", kind, p))
    return out


def _man(out):
    return json.loads((out / "manifest.json").read_text())


def test_budget_stops_early_then_rerun_completes(fake, tmp_path):
    ds = _designs()
    res = bracket.build_dataset(
        ds, tmp_path, workers=1, mesh_size=1.0, refine=True, solver="S", time_budget_min=2.5
    )
    m = _man(tmp_path)
    assert m["complete"] is False and m["n_pending"] == 3
    assert m["refine"] is True and m["solver"] == "S"
    rows = [json.loads(x) for x in res.read_text().splitlines()]
    assert [r["id"] for r in rows] == ["d0", "d1", "d2"]  # completion order, flushed
    fake["calls"].clear()
    bracket.build_dataset(ds, tmp_path, workers=1, mesh_size=1.0, refine=True, solver="S")
    assert fake["calls"] == ["d3", "d4", "d5"]
    m = _man(tmp_path)
    assert m["complete"] is True and m["n_pending"] == 0


def test_kill_mid_batch_keeps_finished_rows(fake, tmp_path, monkeypatch):
    ds = _designs(4)

    def work(args):
        if args[0] == "d2":
            raise KeyboardInterrupt
        return {
            "id": args[0],
            "kind": args[1],
            "params": args[2],
            "mesh_size": 1.0,
            "error": None,
            "wall_s": 1.0,
        }

    monkeypatch.setattr(bracket, "_work", work)
    with pytest.raises(KeyboardInterrupt):
        bracket.build_dataset(ds, tmp_path, workers=1, mesh_size=1.0)
    ids = [json.loads(x)["id"] for x in (tmp_path / "results.jsonl").read_text().splitlines()]
    assert ids == ["d0", "d1"]


def test_budget_run_exits_zero_and_writes_summary(fake, tmp_path, monkeypatch):
    monkeypatch.setattr(bracket, "designs_m2", lambda: _designs())
    s = tmp_path / "s.json"
    rc = bracket.main(
        [
            "build",
            "--out",
            str(tmp_path / "o"),
            "--workers",
            "1",
            "--time-budget-min",
            "1.5",
            "--summary",
            str(s),
        ]
    )
    assert rc == 0
    d = json.loads(s.read_text())
    assert d["complete"] is False and d["n_pending"] > 0
