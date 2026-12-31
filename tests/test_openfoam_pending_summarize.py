import json

import pytest

NAME = None


def _name():
    from caetrust.data.airfrans import make_name

    return make_name("SST", 30.0, 4.0, (0, 0, 12))


def _row(name, *, status="ok", recipe_ok=True, digest="sha256:a", turb="SST"):
    from caetrust.data.airfrans import CaseParams
    from caetrust.solvers.openfoam import params_yaml

    p = CaseParams.from_name(name)
    recipe = params_yaml(p, turbulence=turb)
    if not recipe_ok:
        recipe = {**recipe, "n_iter": recipe["n_iter"] + 1}
    return {
        "name": name, "family": p.family, "aoa_deg": p.aoa_deg, "turbulence": turb,
        "recipe_override": False, "n_iter": recipe["n_iter"], "n_proc": 16,
        "cl": 1.0, "cd": 0.1, "cl_ref": 1.0, "cd_ref": 0.1, "dcl_abs": 0.0, "dcd_rel": 0.0,
        "pass": True, "wall_s": 1.0, "s_per_iter": 0.5, "final_residuals": {},
        "driver": None, "image_digest": digest, "naca_sha": "x", "recipe": recipe,
        "host": {}, "resources": None, "status": status, "error": None,
    }  # fmt: skip


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def _main(*a):
    from caetrust.solvers.openfoam import main

    return main([str(x) for x in a])


def test_pending_counting_row_removes_name(tmp_path, capsys):
    n = _name()
    f = _write(tmp_path / "a.jsonl", [_row(n)])
    assert _main("pending", "--data", tmp_path, "--names", n, "--rows", f) == 0
    assert capsys.readouterr().out.split() == []


def test_pending_missing_file_is_empty(tmp_path, capsys):
    n = _name()
    _main("pending", "--data", tmp_path, "--names", n, "--rows", tmp_path / "none.jsonl")
    assert capsys.readouterr().out.split() == [n]


def test_pending_mismatch_and_error_rows_are_pending(tmp_path, capsys):
    n = _name()
    for rows in ([_row(n, recipe_ok=False)], [_row(n, status="error")]):
        f = _write(tmp_path / "a.jsonl", rows)
        _main("pending", "--data", tmp_path, "--names", n, "--rows", f)
        assert capsys.readouterr().out.split() == [n]


def test_pending_later_rows_win(tmp_path, capsys):
    n = _name()
    f = _write(tmp_path / "a.jsonl", [_row(n), _row(n, status="error")])
    g = _write(tmp_path / "b.jsonl", [_row(n, status="error")])
    _main("pending", "--data", tmp_path, "--names", n, "--rows", f)
    assert capsys.readouterr().out.split() == [n]
    h = _write(tmp_path / "c.jsonl", [_row(n)])
    _main("pending", "--data", tmp_path, "--names", n, "--rows", g, "--rows", h)
    assert capsys.readouterr().out.split() == []


def test_summarize_merges(tmp_path, capsys):
    n = _name()
    f = _write(tmp_path / "a.jsonl", [_row(n, status="error", digest=None)])
    g = _write(tmp_path / "b.jsonl", [_row(n, digest="sha256:b")])
    h = tmp_path / "none.jsonl"
    out = tmp_path / "s" / "summary.json"
    rc = _main("summarize", "--data", tmp_path, "--names", n, "--rows", f, "--rows", g,
               "--rows", h, "--summary", out)  # fmt: skip
    assert rc == 0
    s = json.loads(out.read_text())
    assert s["complete"] is True
    assert s["n_done"] == 1 and s["n_requested"] == 1
    assert s["n_row_files"] == 3
    assert s["image_digests"] == ["sha256:b"]
    assert "/home" not in out.read_text()
    assert "SUMMARY" in capsys.readouterr().out


def test_summarize_incomplete_and_digests_sorted(tmp_path):
    from caetrust.data.airfrans import make_name

    n1 = _name()
    n2 = make_name("SST", 30.0, 5.0, (0, 0, 12))
    f = _write(tmp_path / "a.jsonl", [_row(n1, digest="sha256:z"), _row(n2, status="error")])
    g = _write(tmp_path / "b.jsonl", [_row(n1, digest="sha256:b")])
    out = tmp_path / "summary.json"
    _main("summarize", "--data", tmp_path, "--names", f"{n1},{n2}", "--rows", f, "--rows", g,
          "--summary", out)  # fmt: skip
    s = json.loads(out.read_text())
    assert s["complete"] is False
    assert s["n_row_files"] == 2


def test_resolve_skips_counting_rows(tmp_path, monkeypatch):
    import caetrust.solvers.openfoam as of

    n = _name()
    out = tmp_path / "out"
    out.mkdir()
    _write(out / "results.jsonl", [_row(n)])

    def boom(*a, **k):
        raise AssertionError("run_case must not be called")

    monkeypatch.setattr(of, "run_case", boom)
    s = of.resolve([n], tmp_path, out, turbulences=("name",), budget_min=10, timeout_min=5,
                   summary_path=tmp_path / "s.json")  # fmt: skip
    assert s["complete"] is True and s["n_done"] == 1


def test_run_case_has_image_source_key(tmp_path, monkeypatch):
    import caetrust.solvers.openfoam as of
    from caetrust.data.airfrans import CaseParams

    monkeypatch.setattr(of, "image_digest", lambda image: "sha256:d")
    monkeypatch.setattr(of, "_solve", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    monkeypatch.setattr(of, "image_source", lambda image=None: "sha256:src")
    row = of.run_case(CaseParams.from_name(_name()), tmp_path, tmp_path, timeout_s=1)
    assert row["image_source"] == "sha256:src"


@pytest.mark.parametrize("sel", ["pilot"])
def test_select_arg_accepted(sel):
    from caetrust.solvers.openfoam import _build_parser

    a = _build_parser().parse_args(["pending", "--data", ".", "--select", sel, "--rows", "x"])
    assert a.cmd == "pending"
