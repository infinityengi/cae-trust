import json
from pathlib import Path

import pytest

from caetrust.report import figures

RESULTS = Path(__file__).resolve().parents[1] / "results"


def test_build_draws_every_bracket_figure(tmp_path):
    from caetrust import bracket_study
    from caetrust.bracket_demo import synthetic_bracket_dataset

    data, res = tmp_path / "data", tmp_path / "results"
    synthetic_bracket_dataset(data, n_in=160, n_thin=8, n_rot=8)
    res.mkdir()
    st = bracket_study.run_study(data, seeds=1, splits=1, epochs=100, B=20)
    (res / "bracket-study.json").write_text(json.dumps(st))
    (res / "airfrans-resolve.json").write_text((RESULTS / "airfrans-resolve.json").read_text())
    names = figures.build(res, tmp_path / "fig")
    assert len(names) == 9
    assert all((tmp_path / "fig" / n).stat().st_size > 5000 for n in names)


def test_airfrans_figures_refuse_unmeasured_study(tmp_path):
    with pytest.raises(ValueError, match="placeholder"):
        figures.airfrans(tmp_path, {"costs": {"measured": False}})
