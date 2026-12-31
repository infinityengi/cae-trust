"""AirfRANS case names, air constants and paths (synthetic names only)."""

import pytest

EXAMPLE = "airFoil2D_SST_43.597_5.932_3.551_3.1_1.0_18.252"


def test_example_parses():
    from caetrust.data.airfrans import CaseParams, make_name

    c = CaseParams.from_name(EXAMPLE)
    assert c.name == EXAMPLE
    assert c.turbulence == "SST"
    assert c.u_inf == 43.597
    assert c.aoa_deg == 5.932
    assert c.digits == (3.551, 3.1, 1.0, 18.252)
    assert c.family == "naca5_reflex"
    assert c.n_iter == 20000
    assert make_name(c.turbulence, c.u_inf, c.aoa_deg, c.digits) == EXAMPLE


def test_families():
    from caetrust.data.airfrans import FAMILIES, CaseParams

    assert FAMILIES == ("naca4", "naca5", "naca5_reflex")
    assert CaseParams.from_name("airFoil2D_SST_50.0_-3.2_2.0_4.0_12.0").family == "naca4"
    assert CaseParams.from_name("airFoil2D_SA_50.0_3.2_3.0_3.1_0.0_12.0").family == "naca5"


def test_n_iter():
    from caetrust.data.airfrans import CaseParams

    assert CaseParams.from_name("airFoil2D_SST_50.0_12.5_2.0_4.0_12.0").n_iter == 40000
    assert CaseParams.from_name("airFoil2D_SST_50.0_-10.0_2.0_4.0_12.0").n_iter == 20000


@pytest.mark.parametrize(
    "bad",
    [
        "foil_SST_50.0_3.0_2.0_4.0_12.0",
        "airFoil2D_SST_50.0_3.0_4.0_12.0",
        "airFoil2D_SST_50.0_3.0_2.0_4.0_12.0_1.0_2.0",
        "airFoil2D_SST_50.0_3.0_3.0_3.1_2.0_12.0",
        "airFoil2D_SST_fast_3.0_2.0_4.0_12.0",
        "airFoil2D_kEpsilon_50.0_3.0_2.0_4.0_12.0",
    ],
)
def test_bad_names(bad):
    from caetrust.data.airfrans import CaseParams

    with pytest.raises(ValueError):
        CaseParams.from_name(bad)


def test_air_constants():
    from caetrust.data.airfrans import NU, RHO, CaseParams

    assert 1.5e-5 < NU < 1.6e-5
    assert abs(RHO - 1.1839) < 1e-3
    assert CaseParams.from_name(EXAMPLE).reynolds == 43.597 / NU


def test_case_paths():
    from pathlib import Path

    from caetrust.data.airfrans import case_paths

    p = case_paths(Path("/d"), "n")
    assert p == {
        "internal": Path("/d/n/n_internal.vtu"),
        "aerofoil": Path("/d/n/n_aerofoil.vtp"),
        "freestream": Path("/d/n/n_freestream.vtp"),
    }


def test_deps():
    import airfrans  # noqa: F401
    import pyvista

    assert hasattr(pyvista.DataSet, "ptc")


def test_dataset_dir(tmp_path):
    from caetrust.data.airfrans import dataset_dir

    assert dataset_dir(tmp_path) == tmp_path
    (tmp_path / "Dataset").mkdir()
    assert dataset_dir(tmp_path) == tmp_path
    (tmp_path / "Dataset" / "manifest.json").write_text("{}")
    assert dataset_dir(tmp_path) == tmp_path / "Dataset"
