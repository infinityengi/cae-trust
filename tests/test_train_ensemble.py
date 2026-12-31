import json

import numpy as np
import pytest
import torch

NAMES = [
    "airFoil2D_SST_40.000_-2.000_3.000_4.000_10.000",
    "airFoil2D_SST_50.000_1.000_2.000_3.000_9.000",
    "airFoil2D_SST_60.000_2.000_1.000_5.000_11.000",
]
TINY = dict(n_layers=1, n_hidden=16, n_heads=2, slice_num=4, mlp_ratio=1.0)


@pytest.fixture(scope="module")
def case_dir(tmp_path_factory):
    from caetrust.data.airfrans_fixture import write_case, write_manifest
    from caetrust.data.airfrans_tensors import write_cache

    root = tmp_path_factory.mktemp("d")
    for n in NAMES:
        write_case(root, n, n_wall=20, n_layers=4)
    write_manifest(root, {"full_train": NAMES, "full_test": NAMES})
    write_cache(root, NAMES, root / "cache")
    return root


def _cfg(case_dir, ckpt, **kw):
    from caetrust.train.airfrans_train import TrainConfig

    base = dict(
        cache_dir=str(case_dir / "cache"),
        names_train=NAMES,
        ckpt_dir=str(ckpt),
        seed=3,
        epochs=3,
        subsampling=100,
        device="cpu",
        **TINY,
    )
    base.update(kw)
    return TrainConfig(**base)


@pytest.fixture(scope="module")
def trained(case_dir, tmp_path_factory):
    from caetrust.train.ensemble import train_ensemble

    ck = tmp_path_factory.mktemp("ens")
    train_ensemble(_cfg(case_dir, ck, epochs=6, lr=5e-3), members=2)
    return ck


def test_ensemble_json(trained):
    j = json.loads((trained / "ENSEMBLE.json").read_text())
    assert len(j["members"]) == 2
    m = j["members"]
    assert m[0]["seed"] == 3000 and m[1]["seed"] == 3001
    assert m[0]["dir"] == "member_0" and m[1]["dir"] == "member_1"
    assert m[0]["last_pt_sha256"] != m[1]["last_pt_sha256"]
    assert "git_sha" in j
    a = torch.load(trained / "member_0" / "last.pt", weights_only=False)["model"]
    b = torch.load(trained / "member_1" / "last.pt", weights_only=False)["model"]
    assert any(not torch.equal(a[k], b[k]) for k in a)


def test_only_trains_selected(case_dir, tmp_path):
    from caetrust.train.ensemble import train_ensemble

    train_ensemble(_cfg(case_dir, tmp_path, epochs=1), members=2, only=[1])
    assert (tmp_path / "member_1" / "last.pt").exists()
    assert not (tmp_path / "member_0").exists()
    assert not (tmp_path / "ENSEMBLE.json").exists()


def test_predict_shape_and_aggregate(trained):
    from caetrust.train.ensemble import TransolverEnsemble
    from caetrust.uq.ensemble import aggregate

    ens = TransolverEnsemble.from_dir(trained)
    X = np.random.default_rng(0).normal(size=(11, 7)).astype(np.float32)
    pn = ens.predict_normalised(X)
    assert pn.shape == (2, 11, 4)
    ph = ens.predict_physical(X)
    assert ph.shape == (2, 11, 4)
    mean, std = aggregate(ph[:, :, 0])
    assert mean.shape == (11,) and std.shape == (11,)
    assert np.allclose(ph, pn * ens.normalizer.std_y + ens.normalizer.mean_y, rtol=1e-4, atol=1e-4)


def test_ensemble_eval(trained, case_dir):
    from caetrust.train.ensemble import ensemble_eval

    r = ensemble_eval(trained, case_dir, NAMES)
    assert len(r["cl_std"]) == len(NAMES) and len(r["cd_std"]) == len(NAMES)
    mean_member = np.mean([r["members"][i]["volume"] for i in range(2)])
    assert r["ensemble"]["volume"] <= 1.05 * mean_member
    assert "volume" in r["member0"]


def test_normaliser_mismatch(case_dir, tmp_path):
    from caetrust.train.ensemble import TransolverEnsemble, train_ensemble

    train_ensemble(_cfg(case_dir, tmp_path, epochs=1), members=2)
    p = tmp_path / "member_1" / "last.pt"
    ck = torch.load(p, weights_only=False)
    ck["normalizer"]["mean_x"][0] += 1.0
    torch.save(ck, p)
    with pytest.raises(ValueError):
        TransolverEnsemble.from_dir(tmp_path)
