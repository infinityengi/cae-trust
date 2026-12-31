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
def cache(tmp_path_factory):
    from caetrust.data.airfrans_fixture import write_case, write_manifest
    from caetrust.data.airfrans_tensors import write_cache

    root = tmp_path_factory.mktemp("d")
    for n in NAMES:
        write_case(root, n, n_wall=20, n_layers=4)
    write_manifest(root, {"full_train": NAMES[:2], "full_test": NAMES[2:]})
    out = root / "cache"
    write_cache(root, NAMES, out)
    return out


def _cfg(cache, ckpt, **kw):
    from caetrust.train.airfrans_train import TrainConfig

    base = dict(
        cache_dir=str(cache),
        names_train=NAMES[:2],
        ckpt_dir=str(ckpt),
        epochs=3,
        subsampling=100,
        device="cpu",
        **TINY,
    )
    base.update(kw)
    return TrainConfig(**base)


def test_defaults():
    from caetrust.train.airfrans_train import TrainConfig

    c = TrainConfig(cache_dir="a", names_train=["x"], ckpt_dir="b")
    assert (c.epochs, c.lr, c.batch_size, c.subsampling) == (398, 1e-3, 1, 32000)
    assert c.lambda_surf == 1.0 and c.scheduler == "onecycle" and c.ckpt_every == 1


def test_resume_rejects_incompatible_config(cache, tmp_path):
    from caetrust.train.airfrans_train import train_member

    train_member(_cfg(cache, tmp_path / "c"), stop_after_epoch=1)
    for change in ({"epochs": 5}, {"seed": 1}, {"names_train": NAMES[:1]}):
        with pytest.raises(ValueError, match="cannot resume"):
            train_member(_cfg(cache, tmp_path / "c", **change))
    assert torch.load(tmp_path / "c" / "last.pt", weights_only=False)["epoch"] == 1


def test_should_stop_leaves_a_resumable_checkpoint(cache, tmp_path):
    from caetrust.train.airfrans_train import train_member

    done = []
    s = train_member(
        _cfg(cache, tmp_path / "c"),
        should_stop=lambda epoch, secs: "halt" if epoch >= 2 else None,
        on_epoch=done.append,
    )
    assert (s["epochs_done"], s["stop_reason"], done) == (2, "halt", [1, 2])
    assert torch.load(tmp_path / "c" / "last.pt", weights_only=False)["epoch"] == 2
    assert train_member(_cfg(cache, tmp_path / "c"))["epochs_done"] == 3


def test_loss_decreases(cache, tmp_path):
    from caetrust.train.airfrans_train import train_member

    s = train_member(_cfg(cache, tmp_path / "c", epochs=8, lr=5e-3))
    assert s["epochs_done"] == 8
    assert s["epoch_losses"][-1] < s["epoch_losses"][0]


def test_resume_bit_identical(cache, tmp_path):
    from caetrust.train.airfrans_train import train_member

    train_member(_cfg(cache, tmp_path / "full"))
    train_member(_cfg(cache, tmp_path / "res"), stop_after_epoch=1)
    assert torch.load(tmp_path / "res" / "last.pt", weights_only=False)["epoch"] == 1
    s = train_member(_cfg(cache, tmp_path / "res"))
    assert s["epochs_done"] == 3
    a = torch.load(tmp_path / "full" / "last.pt", weights_only=False)["model"]
    b = torch.load(tmp_path / "res" / "last.pt", weights_only=False)["model"]
    assert a.keys() == b.keys()
    for k in a:
        assert torch.equal(a[k], b[k]), k


def test_normalizer_train_only(cache, tmp_path):
    from caetrust.data.airfrans_tensors import Normalizer, read_cache
    from caetrust.train.airfrans_train import train_member

    train_member(_cfg(cache, tmp_path / "c", epochs=1))
    ck = torch.load(tmp_path / "c" / "last.pt", weights_only=False)
    want = Normalizer().fit([read_cache(cache, n)[:2] for n in NAMES[:2]]).to_dict()
    for k, v in want.items():
        np.testing.assert_array_equal(ck["normalizer"][k], v)
    other = Normalizer().fit([read_cache(cache, n)[:2] for n in NAMES]).to_dict()
    assert not np.allclose(other["mean_x"], want["mean_x"])
    assert "provenance" in ck and "host" in ck and ck["cfg"]["seed"] == 0


def test_summary(cache, tmp_path):
    from caetrust.train.airfrans_train import train_member

    train_member(_cfg(cache, tmp_path / "c", epochs=2))
    s = json.loads((tmp_path / "c" / "SUMMARY.json").read_text())
    for k in ("host", "resources", "git_sha", "cfg", "final_train_loss", "wall_s", "epoch_seconds"):
        assert k in s
    assert len(s["epoch_seconds"]) == 2 and s["epochs_done"] == 2

    def strings(o):
        if isinstance(o, str):
            yield o
        elif isinstance(o, dict):
            for v in o.values():
                yield from strings(v)
        elif isinstance(o, list):
            for v in o:
                yield from strings(v)

    assert not any(x.startswith("/home") for x in strings(s))


def test_main_overrides(cache, tmp_path):
    from caetrust.train.airfrans_train import main

    main(
        [
            "--config",
            "configs/train/airfrans.yaml",
            f"cache_dir={cache}",
            f"ckpt_dir={tmp_path / 'm'}",
            f"names_train=[{NAMES[0]}]",
            "epochs=1",
            "subsampling=100",
            "device=cpu",
            "n_layers=1",
            "n_hidden=16",
            "n_heads=2",
            "slice_num=4",
        ]
    )
    assert (tmp_path / "m" / "SUMMARY.json").exists()
