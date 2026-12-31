import hydra.errors
import pytest


def test_defaults():
    from caetrust.config import load

    cfg = load()
    assert cfg.uq.members == 5
    assert cfg.calib.alpha == 0.1
    assert cfg.gate.delta == 0.1


def test_overrides():
    from caetrust.config import load

    cfg = load(["gate.delta=0.2", "seed=3"])
    assert cfg.gate.delta == 0.2
    assert cfg.seed == 3


def test_unknown_option_raises():
    from caetrust.config import load

    with pytest.raises(hydra.errors.HydraException):
        load(["model=does_not_exist"])
