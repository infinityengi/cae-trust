"""Transolver (physics attention) model: shape, symmetry, gradients, slices, overfit, size."""

import pytest

torch = pytest.importorskip("torch")

TINY = dict(in_dim=7, out_dim=4, n_layers=2, n_hidden=16, n_heads=2, slice_num=4)


def _tiny():
    from caetrust.models.transolver import Transolver

    torch.manual_seed(0)
    return Transolver(**TINY)


def test_output_shape():
    m = _tiny()
    assert m(torch.randn(3, 50, 7)).shape == (3, 50, 4)


def test_fixture_case_points(tmp_path):
    import pyvista as pv

    from caetrust.data.airfrans import case_paths
    from caetrust.data.airfrans_fixture import write_case, write_manifest

    name = "airFoil2D_SST_40.0_0.0_0.0_0.0_12.0"
    write_case(tmp_path, name, n_wall=40, n_layers=4)
    write_manifest(tmp_path, {"train": [name]})
    pts = pv.read(case_paths(tmp_path, name)["internal"]).points[:, :2]
    x = torch.zeros(1, len(pts), 7)
    x[0, :, :2] = torch.tensor(pts, dtype=torch.float32)
    y = _tiny()(x)
    assert y.shape == (1, len(pts), 4) and torch.isfinite(y).all()


def test_permutation_equivariant():
    m = _tiny().eval()
    x = torch.randn(2, 40, 7)
    perm = torch.randperm(40)
    with torch.no_grad():
        a = m(x)[:, perm]
        b = m(x[:, perm])
    assert torch.allclose(a, b, atol=1e-5)


def test_gradients_reach_every_parameter():
    m = _tiny()
    m(torch.randn(2, 30, 7)).pow(2).sum().backward()
    for n, p in m.named_parameters():
        assert p.grad is not None, n
        assert torch.isfinite(p.grad).all(), n
        assert p.grad.abs().sum() > 0, n


def test_slice_weights_sum_to_one():
    from caetrust.models.transolver import PhysicsAttention

    pa = PhysicsAttention(16, heads=2, dim_head=8, slice_num=4)
    w = pa.slice_weights(torch.randn(2, 25, 16))
    assert w.shape == (2, 2, 25, 4)
    assert torch.allclose(w.sum(-1), torch.ones(2, 2, 25), atol=1e-5)


def test_overfits_three_points():
    torch.set_num_threads(1)
    m = _tiny()
    g = torch.Generator().manual_seed(1)
    x = torch.randn(1, 3, 7, generator=g)
    y = torch.randn(1, 3, 4, generator=g)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    for _ in range(300):
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(m(x), y)
        loss.backward()
        opt.step()
    assert loss.item() < 1e-3


def test_default_config_param_count():
    from caetrust.models.transolver import Transolver, param_count

    n = param_count(Transolver())
    assert 1_000_000 <= n <= 5_000_000
