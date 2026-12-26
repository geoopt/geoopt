import pytest
import torch

import geoopt


def _point_and_tangent(dtype):
    torch.manual_seed(0)
    manifold = geoopt.Lorentz(k=torch.tensor(1.5, dtype=dtype))
    x = manifold.random_normal(3, 4)
    u = manifold.proju(x, torch.randn(3, 4, dtype=dtype))
    return manifold, x, u


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_check_vector_on_tangent(dtype):
    manifold, x, u = _point_and_tangent(dtype)
    assert manifold.check_vector_on_tangent(x, u)
    manifold.assert_check_vector_on_tangent(x, u)
    # x is normal to its own tangent space, so u + x is not tangent
    ok, reason = manifold.check_vector_on_tangent(x, u + x, explain=True)
    assert not ok
    assert reason is not None


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_check_point_on_manifold(dtype):
    manifold, x, _ = _point_and_tangent(dtype)
    assert manifold.check_point_on_manifold(x)
    ok, reason = manifold.check_point_on_manifold(2 * x, explain=True)
    assert not ok
    assert reason is not None


def test_checks_with_default_curvature_and_double_inputs():
    # a 0-dim float32 curvature is promoted in every other operation
    manifold = geoopt.Lorentz()
    _, x, u = _point_and_tangent(torch.float64)
    x = manifold.projx(x)
    u = manifold.proju(x, u)
    assert x.dtype == u.dtype == torch.float64
    assert manifold.check_point_on_manifold(x)
    assert manifold.check_vector_on_tangent(x, u)
