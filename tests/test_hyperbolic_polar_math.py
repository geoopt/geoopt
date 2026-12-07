import numpy as np
import pytest
import torch

import geoopt
from geoopt.manifolds.hyperbolic_polar import math as pmath
from geoopt.manifolds.lorentz import math as lmath
from geoopt.manifolds.proper_velocity import math as pvmath


@pytest.fixture(autouse=True, params=[1, 2, 3])
def seed(request):
    torch.manual_seed(request.param)
    yield


@pytest.fixture(autouse=True)
def use_float64():
    dtype_old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(dtype_old)


@pytest.fixture(params=[0.5, 1.0, 3.0])
def k(request):
    return torch.tensor(request.param)


def random_point(*size, k, std=1.0):
    return pmath.expmap0(torch.randn(*size) * std * k.sqrt())


def random_tangent(x):
    return pmath.project_u(x, torch.randn_like(x))


def lift_vector(x, v, k):
    """Push a polar tangent vector forward to the hyperboloid."""
    a = x[..., :1] / k.sqrt()
    v_r, v_p = v[..., :1], v[..., 1:]
    return torch.cat((v_r * a.sinh(), v_r * a.cosh() * x[..., 1:] + v_p), dim=-1)


def test_lorentz_isometry(k):
    x, y = random_point(16, 4, k=k), random_point(16, 4, k=k)
    u, v = random_tangent(x), random_tangent(x)
    X, Y = pmath.polar_to_lorentz(x, k=k), pmath.polar_to_lorentz(y, k=k)
    U, V = lift_vector(x, u, k), lift_vector(x, v, k)
    lorentz = geoopt.Lorentz(k=k)
    lorentz.assert_check_point_on_manifold(X)
    lorentz.assert_check_vector_on_tangent(X, U)

    np.testing.assert_allclose(pmath.dist(x, y, k=k), lmath.dist(X, Y, k=k), rtol=1e-9)
    np.testing.assert_allclose(pmath.dist0(y), lmath.dist0(Y, k=k), rtol=1e-9)
    np.testing.assert_allclose(pmath.cdist(x, y, k=k), lmath.cdist(X, Y, k=k), rtol=1e-9)
    np.testing.assert_allclose(pmath.inner(u, v), lmath.inner(U, V), atol=1e-9)
    np.testing.assert_allclose(
        pmath.polar_to_lorentz(pmath.expmap(x, u, k=k), k=k), lmath.expmap(X, U, k=k), atol=1e-8
    )
    np.testing.assert_allclose(
        lift_vector(x, pmath.logmap(x, y, k=k), k), lmath.logmap(X, Y, k=k), atol=1e-8
    )
    np.testing.assert_allclose(
        lift_vector(y, pmath.parallel_transport(x, y, u, k=k), k),
        lmath.parallel_transport(X, Y, U, k=k),
        atol=1e-8,
    )
    np.testing.assert_allclose(pmath.lorentz_to_polar(X, k=k), x, atol=1e-10)


@pytest.mark.parametrize("reducedim", [None, [0], [1]])
@pytest.mark.parametrize("std", [0.5, 3.0])
def test_frechet_mean_matches_proper_velocity(k, reducedim, std):
    x = geoopt.HyperbolicPolar(k=k).random_normal(6, 5, 4, std=std)
    p = pmath.polar_to_pv(x, k=k)
    mean = pmath.frechet_mean(x, k=k, reducedim=reducedim, tol=1e-12)
    expected = pvmath.frechet_mean(p, k=k, reducedim=reducedim, tol=1e-12)
    np.testing.assert_allclose(pmath.polar_to_pv(mean, k=k), expected, atol=1e-10)
    np.testing.assert_allclose(
        pmath.dispersion(x, mean, k=k, reducedim=reducedim),
        pvmath.frechet_variance(p, expected, k=k, reducedim=reducedim),
        rtol=1e-10,
    )
    full = pmath.frechet_mean(x, k=k, keepdim=True, tol=1e-12)
    grad = pmath.logmap(full, x, k=k).mean(dim=(0, 1), keepdim=True)
    assert pmath.norm(grad) < 1e-10


def test_proper_velocity_isometry(k):
    x, y = random_point(16, 4, k=k), random_point(16, 4, k=k)
    p, q = pmath.polar_to_pv(x, k=k), pmath.polar_to_pv(y, k=k)
    np.testing.assert_allclose(pmath.dist(x, y, k=k), pvmath.dist(p, q, k=k), rtol=1e-8)
    np.testing.assert_allclose(pmath.pv_to_polar(p, k=k), x, atol=1e-10)
    np.testing.assert_allclose(
        pmath.polar_to_pv(pmath.gyroadd(x, y, k=k), k=k), pvmath.gyroadd(p, q, k=k), atol=1e-8
    )
    np.testing.assert_allclose(
        pmath.polar_to_pv(pmath.gyroscalar(-0.7, x), k=k),
        pvmath.gyroscalar(torch.tensor(-0.7), p, k=k),
        atol=1e-8,
    )
    np.testing.assert_allclose(pmath.polar_to_pv(pmath.gyroinv(x), k=k), -p, atol=1e-12)
    t = torch.rand(16, 1)
    np.testing.assert_allclose(
        pmath.polar_to_pv(pmath.geodesic(t, x, y, k=k), k=k),
        pvmath.geodesic(t, p, q, k=k),
        atol=1e-8,
    )


def test_egrad2rgrad_matches_lorentz(k):
    x = random_point(16, 4, k=k).requires_grad_()
    w = torch.randn(5)
    X = pmath.polar_to_lorentz(x, k=k).detach().requires_grad_()
    (egrad,) = torch.autograd.grad((pmath.polar_to_lorentz(x, k=k) @ w).tanh().sum(), x)
    (Egrad,) = torch.autograd.grad((X @ w).tanh().sum(), X)
    rgrad = pmath.egrad2rgrad(x.detach(), egrad, k=k)
    np.testing.assert_allclose(
        lift_vector(x.detach(), rgrad, k), lmath.egrad2rgrad(X.detach(), Egrad, k=k), atol=1e-8
    )


def test_gyro_identities(k):
    x, y = random_point(16, 4, k=k), random_point(16, 4, k=k)
    origin = geoopt.HyperbolicPolar(k=k).origin(16, 5)
    np.testing.assert_allclose(pmath.dist0(pmath.gyroadd(pmath.gyroinv(x), x, k=k)), 0, atol=1e-7)
    np.testing.assert_allclose(pmath.gyroadd(origin, y, k=k), y, atol=1e-10)
    np.testing.assert_allclose(pmath.dist(pmath.gyroadd(x, origin, k=k), x, k=k), 0, atol=1e-7)
    np.testing.assert_allclose(
        pmath.dist0(pmath.gyroadd(pmath.gyroinv(x), y, k=k)), pmath.dist(x, y, k=k), rtol=1e-10
    )
    v = pmath.logmap0(y)
    expected = pmath.expmap(x, pmath.parallel_transport0(x, v), k=k)
    np.testing.assert_allclose(pmath.dist(pmath.gyroadd(x, y, k=k), expected, k=k), 0, atol=1e-6)


def test_parallel_transport(k):
    x, y = random_point(16, 4, k=k), random_point(16, 4, k=k)
    u, v = random_tangent(x), random_tangent(x)
    u_y, v_y = pmath.parallel_transport(x, y, u, k=k), pmath.parallel_transport(x, y, v, k=k)
    geoopt.HyperbolicPolar(k=k).assert_check_vector_on_tangent(y, u_y)
    np.testing.assert_allclose(pmath.inner(u_y, v_y), pmath.inner(u, v), atol=1e-9)
    np.testing.assert_allclose(pmath.parallel_transport(y, x, u_y, k=k), u, atol=1e-9)
    log = pmath.logmap(x, y, k=k)
    np.testing.assert_allclose(
        pmath.parallel_transport(x, y, log, k=k), -pmath.logmap(y, x, k=k), atol=1e-8
    )


def test_origin_maps(k):
    manifold = geoopt.HyperbolicPolar(k=k)
    lorentz = geoopt.Lorentz(k=k)
    v = torch.randn(16, 4)
    y = pmath.expmap0(v)
    np.testing.assert_allclose(pmath.logmap0(y), v, atol=1e-12)
    np.testing.assert_allclose(pmath.dist0(y), v.norm(dim=-1), rtol=1e-12)
    ambient = torch.cat((torch.zeros(16, 1), v), dim=-1)
    np.testing.assert_allclose(
        pmath.polar_to_lorentz(y, k=k), lorentz.expmap0(ambient), atol=1e-9
    )
    origin = manifold.origin(16, 5)
    at_origin = pmath.parallel_transport0(origin, v)
    np.testing.assert_allclose(pmath.expmap(origin, at_origin, k=k), y, atol=1e-10)
    np.testing.assert_allclose(pmath.logmap(origin, y, k=k), at_origin, atol=1e-10)
    u = pmath.parallel_transport0(y, v)
    np.testing.assert_allclose(pmath.parallel_transport(origin, y, at_origin, k=k), u, atol=1e-10)
    np.testing.assert_allclose(pmath.parallel_transport0back(y, u), v, atol=1e-12)
    back = pmath.expmap(y, pmath.logmap(y, origin, k=k), k=k)
    manifold.assert_check_point_on_manifold(back)
    np.testing.assert_allclose(pmath.dist0(back), 0, atol=1e-9)


def test_centroid(k):
    x = random_point(3, 16, 4, k=k)
    X = pmath.polar_to_lorentz(x, k=k)
    w = torch.rand(3, 16)
    np.testing.assert_allclose(
        pmath.polar_to_lorentz(pmath.centroid(x, k=k), k=k),
        lmath.lorentz_centroid(X, k=k),
        atol=1e-9,
    )
    for keepdim in (False, True):
        mean = pmath.centroid(x, w, k=k, reducedim=[1], keepdim=keepdim)
        expected = lmath.lorentz_centroid(X, w, k=k, reducedim=[1], keepdim=keepdim)
        np.testing.assert_allclose(pmath.polar_to_lorentz(mean, k=k), expected, atol=1e-9)
        kept = lmath.lorentz_centroid(X, w, k=k, reducedim=[1], keepdim=True)
        np.testing.assert_allclose(
            pmath.dispersion(x, mean, k=k, reducedim=[1], keepdim=keepdim),
            lmath.lorentz_dispersion(X, kept, k=k, reducedim=[1], keepdim=keepdim),
            rtol=1e-7,
        )
    moved = pmath.centroid(x.movedim(-1, 0), k=k, reducedim=[2], dim=0)
    np.testing.assert_allclose(moved.movedim(0, -1), pmath.centroid(x, k=k, reducedim=[1]))
    np.testing.assert_allclose(pmath.centroid(x[0, 0], k=k), x[0, 0])
    pair = torch.stack((x[0, 0], pmath.gyroinv(x[0, 0])))
    manifold = geoopt.HyperbolicPolar(k=k)
    manifold.assert_check_point_on_manifold(pmath.centroid(pair, k=k))
    np.testing.assert_allclose(pmath.dist0(pmath.centroid(pair, k=k)), 0, atol=1e-12)


def test_cdist(k):
    x, y = random_point(2, 6, 4, k=k), random_point(2, 7, 4, k=k)
    expected = pmath.dist(x.unsqueeze(-2), y.unsqueeze(-3), k=k)
    np.testing.assert_allclose(pmath.cdist(x, y, k=k), expected, rtol=1e-10)
    x = x.requires_grad_()
    (grad,) = torch.autograd.grad(pmath.cdist(x, x, k=k).sum(), x)
    assert torch.isfinite(grad).all()


def test_dim_argument(k):
    x, y = random_point(6, 4, k=k), random_point(6, 4, k=k)
    u = random_tangent(x)
    xt, yt, ut = x.movedim(-1, 0), y.movedim(-1, 0), u.movedim(-1, 0)
    np.testing.assert_allclose(pmath.dist(xt, yt, k=k, dim=0), pmath.dist(x, y, k=k))
    for name, args, targs in (
        ("project", (x * 2,), (xt * 2,)),
        ("project_u", (x, u + 1), (xt, ut + 1)),
        ("egrad2rgrad", (x, u + 1), (xt, ut + 1)),
        ("expmap", (x, u), (xt, ut)),
        ("logmap", (x, y), (xt, yt)),
        ("parallel_transport", (x, y, u), (xt, yt, ut)),
        ("gyroadd", (x, y), (xt, yt)),
        ("polar_to_lorentz", (x,), (xt,)),
    ):
        fn = getattr(pmath, name)
        kwargs = {} if name in ("project", "project_u") else {"k": k}
        np.testing.assert_allclose(
            fn(*targs, dim=0, **kwargs).movedim(0, -1), fn(*args, **kwargs), err_msg=name
        )
    np.testing.assert_allclose(
        pmath.expmap0(pmath.logmap0(xt, dim=0), dim=0).movedim(0, -1), x, atol=1e-12
    )


def test_gradients_at_origin(k):
    manifold = geoopt.HyperbolicPolar(k=k)
    x = manifold.origin(4, 5).requires_grad_()
    y = random_point(4, 4, k=k)
    v = random_tangent(x.detach()).requires_grad_()
    out = (
        pmath.dist(x, y, k=k).sum()
        + pmath.dist(x, x.detach(), k=k).sum()
        + pmath.logmap(x, y, k=k).sum()
        + pmath.logmap(x, x.detach(), k=k).sum()
        + pmath.expmap(x, v, k=k).sum()
        + pmath.expmap(x, v * 0, k=k).sum()
        + pmath.gyroadd(x, y, k=k).sum()
        + pmath.gyroadd(pmath.gyroinv(y), y, k=k).sum()
        + pmath.centroid(x, k=k).sum()
        + pmath.expmap0(pmath.logmap0(x)).sum()
    )
    for grad in torch.autograd.grad(out, (x, v)):
        assert torch.isfinite(grad).all()
    rgrad = pmath.egrad2rgrad(x.detach(), torch.randn(4, 5), k=k)
    np.testing.assert_allclose(rgrad[..., 1:], 0)


def test_nan_is_not_hidden(k):
    x, y = random_point(4, 4, k=k), random_point(4, 4, k=k)
    v = random_tangent(x)
    bad = x * float("nan")
    for out in (
        pmath.dist(bad, y, k=k),
        pmath.cdist(bad, y, k=k),
        pmath.logmap(bad, y, k=k),
        pmath.expmap(x, v * float("nan"), k=k),
        pmath.parallel_transport(x, bad, v, k=k),
        pmath.gyroadd(bad, y, k=k),
        pmath.centroid(bad, k=k),
        pmath.project(bad),
        pmath.pv_to_polar(bad[..., 1:], k=k),
    ):
        assert torch.isnan(out).any()


def test_learnable_curvature_gradient():
    manifold = geoopt.HyperbolicPolar(k=2.0, learnable=True)
    x, y = random_point(8, 4, k=manifold.k.detach()), random_point(8, 4, k=manifold.k.detach())
    (grad,) = torch.autograd.grad(manifold.dist(x, y).sum(), manifold.k)
    k = manifold.k.detach().clone().requires_grad_()
    X, Y = pmath.polar_to_lorentz(x, k=k), pmath.polar_to_lorentz(y, k=k)
    (expected,) = torch.autograd.grad(lmath.dist(X, Y, k=k).sum(), k)
    np.testing.assert_allclose(grad, expected, rtol=1e-6)


@pytest.mark.parametrize("radius", [4.0, 12.0, 30.0])
def test_float32_matches_float64(radius, k):
    k32 = k.float()
    k64 = k32.double()
    x = pmath.project(torch.cat((torch.full((32, 1), radius), torch.randn(32, 6)), dim=-1).float())
    step = 0.7 * torch.nn.functional.normalize(torch.randn(32, 7), dim=-1)
    v = pmath.project_u(x, step.float())
    w = pmath.project_u(x, torch.randn(32, 7).float())
    y = pmath.expmap(x, v, k=k32)
    cases = {
        "dist": (x, y),
        "logmap": (x, y),
        "expmap": (x, v),
        "parallel_transport": (x, y, w),
        "gyroadd": (pmath.gyroinv(x), y),
    }
    for name, args in cases.items():
        fn = getattr(pmath, name)
        actual = fn(*args, k=k32)
        expected = fn(*(arg.double() for arg in args), k=k64)
        assert actual.dtype == torch.float32
        np.testing.assert_allclose(
            actual, expected, rtol=1e-5, atol=1e-5 * float(expected.abs().max()), err_msg=name
        )


@pytest.mark.parametrize("radius", [4.0, 12.0, 30.0])
def test_float32_centroid(radius, k):
    k32 = k.float()
    direction = torch.nn.functional.normalize(torch.randn(1, 6), dim=-1) + 1e-3 * torch.randn(64, 6)
    x = pmath.project(torch.cat((radius + 0.3 * torch.randn(64, 1), direction), dim=-1).float())
    actual = pmath.centroid(x, k=k32)
    expected = pmath.centroid(x.double(), k=k32.double())
    assert actual.dtype == torch.float32
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)


def test_riemannian_optimization(k):
    manifold = geoopt.HyperbolicPolar(k=k)
    target = random_point(4, k=k, std=1.5)
    for optim, kwargs in (
        (geoopt.optim.RiemannianSGD, dict(lr=0.2, momentum=0.9)),
        (geoopt.optim.RiemannianAdam, dict(lr=0.1)),
    ):
        for start in (manifold.origin(5), random_point(4, k=k, std=1.5)):
            point = geoopt.ManifoldParameter(start.clone(), manifold=manifold)
            opt = optim([point], **kwargs)
            for _ in range(600):
                opt.zero_grad()
                loss = manifold.dist(point, target) ** 2
                loss.backward()
                opt.step()
            manifold.assert_check_point_on_manifold(point)
            assert manifold.dist(point, target) < 1e-3


def test_weight_decay_shrinks_radius(k):
    manifold = geoopt.HyperbolicPolar(k=k)
    start = random_point(8, 4, k=k)
    point = geoopt.ManifoldParameter(start.clone(), manifold=manifold)
    opt = geoopt.optim.RiemannianSGD([point], lr=0.1, weight_decay=0.5)
    (point.sum() * 0).backward()
    opt.step()
    np.testing.assert_allclose(point[..., :1].detach(), start[..., :1] * (1 - 0.1 * 0.5))
    np.testing.assert_allclose(point[..., 1:].detach(), start[..., 1:], atol=1e-12)


def test_manifold_api(k):
    manifold = geoopt.HyperbolicPolar(k=k)
    x = manifold.random(7, 5)
    assert x.shape == (7, 5)
    assert x.manifold is manifold
    manifold.assert_check_point_on_manifold(x)
    manifold.assert_check_point_on_manifold(manifold.origin(7, 5))
    assert not manifold.check_point_on_manifold(torch.cat((x[..., :1], 2 * x[..., 1:]), dim=-1))
    assert not manifold.check_point_on_manifold(torch.cat((-1 - x[..., :1], x[..., 1:]), dim=-1))
    assert not manifold.check_point(torch.ones(1))
    u = torch.randn(7, 5)
    assert not manifold.check_vector_on_tangent(x, u + x)
    manifold.assert_check_vector_on_tangent(x, manifold.proju(x, u))
    flipped = torch.cat((-x[..., :1], -x[..., 1:]), dim=-1)
    np.testing.assert_allclose(manifold.projx(flipped), x)
    manifold.assert_check_point_on_manifold(manifold.projx(torch.zeros(7, 5)))
    v = manifold.proju(x, u)
    y, w = manifold.expmap_transp(x, v, v)
    np.testing.assert_allclose(manifold.transp_follow_expmap(x, v, v), w)
    np.testing.assert_allclose(manifold.norm(y, w), manifold.norm(x, v))
    scaled = geoopt.Scaled(manifold, 2.0)
    np.testing.assert_allclose(scaled.dist0(x), 2 * manifold.dist0(x))
    np.testing.assert_allclose(scaled.cdist(x, x), 2 * manifold.cdist(x, x))
    np.testing.assert_allclose(scaled.dispersion(x, x[0]), 4 * manifold.dispersion(x, x[0]))
    assert "k=" in repr(manifold)
    first = manifold.random(7, 5, generator=torch.Generator().manual_seed(7))
    second = manifold.random(7, 5, generator=torch.Generator().manual_seed(7))
    np.testing.assert_allclose(first, second)
    single = pmath.project_u(x, u[0])
    np.testing.assert_allclose(single[1], pmath.project_u(x[1], u[0]))
    np.testing.assert_allclose(
        pmath.egrad2rgrad(x, u[0], k=k)[1], pmath.egrad2rgrad(x[1], u[0], k=k)
    )
    np.testing.assert_allclose(
        pmath.gyroscalar(torch.tensor([[2.0], [-1.0]]), x[0])[1], pmath.gyroinv(x[0])
    )
    with pytest.raises(ValueError):
        geoopt.HyperbolicPolar(k=-1.0)
    with pytest.raises(ValueError):
        manifold.random(7, 5, dtype=torch.float32)
    with pytest.raises(ValueError):
        manifold.random(7, 5, device="meta")
