import torch
import random
import numpy as np
import pytest
from geoopt.manifolds import lorentz


@pytest.fixture(scope="module", autouse=True, params=range(30, 40))
def seed(request):
    seed = request.param
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    return seed


@pytest.fixture(scope="module", params=[torch.float64, torch.float32])
def dtype(request):
    return request.param


@pytest.fixture
def k(seed, dtype):
    return torch.Tensor([seed - 29])


@pytest.fixture
def a(seed, k):
    a = torch.empty(100, 10, dtype=k.dtype).normal_(-1, 1)
    a /= a.norm(dim=-1, keepdim=True)
    a *= (torch.rand_like(k) * k) ** 0.5
    return lorentz.math.project(a, k=k)


@pytest.fixture
def b(seed, k):
    b = torch.empty(100, 10, dtype=k.dtype).normal_(-1, 1)
    b /= b.norm(dim=-1, keepdim=True)
    b *= (torch.rand_like(k) * k) ** 0.5
    return lorentz.math.project(b, k=k)


def test_point_on_manifold(a, k):
    man = lorentz.Lorentz(k=k)
    a = man.projx(a)
    man._check_point_on_manifold(a)


def test_vector_on_tangent(a, b, k):
    man = lorentz.Lorentz(k=k)
    a = man.projx(a)
    b = man.proju(a, b)
    man._check_vector_on_tangent(a, b)


def test_lorentz_poincare(a, k):
    a = lorentz.math.project(a, k=k)
    b = lorentz.math.lorentz_to_poincare(a, k=k)
    b = lorentz.math.poincare_to_lorentz(b, k=k)
    np.testing.assert_allclose(a, b, atol=1e-5, rtol=1e-5)


def test_randn_mean(k):
    man = lorentz.Lorentz(k=k)
    a = man.random_normal((10, 500), mean=0).detach()
    a = man.logmap0(a).mean(dim=-1)
    np.testing.assert_allclose(a, torch.zeros_like(a), atol=1e-1, rtol=1e-1)


@pytest.mark.parametrize("std", [0.1, 2.0])
def test_randn_std(k, std):
    man = lorentz.Lorentz(k=k)
    a = man.random_normal(4000, 3, std=std, dtype=k.dtype).detach()
    sqdist = man.dist0(a).square().mean()
    np.testing.assert_allclose(sqdist, std**2, rtol=0.1)


def test_origin(k):
    man = lorentz.Lorentz(k=k)
    a = man.origin(10, 10).detach()
    b = man.projx(torch.zeros(10, 10))
    np.testing.assert_allclose(a, b, atol=1e-5, rtol=1e-5)


def test_expmap_logmap(a, b, k):
    man = lorentz.Lorentz(k=k)
    a = man.projx(a)
    b = man.projx(b)

    bh = man.expmap(a, man.logmap(a, b), project=False)
    tolerance = {torch.float32: dict(rtol=1e-5, atol=1e-5), torch.float64: dict()}
    np.testing.assert_allclose(bh, b, **tolerance[k.dtype])


def test_geodesic_segement_unit_property(a, b, k):
    man = lorentz.Lorentz(k=k)
    a = man.projx(a)
    b = man.proju(a, b)
    b = b / man.norm(b, keepdim=True)

    extra_dims = len(a.shape)
    segments = 12
    t = torch.linspace(0, 1, segments + 1, dtype=k.dtype).view(
        (segments + 1,) + (1,) * extra_dims
    )
    gamma_ab_t = man.geodesic_unit(t, a, b)
    gamma_ab_t0 = gamma_ab_t[:1]
    gamma_ab_t1 = gamma_ab_t
    dist_ab_t0mt1 = man.dist(gamma_ab_t0, gamma_ab_t1, keepdim=True)
    true_distance_travelled = t.expand_as(dist_ab_t0mt1)

    tolerance = {
        torch.float32: dict(atol=1e-4, rtol=1e-5),
        torch.float64: dict(atol=1e-10),
    }
    np.testing.assert_allclose(
        # TODO: analyze corner cases for geodesic
        dist_ab_t0mt1[1:],
        true_distance_travelled[1:],
        **tolerance[k.dtype],
    )


def test_expmap0_logmap0(a, k):
    man = lorentz.Lorentz(k=k)
    a = man.projx(a)
    v = man.logmap0(a)
    norm = man.norm(v, keepdim=True)
    dist = man.dist0(a, keepdim=True)
    bh = man.expmap0(v)
    tolerance = {torch.float32: dict(rtol=1e-5, atol=1e-5), torch.float64: dict()}
    np.testing.assert_allclose(bh, a, **tolerance[k.dtype])
    np.testing.assert_allclose(norm, dist, **tolerance[k.dtype])


def test_parallel_transport0_preserves_inner_products(a, k):
    man = lorentz.Lorentz(k=k)
    a = man.projx(a)

    v_0 = torch.rand_like(a) + 1e-5
    u_0 = torch.rand_like(a) + 1e-5

    zero = torch.ones_like(a)
    d = zero.size(1) - 1
    zero = torch.cat(
        (zero.narrow(1, 0, 1) * torch.sqrt(k), zero.narrow(1, 1, d) * 0.0), dim=1
    )

    v_0 = man.proju(zero, v_0)  # project on tangent plane
    u_0 = man.proju(zero, u_0)  # project on tangent plane

    v_a = man.transp0(a, v_0)
    u_a = man.transp0(a, u_0)

    vu_0 = man.inner(v_0, u_0, keepdim=True)
    vu_a = man.inner(v_a, u_a, keepdim=True)
    np.testing.assert_allclose(vu_a, vu_0, atol=1e-5, rtol=1e-5)


def test_parallel_transport0_back(a, b, k):
    man = lorentz.Lorentz(k=k)
    a = man.projx(a)
    b = man.projx(b)

    v_0 = torch.rand_like(a) + 1e-5
    v_0 = man.proju(a, v_0)  # project on tangent plane

    zero = torch.ones_like(a)
    d = zero.size(1) - 1
    zero = torch.cat(
        (zero.narrow(1, 0, 1) * torch.sqrt(k), zero.narrow(1, 1, d) * 0.0), dim=1
    )

    v_t = man.transp0back(a, v_0)
    v_t = man.transp0(b, v_t)

    v_s = man.transp(a, zero, v_0)
    v_s = man.transp(zero, b, v_s)

    np.testing.assert_allclose(v_t, v_s, atol=1e-5, rtol=1e-5)


def test_parallel_transport0_is_same_as_usual(a, k):
    man = lorentz.Lorentz(k=k)
    a = man.projx(a)
    v_0 = torch.rand_like(a) + 1e-5

    zero = torch.ones_like(a)
    d = zero.size(1) - 1
    zero = torch.cat(
        (zero.narrow(1, 0, 1) * torch.sqrt(k), zero.narrow(1, 1, d) * 0.0), dim=1
    )

    v_a = man.transp0(a, v_0)
    v_a1 = man.transp(zero, a, v_0)
    np.testing.assert_allclose(v_a, v_a1, atol=1e-5, rtol=1e-5)


def test_zero_point_ops(a, k):
    man = lorentz.Lorentz(k=k)
    a = man.projx(a)

    zero = torch.ones_like(a)
    d = zero.size(1) - 1
    zero = torch.cat(
        (zero.narrow(1, 0, 1) * torch.sqrt(k), zero.narrow(1, 1, d) * 0.0), dim=1
    )
    inner_z = man.inner0(a)
    inner = man.inner(None, a, zero)
    np.testing.assert_allclose(inner, inner_z, atol=1e-5, rtol=1e-5)

    lmap_z = man.logmap0back(a)
    lmap = man.logmap(a, zero)

    np.testing.assert_allclose(lmap, lmap_z, atol=1e-5, rtol=1e-5)


def test_lorentz_gyroadd_identity_inverse(a, k):
    man = lorentz.Lorentz(k=k)
    a = man.projx(a)
    zero = man.origin(a.shape[-1], dtype=a.dtype, device=a.device).detach()

    left = man.gyroadd(zero, a)
    right = man.gyroadd(a, zero)
    inv = man.gyroadd(man.gyroinv(a), a)

    np.testing.assert_allclose(left, a, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(right, a, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(inv, zero.expand_as(inv), atol=1e-5, rtol=1e-5)
    assert man._check_point_on_manifold(left)[0]
    assert man._check_point_on_manifold(right)[0]
    assert man._check_point_on_manifold(inv)[0]


def test_lorentz_gyroscalar_special_cases(a, k):
    man = lorentz.Lorentz(k=k)
    a = man.projx(a)
    zero = man.origin(a.shape[-1], dtype=a.dtype, device=a.device).detach()

    zero_scaled = man.gyroscalar(torch.zeros((), dtype=a.dtype, device=a.device), a)
    one_scaled = man.gyroscalar(torch.ones((), dtype=a.dtype, device=a.device), a)

    np.testing.assert_allclose(zero_scaled, zero.expand_as(zero_scaled), atol=1e-5)
    np.testing.assert_allclose(one_scaled, a, atol=1e-5, rtol=1e-5)
    assert man._check_point_on_manifold(zero_scaled)[0]
    assert man._check_point_on_manifold(one_scaled)[0]


def test_lorentz_centroid_and_dispersion(a, k):
    man = lorentz.Lorentz(k=k)
    a = man.projx(a.detach()).requires_grad_()
    weights = torch.rand(a.shape[0], dtype=a.dtype, device=a.device)

    centroid = man.lorentz_centroid(a, weights=weights, reducedim=[0])
    dispersion = man.lorentz_dispersion(a, centroid, reducedim=[0])

    assert centroid.shape == a.shape[-1:]
    assert dispersion.shape == torch.Size([])
    assert torch.isfinite(centroid).all()
    assert torch.isfinite(dispersion).all()
    assert man._check_point_on_manifold(centroid)[0]

    (centroid.sum() + dispersion).backward()
    assert torch.isfinite(a.grad).all()


@pytest.mark.parametrize("shape", [(2, 5, 4), (3, 3, 4)])
def test_lorentz_dispersion_keepdim_false_reducedim(shape, k):
    man = lorentz.Lorentz(k=k)
    x = man.projx(torch.randn(*shape, dtype=k.dtype))
    mean = man.lorentz_centroid(x, reducedim=[1])
    mean_keepdim = man.lorentz_centroid(x, reducedim=[1], keepdim=True)

    disp = man.lorentz_dispersion(x, mean, reducedim=[1])
    expected = man.lorentz_dispersion(x, mean_keepdim, reducedim=[1])
    per_batch = torch.stack(
        [man.lorentz_dispersion(x[i], mean[i], reducedim=[0]) for i in range(shape[0])]
    )

    assert disp.shape == (shape[0],)
    torch.testing.assert_close(disp, expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(disp, per_batch, atol=1e-5, rtol=1e-5)


def test_lorentz_dispersion_nonlast_manifold_dim(k):
    man = lorentz.Lorentz(k=k)
    x = man.projx(torch.randn(4, 5, 3, dtype=k.dtype), dim=1)
    mean = man.lorentz_centroid(x, reducedim=[0], dim=1)
    mean_keepdim = man.lorentz_centroid(x, reducedim=[0], dim=1, keepdim=True)

    disp = man.lorentz_dispersion(x, mean, reducedim=[0], dim=1)
    expected = man.lorentz_dispersion(x, mean_keepdim, reducedim=[0], dim=1)

    assert disp.shape == (3,)
    torch.testing.assert_close(disp, expected, atol=1e-5, rtol=1e-5)


def test_lorentz_dispersion_broadcast_single_mean(k):
    man = lorentz.Lorentz(k=k)
    x = man.projx(torch.randn(2, 5, 4, dtype=k.dtype))
    origin = man.origin(4, dtype=k.dtype).detach()

    disp = man.lorentz_dispersion(x, origin, reducedim=[1])
    expected = man.lorentz_dispersion(x, origin.view(1, 1, 4), reducedim=[1])

    assert disp.shape == (2,)
    torch.testing.assert_close(disp, expected, atol=1e-5, rtol=1e-5)


def test_parallel_transport_a_b(a, b, k):
    man = lorentz.Lorentz(k=k)
    v_0 = torch.rand_like(a)
    u_0 = torch.rand_like(a)

    v_0 = man.proju(a, v_0)  # project on tangent plane
    u_0 = man.proju(a, u_0)  # project on tangent plane

    v_1 = man.transp(a, b, v_0)
    u_1 = man.transp(a, b, u_0)

    vu_1 = man.inner(v_1, u_1, keepdim=True)
    vu_0 = man.inner(v_0, u_0, keepdim=True)

    np.testing.assert_allclose(vu_0, vu_1, atol=1e-5, rtol=1e-5)


def _points_at_varied_radii(k, n=100, d=10):
    # float64 points whose space parts range from near the origin to a few sqrt(k) away
    x = torch.randn(n, d + 1, dtype=torch.float64)
    x = x / x.norm(dim=-1, keepdim=True)
    x = x * 3 * torch.rand(n, 1, dtype=torch.float64) * torch.sqrt(k)
    return lorentz.math.project(x, k=k)


def test_exterior_angle_is_pi_minus_interior_angle(k):
    # in the triangle (origin, x, y) the interior angle at x is the angle between
    # logmap(x, origin) and logmap(x, y)
    k = k.double()
    x = _points_at_varied_radii(k)
    y = _points_at_varied_radii(k)
    origin = lorentz.Lorentz(k=k).origin(x.shape, dtype=x.dtype)
    u = lorentz.math.logmap(x, origin, k=k)
    v = lorentz.math.logmap(x, y, k=k)
    cos = lorentz.math.inner(u, v) / (lorentz.math.norm(u) * lorentz.math.norm(v))
    interior = torch.acos(cos.clamp(-1, 1))

    angle = lorentz.math.exterior_angle(x, y, k)
    assert angle.shape == x.shape[:-1]
    np.testing.assert_allclose(angle, np.pi - interior, atol=1e-6)


def test_half_aperture_matches_poincare_cone(k):
    # Ganea et al. (2018) define the cone at p in the unit Poincare ball (curvature -1) by
    # psi(p) = arcsin(K (1 - |p|^2) / |p|). Angles are unchanged by x -> x / sqrt(k), which
    # maps the hyperboloid of curvature -1/k onto the one of curvature -1.
    k = k.double()
    x = _points_at_varied_radii(k)
    min_radius = 0.1
    p = lorentz.math.lorentz_to_poincare(x / torch.sqrt(k), k=torch.ones_like(k))
    p_norm = p.norm(dim=-1)
    sin_psi = min_radius * (1 - p_norm**2) / p_norm
    defined = sin_psi < 1 - 1e-6  # the cone is undefined close to the origin
    assert defined.any()

    aperture = lorentz.math.half_aperture(x, k, min_radius=min_radius)
    assert aperture.shape == x.shape[:-1]
    np.testing.assert_allclose(aperture[defined], torch.asin(sin_psi[defined]), atol=1e-6)


def test_cone_angles_along_other_dim(k):
    k = k.double()
    x = _points_at_varied_radii(k)
    y = _points_at_varied_radii(k)
    xt, yt = x.movedim(-1, 0), y.movedim(-1, 0)
    np.testing.assert_allclose(
        lorentz.math.exterior_angle(xt, yt, k, dim=0), lorentz.math.exterior_angle(x, y, k)
    )
    np.testing.assert_allclose(
        lorentz.math.half_aperture(xt, k, dim=0), lorentz.math.half_aperture(x, k)
    )
