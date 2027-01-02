import numpy as np
import pytest
import torch

import geoopt
import geoopt.layers
from geoopt.manifolds.hyperbolic_polar import math as pmath

DTYPE = torch.float64


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


@pytest.fixture(params=[0.5, 1.0, 2.0])
def k(request):
    return torch.tensor(request.param, dtype=DTYPE)


def points(*shape, k, radius, spread=0.3):
    base = torch.nn.functional.normalize(torch.randn(shape[-1] - 1, dtype=DTYPE), dim=-1)
    u = base + spread * torch.randn(*shape[:-1], shape[-1] - 1, dtype=DTYPE)
    r = (radius + 0.5 * torch.randn(*shape[:-1], 1, dtype=DTYPE)).abs()
    return torch.cat((r * k.sqrt(), torch.nn.functional.normalize(u, dim=-1)), dim=-1)


def to_polar(lorentz_points, k):
    return pmath.lorentz_to_polar(lorentz_points.double(), k=k.double())


def errors(x, y):
    x, y = x.double(), y.double()
    radius = (x[..., 0] - y[..., 0]).abs().max().item()
    direction = (x[..., 1:] - y[..., 1:]).norm(dim=-1).max().item()
    return radius, direction


def assert_points_close(x, y, *, radius, direction):
    r_err, u_err = errors(x, y)
    assert r_err <= radius, r_err
    assert u_err <= direction, u_err


def lift_vector(x, v, k):
    a = x[..., :1] / k.sqrt()
    v_r, v_p = v[..., :1], v[..., 1:]
    return torch.cat((v_r * a.sinh(), v_r * a.cosh() * x[..., 1:] + v_p), dim=-1)


def plfc_pair(k, dtype=DTYPE, in_features=6, out_features=4, bias=True):
    polar = geoopt.layers.HyperbolicPolarPLFC(
        in_features, out_features, manifold=geoopt.HyperbolicPolar(k=k.to(dtype)), bias=bias
    ).to(dtype)
    lorentz = geoopt.layers.LorentzPLFC(
        in_features, out_features, manifold=geoopt.Lorentz(k=k.to(dtype)), bias=bias
    ).to(dtype)
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        z = 0.5 * torch.nn.functional.normalize(
            torch.randn(out_features, in_features, dtype=DTYPE, generator=generator), dim=-1
        )
        a = k.sqrt() * torch.randn(out_features, dtype=DTYPE, generator=generator)
        b = 0.3 * torch.randn(out_features, dtype=DTYPE, generator=generator)
        for layer in (polar, lorentz):
            layer.z.copy_(z)
            layer.a.copy_(a)
            if bias:
                layer.bias.copy_(b)
    return polar, lorentz


def gyro_bn_pair(k, dtype=DTYPE, num_features=5, **kwargs):
    polar = geoopt.layers.GyroHyperbolicPolarBatchNorm(
        num_features, manifold=geoopt.HyperbolicPolar(k=k.to(dtype)), **kwargs
    ).to(dtype)
    lorentz = geoopt.layers.GyroLorentzBatchNorm(
        num_features, manifold=geoopt.Lorentz(k=k.to(dtype)), **kwargs
    ).to(dtype)
    if polar.affine:
        bias = pmath.expmap0(torch.randn(num_features, dtype=DTYPE))
        with torch.no_grad():
            polar.bias.copy_(bias)
            lorentz.bias.copy_(pmath.polar_to_lorentz(bias, k=k))
            polar.log_scale.fill_(0.3)
            lorentz.log_scale.fill_(0.3)
    return polar, lorentz


def hcnn_fc(x, weight, bias, k):
    lorentz = pmath.polar_to_lorentz(x, k=k)
    space = lorentz @ weight.transpose(-1, -2)
    if bias is not None:
        space = space + bias
    time = torch.sqrt(k + (space * space).sum(dim=-1, keepdim=True))
    return pmath.lorentz_to_polar(torch.cat((time, space), dim=-1), k=k)


class LorentzHCNNBatchNorm:
    def __init__(self, num_features, k, momentum=0.1, eps=1e-5):
        self.k, self.momentum, self.eps = k, momentum, eps
        self.manifold = geoopt.Lorentz(k=k)
        self.running_mean = self.manifold.origin(num_features + 1, dtype=DTYPE)
        self.running_var = torch.ones((), dtype=DTYPE)

    def __call__(self, x, beta, gamma, training):
        m = self.manifold
        if training:
            mean = x
            if x.dim() > 2:
                mean = m.lorentz_centroid(x.reshape(x.size(0), -1, x.size(-1)), reducedim=[1])
            mean = m.lorentz_centroid(mean, reducedim=[0])
        else:
            mean = self.running_mean
        tangent = m.transp0back(mean, m.logmap(mean, x))
        var = tangent.norm(dim=-1).mean() if training else self.running_var
        tangent = tangent * (gamma / (var + self.eps))
        out = m.expmap(beta, m.transp0(beta, tangent))
        if training:
            weights = torch.tensor((1 - self.momentum, self.momentum), dtype=DTYPE)
            means = torch.stack((self.running_mean, mean))
            self.running_mean = m.lorentz_centroid(means, weights)
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * var
        return out


@pytest.mark.parametrize("radius", [0.5, 4.0, 8.0, 12.0])
def test_plfc_matches_lorentz(k, radius):
    polar, lorentz = plfc_pair(k)
    x = points(32, 7, k=k, radius=radius)
    x[:2, 0] = 0.0
    X = pmath.polar_to_lorentz(x, k=k)
    np.testing.assert_allclose(
        polar.signed_distance(x).detach(),
        lorentz.signed_distance(X).detach(),
        rtol=1e-12,
        atol=1e-12,
    )
    assert_points_close(polar(x), to_polar(lorentz(X), k), radius=1e-11, direction=1e-12)
    polar, lorentz = plfc_pair(k, bias=False)
    assert_points_close(polar(x), to_polar(lorentz(X), k), radius=1e-11, direction=1e-12)


@pytest.mark.parametrize("radius", [8.0, 12.0])
def test_plfc_float32(k, radius):
    x = points(64, 17, k=k, radius=radius).float()
    X = pmath.polar_to_lorentz(x.double(), k=k).float()
    polar32, lorentz32 = plfc_pair(k, torch.float32, 16, 8)
    polar64, lorentz64 = plfc_pair(k, DTYPE, 16, 8)
    polar_err = errors(polar32(x), polar64(x.double()))
    lorentz_err = errors(to_polar(lorentz32(X), k), to_polar(lorentz64(X.double()), k))
    assert polar_err[0] <= 1e-5 and polar_err[1] <= 1e-6
    assert polar_err[0] <= lorentz_err[0]


def test_plfc_shape_and_checks():
    manifold = geoopt.HyperbolicPolar(k=torch.tensor(1.0, dtype=DTYPE))
    layer = geoopt.layers.HyperbolicPolarPLFC(4, 3, manifold=manifold).to(DTYPE)
    x = manifold.random(2, 5, 5)
    output = layer(x)
    assert output.shape == (2, 5, 4)
    manifold.assert_check_point_on_manifold(output)
    assert layer.signed_distance(x).shape == (2, 5, 3)
    with pytest.raises(ValueError, match="last dimension"):
        layer(manifold.random(5, 6))
    with pytest.raises(ValueError, match="last dimension"):
        layer.signed_distance(manifold.random(5, 6))
    assert "bias=True" in repr(layer)
    assert geoopt.layers.PolarPLFC is geoopt.layers.HyperbolicPolarPLFC
    assert torch.isnan(layer(x * float("nan"))).any()


def test_plfc_gradients(k):
    manifold = geoopt.HyperbolicPolar(k=k)
    layer = geoopt.layers.HyperbolicPolarPLFC(4, 3, manifold=manifold).to(DTYPE)
    x = points(6, 5, k=k, radius=2.0)
    x[0, 0] = 0.0
    with torch.no_grad():
        layer.z[0] = x[1, 1:]
    x = x.requires_grad_()
    layer(x).sum().backward()
    assert torch.isfinite(x.grad).all()
    for param in layer.parameters():
        assert not param.requires_grad or torch.isfinite(param.grad).all()
    assert layer.bias.grad.abs().sum() > 0
    origin = manifold.origin(3, 5).requires_grad_()
    zero = geoopt.layers.HyperbolicPolarPLFC(4, 3, manifold=manifold, bias=False).to(DTYPE)
    zero(origin).sum().backward()
    assert torch.isfinite(origin.grad).all()
    assert torch.isfinite(zero.z.grad).all()


@pytest.mark.parametrize("radius", [1.0, 8.0, 12.0])
def test_gyro_bn_matches_lorentz(k, radius):
    polar, lorentz = gyro_bn_pair(k)
    for _ in range(3):
        x = points(24, 6, k=k, radius=radius, spread=0.2)
        X = pmath.polar_to_lorentz(x, k=k)
        tol = 1e-13 * np.exp(radius)
        assert_points_close(polar(x), to_polar(lorentz(X), k), radius=tol, direction=tol)
    polar.manifold.assert_check_point_on_manifold(polar.running_mean)
    assert_points_close(
        polar.running_mean, to_polar(lorentz.running_mean, k), radius=tol, direction=tol
    )
    np.testing.assert_allclose(polar.running_var, lorentz.running_var, rtol=1e-8)
    polar.eval()
    lorentz.eval()
    x = points(2, 3, 6, k=k, radius=radius, spread=0.2)
    X = pmath.polar_to_lorentz(x, k=k)
    assert_points_close(polar(x), to_polar(lorentz(X), k), radius=tol, direction=tol)


@pytest.mark.parametrize("radius", [8.0, 12.0])
def test_gyro_bn_float32(k, radius):
    xs = [points(64, 9, k=k, radius=radius, spread=0.2).float() for _ in range(3)]
    torch.manual_seed(3)
    polar32, lorentz32 = gyro_bn_pair(k, torch.float32, 8)
    torch.manual_seed(3)
    polar64, lorentz64 = gyro_bn_pair(k, DTYPE, 8)
    for x in xs:
        X = pmath.polar_to_lorentz(x.double(), k=k).float()
        polar_err = errors(polar32(x), polar64(x.double()))
        lorentz_err = errors(to_polar(lorentz32(X), k), to_polar(lorentz64(X.double()), k))
    assert polar_err[0] <= 1e-5 and polar_err[1] <= 1e-6
    assert polar_err[0] <= lorentz_err[0]


def test_gyro_bn_options_and_degenerate_batch(k):
    manifold = geoopt.HyperbolicPolar(k=k)
    layer = geoopt.layers.GyroHyperbolicPolarBatchNorm(
        3, manifold=manifold, affine=False, track_running_stats=False
    ).to(DTYPE)
    assert layer.bias is None and layer.log_scale is None
    assert layer.running_mean is None and layer.running_var is None
    manifold.assert_check_point_on_manifold(layer(manifold.random(8, 4)))
    layer = geoopt.layers.GyroHyperbolicPolarBatchNorm(3, manifold=manifold).to(DTYPE)
    for x in (points(8, 4, k=k, radius=3.0)[:1].expand(8, 4).clone(), manifold.origin(8, 4)):
        x = x.requires_grad_()
        output = layer(x)
        manifold.assert_check_point_on_manifold(output)
        output.sum().backward()
        assert torch.isfinite(x.grad).all()
        assert torch.isfinite(layer.bias.grad).all()
        assert torch.isfinite(layer.log_scale.grad).all()
    with pytest.raises(ValueError, match="last dimension"):
        layer(manifold.random(8, 5))
    assert geoopt.layers.GyroPolarBN is geoopt.layers.GyroHyperbolicPolarBatchNorm
    fresh = geoopt.layers.GyroHyperbolicPolarBatchNorm(3, manifold=manifold).to(DTYPE)
    assert torch.isnan(fresh(manifold.random(8, 4) * float("nan"))).any()


def test_gyro_bn_bias_gradient_matches_lorentz(k):
    polar, lorentz = gyro_bn_pair(k)
    x = points(16, 6, k=k, radius=2.0)
    polar_bias = polar.bias.detach()
    polar_out = polar(x)
    lorentz_out = lorentz(pmath.polar_to_lorentz(x, k=k))
    weight = torch.randn_like(lorentz_out)
    (pmath.polar_to_lorentz(polar_out, k=k) * weight).sum().backward()
    (lorentz_out * weight).sum().backward()
    rgrad = polar.manifold.egrad2rgrad(polar_bias, polar.bias.grad)
    lorentz_grad = lorentz.manifold.egrad2rgrad(lorentz.bias.detach(), lorentz.bias.grad)
    np.testing.assert_allclose(lift_vector(polar_bias, rgrad, k), lorentz_grad, atol=1e-8)
    np.testing.assert_allclose(polar.log_scale.grad, lorentz.log_scale.grad, rtol=1e-8)


def frechet_bn_pair(k, dtype=DTYPE, num_features=5, **kwargs):
    polar = geoopt.layers.FrechetGyroHyperbolicPolarBatchNorm(
        num_features, manifold=geoopt.HyperbolicPolar(k=k.to(dtype)), **kwargs
    ).to(dtype)
    pv = geoopt.layers.GyroProperVelocityBatchNorm(
        num_features, manifold=geoopt.ProperVelocity(k=k.to(dtype)), **kwargs
    ).to(dtype)
    if polar.affine:
        bias = pmath.expmap0(torch.randn(num_features, dtype=DTYPE))
        with torch.no_grad():
            polar.bias.copy_(bias)
            pv.bias.copy_(pmath.polar_to_pv(bias, k=k))
            polar.log_scale.fill_(0.3)
            pv.log_scale.fill_(0.3)
    return polar, pv


def pv_to_polar(x, k):
    return pmath.pv_to_polar(x.double(), k=k.double())


@pytest.mark.parametrize("radius", [1.0, 4.0, 8.0])
@pytest.mark.parametrize("shape", [(24, 6), (4, 5, 6)])
def test_frechet_gyro_bn_matches_proper_velocity(k, radius, shape):
    polar, pv = frechet_bn_pair(k, tol=1e-10)
    tol = 1e-12 * np.exp(radius)
    for _ in range(3):
        x = points(*shape, k=k, radius=radius, spread=0.4)
        assert_points_close(
            polar(x), pv_to_polar(pv(pmath.polar_to_pv(x, k=k)), k), radius=tol, direction=tol
        )
    polar.manifold.assert_check_point_on_manifold(polar.running_mean)
    assert_points_close(
        polar.running_mean, pv_to_polar(pv.running_mean, k), radius=tol, direction=tol
    )
    np.testing.assert_allclose(polar.running_var, pv.running_var, rtol=1e-10)
    polar.eval()
    pv.eval()
    x = points(2, 3, 6, k=k, radius=radius, spread=0.4)
    assert_points_close(
        polar(x), pv_to_polar(pv(pmath.polar_to_pv(x, k=k)), k), radius=tol, direction=tol
    )


@pytest.mark.parametrize("differentiable_stats", [False, True])
def test_frechet_gyro_bn_gradients_match_proper_velocity(k, differentiable_stats):
    polar, pv = frechet_bn_pair(k, differentiable_stats=differentiable_stats, tol=1e-12)
    x = points(16, 6, k=k, radius=2.0, spread=0.4)
    X = pmath.polar_to_pv(x, k=k).requires_grad_()
    x = x.requires_grad_()
    polar_bias = polar.bias.detach()
    polar_out = polar(x)
    pv_out = pv(X)
    weight = torch.randn_like(pv_out)
    (pmath.polar_to_pv(polar_out, k=k) * weight).sum().backward()
    (pv_out * weight).sum().backward()
    np.testing.assert_allclose(polar.log_scale.grad, pv.log_scale.grad, rtol=1e-8)
    bias_rgrad = polar.manifold.egrad2rgrad(polar_bias, polar.bias.grad)
    pv_bias_rgrad = pv.manifold.egrad2rgrad(pv.bias.detach(), pv.bias.grad)
    np.testing.assert_allclose(
        polar.manifold.norm(polar_bias, bias_rgrad),
        pv.manifold.norm(pv.bias.detach(), pv_bias_rgrad),
        rtol=1e-8,
    )
    x_rgrad = polar.manifold.egrad2rgrad(x.detach(), x.grad)
    pv_x_rgrad = pv.manifold.egrad2rgrad(X.detach(), X.grad)
    np.testing.assert_allclose(
        polar.manifold.norm(x.detach(), x_rgrad),
        pv.manifold.norm(X.detach(), pv_x_rgrad),
        rtol=1e-7,
        atol=1e-10,
    )


@pytest.mark.parametrize("radius", [8.0, 12.0])
def test_frechet_gyro_bn_float32(k, radius):
    xs = [points(64, 9, k=k, radius=radius, spread=0.2).float() for _ in range(3)]
    torch.manual_seed(3)
    polar32, pv32 = frechet_bn_pair(k, torch.float32, 8)
    torch.manual_seed(3)
    polar64, pv64 = frechet_bn_pair(k, DTYPE, 8)
    for x in xs:
        X = pmath.polar_to_pv(x.double(), k=k)
        polar_err = errors(polar32(x), polar64(x.double()))
        pv_err = errors(pv_to_polar(pv32(X.float()), k), pv_to_polar(pv64(X), k))
    assert polar_err[0] <= 1e-5 and polar_err[1] <= 1e-6
    assert polar_err[0] <= max(pv_err[0], 1e-6)


def test_frechet_gyro_bn_options(k):
    manifold = geoopt.HyperbolicPolar(k=k)
    layer = geoopt.layers.FrechetGyroHyperbolicPolarBatchNorm(
        3, manifold=manifold, affine=False, track_running_stats=False
    ).to(DTYPE)
    assert layer.bias is None and layer.running_mean is None
    manifold.assert_check_point_on_manifold(layer(manifold.random(8, 4)))
    layer = geoopt.layers.FrechetGyroHyperbolicPolarBatchNorm(3, manifold=manifold).to(DTYPE)
    x = manifold.origin(8, 4).requires_grad_()
    output = layer(x)
    manifold.assert_check_point_on_manifold(output)
    output.sum().backward()
    assert torch.isfinite(x.grad).all() and torch.isfinite(layer.bias.grad).all()
    with pytest.raises(ValueError, match="last dimension"):
        layer(manifold.random(8, 5))
    assert "differentiable_stats=False" in repr(layer)
    assert geoopt.layers.FrechetGyroPolarBN is geoopt.layers.FrechetGyroHyperbolicPolarBatchNorm
    assert torch.isnan(layer(manifold.random(8, 4) * float("nan"))).any()


@pytest.mark.parametrize("radius", [0.0, 1.0, 8.0, 12.0])
def test_fc_matches_hcnn(k, radius):
    layer = geoopt.layers.HyperbolicPolarFC(
        6, 4, manifold=geoopt.HyperbolicPolar(k=k), radius_gain=False
    ).to(DTYPE)
    with torch.no_grad():
        layer.weight.normal_(0.0, 0.4)
        layer.bias.normal_(0.0, 0.5)
    x = points(32, 7, k=k, radius=radius)
    x[:2, 0] = 0.0
    expected = hcnn_fc(x, layer.weight, layer.bias, k)
    assert_points_close(layer(x), expected, radius=1e-12 * (1 + radius), direction=1e-12)
    gain = geoopt.layers.HyperbolicPolarFC(6, 4, manifold=geoopt.HyperbolicPolar(k=k)).to(DTYPE)
    gain.load_state_dict(layer.state_dict(), strict=False)
    assert_points_close(gain(x), expected, radius=1e-12 * (1 + radius), direction=1e-12)
    no_bias = geoopt.layers.HyperbolicPolarFC(
        6, 4, manifold=geoopt.HyperbolicPolar(k=k), bias=False
    ).to(DTYPE)
    assert_points_close(
        no_bias(x),
        hcnn_fc(x, no_bias.weight, None, k),
        radius=1e-12 * (1 + radius),
        direction=1e-12,
    )


@pytest.mark.parametrize("cap", [None, 1.0])
def test_fc_radius_gain(k, cap):
    layer = geoopt.layers.HyperbolicPolarFC(
        6, 4, manifold=geoopt.HyperbolicPolar(k=k), gain_cap=cap
    ).to(DTYPE)
    with torch.no_grad():
        layer.bias.normal_(0.0, 0.5)
        layer.gain_norm.fill_(-0.3)
        layer.gain_radius.fill_(0.2)
        layer.gain_weight.normal_(0.0, 0.5)
        layer.gain_bias.fill_(0.4)
    x = points(32, 7, k=k, radius=4.0)
    base = hcnn_fc(x, layer.weight, layer.bias, k)
    a = x[..., :1] / k.sqrt()
    log_norm = torch.log(torch.sinh(base[..., :1] / k.sqrt()))
    dev = (
        torch.expm1(layer.gain_norm) * log_norm
        + layer.gain_radius * a
        + (torch.tanh(a) * x[..., 1:] * layer.gain_weight).sum(dim=-1, keepdim=True)
        + layer.gain_bias
    )
    if cap is not None:
        dev = cap * torch.tanh(dev / cap)
    radius = k.sqrt() * torch.asinh(torch.exp(log_norm + dev))
    expected = torch.cat((radius, base[..., 1:]), dim=-1)
    assert_points_close(layer(x), expected, radius=1e-12, direction=1e-12)
    if cap is not None:
        with torch.no_grad():
            layer.gain_bias.fill_(50.0)
        shift = torch.log(torch.sinh(layer(x)[..., :1] / k.sqrt())) - log_norm
        assert (shift <= cap + 1e-9).all()


def test_fc_gradients_and_checks(k):
    manifold = geoopt.HyperbolicPolar(k=k)
    layer = geoopt.layers.HyperbolicPolarFC(4, 3, manifold=manifold).to(DTYPE)
    x = points(6, 5, k=k, radius=2.0)
    x[0, 0] = 0.0
    x = x.requires_grad_()
    output = layer(x)
    manifold.assert_check_point_on_manifold(output)
    output.sum().backward()
    assert torch.isfinite(x.grad).all()
    for param in layer.parameters():
        assert not param.requires_grad or torch.isfinite(param.grad).all()
    for param in (layer.gain_norm, layer.gain_radius, layer.gain_weight, layer.gain_bias):
        assert param.grad.abs().sum() > 0
    zero = geoopt.layers.HyperbolicPolarFC(4, 3, manifold=manifold, bias=False).to(DTYPE)
    with torch.no_grad():
        zero.weight.zero_()
    origin = manifold.origin(3, 5).requires_grad_()
    output = zero(origin)
    np.testing.assert_allclose(output[..., 0].detach(), 0.0)
    output.sum().backward()
    assert torch.isfinite(origin.grad).all()
    assert torch.isfinite(zero.weight.grad).all()
    plain = geoopt.layers.HyperbolicPolarFC(4, 3, manifold=manifold, radius_gain=False)
    assert plain.gain_norm is None and plain.gain_weight is None
    assert {name for name, _ in plain.named_parameters()} == {"weight", "bias", "manifold.k"}
    with pytest.raises(ValueError, match="last dimension"):
        layer(manifold.random(5, 6))
    assert torch.isnan(layer(x.detach() * float("nan"))).any()
    with pytest.raises(ValueError, match="gain_cap"):
        geoopt.layers.HyperbolicPolarFC(4, 3, gain_cap=0.0)
    assert "gain_cap=None" in repr(layer)
    assert geoopt.layers.PolarFC is geoopt.layers.HyperbolicPolarFC


@pytest.mark.parametrize("radius", [8.0, 12.0])
def test_fc_float32(k, radius):
    x = points(64, 17, k=k, radius=radius).float()
    layers = {}
    for dtype in (torch.float32, DTYPE):
        torch.manual_seed(5)
        layers[dtype] = geoopt.layers.HyperbolicPolarFC(
            16, 8, manifold=geoopt.HyperbolicPolar(k=k.to(dtype))
        ).to(dtype)
        with torch.no_grad():
            layers[dtype].bias.fill_(0.3)
            layers[dtype].gain_weight.fill_(0.1)
    r_err, u_err = errors(layers[torch.float32](x), layers[DTYPE](x.double()))
    assert r_err <= 2 * radius * k.sqrt() * torch.finfo(torch.float32).eps
    assert u_err <= 1e-6


@pytest.mark.parametrize("shape", [(32, 6), (8, 5, 6), (4, 3, 2, 6)])
@pytest.mark.parametrize("radius", [1.0, 8.0])
def test_batch_norm_matches_lorentz_reference(k, shape, radius):
    layer = geoopt.layers.HyperbolicPolarBatchNorm(5, manifold=geoopt.HyperbolicPolar(k=k)).to(
        DTYPE
    )
    reference = LorentzHCNNBatchNorm(5, k)
    bias = pmath.expmap0(torch.randn(5, dtype=DTYPE))
    with torch.no_grad():
        layer.bias.copy_(bias)
        layer.gamma.fill_(0.7)
    bias_lorentz = pmath.polar_to_lorentz(bias, k=k)
    for _ in range(3):
        x = points(*shape, k=k, radius=radius, spread=0.2)
        expected = reference(pmath.polar_to_lorentz(x, k=k), bias_lorentz, 0.7, True)
        assert_points_close(layer(x), to_polar(expected, k), radius=1e-9, direction=1e-9)
    assert_points_close(
        layer.running_mean, to_polar(reference.running_mean, k), radius=1e-9, direction=1e-9
    )
    np.testing.assert_allclose(layer.running_var, reference.running_var, rtol=1e-10)
    layer.eval()
    running_mean = layer.running_mean.clone()
    x = points(*shape, k=k, radius=radius, spread=0.2)
    expected = reference(pmath.polar_to_lorentz(x, k=k), bias_lorentz, 0.7, False)
    assert_points_close(layer(x), to_polar(expected, k), radius=1e-9, direction=1e-9)
    np.testing.assert_allclose(layer.running_mean, running_mean)


def test_batch_norm_closed_form(k):
    manifold = geoopt.HyperbolicPolar(k=k)
    layer = geoopt.layers.HyperbolicPolarBatchNorm(5, manifold=manifold).to(DTYPE)
    bias = pmath.expmap0(torch.randn(5, dtype=DTYPE))
    with torch.no_grad():
        layer.bias.copy_(bias)
        layer.gamma.fill_(-1.7)
    x = points(40, 6, k=k, radius=3.0)
    output = layer(x)
    mean = pmath.centroid(x, k=k)
    var = pmath.dist(mean, x, k=k).mean()
    np.testing.assert_allclose(
        pmath.dist(bias, output, k=k).mean().detach(), 1.7 * var / (var + layer.eps), rtol=1e-10
    )
    with torch.no_grad():
        layer.gamma.copy_(var + layer.eps)
    np.testing.assert_allclose(
        pmath.dist(pmath.centroid(layer(x), k=k), bias, k=k).detach(), 0.0, atol=1e-9
    )
    center = points(1, 6, k=k, radius=2.0)[0]
    y = points(20, 6, k=k, radius=1.0)
    symmetric = pmath.gyroadd(center, torch.cat((y, pmath.gyroinv(y))), k=k)
    with torch.no_grad():
        layer.gamma.fill_(0.6)
    output = layer(symmetric)
    np.testing.assert_allclose(
        pmath.dist(pmath.centroid(output, k=k), bias, k=k).detach(), 0.0, atol=1e-9
    )
    mean = pmath.centroid(output, k=k)
    for _ in range(50):
        mean = pmath.expmap(mean, pmath.logmap(mean, output, k=k).mean(dim=0), k=k)
    np.testing.assert_allclose(pmath.dist(mean, bias, k=k).detach(), 0.0, atol=1e-9)


def test_batch_norm_degenerate_batch_and_checks(k):
    manifold = geoopt.HyperbolicPolar(k=k)
    layer = geoopt.layers.HyperbolicPolarBatchNorm(3, manifold=manifold).to(DTYPE)
    for x in (
        points(8, 4, k=k, radius=3.0)[:1].expand(8, 4).clone(),
        manifold.origin(8, 4),
        manifold.origin(2, 3, 4),
    ):
        x = x.requires_grad_()
        output = layer(x)
        manifold.assert_check_point_on_manifold(output)
        output.sum().backward()
        assert torch.isfinite(x.grad).all()
        assert torch.isfinite(layer.bias.grad).all()
        assert torch.isfinite(layer.gamma.grad).all()
    manifold.assert_check_point_on_manifold(layer.running_mean)
    with pytest.raises(ValueError, match="last dimension"):
        layer(manifold.random(8, 5))
    with pytest.raises(ValueError, match="batch"):
        layer(manifold.random(4))
    assert "momentum=0.1" in repr(layer)
    assert geoopt.layers.PolarBN is geoopt.layers.HyperbolicPolarBatchNorm
    fresh = geoopt.layers.HyperbolicPolarBatchNorm(3, manifold=manifold).to(DTYPE)
    assert torch.isnan(fresh(manifold.random(8, 4) * float("nan"))).any()


@pytest.mark.parametrize("radius", [8.0, 12.0])
def test_batch_norm_float32(k, radius):
    xs = [points(8, 6, 9, k=k, radius=radius, spread=0.2).float() for _ in range(3)]
    layers = {}
    for dtype in (torch.float32, DTYPE):
        layers[dtype] = geoopt.layers.HyperbolicPolarBatchNorm(
            8, manifold=geoopt.HyperbolicPolar(k=k.to(dtype))
        ).to(dtype)
        with torch.no_grad():
            layers[dtype].gamma.fill_(0.7)
    for i, x in enumerate(xs):
        if i == len(xs) - 1:
            layers[torch.float32].eval()
            layers[DTYPE].eval()
        r_err, u_err = errors(layers[torch.float32](x), layers[DTYPE](x.double()))
        assert r_err <= 1e-5 and u_err <= 1e-5


def test_riemannian_training_step(k):
    manifold = geoopt.HyperbolicPolar(k=k)
    model = torch.nn.Sequential(
        geoopt.layers.HyperbolicPolarFC(4, 4, manifold=manifold),
        geoopt.layers.HyperbolicPolarBatchNorm(4, manifold=manifold),
        geoopt.layers.HyperbolicPolarPLFC(4, 4, manifold=manifold),
        geoopt.layers.GyroHyperbolicPolarBatchNorm(4, manifold=manifold),
    ).to(DTYPE)
    optimizer = geoopt.optim.RiemannianAdam(model.parameters(), lr=1e-2)
    x = points(16, 5, k=k, radius=2.0)
    target = points(16, 5, k=k, radius=1.0)
    losses = []
    for _ in range(20):
        optimizer.zero_grad()
        loss = manifold.dist(model(x), target).pow(2).mean()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    for module in (model[1], model[3]):
        manifold.assert_check_point_on_manifold(module.bias)
    assert losses[-1] < losses[0]
