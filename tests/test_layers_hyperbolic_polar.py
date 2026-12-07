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


def hcnn_fc(x, weight, bias, k):
    lorentz = pmath.polar_to_lorentz(x, k=k)
    space = lorentz @ weight.transpose(-1, -2)
    if bias is not None:
        space = space + bias
    time = torch.sqrt(k + (space * space).sum(dim=-1, keepdim=True))
    return pmath.lorentz_to_polar(torch.cat((time, space), dim=-1), k=k)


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


def test_riemannian_training_step(k):
    manifold = geoopt.HyperbolicPolar(k=k)
    model = torch.nn.Sequential(
        geoopt.layers.HyperbolicPolarFC(4, 4, manifold=manifold),
        geoopt.layers.HyperbolicPolarPLFC(4, 4, manifold=manifold),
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
    assert losses[-1] < losses[0]
