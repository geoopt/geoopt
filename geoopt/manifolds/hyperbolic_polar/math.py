r"""
Riemannian and gyrovector operations of hyperbolic space in geodesic polar coordinates.

A point is stored as :math:`x = (r, u)`: its geodesic distance :math:`r \ge 0` to the origin and
the unit direction :math:`u \in S^{n-1}` of the geodesic that reaches it. It is the point
:math:`\sqrt{k}\,(\cosh a, \sinh a\, u)` of the hyperboloid, :math:`a = r / \sqrt{k}`, so the model
has constant curvature :math:`-1/k`, the same convention as :class:`geoopt.Lorentz`.

A tangent vector at :math:`x` is stored as :math:`v = (v_r, v_\perp)` with :math:`v_\perp \perp u`:
its components in the orthonormal frame made of the outward radial unit vector and the directions
orthogonal to :math:`u`. The Riemannian inner product is the Euclidean one in these components.

With :math:`h = 1 - \cos\theta = \|u_x - u_y\|^2 / 2`, distances follow from

.. math::

    \cosh\frac{d(x, y)}{\sqrt{k}} - 1
    = 2 \sinh^2\frac{a_x - a_y}{2} + \sinh a_x \sinh a_y\, h,

a sum of non-negative terms.
"""

from typing import List, Optional

import torch

from ...utils import drop_dims
from ..lorentz.math import _default_reducedim, _reducedim_without_manifold

__all__ = [
    "project",
    "project_u",
    "inner",
    "norm",
    "egrad2rgrad",
    "dist",
    "dist0",
    "cdist",
    "expmap",
    "expmap0",
    "logmap",
    "logmap0",
    "parallel_transport",
    "parallel_transport0",
    "parallel_transport0back",
    "gyroadd",
    "gyroinv",
    "gyroscalar",
    "geodesic",
    "centroid",
    "frechet_mean",
    "dispersion",
    "polar_to_lorentz",
    "lorentz_to_polar",
    "polar_to_pv",
    "pv_to_polar",
]


def _split(x, dim: int):
    return x.narrow(dim, 0, 1), x.narrow(dim, 1, x.size(dim) - 1)


def _dot(u, v, dim: int):
    return (u * v).sum(dim=dim, keepdim=True)


def _axis(u, dim: int):
    e = torch.zeros_like(u)
    e.narrow(dim, 0, 1).fill_(1.0)
    return e


def _unit(s, dim: int):
    scale = s.detach().abs().amax(dim=dim, keepdim=True)
    zero = scale == 0
    s = s / torch.where(zero, torch.ones_like(scale), scale)
    n = s.norm(dim=dim, keepdim=True)
    u = torch.where(zero, torch.zeros_like(s), s / torch.where(zero, torch.ones_like(n), n))
    return u, n * scale


def _direction(s, fallback, dim: int):
    u, n = _unit(s, dim)
    return torch.where(n == 0, fallback, u), n


def _sinhc(s):
    big = s > 1e-3
    safe = torch.where(big, s, torch.ones_like(s))
    return torch.where(big, torch.sinh(safe) / safe, 1.0 + s * s / 6.0)


def _coshm1(r_x, r_y, h, sqrt_k):
    half = 0.5 * (r_x - r_y) / sqrt_k
    return 2.0 * torch.sinh(half) ** 2 + torch.sinh(r_x / sqrt_k) * h * torch.sinh(r_y / sqrt_k)


def _sinh_of(c):
    small, big = c.clamp(max=1.0), c.clamp(min=1.0)
    return torch.where(
        c > 1.0, big * torch.sqrt(1.0 + 2.0 / big), torch.sqrt(small * (small + 2.0))
    )


def _arcosh1p(c):
    zero = c <= 0
    s = _sinh_of(torch.where(zero, torch.ones_like(c), c))
    return torch.asinh(torch.where(zero, torch.zeros_like(s), s))


def _dist_over_sinh(c):
    zero = c <= 0
    s = _sinh_of(torch.where(zero, torch.ones_like(c), c))
    return torch.where(zero, torch.ones_like(s), torch.asinh(s) / s)


def _asinh_exp(log_s):
    lo, hi = log_s.clamp(max=0.0), log_s.clamp(min=0.0)
    return torch.where(
        log_s < 0,
        torch.asinh(torch.exp(lo)),
        hi + torch.log1p(torch.sqrt(1.0 + torch.exp(-2.0 * hi))),
    )


def project(x, *, dim=-1):
    r"""
    Projection onto the manifold.

    The direction is normalized and a negative radius is moved into the direction,
    :math:`(r, u) \mapsto (-r, -u)`. A zero direction gives the origin.

    Parameters
    ----------
    x : tensor
        point in the ambient space
    dim : int
        reduction dimension

    Returns
    -------
    tensor
        point on the manifold
    """
    r, u = _split(x, dim)
    u, n = _unit(u, dim)
    zero = n == 0
    u = torch.where(zero, _axis(u, dim), u)
    r = torch.where(zero, torch.zeros_like(r), r)
    return torch.cat((r.abs(), torch.where(r < 0, -u, u)), dim=dim)


def project_u(x, v, *, dim=-1):
    r"""
    Projection onto the tangent space at :math:`x`.

    Parameters
    ----------
    x : tensor
        point on the manifold
    v : tensor
        vector in the ambient space
    dim : int
        reduction dimension

    Returns
    -------
    tensor
        :math:`(v_r, v_\perp - \langle v_\perp, u \rangle u)`
    """
    x, v = torch.broadcast_tensors(x, v)
    _, u = _split(x, dim)
    v_r, v_p = _split(v, dim)
    return torch.cat((v_r, v_p - _dot(v_p, u, dim) * u), dim=dim)


def inner(u, v, *, keepdim=False, dim=-1):
    r"""
    Riemannian inner product of two tangent vectors at the same point.

    Parameters
    ----------
    u : tensor
        tangent vector
    v : tensor
        tangent vector
    keepdim : bool
        retain the last dim? (default: false)
    dim : int
        reduction dimension

    Returns
    -------
    tensor
        :math:`u_r v_r + \langle u_\perp, v_\perp \rangle`
    """
    return (u * v).sum(dim=dim, keepdim=keepdim)


def norm(u, *, keepdim=False, dim=-1):
    r"""
    Riemannian norm of a tangent vector.

    Parameters
    ----------
    u : tensor
        tangent vector
    keepdim : bool
        retain the last dim? (default: false)
    dim : int
        reduction dimension

    Returns
    -------
    tensor
        norm of :math:`u`
    """
    return u.norm(dim=dim, keepdim=keepdim)


def egrad2rgrad(x, grad, *, k, dim=-1):
    r"""
    Convert the Euclidean gradient to the Riemannian gradient.

    .. math::

        \operatorname{grad} f = \left(\partial_r f,\;
        \frac{\partial_u f - \langle \partial_u f, u \rangle u}{\sqrt{k} \sinh a}\right)

    At :math:`r = 0` only the radial component is defined and the other one is set to zero.

    Parameters
    ----------
    x : tensor
        point on the manifold
    grad : tensor
        Euclidean gradient at :math:`x`
    k : tensor
        manifold negative curvature
    dim : int
        reduction dimension

    Returns
    -------
    tensor
        Riemannian gradient
    """
    x, grad = torch.broadcast_tensors(x, grad)
    r, u = _split(x, dim)
    g_r, g_u = _split(grad, dim)
    sqrt_k = torch.sqrt(k)
    scale = sqrt_k * torch.sinh(r / sqrt_k)
    pos = scale != 0
    perp = (g_u - _dot(g_u, u, dim) * u) / torch.where(pos, scale, torch.ones_like(scale))
    return torch.cat((g_r, torch.where(pos, perp, torch.zeros_like(perp))), dim=dim)


def dist(x, y, *, k, keepdim=False, dim=-1):
    r"""
    Geodesic distance.

    .. math::

        d(x, y) = \sqrt{k} \operatorname{arcosh}\left(1 + 2 \sinh^2\frac{a_x - a_y}{2}
        + \sinh a_x \sinh a_y\, h\right)

    Parameters
    ----------
    x : tensor
        point on the manifold
    y : tensor
        point on the manifold
    k : tensor
        manifold negative curvature
    keepdim : bool
        retain the last dim? (default: false)
    dim : int
        reduction dimension

    Returns
    -------
    tensor
        distance
    """
    sqrt_k = torch.sqrt(k)
    (r_x, u_x), (r_y, u_y) = _split(x, dim), _split(y, dim)
    h = 0.5 * _dot(u_x - u_y, u_x - u_y, dim)
    d = sqrt_k * _arcosh1p(_coshm1(r_x, r_y, h, sqrt_k))
    return d if keepdim else d.squeeze(dim)


def dist0(x, *, keepdim=False, dim=-1):
    r"""
    Geodesic distance to the origin, the stored radius.

    Parameters
    ----------
    x : tensor
        point on the manifold
    keepdim : bool
        retain the last dim? (default: false)
    dim : int
        reduction dimension

    Returns
    -------
    tensor
        distance
    """
    r = x.narrow(dim, 0, 1)
    return r if keepdim else r.squeeze(dim)


def cdist(x, y, *, k):
    r"""
    Pairwise geodesic distances between two sets of points.

    Parameters
    ----------
    x : tensor
        points on the manifold, shape ``(..., N, n + 1)``
    y : tensor
        points on the manifold, shape ``(..., M, n + 1)``
    k : tensor
        manifold negative curvature

    Returns
    -------
    tensor
        distances, shape ``(..., N, M)``
    """
    sqrt_k = torch.sqrt(k)
    (r_x, u_x), (r_y, u_y) = _split(x, -1), _split(y, -1)
    chord = torch.cdist(u_x, u_y, compute_mode="donot_use_mm_for_euclid_dist")
    c = _coshm1(r_x, r_y.transpose(-1, -2), 0.5 * chord * chord, sqrt_k)
    return sqrt_k * _arcosh1p(c)


def expmap(x, v, *, k, dim=-1):
    r"""
    Exponential map at :math:`x`.

    With :math:`\rho = v_r / \sqrt{k}`, :math:`\sigma = \|v\| / \sqrt{k}`,
    :math:`\operatorname{sinhc} \sigma = \sinh\sigma / \sigma` and

    .. math::

        c = \cosh\sigma + \rho \tanh a \operatorname{sinhc}\sigma, \qquad
        N = (\cosh\sigma \tanh a + \rho \operatorname{sinhc}\sigma)\, u
        + \frac{\operatorname{sinhc}\sigma}{\sqrt{k} \cosh a}\, v_\perp,

    the new point has direction :math:`N / \|N\|` and radius
    :math:`\sqrt{k}\,(a + \log(c + \|N\|) - \log(1 + \tanh a))`.

    Parameters
    ----------
    x : tensor
        point on the manifold
    v : tensor
        tangent vector at :math:`x`
    k : tensor
        manifold negative curvature
    dim : int
        reduction dimension

    Returns
    -------
    tensor
        point on the manifold
    """
    sqrt_k = torch.sqrt(k)
    r, u = _split(x, dim)
    v_r, v_p = _split(v, dim)
    a = r / sqrt_k
    rho = v_r / sqrt_k
    perp2 = _dot(v_p, v_p, dim) / k
    sig2 = rho * rho + perp2
    zero = sig2 == 0
    sig = torch.sqrt(torch.where(zero, torch.ones_like(sig2), sig2))
    sig = torch.where(zero, torch.zeros_like(sig), sig)
    sinhc, cosh_s, sinh_s, t = _sinhc(sig), torch.cosh(sig), torch.sinh(sig), torch.tanh(a)
    one_minus_t = 2.0 / (torch.exp(2.0 * a) + 1.0)
    den = sig * (sig + rho.abs())
    zero = den == 0
    frac = torch.where(
        zero, torch.zeros_like(den), perp2 / torch.where(zero, torch.ones_like(den), den)
    )
    inward = rho < 0
    c = torch.where(
        inward,
        torch.exp(-sig) + sinh_s * (one_minus_t + t * frac),
        cosh_s + sinhc * rho * t,
    )
    radial = torch.where(
        inward,
        t * torch.exp(-sig) + sinh_s * (frac - one_minus_t),
        cosh_s * t + sinhc * rho,
    )
    u_new, n = _direction(radial * u + sinhc * v_p / (sqrt_k * torch.cosh(a)), u, dim)
    a_new = (a + torch.log(c + n) - torch.log1p(t)).clamp(min=0.0)
    return torch.cat((sqrt_k * a_new, u_new), dim=dim)


def expmap0(v, *, dim=-1):
    r"""
    Exponential map at the origin, whose tangent space is identified with :math:`\mathbb{R}^n`.

    Parameters
    ----------
    v : tensor
        vector in :math:`\mathbb{R}^n`
    dim : int
        reduction dimension

    Returns
    -------
    tensor
        the point :math:`(\|v\|, v / \|v\|)`
    """
    u, n = _direction(v, _axis(v, dim), dim)
    return torch.cat((n, u), dim=dim)


def logmap(x, y, *, k, dim=-1):
    r"""
    Logarithmic map at :math:`x`.

    With :math:`d = d(x, y) / \sqrt{k}`,

    .. math::

        \operatorname{Log}_x(y) = \frac{\sqrt{k}\, d}{\sinh d} \left(\sinh(a_y - a_x)
        - \cosh a_x \sinh a_y\, h,\;\; \sinh a_y\, (u_y - \langle u_y, u_x \rangle u_x)\right)

    Parameters
    ----------
    x : tensor
        point on the manifold
    y : tensor
        point on the manifold
    k : tensor
        manifold negative curvature
    dim : int
        reduction dimension

    Returns
    -------
    tensor
        tangent vector at :math:`x`
    """
    sqrt_k = torch.sqrt(k)
    (r_x, u_x), (r_y, u_y) = _split(x, dim), _split(y, dim)
    delta = u_y - u_x
    h = 0.5 * _dot(delta, delta, dim)
    ratio = sqrt_k * _dist_over_sinh(_coshm1(r_x, r_y, h, sqrt_k))
    sinh_y = torch.sinh(r_y / sqrt_k)
    l_r = torch.sinh((r_y - r_x) / sqrt_k) - torch.cosh(r_x / sqrt_k) * h * sinh_y
    return torch.cat((ratio * l_r, ratio * sinh_y * (delta + h * u_x)), dim=dim)


def logmap0(x, *, dim=-1):
    r"""
    Logarithmic map at the origin, the inverse of :func:`expmap0`.

    Parameters
    ----------
    x : tensor
        point on the manifold
    dim : int
        reduction dimension

    Returns
    -------
    tensor
        the vector :math:`r u \in \mathbb{R}^n`
    """
    r, u = _split(x, dim)
    return r * u


def parallel_transport(x, y, v, *, k, dim=-1):
    r"""
    Parallel transport from :math:`x` to :math:`y` along the connecting geodesic.

    With :math:`\delta = u_y - u_x`, :math:`\tau = \langle v_\perp, \delta \rangle`,
    :math:`D = 1 + \cosh(a_y - a_x) + \sinh a_x \sinh a_y\, h` and
    :math:`A = (v_r (\cosh a_x + \cosh a_y) + \sinh a_x \sinh a_y\, \tau) / D`,

    .. math::

        \operatorname{PT}_{x \to y}(v) = \left(
        \frac{v_r (1 + \cosh(a_y - a_x) - h\, (1 + \cosh a_x \cosh a_y))
        + (\cosh a_x + \cosh a_y)\, \tau}{D},\;\;
        v_\perp - \tau u_y + A\, (h u_y - \delta)\right)

    Parameters
    ----------
    x : tensor
        start point on the manifold
    y : tensor
        target point on the manifold
    v : tensor
        tangent vector at :math:`x`
    k : tensor
        manifold negative curvature
    dim : int
        reduction dimension

    Returns
    -------
    tensor
        tangent vector at :math:`y`
    """
    sqrt_k = torch.sqrt(k)
    (r_x, u_x), (r_y, u_y) = _split(x, dim), _split(y, dim)
    v_r, v_p = _split(v, dim)
    a_x, a_y = r_x / sqrt_k, r_y / sqrt_k
    delta = u_y - u_x
    h = 0.5 * _dot(delta, delta, dim)
    turn = _dot(v_p, delta, dim)
    sinh_x, sinh_y = torch.sinh(a_x), torch.sinh(a_y)
    cosh_x, cosh_y = torch.cosh(a_x), torch.cosh(a_y)
    lift = 1.0 + torch.cosh((r_y - r_x) / sqrt_k)
    den = lift + sinh_x * h * sinh_y
    along = (v_r * (cosh_x + cosh_y) + sinh_x * turn * sinh_y) / den
    p = (v_r * (lift - h - cosh_x * h * cosh_y) + (cosh_x + cosh_y) * turn) / den
    return torch.cat((p, v_p - turn * u_y + along * (h * u_y - delta)), dim=dim)


def parallel_transport0(y, v, *, dim=-1):
    r"""
    Parallel transport from the origin to :math:`y`.

    Parameters
    ----------
    y : tensor
        target point on the manifold
    v : tensor
        vector in :math:`\mathbb{R}^n`, the tangent space at the origin
    dim : int
        reduction dimension

    Returns
    -------
    tensor
        tangent vector :math:`(\langle v, u \rangle, v - \langle v, u \rangle u)` at :math:`y`
    """
    _, u = _split(y, dim)
    p = _dot(v, u, dim)
    return torch.cat((p, v - p * u), dim=dim)


def parallel_transport0back(x, v, *, dim=-1):
    r"""
    Parallel transport from :math:`x` to the origin, the inverse of :func:`parallel_transport0`.

    Parameters
    ----------
    x : tensor
        start point on the manifold
    v : tensor
        tangent vector at :math:`x`
    dim : int
        reduction dimension

    Returns
    -------
    tensor
        the vector :math:`v_r u + v_\perp \in \mathbb{R}^n`
    """
    _, u = _split(x, dim)
    v_r, v_p = _split(v, dim)
    return v_r * u + v_p


def gyroadd(x, y, *, k, dim=-1):
    r"""
    Gyroaddition :math:`x \oplus y`: the Lorentz boost that carries the origin to :math:`x`,
    applied to :math:`y`.

    The radius of the result is :math:`d(\ominus x, y)`. With
    :math:`g = 1 + \langle u_x, u_y \rangle = \|u_x + u_y\|^2 / 2`, its direction is that of

    .. math::

        \left(\frac{\sinh(a_x - a_y)}{\cosh a_y} + \cosh a_x \tanh a_y\, g\right) u_x
        + \tanh a_y\, (u_y - \langle u_y, u_x \rangle u_x)

    Parameters
    ----------
    x : tensor
        point on the manifold
    y : tensor
        point on the manifold
    k : tensor
        manifold negative curvature
    dim : int
        reduction dimension

    Returns
    -------
    tensor
        gyrosum of :math:`x` and :math:`y`
    """
    sqrt_k = torch.sqrt(k)
    (r_x, u_x), (r_y, u_y) = _split(x, dim), _split(y, dim)
    a, b = r_x / sqrt_k, r_y / sqrt_k
    plus, minus = u_x + u_y, u_y - u_x
    g = 0.5 * _dot(plus, plus, dim)
    h = 0.5 * _dot(minus, minus, dim)
    perp = torch.where(_dot(u_x, u_y, dim) < 0, plus - g * u_x, minus + h * u_x)
    tanh_b = torch.tanh(b)
    along = torch.sinh((r_x - r_y) / sqrt_k) / torch.cosh(b) + torch.cosh(a) * g * tanh_b
    u_new, _ = _direction(along * u_x + tanh_b * perp, u_x, dim)
    return torch.cat((sqrt_k * _arcosh1p(_coshm1(r_x, r_y, g, sqrt_k)), u_new), dim=dim)


def gyroinv(x, *, dim=-1):
    r"""
    Gyroinverse, :math:`\ominus (r, u) = (r, -u)`.

    Parameters
    ----------
    x : tensor
        point on the manifold
    dim : int
        reduction dimension

    Returns
    -------
    tensor
        gyroinverse of :math:`x`
    """
    r, u = _split(x, dim)
    return torch.cat((r, -u), dim=dim)


def gyroscalar(t, x, *, dim=-1):
    r"""
    Gyro scalar multiplication, :math:`t \otimes (r, u) = (t r, u)`.

    Parameters
    ----------
    t : tensor
        scalar, broadcastable to ``x`` with ``dim`` kept
    x : tensor
        point on the manifold
    dim : int
        reduction dimension

    Returns
    -------
    tensor
        :math:`t \otimes x`
    """
    r, u = _split(x, dim)
    r = t * r
    return torch.cat((r.abs(), torch.where(r < 0, -u, u)), dim=dim)


def geodesic(t, x, y, *, k, dim=-1):
    r"""
    Point at time :math:`t` on the geodesic from :math:`x` (:math:`t=0`) to :math:`y` (:math:`t=1`).

    Parameters
    ----------
    t : tensor
        time, broadcastable to ``x`` with ``dim`` kept
    x : tensor
        start point on the manifold
    y : tensor
        target point on the manifold
    k : tensor
        manifold negative curvature
    dim : int
        reduction dimension

    Returns
    -------
    tensor
        point on the geodesic
    """
    return expmap(x, t * logmap(x, y, k=k, dim=dim), k=k, dim=dim)


def centroid(
    x,
    weights: Optional[torch.Tensor] = None,
    *,
    k,
    reducedim: Optional[List[int]] = None,
    dim=-1,
    keepdim=False,
):
    r"""
    Weighted Lorentz centroid, the point of the hyperboloid in the direction of
    :math:`\sum_i w_i x_i`.

    With :math:`S = \sum_i w_i \sinh a_i`, :math:`V = \sum_i w_i \sinh a_i\, u_i` and
    :math:`\hat u = V / \|V\|`, the centroid has direction :math:`\hat u` and radius
    :math:`\sqrt{k} \operatorname{arsinh} \frac{\|V\|}{\sqrt{(T - \|V\|)(T + \|V\|)}}`,
    :math:`T = \sum_i w_i \cosh a_i`, where

    .. math::

        T - \|V\| = \sum_i w_i e^{-a_i} + \frac{S \sum_i w_i \sinh a_i \|u_i - \hat u\|^2
        - \|\sum_i w_i \sinh a_i (u_i - \hat u)\|^2}{S + \|V\|}

    Parameters
    ----------
    x : tensor
        points on the manifold
    weights : tensor
        optional non-negative weights, broadcastable to ``x`` without the manifold dimension
    k : tensor
        manifold negative curvature
    reducedim : list[int]
        dimensions to reduce. By default all non-manifold dimensions are reduced
    dim : int
        manifold dimension
    keepdim : bool
        retain reduced dimensions

    Returns
    -------
    tensor
        centroid
    """
    reducedim = _default_reducedim(x, reducedim, dim)
    if len(reducedim) == 0:
        return x
    dim = dim % x.dim()
    sqrt_k = torch.sqrt(k)
    r, u = _split(x, dim)
    a = r / sqrt_k
    if weights is None:
        w = torch.ones_like(a)
    elif weights.dim() == x.dim() - 1:
        w = weights.unsqueeze(dim)
    else:
        w = weights
    sinh_a = w * torch.sinh(a)
    total = (w * torch.cosh(a)).sum(dim=reducedim, keepdim=True)
    decay = (w * torch.exp(-a)).sum(dim=reducedim, keepdim=True)
    mass = sinh_a.sum(dim=reducedim, keepdim=True)
    u_hat, v_norm = _unit((sinh_a * u).sum(dim=reducedim, keepdim=True), dim)
    off = u - u_hat
    drift = (sinh_a * off).sum(dim=reducedim, keepdim=True)
    chord = (sinh_a * _dot(off, off, dim)).sum(dim=reducedim, keepdim=True)
    scale = mass + v_norm
    safe = torch.where(scale == 0, torch.ones_like(scale), scale)
    spread = chord * (mass / safe) - _dot(drift, drift / safe, dim)
    low, high = decay + spread, total + v_norm
    zero = (v_norm == 0) | (low <= 0)
    one = torch.ones_like(low)
    log_sinh = (
        torch.log(torch.where(zero, one, v_norm))
        - 0.5 * torch.log(torch.where(zero, one, low))
        - 0.5 * torch.log(torch.where(zero, one, high))
    )
    r_c = torch.where(zero, torch.zeros_like(low), sqrt_k * _asinh_exp(log_sinh))
    out = torch.cat((r_c, torch.where(v_norm == 0, _axis(u_hat, dim), u_hat)), dim=dim)
    if not keepdim:
        out = drop_dims(out, reducedim)
    return out


def frechet_mean(
    x,
    *,
    k,
    reducedim: Optional[List[int]] = None,
    dim=-1,
    keepdim=False,
    max_iter=100,
    tol=1e-6,
):
    r"""
    Fréchet mean :math:`\arg\min_y \frac{1}{N} \sum_i d^2(x_i, y)`, computed with Karcher flow.

    The iteration of :func:`geoopt.manifolds.proper_velocity.math.frechet_mean`: it starts from
    :math:`\operatorname{Exp}_0` of the mean of :math:`\operatorname{Log}_0(x_i)` and repeats

    .. math::

        \mu \leftarrow \operatorname{Exp}_\mu\left(\frac{1}{L} \frac{1}{N} \sum_i
        \operatorname{Log}_\mu(x_i)\right), \qquad
        L = \frac{1}{N} \sum_i \frac{d_i}{\sqrt{k}} \coth\frac{d_i}{\sqrt{k}}, \;
        d_i = d(\mu, x_i)

    until the norm of the update is below ``tol`` or ``max_iter`` iterations have run.

    Parameters
    ----------
    x : tensor
        points on the manifold
    k : tensor
        manifold negative curvature
    reducedim : List[int]
        dimensions to average over, defaults to all dimensions except ``dim``
    dim : int
        manifold dimension
    keepdim : bool
        retain the reduced dimensions
    max_iter : int
        maximum number of Karcher flow iterations
    tol : float
        stop once the Riemannian norm of the update is below ``tol``

    Returns
    -------
    tensor
        Fréchet mean
    """
    reducedim = _default_reducedim(x, reducedim, dim)
    dim = dim % x.dim()
    if len(reducedim) == 0:
        return x
    mean = expmap0(logmap0(x, dim=dim).mean(dim=reducedim, keepdim=True), dim=dim)
    sqrt_k = torch.sqrt(k)
    for _ in range(max_iter):
        grad = logmap(mean, x, k=k, dim=dim).mean(dim=reducedim, keepdim=True)
        if bool((norm(grad, dim=dim) < tol).all()):
            break
        d = dist(mean, x, k=k, keepdim=True, dim=dim) / sqrt_k
        small = d <= 1e-7
        curv = torch.where(small, torch.ones_like(d), d / torch.tanh(d.clamp_min(1e-7)))
        mean = expmap(mean, grad / curv.mean(dim=reducedim, keepdim=True), k=k, dim=dim)
    if not keepdim:
        mean = drop_dims(mean, reducedim)
    return mean


def dispersion(x, mean, *, k, reducedim: Optional[List[int]] = None, dim=-1, keepdim=False):
    r"""
    Mean squared geodesic distance :math:`\frac{1}{N} \sum_i d^2(x_i, \mu)`.

    Parameters
    ----------
    x : tensor
        points on the manifold
    mean : tensor
        point on the manifold, either broadcastable to ``x`` or computed with ``keepdim=False``
    k : tensor
        manifold negative curvature
    reducedim : list[int]
        dimensions to reduce. By default all non-manifold dimensions are reduced
    dim : int
        manifold dimension
    keepdim : bool
        retain reduced dimensions

    Returns
    -------
    tensor
        dispersion
    """
    reducedim = _default_reducedim(x, reducedim, dim)
    dim = dim % x.dim()
    if mean.dim() < x.dim():
        for d in reducedim:
            mean = mean.unsqueeze(d)
    d2 = dist(x, mean, k=k, dim=dim) ** 2
    reducedim = _reducedim_without_manifold(reducedim, x.dim(), dim)
    if len(reducedim) > 0:
        d2 = d2.mean(dim=reducedim, keepdim=keepdim)
    return d2


def polar_to_lorentz(x, *, k, dim=-1):
    r"""
    Isometry to the hyperboloid, :math:`(r, u) \mapsto \sqrt{k}\,(\cosh a, \sinh a\, u)`.

    Parameters
    ----------
    x : tensor
        point on the manifold
    k : tensor
        manifold negative curvature
    dim : int
        reduction dimension

    Returns
    -------
    tensor
        point on :class:`geoopt.Lorentz` with the same ``k``
    """
    sqrt_k = torch.sqrt(k)
    r, u = _split(x, dim)
    a = r / sqrt_k
    return sqrt_k * torch.cat((torch.cosh(a), torch.sinh(a) * u), dim=dim)


def lorentz_to_polar(x, *, k, dim=-1):
    r"""
    Isometry from the hyperboloid, the inverse of :func:`polar_to_lorentz`.

    Parameters
    ----------
    x : tensor
        point on :class:`geoopt.Lorentz`
    k : tensor
        manifold negative curvature
    dim : int
        reduction dimension

    Returns
    -------
    tensor
        point on the manifold with the same ``k``
    """
    return pv_to_polar(x.narrow(dim, 1, x.size(dim) - 1), k=k, dim=dim)


def polar_to_pv(x, *, k, dim=-1):
    r"""
    Isometry to the Proper Velocity model, :math:`(r, u) \mapsto \sqrt{k} \sinh a\, u`.

    Parameters
    ----------
    x : tensor
        point on the manifold
    k : tensor
        manifold negative curvature
    dim : int
        reduction dimension

    Returns
    -------
    tensor
        point on :class:`geoopt.ProperVelocity` with the same ``k``
    """
    sqrt_k = torch.sqrt(k)
    r, u = _split(x, dim)
    return sqrt_k * torch.sinh(r / sqrt_k) * u


def pv_to_polar(x, *, k, dim=-1):
    r"""
    Isometry from the Proper Velocity model, the inverse of :func:`polar_to_pv`.

    Parameters
    ----------
    x : tensor
        point on :class:`geoopt.ProperVelocity`
    k : tensor
        manifold negative curvature
    dim : int
        reduction dimension

    Returns
    -------
    tensor
        point on the manifold with the same ``k``
    """
    sqrt_k = torch.sqrt(k)
    u, n = _direction(x, _axis(x, dim), dim)
    return torch.cat((sqrt_k * torch.asinh(n / sqrt_k), u), dim=dim)
