r"""
Layers of hyperbolic space in geodesic polar coordinates.

Inputs and outputs are points of :class:`geoopt.HyperbolicPolar`: tensors :math:`(r, u)` of shape
``(..., n + 1)``, the geodesic distance to the origin followed by a unit direction. With
:math:`a = r / \sqrt{k}` such a point is the point :math:`\sqrt{k}\,(\cosh a, \sinh a\, u)` of
:class:`geoopt.Lorentz`. Each layer computes the map of a layer of the Lorentz model in these
coordinates, :class:`HyperbolicPolarFC` with an optional learned radius gain on top; the forms
avoid the differences of quantities of size :math:`e^{2a}` that the hyperboloid coordinates need
far from the origin.

References
----------
Ahmad Bdeir, Kristian Schwethelm, Niels Landwehr. Fully Hyperbolic Convolutional Neural Networks
for Computer Vision. ICLR 2024.

Ahmad Bdeir, Niels Landwehr. Rethinking the Fully Hyperbolic Vision Transformer in Polar
Coordinates.
https://arxiv.org/abs/2609.32899

Xianglong Shi, Ziheng Chen, Yunhan Jiang, Nicu Sebe. Intrinsic Lorentz Neural Network. ICLR 2026.
https://arxiv.org/abs/2602.23981

Ziheng Chen, Yue Song, Xiaojun Wu, Nicu Sebe. Gyrogroup Batch Normalization. ICLR 2025.
https://openreview.net/forum?id=d1NWq4PjJW

Ziheng Chen, Zihan Su, Bernhard Schölkopf, Nicu Sebe. Proper Velocity Neural Networks. ICLR 2026.

Weize Chen, Xu Han, Yankai Lin, Hexu Zhao, Zhiyuan Liu, Peng Li, Maosong Sun, Jie Zhou. Fully
Hyperbolic Neural Networks. ACL 2022. https://arxiv.org/abs/2105.14686
"""

import math

import torch

import geoopt
from ..manifolds.hyperbolic_polar import math as pmath


def _sech(a):
    e = torch.exp(-a.abs())
    return 2.0 * e / (1.0 + e * e)


def _point(h, rest, sqrt_k, r=None):
    u, n = pmath._unit(h, -1)
    zero = n == 0
    rest = rest + torch.log(torch.where(zero, torch.ones_like(n), n))
    if r is None:
        radius = sqrt_k * pmath._asinh_exp(rest)
    else:
        log_sinh = r / sqrt_k + rest
        hi = log_sinh.clamp(min=0.0)
        radius = torch.where(
            log_sinh < 0,
            sqrt_k * torch.asinh(torch.exp(log_sinh.clamp(max=0.0))),
            r + sqrt_k * (rest + torch.log1p(torch.sqrt(1.0 + torch.exp(-2.0 * hi)))),
        )
    radius = torch.where(zero, torch.zeros_like(radius), radius)
    return torch.cat((radius, torch.where(zero, pmath._axis(u, -1), u)), dim=-1)


def _sinh_point(v, sqrt_k):
    t = v / sqrt_k
    m = t.detach().abs().amax(dim=-1, keepdim=True)
    m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    small = t.abs() < 1.0
    s = torch.where(
        small,
        torch.sinh(t.clamp(-1.0, 1.0)) * torch.exp(-m),
        -0.5 * torch.sign(t) * torch.exp(t.abs() - m) * torch.expm1(-2.0 * t.abs()),
    )
    return _point(s, m, sqrt_k)


def _check_last_dim(input, size):
    if input.size(-1) != size:
        raise ValueError(f"expected input with last dimension {size}, got {input.size(-1)}")


class HyperbolicPolarPLFC(torch.nn.Module):
    r"""
    Point-to-hyperplane fully connected layer on :class:`geoopt.HyperbolicPolar`.

    The polar form of :class:`geoopt.layers.LorentzPLFC`, the layer of
    `Intrinsic Lorentz Neural Network`_, with the same parameters. With
    :math:`\rho = r / \sqrt{k}`, :math:`\alpha_j = a_j / \sqrt{k}`,
    :math:`\beta_j = \max(\|z_j\|, \epsilon)`, :math:`w_j = z_j / \beta_j`,
    :math:`\gamma_j = \|w_j\|` and :math:`q_j = \|u - w_j\|^2 / 2`, the signed distance of
    :math:`x = (r, u)` to hyperplane :math:`j` is :math:`v_j = \sqrt{k} \beta_j \operatorname{arsinh}
    E_j` with

    .. math::

        E_j = \cosh\alpha_j \sinh\rho\, \langle u, w_j \rangle - \sinh\alpha_j \cosh\rho
        = \sinh(\rho - \alpha_j) - \cosh\alpha_j \sinh\rho
        \left(q_j + \tfrac{1 - \gamma_j^2}{2}\right),

    evaluated in whichever of the two forms has the smaller terms. :math:`q_j` is computed from
    the difference of the directions, so the second form keeps its precision for points close to
    a hyperplane far from the origin. The output is the point with space coordinates
    :math:`\sqrt{k} \sinh(v_j / \sqrt{k})`, followed by an optional gyro bias
    :math:`y \oplus \operatorname{Exp}_0(b) = \operatorname{Exp}_y(\operatorname{PT}_{0 \to y} b)`,
    the second form being smooth in :math:`b` at :math:`b = 0`.

    Parameters
    ----------
    in_features : int
        dimension of the input directions, points have ``in_features + 1`` entries
    out_features : int
        dimension of the output directions
    manifold : geoopt.HyperbolicPolar
        manifold of inputs and outputs, defaults to ``geoopt.HyperbolicPolar()``
    bias : bool
        add a gyro bias
    eps : float
        lower bound for :math:`\|z_j\|`
    init_std : float
        standard deviation of the normal initialization of :math:`z`

    Examples
    --------
    >>> import torch, geoopt.layers
    >>> manifold = geoopt.HyperbolicPolar()
    >>> layer = geoopt.layers.HyperbolicPolarPLFC(3, 2, manifold=manifold)
    >>> layer(manifold.random(5, 4)).shape
    torch.Size([5, 3])


    .. _Intrinsic Lorentz Neural Network:
        https://arxiv.org/abs/2602.23981
    """

    def __init__(
        self,
        in_features,
        out_features,
        *,
        manifold=None,
        bias=True,
        eps=1e-9,
        init_std=0.02,
    ):
        super().__init__()
        if in_features < 1:
            raise ValueError("in_features must be positive")
        if out_features < 1:
            raise ValueError("out_features must be positive")

        self.in_features = in_features
        self.out_features = out_features
        self.manifold = manifold if manifold is not None else geoopt.HyperbolicPolar()
        self.eps = eps
        self.init_std = init_std

        self.z = torch.nn.Parameter(torch.empty(out_features, in_features))
        self.a = torch.nn.Parameter(torch.empty(out_features))
        if bias:
            self.bias = torch.nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def forward(self, input):
        output = _sinh_point(self.signed_distance(input), torch.sqrt(self.manifold.k))
        if self.bias is not None:
            output = self.manifold.expmap(output, self.manifold.transp0(output, self.bias))
        return output

    def signed_distance(self, input):
        r"""Compute the signed distances :math:`v_j(x)` to the hyperplanes."""
        _check_last_dim(input, self.in_features + 1)
        sqrt_k = torch.sqrt(self.manifold.k)
        rho = input.narrow(-1, 0, 1) / sqrt_k
        u = input.narrow(-1, 1, self.in_features)

        norm_z = torch.linalg.norm(self.z, dim=-1)
        beta = norm_z.clamp_min(self.eps)
        w = self.z / beta.unsqueeze(-1)
        defect = 0.5 * (1.0 - (norm_z / beta) ** 2)
        chord = torch.cdist(
            u.reshape(-1, self.in_features), w, compute_mode="donot_use_mm_for_euclid_dist"
        )
        q = (0.5 * chord * chord).reshape(u.shape[:-1] + (self.out_features,))

        alpha = self.a / sqrt_k
        cosh_a, sinh_a = torch.cosh(alpha), torch.sinh(alpha)
        cosh_r, sinh_r = torch.cosh(rho), torch.sinh(rho)
        cos = 1.0 - defect - q
        off = cosh_a * sinh_r * (q + defect)
        linear = cosh_a * sinh_r * cos - sinh_a * cosh_r
        split = torch.sinh(rho - alpha) - off
        take = torch.sinh((rho - alpha).abs()) + off <= (
            cosh_a * sinh_r * cos.abs() + sinh_a.abs() * cosh_r
        )
        return sqrt_k * beta * torch.asinh(torch.where(take, split, linear))

    def extra_repr(self):
        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"bias={self.bias is not None}"
        )

    @torch.no_grad()
    def reset_parameters(self):
        torch.nn.init.normal_(self.z, mean=0.0, std=self.init_std)
        torch.nn.init.zeros_(self.a)
        if self.bias is not None:
            torch.nn.init.zeros_(self.bias)


class GyroHyperbolicPolarBatchNorm(torch.nn.Module):
    r"""
    Gyrogroup batch normalization on :class:`geoopt.HyperbolicPolar`.

    The polar form of :class:`geoopt.layers.GyroLorentzBatchNorm`, the normalization of
    `Gyrogroup Batch Normalization`_, with the same parameters:

    .. math::

        \tilde{x}_i = \beta \oplus \left(\frac{e^{s}}{\sqrt{\sigma^2 + \epsilon}} \otimes
        (\ominus \mu \oplus x_i)\right),

    where :math:`\mu` is the Lorentz centroid and :math:`\sigma^2` the mean squared geodesic
    distance to it. All dimensions except the last one are batch dimensions. Gyro scalar
    multiplication scales the radius, :math:`t \otimes (r, u) = (t r, u)`. The running mean is
    moved along the geodesic towards the batch mean by ``momentum``; it and the bias
    :math:`\beta` are points of the manifold.

    Parameters
    ----------
    num_features : int
        dimension of the directions, points have ``num_features + 1`` entries
    manifold : geoopt.HyperbolicPolar
        manifold of inputs and outputs, defaults to ``geoopt.HyperbolicPolar()``
    eps : float
        added to the variance for numerical stability
    momentum : float
        momentum of the running statistics
    affine : bool
        learn the bias :math:`\beta` and the log scale :math:`s`
    track_running_stats : bool
        keep running statistics for evaluation

    Notes
    -----
    The bias is stored at the origin, where :meth:`geoopt.HyperbolicPolar.egrad2rgrad` keeps
    only the radial component of its gradient, so its first optimizer step is along its stored
    direction.


    .. _Gyrogroup Batch Normalization:
        https://openreview.net/forum?id=d1NWq4PjJW
    """

    def __init__(
        self,
        num_features,
        *,
        manifold=None,
        eps=1e-5,
        momentum=0.1,
        affine=True,
        track_running_stats=True,
    ):
        super().__init__()
        if num_features < 1:
            raise ValueError("num_features must be positive")

        self.num_features = num_features
        self.manifold = manifold if manifold is not None else geoopt.HyperbolicPolar()
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.track_running_stats = track_running_stats

        if affine:
            self.bias = geoopt.ManifoldParameter(
                self.manifold.origin(num_features + 1), manifold=self.manifold
            )
            self.log_scale = torch.nn.Parameter(torch.zeros(()))
        else:
            self.register_parameter("bias", None)
            self.register_parameter("log_scale", None)

        if track_running_stats:
            self.register_buffer("running_mean", self.manifold.origin(num_features + 1).detach())
            self.register_buffer("running_var", torch.ones(()))
        else:
            self.register_buffer("running_mean", None)
            self.register_buffer("running_var", None)

    def forward(self, input):
        _check_last_dim(input, self.num_features + 1)

        if self.training or not self.track_running_stats:
            mean, var = self._compute_batch_stats(input)
            if self.training and self.track_running_stats:
                self._update_running_stats(mean, var)
        else:
            mean = self.running_mean
            var = self.running_var

        centered = self.manifold.gyroadd(self.manifold.gyroinv(mean), input)
        factor = torch.rsqrt(var + self.eps)
        if self.affine:
            factor = self.log_scale.exp() * factor
        output = self.manifold.gyroscalar(factor, centered)
        if self.affine:
            output = self.manifold.gyroadd(self.bias, output)
        return output

    def _compute_batch_stats(self, input):
        reducedim = list(range(input.dim() - 1))
        mean = self.manifold.centroid(input, reducedim=reducedim)
        var = self.manifold.dispersion(input, mean, reducedim=reducedim)
        return mean, var

    @torch.no_grad()
    def _update_running_stats(self, mean, var):
        direction = self.manifold.logmap(self.running_mean, mean)
        new_mean = self.manifold.expmap(self.running_mean, self.momentum * direction)
        self.running_mean.copy_(new_mean)
        self.running_var.mul_(1 - self.momentum).add_(self.momentum * var.detach())

    def extra_repr(self):
        return (
            f"num_features={self.num_features}, "
            f"eps={self.eps}, "
            f"momentum={self.momentum}, "
            f"affine={self.affine}, "
            f"track_running_stats={self.track_running_stats}"
        )


class FrechetGyroHyperbolicPolarBatchNorm(GyroHyperbolicPolarBatchNorm):
    r"""
    Gyrogroup batch normalization with Fréchet statistics on :class:`geoopt.HyperbolicPolar`
    (Chen et al., 2026, Sec. 5.4).

    The polar form of :class:`geoopt.layers.GyroProperVelocityBatchNorm`, the normalization of
    `Gyrogroup Batch Normalization <https://openreview.net/forum?id=d1NWq4PjJW>`__, with the same
    parameters:

    .. math::

        \tilde{x}_i = \beta \oplus \left(\frac{e^{s}}{\sqrt{\sigma^2 + \epsilon}} \otimes
        (\ominus \mu \oplus x_i)\right)

    where :math:`\mu` is the Fréchet mean of the batch, computed with Karcher flow
    (:meth:`geoopt.HyperbolicPolar.frechet_mean`), and :math:`\sigma^2` its Fréchet variance. All
    dimensions except the last one are treated as batch dimensions. By default the batch
    statistics are constants in the backward pass; with ``differentiable_stats=True`` gradients
    also flow through the Karcher flow and the variance.

    Parameters
    ----------
    num_features : int
        dimension of the directions, points have ``num_features + 1`` entries
    manifold : geoopt.HyperbolicPolar
        manifold of inputs and outputs, defaults to ``geoopt.HyperbolicPolar()``
    eps : float
        added to the variance for numerical stability
    momentum : float
        momentum of the running statistics
    affine : bool
        learn the bias :math:`\beta` and scale :math:`s`
    track_running_stats : bool
        keep running statistics for evaluation
    max_iter : int
        maximum number of Karcher flow iterations for the Fréchet mean
    tol : float
        tolerance of the Karcher flow
    differentiable_stats : bool
        backpropagate through the batch statistics

    Notes
    -----
    The bias is stored at the origin, where :meth:`geoopt.HyperbolicPolar.egrad2rgrad` keeps
    only the radial component of its gradient, so its first optimizer step is along its stored
    direction.
    """

    def __init__(
        self,
        num_features,
        *,
        manifold=None,
        eps=1e-5,
        momentum=0.1,
        affine=True,
        track_running_stats=True,
        max_iter=100,
        tol=1e-6,
        differentiable_stats=False,
    ):
        super().__init__(
            num_features,
            manifold=manifold,
            eps=eps,
            momentum=momentum,
            affine=affine,
            track_running_stats=track_running_stats,
        )
        self.max_iter = max_iter
        self.tol = tol
        self.differentiable_stats = differentiable_stats

    def _compute_batch_stats(self, input):
        reducedim = list(range(input.dim() - 1))
        with torch.set_grad_enabled(self.differentiable_stats and torch.is_grad_enabled()):
            mean = self.manifold.frechet_mean(
                input, reducedim=reducedim, max_iter=self.max_iter, tol=self.tol
            )
            var = self.manifold.dispersion(input, mean, reducedim=reducedim)
        return mean, var

    def extra_repr(self):
        return super().extra_repr() + f", differentiable_stats={self.differentiable_stats}"


class HyperbolicPolarFC(torch.nn.Module):
    r"""
    Fully connected layer of Bdeir et al. (2024) on :class:`geoopt.HyperbolicPolar`, with an
    optional learned radius gain.

    The base map is the Lorentz linear layer of `Fully Hyperbolic Neural Networks`_: it applies a
    linear map to the Lorentz coordinates of the input and recomputes the time coordinate,
    :math:`y_s = W (x_t, x_s) + b`. It is linear in those coordinates, so with
    :math:`a = r / \sqrt{k}` and the Klein vector :math:`\kappa = \tanh(a)\, u` it is exactly

    .. math::

        y_s = \sqrt{k} \cosh a\, h, \qquad h = W (1, \kappa) + \frac{b}{\sqrt{k} \cosh a},

    computed without forming :math:`\cosh a` or :math:`\sinh a`: the output has direction
    :math:`h / \|h\|` and :math:`\log\sinh(r' / \sqrt{k}) = L = \log\|h\| + \log\cosh a`.

    With ``radius_gain`` the output radius becomes

    .. math::

        \log\sinh\frac{r'}{\sqrt{k}} = L + D, \qquad
        D = (e^{\nu} - 1) L + \lambda a + \langle w, \kappa \rangle + c,

    a gain on :math:`\|y_s\|` that keeps the radius monotone in it, with :math:`\nu, \lambda, w, c`
    initialized to zero so that the layer starts as the base map. With ``gain_cap`` :math:`A`,
    :math:`D` is replaced by :math:`A \tanh(D / A)`.

    Parameters
    ----------
    in_features : int
        dimension of the input directions, points have ``in_features + 1`` entries
    out_features : int
        dimension of the output directions
    manifold : geoopt.HyperbolicPolar
        manifold of inputs and outputs, defaults to ``geoopt.HyperbolicPolar()``
    bias : bool
        add the bias :math:`b` of the linear map
    radius_gain : bool
        learn the radius gain
    gain_cap : float
        bound :math:`A` on the log gain, ``None`` for no bound (default)

    Examples
    --------
    >>> import torch, geoopt.layers
    >>> manifold = geoopt.HyperbolicPolar()
    >>> layer = geoopt.layers.HyperbolicPolarFC(3, 2, manifold=manifold)
    >>> layer(manifold.random(5, 4)).shape
    torch.Size([5, 3])


    .. _Fully Hyperbolic Neural Networks:
        https://arxiv.org/abs/2105.14686
    """

    def __init__(
        self,
        in_features,
        out_features,
        *,
        manifold=None,
        bias=True,
        radius_gain=True,
        gain_cap=None,
    ):
        super().__init__()
        if in_features < 1:
            raise ValueError("in_features must be positive")
        if out_features < 1:
            raise ValueError("out_features must be positive")

        self.in_features = in_features
        self.out_features = out_features
        self.manifold = manifold if manifold is not None else geoopt.HyperbolicPolar()
        if gain_cap is not None and not gain_cap > 0:
            raise ValueError("gain_cap must be positive or None")
        self.radius_gain = radius_gain
        self.gain_cap = gain_cap

        self.weight = torch.nn.Parameter(torch.empty(out_features, in_features + 1))
        if bias:
            self.bias = torch.nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)
        if radius_gain:
            self.gain_norm = torch.nn.Parameter(torch.empty(()))
            self.gain_radius = torch.nn.Parameter(torch.empty(()))
            self.gain_weight = torch.nn.Parameter(torch.empty(in_features))
            self.gain_bias = torch.nn.Parameter(torch.empty(()))
        else:
            for name in ("gain_norm", "gain_radius", "gain_weight", "gain_bias"):
                self.register_parameter(name, None)
        self.reset_parameters()

    def forward(self, input):
        _check_last_dim(input, self.in_features + 1)
        sqrt_k = torch.sqrt(self.manifold.k)
        r = input.narrow(-1, 0, 1)
        a = r / sqrt_k
        kappa = torch.tanh(a) * input.narrow(-1, 1, self.in_features)
        h = torch.nn.functional.linear(kappa, self.weight[:, 1:], self.weight[:, 0])
        if self.bias is not None:
            h = h + self.bias * (_sech(a) / sqrt_k)
        rest = torch.log1p(torch.exp(-2.0 * a)) - math.log(2.0)
        if self.radius_gain:
            _, n = pmath._unit(h, -1)
            log_norm = a + rest + torch.log(torch.where(n == 0, torch.ones_like(n), n))
            dev = (
                torch.expm1(self.gain_norm) * log_norm
                + self.gain_radius * a
                + (kappa * self.gain_weight).sum(dim=-1, keepdim=True)
                + self.gain_bias
            )
            if self.gain_cap is not None:
                dev = self.gain_cap * torch.tanh(dev / self.gain_cap)
            rest = rest + dev
        return _point(h, rest, sqrt_k, r)

    def extra_repr(self):
        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"bias={self.bias is not None}, "
            f"radius_gain={self.radius_gain}, "
            f"gain_cap={self.gain_cap}"
        )

    @torch.no_grad()
    def reset_parameters(self):
        torch.nn.init.orthogonal_(self.weight)
        if self.bias is not None:
            torch.nn.init.zeros_(self.bias)
        if self.radius_gain:
            for param in (self.gain_norm, self.gain_radius, self.gain_weight, self.gain_bias):
                torch.nn.init.zeros_(param)


class HyperbolicPolarBatchNorm(torch.nn.Module):
    r"""
    Batch normalization of Bdeir et al. (2024) on :class:`geoopt.HyperbolicPolar`.

    .. math::

        \tilde{x}_i = \beta \oplus \left(\frac{\gamma}{\bar{d} + \epsilon} \otimes
        (\ominus \mu \oplus x_i)\right), \qquad
        \bar{d} = \frac{1}{N} \sum_i d(\mu, x_i).

    For an input of shape ``(N, n + 1)``, :math:`\mu` is the Lorentz centroid of the batch; for
    ``(N, ..., n + 1)`` it is the centroid over the batch of the centroids of each sample over
    the middle dimensions. The paper writes the map as
    :math:`\operatorname{Exp}_\beta \operatorname{PT}_{0 \to \beta}(\gamma / (\bar{d} + \epsilon)\,
    \operatorname{PT}_{\mu \to 0} \operatorname{Log}_\mu x_i)`, the same map: the gyro translation
    :math:`\ominus \mu \oplus \cdot` is the boost that carries :math:`\mu` to the origin, whose
    differential at :math:`\mu` is that parallel transport. The output keeps a mean distance
    :math:`|\gamma| \bar{d} / (\bar{d} + \epsilon)` to :math:`\beta`. The running mean is the
    centroid of itself and the batch mean with weights ``1 - momentum`` and ``momentum``, and
    the running :math:`\bar{d}` is an exponential average.

    Parameters
    ----------
    num_features : int
        dimension of the directions, points have ``num_features + 1`` entries
    manifold : geoopt.HyperbolicPolar
        manifold of inputs and outputs, defaults to ``geoopt.HyperbolicPolar()``
    eps : float
        added to the mean distance
    momentum : float
        momentum of the running statistics

    Notes
    -----
    The bias is stored at the origin, where :meth:`geoopt.HyperbolicPolar.egrad2rgrad` keeps
    only the radial component of its gradient, so its first optimizer step is along its stored
    direction.

    Examples
    --------
    >>> import torch, geoopt.layers
    >>> manifold = geoopt.HyperbolicPolar()
    >>> norm = geoopt.layers.HyperbolicPolarBatchNorm(3, manifold=manifold)
    >>> norm(manifold.random(8, 5, 4)).shape
    torch.Size([8, 5, 4])
    """

    def __init__(self, num_features, *, manifold=None, eps=1e-5, momentum=0.1):
        super().__init__()
        if num_features < 1:
            raise ValueError("num_features must be positive")

        self.num_features = num_features
        self.manifold = manifold if manifold is not None else geoopt.HyperbolicPolar()
        self.eps = eps
        self.momentum = momentum

        self.bias = geoopt.ManifoldParameter(
            self.manifold.origin(num_features + 1), manifold=self.manifold
        )
        self.gamma = torch.nn.Parameter(torch.ones(()))
        self.register_buffer("running_mean", self.manifold.origin(num_features + 1).detach())
        self.register_buffer("running_var", torch.ones(()))

    def forward(self, input):
        _check_last_dim(input, self.num_features + 1)
        if input.dim() < 2:
            raise ValueError("expected input with a batch dimension")

        if self.training:
            mean = self._batch_mean(input)
            centered = self.manifold.gyroadd(self.manifold.gyroinv(mean), input)
            var = centered.narrow(-1, 0, 1).mean()
            self._update_running_stats(mean, var)
        else:
            centered = self.manifold.gyroadd(self.manifold.gyroinv(self.running_mean), input)
            var = self.running_var

        output = self.manifold.gyroscalar(self.gamma / (var + self.eps), centered)
        return self.manifold.gyroadd(self.bias, output)

    def _batch_mean(self, input):
        if input.dim() > 2:
            input = input.reshape(input.size(0), -1, input.size(-1))
            input = self.manifold.centroid(input, reducedim=[1])
        return self.manifold.centroid(input, reducedim=[0])

    @torch.no_grad()
    def _update_running_stats(self, mean, var):
        means = torch.stack((self.running_mean, mean.detach()))
        weights = means.new_tensor((1 - self.momentum, self.momentum))
        self.running_mean.copy_(self.manifold.centroid(means, weights))
        self.running_var.mul_(1 - self.momentum).add_(self.momentum * var.detach())

    def extra_repr(self):
        return (
            f"num_features={self.num_features}, "
            f"eps={self.eps}, "
            f"momentum={self.momentum}"
        )


PolarPLFC = HyperbolicPolarPLFC
GyroPolarBN = GyroHyperbolicPolarBatchNorm
FrechetGyroPolarBN = FrechetGyroHyperbolicPolarBatchNorm
PolarFC = HyperbolicPolarFC
PolarBN = HyperbolicPolarBatchNorm
