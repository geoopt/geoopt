from typing import List, Optional, Tuple

import torch

import geoopt

from ...utils import size2shape
from ..base import Manifold, ScalingInfo
from . import math

__all__ = ["HyperbolicPolar"]

_hyperbolic_polar_doc = r"""
    Hyperbolic space in geodesic polar coordinates.

    A point is the tensor :math:`(r, u)` of shape ``(..., n + 1)``: its geodesic distance
    :math:`r \ge 0` to the origin followed by the unit direction :math:`u \in S^{n-1}`. It is
    the point :math:`\sqrt{k}\,(\cosh(r / \sqrt{k}), \sinh(r / \sqrt{k})\, u)` of
    :class:`geoopt.Lorentz`, so the curvature is :math:`-1/k`. A tangent vector is the tensor
    :math:`(v_r, v_\perp)` with :math:`v_\perp \perp u`, its components in the orthonormal polar
    frame, and the metric is the Euclidean inner product of these components.

    Distances, exponential and logarithmic maps, parallel transport, gyroaddition and the
    centroid are sums of terms of one sign in these coordinates, without the Minkowski products
    of the hyperboloid, which subtract quantities of size :math:`e^{2r/\sqrt{k}}`. The coordinates
    follow `Rethinking the Fully Hyperbolic Vision Transformer in Polar Coordinates`_.

    Parameters
    ----------
    k : float|tensor
        manifold negative curvature, the sectional curvature is :math:`-1/k`
    learnable : bool
        make ``k`` a learnable parameter

    Notes
    -----
    The origin is a coordinate singularity: every direction with :math:`r = 0` is the same
    point, and :meth:`egrad2rgrad` keeps only the radial component of a gradient there. A
    parameter stored at the origin therefore takes its first step along its stored direction.


    See Bdeir et al., "Rethinking the Fully Hyperbolic Vision Transformer in Polar Coordinates"
        https://arxiv.org/abs/2609.32899

"""


class HyperbolicPolar(Manifold):
    __doc__ = r"""{}

    Examples
    --------
    >>> import geoopt, torch
    >>> polar = geoopt.HyperbolicPolar(k=1.0)
    >>> x = polar.expmap0(torch.tensor([3.0, 4.0]))
    >>> x
    tensor([5.0000, 0.6000, 0.8000])
    >>> torch.allclose(polar.dist0(x), torch.tensor(5.0))
    True
""".format(_hyperbolic_polar_doc)

    ndim = 1
    reversible = True
    name = "HyperbolicPolar"
    __scaling__ = Manifold.__scaling__.copy()

    def __init__(self, k=1.0, learnable=False):
        super().__init__()
        k = torch.as_tensor(k)
        if not torch.is_floating_point(k):
            k = k.to(torch.get_default_dtype())
        if (k <= 0).any():
            raise ValueError("k must be positive")
        self.k = torch.nn.Parameter(k, requires_grad=learnable)

    def _check_shape(self, shape: Tuple[int], name: str) -> Tuple[bool, Optional[str]]:
        ok, reason = super()._check_shape(shape, name)
        if ok and shape[-1] < 2:
            ok = False
            reason = "'{}' on the {} requires more than {} dim".format(name, self, shape[-1])
        return ok, reason

    def _check_point_on_manifold(
        self, x: torch.Tensor, *, atol=1e-5, rtol=1e-5, dim=-1
    ) -> Tuple[bool, Optional[str]]:
        r, u = math._split(x, dim)
        norm = u.norm(dim=dim)
        if not torch.allclose(norm, torch.ones_like(norm), atol=atol, rtol=rtol):
            return False, "'x' direction norm is not equal to 1"
        if not bool((r >= -atol).all()):
            return False, "'x' radius is negative"
        return True, None

    def _check_vector_on_tangent(
        self, x: torch.Tensor, u: torch.Tensor, *, atol=1e-5, rtol=1e-5, dim=-1
    ) -> Tuple[bool, Optional[str]]:
        radial = math._dot(math._split(u, dim)[1], math._split(x, dim)[1], dim)
        ok = torch.allclose(radial, torch.zeros_like(radial), atol=atol, rtol=rtol)
        reason = None if ok else "'u' has a component along the direction of 'x'"
        return ok, reason

    def projx(self, x: torch.Tensor, *, dim=-1) -> torch.Tensor:
        return math.project(x, dim=dim)

    def proju(self, x: torch.Tensor, u: torch.Tensor, *, dim=-1) -> torch.Tensor:
        return math.project_u(x, u, dim=dim)

    def inner(
        self,
        x: torch.Tensor,
        u: torch.Tensor,
        v: torch.Tensor = None,
        *,
        keepdim=False,
        dim=-1,
    ) -> torch.Tensor:
        if v is None:
            v = u
        return math.inner(u, v, keepdim=keepdim, dim=dim)

    def norm(self, x: torch.Tensor, u: torch.Tensor, *, keepdim=False, dim=-1) -> torch.Tensor:
        return math.norm(u, keepdim=keepdim, dim=dim)

    def egrad2rgrad(self, x: torch.Tensor, u: torch.Tensor, *, dim=-1) -> torch.Tensor:
        return math.egrad2rgrad(x, u, k=self.k, dim=dim)

    def expmap(self, x: torch.Tensor, u: torch.Tensor, *, dim=-1) -> torch.Tensor:
        return math.expmap(x, u, k=self.k, dim=dim)

    @__scaling__(ScalingInfo(u=-1))
    def expmap0(self, u: torch.Tensor, *, dim=-1) -> torch.Tensor:
        return math.expmap0(u, dim=dim)

    def logmap(self, x: torch.Tensor, y: torch.Tensor, *, dim=-1) -> torch.Tensor:
        return math.logmap(x, y, k=self.k, dim=dim)

    @__scaling__(ScalingInfo(1))
    def logmap0(self, x: torch.Tensor, *, dim=-1) -> torch.Tensor:
        return math.logmap0(x, dim=dim)

    def dist(self, x: torch.Tensor, y: torch.Tensor, *, keepdim=False, dim=-1) -> torch.Tensor:
        return math.dist(x, y, k=self.k, keepdim=keepdim, dim=dim)

    @__scaling__(ScalingInfo(1))
    def dist0(self, x: torch.Tensor, *, keepdim=False, dim=-1) -> torch.Tensor:
        return math.dist0(x, keepdim=keepdim, dim=dim)

    @__scaling__(ScalingInfo(1))
    def cdist(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return math.cdist(x, y, k=self.k)

    def transp(self, x: torch.Tensor, y: torch.Tensor, v: torch.Tensor, *, dim=-1) -> torch.Tensor:
        return math.parallel_transport(x, y, v, k=self.k, dim=dim)

    def transp0(self, y: torch.Tensor, u: torch.Tensor, *, dim=-1) -> torch.Tensor:
        return math.parallel_transport0(y, u, dim=dim)

    def transp0back(self, x: torch.Tensor, u: torch.Tensor, *, dim=-1) -> torch.Tensor:
        return math.parallel_transport0back(x, u, dim=dim)

    def transp_follow_expmap(
        self, x: torch.Tensor, u: torch.Tensor, v: torch.Tensor, *, dim=-1
    ) -> torch.Tensor:
        y = self.expmap(x, u, dim=dim)
        return self.transp(x, y, v, dim=dim)

    def expmap_transp(
        self, x: torch.Tensor, u: torch.Tensor, v: torch.Tensor, *, dim=-1
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        y = self.expmap(x, u, dim=dim)
        return y, self.transp(x, y, v, dim=dim)

    def gyroadd(self, x: torch.Tensor, y: torch.Tensor, *, dim=-1) -> torch.Tensor:
        return math.gyroadd(x, y, k=self.k, dim=dim)

    def gyroinv(self, x: torch.Tensor, *, dim=-1) -> torch.Tensor:
        return math.gyroinv(x, dim=dim)

    def gyroscalar(self, t: torch.Tensor, x: torch.Tensor, *, dim=-1) -> torch.Tensor:
        return math.gyroscalar(t, x, dim=dim)

    def geodesic(
        self, t: torch.Tensor, x: torch.Tensor, y: torch.Tensor, *, dim=-1
    ) -> torch.Tensor:
        return math.geodesic(t, x, y, k=self.k, dim=dim)

    def centroid(
        self,
        x: torch.Tensor,
        weights: torch.Tensor = None,
        *,
        reducedim: Optional[List[int]] = None,
        dim=-1,
        keepdim=False,
    ) -> torch.Tensor:
        return math.centroid(
            x, weights, k=self.k, reducedim=reducedim, dim=dim, keepdim=keepdim
        )

    def frechet_mean(
        self,
        x: torch.Tensor,
        *,
        reducedim: Optional[List[int]] = None,
        dim=-1,
        keepdim=False,
        max_iter=100,
        tol=1e-6,
    ) -> torch.Tensor:
        return math.frechet_mean(
            x,
            k=self.k,
            reducedim=reducedim,
            dim=dim,
            keepdim=keepdim,
            max_iter=max_iter,
            tol=tol,
        )

    @__scaling__(ScalingInfo(2))
    def dispersion(
        self,
        x: torch.Tensor,
        mean: torch.Tensor,
        *,
        reducedim: Optional[List[int]] = None,
        dim=-1,
        keepdim=False,
    ) -> torch.Tensor:
        return math.dispersion(
            x, mean, k=self.k, reducedim=reducedim, dim=dim, keepdim=keepdim
        )

    @__scaling__(ScalingInfo(std=-1), "random")
    def random_normal(
        self, *size, mean=0, std=1, dtype=None, device=None, generator=None
    ) -> "geoopt.ManifoldTensor":
        """
        Create a point on the manifold, measure is induced by Normal distribution on the tangent space of zero.

        Parameters
        ----------
        size : shape
            the desired shape
        mean : float|tensor
            mean value for the Normal distribution
        std : float|tensor
            std value for the Normal distribution
        dtype: torch.dtype
            target dtype for sample, if not None, should match Manifold dtype
        device: torch.device
            target device for sample, if not None, should match Manifold device
        generator : torch.Generator, optional
            Random number generator on the sampling device. If None, uses the
            default generator for that device.

        Returns
        -------
        ManifoldTensor
            random points on the manifold

        Notes
        -----
        The device and dtype will match the device and dtype of the Manifold
        """
        size = size2shape(*size)
        self._assert_check_shape(size, "x")
        if device is not None and device != self.k.device:
            raise ValueError(
                "`device` does not match the manifold `device`, set the `device` argument to None"
            )
        if dtype is not None and dtype != self.k.dtype:
            raise ValueError(
                "`dtype` does not match the manifold `dtype`, set the `dtype` argument to None"
            )
        tens = (
            torch.randn(
                *size[:-1],
                size[-1] - 1,
                device=self.k.device,
                dtype=self.k.dtype,
                generator=generator,
            )
            * std
            + mean
        )
        return geoopt.ManifoldTensor(self.expmap0(tens), manifold=self)

    random = random_normal

    def origin(self, *size, dtype=None, device=None, seed=42) -> "geoopt.ManifoldTensor":
        """
        Zero point origin, stored with the first coordinate axis as its direction.

        Parameters
        ----------
        size : shape
            the desired shape
        device : torch.device
            the desired device
        dtype : torch.dtype
            the desired dtype
        seed : int
            ignored

        Returns
        -------
        ManifoldTensor
            zero point on the manifold
        """
        if dtype is None:
            dtype = self.k.dtype
        if device is None:
            device = self.k.device
        zero_point = torch.zeros(*size, dtype=dtype, device=device)
        zero_point[..., 1] = 1.0
        return geoopt.ManifoldTensor(zero_point, manifold=self)

    def extra_repr(self):
        return "k={}".format(self.k.item() if self.k.numel() == 1 else self.k)

    retr = expmap
