from typing import Optional, Protocol

import jax
import jax.numpy as jnp

from ..utils import norm


class EdgeFeature(Protocol):
    r"""Base class for all edge features."""

    def __call__(self, d: jax.Array) -> jax.Array:
        r"""Return the edge features of the given difference vector."""
        ...

    def __len__(self) -> int:
        """Return the length of the output feature vector."""
        ...


class DifferenceEdgeFeature(EdgeFeature):
    r"""Return the difference vector as the edge features.

    Args:
        log_rescale (bool): whether to rescale the features by
            :math:`\log(1 + d) / d` where :math:`d` is the length of the edge.
    """

    def __init__(self, *, log_rescale=False):
        self.log_rescale = log_rescale

    def _call_with_cache(
        self,
        d: jax.Array,
        r: Optional[jax.Array] = None,
        log1p_r: Optional[jax.Array] = None,
    ) -> jax.Array:
        if self.log_rescale:
            if r is None:
                r = norm(d, safe=True)
            if log1p_r is None:
                log1p_r = jnp.log1p(r)
            d = d * (log1p_r / r)[..., None]
        return d

    def __call__(self, d: jax.Array) -> jax.Array:
        return self._call_with_cache(d)

    def __len__(self) -> int:
        return 3


class DistancePowerEdgeFeature(EdgeFeature):
    r"""Return powers of the distance as edge features.

    Args:
        powers (list[float]): a :data:`list` of powers to apply to the edge length.
        eps (float | None): a small value to add to the denominator when the power is
            negative.
        log_rescale (bool): whether to rescale the features by
            :math:`\log(1 + d) / d` where :math:`d` is the length of the edge.
    """

    def __init__(
        self,
        *,
        powers: list[float],
        eps: Optional[float] = None,
        log_rescale: bool = False,
    ):
        if any(p < 0 for p in powers):
            assert eps is not None
        self._powers_list = [float(p) for p in powers]
        self._all_pos = all(p > 0 for p in self._powers_list)
        self._is_unit = (self._powers_list == [1.0])
        self.powers = jnp.asarray(powers)
        self.eps = eps or 0.0
        self.log_rescale = log_rescale

    def _call_with_cache(
        self,
        d: jax.Array,
        r: Optional[jax.Array] = None,
        log1p_r: Optional[jax.Array] = None,
    ) -> jax.Array:
        if r is None:
            r = norm(d, safe=True)
        if self._is_unit:
            if self.log_rescale:
                return (jnp.log1p(r) if log1p_r is None else log1p_r)[..., None]
            return r[..., None]
        if self._all_pos:
            powers = r[..., None] ** self.powers
        else:
            powers = jnp.where(
                self.powers > 0,
                r[..., None] ** self.powers,
                1 / (r[..., None] ** (-self.powers) + self.eps),
            )
        if self.log_rescale:
            if log1p_r is None:
                log1p_r = jnp.log1p(r)
            powers = powers * (log1p_r / r)[..., None]
        return powers

    def __call__(self, d: jax.Array) -> jax.Array:
        return self._call_with_cache(d)

    def __len__(self) -> int:
        return len(self.powers)


class GaussianEdgeFeature(EdgeFeature):
    r"""
    Expand the distance in a Gaussian basis.

    Args:
        n_gaussian (int): the number of gaussians to use,
            consequently the length of the feature vector
        radius (float): the radius within which to place gaussians
        offset (bool): whether to offset the position of the first
            Gaussian from zero.
    """

    def __init__(self, *, n_gaussian: int, radius: float, offset: bool):
        delta = 1 / (2 * n_gaussian) if offset else 0
        qs = jnp.linspace(delta, 1 - delta, n_gaussian)
        self.mus = radius * qs**2
        self.sigmas = (1 + radius * qs) / 7

    def _call_with_cache(
        self,
        d: jax.Array,
        r: Optional[jax.Array] = None,
        log1p_r: Optional[jax.Array] = None,
    ) -> jax.Array:
        if r is None:
            r = norm(d, safe=True)
        return jnp.exp(-((r[..., None] - self.mus) ** 2) / self.sigmas**2)

    def __call__(self, d: jax.Array) -> jax.Array:
        return self._call_with_cache(d)

    def __len__(self) -> int:
        return len(self.mus)


class CombinedEdgeFeature(EdgeFeature):
    r"""Combine multiple edge features.

    Args:
        features (list[~deepqmc.gnn.edge_features.EdgeFeature]): a list of edge feature
            objects to combine.
    """

    def __init__(self, *, features: list[EdgeFeature]):
        self.features = features
        self._n_norm_users = sum(
            1
            for f in features
            if isinstance(f, (DistancePowerEdgeFeature, GaussianEdgeFeature))
            or (isinstance(f, DifferenceEdgeFeature) and f.log_rescale)
        )
        self._n_log1p_users = sum(
            1
            for f in features
            if isinstance(f, (DifferenceEdgeFeature, DistancePowerEdgeFeature))
            and f.log_rescale
        )

    def __call__(self, d: jax.Array) -> jax.Array:
        r = norm(d, safe=True) if self._n_norm_users >= 2 else None
        log1p_r = (
            jnp.log1p(r)
            if r is not None and self._n_log1p_users >= 2
            else None
        )
        return jnp.concatenate(
            [
                f._call_with_cache(d, r=r, log1p_r=log1p_r)
                if hasattr(f, '_call_with_cache')
                else f(d)
                for f in self.features
            ],
            axis=-1,
        )

    def __len__(self) -> int:
        return sum(map(len, self.features))
