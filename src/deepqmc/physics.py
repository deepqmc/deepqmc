from collections.abc import Callable
from typing import Optional, Protocol

import jax
import jax.numpy as jnp
import jax_dataclasses as jdc

from .types import (
    Energy,
    KeyArray,
    ParametrizedWaveFunction,
    Params,
    PhysicalConfiguration,
    WaveFunction,
)
from .utils import norm, triu_flat

__all__ = ()


class Potential(Protocol):
    r"""Protocol for :class:`~deepqmc.types.Potential` objects.

    Implements the (effective core) potential in which the electrons move. Does not
    include the electron-electron repulsion.
    """

    def local_potential(self, phys_conf: PhysicalConfiguration) -> Energy:
        r"""Compute the (local effective core) potential energy of the electrons.

        Args:
            phys_conf (:class:`deepqmc.types.PhysicalConfiguration`): electron and
                nuclear coordinates.
        """
        ...

    def nonloc_potential(
        self,
        rng: Optional[KeyArray],
        phys_conf: PhysicalConfiguration,
        wf: WaveFunction,
    ) -> Energy: ...


def pairwise_distance(coords1: jax.Array, coords2: jax.Array) -> jax.Array:
    return jnp.linalg.norm(coords1[..., :, None, :] - coords2[..., None, :, :], axis=-1)


def pairwise_diffs(coords1: jax.Array, coords2: jax.Array) -> jax.Array:
    diffs = coords1[..., :, None, :] - coords2[..., None, :, :]
    return jnp.concatenate([diffs, (diffs**2).sum(axis=-1, keepdims=True)], axis=-1)


def pairwise_self_distance(coords: jax.Array, full: bool = False) -> jax.Array:
    n = coords.shape[-2]
    i, j = jnp.triu_indices(n, k=1)
    diffs = coords[..., i, :] - coords[..., j, :]
    dists = norm(diffs, safe=True, axis=-1)
    if full:
        dists = (
            jnp.zeros((*coords.shape[:-2], n, n), dtype=dists.dtype)
            .at[..., i, j]
            .set(dists)
            .at[..., j, i]
            .set(dists)
        )
    return dists


def nuclear_energy(phys_conf: PhysicalConfiguration, ns_valence: jax.Array) -> Energy:
    n = phys_conf.R.shape[-2]
    i, j = jnp.triu_indices(n, k=1)
    diffs = phys_conf.R[..., i, :] - phys_conf.R[..., j, :]
    eps = jnp.finfo(diffs.dtype).eps
    inv_dists = jax.lax.rsqrt(eps + (diffs * diffs).sum(axis=-1))
    return ((ns_valence[i] * ns_valence[j]) * inv_dists).sum()


def electronic_potential(phys_conf: PhysicalConfiguration) -> Energy:
    n = phys_conf.r.shape[-2]
    i, j = jnp.triu_indices(n, k=1)
    diffs = phys_conf.r[..., i, :] - phys_conf.r[..., j, :]
    eps = jnp.finfo(diffs.dtype).eps
    return jax.lax.rsqrt(eps + (diffs * diffs).sum(axis=-1)).sum(axis=-1)


class NuclearCoulombPotential(Potential):
    """Class for the classical Coulomb potential."""

    def __init__(self, charges: jax.Array):
        self.charges = charges
        self.ns_valence = charges

    def local_potential(self, phys_conf: PhysicalConfiguration) -> Energy:
        diffs = phys_conf.r[..., :, None, :] - phys_conf.R[..., None, :, :]
        return -(self.charges * jax.lax.rsqrt((diffs * diffs).sum(axis=-1))).sum(
            axis=(-1, -2)
        )

    def nonloc_potential(
        self,
        rng: Optional[KeyArray],
        phys_conf: PhysicalConfiguration,
        wf: WaveFunction,
    ) -> Energy:
        return jnp.array(0.0)


def laplacian(
    f: Callable[[jax.Array], jax.Array],
) -> Callable[[jax.Array], tuple[jax.Array, jax.Array]]:
    def lap(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        n_coord = len(x)
        grad_f = jax.grad(f)
        df, grad_f_jvp = jax.linearize(grad_f, x)
        eye = jnp.eye(n_coord)
        if n_coord >= 10:
            d2f_sum = jnp.trace(jax.vmap(grad_f_jvp)(eye))
        else:
            d2f = lambda i, val: val + grad_f_jvp(eye[i])[i]
            d2f_sum = jax.lax.fori_loop(0, n_coord, d2f, 0.0)
        return d2f_sum, df

    return lap


def evaluate_spin(
    hamil, wf: ParametrizedWaveFunction
) -> Callable[[Params, PhysicalConfiguration], jax.Array]:
    """Returns a function to evaluate the spin expectation value (s^2)."""
    nspins = (hamil.n_up, hamil.n_down)

    def evaluate_spin_(params: Params, phys_conf: PhysicalConfiguration) -> jax.Array:
        na, nb = sorted(nspins, reverse=True)
        s2 = (na - nb) / 2 * ((na - nb) / 2 + 1) + nb

        psi = wf(params, phys_conf)
        r_up, r_down = jnp.split(phys_conf.r, nspins[:1], axis=-2)

        def _inner(j, val):
            i, s2 = val
            r_perm = jnp.concatenate(
                (r_up.at[i].set(r_down[j]), r_down.at[j].set(r_up[i]))
            )
            psi_perm = wf(params, jdc.replace(phys_conf, r=r_perm))
            s2 -= psi.sign * psi_perm.sign * jnp.exp(psi_perm.log - psi.log)
            return i, s2

        def _outer(i, s2):
            return jax.lax.fori_loop(0, nspins[1], _inner, (i, s2))[1]

        s2 = jax.lax.fori_loop(0, nspins[0], _outer, s2)
        return s2

    return evaluate_spin_


def coulomb_force(
    r1: jax.Array,
    r2: jax.Array,
    c1: jax.Array,
    c2: jax.Array,
    remove_self_int: bool = False,
) -> jax.Array:
    dists = r1[:, None] - r2[None]
    r2_sq = (dists * dists).sum(axis=-1, keepdims=True)
    if remove_self_int:
        idx = jnp.arange(len(r1))
        inv_r = jax.lax.rsqrt(r2_sq.at[idx, idx].set(1.0))
        inv_r3 = (inv_r * inv_r * inv_r).at[idx, idx].set(0.0)
    else:
        inv_r = jax.lax.rsqrt(r2_sq)
        inv_r3 = inv_r * inv_r * inv_r
    force = (c1[:, None] * c2[None])[..., None] * dists * inv_r3
    return force.sum(-2)
