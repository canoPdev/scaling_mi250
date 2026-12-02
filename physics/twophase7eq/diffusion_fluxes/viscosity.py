# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""viscosity: Newtonian viscous stress of each phase, weighted by its volume fraction.

The stress of the phase k is ``tau_k = mu_k (grad V_k + grad V_k^T) + eta_k div(V_k) I``, with
``param.eos_g.mu``, ``param.eos_g.eta``, ``param.eos_l.mu``, ``param.eos_l.eta``. Inverse stable
time step: the max over the phases of ``mu_k / (rho_k h^2)``.
"""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)


@pk.function
def grad_v(g0: Prim, g1: Prim, g2: Prim, k: int, dvel: int, ddir: int) -> float:
    """Return the derivative of the velocity component dvel of the phase k along the direction ddir."""
    if ddir == 0:
        return vel(g0, k, dvel)
    if ddir == 1:
        return vel(g1, k, dvel)
    return vel(g2, k, dvel)


@pk.function
def viscous_flux(mu: float, eta: float, q: Prim, g0: Prim, g1: Prim, g2: Prim, k: int, a: float, dim: int,
                 F: Cons) -> None:
    """Add to F the Newtonian viscous flux along x of the phase k, weighted by a."""
    div: float = 0
    for d in range(dim):
        div += grad_v(g0, g1, g2, k, d, d)
    tau: List[float] = [0.0, 0.0, 0.0]
    tau[0] = 2. * mu * grad_v(g0, g1, g2, k, 0, 0) + eta * div
    for d in range(1, dim):
        tau[d] = mu * (grad_v(g0, g1, g2, k, 0, d) + grad_v(g0, g1, g2, k, d, 0))
    for d in range(dim):
        set_mom(F, k, d, mom(F, k, d) - a * tau[d])
        if k == 0:
            F.Eg -= a * tau[d] * vel(q, k, d)
        else:
            F.El -= a * tau[d] * vel(q, k, d)


@pk.function
def diffusion_flux(p: Params, q: Prim, g0: Prim, g1: Prim, g2: Prim, dim: int, F: Cons) -> None:
    eg: Eos = p.eg
    el: Eos = p.el
    viscous_flux(eg.mu, eg.eta, q, g0, g1, g2, 0, q.ag, dim, F)
    viscous_flux(el.mu, el.eta, q, g0, g1, g2, 1, 1.0 - q.ag, dim, F)


@pk.function
def inv_dt(q: Prim, p: Params, h: float, dim: int) -> float:
    eg: Eos = p.eg
    el: Eos = p.el
    rho_g2: float = q.mg / q.ag
    rho_l2: float = q.ml / (1.0 - q.ag)
    return pk.fmax(eg.mu / (rho_g2 * h * h), el.mu / (rho_l2 * h * h))
