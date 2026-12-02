# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""viscosity: Newtonian viscous stress, with ``param.eosFluid.mu`` and ``param.eosFluid.eta``.

The stress is ``tau = mu (grad V + grad V^T) + eta div(V) I``, with the dynamic viscosity ``mu`` and
the second viscosity coefficient ``eta``. Inverse stable time step: ``mu / (m h^2)``.
"""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)


@pk.function
def grad_v(g0: Prim, g1: Prim, g2: Prim, dvel: int, ddir: int) -> float:
    """Return the derivative of the velocity component dvel along the direction ddir."""
    if ddir == 0:
        return vel(g0, dvel)
    if ddir == 1:
        return vel(g1, dvel)
    return vel(g2, dvel)


@pk.function
def viscous_flux(mu: float, eta: float, q: Prim, g0: Prim, g1: Prim, g2: Prim, dim: int, F: Cons) -> None:
    """Add to F the Newtonian viscous flux along x."""
    div: float = 0
    for d in range(dim):
        div += grad_v(g0, g1, g2, d, d)
    # tau_xx = 2 mu du/dx + eta div(V), tau_xd = mu (du/dd + dvd/dx)
    tau: List[float] = [0.0, 0.0, 0.0]
    tau[0] = 2. * mu * grad_v(g0, g1, g2, 0, 0) + eta * div
    for d in range(1, dim):
        tau[d] = mu * (grad_v(g0, g1, g2, 0, d) + grad_v(g0, g1, g2, d, 0))
    for d in range(dim):
        set_mom(F, d, mom(F, d) - tau[d])
        F.E -= tau[d] * vel(q, d)


@pk.function
def diffusion_flux(p: Params, q: Prim, g0: Prim, g1: Prim, g2: Prim, dim: int, F: Cons) -> None:
    eos: Eos = p.eos
    viscous_flux(eos.mu, eos.eta, q, g0, g1, g2, dim, F)


@pk.function
def inv_dt(q: Prim, p: Params, h: float, dim: int) -> float:
    eos: Eos = p.eos
    return eos.mu / (q.m * h * h)
