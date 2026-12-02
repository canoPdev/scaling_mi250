# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""conductivity: heat flux ``-kappa grad T``, with the thermal conductivity ``param.eosFluid.kappa``.

Inverse stable time step: ``kappa / (m Cv h^2)``.
"""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)


@pk.function
def diffusion_flux(p: Params, q: Prim, g0: Prim, g1: Prim, g2: Prim, dim: int, F: Cons) -> None:
    eos: Eos = p.eos
    F.E -= eos.kappa * g0.T


@pk.function
def inv_dt(q: Prim, p: Params, h: float, dim: int) -> float:
    eos: Eos = p.eos
    return eos.kappa / (q.m * eos.Cv * h * h)
