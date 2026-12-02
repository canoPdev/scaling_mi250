# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""conductivity: heat flux ``-kappa grad T`` of the mixture.

``kappa = ag kappa_g + (1 - ag) kappa_l``, with ``param.eos_g.kappa`` and ``param.eos_l.kappa``.
Inverse stable time step: ``kappa / (m Cv h^2)``, ``Cv`` the heat capacity averaged with the mass
fractions.
"""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)


@pk.function
def diffusion_flux(p: Params, q: Prim, g0: Prim, g1: Prim, g2: Prim, dim: int, F: Cons) -> None:
    eg: Eos = p.eg
    el: Eos = p.el
    F.E -= mix(q, eg.kappa, el.kappa) * g0.T


@pk.function
def inv_dt(q: Prim, p: Params, h: float, dim: int) -> float:
    eg: Eos = p.eg
    el: Eos = p.el
    kappa: float = q.ag * eg.kappa + (1.0 - q.ag) * el.kappa
    yg: float = q.mg / (q.mg + q.ml)
    Cv: float = yg * eg.Cv + (1.0 - yg) * el.Cv
    return kappa / ((q.mg + q.ml) * Cv * h * h)
