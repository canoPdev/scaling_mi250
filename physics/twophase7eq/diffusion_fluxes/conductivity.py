# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""conductivity: heat flux ``-a_k kappa_k grad T_k`` of each phase k.

With ``param.eos_g.kappa`` and ``param.eos_l.kappa``, ``a_g = ag`` and ``a_l = 1 - ag``. Inverse
stable time step: the max over the phases of ``kappa_k / (rho_k Cv_k h^2)``.
"""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)


@pk.function
def diffusion_flux(p: Params, q: Prim, g0: Prim, g1: Prim, g2: Prim, dim: int, F: Cons) -> None:
    eg: Eos = p.eg
    el: Eos = p.el
    F.Eg -= q.ag * eg.kappa * g0.Tg
    F.El -= (1.0 - q.ag) * el.kappa * g0.Tl


@pk.function
def inv_dt(q: Prim, p: Params, h: float, dim: int) -> float:
    eg: Eos = p.eg
    el: Eos = p.el
    rho_g: float = q.mg / q.ag
    rho_l: float = q.ml / (1.0 - q.ag)
    return pk.fmax(eg.kappa / (rho_g * eg.Cv * h * h), el.kappa / (rho_l * el.Cv * h * h))
