# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Pl_gradient: relative jump of the pressure of the liquid Pl."""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)

#: True when the indicator reads the primitive variables Qg.
NEEDS_PRIMITIVE = True


@pk.function
def indicator(Ug: pk.View3D[pk.double], Qg: pk.View3D[pk.double], iOct: int, ia: int, ib: int,
              dim: int) -> float:
    eps: float = 0.0
    for k in range(1):
        eps = pk.fmax(eps, scalar_gradient(Qg[iOct][4 + 2 * dim + k][ia], Qg[iOct][4 + 2 * dim + k][ib]))
    return eps
