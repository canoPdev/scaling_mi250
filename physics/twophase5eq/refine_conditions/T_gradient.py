# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""T_gradient: relative jump of the temperature T."""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)

#: True when the indicator reads the primitive variables Qg.
NEEDS_PRIMITIVE = True


@pk.function
def indicator(Ug: pk.View3D[pk.double], Qg: pk.View3D[pk.double], iOct: int, ia: int, ib: int,
              dim: int) -> float:
    eps: float = 0.0
    for k in range(1):
        eps = pk.fmax(eps, scalar_gradient(Qg[iOct][3 + k][ia], Qg[iOct][3 + k][ib]))
    return eps
