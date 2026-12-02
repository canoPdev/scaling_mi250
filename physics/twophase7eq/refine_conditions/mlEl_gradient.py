# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""mlEl_gradient: relative jump of the total energy per unit volume of the liquid mlEl."""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)

#: True when the indicator reads the primitive variables Qg.
NEEDS_PRIMITIVE = False


@pk.function
def indicator(Ug: pk.View3D[pk.double], Qg: pk.View3D[pk.double], iOct: int, ia: int, ib: int,
              dim: int) -> float:
    eps: float = 0.0
    for k in range(1):
        eps = pk.fmax(eps, scalar_gradient(Ug[iOct][3 + 2 * dim + k][ia], Ug[iOct][3 + 2 * dim + k][ib]))
    return eps
