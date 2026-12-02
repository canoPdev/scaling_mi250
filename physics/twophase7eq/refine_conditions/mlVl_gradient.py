# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""mlVl_gradient: relative jump of the momentum of the liquid mlVl, max over the components."""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)

#: True when the indicator reads the primitive variables Qg.
NEEDS_PRIMITIVE = False


@pk.function
def indicator(Ug: pk.View3D[pk.double], Qg: pk.View3D[pk.double], iOct: int, ia: int, ib: int,
              dim: int) -> float:
    eps: float = 0.0
    for k in range(dim):
        eps = pk.fmax(eps, scalar_gradient(Ug[iOct][3 + dim + k][ia], Ug[iOct][3 + dim + k][ib]))
    return eps
