# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""any_gradient: max of the criteria m_gradient, mE_gradient and mV_gradient."""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)

#: True when the indicator reads the primitive variables Qg.
NEEDS_PRIMITIVE = False


@pk.function
def indicator(Ug: pk.View3D[pk.double], Qg: pk.View3D[pk.double], iOct: int, ia: int, ib: int,
              dim: int) -> float:
    mV: float = 0.0
    for d in range(dim):
        mV = pk.fmax(mV, scalar_gradient(Ug[iOct][2 + d][ia], Ug[iOct][2 + d][ib]))
    m: float = scalar_gradient(Ug[iOct][0][ia], Ug[iOct][0][ib])
    mE: float = scalar_gradient(Ug[iOct][1][ia], Ug[iOct][1][ib])
    return pk.fmax(pk.fmax(mV, mE), m)
