# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""any_gradient: max of mg_gradient, ml_gradient, mV_gradient, mE_gradient and ag_gradient."""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)

#: True when the indicator reads the primitive variables Qg.
NEEDS_PRIMITIVE = False


@pk.function
def indicator(Ug: pk.View3D[pk.double], Qg: pk.View3D[pk.double], iOct: int, ia: int, ib: int,
              dim: int) -> float:
    ag: float = scalar_gradient(Ug[iOct][3 + dim][ia], Ug[iOct][3 + dim][ib])
    mg: float = scalar_gradient(Ug[iOct][0][ia], Ug[iOct][0][ib])
    ml: float = scalar_gradient(Ug[iOct][1][ia], Ug[iOct][1][ib])
    mE: float = scalar_gradient(Ug[iOct][2 + dim][ia], Ug[iOct][2 + dim][ib])
    mV: float = 0.0
    for d in range(dim):
        mV = pk.fmax(mV, scalar_gradient(Ug[iOct][2 + d][ia], Ug[iOct][2 + d][ib]))
    return pk.fmax(pk.fmax(pk.fmax(mV, mE), pk.fmax(mg, ml)), ag)
