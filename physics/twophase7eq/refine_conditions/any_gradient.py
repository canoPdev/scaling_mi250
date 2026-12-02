# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""any_gradient: max of m_gradient, mg_gradient, ml_gradient, mV_gradient, mE_gradient and ag_gradient."""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)

#: True when the indicator reads the primitive variables Qg.
NEEDS_PRIMITIVE = False


@pk.function
def indicator(Ug: pk.View3D[pk.double], Qg: pk.View3D[pk.double], iOct: int, ia: int, ib: int,
              dim: int) -> float:
    IEG: int = 1 + dim
    IML: int = 2 + dim
    IEL: int = 3 + 2 * dim
    IAG: int = 4 + 2 * dim
    ag: float = scalar_gradient(Ug[iOct][IAG][ia], Ug[iOct][IAG][ib])
    m: float = scalar_gradient(Ug[iOct][0][ia] + Ug[iOct][IML][ia], Ug[iOct][0][ib] + Ug[iOct][IML][ib])
    mg: float = scalar_gradient(Ug[iOct][0][ia], Ug[iOct][0][ib])
    ml: float = scalar_gradient(Ug[iOct][IML][ia], Ug[iOct][IML][ib])
    mE: float = scalar_gradient(Ug[iOct][IEG][ia] + Ug[iOct][IEL][ia], Ug[iOct][IEG][ib] + Ug[iOct][IEL][ib])
    mV: float = 0.0
    for d in range(dim):
        mV = pk.fmax(mV, scalar_gradient(Ug[iOct][1 + d][ia] + Ug[iOct][3 + dim + d][ia],
                                         Ug[iOct][1 + d][ib] + Ug[iOct][3 + dim + d][ib]))
    return pk.fmax(pk.fmax(pk.fmax(m, mg), pk.fmax(ml, mV)), pk.fmax(mE, ag))
