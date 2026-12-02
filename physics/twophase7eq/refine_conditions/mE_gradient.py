# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""mE_gradient: relative jump of the total energy per unit volume mgEg + mlEl."""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)

#: True when the indicator reads the primitive variables Qg.
NEEDS_PRIMITIVE = False


@pk.function
def indicator(Ug: pk.View3D[pk.double], Qg: pk.View3D[pk.double], iOct: int, ia: int, ib: int,
              dim: int) -> float:
    IEG: int = 1 + dim
    IEL: int = 3 + 2 * dim
    mE: float = scalar_gradient(Ug[iOct][IEG][ia] + Ug[iOct][IEL][ia], Ug[iOct][IEG][ib] + Ug[iOct][IEL][ib])
    return mE
