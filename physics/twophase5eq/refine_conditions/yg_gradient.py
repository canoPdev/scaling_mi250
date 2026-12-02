# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""yg_gradient: relative jump of the gas mass fraction yg = mg / (mg + ml)."""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)

#: True when the indicator reads the primitive variables Qg.
NEEDS_PRIMITIVE = True


@pk.function
def indicator(Ug: pk.View3D[pk.double], Qg: pk.View3D[pk.double], iOct: int, ia: int, ib: int,
              dim: int) -> float:
    ya: float = Ug[iOct][0][ia] / (Ug[iOct][0][ia] + Ug[iOct][1][ia])
    yb: float = Ug[iOct][0][ib] / (Ug[iOct][0][ib] + Ug[iOct][1][ib])
    return pk.fmax(0.0, scalar_gradient(ya, yb))
