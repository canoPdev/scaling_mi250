# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""m_gradient: relative jump of the mixture density mg + ml."""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)

#: True when the indicator reads the primitive variables Qg.
NEEDS_PRIMITIVE = False


@pk.function
def indicator(Ug: pk.View3D[pk.double], Qg: pk.View3D[pk.double], iOct: int, ia: int, ib: int,
              dim: int) -> float:
    IML: int = 2 + dim
    m: float = scalar_gradient(Ug[iOct][0][ia] + Ug[iOct][IML][ia], Ug[iOct][0][ib] + Ug[iOct][IML][ib])
    return m
