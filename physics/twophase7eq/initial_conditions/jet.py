# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""jet: uniform fluid at rest, into which the boundary condition jet injects the jet.

Parameters (section ``[jet]``, defaults in SI units):

- ``rhog_out``, ``rhol_out``: densities of the gas and of the liquid;
- ``ag_out``: gas volume fraction;
- ``Pg_out``, ``Pl_out``: pressures of the gas and of the liquid.
"""
import pykokkos as pk

from physics.common import get_real  # noqa: F401  # pylint: disable=unused-import
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """Parameters read from the input file."""
    res = {}

    res["rhog_out"] = get_real("jet", "rhog_out", 856.2)
    res["rhol_out"] = get_real("jet", "rhol_out", 856.2)
    res["ag_out"] = get_real("jet", "ag_out", 0.995)
    res["Pg_out"] = get_real("jet", "Pg_out", 1.0E5)
    res["Pl_out"] = get_real("jet", "Pl_out", 1.0E5)
    res["Vx_out"] = 0.0
    res["Vy_out"] = 0.0
    res["Vz_out"] = 0.0

    return res


@pk.function
def initial_state(x: float, y: float, z: float, ip: ICParameters, domain: pk.View1D[pk.double],
                  dim: int) -> Prim:
    q: Prim = zero_prim()
    q = two_phase_state(ip.rhog_out, ip.rhol_out, ip.ag_out, ip.Pg_out, ip.Pl_out, ip.Vx_out, ip.Vy_out, ip.Vz_out, dim)
    return q
