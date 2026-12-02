# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""jet: uniform fluid at rest, into which the boundary condition jet injects the jet.

Parameters (section ``[jet]``, defaults in SI units):

- ``mg_out``, ``ml_out``: partial densities of the gas and of the liquid;
- ``ag_out``: gas volume fraction;
- ``P_out``: pressure.
"""
import pykokkos as pk

from physics.common import get_real  # noqa: F401  # pylint: disable=unused-import
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """Parameters read from the input file."""
    res = {}

    res["mg_out"] = get_real("jet", "mg_out", 856.2)
    res["ml_out"] = get_real("jet", "ml_out", 0.0)
    res["ag_out"] = get_real("jet", "ag_out", 1.0)
    res["P_out"] = get_real("jet", "P_out", 1.0E5)

    return res


@pk.function
def initial_state(x: float, y: float, z: float, ip: ICParameters, domain: pk.View1D[pk.double],
                  dim: int) -> Prim:
    q: Prim = Prim(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    q = rest_state(ip.mg_out, ip.ml_out, ip.ag_out, ip.P_out)
    return q
