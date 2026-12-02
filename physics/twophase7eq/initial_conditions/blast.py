# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""blast: sphere of state (m_in, P_in) in a fluid (m_out, P_out), at rest.

Both states are half gas, half liquid at a common pressure (``half_mixture`` of ``model.py``: ag =
0.5, mg = ml = m / 2, Pg = Pl = P). Parameters (section ``[blast]``):

- ``x_c``, ``y_c``, ``z_c``: centre of the sphere;
- ``radius``: radius of the sphere;
- ``m_in``, ``P_in``: mixture density and pressure inside the sphere;
- ``m_out``, ``P_out``: mixture density and pressure outside.
"""
import pykokkos as pk

from physics.common import get_real  # noqa: F401  # pylint: disable=unused-import
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """Parameters read from the input file."""
    res = {}

    res["x_c"] = get_real("blast", "x_c", 0.5)
    res["y_c"] = get_real("blast", "y_c", 0.5)
    res["z_c"] = get_real("blast", "z_c", 0.5)

    res["radius"] = get_real("blast", "radius", 0.25)

    res["m_in"] = get_real("blast", "m_in", 1.0)
    res["m_out"] = get_real("blast", "m_out", 1.0)

    res["P_in"] = get_real("blast", "P_in", 10.0)
    res["P_out"] = get_real("blast", "P_out", 0.1)

    return res


@pk.function
def initial_state(x: float, y: float, z: float, ip: ICParameters, domain: pk.View1D[pk.double],
                  dim: int) -> Prim:
    q: Prim = zero_prim()
    if dist2(x, y, z, ip.x_c, ip.y_c, ip.z_c, dim) < ip.radius * ip.radius:
        q = half_mixture(ip.m_in, ip.P_in)
    else:
        q = half_mixture(ip.m_out, ip.P_out)
    return q
