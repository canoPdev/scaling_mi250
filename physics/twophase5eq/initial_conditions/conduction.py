# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""conduction: Gaussian bump of density and pressure on a uniform fluid at rest.

``m = m_out + m_c G`` and ``P = P_out + P_c G`` with ``G = exp(-r^2 / radius^2)``, ``r`` the
distance to the centre. The fluid is half gas, half liquid (``half_mixture``). Parameters (section
``[conduction]``):

- ``x_c``, ``y_c``, ``z_c``: centre of the bump;
- ``radius``: width of the bump;
- ``m_c``, ``P_c``: amplitudes of the density and of the pressure;
- ``m_out``, ``P_out``: density and pressure of the uniform fluid.
"""
import pykokkos as pk

from physics.common import get_real  # noqa: F401  # pylint: disable=unused-import
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """Parameters read from the input file."""
    res = {}

    res["x_c"] = get_real("conduction", "x_c", 0.5)
    res["y_c"] = get_real("conduction", "y_c", 0.5)
    res["z_c"] = get_real("conduction", "z_c", 0.5)

    res["radius"] = get_real("conduction", "radius", 0.1)

    res["m_c"] = get_real("conduction", "m_c", 1.0)
    res["m_out"] = get_real("conduction", "m_out", 1.0)

    res["P_c"] = get_real("conduction", "P_c", 100.0)
    res["P_out"] = get_real("conduction", "P_out", 1.0)

    return res


@pk.function
def initial_state(x: float, y: float, z: float, ip: ICParameters, domain: pk.View1D[pk.double],
                  dim: int) -> Prim:
    q: Prim = Prim(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    g: float = pk.exp(-dist2(x, y, z, ip.x_c, ip.y_c, ip.z_c, dim) / (ip.radius * ip.radius))
    q = half_mixture(ip.m_out + ip.m_c * g, ip.P_out + ip.P_c * g)
    return q
