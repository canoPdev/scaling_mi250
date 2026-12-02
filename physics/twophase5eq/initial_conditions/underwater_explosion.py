# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""underwater_explosion: bubble of high-pressure gas in water, below a layer of gas.

Above the water surface (y >= y0) the state is "up"; below it, the state is "in" inside the bubble
of centre (x_c, y_c, z_c) and "down" elsewhere. The fluid is at rest. Parameters (section
``[underwater_explosion]``, defaults in SI units):

- ``x_c``, ``y_c``, ``z_c``, ``radius``: centre and radius of the bubble;
- ``y0``: height of the water surface;
- ``mg_<s>``, ``ml_<s>``, ``ag_<s>``, ``P_<s>`` for ``<s>`` = ``up``, ``down``, ``in``: partial
  densities of the gas and of the liquid, gas volume fraction and pressure of each state.
"""
import pykokkos as pk

from physics.common import get_real  # noqa: F401  # pylint: disable=unused-import
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """Parameters read from the input file."""
    res = {}

    res["x_c"] = get_real("underwater_explosion", "x_c", 0.5)
    res["y_c"] = get_real("underwater_explosion", "y_c", 0.375)
    res["z_c"] = get_real("underwater_explosion", "z_c", 0.5)

    res["radius"] = get_real("underwater_explosion", "radius", 0.05)
    res["y0"] = get_real("underwater_explosion", "y0", 0.5)

    res["mg_up"] = get_real("underwater_explosion", "mg_up", 1.27)
    res["ml_up"] = get_real("underwater_explosion", "ml_up", 0.0)
    res["ag_up"] = get_real("underwater_explosion", "ag_up", 1.0)
    res["P_up"] = get_real("underwater_explosion", "P_up", 1.0E5)

    res["mg_down"] = get_real("underwater_explosion", "mg_down", 0.0)
    res["ml_down"] = get_real("underwater_explosion", "ml_down", 1.0E3)
    res["ag_down"] = get_real("underwater_explosion", "ag_down", 0.0)
    res["P_down"] = get_real("underwater_explosion", "P_down", 1.0E5)

    res["mg_in"] = get_real("underwater_explosion", "mg_in", 1.27E3)
    res["ml_in"] = get_real("underwater_explosion", "ml_in", 0.0)
    res["ag_in"] = get_real("underwater_explosion", "ag_in", 1.0)
    res["P_in"] = get_real("underwater_explosion", "P_in", 8.29E8)

    return res


@pk.function
def initial_state(x: float, y: float, z: float, ip: ICParameters, domain: pk.View1D[pk.double],
                  dim: int) -> Prim:
    q: Prim = Prim(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    if y < ip.y0:
        if dist2(x, y, z, ip.x_c, ip.y_c, ip.z_c, dim) < ip.radius * ip.radius:
            q = rest_state(ip.mg_in, ip.ml_in, ip.ag_in, ip.P_in)
        else:
            q = rest_state(ip.mg_down, ip.ml_down, ip.ag_down, ip.P_down)
    else:
        q = rest_state(ip.mg_up, ip.ml_up, ip.ag_up, ip.P_up)
    return q
