# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""underwater_explosion: bubble of high-pressure gas in water, below a layer of gas.

Above the water surface (y >= y0) the state is "up"; below it, the state is "in" inside the bubble
of centre (x_c, y_c, z_c) and "down" elsewhere. The fluid is at rest. Parameters (section
``[underwater_explosion]``, defaults in SI units):

- ``x_c``, ``y_c``, ``z_c``, ``radius``: centre and radius of the bubble;
- ``y0``: height of the water surface;
- ``rhog_<s>``, ``rhol_<s>``, ``ag_<s>``, ``Pg_<s>``, ``Pl_<s>`` for ``<s>`` = ``up``, ``down``,
  ``in``: densities of the gas and of the liquid, gas volume fraction and pressures of the gas and
  of the liquid of each state.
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

    res["rhog_up"] = get_real("underwater_explosion", "rhog_up", 1.27)
    res["rhol_up"] = get_real("underwater_explosion", "rhol_up", 1.27)
    res["ag_up"] = get_real("underwater_explosion", "ag_up", 0.995)
    res["Pg_up"] = get_real("underwater_explosion", "Pg_up", 1.0E5)
    res["Pl_up"] = get_real("underwater_explosion", "Pl_up", 1.0E5)
    res["Vx_up"] = 0.0
    res["Vy_up"] = 0.0
    res["Vz_up"] = 0.0

    res["rhog_down"] = get_real("underwater_explosion", "rhog_down", 1.0E3)
    res["rhol_down"] = get_real("underwater_explosion", "rhol_down", 1.0E3)
    res["ag_down"] = get_real("underwater_explosion", "ag_down", 0.005)
    res["Pg_down"] = get_real("underwater_explosion", "Pg_down", 1.0E5)
    res["Pl_down"] = get_real("underwater_explosion", "Pl_down", 1.0E5)
    res["Vx_down"] = 0.0
    res["Vy_down"] = 0.0
    res["Vz_down"] = 0.0

    res["rhog_in"] = get_real("underwater_explosion", "rhog_in", 1.27E3)
    res["rhol_in"] = get_real("underwater_explosion", "rhol_in", 1.27E3)
    res["ag_in"] = get_real("underwater_explosion", "ag_in", 0.995)
    res["Pg_in"] = get_real("underwater_explosion", "Pg_in", 8.29E8)
    res["Pl_in"] = get_real("underwater_explosion", "Pl_in", 8.29E8)
    res["Vx_in"] = 0.0
    res["Vy_in"] = 0.0
    res["Vz_in"] = 0.0

    return res


@pk.function
def initial_state(x: float, y: float, z: float, ip: ICParameters, domain: pk.View1D[pk.double],
                  dim: int) -> Prim:
    q: Prim = zero_prim()
    if y < ip.y0:
        if dist2(x, y, z, ip.x_c, ip.y_c, ip.z_c, dim) < ip.radius * ip.radius:
            q = two_phase_state(ip.rhog_in, ip.rhol_in, ip.ag_in, ip.Pg_in, ip.Pl_in, ip.Vx_in, ip.Vy_in, ip.Vz_in, dim)
        else:
            q = two_phase_state(ip.rhog_down, ip.rhol_down, ip.ag_down, ip.Pg_down, ip.Pl_down,
                                ip.Vx_down, ip.Vy_down, ip.Vz_down, dim)
    else:
        q = two_phase_state(ip.rhog_up, ip.rhol_up, ip.ag_up, ip.Pg_up, ip.Pl_up, ip.Vx_up, ip.Vy_up, ip.Vz_up, dim)
    return q
