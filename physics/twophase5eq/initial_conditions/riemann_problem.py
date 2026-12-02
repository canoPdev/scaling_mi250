# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""riemann_problem: two uniform states separated by the plane x = x0.

Parameters (section ``[riemann_problem]``):

- ``x0``: position of the discontinuity;
- ``mg_left``, ``ml_left``, ``ag_left``, ``P_left``: partial densities of the gas and of the liquid,
  gas volume fraction and pressure for x < x0;
- ``Vx_left``, ``Vy_left``, ``Vz_left`` (3D): velocity for x < x0;
- ``mg_right``, ``ml_right``, ``ag_right``, ``P_right``, ``Vx_right``, ``Vy_right``, ``Vz_right``
  (3D): the same for x >= x0.
"""
import pykokkos as pk

from physics.common import get_real  # noqa: F401  # pylint: disable=unused-import
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """Parameters read from the input file."""
    res = {}

    res["x0"] = get_real("riemann_problem", "x0", 0.5)

    res["mg_left"] = get_real("riemann_problem", "mg_left", 1.0)
    res["ml_left"] = get_real("riemann_problem", "ml_left", 1.0)
    res["ag_left"] = get_real("riemann_problem", "ag_left", 0.5)
    res["P_left"] = get_real("riemann_problem", "P_left", 1.0)
    res["Vx_left"] = get_real("riemann_problem", "Vx_left", 0.0)
    res["Vy_left"] = get_real("riemann_problem", "Vy_left", 0.0)
    res["Vz_left"] = get_real("riemann_problem", "Vz_left", 0.0) if dim == 3 else 0.0

    res["mg_right"] = get_real("riemann_problem", "mg_right", 1.0)
    res["ml_right"] = get_real("riemann_problem", "ml_right", 1.0)
    res["ag_right"] = get_real("riemann_problem", "ag_right", 0.5)
    res["P_right"] = get_real("riemann_problem", "P_right", 1.0)
    res["Vx_right"] = get_real("riemann_problem", "Vx_right", 0.0)
    res["Vy_right"] = get_real("riemann_problem", "Vy_right", 0.0)
    res["Vz_right"] = get_real("riemann_problem", "Vz_right", 0.0) if dim == 3 else 0.0

    return res


@pk.function
def initial_state(x: float, y: float, z: float, ip: ICParameters, domain: pk.View1D[pk.double],
                  dim: int) -> Prim:
    q: Prim = Prim(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    if x >= ip.x0:
        q = rest_state(ip.mg_right, ip.ml_right, ip.ag_right, ip.P_right)
        q.vx = ip.Vx_right
        q.vy = ip.Vy_right
        if dim == 3:
            q.vz = ip.Vz_right
    else:
        q = rest_state(ip.mg_left, ip.ml_left, ip.ag_left, ip.P_left)
        q.vx = ip.Vx_left
        q.vy = ip.Vy_left
        if dim == 3:
            q.vz = ip.Vz_left
    return q
