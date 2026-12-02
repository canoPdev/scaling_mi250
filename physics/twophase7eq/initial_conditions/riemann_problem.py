# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""riemann_problem: two uniform states separated by the plane x = x0.

On each side the two phases have the same density, pressure and velocity. Parameters (section
``[riemann_problem]``):

- ``x0``: position of the discontinuity;
- ``m_left``, ``P_left``: density and pressure of each phase for x < x0;
- ``ag_left``: gas volume fraction for x < x0;
- ``Vx_left``, ``Vy_left``, ``Vz_left``: velocity for x < x0;
- ``m_right``, ``P_right``, ``ag_right``, ``Vx_right``, ``Vy_right``, ``Vz_right``: the same for x
  >= x0.
"""
import pykokkos as pk

from physics.common import get_real  # noqa: F401  # pylint: disable=unused-import
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """Parameters read from the input file."""
    res = {}

    res["x0"] = get_real("riemann_problem", "x0", 0.5)

    m_left = get_real("riemann_problem", "m_left", 1.0)
    P_left = get_real("riemann_problem", "P_left", 1.0)
    res["rhog_left"] = m_left
    res["rhol_left"] = m_left
    res["ag_left"] = get_real("riemann_problem", "ag_left", 0.5)
    res["Pg_left"] = P_left
    res["Pl_left"] = P_left
    res["Vx_left"] = get_real("riemann_problem", "Vx_left", 0.0)
    res["Vy_left"] = get_real("riemann_problem", "Vy_left", 0.0)
    res["Vz_left"] = get_real("riemann_problem", "Vz_left", 0.0)

    m_right = get_real("riemann_problem", "m_right", 1.0)
    P_right = get_real("riemann_problem", "P_right", 1.0)
    res["rhog_right"] = m_right
    res["rhol_right"] = m_right
    res["ag_right"] = get_real("riemann_problem", "ag_right", 0.5)
    res["Pg_right"] = P_right
    res["Pl_right"] = P_right
    res["Vx_right"] = get_real("riemann_problem", "Vx_right", 0.0)
    res["Vy_right"] = get_real("riemann_problem", "Vy_right", 0.0)
    res["Vz_right"] = get_real("riemann_problem", "Vz_right", 0.0)

    return res


@pk.function
def initial_state(x: float, y: float, z: float, ip: ICParameters, domain: pk.View1D[pk.double],
                  dim: int) -> Prim:
    q: Prim = zero_prim()
    if x >= ip.x0:
        q = two_phase_state(ip.rhog_right, ip.rhol_right, ip.ag_right, ip.Pg_right, ip.Pl_right,
                            ip.Vx_right, ip.Vy_right, ip.Vz_right, dim)
    else:
        q = two_phase_state(ip.rhog_left, ip.rhol_left, ip.ag_left, ip.Pg_left, ip.Pl_left,
                            ip.Vx_left, ip.Vy_left, ip.Vz_left, dim)
    return q
