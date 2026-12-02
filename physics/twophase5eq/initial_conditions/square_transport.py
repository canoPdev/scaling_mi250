# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""square_transport: square of gas in liquid, transported at a uniform velocity.

Inside the box xmin <= x < xmax, ymin <= y < ymax (and zmin <= z < zmax in 3D) the fluid is pure gas
of density m_in (ag = 1), outside it is pure liquid of density m_out (ag = 0), at the uniform
pressure P and velocity (Vx, Vy, Vz). Parameters (section ``[square_transport]``):

- ``xmin``, ``xmax``, ``ymin``, ``ymax``, ``zmin``, ``zmax``: bounds of the box;
- ``m_in``, ``m_out``: densities of the gas and of the liquid;
- ``P``: pressure;
- ``Vx``, ``Vy``, ``Vz``: velocity.
"""
import pykokkos as pk

from physics.common import get_real  # noqa: F401  # pylint: disable=unused-import
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """Parameters read from the input file."""
    res = {}

    res["xmin"] = get_real("square_transport", "xmin", 0.2)
    res["ymin"] = get_real("square_transport", "ymin", 0.2)
    res["zmin"] = get_real("square_transport", "zmin", 0.2)
    res["xmax"] = get_real("square_transport", "xmax", 0.5)
    res["ymax"] = get_real("square_transport", "ymax", 0.5)
    res["zmax"] = get_real("square_transport", "zmax", 0.5)

    res["m_in"] = get_real("square_transport", "m_in", 2.0)
    res["m_out"] = get_real("square_transport", "m_out", 1.0)
    res["P"] = get_real("square_transport", "P", 10.0)
    res["Vx"] = get_real("square_transport", "Vx", 0.5)
    res["Vy"] = get_real("square_transport", "Vy", 0.25)
    res["Vz"] = get_real("square_transport", "Vz", 0.0)

    return res


@pk.function
def initial_state(x: float, y: float, z: float, ip: ICParameters, domain: pk.View1D[pk.double],
                  dim: int) -> Prim:
    q: Prim = Prim(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    inside: int = 1
    if x < ip.xmin or x >= ip.xmax:
        inside = 0
    if y < ip.ymin or y >= ip.ymax:
        inside = 0
    if dim == 3:
        if z < ip.zmin or z >= ip.zmax:
            inside = 0
    if inside == 1:
        q = Prim(ip.m_in, 0.0, ip.P, 0.0, 1.0, 0.0, 0.0, 0.0)
    else:
        q = Prim(0.0, ip.m_out, ip.P, 0.0, 0.0, 0.0, 0.0, 0.0)
    q.vx = ip.Vx
    q.vy = ip.Vy
    if dim == 3:
        q.vz = ip.Vz
    return q
