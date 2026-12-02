# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""rayleigh_taylor: heavy fluid above a light fluid in hydrostatic equilibrium, interface perturbed.

The interface is the plane x = x0 and the gravity is along x: the light fluid (m_down) is below the
interface, the heavy fluid (m_up) above. The pressure is hydrostatic, ``P0 + m gravity_x (x - x0)``,
and the perturbation is a velocity along x::

    V_x = amplitude cos(2 pi mode y / L_y) cos(2 pi mode z / L_z) exp(-(x - x0)^2 / (2 width^2))

with ``L_y``, ``L_z`` the lengths of the domain (the z factor is 1 in 2D). The fluids are half gas,
half liquid (``half_mixture``), the two phases at the same velocity. Parameters (section
``[rayleigh_taylor]``):

- ``m_down``, ``m_up``: densities below and above the interface;
- ``x0``: position of the interface;
- ``P0``: pressure at the interface;
- ``amplitude``, ``perturb_mode``, ``perturb_width``: amplitude, mode and width of the perturbation;
- ``param.gravity_x``: the gravity of the model, read here for the hydrostatic pressure;
- ``randomEnabled``: 1 (random perturbation) is not available;
- ``rand_seed``: read but not used.
"""
import math

import pykokkos as pk

from physics.common import get_int, get_real  # noqa: F401  # pylint: disable=unused-import
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """Parameters read from the input file."""
    res = {}

    if get_int("rayleigh_taylor", "randomEnabled", 0):
        raise ValueError("rayleigh_taylor.randomEnabled = 1 is not available with pykokkos")
    get_int("rayleigh_taylor", "rand_seed", 12)

    res["m_down"] = get_real("rayleigh_taylor", "m_down", 1.0)
    res["m_up"] = get_real("rayleigh_taylor", "m_up", 2.0)

    res["gravity_x"] = get_real("param", "gravity_x", -0.1)

    res["x0"] = get_real("rayleigh_taylor", "x0", 1.5)
    res["P0"] = get_real("rayleigh_taylor", "P0", 1.0)
    res["amplitude"] = get_real("rayleigh_taylor", "amplitude", 0.01)
    res["mode"] = float(get_int("rayleigh_taylor", "perturb_mode", 1))
    res["width"] = get_real("rayleigh_taylor", "perturb_width", 0.05)

    return res


@pk.function
def initial_state(x: float, y: float, z: float, ip: ICParameters, domain: pk.View1D[pk.double],
                  dim: int) -> Prim:
    q: Prim = zero_prim()
    m: float = ip.m_up
    if x < ip.x0:
        m = ip.m_down
    q = half_mixture(m, ip.P0 + m * ip.gravity_x * (x - ip.x0))
    zz: float = 0.0
    if dim == 3:
        zz = z
    v: float = (ip.amplitude * pk.cos(ip.mode * 2 * math.pi * y / domain[4])
                * pk.cos(ip.mode * 2 * math.pi * zz / domain[5])
                * pk.exp(-(x - ip.x0) * (x - ip.x0) / 2 / ip.width / ip.width))
    q.vgx = v
    q.vlx = v
    return q
