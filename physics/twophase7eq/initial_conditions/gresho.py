# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""gresho: Gresho vortex of uniform density.

Azimuthal velocity ``5 r`` for ``r < 0.2``, ``2 - 5 r`` for ``0.2 <= r < 0.4`` and 0 beyond, ``r``
the distance to the axis of the vortex, with the pressure that balances it on top of the background
pressure ``P0 = m / mach^2``. The fluid is half gas, half liquid (``half_mixture``), the two phases
at the same velocity. Parameters (section ``[gresho]``):

- ``x_c``, ``y_c``: centre of the vortex (axis along z);
- ``m``: density;
- ``mach``: Mach number, which sets the background pressure.
"""
import pykokkos as pk

from physics.common import get_real  # noqa: F401  # pylint: disable=unused-import
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """Parameters read from the input file."""
    res = {}

    res["x_c"] = get_real("gresho", "x_c", 0.5)
    res["y_c"] = get_real("gresho", "y_c", 0.5)

    res["m"] = get_real("gresho", "m", 1.0)
    res["mach"] = get_real("gresho", "mach", 0.01)

    return res


@pk.function
def gresho_utheta(r: float) -> float:
    """Return the azimuthal velocity of the Gresho vortex at the distance r."""
    if r < 0.2:
        return 5. * r
    if r < 0.4:
        return 2. - 5. * r
    return 0.


@pk.function
def gresho_pressure(r: float, P0: float) -> float:
    """Return the pressure of the Gresho vortex at the distance r, for the background pressure P0."""
    if r < 0.2:
        return P0 + 5. * 5. * r * r / 2.
    if r < 0.4:
        return P0 + 5. * 5. * r * r / 2. + 4. * (1. - 5. * r + pk.log(5. * r))
    return P0 - 2. + pk.log(4. * 4.)


@pk.function
def initial_state(x: float, y: float, z: float, ip: ICParameters, domain: pk.View1D[pk.double],
                  dim: int) -> Prim:
    q: Prim = zero_prim()
    dxv: float = x - ip.x_c
    dyv: float = y - ip.y_c
    r: float = pk.sqrt(dxv * dxv + dyv * dyv)
    theta: float = pk.atan2(dyv, dxv)
    utheta: float = gresho_utheta(r)
    q = half_mixture(ip.m, gresho_pressure(r, ip.m / (ip.mach * ip.mach)))
    q.vgx = -utheta * pk.sin(theta)
    q.vlx = q.vgx
    q.vgy = utheta * pk.cos(theta)
    q.vly = q.vgy
    return q
