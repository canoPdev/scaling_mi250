# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""jet: inlet of a jet in a disc of one face of the domain, reflective walls elsewhere.

The cells of the inlet (``in_jet``) take the inlet state (imposed state, wall kind 4); the rest of
the faces are reflective walls (wall kind 1). Parameters (section ``[jet]``, defaults in SI units):

- ``face``: face of the inlet (0 xmin, 1 xmax, 2 ymin, 3 ymax, 4 zmin, 5 zmax);
- ``x_c``, ``y_c``, ``z_c``: centre of the inlet;
- ``radius``: radius of the inlet;
- ``rhog_in``, ``rhol_in``: densities of the gas and of the liquid of the inlet state;
- ``ag_in``: gas volume fraction of the inlet state;
- ``Pg_in``, ``Pl_in``: pressures of the gas and of the liquid of the inlet state;
- ``Vx_in``, ``Vy_in``, ``Vz_in``: velocity of both phases of the inlet state.
"""
import pykokkos as pk

from physics.common import get_int, get_real  # noqa: F401  # pylint: disable=unused-import
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """Parameters read from the input file."""
    res = {}

    res["face"] = get_int("jet", "face", 0)

    res["x_c"] = get_real("jet", "x_c", 0.0)
    res["y_c"] = get_real("jet", "y_c", 0.5)
    res["z_c"] = get_real("jet", "z_c", 0.5)

    res["radius"] = get_real("jet", "radius", 0.05)

    res["rhog_in"] = get_real("jet", "rhog_in", 170.65)
    res["rhol_in"] = get_real("jet", "rhol_in", 170.65)
    res["ag_in"] = get_real("jet", "ag_in", 0.005)
    res["Pg_in"] = get_real("jet", "Pg_in", 1.8E7)
    res["Pl_in"] = get_real("jet", "Pl_in", 1.8E7)
    res["Vx_in"] = get_real("jet", "Vx_in", 0.0)
    res["Vy_in"] = get_real("jet", "Vy_in", 0.0)
    res["Vz_in"] = get_real("jet", "Vz_in", 0.0)

    return res


@pk.function
def in_jet(x: float, y: float, z: float, h: float, bp: BCParameters, dim: int) -> int:
    """Return 1 for a cell of the inlet: within the radius of the centre, or holding the centre."""
    centre_in_cell: int = 1
    if bp.x_c < x - 0.5 * h or bp.x_c > x + 0.5 * h:
        centre_in_cell = 0
    if bp.y_c < y - 0.5 * h or bp.y_c > y + 0.5 * h:
        centre_in_cell = 0
    d2: float = 0.0
    d2 += (x - bp.x_c) * (x - bp.x_c)
    d2 += (y - bp.y_c) * (y - bp.y_c)
    if dim == 3:
        if bp.z_c < z - 0.5 * h or bp.z_c > z + 0.5 * h:
            centre_in_cell = 0
        d2 += (z - bp.z_c) * (z - bp.z_c)
    if d2 < bp.radius * bp.radius or centre_in_cell == 1:
        return 1
    return 0


@pk.function
def jet_state(bp: BCParameters, dim: int) -> Prim:
    """Return the primitive state of the inlet."""
    return two_phase_state(bp.rhog_in, bp.rhol_in, bp.ag_in, bp.Pg_in, bp.Pl_in, bp.Vx_in, bp.Vy_in, bp.Vz_in, dim)


@pk.function
def ghost_state(face: int, xout: float, xa: float, ya: float, za: float, h: float, uadj: Cons, umirror: Cons,
                bp: BCParameters, p: Params, dim: int) -> Cons:
    u: Cons = umirror
    if face == bp.face and in_jet(xa, ya, za, h, bp, dim) == 1:
        q3: Prim = jet_state(bp, dim)
        u = prim_to_cons(q3, p, dim)
    else:
        reverse_momenta(u, face // 2, dim)
    return u


@pk.function
def wall_kind(face: int, x: float, y: float, z: float, h: float, bp: BCParameters, dim: int) -> int:
    kind: int = 1
    if face == bp.face and in_jet(x, y, z, h, bp, dim) == 1:
        kind = 4
    return kind
