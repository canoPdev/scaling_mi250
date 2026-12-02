# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""poiseuille: no-slip walls, imposed pressure P0 + gradP x at the inlet and the outlet (x faces).

On the faces normal to y and z, the ghost cells mirror the inside cells with every velocity reversed
(no-slip wall, wall kind 2). On the x faces, the ghost cells take the state of the adjacent inside
cell with the pressure of both phases P0 + gradP x at their centre (imposed pressure, wall kind 5).
Parameters (section ``[poiseuille]``):

- ``P0``: pressure at x = 0;
- ``gradP``: pressure gradient along x.
"""
import pykokkos as pk

from physics.common import get_real  # noqa: F401  # pylint: disable=unused-import
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """Parameters read from the input file."""
    res = {}

    res["P0"] = get_real("poiseuille", "P0", 0.0240096)
    res["gradP"] = get_real("poiseuille", "gradP", -8E-6)

    return res


@pk.function
def ghost_state(face: int, xout: float, xa: float, ya: float, za: float, h: float, uadj: Cons, umirror: Cons,
                bp: BCParameters, p: Params, dim: int) -> Cons:
    u: Cons = umirror
    if face >= 2:
        reverse_momenta(u, -1, dim)
    else:
        q2: Prim = cons_to_prim(uadj, p, dim)
        P: float = bp.P0 + bp.gradP * xout
        q2.Pg = P
        q2.Pl = P
        u = prim_to_cons(q2, p, dim)
    return u


@pk.function
def wall_kind(face: int, x: float, y: float, z: float, h: float, bp: BCParameters, dim: int) -> int:
    kind: int = 2
    if face < 2:
        kind = 5
    return kind
