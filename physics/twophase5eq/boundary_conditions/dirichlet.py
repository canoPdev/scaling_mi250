# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""dirichlet: imposed state on each face of the domain.

The ghost cells hold the imposed state of their face, which is also the face state of the hyperbolic
flux (wall kind 4). Parameters (section ``[dirichlet]``), for each face f from 0 to 5 (0 xmin,
1 xmax, 2 ymin, 3 ymax, 4 zmin, 5 zmax):

- ``face<f>.mg``, ``face<f>.ml``: partial densities of the gas and of the liquid;
- ``face<f>.ag``: gas volume fraction;
- ``face<f>.P``: pressure;
- ``face<f>.Vx``, ``face<f>.Vy``, ``face<f>.Vz`` (3D): velocity.
"""
import pykokkos as pk

from physics.common import get_real  # noqa: F401  # pylint: disable=unused-import
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """Parameters read from the input file."""
    res = {}

    res["face0_mg"] = get_real("dirichlet", "face0.mg", 1.0)
    res["face0_ml"] = get_real("dirichlet", "face0.ml", 0.0)
    res["face0_ag"] = get_real("dirichlet", "face0.ag", 0.0)
    res["face0_P"] = get_real("dirichlet", "face0.P", 1.0)
    res["face0_Vx"] = get_real("dirichlet", "face0.Vx", 0.0)
    res["face0_Vy"] = get_real("dirichlet", "face0.Vy", 0.0)
    res["face0_Vz"] = get_real("dirichlet", "face0.Vz", 0.0) if dim == 3 else 0.0

    res["face1_mg"] = get_real("dirichlet", "face1.mg", 1.0)
    res["face1_ml"] = get_real("dirichlet", "face1.ml", 0.0)
    res["face1_ag"] = get_real("dirichlet", "face1.ag", 0.0)
    res["face1_P"] = get_real("dirichlet", "face1.P", 1.0)
    res["face1_Vx"] = get_real("dirichlet", "face1.Vx", 0.0)
    res["face1_Vy"] = get_real("dirichlet", "face1.Vy", 0.0)
    res["face1_Vz"] = get_real("dirichlet", "face1.Vz", 0.0) if dim == 3 else 0.0

    res["face2_mg"] = get_real("dirichlet", "face2.mg", 1.0)
    res["face2_ml"] = get_real("dirichlet", "face2.ml", 0.0)
    res["face2_ag"] = get_real("dirichlet", "face2.ag", 0.0)
    res["face2_P"] = get_real("dirichlet", "face2.P", 1.0)
    res["face2_Vx"] = get_real("dirichlet", "face2.Vx", 0.0)
    res["face2_Vy"] = get_real("dirichlet", "face2.Vy", 0.0)
    res["face2_Vz"] = get_real("dirichlet", "face2.Vz", 0.0) if dim == 3 else 0.0

    res["face3_mg"] = get_real("dirichlet", "face3.mg", 1.0)
    res["face3_ml"] = get_real("dirichlet", "face3.ml", 0.0)
    res["face3_ag"] = get_real("dirichlet", "face3.ag", 0.0)
    res["face3_P"] = get_real("dirichlet", "face3.P", 1.0)
    res["face3_Vx"] = get_real("dirichlet", "face3.Vx", 0.0)
    res["face3_Vy"] = get_real("dirichlet", "face3.Vy", 0.0)
    res["face3_Vz"] = get_real("dirichlet", "face3.Vz", 0.0) if dim == 3 else 0.0

    res["face4_mg"] = get_real("dirichlet", "face4.mg", 1.0)
    res["face4_ml"] = get_real("dirichlet", "face4.ml", 0.0)
    res["face4_ag"] = get_real("dirichlet", "face4.ag", 0.0)
    res["face4_P"] = get_real("dirichlet", "face4.P", 1.0)
    res["face4_Vx"] = get_real("dirichlet", "face4.Vx", 0.0)
    res["face4_Vy"] = get_real("dirichlet", "face4.Vy", 0.0)
    res["face4_Vz"] = get_real("dirichlet", "face4.Vz", 0.0) if dim == 3 else 0.0

    res["face5_mg"] = get_real("dirichlet", "face5.mg", 1.0)
    res["face5_ml"] = get_real("dirichlet", "face5.ml", 0.0)
    res["face5_ag"] = get_real("dirichlet", "face5.ag", 0.0)
    res["face5_P"] = get_real("dirichlet", "face5.P", 1.0)
    res["face5_Vx"] = get_real("dirichlet", "face5.Vx", 0.0)
    res["face5_Vy"] = get_real("dirichlet", "face5.Vy", 0.0)
    res["face5_Vz"] = get_real("dirichlet", "face5.Vz", 0.0) if dim == 3 else 0.0

    return res


@pk.function
def dirichlet_state(bp: BCParameters, face: int, dim: int) -> Prim:
    """Return the imposed primitive state of the face."""
    q: Prim = zero_prim()
    if face == 0:
        q = Prim(bp.face0_mg, bp.face0_ml, bp.face0_P, 0.0, bp.face0_ag, bp.face0_Vx, bp.face0_Vy,
                 bp.face0_Vz)
    elif face == 1:
        q = Prim(bp.face1_mg, bp.face1_ml, bp.face1_P, 0.0, bp.face1_ag, bp.face1_Vx, bp.face1_Vy,
                 bp.face1_Vz)
    elif face == 2:
        q = Prim(bp.face2_mg, bp.face2_ml, bp.face2_P, 0.0, bp.face2_ag, bp.face2_Vx, bp.face2_Vy,
                 bp.face2_Vz)
    elif face == 3:
        q = Prim(bp.face3_mg, bp.face3_ml, bp.face3_P, 0.0, bp.face3_ag, bp.face3_Vx, bp.face3_Vy,
                 bp.face3_Vz)
    elif face == 4:
        q = Prim(bp.face4_mg, bp.face4_ml, bp.face4_P, 0.0, bp.face4_ag, bp.face4_Vx, bp.face4_Vy,
                 bp.face4_Vz)
    elif face == 5:
        q = Prim(bp.face5_mg, bp.face5_ml, bp.face5_P, 0.0, bp.face5_ag, bp.face5_Vx, bp.face5_Vy,
                 bp.face5_Vz)
    return q


@pk.function
def ghost_state(face: int, xout: float, xa: float, ya: float, za: float, h: float, uadj: Cons, umirror: Cons,
                bp: BCParameters, p: Params, dim: int) -> Cons:
    q: Prim = dirichlet_state(bp, face, dim)
    u: Cons = prim_to_cons(q, p, dim)
    return u


@pk.function
def wall_kind(face: int, x: float, y: float, z: float, h: float, bp: BCParameters, dim: int) -> int:
    return 4
