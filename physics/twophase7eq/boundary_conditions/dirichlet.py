# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""dirichlet: imposed state on each face of the domain.

The ghost cells hold the imposed state of their face, which is also the face state of the hyperbolic
flux (wall kind 4). Parameters (section ``[dirichlet]``), for each face f from 0 to 5 (0 xmin,
1 xmax, 2 ymin, 3 ymax, 4 zmin, 5 zmax):

- ``face<f>.mg``, ``face<f>.ml``: partial densities of the gas and of the liquid;
- ``face<f>.ag``: gas volume fraction;
- ``face<f>.Pg``, ``face<f>.Pl``: pressures of the gas and of the liquid;
- ``face<f>.Vgx``, ``face<f>.Vgy``, ``face<f>.Vgz`` (3D): velocity of the gas;
- ``face<f>.Vlx``, ``face<f>.Vly``, ``face<f>.Vlz`` (3D): velocity of the liquid.
"""
import pykokkos as pk

from physics.common import get_real  # noqa: F401  # pylint: disable=unused-import
from ..model import *  # noqa: F401,F403 (states and physics of the model)


def params(dim):
    """Parameters read from the input file."""
    res = {}

    res["face0_mg"] = get_real("dirichlet", "face0.mg", 1.0)
    res["face0_ml"] = get_real("dirichlet", "face0.ml", 1.0)
    res["face0_ag"] = get_real("dirichlet", "face0.ag", 0.0)
    res["face0_Pg"] = get_real("dirichlet", "face0.Pg", 1.0)
    res["face0_Pl"] = get_real("dirichlet", "face0.Pl", 1.0)
    res["face0_Vgx"] = get_real("dirichlet", "face0.Vgx", 0.0)
    res["face0_Vgy"] = get_real("dirichlet", "face0.Vgy", 0.0)
    res["face0_Vgz"] = get_real("dirichlet", "face0.Vgz", 0.0) if dim == 3 else 0.0
    res["face0_Vlx"] = get_real("dirichlet", "face0.Vlx", 0.0)
    res["face0_Vly"] = get_real("dirichlet", "face0.Vly", 0.0)
    res["face0_Vlz"] = get_real("dirichlet", "face0.Vlz", 0.0) if dim == 3 else 0.0

    res["face1_mg"] = get_real("dirichlet", "face1.mg", 1.0)
    res["face1_ml"] = get_real("dirichlet", "face1.ml", 1.0)
    res["face1_ag"] = get_real("dirichlet", "face1.ag", 0.0)
    res["face1_Pg"] = get_real("dirichlet", "face1.Pg", 1.0)
    res["face1_Pl"] = get_real("dirichlet", "face1.Pl", 1.0)
    res["face1_Vgx"] = get_real("dirichlet", "face1.Vgx", 0.0)
    res["face1_Vgy"] = get_real("dirichlet", "face1.Vgy", 0.0)
    res["face1_Vgz"] = get_real("dirichlet", "face1.Vgz", 0.0) if dim == 3 else 0.0
    res["face1_Vlx"] = get_real("dirichlet", "face1.Vlx", 0.0)
    res["face1_Vly"] = get_real("dirichlet", "face1.Vly", 0.0)
    res["face1_Vlz"] = get_real("dirichlet", "face1.Vlz", 0.0) if dim == 3 else 0.0

    res["face2_mg"] = get_real("dirichlet", "face2.mg", 1.0)
    res["face2_ml"] = get_real("dirichlet", "face2.ml", 1.0)
    res["face2_ag"] = get_real("dirichlet", "face2.ag", 0.0)
    res["face2_Pg"] = get_real("dirichlet", "face2.Pg", 1.0)
    res["face2_Pl"] = get_real("dirichlet", "face2.Pl", 1.0)
    res["face2_Vgx"] = get_real("dirichlet", "face2.Vgx", 0.0)
    res["face2_Vgy"] = get_real("dirichlet", "face2.Vgy", 0.0)
    res["face2_Vgz"] = get_real("dirichlet", "face2.Vgz", 0.0) if dim == 3 else 0.0
    res["face2_Vlx"] = get_real("dirichlet", "face2.Vlx", 0.0)
    res["face2_Vly"] = get_real("dirichlet", "face2.Vly", 0.0)
    res["face2_Vlz"] = get_real("dirichlet", "face2.Vlz", 0.0) if dim == 3 else 0.0

    res["face3_mg"] = get_real("dirichlet", "face3.mg", 1.0)
    res["face3_ml"] = get_real("dirichlet", "face3.ml", 1.0)
    res["face3_ag"] = get_real("dirichlet", "face3.ag", 0.0)
    res["face3_Pg"] = get_real("dirichlet", "face3.Pg", 1.0)
    res["face3_Pl"] = get_real("dirichlet", "face3.Pl", 1.0)
    res["face3_Vgx"] = get_real("dirichlet", "face3.Vgx", 0.0)
    res["face3_Vgy"] = get_real("dirichlet", "face3.Vgy", 0.0)
    res["face3_Vgz"] = get_real("dirichlet", "face3.Vgz", 0.0) if dim == 3 else 0.0
    res["face3_Vlx"] = get_real("dirichlet", "face3.Vlx", 0.0)
    res["face3_Vly"] = get_real("dirichlet", "face3.Vly", 0.0)
    res["face3_Vlz"] = get_real("dirichlet", "face3.Vlz", 0.0) if dim == 3 else 0.0

    res["face4_mg"] = get_real("dirichlet", "face4.mg", 1.0)
    res["face4_ml"] = get_real("dirichlet", "face4.ml", 1.0)
    res["face4_ag"] = get_real("dirichlet", "face4.ag", 0.0)
    res["face4_Pg"] = get_real("dirichlet", "face4.Pg", 1.0)
    res["face4_Pl"] = get_real("dirichlet", "face4.Pl", 1.0)
    res["face4_Vgx"] = get_real("dirichlet", "face4.Vgx", 0.0)
    res["face4_Vgy"] = get_real("dirichlet", "face4.Vgy", 0.0)
    res["face4_Vgz"] = get_real("dirichlet", "face4.Vgz", 0.0) if dim == 3 else 0.0
    res["face4_Vlx"] = get_real("dirichlet", "face4.Vlx", 0.0)
    res["face4_Vly"] = get_real("dirichlet", "face4.Vly", 0.0)
    res["face4_Vlz"] = get_real("dirichlet", "face4.Vlz", 0.0) if dim == 3 else 0.0

    res["face5_mg"] = get_real("dirichlet", "face5.mg", 1.0)
    res["face5_ml"] = get_real("dirichlet", "face5.ml", 1.0)
    res["face5_ag"] = get_real("dirichlet", "face5.ag", 0.0)
    res["face5_Pg"] = get_real("dirichlet", "face5.Pg", 1.0)
    res["face5_Pl"] = get_real("dirichlet", "face5.Pl", 1.0)
    res["face5_Vgx"] = get_real("dirichlet", "face5.Vgx", 0.0)
    res["face5_Vgy"] = get_real("dirichlet", "face5.Vgy", 0.0)
    res["face5_Vgz"] = get_real("dirichlet", "face5.Vgz", 0.0) if dim == 3 else 0.0
    res["face5_Vlx"] = get_real("dirichlet", "face5.Vlx", 0.0)
    res["face5_Vly"] = get_real("dirichlet", "face5.Vly", 0.0)
    res["face5_Vlz"] = get_real("dirichlet", "face5.Vlz", 0.0) if dim == 3 else 0.0

    return res


@pk.function
def dirichlet_face(mg: float, ml: float, ag: float, Pg: float, Pl: float, vgx: float, vgy: float, vgz: float,
                   vlx: float, vly: float, vlz: float, dim: int) -> Prim:
    """Return the primitive state of the given variables."""
    q: Prim = zero_prim()
    q.mg = mg
    q.ml = ml
    q.ag = ag
    q.Pg = Pg
    q.Pl = Pl
    set_vel(q, 0, 0, vgx)
    set_vel(q, 1, 0, vlx)
    set_vel(q, 0, 1, vgy)
    set_vel(q, 1, 1, vly)
    if dim == 3:
        set_vel(q, 0, 2, vgz)
        set_vel(q, 1, 2, vlz)
    return q


@pk.function
def dirichlet_state(bp: BCParameters, face: int, dim: int) -> Prim:
    """Return the imposed primitive state of the face."""
    q: Prim = zero_prim()
    if face == 0:
        q = dirichlet_face(bp.face0_mg, bp.face0_ml, bp.face0_ag, bp.face0_Pg, bp.face0_Pl, bp.face0_Vgx,
                           bp.face0_Vgy, bp.face0_Vgz, bp.face0_Vlx, bp.face0_Vly, bp.face0_Vlz, dim)
    elif face == 1:
        q = dirichlet_face(bp.face1_mg, bp.face1_ml, bp.face1_ag, bp.face1_Pg, bp.face1_Pl, bp.face1_Vgx,
                           bp.face1_Vgy, bp.face1_Vgz, bp.face1_Vlx, bp.face1_Vly, bp.face1_Vlz, dim)
    elif face == 2:
        q = dirichlet_face(bp.face2_mg, bp.face2_ml, bp.face2_ag, bp.face2_Pg, bp.face2_Pl, bp.face2_Vgx,
                           bp.face2_Vgy, bp.face2_Vgz, bp.face2_Vlx, bp.face2_Vly, bp.face2_Vlz, dim)
    elif face == 3:
        q = dirichlet_face(bp.face3_mg, bp.face3_ml, bp.face3_ag, bp.face3_Pg, bp.face3_Pl, bp.face3_Vgx,
                           bp.face3_Vgy, bp.face3_Vgz, bp.face3_Vlx, bp.face3_Vly, bp.face3_Vlz, dim)
    elif face == 4:
        q = dirichlet_face(bp.face4_mg, bp.face4_ml, bp.face4_ag, bp.face4_Pg, bp.face4_Pl, bp.face4_Vgx,
                           bp.face4_Vgy, bp.face4_Vgz, bp.face4_Vlx, bp.face4_Vly, bp.face4_Vlz, dim)
    elif face == 5:
        q = dirichlet_face(bp.face5_mg, bp.face5_ml, bp.face5_ag, bp.face5_Pg, bp.face5_Pl, bp.face5_Vgx,
                           bp.face5_Vgy, bp.face5_Vgz, bp.face5_Vlx, bp.face5_Vly, bp.face5_Vlz, dim)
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
