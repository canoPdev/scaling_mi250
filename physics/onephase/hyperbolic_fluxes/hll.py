# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""hll: HLL approximate Riemann solver.

Wave speeds ``SL = min(min(uL, uR) - max(cL, cR), 0)`` and
``SR = max(max(uL, uR) + max(cL, cR), 0)``.
"""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)


@pk.function
def flux_hll(ql: Prim, qr: Prim, p: Params, dim: int, F: Cons) -> None:
    """Add to F the HLL flux along x of the face states ql, qr."""
    pl: float = ql.P
    vl: float = ql.vx
    pr: float = qr.P
    vr: float = qr.vx
    cl: float = eos_soundspeed(ql.m, pl, p.eos)
    cr: float = eos_soundspeed(qr.m, pr, p.eos)
    SL: float = pk.fmin(pk.fmin(vl, vr) - pk.fmax(cl, cr), 0.0)
    SR: float = pk.fmax(pk.fmax(vl, vr) + pk.fmax(cl, cr), 0.0)
    ul: Cons = prim_to_cons(ql, p, dim)
    ur: Cons = prim_to_cons(qr, p, dim)
    fl: Cons = Cons(ul.mx, vl * (ul.E + pl), ul.mx * vl + pl, 0.0, 0.0)
    fr: Cons = Cons(ur.mx, vr * (ur.E + pr), ur.mx * vr + pr, 0.0, 0.0)
    for d in range(1, dim):
        set_mom(fl, d, fl.m * vel(ql, d))
        set_mom(fr, d, fr.m * vel(qr, d))
    F.m += (SR * fl.m - SL * fr.m + SR * SL * (ur.m - ul.m)) / (SR - SL)
    F.E += (SR * fl.E - SL * fr.E + SR * SL * (ur.E - ul.E)) / (SR - SL)
    for d in range(dim):
        set_mom(F, d, mom(F, d) + (SR * mom(fl, d) - SL * mom(fr, d) + SR * SL * (mom(ur, d) - mom(ul, d))) / (SR - SL))


@pk.function
def riemann(qL: Prim, qR: Prim, uL: Cons, uR: Cons, p: Params, dim: int, GL: Cons, GR: Cons) -> None:
    """Riemann solver of the face: the flux in GL (conservative model)."""
    flux_hll(qL, qR, p, dim, GL)
