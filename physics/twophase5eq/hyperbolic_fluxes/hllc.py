# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""hllc: HLLC approximate Riemann solver, with the transport of ag.

Wave speeds ``SL = min(uL, uR) - max(cL, cR)`` and ``SR = max(uL, uR) + max(cL, cR)``, ``c`` the
sound speed of the mixture. The volume fraction is transported in non-conservative form: its flux is
the upwind ag times uo, minus ag of each cell times uo, uo being the velocity of the HLLC state at
the face, so that GL and GR differ.
"""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)


@pk.function
def flux_hllc(ql: Prim, qr: Prim, p: Params, dim: int, F: Cons) -> float:
    """Add to F the HLLC flux along x, with the upwind ag times uo; return uo.

    uo is the velocity of the HLLC state at the face, the transport velocity of the non-conservative
    product.
    """
    rl: float = ql.mg + ql.ml
    pl: float = ql.P
    ul: float = ql.vx
    al: float = ql.ag
    rr: float = qr.mg + qr.ml
    pr: float = qr.P
    ur: float = qr.vx
    ar: float = qr.ag
    etotl: float = total_energy(ql, p, dim)
    etotr: float = total_energy(qr, p, dim)
    cfastl: float = soundspeed(ql, p)
    cfastr: float = soundspeed(qr, p)
    SL: float = pk.fmin(ul, ur) - pk.fmax(cfastl, cfastr)
    SR: float = pk.fmax(ul, ur) + pk.fmax(cfastl, cfastr)
    rcl: float = rl * (ul - SL)
    rcr: float = rr * (SR - ur)
    ustar: float = (rcr * ur + rcl * ul + (pl - pr)) / (rcr + rcl)
    ptotstar: float = (rcr * pl + rcl * pr + rcl * rcr * (ul - ur)) / (rcr + rcl)
    fl: float = (SL - ul) / (SL - ustar)
    fr: float = (SR - ur) / (SR - ustar)
    etotstarl: float = ((SL - ul) * etotl - pl * ul + ptotstar * ustar) / (SL - ustar)
    etotstarr: float = ((SR - ur) * etotr - pr * ur + ptotstar * ustar) / (SR - ustar)
    mgo: float = qr.mg
    mlo: float = qr.ml
    uo: float = ur
    ago: float = ar
    ptoto: float = pr
    etoto: float = etotr
    if SL > 0.0:
        mgo = ql.mg
        mlo = ql.ml
        uo = ul
        ago = al
        ptoto = pl
        etoto = etotl
    elif ustar > 0.0:
        mgo = ql.mg * fl
        mlo = ql.ml * fl
        uo = ustar
        ago = al
        ptoto = ptotstar
        etoto = etotstarl
    elif SR > 0.0:
        mgo = qr.mg * fr
        mlo = qr.ml * fr
        uo = ustar
        ago = ar
        ptoto = ptotstar
        etoto = etotstarr
    F.mg += mgo * uo
    F.ml += mlo * uo
    F.ag += ago * uo
    F.mx += (mgo + mlo) * uo * uo + ptoto
    F.E += (etoto + ptoto) * uo
    for d in range(1, dim):
        if uo > 0.0:
            set_mom(F, d, mom(F, d) + (mgo + mlo) * uo * vel(ql, d))
        else:
            set_mom(F, d, mom(F, d) + (mgo + mlo) * uo * vel(qr, d))
    return uo


@pk.function
def riemann(qL: Prim, qR: Prim, uL: Cons, uR: Cons, p: Params, dim: int, GL: Cons, GR: Cons) -> None:
    """Riemann solver of the face: the flux, minus ag of each cell times uo in GL and GR."""
    F: Cons = zero_cons()
    u: float = flux_hllc(qL, qR, p, dim, F)
    add_cons(GL, F)
    add_cons(GR, F)
    # Non-conservative transport of the volume fraction: minus ag of each cell times uo
    GL.ag -= uL.ag * u
    GR.ag -= uR.ag * u
