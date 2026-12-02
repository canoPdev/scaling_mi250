# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""hllc: HLLC approximate Riemann solver.

Wave speeds ``SL = min(uL, uR) - max(cL, cR)`` and ``SR = max(uL, uR) + max(cL, cR)``.
"""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)


@pk.function
def flux_hllc(ql: Prim, qr: Prim, eos: Eos, dim: int, F: Cons) -> None:
    """Add to F the HLLC flux along x of the face states ql, qr."""
    rl: float = ql.m
    pl: float = ql.P
    ul: float = ql.vx
    rr: float = qr.m
    pr: float = qr.P
    ur: float = qr.vx
    etotl: float = total_energy(ql, eos, dim)
    etotr: float = total_energy(qr, eos, dim)
    cfastl: float = eos_soundspeed(rl, pl, eos)
    cfastr: float = eos_soundspeed(rr, pr, eos)
    SL: float = pk.fmin(ul, ur) - pk.fmax(cfastl, cfastr)
    SR: float = pk.fmax(ul, ur) + pk.fmax(cfastl, cfastr)
    rcl: float = rl * (ul - SL)
    rcr: float = rr * (SR - ur)
    ustar: float = (rcr * ur + rcl * ul + (pl - pr)) / (rcr + rcl)
    ptotstar: float = (rcr * pl + rcl * pr + rcl * rcr * (ul - ur)) / (rcr + rcl)
    rstarl: float = rl * (SL - ul) / (SL - ustar)
    etotstarl: float = ((SL - ul) * etotl - pl * ul + ptotstar * ustar) / (SL - ustar)
    rstarr: float = rr * (SR - ur) / (SR - ustar)
    etotstarr: float = ((SR - ur) * etotr - pr * ur + ptotstar * ustar) / (SR - ustar)
    ro: float = rr
    uo: float = ur
    ptoto: float = pr
    etoto: float = etotr
    if SL > 0.0:
        ro = rl
        uo = ul
        ptoto = pl
        etoto = etotl
    elif ustar > 0.0:
        ro = rstarl
        uo = ustar
        ptoto = ptotstar
        etoto = etotstarl
    elif SR > 0.0:
        ro = rstarr
        uo = ustar
        ptoto = ptotstar
        etoto = etotstarr
    F.m += ro * uo
    F.mx += ro * uo * uo + ptoto
    F.E += (etoto + ptoto) * uo
    for d in range(1, dim):
        if uo > 0.0:
            set_mom(F, d, mom(F, d) + ro * uo * vel(ql, d))
        else:
            set_mom(F, d, mom(F, d) + ro * uo * vel(qr, d))


@pk.function
def riemann(qL: Prim, qR: Prim, uL: Cons, uR: Cons, p: Params, dim: int, GL: Cons, GR: Cons) -> None:
    """Riemann solver of the face: the flux in GL (conservative model)."""
    flux_hllc(qL, qR, p.eos, dim, GL)
