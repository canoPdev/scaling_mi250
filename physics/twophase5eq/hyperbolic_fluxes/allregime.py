# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""allregime: all-regime flux, with an optional low Mach correction, and the transport of ag.

Acoustic solver with the impedances ``aL = mL cL`` and ``aR = mR cR`` of the face states, ``c`` the
sound speed of the mixture::

    u* = (aL uL + aR uR - (PR - PL)) / (aL + aR)
    P* = (aR PL + aL PR - theta aL aR (uR - uL)) / (aL + aR)

with ``theta = min(|u*| / max(cL, cR), 1)`` when ``param.lowmach_correction_enabled`` is set, else
1. The advected quantities are taken from the upwind face state. The volume fraction is transported
in non-conservative form: its flux is the upwind ag times u*, minus ag of each cell times u*, so
that GL and GR differ.
"""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)


@pk.function
def flux_allregime(ql: Prim, qr: Prim, p: Params, dim: int, F: Cons) -> float:
    """Add to F the all-regime flux along x, with the upwind ag times u*; return u*."""
    rl: float = ql.mg + ql.ml
    pl: float = ql.P
    ul: float = ql.vx
    rr: float = qr.mg + qr.ml
    pr: float = qr.P
    ur: float = qr.vx
    acl: float = rl * soundspeed(ql, p)
    acr: float = rr * soundspeed(qr, p)
    ustar: float = (acl * ul + acr * ur - (pr - pl)) / (acl + acr)
    theta: float = 1.
    if p.lowmach != 0:
        theta = pk.fmin(pk.fabs(ustar) / pk.fmax(acl / rl, acr / rr), 1.)
    pstar: float = ((acr * pl + acl * pr) - acl * acr * (ur - ul) * theta) / (acl + acr)
    qu: Prim = qr
    if ustar > 0:
        qu = ql
    ru: float = qu.mg + qu.ml
    Eu: float = total_energy(qu, p, dim)
    F.mg += qu.mg * ustar
    F.ml += qu.ml * ustar
    F.ag += qu.ag * ustar
    for d in range(dim):
        set_mom(F, d, mom(F, d) + ru * vel(qu, d) * ustar)
    F.mx += pstar
    F.E += Eu * ustar + pstar * ustar
    return ustar


@pk.function
def riemann(qL: Prim, qR: Prim, uL: Cons, uR: Cons, p: Params, dim: int, GL: Cons, GR: Cons) -> None:
    """Riemann solver of the face: the flux, minus ag of each cell times u* in GL and GR."""
    F: Cons = zero_cons()
    u: float = flux_allregime(qL, qR, p, dim, F)
    add_cons(GL, F)
    add_cons(GR, F)
    # Non-conservative transport of the volume fraction: minus ag of each cell times u*
    GL.ag -= uL.ag * u
    GR.ag -= uR.ag * u
