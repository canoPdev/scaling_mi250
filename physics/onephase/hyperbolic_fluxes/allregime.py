# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""allregime: all-regime flux, with an optional low Mach correction.

Acoustic solver with the impedance ``a = K max(mL cL, mR cR)`` of the face (``param.K``)::

    u* = (uL + uR) / 2 - (PR - PL) / (2 a)
    P* = (PL + PR) / 2 - theta a (uR - uL) / 2

with ``theta = min(|u*| / max(cL, cR), 1)`` when ``param.lowmach_correction_enabled`` is set, else
1. The advected quantities are taken from the upwind face state.
"""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)


@pk.function
def flux_allregime(ql: Prim, qr: Prim, eos: Eos, K: float, lowmach: int, dim: int, F: Cons) -> None:
    """Add to F the all-regime flux along x of the face states ql, qr."""
    rl: float = ql.m
    pl: float = ql.P
    ul: float = ql.vx
    rr: float = qr.m
    pr: float = qr.P
    ur: float = qr.vx
    al: float = rl * eos_soundspeed(rl, pl, eos)
    ar: float = rr * eos_soundspeed(rr, pr, eos)
    aface: float = K * pk.fmax(al, ar)
    ustar: float = 0.5 * (ul + ur) - 0.5 * (pr - pl) / aface
    theta: float = 1.
    if lowmach != 0:
        theta = pk.fmin(pk.fabs(ustar) / pk.fmax(al / rl, ar / rr), 1.)
    pstar: float = 0.5 * (pl + pr) - 0.5 * (ur - ul) * aface * theta
    # Upwind state
    qu: Prim = qr
    if ustar > 0:
        qu = ql
    ru: float = qu.m
    Eu: float = total_energy(qu, eos, dim)
    F.m += ru * ustar
    for d in range(dim):
        set_mom(F, d, mom(F, d) + ru * vel(qu, d) * ustar)
    F.mx += pstar
    F.E += Eu * ustar + pstar * ustar


@pk.function
def riemann(qL: Prim, qR: Prim, uL: Cons, uR: Cons, p: Params, dim: int, GL: Cons, GR: Cons) -> None:
    """Riemann solver of the face: the flux in GL (conservative model)."""
    flux_allregime(qL, qR, p.eos, p.K, p.lowmach, dim, GL)
