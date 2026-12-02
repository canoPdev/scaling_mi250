# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""hll: HLL approximate Riemann solver, with the interface terms of the Baer-Nunziato model.

The wave speeds ``SL`` and ``SR`` are the min of ``u - c`` and the max of ``u + c`` over the two
phases and the two face states. The non-conservative interface terms (``add_interface_terms`` of
``model.py``) use the interface velocity and pressure of each cell and the volume fraction at the
face ``(SR agL - SL agR) / (SR - SL)``.
"""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)


@pk.function
def hll_component(SL: float, SR: float, fl: float, fr: float, ul: float, ur: float) -> float:
    """Return the HLL flux of one variable from the fluxes fl, fr and the states ul, ur."""
    return (SR * fl - SL * fr + SR * SL * (ur - ul)) / (SR - SL)


@pk.function
def flux_hll(ql: Prim, qr: Prim, p: Params, dim: int, F: Cons) -> float:
    """Add to F the HLL flux along x of the conservative part; return the volume fraction at the face.

    The volume fraction at the face weights the non-conservative interface terms.
    """
    agl: float = ql.ag
    agr: float = qr.ag
    rgl: float = ql.mg / agl
    rgr: float = qr.mg / agr
    rll: float = ql.ml / (1.0 - agl)
    rlr: float = qr.ml / (1.0 - agr)
    ugl: float = ql.vgx
    ugr: float = qr.vgx
    ull: float = ql.vlx
    ulr: float = qr.vlx
    cgl: float = eos_soundspeed(rgl, ql.Pg, p.eg)
    cgr: float = eos_soundspeed(rgr, qr.Pg, p.eg)
    cll: float = eos_soundspeed(rll, ql.Pl, p.el)
    clr: float = eos_soundspeed(rlr, qr.Pl, p.el)
    SL: float = pk.fmin(pk.fmin(ugl - cgl, ugr - cgr), pk.fmin(ull - cll, ulr - clr))
    SR: float = pk.fmax(pk.fmax(ugl + cgl, ugr + cgr), pk.fmax(ull + cll, ulr + clr))
    ul: Cons = prim_to_cons(ql, p, dim)
    ur: Cons = prim_to_cons(qr, p, dim)
    fl: Cons = zero_cons()
    fr: Cons = zero_cons()
    fl.mg = ul.mgx
    fr.mg = ur.mgx
    fl.Eg = ugl * (ul.Eg + agl * ql.Pg)
    fr.Eg = ugr * (ur.Eg + agr * qr.Pg)
    fl.ml = ul.mlx
    fr.ml = ur.mlx
    fl.El = ull * (ul.El + (1.0 - agl) * ql.Pl)
    fr.El = ulr * (ur.El + (1.0 - agr) * qr.Pl)
    for d in range(dim):
        set_mom(fl, 0, d, fl.mg * vel(ql, 0, d))
        set_mom(fr, 0, d, fr.mg * vel(qr, 0, d))
        set_mom(fl, 1, d, fl.ml * vel(ql, 1, d))
        set_mom(fr, 1, d, fr.ml * vel(qr, 1, d))
    fl.mgx += ql.Pg * agl
    fr.mgx += qr.Pg * agr
    fl.mlx += ql.Pl * (1.0 - agl)
    fr.mlx += qr.Pl * (1.0 - agr)
    flux: Cons = zero_cons()
    if SL > 0.0 or SR < 0.0:
        if SL > 0.0:
            flux = fl
        else:
            flux = fr
        flux.ag = 0.0
        for d in range(1, dim):
            if flux.mg > 0.0:
                set_mom(flux, 0, d, flux.mg * vel(ql, 0, d))
            else:
                set_mom(flux, 0, d, flux.mg * vel(qr, 0, d))
            if flux.ml > 0.0:
                set_mom(flux, 1, d, flux.ml * vel(ql, 1, d))
            else:
                set_mom(flux, 1, d, flux.ml * vel(qr, 1, d))
    else:
        flux.mg = hll_component(SL, SR, fl.mg, fr.mg, ul.mg, ur.mg)
        flux.Eg = hll_component(SL, SR, fl.Eg, fr.Eg, ul.Eg, ur.Eg)
        flux.ml = hll_component(SL, SR, fl.ml, fr.ml, ul.ml, ur.ml)
        flux.El = hll_component(SL, SR, fl.El, fr.El, ul.El, ur.El)
        flux.ag = hll_component(SL, SR, fl.ag, fr.ag, ul.ag, ur.ag)
        for d in range(dim):
            set_mom(flux, 0, d, hll_component(SL, SR, mom(fl, 0, d), mom(fr, 0, d), mom(ul, 0, d), mom(ur, 0, d)))
            set_mom(flux, 1, d, hll_component(SL, SR, mom(fl, 1, d), mom(fr, 1, d), mom(ul, 1, d), mom(ur, 1, d)))
    F.mg += flux.mg
    F.mgx += flux.mgx
    F.mgy += flux.mgy
    F.mgz += flux.mgz
    F.Eg += flux.Eg
    F.ml += flux.ml
    F.mlx += flux.mlx
    F.mly += flux.mly
    F.mlz += flux.mlz
    F.El += flux.El
    F.ag += flux.ag
    return (SR * agl - SL * agr) / (SR - SL)


@pk.function
def riemann(qL: Prim, qR: Prim, uL: Cons, uR: Cons, p: Params, dim: int, GL: Cons, GR: Cons) -> None:
    """Riemann solver of the face: the HLL flux plus the interface terms of each cell."""
    F: Cons = zero_cons()
    alpha: float = flux_hll(qL, qR, p, dim, F)
    add_cons(GL, F)
    add_cons(GR, F)
    add_interface_terms(GL, uL, alpha, p, dim)
    add_interface_terms(GR, uR, alpha, p, dim)
