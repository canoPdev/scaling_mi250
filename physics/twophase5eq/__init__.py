# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Model twophase5eq: five-equation model of two phases in pressure and velocity equilibrium.

Equations, for the partial densities ``mg = ag rho_g`` and ``ml = (1 - ag) rho_l`` of the gas and of
the liquid, the gas volume fraction ag, the mixture density ``m = mg + ml``, the velocity V, the
pressure P, the specific total energy E and the gravity g::

    d_t mg     + div(mg V)                    = 0
    d_t ml     + div(ml V)                    = 0
    d_t (m V)  + div(m V V + P I - tau)       = m g
    d_t (m E)  + div((m E + P) V - tau V + Q) = m g.V
    d_t ag     + V.grad(ag)                   = 0

with the viscous stress tau and the heat flux ``Q = -kappa grad T`` of the mixture (diffusion
fluxes). The volume fraction equation is non-conservative: the left and right fluxes of a face
differ (``hyperbolic_fluxes``). Each phase is a stiffened gas with covolume and reference energy,
and the mixture is isobaric (``model.py``).

Variables, in the order of the arrays of canoP (names of the outputs and checkpoints, the vectors
with the components ``_x``, ``_y``, ``_z``), d being the dimension::

    conservative  0 mg, 1 ml, 2..1+d mV, 2+d mE, 3+d ag
    primitive     0 mg, 1 ml, 2 P, 3 T, 4 ag, 5..4+d V
    derived       m (mixture density), yg (gas mass fraction mg / m)

Parameters (section ``[param]``):

- ``eos_g.gamma``, ``eos_g.q``, ``eos_g.b``, ``eos_g.pinf``, ``eos_g.Cv``: equation of state of the
  gas (adiabatic index, reference energy, covolume, stiffening pressure, heat capacity at constant
  volume);
- ``eos_l.gamma``, ``eos_l.q``, ``eos_l.b``, ``eos_l.pinf``, ``eos_l.Cv``: equation of state of the
  liquid (the same quantities);
- ``eos_g.mu``, ``eos_g.eta``, ``eos_g.kappa``, ``eos_l.mu``, ``eos_l.eta``, ``eos_l.kappa``: dynamic
  viscosity, second viscosity coefficient and thermal conductivity of each phase, averaged with the
  volume fractions (``diffusion_fluxes``);
- ``gravity_x``, ``gravity_y``, ``gravity_z``: gravity (``sources/gravity.py``);
- ``lowmach_correction_enabled``: 1: low Mach correction of the all-regime flux
  (``hyperbolic_fluxes/allregime.py``);
- ``eos_g.qp``, ``eos_l.qp``, ``K``: read but not used.

The option files of the model are in the directories ``initial_conditions``,
``boundary_conditions``, ``refine_conditions``, ``hyperbolic_fluxes``, ``diffusion_fluxes``,
``sources`` and ``relaxations``, one file per value of the option of the input file. They import
``model.py`` and may call its functions and their own.
"""
from physics.common import AXES, get_int, get_real


def variables(dim):
    """Return the variables of the model.

    ``conservative`` and ``primitive``: the variables in the order of the arrays of canoP, also the
    names of the outputs and checkpoints; ``derived``: the derived output fields (``derived_field``
    of ``model.py``); ``nonconservative``: whether the left and right fluxes of a face differ
    (non-conservative products).
    """
    axes = AXES[:dim]
    return {"conservative": ["mg", "ml"] + ["mV_" + a for a in axes] + ["mE", "ag"],
            "primitive": ["mg", "ml", "P", "T", "ag"] + ["V_" + a for a in axes],
            "derived": ["m", "yg"],
            "nonconservative": True}


def params(dim):
    """Return the parameters of the model, ``{name: value}``.

    The kernels read them through the class ``ModelParameters`` (``make_params`` of ``model.py``).
    """
    res = {}

    res["eos_g_gamma"] = get_real("param", "eos_g.gamma", 1.666)
    res["eos_g_q"] = get_real("param", "eos_g.q", 0.0)
    res["eos_g_b"] = get_real("param", "eos_g.b", 0.0)
    res["eos_g_pinf"] = get_real("param", "eos_g.pinf", 0.0)
    res["eos_g_Cv"] = get_real("param", "eos_g.Cv", 1.0)
    res["eos_g_mu"] = get_real("param", "eos_g.mu", 0.0)
    res["eos_g_eta"] = get_real("param", "eos_g.eta", 0.0)
    res["eos_g_kappa"] = get_real("param", "eos_g.kappa", 0.0)
    get_real("param", "eos_g.qp", 0.0)

    res["eos_l_gamma"] = get_real("param", "eos_l.gamma", 1.666)
    res["eos_l_q"] = get_real("param", "eos_l.q", 0.0)
    res["eos_l_b"] = get_real("param", "eos_l.b", 0.0)
    res["eos_l_pinf"] = get_real("param", "eos_l.pinf", 0.0)
    res["eos_l_Cv"] = get_real("param", "eos_l.Cv", 1.0)
    res["eos_l_mu"] = get_real("param", "eos_l.mu", 0.0)
    res["eos_l_eta"] = get_real("param", "eos_l.eta", 0.0)
    res["eos_l_kappa"] = get_real("param", "eos_l.kappa", 0.0)
    get_real("param", "eos_l.qp", 0.0)

    res["gravity_x"] = get_real("param", "gravity_x", 0.0)
    res["gravity_y"] = get_real("param", "gravity_y", 0.0)
    res["gravity_z"] = get_real("param", "gravity_z", 0.0)

    res["lowmach"] = get_int("param", "lowmach_correction_enabled", 0)
    get_real("param", "K", 1.1)

    return res
