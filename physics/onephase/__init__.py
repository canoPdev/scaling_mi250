# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Model onephase: single-phase compressible Euler and Navier-Stokes equations.

Equations, for the density m, the velocity V, the pressure P, the specific total energy E and the
gravity g::

    d_t m      + div(m V)                     = 0
    d_t (m V)  + div(m V V + P I - tau)       = m g
    d_t (m E)  + div((m E + P) V - tau V + Q) = m g.V

with the viscous stress tau and the heat flux ``Q = -kappa grad T`` of the diffusion fluxes. The
equation of state is a stiffened gas with covolume and reference energy (Noble-Abel stiffened gas,
``model.py``).

Variables, in the order of the arrays of canoP (names of the outputs and checkpoints, the vectors
with the components ``_x``, ``_y``, ``_z``), d being the dimension::

    conservative  0 m, 1 mE, 2..1+d mV
    primitive     0 m, 1 P, 2 T, 3..2+d V

Parameters (section ``[param]``):

- ``eosFluid.gamma``, ``eosFluid.q``, ``eosFluid.b``, ``eosFluid.pinf``, ``eosFluid.Cv``: equation
  of state (adiabatic index, reference energy, covolume, stiffening pressure, heat capacity at
  constant volume);
- ``eosFluid.mu``, ``eosFluid.eta``: dynamic viscosity and second viscosity coefficient
  (``diffusion_fluxes/viscosity.py``);
- ``eosFluid.kappa``: thermal conductivity (``diffusion_fluxes/conductivity.py``);
- ``gravity_x``, ``gravity_y``, ``gravity_z``: gravity (``sources/gravity.py``);
- ``K``: coefficient of the acoustic impedance of the all-regime flux
  (``hyperbolic_fluxes/allregime.py``);
- ``lowmach_correction_enabled``: 1: low Mach correction of the all-regime flux;
- ``eosFluid.qp``: read but not used.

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
    return {"conservative": ["m", "mE"] + ["mV_" + a for a in axes],
            "primitive": ["m", "P", "T"] + ["V_" + a for a in axes],
            "derived": [],
            "nonconservative": False}


def params(dim):
    """Return the parameters of the model, ``{name: value}``.

    The kernels read them through the class ``ModelParameters`` (``make_params`` of ``model.py``).
    """
    res = {}

    res["eos_gamma"] = get_real("param", "eosFluid.gamma", 1.666)
    res["eos_q"] = get_real("param", "eosFluid.q", 0.0)
    res["eos_b"] = get_real("param", "eosFluid.b", 0.0)
    res["eos_pinf"] = get_real("param", "eosFluid.pinf", 0.0)
    res["eos_Cv"] = get_real("param", "eosFluid.Cv", 1.0)
    res["eos_mu"] = get_real("param", "eosFluid.mu", 0.0)
    res["eos_eta"] = get_real("param", "eosFluid.eta", 0.0)
    res["eos_kappa"] = get_real("param", "eosFluid.kappa", 0.0)
    get_real("param", "eosFluid.qp", 0.0)

    res["gravity_x"] = get_real("param", "gravity_x", 0.0)
    res["gravity_y"] = get_real("param", "gravity_y", 0.0)
    res["gravity_z"] = get_real("param", "gravity_z", 0.0)

    res["lowmach"] = get_int("param", "lowmach_correction_enabled", 0)
    res["K"] = get_real("param", "K", 1.1)

    return res
