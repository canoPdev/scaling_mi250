# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Model twophase7eq: seven-equation Baer-Nunziato model, each phase with its velocity and pressure.

Equations of each phase k (g gas, l liquid), for the volume fractions ``a_g = ag`` and
``a_l = 1 - ag``, the partial density ``m_k = a_k rho_k``, the velocity V_k, the pressure P_k, the
specific total energy E_k and the gravity g, with ``s_g = 1`` and ``s_l = -1``::

    d_t ag        + Vi.grad(ag)                                            = 0
    d_t m_k       + div(m_k V_k)                                           = 0
    d_t (m_k V_k) + div(m_k V_k V_k + a_k P_k I - a_k tau_k)               = s_k Pi grad(ag) + m_k g
    d_t (m_k E_k) + div((m_k E_k + a_k P_k) V_k - a_k tau_k V_k + a_k Q_k) = s_k Pi Vi.grad(ag) + m_k g.V_k

with the viscous stress tau_k and the heat flux ``Q_k = -kappa_k grad T_k`` of each phase (diffusion
fluxes), and the interface velocity Vi and pressure Pi set by ``interface_mode``:

- 1: ``Vi = V_g``, ``Pi = P_l``;
- 2: ``Vi = V_l``, ``Pi = P_g``;
- 3: ``Vi = (m_g V_g + m_l V_l) / (m_g + m_l)``, ``Pi = a_g P_g + a_l P_l``;
- 4: ``Vi = a_g V_g + a_l V_l``, ``Pi = a_g P_g + a_l P_l``;
- other values: ``Vi = (V_g + V_l) / 2``, ``Pi = (P_g + P_l) / 2``.

The interface terms are non-conservative: the left and right fluxes of a face differ
(``hyperbolic_fluxes``). Each phase is a stiffened gas with covolume and reference energy
(``model.py``). The relaxations (``relaxations``) bring the phases to a common pressure and
velocity.

Variables, in the order of the arrays of canoP (names of the outputs and checkpoints, the vectors
with the components ``_x``, ``_y``, ``_z``), d being the dimension::

    conservative  0 mg, 1..d mgVg, 1+d mgEg, 2+d ml, 3+d..2+2d mlVl, 3+2d mlEl, 4+2d ag
    primitive     0 mg, 1..d Vg, 1+d Pg, 2+d Tg, 3+d ml, 4+d..3+2d Vl, 4+2d Pl, 5+2d Tl, 6+2d ag

Parameters (section ``[param]``):

- ``eos_g.gamma``, ``eos_g.q``, ``eos_g.b``, ``eos_g.pinf``, ``eos_g.Cv``: equation of state of the
  gas (adiabatic index, reference energy, covolume, stiffening pressure, heat capacity at constant
  volume);
- ``eos_l.gamma``, ``eos_l.q``, ``eos_l.b``, ``eos_l.pinf``, ``eos_l.Cv``: equation of state of the
  liquid (the same quantities);
- ``eos_g.mu``, ``eos_g.eta``, ``eos_g.kappa``, ``eos_l.mu``, ``eos_l.eta``, ``eos_l.kappa``: dynamic
  viscosity, second viscosity coefficient and thermal conductivity of each phase
  (``diffusion_fluxes``);
- ``gravity_x``, ``gravity_y``, ``gravity_z``: gravity (``sources/gravity.py``);
- ``interface_mode``: interface velocity Vi and pressure Pi: 1 (``Vi = V_g``, ``Pi = P_l``), 2
  (``Vi = V_l``, ``Pi = P_g``), 3 (mass-weighted Vi, volume-weighted Pi), 4 (volume-weighted Vi and
  Pi), other values (means of the phases);
- ``eos_g.qp``, ``eos_l.qp``: read but not used.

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
    return {"conservative": ["mg"] + ["mgVg_" + a for a in axes] + ["mgEg", "ml"] + ["mlVl_" + a for a in axes]
                            + ["mlEl", "ag"],
            "primitive": ["mg"] + ["Vg_" + a for a in axes] + ["Pg", "Tg", "ml"] + ["Vl_" + a for a in axes]
                         + ["Pl", "Tl", "ag"],
            "derived": [],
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

    res["interface_mode"] = get_int("param", "interface_mode", 1)

    return res
