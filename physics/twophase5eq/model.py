# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Kernel functions of the twophase5eq model: states, equation of state, conversions, face states.

This file is compiled into every kernel of the model (``loops.py``), with the option files of the
categories the kernel uses; the option files import it and call its functions.

States (classes ``Prim`` and ``Cons``) and their arrays ``[octant][variable][cell]``, d being the
dimension::

    conservative  0 mg, 1 ml, 2..1+d mV, 2+d mE, 3+d ag
    primitive     0 mg, 1 ml, 2 P, 3 T, 4 ag, 5..4+d V

Equation of state: each phase k (g, l) is a stiffened gas with covolume b_k and reference energy
q_k, and the mixture is isobaric. With the specific internal energy e of the mixture, ``a_g = ag``,
``a_l = 1 - ag``, ``m_g = mg``, ``m_l = ml`` and ``xi_k = (a_k - b_k m_k) / (gamma_k - 1)``::

    m e = sum_k xi_k (P + gamma_k pinf_k) + sum_k m_k q_k

The sound speed follows a Wood-like closure (``isobaric_soundspeed``) and the temperature T assumes
thermal equilibrium (``isothermic_temperature``). ``Params`` (built by ``make_params``) holds the
parameters of the model, from the named parameters ``ModelParameters`` (``params`` of
``__init__.py``).
"""
import pykokkos as pk


# =============================================================================
# States, parameters and equation of state (isobaric mixture of two stiffened gases)
# =============================================================================
# Equation of state and transport coefficients of a phase
@pk.classtype
class Eos:
    def __init__(self, gamma: float, q: float, b: float, pinf: float, Cv: float, mu: float, eta: float, kappa: float):
        self.gamma: float = gamma
        self.q: float = q
        self.b: float = b
        self.pinf: float = pinf
        self.Cv: float = Cv
        self.mu: float = mu
        self.eta: float = eta
        self.kappa: float = kappa


# Primitive state: partial densities, pressure, temperature, gas volume fraction, velocity
@pk.classtype
class Prim:
    def __init__(self, mg: float, ml: float, P: float, T: float, ag: float, vx: float, vy: float, vz: float):
        self.mg: float = mg
        self.ml: float = ml
        self.P: float = P
        self.T: float = T
        self.ag: float = ag
        self.vx: float = vx
        self.vy: float = vy
        self.vz: float = vz


# Conservative state: partial densities, momentum, total energy, gas volume fraction
@pk.classtype
class Cons:
    def __init__(self, mg: float, ml: float, mx: float, my: float, mz: float, E: float, ag: float):
        self.mg: float = mg
        self.ml: float = ml
        self.mx: float = mx
        self.my: float = my
        self.mz: float = mz
        self.E: float = E
        self.ag: float = ag


# Parameters of the model, built by make_params
@pk.classtype
class Params:
    def __init__(self, eg: Eos, el: Eos, gravity_x: float, gravity_y: float, gravity_z: float, lowmach: int):
        self.eg: Eos = eg
        self.el: Eos = el
        self.gravity_x: float = gravity_x
        self.gravity_y: float = gravity_y
        self.gravity_z: float = gravity_z
        self.lowmach: int = lowmach



@pk.function
def make_params(m: ModelParameters) -> Params:
    """Return the parameters of the model from the named parameters (params of __init__.py)."""
    eg: Eos = Eos(m.eos_g_gamma, m.eos_g_q, m.eos_g_b, m.eos_g_pinf, m.eos_g_Cv, m.eos_g_mu, m.eos_g_eta, m.eos_g_kappa)
    el: Eos = Eos(m.eos_l_gamma, m.eos_l_q, m.eos_l_b, m.eos_l_pinf, m.eos_l_Cv, m.eos_l_mu, m.eos_l_eta, m.eos_l_kappa)
    return Params(eg, el, m.gravity_x, m.gravity_y, m.gravity_z, m.lowmach)

@pk.function
def gravity(p: Params, d: int) -> float:
    """Return the component d of the gravity."""
    if d == 0:
        return p.gravity_x
    if d == 1:
        return p.gravity_y
    return p.gravity_z


@pk.function
def zero_prim() -> Prim:
    """Return a primitive state with every variable zero."""
    return Prim(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@pk.function
def zero_cons() -> Cons:
    """Return a conservative state with every variable zero."""
    return Cons(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@pk.function
def isobaric_pressure(eint: float, ag: float, mg: float, ml: float, eg: Eos, el: Eos) -> float:
    """Return the pressure of the isobaric mixture from its specific internal energy."""
    a0xsi0: float = (ag - eg.b * mg) / (eg.gamma - 1.0)
    a1xsi1: float = (1.0 - ag - el.b * ml) / (el.gamma - 1.0)
    xsi: float = a0xsi0 + a1xsi1
    rhoq: float = mg * eg.q + ml * el.q
    xsiGammaPinf: float = a0xsi0 * eg.gamma * eg.pinf + a1xsi1 * el.gamma * el.pinf
    return (((mg + ml) * eint - rhoq) - xsiGammaPinf) / xsi


@pk.function
def isobaric_soundspeed(p: float, ag: float, mg: float, ml: float, eg: Eos, el: Eos) -> float:
    """Return the sound speed of the isobaric mixture (Wood-like closure)."""
    a0xsi0: float = (ag - eg.b * mg) / (eg.gamma - 1.0)
    a1xsi1: float = (1.0 - ag - el.b * ml) / (el.gamma - 1.0)
    xsi0rho0cs20: float = eg.gamma * (p + eg.pinf) / (eg.gamma - 1.0)
    xsi1rho1cs21: float = el.gamma * (p + el.pinf) / (el.gamma - 1.0)
    xsi: float = a0xsi0 + a1xsi1
    cs2: float = (ag * xsi0rho0cs20 + (1.0 - ag) * xsi1rho1cs21) / ((mg + ml) * xsi)
    return pk.sqrt(cs2)


@pk.function
def isobaric_eint(p: float, ag: float, mg: float, ml: float, eg: Eos, el: Eos) -> float:
    """Return the specific internal energy of the isobaric mixture at the pressure p."""
    a0xsi0: float = (ag - eg.b * mg) / (eg.gamma - 1.0)
    a1xsi1: float = (1.0 - ag - el.b * ml) / (el.gamma - 1.0)
    xsi: float = a0xsi0 + a1xsi1
    rhoq: float = mg * eg.q + ml * el.q
    xsiGammaPinf: float = a0xsi0 * eg.gamma * eg.pinf + a1xsi1 * el.gamma * el.pinf
    return (xsi * p + xsiGammaPinf + rhoq) / (mg + ml)


@pk.function
def isothermic_temperature(eint: float, ag: float, mg: float, ml: float, eg: Eos, el: Eos) -> float:
    """Return the temperature of the mixture in thermal equilibrium."""
    y: float = mg / (mg + ml)
    Cv: float = y * eg.Cv + (1.0 - y) * el.Cv
    qm: float = y * eg.q + (1.0 - y) * el.q
    pinf: float = ag * eg.pinf + (1.0 - ag) * el.pinf
    bpinf: float = y * eg.b * eg.pinf + (1.0 - y) * el.b * el.pinf
    return (eint - qm - pinf / (mg + ml) + bpinf) / Cv


@pk.function
def vel(q: Prim, d: int) -> float:
    """Return the velocity component d."""
    if d == 0:
        return q.vx
    if d == 1:
        return q.vy
    return q.vz


@pk.function
def set_vel(q: Prim, d: int, v: float) -> None:
    """Set the velocity component d."""
    if d == 0:
        q.vx = v
    elif d == 1:
        q.vy = v
    else:
        q.vz = v


@pk.function
def mom(u: Cons, d: int) -> float:
    """Return the momentum component d."""
    if d == 0:
        return u.mx
    if d == 1:
        return u.my
    return u.mz


@pk.function
def set_mom(u: Cons, d: int, v: float) -> None:
    """Set the momentum component d."""
    if d == 0:
        u.mx = v
    elif d == 1:
        u.my = v
    else:
        u.mz = v


@pk.function
def cons_to_prim(c: Cons, p: Params, dim: int) -> Prim:
    """Return the primitive state of the conservative state c."""
    m: float = c.mg + c.ml
    ekin: float = 0.0
    q: Prim = Prim(c.mg, c.ml, 0.0, 0.0, c.ag, 0.0, 0.0, 0.0)
    for d in range(dim):
        v: float = mom(c, d) / m
        set_vel(q, d, v)
        ekin += v * v
    ekin *= 0.5
    eint: float = c.E / m - ekin
    q.P = isobaric_pressure(eint, q.ag, q.mg, q.ml, p.eg, p.el)
    q.T = isothermic_temperature(eint, q.ag, q.mg, q.ml, p.eg, p.el)
    return q


@pk.function
def prim_to_cons(q: Prim, p: Params, dim: int) -> Cons:
    """Return the conservative state of the primitive state q."""
    m: float = q.mg + q.ml
    ekin: float = 0.0
    c: Cons = Cons(q.mg, q.ml, 0.0, 0.0, 0.0, 0.0, q.ag)
    for d in range(dim):
        set_mom(c, d, vel(q, d) * m)
        ekin += 0.5 * vel(q, d) * vel(q, d)
    eint: float = isobaric_eint(q.P, q.ag, q.mg, q.ml, p.eg, p.el)
    c.E = m * (eint + ekin)
    return c


@pk.function
def soundspeed(q: Prim, p: Params) -> float:
    """Return the sound speed of the primitive state q."""
    return isobaric_soundspeed(q.P, q.ag, q.mg, q.ml, p.eg, p.el)


@pk.function
def total_energy(q: Prim, p: Params, dim: int) -> float:
    """Return the total energy per unit volume of the primitive state q."""
    r: float = q.mg + q.ml
    ekin: float = 0.0
    for d in range(dim):
        ekin += 0.5 * r * vel(q, d) * vel(q, d)
    return r * isobaric_eint(q.P, q.ag, q.mg, q.ml, p.eg, p.el) + ekin


@pk.function
def mix(q: Prim, vg: float, vl: float) -> float:
    """Return the mean of the phase values vg and vl weighted by the volume fractions."""
    return q.ag * vg + (1.0 - q.ag) * vl


# =============================================================================
# Arrays (the index of mE and ag depends on the dimension)
# =============================================================================
@pk.function
def load_cons(A: pk.View3D[pk.double], iOct: int, ic: int, dim: int) -> Cons:
    """Return the conservative state of the cell ic of the octant iOct of the array A."""
    mz: float = 0.0
    if dim == 3:
        mz = A[iOct][4][ic]
    return Cons(A[iOct][0][ic], A[iOct][1][ic], A[iOct][2][ic], A[iOct][3][ic], mz, A[iOct][2 + dim][ic],
                A[iOct][3 + dim][ic])


@pk.function
def store_cons(A: pk.View3D[pk.double], iOct: int, ic: int, dim: int, u: Cons) -> None:
    """Store the conservative state u in the cell ic of the octant iOct of the array A."""
    A[iOct][0][ic] = u.mg
    A[iOct][1][ic] = u.ml
    A[iOct][2][ic] = u.mx
    A[iOct][3][ic] = u.my
    if dim == 3:
        A[iOct][4][ic] = u.mz
    A[iOct][2 + dim][ic] = u.E
    A[iOct][3 + dim][ic] = u.ag


@pk.function
def load_prim(A: pk.View3D[pk.double], iOct: int, ic: int, dim: int) -> Prim:
    """Return the primitive state of the cell ic of the octant iOct of the array A."""
    vz: float = 0.0
    if dim == 3:
        vz = A[iOct][7][ic]
    return Prim(A[iOct][0][ic], A[iOct][1][ic], A[iOct][2][ic], A[iOct][3][ic], A[iOct][4][ic], A[iOct][5][ic],
                A[iOct][6][ic], vz)


@pk.function
def store_prim(A: pk.View3D[pk.double], iOct: int, ic: int, dim: int, q: Prim) -> None:
    """Store the primitive state q in the cell ic of the octant iOct of the array A."""
    A[iOct][0][ic] = q.mg
    A[iOct][1][ic] = q.ml
    A[iOct][2][ic] = q.P
    A[iOct][3][ic] = q.T
    A[iOct][4][ic] = q.ag
    A[iOct][5][ic] = q.vx
    A[iOct][6][ic] = q.vy
    if dim == 3:
        A[iOct][7][ic] = q.vz


# =============================================================================
# Time step
# =============================================================================
@pk.function
def hyperbolic_inv_dt(q: Prim, p: Params, h: float, dim: int) -> float:
    """Return the inverse stable time step of the hyperbolic fluxes, ``sum_d (c + |V_d|) / h``."""
    c: float = soundspeed(q, p)
    V: float = 0.0
    for d in range(dim):
        V += c + pk.fabs(vel(q, d))
    return V / h


# =============================================================================
# States of the problems and geometry
# =============================================================================
@pk.function
def rest_state(mg: float, ml: float, ag: float, P: float) -> Prim:
    """Return the state at rest of partial densities mg, ml, gas volume fraction ag, pressure P."""
    return Prim(mg, ml, P, 0.0, ag, 0.0, 0.0, 0.0)


@pk.function
def half_mixture(m: float, P: float) -> Prim:
    """Return the state at rest of density m and pressure P, half gas and half liquid."""
    return Prim(0.5 * m, 0.5 * m, P, 0.0, 0.5, 0.0, 0.0, 0.0)


@pk.function
def dist2(x: float, y: float, z: float, xc: float, yc: float, zc: float, dim: int) -> float:
    """Return the squared distance from (x, y, z) to the point (xc, yc, zc), z ignored in 2D."""
    d2: float = 0.0
    d2 += (x - xc) * (x - xc)
    d2 += (y - yc) * (y - yc)
    if dim == 3:
        d2 += (z - zc) * (z - zc)
    return d2


# =============================================================================
# Reconstruction of the face states (MUSCL), rotations
# =============================================================================
@pk.function
def rotate_prim(q: Prim, d: int) -> None:
    """Swap the velocity components x and d: the direction d becomes x, and back."""
    tmp: float = q.vx
    if d == 1:
        q.vx = q.vy
        q.vy = tmp
    elif d == 2:
        q.vx = q.vz
        q.vz = tmp


@pk.function
def rotate_cons(u: Cons, d: int) -> None:
    """Swap the momentum components x and d: the direction d becomes x, and back."""
    tmp: float = u.mx
    if d == 1:
        u.mx = u.my
        u.my = tmp
    elif d == 2:
        u.mx = u.mz
        u.mz = tmp


@pk.function
def add_slope(q: Prim, S: pk.View3D[pk.double], iOct: int, ics: int, s: int, dim: int) -> None:
    """Add s/2 times the slope of the cell ics to q (MUSCL reconstruction)."""
    q.mg += 0.5 * s * S[iOct][0][ics]
    q.ml += 0.5 * s * S[iOct][1][ics]
    q.P += 0.5 * s * S[iOct][2][ics]
    q.T += 0.5 * s * S[iOct][3][ics]
    q.ag += 0.5 * s * S[iOct][4][ics]
    q.vx += 0.5 * s * S[iOct][5][ics]
    q.vy += 0.5 * s * S[iOct][6][ics]
    if dim == 3:
        q.vz += 0.5 * s * S[iOct][7][ics]


@pk.function
def combine_prim(a: Prim, wa: float, b: Prim, wb: float, dim: int) -> Prim:
    """Return wa a + wb b, variable by variable (state and gradients at a face for the diffusion)."""
    q: Prim = zero_prim()
    q.mg = wa * a.mg + wb * b.mg
    q.ml = wa * a.ml + wb * b.ml
    q.P = wa * a.P + wb * b.P
    q.T = wa * a.T + wb * b.T
    q.ag = wa * a.ag + wb * b.ag
    for d in range(dim):
        set_vel(q, d, wa * vel(a, d) + wb * vel(b, d))
    return q


@pk.function
def face_state(Qg: pk.View3D[pk.double], S: pk.View3D[pk.double], iOct: int, c0: int, c1: int, c2: int, s: int,
               so2: int, bx: int, dim: int) -> Prim:
    """Return the state of the cell (c0, c1, c2) at its face of side s (+1 upper, -1 lower).

    MUSCL reconstruction: the state of the cell, plus half its slope at second order (so2 == 2).
    """
    q: Prim = load_prim(Qg, iOct, cell_index(c0, c1, c2, bx + 4, 2, dim), dim)
    if so2 == 2:
        add_slope(q, S, iOct, cell_index(c0, c1, c2, bx + 2, 1, dim), s, dim)
    return q


# =============================================================================
# Walls: face states at the faces of the domain. Kinds of treatment (wall_kind of the boundary
# condition): 1 reflective, 2 no-slip, 3 outflow, 4 imposed state (the state of the ghost cell),
# 5 imposed pressure (the reconstructed face state of the ghost cell)
# =============================================================================
@pk.function
def reverse_momenta(u: Cons, d: int, dim: int) -> None:
    """Reverse the momentum component d, or every component when d < 0."""
    for k in range(dim):
        if d < 0 or k == d:
            set_mom(u, k, -mom(u, k))


@pk.function
def reverse_velocities(q: Prim, d: int, noslip: int, dim: int) -> None:
    """Reverse the velocity component d, or every component when noslip == 1."""
    for k in range(dim):
        if noslip == 1 or k == d:
            set_vel(q, k, -vel(q, k))


@pk.function
def wall_face_state(kind: int, d: int, qin: Prim, qghost: Prim, qface: Prim, dim: int) -> Prim:
    """Return the ghost face state at a face of the domain of normal d, for the kind of wall.

    qin is the face state of the inside cell, qghost the state of the ghost cell and qface the
    reconstructed face state of the ghost cell. Kinds 1 to 3 take qin, with the normal velocity (1)
    or every velocity (2) reversed, or unchanged (3); kind 4 takes qghost; the other kinds keep
    qface.
    """
    q: Prim = qface
    if kind == 1 or kind == 2 or kind == 3:
        # Reflective, no-slip, outflow: the inside face state, velocities reversed for the walls
        q = qin
        if kind != 3:
            noslip: int = 0
            if kind == 2:
                noslip = 1
            reverse_velocities(q, d, noslip, dim)
    elif kind == 4:
        q = qghost
    # Kind 5: the reconstructed face state of the ghost cell; the ghost cells hold the imposed
    # pressure at their centres, so the face gets the imposed pressure of the face
    return q


@pk.function
def wall_gradient(kind: int, d: int, gin: Prim, dim: int) -> Prim:
    """Return the difference of the ghost cell along a direction tangential to a face of normal d.

    It is the mirror image of that of the inside cell gin: gin with the normal velocity (kind 1) or
    every velocity (kind 2) reversed, and zero for an imposed state (kind 4).
    """
    g: Prim = gin
    if kind == 4:
        g = zero_prim()
    elif kind == 1 or kind == 2:
        noslip: int = 0
        if kind == 2:
            noslip = 1
        reverse_velocities(g, d, noslip, dim)
    return g


# =============================================================================
# Fluxes of a face, derived output fields
# =============================================================================
@pk.function
def derived_field(k: int, u: Cons, q: Prim, p: Params, dim: int) -> float:
    """Return the derived output field k (variables of __init__.py).

    0: mixture density m; 1: gas mass fraction yg.
    """
    if k == 0:
        return u.mg + u.ml
    return u.mg / (u.mg + u.ml)


@pk.function
def add_cons(F: Cons, D: Cons) -> None:
    """Add the flux D to the flux F."""
    F.mg += D.mg
    F.ml += D.ml
    F.mx += D.mx
    F.my += D.my
    F.mz += D.mz
    F.E += D.E
    F.ag += D.ag


@pk.function
def store_flux(A: pk.View3D[pk.double], iOct: int, f: int, dim: int, F: Cons, dtdx: float) -> None:
    """Store the flux F times dtdx = dt / h in the face f of the octant iOct of the array A."""
    A[iOct][0][f] = F.mg * dtdx
    A[iOct][1][f] = F.ml * dtdx
    A[iOct][2][f] = F.mx * dtdx
    A[iOct][3][f] = F.my * dtdx
    if dim == 3:
        A[iOct][4][f] = F.mz * dtdx
    A[iOct][2 + dim][f] = F.E * dtdx
    A[iOct][3 + dim][f] = F.ag * dtdx


# =============================================================================
# Refinement: relative jump of a scalar
# =============================================================================
@pk.function
def scalar_gradient(qi: float, qj: float) -> float:
    """Return the relative jump of a scalar between two neighbour cells, in [0, 1].

    The jump is 0 when both values are below 0.001 in absolute value.
    """
    mx: float = pk.fmax(pk.fabs(qi), pk.fabs(qj))
    if mx < 0.001:
        return 0.0
    mx = pk.fabs(qi - qj) / mx
    return pk.fmax(pk.fmin(mx, 1.0), 0.0)
