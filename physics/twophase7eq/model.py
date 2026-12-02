# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Kernel functions of the twophase7eq model: states, equations of state, interface terms.

This file is compiled into every kernel of the model (``loops.py``), with the option files of the
categories the kernel uses; the option files import it and call its functions.

States (classes ``Prim`` and ``Cons``) and their arrays ``[octant][variable][cell]``, d being the
dimension::

    conservative  0 mg, 1..d mgVg, 1+d mgEg, 2+d ml, 3+d..2+2d mlVl, 3+2d mlEl, 4+2d ag
    primitive     0 mg, 1..d Vg, 1+d Pg, 2+d Tg, 3+d ml, 4+d..3+2d Vl, 4+2d Pl, 5+2d Tl, 6+2d ag

Equation of state of each phase k (g, l): stiffened gas with covolume b_k and reference energy q_k,
with the phase density ``rho_k = m_k / a_k`` (``a_g = ag``, ``a_l = 1 - ag``) and the specific
internal energy e_k::

    P_k   = (gamma_k - 1) (e_k - q_k) / (1/rho_k - b_k) - gamma_k pinf_k
    T_k   = (e_k - q_k - (1/rho_k - b_k) pinf_k) / Cv_k
    c_k^2 = gamma_k (P_k + pinf_k) / (rho_k^2 (1/rho_k - b_k))

The interface velocity and pressure of the non-conservative terms follow ``interface_mode`` (see
``__init__.py``). ``Params`` (built by ``make_params``) holds the parameters of the model, from the
named parameters ``ModelParameters`` (``params`` of ``__init__.py``).
"""
import pykokkos as pk


# =============================================================================
# States, parameters and equations of state (stiffened gas of each phase)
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


# Primitive state: partial density, velocity, pressure and temperature of each phase, gas volume fraction
@pk.classtype
class Prim:
    def __init__(self, mg: float, vgx: float, vgy: float, vgz: float, Pg: float, Tg: float, ml: float, vlx: float,
                 vly: float, vlz: float, Pl: float, Tl: float, ag: float):
        self.mg: float = mg
        self.vgx: float = vgx
        self.vgy: float = vgy
        self.vgz: float = vgz
        self.Pg: float = Pg
        self.Tg: float = Tg
        self.ml: float = ml
        self.vlx: float = vlx
        self.vly: float = vly
        self.vlz: float = vlz
        self.Pl: float = Pl
        self.Tl: float = Tl
        self.ag: float = ag


# Conservative state: partial density, momentum and total energy of each phase, gas volume fraction
@pk.classtype
class Cons:
    def __init__(self, mg: float, mgx: float, mgy: float, mgz: float, Eg: float, ml: float, mlx: float, mly: float,
                 mlz: float, El: float, ag: float):
        self.mg: float = mg
        self.mgx: float = mgx
        self.mgy: float = mgy
        self.mgz: float = mgz
        self.Eg: float = Eg
        self.ml: float = ml
        self.mlx: float = mlx
        self.mly: float = mly
        self.mlz: float = mlz
        self.El: float = El
        self.ag: float = ag


# Parameters of the model, built by make_params
@pk.classtype
class Params:
    def __init__(self, eg: Eos, el: Eos, gravity_x: float, gravity_y: float, gravity_z: float, mode: int):
        self.eg: Eos = eg
        self.el: Eos = el
        self.gravity_x: float = gravity_x
        self.gravity_y: float = gravity_y
        self.gravity_z: float = gravity_z
        self.mode: int = mode



@pk.function
def make_params(m: ModelParameters) -> Params:
    """Return the parameters of the model from the named parameters (params of __init__.py)."""
    eg: Eos = Eos(m.eos_g_gamma, m.eos_g_q, m.eos_g_b, m.eos_g_pinf, m.eos_g_Cv, m.eos_g_mu, m.eos_g_eta, m.eos_g_kappa)
    el: Eos = Eos(m.eos_l_gamma, m.eos_l_q, m.eos_l_b, m.eos_l_pinf, m.eos_l_Cv, m.eos_l_mu, m.eos_l_eta, m.eos_l_kappa)
    return Params(eg, el, m.gravity_x, m.gravity_y, m.gravity_z, m.interface_mode)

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
    return Prim(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@pk.function
def zero_cons() -> Cons:
    """Return a conservative state with every variable zero."""
    return Cons(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@pk.function
def eos_pressure(rho: float, eint: float, eos: Eos) -> float:
    """Return the pressure from the density and the specific internal energy."""
    return (eos.gamma - 1.0) * (eint - eos.q) / (1.0 / rho - eos.b) - eos.gamma * eos.pinf


@pk.function
def eos_temperature(rho: float, eint: float, eos: Eos) -> float:
    """Return the temperature from the density and the specific internal energy."""
    return ((eint - eos.q) - (1.0 / rho - eos.b) * eos.pinf) / eos.Cv


@pk.function
def eos_soundspeed(rho: float, p: float, eos: Eos) -> float:
    """Return the sound speed from the density and the pressure."""
    return pk.sqrt(eos.gamma / (rho * rho) * (p + eos.pinf) / (1.0 / rho - eos.b))


@pk.function
def eos_eint(rho: float, p: float, eos: Eos) -> float:
    """Return the specific internal energy from the density and the pressure."""
    return (p + eos.gamma * eos.pinf) / (eos.gamma - 1.0) * (1.0 / rho - eos.b) + eos.q


@pk.function
def vel(q: Prim, k: int, d: int) -> float:
    """Return the velocity component d of the phase k (0 gas, 1 liquid)."""
    if k == 0:
        if d == 0:
            return q.vgx
        if d == 1:
            return q.vgy
        return q.vgz
    if d == 0:
        return q.vlx
    if d == 1:
        return q.vly
    return q.vlz


@pk.function
def set_vel(q: Prim, k: int, d: int, v: float) -> None:
    """Set the velocity component d of the phase k (0 gas, 1 liquid)."""
    if k == 0:
        if d == 0:
            q.vgx = v
        elif d == 1:
            q.vgy = v
        else:
            q.vgz = v
    else:
        if d == 0:
            q.vlx = v
        elif d == 1:
            q.vly = v
        else:
            q.vlz = v


@pk.function
def mom(u: Cons, k: int, d: int) -> float:
    """Return the momentum component d of the phase k (0 gas, 1 liquid)."""
    if k == 0:
        if d == 0:
            return u.mgx
        if d == 1:
            return u.mgy
        return u.mgz
    if d == 0:
        return u.mlx
    if d == 1:
        return u.mly
    return u.mlz


@pk.function
def set_mom(u: Cons, k: int, d: int, v: float) -> None:
    """Set the momentum component d of the phase k (0 gas, 1 liquid)."""
    if k == 0:
        if d == 0:
            u.mgx = v
        elif d == 1:
            u.mgy = v
        else:
            u.mgz = v
    else:
        if d == 0:
            u.mlx = v
        elif d == 1:
            u.mly = v
        else:
            u.mlz = v


@pk.function
def cons_to_prim(c: Cons, p: Params, dim: int) -> Prim:
    """Return the primitive state of the conservative state c."""
    ekin_g: float = 0.0
    ekin_l: float = 0.0
    q: Prim = zero_prim()
    q.mg = c.mg
    q.ml = c.ml
    q.ag = c.ag
    for d in range(dim):
        vg: float = mom(c, 0, d) / c.mg
        vl: float = mom(c, 1, d) / c.ml
        set_vel(q, 0, d, vg)
        set_vel(q, 1, d, vl)
        ekin_g += vg * vg
        ekin_l += vl * vl
    eint_g: float = c.Eg / c.mg - 0.5 * ekin_g
    eint_l: float = c.El / c.ml - 0.5 * ekin_l
    rho_g: float = q.mg / q.ag
    rho_l: float = q.ml / (1.0 - q.ag)
    q.Pg = eos_pressure(rho_g, eint_g, p.eg)
    q.Pl = eos_pressure(rho_l, eint_l, p.el)
    q.Tg = eos_temperature(rho_g, eint_g, p.eg)
    q.Tl = eos_temperature(rho_l, eint_l, p.el)
    return q


@pk.function
def prim_to_cons(q: Prim, p: Params, dim: int) -> Cons:
    """Return the conservative state of the primitive state q."""
    ekin_g: float = 0.0
    ekin_l: float = 0.0
    c: Cons = zero_cons()
    c.mg = q.mg
    c.ml = q.ml
    c.ag = q.ag
    for d in range(dim):
        set_mom(c, 0, d, vel(q, 0, d) * q.mg)
        set_mom(c, 1, d, vel(q, 1, d) * q.ml)
        ekin_g += 0.5 * vel(q, 0, d) * vel(q, 0, d)
        ekin_l += 0.5 * vel(q, 1, d) * vel(q, 1, d)
    rho_g: float = q.mg / q.ag
    rho_l: float = q.ml / (1.0 - q.ag)
    c.Eg = q.mg * (eos_eint(rho_g, q.Pg, p.eg) + ekin_g)
    c.El = q.ml * (eos_eint(rho_l, q.Pl, p.el) + ekin_l)
    return c


# =============================================================================
# Arrays (the indices depend on the dimension)
# =============================================================================
@pk.function
def load_cons(A: pk.View3D[pk.double], iOct: int, ic: int, dim: int) -> Cons:
    """Return the conservative state of the cell ic of the octant iOct of the array A."""
    c: Cons = zero_cons()
    c.mg = A[iOct][0][ic]
    c.Eg = A[iOct][1 + dim][ic]
    c.ml = A[iOct][2 + dim][ic]
    c.El = A[iOct][3 + 2 * dim][ic]
    c.ag = A[iOct][4 + 2 * dim][ic]
    for d in range(dim):
        set_mom(c, 0, d, A[iOct][1 + d][ic])
        set_mom(c, 1, d, A[iOct][3 + dim + d][ic])
    return c


@pk.function
def store_cons(A: pk.View3D[pk.double], iOct: int, ic: int, dim: int, c: Cons) -> None:
    """Store the conservative state c in the cell ic of the octant iOct of the array A."""
    A[iOct][0][ic] = c.mg
    A[iOct][1 + dim][ic] = c.Eg
    A[iOct][2 + dim][ic] = c.ml
    A[iOct][3 + 2 * dim][ic] = c.El
    A[iOct][4 + 2 * dim][ic] = c.ag
    for d in range(dim):
        A[iOct][1 + d][ic] = mom(c, 0, d)
        A[iOct][3 + dim + d][ic] = mom(c, 1, d)


@pk.function
def load_prim(A: pk.View3D[pk.double], iOct: int, ic: int, dim: int) -> Prim:
    """Return the primitive state of the cell ic of the octant iOct of the array A."""
    q: Prim = zero_prim()
    q.mg = A[iOct][0][ic]
    q.Pg = A[iOct][1 + dim][ic]
    q.Tg = A[iOct][2 + dim][ic]
    q.ml = A[iOct][3 + dim][ic]
    q.Pl = A[iOct][4 + 2 * dim][ic]
    q.Tl = A[iOct][5 + 2 * dim][ic]
    q.ag = A[iOct][6 + 2 * dim][ic]
    for d in range(dim):
        set_vel(q, 0, d, A[iOct][1 + d][ic])
        set_vel(q, 1, d, A[iOct][4 + dim + d][ic])
    return q


@pk.function
def store_prim(A: pk.View3D[pk.double], iOct: int, ic: int, dim: int, q: Prim) -> None:
    """Store the primitive state q in the cell ic of the octant iOct of the array A."""
    A[iOct][0][ic] = q.mg
    A[iOct][1 + dim][ic] = q.Pg
    A[iOct][2 + dim][ic] = q.Tg
    A[iOct][3 + dim][ic] = q.ml
    A[iOct][4 + 2 * dim][ic] = q.Pl
    A[iOct][5 + 2 * dim][ic] = q.Tl
    A[iOct][6 + 2 * dim][ic] = q.ag
    for d in range(dim):
        A[iOct][1 + d][ic] = vel(q, 0, d)
        A[iOct][4 + dim + d][ic] = vel(q, 1, d)


# =============================================================================
# Time step
# =============================================================================
@pk.function
def hyperbolic_inv_dt(q: Prim, p: Params, h: float, dim: int) -> float:
    """Return the inverse stable time step of the hyperbolic fluxes, the max over the two phases.

    For the phase k: ``sum_d (c_k + |V_k,d|) / h``.
    """
    eg: Eos = p.eg
    el: Eos = p.el
    cg: float = eos_soundspeed(q.mg / q.ag, q.Pg, eg)
    cl: float = eos_soundspeed(q.ml / (1.0 - q.ag), q.Pl, el)
    Vg: float = 0.0
    Vl: float = 0.0
    for d in range(dim):
        Vg += cg + pk.fabs(vel(q, 0, d))
        Vl += cl + pk.fabs(vel(q, 1, d))
    return pk.fmax(Vg / h, Vl / h)


# =============================================================================
# States of the problems and geometry
# =============================================================================
@pk.function
def two_phase_state(rhog: float, rhol: float, ag: float, Pg: float, Pl: float, vx: float, vy: float, vz: float,
                    dim: int) -> Prim:
    """Return the state of phase densities rhog, rhol, gas volume fraction ag and pressures Pg, Pl.

    The two phases move at the velocity (vx, vy, vz).
    """
    q: Prim = zero_prim()
    q.ag = ag
    q.mg = rhog * q.ag
    q.ml = rhol * (1.0 - q.ag)
    q.Pg = Pg
    q.Pl = Pl
    set_vel(q, 0, 0, vx)
    set_vel(q, 1, 0, vx)
    set_vel(q, 0, 1, vy)
    set_vel(q, 1, 1, vy)
    if dim == 3:
        set_vel(q, 0, 2, vz)
        set_vel(q, 1, 2, vz)
    return q


@pk.function
def half_mixture(m: float, P: float) -> Prim:
    """Return the state at rest of density m and pressure P, half gas and half liquid."""
    q: Prim = zero_prim()
    q.ag = 0.5
    q.mg = 0.5 * m
    q.ml = 0.5 * m
    q.Pg = P
    q.Pl = P
    return q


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
# Interface terms of the Baer-Nunziato model (closures: interface_mode)
# =============================================================================
@pk.function
def interface_pressure(u: Cons, p: Params, dim: int) -> float:
    """Return the interface pressure Pi of the state u (closure ``interface_mode``)."""
    eken1: float = 0.0
    eken2: float = 0.0
    for d in range(dim):
        eken1 += mom(u, 0, d) * mom(u, 0, d) / (u.mg * u.mg)
        eken2 += mom(u, 1, d) * mom(u, 1, d) / (u.ml * u.ml)
    p1: float = eos_pressure(u.mg / u.ag, u.Eg / u.mg - 0.5 * eken1, p.eg)
    p2: float = eos_pressure(u.ml / (1.0 - u.ag), u.El / u.ml - 0.5 * eken2, p.el)
    if p.mode == 1:
        return p2
    if p.mode == 2:
        return p1
    if p.mode == 3 or p.mode == 4:
        return u.ag * p1 + (1 - u.ag) * p2
    return (p1 + p2) / 2


@pk.function
def interface_velocity(u: Cons, mode: int) -> float:
    """Return the interface velocity Vi along x of the state u, rotated (closure mode)."""
    u1: float = u.mgx / u.mg
    u2: float = u.mlx / u.ml
    if mode == 1:
        return u1
    if mode == 2:
        return u2
    if mode == 3:
        return (u.mg * u1 + u.ml * u2) / (u.mg + u.ml)
    if mode == 4:
        return u.ag * u1 + (1.0 - u.ag) * u2
    return (u1 + u2) / 2


@pk.function
def add_interface_terms(F: Cons, u: Cons, alpha: float, p: Params, dim: int) -> None:
    """Add to F the non-conservative interface terms seen by a cell of state u (rotated).

    alpha is the volume fraction at the face.
    """
    Ui: float = interface_velocity(u, p.mode)
    Pi: float = interface_pressure(u, p, dim)
    F.ag += alpha * Ui
    F.mgx -= alpha * Pi
    F.mlx += alpha * Pi
    F.Eg -= alpha * Pi * Ui
    F.El += alpha * Pi * Ui


# =============================================================================
# Reconstruction of the face states (MUSCL), rotations
# =============================================================================
@pk.function
def rotate_prim(q: Prim, d: int) -> None:
    """Swap the velocity components x and d of both phases: the direction d becomes x, and back."""
    tg: float = q.vgx
    tl: float = q.vlx
    if d == 1:
        q.vgx = q.vgy
        q.vgy = tg
        q.vlx = q.vly
        q.vly = tl
    elif d == 2:
        q.vgx = q.vgz
        q.vgz = tg
        q.vlx = q.vlz
        q.vlz = tl


@pk.function
def rotate_cons(u: Cons, d: int) -> None:
    """Swap the momentum components x and d of both phases: the direction d becomes x, and back."""
    tg: float = u.mgx
    tl: float = u.mlx
    if d == 1:
        u.mgx = u.mgy
        u.mgy = tg
        u.mlx = u.mly
        u.mly = tl
    elif d == 2:
        u.mgx = u.mgz
        u.mgz = tg
        u.mlx = u.mlz
        u.mlz = tl


@pk.function
def add_slope(q: Prim, S: pk.View3D[pk.double], iOct: int, ics: int, s: int, dim: int) -> None:
    """Add s/2 times the slope of the cell ics to q (MUSCL reconstruction)."""
    q.mg += 0.5 * s * S[iOct][0][ics]
    q.Pg += 0.5 * s * S[iOct][1 + dim][ics]
    q.Tg += 0.5 * s * S[iOct][2 + dim][ics]
    q.ml += 0.5 * s * S[iOct][3 + dim][ics]
    q.Pl += 0.5 * s * S[iOct][4 + 2 * dim][ics]
    q.Tl += 0.5 * s * S[iOct][5 + 2 * dim][ics]
    q.ag += 0.5 * s * S[iOct][6 + 2 * dim][ics]
    for d in range(dim):
        set_vel(q, 0, d, vel(q, 0, d) + 0.5 * s * S[iOct][1 + d][ics])
        set_vel(q, 1, d, vel(q, 1, d) + 0.5 * s * S[iOct][4 + dim + d][ics])


@pk.function
def combine_prim(a: Prim, wa: float, b: Prim, wb: float, dim: int) -> Prim:
    """Return wa a + wb b, variable by variable (state and gradients at a face for the diffusion)."""
    q: Prim = zero_prim()
    q.mg = wa * a.mg + wb * b.mg
    q.Pg = wa * a.Pg + wb * b.Pg
    q.Tg = wa * a.Tg + wb * b.Tg
    q.ml = wa * a.ml + wb * b.ml
    q.Pl = wa * a.Pl + wb * b.Pl
    q.Tl = wa * a.Tl + wb * b.Tl
    q.ag = wa * a.ag + wb * b.ag
    for d in range(dim):
        set_vel(q, 0, d, wa * vel(a, 0, d) + wb * vel(b, 0, d))
        set_vel(q, 1, d, wa * vel(a, 1, d) + wb * vel(b, 1, d))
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
    """Reverse the momentum component d of both phases, or every component when d < 0."""
    for k in range(2):
        for i in range(dim):
            if d < 0 or i == d:
                set_mom(u, k, i, -mom(u, k, i))


@pk.function
def reverse_velocities(q: Prim, d: int, noslip: int, dim: int) -> None:
    """Reverse the velocity component d of both phases, or every component when noslip == 1."""
    for k in range(2):
        for i in range(dim):
            if noslip == 1 or i == d:
                set_vel(q, k, i, -vel(q, k, i))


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
    """Return the derived output field k (variables of __init__.py); this model has none."""
    return 0.0


@pk.function
def add_cons(F: Cons, D: Cons) -> None:
    """Add the flux D to the flux F."""
    F.mg += D.mg
    F.mgx += D.mgx
    F.mgy += D.mgy
    F.mgz += D.mgz
    F.Eg += D.Eg
    F.ml += D.ml
    F.mlx += D.mlx
    F.mly += D.mly
    F.mlz += D.mlz
    F.El += D.El
    F.ag += D.ag


@pk.function
def store_flux(A: pk.View3D[pk.double], iOct: int, f: int, dim: int, F: Cons, dtdx: float) -> None:
    """Store the flux F times dtdx = dt / h in the face f of the octant iOct of the array A."""
    A[iOct][0][f] = F.mg * dtdx
    A[iOct][1 + dim][f] = F.Eg * dtdx
    A[iOct][2 + dim][f] = F.ml * dtdx
    A[iOct][3 + 2 * dim][f] = F.El * dtdx
    A[iOct][4 + 2 * dim][f] = F.ag * dtdx
    for d in range(dim):
        A[iOct][1 + d][f] = mom(F, 0, d) * dtdx
        A[iOct][3 + dim + d][f] = mom(F, 1, d) * dtdx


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
