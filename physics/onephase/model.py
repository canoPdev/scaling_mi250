# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Kernel functions of the onephase model: states, equation of state, conversions, face states.

This file is compiled into every kernel of the model (``loops.py``), with the option files of the
categories the kernel uses; the option files import it and call its functions.

States (classes ``Prim`` and ``Cons``) and their arrays ``[octant][variable][cell]``, d being the
dimension::

    conservative  0 m, 1 mE, 2..1+d mV
    primitive     0 m, 1 P, 2 T, 3..2+d V

Equation of state: stiffened gas with covolume b and reference energy q (Noble-Abel stiffened gas),
with the specific internal energy e::

    P   = (gamma - 1) (e - q) / (1/m - b) - gamma pinf
    T   = (e - q - (1/m - b) pinf) / Cv
    c^2 = gamma (P + pinf) / (m^2 (1/m - b))

``Params`` (built by ``make_params``) holds the parameters of the model, from the named parameters
``ModelParameters`` (``params`` of ``__init__.py``).
"""
import pykokkos as pk


# =============================================================================
# States, parameters and equation of state
# =============================================================================
# Equation of state and transport coefficients of the fluid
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


# Primitive state: density, pressure, temperature, velocity
@pk.classtype
class Prim:
    def __init__(self, m: float, P: float, T: float, vx: float, vy: float, vz: float):
        self.m: float = m
        self.P: float = P
        self.T: float = T
        self.vx: float = vx
        self.vy: float = vy
        self.vz: float = vz


# Conservative state: density, total energy and momentum per unit volume
@pk.classtype
class Cons:
    def __init__(self, m: float, E: float, mx: float, my: float, mz: float):
        self.m: float = m
        self.E: float = E
        self.mx: float = mx
        self.my: float = my
        self.mz: float = mz


# Parameters of the model, built by make_params
@pk.classtype
class Params:
    def __init__(self, eos: Eos, gravity_x: float, gravity_y: float, gravity_z: float, K: float, lowmach: int):
        self.eos: Eos = eos
        self.gravity_x: float = gravity_x
        self.gravity_y: float = gravity_y
        self.gravity_z: float = gravity_z
        self.K: float = K
        self.lowmach: int = lowmach



@pk.function
def make_params(m: ModelParameters) -> Params:
    """Return the parameters of the model from the named parameters (params of __init__.py)."""
    eos: Eos = Eos(m.eos_gamma, m.eos_q, m.eos_b, m.eos_pinf, m.eos_Cv, m.eos_mu, m.eos_eta, m.eos_kappa)
    return Params(eos, m.gravity_x, m.gravity_y, m.gravity_z, m.K, m.lowmach)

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
    return Prim(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@pk.function
def zero_cons() -> Cons:
    """Return a conservative state with every variable zero."""
    return Cons(0.0, 0.0, 0.0, 0.0, 0.0)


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
def cons_to_prim(w: Cons, p: Params, dim: int) -> Prim:
    """Return the primitive state of the conservative state w."""
    r: Prim = Prim(w.m, 0.0, 0.0, 0.0, 0.0, 0.0)
    ekin: float = 0.0
    for d in range(dim):
        v: float = mom(w, d) / w.m
        set_vel(r, d, v)
        ekin += v * v
    ekin *= 0.5
    eint: float = w.E / w.m - ekin
    r.P = eos_pressure(r.m, eint, p.eos)
    r.T = eos_temperature(r.m, eint, p.eos)
    return r


@pk.function
def prim_to_cons(q: Prim, p: Params, dim: int) -> Cons:
    """Return the conservative state of the primitive state q."""
    w: Cons = Cons(q.m, 0.0, 0.0, 0.0, 0.0)
    ekin: float = 0.0
    for d in range(dim):
        set_mom(w, d, vel(q, d) * q.m)
        ekin += 0.5 * vel(q, d) * vel(q, d)
    eint: float = eos_eint(q.m, q.P, p.eos)
    w.E = q.m * (eint + ekin)
    return w


@pk.function
def total_energy(q: Prim, eos: Eos, dim: int) -> float:
    """Return the total energy per unit volume of the primitive state q."""
    ekin: float = 0.0
    for d in range(dim):
        ekin += 0.5 * q.m * vel(q, d) * vel(q, d)
    return q.m * eos_eint(q.m, q.P, eos) + ekin


# =============================================================================
# Arrays
# =============================================================================
@pk.function
def load_cons(A: pk.View3D[pk.double], iOct: int, ic: int, dim: int) -> Cons:
    """Return the conservative state of the cell ic of the octant iOct of the array A."""
    mz: float = 0.0
    if dim == 3:
        mz = A[iOct][4][ic]
    return Cons(A[iOct][0][ic], A[iOct][1][ic], A[iOct][2][ic], A[iOct][3][ic], mz)


@pk.function
def store_cons(A: pk.View3D[pk.double], iOct: int, ic: int, dim: int, u: Cons) -> None:
    """Store the conservative state u in the cell ic of the octant iOct of the array A."""
    A[iOct][0][ic] = u.m
    A[iOct][1][ic] = u.E
    A[iOct][2][ic] = u.mx
    A[iOct][3][ic] = u.my
    if dim == 3:
        A[iOct][4][ic] = u.mz


@pk.function
def load_prim(A: pk.View3D[pk.double], iOct: int, ic: int, dim: int) -> Prim:
    """Return the primitive state of the cell ic of the octant iOct of the array A."""
    vz: float = 0.0
    if dim == 3:
        vz = A[iOct][5][ic]
    return Prim(A[iOct][0][ic], A[iOct][1][ic], A[iOct][2][ic], A[iOct][3][ic], A[iOct][4][ic], vz)


@pk.function
def store_prim(A: pk.View3D[pk.double], iOct: int, ic: int, dim: int, q: Prim) -> None:
    """Store the primitive state q in the cell ic of the octant iOct of the array A."""
    A[iOct][0][ic] = q.m
    A[iOct][1][ic] = q.P
    A[iOct][2][ic] = q.T
    A[iOct][3][ic] = q.vx
    A[iOct][4][ic] = q.vy
    if dim == 3:
        A[iOct][5][ic] = q.vz


# =============================================================================
# Time step
# =============================================================================
@pk.function
def hyperbolic_inv_dt(q: Prim, p: Params, h: float, dim: int) -> float:
    """Return the inverse stable time step of the hyperbolic fluxes, ``sum_d (c + |V_d|) / h``."""
    eos: Eos = p.eos
    c: float = eos_soundspeed(q.m, q.P, eos)
    V: float = 0.0
    for d in range(dim):
        V += c + pk.fabs(vel(q, d))
    return V / h


# =============================================================================
# Geometry of the problems
# =============================================================================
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
    q.m += 0.5 * s * S[iOct][0][ics]
    q.P += 0.5 * s * S[iOct][1][ics]
    q.T += 0.5 * s * S[iOct][2][ics]
    q.vx += 0.5 * s * S[iOct][3][ics]
    q.vy += 0.5 * s * S[iOct][4][ics]
    if dim == 3:
        q.vz += 0.5 * s * S[iOct][5][ics]


@pk.function
def combine_prim(a: Prim, wa: float, b: Prim, wb: float, dim: int) -> Prim:
    """Return wa a + wb b, variable by variable (state and gradients at a face for the diffusion)."""
    q: Prim = zero_prim()
    q.m = wa * a.m + wb * b.m
    q.P = wa * a.P + wb * b.P
    q.T = wa * a.T + wb * b.T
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
    """Return the derived output field k (variables of __init__.py); this model has none."""
    return 0.0


@pk.function
def add_cons(F: Cons, D: Cons) -> None:
    """Add the flux D to the flux F."""
    F.m += D.m
    F.E += D.E
    F.mx += D.mx
    F.my += D.my
    F.mz += D.mz


@pk.function
def store_flux(A: pk.View3D[pk.double], iOct: int, f: int, dim: int, F: Cons, dtdx: float) -> None:
    """Store the flux F times dtdx = dt / h in the face f of the octant iOct of the array A."""
    A[iOct][0][f] = F.m * dtdx
    A[iOct][1][f] = F.E * dtdx
    A[iOct][2][f] = F.mx * dtdx
    A[iOct][3][f] = F.my * dtdx
    if dim == 3:
        A[iOct][4][f] = F.mz * dtdx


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
