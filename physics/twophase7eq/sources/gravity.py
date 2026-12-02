# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""gravity: source ``m_k g`` of the momentum and ``m_k g.V_k`` of the energy of each phase k.

The gravity ``g`` is ``param.gravity_x``, ``param.gravity_y``, ``param.gravity_z`` (parameters of
the model).
"""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)


@pk.function
def source(w: Cons, q: Prim, p: Params, dt: float, dim: int) -> None:
    for d in range(dim):
        g: float = gravity(p, d)
        set_mom(w, 0, d, mom(w, 0, d) + g * q.mg * dt)
        set_mom(w, 1, d, mom(w, 1, d) + g * q.ml * dt)
        w.Eg += g * q.mg * vel(q, 0, d) * dt
        w.El += g * q.ml * vel(q, 1, d) * dt
