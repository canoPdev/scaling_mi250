# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""gravity: source ``m g`` of the momentum and ``m g.V`` of the energy, ``m = mg + ml``.

The gravity ``g`` is ``param.gravity_x``, ``param.gravity_y``, ``param.gravity_z`` (parameters of
the model).
"""
import pykokkos as pk

from ..model import *  # noqa: F401,F403 (states and physics of the model)


@pk.function
def source(w: Cons, q: Prim, p: Params, dt: float, dim: int) -> None:
    m: float = q.mg + q.ml
    for d in range(dim):
        set_mom(w, d, mom(w, d) + gravity(p, d) * m * dt)
        w.E += gravity(p, d) * m * vel(q, d) * dt
