# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Hyperbolic fluxes: one file per value of ``physics.hyperbolic_flux`` (or ``none``).

A hyperbolic flux file defines:

- ``riemann(qL, qR, uL, uR, p, dim, GL, GR)``: adds to ``GL`` and ``GR`` (zero at the call) the
  numerical flux of a face seen by its left and right cells. The states are rotated so that the
  normal of the face is x: ``qL`` and ``qR`` are the reconstructed primitive face states (with the
  wall treatment at the faces of the domain), ``uL`` and ``uR`` the conservative states of the two
  cells, loaded only for a model with non-conservative products (``variables`` of ``__init__.py``).
  A conservative model fills ``GL`` only.

The kernel rotates the fluxes back and multiplies them by ``dt / h``. The stable time step of the
hyperbolic fluxes is ``hyperbolic_inv_dt`` of ``model.py``.
"""
