# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Diffusion fluxes: one file per value of ``physics.diffusion_flux`` (or ``none``).

A diffusion flux file defines:

- ``diffusion_flux(p, q, g0, g1, g2, dim, F)``: adds to ``F`` the diffusion flux of a face along its
  normal. The states are rotated so that the normal of the face is x: ``q`` is the primitive state
  at the face (mean of the two cells), ``g0``, ``g1``, ``g2`` the unlimited gradients of the
  primitive variables at the face along x, y, z (``g0`` the difference of the two cells over ``h``,
  ``g1`` and ``g2`` the mean of their centred differences). The kernel adds the flux to the left and
  right hyperbolic fluxes.
- ``inv_dt(q, p, h, dim) -> float``: the inverse of the stable time step of the diffusion for a cell
  of primitive state ``q`` and size ``h``.

The time step is ``simulation.cfl`` divided by the max over the cells of the inverse time steps of
the hyperbolic and diffusion fluxes.
"""
