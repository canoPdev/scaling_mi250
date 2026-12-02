# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Instantaneous relaxations: one file per value of ``physics.relaxation`` (or ``none``).

A relaxation file defines:

- ``relaxation(w, qn, p, dim)``: replaces the conservative state ``w`` of a cell by its projection
  on the equilibrium, ``qn`` being the primitive state of ``w``. It applies once per time step,
  after the time integration.
"""
