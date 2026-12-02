# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Rate sources: one file per value of ``physics.source`` (or ``none``).

A source file defines:

- ``source(w, q, p, dt, dim)``: adds ``dt S(q)`` to the conservative state ``w`` of a cell, ``q``
  being the primitive state at the beginning of the stage. It applies at each stage of the time
  integration, after the update by the fluxes.
"""
