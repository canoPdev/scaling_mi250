# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Refinement criteria: one file per value of ``physics.refine_condition``.

A refinement criterion file defines:

- ``NEEDS_PRIMITIVE``: True when ``indicator`` reads the primitive variables ``Qg``; canoP computes
  them before the refinement only in that case (True when the file does not define it).
- ``indicator(Ug, Qg, iOct, ia, ib, dim) -> float``: the refinement indicator between the cell
  ``ia`` of the octant ``iOct`` and its neighbour ``ib``, indices in the ghosted blocks (``bx + 4``
  cells per side) of the conservative variables ``Ug`` and of the primitive variables ``Qg``.
  ``scalar_gradient`` of ``model.py`` gives the relative jump of a scalar, in [0, 1].

An octant is refined when the indicator of one of its cells with one of its neighbours exceeds
``amr.epsilon_refine``, and coarsened when none reaches ``amr.epsilon_coarsen``, within the levels
allowed by the AMR settings.
"""
