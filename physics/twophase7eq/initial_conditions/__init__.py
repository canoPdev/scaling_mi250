# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Initial conditions: one file per value of ``physics.initial_condition``.

An initial condition file defines:

- ``params(dim)``: the parameters of the option, a dictionary ``{name: value}`` read from the input
  file. The kernels read them as ``ip.<name>`` (class ``ICParameters``); the names must not depend
  on the input file.
- ``initial_state(x, y, z, ip, domain, dim) -> Prim``: the primitive state at the cell centre
  ``(x, y, z)`` (``z = 0`` in 2D). ``domain`` holds the lower corner (``domain[0:3]``) and the
  lengths (``domain[3:6]``) of the domain. The kernel converts the state to conservative variables
  with ``prim_to_cons`` of ``model.py``.
"""
