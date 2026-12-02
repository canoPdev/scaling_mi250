# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Boundary conditions: one file per value of ``physics.boundary_condition``.

The faces of the domain are numbered ``face = 2 d + s`` for the direction ``d`` (0 x, 1 y, 2 z) and
the side ``s`` (0 lower, 1 upper): 0 xmin, 1 xmax, 2 ymin, 3 ymax, 4 zmin, 5 zmax. A boundary
condition file defines:

- ``params(dim)``: the parameters of the option, a dictionary ``{name: value}`` read from the input
  file. The kernels read them as ``bp.<name>`` (class ``BCParameters``); the names must not depend
  on the input file.
- ``ghost_state(face, xout, xa, ya, za, h, uadj, umirror, bp, p, dim) -> Cons``: the conservative
  state of a cell of an octant outside the domain, across ``face``. ``xout`` is the x coordinate of
  the outside cell; ``(xa, ya, za)`` and ``h`` are the centre and size of the inside cell adjacent
  to the face and ``uadj`` its state; ``umirror`` is the state of the inside cell mirrored through
  the face.
- ``wall_kind(face, x, y, z, h, bp, dim) -> int``: the treatment of the face of the domain next to
  the inside cell of centre ``(x, y, z)`` and size ``h``. It applies to the face states of the
  hyperbolic flux (``wall_face_state`` of ``model.py``) and to the gradients of the diffusion flux
  (``wall_gradient``): 0 none (the ghost cells act as inner cells), 1 reflective wall, 2 no-slip
  wall, 3 outflow, 4 imposed state (the state of the ghost cell), 5 imposed pressure (the
  reconstructed face state of the ghost cell).
"""
