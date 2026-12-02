# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Physics of canoP, written in Python with pykokkos.

canoP (``src/python/Physics.h``) embeds the Python interpreter, calls ``make_physics()`` once per
run, then calls the methods of the returned object with numpy arrays on the memory of canoP (no
copy), indexed ``[octant][variable][cell]`` with ``cell = i + n (j + n k)``.

Contents of the package:

- ``<model>/``: one directory per model, chosen by ``simulation.model``: ``__init__.py`` (variables
  and parameters of the model), ``model.py`` (states, equation of state, conversions,
  reconstruction, walls) and one directory per category of option of the input file, with one file
  per value: ``initial_conditions``, ``boundary_conditions``, ``refine_conditions``,
  ``hyperbolic_fluxes``, ``diffusion_fluxes``, ``sources``, ``relaxations``. A new file adds a value
  of the option, a new directory adds a model. The ``__init__.py`` of each category documents the
  functions that its files define.
- ``loops.py``: the kernels launched by canoP (loops over the cells, faces and octants), written
  once for every model.
- ``common.py``: options and parameters of a run, assembly of the file of each kernel (``model.py``,
  option files and loop) and launch of the kernels.
- ``jit.py``: compilation of the kernels by a direct call of the compiler with a precompiled header,
  instead of a CMake project per kernel (about 10 s per kernel instead of 3 min on a shared file
  system).

pykokkos uses the Kokkos runtime of canoP (same shared library): canoP initializes and finalizes
Kokkos, so pykokkos must not finalize it when the interpreter exits.
"""
import atexit
import gc
import os

import pykokkos as pk
import pykokkos.core.module_setup as _module_setup

# Cache of the kernels compiled by pykokkos, shared by the runs: $CANOP_PYKOKKOS_CACHE, else ./.pykokkos
_module_setup.BASE_DIR = os.environ.get("CANOP_PYKOKKOS_CACHE", os.path.abspath(".pykokkos"))

# Faster compilation of the kernels (jit.py: compiler called directly, precompiled header)
from physics import jit as _jit  # noqa: E402

_jit.install()

# canoP finalizes Kokkos, not pykokkos
atexit.unregister(pk.finalize)
atexit.unregister(pk.cleanup)

_objects = []


def _check(model):
    from physics.common import models
    if model not in models():
        raise ValueError("simulation.model = %s: no directory physics/%s (models: %s)"
                         % (model, model, ", ".join(models())))


def model_names():
    """Return the models: the directories of physics/ that contain a model.py."""
    from physics.common import models
    return models()


def list_options(model, dim):
    """Return the options of a model and their valid values, [(option, values)] (canoP --list)."""
    from physics.common import list_options as options
    _check(model)
    return options(model, dim)


def make_physics(model, dim, bx, xmin, length, periodic, scaling):
    """Return the physics of a model for a run (common.Physics), on the domain [xmin, xmin + length]."""
    from physics.common import Physics
    _check(model)
    physics = Physics(model, dim, bx, list(xmin), list(length), list(periodic), scaling)
    _objects.append(physics)
    return physics


def shutdown():
    """Release the pykokkos views before canoP finalizes Kokkos."""
    _objects.clear()
    gc.collect()
    pk.cleanup()
    gc.collect()
