# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Host side of the physics: options and parameters of a run, assembly and launch of the kernels.

An option of the section ``[physics]`` of the input file names a file of the model:
``physics.initial_condition = blast`` is ``<model>/initial_conditions/blast.py``,
``physics.hyperbolic_flux = hllc`` is ``<model>/hyperbolic_fluxes/hllc.py``. A new file is a new
value of the option; nothing else changes.

pykokkos compiles a kernel with the functions and classes of its own file only, so the file of each
kernel of a model is assembled from ``<model>/model.py``, every option file of the categories that
the kernel uses and its loop in ``loops.py``, and written to
``<cache>/sources/<model>/<kernel>_<hash>.py``. The functions of each option file get a suffix
(``initial_state`` of ``blast.py`` becomes ``initial_state_ic_blast``), and dispatch functions
written here call the option of the run, given to the kernel as an index. A kernel is compiled at
its first launch and kept in the cache for the next runs; it is compiled again when its assembled
file changes.

Parameters: ``params(dim)`` of ``<model>/__init__.py`` and of the initial and boundary condition
files return a dictionary ``{name: value}``. The kernels read the values by name through the classes
``ModelParameters``, ``ICParameters`` (``ICParameters_<option>`` in the file of a kernel) and
``BCParameters``, generated from these names by ``parameters_class``: ``mp.gravity_x``,
``ip.radius``, ``bp.P0``, ... The names must not depend on the input file, since the classes of
every option are compiled into the kernels.
"""
import ast
import contextlib
import fcntl
import hashlib
import importlib
import importlib.util
import os
import re
import sys
import traceback

import numpy as np
import pykokkos as pk
import pykokkos.core.module_setup as _module_setup

from physics import jit as _jit

try:
    import canop_cpp as _settings  # in canoP: the parameters read are recorded by its Settings
except ImportError:  # outside canoP (tests): defaults only
    _settings = None

AXES = "xyz"
HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = HERE  # one directory per model, with its model.py


def get_real(section, key, default):
    """Return the real parameter section.key of the input file (default outside canoP)."""
    return _settings.get_real(section, key, default) if _settings else default


def get_int(section, key, default):
    """Return the integer parameter section.key of the input file (default outside canoP)."""
    return _settings.get_int(section, key, default) if _settings else default


def get_string(section, key, default):
    """Return the string parameter section.key of the input file (default outside canoP)."""
    return _settings.get_string(section, key, default) if _settings else default


# =============================================================================
# Models and their options: the files of <model>/<category>/
# =============================================================================
def models():
    """Return the models: the directories of physics/ that contain a model.py."""
    return sorted(m for m in os.listdir(MODELS_DIR) if os.path.isfile(os.path.join(MODELS_DIR, m, "model.py")))


def options(model, category):
    """Return the names of the options of a category: the files of <model>/<category>/."""
    directory = os.path.join(MODELS_DIR, model, category)
    if not os.path.isdir(directory):
        return []
    return sorted(f[:-3] for f in os.listdir(directory) if f.endswith(".py") and not f.startswith("_"))


def find_option(model, category, name):
    """Return name if <model>/<category>/<name>.py exists, else None."""
    return name if name in options(model, category) else None


def select(model, categories, key, default, optional):
    """Return the option physics.<key> as (category, name), or None for "none" when optional.

    Raise ValueError, with the valid values, when no file of the categories has this name.
    """
    name = get_string("physics", key, default)
    if optional and name == "none":
        return None
    for category in categories:
        found = find_option(model, category, name)
        if found:
            return category, found
    valid = (["none"] if optional else []) + [o for c in categories for o in options(model, c)]
    raise ValueError("physics.%s = %s is not available for the model %s (valid values: %s; a new value is a file "
                     "physics/%s/%s/<name>.py)" % (key, name, model, ", ".join(valid), model, categories[0]))


def variables(model, dim):
    """Return the variables of a model (``variables`` of its ``__init__.py``) with its output fields.

    ``fields`` lists ``(name, kind, index)``: the conservative variables (kind 0), the primitive
    variables of another name (kind 1) and the derived fields (kind 2).
    """
    v = dict(importlib.import_module("physics." + model).variables(dim))
    fields = [(n, 0, i) for i, n in enumerate(v["conservative"])]
    fields += [(n, 1, i) for i, n in enumerate(v["primitive"]) if n not in v["conservative"]]
    fields += [(n, 2, i) for i, n in enumerate(v.get("derived", []))]
    v["fields"] = fields
    return v


def list_options(model, dim):
    """Return the options of a model and their valid values, [(option, values)] (canoP --list)."""
    def names(*categories, none=False):
        return ", ".join((["none"] if none else []) + [o for c in categories for o in options(model, c)])
    return [("physics.initial_condition", names("initial_conditions")),
            ("physics.boundary_condition", names("boundary_conditions")),
            ("physics.refine_condition", names("refine_conditions")),
            ("physics.hyperbolic_flux", names("hyperbolic_fluxes", none=True)),
            ("physics.diffusion_flux", names("diffusion_fluxes", none=True)),
            ("physics.relaxation", names("relaxations", none=True)),
            ("physics.source", names("sources", none=True)),
            ("io.write_variables", ", ".join(f[0] for f in variables(model, dim)["fields"]))]


def _is_pk(node, text):
    return isinstance(node, (ast.FunctionDef, ast.ClassDef)) and any(
        ast.get_source_segment(text, d).startswith("pk.") for d in node.decorator_list)


def option_host(model, category, name):
    """Return the namespace of the host side of an option file (``params``, ``NEEDS_PRIMITIVE``).

    The file is executed without its pykokkos functions and classes and without its relative
    imports: the classes that its kernels use (``Prim``, ``ICParameters``, ...) exist only in the
    file of a kernel.
    """
    path = option_path(model, category, name)
    with open(path, encoding="utf-8") as f:
        text = f.read()
    tree = ast.parse(text, filename=path)
    tree.body = [n for n in tree.body if not _is_pk(n, text) and not (isinstance(n, ast.ImportFrom) and n.level > 0)]
    namespace = {"__name__": "physics_option_%s_%s_%s" % (model, category, name), "__file__": path}
    exec(compile(tree, path, "exec"), namespace)  # pylint: disable=exec-used
    return namespace


@contextlib.contextmanager
def _defaults():
    """Read the parameters with their default values, without recording them in the run."""
    global _settings
    saved, _settings = _settings, None
    try:
        yield
    finally:
        _settings = saved


def parameter_names(model, category, name, dim):
    """Return the parameters of an option with their default values (the fields of its class)."""
    host = option_host(model, category, name)
    if "params" not in host:
        return {}
    with _defaults():
        return host["params"](dim)


def option_path(model, category, name):
    """Return the path of the file <model>/<category>/<name>.py."""
    return os.path.join(MODELS_DIR, model, category, name + ".py")


# =============================================================================
# Views
# =============================================================================
_memory_space = []


def memory_space():
    """Return the memory space of the arrays of canoP: pk.HostSpace, or pk.CudaSpace (pk.HIPSpace) on a GPU.

    pykokkos uses the views of this space in the kernels as they are (no copy).
    """
    if not _memory_space:
        name = getattr(_settings, "memory_space", lambda: "HostSpace")()
        _memory_space.append(getattr(pk, name))
    return _memory_space[0]


_views = {}


def view(a, dtype=np.float64):
    """Return a pykokkos view on an array of canoP, given as a numpy array on its memory.

    No copy is made; on a GPU the memory is device memory, never read here. canoP gives a new numpy
    array at each call, on the same memory until the mesh changes, so the view of the same memory
    (address, shape, type) is reused. Neither the numpy array nor the view owns the memory: a view
    kept here keeps nothing alive.
    """
    assert a.dtype == dtype, (a.dtype, dtype)
    key = (a.__array_interface__["data"][0], a.shape, a.dtype.char)
    v = _views.get(key)
    if v is None:
        assert a.flags["C_CONTIGUOUS"], a.flags
        if len(_views) >= 64:  # views of previous meshes
            _views.clear()
        v = _views[key] = pk.array(a, space=memory_space(), layout=pk.LayoutRight)
    return v


def device_array(values, dtype):
    """Return a small host array (parameters, options) copied once into the memory of the kernels."""
    a = np.ascontiguousarray(values, dtype=dtype)
    if memory_space() is not pk.HostSpace:
        a = _settings.device_copy(a)
    return pk.array(a, space=memory_space(), layout=pk.LayoutRight)


def params_view(values):
    """Return a view of the values of parameters, copied once ([0.0] when there are none)."""
    return device_array([float(v) for v in values] or [0.0], np.float64)


def parameters_class(cls, function, view_name, params):
    """Return the sources of a class of named parameters and of the function that reads it.

    The class ``cls`` has one field per entry of ``params`` ``{name: value}``: int for an int value
    (not a bool), float otherwise. The pykokkos function ``function(view_name)`` builds it from the
    view of the values, in the order of ``params``.
    """
    fields = ([(k, "int" if isinstance(v, int) and not isinstance(v, bool) else "float") for k, v in params.items()]
              or [("unused", "float")])
    init = ", ".join("%s: %s" % f for f in fields)
    body = "\n".join("        self.%s: %s = %s" % (k, t, k) for k, t in fields)
    reads = ", ".join(("int(%s[%d])" if t == "int" else "%s[%d]") % (view_name, i) for i, (_, t) in enumerate(fields))
    return ["@pk.classtype\nclass %s:\n    def __init__(self, %s):\n%s" % (cls, init, body),
            "@pk.function\ndef %s(%s: pk.View1D[pk.double]) -> %s:\n    return %s(%s)"
            % (function, view_name, cls, cls, reads)]


# =============================================================================
# Files of the kernels
# =============================================================================
class Piece(str):
    """Source of a pykokkos function or class, with its origin (file, first line).

    The origin lets jit.py report the errors of pykokkos at the lines of the files of the physics.
    """
    origin = None


def _piece(src, origin):
    piece = Piece(src)
    piece.origin = origin
    return piece


def entities(path, rename=None):
    """Return the pykokkos functions and classes of a file, without its imports and its host side.

    The functions named in ``rename`` ``{old: new}`` are renamed.
    """
    with open(path, encoding="utf-8") as f:
        text = f.read()
    lines = text.split("\n")
    res = []
    for node in ast.parse(text, filename=path).body:
        if _is_pk(node, text):
            start = min([node.lineno] + [d.lineno for d in node.decorator_list]) - 1
            src = "\n".join(lines[start:node.end_lineno])
            for old, new in (rename or {}).items():
                src = re.sub(r"\bdef %s\(" % old, "def %s(" % new, src)
            res.append(_piece(src, (path, start + 1)))
    return res


def option_entities(path, suffix, classes=None):
    """Return the pykokkos functions and classes of an option file, renamed for the file of a kernel.

    Its functions become ``<function>_<suffix>`` (definitions and calls), its classes are renamed by
    ``classes`` ``{old: new}``.
    """
    with open(path, encoding="utf-8") as f:
        text = f.read()
    functions = [n.name for n in ast.parse(text, filename=path).body
                 if _is_pk(n, text) and isinstance(n, ast.FunctionDef)]
    res = []
    for piece in entities(path):
        src = piece
        for name in functions:
            src = re.sub(r"\b%s(?=\()" % name, "%s_%s" % (name, suffix), src)
        for old, new in (classes or {}).items():
            src = re.sub(r"\b%s\b" % old, new, src)
        res.append(_piece(src, piece.origin))
    return res


def loop(names):
    """Return the functions of loops.py named in names, in this order."""
    path = os.path.join(HERE, "loops.py")
    with open(path, encoding="utf-8") as f:
        text = f.read()
    lines = text.split("\n")
    found = {}
    for node in ast.parse(text, filename=path).body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            start = min([node.lineno] + [d.lineno for d in node.decorator_list]) - 1
            found[node.name] = _piece("\n".join(lines[start:node.end_lineno]), (path, start + 1))
    return [found[n] for n in names]


# Functions of loops.py used by one kernel only
_LOOP_HELPERS = {"fluxes_kernel": ["face_gradient"]}


def kernel_source(model, kernel, classes, parts, glue):
    """Return the file of a kernel and the segments of its lines that come from the files of the physics.

    The file holds the classes of named parameters, ``model.py``, the option files (``parts``:
    ``(title, pieces)``), the dispatch functions ``glue`` and the loop of the kernel. A segment is
    ``(first line, last line, file, line in the file of the first one)``.
    """
    blocks = [("named parameters (common.parameters_class)", list(classes)),
              ("%s/model.py" % model, entities(os.path.join(MODELS_DIR, model, "model.py")))]
    for title, pieces in parts:
        blocks.append(("%s/%s" % (model, title), pieces))
    if glue:
        blocks.append(("calls of the options of the run (common.Physics)", list(glue)))
    blocks.append(("loops.py", loop(["cell_index", "bit"] + _LOOP_HELPERS.get(kernel, []) + [kernel])))
    text = ('"""The kernel %s of the model %s, assembled by physics.common.kernel_module (generated:\n'
            'edit the files of the model and loops.py)."""\nimport math\n\nimport pykokkos as pk\n\n\n'
            % (kernel, model))
    segments = []
    for title, pieces in blocks:
        text += "# %s\n# %s\n# %s\n" % ("=" * 77, title, "=" * 77)
        for k, piece in enumerate(pieces):
            if k:
                text += "\n\n\n"
            origin = getattr(piece, "origin", None)
            if origin:
                first = text.count("\n") + 1
                segments.append((first, first + piece.count("\n"), origin[0], origin[1]))
            text += piece
        text += "\n\n\n"
    return text.rstrip("\n") + "\n", segments


def kernel_module(model, kernel, classes, parts=(), glue=()):
    """Return the workunit of a kernel, from its file ``<cache>/sources/<model>/<kernel>_<hash>.py``.

    The name of the file holds the hash of its content, so runs with other options never change it.
    """
    text, segments = kernel_source(model, kernel, classes, parts, glue)
    digest = hashlib.sha1(text.encode()).hexdigest()[:16]
    directory = os.path.join(_module_setup.BASE_DIR, "sources", model)
    path = os.path.join(directory, "%s_%s.py" % (kernel, digest))
    _jit.register_source(path, segments)
    if not os.path.exists(path):
        os.makedirs(directory, exist_ok=True)
        tmp = "%s.%d.tmp" % (path, os.getpid())
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    name = "physics_kernel_%s_%s_%s" % (model, kernel, digest)
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:  # noqa: BLE001  (reported at the lines of the files of the physics)
            del sys.modules[name]
            raise _jit.PhysicsSourceError(_jit.translate_locations(traceback.format_exc())) from None
    return getattr(sys.modules[name], kernel)


# =============================================================================
# Launch of the kernels
# =============================================================================
@contextlib.contextmanager
def _file_lock(path):
    """Hold an exclusive lock on a file, shared by the processes of a run (MPI) and of the tests.

    POSIX locks are shared by the nodes on GPFS.
    """
    with open(path, "w", encoding="utf-8") as lock:
        fcntl.lockf(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.lockf(lock, fcntl.LOCK_UN)


_launched = set()


def _first_launch(workunit, launch):
    """Launch a kernel; its first launch in the process compiles it, once for all the processes.

    pykokkos compiles a kernel at its first launch, in the cache directory shared by the processes.
    The first launch of each kernel in a process holds the lock of its file, so that the processes
    compile it once and never load a kernel being compiled; the next launches use the kernel loaded
    in memory. The errors of pykokkos are raised as ``jit.PhysicsSourceError``.
    """
    if workunit in _launched:
        return launch()
    with _file_lock(workunit.__code__.co_filename + ".lock"):
        try:
            res = launch()
        except _jit.PhysicsSourceError as error:  # its message only, without the traceback in pykokkos
            raise _jit.PhysicsSourceError(str(error)) from None
        except _jit.TRANSLATION_ERRORS as error:
            raise _jit.PhysicsSourceError("pykokkos cannot translate the physics:\n" + str(error)) from None
        except SystemExit:  # pykokkos stops without message after printing its errors
            raise RuntimeError("pykokkos stopped at the compilation of %s (see the messages above)"
                               % workunit.__name__) from None
    _launched.add(workunit)
    return res


def run(n, workunit, **kwargs):
    """Run pk.parallel_for over n work items."""
    return _first_launch(workunit, lambda: pk.parallel_for(n, workunit, **kwargs))


def run_teams(league, team_size, workunit, **kwargs):
    """Run pk.parallel_for over league teams of team_size threads (pk.AUTO: chosen by Kokkos)."""
    return _first_launch(workunit, lambda: pk.parallel_for(pk.TeamPolicy(league, team_size), workunit, **kwargs))


def reduce_max(n, workunit, **kwargs):
    """Return the max reduced by pk.parallel_reduce over n work items."""
    return _first_launch(workunit, lambda: pk.parallel_reduce(n, workunit, reducer=pk.Max, **kwargs))


# Dispatch functions generated for the options of the run
def _function(signature, body):
    return "@pk.function\ndef %s:\n%s" % (signature, "\n".join("    " + line for line in (body or ["pass"])))


def _switch(index, cases, indent="    "):
    """Return the lines of an if/elif chain on index, one branch per case {k: lines}."""
    lines = []
    for i, (k, body) in enumerate(cases.items()):
        lines.append("%s %s == %d:" % ("if" if i == 0 else "elif", index, k))
        lines += [indent + line for line in body]
    return lines


# Categories of options: {directory: suffix of the renamed functions}
CATEGORIES = {"initial_conditions": "ic", "boundary_conditions": "bc", "refine_conditions": "refine",
              "hyperbolic_fluxes": "hyp", "diffusion_fluxes": "diff", "sources": "src", "relaxations": "relax"}
# State and gradients at a face given to diffusion_flux (loops.fluxes_kernel)
_GRADIENTS = "q: Prim, g0: Prim, g1: Prim, g2: Prim"
_GRADIENT_NAMES = "q, g0, g1, g2"


class Physics:
    """Physics of a model for a run: options of the input file, parameters and kernels.

    canoP calls its methods through ``src/python/Physics.h``.
    """

    def __init__(self, model, dim, bx, xmin, length, periodic, scaling):
        self.model = model
        self.dim = dim
        self.bx = bx
        self.xmin = xmin
        self.length = length
        self.scaling = scaling
        self.ncells = bx**dim
        # Mesh, given by canoP after each change (update_mesh)
        self.num_owned = self.num_all = self.first_outside = self.num_outside = 0
        self.centers = self.dx = self.level = self.border = self.bc_in = self.bc_faces = None
        self.domain = params_view(list(xmin) + list(length))
        self.periodic = device_array([1 if periodic[d] else 0 for d in range(3)], np.int32)
        self.space_order = get_int("simulation", "space_order", 1)
        # Variables and named parameters of the model: {name: value}
        self.vars = variables(model, dim)
        self.model_params = importlib.import_module("physics." + model).params(dim)
        self.options = {c: options(model, c) for c in CATEGORIES}

        # Options of the run: index of the file in its category, from 1 for the categories that accept
        # "none" (0), from 0 for the others
        def index(selection, category, first):
            if selection is None or selection[0] != category:
                return 0
            return self.options[category].index(selection[1]) + first

        hyperbolic = select(model, ["hyperbolic_fluxes"], "hyperbolic_flux", "none", True)
        self.hyperbolic = index(hyperbolic, "hyperbolic_fluxes", 1)
        diffusion = select(model, ["diffusion_fluxes"], "diffusion_flux", "none", True)
        self.diffusion = index(diffusion, "diffusion_fluxes", 1)
        self.source = index(select(model, ["sources"], "source", "none", True), "sources", 1)
        self.relaxation = index(select(model, ["relaxations"], "relaxation", "none", True), "relaxations", 1)
        initial = select(model, ["initial_conditions"], "initial_condition", "none", False)
        boundary = select(model, ["boundary_conditions"], "boundary_condition", "neuman", False)
        refine = select(model, ["refine_conditions"], "refine_condition", "any_gradient", False)
        self.initial = index(initial, "initial_conditions", 0)
        self.boundary = index(boundary, "boundary_conditions", 0)
        self.criterion = index(refine, "refine_conditions", 0)
        self.eps_refine = get_real("amr", "epsilon_refine", 0.01)
        self.eps_coarsen = get_real("amr", "epsilon_coarsen", 0.001)

        # Named parameters of the options of the run: {name: value}
        ic = option_host(model, "initial_conditions", initial[1])
        self.ic_params = ic["params"](dim) if "params" in ic else {}
        bc = option_host(model, "boundary_conditions", boundary[1])
        self.bc_params = bc["params"](dim) if "params" in bc else {}
        self.refine_primitive = option_host(model, "refine_conditions", refine[1]).get("NEEDS_PRIMITIVE", True)

        # Their values, given to the kernels and read through the classes of named parameters
        self.par = params_view(self.model_params.values())
        self.ppar = params_view(self.ic_params.values())
        self.bpar = params_view(self.bc_params.values())

        # Kernels: model.py, every option file of their categories and their loop
        self.K = self._kernels(initial[1], boundary[1])

    def _parts(self, category):
        """Return the option files of a category as (title, renamed functions and classes)."""
        short = CATEGORIES[category]
        classes = {"initial_conditions": "ICParameters", "boundary_conditions": "BCParameters"}.get(category)
        res = []
        for name in self.options[category]:
            renamed = {classes: "%s_%s" % (classes, name)} if classes else None
            res.append(("%s/%s.py" % (category, name),
                        option_entities(option_path(self.model, category, name), "%s_%s" % (short, name), renamed)))
        return res

    def _option_classes(self, category, cls, function, view_name, selected, values):
        """Return the classes of named parameters of every option of a category.

        The names of the parameters of the option of the run must be those of its defaults.
        """
        res = []
        for name in self.options[category]:
            names = parameter_names(self.model, category, name, self.dim)
            if name == selected and list(names) != list(values):
                raise ValueError("physics/%s/%s/%s.py: the names of params depend on the input file (%s, %s)"
                                 % (self.model, category, name, list(names), list(values)))
            res += parameters_class("%s_%s" % (cls, name), "%s_%s" % (function, name), view_name, names)
        return res

    def _kernels(self, initial, boundary):
        """Assemble and load the kernels of the model: {name: workunit}."""
        m = self.model
        o = self.options
        model = parameters_class("ModelParameters", "model_parameters", "par", self.model_params)
        ic = self._option_classes("initial_conditions", "ICParameters", "ic_parameters", "ppar", initial,
                                  self.ic_params)
        bc = self._option_classes("boundary_conditions", "BCParameters", "bc_parameters", "bpar", boundary,
                                  self.bc_params)

        # Dispatch to the option of the run, by its index
        initial_state = _function(
            "initial_state(initial: int, x: float, y: float, z: float, ppar: pk.View1D[pk.double], "
            "domain: pk.View1D[pk.double], dim: int) -> Prim",
            ["q: Prim = zero_prim()"] + _switch("initial", {
                k: ["ip%d: ICParameters_%s = ic_parameters_%s(ppar)" % (k, n, n),
                    "q = initial_state_ic_%s(x, y, z, ip%d, domain, dim)" % (n, k)]
                for k, n in enumerate(o["initial_conditions"])}) + ["return q"])
        ghost_state = _function(
            "ghost_state(boundary: int, face: int, xout: float, xa: float, ya: float, za: float, h: float, "
            "uadj: Cons, umirror: Cons, bpar: pk.View1D[pk.double], p: Params, dim: int) -> Cons",
            ["u: Cons = umirror"] + _switch("boundary", {
                k: ["bp%d: BCParameters_%s = bc_parameters_%s(bpar)" % (k, n, n),
                    "u = ghost_state_bc_%s(face, xout, xa, ya, za, h, uadj, umirror, bp%d, p, dim)" % (n, k)]
                for k, n in enumerate(o["boundary_conditions"])}) + ["return u"])
        wall_kind = _function(
            "wall_kind(boundary: int, face: int, x: float, y: float, z: float, h: float, bpar: pk.View1D[pk.double], "
            "dim: int) -> int",
            ["kind: int = 0"] + _switch("boundary", {
                k: ["bp%d: BCParameters_%s = bc_parameters_%s(bpar)" % (k, n, n),
                    "kind = wall_kind_bc_%s(face, x, y, z, h, bp%d, dim)" % (n, k)]
                for k, n in enumerate(o["boundary_conditions"])}) + ["return kind"])
        riemann = _function(
            "riemann(hyperbolic: int, qL: Prim, qR: Prim, uL: Cons, uR: Cons, p: Params, dim: int, GL: Cons, "
            "GR: Cons) -> None",
            _switch("hyperbolic", {k + 1: ["riemann_hyp_%s(qL, qR, uL, uR, p, dim, GL, GR)" % n]
                                   for k, n in enumerate(o["hyperbolic_fluxes"])}))
        diffusion_flux = _function(
            "diffusion_flux(diffusion: int, p: Params, %s, dim: int, F: Cons) -> None" % _GRADIENTS,
            _switch("diffusion", {k + 1: ["diffusion_flux_diff_%s(p, %s, dim, F)" % (n, _GRADIENT_NAMES)]
                                  for k, n in enumerate(o["diffusion_fluxes"])}))
        diffusion_inv_dt = _function(
            "diffusion_inv_dt(diffusion: int, q: Prim, p: Params, h: float, dim: int) -> float",
            ["res: float = -1.0"] + _switch("diffusion", {k + 1: ["res = inv_dt_diff_%s(q, p, h, dim)" % n]
                                                          for k, n in enumerate(o["diffusion_fluxes"])})
            + ["return res"])
        inv_dt = _function(
            "inv_dt(hyperbolic: int, diffusion: int, q: Prim, p: Params, h: float, dim: int) -> float",
            ["invdt: float = -1.0",
             "if hyperbolic != 0:", "    invdt = pk.fmax(invdt, hyperbolic_inv_dt(q, p, h, dim))",
             "if diffusion != 0:", "    invdt = pk.fmax(invdt, diffusion_inv_dt(diffusion, q, p, h, dim))",
             "return invdt"])
        sources = _function(
            "sources(source: int, w: Cons, q: Prim, p: Params, dt: float, dim: int) -> None",
            _switch("source", {k + 1: ["source_src_%s(w, q, p, dt, dim)" % n] for k, n in enumerate(o["sources"])}))
        relaxations = _function(
            "relaxations(relaxation: int, w: Cons, p: Params, dim: int) -> None",
            ["qn: Prim = cons_to_prim(w, p, dim)"]
            + _switch("relaxation", {k + 1: ["relaxation_relax_%s(w, qn, p, dim)" % n]
                                     for k, n in enumerate(o["relaxations"])}))
        indicator = _function(
            "indicator(criterion: int, Ug: pk.View3D[pk.double], Qg: pk.View3D[pk.double], iOct: int, ia: int, "
            "ib: int, dim: int) -> float",
            ["eps: float = 0.0"] + _switch("criterion", {
                k: ["eps = indicator_refine_%s(Ug, Qg, iOct, ia, ib, dim)" % n]
                for k, n in enumerate(o["refine_conditions"])}) + ["return eps"])

        nonconservative = _function("nonconservative() -> int",
                                    ['"""the left and right fluxes of a face differ (variables of __init__.py)"""',
                                     "return %d" % (1 if self.vars["nonconservative"] else 0)])
        diffusion = self._parts("diffusion_fluxes")
        boundaries = self._parts("boundary_conditions")
        return {
            "fields_kernel": kernel_module(m, "fields_kernel", model),
            "cons_to_prim_kernel": kernel_module(m, "cons_to_prim_kernel", model),
            "inv_dt_kernel": kernel_module(m, "inv_dt_kernel", model, diffusion, [diffusion_inv_dt, inv_dt]),
            "initial_condition_kernel": kernel_module(m, "initial_condition_kernel", model + ic,
                                                      self._parts("initial_conditions"), [initial_state]),
            "boundary_kernel": kernel_module(m, "boundary_kernel", model + bc, boundaries, [ghost_state]),
            "fluxes_kernel": kernel_module(m, "fluxes_kernel", model + bc,
                                           boundaries + self._parts("hyperbolic_fluxes") + diffusion,
                                           [nonconservative, wall_kind, riemann, diffusion_flux]),
            "refine_kernel": kernel_module(m, "refine_kernel", model, self._parts("refine_conditions"), [indicator]),
            "sources_kernel": kernel_module(m, "sources_kernel", model, self._parts("sources"), [sources]),
            "relaxations_kernel": kernel_module(m, "relaxations_kernel", model, self._parts("relaxations"),
                                                [relaxations])}

    # ---- Interface with canoP (src/python/Physics.h)
    def variables(self):
        """Return the variables of the model.

        Names of the conservative and primitive variables and of the output fields, and whether the
        model has non-conservative products.
        """
        return {"conservative": list(self.vars["conservative"]), "primitive": list(self.vars["primitive"]),
                "fields": [f[0] for f in self.vars["fields"]], "nonconservative": bool(self.vars["nonconservative"])}

    def output_fields(self, U, Q, out, num_owned, fields):
        """Compute the output fields of index fields (in variables()["fields"]) of the owned octants."""
        if num_owned > 0 and len(fields) > 0:
            kinds = device_array([self.vars["fields"][k][1] for k in fields], np.int32)
            indices = device_array([self.vars["fields"][k][2] for k in fields], np.int32)
            run(num_owned * self.ncells, self.K["fields_kernel"], U=view(U), Q=view(Q), out=view(out), kinds=kinds,
                indices=indices, par=self.par, nfields=len(fields), ncells=self.ncells, dim=self.dim)

    def refine_needs_primitive(self):
        """Return True when the refinement criterion reads the primitive variables."""
        return bool(self.refine_primitive)

    def update_mesh(self, num_owned, num_all, first_outside, num_outside, centers, dx, level, border, bc_in, bc_faces):
        """Keep the mesh after each change.

        centers: cell centres ``[octant][d][cell]`` (owned and MPI ghost octants); dx: cell size of
        every octant; level: level of the octants; border: faces of each octant on the border of the
        domain (bit ``face``); bc_in, bc_faces: for each octant outside the domain, the inside
        octant that it mirrors and the faces of the domain that it borders.
        """
        self.num_owned = num_owned
        self.num_all = num_all
        self.first_outside = first_outside
        self.num_outside = num_outside
        self.centers = view(centers)
        self.dx = view(dx)
        self.level = view(level, np.int32)
        self.border = view(border, np.int32)
        self.bc_in = view(bc_in, np.int32)
        self.bc_faces = view(bc_faces, np.int32)

    def initial_condition(self, U, num_owned):
        """Set the initial state U of the owned octants."""
        run(num_owned * self.ncells, self.K["initial_condition_kernel"], U=view(U), centers=self.centers,
            par=self.par, ppar=self.ppar, domain=self.domain, initial=self.initial, ncells=self.ncells, dim=self.dim)

    def fill_boundaries(self, U):
        """Fill the cells of the octants outside the domain with the boundary condition."""
        if self.num_outside > 0:
            run(self.num_outside * self.ncells, self.K["boundary_kernel"], U=view(U), centers=self.centers,
                dx=self.dx, bc_in=self.bc_in, bc_faces=self.bc_faces, par=self.par, bpar=self.bpar,
                domain=self.domain, boundary=self.boundary, first_out=self.first_outside, bx=self.bx, dim=self.dim)

    def cons_to_prim(self, U, Q, num):
        """Compute the primitive variables Q of num octants from their conservative variables U."""
        ncells = U.shape[2]
        if num > 0:
            run(num * ncells, self.K["cons_to_prim_kernel"], U=view(U), Q=view(Q), par=self.par, ncells=ncells,
                dim=self.dim)

    def max_inv_dt(self, U):
        """Return the max of the inverse stable time step over the owned octants and those outside the domain.

        The states of the cells outside the domain (boundary conditions) limit the time step too.
        """
        res = -1.0
        for first, num in ((0, self.num_owned), (self.first_outside, self.num_outside)):
            if num > 0:
                res = max(res, reduce_max(num * self.ncells, self.K["inv_dt_kernel"], U=view(U), dx=self.dx,
                                          par=self.par, first=first, ncells=self.ncells, dim=self.dim,
                                          hyperbolic=self.hyperbolic, diffusion=self.diffusion))
        return res

    def fluxes(self, dr, Ug, Qg, Sx, Sy, Sz, FL, FR, num_all, dt):
        """Compute the numerical fluxes FL, FR of the faces normal to dr, times dt / h, of num_all octants.

        Ug, Qg: ghosted blocks of the conservative and primitive variables; Sx, Sy, Sz: slopes. FR
        is written only for a model with non-conservative products.
        """
        nf = self.bx ** (self.dim - 1) * (self.bx + 1)
        run(num_all * nf, self.K["fluxes_kernel"], Ug=view(Ug), Qg=view(Qg), Sx=view(Sx), Sy=view(Sy), Sz=view(Sz),
            FL=view(FL), FR=view(FR), centers=self.centers, par=self.par, bpar=self.bpar, dx=self.dx,
            border=self.border, periodic=self.periodic, dr=dr, dim=self.dim, bx=self.bx, so2=self.space_order,
            boundary=self.boundary, hyperbolic=self.hyperbolic, diffusion=self.diffusion, dt=dt)

    def sources(self, Uin, Uout, num_owned, dt):
        """Add dt times the rate sources of Uin to Uout, in the owned octants."""
        if self.source != 0 and num_owned > 0:
            run(num_owned * self.ncells, self.K["sources_kernel"], Uin=view(Uin), Uout=view(Uout), par=self.par,
                ncells=self.ncells, dim=self.dim, dt=dt, source=self.source)

    def relaxations(self, Uold, Unew, num_owned, dt):
        """Apply the instantaneous relaxation to Unew in the owned octants, after the time step."""
        if self.relaxation != 0 and num_owned > 0:
            run(num_owned * self.ncells, self.K["relaxations_kernel"], Unew=view(Unew), par=self.par,
                ncells=self.ncells, dim=self.dim, relaxation=self.relaxation)

    def refine_flags(self, Ug, Qg, flags, num_owned, level_min, level_max):
        """Compute the refinement flags of the owned octants: -1 coarsen, 0 keep, 1 refine.

        One team per octant: on a GPU a team is a block of threads, one per cell up to 128 (a team
        of the default size would leave most of its threads idle on small blocks); on the host the
        size is chosen by Kokkos (one thread: the octant is one work item, as in the other kernels).
        """
        if num_owned <= 0:
            return
        size = pk.AUTO if memory_space() is pk.HostSpace else min(self.ncells, 128)
        run_teams(num_owned, size, self.K["refine_kernel"], Ug=view(Ug), Qg=view(Qg), flags=view(flags, np.int32),
                  level=self.level, level_min=level_min, level_max=level_max, eps_refine=self.eps_refine,
                  eps_coarsen=self.eps_coarsen, criterion=self.criterion, bx=self.bx, dim=self.dim)
