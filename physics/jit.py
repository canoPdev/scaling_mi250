# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Faster compilation and launch of the pykokkos kernels (OpenMP, Serial, Cuda, HIP).

pykokkos builds each kernel as a CMake project: configure, build, install. On a shared file system
(GPFS) most of this time is spent reading files, not compiling. Measured for one kernel on a GPFS
cluster: configure 55 s, g++ 52 s for 10 s of CPU (about 700 headers of pybind11, Kokkos and the C++
library read one by one), install 34 s, that is 3 min per kernel and about 30 min for a model.

Here CMake configures once per compiler and set of pykokkos options (the key of
``<cache>/jit/<key>/``): its compile and link lines are kept, with a precompiled header of the
headers that every kernel includes first. Each kernel is then compiled by a direct call of the
compiler with this header (about 10 s). Any failure falls back to the CMake build of pykokkos;
``CANOP_PYKOKKOS_CMAKE=1`` always uses it. With Cuda (``nvcc_wrapper``) and HIP there is no
precompiled header: the compiler is called directly, without the configure and install steps of each
kernel.

With HIP, pykokkos would compile the kernels with g++ when it is given the Kokkos to use
(``PK_KOKKOS_LIB_PATH``): here they are compiled with the compiler of that Kokkos (e.g. hipcc), read
in its CMake configuration.

pykokkos reads the compute capability of the GPU with cupy, although CMake does not use it. Here it
is that of the Kokkos install (``KOKKOS_ARCH_AMPERE80``: 80), without cupy and without a GPU, so
that the kernels can be compiled on a login node.

pykokkos takes a kernel as compiled as soon as its directory exists, so a run stopped during a
compilation would leave a directory without module that the next runs fail to load. Here a kernel is
compiled when its module exists, and the module is moved in place once complete.

The launch of a kernel is cheaper too (Python time between the kernels, which matters on a GPU where
a step takes a few ms):

- pykokkos tries ``import cupy`` and ``import torch`` at each launch. Python does not keep a failed
  import, so each attempt looks again in every directory of ``sys.path`` (a stat each, about 0.3 ms
  on GPFS, 60 per step). The modules that are not installed are marked absent once.
- pykokkos converts the arguments of a launch to views (numpy arrays, lists) after reading the
  signature of the kernel. With only views and numbers there is nothing to convert: the views of
  canoP are made with the type of the kernels by ``common.view``, and the module of a kernel refuses
  a view of another type.

The errors of pykokkos and of the C++ compiler are reported at the lines of the files of the
physics, not at those of the assembled files of the kernels.
"""
import ast
import contextlib
import fcntl
import hashlib
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

HOST_SPACES = ("OpenMP", "Serial", "Threads")  # compiled with a precompiled header
HIP_SPACES = ("Experimental::HIP", "HIP")  # PK_EXEC_SPACE of HIP (pykokkos: Experimental::HIP)
DIRECT_SPACES = HOST_SPACES + ("Cuda",) + HIP_SPACES  # compiled without CMake for each kernel
HEADER = "kernels.hpp"  # the precompiled header: HEADER.gch next to it
NVIDIA_ARCHS = ("KEPLER", "MAXWELL", "PASCAL", "VOLTA", "TURING", "AMPERE", "ADA", "HOPPER", "BLACKWELL")

_original = {}


def install():
    """Install the faster compilation and launch in pykokkos, once.

    Nothing is installed with the stand-ins of pykokkos that scan the parameters of the physics.
    """
    try:
        from pykokkos.core import cpp_setup
    except Exception:  # noqa: BLE001
        return
    cls = getattr(cpp_setup, "CppSetup", None)
    if not isinstance(cls, type) or _original:
        return
    _original["invoke_cmake"] = cls.invoke_cmake
    cls.invoke_cmake = _invoke_cmake
    cls.is_compiled = staticmethod(_is_compiled)
    cls.get_cuda_compute_capability = _compute_capability
    _faster_launch()
    _errors_in_physics()


# =============================================================================
# Errors of pykokkos at the lines of the files of the physics (blast.py, model.py, loops.py, ...),
# not at those of the files of the kernels that physics.common assembles from them
# =============================================================================
_SOURCE_MAPS = {}  # real path of an assembled file: [(first, last, file of the physics, its first line)]


class PhysicsSourceError(Exception):
    """Error in the physics, reported at the lines of the files of the physics."""


# Translation errors of pykokkos (its visitors), once it is imported
TRANSLATION_ERRORS = ()


def register_source(path, segments):
    """Register the lines of the assembled file path that come from the files of the physics.

    segments: ``(first line, last line, file, line in the file of the first one)``.
    """
    _SOURCE_MAPS[os.path.realpath(path)] = list(segments)


def original_line(path, lineno):
    """Return (file, line) in the physics of the line lineno of the assembled file path, or None."""
    try:
        lineno = int(lineno)
    except (TypeError, ValueError):
        return None
    for first, last, origin, origin_first in _SOURCE_MAPS.get(os.path.realpath(str(path)), ()):
        if first <= lineno <= last:
            return origin, origin_first + lineno - first
    return None


def _code_line(path, lineno):
    try:
        with open(path, encoding="utf-8") as f:
            return f.read().splitlines()[lineno - 1].strip()
    except (OSError, IndexError):
        return ""


_FILE_LINE = re.compile(r'File "(?P<path>[^"]+)", line (?P<line>\d+)(?P<colon>:?)')  # pykokkos, Python
_ERROR_IN = re.compile(r"Error in (?P<path>[^:\x1b\s]+):(?P<line>\d+)")


def translate_locations(text):
    """Return text with the locations in the assembled files replaced by those in the files of the physics.

    The locations are ``File "...", line N`` and ``Error in ...:N``; a message of pykokkos also gets
    the line of code.
    """

    def file_line(m):
        where = original_line(m.group("path"), m.group("line"))
        if where is None:
            return m.group(0)
        location = 'File "%s", line %d%s' % (where[0], where[1], m.group("colon"))
        # The line of code after a message of pykokkos ("line N:"), not in a Python traceback
        # ("line N, in f", already followed by the line of code)
        code = _code_line(*where) if m.group("colon") else ""
        return location + ("\n    " + code if code else "")

    def error_in(m):
        where = original_line(m.group("path"), m.group("line"))
        return m.group(0) if where is None else "Error in %s:%d" % where

    return _ERROR_IN.sub(error_in, _FILE_LINE.sub(file_line, str(text)))


def _errors_in_physics():
    """Report the errors of pykokkos at the lines of the files of the physics.

    These are the messages of its check of the symbols (printed, then ``sys.exit`` without message:
    raised here as ``PhysicsSourceError`` with them) and its translation errors.
    """
    try:
        from pykokkos.core.translators import static, symbols_pass
        from pykokkos.core.visitors import visitors_util
    except Exception:  # noqa: BLE001
        return
    get_messages = symbols_pass.SymbolsPass.get_error_messages

    def get_error_messages(self, nodes):
        return [translate_locations(m) for m in get_messages(self, nodes)]

    symbols_pass.SymbolsPass.get_error_messages = get_error_messages
    check = static.StaticTranslator.check_symbols

    def check_symbols(self, classtypes, path):
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                check(self, classtypes, path)
        except SystemExit:
            raise PhysicsSourceError("pykokkos cannot translate the physics:\n" + out.getvalue().strip()) from None
        sys.stdout.write(out.getvalue())

    static.StaticTranslator.check_symbols = check_symbols
    error_str = visitors_util.TranslationError.__str__

    def translation_error_str(self):
        # At the line of the file of the physics, as for check_symbols: the message of pykokkos reads
        # the line of the error in the source of the function with a wrong offset for an assembled file
        # (IndexError, which loses the message)
        line = getattr(self.node, "lineno", None)
        where = original_line(self.path, line) if self.path and line else None
        if where is not None:
            return 'File "%s", line %d:\n    %s\n %s' % (where[0], where[1], _code_line(*where), self.message)
        try:
            return translate_locations(error_str(self))
        except Exception:  # noqa: BLE001
            return "%s (line %s of %s)" % (self.message, line, self.path)

    visitors_util.TranslationError.__str__ = translation_error_str
    global TRANSLATION_ERRORS
    TRANSLATION_ERRORS = (visitors_util.TranslationError,)


# Errors that only the C++ compiler finds (unknown attribute, call with wrong arguments, wrong type,
# construct that pykokkos drops). The compiler gives a column in the generated line of the kernel (a
# whole struct on one line); the function there has the name of the Python function, and its
# statement the identifiers of one of its Python lines.
_COMPILER_ERROR = re.compile(
    r"^(?P<path>[^\s:()]+?)(?::(?P<line>\d+)(?::(?P<col>\d+))?|\((?P<nline>\d+)\)):"
    r"\s*(?:fatal\s+)?error:?\s*(?P<msg>.*)$")
_DEFINITION = re.compile(r"KOKKOS_(?:INLINE_)?FUNCTION\s+[^;{}()]*?\b(\w+)\s*\(")
_WORKUNIT = re.compile(r"operator\s*\(\s*\)\s*\(\s*const\s+(\w+?)_tag\b")
_QUOTED = re.compile(r"""['"\u2018\u2019]([^'"\u2018\u2019]+)['"\u2018\u2019]""")
_IDENTIFIER = re.compile(r"[A-Za-z_]\w*")
_CPP_WORDS = {"double", "float", "int", "int32_t", "int64_t", "uint32_t", "bool", "auto", "const", "return", "if",
              "else", "for", "while", "void", "this", "true", "false", "Kokkos", "View", "LayoutRight", "LayoutLeft",
              "HostSpace", "CudaSpace", "HIPSpace", "Experimental", "DefaultViewHooks", "KOKKOS_FUNCTION",
              "static_cast", "pk", "math", "ExecSpace"}


class _CompileError(Exception):
    """The C++ compiler refused the generated code of a kernel: an error in the physics."""

    def __init__(self, output_dir, output, log):
        super().__init__("errors of the compiler in the generated code: %s" % log)
        self.output_dir, self.output, self.log = Path(output_dir), output, log


def _generated(path, output_dir):
    """Return True if the file of a compiler message is a generated file of the kernel.

    ``bindings.cpp`` is in output_dir, ``functor.hpp`` in its parent; a directory can have two paths
    (through a symbolic link, for example).
    """
    for directory in (output_dir, Path(output_dir).parent):
        try:
            if os.path.samefile(os.path.dirname(path) or ".", directory):
                return True
        except (OSError, TypeError, ValueError):
            pass
    return False


def _compiler_errors(output_dir, output):
    """Return the compiler errors in the generated files: [(file, line, column or None, message)]."""
    errors = []
    for raw in output.splitlines():
        m = _COMPILER_ERROR.match(re.sub(r"\x1b\[[0-9;]*m", "", raw).strip())
        if m and _generated(m.group("path"), output_dir):
            line = int(m.group("line") or m.group("nline"))
            col = int(m.group("col")) if m.group("col") else None
            msg = re.sub(r"\s*\[-W[\w-]+\]$", "", m.group("msg").strip())
            if (m.group("path"), line, col, msg) not in errors:
                errors.append((m.group("path"), line, col, msg))
    return errors


def _assembled_file(output_dir):
    """Return the assembled file of the kernel compiled in output_dir (registered by physics.common)."""
    parts = set(Path(output_dir).parts)
    for path in _SOURCE_MAPS:
        if Path(path).stem in parts:
            return path
    return None


def _function_at(tree, lineno):
    """Return the innermost function of tree around line lineno: (name, first line, last line) or None."""
    found = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.lineno <= lineno <= node.end_lineno:
            if found is None or node.lineno >= found.lineno:
                found = node
    return None if found is None else (found.name, found.lineno, found.end_lineno)


def _quoted_names(message):
    """Return the names quoted by a compiler message.

    ``'P_outt'`` gives P_outt; ``'X<...>::half_mixture(double&) const'`` gives half_mixture: the
    name called, or the last one of a qualified name.
    """
    names = set()
    for quote in _QUOTED.findall(message):
        called = re.search(r"([A-Za-z_]\w*)\s*\(", quote)
        ids = [w for w in _IDENTIFIER.findall(quote) if w not in _CPP_WORDS]
        if called and called.group(1) not in _CPP_WORDS and called.group(1) != "operator":
            names.add(called.group(1))
        elif ids and ids[-1] != "operator":
            names.add(ids[-1])
    return names


def _python_location(assembled, generated, line, col, message):
    """Return (file, line, function, line of code) in the physics of a compiler error, or None."""
    try:
        text = Path(assembled).read_text(encoding="utf-8")
        tree = ast.parse(text)
    except (OSError, SyntaxError):
        return None
    lines = text.split("\n")
    functions = {n.name: (n.lineno, n.end_lineno) for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    span, statement = None, set()
    if col:
        try:
            cline = Path(generated).read_text(encoding="utf-8").split("\n")[line - 1]
        except (OSError, IndexError):
            cline = ""
        here = min(col - 1, len(cline))
        for m in reversed([m for m in _DEFINITION.finditer(cline) if m.start() < here]):
            name = m.group(1)
            if name == "operator":
                w = _WORKUNIT.search(cline, m.start())
                name = w.group(1) if w else name
            if name in functions:
                span = functions[name]
                break
        start = max(cline.rfind(c, 0, here) for c in ";{}") + 1
        end = cline.find(";", here)
        statement = set(_IDENTIFIER.findall(cline[start:end if end >= 0 else here + 200])) - _CPP_WORDS
    # Names quoted by the message, without the classes (a type rarely tells where the error is)
    quoted = _quoted_names(message)
    classes = {n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
    quoted = (quoted - classes) or quoted
    first, last = span or (1, len(lines))
    best, best_score = None, 0.0
    for lineno in range(first, last + 1):
        if original_line(assembled, lineno) is None:
            continue  # generated lines (parameters, calls of the options) or blank lines
        ids = set(_IDENTIFIER.findall(lines[lineno - 1].split("#", 1)[0])) - {"pk"}
        if not ids:
            continue
        # The statement at the column first; the quoted names decide without a column (nvcc) or between ties
        score = ((len(ids & statement) / len(ids | statement) if statement else 0.0)
                 + ((0.1 if statement else 1.0) if ids & quoted else 0.0))
        if score > best_score:
            best, best_score = lineno, score
    if best is None and span:
        best = span[0]  # at least the function
    where = original_line(assembled, best) if best else None
    if where is None:
        return None
    try:
        function = _function_at(ast.parse(Path(where[0]).read_text(encoding="utf-8")), where[1])
    except (OSError, SyntaxError):
        function = None
    return where[0], where[1], function[0] if function else "", _code_line(*where)


def _compiler_message(error):
    """Return the message of a _CompileError: its errors at the lines of the files of the physics."""
    assembled = _assembled_file(error.output_dir)
    errors = _compiler_errors(error.output_dir, error.output)
    shown = []
    for generated, line, col, msg in errors[:3]:
        where = _python_location(assembled, generated, line, col, msg) if assembled else None
        if where:
            shown.append('File "%s", line %d%s:\n    %s\n error: %s'
                         % (where[0], where[1], " (%s)" % where[2] if where[2] else "", where[3], msg))
        else:
            shown.append(" error: %s" % msg)
    more = " (and %d more)" % (len(errors) - 3) if len(errors) > 3 else ""
    return "the C++ compiler refuses the physics (%s)%s:\n%s\n(the output of the compiler: %s)" % (
        _kernel_name(error.output_dir), more, "\n".join(shown), error.log)


def _faster_launch():
    """Reduce the cost of a launch in Python (see the docstring of the module)."""
    import importlib.util

    for name in ("cupy", "torch"):
        if name not in sys.modules and importlib.util.find_spec(name) is None:
            sys.modules[name] = None  # import name: ImportError at once
    try:
        import numpy as np
        from pykokkos.interface import parallel_dispatch
    except Exception:  # noqa: BLE001
        return
    convert = parallel_dispatch.convert_arrays
    ready = (parallel_dispatch.ViewType, np.generic, int, float)

    def convert_arrays(kwargs, workunit, execution_space):
        if all(isinstance(v, ready) for v in kwargs.values()):
            return None
        return convert(kwargs, workunit, execution_space)

    parallel_dispatch.convert_arrays = convert_arrays


def _compute_capability(self, compiler):
    """Return the compute capability of the Kokkos install, without cupy.

    Replaces CppSetup.get_cuda_compute_capability. It is read in ``KokkosCore_config.h`` next to
    ``PK_KOKKOS_LIB_PATH``; '' if unknown (the build does not use it).
    """
    if compiler != "nvcc":
        return ""
    lib = os.environ.get("PK_KOKKOS_LIB_PATH")
    header = Path(lib).parent / "include" / "KokkosCore_config.h" if lib else None
    if header is not None and header.is_file():
        m = re.search(r"^#define KOKKOS_ARCH_(?:%s)(\d+)\s*$" % "|".join(NVIDIA_ARCHS), header.read_text(), re.M)
        if m:
            return m.group(1)
    return ""


def _is_compiled(output_dir):
    """Return True when the module of a kernel (kernel<suffix>.so) exists."""
    directory = Path(output_dir)
    return directory.is_dir() and any(directory.glob("kernel*.so"))


def _log(message):
    print("pykokkos: " + message, flush=True)


@contextlib.contextmanager
def _file_lock(path):
    """Hold an exclusive lock on a file, shared by the processes (POSIX: also by the nodes on GPFS)."""
    with open(path, "w", encoding="utf-8") as lock:
        fcntl.lockf(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.lockf(lock, fcntl.LOCK_UN)


def _arg(cmake_args, name):
    prefix = "-D%s=" % name
    return next((a[len(prefix):] for a in cmake_args if a.startswith(prefix)), None)


def _with_python(cmake_args):
    """Return the CMake arguments with the Python of this process for pybind11.

    pykokkos gives only ``Python3_EXECUTABLE``, and the search of pybind11 (FindPythonInterp)
    prefers ``$CONDA_PREFIX``, the base environment of conda when the environment of pykokkos is
    only in ``PATH`` (no ``conda activate``).
    """
    python = sys.executable
    if not python or not os.path.basename(python).startswith("python"):
        python = os.path.join(sys.prefix, "bin", "python3")
    return list(cmake_args) + ["-D%s=%s" % (name, python) for name in ("PYTHON_EXECUTABLE", "Python_EXECUTABLE")
                               if _arg(cmake_args, name) is None]


def _kokkos_compiler():
    """Return the C++ compiler that the Kokkos of PK_KOKKOS_LIB_PATH was built with, or None.

    It is ``Kokkos_CXX_COMPILER`` in ``<lib>/cmake/Kokkos/KokkosConfigCommon.cmake``.
    """
    lib = os.environ.get("PK_KOKKOS_LIB_PATH")
    if not lib:
        return None
    for path in Path(lib).glob("cmake/Kokkos/KokkosConfigCommon.cmake"):
        m = re.search(r'^set\(Kokkos_CXX_COMPILER\s+"([^"]+)"\)', path.read_text(), re.M | re.I)
        if m:
            return m.group(1)
    return None


def _with_compiler(cmake_args):
    """Return the CMake arguments with the compiler of the Kokkos install for HIP.

    pykokkos gives g++ for every space but Cuda when PK_KOKKOS_LIB_PATH is set; HIP code needs the
    compiler Kokkos was built with (hipcc, amdclang++ or a Cray wrapper).
    """
    if _arg(cmake_args, "PK_EXEC_SPACE") not in HIP_SPACES:
        return list(cmake_args)
    compiler = _kokkos_compiler()
    if not compiler:
        return list(cmake_args)
    return [a for a in cmake_args if not a.startswith("-DCMAKE_CXX_COMPILER=")] + ["-DCMAKE_CXX_COMPILER=" + compiler]


def _kernel_name(output_dir):
    """Return <model>/<kernel> from <cache>/sources/<model>/<kernel>_<hash>/..., else the directory."""
    parts = Path(output_dir).parts
    if "sources" in parts:
        i = len(parts) - 1 - parts[::-1].index("sources")
        if i + 2 < len(parts):
            return "%s/%s" % (parts[i + 1], re.sub(r"_[0-9a-f]{16}$", "", parts[i + 2]))
    return str(output_dir)


def _run(cmd, cwd=None):
    res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        lines = (res.stderr or res.stdout).strip().splitlines()
        raise RuntimeError("%s failed: %s" % (os.path.basename(cmd[0]), " | ".join(lines[-3:])))
    return res


def _invoke_cmake(self, output_dir, cmake_args, module_name):
    """Build the module of a kernel in output_dir (replaces CppSetup.invoke_cmake)."""
    output_dir = Path(output_dir)
    cmake_args = _with_compiler(_with_python(cmake_args))
    name = _kernel_name(output_dir)
    start = time.time()
    if _arg(cmake_args, "PK_EXEC_SPACE") not in HOST_SPACES:
        _layout_right(output_dir)
    direct = (_arg(cmake_args, "PK_EXEC_SPACE") in DIRECT_SPACES
              and [p.name for p in output_dir.glob("*.cpp")] == ["bindings.cpp"]
              and not os.environ.get("CANOP_PYKOKKOS_CMAKE"))
    if direct:
        try:
            recipe, directory = _recipe(self, output_dir, cmake_args, module_name)
            _compile(self, output_dir, recipe, directory)
            _log("%s compiled in %.1f s" % (name, time.time() - start))
            return
        except _CompileError as err:  # an error of the physics: no CMake build, it would fail the same way
            raise PhysicsSourceError(_compiler_message(err)) from None
        except Exception as err:  # noqa: BLE001 (the CMake build of pykokkos reports the errors)
            _log("%s: direct compilation failed (%s), build with CMake" % (name, err))
    _log("%s: compiling with CMake (a few minutes)" % name)
    _original["invoke_cmake"](self, output_dir, cmake_args, module_name)
    _log("%s compiled in %.0f s (CMake)" % (name, time.time() - start))


def _layout_right(output_dir):
    """Write LayoutRight in the generated sources of a GPU kernel.

    The arrays of canoP are ``[octant][variable][cell]`` in C order (LayoutRight). pykokkos types
    the view parameters of the pykokkos functions with the layout of the execution space, LayoutLeft
    on a GPU, and has no annotation to change it: only the arguments of the kernels get the layout
    of the views passed.
    """
    for path in (output_dir.parent / "functor.hpp", output_dir / "bindings.cpp"):
        if path.is_file():
            text = path.read_text()
            new = text.replace("typename ExecSpace::array_layout", "Kokkos::LayoutRight").replace(
                "pk_exec_space::array_layout", "Kokkos::LayoutRight")
            if new != text:
                path.write_text(new)


# -------------------------------------------------------------------------------------------------
# Compile and link lines (CMake configure once), precompiled header
# -------------------------------------------------------------------------------------------------
def _key(self, cmake_args):
    """Return the key of a compilation setup: compiler, pykokkos options, CMake template, Python."""
    compiler = _arg(cmake_args, "CMAKE_CXX_COMPILER") or "c++"
    found = shutil.which(compiler)
    template = Path(self.cmake_template_path).read_bytes()
    text = json.dumps([sorted(cmake_args), os.path.realpath(found) if found else compiler,
                       hashlib.sha1(template).hexdigest(), sys.version])
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def _recipe(self, output_dir, cmake_args, module_name):
    """Return the compile recipe of the kernels and its directory, made once per key."""
    from pykokkos.core import module_setup
    directory = Path(module_setup.BASE_DIR) / "jit" / _key(self, cmake_args)
    path = directory / "recipe.json"
    if not path.is_file():
        directory.mkdir(parents=True, exist_ok=True)
        with _file_lock(str(directory) + ".lock"):
            if not path.is_file():
                start = time.time()
                _log("setting up the compilation of the kernels (CMake configure and precompiled "
                     "header, once for this compiler and Kokkos)")
                if os.environ.get("CANOP_SIGCHLD_UNBLOCKED"):
                    _log("SIGCHLD was blocked in this process and has been unblocked for CMake")
                recipe = _configure(output_dir, cmake_args, module_name)
                host = _arg(cmake_args, "PK_EXEC_SPACE") in HOST_SPACES
                recipe["pch"] = _precompiled_header(recipe, directory) if host else False
                tmp = directory / ("recipe.json.%d" % os.getpid())
                tmp.write_text(json.dumps(recipe, indent=1))
                os.replace(tmp, path)
                _log("compilation set up in %.0f s (precompiled header: %s)"
                     % (time.time() - start, "yes" if recipe["pch"] else "no"))
    return json.loads(path.read_text()), directory


def _read_variables(path):
    """Return the KEY = value lines of a file written by CMake (flags.make)."""
    values = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip()
    return values


def _configure(output_dir, cmake_args, module_name):
    """Return the compile and link lines of the kernels, from a CMake configure of this kernel."""
    build = output_dir / "build"
    _run(["cmake", "-B", str(build), "-S", str(output_dir)] + list(cmake_args))
    target = build / "CMakeFiles" / (module_name + ".dir")
    flags = _read_variables(target / "flags.make")
    link = shlex.split((target / "link.txt").read_text().strip().splitlines()[0])

    # The directory of the kernel (-I<output_dir>/..) is added per kernel
    kernel_dir = os.path.realpath(output_dir.parent)
    includes = [t for t in shlex.split(flags.get("CXX_INCLUDES", ""))
                if not (t.startswith("-I") and os.path.realpath(t[2:]) == kernel_dir)]

    # Headers included first by the kernel (#include <...> not of the kernel), in their order
    headers = []
    for line in (output_dir / "bindings.cpp").read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        m = re.match(r"#\s*include\s*<([^>]+)>$", line)
        if not m or (output_dir / m.group(1)).exists() or (output_dir.parent / m.group(1)).exists():
            break
        headers.append(m.group(1))

    return {
        "compiler": link[0],
        "compile": shlex.split(flags.get("CXX_DEFINES", "")) + includes + shlex.split(flags.get("CXX_FLAGS", "")),
        "link": link,
        "object_index": next(i for i, t in enumerate(link) if t.endswith(".o")),
        "output_index": link.index("-o") + 1,
        "headers": headers,
    }


def _precompiled_header(recipe, directory):
    """Make HEADER.gch with the compile line of the kernels; return False if it cannot be made."""
    if not recipe["headers"]:
        return False
    header = directory / HEADER
    header.write_text("".join("#include <%s>\n" % h for h in recipe["headers"]))
    tmp = directory / ("%s.gch.%d" % (HEADER, os.getpid()))
    try:
        _run([recipe["compiler"]] + recipe["compile"] + ["-x", "c++-header", str(header), "-o", str(tmp)])
    except RuntimeError as err:
        _log("no precompiled header (%s)" % err)
        return False
    os.replace(tmp, directory / (HEADER + ".gch"))
    return True


def _compile(self, output_dir, recipe, directory):
    """Compile bindings.cpp of a kernel and link its module, moved in place once complete."""
    build = output_dir / "build"
    build.mkdir(exist_ok=True)
    obj = build / "bindings.o"
    cmd = [recipe["compiler"], "-I" + str(output_dir.parent)] + recipe["compile"]
    if recipe["pch"]:
        cmd += ["-Winvalid-pch", "-include", str(directory / HEADER)]
    full = cmd + ["-o", str(obj), "-c", str(output_dir / "bindings.cpp")]
    res = subprocess.run(full, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        output = (res.stderr or "") + (res.stdout or "")
        if _compiler_errors(output_dir, output):  # errors in the generated code of the kernel
            log = build / "compiler.log"
            log.write_text("%s\n\n%s" % (shlex.join(full), output))
            raise _CompileError(output_dir, output, log)
        lines = output.strip().splitlines()
        raise RuntimeError("%s failed: %s" % (os.path.basename(full[0]), " | ".join(lines[-3:])))
    if "gch" in res.stderr:  # precompiled header not used (-Winvalid-pch): slower, still correct
        _log("precompiled header not used: %s" % res.stderr.strip().splitlines()[0])
    module = build / self.module_file
    link = list(recipe["link"])
    link[recipe["object_index"]] = str(obj)
    link[recipe["output_index"]] = str(module)
    _run(link, cwd=build)
    os.replace(module, output_dir / self.module_file)
