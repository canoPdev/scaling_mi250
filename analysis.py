# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Analysis of the campaign scaling_mi250: strong and weak scaling of canoP on MI250X.

The runs write no output (io.save_count = 0, so that the timings hold no I/O): signac has no
metrics for them and the studio shows them as failed. This analysis reads each run directly:

    workspace/<id>/*.ini      mesh (amr.ntree_*, amr.min_refine), number of steps (simulation.nstepmax)
    workspace/<id>/signac_statepoint.json   launch.nprocs (GCDs), launch.nodes
    workspace/<id>/canoP.log  "Kalypsso::ALL time" and "Total number of Mcell-updates/s"

Series, found from the runs themselves:
    strong: runs with the same total number of cells and several N;
    weak:   runs with the same number of cells per GCD and several N.
Efficiency of a run against the run of its series with the fewest GCDs (reference):
    E = (Mcups / N) / (Mcups_ref / N_ref)
which is T_ref N_ref / (T N) for strong scaling and T_ref / T for weak scaling.
Overhead per step: time per step minus the compute time of the cells of one GCD at the
throughput of a single GCD (run with N = 1).

    analyse(points, x, y) -> tables of the series and the figure (PNG) in state.an_result
    draw(ax, ...)         -> nothing (the studio graph shows elapsed_s, the only signac value)
    panel(app)            -> the figure and the tables
"""

import base64
import configparser
import glob
import io
import json
import os
import re


WORKSPACE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "workspace")
GCD_PER_NODE = 8  # GCDs per MI250X node


def _ini(path):
    """Values of the ini of a run (sections and keys of canoP), None if unreadable."""
    files = glob.glob(os.path.join(path, "*.ini"))
    if not files:
        return None
    cp = configparser.ConfigParser(comment_prefixes=("#", ";"), inline_comment_prefixes=(";",), strict=False)
    try:
        cp.read(files[0])
    except configparser.Error:
        return None
    return cp


def _run(path):
    """One run: mesh, GCDs, steps and timings from its files; None if it is not a run of this study."""
    cp = _ini(path)
    if cp is None:
        return None
    try:
        with open(os.path.join(path, "signac_statepoint.json"), encoding="utf-8") as fd:
            launch = json.load(fd).get("launch", {})
    except (OSError, ValueError):
        launch = {}
    try:
        trees = [cp.getint("amr", "ntree_" + d, fallback=1) for d in "xyz"]
        level = cp.getint("amr", "min_refine")
        steps = cp.getint("simulation", "nstepmax")
        order = cp.getint("simulation", "time_order", fallback=1)
    except (ValueError, configparser.Error):
        return None
    n = int(launch.get("nprocs", 1) or 1)
    run = {"id": os.path.basename(path)[:8], "N": n,
           "nodes": int(launch.get("nodes") or -(-n // GCD_PER_NODE)),
           "trees": "%dx%dx%d" % tuple(trees), "cells": trees[0] * trees[1] * trees[2] * 8 ** level,
           "steps": steps, "order": order, "T": None, "mcups": None, "jit": 0, "state": "queued"}
    try:
        with open(os.path.join(path, "canoP.log"), encoding="utf-8", errors="replace") as fd:
            log = fd.read()
    except OSError:
        return run
    t = re.findall(r"Kalypsso::ALL\s+time\s*:\s*([0-9.eE+-]+)", log)
    m = re.findall(r"Mcell-updates/s\s*:\s*([0-9.eE+-]+)", log)
    run["jit"] = len(re.findall(r"pykokkos: .* compiled", log))
    if t and m:
        run.update(T=float(t[-1]), mcups=float(m[-1]), state="finished")
    elif "MPICH ERROR" in log or "srun: error" in log:
        run["state"] = "error"
    else:
        run["state"] = "running"
    return run


def _runs():
    runs = [_run(p) for p in sorted(glob.glob(os.path.join(WORKSPACE, "*"))) if os.path.isdir(p)]
    return [r for r in runs if r is not None]


def _human(cells):
    for unit, size in (("G", 1e9), ("M", 1e6), ("k", 1e3)):
        if cells >= size:
            return "%.3g %s" % (cells / size, unit)
    return "%d" % cells


def _series(runs):
    """Strong series (same total cells) and weak series (same cells per GCD), with several N each,
    for each time order (simulation.time_order 1 and 2 are separate series)."""
    done = [r for r in runs if r["T"] is not None]

    def grouped(key):
        by = {}
        for r in done:
            by.setdefault(key(r), {}).setdefault(r["N"], r)  # one run per N
        return [(size, [per_n[n] for n in sorted(per_n)]) for size, per_n in sorted(by.items()) if len(per_n) > 1]

    strong = grouped(lambda r: (r["order"], r["cells"]))
    in_strong = {r["id"] for _, rows in strong for r in rows}
    groups = []
    # a weak series has runs of its own: otherwise it is only points of strong series that happen
    # to have the same load per GCD (e.g. 16.8 M on 8 GCDs and 134 M on 64)
    for (order, size), rows in grouped(lambda r: (r["order"], r["cells"] // r["N"])):
        if any(r["id"] not in in_strong for r in rows):
            groups.append({"kind": "weak", "order": order, "runs": rows,
                           "name": "RK%d, weak: %s cells per GCD" % (order, _human(size))})
    for (order, size), rows in strong:
        groups.append({"kind": "strong", "order": order, "runs": rows,
                       "name": "RK%d, strong: %s cells" % (order, _human(size))})
    return groups


def _table(group, cell_time):
    """Lines of the table of one series (efficiency against its first run, overhead per step)."""
    ref = group["runs"][0]
    lines = []
    for r in group["runs"]:
        eff = (r["mcups"] / r["N"]) / (ref["mcups"] / ref["N"])
        step_ms = 1e3 * r["T"] / r["steps"]
        line = {"run": r["id"], "N": r["N"], "nodes": r["nodes"], "trees": r["trees"],
                "cells": _human(r["cells"]), "per_apu": _human(r["cells"] / r["N"]),
                "T": "%.1f" % r["T"], "mcups": "%.0f" % r["mcups"], "eff": "%.2f" % eff,
                "step_ms": "%.1f" % step_ms, "over_ms": "",
                "_eff": eff, "_step": step_ms}
        if cell_time is not None:
            line["over_ms"] = "%+.1f" % (step_ms - 1e3 * cell_time * r["cells"] / r["N"])
        if group["kind"] == "strong":
            line["speedup"] = "%.2f" % (ref["T"] * ref["steps"] / r["steps"] / r["T"])
        lines.append(line)
    return lines


def _figure(tables):
    """Efficiency and time per step against N, one curve per series; PNG data URL."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4), dpi=100)
    for t in tables:
        ns = [l["N"] for l in t["lines"]]
        style = ("o" if t["kind"] == "weak" else "s") + ("-" if t["order"] == 2 else ":")
        a1.plot(ns, [l["_eff"] for l in t["lines"]], style, label=t["name"])
        a2.plot(ns, [l["_step"] for l in t["lines"]], style, label=t["name"])
    a1.axhline(1.0, color="0.6", lw=0.8)
    a1.set_ylim(0, 1.1)
    a1.set_ylabel("parallel efficiency")
    a2.set_yscale("log")
    a2.set_ylabel("time per step (ms)")
    for ax in (a1, a2):
        ax.set_xscale("log", base=2)
        ax.set_xlabel("N (MI250X GCDs)")
        ax.grid(True, which="both", alpha=0.3)
    a1.legend(fontsize=7)
    fig.suptitle("canoP on MI250X: strong and weak scaling", fontsize=10)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def analyse(points, x, y):
    """Read the runs, build the series, their tables and the figure (points of the studio unused)."""
    runs = _runs()
    cell_time = {}  # compute time of one cell per step on one GCD (s), for each time order
    for r in runs:
        if r["N"] == 1 and r["T"] is not None:
            t = r["T"] / r["steps"] / r["cells"]
            cell_time[r["order"]] = min(t, cell_time.get(r["order"], t))
    tables = [{"kind": g["kind"], "order": g["order"], "name": g["name"],
               "lines": _table(g, cell_time.get(g["order"]))} for g in _series(runs)]
    pending = [{"run": r["id"], "N": r["N"], "trees": r["trees"], "state": r["state"]}
               for r in runs if r["T"] is None]
    jit = [r["id"] for r in runs if r["jit"]]
    summary = "%d runs, %d finished." % (len(runs), sum(1 for r in runs if r["T"] is not None))
    for order in sorted(cell_time):
        summary += " " + "RK%d on 1 GCD: %.0f Mcell-updates/s (%.2f ns per cell and step)." % (
            order, 1e-6 / cell_time[order], 1e9 * cell_time[order])
    if jit:
        summary += " " + "pykokkos compilation included in the time of: %s." % ", ".join(jit)
    try:
        img = _figure(tables) if tables else None
    except Exception as err:  # the tables are still shown
        img, summary = None, summary + " " + "Figure: %s: %s" % (type(err).__name__, err)
    for t in tables:  # numbers for the figure only: the result goes to the browser as JSON
        for l in t["lines"]:
            del l["_eff"], l["_step"]
    return {"summary": summary, "tables": tables, "pending": pending, "img": img}


def draw(ax, points, result, x, y):
    """Nothing: the figure of this analysis is in the right panel."""


COLUMNS = {
    "strong": [("N", "N"), ("nodes", "nodes"), ("trees", "trees"), ("per_apu", "cells/GCD"), ("T", "time (s)"),
               ("mcups", "Mcups"), ("speedup", "speedup"), ("eff", "efficiency"), ("step_ms", "ms/step"),
               ("over_ms", "overhead ms/step"), ("run", "run")],
    "weak": [("N", "N"), ("nodes", "nodes"), ("trees", "trees"), ("cells", "cells"), ("T", "time (s)"),
             ("mcups", "Mcups"), ("eff", "efficiency"), ("step_ms", "ms/step"), ("over_ms", "overhead ms/step"),
             ("run", "run")],
}


def panel(app):
    """Figure, summary, one table per series, runs not finished."""
    v3, html = app.v3, app.html
    html.Div("No finished run.", v_if="!an_result || !an_result.tables",
             classes="text-caption text-medium-emphasis pa-2")
    with html.Div(v_if="an_result && an_result.tables"):
        html.Img(v_if="an_result.img", src=("an_result.img",), style="max-width: 100%")
        html.Div("{{ an_result.summary }}", classes="text-caption my-2")
        with html.Div(v_for="t in an_result.tables", key="t.name", classes="mb-3"):
            html.Div("{{ t.name }}", classes="text-subtitle-2")
            for kind in ("weak", "strong"):
                with v3.VTable(v_if="t.kind === '%s'" % kind, density="compact"):
                    with html.Thead():
                        with html.Tr():
                            for _, title in COLUMNS[kind]:
                                html.Th(title)
                    with html.Tbody():
                        with html.Tr(v_for="l in t.lines", key="l.run"):
                            for k, _ in COLUMNS[kind]:
                                html.Td("{{ l.%s }}" % k, classes="mono")
        with html.Div(v_if="an_result.pending.length"):
            html.Div("Runs not finished", classes="text-subtitle-2")
            with v3.VTable(density="compact"):
                with html.Tbody():
                    with html.Tr(v_for="p in an_result.pending", key="p.run"):
                        for k in ("run", "N", "trees", "state"):
                            html.Td("{{ p.%s }}" % k, classes="mono")
