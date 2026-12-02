# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Analysis of THIS CAMPAIGN in the Analyse tab of canoP studio.

Each campaign has its own copy (analysis.py, next to project.py), made from
tools/trame/campaign_template/ when the campaign is created: changing it
changes the analysis of this campaign only. The studio reloads it as soon as
it is saved.

The studio passes the points of the graph: the chosen metric (y, from the
signac documents job.doc["metrics"]) against the chosen parameter (x), one
point per run with metrics, sorted by x: [(x, y, run id), ...]. The run id is the
id of the signac job: the run is in workspace/<run id>/ (the table shows its
first 8 characters).

    analyse(points, x, y)          -> result (any JSON data), kept in state.an_result
    draw(ax, points, result, x, y) -> extra drawing on the matplotlib axes of the graph
    panel(app)                     -> the right panel (trame / Vuetify widgets), showing
                                      state.an_result

`app` is the canop_app module (state, v3, html widgets...). tr(text) shows a
French text in the language of the studio (translations in
tools/canop_i18n_en.py; a text without one is shown as written).
"""

from canop_i18n import tr


def analyse(points, x, y):
    """Return the values shown in the panel; add here what this campaign needs (convergence, fits...)."""
    return {"lines": [{"x": "%g" % px, "y": "%.6g" % py, "run": rid[:8]} for px, py, rid in points]}


def draw(ax, points, result, x, y):
    """Extra drawing on the graph (nothing in this template)."""


def panel(app):
    """Build the right panel: a table of the points in state.an_result."""
    v3, html = app.v3, app.html
    html.Div(tr("Aucune valeur."), v_if="!an_result || !an_result.lines.length",
             classes="text-caption text-medium-emphasis pa-2")
    with html.Div(v_if="an_result && an_result.lines.length"):
        html.Div(tr("{{ an_y }} en fonction de {{ an_x }}"), classes="text-subtitle-2 mb-1")
        with v3.VTable(density="compact"):
            with html.Thead():
                with html.Tr():
                    for title in ("x", "y", "run"):
                        html.Th(title)
            with html.Tbody():
                with html.Tr(v_for="l in an_result.lines", key="l.run"):
                    for k in ("x", "y", "run"):
                        html.Td("{{ l.%s }}" % k, classes="mono")
