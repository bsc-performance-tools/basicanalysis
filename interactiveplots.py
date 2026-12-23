#!/usr/bin/env python3

"""Interactive HTML reports for BasicAnalysis hybrid metrics."""

from __future__ import print_function, division

import os
import math
import json
import base64
import html
import uuid
from collections import OrderedDict

import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots

from configuration import (
    format_configuration_label,
    format_gpu_configuration_label,
    configuration_description,
)
from tracemetadata import (
    is_host_gpu_mode,
    is_mpi_gpu_mode,
    is_nsys2prv_mode,
    mpi_second_runtime,
)
from simulatedtraces import simulated_trace_note_html
from comparison import (
    COMPARISON_SELECTION,
    NOT_APPLICABLE,
    REFERENCE_NOTE,
    has_device_metrics,
    has_nsys2prv_trace,
    is_comparison_mode,
    nsys2prv_comparison_notes,
    reference_descriptions,
    trace_groups,
)
import gpuassessment
from get_export_libraries import EXPORT_LIBRARIES, read_library
from iometrics import (
    ACCESS_PATTERN_CLASSES as IO_ACCESS_PATTERN_CLASSES,
    ACCESS_PATTERN_DESCRIPTIONS as IO_ACCESS_PATTERN_DESCRIPTIONS,
    ACCESS_PATTERN_METHOD as IO_ACCESS_PATTERN_METHOD,
    ACCESS_PATTERN_QUANTITIES as IO_ACCESS_PATTERN_QUANTITIES,
    BINARY_UNITS,
    FILE_DIAGNOSTICS,
    IO_DIAGNOSTICS_DOC,
    IO_TIME_DIAGNOSTIC_GROUPS,
    MPIIO_OPEN_MISSING_MESSAGE,
    NON_AVAIL as IO_NON_AVAIL,
    OPERATIONS as IO_OPERATIONS,
    OPERATION_LABELS as IO_OPERATION_LABELS,
    OPERATION_QUANTITIES as IO_OPERATION_QUANTITIES,
    REQUEST_QUANTITIES as IO_REQUEST_QUANTITIES,
    REQUEST_SIZE_OPERATIONS,
    TOP_FILES,
    format_bytes,
    is_unused_diagnostic,
    request_size_interval_label,
    shorten_file_name,
)
from scaling import (RESOURCE_COUNTS, TRADITIONAL_DEVICE_KEYS,
                     describe_detected, describe_domains,
                     describe_scaling, resource_ratio, workload_table)

from report.renderer.html import (
    build_analysis_catalogue,
    render_analysis_navigation,
    render_execution_mapping,
    render_performance_assessment,
    render_trace_configuration,
)
from report.renderer.html.overview import (
    merge_columns,
    mean_streams_per_process_text,
    mean_text,
    trace_mode_tag_html,
)


from report.model_names import (
    APPLICATION,
    DEVICE_DOMAIN,
    HOST_DOMAIN,
    hybrid_model_title,
    inner_level_name,
    outer_level_name,
)
from metrics import (
    get_default_knowledge_base,
    get_default_provider,
    SCALE_ANCHORS,
    efficiency_scale_position,
)

#
# Metric Knowledge Base
#
KB = get_default_knowledge_base()

#
# Typed semantic provider
#
KNOWLEDGE_PROVIDER = get_default_provider()


class MetricInfoProvider:
    """Presentation adapter for the metric knowledge base.

    The knowledge base remains the authoritative semantic source. This adapter
    provides the flattened dictionaries currently expected by the report
    builders and applies optional presentation overrides without mutating the
    knowledge-base data.

    Keeping this boundary explicit allows future report stages to expose richer
    fields such as formulas, derivations, dependencies, assumptions, and
    diagnostic causes without coupling the report code to the internal YAML
    representation.
    """

    def __init__(self, knowledge_base):
        self._knowledge_base = knowledge_base

    def get(self, metric_key, runtime=None, runtime_family=None,
            presentation=None, overrides=None):
        """Return one report-ready metric-information dictionary."""
        info = self._knowledge_base.as_legacy_info(
            metric_key,
            runtime=runtime,
            runtime_family=runtime_family,
        )
        info = dict(info)

        if presentation:
            info.update(presentation)

        if overrides:
            info.update(overrides)

        return info

    def build(self, presentation, runtime=None, runtime_family=None):
        """Build report-ready metadata for a presentation mapping."""
        metric_info = {}

        for metric_key, presentation_info in presentation.items():
            metric_info[metric_key] = self.get(
                metric_key,
                runtime=runtime,
                runtime_family=runtime_family,
                presentation=presentation_info,
            )

        return metric_info

    @staticmethod
    def clone(metric_info):
        """Return a safe shallow copy of a metric-information mapping."""
        return {
            metric_key: dict(info)
            for metric_key, info in metric_info.items()
        }


USE_GUIDED_ANALYSIS_NAVIGATION = True

METRIC_PROVIDER = MetricInfoProvider(KB)


EFFICIENCY_COLOR_SCALE = [
    (0.00, "#b2182b"),
    (0.20, "#ef6548"),
    (0.40, "#fdbb84"),
    (0.60, "#fee8a8"),
    (0.75, "#ffffbf"),
    (0.85, "#d9ef8b"),
    (0.92, "#b8e186"),
    (1.00, "#4dac26"),
]


# Script that lets the viewer change the efficiency thresholds of each
# report view: it recolors the value cells of the view (data-value,
# data-critical, ...), the labels of its efficiency scale and the Metric
# Details of its cells, and remembers the thresholds of each view in the
# browser for this report. The printable report keeps the thresholds the
# report was generated with.
_THRESHOLD_SCRIPT = """
<script>
(function () {
    "use strict";

    var SCALE = __SCALE__;
    var ANCHORS = __ANCHORS__;

    function storageKey() {
        var key = "basicanalysis-thresholds:";
        try {
            key += window.top.location.pathname;
        } catch (error) {
            key += window.location.pathname;
        }
        return key;
    }

    function valid(t) {
        return !!t
            && isFinite(t.critical) && isFinite(t.attention)
            && t.critical > 0 && t.critical < t.attention
            && t.attention <= 100;
    }

    function loadCustom() {
        var result = {};
        try {
            var stored = JSON.parse(window.localStorage.getItem(storageKey()));
            if (stored && typeof stored === "object") {
                Object.keys(stored).forEach(function (view) {
                    if (valid(stored[view])) { result[view] = stored[view]; }
                });
            }
        } catch (error) {
            // Nothing stored or storage unavailable.
        }
        return result;
    }

    function saveCustom() {
        try {
            if (Object.keys(custom).length) {
                window.localStorage.setItem(storageKey(), JSON.stringify(custom));
            } else {
                window.localStorage.removeItem(storageKey());
            }
        } catch (error) {
            // Storage unavailable: the thresholds apply to this page only.
        }
    }

    // Custom thresholds of each view, by view id.
    var custom = loadCustom();

    // View of an element: its report view, or the panel of the comparison
    // report. The printable report has no view: it keeps the thresholds of
    // the report.
    function viewOf(element) {
        if (!element || !element.closest
                || element.closest("[data-basicanalysis-printable-report]")) {
            return null;
        }
        var view = element.closest("[data-guided-view-id]");
        if (view) { return view.getAttribute("data-guided-view-id"); }
        var panel = element.closest(".pmc-panel[id]");
        return panel ? panel.id : null;
    }

    // Thresholds of a metric whose report thresholds are `own`, for a cell
    // or panel `element` of the report.
    window.effectiveThresholds = function (own, element) {
        own = own || {critical: ANCHORS.critical,
                      attention: ANCHORS.attention,
                      reference: ANCHORS.reference};
        var view = viewOf(element);
        var t = view !== null ? custom[view] : null;
        if (!t) {
            return own;
        }
        return {critical: t.critical,
                attention: t.attention,
                reference: own.reference};
    };

    function position(value, t) {
        if (value < t.critical) {
            return value / t.critical * ANCHORS.critical;
        }
        if (value < t.attention) {
            return ANCHORS.critical + (value - t.critical)
                / (t.attention - t.critical)
                * (ANCHORS.attention - ANCHORS.critical);
        }
        if (t.reference === t.attention) {
            return ANCHORS.reference + (value - t.reference);
        }
        return ANCHORS.attention + (value - t.attention)
            / (t.reference - t.attention)
            * (ANCHORS.reference - ANCHORS.attention);
    }

    function hexToRgb(hex) {
        return [1, 3, 5].map(function (i) {
            return parseInt(hex.substr(i, 2), 16);
        });
    }

    function color(value, t) {
        var normalized = Math.max(0, Math.min(position(value, t), 100)) / 100;
        for (var i = 0; i < SCALE.length - 1; i++) {
            var low = SCALE[i], high = SCALE[i + 1];
            if (low[0] <= normalized && normalized <= high[0]) {
                var f = (normalized - low[0]) / (high[0] - low[0]);
                var a = hexToRgb(low[1]), b = hexToRgb(high[1]);
                return "#" + a.map(function (c, k) {
                    var v = Math.round(c + (b[k] - c) * f);
                    return (v < 16 ? "0" : "") + v.toString(16);
                }).join("");
            }
        }
        return SCALE[SCALE.length - 1][1];
    }

    function textColor(value, t) {
        var p = position(value, t);
        return (p < 25 || p >= 95) ? "white" : "#333333";
    }

    var CLASSES = ["metric-critical", "metric-warning", "metric-good",
                   "metric-above-reference"];

    function valueClass(value, t) {
        if (value > t.reference) { return "metric-above-reference"; }
        if (value < t.critical) { return "metric-critical"; }
        if (value < t.attention) { return "metric-warning"; }
        return "metric-good";
    }

    function ownThresholds(element) {
        return {critical: parseFloat(element.getAttribute("data-critical")),
                attention: parseFloat(element.getAttribute("data-attention")),
                reference: parseFloat(element.getAttribute("data-reference"))};
    }

    function fmt(v) {
        return String(Math.round(v * 100) / 100);
    }

    function recolorCells() {
        var cells = document.querySelectorAll(".metric-value[data-value]");
        for (var i = 0; i < cells.length; i++) {
            var cell = cells[i];
            var value = parseFloat(cell.getAttribute("data-value"));
            var t = window.effectiveThresholds(ownThresholds(cell), cell);
            cell.style.background = color(value, t);
            cell.style.color = textColor(value, t);
            if (cell.classList.contains("metric-value-print")) {
                continue;
            }
            CLASSES.forEach(function (name) { cell.classList.remove(name); });
            cell.classList.add(valueClass(value, t));
        }
    }

    function updatePanel(panel, message) {
        var own = ownThresholds(panel);
        var view = viewOf(panel);
        var t = window.effectiveThresholds(own, panel);
        var labels = {
            critical: "< " + fmt(t.critical) + "%",
            attention: fmt(t.critical) + "% \\u2013 " + fmt(t.attention) + "%",
            good: "\\u2265 " + fmt(t.attention) + "%"
        };
        Object.keys(labels).forEach(function (key) {
            var label = panel.querySelector(
                "[data-threshold-label='" + key + "']");
            if (label) { label.textContent = labels[key]; }
        });
        ["critical", "attention"].forEach(function (key) {
            var input = panel.querySelector(
                "[data-threshold-input='" + key + "']");
            if (input && document.activeElement !== input) {
                input.value = fmt(t[key]);
            }
        });
        paintSlider(panel, t);
        var note = panel.querySelector("[data-threshold-note]");
        if (!note) { return; }
        if (!note.hasAttribute("data-origin")) {
            note.setAttribute("data-origin", note.textContent);
        }
        var isCustom = view !== null && !!custom[view];
        panel.classList.toggle("efficiency-thresholds-custom", isCustom);
        if (message) {
            note.textContent = message;
        } else if (view === null && Object.keys(custom).length) {
            note.textContent = "The printed report uses the thresholds of "
                + "the report (" + fmt(own.critical) + "% and "
                + fmt(own.attention) + "%); the thresholds changed in a "
                + "view apply to that view on the screen and to its PNG "
                + "exports.";
        } else if (isCustom) {
            note.textContent = "Custom thresholds of this view in this "
                + "browser: Critical below " + fmt(t.critical)
                + "%, Good from " + fmt(t.attention)
                + "%. Reset restores the thresholds of the report ("
                + fmt(own.critical) + "% and " + fmt(own.attention)
                + "%).";
        } else {
            note.textContent = note.getAttribute("data-origin");
        }
    }

    // Bands, value bubbles and accessible values of the threshold slider.
    var THUMB = 16;

    // The track shows, at each value, the colour a cell with that value
    // gets with thresholds `t`: the same colours as the table cells.
    function sliderGradient(t) {
        var values = [t.critical, t.attention];
        for (var v = 0; v <= 100; v += 2.5) { values.push(v); }
        values.sort(function (a, b) { return a - b; });
        var stops = [];
        values.forEach(function (value, i) {
            if (i === 0 || value !== values[i - 1]) {
                stops.push(color(value, t) + " " + value + "%");
            }
        });
        return "linear-gradient(to right, " + stops.join(", ") + ")";
    }

    function paintSlider(panel, t) {
        var track = panel.querySelector(".threshold-slider-track");
        if (track) { track.style.background = sliderGradient(t); }
        var names = {critical: "Critical below ", attention: "Good from "};
        ["critical", "attention"].forEach(function (key) {
            var bubble = panel.querySelector(
                "[data-threshold-bubble='" + key + "']");
            if (bubble) {
                bubble.textContent = fmt(t[key]) + "%";
                // Centre of the thumb, which stays inside the track.
                bubble.style.left = "calc(" + t[key] + "% + "
                    + (THUMB / 2 - t[key] * THUMB / 100) + "px)";
            }
            var input = panel.querySelector(
                "[data-threshold-input='" + key + "']");
            if (input) {
                input.setAttribute("aria-valuetext",
                                   names[key] + fmt(t[key]) + "%");
            }
        });
        // Close handles: the bubbles move apart instead of overlapping.
        var close = t.attention - t.critical < 10;
        var shift = {critical: close ? "-100%" : "-50%",
                     attention: close ? "0%" : "-50%"};
        ["critical", "attention"].forEach(function (key) {
            var bubble = panel.querySelector(
                "[data-threshold-bubble='" + key + "']");
            if (bubble) {
                bubble.style.transform = "translateX(" + shift[key] + ")";
            }
        });
        // Near the right end the Critical handle must stay reachable.
        var critical = panel.querySelector("[data-threshold-input='critical']");
        if (critical) { critical.style.zIndex = t.critical > 90 ? 3 : 1; }
    }

    function updatePanels() {
        var panels = document.querySelectorAll(
            ".efficiency-scale-panel[data-critical]");
        for (var i = 0; i < panels.length; i++) {
            updatePanel(panels[i]);
        }
    }

    function apply() {
        recolorCells();
        updatePanels();
    }

    function onInput(event) {
        var panel = event.target.closest(".efficiency-scale-panel");
        var view = viewOf(panel);
        if (view === null) { return; }
        var criticalInput = panel.querySelector(
            "[data-threshold-input='critical']");
        var attentionInput = panel.querySelector(
            "[data-threshold-input='attention']");
        var t = {
            critical: parseFloat(criticalInput.value),
            attention: parseFloat(attentionInput.value)
        };
        // The handles do not cross: the one moved stops 0.5% before the
        // other.
        var STEP = 0.5;
        if (t.critical >= t.attention) {
            if (event.target === criticalInput) {
                t.critical = t.attention - STEP;
                criticalInput.value = t.critical;
            } else {
                t.attention = t.critical + STEP;
                attentionInput.value = t.attention;
            }
        }
        if (!valid(t)) {
            updatePanel(panel, "The thresholds must satisfy 0 < Critical < "
                + "Good \\u2264 100.");
            return;
        }
        custom[view] = t;
        saveCustom();
        apply();
    }

    function onReset(event) {
        var view = viewOf(event.target);
        if (view === null) { return; }
        delete custom[view];
        saveCustom();
        apply();
    }

    function init() {
        var inputs = document.querySelectorAll("[data-threshold-input]");
        for (var i = 0; i < inputs.length; i++) {
            // While dragging, and with the arrow keys.
            inputs[i].addEventListener("input", onInput);
        }
        var resets = document.querySelectorAll("[data-threshold-reset]");
        for (var j = 0; j < resets.length; j++) {
            resets[j].addEventListener("click", onReset);
        }
        if (Object.keys(custom).length) {
            apply();
        } else {
            updatePanels();
        }
    }

    // The same report open in another browser tab changed them.
    window.addEventListener("storage", function (event) {
        if (event.key === storageKey()) {
            custom = loadCustom();
            apply();
        }
    });

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", init);
    } else {
        init();
    }
})();
</script>
"""


def _threshold_script():
    """Script of the adjustable efficiency thresholds."""
    anchors = {
        "critical": float(SCALE_ANCHORS.critical),
        "attention": float(SCALE_ANCHORS.attention),
        "reference": float(SCALE_ANCHORS.reference),
    }
    return (_THRESHOLD_SCRIPT
            .replace("__SCALE__", json.dumps(
                [[position, color] for position, color in EFFICIENCY_COLOR_SCALE]))
            .replace("__ANCHORS__", json.dumps(anchors)))


# Script that adds a CSV icon at the top right of every table of the report
# views and
# exposes window.BasicAnalysisCsv, used by the Export menu to save all the
# tables in one ZIP. A cell gives its data-value (efficiency values, full
# precision) or else its text as shown, without the workload marks; the
# indentation of the metric hierarchy is kept with two spaces per level.
# Tables of the printable report and of the Metric Details are left out.
_TABLE_CSV_SCRIPT = """
<style>
.table-csv-toolbar {
    box-sizing: border-box;
    display: flex;
    justify-content: flex-end;
    max-width: 100%;
    margin: 0 0 2px 0;
}
.table-csv-button {
    display: inline-flex;
    padding: 3px;
    color: #8a97a6;
    background: transparent;
    border: 1px solid transparent;
    border-radius: 4px;
    cursor: pointer;
}
.table-csv-button svg { display: block; width: 14px; height: 14px; }
.table-csv-button:hover,
.table-csv-button:focus-visible {
    color: #1f4e79;
    background: #ffffff;
    border-color: #1f4e79;
}
@media print {
    .table-csv-toolbar { display: none !important; }
}
</style>
<script>
(function () {
    "use strict";

    var SKIP = "[data-basicanalysis-printable-report], #metric-details-modal";
    var ICON = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        + 'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" '
        + 'aria-hidden="true"><path d="M12 3v12M7 10l5 5 5-5M4 20h16"/></svg>';
    var DROP = ".workload-mark, .table-csv-toolbar, [data-csv-skip], script, style";

    function slug(value) {
        return String(value || "")
            .trim()
            .toLowerCase()
            .replace(/[^a-z0-9]+/g, "-")
            .replace(/^-+|-+$/g, "");
    }

    function cellText(cell) {
        var valued = cell.matches("[data-value]")
            ? cell : cell.querySelector("[data-value]");
        if (valued) {
            var number = parseFloat(valued.getAttribute("data-value"));
            if (isFinite(number)) {
                return String(Math.round(number * 1e6) / 1e6);
            }
        }
        var copy = cell.cloneNode(true);
        copy.querySelectorAll(DROP).forEach(function (node) {
            node.remove();
        });
        var text = (copy.textContent || "")
            .replace(/\\u21b3/g, "")
            .replace(/\\s+/g, " ")
            .trim();
        var depth = parseInt(
            cell.style.getPropertyValue("--metric-depth"), 10);
        if (depth > 0) {
            text = new Array(depth + 1).join("  ") + text;
        }
        return text;
    }

    // Rows of the table as arrays of strings, with colspan and rowspan
    // expanded: a header spanning several columns is repeated in each.
    function tableRows(table) {
        var grid = [];
        Array.prototype.forEach.call(table.rows, function (row, r) {
            grid[r] = grid[r] || [];
            var c = 0;
            Array.prototype.forEach.call(row.cells, function (cell) {
                while (grid[r][c] !== undefined) {
                    c += 1;
                }
                var text = cellText(cell);
                var header = cell.tagName === "TH";
                var cols = Math.max(1, cell.colSpan || 1);
                var rows = Math.max(1, cell.rowSpan || 1);
                for (var i = 0; i < rows; i += 1) {
                    grid[r + i] = grid[r + i] || [];
                    for (var j = 0; j < cols; j += 1) {
                        grid[r + i][c + j] =
                            (header || (i === 0 && j === 0)) ? text : "";
                    }
                }
                c += cols;
            });
        });
        return grid.map(function (row) {
            var out = [];
            for (var k = 0; k < row.length; k += 1) {
                out.push(row[k] === undefined ? "" : row[k]);
            }
            return out;
        });
    }

    function toCsv(rows) {
        return "\\ufeff" + rows.map(function (row) {
            return row.map(function (value) {
                return '"' + String(value).replace(/"/g, '""') + '"';
            }).join(",");
        }).join("\\r\\n") + "\\r\\n";
    }

    // First heading of the card, section or view of an element that comes
    // before it in the page.
    function headingOf(element) {
        var container = element.closest(
            ".metric-table-card, section, article") || element.parentElement;
        var heading = null;
        while (container && !heading) {
            heading = container.querySelector("h3, h2, h4");
            if (heading && heading.compareDocumentPosition(element)
                    & Node.DOCUMENT_POSITION_PRECEDING) {
                heading = null;
            }
            container = container.parentElement
                && container.parentElement.closest(
                    ".metric-table-card, section, article");
        }
        return heading;
    }

    // <view>--<table>: the table from data-export-name (the name of
    // its PNG export) or from the heading before it.
    function tableName(table, index) {
        var view = table.closest("[data-guided-view-title]");
        var card = table.closest("[data-export-name]");
        if (card && card.dataset.exportName) {
            return [view ? slug(view.dataset.guidedViewTitle) : "",
                    slug(card.dataset.exportName)]
                .filter(Boolean).join("--");
        }
        var heading = headingOf(table);
        var parts = [];
        if (view) {
            parts.push(slug(view.dataset.guidedViewTitle));
        }
        if (heading) {
            parts.push(slug(heading.textContent));
        }
        return parts.filter(Boolean).join("--") || ("table-" + (index + 1));
    }

    function reportTables() {
        return Array.prototype.filter.call(
            document.querySelectorAll("table"),
            function (table) {
                return !table.closest(SKIP)
                    && !table.hasAttribute("data-no-csv")
                    && table.rows.length > 1;
            });
    }

    function download(text, filename) {
        var blob = new Blob([text], {type: "text/csv;charset=utf-8"});
        var url = URL.createObjectURL(blob);
        var link = document.createElement("a");
        link.href = url;
        link.download = filename;
        document.body.appendChild(link);
        link.click();
        link.remove();
        window.setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
    }

    // [{name, csv}] of every table, with unique names.
    function allTables() {
        var used = {};
        return reportTables().map(function (table, index) {
            var base = tableName(table, index);
            var name = base;
            var suffix = 2;
            while (used[name]) {
                name = base + "-" + suffix;
                suffix += 1;
            }
            used[name] = true;
            return {name: name, csv: toCsv(tableRows(table)), table: table};
        });
    }

    function addButtons() {
        allTables().forEach(function (entry) {
            var table = entry.table;
            if (table.dataset.csvButton) {
                return;
            }
            table.dataset.csvButton = "1";
            var toolbar = document.createElement("div");
            toolbar.className = "table-csv-toolbar";
            toolbar.setAttribute("data-html2canvas-ignore", "true");
            var button = document.createElement("button");
            button.type = "button";
            button.className = "table-csv-button";
            button.innerHTML = ICON;
            button.title = "Download this table as CSV";
            button.setAttribute("aria-label", button.title);
            button.addEventListener("click", function (event) {
                event.stopPropagation();
                download(toCsv(tableRows(table)),
                         "basicanalysis-" + entry.name + ".csv");
            });
            toolbar.appendChild(button);
            var anchor = table.closest(".efficiency-table-wrapper") || table;
            anchor.parentNode.insertBefore(toolbar, anchor);
            alignToolbar(toolbar, table);
        });
    }

    // The icon ends at the right edge of its table, also when the view is
    // shown or the window changes. A table wider than the page scrolls, and
    // the icon stays at the right of the visible part (max-width in CSS).
    function alignToolbar(toolbar, table) {
        function align() {
            var width = table.getBoundingClientRect().right
                - toolbar.getBoundingClientRect().left;
            if (table.offsetWidth && width > 0) {
                toolbar.style.width = Math.round(width) + "px";
            }
        }
        align();
        if (window.ResizeObserver) {
            new ResizeObserver(align).observe(table);
        }
    }

    window.BasicAnalysisCsv = {
        tables: allTables,
        reportTables: reportTables,
        rows: tableRows,
        toCsv: toCsv,
        headingOf: headingOf,
        skip: SKIP
    };

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", addButtons);
    } else {
        addButtons();
    }
})();
</script>
"""


# Copy of a plot as a picture (PNG), to paste it in slides, documents or
# e-mails: a "Copy image" button in the toolbar of every plot, and Ctrl+C
# (Cmd+C) with the mouse over a plot when no text is selected. It wraps
# Plotly.newPlot, so it must run after the plotly library and before the
# plots. The picture is the plot as shown (the execution and the parts
# chosen with the buttons and the legend), at most 960 px wide (text not too
# small on a slide) and at twice that resolution, without the
# buttons: the name of the execution shown takes their place.
PLOT_COPY_SCRIPT = r"""
(function () {
    if (!window.Plotly || window.BasicAnalysisCopyPlot) { return; }
    var COPY_ICON = {width: 24, height: 24, path:
        "M8 2h9a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2V4a2 2 0 0 1 "
        + "2-2zm0 2v12h9V4H8zM3 7h1v13h11v1H3a1 1 0 0 1-1-1V8a1 1 0 0 1 "
        + "1-1z"};
    var hovered = null;
    var COPY_WIDTH = 960;

    function message(text) {
        var box = document.getElementById("ba-copy-message");
        if (!box) {
            box = document.createElement("div");
            box.id = "ba-copy-message";
            box.setAttribute("role", "status");
            box.style.cssText = "position:fixed;right:24px;bottom:24px;"
                + "z-index:10000;background:#1f3b57;color:#fff;"
                + "padding:10px 16px;border-radius:6px;font:14px sans-serif;"
                + "box-shadow:0 2px 8px rgba(0,0,0,.25);max-width:420px";
            document.body.appendChild(box);
        }
        box.textContent = text;
        box.hidden = false;
        clearTimeout(box._timer);
        box._timer = setTimeout(function () { box.hidden = true; }, 3000);
    }

    // The plot as shown, without the buttons; the label of the active button
    // (the execution shown) is written where they were.
    function imageBlob(gd) {
        var layout = JSON.parse(JSON.stringify(gd.layout || {}));
        var full = gd._fullLayout || {};
        // At most COPY_WIDTH wide (as the plots of the assessment slides):
        // wider, the text would be small once the picture is put in a
        // slide or a page.
        var width = Math.min(full.width || gd.clientWidth || COPY_WIDTH,
                             COPY_WIDTH);
        var height = full.height || gd.clientHeight || 450;
        var notes = layout.annotations || [];
        // The first menu chooses the execution (or the view) shown.
        var menu = (layout.updatemenus || [])[0];
        var button = menu && (menu.buttons || [])[menu.active || 0];
        if (button && button.label) {
            notes.push({text: "<b>" + button.label + "</b>",
                        xref: "paper", yref: "paper",
                        x: menu.x || 0, y: menu.y === undefined ? 1 : menu.y,
                        xanchor: menu.xanchor || "left",
                        yanchor: menu.yanchor || "bottom",
                        showarrow: false, align: "left",
                        font: {size: 13, color: "#1f3b57"}});
        }
        delete layout.updatemenus;
        layout.annotations = notes;
        layout.width = width;
        layout.height = height;
        layout.autosize = false;
        return window.Plotly.toImage({data: gd.data, layout: layout},
            {format: "png", width: width, height: height, scale: 2})
            .then(function (url) { return fetch(url); })
            .then(function (answer) { return answer.blob(); });
    }

    function copyPlot(gd) {
        if (!navigator.clipboard || !navigator.clipboard.write
                || !window.ClipboardItem) {
            message("This browser cannot copy pictures: use the camera "
                    + "button of the plot to save it as a PNG file.");
            return;
        }
        var blob = imageBlob(gd);
        navigator.clipboard.write([new ClipboardItem({"image/png": blob})])
            .then(function () {
                message("Image copied: paste it with Ctrl+V.");
            }, function () {
                message("The image could not be copied: use the camera "
                        + "button of the plot to save it as a PNG file.");
            });
    }
    window.BasicAnalysisCopyPlot = copyPlot;

    var newPlot = window.Plotly.newPlot;
    window.Plotly.newPlot = function (gd, data, layout, config) {
        config = Object.assign({}, config || {});
        config.modeBarButtonsToAdd = (config.modeBarButtonsToAdd || [])
            .concat([{name: "copyImage",
                      title: "Copy image (or Ctrl+C over the plot)",
                      icon: COPY_ICON,
                      click: function (plot) { copyPlot(plot); }}]);
        return newPlot.call(this, gd, data, layout, config);
    };

    document.addEventListener("mouseover", function (event) {
        hovered = event.target && event.target.closest
            ? event.target.closest(".js-plotly-plot") : null;
    });
    document.addEventListener("keydown", function (event) {
        if (!(event.ctrlKey || event.metaKey) || event.altKey
                || event.shiftKey || (event.key || "").toLowerCase() !== "c"
                || !hovered || !document.body.contains(hovered)) {
            return;
        }
        var target = event.target;
        if (target && (target.isContentEditable
                || /^(INPUT|TEXTAREA|SELECT)$/.test(target.tagName))) {
            return;
        }
        var selection = window.getSelection && window.getSelection();
        if (selection && selection.toString()) { return; }
        event.preventDefault();
        copyPlot(hovered);
    });
})();
"""


def _report_libraries_html():
    """Scripts with the libraries of the report.

    Plots: the library of the plotly Python package that makes them, written
    in the report, so they do not need internet.
    PNG, ZIP and slides exports: written in the report when the user saved
    them with get_export_libraries.py. Otherwise they are loaded from
    internet in the background: without it, the report works and these
    exports show a message."""
    def inline(code):
        return "<script>{}</script>".format(
            code.replace("</script", "<\\/script"))

    scripts = [inline(get_plotlyjs()), inline(PLOT_COPY_SCRIPT)]
    for name, address, checksum, _licence in EXPORT_LIBRARIES:
        code = read_library(name, checksum)
        scripts.append(inline(code) if code else
                       '<script async src="{}"></script>'.format(address))
    return "\n".join(scripts)


# Assessment slides (Export menu): the script fills the layouts of the slide
# template embedded in the report (POP template by default), see
# report/renderer/html/assessment_pptx.js.
_ASSESSMENT_PPTX_JS = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "report", "renderer", "html", "assessment_pptx.js")
ASSESSMENT_TEMPLATE_PPTX = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "assessment_templates", "pop3.pptx")


def _assessment_pptx_script(template_path=None):
    """Script of the assessment slides and the template it fills (base64),
    or "" when the script or the template is missing."""
    template_path = template_path or ASSESSMENT_TEMPLATE_PPTX
    try:
        with open(_ASSESSMENT_PPTX_JS) as handle:
            script = handle.read()
        with open(template_path, "rb") as handle:
            template = base64.b64encode(handle.read()).decode("ascii")
    except OSError:
        return ""
    return (
        '<script type="application/octet-stream" id="ba-pptx-template" '
        'data-name="{name}">{template}</script>\n'
        '<script>\n{script}\n</script>'
    ).format(
        name=html.escape(os.path.basename(template_path), quote=True),
        template=template,
        script=script.replace("</script", "<\\/script"),
    )


# SM metrics of the computation kernels when the counters cannot be separated
# from the communication kernels (gpuassessment.sm_group_state).
SM_NOT_SEPARATED = "Not separated"


def _format_unavailable_metric_value(raw_value):
    if raw_value == "Non-Avail":
        return "Non-Avail"

    if raw_value == "NaN":
        return "NaN"

    if raw_value == "N/A":
        return "N/A"

    if raw_value == SM_NOT_SEPARATED:
        return SM_NOT_SEPARATED

    return "Non-Avail"

def _build_simple_metric_info():
    """Build the standard POP metric metadata from the knowledge base.

    The knowledge base owns the methodological content.  This function adds
    only presentation details that are specific to the current report, such as
    hierarchy markers used by the legacy Plotly views.
    """

    presentation = {
        "global_eff": {
            "label": "Global efficiency",
            "short_label": "Global",
        },
        "parallel_eff": {
            "label": "-- Parallel efficiency",
            "short_label": "PE",
        },
        "load_balance": {
            "label": "   -- Load balance",
            "short_label": "LB",
        },
        "comm_eff": {
            "label": "   -- Communication efficiency",
            "short_label": "Comm",
        },
        "serial_eff": {
            "label": "      -- Serialization efficiency",
            "short_label": "Ser",
        },
        "transfer_eff": {
            "label": "      -- Transfer efficiency",
            "short_label": "Trans",
        },
        "comp_scale": {
            "label": "-- Computation scalability",
            "short_label": "Comp scale",
        },
        "ipc_scale": {
            "label": "   -- IPC scalability",
            "short_label": "IPC",
        },
        "inst_scale": {
            "label": "   -- Instruction scalability",
            "short_label": "Inst",
        },
        "freq_scale": {
            "label": "   -- Frequency scalability",
            "short_label": "Freq",
        },
    }

    return METRIC_PROVIDER.build(presentation)


# Standard application-level and single-runtime POP metrics are obtained
# through the shared presentation adapter.
SIMPLE_METRIC_INFO = _build_simple_metric_info()


def _build_hybrid_base_metric_info(inner_model):
    """Build the MPI+X metric metadata from the knowledge base.

    The internal ``omp_*`` identifiers are retained for compatibility with the
    current metric files.  Runtime-aware wording is requested from the
    knowledge base using the actual inner runtime (OpenMP, CUDA, HIP, etc.).
    Only report-specific hierarchy labels remain in this module.
    """

    inner_model = inner_model or "OpenMP"
    runtime_family = inner_model.lower()

    presentation = {
        "hybrid_eff": {
            "label": "Hybrid Parallel efficiency",
            "short_label": "Hybrid PE",
        },
        "mpi_parallel_eff": {
            "label": "  -- MPI Parallel efficiency",
            "short_label": " -- MPI PE",
        },
        "mpi_load_balance": {
            "label": "      -- MPI Load balance",
            "short_label": "  -- MPI LB",
        },
        "mpi_comm_eff": {
            "label": "      -- MPI Communication efficiency",
            "short_label": "  -- MPI Comm",
        },
        "serial_eff": {
            "label": "         -- MPI Serialization efficiency",
            "short_label": "    -- MPI Ser",
        },
        "transfer_eff": {
            "label": "         -- MPI Transfer efficiency",
            "short_label": "    -- MPI Trans",
        },
        "omp_parallel_eff": {
            "label": "  -- {} Parallel efficiency".format(inner_model),
            "short_label": "{} PE".format(inner_model),
        },
        "omp_load_balance": {
            "label": "      -- {} Load balance".format(inner_model),
            "short_label": "{} LB".format(inner_model),
        },
        "omp_comm_eff": {
            "label": "      -- {} Communication efficiency".format(inner_model),
            "short_label": "{} Comm".format(inner_model),
        },
        "omp_serial_eff": {
            "label": "         -- {} Serialization efficiency".format(inner_model),
            "short_label": "{} Ser".format(inner_model),
        },
        "omp_transfer_eff": {
            "label": "         -- {} Transfer efficiency".format(inner_model),
            "short_label": "{} Trans".format(inner_model),
        },
    }

    return METRIC_PROVIDER.build(
        presentation,
        runtime=inner_model,
        runtime_family=runtime_family,
    )



def _build_talp_metric_info():
    """Build Host/Device metric metadata from the knowledge base.

    Methodological content comes from the shared knowledge base.  Only
    report-specific labels and hierarchy markers remain in this module.
    """

    presentation = {
        "host_global_eff": {
            "label": "Host Global efficiency",
            "short_label": "Host global",
        },
        "host_parallel_eff": {
            "label": "-- Host Parallel efficiency",
            "short_label": "-- Host PE",
        },
        "mpi_parallel_eff": {
            "label": "   == MPI Parallel efficiency",
            "short_label": " -- MPI PE",
        },
        "mpi_load_balance": {
            "label": "       -- MPI Load balance",
            "short_label": " -- MPI LB",
        },
        "mpi_comm_eff": {
            "label": "       -- MPI Communication efficiency",
            "short_label": " -- MPI Comm",
        },
        "serial_eff": {
            "label": "          -- MPI Serialization efficiency",
            "short_label": "   -- MPI Ser",
        },
        "transfer_eff": {
            "label": "          -- MPI Transfer efficiency",
            "short_label": "   -- MPI Trans",
        },
        "host_other_eff": {
            "label": "   == Host Other Time efficiency",
            "short_label": "   == Host Other",
        },
        "dev_offload_eff": {
            "label": "   == Offloading efficiency",
            "short_label": "   == Offload",
        },
        "host_comp_scale": {
            "label": "-- Host Computation scalability",
            "short_label": "-- Host scale",
        },
        "host_ipc_scale": {
            "label": "   -- IPC scalability",
            "short_label": "IPC",
        },
        "host_inst_scale": {
            "label": "   -- Instruction scalability",
            "short_label": "Inst",
        },
        "host_freq_scale": {
            "label": "   -- Frequency scalability",
            "short_label": "Freq",
        },
        "dev_global_eff": {
            "label": "Device Global efficiency",
            "short_label": "Dev global",
        },
        "dev_parallel_eff": {
            "label": "-- Device Parallel efficiency",
            "short_label": "-- Dev PE",
        },
        "dev_load_balance": {
            "label": "   == Device Load balance",
            "short_label": "   == Dev LB",
        },
        "dev_comm_eff": {
            "label": "   == Device Communication efficiency",
            "short_label": "   == Dev Comm",
        },
        "dev_orches_eff": {
            "label": "   == Device Orchestration efficiency",
            "short_label": "   == Dev Orch",
        },
        "dev_comp_scale": {
            "label": "-- Device Computation scalability",
            "short_label": "-- Dev scale",
        },
    }

    metric_info = METRIC_PROVIDER.build(presentation)

    # These canonical scalability metrics are interpreted specifically as
    # host-side sub-metrics in the Host execution-domain view.
    for metric_key in ("host_ipc_scale", "host_inst_scale", "host_freq_scale"):
        metric_info[metric_key]["type"] = "Host scalability sub-metric"

    return metric_info


TALP_METRIC_INFO = _build_talp_metric_info()



def _build_openmp_metric_info():
    """OpenMP runtime-specific metrics from the shared knowledge base."""

    presentation = {
        "omp_talp_parallel_eff": {"label": "OpenMP Parallel efficiency","short_label":"OMP Parallel"},
        "omp_talp_serial_eff": {"label": "   -- OpenMP Serial efficiency","short_label":"OMP Serial"},
        "omp_talp_load_balance": {"label": "   -- OpenMP Load balance","short_label":"OMP LB"},
        "omp_talp_scheduling_eff": {"label": "   -- OpenMP Scheduling efficiency","short_label":"OMP Sched"},
    }

    return METRIC_PROVIDER.build(presentation)

OPENMP_METRIC_INFO = _build_openmp_metric_info()


def _build_io_metric_info():
    """Build complementary File I/O metric metadata."""

    presentation = {
        "io_cp_eff": {
            "label": "Global I/O Efficiency",
            "short_label": "Global I/O Eff",
        },
        "io_eff": {
            "label": "-- I/O Efficiency",
            "short_label": "I/O Eff",
        },
        "io_da_eff": {
            "label": "   -- Data Access Efficiency",
            "short_label": "Data Access",
        },
        "io_fm_eff": {
            "label": "   -- File Management Efficiency",
            "short_label": "File Mgmt",
        },
        "io_lb": {
            "label": "-- I/O Load Balance",
            "short_label": "I/O LB",
        },
    }

    return METRIC_PROVIDER.build(
        presentation
    )


IO_METRIC_INFO = _build_io_metric_info()


def _build_device_hwc_metric_info():
    """Device hardware counter metrics (nsys2prv GPU metrics)."""

    presentation = {
        "dev_hwc_sm_utilization": {"label": "SM Utilization", "short_label": "SM Util"},
        "dev_hwc_sm_coverage": {"label": "   -- SM Coverage", "short_label": "SM Coverage"},
        "dev_hwc_sm_issue_eff": {"label": "   -- SM Issue Efficiency", "short_label": "SM Issue"},
        "dev_hwc_gpu_active": {"label": "GPU Active (HW counters)", "short_label": "GPU Active"},
        "dev_hwc_achieved_occupancy": {"label": "Achieved Occupancy (run average)", "short_label": "Achieved Occ."},
        "dev_hwc_tensor_activity": {"label": "Tensor Core Activity", "short_label": "Tensor"},
        "dev_hwc_dram_read": {"label": "DRAM Read Bandwidth", "short_label": "DRAM Read"},
        "dev_hwc_dram_write": {"label": "DRAM Write Bandwidth", "short_label": "DRAM Write"},
        "dev_hwc_gpc_clock": {"label": "GPC Clock", "short_label": "GPC Clock"},
    }

    return METRIC_PROVIDER.build(presentation)


DEVICE_HWC_METRIC_INFO = _build_device_hwc_metric_info()

# Multiplicative SM chain: efficiencies, shown with the efficiency colours.
DEVICE_HWC_CHAIN_ORDER = [
    "dev_hwc_sm_utilization",
    "dev_hwc_sm_coverage",
    "dev_hwc_sm_issue_eff",
]

# Indicators: higher is not always better, shown without colours.
DEVICE_HWC_INDICATOR_ORDER = [
    "dev_hwc_gpu_active",
    "dev_hwc_achieved_occupancy",
    "dev_hwc_tensor_activity",
    "dev_hwc_dram_read",
    "dev_hwc_dram_write",
    "dev_hwc_gpc_clock",
]


def _build_gpu_assessment_metric_info():
    """Scaling work, percentages over kernel time and Host time split
    metrics (gpuassessment.py)."""

    presentation = {
        key: {"label": label, "type": "Indicator"}
        for key, label in list(gpuassessment.mod_device_work_doc.items())
        + list(gpuassessment.mod_work_ratio_doc.items())
        + list(gpuassessment.mod_kernel_pct_doc.items())
        + list(gpuassessment.mod_sm_groups_doc.items())
        + list(gpuassessment.mod_host_calls_doc.items())
        + list(gpuassessment.mod_host_offload_doc.items())
        + list(gpuassessment.mod_gpu_usage_doc.items())
    }

    return METRIC_PROVIDER.build(presentation)


GPU_ASSESSMENT_METRIC_INFO = _build_gpu_assessment_metric_info()

DEVICE_WORK_ORDER = list(gpuassessment.mod_device_work_doc)
KERNEL_PCT_ORDER = list(gpuassessment.mod_kernel_pct_doc)
SM_GROUPS_ORDER = list(gpuassessment.mod_sm_groups_doc)
HOST_CALLS_ORDER = list(gpuassessment.mod_host_calls_doc)
HOST_OFFLOAD_ORDER = list(gpuassessment.mod_host_offload_doc)
GPU_USAGE_ORDER = list(gpuassessment.mod_gpu_usage_doc)
WORK_RATIO_ORDER = list(gpuassessment.mod_work_ratio_doc)

# Complementary Metrics, in the order of the analysis
# (doc/design/gpu_assessment_metrics.rst, 2026-12-05): what the GPU did, the
# SM model, how intensely the units were used, how the work grows with the
# workload, and where the Host time goes. Each section has a title, an
# analytical question and a "Read:" line. Indicator tables:
# groups = [(group label or None, [(metric key, row label)])].
# Sections of the Complementary Metrics view: one per question of the analyst,
# in the order of the analysis of the Heterogeneous Model (Device factors are
# based on the useful computation time, so the kernels go first). The view
# opens with all of them closed: title (the factor it explains) and question.
# "blocks": (body name of _build_complementary_cards, title), each one opens
# and closes with its title; None: the body is shown without a title.
# "reading": how to read the section, in the order of the blocks: (block that
# answers, question, what to look at[, (block, text)]). The guide names the
# block, and an item is shown only when its block has content; with (block,
# text), also only when that block has the text ("": any content). Block None:
# the answer is in another section. Every block with a title needs an item
# (tests/test_complementary_sections.py), so update it with the blocks.
COMPLEMENTARY_SECTIONS = OrderedDict([
    # Efficiency Metrics: one section per factor of the Heterogeneous Model,
    # with the direct evidence of the factor.
    ("gpu_distribution", {
        "title": "Device Load Balance",
        "factor": "dev_load_balance",
        "question": "Do all the GPUs have the same useful computation time?",
        "blocks": [
            ("model_load_balance", "Device time model: Load Balance"),
            ("gpu_plot", "Useful computation time of each GPU"),
        ],
        "reading": [
            ("model_load_balance", "How large is the Load Balance part?",
             "the orange part of each GPU: the useful computation it lacks "
             "to reach the busiest GPU."),
            ("gpu_plot",
             "Is one GPU different, or is the work spread unevenly?",
             "a few GPUs far from the mean point to those GPUs or their "
             "nodes; differences in all of them, to the distribution of the "
             "work."),
            ("gpu_plot", "How large is the difference?",
             "the orange band, from the mean to the maximum: the useful "
             "computation that the other GPUs lack to reach the busiest one."),
            ("gpu_plot", "Does the busiest GPU have more work?",
             "hover the GPUs: more kernel instances than the mean point to "
             "the distribution "
             "of the work; the same instances with more time, to longer "
             "kernels or a slower GPU."),
            ("gpu_plot", "Which kernels make the difference?",
             "see Kernel profile (busiest GPU minus the mean) in Other "
             "Views.", ("gpu_imbalance", "")),
        ],
    }),
    ("device_comm", {
        "title": "Device Communication Efficiency",
        "factor": "dev_comm_eff",
        "question": "How much do the GPUs communicate without computing?",
        "blocks": [
            ("model_comm", "Device time model: Communication"),
            ("gpu_time", "Computation and communication of each GPU"),
        ],
        "reading": [
            ("model_comm", "How large is the Communication part?",
             "the magenta part: the data movement of the GPU with the least "
             "idle time beyond the busiest computation. It is the same in "
             "every GPU."),
            ("gpu_time", "Which GPU limits the factor?",
             "the factor is the maximum computation divided by the maximum "
             "computation + communication; they can be in different GPUs."),
            ("gpu_time", "Which operations take the time?",
             "see Device Communication Operations in Other Views.",
             ("device_comm", "")),
        ],
    }),
    ("orchestration", {
        "title": "Device Orchestration Efficiency",
        "factor": "dev_orches_eff",
        "question": "Are the GPUs idle, and what does the Host do meanwhile?",
        "blocks": [
            ("model_orchestration", "Device time model: Orchestration"),
            ("host_orchestration",
             "Host activity during the Orchestration time"),
            ("idle", "Idle time of the GPUs"),
        ],
        "reading": [
            ("model_orchestration", "How large is the Orchestration part?",
             "the green part: GPU idle time, the idle time of the GPU with "
             "the least idle time. It is the same in every GPU and depends "
             "only on the times of the Device."),
            ("host_orchestration",
             "What does the Host do while its GPU is idle?",
             "the textures of the green part of each GPU. It is what "
             "happens at the same time, not necessarily the cause."),
            ("host_orchestration", "Is it the same in every GPU?",
             "a different texture in one GPU points to its process: for "
             "example, it waits in MPI while the others launch kernels."),
            ("host_orchestration",
             "Is it other work, outside MPI and the GPU calls?",
             "look for Host code that could run while the GPU computes, or "
             "on the GPU."),
            ("host_orchestration", "Is it MPI?",
             "the GPU waits for the communication of the Host. Check whether "
             "kernels could run during the MPI calls.",
             ("host_calls", "Host Time in MPI")),
            ("host_orchestration", "Are the launches the limit?",
             "short kernels do not keep the GPU busy between launches. See "
             "the duration of the kernels in Device Computation "
             "Scalability."),
            ("idle", "Are some GPUs more idle than others?",
             "compare the least and the most idle GPU in the table; each GPU "
             "is in Idle time of each GPU, in Other Views."),
            ("idle", "Do the GPU counters agree?",
             "GPU Active is close to 100% minus the mean idle time."),
        ],
    }),
    ("host_calls", {
        "title": "Offloading Efficiency",
        "factor": "dev_offload_eff",
        "question": "Which GPU calls take the time of the Host?",
        "blocks": [
            ("host_model", "Host time model: Offloading"),
            ("host_offload", "Parts of U + W (useful computation and GPU "
                             "calls)"),
            # The GPU call profile (share, calls and duration) is nested
            # in this block, under the table (meeting, 2026-12-21).
            ("host_calls", "Whole Host time (MPI included) and GPU call "
                           "profile"),
        ],
        "reading": [
            ("host_model", "How large is the GPU-call part?",
             "the green parts: the time of each Host unit in GPU calls W. "
             "Offloading Efficiency is U / (U + W); MPI and the other Host "
             "time (light red) are not part of it."),
            ("host_model", "Is it the same in every process?",
             "a process with more green than the others drives its GPU "
             "differently: more launches, copies or waits."),
            ("host_offload", "Does the Host wait for the Device?",
             "synchronization while the Device works is expected when the "
             "Host has nothing else to do; while the Device is idle, it is "
             "lost time for both."),
            ("host_offload", "Does the Host spend its time launching kernels?",
             "many instances of short kernels. See the duration of the "
             "kernels in Device Computation Scalability."),
            ("host_offload", "Is it memory management?",
             "repeated allocations or small copies can be reused or "
             "grouped."),
            ("host_calls", "How much of the whole run is it?",
             "the factor does not count the MPI time. When MPI takes most of "
             "the Host time, the GPU calls are a small part of the run.",
             ("host_calls", "Host Time in MPI")),
            ("host_calls", "Many calls or long calls?",
             "GPU call profile: compare the tabs Calls and Duration of one "
             "call for the calls with the largest share.",
             ("host_calls", "GPU call profile")),
        ],
    }),
    ("computation", {
        "title": "Device Computation Scalability",
        "factor": "dev_comp_scale",
        "question": "Which kernels take the time, and why does it change: "
                    "more work, or a different use of the GPU?",
        "blocks": [
            ("dcs_model", "Kernel time model: Computation Scalability"),
            ("kernel_plot", "Kernel profile (kernel time, instances and duration)"),
            ("counters", "Microarchitectural Resource Utilization"),
            ("sm", "SM utilization"),
            ("counters_missing", None),
        ],
        "reading": [
            ("dcs_model", "Does the kernel time grow?",
             "the purple part: the kernel time above the one expected from "
             "the reference. The next blocks tell whether the kernels do "
             "more work or use the GPU less."),
            ("kernel_plot", "Which kernels are worth analysing?",
             "those with the largest share. The Device factors are based on "
             "the useful computation time, so start here."),
            ("kernel_plot", "Why does a kernel take a large share?",
             "it runs many times (instances), or each instance is long."),
            ("kernel_plot", "Are there many short instances?",
             "their launch cost can be comparable to their duration. Continue "
             "with Offloading Efficiency and Device Orchestration "
             "Efficiency."),
            ("kernel_plot", "Which kernels make the kernel time grow?",
             "the last kernels of the plot, when they are not among the "
             "largest; all of them are in Kernel profile (total time), in "
             "Other Views.", ("kernel_added", "")),
            # GPU counters.
            ("counters", "Computational resources or device memory?",
             "tab Kernel time: high memory activity with low computation "
             "points to kernels limited by the device memory; low values of "
             "both, to kernels that do not use the GPU fully."),
            ("counters", "Do the kernels do more work?",
             "the time at full use (table below the tabs): when it grows "
             "like the kernel time, there is more work; when the kernel time "
             "grows more, the kernels use the GPU less.",
             ("kernel_added", "")),
            ("counters", "Is the GPU also active without compute kernels?",
             "tab GPU Active: values clearly lower than in the tab Kernel "
             "time mean that it is, for example with communication kernels."),
            ("sm", "Do the kernels use all the SMs?",
             "SM Utilization = SM Coverage \u00d7 SM Issue Efficiency. "
             "SMs without work lower the first one; SMs with work that do "
             "not issue instructions, the second one."),
        ],
    }),
    # Other Views: details of specific components and operations (kernels,
    # communication operations, GPUs and streams), not the evidence of one
    # factor.
    ("other_kernels", {
        "title": "Kernels",
        "group": "other",
        "question": "Which kernels make the difference between the GPUs and "
                    "between the executions?",
        "blocks": [
            ("kernel_added", "Kernel profile (total time)"),
            ("gpu_imbalance", "Kernel profile (busiest GPU minus the mean)"),
        ],
        "reading": [
            ("kernel_added", "Which kernels make the kernel time grow?",
             "those in colour. They are not always the kernels that take the "
             "most time. Their instances and duration are in Device "
             "Computation Scalability."),
            ("gpu_imbalance", "Which kernels make the busiest GPU different?",
             "those with the largest values to the right take more time in "
             "the busiest GPU than in the mean of the GPUs."),
        ],
    }),
    ("other_comm", {
        "title": "Device Communication Operations",
        "group": "other",
        "question": "Which communication operations take the time of the "
                    "GPUs?",
        "blocks": [
            ("device_comm", "Communication operations"),
            ("copy_sizes", "Copies by size"),
        ],
        "reading": [
            ("device_comm", "Which operations take the time?",
             "those with the largest Not overlapping value. Only the "
             "communication not overlapping with computation lowers Device "
             "Communication Efficiency; the Overlap does not."),
            ("device_comm", "Are the operations of one type similar?",
             "a median far from the mean, or a maximum far from the median, "
             "means operations of very different duration."),
            ("device_comm", "Does the communication grow with the executions?",
             "the ratios to the first execution show whether there are more "
             "calls per GPU, or longer ones.",
             ("device_comm", "<th>Execution</th>")),
            ("copy_sizes", "Are there many small copies?",
             "a size range with many copies, a large share of the time and "
             "few bytes. The fixed cost of each copy dominates; group "
             "them."),
        ],
    }),
    ("other_gpus", {
        "title": "GPUs and Streams",
        "group": "other",
        "question": "How idle is each GPU, and do the streams of a process "
                    "run at the same time?",
        "blocks": [
            ("idle_each", "Idle time of each GPU"),
            ("streams", "Streams of each process"),
        ],
        "reading": [
            ("idle_each", "Are some GPUs more idle than others?",
             "the least idle GPU gives Device Orchestration Efficiency; the "
             "others also have less computation or communication. See Device "
             "Load Balance."),
            ("streams", "Do the kernels of a process run at the same time?",
             "with one stream, or streams that are not busy together, they "
             "run one after the other."),
        ],
    }),
])

# Headings of the two groups of sections.
COMPLEMENTARY_GROUPS = OrderedDict([
    ("efficiency", ("Efficiency Metrics",
                    "The evidence of each factor of the Heterogeneous "
                    "Model.")),
    ("other", ("Other Views",
               "Details of the kernels, the communication operations, the "
               "GPUs and the streams.")),
])

# Indicator tables of the sections: groups = [(group label or None, [(metric
# key, row label)])].
COMPLEMENTARY_CARDS = OrderedDict([
    # ---- Times ----
    ("streams", {
        "table_label": "Streams",
        "groups": [(None, [
            ("dev_streams_per_process", "Streams with Kernels per Process"),
            ("dev_stream_overlap",
             "Kernel-Active Time with Two or More Streams Busy (%)"),
            ("dev_stream_max_concurrent",
             "Most Streams Running Kernels at Once"),
        ])],
    }),
    # The time of the communication. Its operations (memcpy, memset, NCCL) are
    # Device communication operations (memcpy, memset, NCCL kernels).
    # Time of the GPUs, with the idle time by Host activity (gpuidle).
    ("idle", {
        "table_label": "Idle time of the GPUs",
        "groups": [(None, [
            ("dev_compute_gpu_pct",
             "Compute kernels, mean of the GPUs (% of the execution time)"),
            ("dev_transfer_gpu_pct", "Communication not overlapping with computation, "
             "mean of the GPUs (% of the execution time)"),
            ("dev_idle_time", "Idle time, mean of the GPUs"),
            ("dev_idle_pct",
             "Idle time, mean of the GPUs (% of the execution time)"),
            ("dev_idle_min", "Least idle GPU (% of the execution time): gives "
             "the factor"),
            ("dev_idle_max", "Most idle GPU (% of the execution time)"),
        ]), ("GPU idle (% of the execution time) and, at the same time, the "
             "Host", [
            ("dev_idle_outside", "Outside MPI and GPU calls (other work)"),
            ("dev_idle_mpi", "In MPI calls"),
            ("dev_idle_launch", "In kernel launch calls"),
            ("dev_idle_sync", "In synchronization calls"),
            ("dev_idle_memory", "In memory calls"),
            ("dev_idle_graph", "In graph management calls"),
            ("dev_idle_other", "In other GPU calls"),
        ]), ("Check with the GPU counters", [
            ("dev_hwc_gpu_active", "GPU Active (HW counters): close to 100% "
             "\u2212 mean idle time"),
        ])],
    }),
    ("host_offload", {
        "table_label": "Useful computation + GPU calls, U + W (%)",
        "groups": [(None, [
            ("offload_useful",
             "Useful Host computation = Offloading Efficiency"),
        ]), ("Host in GPU calls", [
            ("offload_sync_busy", "Synchronization, while the Device works"),
            ("offload_sync_idle", "Synchronization, while the Device is idle"),
            ("offload_sync", "Synchronization"),
            ("offload_launch", "Kernel launch"),
            ("offload_memory", "Memory"),
            ("offload_graph", "Graph management"),
            ("offload_other", "Other GPU calls"),
        ]), ("Not in the factor: Host Other Time Efficiency", [
            ("offload_not_useful", "Other Host time, neither useful nor GPU "
                                   "calls (I/O, time without Running state; "
                                   "% of the Host time outside MPI)"),
        ])],
    }),
    ("host_calls", {
        "table_label": "Host time (%)",
    }),
    # ---- GPU hardware counters (nsys2prv) ----
    # The work of the counters in seconds, with the kernel time to compare.
    ("hwc_work", {
        "table_label": "Time at full use",
        "groups": [(None, [
            ("dev_kernel_time", "Kernel time (measured)"),
        ]), ("Computational resources", [
            ("dev_sm_issue_seconds", "SM Issue"),
            ("dev_tensor_seconds", "Tensor Core"),
        ]), ("Device memory", [
            ("dev_dram_read_seconds", "DRAM Read"),
            ("dev_dram_write_seconds", "DRAM Write"),
        ])],
    }),
    # The values relative to the elapsed time, the kernel time and GPU
    # Active are in the tabs of Microarchitectural Resource Utilization, the
    # SM Utilization in the SM tables, the Achieved Occupancy in the table
    # of the tab GPU Active and the GPC Clock below the tabs. The work of the counters as ratios and
    # scalability, and the estimate during the compute kernels only, are in
    # the CSV files, not in the view.
    # Under the plot of the tab GPU Active of Microarchitectural Resource
    # Utilization: the values with their Metric Details.
    ("hwc_active", {
        "table_label": "Relative to GPU Active",
        "groups": [("Computational resources", [
            ("dev_hwc_tensor_activity", "Tensor Core Activity (% of cycles)"),
            ("dev_hwc_achieved_occupancy", "Achieved Occupancy"),
        ]), ("Device memory", [
            ("dev_hwc_dram_read", "DRAM Read Bandwidth (% of peak)"),
            ("dev_hwc_dram_write", "DRAM Write Bandwidth (% of peak)"),
        ])],
    }),
    # Next to the SM Utilization Efficiency table (_build_sm_context_html).
    ("sm_context", {
        "shares": ("Part of the counter samples with", [
            ("dev_sm_share_compute", "Only computation kernels"),
            ("dev_sm_share_comm", "Only communication kernels"),
            ("dev_sm_share_both", "Both at the same time"),
            ("dev_sm_share_none", "No kernels"),
        ]),
        "comm": [("Only communication kernels", [
            ("dev_sm_comm_utilization", "SM Utilization"),
            ("dev_sm_comm_coverage", "SM Coverage"),
            ("dev_sm_comm_issue_eff", "SM Issue Efficiency"),
        ]), ("Both at the same time", [
            ("dev_sm_both_utilization", "SM Utilization"),
            ("dev_sm_both_coverage", "SM Coverage"),
            ("dev_sm_both_issue_eff", "SM Issue Efficiency"),
        ])],
        "whole": [
            ("dev_hwc_sm_utilization", "SM Utilization"),
            # Only with communication kernels: without them they are in the
            # SM Utilization Efficiency table.
            ("dev_hwc_sm_coverage", "SM Coverage"),
            ("dev_hwc_sm_issue_eff", "SM Issue Efficiency"),
            ("dev_hwc_gpu_active", "GPU Active"),
            ("dev_sm_whole_use",
             "SM use over the whole execution (GPU Active \u00d7 SM "
             "Utilization)"),
        ],
    }),
])


# Body name -> section that shows it (for the Metric Details links).
COMPLEMENTARY_PART_SECTION = {
    part: name
    for name, spec in COMPLEMENTARY_SECTIONS.items()
    for part, _title in spec["blocks"]
}

GPU_ASSESSMENT_UNITS = {
    key: ("s" if key == "dev_kernel_time"
          or key in gpuassessment.DEVICE_WORK_SECONDS else "%")
    for key in (DEVICE_WORK_ORDER + KERNEL_PCT_ORDER + SM_GROUPS_ORDER
                + HOST_CALLS_ORDER
                + HOST_OFFLOAD_ORDER)
}
GPU_ASSESSMENT_UNITS.update({key: "\u00d7" for key in WORK_RATIO_ORDER})
GPU_ASSESSMENT_UNITS.update({
    "dev_transfer_time": "s", "dev_gpu_busy": "%",
    "dev_execution_time": "s", "dev_compute_time_mean": "s",
    "dev_comm_time_mean": "s",
    "dev_kernel_launches": "", "dev_kernel_mean": "\u00b5s",
    "dev_kernel_concurrency": "",
    "dev_no_kernel_in_mpi": "%", "dev_mpi_in_no_kernel": "%",
    "dev_kernel_time_lt10us": "%", "dev_kernel_time_10_100us": "%",
    "dev_kernel_time_100us_1ms": "%", "dev_kernel_time_ge1ms": "%",
    "dev_streams_per_process": "", "dev_stream_overlap": "%",
    "dev_stream_max_concurrent": "",
    "dev_transfer_busy_pct": "%", "dev_h2d_transfers": "",
    "dev_transfer_gpu_pct": "%", "dev_transfer_kernel_pct": "%",
    "dev_d2d_transfers": "", "dev_d2d_volume": "MB",
    "dev_d2d_mean_size": "B",
    "dev_d2h_transfers": "", "dev_h2d_volume": "MB", "dev_d2h_volume": "MB",
    "dev_h2d_mean_size": "B", "dev_d2h_mean_size": "B",
    "dev_processes_per_gpu": "", "dev_gpu_active_mean": "s",
    "dev_gpu_active_max": "s", "dev_gpu_active_balance": "%",
    "dev_gpu_launch_balance": "%", "dev_gpu_kernel_mean_spread": "",
    "dev_busiest_launches_diff": "%", "dev_busiest_duration_diff": "%",
    "dev_launches_per_mpi": "", "host_time_between_mpi": "\u00b5s",
})
GPU_ASSESSMENT_UNITS.update({
    key: "%" for key in GPU_USAGE_ORDER
    if key == "dev_compute_gpu_pct" or key.startswith("dev_idle_")})
GPU_ASSESSMENT_UNITS["dev_idle_time"] = "s"


HYBRID_ORDER = [
    "hybrid_eff",
    "mpi_parallel_eff",
    "mpi_load_balance",
    "mpi_comm_eff",
    "serial_eff",
    "transfer_eff",
    "omp_parallel_eff",
    "omp_load_balance",
    "omp_comm_eff",
]

OMP_COMM_ORDER = [
    "omp_serial_eff",
    "omp_transfer_eff",
]


OVERVIEW_LABELS = {
    "elapsed_time": "Elapsed time (s)",
    "efficiency": "Efficiency (-)",
    "speedup": "Speedup (×)",
    "ipc": "Average IPC (inst/cycle)",
    "freq": "Average frequency (GHz)",
}


OPENMP_ORDER = [
    "omp_talp_parallel_eff",
    "omp_talp_serial_eff",
    "omp_talp_load_balance",
    "omp_talp_scheduling_eff",
]


IO_ORDER = [
    "io_cp_eff",
    "io_eff",
    "io_da_eff",
    "io_fm_eff",
    "io_lb",
]

def _tree_node(metric_key, children=None):
    return {"metric": metric_key, "children": children or []}


# Application-level POP view.  Global Metrics intentionally stop at
# Communication Efficiency.  Serialization and Transfer are runtime-level
# explanations and are therefore shown only in the Parallel Runtime Model.
GLOBAL_TREE = [
    _tree_node("global_eff", [
        _tree_node("parallel_eff", [
            _tree_node("load_balance"),
            _tree_node("comm_eff"),
        ]),
        _tree_node("comp_scale", [
            _tree_node("ipc_scale"),
            _tree_node("inst_scale"),
            _tree_node("freq_scale"),
        ]),
    ])
]

# Runtime views are rooted at Parallel Efficiency.  The available depth is
# determined by the performance model: MPI can expose Serialization and
# Transfer through Dimemas, while other simple runtimes currently stop at
# Load Balance and Communication Efficiency.
GLOBAL_PARALLEL_TREE = [
    _tree_node("parallel_eff", [
        _tree_node("load_balance"),
        _tree_node("comm_eff", [
            _tree_node("serial_eff"),
            _tree_node("transfer_eff"),
        ]),
    ])
]

# Global I/O Efficiency = I/O Efficiency x I/O Load Balance;
# I/O Efficiency = Data Access Efficiency x File Management Efficiency.
IO_TREE = [
    _tree_node("io_cp_eff", [
        _tree_node("io_eff", [
            _tree_node("io_da_eff"),
            _tree_node("io_fm_eff"),
        ]),
        _tree_node("io_lb"),
    ])
]

MPI_RUNTIME_TREE = [
    _tree_node("mpi_parallel_eff", [
        _tree_node("mpi_load_balance"),
        _tree_node("mpi_comm_eff", [
            _tree_node("serial_eff"),
            _tree_node("transfer_eff"),
        ]),
    ])
]

INNER_RUNTIME_TREE = [
    _tree_node("omp_parallel_eff", [
        _tree_node("omp_load_balance"),
        _tree_node("omp_comm_eff", [
            _tree_node("omp_serial_eff"),
            _tree_node("omp_transfer_eff"),
        ]),
    ])
]

HYBRID_TREE = [
    _tree_node("hybrid_eff", [
        _tree_node("mpi_parallel_eff", [
            _tree_node("mpi_load_balance"),
            _tree_node("mpi_comm_eff", [
                _tree_node("serial_eff"),
                _tree_node("transfer_eff"),
            ]),
        ]),
        _tree_node("omp_parallel_eff", [
            _tree_node("omp_load_balance"),
            _tree_node("omp_comm_eff", [
                _tree_node("omp_serial_eff"),
                _tree_node("omp_transfer_eff"),
            ]),
        ]),
    ])
]

TALP_TREE = [
    _tree_node("host_global_eff", [
        _tree_node("host_parallel_eff", [
            _tree_node("mpi_parallel_eff", [
                _tree_node("mpi_load_balance"),
                _tree_node("mpi_comm_eff", [
                    _tree_node("serial_eff"),
                    _tree_node("transfer_eff"),
                ]),
            ]),
            _tree_node("host_other_eff"),
            _tree_node("dev_offload_eff"),
        ]),
        _tree_node("host_comp_scale", [
            _tree_node("host_ipc_scale"),
            _tree_node("host_inst_scale"),
            _tree_node("host_freq_scale"),
        ]),
    ]),
    _tree_node("dev_global_eff", [
        _tree_node("dev_parallel_eff", [
            _tree_node("dev_load_balance"),
            _tree_node("dev_comm_eff"),
            _tree_node("dev_orches_eff"),
        ]),
        _tree_node("dev_comp_scale"),
    ]),
]

HOST_TREE = [
    _tree_node("host_global_eff", [
        _tree_node("host_parallel_eff", [
            _tree_node("mpi_parallel_eff", [
                _tree_node("mpi_load_balance"),
                _tree_node("mpi_comm_eff", [
                    _tree_node("serial_eff"),
                    _tree_node("transfer_eff"),
                ]),
            ]),
            _tree_node("host_other_eff"),
            _tree_node("dev_offload_eff"),
        ]),
        _tree_node("host_comp_scale", [
            _tree_node("host_ipc_scale"),
            _tree_node("host_inst_scale"),
            _tree_node("host_freq_scale"),
        ]),
    ])
]

DEVICE_TREE = [
    _tree_node("dev_global_eff", [
        _tree_node("dev_parallel_eff", [
            _tree_node("dev_load_balance"),
            _tree_node("dev_comm_eff"),
            _tree_node("dev_orches_eff"),
        ]),
        _tree_node("dev_comp_scale"),
    ])
]

DEVICE_RUNTIME_TREE = [
    _tree_node("dev_parallel_eff", [
        _tree_node("dev_load_balance"),
        _tree_node("dev_comm_eff"),
        _tree_node("dev_orches_eff"),
    ])
]

OPENMP_TREE = [
    _tree_node("omp_talp_parallel_eff", [
        _tree_node("omp_talp_serial_eff"),
        _tree_node("omp_talp_load_balance"),
        _tree_node("omp_talp_scheduling_eff"),
    ])
]

DEVICE_HWC_TREE = [
    _tree_node("dev_hwc_sm_utilization", [
        _tree_node("dev_hwc_sm_coverage"),
        _tree_node("dev_hwc_sm_issue_eff"),
    ])
]


GLOBAL_GPU_TREE = [
    _tree_node("global_eff", [
        _tree_node("parallel_eff", [
            _tree_node("load_balance"),
            _tree_node("comm_eff"),
        ]),
        _tree_node("comp_scale"),
    ])
]


# Computation Scalability is an independent analytical view.
# The semantic ScalabilityAnalysisBuilder determines which nodes are
# available for the current execution model.
SCALABILITY_TREE = [
    _tree_node(
        "comp_scale",
        [
            _tree_node("ipc_scale"),
            _tree_node("inst_scale"),
            _tree_node("freq_scale"),
        ],
    )
]


def _default_metric_thresholds():
    """Return the provider-level fallback efficiency thresholds."""
    return KNOWLEDGE_PROVIDER.default_thresholds


def _build_metric_knowledge(
        metric_keys,
        runtime=None,
        runtime_family=None):
    """Resolve typed semantic knowledge for report metrics.

    Parameters
    ----------
    metric_keys
        Metric identifiers used by the report section.
    runtime
        Optional runtime used to resolve template-based metrics such as
        ``omp_parallel_eff``. Despite their historical names, these aliases may
        represent OpenMP, CUDA, HIP, or another inner runtime.
    runtime_family
        Optional normalized runtime family. When omitted, the provider derives
        it from ``runtime``.

    Returns
    -------
    dict
        Mapping from the report metric identifier to an immutable
        ``MetricKnowledge`` object.
    """

    metric_knowledge = {}

    for metric_key in metric_keys:
        metric_knowledge[metric_key] = KNOWLEDGE_PROVIDER.get(
            metric_key,
            runtime=runtime,
            runtime_family=runtime_family,
        )

    return metric_knowledge


def _format_overview_value(key, value):
    if value in ["Non-Avail", "N/A", "NaN", None]:
        return str(value)

    try:
        value = float(value)
    except Exception:
        return str(value)

    if key and key.startswith("resources_"):
        return "{:g}".format(value)

    return "{:.2f}".format(value)


def _build_scaling_analysis_group(
        title,
        description,
        content):
    """
    Build a visual group for related Scaling analysis plots.
    """

    if not content:
        return ""

    return """
    <section class="scaling-analysis-group">
        <div class="scaling-analysis-group-header">
            <h2>{title}</h2>
            <p>{description}</p>
        </div>

        <div class="scaling-analysis-group-content">
            {content}
        </div>
    </section>
    """.format(
        title=title,
        description=description,
        content=content,
    )


def _has_values(metric_values, trace_list):
    """Whether a metric has a value (not Non-Avail/NaN) for some trace."""
    return any(
        _clean_value((metric_values or {}).get(trace)) is not None
        for trace in trace_list
    )


def _device_frequency_ghz(device_hwc_factors, trace_list):
    """Average Device frequency (GHz) of each trace: the GPC clock of the
    GPU hardware counters (MHz), averaged while the GPU is active."""

    clock = (device_hwc_factors or {}).get("dev_hwc_gpc_clock", {})
    values = {}
    for trace in trace_list:
        value = _clean_value(clock.get(trace))
        values[trace] = (value / 1000.0 if value is not None
                         else "Non-Avail")
    return values


def _overview_rows(other_metrics, trace_list, has_gpu=False,
                   device_hwc_factors=None):
    """Sections of the General metrics table: (section, [(label, key,
    values)]). The key gives the workload mark (None: no mark).

    With a user-defined workload, Efficiency and Speedup are shown twice:
    the traditional values (elapsed time and resources only) and the
    workload-adjusted values. In GPU traces, IPC and frequency are those of
    the Host (CPU counters, Extrae) and of the Device (GPU counters), and
    Efficiency and Speedup are given for the Device (GPUs) and the Host
    (processes and threads), with the number of units and of nodes."""

    def values(key):
        return other_metrics.get(key, {})

    workload = _has_values(values("efficiency_traditional"), trace_list)
    domains = (("Device", "dev"), ("Host", "host"))
    performance = []
    resources = []
    if "host_speedup" in other_metrics:
        if workload:
            performance += [
                ("{} efficiency (-)".format(name), None,
                 values(key + "_efficiency_traditional"))
                for name, key in domains]
            performance.append(
                ("Speedup (\u00d7)", None, values("speedup_traditional")))
        for name, key in domains:
            performance += [
                (label.format("Workload-adjusted " + name if workload
                              else name), key + metric, values(key + metric))
                for label, metric in (("{} efficiency (-)", "_efficiency"),
                                      ("{} speedup (\u00d7)", "_speedup"))]
        resources = [("Resources", [
            ("Nodes", "resources_nodes", values("resources_nodes")),
            ("GPUs", "resources_devices", values("resources_devices")),
            ("Host processes and threads", "resources_host",
             values("resources_host")),
        ])]
    elif workload:
        performance += [
            ("Efficiency (-)", None, values("efficiency_traditional")),
            ("Speedup (\u00d7)", None, values("speedup_traditional")),
            ("Workload-adjusted efficiency (-)", "efficiency",
             values("efficiency")),
            ("Workload-adjusted speedup (\u00d7)", "speedup",
             values("speedup")),
        ]
    else:
        performance += [
            (OVERVIEW_LABELS["efficiency"], "efficiency", values("efficiency")),
            (OVERVIEW_LABELS["speedup"], "speedup", values("speedup")),
        ]

    if has_gpu:
        microarchitecture = [
            ("Host average IPC (inst/cycle)", "ipc", values("ipc")),
            ("Host average frequency (GHz)", "freq", values("freq")),
            ("Device average frequency (GHz)", None,
             _device_frequency_ghz(device_hwc_factors, trace_list)),
        ]
    else:
        microarchitecture = [
            (OVERVIEW_LABELS["ipc"], "ipc", values("ipc")),
            (OVERVIEW_LABELS["freq"], "freq", values("freq")),
        ]

    return [
        ("Runtime", [(OVERVIEW_LABELS["elapsed_time"], "elapsed_time",
                      values("elapsed_time"))]),
    ] + resources + [
        ("Performance", performance),
        ("Microarchitecture", microarchitecture),
    ]


def _build_comparison_notice_html(trace_list, trace_mode):
    """Notice of the Execution Overview in a comparison: the groups, the
    reference of each one, and what differs between Extrae and nsys2prv."""

    if not is_comparison_mode(trace_list, trace_mode):
        return ""
    with_nsys2prv = has_nsys2prv_trace(trace_list, trace_mode)
    return """
    <div class="analysis-scope-note">
        <h3>{title}</h3>
        <p>
            Each column is named with its group, {kind}. Speedup, Efficiency
            and the scalability metrics use strong scaling and are relative
            to the first trace. {references}. {reading} Empty cells are
            metrics that do not apply to a trace.
        </p>
        {notes}
    </div>
    """.format(
        title=("Comparison of Extrae and nsys2prv traces" if with_nsys2prv
               else "Comparison of programming models"),
        kind=("the tool or programming model of the trace" if with_nsys2prv
              else "the programming model of the trace"),
        references=". ".join(
            "{}: <code>{}</code>".format(
                label, html.escape(os.path.basename(trace)))
            for label, trace in (
                text.split(": ", 1) for text in reference_descriptions(
                    trace_list, trace_mode))),
        reading=html.escape(REFERENCE_NOTE),
        notes="<ul>{}</ul>".format("".join(
            "<li>{}</li>".format(html.escape(note))
            for note in nsys2prv_comparison_notes(trace_list, trace_mode)))
        if with_nsys2prv else "",
    )


def _build_overview_table_html(other_metrics, trace_list, trace_labels,
                               has_gpu=False, device_hwc_factors=None):

    headers = trace_labels

    lines = []
    lines.append("<table class='metric-table'>")

    lines.append("<thead><tr>")
    lines.append("<th>Metric</th>")
    for header in headers:
        lines.append("<th>{}</th>".format(_column_header_html(header)))
    lines.append("</tr></thead>")

    lines.append("<tbody>")

    for section_name, rows in _overview_rows(
            other_metrics, trace_list, has_gpu, device_hwc_factors):
        # Section header row
        lines.append(
            "<tr><td colspan='{}' style='font-weight:bold;background:#eee;text-align:left'>{}</td></tr>".format(
                len(headers) + 1, section_name
            )
        )

        for label, key, metric_values in rows:
            lines.append("<tr>")
            lines.append("<td>{}{}</td>".format(
                html.escape(label),
                _workload_mark_html(key) if key else ""))

            for trace in trace_list:
                value = metric_values.get(trace, "Non-Avail")
                lines.append("<td>{}</td>".format(
                    _format_overview_value(key, value)))

            lines.append("</tr>")

    lines.append("</tbody>")
    lines.append("</table>")
    return "\n".join(lines)


def _has_io_metrics(other_metrics, trace_list):
    """Return whether File I/O activity was detected in any execution."""

    for trace in trace_list:
        if _clean_value(
            _read_metric(
                other_metrics,
                "io_eff",
                trace,
            )
        ) is not None:
            return True

    return False


def _format_io_diagnostic(value, unit):
    """Format an I/O diagnostic for the report."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return html.escape(str(value))

    if unit == '%':
        return '{0:.2f}%'.format(value)

    if unit == 's':
        return '{0:.3f}'.format(value)

    if unit == 'count':
        return '{0:,.0f}'.format(value)

    if unit == 'bytes':
        return format_bytes(value)

    return '{0:,.1f}'.format(value)


def _io_diagnostic_values(other_metrics, key, trace_list):
    return [
        other_metrics.get(key, {}).get(trace, IO_NON_AVAIL)
        for trace in trace_list
    ]


def _build_io_diagnostics_table_html(other_metrics, trace_list, trace_labels,
                                     groups=IO_TIME_DIAGNOSTIC_GROUPS):
    """Table of I/O diagnostics, one row per diagnostic and one column per
    execution, in groups of (title, keys); a group without title has no
    title row.

    The diagnostics are not efficiencies, so they are shown without the
    efficiency colors. Rows of calls or APIs that no trace uses are omitted.
    Returns an empty string when no trace has these diagnostics.
    """
    rows = []

    for title, keys in groups:
        group_rows = []

        for key in keys:
            values = _io_diagnostic_values(other_metrics, key, trace_list)

            if is_unused_diagnostic(values):
                continue

            label, unit = IO_DIAGNOSTICS_DOC[key]
            label = label.replace('(us)', '(\u00b5s)')

            cells = ''.join(
                '<td>{}</td>'.format(_format_io_diagnostic(value, unit))
                for value in values
            )
            group_rows.append(
                '<tr><td>{}</td>{}</tr>'.format(html.escape(label), cells))

        if group_rows and title:
            rows.append(
                "<tr><td colspan='{}'>{}</td></tr>".format(
                    len(trace_list) + 1, html.escape(title)))

        rows.extend(group_rows)

    if not rows:
        return ""

    header = ''.join(
        '<th>{}</th>'.format(_column_header_html(label))
        for label in trace_labels)

    return (
        "<table class='metric-table io-diagnostics-table'>"
        "<thead><tr><th>I/O diagnostic</th>{}</tr></thead>"
        "<tbody>{}</tbody></table>".format(header, ''.join(rows))
    )


def _build_io_call_table_html(other_metrics, trace_list, trace_labels,
                              operations, quantities):
    """Table of the diagnostics io_<operation>_<quantity>: one row per
    operation and, for each execution, one column per (quantity, label).
    Operations that no trace uses are omitted. Returns an empty string when
    no operation has values."""
    rows = []

    for operation in operations:
        cells = []
        values_used = []

        for position in range(len(trace_list)):
            for quantity, _ in quantities:
                key = 'io_{}_{}'.format(operation, quantity)
                value = other_metrics.get(key, {}).get(
                    trace_list[position], IO_NON_AVAIL)
                values_used.append(value)
                cells.append('<td{}>{}</td>'.format(
                    " class='io-execution-start'"
                    if quantity == quantities[0][0] else '',
                    _format_io_diagnostic(value, IO_DIAGNOSTICS_DOC[key][1])))

        if is_unused_diagnostic(values_used):
            continue

        rows.append('<tr><td>{}</td>{}</tr>'.format(
            html.escape(IO_OPERATION_LABELS[operation]), ''.join(cells)))

    if not rows:
        return ""

    executions = ''.join(
        "<th class='io-execution-start' colspan='{}'>{}</th>".format(
            len(quantities), html.escape(label))
        for label in trace_labels
    )
    columns = ''.join(
        "<th{}>{}</th>".format(
            " class='io-execution-start'" if position == 0 else '',
            html.escape(label))
        for _ in trace_labels
        for position, (_, label) in enumerate(quantities)
    )

    return (
        "<div class='io-table-wrap'>"
        "<table class='metric-table io-diagnostics-table io-call-table'>"
        "<thead><tr><th rowspan='2'>Call</th>{}</tr><tr>{}</tr></thead>"
        "<tbody>{}</tbody></table></div>".format(
            executions, columns, ''.join(rows))
    )


def _build_io_card_html(title, note, body_html, printable=False,
                        export_name="", trace_column_description=""):
    """Card of the I/O Analysis view: a title, a short note on how to read
    it, and its tables or plots. Tables with an export name can be saved as
    images like the efficiency tables."""
    if printable:
        return """
        <h3 class="print-subsection-title">{title}</h3>
        <p class="print-section-description">{note}</p>
        <div class="print-metric-results metric-table-card">
            {body_html}
        </div>
        """.format(title=html.escape(title), note=note, body_html=body_html)

    export = ""

    if export_name:
        export = (
            ' data-efficiency-export data-export-name="{}"'
            ' data-export-columns="{}"'.format(
                export_name,
                html.escape(trace_column_description, quote=True),
            )
        )

    return """
    <div class="metric-table-card io-diagnostics-card"{export}>
        <h3>{title}</h3>
        <p class="io-diagnostics-note">{note}</p>
        {body_html}
    </div>
    """.format(
        export=export,
        title=html.escape(title),
        note=note,
        body_html=body_html,
    )


# One color per execution in the I/O plots.
_IO_EXECUTION_COLORS = (
    '#1f5f9e', '#e07b39', '#3a9a5b', '#8e5bb5', '#c0504d', '#5a9bd5',
    '#b8860b', '#6b6b6b',
)

# Colors of the calls in the I/O time shares: Data Access in blue, File
# Management in warm colors.
_IO_CALL_COLORS = {
    'read': '#1f5f9e',
    'write': '#7fb3e0',
    'open': '#d9822b',
    'close': '#f2c48d',
    'seek': '#a8743a',
    'control': '#8e5bb5',
    'other': '#9e9e9e',
    'posix': '#3a9a5b',
    'mpiio': '#c0504d',
}


# Colors of the access-pattern classes: sequential classes in green and
# blue, jumps back in orange, no comparison in grey.
_IO_ACCESS_PATTERN_COLORS = {
    'first': '#c9c9c9',
    'consecutive': '#3a9a5b',
    'strided': '#8cc084',
    'forward': '#5a9bd5',
    'backward': '#e07b39',
    'unknown': '#8a8a8a',
}


def _io_execution_color(position):
    return _IO_EXECUTION_COLORS[position % len(_IO_EXECUTION_COLORS)]


def _io_plot_html(fig):
    return fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        config={
            'responsive': True,
            'displaylogo': False,
        },
    )


def _io_number(other_metrics, key, trace):
    """Value of an I/O diagnostic, or None when it is not a number."""
    value = other_metrics.get(key, {}).get(trace, IO_NON_AVAIL)

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None

    return value


def _io_used_categories(other_metrics, trace_list, categories):
    """The (label, key) categories with a value for some trace."""
    return [
        (label, key) for label, key in categories
        if not is_unused_diagnostic(
            _io_diagnostic_values(other_metrics, key, trace_list))
    ]


def _io_byte_scale(values):
    """Divisor and binary unit for an axis of bytes, from its largest
    value."""
    largest = max([value for value in values if value] or [1.0])
    scale = 1
    unit = 0

    while largest >= 1024 * scale and unit < len(BINARY_UNITS) - 1:
        scale *= 1024
        unit += 1

    return scale, BINARY_UNITS[unit]


def _io_values_html(table_html, printable=False):
    """Collapsed table with the plotted values. The printable report shows
    only the plots."""
    if printable or not table_html:
        return ""

    return (
        '<details class="io-values"><summary>Values</summary>{}</details>'
        .format(table_html)
    )


def _build_io_panels_plot_html(panels, trace_list, trace_labels,
                               printable=False):
    """Bars side by side in panels, one bar per execution and category.

    Each panel is a dict with 'title', 'categories' [(label, key)],
    'value' (function (key, trace) -> number or None), 'text' (function
    (value) -> hover text), and optionally 'percentage' (0-100 axis) or
    'log' (logarithmic axis). Panels without categories are omitted;
    returns an empty string when none is left.
    """
    panels = [panel for panel in panels if panel['categories']]

    if not panels:
        return ""

    fig = make_subplots(
        rows=1,
        cols=len(panels),
        column_widths=[len(panel['categories']) + 1 for panel in panels],
        subplot_titles=[panel['title'] for panel in panels],
        horizontal_spacing=0.07 if len(panels) > 1 else 0.0,
    )

    for column, panel in enumerate(panels, start=1):
        labels = [label for label, _ in panel['categories']]

        for position, (trace, trace_label) in enumerate(
                zip(trace_list, trace_labels)):
            values = [panel['value'](key, trace)
                      for _, key in panel['categories']]

            fig.add_trace(
                go.Bar(
                    x=labels,
                    y=values,
                    name=trace_label,
                    legendgroup=trace_label,
                    showlegend=(column == 1),
                    marker_color=_io_execution_color(position),
                    customdata=[
                        panel['text'](value) if value is not None else '-'
                        for value in values
                    ],
                    hovertemplate=(
                        '<b>' + html.escape(trace_label) + '</b> %{x}<br>'
                        + '%{customdata}<extra></extra>'
                    ),
                ),
                row=1,
                col=column,
            )

        if panel.get('percentage'):
            fig.update_yaxes(range=[0, 105], ticksuffix='%',
                             row=1, col=column)
        elif panel.get('log'):
            fig.update_yaxes(type='log', row=1, col=column)
        else:
            fig.update_yaxes(rangemode='tozero', row=1, col=column)

    fig.update_layout(
        height=280 if printable else 320,
        autosize=True,
        barmode='group',
        bargap=0.25,
        margin=dict(l=55, r=20, t=80, b=40),
        legend=dict(
            orientation='h',
            yanchor='bottom',
            y=1.12,
            xanchor='left',
            x=0.0,
        ),
        paper_bgcolor='white',
        plot_bgcolor='white',
    )
    fig.update_xaxes(type='category', showgrid=False)
    fig.update_yaxes(showgrid=True, gridcolor='#d9d9d9')
    fig.update_annotations(font_size=13)

    return _io_plot_html(fig)


def _build_io_time_share_plot_html(other_metrics, trace_list, trace_labels,
                                   printable=False):
    """Share of the I/O time of each call and, when some execution uses
    MPI-IO, of each API: one stacked bar per execution."""
    calls = [
        operation for operation in IO_OPERATIONS
        if not is_unused_diagnostic(_io_diagnostic_values(
            other_metrics, 'io_{}_time'.format(operation), trace_list))
    ]

    if not calls:
        return ""

    apis = []

    if not is_unused_diagnostic(_io_diagnostic_values(
            other_metrics, 'io_mpiio_contribution', trace_list)):
        apis = [('posix', 'POSIX and ANSI C'), ('mpiio', 'MPI-IO')]

    fig = make_subplots(
        rows=1,
        cols=2 if apis else 1,
        column_widths=[3, 1] if apis else None,
        shared_yaxes=True,
        subplot_titles=['By call', 'By API'] if apis else None,
        horizontal_spacing=0.04,
    )

    for trace, label in zip(trace_list, trace_labels):
        times = {
            operation: _io_number(
                other_metrics, 'io_{}_time'.format(operation), trace) or 0.0
            for operation in calls
        }
        total = sum(times.values())

        for operation in calls:
            share = 100.0 * times[operation] / total if total else 0.0
            fig.add_trace(
                go.Bar(
                    y=[label],
                    x=[share],
                    orientation='h',
                    name=IO_OPERATION_LABELS[operation],
                    legendgroup=operation,
                    showlegend=(trace == trace_list[0]),
                    marker_color=_IO_CALL_COLORS[operation],
                    customdata=[[times[operation]]],
                    hovertemplate=(
                        '<b>' + html.escape(IO_OPERATION_LABELS[operation])
                        + '</b> ' + html.escape(label) + '<br>'
                        + '%{x:.1f}% of the I/O time<br>'
                        + '%{customdata[0]:,.3f} s<extra></extra>'
                    ),
                ),
                row=1,
                col=1,
            )

        for api, api_label in apis:
            share = _io_number(
                other_metrics, 'io_{}_contribution'.format(api), trace) or 0.0
            fig.add_trace(
                go.Bar(
                    y=[label],
                    x=[share],
                    orientation='h',
                    name=api_label,
                    legendgroup=api,
                    showlegend=(trace == trace_list[0]),
                    marker_color=_IO_CALL_COLORS[api],
                    hovertemplate=(
                        '<b>' + html.escape(api_label) + '</b> '
                        + html.escape(label) + '<br>'
                        + '%{x:.1f}% of the I/O time<extra></extra>'
                    ),
                ),
                row=1,
                col=2,
            )

    fig.update_layout(
        height=110 + 36 * len(trace_list),
        autosize=True,
        barmode='stack',
        bargap=0.3,
        margin=dict(l=20, r=20, t=75 if apis else 45, b=35),
        legend=dict(
            orientation='h',
            yanchor='bottom',
            y=1.0 + (60.0 if apis else 25.0) / (110 + 36 * len(trace_list)),
            xanchor='left',
            x=0.0,
            traceorder='normal',
        ),
        paper_bgcolor='white',
        plot_bgcolor='white',
    )
    fig.update_xaxes(range=[0, 100], ticksuffix='%', showgrid=True,
                     gridcolor='#d9d9d9')
    fig.update_yaxes(autorange='reversed', automargin=True)
    fig.update_annotations(font_size=13)

    return _io_plot_html(fig)


def _build_io_diagnostics_card_html(other_metrics, trace_list, trace_labels,
                                    trace_column_description="",
                                    printable=False):
    """Card with the distribution of the I/O time: share of each call and
    API, time fractions, participation, and load balance."""
    table_html = _build_io_diagnostics_table_html(
        other_metrics, trace_list, trace_labels)

    if not table_html:
        return ""

    def value(key, trace):
        return _io_number(other_metrics, key, trace)

    def percentage(number):
        return '{0:.2f}%'.format(number)

    panels_html = _build_io_panels_plot_html(
        [
            {
                'title': 'I/O time fraction',
                'categories': _io_used_categories(
                    other_metrics, trace_list, [
                        ('Average', 'io_fraction_avg'),
                        ('Maximum', 'io_fraction_max'),
                    ]),
                'value': value,
                'text': percentage,
                'percentage': True,
            },
            {
                'title': 'Participation',
                'categories': _io_used_categories(
                    other_metrics, trace_list, [
                        ('Units with I/O', 'io_participation'),
                    ]),
                'value': value,
                'text': percentage,
                'percentage': True,
            },
            {
                'title': 'Load balance',
                'categories': _io_used_categories(
                    other_metrics, trace_list, [
                        ('Data Access', 'io_da_load_balance'),
                        ('Read', 'io_read_load_balance'),
                        ('Write', 'io_write_load_balance'),
                        ('File Mgmt.', 'io_fm_load_balance'),
                        ('Open', 'io_open_load_balance'),
                    ]),
                'value': value,
                'text': percentage,
                'percentage': True,
            },
        ],
        trace_list,
        trace_labels,
        printable,
    )

    note = (
        "<em>Share of the I/O time</em> of each call (read and write are "
        "Data Access; the others, File Management) and of each API: a "
        "large share shows where to look first, not that those calls are "
        "inefficient. "
        "<em>I/O time fraction</em>: the average and maximum fraction of "
        "the execution time in I/O; with the <em>participation</em> (units "
        "that perform I/O), a maximum much higher than the average, with "
        "low participation, indicates I/O concentrated in a few units, "
        "which the other units may wait for. "
        "<em>Load balance</em>: among the units that perform each kind of "
        "call; read and write are given separately because applications "
        "often read and write in different phases. Hover over a bar for its "
        "value."
    )

    body_html = (
        '<h4 class="io-plot-title">Share of the I/O time</h4>'
        + _build_io_time_share_plot_html(
            other_metrics, trace_list, trace_labels, printable)
        + '<h4 class="io-plot-title">Time fraction, participation, and '
        'load balance</h4>'
        + panels_html
        + _io_values_html(table_html, printable)
    )

    return _build_io_card_html(
        "Where is the I/O time spent?", note, body_html, printable,
        "io-time", trace_column_description)


def _build_io_operations_card_html(other_metrics, trace_list, trace_labels,
                                   trace_column_description="",
                                   printable=False):
    """Card with the time, number, and mean duration of each kind of
    call."""
    table_html = _build_io_call_table_html(
        other_metrics, trace_list, trace_labels, IO_OPERATIONS,
        list(zip(IO_OPERATION_QUANTITIES,
                 ('Time (s)', 'Operations', 'Mean (\u00b5s)'))))

    if not table_html:
        return ""

    def categories(quantity):
        return _io_used_categories(other_metrics, trace_list, [
            (IO_OPERATION_LABELS[operation],
             'io_{}_{}'.format(operation, quantity))
            for operation in IO_OPERATIONS
        ])

    def value(key, trace):
        return _io_number(other_metrics, key, trace)

    plot_html = _build_io_panels_plot_html(
        [
            {
                'title': 'Time (s)',
                'categories': categories('time'),
                'value': value,
                'text': lambda number: '{0:,.3f} s'.format(number),
            },
            {
                'title': 'Operations',
                'categories': categories('operations'),
                'value': value,
                'text': lambda number: '{0:,.0f} operations'.format(number),
            },
            {
                'title': 'Mean duration (\u00b5s, log scale)',
                'categories': categories('mean_duration'),
                'value': value,
                'text': lambda number: '{0:,.1f} \u00b5s'.format(number),
                'log': True,
            },
            {
                'title': 'Redundant seeks',
                'categories': _io_used_categories(
                    other_metrics, trace_list, [
                        ('To current position', 'io_seek_to_current'),
                    ]),
                'value': value,
                'text': lambda number: '{0:.2f}% of the seeks'.format(
                    number),
                'percentage': True,
            },
        ],
        trace_list,
        trace_labels,
        printable,
    )

    note = (
        "Time, number, and mean duration of each kind of call, over all "
        "the units and APIs. A higher time with the same number of "
        "operations (a higher mean duration) points to the I/O system "
        "rather than to the application I/O pattern."
    )

    seek_table_html = _build_io_diagnostics_table_html(
        other_metrics, trace_list, trace_labels,
        [(None, ['io_seek_to_current'])])

    if seek_table_html:
        note += (
            " <em>Redundant seeks</em>: seeks to the current position, "
            "whose offset is the position the descriptor already has; they "
            "move nothing, so their time is File Management time that could "
            "be avoided."
        )

    if any(other_metrics.get('io_mpiio_open_missing', {}).get(trace)
           for trace in trace_list):
        note += " <strong>Note:</strong> " + html.escape(
            MPIIO_OPEN_MISSING_MESSAGE)

    return _build_io_card_html(
        "Which calls take the time?", note,
        plot_html + _io_values_html(table_html + seek_table_html, printable),
        printable, "io-operations", trace_column_description)


def _build_io_request_size_plot_html(other_metrics, trace_list,
                                     trace_labels, operation,
                                     printable=False):
    """Histogram of the share of the requests (top) and of the time
    (bottom) of each power-of-two request-size interval of one operation,
    one bar per execution. Returns an empty string when no trace has
    requests of that operation."""
    intervals = {}

    for trace in trace_list:
        distribution = (
            other_metrics.get('io_request_sizes', {}).get(trace) or {})

        for bin_ in distribution.get(operation, []):
            intervals.setdefault(
                (bin_['min'], bin_['max']), {})[trace] = bin_

    if not intervals:
        return ""

    ordered = sorted(intervals, key=lambda interval: interval[0])
    categories = [
        request_size_interval_label(low, high, '\u2013')
        for low, high in ordered
    ]

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
    )

    for position, (trace, label) in enumerate(zip(trace_list, trace_labels)):
        bins = [intervals[interval].get(trace) for interval in ordered]
        color = _io_execution_color(position)

        customdata = [
            [
                '{0:,.0f}'.format(bin_['count']) if bin_ else '-',
                '{0:,.3f}'.format(bin_['time'] / 1e6) if bin_ else '-',
                format_bytes(bin_['bytes']) if bin_ else '-',
            ]
            for bin_ in bins
        ]

        for row, key, quantity in (
            (1, 'count_pct', 'requests'),
            (2, 'time_pct', 'time'),
        ):
            fig.add_trace(
                go.Bar(
                    x=categories,
                    y=[bin_[key] if bin_ else 0.0 for bin_ in bins],
                    name=label,
                    legendgroup=label,
                    showlegend=(row == 1),
                    marker_color=color,
                    customdata=customdata,
                    hovertemplate=(
                        '<b>' + html.escape(label) + '</b> %{x}<br>'
                        + '%{y:.2f}% of the ' + quantity + '<br>'
                        + 'Requests: %{customdata[0]}<br>'
                        + 'Time: %{customdata[1]} s<br>'
                        + 'Bytes: %{customdata[2]}'
                        + '<extra></extra>'
                    ),
                ),
                row=row,
                col=1,
            )

    fig.update_layout(
        height=360 if printable else 460,
        autosize=True,
        barmode='group',
        bargap=0.2,
        margin=dict(l=65, r=20, t=40, b=95),
        # Legend on the left: the Plotly toolbar is on the right.
        legend=dict(
            orientation='h',
            yanchor='bottom',
            y=1.02,
            xanchor='left',
            x=0.0,
        ),
        paper_bgcolor='white',
        plot_bgcolor='white',
    )

    fig.update_xaxes(
        type='category',
        categoryorder='array',
        categoryarray=categories,
        tickangle=-45,
        showgrid=False,
    )
    fig.update_xaxes(title='Request size', row=2, col=1)
    fig.update_yaxes(
        rangemode='tozero',
        showgrid=True,
        gridcolor='#d9d9d9',
        ticksuffix='%',
    )
    fig.update_yaxes(title='Requests', row=1, col=1)
    fig.update_yaxes(title='Time', row=2, col=1)

    return '<h4>{} requests</h4>{}'.format(
        operation.capitalize(),
        fig.to_html(
            full_html=False,
            include_plotlyjs=False,
            config={
                'responsive': True,
                'displaylogo': False,
            },
        ),
    )


def _build_io_access_pattern_plot_html(other_metrics, trace_list,
                                       trace_labels, operation,
                                       printable=False):
    """Share of the requests, of the bytes, and of the time of each
    access-pattern class of one operation: one stacked bar per execution
    and quantity. Returns an empty string when no trace has an access
    pattern for that operation."""
    patterns = other_metrics.get('io_access_pattern', {})
    executions = [
        (trace, label,
         {row['class']: row
          for row in (patterns.get(trace) or {}).get(operation, [])})
        for trace, label in zip(trace_list, trace_labels)
    ]
    executions = [execution for execution in executions if execution[2]]

    if not executions:
        return ""

    quantities = (('requests', 'Requests'), ('bytes', 'Bytes'),
                  ('time', 'Time'))
    categories = [
        '{} · {}'.format(label, quantity_label)
        for _, label, _ in executions
        for _, quantity_label in quantities
    ]

    fig = go.Figure()

    for name, class_label in IO_ACCESS_PATTERN_CLASSES.items():
        shares = []
        customdata = []

        for _, _, rows in executions:
            row = rows.get(name)

            for quantity, _ in quantities:
                share = row[quantity + '_pct'] if row else 0.0
                shares.append(share if isinstance(share, float) else 0.0)
                customdata.append([
                    '{0:,.0f}'.format(row['requests']) if row else '-',
                    format_bytes(row['bytes']) if row else '-',
                    '{0:,.3f}'.format(row['time'] / 1e6) if row else '-',
                ])

        if not any(shares):
            continue

        fig.add_trace(go.Bar(
            y=categories,
            x=shares,
            orientation='h',
            name=class_label,
            marker_color=_IO_ACCESS_PATTERN_COLORS[name],
            customdata=customdata,
            hovertemplate=(
                '<b>' + html.escape(class_label) + '</b> %{y}<br>'
                + '%{x:.1f}%<br>'
                + 'Requests: %{customdata[0]}<br>'
                + 'Bytes: %{customdata[1]}<br>'
                + 'Time: %{customdata[2]} s<extra></extra>'
            ),
        ))

    height = 100 + 24 * len(categories)
    fig.update_layout(
        height=height,
        autosize=True,
        barmode='stack',
        bargap=0.3,
        margin=dict(l=20, r=20, t=45, b=35),
        legend=dict(
            orientation='h',
            yanchor='bottom',
            y=1.0 + 25.0 / height,
            xanchor='left',
            x=0.0,
            traceorder='normal',
        ),
        paper_bgcolor='white',
        plot_bgcolor='white',
    )
    fig.update_xaxes(range=[0, 100], ticksuffix='%', showgrid=True,
                     gridcolor='#d9d9d9')
    fig.update_yaxes(autorange='reversed', automargin=True,
                     categoryorder='array', categoryarray=categories)

    return '<h4 class="io-plot-title">{} access pattern</h4>{}'.format(
        IO_OPERATION_LABELS[operation],
        _io_plot_html(fig))


def _build_io_access_pattern_legend_html():
    """Meaning of each access-pattern class, with the color of its bars."""
    items = ''.join(
        '<li><span class="io-access-pattern-swatch" '
        'style="background:{color}"></span><strong>{label}</strong>: '
        '{description}</li>'.format(
            color=_IO_ACCESS_PATTERN_COLORS[name],
            label=html.escape(label),
            description=html.escape(IO_ACCESS_PATTERN_DESCRIPTIONS[name]),
        )
        for name, label in IO_ACCESS_PATTERN_CLASSES.items()
    )

    return (
        '<div class="io-access-pattern-legend">'
        '<h4 class="io-plot-title">Access pattern (POSIX and ANSI C, '
        'regular files)</h4>'
        '<p>{}</p><ul>{}</ul></div>'.format(
            html.escape(IO_ACCESS_PATTERN_METHOD), items)
    )


def _build_io_request_sizes_card_html(other_metrics, trace_list,
                                      trace_labels, printable=False):
    """Card with the volume and mean size of the requests of the read and
    write calls (POSIX, ANSI C, and MPI-IO), and their request-size
    distribution."""
    table_html = _build_io_call_table_html(
        other_metrics, trace_list, trace_labels, REQUEST_SIZE_OPERATIONS,
        list(zip(IO_REQUEST_QUANTITIES,
                 ('Volume', 'Mean size', 'Size coverage'))))
    plots = [
        _build_io_request_size_plot_html(
            other_metrics, trace_list, trace_labels, operation, printable)
        for operation in REQUEST_SIZE_OPERATIONS
    ]
    plots_html = ''.join(
        '<div class="io-request-size-plot">{}</div>'.format(plot)
        for plot in plots if plot
    )
    pattern_table_html = _build_io_call_table_html(
        other_metrics, trace_list, trace_labels, REQUEST_SIZE_OPERATIONS,
        list(zip(IO_ACCESS_PATTERN_QUANTITIES,
                 ('Consecutive volume', 'Re-accessed volume',
                  'Offset coverage'))))
    pattern_html = ''.join(
        _build_io_access_pattern_plot_html(
            other_metrics, trace_list, trace_labels, operation, printable)
        for operation in REQUEST_SIZE_OPERATIONS
    )

    if not table_html and not plots_html and not pattern_html:
        return ""

    def value(key, trace):
        return _io_number(other_metrics, key, trace)

    def categories(quantity):
        return _io_used_categories(other_metrics, trace_list, [
            (IO_OPERATION_LABELS[operation],
             'io_{}_{}'.format(operation, quantity))
            for operation in REQUEST_SIZE_OPERATIONS
        ])

    def byte_panel(title, quantity, log=False):
        keys = [key for _, key in categories(quantity)]
        scale, unit = _io_byte_scale([
            value(key, trace) for key in keys for trace in trace_list])

        return {
            'title': '{} ({}{})'.format(
                title, unit, ', log scale' if log else ''),
            'categories': categories(quantity),
            'value': lambda key, trace: (
                None if value(key, trace) is None
                else value(key, trace) / scale),
            'text': lambda number: format_bytes(number * scale),
            'log': log,
        }

    panels_html = _build_io_panels_plot_html(
        [
            byte_panel('Volume', 'volume'),
            byte_panel('Mean request size', 'mean_request_size', log=True),
        ],
        trace_list,
        trace_labels,
        printable,
    )

    note = (
        "Volume read and written and mean request size of the read and "
        "write calls (POSIX, ANSI C, and MPI-IO; the mean size on a "
        "logarithmic scale); the size coverage, in the values, is the "
        "percentage of the calls with a request size in the trace. "
        "The histograms show the share of the requests (top) and of the "
        "time (bottom) in each request-size interval. "
        "Compare the two panels: an interval with a small share of the "
        "requests and a large share of the time holds the expensive "
        "requests. The intervals are powers of two and include the lower "
        "bound (256\u2013512 B: from 256 to 511 bytes); they are a scale, "
        "not a classification of the requests as small or large. Hover over "
        "a bar for the number of requests, the time, and the bytes; the "
        "values are also in <code>io_request_sizes.csv</code>."
    )

    if pattern_html:
        note += (
            " The <em>access pattern</em> shows where each read or write "
            "falls in the file with respect to the previous one (the "
            "classes are explained above the plots). Compare the requests "
            "with the bytes and the time: many jumps that move few bytes "
            "usually come from metadata accesses. The re-accessed volume, "
            "in the values, is the share of the bytes a process reads or "
            "writes again in the same file. The values are also in "
            "<code>io_access_pattern.csv</code>."
        )
        pattern_html = _build_io_access_pattern_legend_html() + pattern_html

    return _build_io_card_html(
        "What requests are made?", note,
        panels_html + _io_values_html(table_html, printable) + plots_html
        + pattern_html + _io_values_html(pattern_table_html, printable),
        printable)


def _build_io_files_table_html(rows):
    """Table of the files with the most I/O time of one execution, and the
    calls on descriptors without an open in the trace."""
    files = [row for row in rows if not row['unnamed']]
    shown = files[:TOP_FILES] + [row for row in rows if row['unnamed']]

    def percentage(value):
        if value == IO_NON_AVAIL:
            return '\u2013'
        return '{0:.1f}%'.format(value)

    body = []

    for row in shown:
        name = row['name']
        body.append(
            '<tr><td title="{title}">{name}</td><td>{processes}</td>'
            '<td>{read}</td><td>{written}</td><td>{main}</td>'
            '<td>{time:.3f}</td><td>{time_pct}</td>'
            '<td>{consecutive_read}</td><td>{consecutive_write}</td>'
            '</tr>'.format(
                title=html.escape(name, quote=True),
                name=html.escape(shorten_file_name(name, 52)),
                processes=row['processes'],
                read=format_bytes(row['read_bytes']),
                written=format_bytes(row['write_bytes']),
                main=percentage(row['main_process_pct']),
                time=row['time'] / 1e6,
                time_pct=percentage(row['time_pct']),
                consecutive_read=percentage(
                    row.get('read_consecutive_volume', IO_NON_AVAIL)),
                consecutive_write=percentage(
                    row.get('write_consecutive_volume', IO_NON_AVAIL)),
            ))

    return (
        "<div class='io-files-table-wrap'>"
        "<table class='metric-table io-diagnostics-table io-files-table'>"
        "<thead><tr><th>File</th><th>Processes</th><th>Read</th>"
        "<th>Written</th><th>Main process</th><th>I/O time (s)</th>"
        "<th>I/O time (%)</th><th>Consecutive read</th>"
        "<th>Consecutive write</th></tr></thead>"
        "<tbody>{}</tbody></table></div>".format(''.join(body))
    )


def _build_io_files_plot_html(rows, printable=False):
    """Horizontal bars of the I/O time of the files with the most I/O time
    of one execution, split into read, write, and the other calls, and the
    calls on descriptors without an open in the trace. The label at the end
    of each bar is the share of the bytes of the main process."""
    files = [row for row in rows if not row['unnamed']]
    shown = files[:TOP_FILES] + [row for row in rows if row['unnamed']]
    names = [
        row['name'] if row['unnamed'] else shorten_file_name(row['name'], 45)
        for row in shown
    ]

    def main_process(row):
        if row['main_process_pct'] == IO_NON_AVAIL:
            return '\u2013'
        return '{0:.1f}%'.format(row['main_process_pct'])

    def consecutive(row, operation):
        value = row.get('{}_consecutive_volume'.format(operation),
                        IO_NON_AVAIL)

        if value == IO_NON_AVAIL:
            return '\u2013'
        return '{0:.1f}%'.format(value)

    customdata = [
        [
            row['name'],
            row['processes'],
            format_bytes(row['read_bytes']),
            format_bytes(row['write_bytes']),
            main_process(row),
            row['time'] / 1e6,
            row['time_pct'],
            consecutive(row, 'read'),
            consecutive(row, 'write'),
        ]
        for row in shown
    ]

    fig = go.Figure()

    for label, color, times in (
        ('Read', _IO_CALL_COLORS['read'],
         [row['read_time'] for row in shown]),
        ('Write', _IO_CALL_COLORS['write'],
         [row['write_time'] for row in shown]),
        ('Other calls', _IO_CALL_COLORS['open'],
         [max(row['time'] - row['read_time'] - row['write_time'], 0.0)
          for row in shown]),
    ):
        fig.add_trace(go.Bar(
            y=names,
            x=[time / 1e6 for time in times],
            orientation='h',
            name=label,
            marker_color=color,
            customdata=customdata,
            hovertemplate=(
                '<b>%{customdata[0]}</b><br>'
                + label + ': %{x:,.3f} s<br>'
                + 'I/O time: %{customdata[5]:,.3f} s '
                + '(%{customdata[6]:.1f}%)<br>'
                + 'Processes: %{customdata[1]}<br>'
                + 'Read: %{customdata[2]}, written: %{customdata[3]}<br>'
                + 'Main process: %{customdata[4]}<br>'
                + 'Consecutive read: %{customdata[7]}, '
                + 'write: %{customdata[8]}<extra></extra>'
            ),
        ))

    # Share of the main process at the end of each bar.
    fig.add_trace(go.Scatter(
        y=names,
        x=[row['time'] / 1e6 for row in shown],
        mode='text',
        text=[' ' + main_process(row) for row in shown],
        textposition='middle right',
        textfont=dict(size=11, color='#4a5568'),
        showlegend=False,
        hoverinfo='skip',
    ))

    largest = max([row['time'] / 1e6 for row in shown] or [1.0])

    fig.update_layout(
        height=(90 if printable else 100) + 24 * len(shown),
        autosize=True,
        barmode='stack',
        bargap=0.25,
        margin=dict(l=10, r=20, t=35, b=40),
        legend=dict(
            orientation='h',
            yanchor='bottom',
            y=1.0,
            xanchor='left',
            x=0.0,
            traceorder='normal',
        ),
        paper_bgcolor='white',
        plot_bgcolor='white',
    )
    fig.update_xaxes(
        title='I/O time (s)',
        range=[0, largest * 1.12],
        showgrid=True,
        gridcolor='#d9d9d9',
    )
    fig.update_yaxes(
        autorange='reversed',
        automargin=True,
        tickfont=dict(family='monospace', size=11),
    )

    return _io_plot_html(fig)


def _build_io_files_card_html(other_metrics, trace_list, trace_labels,
                              printable=False):
    """Card with the files accessed (POSIX and ANSI C): the file
    diagnostics and the files with the most I/O time of every
    execution."""
    sections = []

    for trace, label in zip(trace_list, trace_labels):
        rows = other_metrics.get('io_file_access', {}).get(trace) or []

        if not rows:
            continue

        files = sum(1 for row in rows if not row['unnamed'])
        sections.append(
            '<div class="io-files-execution"><h4>{label}: {shown} of {files} '
            'files</h4>{plot}{table}</div>'.format(
                label=html.escape(label),
                shown=min(files, TOP_FILES),
                files=files,
                plot=_build_io_files_plot_html(rows, printable),
                table=_io_values_html(
                    _build_io_files_table_html(rows), printable),
            ))

    if not sections:
        return ""

    summary_html = _build_io_diagnostics_table_html(
        other_metrics, trace_list, trace_labels,
        groups=[(None, FILE_DIAGNOSTICS)])

    note = (
        "Files read and written by the POSIX and ANSI C calls; MPI-IO does "
        "not record the files. "
        "<em>Main process</em>: the process that reads and writes most of "
        "the bytes of a file; near 100% the processes use their own files, "
        "and a file shared evenly by N processes gives 100/N %. "
        "The plots show the I/O time of the files with the most I/O time "
        "(all the calls on the file), with the share of the main process at "
        "the end of each bar. The last bar collects the calls on "
        "descriptors without an open in the trace (standard output, files "
        "opened before the tracing starts). Hover over a bar for the full "
        "path, the processes, and the bytes; all the files are in "
        "<code>io_files.csv</code>. "
        "<em>Consecutive read</em> and <em>write</em>, in the hover and the "
        "values: the share of the bytes of the file read or written in "
        "consecutive requests (see the access pattern in <em>What requests "
        "are made?</em>); a file much lower than the others is accessed "
        "differently. <code>io_files.csv</code> has every class of the "
        "access pattern of each file."
    )

    return _build_io_card_html(
        "Which files are accessed?", note,
        summary_html + ''.join(sections), printable)


def _has_device_hwc_metrics(metrics_result, trace_list):
    """Return whether any execution has GPU hardware counter metrics."""

    device_hwc_factors = metrics_result.get("device_hwc_factors") or {}

    return any(
        _clean_value(_read_metric(device_hwc_factors, key, trace)) is not None
        for key in DEVICE_HWC_CHAIN_ORDER + DEVICE_HWC_INDICATOR_ORDER
        for trace in trace_list
    )


def _format_device_hwc_indicator(metric_key, value):
    """Text of a hardware counter indicator: % or MHz for the clock."""

    if value is None:
        return "Non-Avail"
    if metric_key == "dev_hwc_gpc_clock":
        # Non-breaking space: the PNG export drops a normal space here.
        return "{:.0f}\u00a0MHz".format(value)
    return "{:.2f}%".format(value)


DEVICE_HWC_INDICATOR_UNITS = {
    key: ("MHz" if key == "dev_hwc_gpc_clock" else "%")
    for key in DEVICE_HWC_INDICATOR_ORDER
}


def _build_indicator_card_html(factors, metric_keys, metric_info, trace_list,
                               trace_labels, section_id, header, intro,
                               export_name, table_label=None):
    """Card with a table of indicators (no efficiency colours).

    Only the metrics with a value in some trace are shown. The values open
    the Metric Details of the section. Returns "" when no metric has a value.
    """

    def available(raw_value):
        return raw_value not in (None, "Non-Avail", "N/A")

    keys = [
        key for key in metric_keys
        if any(available(_read_metric(factors, key, trace))
               for trace in trace_list)
    ]
    if not keys:
        return ""

    lines = []
    if header:
        lines.append("<h3 class='gpu-assessment-heading'>{}</h3>".format(
            html.escape(header)))
    if intro:
        lines.append(_gpu_assessment_read_html(intro))
    lines += [
        "<div class='metric-table-card gpu-assessment-card' "
        "data-export-name='{}'>".format(html.escape(export_name, quote=True)),
        "<div class='efficiency-table-wrapper'>",
        "<table class='metric-table device-hwc-indicators gpu-assessment-indicators'>",
        "<thead><tr><th class='metric-column-header'>{}</th>".format(
            html.escape(table_label or header)),
    ]
    for label in trace_labels:
        lines.append("<th>{}</th>".format(_column_header_html(label)))
    lines.append("</tr></thead><tbody>")

    for metric_key in keys:
        info = metric_info.get(metric_key, {})
        label = _clean_metric_label(info.get("label", metric_key))
        meaning = info.get("meaning", "")
        lines.append("<tr>")
        lines.append(
            "<td class='metric-name' title='{}'>{}</td>".format(
                html.escape(meaning, quote=True), html.escape(label)))
        for index, trace in enumerate(trace_list):
            raw_value = _read_metric(factors, metric_key, trace)
            value = _clean_value(raw_value)
            if value is None:
                lines.append("<td>{}</td>".format(
                    _format_unavailable_metric_value(raw_value)))
                continue
            text = gpuassessment.format_value(metric_key, value)
            if metric_key == "dev_kernel_time":
                text += "\u00a0s"
            lines.append(
                "<td><button type='button' class='device-hwc-indicator-value' "
                "data-trace-index='{index}' "
                "onclick=\"selectMetricCell(this, '{section_id}', "
                "'{metric_key}', '{metric_label}', '{trace_label}', "
                "{value})\">{text}</button></td>".format(
                    section_id=html.escape(section_id, quote=True),
                    metric_key=html.escape(metric_key, quote=True),
                    metric_label=html.escape(label, quote=True),
                    trace_label=html.escape(trace_labels[index], quote=True),
                    value="{:.10f}".format(value),
                    text=text,
                    index=index,
                ))
        lines.append("</tr>")

    lines.append("</tbody></table></div></div>")
    return "\n".join(lines)


def _gpu_assessment_read_html(text):
    """Note under a question heading; a leading "Read:" is shown bold."""

    if text.startswith("Read:"):
        return "<p class='trace-header-note'><strong>Read:</strong>{}</p>".format(
            html.escape(text[len("Read:"):]))
    return "<p class='trace-header-note'>{}</p>".format(html.escape(text))


def _build_grouped_indicator_card_html(groups, sources, trace_list,
                                       trace_labels, section_id, header,
                                       intro, export_name, table_label=None,
                                       card_class=""):
    """Card with a table of indicators grouped in blocks (no efficiency
    colours). groups: [(group label or None, [(metric key, row label)])];
    sources: {metric key: factors}. Rows without a value in any trace and
    empty groups are left out; returns "" when nothing has a value.
    """

    def available(raw_value, key=None):
        # A work ratio without a value in the first execution is NaN (0 /
        # 0, e.g. no communication): the row is left out when it has no
        # value in any execution.
        if key in WORK_RATIO_ORDER and raw_value == "NaN":
            return False
        return raw_value not in (None, "Non-Avail", "N/A")

    def metric_info(key):
        return (GPU_ASSESSMENT_METRIC_INFO.get(key)
                or DEVICE_HWC_METRIC_INFO.get(key)
                or TALP_METRIC_INFO.get(key) or {})

    shown = []
    for group_label, rows in groups:
        kept = [
            row for row in rows
            if any(available(_read_metric(sources.get(row[0]) or {}, row[0],
                                          trace), row[0])
                   for trace in trace_list)
        ]
        if kept:
            shown.append((group_label, kept))
    if not shown:
        return ""

    columns = len(trace_labels) + 1
    lines = []
    if header:
        lines.append("<h3 class='gpu-assessment-heading'>{}</h3>".format(
            html.escape(header)))
    if intro:
        lines.append(_gpu_assessment_read_html(intro))
    lines += [
        "<div class='metric-table-card gpu-assessment-card {}' "
        "data-export-name='{}'>".format(
            html.escape(card_class, quote=True),
            html.escape(export_name, quote=True)),
        "<div class='efficiency-table-wrapper'>",
        "<table class='metric-table device-hwc-indicators "
        "gpu-assessment-indicators'>",
        "<thead><tr><th class='metric-column-header'>{}</th>".format(
            html.escape(table_label or header)),
    ]
    for label in trace_labels:
        lines.append("<th>{}</th>".format(_column_header_html(label)))
    lines.append("</tr></thead><tbody>")

    for group_label, rows in shown:
        if group_label:
            lines.append(
                "<tr class='gpu-assessment-group'><td colspan='{}' "
                "style='text-align:left; font-weight:700; "
                "background:#f3f6fa;'>{}</td></tr>".format(
                    columns, html.escape(group_label)))
        for metric_key, row_label in rows:
            info = metric_info(metric_key)
            full_label = _clean_metric_label(info.get("label", metric_key))
            indent = " style='padding-left:22px;'" if group_label else ""
            lines.append("<tr>")
            lines.append(
                "<td class='metric-name' title='{}'{}>{}</td>".format(
                    html.escape(info.get("meaning", ""), quote=True),
                    indent, html.escape(row_label)))
            for index, trace in enumerate(trace_list):
                raw_value = _read_metric(sources.get(metric_key) or {},
                                         metric_key, trace)
                value = _clean_value(raw_value)
                if value is None and metric_key in WORK_RATIO_ORDER \
                        and raw_value == "NaN":
                    lines.append(
                        "<td title='No value in the first execution: no "
                        "ratio'>\u2013</td>")
                    continue
                if value is None:
                    lines.append("<td>{}</td>".format(
                        _format_unavailable_metric_value(raw_value)))
                    continue
                if metric_key in DEVICE_HWC_METRIC_INFO:
                    text = _format_device_hwc_indicator(metric_key, value)
                elif metric_key in TALP_METRIC_INFO:
                    text = "{0:.2f}%".format(value)
                else:
                    text = gpuassessment.format_value(metric_key, value)
                    unit = {"dev_kernel_time": "s", "dev_transfer_time": "s",
                            "dev_gpu_active_mean": "s",
                            "dev_idle_time": "s",
                            "dev_execution_time": "s",
                            "dev_compute_time_mean": "s",
                            "dev_comm_time_mean": "s",
                            "dev_sm_issue_seconds": "s",
                            "dev_tensor_seconds": "s",
                            "dev_dram_read_seconds": "s",
                            "dev_dram_write_seconds": "s",
                            "dev_gpu_active_max": "s",
                            "dev_kernel_mean": "\u00b5s",
                            "dev_h2d_volume": "MB", "dev_d2h_volume": "MB",
                            "dev_d2d_volume": "MB", "dev_d2d_mean_size": "B",
                            "dev_h2d_mean_size": "B",
                            "dev_d2h_mean_size": "B"}.get(metric_key)
                    if unit:
                        text += "\u00a0" + unit
                lines.append(
                    "<td><button type='button' "
                    "class='device-hwc-indicator-value' "
                    "data-trace-index='{index}' "
                    "onclick=\"selectMetricCell(this, '{section_id}', "
                    "'{metric_key}', '{metric_label}', '{trace_label}', "
                    "{value})\">{text}</button></td>".format(
                        section_id=html.escape(section_id, quote=True),
                        metric_key=html.escape(metric_key, quote=True),
                        metric_label=html.escape(full_label, quote=True),
                        trace_label=html.escape(trace_labels[index],
                                                quote=True),
                        value="{:.10f}".format(value),
                        text=text,
                        index=index,
                    ))
            lines.append("</tr>")

    lines.append("</tbody></table></div></div>")
    return "\n".join(lines)


def _build_device_hwc_scope_note_html(printable=False):
    """Scope and assumptions of the Complementary Metrics, collapsed (open
    in the printable report)."""

    return """
    <details class="analysis-guide-note device-hwc-scope"{open}>
        <summary>Analysis focus</summary>

        <p>
            These metrics complement the Heterogeneous Model and are not
            factors of it: the model measures how well the device is kept
            supplied with useful work; these tables show how the GPU units
            are used, how the work grows with the workload, and where the
            Host time goes.
        </p>

        <ul>
            <li>
                <strong>GPU counters</strong>: sampled by Nsight Systems for
                the whole GPU (every 100&nbsp;&micro;s by default) and
                integrated over the execution. <em>Relative to kernel
                time</em> divides the integral by the compute kernel time;
                the counters also count the communication kernels (NCCL,
                <code>--comm-kernels</code>), so read it when the
                Communication Time Not Overlapping with Computation (Device
                Communication Efficiency) is small.
                <em>Relative to GPU Active</em> divides it by the GR Active
                integral, so idle periods do not count.
They are
                execution-level values, not per kernel. With several GPUs,
                the counters of all devices are added (not yet validated
                with multi-GPU traces).
            </li>
            <li>
                <strong>GR Active</strong>: time with the graphics/compute
                engine active. Copies by the copy engines are not included,
                so DRAM values relative to GPU Active can exceed 100%.
            </li>
            <li>
                <strong>Host time</strong> (nsys2prv traces): from the CUDA
                call events of the Host units, not from the counters.
            </li>
        </ul>
    </details>
    """.replace("{open}", " open" if printable else "")


def _build_device_hwc_patterns_html(printable=False):
    """Diagnostic path through the GPU hardware counter metrics, collapsed
    (open in the printable report).

    The steps follow the diagnostic workflow of the User Guide: start from
    the factors of SM Utilization and use the indicators to formulate
    hypotheses, not to assign a root cause.
    """

    return """
    <details class="analysis-guide-note device-hwc-patterns"{open}>
        <summary>Diagnostic path</summary>

        <p>
            Start from the factors of SM Utilization and use the indicators
            to formulate hypotheses about the behavior to investigate:
        </p>

        <ol>
            <li>
                <strong>Low SM Coverage</strong>: part of the SM capacity is
                inactive while the GPU is active. Check whether the kernels
                expose enough parallel work (grids with few blocks relative
                to the number of SMs, kernel tail effects).
            </li>
            <li>
                <strong>High SM Coverage + low SM Issue Efficiency</strong>:
                the work is distributed over the SMs, but the active SMs
                often do not issue instructions. Continue with the next
                steps to find out why.
            </li>
            <li>
                <strong>Low Achieved Occupancy</strong> together with low SM
                Issue Efficiency: there may not be enough resident warps to
                hide latency. Check the grid and block dimensions, registers
                per thread, and shared memory per block of the kernels. Low
                occupancy alone is not a problem.
            </li>
            <li>
                If occupancy is sufficient, check the
                <strong>DRAM bandwidth</strong>. High DRAM bandwidth makes
                device-memory behavior a relevant hypothesis; low bandwidth
                does not exclude memory latency, cache, or dependency
                effects.
            </li>
            <li>
                For workloads expected to use Tensor Cores, low
                <strong>Tensor Core Activity</strong> may indicate that they
                are not being extensively used. High activity does not by
                itself make them the limiting resource.
            </li>
            <li>
                When comparing executions on the same GPU model, a lower
                <strong>GPC Clock</strong> may contribute to a performance
                difference. It is not sufficient evidence of power or
                thermal throttling.
            </li>
        </ol>

        <p>
            <strong>Low</strong> and <strong>high</strong> are relative:
            there are no fixed thresholds. The values are execution-level
            aggregates, so the path indicates what to investigate, not a
            kernel-level root cause. Correlate the behavior with the kernel
            events in the nsys2prv trace with Paraver (keeping in mind that
            the counters are sampled per device), and profile the dominant
            kernels with Nsight Compute.
        </p>
    </details>
    """.replace("{open}", " open" if printable else "")


def _build_complementary_guidance_html():
    """How to read the Complementary Metrics view."""

    return """
    <details
        class="analysis-guide-note"
        aria-label="How to read the Complementary Metrics view"
    >
        <summary>How to read this view</summary>
        <p>
            These metrics complement the Heterogeneous Model; they are not
            factors of it. Start from the factor that loses the most in the
            Heterogeneous Model table, and open the section with its name:
            the arrow next to the factor in that table also opens it.
            The sections are in two groups: <strong>Efficiency
            Metrics</strong>, one section for each factor with its evidence,
            and <strong>Other Views</strong>, with the details of the
            kernels, the communication operations, the GPUs and the streams.
        </p>
        <p>
            Each section has its own note <strong>How to read this
            section</strong>, with the questions to answer and where to
            look.
        </p>
        <p>
            The values of the tables are indicators: higher is not
            necessarily better, so they are shown in one neutral colour.
        </p>
    """ + _build_metric_interaction_hint_html() + """
    </details>
    """


# Host Time Decomposition bar: one categorical colour per part, in a fixed
# order (validated for colour-vision deficiencies; the colours that are
# light on white are backed by the table under the bar). Legend names are the
# short names of definitions.yaml. Text inside a segment: white on the dark
# colours, near-black on the light ones.
HOST_CALLS_BAR = OrderedDict([
    ("host_time_framework", ("Outside CUDA", "#257de0", "#ffffff")),
    ("host_time_outside_calls", ("Outside MPI and GPU calls", "#257de0",
                                 "#ffffff")),
    ("host_time_mpi", ("MPI", "#9b2c5e", "#ffffff")),
    ("host_time_launch", ("Launch", "#f47230", "#1a1a1a")),
    ("host_time_sync", ("Sync", "#00b894", "#1a1a1a")),
    ("host_time_memory", ("Memory", "#f2a600", "#1a1a1a")),
    ("host_time_graph", ("Graph", "#ee7fac", "#1a1a1a")),
    ("host_time_other", ("Other calls", "#008a17", "#ffffff")),
])
# Smallest share labelled inside its segment (smaller ones: tooltip, table).
HOST_CALLS_BAR_LABEL_MIN = 8.0


# Host time model (POP Tools Metrics, Figures 3 and 14): the first figure of
# Offloading Efficiency. One bar per Host unit over the execution time E:
# useful U (blue), the GPU calls W (green, one texture per type of call),
# MPI and the other Host time (red, Not useful in POP). Offloading
# Efficiency = U / (U + W) in full colour; MPI (MPI Parallel Efficiency)
# and the other time (Host Other Time Efficiency) in light colours.
HOST_MODEL_PARTS = [
    # (key, name, colour, texture, part of Offloading Efficiency). The GPU
    # calls W are the time lost by Offloading Efficiency: named "Offloading
    # loss", so that a longer part reads as a lower efficiency.
    ("useful", "Useful (U)", "#5b9bd5", "", True),
    ("launch", "Offloading loss: launching", "#4caf50", "\\", True),
    ("sync_busy", "Offloading loss: sync., Device working", "#4caf50", "x", True),
    ("sync_idle", "Offloading loss: sync., Device idle", "#4caf50", "+", True),
    ("sync", "Offloading loss: synchronization", "#4caf50", "/", True),
    ("memory", "Offloading loss: memory calls", "#4caf50", "-", True),
    ("graph", "Offloading loss: graph calls", "#4caf50", "|", True),
    ("other", "Offloading loss: other GPU calls", "#4caf50", ".", True),
    ("mpi", "MPI", "#e8505b", "", False),
    ("rest", "Other Host time (I/O, no Running state)", "#e8505b", ".",
     False),
]
HOST_MODEL_MAX_UNITS = 16


def _host_unit_label(unit):
    """Label of a Host unit: T<task> for the main thread of a process
    (1.3.1 -> T3), T<task>.<thread> for the others."""
    parts = str(unit).split(".")
    if len(parts) == 3 and all(part.isdigit() for part in parts):
        return "T" + parts[1] + ("" if parts[2] == "1" else "." + parts[2])
    return str(unit)


def _host_model_part(unit, key):
    """Seconds of a part of the Host time model in a unit."""
    if key == "useful":
        return unit["useful_s"]
    if key == "mpi":
        return unit["mpi_s"]
    if key == "rest":
        return unit["other_s"]
    return (unit.get("calls_s") or {}).get(key, 0.0)


def _host_model_offload(unit):
    """U / (U + W) of a unit in %, None without its GPU calls."""
    if unit.get("calls_s") is None:
        return None
    busy = unit["useful_s"] + sum(unit["calls_s"].values())
    return 100.0 * unit["useful_s"] / busy if busy else None


def _host_model_shown_units(units):
    """Positions of the units drawn, top to bottom, and their labels."""
    names = [_host_unit_label(unit["unit"]) for unit in units]
    if len(units) <= HOST_MODEL_MAX_UNITS:
        return list(range(len(units))), names
    measured = [index for index in range(len(units))
                if _host_model_offload(units[index]) is not None]
    order = sorted(measured, key=lambda index: _host_model_offload(
        units[index])) or list(range(len(units)))
    picks = [("lowest U / (U + W)", order[0]),
             ("median", order[(len(order) - 1) // 2]),
             ("highest U / (U + W)", order[-1]),
             ("most other time", max(range(len(units)),
                                     key=lambda index: units[index]
                                     ["other_s"]))]
    shown, labels = [], []
    for title, index in picks:
        if index in shown:
            labels[shown.index(index)] += ", " + title
            continue
        shown.append(index)
        labels.append(names[index] + " (" + title)
    return shown, [label + ")" for label in labels]


# Kernel time model of Device Computation Scalability (no figure in the POP
# document; the style of the Device time model): one bar per execution with
# the kernel time of all its GPUs, the part expected from the reference in
# light blue (useful) and the extra time, the loss, in full colour.
DEVICE_SCALING_LOSS_COLOUR = "#8064a2"
DEVICE_SCALING_USEFUL_COLOUR = "#5b9bd5"


def _build_device_scaling_model_html(models, trace_list, trace_labels):
    """Kernel time of each execution (sum over its GPUs) against the kernel
    time expected from the reference: Device Computation Scalability =
    expected / K. Returns "" with less than two executions."""
    shown = [(trace, label) for trace, label in zip(trace_list, trace_labels)
             if trace in (models or {})]
    if len(shown) < 2:
        return ""
    names = [html.escape(label) for _trace, label in shown]
    measured = [models[trace]["kernel_s"] for trace, _l in shown]
    dcs = [models[trace]["dcs"] for trace, _l in shown]
    devices = [models[trace].get("devices") or 0 for trace, _l in shown]
    # Work of each execution relative to the reference (1 in strong
    # scaling): expected / K of the reference. With other work, the bars
    # are the kernel time per unit of work, so that they can be compared:
    # the expected time is then the kernel time of the reference in every
    # execution.
    reference = models.get(trace_list[0])
    work = [models[trace]["expected_s"] / reference["kernel_s"]
            if reference else 1.0 for trace, _l in shown]
    per_work = any(abs(value - 1.0) > 1e-6 for value in work)
    if per_work:
        kernel = [k / w for k, w in zip(measured, work)]
        expected = [reference["kernel_s"]] * len(shown)
    else:
        kernel = measured
        expected = [models[trace]["expected_s"] for trace, _l in shown]
    # In % of the expected kernel time (100%, the black mark): the bar is
    # 100 / DCS x 100%, its part above 100% the loss.
    share = [100.0 * k / e if e else 0.0 for k, e in zip(kernel, expected)]
    custom = [[k, e, d, int(g), m, w, x] for k, e, d, g, m, w, x
              in zip(kernel, expected, dcs, devices, measured, work, share)]
    if per_work:
        hover = ("<b>%{y}</b><br>Kernel time of the GPUs K: "
                 "%{customdata[4]:.4g} s (%{customdata[3]} GPUs), work "
                 "%{customdata[5]:.4g} &times; the reference<br>Per unit of "
                 "work: %{customdata[0]:.4g} s = %{customdata[6]:.1f}% of the "
                 "reference (%{customdata[1]:.4g} s)<br>Device Computation Scalability: "
                 "%{customdata[2]:.2f}%<extra></extra>")
    else:
        hover = ("<b>%{y}</b><br>Kernel time of the GPUs K: "
                 "%{customdata[0]:.4g} s (%{customdata[3]} GPUs) = "
                 "%{customdata[6]:.1f}% of the expected<br>Expected from the "
                 "reference: %{customdata[1]:.4g} s<br>Device "
                 "Computation Scalability: %{customdata[2]:.2f}%"
                 "<extra></extra>")
    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=names, x=[min(x, 100.0) for x in share],
        orientation="h", name="Useful: expected kernel time",
        marker=dict(color=_model_colour(DEVICE_SCALING_USEFUL_COLOUR, False),
                    line=dict(color="#ffffff", width=1)),
        customdata=custom, hovertemplate=hover))
    fig.add_trace(go.Bar(
        y=names, x=[max(0.0, x - 100.0) for x in share],
        orientation="h", name="Computation Scalability loss: extra kernel "
        "time",
        marker=dict(color=DEVICE_SCALING_LOSS_COLOUR,
                    line=dict(color="#ffffff", width=1)),
        customdata=custom, hovertemplate=hover))
    # Where the bar would end with the kernel time expected from the
    # reference: visible when the execution is faster (DCS above 100%).
    fig.add_trace(go.Scatter(
        y=names, x=[100.0] * len(shown), mode="markers",
        name="Expected kernel time (reference)",
        marker=dict(symbol="line-ns-open", size=34, color="#1a1a1a",
                    line=dict(width=2.5, color="#1a1a1a")),
        customdata=custom, hovertemplate=hover))
    longest = max(max(share), 100.0)
    for name, k, x, value in zip(names, kernel, share, dcs):
        text = ("K / work = {0:.1f}% ({1:.4g} s)".format(x, k) if per_work
                else "K = {0:.1f}% ({1:.4g} s)".format(x, k))
        fig.add_annotation(
            x=max(x, 100.0), y=name, xanchor="left", xshift=8,
            showarrow=False,
            font=dict(size=12),
            text=text + ", <b>DCS {0:.1f}%</b>".format(value))
    # Key above the legend: the loss and the factor (one value per
    # execution: in the labels of the bars).
    fig.add_annotation(
        x=0.0, xref="paper", y=1.0, yref="paper", yshift=40,
        xanchor="left", yanchor="bottom", showarrow=False,
        font=dict(size=13), align="left", text=(
            "<span style='color:" + DEVICE_SCALING_LOSS_COLOUR
            + "'>\u25a0</span> Computation Scalability loss = the part above "
            "100% \u2192 <b>Device Computation Scalability</b> (= expected / "
            "K = 100% / length of the bar, after each bar)"))
    height = 185 + 46 * len(shown)
    fig.update_layout(
        height=height, autosize=True, barmode="stack", bargap=0.35,
        margin=dict(l=20, r=20, t=105, b=50), showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0.0,
                    xanchor="left", traceorder="normal"),
        paper_bgcolor="white", plot_bgcolor="white")
    fig.update_xaxes(title_text=(
        "Kernel time of all the GPUs per unit of work, % of the kernel time "
        "of the reference (100%)" if per_work else "Kernel time of all the "
        "GPUs, % of the expected kernel time (100%)"),
                     range=[0, 1.35 * longest], showgrid=True,
                     gridcolor="#e3e8ee", zeroline=False, ticksuffix="%")
    fig.update_yaxes(autorange="reversed", automargin=True)
    note = (
        "Each bar is the kernel time K of an execution, added over all its "
        "GPUs (the useful time of the Device), in % of the kernel time "
        "expected from the reference (the first execution): its kernel time "
        "in strong scaling, scaled by the work in weak and workload scaling. "
        "The light blue part is the expected time, up to 100%, and the black "
        "mark is 100%. <strong>Computation Scalability loss</strong> (purple): "
        "the extra kernel time. <strong>The coloured part is lost time: the "
        "longer the purple part, the lower Device Computation "
        "Scalability</strong> = expected / K. When the execution is "
        "faster, the bar ends before the mark and the factor is above 100%. "
        "Hover a bar to see the times in seconds. Which kernels make the difference is in the "
        "next blocks and in Kernel profile (total time), in Other Views.")
    if per_work:
        note += (" The executions do different work (weak or workload "
                 "scaling): each bar is the kernel time divided by the work "
                 "relative to the reference, so the expected time is the "
                 "kernel time of the reference in every execution. The "
                 "measured K and the work are in the tooltip.")
    return ("<p class='trace-header-note'>" + note + "</p>"
            "<div class='cm-gpu-plot cm-time-model' role='img' "
            "aria-label='Kernel time model: the kernel time of each execution against the kernel "
            "time expected from the reference'>" + _io_plot_html(fig)
            + "</div>")


def _build_host_time_model_html(models, trace_list, trace_labels):
    """Host time model of each execution (one view per execution, the last
    one shown): one bar per Host unit with U, the GPU calls W by type, MPI
    and the other Host time. models: gpuassessment.create_host_time_model.
    Returns "" without them."""

    shown = [(trace, label) for trace, label in zip(trace_list, trace_labels)
             if (models.get(trace) or {}).get("units")]
    if not shown:
        return ""
    fig = go.Figure()
    views = []
    largest = 1
    # Parts with time in some unit (more than 0.05% of E: not rounding).
    used = [key for key, _n, _c, _t, _o in HOST_MODEL_PARTS
            if any(_host_model_part(unit, key)
                   > 0.0005 * models[trace]["runtime_s"]
                   for trace, _label in shown
                   for unit in models[trace]["units"])]
    for view, (trace, label) in enumerate(shown):
        model = models[trace]
        units = model["units"]
        runtime = model["runtime_s"]
        picks, names = _host_model_shown_units(units)
        largest = max(largest, len(picks))
        visible = view == len(shown) - 1
        first = len(fig.data)
        for key, name, colour, shape, offload in HOST_MODEL_PARTS:
            if key not in used:
                continue
            xs = [_host_model_part(units[index], key) for index in picks]
            ratios = [_host_model_offload(units[index]) for index in picks]
            fig.add_trace(go.Bar(
                y=names, x=[100.0 * x / runtime for x in xs],
                orientation="h",
                name=name,
                showlegend=visible, visible=visible,
                marker=dict(color=_model_colour(colour, offload),
                            line=dict(color="#ffffff", width=1),
                            pattern=dict(shape=shape, fgcolor="#ffffff",
                                         size=8, solidity=0.35)),
                customdata=[[x,
                             ratio if ratio is not None else -1.0]
                            for x, ratio in zip(xs, ratios)],
                hovertemplate=(
                    "<b>%{y}</b><br>" + html.escape(name) + ": %{x:.2f}% "
                    "of E (%{customdata[0]:.4f} s)<br><i>U / (U + W) of this "
                    "unit: %{customdata[1]:.2f}%</i><extra></extra>")))
        # Key: the Offloading loss and the factor, over all the Host units
        # (the units without GPU calls have only useful time).
        useful = sum(unit["useful_s"] for unit in units)
        calls = sum(sum((unit.get("calls_s") or {}).values())
                    for unit in units)
        key = _model_key_html(
            "#4caf50", "Offloading loss = GPU calls W = {0:.2f}% of U + W"
            .format(100.0 * calls / (useful + calls)
                    if useful + calls else 0.0),
            "Offloading Efficiency",
            100.0 * useful / (useful + calls) if useful + calls else None,
            "\u03a3U / \u03a3(U + W)")
        annotations = [
            dict(x=0.0, xref="paper", y=0.0, yref="paper", xanchor="left",
                 yanchor="bottom", showarrow=False, font=dict(size=13),
                 align="left", text=key, name="model-key"),
            dict(xref="x", axref="x", x=100.0, ax=0, yref="paper",
                 ayref="pixel", y=-40, ay=0, showarrow=True, arrowhead=2,
                 arrowside="end+start", arrowwidth=1.5, text="",
                 arrowcolor="#1a1a1a"),
            dict(x=50.0, xref="x", y=-40, yref="paper",
                 yanchor="top", showarrow=False, font=dict(size=12),
                 text="E = 100% ({0:.4g} s)".format(runtime)),
        ]
        views.append((first, len(fig.data), annotations))
    legend_lines = (len(used) + 3) // 4
    buttons_space = 40 if len(shown) > 1 else 0
    top = 40 + 32 * legend_lines + buttons_space + 34
    bottom = 80
    height = top + bottom + 60 + 30 * largest
    plot_height = float(height - top - bottom)
    for _first, _last, annotations in views:
        for annotation in annotations:
            if annotation.get("name") == "model-key":
                annotation["y"] = 1.0 + (12.0 + 32 * legend_lines
                                         + buttons_space) / plot_height
            else:
                annotation["y"] = annotation["y"] / plot_height
    buttons = [dict(label=shown[view][1], method="update",
                    args=[{"visible": [first <= index < last
                                       for index in range(len(fig.data))],
                           "showlegend": [first <= index < last
                                          for index in range(len(fig.data))]},
                          {"annotations": annotations}])
               for view, (first, last, annotations) in enumerate(views)]
    fig.update_layout(
        height=height, autosize=True, barmode="stack", bargap=0.3,
        margin=dict(l=20, r=20, t=top, b=bottom),
        annotations=views[-1][2], paper_bgcolor="white",
        plot_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0.0,
                    xanchor="left", traceorder="normal"),
        updatemenus=[dict(type="buttons", direction="right",
                          active=len(shown) - 1, buttons=buttons,
                          x=0.0, xanchor="left",
                          y=1.0 + (12.0 + 32 * legend_lines) / plot_height,
                          yanchor="bottom", showactive=True)]
        if len(shown) > 1 else [],
    )
    fig.update_xaxes(showgrid=True, gridcolor="#e3e8ee", zeroline=False,
                     rangemode="tozero", ticksuffix="%")
    fig.update_yaxes(autorange="reversed", automargin=True,
                     tickfont=dict(family="monospace", size=12))
    note = (
        "Each bar is the execution time E of a Host unit (100%; the thread of "
        "a process that makes its GPU calls), in % of E: its useful "
        "computation U (blue) "
        "and its time in GPU "
        "calls W (green, one texture per type of call): the Offloading loss. "
        "<strong>The coloured parts are lost time: the longer the green "
        "part, the lower Offloading Efficiency</strong> = &Sigma;U / "
        "&Sigma;(U + W), the parts in full colour (the key above the plot "
        "gives it). The parts in light red are not part of it: "
        "MPI is the loss of MPI Parallel Efficiency, and the other Host time "
        "(I/O, no Running state) the loss of Host Other Time Efficiency. "
        "Synchronization is split by the state of the Device of the unit "
        "(working or idle) when the unit drives one GPU. Hover a bar to see "
        "its time in seconds and U / (U + W) of the unit. Each bar adds up the time of each part; it "
        "is not a timeline.")
    if any(unit.get("calls_s") is None for trace, _l in shown
           for unit in models[trace]["units"]):
        note += (" The GPU calls are measured on the main thread of each "
                 "process; the other Host threads have only useful time.")
    if any(len(models[trace]["units"]) > HOST_MODEL_MAX_UNITS
           for trace, _l in shown):
        note += (" With more than {} Host units, only the units with the "
                 "lowest, the median and the highest U / (U + W) and the "
                 "one with the most other time are drawn.".format(
                     HOST_MODEL_MAX_UNITS))
    return ("<p class='trace-header-note'>" + note + "</p>"
            "<div class='cm-gpu-plot cm-time-model' role='img' "
            "aria-label='Host time model: the time of each Host unit split into useful "
            "computation, GPU calls, MPI and other time'>"
            + _io_plot_html(fig) + "</div>")


# GPU calls plot: at most these calls, each with at least this share of the
# Host time outside MPI in some execution.
HOST_CALLS_PLOT_ROWS = 10
HOST_CALLS_PLOT_MIN = 0.1


# Maximum width (px) of the profiles of the kernels and of the GPU calls
# and of the plots of Microarchitectural Resource Utilization (horizontal
# bars, classes cm-kernel-bars and cm-microarch): on big screens they do not
# follow the width of the browser (feedback from the POP team).
CM_PROFILE_MAX_WIDTH = 1000

# Maximum width (px) of the time models (one horizontal bar per GPU, Host
# unit or execution, in % of the execution time; class cm-time-model): on
# big screens the bars do not follow the width of the browser, and the
# legend (up to four entries a line) still fits in one row of four.
CM_TIME_MODEL_MAX_WIDTH = 1200

# Views of the GPU call profile (Offloading Efficiency), one tab each, with
# the same calls in the same order: (view, tab label, axis title).
HOST_CALL_PROFILE_VIEWS = [
    ("time", "Accumulated time", "Accumulated time of the call: all its "
     "calls added up, % of the Host time outside MPI"),
    ("calls", "Calls", "Calls per Host process"),
    ("duration", "Duration of one call", "Mean duration of one call (µs, "
     "log scale)"),
]


def _build_host_calls_plot_html(breakdown, trace_list, trace_labels):
    """GPU calls with the most Host time, in three tabs with the same calls
    (HOST_CALL_PROFILE_VIEWS), as the kernel profile: accumulated time in
    % of the Host time outside MPI (the seconds per process in the tooltip),
    calls per process and mean duration (log axis), one mark per
    execution. Without the number of calls, only the accumulated time. The MPI
    calls are not part of Offloading Efficiency and are left out. Returns
    "" without calls."""

    def largest(row):
        return max([entry.get("outside_mpi_pct") or 0.0
                    for entry in row["traces"].values()] or [0.0])

    shown = sorted((row for row in breakdown if row["group"] != "mpi"
                    and largest(row) >= HOST_CALLS_PLOT_MIN),
                   key=lambda row: -largest(row))[:HOST_CALLS_PLOT_ROWS]
    if not shown:
        return ""
    has_counts = any(entry.get("count") is not None for row in shown
                     for entry in row["traces"].values())
    names = [html.escape(row["call"]) for row in shown]
    views = HOST_CALL_PROFILE_VIEWS if has_counts \
        else HOST_CALL_PROFILE_VIEWS[:1]
    tabs = []
    for view, tab, title in views:
        fig = go.Figure()
        executions = 0
        for index, (trace, label) in enumerate(zip(trace_list,
                                                   trace_labels)):
            entries = [row["traces"].get(trace) or {} for row in shown]
            if not any(entries):
                continue
            executions += 1
            colour = _execution_colour(index)
            custom = [[name,
                       gpuassessment.CUDA_CALL_GROUP_LABELS[row["group"]],
                       entry.get("outside_mpi_pct") or 0.0,
                       "{0:,.0f}".format(entry["count_per_host"])
                       if entry.get("count_per_host") is not None
                       else "\u2013",
                       "{0:,.1f}".format(entry["mean_us"])
                       if entry.get("mean_us") is not None else "\u2013",
                       entry.get("time_per_host_s") or 0.0]
                      for name, row, entry in zip(names, shown, entries)]
            hover = ("<b>%{customdata[0]}</b> (%{customdata[1]})<br>"
                     + html.escape(label)
                     + "<br>%{customdata[2]:.2f}% of the Host time outside "
                     "MPI (%{customdata[5]:,.4g} s per process)"
                     "<br>%{customdata[3]} calls per process, mean "
                     "%{customdata[4]} \u00b5s<extra></extra>")
            if view == "duration":
                fig.add_trace(go.Scatter(
                    y=names, x=[entry.get("mean_us") or None
                                for entry in entries],
                    orientation="h", mode="markers", name=label,
                    offsetgroup=str(index),
                    marker=dict(color=colour, size=9,
                                line=dict(color="#ffffff", width=1)),
                    customdata=custom, hovertemplate=hover))
                continue
            xs = ([entry.get("outside_mpi_pct") for entry in entries]
                  if view == "time" else
                  [entry.get("count_per_host") or None for entry in entries])
            fig.add_trace(go.Bar(
                y=names, x=xs, orientation="h", name=label,
                offsetgroup=str(index),
                marker=dict(color=colour,
                            line=dict(color="#ffffff", width=1)),
                customdata=custom, hovertemplate=hover))
        height = 150 + 22 * len(names) * max(1, executions) ** 0.6
        fig.update_layout(
            height=height, autosize=True, barmode="group", bargap=0.2,
            scattermode="group", scattergap=0.2, bargroupgap=0.05,
            margin=dict(l=20, r=20, t=60, b=50), showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=1.0,
                        xanchor="left", x=0.0),
            paper_bgcolor="white", plot_bgcolor="white")
        fig.update_xaxes(showgrid=True, gridcolor="#e3e8ee", zeroline=False,
                         title_text=title)
        if view == "duration":
            fig.update_xaxes(type="log", dtick=1)
        else:
            fig.update_xaxes(rangemode="tozero",
                             ticksuffix="%" if view == "time" else "")
        for row in range(1, len(names)):
            fig.add_hline(y=row - 0.5, layer="below",
                          line=dict(color="#d6dde6", width=1))
        fig.update_yaxes(autorange="reversed", automargin=True,
                         categoryorder="array", categoryarray=names,
                         tickfont=dict(family="monospace", size=12))
        tabs.append((tab, "<div class='cm-kernel-bars' role='img' "
                     "aria-label='GPU calls with the most Host time: "
                     + html.escape(title) + "'>" + _io_plot_html(fig)
                     + "</div>"))
    return (
        "<p class='trace-header-note'><strong>GPU call profile</strong>: the "
        "GPU calls with the most Host time. The accumulated time of a call is "
        "all its calls added up, in % of the Host time outside MPI (the "
        "seconds per Host process, calls \u00d7 duration of one call, are in "
        "the tooltip). A call can "
        "take much time because the Host makes it many times (Calls), as "
        "the launches of short kernels, or because each call is long "
        "(Duration of one call), as waiting for the Device. It is Host time, not the duration of the "
        "Device operation." + (" The tabs show the same calls in the same "
                               "order." if len(tabs) > 1 else "") + "</p>"
        + _cm_tabs_html(tabs, "Views of the GPU call profile"))


def _build_host_calls_bar_html(factors, trace_list, trace_labels):
    """Stacked horizontal bar of the Host Time Decomposition: one bar per
    execution, one segment per part (they add up to 100%). Returns "" when
    no execution has the split."""

    rows = []
    for trace, label in zip(trace_list, trace_labels):
        values = {}
        for key in HOST_CALLS_BAR:
            value = _clean_value(_read_metric(factors, key, trace))
            if value is not None:
                values[key] = value
        if values:
            rows.append((label, values))
    if not rows:
        return ""

    labels = [label for label, _values in rows]
    fig = go.Figure()
    for key, (name, colour, text_colour) in HOST_CALLS_BAR.items():
        shares = [values.get(key, 0.0) for _label, values in rows]
        if not any(shares):
            continue
        fig.add_trace(go.Bar(
            y=labels,
            x=shares,
            orientation="h",
            name=name,
            marker=dict(color=colour,
                        line=dict(color="#ffffff", width=2)),
            text=["{0:.1f}%".format(share)
                  if share >= HOST_CALLS_BAR_LABEL_MIN else ""
                  for share in shares],
            textposition="inside",
            insidetextanchor="middle",
            textfont=dict(color=text_colour, size=13),
            hovertemplate=("<b>" + html.escape(name) + "</b> %{y}<br>"
                           "%{x:.2f}% of the Host time<extra></extra>"),
        ))

    height = 110 + 44 * len(labels)
    fig.update_layout(
        height=height,
        autosize=True,
        barmode="stack",
        bargap=0.35,
        margin=dict(l=20, r=20, t=45, b=35),
        legend=dict(orientation="h", yanchor="bottom",
                    y=1.0 + 25.0 / height, xanchor="left", x=0.0,
                    traceorder="normal"),
        uniformtext=dict(minsize=11, mode="hide"),
        paper_bgcolor="white",
        plot_bgcolor="white",
    )
    fig.update_xaxes(range=[0, 100], ticksuffix="%", showgrid=True,
                     gridcolor="#e3e8ee", zeroline=False)
    fig.update_yaxes(autorange="reversed", automargin=True,
                     categoryorder="array", categoryarray=labels)

    return ("<div class='cm-host-bar' role='img' aria-label='Host Time "
            "Decomposition per execution (values in the table below)'>"
            + _io_plot_html(fig) + "</div>")


# Kernels that add time (Device Computation Scalability): at most this many,
# each with at least this share of the time added by the kernels that grow.
KERNEL_ADDED_ROWS = 8
KERNEL_ADDED_MIN_SHARE = 0.01
# Colour of each of these kernels in the bar of the kernel time, and of all
# the other kernels together.
KERNEL_ADDED_COLOURS = ["#257de0", "#f47230", "#00b894", "#9b2c5e",
                        "#f2a600", "#008a17", "#ee7fac", "#6c4fd1"]
KERNEL_OTHERS_COLOUR = "#c9d3de"
# One colour per execution (the order of the categorical colours of the Host
# time bar).
KERNEL_SCALING_PLOT_COLOURS = ["#257de0", "#f47230", "#00b894", "#9b2c5e",
                               "#f2a600", "#008a17"]
# Colour of execution i in the plots with one colour per execution.
EXECUTION_COLOURS = KERNEL_ADDED_COLOURS


def _execution_colour(index):
    return EXECUTION_COLOURS[index % len(EXECUTION_COLOURS)]


def _kernel_seconds(row, trace):
    """Kernel time (s) of a kernel of the launch configuration in a trace, 0
    when it is not launched there."""
    return ((row["traces"].get(trace) or {}).get("time_us") or 0.0) / 1.0e6


def _kernels_that_add_time(kernels, trace_list):
    """Kernels (gpuassessment.create_kernel_launch_config) whose time grows
    the most from the reference, the first execution, to any of the others:
    the largest first, at most KERNEL_ADDED_ROWS."""
    added = []
    for row in kernels:
        first = _kernel_seconds(row, trace_list[0])
        added.append(max([_kernel_seconds(row, trace) - first
                          for trace in trace_list[1:]] or [0.0]))
    total = sum(value for value in added if value > 0)
    order = sorted(range(len(kernels)), key=lambda k: -added[k])
    return [kernels[k] for k in order
            if added[k] > 0 and added[k] >= KERNEL_ADDED_MIN_SHARE * total
            ][:KERNEL_ADDED_ROWS]


def _kernel_growth_sentence(kernels, shown, traces, labels):
    """How much the kernels that grow the most (shown) weigh in the kernel
    time and in its increase, in the execution with the most kernel time
    after the reference: they are not always the largest kernels. labels are
    already escaped. Returns "" without kernels that grow."""

    if not shown:
        return ""
    totals = [sum(_kernel_seconds(row, trace) for row in kernels)
              for trace in traces]
    index = max(range(1, len(traces)), key=lambda k: totals[k])
    if not totals[index]:
        return ""
    time = sum(_kernel_seconds(row, traces[index]) for row in shown)
    added = time - sum(_kernel_seconds(row, traces[0]) for row in shown)
    increase = totals[index] - totals[0]
    one = len(shown) == 1
    share = 100.0 * time / totals[index]
    text = "With {0}, {1} <strong>{2:.1f}% of the kernel time</strong>".format(
        labels[index], "this kernel takes" if one
        else "these {} kernels take".format(len(shown)), share)
    if len(shown) == len(kernels):
        text = "All the kernels are in colour"
    elif increase < 0.01 * totals[0]:
        # The other kernels decrease as much: no increase to share.
        text += (", {0:+.3g} s compared with {1}, but the time of all the "
                 "kernels together does not grow".format(added, labels[0]))
    elif added > 1.005 * increase:
        # (Within 0.5 % it is the whole increase: rounding only.)
        text += (" and {0} {1:.3g} s, more than the whole increase "
                 "({2:.3g} s), because other kernels take less time".format(
                     "adds" if one else "add", added, increase))
    else:
        text += " and <strong>{0:.0f}% of its increase</strong>".format(
            100.0 * added / increase)
    return ("<p>" + text + ". The kernels that take the most time are in "
            "Device Computation Scalability.</p>")


def _build_kernel_added_bar_html(kernels, trace_list, trace_labels):
    """Which kernels add the time: one stacked bar per execution with the
    kernel time (s), the kernels that add the most time in colour and all the
    others together in grey, with the total and its change from the reference.
    Returns "" with less than two executions with kernels."""

    executions = [(trace, label) for trace, label
                  in zip(trace_list, trace_labels)
                  if any(trace in row["traces"] for row in kernels)]
    if len(executions) < 2 or executions[0][0] != trace_list[0]:
        return ""
    traces = [trace for trace, _label in executions]
    labels = [html.escape(label) for _trace, label in executions]
    shown = _kernels_that_add_time(kernels, traces)
    names = _row_plot_labels(shown) if shown else []
    totals = [sum(_kernel_seconds(row, trace) for row in kernels)
              for trace in traces]
    positions = list(range(len(traces)))
    others = list(totals)
    longest = max(totals)
    fig = go.Figure()

    def add(name, full, colour, values):
        hover = []
        for value, total, label in zip(values, totals, labels):
            hover.append("{0}<br>{1:,.4g} s, {2:.1f}% of the kernel time<br>"
                         "{3:+,.4g} s vs {4}".format(
                             label, value, 100.0 * value / total
                             if total else 0.0, value - values[0], labels[0]))
        fig.add_trace(go.Bar(
            y=positions, x=values, orientation="h", name=html.escape(name),
            marker=dict(color=colour, line=dict(color="#ffffff", width=1)),
            text=["{0:.3g} s".format(value) if value >= 0.08 * longest else ""
                  for value in values],
            textposition="inside", insidetextanchor="middle", textangle=0,
            customdata=hover,
            hovertemplate="<b>" + html.escape(full)
                          + "</b><br>%{customdata}<extra></extra>"))

    for row, name, colour in zip(shown, names, KERNEL_ADDED_COLOURS):
        values = [_kernel_seconds(row, trace) for trace in traces]
        others = [rest - value for rest, value in zip(others, values)]
        add(name, row["display"], colour, values)
    count = len(kernels) - len(shown)
    if count:
        name = "All the other kernels ({})".format(count) if shown \
            else "All the kernels ({})".format(count)
        add(name, name, KERNEL_OTHERS_COLOUR,
            [max(0.0, value) for value in others])
    for index, total in enumerate(totals):
        text = "<b>{0:.4g} s</b>".format(total)
        if index:
            text += " ({0:+.3g} s)".format(total - totals[0])
        fig.add_annotation(x=total, y=index, text=text, showarrow=False,
                           xanchor="left", xshift=6, font=dict(size=13))
    height = 130 + 22 * ((len(fig.data) + 3) // 4) + 46 * len(traces)
    fig.update_layout(
        height=height, autosize=True, barmode="stack", bargap=0.35,
        margin=dict(l=20, r=20, t=height - 80 - 46 * len(traces), b=50),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom",
                    y=1.0 + 8.0 / (46 * len(traces) + 30), xanchor="left",
                    x=0.0, traceorder="normal"),
        paper_bgcolor="white", plot_bgcolor="white")
    fig.update_xaxes(title_text="Kernel time (s)",
                     range=[0, 1.3 * longest], showgrid=True,
                     gridcolor="#e3e8ee", zeroline=False)
    fig.update_yaxes(autorange="reversed", automargin=True, zeroline=False,
                     tickmode="array", tickvals=positions, ticktext=labels)
    explain = (
        "<strong>Colours</strong>: the kernels whose time grows the most from "
        "{0}, at most {1}. <strong>Grey</strong>: all the other kernels "
        "together. In brackets, the change of the total from {0}. Their "
        "instances and duration are in Device Computation "
        "Scalability; the change of the time of each kernel is in "
        "<code>kernel_scaling.csv</code>.".format(
            labels[0], KERNEL_ADDED_ROWS) if shown else
        "No kernel takes more time than in {0}.".format(labels[0]))
    return (_kernel_growth_sentence(kernels, shown, traces, labels) +
            "<p class='trace-header-note'>Kernel time: the measured duration "
            "of the instances, added over all the GPUs. " + explain + "</p>"
            "<div class='cm-host-bar' role='img' aria-label='Kernel time of "
            "each execution: the kernels that add the most time and all the "
            "others (values in kernel_scaling.csv)'>"
            + _io_plot_html(fig) + "</div>")


# Microarchitectural Resource Utilization: the same counters relative to
# three bases, one tab each (meeting with the POP team, 2026-12-21). All come
# from the same integrals I of each counter (added over the GPUs):
#   elapsed time: I / (E x GPUs) = the value relative to GPU Active x GPU
#                 Active (the average over the whole execution);
#   kernel time:  I / K (dev_*_kernel_pct);
#   GPU Active:   I / integral of GR Active (dev_hwc_*; for SM Issue it is
#                 SM Utilization).
# (counter, row label, what 100% is, key relative to the kernel time, key
# relative to GPU Active, key of the time at full use in seconds).
MICROARCH_COUNTERS = [
    ("sm_issue", "<b>Computation</b>: SM Issue", "of the cycles",
     "dev_sm_issue_kernel_pct", "dev_hwc_sm_utilization",
     "dev_sm_issue_seconds"),
    ("tensor", "<b>Computation</b>: Tensor Core", "of the cycles",
     "dev_tensor_kernel_pct", "dev_hwc_tensor_activity",
     "dev_tensor_seconds"),
    ("dram_read", "<b>Device memory</b>: DRAM Read",
     "of the peak sustained rate", "dev_dram_read_kernel_pct",
     "dev_hwc_dram_read", "dev_dram_read_seconds"),
    ("dram_write", "<b>Device memory</b>: DRAM Write",
     "of the peak sustained rate", "dev_dram_write_kernel_pct",
     "dev_hwc_dram_write", "dev_dram_write_seconds"),
]
# The tabs: (base, tab label, base in the tooltip).
MICROARCH_BASES = [
    ("elapsed", "Elapsed time", "of the elapsed time of all the GPUs"),
    ("kernel", "Kernel time", "of the kernel time"),
    ("active", "GPU Active", "of the time with the GPU active"),
]


# Below this % of the compute kernel time in samples without communication
# kernels, the plot warns that the counters include their activity.
COUNTERS_COMPUTE_COVERAGE = 99.0


def _microarch_value(base, counter, kernel_pct, device_hwc, trace):
    """Value (%) of a counter of MICROARCH_COUNTERS relative to a base of
    MICROARCH_BASES, or None."""
    _name, _label, _unit, kernel_key, active_key, _seconds = counter
    if base == "kernel":
        return _clean_value(_read_metric(kernel_pct, kernel_key, trace))
    active = _clean_value(_read_metric(device_hwc, active_key, trace))
    if base == "active" or active is None:
        return active
    gpu_active = _clean_value(_read_metric(device_hwc, "dev_hwc_gpu_active",
                                           trace))
    return None if gpu_active is None else active * gpu_active / 100.0


def _microarch_figure(base, base_text, kernel_pct, device_hwc, work,
                      trace_list, trace_labels):
    """Bars of one tab: one row per counter, one bar per execution. With the
    elapsed time, GPU Active is the first row. Returns (html, executions
    without values) or ("", ...) without values."""
    rows = []
    if base == "elapsed":
        rows.append(("<b>GPU</b>: GPU Active", "of the elapsed time",
                     lambda trace: _clean_value(_read_metric(
                         device_hwc, "dev_hwc_gpu_active", trace)), None))
    for counter in MICROARCH_COUNTERS:
        rows.append((counter[1], counter[2],
                     (lambda c: lambda trace: _microarch_value(
                         base, c, kernel_pct, device_hwc, trace))(counter),
                     counter[5]))
    rows = [row for row in rows
            if any(row[2](trace) is not None for trace in trace_list)]
    if not rows or (base == "elapsed" and len(rows) == 1):
        return "", []
    fig = go.Figure()
    missing = []
    names = [name for name, _unit, _value, _seconds in rows]
    for index, (trace, label) in enumerate(zip(trace_list, trace_labels)):
        values = [value(trace) for _name, _unit, value, _seconds in rows]
        if all(value is None for value in values):
            missing.append(html.escape(label))
            continue
        seconds = [_clean_value(_read_metric(work, key, trace))
                   if key else None for _n, _u, _v, key in rows]
        fig.add_trace(go.Bar(
            y=names, x=values, orientation="h", name=label,
            marker=dict(color=_execution_colour(index),
                        line=dict(color="#ffffff", width=1)),
            text=["{0:.1f}%".format(value) if value is not None else ""
                  for value in values],
            textposition="outside", cliponaxis=False,
            textfont=dict(size=12, color="#1a1a1a"),
            customdata=[[name, unit, "<br>Time at full use: {0:,.4g} s "
                         "(all the GPUs)".format(second)
                         if second is not None else ""]
                        for (name, unit, _v, _k), second
                        in zip(rows, seconds)],
            hovertemplate=("%{customdata[0]}<br>" + html.escape(label)
                           + "<br>%{x:.2f}% %{customdata[1]}, relative to "
                           "the " + base_text.split(" of the ", 1)[-1]
                           .replace("of the ", "") + "%{customdata[2]}"
                           "<extra></extra>")))
    height = 105 + len(rows) * (16 + 20 * len(fig.data))
    fig.update_layout(
        height=height, autosize=True, barmode="group", bargap=0.25,
        bargroupgap=0.05, margin=dict(l=20, r=45, t=50, b=50),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom",
                    y=1.0 + 10.0 / (height - 100.0), xanchor="left", x=0.0),
        paper_bgcolor="white", plot_bgcolor="white")
    fig.update_xaxes(range=[0, max([100.0] + [
        value for trace in fig.data for value in trace.x
        if value is not None])], ticksuffix="%", showgrid=True,
        gridcolor="#e3e8ee", zeroline=False,
        title_text="% " + base_text)
    fig.update_yaxes(autorange="reversed", automargin=True,
                     categoryorder="array", categoryarray=names)
    return ("<div class='cm-host-bar cm-microarch' role='img' "
            "aria-label='GPU counters "
            "of computation and device memory, % " + html.escape(base_text)
            + "'>" + _io_plot_html(fig) + "</div>"), missing


def _build_counters_plot_html(kernel_pct, device_hwc, trace_list,
                              trace_labels, work=None, tab_tables=None):
    """Microarchitectural Resource Utilization: the use of the computational
    resources and of the device memory (GPU counters), relative to the
    elapsed time, to the kernel time and to GPU Active, one tab each
    (MICROARCH_BASES), one bar per execution; the GPC Clock below as
    context (the Achieved Occupancy is in the table of the tab GPU
    Active). tab_tables: {base: html} added
    under the plot of a tab (the table with the Metric Details). Returns ""
    without counters."""

    tabs = []
    missing = []
    for base, tab, base_text in MICROARCH_BASES:
        body, absent = _microarch_figure(base, base_text, kernel_pct,
                                         device_hwc, work or {}, trace_list,
                                         trace_labels)
        if body:
            tabs.append((tab, body + (tab_tables or {}).get(base, "")))
            missing = missing or absent
    if not tabs:
        return ""
    context = ""
    clocks = []
    for trace, label in zip(trace_list, trace_labels):
        clock = _clean_value(_read_metric(device_hwc, "dev_hwc_gpc_clock",
                                          trace))
        if clock is not None:
            clocks.append("{}: <strong>{:,.0f}\u00a0MHz</strong>".format(
                html.escape(label), clock))
    if clocks:
        context += ("<p class='trace-header-note'>GPC Clock, for context (a "
                    "lower clock makes the same work slower): "
                    + " \u00a0 ".join(clocks) + "</p>")
    # The counters also count the communication kernels (NCCL), and the
    # kernel time does not: with them the values are not the ones of the
    # compute kernels.
    mixed = []
    for trace, label in zip(trace_list, trace_labels):
        coverage = _clean_value(_read_metric(
            kernel_pct, "dev_compute_only_coverage", trace))
        if (coverage is not None and coverage < COUNTERS_COMPUTE_COVERAGE
                and html.escape(label) not in missing):
            mixed.append(html.escape(label))
    if mixed:
        context += ("<p class='trace-header-note'><strong>With communication "
                    "kernels (NCCL)</strong>: " + ", ".join(mixed) + ". The "
                    "counters include their activity, but the kernel time "
                    "does not include their time, so the values relative to "
                    "kernel time do not describe only the compute kernels."
                    "</p>")
    if missing:
        context += ("<p class='trace-header-note'>Without counter values: "
                    + ", ".join(missing) + ".</p>")
    return ("<p class='trace-header-note'>The use of the computational "
            "resources and of the device memory (GPU counters, whole GPU: "
            "the communication kernels and the copies included), relative "
            "to three bases, one tab each. <strong>Elapsed time</strong>: "
            "the average over the whole execution. <strong>Kernel "
            "time</strong>: during the compute kernels; compare it across "
            "the executions. <strong>GPU Active</strong>: while the compute "
            "engines of the GPU are active (for SM Issue, the SM "
            "Utilization); clearly lower than relative to "
            "the kernel time means that the GPU is also active without "
            "compute kernels. High device memory activity with low "
            "computation points to kernels limited by the memory; low "
            "values of both, to kernels that do not use the GPU fully. SM "
            "Issue and Tensor Core are in % of the cycles, and DRAM in % of "
            "its peak sustained rate, so 50% of one is not comparable with "
            "50% of the other. The tooltip gives the time at full use in "
            "seconds (the table below).</p>"
            + _cm_tabs_html(tabs, "Bases of the GPU counters") + context)


# Section 6 when the traces have kernels but no GPU counters.
COUNTERS_MISSING_NOTE = (
    "<p class='trace-header-note'>These traces have no GPU counters. The "
    "section shows which kernels change the kernel time, but not whether the "
    "computational resources or the device memory limit them.</p>")


# Kernel names in the plots: at most this many characters. Kernels of one
# library share a long start and differ after it (nvjet_sm90_tst_256x8_...,
# sm90_xmma_gemm_f64f64_...): a long name keeps its first word, drops the
# start it shares with the other kernels of that first word and keeps the
# rest (cut in the middle if still too long). The full name is in the
# hover and in the tables.
KERNEL_PLOT_NAME_CHARS = 32
KERNEL_PLOT_NAME_HEAD = 12


def _middle_cut(text, limit):
    """text, or its start and end joined by an ellipsis (limit chars)."""
    if len(text) <= limit:
        return text
    head = limit // 2
    return text[:head] + "\u2026" + text[len(text) - (limit - 1 - head):]


def _plot_kernel_names(names, limit=KERNEL_PLOT_NAME_CHARS):
    """Plot labels of the kernel names, in the same order (see
    KERNEL_PLOT_NAME_CHARS), numbered (#n, in this order) when two of them
    are equal, so that each kernel keeps its own row."""
    labels = []
    for name in names:
        if len(name) <= limit:
            labels.append(name)
            continue
        cut = name.find("_")
        if not 0 < cut <= KERNEL_PLOT_NAME_HEAD:
            labels.append(_middle_cut(name, limit))
            continue
        first = name[:cut]
        start = cut
        family = [other for other in names
                  if other != name and other.startswith(first + "_")]
        if family:
            shared = os.path.commonprefix([name] + family)
            start = max(start, shared.rfind("_"))
        rest = name[start:].lstrip("_")
        labels.append(first + "\u2026"
                      + _middle_cut(rest, limit - len(first) - 1))
    seen = {}
    repeated = {label for label in labels if labels.count(label) > 1}
    out = []
    for label in labels:
        if label in repeated:
            seen[label] = seen.get(label, 0) + 1
            label = "{} #{}".format(label, seen[label])
        out.append(label)
    return out


def _kernel_plot_labels(kernels):
    """{display name: plot label} of the kernels of the Kernel Launch
    Configuration (all of them, in their order), so that a kernel has the
    same label in every plot."""
    names = [row["display"] for row in kernels]
    return dict(zip(names, _plot_kernel_names(names)))


def _kernel_table_name(row):
    """Name of a kernel in the tables of the report: the short name of the
    plots (plot_label), so that long names (cuBLAS, CUTLASS) do not push the
    values out of the page; the full name is in the title of the cell and in
    the CSV files."""
    return row.get("plot_label") or row["display"]


def _row_plot_labels(rows):
    """Plot labels of rows ({'display', optional 'plot_label'})."""
    if all("plot_label" in row for row in rows):
        return [row["plot_label"] for row in rows]
    return _plot_kernel_names([row["display"] for row in rows])


# Kernel Launch Configuration plot: kernels shown and the reference line of
# the mean duration (kernels shorter than this are dominated by the launch).
KERNEL_CONFIG_PLOT_ROWS = 15
KERNEL_SHORT_US = 10.0


def _duration_gap(low, high):
    """high - low for an error bar; 0 (no line) without both values or when
    low is not positive (log axis)."""
    if not low or not high or low <= 0:
        return 0.0
    return max(0.0, high - low)


def _cm_tabs_html(tabs, label):
    """Views of one block as tabs: [(tab label, html)], the first one open.
    A plot in a closed tab takes its width when the tab is opened (resize
    event). In the printed report all the views are shown, one after the
    other (CSS). label: name of the group of tabs for screen readers."""
    tabs = [(name, body) for name, body in tabs if body]
    if not tabs:
        return ""
    if len(tabs) == 1:
        return tabs[0][1]
    group = "cm-tabs-" + uuid.uuid4().hex[:10]
    buttons = []
    panels = []
    for index, (name, body) in enumerate(tabs):
        tab_id = "{}-{}".format(group, index)
        selected = "true" if index == 0 else "false"
        buttons.append(
            "<button type='button' role='tab' class='cm-tab{0}' "
            "id='{1}-tab' aria-selected='{2}' aria-controls='{1}' "
            "onclick=\"showComplementaryTab(this)\">{3}</button>".format(
                " active" if index == 0 else "", tab_id, selected,
                html.escape(name)))
        panels.append(
            "<div role='tabpanel' class='cm-tab-panel{0}' id='{1}' "
            "aria-labelledby='{1}-tab'{2}>{3}</div>".format(
                " active" if index == 0 else "", tab_id,
                "" if index == 0 else " hidden", body))
    return ("<div class='cm-tabs' id='{0}'><div class='cm-tab-list' "
            "role='tablist' aria-label='{1}'>{2}</div>{3}</div>".format(
                group, html.escape(label), "".join(buttons),
                "".join(panels)))


def _cm_tabs_printable(body):
    """The tabs of body (_cm_tabs_html) for the printable report: all the
    views open, one after the other, without the tab buttons."""
    return (body.replace("<div class='cm-tab-list' ",
                         "<div class='cm-tab-list' style='display:none' ")
            .replace("-tab' hidden>", "-tab'>"))


# JavaScript of the tabs of _cm_tabs_html.
CM_TABS_SCRIPT = """
<script>
function showComplementaryTab(button) {
    var group = button.closest('.cm-tabs');
    if (!group) return;
    group.querySelectorAll(':scope > .cm-tab-list > .cm-tab').forEach(
        function(tab) {
            var on = tab === button;
            tab.classList.toggle('active', on);
            tab.setAttribute('aria-selected', on ? 'true' : 'false');
            var panel = document.getElementById(
                tab.getAttribute('aria-controls'));
            if (panel) {
                panel.classList.toggle('active', on);
                if (on) { panel.removeAttribute('hidden'); }
                else { panel.setAttribute('hidden', 'hidden'); }
            }
        });
    window.dispatchEvent(new Event('resize'));
}
</script>
"""


# Views of the kernel profile (Device Computation Scalability): the kernel
# time, the instances and the duration of one instance, one tab each, with
# the same kernels in the same order.
KERNEL_PROFILE_VIEWS = [
    ("time", "Kernel time", "Kernel time (s): all the instances added up"),
    ("instances", "Instances", "Instances: number of executions"),
    ("duration", "Duration of one instance",
     "Duration of one instance (µs, log scale; point: mean, line: min. to "
     "max., dashed: {:g} µs)"),
]


def _kernel_profile_figure(view, shown, names, trace_list, trace_labels):
    """One view of the kernel profile (KERNEL_PROFILE_VIEWS): one mark per
    kernel and execution. Returns (figure, number of executions)."""
    fig = go.Figure()
    executions = 0
    for index, (trace, label) in enumerate(zip(trace_list, trace_labels)):
        entries = [row["traces"].get(trace) or {} for row in shown]
        if all(entry.get("pct") is None for entry in entries):
            continue
        executions += 1
        colour = _execution_colour(index)
        custom = [[row["display"], entry.get("pct") or 0.0,
                   entry.get("launches") or 0, entry.get("mean_us") or 0.0,
                   _kernel_duration_range_text(entry.get("min_us"),
                                               entry.get("max_us")),
                   _kernel_seconds(row, trace)]
                  for row, entry in zip(shown, entries)]
        hover = ("<b>%{customdata[0]}</b><br>" + html.escape(label)
                 + "<br>%{customdata[5]:,.4g} s, %{customdata[1]:.2f}% of "
                 "the kernel time"
                 "<br>%{customdata[2]:,.0f} instances, mean "
                 "%{customdata[3]:,.1f} µs"
                 "<br>min–max %{customdata[4]} µs<extra></extra>")
        if view == "duration":
            means = [entry.get("mean_us") or None for entry in entries]
            fig.add_trace(go.Scatter(
                y=names, x=means, orientation="h", mode="markers",
                name=label, offsetgroup=str(index),
                marker=dict(color=colour, size=8,
                            line=dict(color="#ffffff", width=1)),
                error_x=dict(
                    type="data", symmetric=False, color=colour,
                    thickness=1.5, width=3,
                    array=[_duration_gap(mean, entry.get("max_us"))
                           for mean, entry in zip(means, entries)],
                    arrayminus=[_duration_gap(entry.get("min_us"), mean)
                                for mean, entry in zip(means, entries)]),
                customdata=custom, hovertemplate=hover))
            continue
        xs = ([_kernel_seconds(row, trace) or None for row in shown]
              if view == "time" else
              [entry.get("launches") or None for entry in entries])
        fig.add_trace(go.Bar(
            y=names, x=xs, orientation="h", name=label,
            offsetgroup=str(index),
            marker=dict(color=colour, line=dict(color="#ffffff", width=1)),
            customdata=custom, hovertemplate=hover))
    return fig, executions


def _build_kernel_config_plot_html(kernels, trace_list, trace_labels):
    """Kernel profile (Extrae and nsys2prv GPU traces) of the kernels with
    the largest share of the kernel time, in three tabs with the same
    kernels (KERNEL_PROFILE_VIEWS): the kernel time, the instances and the
    duration of one instance (log axis, dashed line at KERNEL_SHORT_US: a
    point at the mean and a line from the shortest to the longest, as a
    bar has no start on a log axis), one mark per execution. kernel time =
    instances x mean duration, so a large kernel time reads as many
    instances, long kernels or both. Returns "" without kernels."""

    if not kernels:
        return ""
    shown = kernels[:KERNEL_CONFIG_PLOT_ROWS]
    # With several executions, also the kernels whose time grows the most
    # (Device Computation Scalability), after the largest ones: why they
    # grow is read in their instances and duration.
    grown = [row for row in (_kernels_that_add_time(kernels, trace_list)
                             if len(trace_list) > 1 else [])
             if not any(row is other for other in shown)]
    shown += grown
    names = _row_plot_labels(shown)
    tabs = []
    for view, tab, title in KERNEL_PROFILE_VIEWS:
        fig, executions = _kernel_profile_figure(
            view, shown, names, trace_list, trace_labels)
        if not fig.data:
            return ""
        height = 150 + 20 * len(names) * max(1, executions) ** 0.6
        fig.update_layout(
            height=height, autosize=True, barmode="group", bargap=0.2,
            scattermode="group", scattergap=0.2, bargroupgap=0.05,
            margin=dict(l=20, r=20, t=60, b=50), showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=1.0,
                        xanchor="left", x=0.0),
            paper_bgcolor="white", plot_bgcolor="white")
        fig.update_xaxes(showgrid=True, gridcolor="#e3e8ee", zeroline=False,
                         title_text=title.format(KERNEL_SHORT_US))
        if view == "duration":
            fig.update_xaxes(type="log", dtick=1)
            fig.add_vline(x=KERNEL_SHORT_US,
                          line=dict(color="#1a1a1a", width=1, dash="dash"))
        else:
            fig.update_xaxes(rangemode="tozero",
                             ticksuffix=" s" if view == "time" else "")
        for row in range(1, len(names)):
            fig.add_hline(y=row - 0.5, layer="below",
                          line=dict(color="#d6dde6", width=1))
        fig.update_yaxes(autorange="reversed", automargin=True,
                         categoryorder="array", categoryarray=names,
                         tickfont=dict(family="monospace", size=12))
        tabs.append((tab, "<div class='cm-kernel-bars' role='img' "
                     "aria-label='{}'>".format(html.escape(
                         title.format(KERNEL_SHORT_US)))
                     + _io_plot_html(fig) + "</div>"))
    return (
        "<p class='trace-header-note'>Kernel time: the measured duration of "
        "all the instances of a kernel, added up. A kernel can take a large "
        "share because it runs many times (Instances) or because each "
        "instance is long (Duration of one instance). The three tabs show "
        "the same kernels in the same order. Hover a name for the full "
        "kernel name and all its values; all the kernels are in "
        "<code>kernel_launch_config.csv</code>." + (
            " The last {} kernel(s) are not among the largest, but their "
            "time grows the most from {} (Device Computation "
            "Scalability).".format(len(grown), html.escape(trace_labels[0]))
            if grown else "") + "</p>"
        + _cm_tabs_html(tabs, "Views of the kernel profile"))


# Work per GPU plot: bars of the kernel-active time and of the launches of
# each GPU; the busiest GPU in the dark colour.
GPU_BAR_COLOUR = "#7fb3e0"
GPU_BAR_BUSIEST = "#0b3d78"


# With more GPUs than this, one bar or one row per GPU cannot be read: the
# plots show the GPUs sorted by their value, as a curve, and the tables the
# GPUs at both ends and the median one (all of them are in the CSV file).
MANY_GPUS = 64
# GPUs at each end in those tables.
MANY_GPUS_ROWS = 10


def _many_gpus(gpus):
    """Whether an execution has too many GPUs to show them one by one."""
    return len(gpus) > MANY_GPUS


def _gpu_order(values):
    """Positions of the GPUs from the highest to the lowest value; GPUs with
    the same value keep their order."""
    return sorted(range(len(values)), key=lambda index: -values[index])


def _gpu_row_groups(values, first, last):
    """Rows of a table of GPUs: [(title or "", positions)]. Few GPUs: all of
    them, in their order and without title. Many: the MANY_GPUS_ROWS with the
    highest values (title first), the median and the lowest (title last)."""
    if not _many_gpus(values):
        return [("", list(range(len(values))))]
    order = _gpu_order(values)
    return [(first.format(MANY_GPUS_ROWS), order[:MANY_GPUS_ROWS]),
            ("Median GPU", [order[(len(order) - 1) // 2]]),
            (last.format(MANY_GPUS_ROWS), order[-MANY_GPUS_ROWS:])]


def _gpu_group_row(title, columns):
    """Row with the title of a group of GPUs; "" without title."""
    if not title:
        return ""
    return ("<tr class='cm-gpu-group'><td colspan='{}' style='text-align:left;"
            "font-weight:600;background:#eef2f7'>{}</td></tr>".format(
                columns, title))


def _sorted_gpus_axis(count, title):
    """Axis of the GPUs sorted by value (no names: they are in the tooltip),
    as the settings of a Plotly axis. The first GPU is not on the border."""
    return {"type": "linear", "title.text": title, "tickangle": 0,
            "tickfont.size": 12, "autorange": False,
            "range": [1 - 0.015 * count, count * 1.005]}


def _gpu_axis_settings(rows, shown, title, axes):
    """Settings of the axis of the GPUs for each view, for the buttons and
    the layout: {"xaxis2.type": ...}. Empty without executions with many
    GPUs, when all the views have the same axis. axes: names of the axes,
    the one with the labels last."""
    if not any(_many_gpus(rows[trace]) for trace, _label in shown):
        return [{} for _view in shown]
    few = max([len(rows[trace]) for trace, _label in shown
               if not _many_gpus(rows[trace])] or [0])
    settings = []
    for trace, _label in shown:
        if _many_gpus(rows[trace]):
            axis = _sorted_gpus_axis(len(rows[trace]), title)
        else:
            axis = {"type": "category", "title.text": "",
                    "tickangle": -90 if few > 16 else -45,
                    "tickfont.size": 10 if few > 16 else 12,
                    "autorange": True}
        view = {}
        for position, name in enumerate(axes):
            for key, value in axis.items():
                if position < len(axes) - 1 and key not in (
                        "type", "autorange", "range"):
                    continue
                view[name + "." + key] = value
        settings.append(view)
    return settings


def _apply_axis_settings(fig, settings):
    """Apply {"xaxis2.title.text": value} to the layout of fig."""
    fig.update_layout({key.replace(".", "_"): value
                       for key, value in settings.items()})


def _busiest_marker(count, position, size=10, others=0):
    """Marker of a curve of sorted GPUs: one GPU dark and larger."""
    return dict(color=[GPU_BAR_BUSIEST if index == position
                       else GPU_BAR_COLOUR for index in range(count)],
                size=[size if index == position else others
                      for index in range(count)], opacity=1,
                line=dict(width=0))


def _gpu_name_axis(rows, shown):
    """Axis of the GPU names of the plots with one bar per GPU. The names are
    always shown (before, they were hidden in every view when one execution
    had more than 16 GPUs); with many GPUs they are vertical and smaller, and
    Plotly leaves out some of them when they do not fit (all are in the
    tooltip)."""
    gpus = max(len(rows[trace]) for trace, _label in shown)
    many = gpus > 16
    return dict(showticklabels=True, tickangle=-90 if many else -45,
                tickfont=dict(size=10 if many else 12), automargin=True)


# Band between the mean and the maximum useful computation time of the
# GPUs (the loss of Device Load Balance), drawn behind the bars: the orange
# of Load Balance in the Device time model (DEVICE_MODEL_FACTORS).
GPU_IMBALANCE_COLOUR = "#ed7d31"


def _gpu_plot_height(rows, shown, base=330):
    """Height of a plot with one bar per GPU: the plot area plus the space
    of the GPU names under it (rotated), so that the names do not take the
    plot area. The sorted curves (many GPUs) have no names."""
    longest = max([len(str(gpu["device"])) for trace, _label in shown
                   if not _many_gpus(rows[trace]) for gpu in rows[trace]]
                  or [0])
    gpus = max(len(rows[trace]) for trace, _label in shown)
    factor = 6.5 if gpus > 16 else 5.5
    return int(base + min(160, factor * longest)
               + (40 if len(shown) > 1 else 0))


# Width of the plot area per GPU, as a fraction of the width of the plot,
# for the plots with one bar per GPU: with few GPUs the plot area is
# narrower, so that the bars are not too wide (about 70 px per GPU in a
# report 1,150 px wide); never narrower than GPU_PLOT_MIN_DOMAIN.
GPU_PLOT_DOMAIN_PER_GPU = 0.06
GPU_PLOT_MIN_DOMAIN = 0.25


def _gpu_domain_settings(rows, shown, axis="xaxis"):
    """Domain of the x axis of each view of a plot with one bar per GPU:
    narrower with few GPUs; the whole width for the sorted curves (many
    GPUs). One dict per view, {"xaxis.domain": [0, fraction]}, to add to
    the settings of the buttons."""
    settings = []
    for trace, _label in shown:
        gpus = len(rows[trace])
        fraction = 1.0 if _many_gpus(rows[trace]) else min(
            1.0, max(GPU_PLOT_MIN_DOMAIN, GPU_PLOT_DOMAIN_PER_GPU * gpus))
        settings.append({axis + ".domain": [0.0, fraction]})
    return settings


def _build_gpu_distribution_plot_html(rows, trace_list, trace_labels):
    """Bars of the useful computation (kernel-active) time of each GPU, with
    a dashed line at the mean and, in orange (GPU_IMBALANCE_COLOUR), the
    band from the mean to the maximum: Device Load Balance = mean / maximum.
    The kernel instances are in the tooltip. One view per execution,
    chosen with buttons (the last one shown). Returns "" without rows or
    with one GPU in every execution."""

    shown = [(trace, label) for trace, label in zip(trace_list, trace_labels)
             if rows.get(trace)]
    # With one GPU per execution there is nothing to compare.
    if not any(len(rows[trace]) > 1 for trace, _label in shown):
        return ""
    fig = go.Figure()
    buttons = []
    shapes_per_view = []
    annotations_per_view = []
    for view, (trace, label) in enumerate(shown):
        gpus = rows[trace]
        names = [str(gpu["device"]) for gpu in gpus]
        active = [gpu["active_s"] for gpu in gpus]
        launches = [gpu["launches"] or 0.0 for gpu in gpus]
        busiest = max(range(len(gpus)), key=lambda index: active[index])
        colours = [GPU_BAR_BUSIEST if index == busiest else GPU_BAR_COLOUR
                   for index in range(len(gpus))]
        visible = view == len(shown) - 1
        many = _many_gpus(gpus)
        order = _gpu_order(active) if many else list(range(len(gpus)))
        custom = [[names[index], gpus[index]["active_pct_max"] or 0.0,
                   gpus[index]["processes"], launches[index],
                   gpus[index]["mean_us"] or 0.0] for index in order]
        details = ("<br>%{customdata[1]:.1f}% of the busiest GPU"
                   "<br>%{customdata[2]} process(es)"
                   "<br>%{customdata[3]:,.0f} kernel instances, mean "
                   "%{customdata[4]:,.1f} \u00b5s<extra></extra>")
        if many:
            # A curve from the busiest GPU to the one with the least work.
            fig.add_trace(go.Scatter(
                x=list(range(1, len(order) + 1)),
                y=[active[index] for index in order],
                mode="lines+markers", fill="tozeroy", visible=visible,
                fillcolor="rgba(127,179,224,0.35)",
                line=dict(color=GPU_BAR_COLOUR, width=2),
                marker=_busiest_marker(len(order), 0),
                name="Useful computation time", showlegend=False,
                customdata=custom,
                hovertemplate=("<b>%{customdata[0]}</b> (GPU %{x} of "
                               + str(len(order)) + ")"
                               "<br>%{y:.3f} s useful computation"
                               + details)))
        else:
            fig.add_trace(go.Bar(
                x=names, y=active, marker=dict(color=colours),
                visible=visible, name="Useful computation time",
                showlegend=False, customdata=custom,
                hovertemplate=("<b>%{x}</b><br>%{y:.3f} s useful "
                               "computation" + details)))
        mean_active = sum(active) / len(active)
        maximum = active[busiest]
        balance = 100.0 * mean_active / maximum if maximum > 0 else None
        shapes_per_view.append([
            # Mean to maximum: the loss of Device Load Balance.
            dict(type="rect", xref="x domain", x0=0, x1=1, yref="y",
                 y0=mean_active, y1=maximum, layer="below",
                 fillcolor=GPU_IMBALANCE_COLOUR, line=dict(width=0)),
            dict(type="line", xref="x domain", x0=0, x1=1, yref="y",
                 y0=mean_active, y1=mean_active,
                 line=dict(color="#1a1a1a", width=1.5, dash="dash")),
        ])
        annotations_per_view.append([
            dict(x=1, xref="x", y=maximum, yref="y", xshift=10,
                 text="max. {0:.4g} s: {1}".format(
                     maximum, html.escape(names[busiest])),
                 showarrow=False, xanchor="left", yanchor="middle",
                 font=dict(size=12)) if many else
            dict(x=names[busiest], xref="x", y=maximum, yref="y",
                 text="max. {0:.4g} s".format(maximum),
                 showarrow=False, yanchor="bottom", font=dict(size=12)),
            dict(x=1.0, xref="x domain", y=mean_active, yref="y",
                 text="mean {0:.4g} s".format(mean_active), showarrow=False,
                 # Outside the bars, at the end of the dashed line.
                 xanchor="left", yanchor="top", font=dict(size=12)),
            # Key of the band, above the plot on the left (the plot area is
            # narrow with few GPUs).
            dict(x=0.0, xref="x domain", y=1.0, yref="y domain",
                 text=("<span style='color:" + GPU_IMBALANCE_COLOUR
                       + "'>\u25a0</span> max. \u2212 mean = {0:.4g} s"
                       .format(maximum - mean_active)
                       + (" \u00a0 Device Load Balance = mean / max. = "
                          "{0:.1f}%".format(balance)
                          if balance is not None else "")),
                 showarrow=False, xanchor="left", yanchor="bottom",
                 yshift=18, font=dict(size=13))])
    axis_settings = [dict(axes, **domain) for axes, domain in zip(
        _gpu_axis_settings(
            rows, shown, "GPUs, from the most to the least useful "
            "computation time", ["xaxis"]),
        _gpu_domain_settings(rows, shown))]
    for view, (trace, label) in enumerate(shown):
        visible = [index == view for index in range(len(shown))]
        buttons.append(dict(
            label=label, method="update",
            args=[{"visible": visible},
                  dict(axis_settings[view], shapes=shapes_per_view[view],
                       annotations=annotations_per_view[view])]))
    fig.update_layout(
        height=_gpu_plot_height(rows, shown), autosize=True, bargap=0.25,
        margin=dict(l=20, r=110, t=90 if len(shown) > 1 else 50, b=20),
        shapes=shapes_per_view[-1], annotations=annotations_per_view[-1],
        paper_bgcolor="white", plot_bgcolor="white",
        updatemenus=[dict(type="buttons", direction="right",
                          active=len(shown) - 1, buttons=buttons,
                          x=0.0, xanchor="left", y=1.0, yanchor="bottom",
                          pad=dict(b=45), showactive=True)]
        if len(shown) > 1 else [],
    )
    fig.update_xaxes(**_gpu_name_axis(rows, shown))
    _apply_axis_settings(fig, axis_settings[-1])
    fig.update_yaxes(showgrid=True, gridcolor="#e3e8ee", zeroline=False,
                     rangemode="tozero", title_text="Useful computation "
                     "time (s)")
    many = [_many_gpus(rows[trace]) for trace, _label in shown]
    note = ("Useful computation time: time with at least one compute kernel "
            "running on the GPU. Dashed line: mean of the GPUs. Orange: "
            "from the mean to the maximum, the useful computation that the "
            "other GPUs lack to reach the busiest one (Device Load Balance "
            "= mean / maximum). ")
    if not all(many):
        note += "Dark bar: the busiest GPU. "
    if any(many):
        note += ("{} sorted from the most to the least useful computation "
                 "time, and the busiest GPU is the dark point on the left. A "
                 "few GPUs above the rest make a peak there; work spread "
                 "unevenly makes a slope.".format(
                     "The GPUs are" if all(many) else
                     "With more than {} GPUs, they are".format(MANY_GPUS)))
    note += (" Hover a GPU to see its values and its kernel instances; all "
             "the GPUs are in <code>gpu_distribution.csv</code>.")
    return ("<p class='trace-header-note'>" + " ".join(note.split()) + "</p>"
            "<div class='cm-gpu-plot' role='img' aria-label='Useful "
            "computation time of each GPU, with the mean and the maximum "
            "(values in gpu_distribution.csv)'>"
            + _io_plot_html(fig) + "</div>")


def _build_gpu_imbalance_plot_html(imbalance, trace_list, trace_labels):
    """Horizontal bars of the kernel time of the busiest GPU minus the mean
    of the GPUs, in ms, for the kernels with the largest difference
    (gpuassessment.create_gpu_imbalance) and, in the last row, the other
    kernels added; one bar per execution with two or more GPUs. Returns ""
    without them."""

    kernels = (imbalance or {}).get("kernels") or []
    if not kernels:
        return ""
    shown = kernels[:gpuassessment.GPU_IMBALANCE_ROWS]
    rest = kernels[gpuassessment.GPU_IMBALANCE_ROWS:]
    names = _row_plot_labels(shown)
    full = [row["display"] for row in shown]
    if rest:
        names = names + ["Other kernels ({})".format(len(rest))]
        full = full + [names[-1]]
    # First the sum of the bars: large bars of opposite sign can cancel.
    names = ["All the kernels"] + names
    full = ["All the kernels"] + full

    def added(rows, trace, key):
        return sum((row["traces"].get(trace) or {}).get(key, 0.0)
                   for row in rows) / 1.0e3

    fig = go.Figure()
    for index, (trace, label) in enumerate(zip(trace_list, trace_labels)):
        if trace not in imbalance["busiest"]:
            continue
        groups = ([kernels] + [[row] for row in shown]
                  + ([rest] if rest else []))
        fig.add_trace(go.Bar(
            y=names, x=[added(rows, trace, "diff_us") for rows in groups],
            orientation="h",
            name="{} (busiest GPU: {})".format(
                label, imbalance["busiest"][trace]),
            marker=dict(color=_execution_colour(index),
                        line=dict(color="#ffffff", width=1)),
            customdata=[[name, added(rows, trace, "busiest_us"),
                         added(rows, trace, "mean_us")]
                        for name, rows in zip(full, groups)],
            hovertemplate=("<b>%{customdata[0]}</b><br>" + html.escape(label)
                           + "<br>%{x:+,.3f} ms"
                           "<br>busiest GPU %{customdata[1]:,.3f} ms, mean "
                           "%{customdata[2]:,.3f} ms<extra></extra>"),
        ))
    executions = len(fig.data)
    height = 110 + 24 * len(names) * executions ** 0.6
    fig.update_layout(
        height=height, autosize=True, barmode="group", bargap=0.25,
        bargroupgap=0.05, margin=dict(l=20, r=20, t=60, b=50),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom",
                    y=1.0 + 12.0 / (height - 110.0), xanchor="left", x=0.0,
                    traceorder="normal"),
        paper_bgcolor="white", plot_bgcolor="white",
    )
    fig.update_xaxes(title="Busiest GPU \u2212 mean of the GPUs (ms)",
                     showgrid=True, gridcolor="#e3e8ee", zeroline=True,
                     zerolinecolor="#1a1a1a", zerolinewidth=1)
    fig.add_hline(y=0.5, line=dict(color="#8a97a6", width=1))
    fig.update_yaxes(autorange="reversed", automargin=True,
                     categoryorder="array", categoryarray=names,
                     tickfont=dict(family="monospace", size=12))
    return (            "<p class='trace-header-note'>Kernel time of the busiest GPU "
            "minus the mean of the GPUs. To the right, the busiest GPU "
            "spends more time in the kernel; to the left, less. The first "
            "row is the sum of all the kernels: near zero, the differences "
            "compensate each other and the GPUs are balanced. The values are "
            "in <code>gpu_imbalance_kernels.csv</code>.</p>"
            "<div class='cm-gpu-imbalance-plot' role='img' aria-label='Kernel "
            "time of the busiest GPU minus the mean of the GPUs, per "
            "kernel'>" + _io_plot_html(fig) + "</div>")


# What the Host does during the idle time of a GPU, with the colours of the
# Host time bar (Idle time of each GPU): (group of gpuidle, legend name,
# colour, text colour).
GPU_IDLE_BAR = [
    ("outside", "Host: other work", "#257de0", "#ffffff"),
    ("mpi", "Host: MPI", "#9b2c5e", "#ffffff"),
    ("launch", "Host: launching", "#f47230", "#1a1a1a"),
    ("sync", "Host: synchronization", "#00b894", "#1a1a1a"),
    ("memory", "Host: memory calls", "#f2a600", "#1a1a1a"),
    ("graph", "Host: graph calls", "#ee7fac", "#1a1a1a"),
    ("other", "Host: other GPU calls", "#008a17", "#ffffff"),
]


# Columns of the table of each GPU: groups of gpuidle, in the order and with
# the colours of the bar.
GPU_IDLE_TABLE = [
    ("outside", "Host in other work"), ("mpi", "Host in MPI"),
    ("launch", "Host launching"), ("sync", "Host in synchronization"),
    ("memory", "Host in memory calls"), ("graph", "Host in graph calls"),
    ("other", "Host in other GPU calls"),
]


def _build_gpu_idle_table_html(rows, trace_list, trace_labels):
    """Idle time of each GPU in % of the execution time, split by what the
    Host does meanwhile: one table per execution, with the least idle GPU
    (the one of the factor) marked. rows: gpuassessment.create_gpu_time.
    Returns ""
    when no execution has several GPUs."""

    colours = {group: colour for group, _name, colour, _text in GPU_IDLE_BAR}
    blocks = []
    for trace, label in zip(trace_list, trace_labels):
        gpus = [gpu for gpu in rows.get(trace) or []
                if gpu.get("idle_pct") is not None]
        if len(gpus) < 2:
            continue
        groups = [(group, name) for group, name in GPU_IDLE_TABLE
                  if any((gpu["idle_split"] or {}).get(group, 0.0) >= 0.005
                         for gpu in gpus)]
        least = min(range(len(gpus)), key=lambda i: gpus[i]["idle_pct"])
        row_groups = _gpu_row_groups(
            [-gpu["idle_pct"] for gpu in gpus],
            "The {} least idle GPUs", "The {} most idle GPUs")
        shown = [index for _title, rows_ in row_groups for index in rows_]
        titles = {rows_[0]: title for title, rows_ in row_groups}
        body = []
        for index in shown:
            gpu = gpus[index]
            body.append(_gpu_group_row(titles.get(index), 2 + len(groups)))
            split = gpu["idle_split"] or {}
            segments = "".join(
                "<div style='background:{0};height:10px;width:{1:.2f}%'>"
                "</div>".format(colours[group], split.get(group, 0.0))
                for group, _name in groups)
            if not segments:
                segments = ("<div style='background:#7b8794;height:10px;"
                            "width:{0:.2f}%'></div>".format(gpu["idle_pct"]))
            body.append(
                "<tr{row}><td style='text-align:left'><code>{device}</code>"
                "{mark}</td><td style='text-align:left;white-space:nowrap'>"
                "<div aria-hidden='true' style='background:#ffffff;"
                "border:1px solid #9aa5b1;width:160px;"
                "display:inline-flex;vertical-align:middle;"
                "margin-right:8px'>{segments}</div>{idle:.2f}%</td>{cells}"
                "</tr>".format(
                    row=" style='font-weight:600'" if index == least else "",
                    device=html.escape(str(gpu["device"])),
                    mark=" least idle" if index == least else "",
                    segments=segments, idle=gpu["idle_pct"],
                    cells="".join(
                        "<td>{0:.2f}%</td>".format(split[group])
                        if group in split else "<td>\u2013</td>"
                        for group, _name in groups)))
        more = len(gpus) - len(shown)
        if more > 0:
            body.append("<tr><td colspan='{}' style='text-align:left'>All "
                        "the GPUs are in <code>gpu_distribution.csv</code>"
                        "</td></tr>".format(2 + len(groups)))
        blocks.append(
            "<p class='cm-plot-title' style='font-weight:600;margin:12px 0 "
            "4px 0'>{label}: {count} GPUs</p>"
            "<div class='metric-table-card gpu-assessment-card' "
            "data-export-name='complementary-gpu-idle-each'>"
            "<div class='efficiency-table-wrapper'>"
            "<table class='metric-table device-hwc-indicators "
            "gpu-assessment-indicators cm-call-table'><thead><tr>"
            "<th class='metric-column-header'>GPU</th>"
            "<th>GPU idle time{by}</th>"
            "{heads}</tr></thead><tbody>{body}</tbody></table></div></div>"
            .format(label=html.escape(label), count=len(gpus),
                    by=", by Host activity" if groups else "",
                    heads="".join("<th>" + name + "</th>"
                                  for _group, name in groups),
                    body="".join(body)))
    if not blocks:
        return ""
    return (
        "<p class='trace-header-note'>In % of the execution "
        "time. The coloured part of each bar is the time the GPU is idle "
        "(the value beside it), and each colour is what the Host does "
        "meanwhile. The empty part is the time the "
        "GPU works. Device Orchestration "
        "Efficiency is 100% minus the idle time of the least idle GPU. A GPU "
        "that is idle longer than that one also has less computation or "
        "communication: see Device Load Balance.</p>{}".format("".join(blocks)))


# The magenta of Communication Eff. in the Device time model
# (DEVICE_MODEL_FACTORS).
GPU_TIME_COMM_COLOUR = "#ff4fc4"


def _gpu_comm_series(gpus):
    """Communication of each GPU outside compute kernels (D), split by the
    operations of gpuassessment.COMM_SPLIT_PARTS when every GPU with D has
    the split: [(legend name, [s per GPU], hover text, texture)], only the
    parts with time; one series with the whole D without the split."""
    if any(gpu["comm_s"] > 0.0 and not gpu.get("comm_split")
           for gpu in gpus):
        return [("Communication not overlapping with computation",
                 [gpu["comm_s"] for gpu in gpus], "communication", "")]
    series = []
    for part, name, shape in _comm_split_parts():
        values = [(gpu.get("comm_split") or {}).get(part, 0.0)
                  for gpu in gpus]
        if any(value > 0.0 for value in values):
            series.append(("Communication: " + name, values,
                           "communication (" + name + ")", shape))
    return series or [("Communication not overlapping with computation",
                       [gpu["comm_s"] for gpu in gpus], "communication", "")]


def _build_gpu_time_html(rows, trace_list, trace_labels):
    """Computation and non-overlapping communication of each GPU (stacked
    bars, one view per execution, the last one shown) and, per execution,
    the GPU with the maximum computation and the GPU with the maximum of
    both added: their ratio is the Device Communication Efficiency. rows:
    gpuassessment.create_gpu_time. Returns "" without them."""

    shown = [(trace, label) for trace, label in zip(trace_list, trace_labels)
             if rows.get(trace)]
    if not shown:
        return ""
    fig = go.Figure()
    buttons = []
    annotations_per_view = []
    view_traces = []
    body = []
    for view, (trace, label) in enumerate(shown):
        gpus = rows[trace]
        names = [str(gpu["device"]) for gpu in gpus]
        compute = [gpu["compute_s"] for gpu in gpus]
        both = [gpu["compute_s"] + gpu["comm_s"] for gpu in gpus]
        top_compute = max(range(len(gpus)), key=lambda index: compute[index])
        top_both = max(range(len(gpus)), key=lambda index: both[index])
        visible = view == len(shown) - 1
        many = _many_gpus(gpus)
        first = len(fig.data)
        comm_series = _gpu_comm_series(gpus)
        if many:
            order = _gpu_order(both)
            position = list(range(1, len(order) + 1))
            at_compute = order.index(top_compute)
            for name, values, colour, fill, text, shape in [
                    ("Useful computation", compute, GPU_BAR_COLOUR,
                     "rgba(127,179,224,0.6)", "of computation", "")] + [
                    (name, values, GPU_TIME_COMM_COLOUR,
                     "rgba(255,79,196,0.6)", "of " + text, shape)
                    for name, values, text, shape in comm_series]:
                fig.add_trace(go.Scatter(
                    x=position, y=[values[index] for index in order],
                    name=name, visible=visible, mode="lines",
                    stackgroup="gpus{}".format(view), fillcolor=fill,
                    fillpattern=dict(shape=shape, fgcolor="#ffffff",
                                     size=7, solidity=0.4),
                    line=dict(color=colour, width=1),
                    customdata=[[names[index], both[index]]
                                for index in order],
                    hovertemplate=("<b>%{customdata[0]}</b> (GPU %{x} of "
                                   + str(len(order)) + ")<br>%{y:.4f} s "
                                   + text + "<br>%{customdata[1]:.4f} s with "
                                   "the computation and communication"
                                   "<extra></extra>")))
            annotations_per_view.append([dict(
                x=1, y=both[top_both], xanchor="left", yanchor="bottom",
                text="max. {0:.4g} s: {1}".format(
                    both[top_both], html.escape(names[top_both])),
                showarrow=False, font=dict(size=12))])
            if top_compute != top_both:
                annotations_per_view[-1].append(dict(
                    x=at_compute + 1, y=compute[top_compute],
                    text="max. computation {0:.4g} s".format(
                        compute[top_compute]),
                    showarrow=True, arrowhead=2,
                    ax=60, ay=45, xanchor="left", font=dict(size=12)))
        else:
            fig.add_trace(go.Bar(
                x=names, y=compute, name="Useful computation", visible=visible,
                marker=dict(color=[GPU_BAR_BUSIEST if index == top_compute
                                   else GPU_BAR_COLOUR
                                   for index in range(len(gpus))]),
                hovertemplate=("<b>%{x}</b><br>%{y:.4f} s of computation"
                               "<extra></extra>")))
            for name, values, text, shape in comm_series:
                fig.add_trace(go.Bar(
                    x=names, y=values, name=name, visible=visible,
                    marker=dict(color=GPU_TIME_COMM_COLOUR,
                                line=dict(color=["#1a1a1a" if index == top_both
                                                 else "#ffffff"
                                                 for index in range(len(gpus))],
                                          width=[2 if index == top_both else 0
                                                 for index in range(len(gpus))]),
                                pattern=dict(shape=shape, fgcolor="#ffffff",
                                             size=7, solidity=0.4)),
                    customdata=both,
                    hovertemplate=("<b>%{x}</b><br>%{y:.4f} s of " + text
                                   + "<br>%{customdata:.4f} s with the "
                                   "computation and communication"
                                   "<extra></extra>")))
            annotations_per_view.append([dict(
                x=names[top_both], y=both[top_both],
                text="max. {0:.4g} s".format(both[top_both]),
                showarrow=False, yanchor="bottom", font=dict(size=12)), dict(
                x=names[top_compute], y=compute[top_compute],
                text="max.", showarrow=False, yanchor="top",
                font=dict(size=12, color="#ffffff"))])
        view_traces.append((first, len(fig.data)))
        body.append(
            "<tr><td style='text-align:left'>{label}</td>"
            "<td>{c:.4f}\u00a0s</td><td><code>{cg}</code></td>"
            "<td>{b:.4f}\u00a0s</td><td><code>{bg}</code></td>"
            "<td>{e}</td></tr>".format(
                label=html.escape(label), c=compute[top_compute],
                cg=html.escape(names[top_compute]), b=both[top_both],
                bg=html.escape(names[top_both]),
                e="{0:.2f}%".format(100.0 * compute[top_compute]
                                    / both[top_both])
                if both[top_both] > 0 else "\u2013"))
    axis_settings = [dict(axes, **domain) for axes, domain in zip(
        _gpu_axis_settings(
            rows, shown, "GPUs, from the most to the least computation + "
            "communication", ["xaxis"]),
        _gpu_domain_settings(rows, shown))]
    for view, (trace, label) in enumerate(shown):
        visible = [view_traces[view][0] <= index < view_traces[view][1]
                   for index in range(len(fig.data))]
        buttons.append(dict(
            label=label, method="update",
            args=[{"visible": visible},
                  dict(axis_settings[view],
                       annotations=annotations_per_view[view])]))
    fig.update_layout(
        height=_gpu_plot_height(rows, shown, base=290), autosize=True,
        barmode="stack", bargap=0.25,
        margin=dict(l=20, r=20, t=90 if len(shown) > 1 else 50, b=20),
        annotations=annotations_per_view[-1],
        paper_bgcolor="white", plot_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.0,
                    xanchor="left", x=0.0, traceorder="normal"),
        updatemenus=[dict(type="buttons", direction="right",
                          active=len(shown) - 1, buttons=buttons,
                          x=0.0, xanchor="left", y=1.14, yanchor="bottom",
                          showactive=True)] if len(shown) > 1 else [],
    )
    fig.update_xaxes(**_gpu_name_axis(rows, shown))
    _apply_axis_settings(fig, axis_settings[-1])
    fig.update_yaxes(title_text="s", showgrid=True, gridcolor="#e3e8ee",
                     zeroline=False, rangemode="tozero", automargin=True)
    table = (
        "<div class='metric-table-card gpu-assessment-card' "
        "data-export-name='complementary-gpu-time'>"
        "<div class='efficiency-table-wrapper'>"
        "<table class='metric-table device-hwc-indicators "
        "gpu-assessment-indicators cm-call-table'><thead><tr>"
        "<th class='metric-column-header'>Execution</th>"
        "<th>Maximum computation</th><th>GPU</th>"
        "<th>Maximum computation + communication</th><th>GPU</th>"
        "<th>Ratio = Device Communication Efficiency</th></tr></thead>"
        "<tbody>" + "".join(body) + "</tbody></table></div></div>")
    # With one GPU per execution there is no plot: the table gives the
    # values. With more GPUs, the plot marks both maxima (hover for values).
    if not any(len(rows[trace]) > 1 for trace, _label in shown):
        return table
    note = ("<strong>Dark blue</strong>: the GPU "
            "with the maximum computation. <strong>Black border</strong>: the "
            "GPU with the maximum computation + communication. The factor is "
            "the first maximum divided by the second one. Hover a GPU to see its "
            "values.")
    if all(_many_gpus(rows[trace]) for trace, _label in shown):
        note = ("The GPUs are sorted from the most to the least computation + "
                "communication. The factor is the maximum computation divided "
                "by the maximum of both added.")
    elif any(_many_gpus(rows[trace]) for trace, _label in shown):
        note += (" With more than {} GPUs, they are sorted from the most to "
                 "the least computation + communication, and both maxima are "
                 "marked with text.".format(MANY_GPUS))
    return ("<p class='trace-header-note'>" + note + "</p>"
            "<div class='cm-gpu-plot' role='img' aria-label='Computation and "
            "communication of each GPU, with both maxima marked'>"
            + _io_plot_html(fig) + "</div>")


# Device time model (POP Tools Metrics, Figures 16-19): the first figure of
# the Device factor sections of the Complementary Metrics. The execution time
# of each GPU split by factor: useful K_g, Load Balance (max K - K_g),
# Communication (max(K + D) - max K) and Orchestration (E - max(K + D)); the
# measured K, D and I are in the hover (the bars of the measured time take
# too much space with many GPUs). The factor of the section in full colour,
# the others without it. Colours of the POP document.
DEVICE_MODEL_FACTORS = [
    # (focus key, name, colour)
    (None, "Useful", "#5b9bd5"),
    # The parts of the factors are lost time: named "... loss", so that a
    # longer part reads as a lower efficiency (meeting, 2026-12-22).
    ("load_balance", "Load Balance loss", "#ed7d31"),
    ("comm", "Communication loss", "#ff4fc4"),
    ("orchestration", "Orchestration loss", "#4caf50"),
]
# The parts of the factor of the section in their colour; the other parts
# in a solid light colour ("light": the colour mixed with white) or grey
# ("grey"). Solid colours, not transparency: the legend shows the same
# colour as the bars.
MODEL_CONTEXT_STYLE = "light"
MODEL_CONTEXT_WHITE = 0.65


def _model_colour(colour, focus):
    """Colour of a part of a time model: its colour for the factor of the
    section, a solid light or grey colour for the others."""
    if focus:
        return colour
    red, green, blue = (int(colour[index:index + 2], 16)
                        for index in (1, 3, 5))
    if MODEL_CONTEXT_STYLE == "grey":
        level = 0.299 * red + 0.587 * green + 0.114 * blue
        red = green = blue = level
    mixed = [round(value + (255 - value) * MODEL_CONTEXT_WHITE)
             for value in (red, green, blue)]
    return "#{0:02x}{1:02x}{2:02x}".format(*mixed)

# With more GPUs, only some of them (the busiest, the least idle, the median
# and the least busy); all are in gpu_distribution.csv.
DEVICE_MODEL_MAX_GPUS = 16


def _device_model_values(gpus):
    """Times (s) of the device model of one execution, from the rows of
    gpuassessment.create_gpu_time: {"runtime", "max_k", "max_kd", "least_idle"
    (index of the GPU with max(K + D)), "gpus": [(K, D, I, load balance,
    communication, orchestration)]}; None without execution time. E is the
    execution time (runtime of the trace, hybridmetrics: E = max(K + D + I))."""
    runtime = next((gpu["runtime_s"] for gpu in gpus if gpu.get("runtime_s")),
                   None) or max(
        (gpu["compute_s"] + gpu["comm_s"] + gpu["idle_s"] for gpu in gpus),
        default=0.0)
    if not runtime:
        return None
    both = [gpu["compute_s"] + gpu["comm_s"] for gpu in gpus]
    max_k = max(gpu["compute_s"] for gpu in gpus)
    least_idle = max(range(len(gpus)), key=lambda index: both[index])
    max_kd = both[least_idle]
    return {"runtime": runtime, "max_k": max_k, "max_kd": max_kd,
            "least_idle": least_idle,
            "gpus": [(gpu["compute_s"], gpu["comm_s"],
                      max(0.0, runtime - both[index]),
                      max_k - gpu["compute_s"], max_kd - max_k,
                      max(0.0, runtime - max_kd))
                     for index, gpu in enumerate(gpus)]}


def _device_model_shown_gpus(gpus, values):
    """Positions of the GPUs drawn, top to bottom, and their labels."""
    names = [str(gpu["device"]) for gpu in gpus]
    if len(gpus) <= DEVICE_MODEL_MAX_GPUS:
        return list(range(len(gpus))), names
    k = [row[0] for row in values["gpus"]]
    order = _gpu_order(k)
    picks = [("max. K", order[0]), ("max. K + D", values["least_idle"]),
             ("median K", order[(len(order) - 1) // 2]),
             ("min. K", order[-1])]
    shown, labels = [], []
    for title, index in picks:
        if index in shown:
            labels[shown.index(index)] += ", " + title
            continue
        shown.append(index)
        labels.append(names[index] + " (" + title)
    return shown, [label + ")" for label in labels]


def _device_model_zoom_menu(zooms, y, arrows=6):
    """Buttons of the x axis: the whole execution or only the Orchestration
    part (from the smallest max(K + D) to the longest E of the executions),
    where the split of a short Orchestration part can be seen."""
    low = min(start for start, _end in zooms)
    high = max(end for _start, end in zooms)
    low = max(0.0, low - 0.03 * (high - low))
    return dict(type="buttons", direction="right", active=0,
                showactive=True, x=1.0, xanchor="right", y=y,
                yanchor="bottom", buttons=[
                    dict(label="Whole execution", method="relayout",
                         args=[dict({"xaxis.autorange": True}, **{
                             "annotations[{}].visible".format(index): True
                             for index in range(arrows)})]),
                    # The arrows of max K, max(K + D) and E start at 0:
                    # hidden in the zoom.
                    dict(label="Zoom: Orchestration part", method="relayout",
                         args=[dict({"xaxis.range": [low, high]}, **{
                             "annotations[{}].visible".format(index): False
                             for index in range(arrows)})])])


# Key above the time models: the loss of the factor of the section and the
# factor, with its formula (a longer part is a lower efficiency; the factor
# is a ratio of maxima, not always 100% minus the part).
def _model_key_html(colour, loss, factor, value, formula):
    """Text of the key of a time model: "■ loss → factor = value (=
    formula)", in plain text for a Plotly annotation."""
    return ("<span style='color:" + colour + "'>\u25a0</span> " + loss
            + " \u2192 <b>" + factor + " = "
            + ("{0:.1f}%".format(value) if value is not None else "\u2013")
            + "</b> (= " + formula + ")")


def _device_model_key(focus, values):
    """Key of the Device time model of one execution for the factor of the
    section, from the times of _device_model_values."""
    runtime, max_k, max_kd = (values["runtime"], values["max_k"],
                              values["max_kd"])
    colour = dict((key, colour) for key, _n, colour
                  in DEVICE_MODEL_FACTORS)[focus]
    if focus == "load_balance":
        k = [row[0] for row in values["gpus"]]
        mean_k = sum(k) / len(k)
        return _model_key_html(
            colour, "Load Balance loss = {0:.2f}% of E (max K \u2212 mean "
            "K)".format(100.0 * (max_k - mean_k) / runtime),
            "Device Load Balance",
            100.0 * mean_k / max_k if max_k else None, "mean K / max K")
    if focus == "comm":
        return _model_key_html(
            colour, "Communication loss = {0:.2f}% of E".format(
                100.0 * (max_kd - max_k) / runtime),
            "Device Communication Efficiency",
            100.0 * max_k / max_kd if max_kd else None,
            "max K / max (K + D)")
    return _model_key_html(
        colour, "Orchestration loss = {0:.2f}% of E".format(
            100.0 * (runtime - max_kd) / runtime),
        "Device Orchestration Efficiency", 100.0 * max_kd / runtime,
        "max (K + D) / E, the arrow max (K + D)")


def _build_device_model_html(rows, trace_list, trace_labels, focus,
                             host=False):
    """Device time model of each execution (one view per execution, the last
    one shown), with the part of focus ("load_balance", "comm" or
    "orchestration") in full colour. Only Device times (K, D, E): what the
    Host does during the idle time is in the Host activity plot. With
    "orchestration", its part split into the time with the GPU not created
    (Extrae: all its streams in the Not created state) and idle. With host,
    the Orchestration part of each GPU split instead by the activity of the
    Host thread of its process, in the shares of the whole idle time of the
    GPU (ORCHESTRATION_HOST_PARTS). rows: gpuassessment.create_gpu_time.
    Returns "" without them."""

    shown = [(trace, label) for trace, label in zip(trace_list, trace_labels)
             if rows.get(trace) and _device_model_values(rows[trace])
             and (not host or all(gpu.get("idle_split") is not None
                                  for gpu in rows[trace]))]
    if not shown:
        return ""
    fig = go.Figure()
    views = []
    zooms = []
    largest = 1
    for view, (trace, label) in enumerate(shown):
        gpus = rows[trace]
        values = _device_model_values(gpus)
        picks, names = _device_model_shown_gpus(gpus, values)
        largest = max(largest, len(picks))
        visible = view == len(shown) - 1
        runtime = values["runtime"]
        first = len(fig.data)
        # Every execution has its legend: the traces of the hidden
        # executions are not in it (visible False).
        legend = True

        def pct(seconds):
            return 100.0 * seconds / runtime

        # Factors: useful, Load Balance, Communication, Orchestration, in %
        # of E (the axis). The seconds of the part and the measured time of
        # the GPU (K, D, I) are in the hover of every part: customdata =
        # [seconds, unused, K, D, I].
        measured = ("<br><i>Measured: K %{customdata[2]:.4f} s, "
                    "D %{customdata[3]:.4f} s, I %{customdata[4]:.4f} s</i>")

        def custom(xs):
            return [[x, 0.0] + list(values["gpus"][index][:3])
                    for x, index in zip(xs, picks)]
        # Orchestration part = idle time of the least idle GPU: the time with
        # that GPU not created and the rest (idle).
        # orch_parts: (name, texture, share of the part in each GPU drawn).
        orch_parts = None
        least = gpus[values["least_idle"]]
        if host:
            # Shares of each Host activity in the idle time of each GPU.
            totals = [sum(gpus[index]["idle_split"].values())
                      for index in picks]
            orch_parts = [
                (part_name, shape,
                 [gpus[index]["idle_split"].get(group, 0.0) / total
                  if total else 0.0 for index, total in zip(picks, totals)])
                for group, part_name, shape in ORCHESTRATION_HOST_PARTS]
        elif focus == "orchestration" and least.get("not_created_s"):
            orch = values["gpus"][values["least_idle"]][5]
            created = min(orch, least["not_created_s"])
            if orch > 0.0 and created > 0.0:
                orch_parts = [
                    ("Orchestration loss: idle", "",
                     [(orch - created) / orch] * len(picks)),
                    ("Orchestration loss: not created", ".",
                     [created / orch] * len(picks))]
        # Communication part = max(K + D) - max K, set by the GPU with
        # max(K + D): split in the shares of the operations in its D.
        comm_parts = None
        if focus == "comm" and least.get("comm_split") and least["comm_s"]:
            comm_parts = [
                ("Communication loss: " + part_name, shape,
                 [least["comm_split"].get(part, 0.0) / least["comm_s"]]
                 * len(picks))
                for part, part_name, shape in _comm_split_parts()]
        split_parts = {"orchestration": (orch_parts, "Orchestration loss"),
                       "comm": (comm_parts, "Communication loss")}
        for key, name, colour in DEVICE_MODEL_FACTORS:
            # Position in values["gpus"]: K, D, I, Load Balance,
            # Communication, Orchestration.
            column = {None: 0, "load_balance": 3, "comm": 4,
                      "orchestration": 5}[key]
            in_focus = key == focus
            xs = [values["gpus"][index][column] for index in picks]
            parts, whole = split_parts.get(key, (None, ""))
            if parts:
                for part_name, shape, shares in parts:
                    if not any(share > 0.0 for share in shares):
                        continue
                    part_xs = [x * share for x, share in zip(xs, shares)]
                    fig.add_trace(go.Bar(
                        y=names, x=[pct(x) for x in part_xs],
                        orientation="h",
                        name=part_name,
                        showlegend=legend, visible=visible,
                        marker=dict(color=_model_colour(colour, in_focus),
                                    line=dict(color="#ffffff", width=1),
                                    pattern=dict(shape=shape,
                                                 fgcolor="#ffffff", size=7,
                                                 solidity=0.4)),
                        customdata=[[x, 100.0 * share]
                                    + list(values["gpus"][index][:3])
                                    for x, share, index in zip(
                                        part_xs, shares, picks)],
                        hovertemplate=(
                            "<b>%{y}</b><br>" + part_name + ": %{x:.2f}% of "
                            "E (%{customdata[0]:.4f} s, %{customdata[1]:.1f}% "
                            "of the " + whole + ")" + measured
                            + "<extra></extra>")))
                continue
            fig.add_trace(go.Bar(
                y=names, x=[pct(x) for x in xs], orientation="h",
                name=name,
                showlegend=legend, visible=visible,
                marker=dict(color=_model_colour(colour, in_focus),
                            line=dict(color="#ffffff", width=1)),
                customdata=custom(xs),
                hovertemplate=("<b>%{y}</b><br>" + name + ": %{x:.2f}% of E "
                               "(%{customdata[0]:.4f} s)" + measured
                               + "<extra></extra>")))
        # Arrows of max K, max(K + D) and E under the axis: y in pixels
        # below it, set in paper units once the height is known.
        arrow = dict(xref="x", axref="x", showarrow=True, arrowhead=2,
                     arrowside="end+start", arrowwidth=1.5, text="")
        annotations = [
            dict(arrow, x=100.0, ax=0, yref="paper", ayref="pixel",
                 y=-104, ay=0, arrowcolor="#1a1a1a"),
            dict(x=50.0, xref="x", y=-104, yref="paper",
                 yanchor="top", showarrow=False, font=dict(size=12),
                 text="E = 100% ({0:.4g} s)".format(runtime)),
            dict(arrow, x=pct(values["max_k"]), ax=0, yref="paper",
                 ayref="pixel", y=-40, ay=0, arrowcolor="#2e75b6"),
            dict(x=pct(values["max_k"]) / 2, xref="x", y=-40, yref="paper",
                 yanchor="top", showarrow=False, font=dict(size=12),
                 text="max K = {0:.1f}% ({1:.4g} s)".format(
                     pct(values["max_k"]), values["max_k"])),
            dict(arrow, x=pct(values["max_kd"]), ax=0, yref="paper",
                 ayref="pixel", y=-72, ay=0, arrowcolor="#c2188f"),
            dict(x=pct(values["max_kd"]) / 2, xref="x", y=-72, yref="paper",
                 yanchor="top", showarrow=False, font=dict(size=12),
                 text="max (K + D) = {0:.1f}% ({1:.4g} s)".format(
                     pct(values["max_kd"]), values["max_kd"])),
        ]
        # The key above the plot (after the arrows: the zoom hides only the
        # arrows); its y is set once the height is known.
        annotations.append(dict(
            x=0.0, xref="paper", y=0.0, yref="paper", xanchor="left",
            yanchor="bottom", showarrow=False, font=dict(size=13),
            align="left", text=_device_model_key(focus, values),
            name="model-key"))
        views.append((first, len(fig.data), annotations, names))
        zooms.append((pct(values["max_kd"]), 100.0))
    titles = []
    # The legend above the plot: four entries per line, room for the
    # execution with the most entries.
    entries = max(sum(1 for index in range(first, last)
                      if fig.data[index].showlegend is not False)
                  for first, last, _a, _n in views)
    legend_lines = (entries + 3) // 4
    buttons_space = 40 if len(shown) > 1 or host else 0
    top = 30 + 32 * legend_lines + buttons_space + 34
    bottom = 140
    height = top + bottom + 60 + 30 * largest
    plot_height = float(height - top - bottom)
    for _first, _last, annotations, _names in views:
        for annotation in annotations:
            if annotation.get("name") == "model-key":
                # Above the legend and the buttons.
                annotation["y"] = 1.0 + (12.0 + 32 * legend_lines
                                         + buttons_space) / plot_height
            elif annotation.get("yref") == "paper":
                annotation["y"] = annotation["y"] / plot_height
    buttons = []
    for view, (first, last, annotations, _names) in enumerate(views):
        buttons.append(dict(
            label=shown[view][1], method="update",
            args=[{"visible": [first <= index < last
                               for index in range(len(fig.data))]},
                  {"annotations": titles + annotations}]))
    fig.update_layout(
        height=height, autosize=True, barmode="stack", bargap=0.3,
        margin=dict(l=20, r=20, t=top, b=bottom),
        annotations=titles + views[-1][2],
        paper_bgcolor="white", plot_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0.0,
                    xanchor="left", traceorder="normal"),
        updatemenus=([dict(type="buttons", direction="right",
                           active=len(shown) - 1, buttons=buttons,
                           x=0.0, xanchor="left",
                           y=1.0 + (12.0 + 32 * legend_lines)
                           / (height - top - bottom),
                           yanchor="bottom", showactive=True)]
                     if len(shown) > 1 else [])
        + ([_device_model_zoom_menu(zooms, 1.0 + (
            12.0 + 32 * legend_lines) / (height - top - bottom))]
           if host else []),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#e3e8ee", zeroline=False,
                     rangemode="tozero")
    # No axis title: the arrows of E, max K and max (K + D) are under the
    # axis; E = 100%.
    fig.update_xaxes(ticksuffix="%")
    fig.update_yaxes(autorange="reversed", automargin=True,
                     tickfont=dict(family="monospace", size=12))
    parts = {
        "load_balance": "<strong>Load Balance loss</strong> (orange): "
                        "max&nbsp;K &minus; K<sub>g</sub>. Device Load "
                        "Balance = mean&nbsp;K / max&nbsp;K",
        "comm": "<strong>Communication loss</strong> (magenta): "
                "max&nbsp;(K&nbsp;+&nbsp;D) &minus; max&nbsp;K, the same in "
                "every GPU. Device Communication Efficiency = max&nbsp;K / "
                "max&nbsp;(K&nbsp;+&nbsp;D)",
        "orchestration": "<strong>Orchestration loss</strong> (green): "
                         "E &minus; max&nbsp;(K&nbsp;+&nbsp;D): GPU idle "
                         "time, the idle time of the GPU with the least idle "
                         "time, the same in every GPU. Device Orchestration "
                         "Efficiency = max&nbsp;(K&nbsp;+&nbsp;D) / E",
    }
    note = (
        "Each bar is the execution time E of a GPU (100%) split by factor: "
        "its useful computation K (at least one compute kernel, blue) and "
        "the time lost by each factor, in % of E. <strong>The coloured parts "
        "are lost time: the longer the part, the lower the efficiency of its "
        "factor</strong> (the key above the plot gives the factor). "
        + parts[focus] + "; the other parts are in light colours. Hover a bar "
        "to see its time in seconds and the measured time of the GPU: K, "
        "data movement D (communication not overlapping with computation) "
        "and idle time I.")
    if any(len(rows[trace]) > DEVICE_MODEL_MAX_GPUS for trace, _l in shown):
        note += (" With more than {} GPUs, only the busiest GPU, the least "
                 "idle one, the median and the least busy are drawn; all "
                 "the GPUs are in <code>gpu_distribution.csv</code>.".format(
                     DEVICE_MODEL_MAX_GPUS))
    if focus == "comm" and any(
            rows[trace][_device_model_values(rows[trace])["least_idle"]]
            .get("comm_split") for trace, _l in shown):
        note += (" The Communication loss is split by the operations that "
                 "make it, one texture per operation, in the shares of the "
                 "communication not overlapping with computation (D) of the "
                 "GPU with max&nbsp;(K&nbsp;+&nbsp;D); time shared by "
                 "several operations goes to the first one of the legend.")
    if host:
        note = (
            "The same bars as in the Device time model above. The "
            "Orchestration loss of each GPU (green, E &minus; "
            "max&nbsp;(K&nbsp;+&nbsp;D), the same length in every GPU) is "
            "split by what the Host thread of its process does while the "
            "GPU is idle, one texture per activity; the other parts are in "
            "light colours. "
            "For the least idle GPU the Orchestration part is its "
            "whole idle time, so the split is measured. The other GPUs are "
            "idle longer and the trace does not tell which idle intervals "
            "make the Orchestration part: their split has the shares of the "
            "Host activities in their whole idle time (in the tooltip and in "
            "Idle time of each GPU, in Other Views). It is what happens at "
            "the same time, not necessarily the cause.")
    elif focus == "orchestration":
        if any(gpu.get("not_created_s") for trace, _l in shown
               for gpu in rows[trace]):
            note += (" The Orchestration part is split into the time with "
                     "the GPU not created (none of its streams exists yet, "
                     "or anymore, usually at the start of a full trace) and "
                     "idle.")
        note += (" What the Host does during the idle time is in the next "
                 "block, Host activity during the Orchestration time.")
    return ("<p class='trace-header-note'>" + note + "</p>"
            "<div class='cm-gpu-plot cm-time-model' role='img' "
            "aria-label='Device time model: the time of each GPU split by factor'>"
            + _io_plot_html(fig) + "</div>")


# Parts of the Communication loss (operations outside compute kernels,
# gpuassessment.COMM_SPLIT_PARTS), one texture per part, all in the magenta
# of the factor.
COMM_SPLIT_TEXTURES = {
    "nccl": "", "comm_kernel": "/", "d2d": "x", "h2d": "\\", "d2h": "-",
    "memset": "|", "memory": ".", "other": "+"}


def _comm_split_parts():
    """(part, name, texture) of the Communication loss split, in the order
    of gpuassessment.COMM_SPLIT_PARTS."""
    return [(part, name, COMM_SPLIT_TEXTURES.get(part, ""))
            for part, name in gpuassessment.COMM_SPLIT_PARTS.items()]


# Host activity during the Orchestration time (Device Orchestration
# Efficiency, after the Device time model): the Orchestration part of each GPU
# split by what the Host thread of its process does while the GPU is idle, one
# texture per activity (gpuidle groups).
ORCHESTRATION_HOST_PARTS = [
    # (gpuidle group, name, texture)
    ("outside", "Host: other work", ""),
    ("mpi", "Host: MPI", "/"),
    ("launch", "Host: launching", "\\"),
    ("sync", "Host: synchronization", "x"),
    ("memory", "Host: memory calls", "-"),
    ("graph", "Host: graph calls", "|"),
    ("other", "Host: other GPU calls", "."),
]


def _build_orchestration_host_html(rows, trace_list, trace_labels):
    """Device time model with the Orchestration part of each GPU split by the
    activity of the Host thread of its process (Device Orchestration
    Efficiency, after the Device time model). Returns "" without the Host
    activity."""
    return _build_device_model_html(rows, trace_list, trace_labels,
                                    "orchestration", host=True)


def _call_profile_note_html(trace_list, trace_labels, printable=False,
                            paraver_views=None, extrae=False):
    """Note under the GPU call profile: where all the calls are (MPI
    included), and, in nsys2prv traces, the Paraver view of the calls with a
    button that copies the command of each execution (interactive report).
    paraver_views = {trace: (prv, cfg)}."""

    note = ("All the calls, MPI included, with their share of the whole Host "
            "time, the number of calls and the mean duration, are in "
            "<code>host_cuda_call_breakdown.csv</code>.")
    if not extrae:
        note += (
            " To see when they happen, open the trace in Paraver with its "
            "view <code>cfgs-report/&lt;trace&gt;.cuda_calls_by_name.cfg"
            "</code> (Host threads, one colour per call, with the event "
            "codes of the trace). At full zoom, a pixel of the timeline "
            "covers milliseconds and takes the colour of any call inside "
            "it, so frequent short calls fill the timeline even when most "
            "of the time is outside CUDA calls: zoom in to see the gaps, and "
            "read the time in the table of the same view.")
    buttons = []
    for trace, label in zip(trace_list, trace_labels):
        view = (paraver_views or {}).get(trace)
        if printable or not view:
            continue
        command = 'wxparaver "{}" "{}"'.format(*view)
        buttons.append(
            "<button class='copy-btn' onclick=\"copyCommand('{}')\">"
            "Copy Paraver command: {}</button>".format(
                html.escape(command, quote=True), html.escape(label)))
    if buttons:
        note += ("<span class='cm-paraver-buttons'>" + " ".join(buttons)
                 + "</span>")
    return "<p class='trace-header-note'>{}</p>".format(note)


# Device communication bar: one colour per operation, in the order of the
# breakdown (the same operation keeps its colour in every execution); the
# categorical colours of the Host Time Decomposition bar, then grey for the
# operations that are not shown one by one.
# Each colour once: two parts of the Host Time bar can share theirs.
DEVICE_COMM_BAR_COLOURS = list(OrderedDict(
    (colour, text_colour) for _name, colour, text_colour
    in HOST_CALLS_BAR.values()).items())
DEVICE_COMM_BAR_OTHER = ("Other operations", "#8a96a3", "#ffffff")
# Smallest share (% of the GPU time, in some execution) with its own segment.
DEVICE_COMM_BAR_MIN = 1.0
# Communication at the same time as compute kernels: one hatched segment.
DEVICE_COMM_BAR_OVERLAP = ("Overlaps with compute kernels", "#e3e8ee",
                           "#8a96a3")


def _device_comm_largest(row):
    """Largest share of an operation (outside + overlap, % of the GPU time)
    over the executions."""
    return max(entry["outside_pct"] + entry["overlap_pct"]
               for entry in row["traces"].values())


def _build_device_comm_bar_html(breakdown, trace_list, trace_labels):
    """Stacked horizontal bar of the Device communication: one bar per
    execution, one segment per operation with its time outside compute
    kernels (% of the GPU time; hover: overlap, calls per GPU x mean
    duration) and a last hatched segment with the time of all of them that
    overlaps with compute kernels. The operations with the largest share
    (at least DEVICE_COMM_BAR_MIN) get their own colour, the others are
    added in one grey segment. Returns "" without operations."""

    if not breakdown:
        return ""
    # The operations with the largest share, whatever their type, get their
    # own colour if they reach DEVICE_COMM_BAR_MIN in some execution.
    ranked = sorted(breakdown, key=lambda row: -_device_comm_largest(row))
    shown = [row for row in ranked[:len(DEVICE_COMM_BAR_COLOURS)]
             if _device_comm_largest(row) >= DEVICE_COMM_BAR_MIN]
    others = [row for row in ranked if row not in shown]
    # Nothing to see in the bar: the table has the values.
    if not shown:
        return ""

    fig = go.Figure()
    totals = [0.0] * len(trace_list)

    def add(name, colour, text_colour, entries, pattern=None):
        shares = [e["outside_pct"] if e else 0.0 for e in entries]
        if not any(shares):
            return
        for i, share in enumerate(shares):
            totals[i] += share
        hover = []
        for e in entries:
            if not e:
                hover.append("no operation")
            elif e.get("calls_per_gpu") is not None and e.get("mean_us") is not None:
                hover.append(
                    "{0:.2f}% more overlaps with compute kernels<br>"
                    "{1:,.1f} calls per GPU \u00d7 {2:,.1f} \u00b5s".format(
                        e["overlap_pct"], e["calls_per_gpu"], e["mean_us"]))
            else:
                hover.append("")
        fig.add_trace(go.Bar(
            y=list(trace_labels), x=shares, orientation="h", name=name,
            marker=dict(color=colour, line=dict(color="#ffffff", width=2),
                        pattern=pattern),
            text=["{0:.1f}%".format(s) if s >= HOST_CALLS_BAR_LABEL_MIN else ""
                  for s in shares],
            textposition="inside", insidetextanchor="middle",
            textfont=dict(color=text_colour, size=13),
            customdata=hover,
            hovertemplate=("<b>" + html.escape(name) + "</b> %{y}<br>"
                           "%{x:.2f}% of the GPU time<br>%{customdata}"
                           "<extra></extra>"),
        ))

    for row, (colour, text_colour) in zip(shown, DEVICE_COMM_BAR_COLOURS):
        add(row["operation"], colour, text_colour,
            [row["traces"].get(trace) for trace in trace_list])
    if others:
        merged = []
        for trace in trace_list:
            entries = [row["traces"][trace] for row in others
                       if trace in row["traces"]]
            merged.append({"outside_pct": sum(e["outside_pct"]
                                              for e in entries)}
                          if entries else None)
        name, colour, text_colour = DEVICE_COMM_BAR_OTHER
        add(name, colour, text_colour, merged)
    name, colour, hatch = DEVICE_COMM_BAR_OVERLAP
    add(name, colour, "#1a1a1a", [{"outside_pct": sum(
        row["traces"][trace]["overlap_pct"] for row in breakdown
        if trace in row["traces"])} for trace in trace_list],
        pattern=dict(shape="/", fgcolor=hatch, size=6, solidity=0.25))
    if not fig.data:
        return ""

    labels = list(trace_labels)
    height = 110 + 44 * len(labels) + 22 * (len(fig.data) // 4)
    fig.update_layout(
        height=height, autosize=True, barmode="stack", bargap=0.35,
        margin=dict(l=20, r=20, t=45 + 22 * (len(fig.data) // 4), b=35),
        legend=dict(orientation="h", yanchor="bottom",
                    y=1.0 + 25.0 / height, xanchor="left", x=0.0,
                    traceorder="normal"),
        uniformtext=dict(minsize=11, mode="hide"),
        paper_bgcolor="white", plot_bgcolor="white",
    )
    fig.update_xaxes(range=[0, max(100.0, max(totals))], ticksuffix="%",
                     showgrid=True, gridcolor="#e3e8ee", zeroline=False,
                     title_text="% of the GPU time (GPUs \u00d7 elapsed time)")
    fig.update_yaxes(autorange="reversed", automargin=True,
                     categoryorder="array", categoryarray=labels)
    return ("<div class='cm-host-bar' role='img' aria-label='Device "
            "communication operations per execution, in % of the GPU time "
            "(values in the table below)'>" + _io_plot_html(fig) + "</div>")


def _size_text(size):
    """Size in bytes as text: B, KB, MB or GB (powers of 1024)."""
    if size is None:
        return "\u2013"
    for unit, factor in (("GB", 1 << 30), ("MB", 1 << 20), ("KB", 1 << 10)):
        if size >= factor:
            return "{0:.3g}\u00a0{1}".format(size / factor, unit)
    return "{0:.0f}\u00a0B".format(size)


def _duration_text(value_us):
    """Duration in us as text, in us or ms."""
    if value_us is None:
        return "\u2013"
    if value_us >= 1000.0:
        return "{0:,.3g}\u00a0ms".format(value_us / 1000.0)
    return "{0:,.3g}\u00a0\u00b5s".format(value_us)


def _device_comm_table_html(rows, trace_list, trace_labels, export_name):
    """Table of Device communication operations (rows of
    gpuassessment.create_device_comm_breakdown), as the statistics of nsys:
    one row per operation and execution (the operation once, over its
    rows): calls per GPU and mean duration, with the ratio to the first
    execution below, median and maximum duration, the % of the GPU time
    outside and overlapping with compute kernels, and for the operations
    with a size, the total, median and maximum size. The median is read from
    a histogram (within about 9%). The column of the execution only with
    two or more executions."""

    several = len(trace_list) > 1
    sized = any(entry.get("sized") for row in rows
                for entry in row["traces"].values())
    head = ["<th class='metric-column-header'>Operation</th>"]
    if several:
        head.append("<th>Execution</th>")
    head += ["<th>Calls per GPU</th>", "<th>Mean</th>", "<th>Median</th>",
             "<th>Maximum</th>", "<th>Not overlapping</th>", "<th>Overlap</th>"]
    if sized:
        head += ["<th>Size, total</th>", "<th>Median size</th>",
                 "<th>Maximum size</th>"]

    def with_ratio(text, ratio):
        if ratio is None:
            return "<td>{}</td>".format(text)
        return ("<td>{}<span class='cm-cell-ratio'>{}</span></td>".format(
            text, html.escape(gpuassessment.format_ratio(ratio))))

    body = []
    for row in rows:
        shown = [(trace, label) for trace, label in zip(trace_list,
                                                       trace_labels)
                 if trace in row["traces"]]
        for position, (trace, label) in enumerate(shown):
            entry = row["traces"][trace]
            cells = []
            if position == 0:
                cells.append(
                    "<td style='text-align:left' rowspan='{}'><code>{}</code>"
                    "<span class='cm-cell-ratio'>{}</span></td>".format(
                        len(shown), html.escape(row["operation"]),
                        html.escape(gpuassessment.DEVICE_COMM_TYPES.get(
                            row["type"], row["type"]))))
            if several:
                cells.append("<td style='text-align:left'>{}</td>".format(
                    html.escape(label)))
            cells.append(with_ratio("{0:,.1f}".format(
                entry["calls_per_gpu"]), entry.get("calls_ratio")))
            cells.append(with_ratio(_duration_text(entry.get("mean_us")),
                                    entry.get("mean_ratio")))
            cells.append("<td>{}</td>".format(
                _duration_text(entry.get("median_us"))))
            cells.append("<td>{}</td>".format(
                _duration_text(entry.get("max_us"))))
            cells.append("<td><strong>{0:.2f}%</strong></td>".format(
                entry["outside_pct"]))
            cells.append("<td>{0:.2f}%</td>".format(entry["overlap_pct"]))
            if sized:
                if entry.get("sized"):
                    cells += ["<td>{}</td>".format(_size_text(entry[key]))
                              for key in ("bytes", "size_median",
                                          "size_max")]
                else:
                    cells.append("<td colspan='3'>\u2013</td>")
            body.append("<tr>" + "".join(cells) + "</tr>")
    return (
        "<div class='metric-table-card gpu-assessment-card' "
        "data-export-name='{name}'>"
        "<div class='efficiency-table-wrapper'>"
        "<table class='metric-table device-hwc-indicators "
        "gpu-assessment-indicators cm-call-table'>"
        "<thead><tr>{head}</tr></thead>"
        "<tbody>{body}</tbody></table></div></div>").format(
            name=html.escape(export_name, quote=True),
            head="".join(head), body="".join(body))


# Operations of the table of the Device communication when none reaches
# DEVICE_COMM_BAR_MIN: the largest ones.
DEVICE_COMM_TABLE_MIN_ROWS = 5


def _build_device_comm_html(breakdown, trace_list, trace_labels,
                            printable=False):
    """Device communication operations: the bar and the table of the
    operations with at least DEVICE_COMM_BAR_MIN % of the GPU time in some
    execution (when none reaches it, the DEVICE_COMM_TABLE_MIN_ROWS largest
    ones); the others are only in device_communication_breakdown.csv.
    Returns "" without operations."""

    if not breakdown:
        return ""
    ranked = sorted(breakdown, key=lambda row: -_device_comm_largest(row))
    main = [row for row in ranked
            if _device_comm_largest(row) >= DEVICE_COMM_BAR_MIN]
    if not main:
        main = ranked[:DEVICE_COMM_TABLE_MIN_ROWS]
    left_out = len(breakdown) - len(main)
    ratios = any(entry.get("calls_ratio") is not None
                 for row in breakdown for entry in row["traces"].values())
    note = (
        "<strong>Not overlapping</strong>: communication while the GPU runs "
        "no compute kernel, in % of the GPU time; only this part lowers "
        "Device Communication Efficiency. <strong>Overlap</strong>: communication at the same time "
        "as compute kernels. A median far from the mean, or a maximum far "
        "from the median, means operations of very different duration.{} "
        "{}".format(
            " Below the calls and the mean duration, the ratio to {}: more "
            "operations, or slower ones?".format(html.escape(trace_labels[0]))
            if ratios else "",
            "{} operation{} below {:g}% of the GPU time {} only in "
            "<code>device_communication_breakdown.csv</code>.".format(
                left_out, "" if left_out == 1 else "s", DEVICE_COMM_BAR_MIN,
                "is" if left_out == 1 else "are")
            if left_out else "All the values are in "
            "<code>device_communication_breakdown.csv</code>."))
    return ("<p class='trace-header-note'>" + note + "</p>"
            + _build_device_comm_bar_html(breakdown, trace_list, trace_labels)
            + _device_comm_table_html(main, trace_list, trace_labels,
                                      "complementary-device-comm"))


# Copies by size: the copies, their time and their bytes in each size range.
COPY_SIZE_SERIES = (("Copies", "#7fb3e0", 0), ("Time", "#f47230", 1),
                    ("Bytes", "#245887", 2))


def _build_copy_sizes_html(breakdown, trace_list, trace_labels):
    """Copies by size: for each memory operation with a size (copies of each
    direction, memset in nsys2prv traces), the % of its operations, of their
    time and of their bytes in each range of
    gpuassessment.COMM_SIZE_RANGES; one panel per operation, buttons per
    execution (the last one shown). Returns "" without sizes."""

    rows = [row for row in breakdown or []
            if any(entry.get("ranges") for entry in row["traces"].values())]
    shown = [(trace, label) for trace, label in zip(trace_list, trace_labels)
             if any((row["traces"].get(trace) or {}).get("ranges")
                    for row in rows)]
    if not rows or not shown:
        return ""
    ranges = list(gpuassessment.COMM_SIZE_RANGES.values())
    columns = min(2, len(rows))
    lines = (len(rows) + columns - 1) // columns
    fig = make_subplots(rows=lines, cols=columns,
                        subplot_titles=[row["operation"] for row in rows],
                        vertical_spacing=min(0.25, 0.6 / lines),
                        horizontal_spacing=0.08)
    per_view = len(rows) * len(COPY_SIZE_SERIES)
    for view, (trace, _label) in enumerate(shown):
        for index, row in enumerate(rows):
            parts = (row["traces"].get(trace) or {}).get("ranges") or [
                [0, 0.0, 0.0] for _range in ranges]
            totals = [sum(part[k] for part in parts) for k in range(3)]
            for name, colour, k in COPY_SIZE_SERIES:
                fig.add_trace(go.Bar(
                    x=ranges, visible=view == len(shown) - 1,
                    y=[100.0 * part[k] / totals[k] if totals[k] else 0.0
                       for part in parts],
                    name=name, legendgroup=name,
                    showlegend=index == 0 and view == len(shown) - 1,
                    marker=dict(color=colour,
                                line=dict(color="#ffffff", width=1)),
                    customdata=[["{0:,.0f}".format(part[0]),
                                 _duration_text(part[1]),
                                 _size_text(part[2])] for part in parts],
                    hovertemplate=(
                        "<b>%{x}</b><br>" + name + ": %{y:.1f}%<br>"
                        "%{customdata[0]} operations, %{customdata[1]}, "
                        "%{customdata[2]}<extra></extra>")),
                    row=index // columns + 1, col=index % columns + 1)
    buttons = []
    for view, (_trace, label) in enumerate(shown):
        visible = [position // per_view == view
                   for position in range(per_view * len(shown))]
        legend = [visible[position] and (position % per_view)
                  < len(COPY_SIZE_SERIES) for position in range(len(visible))]
        buttons.append(dict(label=label, method="update",
                            args=[{"visible": visible,
                                   "showlegend": legend}]))
    height = 120 + 280 * lines
    fig.update_layout(
        height=height, autosize=True, barmode="group", bargap=0.25,
        margin=dict(l=20, r=20, t=110 if len(shown) > 1 else 80, b=20),
        paper_bgcolor="white", plot_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom",
                    y=1.0 + 30.0 / height, xanchor="left", x=0.0),
        updatemenus=[dict(type="buttons", direction="right",
                          active=len(shown) - 1, buttons=buttons, x=0.0,
                          xanchor="left", y=1.0 + 65.0 / height,
                          yanchor="bottom", showactive=True)]
        if len(shown) > 1 else [],
    )
    fig.update_yaxes(range=[0, 100], ticksuffix="%", showgrid=True,
                     gridcolor="#e3e8ee", zeroline=False)
    fig.update_xaxes(tickangle=0, tickfont=dict(size=11))
    note = ("<p class='trace-header-note'>For each operation, the % of its "
            "copies, of their time and of their bytes in each range of "
            "size. Many small copies with a large share of the time and few "
            "bytes are dominated by the fixed cost of each copy: group them. "
            "The values are in <code>device_copy_sizes.csv</code>.</p>")
    return (note + "<div class='cm-copy-sizes' role='img' aria-label='"
            "Copies, time and bytes of each memory operation by range of "
            "size (values in device_copy_sizes.csv)'>"
            + _io_plot_html(fig) + "</div>")


def _kernel_duration_range_text(low, high):
    if low is None or high is None:
        return "Non-Avail"
    return "{0:,.1f}\u2013{1:,.1f}".format(low, high)


def _has_kernel_profile(metrics_result):
    """Whether the traces have the kernel profile (kernels by name with
    their launches and durations, per GPU, per stream): Extrae GPU traces
    and nsys2prv traces."""

    return bool(metrics_result.get("kernel_launch_config"))


def _is_extrae_complementary(metrics_result):
    """Whether the Complementary Metrics view is the one of Extrae GPU
    traces (transfers between the Host and the GPUs, Host time with MPI,
    GPU activity during Host MPI; no GPU counters): traces with the kernel
    profile that are not nsys2prv traces."""

    return (_has_kernel_profile(metrics_result)
            and not metrics_result.get("nsys2prv"))


HWC_WORK_NOTE = (
    "<p class='trace-header-note'><strong>Time at full use</strong>: the "
    "work of each resource, as the seconds it would take at 100% of its "
    "capacity, added over all the GPUs. Compare its growth with the kernel "
    "time: similar growth points to more work; when the kernel time grows "
    "more than all of them, the kernels use the GPU less.</p>")


def _slide_figure(section, body):
    """Mark the first plot of body as the one of the assessment slides for a
    section of COMPLEMENTARY_SECTIONS (assessment_pptx.js); its title and
    notes are read from body too. Without a plot, body is returned as is."""
    if "plotly-graph-div" not in (body or ""):
        return body or ""
    return "<div data-slide-figure='{}'>{}</div>".format(section, body)


def _only_rows(groups, keys):
    """Groups of a table with only the rows of keys; empty groups are left
    out."""
    kept = [(label, [row for row in rows if row[0] in keys])
            for label, rows in groups]
    return [(label, rows) for label, rows in kept if rows]


def _build_complementary_cards(metrics_result, trace_list, trace_labels,
                               section_id, printable=False,
                               paraver_views=None):
    """Tables of the indicator sections of the Complementary Metrics view
    (the bodies of COMPLEMENTARY_SECTIONS, without their headings). The
    printable report has the same tables, open. Returns ({name: html}, [metric keys shown]); a section without
    values is "".
    """

    sources = {}
    for key in DEVICE_WORK_ORDER:
        sources[key] = metrics_result.get("device_work_factors") or {}
    for key in WORK_RATIO_ORDER:
        sources[key] = metrics_result.get("work_ratio_factors") or {}
    for key in KERNEL_PCT_ORDER:
        sources[key] = metrics_result.get("kernel_pct_factors") or {}
    for key in SM_GROUPS_ORDER:
        sources[key] = metrics_result.get("sm_groups_factors") or {}
    for key in GPU_USAGE_ORDER:
        sources[key] = metrics_result.get("gpu_usage_factors") or {}
    for key in HOST_OFFLOAD_ORDER:
        sources[key] = metrics_result.get("host_offload_factors") or {}
    if _has_device_hwc_metrics(metrics_result, trace_list):
        for key in DEVICE_HWC_CHAIN_ORDER + DEVICE_HWC_INDICATOR_ORDER:
            sources[key] = metrics_result.get("device_hwc_factors") or {}

    keys = []
    extrae = _is_extrae_complementary(metrics_result)
    profile = _has_kernel_profile(metrics_result)

    def card(name, groups, table_label, card_class=""):
        html_card = _build_grouped_indicator_card_html(
            groups, sources, trace_list, trace_labels,
            section_id=section_id, header=None, intro=None,
            export_name="complementary-" + name, table_label=table_label,
            card_class=card_class,
        )
        if html_card:
            for _label, rows in groups:
                for row in rows:
                    if row[0] not in keys and (
                            row[0] in GPU_ASSESSMENT_METRIC_INFO
                            or row[0] in TALP_METRIC_INFO):
                        keys.append(row[0])
        return html_card

    def nonzero_rows(factors, groups, keep=()):
        """The groups without the rows shown as 0.00% in every execution,
        except the keys in keep."""
        result = []
        for label, rows in groups:
            rows = [row for row in rows if row[0] in keep or any(
                (_clean_value(_read_metric(factors, row[0], trace)) or 0.0)
                >= 0.005 for trace in trace_list)]
            if rows:
                result.append((label, rows))
        return result

    cards = {}
    if profile:
        # One plot label per kernel, the same in every kernel plot.
        labels = _kernel_plot_labels(
            metrics_result.get("kernel_launch_config") or [])
        for row in ((metrics_result.get("kernel_launch_config") or [])
                    + [row for _name, _group, rows in
                       metrics_result.get("kernel_scaling") or []
                       for row in rows]
                    + ((metrics_result.get("gpu_imbalance") or {}).get(
                        "kernels") or [])):
            if row.get("display") in labels:
                row["plot_label"] = labels[row["display"]]
        # Device Computation Scalability: the share, instances and duration
        # of the kernels (all of them in kernel_launch_config.csv).
        cards["kernel_plot"] = (
            _build_kernel_config_plot_html(
                metrics_result.get("kernel_launch_config") or [],
                trace_list, trace_labels))
    # Device Computation Scalability: the kernel time model first (two or
    # more executions); with one execution the kernel profile is the
    # figure of the slides.
    dcs_model = _build_device_scaling_model_html(
        metrics_result.get("device_scaling_model") or {}, trace_list,
        trace_labels)
    cards["dcs_model"] = _slide_figure("computation", dcs_model)
    if not dcs_model and cards.get("kernel_plot"):
        cards["kernel_plot"] = _slide_figure("computation",
                                             cards["kernel_plot"])
    multi = len(trace_list) > 1
    gpu_usage = metrics_result.get("gpu_usage_factors") or {}

    # Other Views: the kernels whose time grows (two or more executions).
    # [(group of a comparison or "", html)].
    cards["kernel_added"] = []
    if multi and profile:
        kernels = metrics_result.get("kernel_launch_config") or []
        # Device Computation Scalability: only what changes.
        # Matched by kernel name: each group of a comparison apart.
        scaling = metrics_result.get("kernel_scaling") or [
            ("", trace_list, [])]
        for name, group, rows in scaling:
            if len(group) < 2:
                continue
            group_labels = [trace_labels[trace_list.index(trace)]
                            for trace in group]
            group_kernels = [row for row in kernels if any(
                trace in row["traces"] for trace in group)]
            cards["kernel_added"].append((name, _build_kernel_added_bar_html(
                group_kernels, group, group_labels)))

    # Device Orchestration Efficiency: the Host activity during the idle
    # time of each GPU.
    cards["host_orchestration"] = _build_orchestration_host_html(
        metrics_result.get("gpu_time") or {}, trace_list, trace_labels)
    # Device Communication Efficiency.
    cards["gpu_time"] = _build_gpu_time_html(
        metrics_result.get("gpu_time") or {}, trace_list, trace_labels)
    # Device time model: the first figure of the Device factor sections.
    for focus, section in (("load_balance", "gpu_distribution"),
                           ("comm", "device_comm"),
                           ("orchestration", "orchestration")):
        cards["model_" + focus] = _slide_figure(
            section, _build_device_model_html(
                metrics_result.get("gpu_time") or {}, trace_list,
                trace_labels, focus))
    cards["device_comm"] = _build_device_comm_html(
        metrics_result.get("device_comm_breakdown") or [],
        trace_list, trace_labels, printable=printable)
    cards["gpu_time"] = _slide_figure("device_comm", cards["gpu_time"])
    cards["copy_sizes"] = _build_copy_sizes_html(
        metrics_result.get("device_comm_breakdown") or [], trace_list,
        trace_labels)
    # Device Orchestration Efficiency: the idle time of the GPUs.
    spec = COMPLEMENTARY_CARDS["idle"]
    # Without the Host activities that take no idle time in any execution.
    groups = nonzero_rows(
        gpu_usage, spec["groups"],
        keep=[row[0] for label, rows in spec["groups"] for row in rows
              if label is None or not row[0].startswith("dev_idle_")])
    gpu_time = metrics_result.get("gpu_time") or {}
    cards["idle"] = card("gpu-idle", groups, spec["table_label"])
    if cards["idle"]:
        cards["idle_each"] = _build_gpu_idle_table_html(
            gpu_time, trace_list, trace_labels)
    spec = COMPLEMENTARY_CARDS["streams"]
    cards["streams"] = card(
        "streams", spec["groups"], spec["table_label"]) if profile else ""

    # Computation: the work of the kernels, in seconds (GPU counters), the
    # table under the tabs of Microarchitectural Resource Utilization.
    spec = COMPLEMENTARY_CARDS["hwc_work"]
    work = metrics_result.get("device_work_factors") or {}
    hwc_work = card(
        "hwc-work", spec["groups"], spec["table_label"]) if any(
            _clean_value(_read_metric(work, key, trace)) is not None
            for key in gpuassessment.DEVICE_WORK_SECONDS
            for trace in trace_list) else ""
    if hwc_work:
        hwc_work = HWC_WORK_NOTE + hwc_work

    # What the colours of the SM table do not cover: the communication
    # kernels and the whole GPU.
    states = metrics_result.get("sm_group_states") or {}
    spec = COMPLEMENTARY_CARDS["sm_context"]
    groups = []
    if any(states.get(trace) == "separated" for trace in trace_list):
        groups = [spec["shares"]] + spec["comm"]
    mixed = any(states.get(trace, "compute") != "compute"
                for trace in trace_list)
    groups.append(("Whole GPU, all the kernels", [
        row for row in spec["whole"] if mixed or row[0] not in (
            "dev_hwc_sm_coverage", "dev_hwc_sm_issue_eff")]))
    cards["sm_context"] = "" if extrae else card(
        "sm-context", groups, "Context, not efficiencies")

    # Microarchitectural Resource Utilization: the counters relative to the
    # elapsed time, the kernel time and GPU Active (tabs), and the time at
    # full use below.
    spec = COMPLEMENTARY_CARDS["hwc_active"]
    hwc_active = "" if extrae else card(
        "hwc-active", spec["groups"], spec["table_label"])
    cards["counters"] = "" if extrae else _build_counters_plot_html(
        metrics_result.get("kernel_pct_factors") or {},
        metrics_result.get("device_hwc_factors") or {},
        trace_list, trace_labels, work, {"active": hwc_active})
    if hwc_work:
        cards["counters"] = (cards["counters"] or "") + hwc_work
    if cards["kernel_added"] and profile and not cards["counters"]:
        cards["counters_missing"] = COUNTERS_MISSING_NOTE

    if profile:
        # Device Load Balance: only the useful computation time of each
        # GPU (the table of the busiest GPU and the mean is removed; its
        # values are in gpu_usage_metrics.csv).
        cards["gpu_plot"] = _slide_figure(
            "gpu_distribution", _build_gpu_distribution_plot_html(
                metrics_result.get("gpu_distribution") or {},
                trace_list, trace_labels))
        cards["gpu_imbalance"] = _build_gpu_imbalance_plot_html(
            metrics_result.get("gpu_imbalance") or {}, trace_list,
            trace_labels)

    spec = COMPLEMENTARY_CARDS["host_offload"]
    offload = metrics_result.get("host_offload_factors") or {}
    cards["host_offload"] = card(
        "host-offload",
        nonzero_rows(offload, spec["groups"], keep=("offload_useful",)),
        spec["table_label"])
    if cards["host_offload"]:
        cards["host_calls_plot"] = _build_host_calls_plot_html(
            metrics_result.get("host_call_breakdown") or [], trace_list,
            trace_labels)
    # Host time model: the first figure of Offloading Efficiency.
    cards["host_model"] = _slide_figure(
        "host_calls", _build_host_time_model_html(
            metrics_result.get("host_time_model") or {}, trace_list,
            trace_labels))

    spec = COMPLEMENTARY_CARDS["host_calls"]
    cards["host_calls"] = _build_indicator_card_html(
        metrics_result.get("host_calls_factors") or {},
        HOST_CALLS_ORDER,
        GPU_ASSESSMENT_METRIC_INFO,
        trace_list,
        trace_labels,
        section_id=section_id,
        header=None,
        intro=None,
        table_label=spec["table_label"],
        export_name="complementary-host-calls",
    )
    if cards["host_calls"]:
        keys += HOST_CALLS_ORDER
        # The Host time bar repeats the Host bar of Device Orchestration
        # Efficiency: only when there is no Offloading bar.
        cards["host_calls"] = (
            ("" if cards["host_offload"] else _build_host_calls_bar_html(
                metrics_result.get("host_calls_factors") or {},
                trace_list, trace_labels))
            + cards["host_calls"])
    # All the calls (MPI included) are in the CSV; the note goes under the
    # plot of the GPU calls, or under the Host time without it.
    if metrics_result.get("host_call_breakdown"):
        note = _call_profile_note_html(
            trace_list, trace_labels, printable=printable,
            paraver_views=paraver_views, extrae=extrae)
        if cards.get("host_calls_plot"):
            cards["host_calls_plot"] += note
        elif cards["host_calls"]:
            cards["host_calls"] += note
    # The GPU call profile goes under the whole Host time, in its block.
    if cards.get("host_calls_plot"):
        cards["host_calls"] = (cards.get("host_calls") or "") \
            + cards["host_calls_plot"]
        cards["host_calls_plot"] = ""
    return cards, keys


# The plots of a closed block take their width when it is opened.
_CM_DETAILS = ("<details class='{}'{}ontoggle=\"window."
               "dispatchEvent(new Event('resize'))\">")


def _complementary_section_body(name, bodies, printable=False):
    """Blocks of a section of COMPLEMENTARY_SECTIONS with content, each one
    opens with its title (all open in the printable report; in the
    interactive one, the first); "" without content. A body is its html, or
    [(group of a comparison, html)]: one block per group."""

    blocks = []
    for part, title in COMPLEMENTARY_SECTIONS[name]["blocks"]:
        body = bodies.get(part) or []
        for group, content in ([("", body)] if isinstance(body, str)
                               else body):
            if not content:
                continue
            if printable:
                content = _cm_tabs_printable(content)
            if title is None:
                blocks.append(content)
                continue
            blocks.append(
                _CM_DETAILS.format("cm-block", " open " if printable
                                   or not blocks else " ")
                + "<summary>{}{}</summary><div class='cm-block-body'>{}"
                  "</div></details>".format(
                      html.escape(title),
                      ", {} traces".format(html.escape(group)) if group
                      else "", content))
    return "".join(blocks)


def _complementary_section_numbers(bodies):
    """{section name: number} of the sections with content, in the order of
    COMPLEMENTARY_SECTIONS."""

    numbers = OrderedDict()
    for name in COMPLEMENTARY_SECTIONS:
        if _complementary_section_body(name, bodies):
            numbers[name] = len(numbers) + 1
    return numbers


def _complementary_reading_html(name, bodies):
    """How to read a section: its questions, the block that answers each one
    and what to look at there. Only the questions of the blocks with content
    (see COMPLEMENTARY_SECTIONS); "" without questions."""

    def content(part):
        body = bodies.get(part) or ""
        return body if isinstance(body, str) else "".join(
            text for _group, text in body)

    spec = COMPLEMENTARY_SECTIONS[name]
    titles = dict(spec["blocks"])
    items = []
    for part, question, text, *condition in spec["reading"]:
        if part and not content(part):
            continue
        if condition:
            needed, needed_text = condition[0]
            if not content(needed) or needed_text not in content(needed):
                continue
        items.append("<li><strong>{}</strong> {}{}{}</li>".format(
            html.escape(question),
            "<em>{}</em>: ".format(html.escape(titles[part])) if part else "",
            html.escape(text[0] if part else text[0].upper()),
            html.escape(text[1:])))
    if not items:
        return ""
    return ("<details class='analysis-guide-note cm-reading'><summary>How to "
            "read this section</summary><ul>{}</ul></details>".format(
                "".join(items)))


def _complementary_sections_html(bodies, id_prefix="device-hwc"):
    """Sections of the Complementary Metrics view, in the order of
    COMPLEMENTARY_SECTIONS: closed, with their title (the factor of the
    Heterogeneous Model they explain) and question; inside, how to read them
    and their blocks. The printable report has them open and without the
    reading guide. bodies = {body name: html}, empty ones are left out. Each
    section has the anchor <id_prefix>-cm-<name> (links from the
    Heterogeneous Model and the Metric Details)."""

    printable = id_prefix.startswith("print-")
    parts = []
    group = None
    for name in _complementary_section_numbers(bodies):
        spec = COMPLEMENTARY_SECTIONS[name]
        # Heading of the group (Efficiency Metrics, Other Views) before its
        # first section with content.
        if spec.get("group", "efficiency") != group:
            group = spec.get("group", "efficiency")
            heading, text = COMPLEMENTARY_GROUPS[group]
            parts.append(
                "<h2 class='cm-group-heading' data-cm-group='{}'>{}</h2>"
                "<p class='trace-header-note cm-group-note'>{}</p>".format(
                    group, html.escape(heading), html.escape(text)))
        parts.append(
            (_CM_DETAILS.format("cm-section", " open " if printable else " ")
             + "<summary><h3 class='gpu-assessment-heading'>{title}</h3>"
               "<span class='cm-question'>{question}</span></summary>"
               "<div class='cm-section-body'>{reading}{body}</div></details>")
            .replace("<details ", "<details id='{prefix}-cm-{name}' "
                     "data-cm-section='{name}' ", 1)
            .format(prefix=id_prefix, name=name,
                    title=html.escape(spec["title"]),
                    question=html.escape(spec["question"]),
                    reading="" if printable else _complementary_reading_html(
                        name, bodies),
                    body=_complementary_section_body(
                        name, bodies, printable=printable)))
    return "<div class='cm-sections'>{}</div>".format("\n".join(parts)) \
        if parts else ""


# From the Heterogeneous Model to the Complementary Metrics: for each factor,
# the sections that hold its evidence and what to look at there. Shown in the
# Metric Details of the factor (Complementary evidence).
_EVIDENCE_HOST_CALLS = (
    "host_calls",
    "the Host time outside MPI: the useful computation (this factor) and "
    "the causes of the loss (waiting for the Device, launching, memory "
    "calls), then which GPU calls take the time: many calls or long ones?")
_EVIDENCE_LOAD_BALANCE = (
    "gpu_distribution",
    "the useful computation time of each GPU (mean / maximum is this "
    "factor), with the difference between the maximum and the mean in "
    "orange; the kernel instances in the tooltip: more instances or "
    "longer kernels?")
_EVIDENCE_COMM = (
    "device_comm",
    "the computation and the non-overlapping communication of each GPU: this "
    "factor is the maximum computation over the maximum of both added. The "
    "operations that take the time are in Other Views.")
_EVIDENCE_ORCHESTRATION = (
    "orchestration",
    "the idle time of the GPUs and what the Host does during it: other work "
    "(it does not feed the GPU), MPI, launching, synchronization or memory "
    "calls.")
_EVIDENCE_SHORT_KERNELS = (
    "computation",
    "short kernels (mean duration, min. to max.) with many instances: does "
    "the GPU get enough work per launch?")
COMPLEMENTARY_EVIDENCE = OrderedDict([
    ("host_parallel_eff", [_EVIDENCE_HOST_CALLS]),
    ("dev_offload_eff", [_EVIDENCE_HOST_CALLS]),
    ("dev_load_balance", [_EVIDENCE_LOAD_BALANCE]),
    ("dev_comm_eff", [
        _EVIDENCE_COMM,
        ("computation",
         "SM Coverage (Computational resource utilization): NCCL kernels "
         "keep the GPU active on few SMs, so a drop of SM Coverage with GPU "
         "Active near 100% points to communication."),
    ]),
    ("dev_orches_eff", [_EVIDENCE_ORCHESTRATION, _EVIDENCE_SHORT_KERNELS,
                        _EVIDENCE_HOST_CALLS]),
    ("dev_comp_scale", [
        ("computation",
         "the kernels with the most time, their instances and duration, and "
         "the kernels whose time grows the most; then the use of the "
         "computational resources and of the device memory."),
    ]),
])


# The same for the view of Extrae GPU traces (no GPU counters).
COMPLEMENTARY_EVIDENCE_EXTRAE = OrderedDict([
    ("host_parallel_eff", [_EVIDENCE_HOST_CALLS]),
    ("dev_offload_eff", [_EVIDENCE_HOST_CALLS]),
    ("dev_load_balance", [_EVIDENCE_LOAD_BALANCE]),
    ("dev_comm_eff", [_EVIDENCE_COMM]),
    ("dev_orches_eff", [_EVIDENCE_ORCHESTRATION, _EVIDENCE_SHORT_KERNELS,
                        _EVIDENCE_HOST_CALLS]),
    ("dev_comp_scale", [
        ("computation",
         "the kernels with the most time, their instances and duration, and "
         "the kernels whose time grows the most."),
    ]),
])


COMPLEMENTARY_EVIDENCE_FACTORS = {
    "host_parallel_eff": "Host Parallel Efficiency",
    "dev_offload_eff": "Offloading Efficiency",
    "dev_load_balance": "Device Load Balance",
    "dev_orches_eff": "Device Orchestration Efficiency",
    "dev_comm_eff": "Device Communication Efficiency",
    "dev_comp_scale": "Device Computation Scalability",
}


def _complementary_evidence(numbers, extrae=False):
    """{factor key: [{section, number, title, text}]} for the sections shown
    (numbers from _complementary_section_numbers); extrae: the view of
    Extrae GPU traces (COMPLEMENTARY_EVIDENCE_EXTRAE)."""

    evidence = OrderedDict()
    mapping = (COMPLEMENTARY_EVIDENCE_EXTRAE if extrae
               else COMPLEMENTARY_EVIDENCE)
    for key, items in mapping.items():
        shown = [
            {"section": name,
             "title": COMPLEMENTARY_SECTIONS[name]["title"], "text": text}
            for name, text in items if name in numbers
        ]
        if shown:
            evidence[key] = shown
    return evidence


def _evidence_and_sections(bodies, id_prefix, evidence=True, extrae=False):
    """Numbered sections of the Complementary Metrics view. In the
    interactive view (id_prefix device-hwc) it also publishes the evidence
    for the Metric Details of the factors (window.complementaryEvidence) and
    the section of each factor, linked from the Heterogeneous Model table;
    extrae: the view of Extrae GPU traces."""

    script = ""
    if id_prefix == "device-hwc" and evidence:
        evidence = _complementary_evidence(
            _complementary_section_numbers(bodies), extrae=extrae)
        if evidence:
            script = ("<script>window.complementaryEvidence = {};</script>"
                      "<script>window.complementaryFactorSections = {};</script>"
                      .format(json.dumps(evidence), json.dumps({
                          spec["factor"]: name for name, spec
                          in COMPLEMENTARY_SECTIONS.items() if "factor" in spec
                          and name in _complementary_section_numbers(bodies)
                      })))
    return script + _complementary_sections_html(bodies, id_prefix=id_prefix)


def _has_complementary_metrics(metrics_result, trace_list, trace_mode=None):
    """Whether the Complementary Metrics view has anything to show: GPU
    hardware counters, or the Scaling Work / kernel time / Host time split
    indicators. Only for nsys2prv traces (decision 2026-12-05): the view is
    built on the nsys2prv data (GPU counters, CUDA call groups); Extrae
    traces will get their own view (kernel launch configuration, Host time
    per runtime). The values are still written to the CSV files."""

    if not metrics_result.get("complementary", True):
        return False  # --no-complementary
    if trace_mode is not None and not any(
            is_nsys2prv_mode(trace_mode.get(trace, ""))
            for trace in trace_list):
        # Extrae GPU traces: their own view (kernel launch configuration,
        # Host time per runtime).
        return _is_extrae_complementary(metrics_result)
    if _has_device_hwc_metrics(metrics_result, trace_list):
        return True
    if metrics_result.get("device_comm_breakdown"):
        return True
    for name in ("device_work_factors", "kernel_pct_factors",
                 "host_calls_factors"):
        if gpuassessment.has_metrics(metrics_result.get(name) or {},
                                     trace_list):
            return True
    return False


def _sm_table_inputs(metrics_result, trace_list):
    """(factors, header) of the SM Utilization Efficiency table, the only one
    with colours: they judge the computation kernels.

    Without communication kernels, the values of the whole GPU. With them in
    some execution, the ones of the counter samples with computation kernels
    only, and SM_NOT_SEPARATED in the executions where the counters cannot
    be separated (their values are in the context table, without colours).
    (None, "") when no execution has a value: no table."""
    states = metrics_result.get("sm_group_states") or {}
    groups = metrics_result.get("sm_groups_factors") or {}
    whole = metrics_result.get("device_hwc_factors") or {}
    if not groups or all(states.get(trace, "compute") == "compute"
                         for trace in trace_list):
        return whole, "SM Utilization Efficiency"
    factors = {}
    for metric in ("utilization", "coverage", "issue_eff"):
        key = "dev_hwc_sm_" + metric
        values = dict(groups["dev_sm_compute_" + metric])
        for trace in trace_list:
            if (states.get(trace) == "unaligned" and _clean_value(
                    _read_metric(whole, key, trace)) is not None):
                values[trace] = SM_NOT_SEPARATED
        factors[key] = values
    if not any(_clean_value(value) is not None
               for values in factors.values() for value in values.values()):
        return None, ""
    return factors, "SM Utilization Efficiency, only computation kernels"


def _build_sm_body_html(table_html, context_html, metrics_result, trace_list,
                        trace_labels):
    """Computational resource utilization: the SM table (efficiencies), the
    context table and the notes."""
    states = metrics_result.get("sm_group_states") or {}

    def labels(state):
        return ", ".join(html.escape(label) for trace, label
                         in zip(trace_list, trace_labels)
                         if states.get(trace) == state)

    notes = ["GPU Active is not an efficiency of the kernels: the idle time "
             "of the GPU is explained in Device Orchestration Efficiency."]
    if labels("separated"):
        notes.insert(0, (
            "The counters are sampled for the whole GPU (every 100 \u00b5s "
            "by default). Each sample is in one group, by the kernels that "
            "run in it: only computation, only communication (NCCL, "
            "<code>--comm-kernels</code>), or both. Only the first one tells "
            "how the computation kernels use the SMs; when both run, the "
            "counters cannot be divided between them. The parts are of the "
            "samples, not of the kernel time: a sample with one short kernel "
            "counts completely."))
    if labels("unaligned"):
        notes.append(
            "<strong>Not separated</strong>: {}. The samples with "
            "communication kernels do not look like communication, so the "
            "counters and the kernels seem to be out of step in time. The "
            "values of the whole GPU include the communication kernels, so "
            "they have no colour: a low value does not mean that the "
            "computation kernels use the SMs badly.".format(labels("unaligned")))
    return (table_html + context_html
            + "".join("<p class='trace-header-note'>" + note + "</p>"
                      for note in notes))


def _build_device_hwc_section(metrics_result, trace_list, trace_labels,
                              trace_header_note,
                              trace_column_description="",
                              paraver_views=None):
    """Build the Complementary Metrics view (section id device-hwc).

    One section per question of the analyst, in the order of the analysis
    of the Heterogeneous Model (COMPLEMENTARY_SECTIONS): the kernels, then
    the evidence of each Device factor and of the Offloading Efficiency.
    """

    device_hwc_factors = metrics_result.get("device_hwc_factors") or {}
    has_hwc = _has_device_hwc_metrics(metrics_result, trace_list)

    metric_keys = list(DEVICE_HWC_CHAIN_ORDER) if has_hwc else []
    sm_factors, sm_header = _sm_table_inputs(metrics_result, trace_list)
    metric_sources = {key: sm_factors for key in metric_keys}

    all_keys = metric_keys + (DEVICE_HWC_INDICATOR_ORDER if has_hwc else [])

    cards, card_keys = _build_complementary_cards(
        metrics_result, trace_list, trace_labels, "device-hwc",
        paraver_views=paraver_views)

    metric_knowledge = _build_metric_knowledge(
        metric_keys=all_keys + card_keys,
    )

    table_html = ""
    if has_hwc and sm_factors:
        table_html = _build_efficiency_table_html(
            metric_keys=metric_keys,
            metric_info=DEVICE_HWC_METRIC_INFO,
            metric_sources=metric_sources,
            trace_list=trace_list,
            trace_labels=trace_labels,
            section_id="device-hwc",
            header_label=sm_header,
            tree=DEVICE_HWC_TREE,
            metric_knowledge=metric_knowledge,
        )

    info_data = json.loads(_metric_info_json(
        all_keys,
        DEVICE_HWC_METRIC_INFO,
        metric_knowledge,
        indicator_units=DEVICE_HWC_INDICATOR_UNITS,
    ))
    assessment_keys = [key for key in card_keys
                       if key in GPU_ASSESSMENT_METRIC_INFO]
    model_keys = [key for key in card_keys
                  if key not in GPU_ASSESSMENT_METRIC_INFO]
    if assessment_keys:
        info_data.update(json.loads(_metric_info_json(
            assessment_keys,
            GPU_ASSESSMENT_METRIC_INFO,
            metric_knowledge,
            indicator_units=GPU_ASSESSMENT_UNITS,
        )))
    if model_keys:
        info_data.update(json.loads(_metric_info_json(
            model_keys,
            TALP_METRIC_INFO,
            metric_knowledge,
        )))
    info_json = json.dumps(info_data)

    return """
    <section
        class="device-hwc-analysis"
        aria-label="Complementary Metrics"
    >
        <script>
        window["metricInfo_device-hwc"] = {info_json};
        </script>
        {tabs_script}

        {guidance_html}

        {trace_header_note}

        <style>
        /* Indicator values: same chip as the efficiency values, with a
           single neutral colour (indicators are not good or bad on their
           own), so that they are recognisable as clickable. */
        .device-hwc-indicator-value {{
            display: inline-flex;
            width: auto;
            min-width: 104px;
            height: 34px;
            padding: 0 8px;
            align-items: center;
            justify-content: center;
            border: 1px solid #b9cbe0;
            border-radius: 3px;
            background: #e7f0fb;
            color: #245887;
            cursor: pointer;
            font-family: inherit;
            font-size: var(--metric-font-size, clamp(15px, 0.9vw, 18px));
            font-weight: 700;
            font-variant-numeric: tabular-nums;
            transition:
                transform 0.15s ease,
                box-shadow 0.15s ease;
        }}
        .device-hwc-indicator-value:hover {{
            transform: translateY(-1px);
            box-shadow: 0 3px 9px rgba(20, 38, 63, 0.16);
        }}
        .device-hwc-indicator-value:focus {{
            outline: 2px solid #4f86c6;
            outline-offset: 2px;
        }}
        /* Compact table, as the efficiency table above. */
        .device-hwc-analysis .device-hwc-indicators {{
            width: auto;
        }}
        .device-hwc-analysis .device-hwc-indicators th,
        .device-hwc-analysis .device-hwc-indicators td {{
            text-align: center;
            padding: 6px 8px;
        }}
        .device-hwc-analysis .device-hwc-indicators th:first-child,
        .device-hwc-analysis .device-hwc-indicators td:first-child {{
            text-align: left;
            padding-right: 24px;
        }}
        .device-hwc-analysis .device-hwc-indicators td:first-child {{
            font-size: var(--metric-font-size, clamp(15px, 0.9vw, 18px));
        }}
        /* First screen: the sections closed, title and question in two
           columns. */
        .device-hwc-analysis .cm-sections {{
            margin-top: 14px;
            border-top: 1px solid #ccd6e2;
        }}
        .device-hwc-analysis .cm-section {{
            border-bottom: 1px solid #ccd6e2;
        }}
        /* Headings of the two groups: Efficiency Metrics, Other Views. */
        .device-hwc-analysis .cm-group-heading {{
            margin: 22px 0 2px 0;
            font-size: 1.15em;
            color: #1f3b57;
        }}
        /* Views of a block as tabs (_cm_tabs_html). */
        .device-hwc-analysis .cm-tab-list {{
            display: flex;
            gap: 4px;
            border-bottom: 1px solid #ccd6e2;
            margin: 6px 0 8px 0;
        }}
        .device-hwc-analysis .cm-tab {{
            border: 1px solid #ccd6e2;
            border-bottom: none;
            border-radius: 6px 6px 0 0;
            background: #f3f6fa;
            color: #245887;
            padding: 6px 14px;
            cursor: pointer;
            font: inherit;
            margin-bottom: -1px;
        }}
        .device-hwc-analysis .cm-tab.active {{
            background: #ffffff;
            font-weight: 600;
            color: #1f3b57;
        }}
        .device-hwc-analysis .cm-tab-panel[hidden] {{
            display: none;
        }}
        /* Profiles of the kernels and of the GPU calls and the plots of
           Microarchitectural Resource Utilization (horizontal bars): not
           wider than CM_PROFILE_MAX_WIDTH on big screens, so that the bars
           stay readable next to the names. */
        .device-hwc-analysis .cm-kernel-bars,
        .device-hwc-analysis .cm-microarch {{
            max-width: {profile_max_width}px;
        }}
        /* Time models: not wider than CM_TIME_MODEL_MAX_WIDTH. */
        .device-hwc-analysis .cm-time-model {{
            max-width: {time_model_max_width}px;
        }}
        @media print {{
            .device-hwc-analysis .cm-tab-list {{
                display: none;
            }}
            .device-hwc-analysis .cm-tab-panel[hidden] {{
                display: block;
            }}
        }}
        .device-hwc-analysis .cm-group-note {{
            margin: 0 0 8px 0;
            border-bottom: 1px solid #ccd6e2;
            padding-bottom: 8px;
        }}
        .device-hwc-analysis .cm-section > summary {{
            display: grid;
            grid-template-columns: 14px minmax(220px, 320px) 1fr;
            gap: 10px;
            align-items: baseline;
            padding: 12px 8px;
            cursor: pointer;
            list-style: none;
        }}
        .device-hwc-analysis .cm-section > summary::-webkit-details-marker,
        .device-hwc-analysis .cm-block > summary::-webkit-details-marker {{
            display: none;
        }}
        .device-hwc-analysis .cm-section > summary::before,
        .device-hwc-analysis .cm-block > summary::before {{
            content: "\\25B8";
            color: #245887;
        }}
        .device-hwc-analysis .cm-section[open] > summary::before,
        .device-hwc-analysis .cm-block[open] > summary::before {{
            content: "\\25BE";
        }}
        .device-hwc-analysis .cm-section > summary:hover,
        .device-hwc-analysis .cm-block > summary:hover {{
            background: #f0f5fb;
        }}
        .device-hwc-analysis .cm-section[open] > summary {{
            background: #eef3f9;
        }}
        .device-hwc-analysis .cm-section > summary h3 {{
            margin: 0;
        }}
        .device-hwc-analysis .cm-question {{
            color: #4a5563;
        }}
        /* Its blocks, indented, all with the same look. */
        .device-hwc-analysis .cm-section-body {{
            margin: 10px 0 18px 11px;
            padding-left: 22px;
            border-left: 2px solid #ccd6e2;
        }}
        .device-hwc-analysis .cm-block > summary {{
            display: flex;
            gap: 8px;
            padding: 8px 6px;
            cursor: pointer;
            list-style: none;
            font-weight: 600;
            color: #245887;
        }}
        .device-hwc-analysis .cm-block-body {{
            padding: 0 0 12px 22px;
        }}
        @media (max-width: 800px) {{
            .device-hwc-analysis .cm-section > summary {{
                grid-template-columns: 14px 1fr;
            }}
            .device-hwc-analysis .cm-question {{
                grid-column: 2;
            }}
        }}
        .device-hwc-analysis .cm-paraver-buttons {{
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
            margin-top: 6px;
        }}
        .device-hwc-analysis .cm-call-table td {{
            font-variant-numeric: tabular-nums;
        }}
        .device-hwc-analysis .cm-cell-ratio {{
            display: block;
            font-size: 11px;
            color: #5b6675;
        }}
        </style>

        {sections_html}
    </section>
    """.format(
        info_json=info_json,
        tabs_script=CM_TABS_SCRIPT,
        profile_max_width=CM_PROFILE_MAX_WIDTH,
        time_model_max_width=CM_TIME_MODEL_MAX_WIDTH,
        guidance_html=_build_complementary_guidance_html(),
        trace_header_note=trace_header_note,
        trace_column_description=html.escape(
            trace_column_description,
            quote=True,
        ),
        sections_html=_evidence_and_sections(dict(
            cards,
            sm=(
                _build_sm_body_html(("""
        <div
            class="metric-table-card"
            data-efficiency-export
            data-export-name="device-hwc"
            data-export-columns="{columns}"
        >
            {table}
        </div>
                """.format(
                    columns=html.escape(trace_column_description, quote=True),
                    table=table_html,
                ) if table_html else ""), cards.get("sm_context", ""), metrics_result, trace_list,
                    trace_labels) + _build_efficiency_scale_html()
                + _build_device_hwc_patterns_html()
                + _build_device_hwc_scope_note_html()
                if has_hwc else ""
            ),
        ), id_prefix="device-hwc",
            extrae=_is_extrae_complementary(metrics_result)),
    )


def _build_printable_device_hwc_section(metrics_result, trace_list,
                                        trace_labels,
                                        trace_column_description,
                                        section_number):
    """Build the printable Complementary Metrics analysis (same order as
    the interactive view)."""

    device_hwc_factors = metrics_result.get("device_hwc_factors") or {}
    has_hwc = _has_device_hwc_metrics(metrics_result, trace_list)

    table_html = ""
    if has_hwc:
        metric_keys = list(DEVICE_HWC_CHAIN_ORDER)
        sm_factors, sm_header = _sm_table_inputs(metrics_result, trace_list)
        metric_sources = {key: sm_factors for key in metric_keys}
        table_html = _build_efficiency_table_html(
            metric_keys=metric_keys,
            metric_info=DEVICE_HWC_METRIC_INFO,
            metric_sources=metric_sources,
            trace_list=trace_list,
            trace_labels=trace_labels,
            section_id="print-device-hwc",
            header_label=sm_header,
            tree=DEVICE_HWC_TREE,
            printable=True,
        ) if sm_factors else ""

    cards, _keys = _build_complementary_cards(
        metrics_result, trace_list, trace_labels, "print-device-hwc",
        printable=True)

    def block(content):
        if not content:
            return ""
        return ('<div class="print-metric-results metric-table-card">'
                + content + '</div>')

    return """
    <section
        class="print-metric-section
               print-page-section
               print-device-hwc-analysis"
    >
        <header class="print-section-header">
            <h2>{section_number} Complementary Metrics</h2>

            <p class="print-section-description">
                {description}
            </p>
        </header>

        {scope_note_html}

        <p class="trace-header-note">
            <b>Trace columns:</b>
            <code>{trace_column_description}</code>
        </p>

        {sections_html}
    </section>
    """.format(
        section_number=section_number,
        description=(
            "Metrics next to the Heterogeneous Model: the launch "
            "configuration of the kernels and the split of the Host time "
            "per runtime."
            if _is_extrae_complementary(metrics_result) else
            "Metrics next to the Heterogeneous Model: how the GPU "
            "resources are exercised, from the GPU metrics sampled by "
            "Nsight Systems, the Device communication operations, the "
            "scaling of the work, and the split of the Host time."),
        scope_note_html=(
            _build_device_hwc_scope_note_html(printable=True) if has_hwc else ""
        ),
        trace_column_description=html.escape(trace_column_description),
        sections_html=_evidence_and_sections(dict(
            cards,
            sm=(_build_sm_body_html(
                    block(table_html), cards.get("sm_context", ""),
                    metrics_result, trace_list, trace_labels)
                + _build_device_hwc_patterns_html(printable=True)
                if has_hwc else ""),
        ), id_prefix="print-device-hwc", evidence=False),
    )


def _build_io_metrics_section(
        other_metrics,
        trace_list,
        trace_labels,
        trace_header_note,
        trace_column_description=""):
    """Build the complementary File I/O Metrics analysis."""

    metric_keys = list(IO_ORDER)

    metric_sources = {
        metric_key: other_metrics
        for metric_key in metric_keys
    }

    metric_knowledge = _build_metric_knowledge(
        metric_keys=metric_keys,
    )

    table_html = _build_efficiency_table_html(
        metric_keys=metric_keys,
        metric_info=IO_METRIC_INFO,
        metric_sources=metric_sources,
        trace_list=trace_list,
        trace_labels=trace_labels,
        section_id="io-metrics",
        header_label="I/O",
        tree=IO_TREE,
        metric_knowledge=metric_knowledge,
    )

    info_json = _metric_info_json(
        metric_keys,
        IO_METRIC_INFO,
        metric_knowledge,
    )


    guidance_html = (
        _build_io_metrics_guidance_html()
    )

    # The I/O efficiencies use stricter thresholds than the other
    # efficiencies (definitions.yaml).
    efficiency_scale_html = (
        _build_efficiency_scale_html(
            metric_knowledge["io_eff"].thresholds
        )
    )

    scope_note_html = """
    <div class="analysis-scope-note io-analysis-focus">
        <h3>Analysis focus</h3>

        <p>
            I/O Metrics provide complementary information about the
            contribution and distribution of File I/O activity in the
            measured execution.
        </p>

        <p>
            These metrics are reported independently from the
            hierarchical performance-efficiency model: I/O Efficiency is
            decomposed into Data Access and File Management Efficiency,
            but it is not a factor of Global Efficiency.
        </p>
    </div>
    """

    trend_html = ""

    if len(trace_list) > 1:
        trend_html = _build_metric_trend_plot_html(
            metric_keys=metric_keys,
            metric_info=IO_METRIC_INFO,
            metric_sources=metric_sources,
            trace_list=trace_list,
            trace_labels=trace_labels,
            title="I/O Efficiency Trends",
            description=(
                "Compare how I/O Efficiency and its Data Access and File "
                "Management factors evolve across the analyzed execution "
                "configurations."
            ),
            x_axis_title=trace_column_description,
            y_axis_title="Efficiency (%)",
            bounded_percentage=True,
        )

    return """
    <section
        class="io-metrics-analysis"
        aria-label="I/O Metrics"
    >
        <script>
        window["metricInfo_io-metrics"] = {info_json};
        </script>

        {guidance_html}
        
        {trace_header_note}


        <div
            class="metric-table-card"
            data-efficiency-export
            data-export-name="io-metrics"
            data-export-columns="{trace_column_description}"
        >
            {table_html}
        </div>

        {trend_html}

        {diagnostics_html}

        {efficiency_scale_html}

        {scope_note_html}
    </section>
    """.format(
        info_json=info_json,
        guidance_html=guidance_html,
        trace_header_note=trace_header_note,
        trace_column_description=html.escape(
            trace_column_description,
            quote=True,
        ),
        table_html=table_html,
        diagnostics_html=_build_io_diagnostics_card_html(
            other_metrics,
            trace_list,
            trace_labels,
            trace_column_description,
        ) + _build_io_operations_card_html(
            other_metrics,
            trace_list,
            trace_labels,
            trace_column_description,
        ) + _build_io_request_sizes_card_html(
            other_metrics,
            trace_list,
            trace_labels,
        ) + _build_io_files_card_html(
            other_metrics,
            trace_list,
            trace_labels,
        ),
        trend_html=trend_html,
        efficiency_scale_html=efficiency_scale_html,
        scope_note_html=scope_note_html,
    )


def _is_number(value):
    try:
        value = float(value)
        return not math.isnan(value)
    except Exception:
        return False


def _clean_value(value):
    if _is_number(value):
        return float(value)
    return None


def _read_metric(metrics_dict, metric_key, trace):
    try:
        return metrics_dict[metric_key][trace]
    except Exception:
        return "Non-Avail"


def _cell_text_color(value, thresholds=None):
    """Use white text on dark cells, black text on light cells."""
    if value is None:
        return "black"

    value = _efficiency_scale_position(value, thresholds)

    # Low red cells and very high green cells are dark.
    if value < 25.0 or value >= 95.0:
        return "white"

    return "#333333"

def _inner_model_name(trace_mode, trace_list):
    """Return X from Detailed+MPI+X or nsys2prv+MPI+X; "X/Y" in a comparison
    of traces with two second runtimes."""
    runtimes = []
    for trace in trace_list:
        runtime = mpi_second_runtime(trace_mode[trace])
        if runtime and runtime not in runtimes:
            runtimes.append(runtime)
    return "/".join(runtimes) or "X"


# Scaling ratio of each scaled metric and trace (Metric Details), and the
# Host metrics whose workload is assumed (dimmed in the efficiency tables).
# Set by _set_scaling_context for each report.
_SCALING_CONTEXT = {"notes": {}, "dimmed": frozenset(), "workload": {},
                    "groups": []}

# Why they are dimmed (tooltip and Metric Details).
HOST_WORKLOAD_ASSUMED = (
    "Host workload not given: the --workload ratio is used for the Host (use "
    "--host-workload, or --device-workload instead of --workload, to change "
    "it)")

# Mark of the metrics computed with a user-defined workload ratio.
WORKLOAD_MARK = "\u26a0"

_HOST_SCALED_KEYS = ("host_comp_scale", "host_inst_scale", "host_global_eff")
_DEVICE_SCALED_KEYS = ("dev_comp_scale", "dev_global_eff")
_APPLICATION_SCALED_KEYS = ("comp_scale", "global_eff", "inst_scale")

def _scaling_ratio_text(scaling_info, raw_data, trace_list, trace, domain):
    """Ratio used by the scalability metrics of a domain for one trace."""

    mode = scaling_info.mode(domain)

    if mode == "workload":
        return "{:g} ({})".format(
            scaling_info.work_ratio(trace, None, domain),
            scaling_info.ratio_source(domain),
        )

    if mode == "strong":
        return "1 (strong scaling)"

    ratio = resource_ratio(raw_data, trace_list, trace, domain)

    if ratio is not None:
        return "{:g} (weak scaling: ratio of {})".format(
            ratio, RESOURCE_COUNTS[domain][1])

    return "resource ratio (weak scaling)"


def _workload_mark_text(scaling_info, trace_list, domains):
    """Tooltip of the workload mark: the option and ratios of each level
    (None: application, "host", "device") that uses a workload."""

    parts = []
    for domain in domains:
        if scaling_info.mode(domain) != "workload":
            continue
        ratios = ", ".join(
            "{:g}".format(scaling_info.work_ratio(trace, None, domain))
            for trace in trace_list
        )
        parts.append("{}{} (ratios {})".format(
            "{} workload, ".format(domain.capitalize()) if domain else "",
            scaling_info.ratio_source(domain),
            ratios,
        ))
    if not parts:
        return ""
    return "Computed with a user-defined workload ratio: {}.".format(
        "; ".join(parts))


def _workload_marks(scaling_info, trace_list):
    """Metrics computed with a user-defined workload ratio, with the text
    of their mark."""

    marks = {}
    if scaling_info is None or not scaling_info.has_scaling_analysis:
        return marks

    if scaling_info.domain_modes:
        levels = (
            (_HOST_SCALED_KEYS + ("inst_scale",), ("host",)),
            (_DEVICE_SCALED_KEYS, ("device",)),
            (("comp_scale", "global_eff"), ("host", "device")),
        )
    else:
        levels = ((_APPLICATION_SCALED_KEYS, (None,)),)

    # Speedup and Efficiency use the application-level ratio.
    levels += ((("speedup", "efficiency"), (None,)),)
    # In GPU traces, the ratio of each domain.
    with_domains = bool(scaling_info.domain_modes)
    levels += (
        (("host_speedup", "host_efficiency"),
         ("host",) if with_domains else (None,)),
        (("dev_speedup", "dev_efficiency"),
         ("device",) if with_domains else (None,)),
    )

    for keys, domains in levels:
        text = _workload_mark_text(scaling_info, trace_list, domains)
        if text:
            for key in keys:
                marks[key] = text
    return marks


def _workload_mark_html(metric_key):
    """Warning mark of a metric computed with a workload ratio, or ""."""

    text = _SCALING_CONTEXT.get("workload", {}).get(metric_key)
    if not text:
        return ""
    return (
        " <span class='workload-mark' title='{0}' aria-label='{0}' "
        "role='img'>{1}</span>"
    ).format(html.escape(text, quote=True), WORKLOAD_MARK)


def _add_scaling_notes(notes, dimmed, scaling_info, raw_data, trace_list,
                       group):
    """Scaling notes of the traces of a group (all the traces without
    comparison), relative to its first trace."""

    if scaling_info is not None and scaling_info.has_scaling_analysis:
        domains = bool(scaling_info.domain_modes)

        def note(trace, *levels):
            parts = []
            for label, domain in levels:
                text = _scaling_ratio_text(
                    scaling_info, raw_data, group, trace, domain)
                parts.append(label + text if label else text)
            return "Scaling ratio: " + "; ".join(parts)

        for trace in group:
            index = trace_list.index(trace)
            if trace == group[0]:
                text = "Scaling ratio: 1 (reference execution)"
                levels = {key: text for key in (
                    _HOST_SCALED_KEYS + _DEVICE_SCALED_KEYS
                    + _APPLICATION_SCALED_KEYS)}
            else:
                host = note(trace, ("", "host"))
                device = note(trace, ("", "device"))
                if domains:
                    application = note(trace, ("Host ", "host"),
                                       ("Device ", "device"))
                else:
                    application = note(trace, ("", None))
                levels = {}
                for key in _HOST_SCALED_KEYS:
                    levels[key] = host
                for key in _DEVICE_SCALED_KEYS:
                    levels[key] = device
                for key in _APPLICATION_SCALED_KEYS:
                    levels[key] = application
                # Instructions are those of the Host units.
                if domains:
                    levels["inst_scale"] = host
            for key, text in levels.items():
                notes.setdefault(key, {})[str(index)] = text

        # Host workload taken from --workload: shown, but dimmed.
        if (scaling_info.domain_modes.get("host") == "workload"
                and "host" not in scaling_info.domain_workload_options):
            dimmed.update(_HOST_SCALED_KEYS)
            assumed = ". " + HOST_WORKLOAD_ASSUMED + "."
            for key in _HOST_SCALED_KEYS:
                for index in notes.get(key, {}):
                    if index != str(trace_list.index(group[0])):
                        notes[key][index] += assumed


def _gpu_columns(trace_list, trace_labels, trace_mode):
    """Traces with GPU and their labels: the columns of the Complementary
    Metrics in a comparison with traces without GPU."""
    columns = [(trace, label) for trace, label in zip(trace_list, trace_labels)
               if has_device_metrics(trace_mode.get(trace, ""))]
    if not columns:
        return trace_list, trace_labels
    return [trace for trace, _ in columns], [label for _, label in columns]


def _set_scaling_context(metrics_result, raw_data, trace_list):
    """Prepare the scaling notes of the Metric Details and the Host metrics
    to dim, for the report being built, and the groups of a comparison."""

    groups = metrics_result.get("scaling_groups") or [
        ("", trace_list, metrics_result.get("scaling_info"))]
    notes = {}
    dimmed = set()
    scaling_info = metrics_result.get("scaling_info")
    _add_scaling_notes(
        notes, dimmed, scaling_info, raw_data, trace_list, trace_list)
    workload = _workload_marks(scaling_info, trace_list)

    _SCALING_CONTEXT["notes"] = notes
    _SCALING_CONTEXT["dimmed"] = frozenset(dimmed)
    _SCALING_CONTEXT["workload"] = workload
    _SCALING_CONTEXT["raw_data"] = raw_data
    _SCALING_CONTEXT["groups"] = [
        (name, [trace_list.index(trace) for trace in group], scaling_info)
        for name, group, scaling_info in groups]


def _group_indices(count):
    """Positions of the traces of each group of a comparison, or one group
    with the count executions."""
    groups = [indices for _name, indices, _info in _SCALING_CONTEXT["groups"]]
    if sum(len(indices) for indices in groups) != count:
        return [list(range(count))]
    return groups


def _column_header_html(label):
    """Header of a trace column: in a comparison, the group in a second
    line, so that the columns are narrower."""
    text = html.escape(label)
    if len(_SCALING_CONTEXT["groups"]) < 2:
        return text
    return text.replace(" [", " <br>[", 1)


def _axis_title(description):
    """Title of the axis of the executions. The description of a comparison
    of programming models, with the configuration of each one, is too long."""
    if description and "; " in description:
        return "Execution configuration"
    return description


def _axis_labels(labels):
    """Labels of a plot axis: in a comparison, the group in a second line."""
    if len(_group_indices(len(labels))) < 2:
        return labels
    return [label.replace(" [", "<br>[", 1) for label in labels]


def _split_lines(labels, *series):
    """Labels and series of a line plot without a line between the groups of
    a comparison: a point without value after each group."""
    groups = _group_indices(len(labels))
    if len(groups) < 2:
        return [labels] + list(series)
    result = []
    for number, values in enumerate((labels,) + series):
        line = []
        for indices in groups:
            if line:
                line.append(line[-1] if number == 0 else None)
            line += [values[index] for index in indices]
        result.append(line)
    return result


def _scaling_notes_script():
    """Script with the scaling notes read by the Metric Details."""
    return "<script>window.scalingRatioNotes = {};</script>".format(
        json.dumps(_SCALING_CONTEXT["notes"]).replace("</", "<\\/"))


def _scaling_level_source(scaling_model, domain):
    """How the scaling of a level was chosen, in words."""

    mode = scaling_model.mode(domain)

    if mode == "workload":
        option = scaling_model.ratio_source(domain)
        if domain == "host" and "host" not in (
                scaling_model.domain_workload_options):
            return "Assumed from {} (no Host workload given)".format(option)
        return "Given with {}".format(option)

    if domain is None:
        selection_mode = scaling_model.selection_mode
    else:
        selection = scaling_model.domain_selection.get(domain, "")
        selection_mode = "manual" if selection.startswith("Manual") else "auto"

    if scaling_model.domain_selection.get(domain) == COMPARISON_SELECTION or (
            selection_mode == "comparison"):
        return "Always strong in a comparison"

    if selection_mode == "manual":
        return "Forced with --scaling"

    if domain is None:
        return "Detected from the measurements"

    return "Detected from the {} measurements".format(domain.capitalize())


def _scaling_level_mode(scaling_model, domain):
    """Scaling used by a level, in words."""

    mode = scaling_model.mode(domain)

    if mode == "workload":
        return "User-defined workload"

    if mode == "strong":
        return "Strong scaling (ratio 1)"

    if domain in RESOURCE_COUNTS:
        return "Weak scaling (ratio of {})".format(RESOURCE_COUNTS[domain][1])

    return "Weak scaling (ratio of processes)"


def _build_scaling_levels_html(scaling_model):
    """Scaling model of each level (Application, Host, Device): the scaling
    used, how it was chosen, and the ratio of each trace."""

    columns, table_rows = workload_table(
        scaling_model, raw_data=_SCALING_CONTEXT.get("raw_data"))
    domains = {"Application": None, "Host": "host", "Device": "device"}
    descriptions = {
        "Application": (
            "Whole application" if scaling_model.domain_modes
            else "Speedup, Efficiency, and the scalability metrics"),
        "Host": "Host Speedup, Efficiency, and scalability metrics",
        "Device": "Device Speedup, Efficiency, and scalability metrics",
    }

    def ratio_text(value, ratio):
        if ratio is None:
            return "–"
        if value is not None and value != ratio:
            return "{:g} <span class='scaling-model-value'>(workload " \
                   "{:g})</span>".format(ratio, value)
        return "{:g}".format(ratio)

    rows = []
    for index, column in enumerate(columns):
        domain = domains[column]
        ratios = " · ".join(
            ratio_text(cells[index][0], cells[index][1])
            for _trace, cells in table_rows
        )
        workload = scaling_model.mode(domain) == "workload"
        rows.append(
            "<tr{row_class}><th scope='row'>{level}"
            "<span class='scaling-level-scope'>{scope}</span></th>"
            "<td>{mode}{mark}</td><td>{source}</td><td>{ratios}</td></tr>"
            .format(
                row_class=" class='scaling-level-workload'" if workload else "",
                level=html.escape(column),
                scope=html.escape(descriptions[column]),
                mode=html.escape(_scaling_level_mode(scaling_model, domain)),
                mark=(" <span class='workload-mark' aria-hidden='true'>{}"
                      "</span>".format(WORKLOAD_MARK) if workload else ""),
                source=html.escape(_scaling_level_source(scaling_model, domain)),
                ratios=ratios,
            )
        )

    traces = " · ".join(
        "T{}".format(index + 1) for index in range(len(table_rows)))
    has_workload = any(
        scaling_model.mode(domains[column]) == "workload" for column in columns)

    return """
        <table class="scaling-levels">
            <thead>
                <tr><th>Level</th><th>Scaling</th><th>How it was chosen</th>
                <th>Ratio per trace ({traces})</th></tr>
            </thead>
            <tbody>{rows}</tbody>
        </table>
        <p class="scaling-model-sources">
            The scalability metrics are relative to the first trace (T1),
            scaled by the ratio of each trace.{mark_note}
        </p>
    """.format(
        traces=html.escape(traces),
        rows="".join(rows),
        mark_note=(
            " In the efficiency tables, {} marks the metrics computed with a "
            "user-defined workload ratio; its tooltip gives the option and "
            "the ratios.".format(WORKLOAD_MARK)
            if has_workload else ""
        ),
    )


def _build_scaling_model_html(scaling_model):
    """Build the scaling-model summary shown in Computation Scalability."""

    if scaling_model is None:
        return ""

    title = "Scaling model"

    if (scaling_model.workload_ratios is not None
            or scaling_model.domain_modes):
        warning_html = ""
        if scaling_model.overridden:
            warning_html = """
            <div class="scaling-model-warning">
                <strong>Manual override:</strong>
                the scaling model used to compute the metrics differs from
                the automatically detected scaling behavior.
            </div>
            """
        return """
        <section class="scaling-model-panel">
            <div class="scaling-model-header">
                <h3>{title}</h3>
                <p>
                    Scaling used by each level of the analysis to compute
                    the scalability metrics.
                </p>
            </div>
            {levels_html}
            {warning_html}
        </section>
        """.format(
            title=title,
            levels_html=_build_scaling_levels_html(scaling_model),
            warning_html=warning_html,
        )

    detected = describe_detected(scaling_model)

    selected, selection = describe_scaling(scaling_model)

    warning_html = ""

    if scaling_model.overridden:
        warning_html += """
        <div class="scaling-model-warning">
            <strong>Manual override:</strong>
            the scaling model used to compute the metrics differs from
            the automatically detected scaling behavior.
        </div>
        """

    return """
    <section class="scaling-model-panel">
        <div class="scaling-model-header">
            <h3>{title}</h3>
            <p>
                Scaling behavior detected from the analyzed executions and
                the model used to compute the scalability metrics.
            </p>
        </div>

        <div class="scaling-model-grid">
            <div class="scaling-model-item">
                <span class="scaling-model-label">
                    Detected scaling
                </span>
                <strong>{detected}</strong>
            </div>

            <div class="scaling-model-item">
                <span class="scaling-model-label">
                    Scaling used
                </span>
                <strong>{selected}</strong>
            </div>

            <div class="scaling-model-item">
                <span class="scaling-model-label">
                    Selection
                </span>
                <strong>{selection}</strong>
            </div>
            {domain_items}
        </div>

        {warning_html}
    </section>
    """.format(
        title=title,
        detected=html.escape(detected),
        selected=html.escape(selected),
        selection=html.escape(selection),
        warning_html=warning_html,
        domain_items="".join(
            """
            <div class="scaling-model-item">
                <span class="scaling-model-label">
                    {} scaling
                </span>
                <strong>{}</strong> ({})
            </div>
            """.format(
                html.escape(domain), html.escape(used),
                html.escape(domain_selection))
            for domain, used, domain_selection
            in describe_domains(scaling_model)
        ),
    )


def _build_scaling_trends_section_html(
        scalability_data, trace_labels, configuration_description):
    """Speedup and Efficiency plots: those of the Device and of the Host
    with GPU traces, otherwise those of the application."""

    if not scalability_data.device_trend_values:
        return _build_scaling_trends_html(
            scalability_data.trend_values, trace_labels,
            configuration_description)

    return _build_scaling_trends_html(
        scalability_data.device_trend_values, trace_labels,
        configuration_description, "Device",
        "Units: GPUs. Compare the Speedup with the growth in the number of"
        " GPUs (ideal) to know how well the added GPUs are used."
    ) + _build_scaling_trends_html(
        scalability_data.trend_values, trace_labels,
        configuration_description, "Host",
        "Units: Host processes and threads (all the processes and threads in"
        " traces without GPUs). Compare the Speedup with the growth in the"
        " number of units (ideal)."
    )


def _build_scaling_trends_html(
        trend_values,
        trace_labels,
        configuration_description,
        domain="",
        description=""):
    """
    Build interactive Speedup and Efficiency trend plots, of one execution
    domain (Host or Device) or of the application.

    The x-axis uses report configuration labels as ordered categories.
    This avoids introducing artificial numeric offsets when several
    traces use the same number of parallel units.
    """

    if not trend_values:
        return ""

    # --------------------------------------------------
    # Prepare trace/configuration data
    # --------------------------------------------------

    labels = []
    speedup_values = []
    efficiency_values = []
    parallel_units = []

    for index, trend in enumerate(trend_values):

        if index < len(trace_labels):
            label = trace_labels[index]
        else:
            label = "T{}".format(
                trend.trace_id
            )

        labels.append(label)

        speedup_values.append(
            trend.speedup
        )

        efficiency_values.append(
            trend.efficiency
        )

        try:
            parallel_units.append(
                float(trend.parallel_units)
            )
        except (TypeError, ValueError):
            parallel_units.append(None)

    # --------------------------------------------------
    # Ideal speedup
    # --------------------------------------------------

    # Relative to the first execution with units (GPUs in the Device plots).
    reference_units = next((units for units in parallel_units if units), None)
    ideal_speedup = [
        units / reference_units if units is not None and reference_units
        else None for units in parallel_units]

    # Efficiency is represented as a ratio in other_metrics.
    ideal_efficiency = [
        1.0
        for _ in trend_values
    ]

    labels = categories = _axis_labels(labels)
    (labels, speedup_values, ideal_speedup, efficiency_values,
     ideal_efficiency) = _split_lines(
         labels, speedup_values, ideal_speedup, efficiency_values,
         ideal_efficiency)

    # --------------------------------------------------
    # Speedup plot
    # --------------------------------------------------

    speedup_fig = go.Figure()

    speedup_fig.add_trace(
        go.Scatter(
            x=labels,
            y=speedup_values,
            mode="lines+markers+text",
            name="Measured",
            text=[
                (
                    "{:.2f}".format(value)
                    if value is not None
                    else ""
                )
                for value in speedup_values
            ],
            textposition="top center",
            cliponaxis=False,
            connectgaps=False,
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Measured speedup: %{y:.2f}×"
                "<extra></extra>"
            ),
        )
    )

    speedup_fig.add_trace(
        go.Scatter(
            x=labels,
            y=ideal_speedup,
            mode="lines+markers",
            name="Ideal",
            line=dict(
                dash="dash"
            ),
            connectgaps=False,
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Ideal speedup: %{y:.2f}×"
                "<extra></extra>"
            ),
        )
    )

    finite_speedup_values = [
        value
        for value in (
            speedup_values
            + ideal_speedup
        )
        if value is not None
    ]

    if finite_speedup_values:
        max_speedup = max(
            finite_speedup_values
        )
    else:
        max_speedup = 1.0

    speedup_upper = max(
        1.10,
        max_speedup * 1.12,
    )

    speedup_fig.update_layout(
        title=dict(
            text=(domain + " Speedup").strip(),
            x=0.02,
            xanchor="left",
        ),
        height=340,
        autosize=True,
        margin=dict(
            l=70,
            r=35,
            t=60,
            b=80,
        ),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
        ),
        paper_bgcolor="white",
        plot_bgcolor="white",
    )

    speedup_fig.update_xaxes(
        title=_axis_title(configuration_description),
        type="category",
        categoryorder="array",
        categoryarray=categories,
        tickangle=0,
        showgrid=True,
        gridcolor="#b8b8b8",
        gridwidth=1,
        zeroline=False,
    )

    speedup_fig.update_yaxes(
        title="Speedup (×)",
        range=[
            0,
            speedup_upper,
        ],
        showgrid=True,
        gridcolor="#b8b8b8",
        gridwidth=1,
        zeroline=True,
        zerolinecolor="#8f8f8f",
        zerolinewidth=1,
    )

    speedup_html = speedup_fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        config={
            "responsive": True,
            "displaylogo": False,
        },
    )

    # --------------------------------------------------
    # Efficiency plot
    # --------------------------------------------------

    efficiency_fig = go.Figure()

    efficiency_fig.add_trace(
        go.Scatter(
            x=labels,
            y=efficiency_values,
            mode="lines+markers+text",
            name="Measured",
            text=[
                (
                    "{:.2f}".format(value)
                    if value is not None
                    else ""
                )
                for value in efficiency_values
            ],
            textposition="top center",
            cliponaxis=False,
            connectgaps=False,
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Measured efficiency: %{y:.2f}"
                "<extra></extra>"
            ),
        )
    )

    efficiency_fig.add_trace(
        go.Scatter(
            x=labels,
            y=ideal_efficiency,
            mode="lines",
            name="Ideal",
            line=dict(
                dash="dash"
            ),
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Ideal efficiency: %{y:.2f}"
                "<extra></extra>"
            ),
        )
    )

    finite_efficiency_values = [
        value
        for value in efficiency_values
        if value is not None
    ]

    if finite_efficiency_values:
        max_efficiency = max(
            finite_efficiency_values
        )
    else:
        max_efficiency = 1.0

    efficiency_upper = max(
        1.10,
        max_efficiency + 0.10,
        max_efficiency * 1.12,
    )

    efficiency_fig.update_layout(
        title=dict(
            text=(domain + " Efficiency").strip(),
            x=0.02,
            xanchor="left",
        ),
        height=340,
        autosize=True,
        margin=dict(
            l=70,
            r=35,
            t=60,
            b=80,
        ),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
        ),
        paper_bgcolor="white",
        plot_bgcolor="white",
    )

    efficiency_fig.update_xaxes(
        title=_axis_title(configuration_description),
        type="category",
        categoryorder="array",
        categoryarray=categories,
        tickangle=0,
        showgrid=True,
        gridcolor="#b8b8b8",
        gridwidth=1,
        zeroline=False,
    )

    efficiency_fig.update_yaxes(
        title="Efficiency",
        range=[
            0,
            efficiency_upper,
        ],
        showgrid=True,
        gridcolor="#b8b8b8",
        gridwidth=1,
        zeroline=True,
        zerolinecolor="#8f8f8f",
        zerolinewidth=1,
    )
    
    efficiency_html = efficiency_fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        config={
            "responsive": True,
            "displaylogo": False,
        },
    )

    # --------------------------------------------------
    # Combined scalability-trend view
    # --------------------------------------------------

    return """
    <section
        class="scaling-trends-panel"
        aria-label="Performance scaling trends"
    >
        <div class="scaling-trends-header">
            <h3>{title}</h3>
                <p>
                    {description}
                </p>
        </div>

        <div class="scaling-trends-grid">
            <div class="scaling-trend-card">
                {speedup_html}
            </div>

            <div class="scaling-trend-card">
                {efficiency_html}
            </div>
        </div>
    </section>
    """.format(
        speedup_html=speedup_html,
        efficiency_html=efficiency_html,
        title=(domain + " Performance scaling").strip(),
        description=description or (
            "Compare measured Speedup and Efficiency with the ideal scaling"
            " behavior defined by the selected scaling model."),
    )


def _build_metric_trend_plot_html(
        metric_keys,
        metric_info,
        metric_sources,
        trace_list,
        trace_labels,
        title,
        description,
        x_axis_title,
        y_axis_title="Efficiency (%)",
        bounded_percentage=True,
        printable=False,
        heading_level=3):
    """
    Build an interactive trend plot for a group of efficiency metrics.

    Each metric is represented as one line across the analyzed
    execution configurations.
    """

    if not metric_keys:
        return ""

    # --------------------------------------------------
    # Keep only metrics with at least one valid value
    # --------------------------------------------------

    available_metrics = []

    for metric_key in metric_keys:

        source = metric_sources.get(
            metric_key
        )

        if source is None:
            continue

        values = []

        for trace in trace_list:
            raw_value = _read_metric(
                source,
                metric_key,
                trace,
            )

            values.append(
                _clean_value(raw_value)
            )

        if any(
            value is not None
            for value in values
        ):
            available_metrics.append(
                (
                    metric_key,
                    values,
                )
            )

    if not available_metrics:
        return ""

    # --------------------------------------------------
    # Build Plotly figure
    # --------------------------------------------------

    trace_labels = _axis_labels(list(trace_labels))
    fig = go.Figure()

    for metric_key, values in available_metrics:

        info = metric_info.get(
            metric_key,
            {}
        )

        metric_label = _clean_metric_label(
            info.get(
                "label",
                metric_key,
            )
        )

        line_labels, line_values = _split_lines(trace_labels, values)

        fig.add_trace(
            go.Scatter(
                x=line_labels,
                y=line_values,
                mode="lines+markers",
                name=metric_label,
                connectgaps=False,
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    + html.escape(metric_label)
                    + ": %{y:.2f}%"
                    + "<extra></extra>"
                ),
            )
        )

    # --------------------------------------------------
    # Layout adapted to interactive or printable output
    # --------------------------------------------------

    if printable:
        plot_height = 300
        bottom_margin = 58
        left_margin = 55
        right_margin = 18

        if len(available_metrics) >= 4:
            legend_y = 1.08
            top_margin = 52
        else:
            legend_y = 1.05
            top_margin = 38

    else:
        plot_height = 380
        bottom_margin = 90
        left_margin = 65
        right_margin = 30

        if len(available_metrics) >= 4:
            legend_y = 1.12
            top_margin = 75
        else:
            legend_y = 1.08
            top_margin = 55

    fig.update_layout(
        height=plot_height,
        autosize=True,
        margin=dict(
            l=left_margin,
            r=right_margin,
            t=top_margin,
            b=bottom_margin,
        ),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=legend_y,
            xanchor="right",
            x=1.0,
        ),
        paper_bgcolor="white",
        plot_bgcolor="white",
    )

    fig.update_xaxes(
        title=_axis_title(x_axis_title),
        type="category",
        categoryorder="array",
        categoryarray=trace_labels,
        tickangle=0,
        showgrid=True,
        gridcolor="#b8b8b8",
        gridwidth=1,
        zeroline=False,
    )

    y_axis_options = dict(
        title=y_axis_title,
        showgrid=True,
        gridcolor="#b8b8b8",
        gridwidth=1,
        zeroline=True,
        zerolinecolor="#8f8f8f",
        zerolinewidth=1,
    )

    if bounded_percentage:
        y_axis_options["range"] = [
            0,
            105,
        ]
    else:
        y_axis_options["rangemode"] = "tozero"

    fig.update_yaxes(
        **y_axis_options
    )

   
    plot_html = fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        config={
            "responsive": True,
            "displaylogo": False,
        },
    )

    # --------------------------------------------------
    # Section wrapper
    # --------------------------------------------------

    return """
    <section class="scaling-factor-trends">
        <div class="scaling-factor-trends-header">
            <h{level}>{title}</h{level}>
            <p>{description}</p>
        </div>

        <div class="scaling-trend-card">
            <div class="scaling-factor-trend-plot">
                {plot_html}
            </div>
        </div>
    </section>
    """.format(
        level=heading_level,
        title=html.escape(title),
        description=html.escape(description),
        plot_html=plot_html,
    )


def _build_global_metric_info(is_hybrid):
    """Build application-level metric guidance for the execution model."""
    metric_info = METRIC_PROVIDER.clone(SIMPLE_METRIC_INFO)

    if not is_hybrid:
        return metric_info

    metric_info["parallel_eff"]["action"] = (
        "Inspect the Runtime Model and compare the Parallel Efficiency "
        "of each active runtime. Continue the diagnosis from the runtime "
        "exhibiting the lowest efficiency."
    )

    metric_info["load_balance"]["meaning"] = (
        "Overall efficiency of workload distribution after combining the "
        "contributions of all active parallel runtimes."
    )
    metric_info["load_balance"]["low"] = (
        "Low values indicate that one or more active runtimes contribute "
        "workload imbalance to the complete hybrid execution."
    )
    metric_info["load_balance"]["action"] = (
        "Inspect the Load Balance metric of each active runtime in the Parallel "
        "Runtime Model. Compare the runtime-specific values to identify which "
        "runtime contributes most to the overall imbalance, and continue the "
        "diagnosis from the runtime with the lowest value."
    )

    metric_info["comm_eff"]["meaning"] = (
        "Overall communication efficiency after combining communication and "
        "runtime-overhead effects from all active parallel runtimes."
    )
    metric_info["comm_eff"]["low"] = (
        "Low values indicate that one or more active runtimes contribute "
        "communication, synchronization, or runtime overhead."
    )
    metric_info["comm_eff"]["action"] = (
        "Inspect the Communication Efficiency metric of each active runtime in "
        "the Runtime Model. Continue the diagnosis within the runtime "
        "exhibiting the greatest efficiency loss and follow its child metrics."
    )

    return metric_info


def _build_hybrid_metric_info(inner_model):
    """Build runtime-aware metadata and diagnostic guidance for MPI+X."""
    metric_info = _build_hybrid_base_metric_info(inner_model)

    # The internal keys retain the historical omp_* names, but every
    # user-facing field must identify the actual inner runtime.
    metric_info["omp_parallel_eff"]["label"] = (
        "  -- {} Parallel efficiency".format(inner_model)
    )
    metric_info["omp_parallel_eff"]["short_label"] = (
        "{} PE".format(inner_model)
    )
    metric_info["omp_parallel_eff"]["type"] = (
        "{} contribution to the hybrid model".format(inner_model)
    )
    metric_info["omp_parallel_eff"]["meaning"] = (
        "{} Parallel Efficiency contribution derived from the MPI+{} "
        "multiplicative decomposition.".format(inner_model, inner_model)
    )
    metric_info["omp_parallel_eff"]["low"] = (
        "Low values indicate that {} contributes significant parallel "
        "inefficiency to the complete hybrid execution.".format(inner_model)
    )
    metric_info["omp_parallel_eff"]["above100"] = (
        "Values above 100% indicate that the {} contribution compensates "
        "for efficiency losses observed at the MPI level; this is not a "
        "conventional standalone efficiency.".format(inner_model)
    )

    metric_info["omp_load_balance"]["label"] = (
        "    -- {} Load balance".format(inner_model)
    )
    metric_info["omp_load_balance"]["short_label"] = (
        "{} LB".format(inner_model)
    )
    metric_info["omp_load_balance"]["type"] = (
        "{} contribution to the hybrid model".format(inner_model)
    )
    metric_info["omp_load_balance"]["meaning"] = (
        "{} Load Balance contribution derived from the MPI+{} "
        "multiplicative decomposition.".format(inner_model, inner_model)
    )
    metric_info["omp_load_balance"]["low"] = (
        "Low values indicate that workload distribution associated with {} "
        "contributes significantly to the overall hybrid load imbalance."
    ).format(inner_model)
    metric_info["omp_load_balance"]["above100"] = (
        "Values above 100% indicate that the {} contribution compensates "
        "for load imbalance observed at the MPI level.".format(inner_model)
    )

    metric_info["omp_comm_eff"]["label"] = (
        "    -- {} Communication efficiency".format(inner_model)
    )
    metric_info["omp_comm_eff"]["short_label"] = (
        "{} Comm".format(inner_model)
    )
    metric_info["omp_comm_eff"]["type"] = (
        "{} contribution to the hybrid model".format(inner_model)
    )
    metric_info["omp_comm_eff"]["meaning"] = (
        "{} contribution associated with synchronization, communication, "
        "and runtime-management overhead in the MPI+{} multiplicative "
        "decomposition.".format(inner_model, inner_model)
    )
    metric_info["omp_comm_eff"]["low"] = (
        "Low values indicate that synchronization, communication, or "
        "runtime-management overhead associated with {} significantly limits "
        "the hybrid execution.".format(inner_model)
    )
    metric_info["omp_comm_eff"]["above100"] = (
        "Values above 100% indicate that the {} contribution compensates for "
        "or amplifies communication-related effects observed at the MPI level."
    ).format(inner_model)

    metric_info["hybrid_eff"]["action"] = (
        "Compare MPI Parallel Efficiency with {} Parallel Efficiency and "
        "continue the diagnosis from the runtime exhibiting the lowest "
        "efficiency.".format(inner_model)
    )

    metric_info["mpi_parallel_eff"]["action"] = (
        "Continue the MPI diagnosis using MPI Load Balance and MPI "
        "Communication Efficiency. If MPI Communication Efficiency is low, "
        "inspect MPI Serialization and Transfer Efficiency."
    )
    metric_info["mpi_load_balance"]["action"] = (
        "Compare MPI Load Balance with {} Load Balance to determine the "
        "relative MPI contribution to the overall application imbalance."
    ).format(inner_model)
    metric_info["mpi_comm_eff"]["action"] = (
        "Compare MPI Communication Efficiency with {} Communication "
        "Efficiency. If MPI is lower, inspect MPI Serialization and Transfer "
        "Efficiency."
    ).format(inner_model)

    metric_info["omp_load_balance"]["action"] = (
        "Compare {0} Load Balance with MPI Load Balance to determine which "
        "runtime contributes most to the overall application imbalance. "
        "Continue the diagnosis within {0} if it has the lower value."
    ).format(inner_model)

    metric_info["omp_comm_eff"]["action"] = (
        "Compare {0} Communication Efficiency with MPI Communication "
        "Efficiency to determine which runtime contributes most to the "
        "overall communication or runtime-overhead loss."
    ).format(inner_model)

    if inner_model == "OpenMP":
        metric_info["omp_parallel_eff"]["meaning"] = (
            "OpenMP Parallel Efficiency contribution derived from the "
            "MPI+OpenMP multiplicative decomposition."
        )
        metric_info["omp_parallel_eff"]["low"] = (
            "Low values indicate that OpenMP contributes significant parallel "
            "inefficiency to the complete MPI+OpenMP execution."
        )
        metric_info["omp_parallel_eff"]["action"] = (
            "Continue the diagnosis with the OpenMP runtime metrics (Hybrid "
            "levels selector). "
            "Compare OpenMP Serial Efficiency, OpenMP Region Load Balance, and "
            "OpenMP Scheduling Efficiency to determine whether the OpenMP loss "
            "is caused by serial execution, workload imbalance inside parallel "
            "regions, or runtime scheduling and fork/join overhead."
        )

        metric_info["omp_load_balance"]["meaning"] = (
            "OpenMP Load Balance contribution derived from the MPI+OpenMP "
            "multiplicative decomposition."
        )
        metric_info["omp_load_balance"]["low"] = (
            "Low values indicate that workload distribution among OpenMP "
            "threads contributes significantly to the overall MPI+OpenMP "
            "load imbalance."
        )
        metric_info["omp_load_balance"]["action"] = (
            "Continue the diagnosis with the OpenMP runtime metrics (Hybrid "
            "levels selector). "
            "Inspect OpenMP Region Load Balance to determine whether the "
            "observed OpenMP imbalance originates inside OpenMP parallel "
            "regions. Compare useful computation per thread within those "
            "regions, and do not interpret this metric as identical to the "
            "application-level POP Load Balance."
        )

        metric_info["omp_comm_eff"]["meaning"] = (
            "OpenMP contribution associated with synchronization, scheduling, "
            "fork/join, and runtime-management overhead in the MPI+OpenMP "
            "multiplicative decomposition."
        )
        metric_info["omp_comm_eff"]["low"] = (
            "Low values indicate that OpenMP synchronization, scheduling, "
            "fork/join, or runtime-management overhead significantly limits "
            "the MPI+OpenMP execution."
        )
        metric_info["omp_comm_eff"]["action"] = (
            "Continue the diagnosis with the OpenMP runtime metrics (Hybrid "
            "levels selector). "
            "Inspect OpenMP Scheduling Efficiency and OpenMP Serial Efficiency "
            "to determine whether runtime management, synchronization, "
            "fork/join overhead, or time outside OpenMP parallel regions "
            "limits OpenMP efficiency."
        )

    elif inner_model in ("CUDA", "HIP"):
        metric_info["omp_parallel_eff"]["meaning"] = (
            "{} Parallel Efficiency contribution derived from the MPI+{} "
            "multiplicative decomposition.".format(inner_model, inner_model)
        )
        metric_info["omp_parallel_eff"]["low"] = (
            "Low values indicate that {} execution contributes significant "
            "parallel inefficiency to the complete MPI+{} execution."
        ).format(inner_model, inner_model)
        metric_info["omp_parallel_eff"]["action"] = (
            "Continue the diagnosis in the Heterogeneous Model view. Compare "
            "Host Global Efficiency, Offloading Efficiency, and Device "
            "Global Efficiency to determine whether the dominant loss "
            "originates in the host-side accelerator execution path, "
            "device-side execution, or both."
        )

        metric_info["omp_load_balance"]["meaning"] = (
            "{} Load Balance contribution derived from the MPI+{} "
            "multiplicative decomposition.".format(inner_model, inner_model)
        )
        metric_info["omp_load_balance"]["low"] = (
            "Low values indicate that workload distribution associated with "
            "{} contributes significantly to the overall MPI+{} load "
            "imbalance.".format(inner_model, inner_model)
        )

        metric_info["omp_load_balance"]["action"] = (
            "Compare {0} Load Balance with MPI Load Balance to identify the "
            "dominant contribution to the overall hybrid imbalance. If {0} is "
            "the main contributor, inspect the Host and Device execution domains "
            "and validate the behavior in the trace. Device Load Balance provides "
            "device-side evidence, but it is not a direct decomposition of this "
            "derived {0} Load Balance contribution."
        ).format(inner_model)

        metric_info["omp_comm_eff"]["meaning"] = (
            "{} contribution associated with synchronization, data movement, "
            "and accelerator runtime-management overhead in the MPI+{} "
            "multiplicative decomposition.".format(inner_model, inner_model)
        )
        metric_info["omp_comm_eff"]["low"] = (
            "Low values indicate that {} synchronization, data movement, or "
            "accelerator runtime-management overhead significantly limits the "
            "MPI+{} execution.".format(inner_model, inner_model)
        )
        metric_info["omp_comm_eff"]["action"] = (
            "Compare {0} Communication Efficiency with MPI Communication "
            "Efficiency to identify the dominant runtime contribution. If {0} "
            "is the main contributor, inspect the Host and Device execution "
            "domains and validate the behavior in the trace. The domain metrics "
            "provide supporting evidence, but they do not directly decompose "
            "this derived {0} Communication Efficiency contribution."
        ).format(inner_model)

    return metric_info


def _build_resources_table_html(report):
    resources = report.get("resources", [])

    if not resources:
        return "<p>No trace resources available.</p>"

    html_lines = []
    # Paraver commands, not data: no CSV button.
    html_lines.append("<table class='metric-table' data-no-csv>")
    html_lines.append("<thead><tr>")
    html_lines.append("<th>Trace</th>")
    html_lines.append("<th>Recommended view</th>")
    html_lines.append("<th>Action</th>")
    html_lines.append("</tr></thead>")
    html_lines.append("<tbody>")

    for item in resources:
        trace_path = item.get("prv", "")
        trace_name = os.path.basename(trace_path)
        cfg_path = item.get("overview_cfg", "")

        command = 'wxparaver "{}" "{}"'.format(trace_path, cfg_path)
        command_js = html.escape(command, quote=True)

        html_lines.append("<tr>")
        html_lines.append("<td><code>{}</code></td>".format(trace_name))
        html_lines.append("<td>Useful Duration timeline</td>")
        html_lines.append(
            "<td>"
            "<button class='copy-btn' onclick=\"copyCommand('{}')\">"
            "Copy Paraver command"
            "</button>"
            "</td>".format(command_js)
        )
        html_lines.append("</tr>")

    html_lines.append("</tbody>")
    html_lines.append("</table>")

    html_lines.append(
        "<p class='paraver-view-note'>"
        "<b>Default Paraver view:</b> Useful Duration timeline. "
        "Click the button to copy the command, then paste it in a terminal."
        "</p>"
    )


    return "\n".join(html_lines)


def _build_efficiency_scale_html(thresholds=None):
    """Build the common efficiency interpretation scale."""

    if thresholds is None:
        thresholds = _default_metric_thresholds()

    critical = float(thresholds.critical)
    attention = float(thresholds.attention)
    reference = float(thresholds.reference)

    # The cell colors map the thresholds of each metric to the fixed
    # positions of the color scale, so the segments of the color bar keep
    # the same proportions whatever the thresholds.
    default = SCALE_ANCHORS

    critical_width = float(default.critical)
    attention_width = float(default.attention) - float(default.critical)
    acceptable_width = float(default.reference) - float(default.attention)

    return """
    <div class="efficiency-scale-panel"
         data-critical="{critical:g}"
         data-attention="{attention:g}"
         data-reference="{reference:g}">
        <div class="efficiency-scale-header">
            <h3>Efficiency interpretation</h3>
            <p>
                Use the efficiency scale to identify the metrics requiring
                closer analysis.
            </p>
        </div>

        <div class="efficiency-gradient-container">
            <div class="efficiency-gradient"></div>

            <div
                class="efficiency-scale-compact-labels"
                style="grid-template-columns:
                    {critical_width}fr
                    {attention_width}fr
                    {acceptable_width}fr;"
            >
                <span>
                    <strong>Critical</strong>
                    <span data-threshold-label="critical">&lt; {critical:g}%</span>
                </span>

                <span>
                    <strong>Attention</strong>
                    <span data-threshold-label="attention">{critical:g}% – {attention:g}%</span>
                </span>

                <span>
                    <strong>Good</strong>
                    <span data-threshold-label="good">≥ {attention:g}%</span>
                </span>
            </div>
        </div>

        <div class="efficiency-threshold-controls">
            <span class="threshold-slider-label">Thresholds</span>
            <div class="threshold-slider" data-threshold-slider>
                <div class="threshold-slider-track" aria-hidden="true"></div>
                <input type="range" data-threshold-input="critical"
                       min="0.5" max="99.5" step="0.5" value="{critical:g}"
                       aria-label="Critical below (%)"
                       aria-valuetext="Critical below {critical:g}%">
                <input type="range" data-threshold-input="attention"
                       min="1" max="{reference:g}" step="0.5"
                       value="{attention:g}"
                       aria-label="Good from (%)"
                       aria-valuetext="Good from {attention:g}%">
                <output class="threshold-bubble"
                        data-threshold-bubble="critical"
                        style="left: {critical:g}%;">{critical:g}%</output>
                <output class="threshold-bubble"
                        data-threshold-bubble="attention"
                        style="left: {attention:g}%;">{attention:g}%</output>
            </div>
            <button type="button" data-threshold-reset>Reset</button>
        </div>
        <p class="efficiency-threshold-note" data-threshold-note>{note}</p>

        <p class="efficiency-above-reference">
            <strong>Above reference (&gt; {reference:g}%):</strong>
            values are displayed using the upper end of the color scale and
            should be interpreted according to the selected metric.
        </p>

        <p class="efficiency-scale-guidance">
            <strong>Analysis guidance:</strong>
            Start with the lowest-efficiency metrics and follow their child
            metrics to identify the main factor contributing to the efficiency loss.
        </p>
    </div>
    """.format(
        critical=critical,
        attention=attention,
        reference=reference,
        critical_width=critical_width,
        attention_width=attention_width,
        acceptable_width=acceptable_width,
        note=_threshold_origin_note(),
    )


def _threshold_origin_note():
    """Where the report thresholds come from (shown under the scale)."""
    if KNOWLEDGE_PROVIDER.threshold_override is not None:
        return "Thresholds set with --thresholds when the report was generated."
    return ""


def _split_trace_mode(mode):
    """Split trace collection mode and programming model."""
    parts = str(mode).split("+")

    trace_mode = parts[0]

    if len(parts) > 1:
        programming_model = " + ".join(parts[1:])
    else:
        programming_model = "Unknown"

    return trace_mode, programming_model


def _programming_model_key(programming_model):
    """Return a normalized programming-model identifier."""

    model = str(programming_model).upper().replace(" ", "")

    if model == "MPI":
        return "mpi"

    if model in ("OPENMP", "OMP"):
        return "openmp"

    if model == "PTHREADS":
        return "pthreads"

    if model == "OMPSS":
        return "ompss"

    if model in ("CUDA", "HIP"):
        return "gpu"

    if model in (
        "MPI+OPENMP",
        "MPI+OMP",
        "MPI+PTHREADS",
    ):
        return "mpi_threads"

    if model == "MPI+OMPSS":
        return "mpi_ompss"

    if model in (
        "MPI+CUDA",
        "MPI+HIP",
    ):
        return "mpi_gpu"

    return "generic"


def _report_trace_label(
        trace_info,
        include_trace_id=True):
    """Build a model-aware report column label."""

    if include_trace_id:
        trace_id = "T{}".format(
            trace_info.get("id", "-")
        )
    else:
        trace_id = None

    collection_mode, programming_model = _split_trace_mode(
        trace_info.get("mode", "unknown")
    )

    model_key = _programming_model_key(
        programming_model
    )

    # --------------------------------------------------
    # GPU traces generated with nsys2prv
    # --------------------------------------------------

    # GPU configurations (nsys2prv, CUDA/HIP with or without MPI) use the
    # same label in every table: processes × GPUs per process.
    if collection_mode == "nsys2prv" or model_key in ("gpu", "mpi_gpu"):
        return format_gpu_configuration_label(
            processes=trace_info.get("tasks"),
            devices=trace_info.get("devices"),
            trace_id=trace_id,
        )

    # --------------------------------------------------
    # MPI
    # --------------------------------------------------

    if model_key == "mpi":
        return format_configuration_label(
            model_key="mpi",
            processes=trace_info.get("processes"),
            mpi_ranks=trace_info.get("tasks"),
            trace_id=trace_id,
            separator='×',
        )

    # --------------------------------------------------
    # Host threading
    # --------------------------------------------------

    if model_key in (
        "openmp",
        "pthreads",
        "ompss",
    ):
        return format_configuration_label(
            model_key=model_key,
            processes=trace_info.get("processes"),
            inner_units=trace_info.get("threads"),
            trace_id=trace_id,
            separator='×',
        )

    # --------------------------------------------------
    # GPU
    # --------------------------------------------------

    if model_key == "gpu":
        return format_configuration_label(
            model_key="gpu",
            processes=trace_info.get("processes"),
            gpu_streams=trace_info.get(
                "gpu_streams"
            ),
            trace_id=trace_id,
            separator='×',
        )

    # --------------------------------------------------
    # MPI + host threading
    # --------------------------------------------------

    if model_key in (
        "mpi_threads",
        "mpi_ompss",
    ):
        return format_configuration_label(
            model_key=model_key,
            processes=trace_info.get("processes"),
            mpi_ranks=trace_info.get("tasks"),
            inner_units=trace_info.get("threads"),
            trace_id=trace_id,
            separator='×',
        )

    # --------------------------------------------------
    # MPI + GPU
    # --------------------------------------------------

    if model_key == "mpi_gpu":
        return format_configuration_label(
            model_key="mpi_gpu",
            processes=trace_info.get("processes"),
            mpi_ranks=trace_info.get("tasks"),
            gpu_streams=trace_info.get(
                "gpu_streams"
            ),
            streams_per_rank=trace_info.get(
                "gpu_streams_per_rank"
            ),
            devices=trace_info.get(
                "devices"
            ),
            trace_id=trace_id,
            separator='×',
        )

    # --------------------------------------------------
    # Fallback
    # --------------------------------------------------

    return format_configuration_label(
        model_key="generic",
        processes=trace_info.get(
            "processes",
            "-"
        ),
        trace_id=trace_id,
        separator='×',
    )
    

def _build_report_trace_labels(report_traces):
    """
    Build report configuration labels.

    Trace IDs are included only when two or more traces have the
    same execution-configuration label.
    """

    if not report_traces:
        return []

    # In a comparison, the label names the group of the trace (tool or
    # programming model).
    modes = {index: trace_info.get("mode", "unknown")
             for index, trace_info in enumerate(report_traces)}
    group_suffix = {}
    for name, indices in trace_groups(list(modes), modes).items():
        for index in indices:
            group_suffix[index] = " [{}]".format(name) if name else ""

    # First build labels without Trace IDs.
    base_labels = [
        _report_trace_label(
            trace_info,
            include_trace_id=False,
        ) + group_suffix[index]
        for index, trace_info in enumerate(report_traces)
    ]

    # Count repeated configurations.
    label_counts = {}

    for label in base_labels:
        label_counts[label] = (
            label_counts.get(label, 0) + 1
        )

    # Add Trace ID only to configurations that need
    # disambiguation.
    trace_labels = []

    for index, (trace_info, base_label) in enumerate(zip(
            report_traces,
            base_labels)):

        if label_counts[base_label] > 1:
            label = _report_trace_label(
                trace_info,
                include_trace_id=True,
            ) + group_suffix[index]
        else:
            label = base_label

        trace_labels.append(label)

    return trace_labels


def _build_trace_column_description(report):
    """Return the model-aware meaning of efficiency-table columns
    (configuration.CONFIGURATION_DESCRIPTIONS, shared with the standard
    output and the static plots)."""

    traces = report.get("traces", [])

    if not traces:
        return ""

    modes = {index: trace_info.get("mode", "unknown")
             for index, trace_info in enumerate(traces)}
    description = configuration_description(modes.values())
    if description is not None:
        return description
    # Programming models with different configurations: the one of each group.
    return "; ".join(
        "{} [{}]".format(configuration_description([modes[indices[0]]]), name)
        for name, indices in trace_groups(list(modes), modes).items())


def _build_trace_header_note(
        report,
        trace_labels=None):
    """Explain the model-aware trace column labels, and warn when some
    traces are Dimemas simulations."""

    simulated_note = simulated_trace_note_html(
        report.get("traces", [])
    )

    description = _build_trace_column_description(
        report
    )

    if not description:
        return simulated_note

    has_trace_ids = (
        trace_labels
        and any(
            "[T" in label
            for label in trace_labels
        )
    )

    if has_trace_ids:
        suffix = " [Trace ID]"
    else:
        suffix = ""

    return simulated_note + (
        "<p class='trace-header-note'>"
        "<b>Trace columns:</b> "
        "<code>{}{}</code>"
        "</p>"
    ).format(
        html.escape(description),
        suffix,
    )


def _trace_resource_columns(model_key):
    """Return resource columns for a programming model."""

    columns = {
        "mpi": [
            ("tasks", "MPI ranks"),
        ],

        "openmp": [
            ("threads", "Threads"),
        ],

        "pthreads": [
            ("threads", "Threads"),
        ],

        "ompss": [
            ("threads", "Workers"),
        ],

        "gpu": [
            ("devices", "Devices"),
        ],

        "mpi_threads": [
            ("tasks", "MPI ranks"),
            ("threads", "Threads/rank"),
        ],

        "mpi_ompss": [
            ("tasks", "MPI ranks"),
            ("threads", "Workers/rank"),
        ],

        "mpi_gpu": [
            ("tasks", "MPI ranks"),
            ("gpu_streams_per_rank", "Streams/rank"),
            ("devices", "Devices"),
        ],

        "tasks_gpu": [
            ("tasks", "Processes"),
            ("gpu_streams_per_rank", "Streams/process"),
            ("devices", "Devices"),
        ],

        "generic": [
            ("processes", "Parallel units"),
        ],
    }

    return columns[model_key]


def _build_trace_config_table_html(report):
    """Build a programming-model-aware trace configuration table."""

    traces = report.get("traces", [])

    if not traces:
        return "<p>No trace configuration information available.</p>"

    model_keys = []
    for trace in traces:
        collection_mode, programming_model = _split_trace_mode(
            trace.get("mode", "unknown"))
        # GPU traces generated with nsys2prv: MPI+GPU layout with processes.
        model_keys.append(
            "tasks_gpu" if collection_mode == "nsys2prv"
            else _programming_model_key(programming_model))
    model_key = model_keys[0]

    trace_columns = [_trace_resource_columns(key) for key in model_keys]
    resource_columns = merge_columns(trace_columns)

    # The trace mode is shown once when all traces share it.
    collection_modes = [
        _split_trace_mode(trace.get("mode", "unknown"))[0]
        for trace in traces
    ]
    show_mode_column = len(set(collection_modes)) > 1

    html_lines = []

    if not show_mode_column:
        html_lines.append(trace_mode_tag_html(collection_modes[0]))

    html_lines.append(
        "<table class='metric-table trace-config-table "
        "trace-config-{}'>".format(
            html.escape(model_key)
        )
    )
    html_lines.append("<thead><tr>")

    html_lines.append("<th>ID</th>")
    html_lines.append("<th>Trace</th>")
    if show_mode_column:
        html_lines.append("<th>Trace mode</th>")
    html_lines.append("<th>Programming model</th>")


    for _, label in resource_columns:
        html_lines.append(
            "<th>{}</th>".format(html.escape(label))
        )

    html_lines.append("</tr></thead>")
    html_lines.append("<tbody>")

    for trace, own_columns in zip(traces, trace_columns):
        trace_collection_mode, programming_model = _split_trace_mode(
            trace.get("mode", "unknown")
        )

        trace_id = "T{}".format(trace.get("id", "-"))

        html_lines.append("<tr>")

        html_lines.append(
            "<td><strong>{}</strong></td>".format(
                html.escape(trace_id)
            )
        )        

        html_lines.append(
            "<td><code>{}</code></td>".format(
                html.escape(str(trace.get("name", "unknown")))
            )
        )

        if show_mode_column:
            html_lines.append(
                "<td>{}</td>".format(
                    html.escape(trace_collection_mode)
                )
            )

        html_lines.append(
            "<td>{}</td>".format(
                html.escape(programming_model)
            )
        )

        for field, _ in resource_columns:
            value = (trace.get(field, "-") if field in dict(own_columns)
                     else "-")

            if field == "gpu_streams_per_rank" and value == -1:
                value = mean_streams_per_process_text(
                    trace.get("gpu_streams"), trace.get("tasks"))
            elif field == "threads" and value != "-" and not trace.get(
                    "threads_uniform", True):
                value = mean_text(trace.get("processes"), trace.get("tasks"))

            html_lines.append(
                "<td>{}</td>".format(
                    html.escape(str(value))
                )
            )

        html_lines.append("</tr>")

    html_lines.append("</tbody>")
    html_lines.append("</table>")

    return "\n".join(html_lines)
   


def _clean_metric_label(label):
    """Remove the leading visual hierarchy markers ('--', '==', '*') of a
    label; hyphens inside the name (e.g. 'Host-to-Device') are kept."""
    return label.lstrip(" -=*").strip()



def _metric_info_json(
        metric_keys,
        metric_info,
        metric_knowledge,
        indicator_units=None):
    """Serialize metric presentation and semantic knowledge for JavaScript.

    Presentation-specific fields, such as the report label and metric type,
    remain in ``metric_info``. Semantic fields are obtained exclusively from
    ``MetricKnowledge``.

    Legacy aliases are temporarily retained until the JavaScript consumers
    have been migrated to the structured semantic representation.
    """

    data = {}

    for metric_key in metric_keys:
        info = metric_info.get(metric_key, {})
        knowledge = metric_knowledge[metric_key]
        thresholds = knowledge.thresholds

        label = _clean_metric_label(
            info.get("label", knowledge.name)
        )

        definition = knowledge.definition
        interpretation_low = knowledge.interpretation_low
        interpretation_high = knowledge.interpretation_high
        interpretation_above_reference = (
            knowledge.interpretation_above_100
        )

        recommendations = list(knowledge.next_steps)

        # A report section may provide execution-model-specific diagnostic
        # routing. This does not replace the metric semantics; it specializes
        # the next diagnostic step for the current analysis context.
        # contextual_action = info.get("action")

        # if contextual_action:
        #    recommendations = [contextual_action]



        data[metric_key] = {
            # ----------------------------------------------
            # Presentation metadata
            # ----------------------------------------------
            "title": label,
            "type": info.get("type", "Metric"),

            # ----------------------------------------------
            # Structured semantic knowledge
            # ----------------------------------------------
            "definition": definition,
            "interpretation": {
                "low": interpretation_low,
                "high": interpretation_high,
                "above_reference": interpretation_above_reference,
            },
            "recommendations": recommendations,
            "thresholds": {
                "critical": thresholds.critical,
                "attention": thresholds.attention,
                "reference": thresholds.reference,
            },

            # ----------------------------------------------
            # Temporary compatibility aliases
            # Remove after migrating the JavaScript.
            # ----------------------------------------------
            "meaning": definition,
            "low": interpretation_low,
            "above100": interpretation_above_reference,
            "action": " ".join(recommendations),
        }

        # Indicators (e.g. GPU hardware counters) are not efficiencies:
        # their details show the unit and the low/high interpretation
        # instead of the efficiency thresholds.
        if indicator_units and metric_key in indicator_units:
            data[metric_key]["indicator"] = True
            data[metric_key]["unit"] = indicator_units[metric_key]
            data[metric_key]["high"] = interpretation_high
            data[metric_key]["reading"] = knowledge.interpretation_reading

    return json.dumps(data)



def _efficiency_scale_position(value, thresholds=None):
    """Map a value of a metric to the position of the common color scale.

    The thresholds of the metric (by default the report thresholds, which
    --thresholds can change) are mapped piecewise linearly onto the fixed
    positions of the color scale (SCALE_ANCHORS). With the default
    thresholds the value is returned unchanged.
    """
    if thresholds is None:
        thresholds = _default_metric_thresholds()

    return efficiency_scale_position(value, thresholds)


def _metric_value_color(value, thresholds=None):
    """Return interpolated color from the efficiency scale."""
    if value is None:
        return "#f0f2f5"

    position = _efficiency_scale_position(value, thresholds)

    normalized = max(0.0, min(position, 100.0)) / 100.0

    for index in range(len(EFFICIENCY_COLOR_SCALE) - 1):
        lower_position, lower_color = EFFICIENCY_COLOR_SCALE[index]
        upper_position, upper_color = EFFICIENCY_COLOR_SCALE[index + 1]

        if lower_position <= normalized <= upper_position:
            fraction = (
                (normalized - lower_position)
                / (upper_position - lower_position)
            )

            return _interpolate_color(
                lower_color,
                upper_color,
                fraction,
            )

    return EFFICIENCY_COLOR_SCALE[-1][1]



def _build_no_complementary_note_html(metrics_result):
    """Note under the Device table with --no-complementary; "" without it."""
    if (metrics_result or {}).get("complementary", True):
        return ""
    return (
        "<p class='trace-header-note'>The Complementary Metrics, which "
        "explain the factors of this model, were not calculated "
        "(<code>--no-complementary</code>). Run BasicAnalysis without this "
        "option to get them.</p>")


def _build_comm_kernels_note_html(comm_kernels, trace_list, trace_labels):
    """Note under the Device table: kernels given with --comm-kernels
    (nsys2prv), counted as Device communication instead of useful time.
    comm_kernels: {trace: (names, time in s)}. Empty without the option."""
    if not comm_kernels:
        return ""
    items = []
    for index, trace in enumerate(trace_list):
        if trace not in comm_kernels:
            continue
        names, seconds = comm_kernels[trace]
        label = trace_labels[index] if index < len(trace_labels) else trace
        time_text = " ({:.3f} s)".format(seconds) if seconds is not None else ""
        items.append("<li><strong>{}</strong>: {}{}</li>".format(
            html.escape(str(label)),
            ", ".join("<code>{}</code>".format(html.escape(name)) for name in names),
            time_text))
    return (
        "<div class='trace-header-note cm-comm-kernels'>"
        "<p style='margin:0'>Kernels counted as Device communication, not "
        "useful time (<code>--comm-kernels</code>):</p>"
        "<ul style='margin:4px 0 0 0'>{}</ul></div>".format("".join(items)))


TRADITIONAL_SCALING_NOTE = (
    "Traditional value: scaling ratio 1 (measured device time only, "
    "without the workload ratio)")


def _traditional_device_sources(device_sources, device_factors):
    """Sources of the Device table without the workload ratio, or None
    when there are no traditional values (no user-defined workload):
    Device Computation Scalability and Device Global Efficiency are
    replaced by their traditional values; the other factors do not use
    the workload."""

    device_factors = device_factors or {}
    traditional = {
        key: device_factors.get(traditional_key)
        for key, traditional_key in TRADITIONAL_DEVICE_KEYS.items()
    }
    if not any(traditional.values()):
        return None

    view = dict(device_factors)
    view.update({key: values for key, values in traditional.items()
                 if values is not None})
    sources = dict(device_sources)
    for key in TRADITIONAL_DEVICE_KEYS:
        sources[key] = view
    return sources


def _build_execution_domains_section(host_metric_keys, device_metric_keys, host_sources, device_sources, trace_list, trace_labels, trace_header_note, trace_column_description="", metrics_result=None, show_runtime_model=True,):
    """Build the combined Host/Device Execution Domains analysis.

    The Execution Domains view presents Host and Device metrics as two
    complementary parts of the same analytical scope.

    Common information such as the efficiency scale, trace-column
    description, metric-details panel, and analysis summary is rendered
    only once.
    """

    all_metric_keys = (
        list(host_metric_keys)
        + list(device_metric_keys)
    )

    metrics_result = metrics_result or {}

    # The Scaling Work and Host time split indicators are in the
    # Complementary Metrics view. The host threads that are not Host units
    # are not shown in the report (decided with the POP assessment team on
    # 2026-11-30); they are listed in the standard output.

    metric_knowledge = _build_metric_knowledge(
        metric_keys=all_metric_keys,
    )

    guidance_html = _build_execution_domains_guidance_html()


    # --------------------------------------------------
    # Host table
    # --------------------------------------------------

    host_table_html = _build_efficiency_table_html(
        metric_keys=host_metric_keys,
        metric_info=TALP_METRIC_INFO,
        metric_sources=host_sources,
        trace_list=trace_list,
        trace_labels=trace_labels,
        section_id="execution-domains",
        tree=HOST_TREE,
        header_label=HOST_DOMAIN,
        metric_knowledge=metric_knowledge,
    )

    # --------------------------------------------------
    # Device table
    # --------------------------------------------------

    comm_kernels_html = _build_comm_kernels_note_html(
        (metrics_result or {}).get("comm_kernels") or {}, trace_list, trace_labels)
    comm_kernels_html += _build_no_complementary_note_html(metrics_result)

    # With a user-defined workload, two Device tables: the traditional
    # values (without the workload ratio) and the workload-adjusted ones.
    traditional_sources = _traditional_device_sources(
        device_sources, (metrics_result or {}).get("device_factors"))

    device_table_html = _build_efficiency_table_html(
        metric_keys=device_metric_keys,
        metric_info=TALP_METRIC_INFO,
        metric_sources=device_sources,
        trace_list=trace_list,
        trace_labels=trace_labels,
        section_id="execution-domains",
        tree=DEVICE_TREE,
        header_label=(DEVICE_DOMAIN + " (workload-adjusted)"
                      if traditional_sources else DEVICE_DOMAIN),
        metric_knowledge=metric_knowledge,
    )

    traditional_device_html = ""
    if traditional_sources:
        traditional_device_html = """
            <div
                class="metric-table-card"
                data-efficiency-export
                data-export-name="execution-domains-device-traditional"
                data-export-columns="{columns}"
            >
                {table}
            </div>
        """.format(
            columns=html.escape(trace_column_description, quote=True),
            table=_build_efficiency_table_html(
                metric_keys=device_metric_keys,
                metric_info=TALP_METRIC_INFO,
                metric_sources=traditional_sources,
                trace_list=trace_list,
                trace_labels=trace_labels,
                section_id="execution-domains",
                tree=DEVICE_TREE,
                header_label=DEVICE_DOMAIN + " (traditional)",
                metric_knowledge=metric_knowledge,
                workload_adjusted=False,
            ),
        )

    # --------------------------------------------------
    # Shared metric-information dictionary
    # --------------------------------------------------

    info_json = _metric_info_json(
        all_metric_keys,
        TALP_METRIC_INFO,
        metric_knowledge,
    )

     # --------------------------------------------------
    # Shared context
    # --------------------------------------------------

    efficiency_scale_html = _build_efficiency_scale_html()

    if show_runtime_model:
        runtime_model_note = """
        <p>
            Host and Device metrics provide complementary evidence and
            should not be interpreted as direct decompositions of the
            runtime-specific metrics shown in the Runtime Model.
        </p>
        """
    else:
        # nsys2prv traces: the Runtime Model is not shown.
        runtime_model_note = """
        <p>
            For nsys2prv traces, the Heterogeneous Model is the
            performance model of the report. The Runtime Model, which
            combines the Host units and the devices in a single Load
            Balance, is not shown; its values remain in modelfactors.csv.
        </p>
        """

    analysis_focus_html = """
    <div class="analysis-scope-note execution-domains-focus">
        <h3>Analysis focus</h3>

        <p>
            The Heterogeneous Model view identifies where
            accelerator-related inefficiencies manifest across host
            execution, the accelerator offload path, and device execution.
        </p>

        {runtime_model_note}
    </div>
    """.format(runtime_model_note=runtime_model_note)

    return """
    <section
        class="execution-domains-analysis"
        aria-label="Heterogeneous Model"
    >
        <style>
        /* Compact indicator tables, as the efficiency tables. */
        .gpu-assessment-card {{
            display: inline-block;
            max-width: 100%;
        }}
        .gpu-assessment-indicators {{
            width: auto;
        }}
        .gpu-assessment-indicators th,
        .gpu-assessment-indicators td {{
            text-align: center;
            padding: 6px 8px;
        }}
        .gpu-assessment-indicators th:first-child,
        .gpu-assessment-indicators td:first-child {{
            text-align: left;
            padding-right: 24px;
        }}
        .cm-factor-link {{
            margin-left: 8px;
            text-decoration: none;
            color: #257de0;
        }}
        .cm-factor-link::after {{
            content: "\\2197";
        }}
        .gpu-assessment-heading {{
            margin: 18px 0 4px;
        }}
        </style>
        <script>
        window["metricInfo_execution-domains"] = {info_json};
        </script>

        {guidance_html}

        {trace_header_note}


        <section
            class="execution-domain-block execution-domain-device"
            aria-label="Device execution domain"
        >
            {traditional_device_html}
            <div
                class="metric-table-card"
                data-efficiency-export
                data-export-name="execution-domains-device"
                data-export-group="execution-domains"
                data-export-domain="device"
                data-export-columns="{trace_column_description}"
            >
                {device_table_html}
            </div>
            {comm_kernels_html}

        </section>

        <section
            class="execution-domain-block execution-domain-host"
            aria-label="Host execution domain"
        >
            <div
                class="metric-table-card"
                data-efficiency-export
                data-export-name="execution-domains-host"
                data-export-group="execution-domains"
                data-export-domain="host"
                data-export-columns="{trace_column_description}"
            >
            {host_table_html}
            </div>

        </section>

        {efficiency_scale_html}

        {analysis_focus_html}
    </section>
    """.format(
        info_json=info_json,
        efficiency_scale_html=efficiency_scale_html,
        trace_header_note=trace_header_note,
        guidance_html=guidance_html,
        trace_column_description=html.escape(trace_column_description, quote=True,),        
        host_table_html=host_table_html,
        device_table_html=device_table_html,
        traditional_device_html=traditional_device_html,
        comm_kernels_html=comm_kernels_html,
        analysis_focus_html=analysis_focus_html,
    )


def _build_metric_tree_heatmap_section(
        metric_keys,
        metric_info,
        metric_sources,
        trace_list,
        trace_labels,
        title,
        section_id,
        tree_kind=None,
        trace_header_note="",
        trace_column_description="",
        runtime=None,
        runtime_family=None,
        show_efficiency_scale=True,
        header_label="Metric"):
    # Global Metrics deliberately stop at Communication Efficiency. Keep this
    # invariant here even if a caller supplies runtime-level metrics.
    
    
    if tree_kind in ("global", "global_gpu") or section_id == "global":
        excluded_runtime_metrics = {"serial_eff", "transfer_eff"}
        metric_keys = [
            key for key in metric_keys
            if key not in excluded_runtime_metrics
        ]
        metric_sources = {
            key: source for key, source in metric_sources.items()
            if key not in excluded_runtime_metrics
        }

    metric_knowledge = _build_metric_knowledge(
        metric_keys=metric_keys,
        runtime=runtime,
        runtime_family=runtime_family,
    )

    tree = []

    if tree_kind == "global":
        tree = GLOBAL_TREE
    elif tree_kind == "global_gpu":
        tree = GLOBAL_GPU_TREE
    elif tree_kind == "hybrid":
        tree = HYBRID_TREE
    elif tree_kind == "talp":
        tree = TALP_TREE
    elif tree_kind == "host":
        tree = HOST_TREE
    elif tree_kind == "device":
        tree = DEVICE_TREE
    elif tree_kind == "runtime_global":
        tree = GLOBAL_PARALLEL_TREE
    elif tree_kind == "runtime_mpi":
        tree = MPI_RUNTIME_TREE
    elif tree_kind == "runtime_inner":
        tree = INNER_RUNTIME_TREE
    elif tree_kind == "runtime_device":
        tree = DEVICE_RUNTIME_TREE
    elif tree_kind == "openmp":
        tree = OPENMP_TREE
    elif tree_kind == "scalability":
        tree = SCALABILITY_TREE

    efficiency_table_html = _build_efficiency_table_html(
        metric_keys=metric_keys,
        metric_info=metric_info,
        metric_sources=metric_sources,
        trace_list=trace_list,
        trace_labels=trace_labels,
        section_id=section_id,
        tree=tree,
        metric_knowledge=metric_knowledge,
        header_label=header_label,
    )

    if show_efficiency_scale:
        efficiency_scale_html = _build_efficiency_scale_html()
    else:
        efficiency_scale_html = ""

    info_json = _metric_info_json(
        metric_keys,
        metric_info,
        metric_knowledge,
    )

    return """
    <script>
    window["metricInfo_{section_id}"] = {info_json};
    </script>

    {trace_header_note}


    <div
        class="metric-table-card"
        data-efficiency-export
        data-export-name="{section_id}"
        data-export-columns="{trace_column_description}"
    >
        {efficiency_table_html}
    </div>

    {efficiency_scale_html}
    """.format(
        section_id=section_id,
        info_json=info_json,
        efficiency_scale_html=efficiency_scale_html,
        trace_header_note=trace_header_note,
        trace_column_description=html.escape(
            trace_column_description,
            quote=True,),        
        efficiency_table_html=efficiency_table_html,
    )


def _has_mode(trace_mode, trace_list, token):
    for trace in trace_list:
        if token in trace_mode[trace]:
            return True
    return False


def _report_execution_model(trace_mode, trace_list, metrics_result):
    is_hybrid = metrics_result.get("kind") == "hybrid"

    has_mpi = _has_mode(trace_mode, trace_list, "MPI")
    has_omp = _has_mode(trace_mode, trace_list, "OpenMP")
    has_cuda = _has_mode(trace_mode, trace_list, "CUDA")
    has_hip = _has_mode(trace_mode, trace_list, "HIP")

    has_gpu = has_cuda or has_hip

    # nsys2prv traces: the Runtime Model (Application Efficiency over the
    # Host units and the devices together, and the Hybrid MPI+X levels) is not shown in the report; the Heterogeneous Model
    # (Host/Device) is the model for these traces. The values are still
    # written to modelfactors.csv. Decision 2026-12-02, until the model of
    # nsys2prv traces is more robust.
    has_nsys2prv = any(
        is_nsys2prv_mode(trace_mode.get(trace, ""))
        for trace in trace_list
    )

    return {
        "is_hybrid": is_hybrid,
        "show_runtime_model": not has_nsys2prv,
        # The composed MPI+X Parallel Runtime Model needs an MPI level. GPU
        # applications without MPI (e.g. CUDA with a serial host) use the
        # single-runtime model over the host threads and the devices.
        "runtime_model_hybrid": is_hybrid and has_mpi,
        "has_mpi": has_mpi,
        "has_omp": has_omp,
        "has_cuda": has_cuda,
        "has_hip": has_hip,
        "has_gpu": has_gpu,
    }


def _metric_family(metric_key, label=""):
    label_lower = label.lower()
    key = metric_key.lower()

    if "cuda" in label_lower:
        return "cuda"

    if "openmp" in label_lower:
        return "openmp"

    if key == "dev_offload_eff":
        return "host"

    if "mpi " in label_lower or key.startswith("mpi_"):
        return "mpi"

    if "host " in label_lower or key.startswith("host_"):
        return "host"

    if "device " in label_lower or key.startswith("dev_"):
        return "device"

    return "global"

def _hex_to_rgb(hex_color):
    hex_color = hex_color.lstrip("#")
    return tuple(
        int(hex_color[i:i + 2], 16)
        for i in (0, 2, 4)
    )


def _rgb_to_hex(rgb):
    return "#{:02x}{:02x}{:02x}".format(
        int(round(rgb[0])),
        int(round(rgb[1])),
        int(round(rgb[2])),
    )


def _interpolate_color(color_a, color_b, fraction):
    fraction = max(0.0, min(1.0, fraction))

    rgb_a = _hex_to_rgb(color_a)
    rgb_b = _hex_to_rgb(color_b)

    rgb = tuple(
        a + (b - a) * fraction
        for a, b in zip(rgb_a, rgb_b)
    )

    return _rgb_to_hex(rgb)


def _threshold_data_attrs(value, thresholds=None):
    """Attributes read by the report script to recolor a value cell when
    the viewer changes the thresholds."""
    if value is None:
        return ""

    if thresholds is None:
        thresholds = _default_metric_thresholds()

    return (
        " data-value='{:.10f}' data-critical='{:g}' "
        "data-attention='{:g}' data-reference='{:g}'".format(
            value,
            float(thresholds.critical),
            float(thresholds.attention),
            float(thresholds.reference),
        )
    )


def _metric_value_class(value, thresholds=None):
    if thresholds is None:
        thresholds = _default_metric_thresholds()

    if value is None:
        return "metric-unavailable"

    if value > thresholds.reference:
        return "metric-above-reference"

    if value < thresholds.critical:
        return "metric-critical"

    if value < thresholds.attention:
        return "metric-warning"

    return "metric-good"


def _metric_name_html(metric_key, metric_info, depth=0, workload_mark=True):
    info = metric_info.get(metric_key, {})
    raw_label = info.get("label", metric_key)

    family = _metric_family(metric_key, raw_label)
    clean_label = _clean_metric_label(raw_label)

    if depth == 0:
        display_label = "<strong>{}</strong>".format(
            html.escape(clean_label)
        )
    else:
        display_label = "↳ {}".format(
            html.escape(clean_label)
        )

    return (
        "<td class='metric-name-cell metric-family-{family}' "
        "style='--metric-depth: {depth};'>"
        "{label}{mark}"
        "</td>"
    ).format(
        family=family,
        depth=depth,
        label=display_label,
        mark=_workload_mark_html(metric_key) if workload_mark else "",
    )


def _build_metric_depth_map(tree):
    """Return metric hierarchy depth from a metric tree."""
    depth_map = {}

    def visit(node, depth):
        metric = node["metric"]
        depth_map[metric] = depth

        for child in node.get("children", []):
            visit(child, depth + 1)

    for root in tree:
        visit(root, 0)

    return depth_map


def _collect_metric_reference(
        reference_registry,
        metric_keys,
        metric_info,
        runtime=None,
        runtime_family=None):
    """
    Collect semantic metric information used by the printable
    Metric Reference appendix.

    Semantic information comes from definitions.yaml through the
    PerformanceKnowledgeProvider. metric_info is used only for the
    presentation label shown in the report.
    """

    for metric_key in metric_keys:
        info = metric_info.get(
            metric_key,
            {}
        )

        try:
            knowledge = KNOWLEDGE_PROVIDER.get(
                metric_key,
                runtime=runtime,
                runtime_family=runtime_family,
            )
        except (KeyError, ValueError):
            continue

        label = _clean_metric_label(
            info.get(
                "label",
                knowledge.name,
            )
        )

        normalized_label = " ".join(
            label.lower().split()
        )

        if normalized_label in reference_registry:
            continue

        reference_registry[
            normalized_label
        ] = {
            "label": label,

            # Temporary compatibility with current PDF renderer.
            "meaning": knowledge.definition,

            "definition": knowledge.definition,
            "formula": knowledge.formula.get(
                "text",
                "",
            ),
            "typical_causes": list(
                knowledge.typical_causes
            ),
        }


def _build_metric_reference_appendix_html(metric_reference):
    """Build the printable metric-reference appendix."""

    if not metric_reference:
        return ""

    lines = [
        '<section class="print-appendix print-page-section">',
        '<header class="print-section-header">',
        '<h2>Appendix A — Metric Reference</h2>',
        '<p class="print-section-description">',
            'This appendix provides the static reference for the metrics used in '
            'the report. Each entry summarizes the metric definition, formulation, '
            'and typical performance issues. Use it together with the metric hierarchy '
            'in the analysis sections to interpret values requiring closer investigation.'
        '</p>',
        '</header>',
        '<div class="metric-reference-list">',
    ]

    for item in metric_reference.values():

        lines.append(
            '<article class="metric-reference-card">'
        )

        lines.append(
            '<h3 class="metric-reference-name">{}</h3>'.format(
                html.escape(item["label"])
            )
        )

        # --------------------------------------------------
        # Definition
        # --------------------------------------------------

        lines.append(
            '<div class="metric-reference-field">'
            '<div class="metric-reference-label">'
            'Definition'
            '</div>'
            '<div class="metric-reference-value">{}</div>'
            '</div>'.format(
                html.escape(
                    item["definition"]
                )
            )
        )

        # --------------------------------------------------
        # Formula
        # --------------------------------------------------

        formula = item.get(
            "formula",
            "",
        )

        if formula:
            lines.append(
                '<div class="metric-reference-field">'
                '<div class="metric-reference-label">'
                'Formula'
                '</div>'
                '<div class="metric-reference-value '
                'metric-reference-formula">'
                '{}</div>'
                '</div>'.format(
                    html.escape(formula)
                )
            )

        # --------------------------------------------------
        # Typical causes
        # --------------------------------------------------

        typical_causes = item.get(
            "typical_causes",
            [],
        )

        if typical_causes:
            lines.append(
                '<div class="metric-reference-field">'
                '<div class="metric-reference-label">'
                'Typical performance issues'
                '</div>'
                '<ul class="metric-reference-causes">'
            )

            for cause in typical_causes:
                lines.append(
                    '<li>{}</li>'.format(
                        html.escape(cause)
                    )
                )

            lines.append(
                '</ul>'
                '</div>'
            )

        lines.append(
            '</article>'
        )

    lines.extend([
        '</div>',
        '</section>',
    ])

    return "\n".join(lines)


def _build_printable_execution_domains_guidance_html():
    """Explain how to interpret Host and Device execution domains."""

    return """
    <div class="print-guidance-note">
        <h3>How to read this analysis</h3>

        <p>
            Use this section to identify <strong>where accelerator-related
            inefficiencies manifest</strong>. Analyze the
            <strong>Host</strong> and <strong>Device</strong> domains
            separately and compare their behavior across the analyzed
            configurations.
        </p>

        <p>
            Host and Device are <strong>complementary execution domains</strong>,
            not components of a common multiplicative efficiency model.
            Therefore, <strong>Host Global Efficiency</strong> and
            <strong>Device Global Efficiency</strong> are independent
            top-level metrics for their respective domains and must not be
            multiplied to obtain the application Global Efficiency.
        </p>

        <p>
            In the <strong>Device</strong> domain, follow Device Global
            Efficiency toward Device Parallel Efficiency and Device
            Computation Scalability. Device Parallel Efficiency separates
            workload imbalance, device communication, and orchestration
            effects.
        </p>

        <p>
            In the <strong>Host</strong> domain, follow Host Global Efficiency
            toward Host Parallel Efficiency and Host Computation Scalability.
            Host Parallel Efficiency distinguishes losses associated with
            host-side parallel execution from losses in supplying work to the
            accelerator through Offloading Efficiency.
        </p>
    </div>
    """


def _build_printable_execution_domains_section(
        host_metric_keys,
        device_metric_keys,
        host_sources,
        device_sources,
        trace_list,
        trace_labels,
        trace_column_description,
        section_number,
        comm_kernels=None,
        notes_html="",
        device_factors=None):
    """Build one combined Host + Device printable analysis. With a
    user-defined workload, the traditional Device table comes first."""

    all_metric_keys = (
        list(host_metric_keys)
        + list(device_metric_keys)
    )

    metric_knowledge = _build_metric_knowledge(
        metric_keys=all_metric_keys,
    )

    # --------------------------------------------------
    # Host table
    # --------------------------------------------------

    host_table_html = _build_efficiency_table_html(
        metric_keys=host_metric_keys,
        metric_info=TALP_METRIC_INFO,
        metric_sources=host_sources,
        trace_list=trace_list,
        trace_labels=trace_labels,
        section_id="print-execution-domains",
        tree=HOST_TREE,
        header_label=HOST_DOMAIN,
        printable=True,
        metric_knowledge=metric_knowledge,
    )

    # --------------------------------------------------
    # Device table
    # --------------------------------------------------

    comm_kernels_html = _build_comm_kernels_note_html(
        comm_kernels or {}, trace_list, trace_labels) + notes_html

    traditional_sources = _traditional_device_sources(
        device_sources, device_factors)

    device_table_html = _build_efficiency_table_html(
        metric_keys=device_metric_keys,
        metric_info=TALP_METRIC_INFO,
        metric_sources=device_sources,
        trace_list=trace_list,
        trace_labels=trace_labels,
        section_id="print-execution-domains",
        tree=DEVICE_TREE,
        header_label=(DEVICE_DOMAIN + " (workload-adjusted)"
                      if traditional_sources else DEVICE_DOMAIN),
        printable=True,
        metric_knowledge=metric_knowledge,
    )

    if traditional_sources:
        device_table_html = (
            _build_efficiency_table_html(
                metric_keys=device_metric_keys,
                metric_info=TALP_METRIC_INFO,
                metric_sources=traditional_sources,
                trace_list=trace_list,
                trace_labels=trace_labels,
                section_id="print-execution-domains",
                tree=DEVICE_TREE,
                header_label=DEVICE_DOMAIN + " (traditional)",
                printable=True,
                metric_knowledge=metric_knowledge,
                workload_adjusted=False,
            )
            + "\n</div>\n<div class=\"print-metric-results metric-table-card\">\n"
            + device_table_html
        )

    
    guidance_html = (
        _build_printable_execution_domains_guidance_html()
    )


    return """
    <section
        class="print-metric-section
               print-page-section
               print-execution-domains"
    >
        <header class="print-section-header">

            <h2>{section_number} Heterogeneous Model</h2>
        </header>
        
        {guidance_html}
        
        <p class="trace-header-note">
            <b>Trace columns:</b>
            <code>{trace_column_description}</code>
        </p>

        <div class="print-metric-results metric-table-card">
            {device_table_html}
        </div>
        {comm_kernels_html}

        <div class="print-metric-results metric-table-card">
            {host_table_html}
        </div>

    </section>
    """.format(
        guidance_html=guidance_html,
        host_table_html=host_table_html,
        device_table_html=device_table_html,
        comm_kernels_html=comm_kernels_html,
        trace_column_description=html.escape(
            trace_column_description
        ),
        section_number=section_number,
    )


def _build_printable_scaling_guidance_html():
    """Explain how to interpret the printable Scaling analysis."""

    return """
    <div class="print-guidance-note">
        <h3>How to read this analysis</h3>

        <p>
            Use this section to understand <strong>how performance and
            efficiency evolve as resources or execution configurations
            change</strong>. Start with the scaling model and compare measured
            Speedup and Efficiency with the ideal behavior defined by the
            selected scaling model.
        </p>

        <p>
            Scalability metrics are computed relative to a
            <strong>reference execution</strong>. A value of
            <strong>100%</strong> indicates no change relative to the
            reference for that scalability factor, values below 100%
            indicate degradation, and values above 100% indicate improvement
            relative to the reference.
        </p>

        <p>
            Continue with the efficiency-factor trends to identify which
            metrics <strong>degrade, remain stable, or improve</strong> as
            the application scales. A degrading factor indicates where
            scalability loss becomes visible, but does not by itself
            establish the underlying root cause.
        </p>

        <p>
            For hybrid and accelerator applications, runtime and
            execution-domain trends provide complementary perspectives:
            runtime trends show how the active parallel runtimes contribute
            to scaling, while Host and Device trends show where
            accelerator-related scalability effects manifest.
        </p>
    </div>
    """

def _build_printable_io_section(
        other_metrics,
        trace_list,
        trace_labels,
        trace_column_description,
        section_number):
    """Build the printable File I/O Metrics analysis."""

    metric_keys = list(IO_ORDER)

    metric_sources = {
        metric_key: other_metrics
        for metric_key in metric_keys
    }

    filtered_keys = _filter_available_metric_keys(
        metric_keys,
        metric_sources,
        trace_list,
    )

    if not filtered_keys:
        return ""

    table_html = _build_efficiency_table_html(
        metric_keys=filtered_keys,
        metric_info=IO_METRIC_INFO,
        metric_sources=metric_sources,
        trace_list=trace_list,
        trace_labels=trace_labels,
        section_id="print-io-metrics",
        header_label="I/O",
        tree=IO_TREE,
        # Stricter I/O thresholds (definitions.yaml) for the cell colors.
        metric_knowledge=_build_metric_knowledge(
            metric_keys=filtered_keys,
        ),
        printable=True,
    )

    scope_note_html = """
    <div class="analysis-scope-note">
        <h3>Analysis focus</h3>

        <p>
            I/O Metrics provide complementary information about the
            contribution and distribution of File I/O activity in the
            measured execution.
        </p>

        <p>
            These metrics are reported independently from the hierarchical
            performance-efficiency model: I/O Efficiency is decomposed into
            Data Access and File Management Efficiency, but it is not a
            factor of Global Efficiency.
        </p>
    </div>
    """

    trend_html = ""

    if len(trace_list) > 1:
        trend_html = _build_metric_trend_plot_html(
            metric_keys=filtered_keys,
            metric_info=IO_METRIC_INFO,
            metric_sources=metric_sources,
            trace_list=trace_list,
            trace_labels=trace_labels,
            title="I/O Efficiency Trends",
            description=(
                "Compare how I/O Efficiency and its Data Access and File "
                "Management factors evolve across the analyzed execution "
                "configurations."
            ),
            x_axis_title=trace_column_description,
            y_axis_title="Efficiency (%)",
            bounded_percentage=True,
            printable=True,
        )

    return """
    <section
        class="print-metric-section
               print-page-section
               print-io-analysis"
    >
        <header class="print-section-header">
            <h2>{section_number} I/O Analysis</h2>

            <p class="print-section-description">
                I/O Efficiency and its Data Access and File Management
                factors for the analyzed execution.
            </p>
        </header>

        {scope_note_html}

        <p class="trace-header-note">
            <b>Trace columns:</b>
            <code>{trace_column_description}</code>
        </p>

        <div class="print-metric-results metric-table-card">
            {table_html}
        </div>

        {trend_html}

        {diagnostics_html}

    </section>
    """.format(
        section_number=section_number,
        scope_note_html=scope_note_html,
        trace_column_description=html.escape(
            trace_column_description
        ),
        table_html=table_html,
        diagnostics_html=_build_io_diagnostics_card_html(
            other_metrics,
            trace_list,
            trace_labels,
            printable=True,
        ) + _build_io_operations_card_html(
            other_metrics,
            trace_list,
            trace_labels,
            printable=True,
        ) + _build_io_request_sizes_card_html(
            other_metrics,
            trace_list,
            trace_labels,
            printable=True,
        ) + _build_io_files_card_html(
            other_metrics,
            trace_list,
            trace_labels,
            printable=True,
        ),
        trend_html=trend_html,
    )


def _build_printable_scaling_section(
        scalability_data,
        mod_factors,
        hybrid_factors,
        hyb_comm_omp_factors,
        metrics_result,
        model,
        inner_model,
        hybrid_metric_info,
        trace_list,
        trace_labels,
        trace_column_description,
        cmdl_args,
        section_number):
    """
    Build the first printable Scaling section.

    This initial version includes only the scaling model and the
    Speedup/Efficiency trends so that PDF rendering can be validated
    before adding the complete factor hierarchy.
    """

    if scalability_data is None:
        return ""

    scaling_model_html = _build_scaling_model_html(
        scalability_data.scaling_info
    )

    scaling_trends_html = _build_scaling_trends_section_html(
        scalability_data=scalability_data,
        trace_labels=trace_labels,
        configuration_description=trace_column_description,
    )

    # --------------------------------------------------
    # Global Efficiency
    # --------------------------------------------------

    global_efficiency_keys = [
        "global_eff",
        "parallel_eff",
        "comp_scale",
    ]

    global_efficiency_sources = {
        key: mod_factors
        for key in global_efficiency_keys
    }

    global_efficiency_trend_html = (
        _build_metric_trend_plot_html(
            metric_keys=global_efficiency_keys,
            metric_info=SIMPLE_METRIC_INFO,
            metric_sources=global_efficiency_sources,
            trace_list=trace_list,
            trace_labels=trace_labels,
            title="Global Efficiency",
            description=(
                "Compare the evolution of Global Efficiency, "
                "Parallel Efficiency, and Computation Scalability "
                "across the analyzed configurations."
            ),
            x_axis_title=trace_column_description,
            y_axis_title="Efficiency / Scalability (%)",
            bounded_percentage=False,
            printable=True,
        )
    )


    # --------------------------------------------------
    # Computation Scalability
    # --------------------------------------------------

    computation_scalability_keys = [
        "comp_scale",
        "ipc_scale",
        "inst_scale",
        "freq_scale",
    ]

    computation_scalability_sources = {
        key: mod_factors
        for key in computation_scalability_keys
    }

    computation_scalability_trend_html = (
        _build_metric_trend_plot_html(
            metric_keys=computation_scalability_keys,
            metric_info=SIMPLE_METRIC_INFO,
            metric_sources=computation_scalability_sources,
            trace_list=trace_list,
            trace_labels=trace_labels,
            title="Computation Scalability",
            description=(
                "Compare Computation Scalability and its available "
                "IPC, Instruction, and Frequency components across "
                "the analyzed configurations."
            ),
            x_axis_title=trace_column_description,
            y_axis_title="Scalability (%)",
            bounded_percentage=False,
            printable=True,
        )
    )


    # --------------------------------------------------
    # Parallel Efficiency
    # --------------------------------------------------

    parallel_efficiency_keys = [
        "parallel_eff",
        "load_balance",
        "comm_eff",
    ]

    parallel_efficiency_sources = {
        key: mod_factors
        for key in parallel_efficiency_keys
    }

    parallel_efficiency_trend_html = (
        _build_metric_trend_plot_html(
            metric_keys=parallel_efficiency_keys,
            metric_info=SIMPLE_METRIC_INFO,
            metric_sources=parallel_efficiency_sources,
            trace_list=trace_list,
            trace_labels=trace_labels,
            title="Parallel Efficiency",
            description=(
                "Compare Parallel Efficiency with Load Balance and Communication "
                "Efficiency to identify which factor dominates its evolution "
                "across the analyzed configurations."
            ),
            x_axis_title=trace_column_description,
            printable=True,
        )
    )

    # --------------------------------------------------
    # Hybrid runtime trends
    # --------------------------------------------------

    parallel_runtime_trend_html = ""
    mpi_parallel_efficiency_trend_html = ""
    inner_parallel_efficiency_trend_html = ""
    mpi_communication_trend_html = ""
    openmp_communication_trend_html = ""
    openmp_runtime_trend_html = ""

    host_global_trend_html = ""
    host_parallel_trend_html = ""

    device_global_trend_html = ""
    device_parallel_trend_html = ""


    if model["runtime_model_hybrid"]:

        parallel_runtime_keys = [
            "hybrid_eff",
            "mpi_parallel_eff",
            "omp_parallel_eff",
        ]

        parallel_runtime_sources = {
            key: hybrid_factors
            for key in parallel_runtime_keys
        }

        parallel_runtime_trend_html = (
            _build_metric_trend_plot_html(
                metric_keys=parallel_runtime_keys,
                metric_info=hybrid_metric_info,
                metric_sources=parallel_runtime_sources,
                trace_list=trace_list,
                trace_labels=trace_labels,
                title="Parallel Runtime Contribution",
                description=(
                    "Compare the runtime-specific Parallel Efficiency "
                    "contributions to identify which active runtime most "
                    "strongly influences the evolution of the overall "
                    "Hybrid Parallel Efficiency."
                ),
                x_axis_title=trace_column_description,
                bounded_percentage=False,
                printable=True,
            )
        )

        # MPI Parallel Efficiency

        mpi_parallel_efficiency_keys = [
            "mpi_parallel_eff",
            "mpi_load_balance",
            "mpi_comm_eff",
        ]

        mpi_parallel_efficiency_sources = {
            key: hybrid_factors
            for key in mpi_parallel_efficiency_keys
        }

        mpi_parallel_efficiency_trend_html = (
            _build_metric_trend_plot_html(
                metric_keys=mpi_parallel_efficiency_keys,
                metric_info=hybrid_metric_info,
                metric_sources=mpi_parallel_efficiency_sources,
                trace_list=trace_list,
                trace_labels=trace_labels,
                title="MPI Parallel Efficiency",
                description=(
                    "Analyze the evolution of MPI Parallel Efficiency "
                    "through its Load Balance and Communication Efficiency "
                    "components."
                ),
                x_axis_title=trace_column_description,
                printable=True,
            )
        )

        # Inner Parallel Efficiency 
        inner_parallel_efficiency_keys = [
            "omp_parallel_eff",
            "omp_load_balance",
            "omp_comm_eff",
        ]

        inner_parallel_efficiency_sources = {
            key: hybrid_factors
            for key in inner_parallel_efficiency_keys
        }

        inner_parallel_efficiency_trend_html = (
            _build_metric_trend_plot_html(
                metric_keys=inner_parallel_efficiency_keys,
                metric_info=hybrid_metric_info,
                metric_sources=inner_parallel_efficiency_sources,
                trace_list=trace_list,
                trace_labels=trace_labels,
                title="{} Parallel Efficiency".format(
                    inner_model
                ),
                description=(
                    "Analyze the evolution of {0} Parallel Efficiency "
                    "through its Load Balance and Communication Efficiency "
                    "components."
                ).format(
                    inner_model
                ),
                x_axis_title=trace_column_description,
                bounded_percentage=False,
                printable=True,
            )
        )

        # MPI Communication Efficiency

        mpi_communication_keys = [
            "mpi_comm_eff",
            "serial_eff",
            "transfer_eff",
        ]

        mpi_communication_sources = {
            key: hybrid_factors
            for key in mpi_communication_keys
        }

        mpi_communication_trend_html = (
            _build_metric_trend_plot_html(
                metric_keys=mpi_communication_keys,
                metric_info=hybrid_metric_info,
                metric_sources=mpi_communication_sources,
                trace_list=trace_list,
                trace_labels=trace_labels,
                title="MPI Communication Efficiency",
                description=(
                    "Analyze the evolution of MPI Communication Efficiency "
                    "through its Serialization and Transfer Efficiency "
                    "components."
                ),
                x_axis_title=trace_column_description,
                printable=True,
            )
        )

        # OpenMP Communication Efficiency

        if (
            inner_model == "OpenMP"
            and cmdl_args.hyb_mpiomp
        ):

            openmp_communication_keys = [
                "omp_comm_eff",
                "omp_serial_eff",
                "omp_transfer_eff",
            ]

            openmp_communication_sources = {
                "omp_comm_eff": hybrid_factors,
                "omp_serial_eff": hyb_comm_omp_factors,
                "omp_transfer_eff": hyb_comm_omp_factors,
            }

            openmp_communication_trend_html = (
                _build_metric_trend_plot_html(
                    metric_keys=openmp_communication_keys,
                    metric_info=hybrid_metric_info,
                    metric_sources=openmp_communication_sources,
                    trace_list=trace_list,
                    trace_labels=trace_labels,
                    title="OpenMP Communication Efficiency",
                    description=(
                        "Analyze the evolution of OpenMP Communication "
                        "Efficiency through its Serialization and Transfer "
                        "Efficiency components."
                    ),
                    x_axis_title=trace_column_description,
                    bounded_percentage=False,
                    printable=True,
                )
            )

    # --------------------------------------------------
    # OpenMP Runtime-Specific Efficiency
    # --------------------------------------------------

    if (
        model["has_omp"]
        and "omp_talp_factors" in metrics_result
    ):
        omp_talp_factors = metrics_result[
            "omp_talp_factors"
        ]

        openmp_runtime_sources = {
            key: omp_talp_factors
            for key in OPENMP_ORDER
        }

        openmp_runtime_trend_html = (
            _build_metric_trend_plot_html(
                metric_keys=OPENMP_ORDER,
                metric_info=OPENMP_METRIC_INFO,
                metric_sources=openmp_runtime_sources,
                trace_list=trace_list,
                trace_labels=trace_labels,
                title="OpenMP Runtime-Specific Efficiency",
                description=(
                    "Analyze OpenMP Parallel Efficiency through its "
                    "Serial Efficiency, Region Load Balance, and "
                    "Scheduling Efficiency components across the "
                    "analyzed configurations."
                ),
                x_axis_title=trace_column_description,
                printable=True,
            )
        ) 

    # --------------------------------------------------
    # Host Execution Domain
    # --------------------------------------------------

    if (
        model["has_gpu"]
        and "host_factors" in metrics_result
    ):

        host_factors = metrics_result[
            "host_factors"
        ]

        # Host Global Efficiency

        host_global_keys = [
            "host_global_eff",
            "host_parallel_eff",
            "host_comp_scale",
        ]

        host_global_sources = {
            key: host_factors
            for key in host_global_keys
        }

        host_global_trend_html = (
            _build_metric_trend_plot_html(
                metric_keys=host_global_keys,
                metric_info=TALP_METRIC_INFO,
                metric_sources=host_global_sources,
                trace_list=trace_list,
                trace_labels=trace_labels,
                title="Host Global Efficiency",
                description=(
                    "Compare Host Global Efficiency with Host Parallel "
                    "Efficiency and Host Computation Scalability across "
                    "the analyzed configurations."
                ),
                x_axis_title=trace_column_description,
                y_axis_title="Efficiency / Scalability (%)",
                bounded_percentage=False,
                printable=True,
            )
        )

        # Host Parallel Efficiency

        host_parallel_keys = [
            "host_parallel_eff",
            "mpi_parallel_eff",
            "host_other_eff",
            "dev_offload_eff",
        ]

        host_parallel_sources = {
            key: host_factors
            for key in host_parallel_keys
        }

        host_parallel_trend_html = (
            _build_metric_trend_plot_html(
                metric_keys=host_parallel_keys,
                metric_info=TALP_METRIC_INFO,
                metric_sources=host_parallel_sources,
                trace_list=trace_list,
                trace_labels=trace_labels,
                title="Host Parallel Efficiency",
                description=(
                    "Compare Host Parallel Efficiency with MPI Parallel "
                    "Efficiency and Offloading Efficiency across "
                    "the analyzed configurations."
                ),
                x_axis_title=trace_column_description,
                printable=True,
            )
        )

    host_execution_domain_html = ""

    if host_global_trend_html or host_parallel_trend_html:
        host_execution_domain_html = (
            _build_scaling_analysis_group(
                title="Heterogeneous Model: Host",
                description=(
                    "Analyze how host-side efficiency factors evolve "
                    "across the analyzed configurations."
                ),
                content=(
                    host_global_trend_html
                    + host_parallel_trend_html
                ),
            )
        )

    # --------------------------------------------------
    # Device Execution Domain
    # --------------------------------------------------

    if (
        model["has_gpu"]
        and "device_factors" in metrics_result
    ):

        device_factors = metrics_result[
            "device_factors"
        ]

        # Device Global Efficiency

        device_global_keys = [
            "dev_global_eff",
            "dev_parallel_eff",
            "dev_comp_scale",
        ]

        device_global_sources = {
            key: device_factors
            for key in device_global_keys
        }

        device_global_trend_html = (
            _build_metric_trend_plot_html(
                metric_keys=device_global_keys,
                metric_info=TALP_METRIC_INFO,
                metric_sources=device_global_sources,
                trace_list=trace_list,
                trace_labels=trace_labels,
                title="Device Global Efficiency",
                description=(
                    "Compare Device Global Efficiency with Device Parallel "
                    "Efficiency and Device Computation Scalability across "
                    "the analyzed configurations."
                ),
                x_axis_title=trace_column_description,
                y_axis_title="Efficiency / Scalability (%)",
                bounded_percentage=False,
                printable=True,
            )
        )

        # Device Parallel Efficiency

        device_parallel_keys = [
            "dev_parallel_eff",
            "dev_load_balance",
            "dev_comm_eff",
            "dev_orches_eff",
        ]

        device_parallel_sources = {
            key: device_factors
            for key in device_parallel_keys
        }

        device_parallel_trend_html = (
            _build_metric_trend_plot_html(
                metric_keys=device_parallel_keys,
                metric_info=TALP_METRIC_INFO,
                metric_sources=device_parallel_sources,
                trace_list=trace_list,
                trace_labels=trace_labels,
                title="Device Parallel Efficiency",
                description=(
                    "Compare Device Parallel Efficiency with Device Load "
                    "Balance, Device Communication Efficiency, and Device "
                    "Orchestration Efficiency across the analyzed "
                    "configurations."
                ),
                x_axis_title=trace_column_description,
                printable=True,
            )
        )

    device_execution_domain_html = ""

    if device_global_trend_html or device_parallel_trend_html:
        device_execution_domain_html = (
            _build_scaling_analysis_group(
                title="Heterogeneous Model: Device",
                description=(
                    "Analyze how device-side efficiency factors evolve "
                    "across the analyzed configurations."
                ),
                content=(
                    device_global_trend_html
                    + device_parallel_trend_html
                ),
            )
        )



    # nsys2prv traces: the Application-model and runtime trends belong to
    # the Runtime Model, which is not shown.
    if not model["show_runtime_model"]:
        global_efficiency_trend_html = ""
        computation_scalability_trend_html = ""
        parallel_efficiency_trend_html = ""
        parallel_runtime_trend_html = ""
        mpi_parallel_efficiency_trend_html = ""
        inner_parallel_efficiency_trend_html = ""
        mpi_communication_trend_html = ""
        openmp_communication_trend_html = ""
        openmp_runtime_trend_html = ""

    guidance_html = _build_printable_scaling_guidance_html()

    return """
    <section
        class="print-scaling-section print-page-section"
    >
    <div class="print-section-intro">
        <header class="print-section-header">
            <h2>{section_number} Scaling</h2>
        </header>

        {guidance_html}
    </div>

        {scaling_model_html}

        {scaling_trends_html}

        {global_efficiency_trend_html}

        {computation_scalability_trend_html}

        {parallel_efficiency_trend_html}

        {parallel_runtime_trend_html}

        {mpi_parallel_efficiency_trend_html}

        {inner_parallel_efficiency_trend_html}

        {mpi_communication_trend_html}

        {openmp_communication_trend_html}

        {openmp_runtime_trend_html}

        {device_execution_domain_html}

        {host_execution_domain_html}

    </section>
    """.format(
        guidance_html=guidance_html,
        scaling_model_html=scaling_model_html,
        scaling_trends_html=scaling_trends_html,
        global_efficiency_trend_html=global_efficiency_trend_html,
        computation_scalability_trend_html=(
            computation_scalability_trend_html
        ),
        parallel_efficiency_trend_html=parallel_efficiency_trend_html,
        parallel_runtime_trend_html=parallel_runtime_trend_html,
        mpi_parallel_efficiency_trend_html=(mpi_parallel_efficiency_trend_html),
        inner_parallel_efficiency_trend_html=(inner_parallel_efficiency_trend_html),
        mpi_communication_trend_html=mpi_communication_trend_html,
        openmp_communication_trend_html=openmp_communication_trend_html,
        openmp_runtime_trend_html=openmp_runtime_trend_html,
        host_execution_domain_html=host_execution_domain_html,
        device_execution_domain_html=device_execution_domain_html,
        section_number=section_number,
    )

def _build_printable_metric_section(
        metric_keys,
        metric_info,
        metric_sources,
        trace_list,
        trace_labels,
        title,
        tree,
        trace_header_note="",
        trace_column_description="",
        scope_note_html="",
        section_kicker="Performance analysis",
        section_description="",
        header_label="Metric"):
    """Build one analytical section for the printable report.

    Metric definitions are intentionally excluded.  They are collected by the
    caller and rendered once in Appendix A.
    """

    # Keep Serialization and Transfer exclusively in runtime-model sections.
    if tree in (GLOBAL_TREE, GLOBAL_GPU_TREE):
        excluded_runtime_metrics = {"serial_eff", "transfer_eff"}
        metric_keys = [
            key for key in metric_keys
            if key not in excluded_runtime_metrics
        ]
        metric_sources = {
            key: source for key, source in metric_sources.items()
            if key not in excluded_runtime_metrics
        }

    efficiency_table_html = _build_efficiency_table_html(
        metric_keys=metric_keys,
        metric_info=metric_info,
        metric_sources=metric_sources,
        trace_list=trace_list,
        trace_labels=trace_labels,
        section_id="print",
        tree=tree,
        printable=True,
        header_label=header_label,
    )

    description_html = ""
    if section_description:
        description_html = (
            '<p class="print-section-description">{}</p>'.format(
                html.escape(section_description)
            )
        )

    return """
    <section class="print-metric-section print-page-section">
        <header class="print-section-header">
            <h2>{title}</h2>
            {description_html}
        </header>

        {scope_note_html}

        <p class="trace-header-note">
            <b>Trace columns:</b>
            <code>{trace_column_description}</code>
        </p>

        <div class="print-metric-results metric-table-card">
            {efficiency_table_html}
        </div>
        
    </section>
    """.format(
        section_kicker=html.escape(section_kicker),
        title=html.escape(title),
        description_html=description_html,
        trace_header_note=trace_header_note,
        trace_column_description=html.escape(
            trace_column_description
        ),
        scope_note_html=scope_note_html,
        efficiency_table_html=efficiency_table_html,
    )


def _build_efficiency_table_html( metric_keys, metric_info, metric_sources,
                                trace_list, trace_labels, section_id,
                                tree=None, printable=False,
                                metric_knowledge=None, header_label="Metric",
                                workload_adjusted=True):

    """Build an interactive HTML efficiency metrics table.

    ``header_label`` names the table in the header of the metric column,
    usually the model (Application, Hybrid (MPI+CUDA), Device...).

    ``workload_adjusted=False``: a table of traditional values (computed
    without the workload ratio) next to the workload-adjusted one: no
    workload marks, and the Metric Details say that the ratio is 1."""

    depth_map = _build_metric_depth_map(tree or [])
    headers = trace_labels

    lines = []

    lines.append("<div class='efficiency-table-wrapper'>")
    lines.append("<table class='efficiency-table'>")

    # --------------------------------------------------
    # Header
    # --------------------------------------------------

    lines.append("<thead>")
    lines.append("<tr>")
    lines.append("<th class='metric-column-header'>{}</th>".format(
        html.escape(header_label or "Metric")))

    for header in headers:
        lines.append(
            "<th>{}</th>".format(_column_header_html(header))
        )

    lines.append("</tr>")
    lines.append("</thead>")

    # --------------------------------------------------
    # Body
    # --------------------------------------------------

    lines.append("<tbody>")

    for metric_key in metric_keys:
        dimmed = metric_key in _SCALING_CONTEXT["dimmed"]
        info = metric_info.get(metric_key, {})
        raw_label = info.get("label", metric_key)
        clean_label = _clean_metric_label(raw_label)

        source = metric_sources.get(metric_key, {})

        # Resolve the thresholds for this metric.
        knowledge = (
            metric_knowledge.get(metric_key)
            if metric_knowledge
            else None
        )

        thresholds = (
            knowledge.thresholds
            if knowledge is not None
            else _default_metric_thresholds()
        )

        lines.append("<tr>")

        # Metric name
        depth = depth_map.get(metric_key, 0)

        lines.append(
            _metric_name_html(
                metric_key,
                metric_info,
                depth=depth,
                workload_mark=workload_adjusted,
            )
        )

        # Metric Details of a traditional value: no workload ratio.
        scaling_note_attr = ""
        if (not workload_adjusted
                and metric_key in _SCALING_CONTEXT.get("notes", {})):
            scaling_note_attr = (
                " data-scaling-note='{}'".format(html.escape(
                    TRADITIONAL_SCALING_NOTE, quote=True)))

        # Values per trace
        for index, trace in enumerate(trace_list):
            raw_value = _read_metric(
                source,
                metric_key,
                trace,
            )

            # Comparison: the metric does not apply to this trace.
            if raw_value == NOT_APPLICABLE:
                lines.append("<td class='metric-value-cell'></td>")
                continue

            value = _clean_value(raw_value)
            trace_label = headers[index]

            if value is None:
                display_value = _format_unavailable_metric_value(raw_value)
                js_value = "null"
            else:
                display_value = "{:.2f}%".format(value)
                js_value = "{:.10f}".format(value)

            value_class = _metric_value_class(
                value,
                thresholds,
            )

            background_color = _metric_value_color(value, thresholds)
            text_color = _cell_text_color(value, thresholds)

            if printable:
                lines.append(
                    "<td class='metric-value-cell'>"
                    "<span "
                    "class='metric-value metric-value-print' "
                    "style='background:{background}; color:{text_color};'"
                    "{threshold_attrs}>"
                    "{display_value}"
                    "</span>"
                    "</td>".format(
                        background=background_color,
                        text_color=text_color,
                        display_value=display_value,
                        threshold_attrs=_threshold_data_attrs(
                            value, thresholds),
                    )
                )
            else:
                lines.append(
                    "<td class='metric-value-cell'>"
                    "<button "
                    "type='button' "
                    "class='metric-value {value_class}{dimmed_class}' "
                    "style='background:{background}; color:{text_color};' "
                    "data-trace-index='{trace_index}'{dimmed_title}"
                    "{scaling_note_attr}"
                    "{threshold_attrs} "
                    "onclick=\"selectMetricCell("
                    "this, "
                    "'{section_id}', "
                    "'{metric_key}', "
                    "'{metric_label}', "
                    "'{trace_label}', "
                    "{value}"
                    ")\">"
                    "{display_value}"
                    "</button>"
                    "</td>".format(
                        background=background_color,
                        text_color=text_color,
                        section_id=html.escape(section_id, quote=True),
                        metric_key=html.escape(metric_key, quote=True),
                        metric_label=html.escape(clean_label, quote=True),
                        trace_label=html.escape(trace_label, quote=True),
                        value=js_value,
                        value_class=value_class,
                        display_value=display_value,
                        trace_index=index,
                        threshold_attrs=_threshold_data_attrs(
                            value, thresholds),
                        dimmed_class=(
                            " metric-value-assumed" if dimmed else ""),
                        dimmed_title=(
                            " title='{}'".format(html.escape(
                                HOST_WORKLOAD_ASSUMED, quote=True))
                            if dimmed else ""),
                        scaling_note_attr=scaling_note_attr,
                    )
                )

        lines.append("</tr>")

    lines.append("</tbody>")
    lines.append("</table>")
    lines.append("</div>")

    return "\n".join(lines)


def _build_openmp_runtime_scope_note(is_hybrid):
    """Explain the scope of the isolated OpenMP runtime metrics."""

    if is_hybrid:
        comparison_text = """
        <p>
            <strong>OpenMP Region Load Balance</strong> considers only useful
            computation performed inside OpenMP parallel regions. It is therefore
            not directly comparable with the application-level
            <strong>Load Balance</strong> shown in Application Efficiency or with the
            derived OpenMP Load Balance contribution shown in the
            Runtime Model.
        </p>
        """
    else:
        comparison_text = """
        <p>
            <strong>OpenMP Region Load Balance</strong> considers only useful
            computation performed inside OpenMP parallel regions. It is therefore
            not directly comparable with the application-level
            <strong>Load Balance</strong> shown in Application Efficiency, which describes
            the distribution of useful computation across the complete execution.
        </p>
        """

    return """
    <div class="analysis-scope-note analysis-scope-warning">
        <h3>Metric scope</h3>
        <p>
            The metrics in this analysis are computed directly from the
            OpenMP execution and quantify serial execution, workload imbalance
            inside parallel regions, and OpenMP scheduling and fork/join overhead.
        </p>
        {comparison_text}
    </div>
    """.format(
        comparison_text=comparison_text,
    )


def _build_overview_view(
        trace_config_html,
        execution_mapping_html,
        trace_header_note,
        overview_html,
        resources_html,
        has_execution_domains=False,
        has_scaling=False,
        has_runtime_model=True):
    """Build the Execution Overview view."""

    return _build_application_summary_panel(
        trace_config_html=trace_config_html,
        execution_mapping_html=execution_mapping_html,
        trace_header_note=trace_header_note,
        overview_html=overview_html,
        resources_html=resources_html,
        has_execution_domains=has_execution_domains,
        has_scaling=has_scaling,
        has_runtime_model=has_runtime_model,
    )


def _join_workflow_parts(workflow_parts):
    """Join the report workflow steps: the first one, then the others."""

    if len(workflow_parts) == 1:
        return "{}.".format(workflow_parts[0])

    if len(workflow_parts) == 2:
        return "{}. Then use {}.".format(
            workflow_parts[0],
            workflow_parts[1],
        )

    return "{}. Then use {}.".format(
        workflow_parts[0],
        ", ".join(workflow_parts[1:-1])
        + ", and "
        + workflow_parts[-1],
    )


def _build_execution_overview_guidance_html(
        has_execution_domains=False,
        has_scaling=False,
        has_runtime_model=True):
    """Explain the report workflow and the role of Execution Overview."""

    workflow_parts = [
        (
            "<strong>Execution Overview</strong> to verify the analyzed "
            "configurations and their general performance characteristics"
        ),
    ]

    if has_runtime_model:
        workflow_parts.append(
            "the <strong>Runtime Model</strong> to identify the "
            "performance factors and parallel runtimes contributing to "
            "efficiency loss"
        )

    if has_execution_domains:
        workflow_parts.append(
            "<strong>Heterogeneous Model</strong> to obtain a complementary "
            "Host/Device perspective and identify where accelerator-related "
            "inefficiencies manifest"
        )

    if has_scaling:
        workflow_parts.append(
            "the <strong>Scaling</strong> view to examine how performance and "
            "efficiency factors evolve across the analyzed configurations"
        )

    workflow_text = _join_workflow_parts(workflow_parts)

    return """
    <details
        class="analysis-guide-note"
        aria-label="How to use the BasicAnalysis report"
    >
        <summary>How to use this report</summary>

        <p>
            BasicAnalysis organizes the performance analysis into
            complementary views. Start with {workflow_text}
        </p>

        <p>
            Within the analytical views, follow the metric hierarchy toward
            the factors showing the greatest efficiency loss. Click any
            metric value to view its definition, interpretation, and
            recommended next diagnostic step.
        </p>

        <p>
            <strong>Execution Overview</strong> summarizes the execution
            setup, parallel resources, and general performance quantities
            for the analyzed traces. Use this information to verify the
            configurations before proceeding with the analytical views.
        </p>
    </details>
    """.format(
        workflow_text=workflow_text,
    )


def _build_scaling_guidance_html():
    """Explain how to interpret the Scaling analysis."""

    return """
    <details
        class="analysis-guide-note"
        aria-label="How to read the Scaling view"
    >
        <summary>How to read this view</summary>

        <p>
            Use this view to understand <strong>how performance and
            efficiency evolve as resources or execution configurations
            change</strong>. Start with the Scaling Overview to verify the
            scaling model used by BasicAnalysis and compare measured
            Speedup and Efficiency with their ideal behavior.
        </p>

        <p>
            The scalability metrics are computed relative to a
            <strong>reference execution</strong>. A value of
            <strong>100%</strong> indicates no change relative to the
            reference for that scalability factor, values below 100%
            indicate degradation, and values above 100% indicate an
            improvement relative to the reference.
        </p>

        <p>
            Continue with the efficiency-factor trends to identify which
            metrics <strong>degrade, remain stable, or improve</strong> as
            the application scales. A degrading factor identifies where
            scalability loss becomes visible, but does not by itself establish
            the underlying root cause.
        </p>

        <p>
            For hybrid and accelerator applications, use the runtime and
            execution-domain plots as complementary views: runtime trends
            show how the active parallel runtimes contribute to scaling,
            while Host and Device trends show where accelerator-related
            scalability effects manifest.
        </p>
    </details>
    """


def _build_io_metrics_guidance_html():
    """Explain how to interpret the complementary File I/O metrics."""

    return """
    <details
        class="analysis-guide-note"
        aria-label="How to read the I/O Metrics view"
    >
        <summary>How to read this view</summary>

        <p>
            Use this view to characterize the <strong>File I/O</strong>
            (POSIX, ANSI C, and MPI-IO calls) observed in the execution.
            Start with <strong>I/O Efficiency</strong> to assess the weight
            of File I/O relative to useful computation. A low value
            identifies I/O that deserves investigation; it does not by
            itself show that the I/O is inefficient.
        </p>

        <p>
            I/O Efficiency is the product of <strong>Data Access
            Efficiency</strong> (read and write calls) and <strong>File
            Management Efficiency</strong> (open, close, seek, and control
            calls). The lower factor identifies the I/O component to
            investigate. <strong>Global I/O Efficiency</strong>, at the
            top of the table, multiplies I/O Efficiency by <strong>I/O Load
            Balance</strong>: it also counts the time the units wait for
            the slowest one in each kind of I/O call.
        </p>

        <p>
            The cards below the efficiencies then answer, in order:
            <strong>where</strong> the I/O time is spent,
            <strong>which calls</strong> take it, <strong>which
            requests</strong> they make, and <strong>which files</strong>
            they access. Each card explains how to read its values. These
            values are not efficiencies and have no color scale; they are
            also in <code>io_metrics.csv</code>.
        </p>
    """ + _build_metric_interaction_hint_html() + """
    </details>
    """


def _build_execution_domains_guidance_html():
    """Explain how to interpret the Host and Device execution domains."""

    return """
    <details
        class="analysis-guide-note"
        aria-label="How to read the Heterogeneous Model view"
    >
        <summary>How to read this view</summary>

        <p>
            Use this view to identify <strong>where accelerator-related
            inefficiencies manifest</strong>. Analyze the
            <strong>Host</strong> and <strong>Device</strong> domains
            separately and compare their behavior across the analyzed
            configurations.
        </p>

        <p>
            Host and Device are <strong>complementary execution domains</strong>,
            not components of a common multiplicative efficiency model.
            Therefore, <strong>Host Global Efficiency</strong> and
            <strong>Device Global Efficiency</strong> are independent
            top-level metrics for their respective domains and must not be
            multiplied to obtain the application Global Efficiency.
        </p>

        <p>
            In the <strong>Device</strong> domain, follow Device Global
            Efficiency toward Device Parallel Efficiency and Device
            Computation Scalability. Device Parallel Efficiency separates
            workload imbalance, device communication, and orchestration
            effects.
        </p>

        <p>
            In the <strong>Host</strong> domain, follow Host Global Efficiency
            toward Host Parallel Efficiency and Host Computation Scalability.
            Host Parallel Efficiency distinguishes losses associated with 
            host-side parallel execution from losses in supplying work to the accelerator
            through Offloading Efficiency.
        </p>
    """ + _build_metric_interaction_hint_html() + """
    </details>
    """


def _build_parallel_runtime_model_guidance_html(
        model,
        inner_model):
    """Explain how to interpret the Parallel Runtime Model."""

    if model["runtime_model_hybrid"]:
        model_note = """
        <p>
            For hybrid executions, the model is multiplicative.
            Hybrid and MPI-level metrics are computed from measured 
            execution data, while the <strong>{inner_model}</strong>
            contribution is derived from the multiplicative decomposition
            after accounting for MPI.
        </p>

        <p>
            Because the {inner_model} contribution is derived rather than
            measured as an independent efficiency, some values may exceed
            <strong>100%</strong>. These values should not be interpreted as
            conventional standalone efficiencies; they quantify the derived 
            {inner_model} contribution within the hybrid decomposition.
        </p>

        <p>
            The model can be read in two complementary ways:
            <strong>by runtime</strong>, comparing MPI with {inner_model},
            or <strong>by performance factor</strong>, comparing how
            Load Balance and Communication Efficiency are distributed
            across the active runtimes.
        </p>
        """.format(
            inner_model=html.escape(inner_model)
        )
    else:
        model_note = """
        <p>
            For a single parallel runtime, continue from Application
            Efficiency to the runtime-level Parallel Efficiency hierarchy.
            Use Load Balance and Communication Efficiency to distinguish
            workload-distribution losses from communication,
            synchronization, or parallel-runtime overhead.
        </p>
        """

    return """
    <details
        class="analysis-guide-note"
        aria-label="How to read the Runtime Model"
    >
        <summary>How to read this view</summary>

        <p>
            Start with <strong>Application Efficiency</strong>.
            Global Efficiency combines losses from
            <strong>Parallel Efficiency</strong> and
            <strong>Computation Scalability</strong>.
            Follow the hierarchy toward the factors showing the greatest
            efficiency loss.
        </p>

        {model_note}

        {metric_details}
    </details>
    """.format(
        model_note=model_note,
        metric_details=_build_metric_interaction_hint_html(),
    )

def _build_metric_interaction_hint_html():
    """Explain how to access metric-specific guidance (a paragraph of the
    "How to read this view" notes)."""

    return """
        <p>
            <strong>Metric details:</strong>
            Click any efficiency value to view its definition,
            interpretation, and recommended next diagnostic step.
        </p>
    """

def _build_parallel_runtime_model_views(
        model,
        mod_factors,
        trace_list,
        trace_labels,
        trace_header_note,
        trace_column_description,
        global_html,
        hybrid_html,
        inner_model):
    """Build the semantic Parallel Runtime Model view definitions.

    The function only reorganizes the existing report-generation logic. It
    deliberately keeps the same identifiers, titles, metric trees, and HTML
    content so that Step 1 introduces no visual or behavioral changes.
    """
    runtime_model_views = []

    runtime_guidance_html = (
        _build_parallel_runtime_model_guidance_html(
            model=model,
            inner_model=inner_model,
        )
    )

    application_efficiency_html = """
    <section
        class="parallel-runtime-application-efficiency"
        aria-label="Application Efficiency"
        data-prm-export-role="application-efficiency"
    >
        {global_html}
    </section>
    """.format(
        global_html=global_html,
    )

    # Simple traces expose the general POP Parallel Efficiency subtree.
    # Hybrid traces expose the complete derived MPI+X multiplicative model.
    if not model["runtime_model_hybrid"]:
        simple_runtime_keys = [
            "parallel_eff",
            "load_balance",
            "comm_eff",
            "serial_eff",
            "transfer_eff",
        ]
        simple_runtime_filtered_keys = [
            key for key in simple_runtime_keys
            if key in mod_factors and any(
                _clean_value(_read_metric(mod_factors, key, trace)) is not None
                for trace in trace_list
            )
        ]
        simple_runtime_sources = {
            key: mod_factors for key in simple_runtime_filtered_keys
        }

        if model["has_mpi"]:
            runtime_label = "MPI"
        elif model["has_omp"]:
            runtime_label = "OpenMP"
        elif model["has_cuda"]:
            runtime_label = "CUDA"
        else:
            runtime_label = "Parallel runtime"

        simple_runtime_html = _build_metric_tree_heatmap_section(
            metric_keys=simple_runtime_filtered_keys,
            metric_info=SIMPLE_METRIC_INFO,
            metric_sources=simple_runtime_sources,
            trace_list=trace_list,
            trace_labels=trace_labels,
            title="{} Parallel Efficiency".format(runtime_label),
            section_id="runtime-model-simple-metrics",
            header_label=runtime_label,
            tree_kind="runtime_global",
            # The Application table above already explains the columns.
            trace_header_note="",
            trace_column_description=trace_column_description,
        )

        runtime_efficiency_html = """
        <section
            class="parallel-runtime-efficiency"
            aria-label="{runtime_label}"
            data-prm-export-role="runtime-model"
        >
            {runtime_html}
        </section>
        """.format(
            runtime_label=html.escape(runtime_label),
            runtime_html=simple_runtime_html,
        )


        runtime_model_views.append({
            "id": "runtime-model-simple",
            "label": runtime_label,
            "title": runtime_label,
            "html": (
                runtime_guidance_html
                + application_efficiency_html
                + runtime_efficiency_html
            ),
        })
    else:
        
        runtime_efficiency_html = """
        <section
            class="parallel-runtime-efficiency"
            aria-label="{title}"
            data-prm-export-role="runtime-model"
        >
            {runtime_html}
        </section>
        """.format(
            title=html.escape(hybrid_model_title(inner_model)),
            runtime_html=hybrid_html,
        )        
        
        runtime_model_views.append({
            "id": "runtime-model-hybrid",
            "label": "MPI + {}".format(inner_model),
            "title": hybrid_model_title(inner_model),
            "html": (
                runtime_guidance_html
                + application_efficiency_html
                + runtime_efficiency_html
            ),
        })

    if runtime_model_views:
        parallel_runtime_model_html = runtime_model_views[0]["html"]
    else:
        parallel_runtime_model_html = (
            "<p>No Runtime Model is available.</p>"
        )

    return runtime_model_views


def _build_component_views(model, inner_model, mpi_html,
                           accelerator_html,
                           openmp_filtered_keys, openmp_html,
                           host_html, device_html):
    """Build the independent analysis views exposed by the navigator.

    Runtime components and execution domains are intentionally represented as
    two separate analysis groups.  Host and Device are therefore not rendered
    as children of the accelerator runtime component.
    """
    analysis_views = []

    if mpi_html:
        analysis_views.append({
            "id": "analysis-runtime-mpi",
            "label": (outer_level_name() if model["runtime_model_hybrid"]
                      else "MPI"),
            "description": "Runtime analysis",
            "title": (outer_level_name() if model["runtime_model_hybrid"]
                      else "MPI Runtime-Specific Analysis"),
            "group": "runtime",
            "html": mpi_html,
        })

    if model["has_omp"] and openmp_filtered_keys:
        analysis_views.append({
            "id": "analysis-runtime-openmp",
            "label": "OpenMP",
            "description": "Runtime analysis",
            "title": "OpenMP Runtime-Specific Analysis",
            "group": "runtime",
            "html": openmp_html,
        })

    if model["runtime_model_hybrid"] and accelerator_html:
        analysis_views.append({
            "id": "analysis-runtime-accelerator",
            "label": inner_level_name(inner_model),
            "description": "Hybrid contribution",
            "title": inner_level_name(inner_model),
            "group": "runtime",
            "html": accelerator_html,
        })

        analysis_views.extend([
            {
                "id": "analysis-domain-device",
                "label": "Device",
                "description": "Accelerator side",
                "title": "Device Execution Domain",
                "group": "domain",
                "html": device_html,
            },
            {
                "id": "analysis-domain-host",
                "label": "Host",
                "description": "CPU side",
                "title": "Host Execution Domain",
                "group": "domain",
                "html": host_html,
            },
        ])

    # Preserve selection of other hybrid runtimes even when an isolated model
    # is not yet available.
    if (
        model["is_hybrid"]
        and not model["has_omp"]
        and not model["has_gpu"]
        and inner_model
    ):
        analysis_views.append({
            "id": "analysis-runtime-inner",
            "label": inner_model,
            "description": "Analysis availability",
            "title": "{} Runtime Analysis".format(inner_model),
            "group": "runtime",
            "html": (
                "<div class='analysis-scope-note'>"
                "<h3>Analysis availability</h3>"
                "<p>The Runtime Model quantifies the {0} contribution, "
                "but an isolated {0} runtime-specific analysis is not currently "
                "available.</p></div>"
            ).format(html.escape(inner_model)),
        })

    return analysis_views


def _build_application_summary_panel(
        trace_config_html,
        execution_mapping_html,
        trace_header_note,
        overview_html,
        resources_html,
        has_execution_domains=False,
        has_scaling=False,
        has_runtime_model=True):
    """Build the persistent application-analysis pane."""

    guidance_html = (
        _build_execution_overview_guidance_html(
            has_execution_domains=has_execution_domains,
            has_scaling=has_scaling,
            has_runtime_model=has_runtime_model,
        )
    )
   
    return """
    <section class="application-panel" aria-label="Application analysis">
        <div class="workspace-panel">
            <h2>Execution Overview</h2>

                {guidance_html}

            <section class="report-section">
                <h3>Trace configuration</h3>
                {command_html}
                {trace_config_html}
            </section>

            <section class="report-section">
                <h3>Execution mapping</h3>
                {execution_mapping_html}
            </section>

            <section class="report-section">
                <h3>General metrics</h3>
                {trace_header_note}
                {overview_html}
            </section>

        </div>

        <div class="workspace-panel validation-panel">
            <h2>Validate the analysis in Paraver</h2>
            <p class="section-description">
                Use the recommended Paraver views to inspect the execution in greater detail and 
                investigate the behavior highlighted by the BasicAnalysis metrics.
            </p>
            {resources_html}
        </div>
    </section>
    """.format(
        guidance_html=guidance_html,
        command_html=_command_line_html(),
        trace_config_html=trace_config_html,
        execution_mapping_html=execution_mapping_html,
        trace_header_note=trace_header_note,
        overview_html=overview_html,
        resources_html=resources_html,
    )


def _command_line_html():
    """Command line of the run that generated the report, as a reference."""
    from utils import command_line

    return (
        "<p class='report-command'><b>Command:</b> <code>{}</code></p>"
    ).format(html.escape(command_line()))


def _build_primary_report_navigation(
    overview_html,
    performance_assessment_html,
):
    """Build the top-level Overview and Performance Assessment views."""

    return """
    <div class="primary-report-navigation">
        <div
            class="primary-report-tabs"
            role="tablist"
            aria-label="Report analysis stages"
        >
            <button
                type="button"
                id="primary-overview-tab"
                class="primary-report-tab active"
                role="tab"
                aria-selected="true"
                aria-controls="primary-overview-view"
                onclick="showPrimaryReportView(
                    'primary-overview-view',
                    this
                )"
            >
                Overview
            </button>

            <button
                type="button"
                id="primary-assessment-tab"
                class="primary-report-tab"
                role="tab"
                aria-selected="false"
                aria-controls="primary-assessment-view"
                onclick="showPrimaryReportView(
                    'primary-assessment-view',
                    this
                )"
            >
                Performance Assessment
            </button>
        </div>

        <section
            id="primary-overview-view"
            class="primary-report-view active"
            role="tabpanel"
            aria-labelledby="primary-overview-tab"
        >
            {overview_html}
        </section>

        <section
            id="primary-assessment-view"
            class="primary-report-view"
            role="tabpanel"
            aria-labelledby="primary-assessment-tab"
            hidden
        >
            {performance_assessment_html}
        </section>
    </div>
    """.format(
        overview_html=overview_html,
        performance_assessment_html=performance_assessment_html,
    )


def _build_interactive_report_document(workspace_html,
        printable_report_html=""):
    """Build the complete interactive HTML document."""
    document = """
        <!DOCTYPE html>
        <html>
        <head>
        <meta charset="utf-8">
        <meta
            name="viewport"
            content="width=device-width, initial-scale=1.0, minimum-scale=0.5, maximum-scale=5.0, user-scalable=yes"
        >
        <title>BasicAnalysis Interactive Report</title>
        {report_libraries}
        <style>


        /* ================================================== */
        /* Design system                                      */
        /* ================================================== */

        :root {
            /* Same size for the metric names and their values in the
               efficiency and indicator tables (POP assessment captures). */
            --metric-font-size: clamp(15px, 0.9vw, 18px);

            --background: #f4f7fb;
            --surface: #ffffff;
            --surface-soft: #f8fafc;

            --primary: #17365d;
            --primary-light: #e8f0fa;
            --primary-hover: #244d7e;

            --text: #172033;
            --text-secondary: #5c677a;
            --border: #dce3ec;

            --info-bg: #eef6ff;
            --info-border: #8bb8e8;

            --summary-bg: #f4f8ff;
            --summary-border: #b7cbe3;

            --shadow-sm: 0 2px 8px rgba(20, 38, 63, 0.06);
            --shadow-md: 0 8px 24px rgba(20, 38, 63, 0.09);

            --radius-sm: 8px;
            --radius-md: 12px;
            --radius-lg: 16px;

            --report-header-height: 61px;
        }

        /* -------------------------------------------------- */
        /* Page                                                */
        /* -------------------------------------------------- */

        * {
            box-sizing: border-box;
        }

        html,
        body {
            height: 100%;
        }

        body {
            display: flex;
            flex-direction: column;
            margin: 0;
            overflow: hidden;
            background: var(--background);
            color: var(--text);
            font-family:
                Inter,
                -apple-system,
                BlinkMacSystemFont,
                "Segoe UI",
                Roboto,
                Helvetica,
                Arial,
                sans-serif;
            line-height: 1.55;
        }

        .report-header {
            position: sticky;
            top: 0;
            z-index: 1000;

            flex: 0 0 auto;

            padding: 9px 20px;

            background: linear-gradient(135deg, #122a49 0%, #1e4b78 100%);
            color: white;

            box-shadow: none;
            transition: box-shadow 0.18s ease;
        }

        .report-header.is-scrolled {
            box-shadow: var(--shadow-md);
        }

        .report-header-content {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 24px;

            max-width: 1760px;
            margin: 0 auto;
        }

        .report-brand {
            margin-bottom: 1px;

            color: #a9c9ea;
            
            font-size: 10px;
            font-weight: 700;
            line-height: 1.2;
            letter-spacing: 0.12em;
            text-transform: uppercase;
        }

        .report-header h1 {
            margin: 0;
            color: white;
            font-size: 22px;
            line-height: 1.2;
        }


        .report-container {
            flex: 1 1 auto;

            width: min(1760px, calc(100% - 20px));
            min-height: 0;

            margin: 12px auto 18px;
        }


        h2 {
            margin: 0 0 22px;
            color: var(--primary);
            font-size: 25px;
        }

        h3 {
            margin-top: 28px;
            margin-bottom: 12px;
            color: #243b58;
            font-size: 18px;
        }

 
        /* -------------------------------------------------- */
        /* Tables                                              */
        /* -------------------------------------------------- */

        .metric-table {
            width: 100%;
            margin-top: 12px;
            overflow: hidden;

            border-collapse: separate;
            border-spacing: 0;

            border: 1px solid var(--border);
            border-radius: var(--radius-md);
            background: white;

            font-size: 14px;
        }

        .metric-table th,
        .metric-table td {
            padding: 11px 14px;
            border: 0;
            border-bottom: 1px solid var(--border);
            text-align: right;
        }

        .metric-table th {
            background: #edf3f9;
            color: #29435f;
            font-size: 13px;
            font-weight: 700;
        }

        .metric-table td:first-child,
        .metric-table th:first-child {
            text-align: left;
        }

        .metric-table tbody tr:last-child td {
            border-bottom: 0;
        }

        .metric-table tbody tr:hover td {
            background: #f8fbff;
        }

        .metric-table td[colspan] {
            background: #f0f4f8 !important;
            color: var(--primary);
            font-weight: 700 !important;
            letter-spacing: 0.01em;
        }

        /* I/O diagnostics: indicators without efficiency colors. */
        .io-diagnostics-card {
            padding: 14px 16px;
        }

        .io-diagnostics-card h3 {
            margin: 0 0 4px;
            color: var(--primary);
            font-size: 16px;
        }

        .io-diagnostics-note {
            margin: 0;
            color: var(--text-secondary);
            font-size: 13px;
        }

        /* Compact, like the efficiency tables: values next to labels. */
        .metric-table.io-diagnostics-table {
            width: auto;
            min-width: 50%;
        }

        .io-diagnostics-table th,
        .io-diagnostics-table td {
            padding: 6px 14px;
        }

        .io-diagnostics-table td:not(:first-child),
        .io-diagnostics-table th:not(:first-child) {
            min-width: 90px;
            font-variant-numeric: tabular-nums;
        }

        .io-request-size-plot {
            margin-top: 12px;
        }

        .io-files-execution {
            margin-top: 12px;
        }

        .io-files-execution h4 {
            margin: 0 0 4px;
            color: var(--primary);
            font-size: 14px;
        }

        .io-files-table-wrap,
        .io-table-wrap {
            max-width: 100%;
            overflow-x: auto;
        }

        .io-diagnostics-card .io-diagnostics-note {
            margin-bottom: 10px;
        }

        /* Per-call tables: one group of columns per execution. */
        .io-call-table td,
        .io-call-table th {
            white-space: nowrap;
        }

        .io-call-table thead th[colspan] {
            text-align: center !important;
        }

        .io-call-table .io-execution-start {
            border-left: 1px solid var(--border);
        }

        .io-files-table td {
            white-space: nowrap;
        }

        .io-files-table td:first-child {
            font-family: monospace;
            font-size: 12px;
        }

        .io-plot-title {
            margin: 12px 0 0;
            color: var(--primary);
            font-size: 14px;
        }

        .io-values {
            margin-top: 8px;
        }

        .io-access-pattern-legend p,
        .io-access-pattern-legend li {
            color: var(--text-secondary);
            font-size: 13px;
            line-height: 1.45;
        }

        .io-access-pattern-legend ul {
            list-style: none;
            margin: 6px 0 4px;
            padding: 0;
        }

        .io-access-pattern-legend li {
            margin: 3px 0;
        }

        .io-access-pattern-swatch {
            display: inline-block;
            width: 11px;
            height: 11px;
            margin-right: 6px;
            border-radius: 2px;
            vertical-align: -1px;
        }

        .io-values summary {
            cursor: pointer;
            color: var(--text-secondary);
            font-size: 13px;
            font-weight: 600;
        }

        .io-values[open] summary {
            margin-bottom: 8px;
        }

        .io-request-size-plot h4 {
            margin: 0;
            color: var(--primary);
            font-size: 14px;
        }

 
        /* -------------------------------------------------- */
        /* Metric details modal                                */
        /* -------------------------------------------------- */

        body.metric-details-open {
            overflow: hidden !important;
        }

        html:has(body.metric-details-open) {
            overflow: hidden !important;
        }

        .metric-details-modal {
            position: fixed;
            inset: 0;
            z-index: 3000;

            display: grid;
            place-items: center;

            padding: 24px;
        }

        .metric-details-modal[hidden] {
            display: none;
        }

        .metric-details-backdrop {
            position: absolute;
            inset: 0;

            background: rgba(12, 25, 42, 0.50);
            backdrop-filter: blur(2px);
        }

        .metric-details-dialog {
            position: relative;
            z-index: 1;

            width: min(620px, calc(100vw - 32px));
            max-height: min(720px, calc(100vh - 48px));
            overflow-y: auto;

            padding: 22px 24px;

            border: 1px solid var(--border);
            border-radius: var(--radius-lg);

            background: var(--surface);
            box-shadow: 0 18px 50px rgba(20, 38, 63, 0.28);
        }

        .metric-details-close {
            position: absolute;
            top: 12px;
            right: 12px;

            display: grid;
            width: 34px;
            height: 34px;

            place-items: center;

            border: 1px solid #aabed2;
            border-radius: 8px;

            background: #fff;
            color: var(--primary);

            cursor: pointer;
            font: inherit;
            font-size: 22px;
            line-height: 1;
        }

        .metric-details-close:hover {
            border-color: var(--primary);
            background: var(--primary-light);
        }

        .metric-details-eyebrow {
            margin-bottom: 4px;

            color: #527397;
            font-size: 10px;
            font-weight: 750;
            letter-spacing: .08em;
            text-transform: uppercase;
        }

        .metric-details-dialog h2 {
            margin: 0 44px 10px 0;
            font-size: 21px;
        }

        .metric-details-scaling {
            margin: 0 0 14px;
            font-size: 13px;
            color: #4b5563;
        }

        .metric-value.metric-value-assumed {
            opacity: 0.45;
        }

        .metric-details-context {
            display: flex;
            flex-wrap: wrap;
            gap: 7px;

            margin-bottom: 18px;
        }

        .metric-details-context span {
            padding: 4px 9px;

            border-radius: 999px;
            background: #eef4fa;
            color: #36536f;

            font-size: 11px;
            font-weight: 700;
        }

        .metric-details-section {
            padding: 13px 0;

            border-top: 1px solid var(--border);
        }

        .metric-details-section h3 {
            margin: 0 0 5px;

            color: var(--primary);
            font-size: 14px;
        }

        .metric-details-section p {
            margin: 0;

            color: #31465d;
            font-size: 13px;
            line-height: 1.55;
        }

        .metric-details-section ul {
            margin: 0;
            padding-left: 18px;
            color: #31465d;
            font-size: 13px;
            line-height: 1.55;
        }

        .metric-details-section ul a {
            color: #245887;
            font-weight: 700;
        }

        .metric-details-next-step {
            margin-top: 2px;
        }


        @media (max-width: 620px) {
            .sidebar-tabs {
                grid-template-columns: 1fr;
            }

            .metric-details-modal {
                padding: 12px;
            }

            .metric-details-dialog {
                width: 100%;
                max-height: calc(100vh - 24px);
                padding: 18px;
            }
        }


        /* -------------------------------------------------- */
        /* Buttons                                             */
        /* -------------------------------------------------- */

        .copy-btn {
            padding: 8px 12px;
            border: 1px solid #2d669d;
            border-radius: 7px;
            background: #2d669d;
            color: white;

            cursor: pointer;
            font-size: 13px;
            font-weight: 600;

            transition:
                background 0.18s ease,
                transform 0.18s ease,
                box-shadow 0.18s ease;
        }

        .copy-btn:hover {
            background: #214f7b;
            box-shadow: 0 4px 10px rgba(33, 79, 123, 0.20);
            transform: translateY(-1px);
        }

        code {
            padding: 3px 6px;
            border-radius: 5px;
            background: #eef2f6;
            color: #33465c;
            font-family: "SFMono-Regular", Consolas, "Liberation Mono", monospace;
            font-size: 12px;
        }

        /* -------------------------------------------------- */
        /* Responsive                                          */
        /* -------------------------------------------------- */

        @media (max-width: 800px) {
            .report-header-content {
                align-items: flex-start;
                flex-direction: column;
            }

            .report-container {
                width: min(100% - 20px, 1440px);
                margin-top: 16px;
            }

            .tab-content {
                padding: 18px 14px;
            }

            .tab-bar {
                position: static;
            }

            .metric-table {
                display: block;
                overflow-x: auto;
                white-space: nowrap;
            }

            .report-header h1 {
                font-size: 24px;
            }
        }

        .report-section {
            margin-bottom: 34px;
        }

        .report-section:last-child {
            margin-bottom: 0;
        }

        .section-description {
            max-width: 850px;
            margin-top: -4px;
            color: var(--text-secondary);
            font-size: 14px;
        }

        .tab-content.active {
            display: block;
            animation: tabFadeIn 0.22s ease;
        }

        @keyframes tabFadeIn {
            from {
                opacity: 0;
                transform: translateY(4px);
            }

            to {
                opacity: 1;
                transform: translateY(0);
            }
        }

        /* Metric-family styling */

        .metric-family-global {
            background: #eef2f7;
            border-left: 4px solid #66788a;
        }

        .metric-family-mpi {
            background: #eaf3ff;
            border-left: 4px solid #4f86c6;
        }

        .metric-family-openmp {
            background: #ecf8ef;
            border-left: 4px solid #4f9d69;
        }

        .metric-family-cuda {
            background: #fff1e7;
            border-left: 4px solid #d9823b;
        }

        .metric-family-host {
            background: #f2edff;
            border-left: 4px solid #8066bf;
        }

        .metric-family-device {
            background: #e9f7f5;
            border-left: 4px solid #318c82;
        }


        /* Severity badges */

        .metric-value {
            display: inline-flex;

            /* The number fills most of the badge (larger than before,
               asked by the POP assessment team for report captures);
               the badge grows only for very long values. */
            width: auto;
            min-width: 104px;
            height: 34px;
            padding: 0 8px;

            align-items: center;
            justify-content: center;

            border: 1px solid rgba(30, 50, 70, 0.10);
            border-radius: 3px;

            cursor: pointer;

            font-family: inherit;
            font-size: var(--metric-font-size, clamp(15px, 0.9vw, 18px));
            font-weight: 700;
            font-variant-numeric: tabular-nums;

            transition:
                transform 0.15s ease,
                box-shadow 0.15s ease;
        }

        .metric-value:hover {
            transform: translateY(-1px);
            box-shadow: 0 3px 9px rgba(20, 38, 63, 0.16);
        }

        .metric-value:focus {
            outline: 2px solid #4f86c6;
            outline-offset: 2px;
        }



        .metric-above-reference {
            background: #e7f0fb;
            color: #245887;
            border: 1px solid #abc7e4;
        }

        .metric-unavailable {
            background: #f0f2f5;
            color: #7a8490;
            border: 1px solid #d7dce2;
        }

        /* -------------------------------------------------- */
        /* Efficiency metrics table                           */
        /* -------------------------------------------------- */

        .metric-table-card {
            margin-bottom: 12px;
            overflow: hidden;

            border: 1px solid var(--border);
            border-radius: var(--radius-md);

            background: white;
            box-shadow: var(--shadow-sm);
        }


        /* CSS to adjust to table contents size              */
        .efficiency-table-wrapper {
            position: relative;
            width: 100%;
            overflow-x: auto;
            overflow-y: visible;
        }

        .efficiency-table {
            width: max-content;
            min-width: 0;
            table-layout: auto;
            white-space: nowrap;

            border-collapse: separate;
            border-spacing: 0;
            background: white;
            font-size: var(--metric-font-size, clamp(15px, 0.9vw, 18px));
        }

        .efficiency-table .metric-column-header {
            position: sticky;
            top: 0;
            left: 0;
            z-index: 7;

            width: auto;
            min-width: 220px;

            text-align: left;
            background: #edf3f9;
            box-shadow: 7px 0 10px -10px rgba(20, 38, 63, 0.55);
        }

        .metric-name-cell {
            position: sticky;
            left: 0;
            z-index: 3;

            width: auto;
            min-width: 220px;

            color: #20344d;
            text-align: left;

            font-size: var(--metric-font-size, clamp(15px, 0.9vw, 18px));
            line-height: 1.35;

            box-shadow: 7px 0 10px -10px rgba(20, 38, 63, 0.55);
        }

        .application-panel .metric-table {
            width: max-content;
            min-width: 0;
        }
        
        /* END CSS to adjust to table contents size           */


        .efficiency-table th,
        .efficiency-table td {
            padding: 4px 14px;
            border-bottom: 1px solid var(--border);
        }

        .efficiency-table thead th {
            position: sticky;
            top: 0;
            z-index: 4;

            background: #edf3f9;
            color: #29435f;
            font-size: clamp(14px, 0.82vw, 16px);
            font-weight: 700;
            text-align: center;
        }

        .efficiency-table tbody tr:last-child td {
            border-bottom: 0;
        }

        .efficiency-table tbody tr:hover .metric-value-cell {
            background: #f8fbff;
        }

        .efficiency-table tbody tr:hover .metric-name-cell {
            filter: brightness(0.985);
        }

        /* -------------------------------------------------- */
        /* PNG export                                         */
        /* -------------------------------------------------- */

        .export-combined-efficiency-table {
            background: #fff;
        }

        .export-combined-efficiency-table
        .export-device-start
        td {
            border-top: 2px solid #66788a !important;
        }

        .export-temporary-efficiency-table,
        .export-combined-efficiency-table {
            width: max-content !important;
            max-width: none !important;

            background: #fff;
        }

        .export-temporary-efficiency-table
        .efficiency-table-wrapper,
        .export-combined-efficiency-table
        .efficiency-table-wrapper {
            width: max-content;
            overflow: visible;
        }

        .export-temporary-efficiency-table
        .efficiency-table,
        .export-combined-efficiency-table
        .efficiency-table {
            width: max-content !important;
            min-width: 0 !important;
        }

        .export-runtime-combined {
            display: flex;
            flex-direction: column;

            width: max-content;
            max-width: none;

            gap: 12px;

            background: white;
        }

        .export-runtime-combined
        .export-runtime-detail {
            border-top: 2px solid #66788a;
        }

        /*
        * Let the metric-name column use the width required
        * by its longest metric instead of the fixed 330px
        * width used by the interactive report.
        */

        .export-temporary-efficiency-table
        .metric-name-cell,
        .export-temporary-efficiency-table
        .metric-column-header,
        .export-combined-efficiency-table
        .metric-name-cell,
        .export-combined-efficiency-table
        .metric-column-header {
            width: auto !important;
            min-width: 0 !important;
            white-space: nowrap;
        }

        /* Rows of a companion table (e.g. the GPU hardware counter
           indicators), exported below the efficiency rows of its view. */
        .export-companion-header td {
            padding-top: 18px !important;
            border-top: 2px solid #66788a !important;
            background: #eef3f9;
            color: #2c3e50;
            font-weight: 700;
            text-align: center;
        }

        .export-companion-header td:first-child,
        .export-companion-row td:first-child {
            text-align: left;
            padding-left: 18px;
        }

        /* -------------------------------------------------- */
        /* END PNG export                                     */
        /* -------------------------------------------------- */

        .metric-value-cell {
            min-width: 112px;
            padding-left: 6px !important;
            padding-right: 6px !important;

            background: white;
            text-align: center;

            transition: background 0.15s ease;
        }

        .metric-name-cell {
            padding-left: calc(
                16px + (var(--metric-depth, 0) * 22px)
            ) !important;
        }

        /* -------------------------------------------------- */
        /* Efficiency interpretation scale                     */
        /* -------------------------------------------------- */

        .efficiency-scale-panel {
            margin-bottom: 12px;
            padding: 11px 14px;

            border: 1px solid var(--border);
            border-radius: var(--radius-md);
            background: #ffffff;
            box-shadow: var(--shadow-sm);
        }

        .efficiency-scale-header h3 {
            margin: 0 0 1px;
            color: var(--primary);
            font-size: 15px;
        }

        .efficiency-scale-header p {
            margin: 0;
            color: var(--text-secondary);
            font-size: 11px;
        }

        /* Gradient */

        .efficiency-gradient-container {
            position: relative;
            margin: 12px 6px 17px;
        }

        .efficiency-gradient {
            width: 100%;
            height: 10px;

            border: 1px solid rgba(30, 50, 70, 0.14);
            border-radius: 999px;

            background: linear-gradient(
                to right,
                #b2182b 0%,
                #ef6548 20%,
                #fdbb84 40%,
                #fee8a8 60%,
                #ffffbf 75%,
                #d9ef8b 85%,
                #b8e186 92%,
                #4dac26 100%
            );
        }


        .efficiency-scale-compact-labels {
            display: grid;
            align-items: start;

            margin-top: 7px;

            color: var(--text-secondary);
            font-size: 11px;
            line-height: 1.3;
        }

        .efficiency-scale-compact-labels span {
            padding: 0 5px;
            text-align: center;
        }

        .efficiency-scale-compact-labels span:first-child {
            padding-left: 0;
            text-align: left;
        }

        .efficiency-scale-compact-labels span:last-child {
            padding-right: 0;
            text-align: right;
        }

        .efficiency-scale-compact-labels strong {
            color: #243b58;
        }

        /* Semantic ranges */

        .efficiency-threshold-controls {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 6px 14px;
            margin-top: 2px;
            color: var(--text-secondary);
            font-size: 11px;
        }

        /* Two-handle threshold slider: two range inputs on one track. */
        .threshold-slider {
            position: relative;
            flex: 1 1 260px;
            height: 34px;
            margin: 0 8px;
        }

        .threshold-slider-track {
            position: absolute;
            left: 0;
            right: 0;
            bottom: 7px;
            display: flex;
            height: 8px;
            border-radius: 4px;
            overflow: hidden;
            /* Colours of the default thresholds; the script repaints the
               track with the colours of the thresholds of the view. */
            background: linear-gradient(
                to right,
                #b2182b 0%, #ef6548 20%, #fdbb84 40%,
                #fee8a8 60%, #ffffbf 75%, #d9ef8b 85%,
                #b8e186 92%, #4dac26 100%
            );
        }

        .threshold-slider input[type="range"] {
            position: absolute;
            left: 0;
            bottom: 2px;
            width: 100%;
            height: 18px;
            margin: 0;
            background: transparent;
            pointer-events: none;
            -webkit-appearance: none;
            appearance: none;
        }

        .threshold-slider input[type="range"]::-webkit-slider-runnable-track {
            background: transparent;
        }

        .threshold-slider input[type="range"]::-moz-range-track {
            background: transparent;
        }

        .threshold-slider input[type="range"]::-webkit-slider-thumb {
            width: 16px;
            height: 16px;
            border: 2px solid #29435f;
            border-radius: 50%;
            background: #ffffff;
            cursor: pointer;
            pointer-events: auto;
            -webkit-appearance: none;
            appearance: none;
        }

        .threshold-slider input[type="range"]::-moz-range-thumb {
            width: 12px;
            height: 12px;
            border: 2px solid #29435f;
            border-radius: 50%;
            background: #ffffff;
            cursor: pointer;
            pointer-events: auto;
        }

        .threshold-slider input[type="range"]:focus-visible {
            outline: none;
        }

        .threshold-slider input[type="range"]:focus-visible::-webkit-slider-thumb {
            box-shadow: 0 0 0 3px rgba(41, 67, 95, 0.35);
        }

        .threshold-slider input[type="range"]:focus-visible::-moz-range-thumb {
            box-shadow: 0 0 0 3px rgba(41, 67, 95, 0.35);
        }

        .threshold-bubble {
            position: absolute;
            top: 0;
            transform: translateX(-50%);
            padding: 0 4px;
            border-radius: 3px;
            background: #29435f;
            color: #ffffff;
            font-size: 10px;
            line-height: 14px;
            white-space: nowrap;
            pointer-events: none;
        }

        .threshold-slider-label {
            font-weight: 600;
        }

        .efficiency-threshold-controls button {
            padding: 1px 10px;
            border: 1px solid var(--border);
            border-radius: 4px;
            background: #ffffff;
            color: var(--primary);
            font: inherit;
            cursor: pointer;
        }

        [data-basicanalysis-printable-report] .efficiency-threshold-controls {
            display: none;
        }

        /* On screen the slider is the colour bar of the scale. The fixed
           bar stays only where the slider is hidden: the printable report
           and the printed page. */
        @media screen {
            .efficiency-scale-panel:not([data-basicanalysis-printable-report] *) .efficiency-gradient {
                display: none;
            }

            .efficiency-scale-panel:not([data-basicanalysis-printable-report] *) .efficiency-scale-compact-labels {
                display: flex;
                flex-wrap: wrap;
                gap: 2px 18px;
            }

            .efficiency-scale-panel:not([data-basicanalysis-printable-report] *) .efficiency-scale-compact-labels span {
                padding: 0;
                text-align: left;
            }
        }

        .efficiency-threshold-note {
            margin: 4px 0 0;
            color: var(--text-secondary);
            font-size: 10px;
        }

        .efficiency-threshold-note:empty {
            display: none;
        }

        .efficiency-thresholds-custom .efficiency-threshold-note {
            color: #8a5a00;
            font-weight: 600;
        }

        @media print {
            .efficiency-threshold-controls {
                display: none;
            }
        }

        .efficiency-above-reference {
            margin: 14px 0 0;
            color: var(--text-secondary);

            margin-top: 8px;
            font-size: 10px;
            line-height: 1.35;
        }

        .efficiency-scale-guidance {
            margin: 16px 0 0;
            border-top: 1px solid var(--border);
            color: #40546b;


            margin-top: 8px;
            padding-top: 7px;
            font-size: 11px;
            line-height: 1.4;
        }

        /* Responsive */

        @media (max-width: 700px) {
            .scale-range-critical,
            .scale-range-attention,
            .scale-range-good {
                border-top: 0;
                border-left-width: 4px;
                border-left-style: solid;
            }

            .scale-range-good {
                border-left-color: #6dbb4f;
            }
        }

        /* -------------------------------------------------- */
        /* END Efficiency interpretation scale                */
        /* -------------------------------------------------- */


        /* -------------------------------------------------- */
        /* Performance and scaling interpretation              */
        /* -------------------------------------------------- */

        .performance-interpretation h3,
        .scaling-interpretation h3 {
            font-size: 17px;
        }

        .execution-domains-analysis-summary h4 {
            font-size: 13px;
        }

        .performance-interpretation h3 {
            margin-top: 0;
        }

        .scaling-interpretation {
            margin-top: 22px;
        }

        .performance-interpretation p,
        .scaling-interpretation p {
            margin: 0;
            color: #31465d;
            font-size: 14px;
            line-height: 1.7;
        }

        /* -------------------------------------------------- */
        /* Header trace notes                                 */
        /* -------------------------------------------------- */

        .trace-header-note {
            margin: 8px 0 12px;
            color: var(--text-secondary);
            font-size: 13px;
        }

        .trace-header-note code {
            color: #29435f;
            font-weight: 600;
        }

        /* Scaling model of each level (Application, Host, Device). */
        .scaling-levels {
            width: 100%;
            border-collapse: collapse;
            margin: 10px 0 6px;
            font-size: 13px;
        }

        .scaling-levels th,
        .scaling-levels td {
            padding: 7px 10px;
            border-bottom: 1px solid #e3e9f1;
            text-align: left;
            vertical-align: top;
        }

        .scaling-levels thead th {
            color: var(--text-secondary);
            font-size: 11px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }

        .scaling-levels tbody th {
            color: #1f3550;
            font-weight: 700;
        }

        .scaling-level-scope {
            display: block;
            color: var(--text-secondary);
            font-size: 11px;
            font-weight: 400;
        }

        .scaling-level-workload td:nth-child(2) {
            font-weight: 600;
        }

        .scaling-model-panel > .scaling-model-sources {
            margin: 6px 0 0;
            color: var(--text-secondary);
            font-size: 12px;
            line-height: 1.5;
        }

        /* Metric computed with a user-defined workload ratio. */
        .workload-mark {
            margin-left: 6px;
            color: #b7791f;
            font-size: 0.9em;
            cursor: help;
        }

        /* Command line of the run (Execution Overview). */
        .report-command {
            margin: 4px 0 8px;
            color: var(--text-secondary);
            font-size: 13px;
        }

        .report-command code {
            white-space: pre-wrap;
            word-break: break-all;
            color: #29435f;
        }

        /* Trace mode shared by all the traces, shown once. */
        .trace-mode-tag {
            margin: 4px 0 10px;
            color: var(--text-secondary);
            font-size: 13px;
        }

        .trace-mode-tag span {
            display: inline-block;
            margin-left: 4px;
            padding: 1px 8px;
            border-radius: 10px;
            background: #e8eef6;
            color: #29435f;
            font-weight: 600;
        }

        /* -------------------------------------------------- */
        /* Parave view notes                                */
        /* -------------------------------------------------- */

        .paraver-view-note {
            margin: 14px 0 0;
            color: #31465d;
            font-size: 14px;
            line-height: 1.7;
        }
      
        /* -------------------------------------------------- */
        /* Execution Domains                                  */
        /* -------------------------------------------------- */

        .execution-domains-analysis {
            min-width: 0;
        }

        .execution-domain-block {
            margin-bottom: 10px;
        }

        .execution-domain-title {
            margin: 4px 0;
            padding: 4px 8px;

            border-left: 4px solid var(--primary);

            background: #f3f7fb;
            color: var(--primary);

            font-size: 12px;
            font-weight: 800;
            letter-spacing: .09em;
        }

        .execution-domain-host .execution-domain-title {
            border-left-color: #8066bf;
        }

        .execution-domain-device .execution-domain-title {
            border-left-color: #318c82;
        }

        .execution-domains-analysis-summary h4 {
            margin: 12px 0 6px;

            color: var(--primary);
            font-size: 12px;
            font-weight: 800;
            letter-spacing: .08em;
        }

        .execution-domain-analysis-group
        + .execution-domain-analysis-group {
            margin-top: 18px;
            padding-top: 14px;

            border-top: 1px solid var(--border);
        }


        /* -------------------------------------------------- */
        /* Additional Execution Domains                       */
        /* -------------------------------------------------- */
        .execution-domains-analysis .efficiency-table th,
        .execution-domains-analysis .efficiency-table td {
            padding: 5px 8px;
        }

        .execution-domains-analysis .metric-name-cell,
        .execution-domains-analysis
        .efficiency-table
        .metric-column-header {
            min-width: 220px;
        }

        .execution-domains-analysis .metric-name-cell {
            padding-left: calc(
                9px + (var(--metric-depth, 0) * 14px)
            ) !important;
        }

        .execution-domains-analysis .metric-value-cell {
            min-width: 104px;
        }

        .execution-domains-analysis .metric-value {
            min-width: 96px;
            padding: 0 8px;
        }

        .execution-domains-analysis .metric-table-card {
            margin-bottom: 8px;
        }



        /* -------------------------------------------------- */
        /* Analysis scope notes                                */
        /* -------------------------------------------------- */

        .analysis-scope-note {
            margin-bottom: 12px;
            padding: 10px 14px;

            border: 1px solid #d9c98c;
            border-left: 4px solid #c79a20;
            border-radius: var(--radius-md);

            background: #fffaf0;
            color: #4f452d;

            font-size: 13px;
        }

        .analysis-scope-note h3 {
            margin: 0 0 4px;

            color: #6f5617;
            font-size: 14px;
            line-height: 1.3;
        }

        .analysis-scope-note p {
            margin: 4px 0;
            line-height: 1.45;
        }

        /* -------------------------------------------------- */
        /* Analysis guidance                                   */
        /* -------------------------------------------------- */

        .analysis-guide-note {
            margin-bottom: 20px;
            padding: 16px 18px;

            border: 1px solid #b7cbe3;
            border-left: 5px solid #4c83bd;
            border-radius: var(--radius-md);

            background: #f4f8ff;
            color: #31465d;

            box-shadow: var(--shadow-sm);
        }

        .analysis-guide-note h3 {
            margin: 0 0 8px;

            color: var(--primary);
            font-size: 17px;
        }

        /* "How to read this view" notes are collapsed by default. */
        details.analysis-guide-note {
            padding: 10px 18px;
        }

        details.analysis-guide-note > summary {
            cursor: pointer;

            color: var(--primary);
            font-size: 15px;
            font-weight: 600;
        }

        details.analysis-guide-note[open] > summary {
            margin-bottom: 8px;
        }

        .analysis-guide-note p {
            margin: 7px 0;

            font-size: 13px;
            line-height: 1.55;
        }

        .analysis-guide-note p:last-child {
            margin-bottom: 0;
        }

        .analysis-guide-note ul {
            margin: 4px 0 7px;
            padding-left: 22px;
        }

        .analysis-guide-note li {
            margin: 3px 0;
            font-size: 13px;
            line-height: 1.55;
        }

        /* -------------------------------------------------- */
        /* Shared analysis workspace                          */
        /* -------------------------------------------------- */

        .application-panel {
            display: flex;
            flex-direction: column;

            min-width: 0;
            min-height: 0;
            height: 100%;
            max-height: 100%;

            gap: 20px;
            padding-right: 8px;

            overflow-y: auto;
            overscroll-behavior: contain;
            scrollbar-gutter: stable;
        }

        /* Keep the application cards at their natural height. Without this,
           flexbox may shrink them to fit the column, clipping their contents
           instead of creating vertical overflow for the panel scrollbar. */
        
        .application-panel > .workspace-panel {
            flex: 0 0 auto;
        }

        .workspace-panel {
            min-width: 0;
            padding: 22px;
            border: 1px solid var(--border);
            border-radius: var(--radius-lg);
            background: var(--surface);
            box-shadow: var(--shadow-sm);
            overflow: hidden;
        }

        .workspace-panel > h2 {
            margin-top: 0;
        }

        .application-panel .report-section,
        .efficiency-table-wrapper {
            overflow-x: auto;
        }

        @media (max-width: 980px) {
            html,
            body {
                height: auto;
                min-height: 100%;
            }

            body {
                display: block;
                overflow: auto;
            }

            .report-container {
                width: min(100% - 24px, 1680px);
                margin: 16px auto 28px;
            }

            .application-panel {
                overflow: visible;
                padding-right: 0;
            }

        }


        /* -------------------------------------------------- */
        /* Performance Assessment layout                */
        /* -------------------------------------------------- */

        .performance-assessment-view {
            display: flex;
            flex-direction: column;
            gap: 24px;
            height: 100%;
            min-height: 0;
            overflow-y: auto;
            padding-right: 8px;
        }

        .performance-global-metrics,
        .performance-runtime-analysis {
            padding: 22px;
            border: 1px solid var(--border);
            border-radius: var(--radius-lg);
            background: var(--surface);
            box-shadow: var(--shadow-sm);
        }

        .performance-section-header {
            margin-bottom: 20px;
            padding-bottom: 14px;
            border-bottom: 1px solid var(--border);
        }

        .performance-section-header h2 {
            margin-bottom: 6px;
        }

        .performance-section-header p {
            max-width: 900px;
            margin: 0;
            color: var(--text-secondary);
            font-size: 14px;
        }

        .performance-analysis-layout {
            display: grid;
            grid-template-columns:
                minmax(0, 1fr)
                minmax(300px, 0.75fr)
                170px;
            gap: 16px;
            align-items: stretch;
        }

        .performance-primary-panel,
        .performance-secondary-panel {
            min-width: 0;
            min-height: 420px;
            padding: 18px;

            border: 1px solid var(--border);
            border-radius: var(--radius-md);

            background: var(--surface-soft);
            overflow: hidden;
        }

        .performance-secondary-panel {
            position: relative;
        }

        .performance-secondary-placeholder {
            display: flex;
            min-height: 380px;
            max-width: 430px;
            margin: 0 auto;

            align-items: center;
            justify-content: center;
            flex-direction: column;

            color: var(--text-secondary);
            text-align: center;
        }

        .performance-secondary-placeholder[hidden] {
            display: none;
        }

        .performance-secondary-placeholder h3 {
            margin-top: 0;
            color: var(--primary);
        }

        .performance-secondary-view {
            display: none;
            min-width: 0;
        }

        .performance-secondary-view.is-active {
            display: block;
            animation: tabFadeIn 0.22s ease;
        }

        .performance-secondary-view-header {
            display: flex;
            align-items: flex-start;
            justify-content: space-between;
            gap: 16px;

            margin-bottom: 18px;
            padding-bottom: 14px;

            border-bottom: 1px solid var(--border);
        }

        .performance-secondary-heading {
            min-width: 0;
        }

        .performance-secondary-heading h3 {
            margin: 0 0 7px;
            color: var(--primary);
            font-size: 20px;
        }

        .performance-secondary-heading > p:last-child {
            margin: 0;
            color: var(--text-secondary);
            font-size: 13px;
            line-height: 1.55;
        }

        .performance-secondary-eyebrow {
            margin: 0 0 4px;

            color: #527397;
            font-size: 11px;
            font-weight: 750;
            letter-spacing: 0.08em;
            text-transform: uppercase;
        }

        .performance-secondary-close {
            display: grid;
            width: 34px;
            height: 34px;
            flex: 0 0 34px;

            place-items: center;

            border: 1px solid #aabed2;
            border-radius: 8px;

            background: white;
            color: var(--primary);

            cursor: pointer;
            font: inherit;
            font-size: 22px;
            line-height: 1;
        }

        .performance-secondary-close:hover {
            border-color: var(--primary);
            background: var(--primary-light);
        }

        .performance-secondary-close:focus-visible {
            outline: 2px solid #4f86c6;
            outline-offset: 2px;
        }

        .performance-secondary-body {
            min-width: 0;
        }

        .performance-secondary-body .metric-table-card,
        .performance-secondary-body .efficiency-table-wrapper {
            max-width: 100%;
        }


        .performance-secondary-body .efficiency-table {
            width: max-content;
            min-width: 0;
        }

        .performance-secondary-body .metric-name-cell,
        .performance-secondary-body
        .efficiency-table
        .metric-column-header {
            min-width: 250px;
        }

        .performance-analysis-selector {
            display: flex;
            flex-direction: column;
            gap: 16px;
            min-width: 0;
        }

        .performance-analysis-selector.is-empty {
            padding: 14px;
            border: 1px dashed var(--border);
            border-radius: var(--radius-md);
            color: var(--text-secondary);
            background: var(--surface-soft);
        }

        .analysis-selector-group {
            padding: 12px;
            border: 1px solid var(--border);
            border-radius: var(--radius-md);
            background: #f7faff;
        }

        .analysis-selector-group h4 {
            margin: 0 0 10px;
            color: var(--primary);
            font-size: 13px;
        }

        .analysis-selector-buttons {
            display: flex;
            flex-direction: column;
            gap: 8px;
        }


        .analysis-selector-button {
            width: 100%;
            min-height: 42px;
            padding: 9px 11px;

            border: 1px solid #9fb6cf;
            border-radius: 8px;

            background: white;
            color: var(--primary);

            cursor: pointer;
            text-align: left;

            font: inherit;
            font-size: 13px;
            font-weight: 700;

            transition:
                border-color 0.16s ease,
                background 0.16s ease,
                color 0.16s ease,
                box-shadow 0.16s ease;
        }

        .analysis-selector-button:hover {
            border-color: var(--primary);
            background: #edf5fd;
        }

        .analysis-selector-button.is-selected {
            border-color: var(--primary);
            background: var(--primary);
            color: white;
            box-shadow: 0 4px 12px rgba(23, 54, 93, 0.20);
        }

        .analysis-selector-button:focus-visible {
            outline: 2px solid #4f86c6;
            outline-offset: 2px;
        }

        @media (max-width: 1100px) {
            .performance-analysis-layout {
                grid-template-columns:
                    minmax(0, 1fr)
                    minmax(260px, 0.75fr);
            }

            .performance-analysis-selector {
                grid-column: 1 / -1;
                display: grid;
                grid-template-columns: repeat(
                    auto-fit,
                    minmax(220px, 1fr)
                );
            }
        }


        /* -------------------------------------------------- */
        /* Analysis comparison workspace                       */
        /* -------------------------------------------------- */

        .comparison-workspace {
            display: flex;
            height: 100%;
            min-height: 0;
            flex-direction: column;
            gap: 16px;
        }

        .comparison-workspace-header {
            flex: 0 0 auto;
            padding: 18px 22px;

            border: 1px solid var(--border);
            border-radius: var(--radius-lg);

            background: var(--surface);
            box-shadow: var(--shadow-sm);
        }

        .comparison-workspace-header h1 {
            margin: 0 0 5px;
            color: var(--primary);
            font-size: 24px;
        }

        .comparison-workspace-header > div > p:last-child {
            margin: 0;
            color: var(--text-secondary);
            font-size: 14px;
        }

        .comparison-workspace-eyebrow {
            margin: 0 0 4px;

            color: #527397;
            font-size: 11px;
            font-weight: 750;
            letter-spacing: 0.08em;
            text-transform: uppercase;
        }

        .comparison-panels {
            display: grid;
            flex: 1 1 auto;
            min-height: 0;

            grid-template-columns:
                minmax(0, 1fr)
                1px
                minmax(0, 1fr);

            gap: 16px;
        }

        .comparison-divider {
            width: 1px;
            min-height: 100%;
            background: var(--border);
        }

        .comparison-panel {
            display: flex;
            min-width: 0;
            min-height: 0;
            flex-direction: column;

            border: 1px solid var(--border);
            border-radius: var(--radius-lg);

            background: var(--surface);
            box-shadow: var(--shadow-sm);

            overflow: hidden;
        }

        .comparison-panel-header {
            display: flex;
            flex: 0 0 auto;
            align-items: flex-start;
            justify-content: space-between;
            gap: 18px;

            padding: 16px 18px;

            border-bottom: 1px solid var(--border);
            background: #f8fbff;
        }

        .comparison-panel-heading {
            min-width: 0;
            flex: 1 1 auto;
        }

        .comparison-panel-heading h2 {
            margin: 0 0 5px;
            font-size: 20px;
        }

        .comparison-panel-heading > p:last-child {
            max-width: 620px;
            margin: 0;

            color: var(--text-secondary);
            font-size: 12px;
            line-height: 1.45;
        }

        .comparison-panel-eyebrow {
            margin: 0 0 3px;

            color: #527397;
            font-size: 10px;
            font-weight: 750;
            letter-spacing: 0.08em;
            text-transform: uppercase;
        }

        .comparison-panel-controls {
            display: grid;
            min-width: 210px;

            grid-template-columns: minmax(150px, 1fr) 36px;
            gap: 6px;
            align-items: end;
        }

        .comparison-selector-label {
            grid-column: 1 / -1;

            color: var(--text-secondary);
            font-size: 10px;
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
        }

        .comparison-view-selector {
            width: 100%;
            min-height: 36px;
            padding: 6px 9px;

            border: 1px solid #aabed2;
            border-radius: 8px;

            background: white;
            color: var(--primary);

            font: inherit;
            font-size: 12px;
            font-weight: 650;
        }

        .comparison-view-selector:focus-visible {
            outline: 2px solid #4f86c6;
            outline-offset: 2px;
        }

        .comparison-panel-control {
            display: grid;
            width: 36px;
            height: 36px;

            place-items: center;

            border: 1px solid #aabed2;
            border-radius: 8px;

            background: white;
            color: var(--primary);

            cursor: pointer;
            font: inherit;
        }

        .comparison-panel-control:hover {
            border-color: var(--primary);
            background: var(--primary-light);
        }

        .comparison-panel-control:focus-visible {
            outline: 2px solid #4f86c6;
            outline-offset: 2px;
        }

        .comparison-panel-content {
            flex: 1 1 auto;
            min-width: 0;
            min-height: 0;

            padding: 16px;

            overflow: auto;
            overscroll-behavior: contain;
            scrollbar-gutter: stable;
        }

        .comparison-analysis-view {
            display: none;
            min-width: 0;
        }

        .comparison-analysis-view.is-active {
            display: block;
            animation: tabFadeIn 0.22s ease;
        }

        .comparison-analysis-body {
            min-width: 0;
        }

        .comparison-analysis-body .application-panel {
            display: flex;
            height: auto;
            max-height: none;

            overflow: visible;
            padding-right: 0;
        }

        .comparison-analysis-body .workspace-panel {
            box-shadow: none;
        }

        .comparison-analysis-body .efficiency-table {
            width: max-content;
            min-width: 100%;
        }

        .comparison-analysis-body .metric-name-cell,
        .comparison-analysis-body
        .efficiency-table
        .metric-column-header {
            min-width: 255px;
        }

        .comparison-view-unavailable {
            padding: 24px;

            border: 1px dashed var(--border);
            border-radius: var(--radius-md);

            background: var(--surface-soft);
            color: var(--text-secondary);
            text-align: center;
        }

        .comparison-view-unavailable h3 {
            margin-top: 0;
        }

        /* Maximize/restore */

        .comparison-workspace[data-maximized-panel]
        .comparison-panels {
            grid-template-columns: minmax(0, 1fr);
        }

        .comparison-workspace[data-maximized-panel]
        .comparison-divider {
            display: none;
        }

        .comparison-panel.is-hidden-by-maximize {
            display: none;
        }

        .comparison-panel.is-maximized {
            width: 100%;
        }

        .comparison-panel.is-maximized
        .comparison-panel-control {
            border-color: var(--primary);
            background: var(--primary);
            color: white;
        }

        @media (max-width: 1050px) {
            .comparison-panels {
                grid-template-columns: 1fr;
                height: auto;
            }

            .comparison-divider {
                width: 100%;
                min-height: 1px;
                height: 1px;
            }

            .comparison-panel {
                min-height: 620px;
            }
        }

        @media (max-width: 720px) {
            html,
            body {
                height: auto;
                overflow: auto;
            }

            .report-container {
                height: auto;
            }

            .comparison-workspace {
                height: auto;
            }

            .comparison-panel-header {
                flex-direction: column;
            }

            .comparison-panel-controls {
                width: 100%;
                min-width: 0;
            }

            .comparison-panel-content {
                overflow: visible;
            }
        } 

        /* -------------------------------------------------- */
        /* Guided analysis navigation                          */
        /* -------------------------------------------------- */

        .guided-analysis-navigation {
            display: flex;
            height: 100%;
            min-height: 0;
            flex-direction: column;
        }

        .guided-navigation-header {
            display: flex;
            flex: 0 0 auto;
            align-items: flex-end;
            justify-content: space-between;

            border: 1px solid var(--border);
            border-radius: var(--radius-lg);

            background: var(--surface);
            box-shadow: var(--shadow-sm);
        }

        .guided-navigation-header h1 {
            color: var(--primary);
        }

        .guided-navigation-header > div:first-child > p:last-child {
            color: var(--text-secondary);
        }

        .guided-navigation-eyebrow,
        .guided-secondary-eyebrow {
            margin: 0 0 3px;

            color: #527397;
            font-size: 10px;
            font-weight: 750;
            letter-spacing: .08em;
            text-transform: uppercase;
        }

        .guided-primary-tabs {
            position: sticky;
            top: var(--report-header-height);
            z-index: 900;

            display: flex;
            flex: 0 0 auto;
            align-items: center;

            border: 1px solid var(--border);
            border-radius: var(--radius-md);

            background: var(--surface);
            box-shadow: var(--shadow-sm);
        }

        .guided-primary-tab-list {
            display: flex;
            flex: 1 1 auto;
            flex-wrap: wrap;
            align-items: center;

            min-width: 0;
        }

        .guided-primary-tab {
            border: 1px solid transparent;
            border-radius: 8px;

            background: transparent;
            color: var(--text-secondary);

            cursor: pointer;
            font: inherit;
            font-weight: 700;
        }

        .guided-primary-tab:hover {
            background: var(--primary-light);
            color: var(--primary);
        }

        .guided-primary-tab.is-active {
            border-color: var(--primary);
            background: var(--primary);
            color: white;
        }


        /* -------------------------------------------------- */
        /* Split analysis view                                 */
        /* -------------------------------------------------- */

        .guided-split-control {
            position: relative;

            flex: 0 0 auto;

            margin-left: auto;
        }

        .guided-split-button {
            display: grid;

            width: 34px;
            height: 34px;

            place-items: center;

            padding: 0;

            border: 1px solid #aabed2;
            border-radius: 7px;

            background: white;
            color: var(--primary);

            cursor: pointer;

            transition:
                border-color .15s ease,
                background .15s ease,
                color .15s ease,
                box-shadow .15s ease;
        }

        .guided-split-button svg {
            width: 18px;
            height: 18px;
        }

        .guided-split-button:hover {
            border-color: var(--primary);
            background: var(--primary-light);
        }

        .guided-split-button:focus-visible {
            outline: 2px solid #4f86c6;
            outline-offset: 2px;
        }

        .guided-split-control.has-secondary-view
        .guided-split-button {
            border-color: var(--primary);
            background: var(--primary);
            color: white;
        }

        .guided-split-menu {
            position: absolute;
            top: calc(100% + 7px);
            right: 0;
            z-index: 1200;

            width: 245px;

            padding: 6px;

            border: 1px solid var(--border);
            border-radius: 10px;

            background: white;
            box-shadow: 0 12px 30px rgba(20, 38, 63, .18);
        }

        .guided-split-menu[hidden] {
            display: none;
        }

        .guided-split-menu-title {
            padding: 5px 8px 7px;

            color: var(--text-secondary);

            font-size: 10px;
            font-weight: 750;
            letter-spacing: .06em;
            text-transform: uppercase;
        }

        /* -------------------------------------------------- */
        /* Export menu                                        */
        /* -------------------------------------------------- */

        .guided-export-control {
            position: relative;
            flex: 0 0 auto;
        }

        .guided-export-button {
            display: grid;

            width: 34px;
            height: 34px;

            place-items: center;

            padding: 0;

            border: 1px solid #aabed2;
            border-radius: 7px;

            background: white;
            color: var(--primary);

            cursor: pointer;

            transition:
                border-color .15s ease,
                background .15s ease,
                color .15s ease,
                box-shadow .15s ease;
        }

        .guided-export-button svg {
            width: 19px;
            height: 19px;
        }

        .guided-export-button:hover {
            border-color: var(--primary);
            background: var(--primary-light);
        }

        .guided-export-button:focus-visible {
            outline: 2px solid #4f86c6;
            outline-offset: 2px;
        }

        .guided-export-control.is-open
        .guided-export-button {
            border-color: var(--primary);
            background: var(--primary);
            color: white;
        }

        .guided-export-menu {
            position: absolute;
            top: calc(100% + 7px);
            right: 0;
            z-index: 1200;

            width: 280px;

            padding: 6px;

            border: 1px solid var(--border);
            border-radius: 10px;

            background: white;
            box-shadow: 0 12px 30px rgba(20, 38, 63, .18);
        }

        .guided-export-menu[hidden] {
            display: none;
        }

        .guided-export-menu-title {
            padding: 5px 8px 7px;

            color: var(--primary);
            font-size: 12px;
            font-weight: 800;
        }

        .guided-export-menu-group {
            padding: 5px 0;
        }

        .guided-export-menu-group
        + .guided-export-menu-group {
            margin-top: 4px;
            padding-top: 9px;

            border-top: 1px solid var(--border);
        }

        .guided-export-menu-group-title {
            padding: 3px 8px 5px;

            color: var(--text-secondary);
            font-size: 10px;
            font-weight: 750;
            letter-spacing: .07em;
            text-transform: uppercase;
        }

        .guided-export-option {
            display: block;

            width: 100%;
            padding: 8px 10px;

            border: 0;
            border-radius: 7px;

            background: transparent;
            color: #31465d;

            cursor: pointer;
            text-align: left;

            font: inherit;
            font-size: 12px;
            font-weight: 650;
        }

        .guided-export-option[hidden] {
            display: none;
        }

        .guided-export-option:hover {
            background: var(--primary-light);
            color: var(--primary);
        }

        .guided-export-option:focus-visible {
            outline: 2px solid #4f86c6;
            outline-offset: -2px;
        }

        /* -------------------------------------------------- */
        /* END Export menu                                    */
        /* -------------------------------------------------- */


        .guided-split-option {
            display: block;

            width: 100%;

            padding: 8px 10px;

            border: 0;
            border-radius: 6px;

            background: transparent;
            color: #31465d;

            cursor: pointer;

            font: inherit;
            font-size: 12px;
            font-weight: 650;
            text-align: left;
        }

        .guided-split-option:hover {
            background: var(--primary-light);
            color: var(--primary);
        }

        .guided-split-option.is-selected {
            background: #edf4fb;
            color: var(--primary);
            font-weight: 750;
        }

        .guided-split-option[hidden] {
            display: none;
        }

        /* -------------------------------------------------- */
        /* END Split analysis view                            */
        /* -------------------------------------------------- */

        .guided-analysis-stage {
            --comparison-panel-width: 48%;

            display: flex;
            flex: 1 1 auto;
            min-height: 0;
            gap: 10px;
        }

        .guided-primary-region {
            display: grid;
            flex: 1 1 auto;
            min-width: 0;
            min-height: 0;

            grid-template-columns:
                minmax(0, 1fr)
                180px;

            gap: 16px;
        }

        .guided-primary-panel,
        .guided-drilldown-panel,
        .guided-comparison-region {
            min-width: 0;
            min-height: 0;

            border: 1px solid var(--border);
            border-radius: var(--radius-lg);

            background: var(--surface);
            box-shadow: var(--shadow-sm);

            overflow: auto;
            overscroll-behavior: contain;
            scrollbar-gutter: stable;
        }

        .guided-primary-panel {
            padding: 10px;
        }

        .guided-analysis-navigation:not(.is-runtime-primary)
        .guided-runtime-selector-region {
            display: none;
        }

        .guided-analysis-navigation:not(.is-runtime-primary)
        .guided-primary-region {
            grid-template-columns: minmax(0, 1fr);
        }

        .guided-drilldown-panel {
            display: none;
        }

        .guided-primary-region.has-drilldown
        .guided-drilldown-panel {
            display: flex;
            flex-direction: column;
        }

        .guided-secondary-header {
            display: flex;
            flex: 0 0 auto;
            align-items: flex-start;
            justify-content: space-between;

            border-bottom: 1px solid var(--border);
            background: #f8fbff;
        }

        .guided-secondary-header h2 {
            margin: 0 0 2px;
            font-size: 17px;
        }

        .guided-secondary-header > div > p:last-child {
            margin: 0;
            color: var(--text-secondary);
            font-size: 10px;
            line-height: 1.35;
        }

        .guided-secondary-close {
            display: grid;
            width: 29px;
            height: 29px;
            flex: 0 0 29px;
            flex-basis: 29px;

            place-items: center;

            border: 1px solid #aabed2;
            border-radius: 8px;

            background: white;
            color: var(--primary);

            cursor: pointer;
            font: inherit;
            font-size: 18px;
        }

        .guided-secondary-content {
            min-width: 0;
            min-height: 0;
            padding: 10px;
            overflow: auto;
        }

        .guided-comparison-region {
            display: flex;

            flex: 0 0 var(--comparison-panel-width);

            min-width: 0;
            flex-direction: column;
        }

        .guided-comparison-region[hidden] {
            display: none;
        }

        .guided-analysis-view .application-panel {
            display: flex;
            height: auto;
            max-height: none;
            overflow: visible;
            padding-right: 0;
        }

        .guided-analysis-view .workspace-panel {
            box-shadow: none;
        }

        .guided-analysis-view {
            width: 100%;
            min-width: 0;
        }

        .guided-analysis-view .metric-table-card {
            width: 100%;
            max-width: 100%;
        }

        .guided-primary-panel,
        .guided-secondary-content {
            overflow: auto;
        }




        .guided-view-unavailable {
            padding: 24px;

            border: 1px dashed var(--border);
            border-radius: var(--radius-md);

            background: var(--surface-soft);
            color: var(--text-secondary);
            text-align: center;
        }

        @media (max-width: 1450px) {
            .guided-analysis-view .metric-name-cell,
            .guided-analysis-view
            .efficiency-table
            .metric-column-header {
                width: 185px;
                min-width: 185px;
            }

            .guided-analysis-view
            .efficiency-table th,
            .guided-analysis-view
            .efficiency-table td {
                padding-left: 8px;
                padding-right: 8px;
            }
        }


        /* -------------------------------------------------- */
        /* Compact layout for analysis-focused use             */
        /* -------------------------------------------------- */

        /* Compact Overview */
        .guided-analysis-view
        .application-panel
        > .workspace-panel:first-child
        > h2 {
            display: none;
        }

        .guided-analysis-view
        .application-panel
        > .workspace-panel:first-child {
            padding: 12px 14px;
        }

        .guided-analysis-view
        .application-panel
        > .workspace-panel:first-child
        .report-section {
            margin-bottom: 16px;
        }

        .guided-analysis-view
        .application-panel
        > .workspace-panel:first-child
        .report-section:last-child {
            margin-bottom: 0;
        }

        .guided-analysis-view
        .application-panel
        .report-section h3,
        .guided-analysis-view
        .application-panel
        > .workspace-panel
        > h2 {
            margin: 4px 0 10px;
            color: var(--primary);
            font-size: 18px;
            line-height: 1.25;
            font-weight: 700;
        }

        .guided-analysis-view
        .application-panel
        > .workspace-panel:first-child
        .metric-table {
            margin-top: 6px;
        }

        .guided-analysis-view
        .application-panel
        > .workspace-panel:first-child
        .metric-table th,
        .guided-analysis-view
        .application-panel
        > .workspace-panel:first-child
        .metric-table td {
            padding: 7px 10px;
        }

        /* Guided-workflow header */

        .guided-analysis-navigation {
            gap: 8px;
        }

        .guided-navigation-header {
            min-height: 0;
            padding: 7px 12px;
            gap: 12px;
        }

        .guided-navigation-header h1 {
            margin: 0 0 1px;
            font-size: 17px;
            line-height: 1.2;
        }

        .guided-navigation-header > div:first-child > p:last-child {
            margin: 0;
            font-size: 11px;
            line-height: 1.25;
        }

        .guided-navigation-eyebrow {
            display: none;
        }

        /* Primary navigation tabs */

        .guided-primary-tabs {
            gap: 3px;
            padding: 3px 5px;
        }

        .guided-primary-tab-list {
            gap: 3px;
        }

        .guided-primary-tab {
            min-height: 34px;
            padding: 6px 14px;
            font-size: 13px;
            line-height: 1.2;
        }

        /* Analysis regions */

        .guided-primary-region {
            display: grid;

            grid-template-columns: minmax(0, 1fr);
            grid-template-rows:
                auto
                minmax(0, 1fr);

            grid-template-areas:
                "selector"
                "primary";

            gap: 6px;

            min-width: 0;
            min-height: 0;
        }

        .guided-primary-region.has-drilldown {
            --primary-panel-width: 52%;

            grid-template-columns:
                minmax(360px, var(--primary-panel-width))
                8px
                minmax(360px, 1fr);

            grid-template-rows:
                auto
                minmax(0, 1fr);

            grid-template-areas:
                "selector divider detail"
                "primary  divider detail";

            gap: 6px 8px;
        }

        /***********************************/
        /*     Assign the grid areas       */    
        /***********************************/
        .guided-runtime-selector-region {
            grid-area: selector;

            min-width: 0;
        }

        .guided-primary-panel {
            grid-area: primary;
        }

        .guided-primary-region.has-drilldown
        .guided-panel-divider {
            grid-area: divider;
        }

        .guided-primary-region.has-drilldown
        .guided-drilldown-panel {
            grid-area: detail;
        }

        /***********************************/
        /*   END Assign the grid areas     */    
        /***********************************/

        .guided-panel-divider {
            display: none;
        }

        .guided-primary-region.has-drilldown
        .guided-panel-divider {
            display: block;
        }

        .guided-panel-divider {
            position: relative;

            width: 8px;
            min-width: 8px;

            border-radius: 5px;
            background: #d9e3ee;

            cursor: col-resize;
            touch-action: none;
        }

        .guided-panel-divider::after {
            position: absolute;
            top: 50%;
            left: 50%;

            width: 3px;
            height: 42px;

            border-radius: 3px;
            background: #7893ae;

            content: "";
            transform: translate(-50%, -50%);
        }

        .guided-panel-divider:hover,
        .guided-panel-divider.is-dragging {
            background: #bdd1e5;
        }

        .guided-panel-divider:focus-visible {
            outline: 2px solid #4f86c6;
            outline-offset: 2px;
        }

        .guided-comparison-divider {
            position: relative;

            display: block;

            width: 8px;
            min-width: 8px;

            border-radius: 5px;

            background: #d9e3ee;

            cursor: col-resize;
            touch-action: none;
        }

        .guided-comparison-divider[hidden] {
            display: none;
        }

        .guided-comparison-divider::after {
            position: absolute;

            top: 50%;
            left: 50%;

            width: 3px;
            height: 42px;

            border-radius: 3px;

            background: #7893ae;

            content: "";

            transform: translate(-50%, -50%);
        }

        .guided-comparison-divider:hover,
        .guided-comparison-divider.is-dragging {
            background: #bdd1e5;
        }

        .guided-comparison-divider:focus-visible {
            outline: 2px solid #4f86c6;
            outline-offset: 2px;
        }


        /* Runtime and resource selector */

        /* -------------------------------------------------- */
        /* Runtime analysis selector                          */
        /* -------------------------------------------------- */

        .guided-runtime-selector-region {
            display: flex;
            align-items: center;
            justify-content: flex-start;

            width: 100%;
            min-width: 0;

            padding: 4px 8px;

            border-left: 4px solid #4f86c6;
            border-radius: 6px;

            background: #edf5fd;

            overflow: visible;
        }

        .guided-drilldown-selector {
            display: inline-flex;
            flex-direction: row;
            flex-wrap: nowrap;
            align-items: center;

            gap: 10px;

            width: auto;
            min-height: 34px;

            padding: 4px 7px;

            border: 1px solid #b8cde2;
            border-radius: 7px;

            background: #eaf3fc;
        }

        .guided-runtime-selector-label {
            flex: 0 0 auto;

            padding: 0 3px;

            color: #315b85;

            font-size: 12px;
            font-weight: 750;

            white-space: nowrap;
        }

        .guided-drilldown-buttons {
            display: inline-flex;
            flex-direction: row;
            flex-wrap: nowrap;
            align-items: center;

            gap: 0;

            overflow: hidden;

            border: 1px solid #8faccc;
            border-radius: 6px;

            background: white;
        }

        .guided-drilldown-button {
            flex: 0 0 auto;

            min-height: 28px;
            padding: 4px 12px;

            border: 0;
            border-right: 1px solid #b8cde2;
            border-radius: 0;

            background: white;
            color: #244d78;

            cursor: pointer;

            font: inherit;
            font-size: 11px;
            font-weight: 700;

            white-space: nowrap;
        }

        .guided-drilldown-button:last-child {
            border-right: 0;
        }

        .guided-drilldown-button:hover {
            background: #dcecf9;
        }

        .guided-drilldown-button.is-selected {
            background: #315f8d;
            color: white;
        }


        /* Detailed-analysis header */

        .guided-secondary-header {
            padding: 9px 12px;
            gap: 10px;
        }

        .guided-secondary-eyebrow {
            display: none;
        }

        .guided-secondary-header h2 {
            margin-bottom: 2px;
        }

        .guided-secondary-close {
            width: 29px;
            height: 29px;
            flex-basis: 29px;
            font-size: 18px;
        }


        /* Give more visual priority to tables and analysis */

        .performance-interpretation p,
        .scaling-interpretation p {
            font-size: 14px;
            line-height: 1.55;
        }

        /* -------------------------------------------------- */
        /* Final responsive guided-layout overrides            */
        /* Must remain after the compact desktop rules.         */
        /* -------------------------------------------------- */

        /* Medium width:
        primary analysis above detailed analysis;
        selector remains on the right. */
        @media (max-width: 1250px) {
            .guided-primary-region.has-drilldown {
                grid-template-columns: minmax(0, 1fr);

                grid-template-areas:
                    "selector"
                    "primary"
                    "detail";

                gap: 8px;
            }

            .guided-primary-region.has-drilldown
            .guided-runtime-selector-region {
                grid-area: selector;

                width: 100%;
                min-width: 0;
            }

            .guided-primary-region.has-drilldown
            .guided-primary-panel {
                grid-area: primary;

                width: 100%;
                min-width: 0;
            }

            .guided-primary-region.has-drilldown
            .guided-drilldown-panel {
                grid-area: detail;

                width: 100%;
                min-width: 0;
                min-height: 520px;
            }

            .guided-primary-region.has-drilldown
            .guided-panel-divider {
                display: none;
            }
        }


        /* -------------------------------------------------- */
        /* Final responsive guided-layout overrides            */
        /* Must remain after the compact desktop rules.        */
        /* -------------------------------------------------- */


        /* -------------------------------------------------- */
        /* Narrow responsive layout                           */
        /* -------------------------------------------------- */

        @media (max-width: 850px) {

            /* ---------------------------------------------- */
            /* Viewport and persistent navigation             */
            /* ---------------------------------------------- */

            :root {
                --report-header-height: 64px;
            }

            html {
                height: auto;
                min-height: 100%;
                overflow-x: hidden;
            }

            body {
                min-height: 100vh;
                height: auto;
                overflow-x: hidden;
                overflow-y: auto;
            }

            /*
            * On narrow layouts the document itself scrolls.
            * Keep the report header and primary navigation
            * attached to the viewport.
            */
            .report-header {
                position: fixed;
                top: 0;
                left: 0;
                right: 0;
                z-index: 2000;

                height: var(--report-header-height);
                padding: 11px 14px;
            }

            .guided-primary-tabs {
                position: sticky;
                top: var(--report-header-height);
                z-index: 1900;

                flex-direction: row;
                flex-wrap: nowrap;
                align-items: flex-start;
            }

            /*
            * The report header is fixed and removed from normal flow.
            * The primary tabs remain in flow and become sticky below it.
            */
            .report-container {
                height: auto;
                padding-top: calc(var(--report-header-height) + 8px);
            }

            .guided-analysis-navigation {
                height: auto;
            }


            /* ---------------------------------------------- */
            /* Primary navigation                             */
            /* ---------------------------------------------- */

            .guided-navigation-header {
                align-items: stretch;
                flex-direction: column;
            }

            .guided-primary-tab-list {
                display: grid;

                flex: 1 1 auto;

                grid-template-columns:
                    repeat(auto-fit, minmax(170px, 1fr));

                gap: 5px;
            }

            .guided-primary-tab {
                width: 100%;
                min-height: 38px;

                padding: 7px 10px;

                font-size: 13px;
            }


            /* ---------------------------------------------- */
            /* Main analysis layout                           */
            /* ---------------------------------------------- */

            .guided-analysis-stage {
                flex-direction: column;
            }

            .guided-primary-region,
            .guided-primary-region.has-drilldown {
                grid-template-columns: minmax(0, 1fr);

                grid-template-areas:
                    "selector"
                    "primary"
                    "detail";

                gap: 10px;
            }

            .guided-primary-region
            .guided-primary-panel,
            .guided-primary-region.has-drilldown
            .guided-primary-panel {
                grid-area: primary;

                width: 100%;
                min-width: 0;
            }

            .guided-primary-region
            .guided-runtime-selector-region,
            .guided-primary-region.has-drilldown
            .guided-runtime-selector-region {
                grid-area: selector;

                width: 100%;
                min-width: 0;

                order: initial;
            }

            .guided-primary-region.has-drilldown
            .guided-drilldown-panel {
                grid-area: detail;

                width: 100%;
                min-width: 0;
                min-height: 520px;
            }

            .guided-primary-region.has-drilldown
            .guided-panel-divider {
                display: none;
            }


            /* ---------------------------------------------- */
            /* Runtime selector                               */
            /* ---------------------------------------------- */

            .guided-drilldown-selector {
                display: inline-flex;

                width: auto;
                max-width: 100%;

                flex-direction: row;
                flex-wrap: nowrap;
                align-items: center;

                gap: 8px;
            }

            .guided-drilldown-buttons {
                display: inline-flex;

                flex-direction: row;
                flex-wrap: nowrap;
            }


            /* ---------------------------------------------- */
            /* Analysis panels                                */
            /* ---------------------------------------------- */

            .guided-primary-panel,
            .guided-drilldown-panel,
            .guided-comparison-region {
                overflow: visible;
            }

            .guided-comparison-region {
                flex-basis: auto;
            }


            /* ---------------------------------------------- */
            /* Split and export controls                      */
            /* ---------------------------------------------- */

            .guided-split-control,
            .guided-export-control {
                flex: 0 0 auto;
            }

            .guided-split-button,
            .guided-export-button {
                width: 38px;
                height: 38px;
            }

            .guided-split-button svg,
            .guided-export-button svg {
                width: 20px;
                height: 20px;
            }

            .guided-split-menu {
                position: fixed;

                top: auto;
                right: 12px;
                bottom: 12px;
                left: 12px;

                width: auto;
            }

            .guided-export-menu {
                position: fixed;

                top: auto;
                right: 12px;
                bottom: 12px;
                left: 12px;

                width: auto;
            }


            .performance-assessment-view {
                overflow: visible;
            }

            .performance-analysis-layout {
                grid-template-columns: 1fr;
            }

            .performance-analysis-selector {
                grid-column: auto;
                display: flex;
            }


            /* ---------------------------------------------- */
            /* Mobile readability                             */
            /* ---------------------------------------------- */

            .report-header h1 {
                font-size: 19px;
            }

            .report-brand {
                font-size: 9px;
            }

            .guided-primary-panel,
            .guided-drilldown-panel {
                min-width: 0;
            }

            .guided-secondary-content {
                overflow: visible;
            }

            /* Metric tables remain horizontally scrollable on narrow screens. */
            .guided-analysis-view .metric-table-card {
                width: 100%;
                max-width: 100%;
                overflow-x: auto;
                overflow-y: visible;
                -webkit-overflow-scrolling: touch;
            }

            .guided-analysis-view .efficiency-table {
                width: max-content;
                min-width: 100%;
            }

            /*
            * Prevent long metric names from consuming most of the
            * mobile viewport. Wrap the metric label instead.
            */
            .guided-analysis-view .metric-name-cell,
            .guided-analysis-view
            .efficiency-table
            .metric-column-header {
                width: 150px;
                min-width: 150px;
                max-width: 150px;

                white-space: normal;
                overflow-wrap: break-word;
                word-break: normal;
            }
        }


        @page {
            size: A4;
            margin: 16mm 18mm 16mm 18mm;
        }

        @media print {
            /* A4 without the margins: tables and plots are fitted to it
               before printing (fitPrintableTables, fitPrintablePlots). */
            body.basicanalysis-print-mode
            .basicanalysis-printable-report {
                width: 174mm;
                max-width: 174mm;
            }

            .basicanalysis-printable-report p {
                overflow-wrap: anywhere;
            }
            .basicanalysis-printable-report .trace-header-note {
                break-inside: avoid-page;
                page-break-inside: avoid;
            }

            /* Plotly measures the labels of the plots in this element, out
               of the page: it must not be hidden with the rest. */
            body.basicanalysis-print-mode > #js-plotly-tester {
                display: block !important;
            }

            /* Buttons and icons do not work on paper. */
            .basicanalysis-printable-report .modebar-container {
                display: none !important;
            }
            .basicanalysis-printable-report .print-plot-shown {
                margin: 4px 0 0;
                font-size: 9.5pt !important;
                font-weight: 600;
                color: #31465d;
                break-after: avoid-page;
            }

            /* Complementary Metrics: title, question and blocks, open. */
            .basicanalysis-printable-report .cm-section > summary,
            .basicanalysis-printable-report .cm-block > summary {
                list-style: none;
            }
            .basicanalysis-printable-report .cm-section {
                margin-top: 18px;
            }
            .basicanalysis-printable-report .cm-section .cm-question {
                font-weight: 400;
                font-style: italic;
            }
            .basicanalysis-printable-report .cm-block {
                margin-top: 10px;
            }

            /* A plot is not split, and stays with its title and note. */
            .basicanalysis-printable-report .js-plotly-plot {
                break-inside: avoid-page;
                page-break-inside: avoid;
            }
            .basicanalysis-printable-report .cm-plot-title,
            .basicanalysis-printable-report .cm-plot-title + p,
            .basicanalysis-printable-report
            .cm-plot-title + p + .trace-header-note,
            .basicanalysis-printable-report .gpu-assessment-heading,
            .basicanalysis-printable-report .cm-question,
            .basicanalysis-printable-report summary,
            .basicanalysis-printable-report .cm-block-body p:has(+ div),
            .basicanalysis-printable-report
            .trace-header-note:has(+ .metric-table-card) {
                break-inside: avoid-page;
                page-break-inside: avoid;
                break-after: avoid-page;
                page-break-after: avoid;
            }
            .basicanalysis-printable-report summary {
                list-style: none;
                font-weight: 700;
            }

            /* Tables of the Complementary Metrics: the whole table, without
               scroll bars, in a compact form. */
            .basicanalysis-printable-report .print-keep-together {
                break-inside: avoid-page;
                page-break-inside: avoid;
            }
            .basicanalysis-printable-report .io-table-wrap,
            .basicanalysis-printable-report .io-files-table-wrap,
            .print-device-hwc-analysis .metric-table-card,
            .print-device-hwc-analysis .efficiency-table-wrapper {
                display: block;
                max-width: none !important;
                overflow: visible !important;
                box-shadow: none !important;
            }
            .print-device-hwc-analysis .gpu-assessment-card {
                margin: 6px 0 12px !important;
                border: 0 !important;
            }
            .print-device-hwc-analysis .device-hwc-indicators {
                display: table !important;
                width: auto !important;
                min-width: 0 !important;
                overflow: visible !important;
                border-radius: 0 !important;
                box-shadow: none !important;
            }
            .print-device-hwc-analysis .print-table-part {
                margin-bottom: 10px;
            }
            .print-device-hwc-analysis .device-hwc-indicators th,
            .print-device-hwc-analysis .device-hwc-indicators td {
                min-width: 0 !important;
                padding: 3px 6px !important;
                font-size: 8.5pt !important;
                line-height: 1.25;
                text-align: center;
            }
            .print-device-hwc-analysis .device-hwc-indicators th {
                position: static !important;
                white-space: normal !important;
            }
            .print-device-hwc-analysis .device-hwc-indicators td {
                white-space: nowrap;
            }
            .print-device-hwc-analysis .device-hwc-indicators th:first-child,
            .print-device-hwc-analysis .device-hwc-indicators td:first-child {
                text-align: left;
            }
            .print-device-hwc-analysis .device-hwc-indicators
            td:first-child {
                min-width: 135px !important;
                white-space: normal !important;
            }
            .print-device-hwc-analysis .device-hwc-indicators td code {
                padding: 0;
                background: none;
                font-size: 7.5pt !important;
                overflow-wrap: anywhere;
            }
            .print-device-hwc-analysis .cm-cell-ratio {
                display: block;
                font-size: 7pt;
                color: #5b6675;
            }
            .print-device-hwc-analysis .device-hwc-indicator-value {
                min-width: 62px !important;
                height: 21px !important;
                padding: 0 5px !important;
                font-size: 8.5pt !important;
            }
        }

        @media print {

            body.basicanalysis-print-mode {
                display: block !important;
                overflow: visible !important;
                background: white !important;
            }
        
            body.basicanalysis-print-mode
            .print-analysis-summary
            .analysis-summary-title {
                display: none !important;
            }

            body.basicanalysis-print-mode {
                font-size: 11pt;
                line-height: 1.45;
            }

            body.basicanalysis-print-mode p,
            body.basicanalysis-print-mode li,
            body.basicanalysis-print-mode
            .print-section-description,
            body.basicanalysis-print-mode
            .print-analysis-summary,
            body.basicanalysis-print-mode
            .metric-reference-value,
            body.basicanalysis-print-mode
            .metric-reference-causes {
                font-size: 11pt !important;
                line-height: 1.45 !important;
            }

            body.basicanalysis-print-mode h1 {
                font-size: 20pt !important;
                line-height: 1.2;
            }

            body.basicanalysis-print-mode h2 {
                font-size: 16pt !important;
                line-height: 1.25;
            }

            body.basicanalysis-print-mode h3 {
                font-size: 12pt !important;
                line-height: 1.3;
            }

            body.basicanalysis-print-mode
            > *:not(.basicanalysis-printable-report) {
                display: none !important;
            }

            body.basicanalysis-print-mode
            .basicanalysis-printable-report {
                display: block !important;
            }

            .basicanalysis-printable-report[hidden] {
                display: none;
            }

            body.basicanalysis-print-mode
            .print-export-style {
                width: max-content;
                max-width: 100%;
                overflow: visible;
            }

            body.basicanalysis-print-mode
            .print-export-style
            .efficiency-table-wrapper {
                width: max-content;
                max-width: 100%;
                overflow: visible;
            }

            body.basicanalysis-print-mode
            .print-export-style
            .efficiency-table {
                width: max-content !important;
                min-width: 0 !important;
            }

            body.basicanalysis-print-mode
            .print-export-style
            .metric-name-cell,
            body.basicanalysis-print-mode
            .print-export-style
            .metric-column-header {
                width: auto !important;
                min-width: 0 !important;
                white-space: nowrap;
            }

            body.basicanalysis-print-mode,
            body.basicanalysis-print-mode * {
                -webkit-print-color-adjust: exact !important;
                print-color-adjust: exact !important;
            }

            body.basicanalysis-print-mode
            .print-section-intro {
                break-inside: avoid-page;
                page-break-inside: avoid;
            }

            /* -------------------------------------------------- */
            /* Printable diagnosis as report prose                */
            /* -------------------------------------------------- */

            body.basicanalysis-print-mode
            .print-analysis-summary {
                margin: 14px 0 20px !important;
                padding: 0 !important;

                border: 0 !important;
                background: transparent !important;
                box-shadow: none !important;
            }


            /*
            * build_analysis_summary_html() creates its own
            * observation-box inside print-analysis-summary.
            */
            body.basicanalysis-print-mode
            .print-analysis-summary
            .observation-box {
                margin: 0 !important;
                padding: 0 !important;

                max-width: none !important;

                border: 0 !important;
                border-left: 0 !important;
                border-radius: 0 !important;

                background: transparent !important;
                background-image: none !important;

                box-shadow: none !important;
            }


            /*
            * Do not show the UI-oriented "Automatic diagnosis"
            * heading in the printable report.
            */
            body.basicanalysis-print-mode
            .print-analysis-summary
            .observation-box > h3:first-child {
                display: none !important;
            }

            /* -------------------------------------------------- */
            /* END Printable diagnosis as report prose            */
            /* -------------------------------------------------- */


            body.basicanalysis-print-mode
            .print-analysis-summary h3,
            body.basicanalysis-print-mode
            .print-analysis-summary h4 {
                margin: 12px 0 5px !important;

                color: #17365d;

                font-size: 12pt !important;
                font-weight: 700;
                line-height: 1.3;
            }

            body.basicanalysis-print-mode
            .print-analysis-summary h3:first-of-type,
            body.basicanalysis-print-mode
            .print-analysis-summary h4:first-of-type {
                margin-top: 0 !important;
            }


            body.basicanalysis-print-mode
            .print-analysis-summary p {
                margin: 0 0 10px !important;

                font-size: 11pt !important;
                line-height: 1.45 !important;

                color: #26394d;
            }

            body.basicanalysis-print-mode
            .execution-domain-analysis-group {
                margin-top: 14px;
                padding: 0 !important;

                border: 0 !important;
                background: transparent !important;
            }

            .print-execution-domain-label {
                margin: 10px 0 4px;
                padding: 4px 8px;

                color: #17365d;
                font-size: 12px;
                font-weight: 800;
                letter-spacing: .08em;
            }

            .print-execution-domains
            .print-analysis-summary
            .execution-domain-analysis-group
            + .execution-domain-analysis-group {
                margin-top: 16px;
                padding-top: 12px;
                border-top: 1px solid #dce3ec;
            }


            body.basicanalysis-print-mode
            .trace-table th,
            body.basicanalysis-print-mode
            .trace-table td {
                white-space: normal !important;

                overflow-wrap: anywhere;
                word-break: normal;

                font-size: 10px;
                padding: 6px 7px;
            }


            body.basicanalysis-print-mode
            .print-overview-block
            .metric-table {
                width: max-content !important;
                max-width: 100% !important;

                min-width: 0 !important;

                display: table !important;

                overflow: visible !important;
            }

            body.basicanalysis-print-mode
            .trace-header-note
            + .metric-table {
                width: max-content !important;
                max-width: 100% !important;

                min-width: 0 !important;

                display: table !important;
                overflow: visible !important;
            }

            body.basicanalysis-print-mode
            .trace-header-note
            + .metric-table {
                border-radius: 0 !important;
                border-left: 0 !important;
                border-right: 0 !important;

                box-shadow: none !important;
            }

            body.basicanalysis-print-mode
            .trace-header-note {
                font-size: 10pt !important;
                line-height: 1.35;
            }

            body.basicanalysis-print-mode
            .efficiency-scale-panel p,
            body.basicanalysis-print-mode
            .efficiency-scale-compact-labels {
                font-size: 10pt !important;
                line-height: 1.35;
            }

            /* -------------------------------------------------- */
            /* Only for GPU traces                                */
            /* -------------------------------------------------- */

            body.basicanalysis-print-mode
            .trace-config-mpi_gpu {
                width: 100% !important;
            }

            /* -------------------------------------------------- */
            /* Only for second column Trace config table          */
            /* -------------------------------------------------- */

            body.basicanalysis-print-mode
            .trace-config-table th:nth-child(2),
            body.basicanalysis-print-mode
            .trace-config-table td:nth-child(2) {
                width: 180px !important;
                min-width: 180px !important;
                max-width: 180px !important;

                white-space: normal !important;

                overflow-wrap: anywhere;
                word-break: break-word;
            }

            body.basicanalysis-print-mode
            .trace-config-table td:nth-child(2) code {
                white-space: normal !important;

                overflow-wrap: anywhere;
                word-break: break-word;

                font-size: 9.5pt !important;
            }

            /* -------------------------------------------------- */
            /* Printable Trace Configuration                      */
            /* -------------------------------------------------- */

            body.basicanalysis-print-mode
            .trace-config-table {
                display: table !important;

                width: max-content !important;
                max-width: 100% !important;
                min-width: 0 !important;

                table-layout: auto !important;

                overflow: visible !important;
                white-space: normal !important;

                font-size: 10pt !important;
            }


            body.basicanalysis-print-mode
            .trace-config-table th,
            body.basicanalysis-print-mode
            .trace-config-table td {
                width: auto !important;

                padding: 5px 8px !important;

                white-space: nowrap !important;

                font-size: 10pt !important;
                line-height: 1.3;
            }


            /* -------------------------------------------------- */
            /* Compact printable efficiency tables                */
            /* -------------------------------------------------- */

            body.basicanalysis-print-mode
            .print-metric-results {
                margin-bottom: 12px !important;

                border: 1px solid #dce3ec !important;
                border-radius: 4px !important;

                box-shadow: none !important;
            }


            body.basicanalysis-print-mode
            .print-metric-results
            .efficiency-table-wrapper {
                width: 100%;
                overflow: visible !important;
            }


            body.basicanalysis-print-mode
            .print-metric-results
            .efficiency-table {
                width: 100% !important;

                font-size: 10pt !important;

                border-collapse: separate;
                border-spacing: 0;
            }


            /*
            * Reduce row height.
            */
            body.basicanalysis-print-mode
            .print-metric-results
            .efficiency-table th,
            body.basicanalysis-print-mode
            .print-metric-results
            .efficiency-table td {
                padding-top: 4px !important;
                padding-bottom: 4px !important;

                padding-left: 7px !important;
                padding-right: 7px !important;

                border-bottom: 1px solid #e2e7ed !important;
            }

            /*
            * Preserve metric hierarchy in the first column.
            * This must override the generic printable TD padding above.
            */
            body.basicanalysis-print-mode
            .print-metric-results
            .efficiency-table
            td.metric-name-cell {
                padding-left: calc(
                    8px + (var(--metric-depth, 0) * 14px)
                ) !important;
            }

            /*
            * Column headers.
            */
            body.basicanalysis-print-mode
            .print-metric-results
            .efficiency-table thead th {
                position: static !important;

                font-size: 9.5pt !important;
                line-height: 1.25;

                background: #edf3f9;
            }


            /*
            * Metric names.
            */
            body.basicanalysis-print-mode
            .print-metric-results
            .metric-name-cell {
                position: static !important;

                min-width: 0 !important;

                font-size: 10pt !important;
                line-height: 1.3;

                box-shadow: none !important;
            }

            /*
            * Value columns should not reserve the large
            * interactive-report width.
            */
            body.basicanalysis-print-mode
            .print-metric-results
            .metric-value-cell {
                min-width: 0 !important;

                padding-left: 5px !important;
                padding-right: 5px !important;
            }


            /*
            * Compact colored efficiency cells.
            */
            body.basicanalysis-print-mode
            .print-metric-results
            .metric-value {
                width: auto !important;
                min-width: 62px !important;
                height: 25px !important;

                padding: 2px 6px !important;

                border-radius: 2px !important;

                font-size: 9.5pt !important;
                line-height: 1.15;

                box-shadow: none !important;
            }

            /* -------------------------------------------------- */
            /* Justify the report prose                           */
            /* -------------------------------------------------- */

            body.basicanalysis-print-mode
            .print-section-description,

            body.basicanalysis-print-mode
            .print-analysis-summary p,

            body.basicanalysis-print-mode
            .metric-reference-value,

            body.basicanalysis-print-mode
            .metric-reference-causes li,

            body.basicanalysis-print-mode
            .analysis-scope-note p {

                text-align: justify;
                text-justify: inter-word;
            }

            /* -------------------------------------------------- */
            /* Add space before every new analytical section      */
            /* -------------------------------------------------- */
            
            /*
            * Separate the main analytical stages:
            *   2 Parallel Runtime Model
            *   3 Runtime-Specific Analysis
            *
            * Padding is used instead of margin so the spacing is
            * preserved reliably across printed-page boundaries.
            */
            body.basicanalysis-print-mode
            .print-analysis-stage {
                margin-top: 0 !important;
                padding-top: 26px !important;
            }

            body.basicanalysis-print-mode
            .print-metric-section {
                margin-top: 30px;
            }

            body.basicanalysis-print-mode
            .print-metric-section:first-of-type {
                margin-top: 0;
            }

            body.basicanalysis-print-mode
            .print-section-header {
                margin-bottom: 14px;
            }

            /*
            * Compact colored efficiency cells.
            */
            body.basicanalysis-print-mode
            .efficiency-scale-panel {
                margin-top: 24px !important;
                margin-bottom: 30px !important;
            }

            /* -------------------------------------------------- */
            /* Metric Scope ordinary report text      */
            /* -------------------------------------------------- */
            body.basicanalysis-print-mode
            .analysis-scope-note {
                margin: 16px 0 20px !important;
                padding: 0 !important;

                border: 0 !important;
                border-left: 0 !important;
                border-radius: 0 !important;

                background: transparent !important;
                box-shadow: none !important;

                color: #26394d !important;
            }

            body.basicanalysis-print-mode
            .analysis-scope-note h3 {
                margin: 0 0 6px !important;

                color: #17365d !important;

                font-size: 12pt !important;
                font-weight: 700;
                letter-spacing: normal !important;
            }

            body.basicanalysis-print-mode
            .analysis-scope-note p {
                margin: 0 0 8px !important;

                color: #26394d !important;

                font-size: 11pt !important;
                line-height: 1.45 !important;

                text-align: justify;
            }

            /* -------------------------------------------------- */
            /* Appendix                                           */
            /* -------------------------------------------------- */

            body.basicanalysis-print-mode
            .print-appendix {
                break-before: page;
                page-break-before: always;
            }    

            /* -------------------------------------------------- */
            /* Scaling section                                    */
            /* -------------------------------------------------- */

            body.basicanalysis-print-mode
            .print-scaling-section {
                break-before: auto !important;
                page-break-before: auto !important;
                margin-top: 24px !important;
            }

            body.basicanalysis-print-mode
            .print-scaling-section
            .scaling-trends-grid {
                display: block !important;
            }

            body.basicanalysis-print-mode
            .print-scaling-section
            .scaling-trend-card {
                break-inside: avoid !important;
                page-break-inside: avoid !important;

                margin-bottom: 12px !important;
                overflow: visible !important;
            }

            body.basicanalysis-print-mode
            .print-scaling-section
            .scaling-trend-card:last-child {
                margin-bottom: 0 !important;
            }

            body.basicanalysis-print-mode
            .print-scaling-section
            .plotly-graph-div {
                break-inside: avoid !important;
                page-break-inside: avoid !important;
            }

            /* A scaling group may span pages */
            .scaling-analysis-group {
                break-inside: auto;
                page-break-inside: auto;
            }

            /* Do not orphan a Host/Device group heading */
            .scaling-analysis-group-header {
                break-after: avoid-page;
                page-break-after: avoid;
            }

            /* Keep each metric title + description + plot together */
            .scaling-factor-trends {
                break-inside: avoid-page;
                page-break-inside: avoid;
            }

            /* Additional protection against orphaned metric headings */
            .scaling-factor-trends-header {
                break-after: avoid-page;
                page-break-after: avoid;
            }

            /* Keep Performance scaling heading with its content */
            .scaling-trends-header {
                break-after: avoid-page;
                page-break-after: avoid;
            }   
         


            body.basicanalysis-print-mode
            .scaling-trend-card {
                box-shadow: none !important;
                border-radius: 5px !important;
            }

            body.basicanalysis-print-mode
            .scaling-factor-trends {
                margin-top: 10px !important;
                margin-bottom: 12px !important;
            }

            body.basicanalysis-print-mode
            .scaling-factor-trends-header {
                margin-bottom: 5px !important;
            }

        }        

        /* -------------------------------------------------- */
        /* Printable metric reference                         */
        /* -------------------------------------------------- */

        .metric-reference-list {
            display: block;
        }

        .metric-reference-card {
            margin: 0 0 14px;
            padding: 11px 13px;

            border: 1px solid #d7e0ea;
            border-radius: 8px;

            background: #ffffff;

            break-inside: avoid;
            page-break-inside: avoid;
        }

        .metric-reference-name {
            margin: 0 0 9px;

            color: #17365d;

            font-size: 15px;
            font-weight: 750;
        }

        .metric-reference-field {
            margin-top: 8px;
        }

        .metric-reference-field:first-of-type {
            margin-top: 0;
        }

        .metric-reference-label {
            margin-bottom: 3px;

            color: #53697f;

            font-size: 10px;
            font-weight: 750;

            letter-spacing: .04em;
            text-transform: uppercase;
        }

        .metric-reference-value {
            color: #26394d;

            font-size: 11px;
            line-height: 1.45;
        }

        .metric-reference-formula {
            padding: 6px 8px;

            border-radius: 5px;

            background: #f3f6f9;

            font-family:
                "SFMono-Regular",
                Consolas,
                "Liberation Mono",
                monospace;

            font-size: 10.5px;
        }

        .metric-reference-causes {
            margin: 4px 0 0;
            padding-left: 20px;

            color: #26394d;

            font-size: 11px;
            line-height: 1.4;
        }

        .metric-reference-causes li {
            margin-bottom: 2px;
        }

        body.basicanalysis-print-mode
        .metric-reference-name {
            font-size: 12pt !important;
            line-height: 1.3;
        }

        body.basicanalysis-print-mode
        .metric-reference-label {
            font-size: 9pt !important;
            line-height: 1.25;
        }

        body.basicanalysis-print-mode
        .metric-reference-value,
        body.basicanalysis-print-mode
        .metric-reference-causes {
            font-size: 11pt !important;
            line-height: 1.45;
        }

        body.basicanalysis-print-mode
        .metric-reference-formula {
            font-size: 10.5pt !important;
            line-height: 1.35;

            font-family:
                "SFMono-Regular",
                Consolas,
                "Liberation Mono",
                monospace;
        }

        /* -------------------------------------------------- */
        /* Scaling model                                      */
        /* -------------------------------------------------- */

        .scaling-model-panel {
            margin-bottom: 16px;
            padding: 14px 16px;

            border: 1px solid var(--border);
            border-radius: var(--radius-md);

            background: #f8fbff;
            box-shadow: var(--shadow-sm);
        }

        .scaling-model-header h3 {
            margin: 0 0 3px;
            color: var(--primary);
            font-size: 16px;
        }

        .scaling-model-header p {
            margin: 0 0 12px;
            color: var(--text-secondary);
            font-size: 12px;
        }

        .scaling-model-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(140px, 1fr));
            gap: 10px;
        }

        .scaling-model-item {
            padding: 9px 11px;

            border: 1px solid var(--border);
            border-radius: 8px;

            background: white;
        }

        .scaling-model-label {
            display: block;
            margin-bottom: 2px;

            color: var(--text-secondary);
            font-size: 10px;
            font-weight: 700;
            letter-spacing: .05em;
            text-transform: uppercase;
        }

        .scaling-model-item strong {
            color: var(--primary);
            font-size: 14px;
        }

        .scaling-model-warning {
            margin-top: 12px;
            padding: 9px 11px;

            border-left: 4px solid #c79a20;
            border-radius: 6px;

            background: #fff8e7;
            color: #5c4b1c;

            font-size: 12px;
        }

        .scaling-model-workload {
            margin-top: 6px;
            border-collapse: collapse;
        }

        .scaling-model-workload th,
        .scaling-model-workload td {
            padding: 2px 10px 2px 0;
            text-align: left;
        }

        @media (max-width: 700px) {
            .scaling-model-grid {
                grid-template-columns: 1fr;
            }
        }

        /* -------------------------------------------------- */
        /* Scaling Speed-Up and Efficiency plots              */
        /* -------------------------------------------------- */

        .scaling-trends-panel {
            margin-bottom: 22px;
        }

        .scaling-trends-header {
            margin-bottom: 14px;
        }

        .scaling-trends-header h3 {
            margin-bottom: 4px;
        }

        .scaling-trends-header p {
            margin: 0;
            color: var(--text-secondary);
            font-size: 14px;
        }

        .scaling-trends-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 16px;
            align-items: stretch;
        }

        .scaling-trend-card {
            min-width: 0;
            overflow: hidden;

            border: 1px solid var(--border);
            border-radius: var(--radius-md);
            background: white;
            box-shadow: var(--shadow-sm);
        }

        .scaling-trend-card .plotly-graph-div {
            width: 100% !important;
        }


        /* -------------------------------------------------- */
        /* Scaling Speed-Up and Efficiency plots              */
        /* -------------------------------------------------- */

        .scaling-factor-trends {
            margin-top: 18px;
            margin-bottom: 18px;
        }

        .scaling-factor-trends-header {
            margin-bottom: 12px;
        }

        .scaling-factor-trends-header h3 {
            margin-bottom: 4px;
        }

        .scaling-factor-trends-header p {
            margin: 0;
            color: var(--text-secondary);
            font-size: 14px;
        }

        .scaling-factor-trend-plot {
            width: 100%;
            min-width: 0;
        }

        .scaling-factor-trend-plot .plotly-graph-div {
            width: 100% !important;
        }

        /* -------------------------------------------------- */
        /* Scaling Analysis sections              */
        /* -------------------------------------------------- */
        .scaling-analysis-group {
            margin: 0 0 2rem 0;
        }

        .scaling-analysis-group-header {
            margin: 0 0 1rem 0;
            padding-bottom: 0.5rem;
            border-bottom: 1px solid #d6dee8;
        }

        .scaling-analysis-group-header h2 {
            margin: 0 0 0.35rem 0;
            color: #173a5e;
        }

        .scaling-analysis-group-header p {
            margin: 0;
            color: #52667a;
        }

        .scaling-analysis-group-content {
            margin-top: 1rem;
        }



        @media (max-width: 900px) {
            .scaling-trends-grid {
                grid-template-columns: 1fr;
            }
        }


        /* -------------------------------------------------- */
        /* Printable CSS for the guidance boxes               */
        /* -------------------------------------------------- */
        .print-guidance-note {
            margin: 8px 0 12px;
            padding: 10px 12px;

            border: 1px solid #b7cbe3;
            border-left: 5px solid #4c83bd;
            border-radius: 6px;

            background: #f4f8ff;
            color: #31465d;

            break-inside: avoid-page;
            page-break-inside: avoid;
        }

        .print-guidance-note h3 {
            margin: 0 0 5px;
            color: #17365d;
            font-size: 10.5pt;
        }

        .print-guidance-note p {
            margin: 4px 0;
            font-size: 8.5pt;
            line-height: 1.4;
        }

        .print-guidance-note p:last-child {
            margin-bottom: 0;
        }

</style>

        <script>
        const WORKSPACE_STATE_KEY = "basicAnalysis.workspace.v1";

        function readWorkspaceState() {
            try {
                return JSON.parse(localStorage.getItem(WORKSPACE_STATE_KEY)) || {};
            } catch (error) {
                return {};
            }
        }

        function writeWorkspaceState(update) {
            const state = Object.assign({}, readWorkspaceState(), update);
            try {
                localStorage.setItem(WORKSPACE_STATE_KEY, JSON.stringify(state));
            } catch (error) {
                // The report remains fully usable when storage is unavailable.
            }
        }

        function updateContextControls() {
            const layout = document.querySelector(".analysis-layout");
            const collapseButton = document.getElementById("sidebar-collapse-button");
            const maximizeButton = document.getElementById("sidebar-maximize-button");
            if (!layout) return;

            const collapsed = layout.classList.contains("sidebar-collapsed");
            const maximized = layout.classList.contains("context-maximized");

            if (collapseButton) {
                collapseButton.setAttribute("aria-expanded", collapsed ? "false" : "true");
                collapseButton.setAttribute(
                    "aria-label",
                    collapsed
                        ? "Show global performance overview"
                        : "Hide global performance overview"
                );
                collapseButton.title = collapsed
                    ? "Show global performance overview"
                    : "Hide global performance overview";
            }

            if (maximizeButton) {
                maximizeButton.setAttribute("aria-pressed", maximized ? "true" : "false");
                maximizeButton.setAttribute(
                    "aria-label",
                    maximized
                        ? "Restore split view"
                        : "Maximize global performance overview"
                );
                maximizeButton.title = maximized
                    ? "Restore split view"
                    : "Maximize global performance overview";
                const icon = maximizeButton.querySelector(".sidebar-maximize-icon");
                if (icon) icon.textContent = maximized ? "🗗" : "⛶";
            }
        }

        function toggleAnalysisSidebar(forceCollapsed, persist = true) {
            const layout = document.querySelector(".analysis-layout");
            if (!layout) return;

            const collapsed = typeof forceCollapsed === "boolean"
                ? forceCollapsed
                : !layout.classList.contains("sidebar-collapsed");

            if (collapsed) {
                layout.classList.remove("context-maximized");
            }
            layout.classList.toggle("sidebar-collapsed", collapsed);
            updateContextControls();

            if (persist) {
                writeWorkspaceState({
                    sidebarCollapsed: collapsed,
                    contextMaximized: false
                });
            }
        }

        function toggleContextMaximized(forceMaximized, persist = true) {
            const layout = document.querySelector(".analysis-layout");
            if (!layout || window.innerWidth <= 980) return;

            const maximized = typeof forceMaximized === "boolean"
                ? forceMaximized
                : !layout.classList.contains("context-maximized");

            if (maximized) {
                layout.classList.remove("sidebar-collapsed");
            }
            layout.classList.toggle("context-maximized", maximized);
            updateContextControls();

            const sidebar = document.querySelector(".analysis-sidebar");
            if (sidebar) sidebar.scrollTop = 0;

            if (persist) {
                writeWorkspaceState({
                    contextMaximized: maximized,
                    sidebarCollapsed: false
                });
            }
        }

        function showSidebarView(viewId, button, persist = true) {
            const views = document.getElementsByClassName("sidebar-view");
            for (let i = 0; i < views.length; i++) {
                views[i].classList.remove("active");
                views[i].setAttribute("hidden", "hidden");
            }

            const buttons = document.getElementsByClassName("sidebar-tab");
            for (let i = 0; i < buttons.length; i++) {
                buttons[i].classList.remove("active");
                buttons[i].setAttribute("aria-selected", "false");
                buttons[i].setAttribute("tabindex", "-1");
            }

            const view = document.getElementById(viewId);
            if (view) {
                view.classList.add("active");
                view.removeAttribute("hidden");
            }

            if (button) {
                button.classList.add("active");
                button.setAttribute("aria-selected", "true");
                button.setAttribute("tabindex", "0");
            }

            const sidebar = document.querySelector(".analysis-sidebar");
            if (sidebar) sidebar.scrollTop = 0;

            if (persist) writeWorkspaceState({ sidebarView: viewId });
        }

        function initializeSidebarTabs(savedViewId) {
            let activeButton = null;
            if (savedViewId) {
                activeButton = document.querySelector(
                    '.sidebar-tab[aria-controls="' + savedViewId + '"]'
                );
            }
            if (!activeButton) {
                activeButton = document.querySelector(".sidebar-tab.active");
            }
            if (activeButton) {
                showSidebarView(
                    activeButton.getAttribute("aria-controls"),
                    activeButton,
                    false
                );
            }

            const tabList = document.querySelector(".sidebar-tabs");
            if (!tabList) return;

            tabList.addEventListener("keydown", function(event) {
                if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") {
                    return;
                }

                const tabs = Array.from(
                    tabList.querySelectorAll(".sidebar-tab")
                );
                const currentIndex = tabs.indexOf(document.activeElement);
                if (currentIndex < 0) return;

                event.preventDefault();
                const direction = event.key === "ArrowRight" ? 1 : -1;
                const nextIndex = (currentIndex + direction + tabs.length) % tabs.length;
                const nextTab = tabs[nextIndex];

                nextTab.focus();
                showSidebarView(nextTab.getAttribute("aria-controls"), nextTab);
            });
        }

        function scrollSidebarToElement(elementId) {
            const sidebar = document.querySelector(".analysis-sidebar");
            const target = document.getElementById(elementId);
            if (!sidebar || !target) return;

            const sidebarRect = sidebar.getBoundingClientRect();
            const targetRect = target.getBoundingClientRect();
            const stickyHeader = sidebar.querySelector(".sidebar-header");
            const headerHeight = stickyHeader ? stickyHeader.offsetHeight : 0;
            const destination = sidebar.scrollTop
                + (targetRect.top - sidebarRect.top)
                - headerHeight
                - 12;

            sidebar.scrollTo({
                top: Math.max(0, destination),
                behavior: "smooth"
            });
        }

        function selectAnalysisView(viewId, button, persist = true) {
            const layout = document.querySelector(".analysis-layout");

            // A runtime component or execution domain opens a detailed analysis
            // in the right panel. If the global context is maximized, restore
            // the split layout automatically before showing the selected view.
            const sidebar = document.querySelector(".analysis-sidebar");
            const preservedSidebarScroll = sidebar ? sidebar.scrollTop : 0;

            if (layout && layout.classList.contains("context-maximized")) {
                toggleContextMaximized(false, false);
                if (sidebar) {
                    // Restoring split view changes the panel width but should not
                    // send the user back to the beginning of the runtime model.
                    window.requestAnimationFrame(function() {
                        sidebar.scrollTop = preservedSidebarScroll;
                    });
                }
            }

            const placeholder = document.getElementById("component-placeholder");
            if (placeholder) placeholder.style.display = "none";

            const views = document.getElementsByClassName("component-analysis-view");
            for (let i = 0; i < views.length; i++) {
                views[i].classList.remove("active");
                views[i].setAttribute("hidden", "hidden");
            }

            const buttons = document.getElementsByClassName("analysis-nav-button");
            for (let i = 0; i < buttons.length; i++) {
                buttons[i].classList.remove("active");
                buttons[i].setAttribute("aria-pressed", "false");
            }

            const view = document.getElementById(viewId);
            if (view) {
                view.classList.add("active");
                view.removeAttribute("hidden");
            }

            if (button) {
                button.classList.add("active");
                button.setAttribute("aria-pressed", "true");
            }

            const panel = document.querySelector(".component-panel");
            if (panel) panel.scrollTop = 0;

            if (persist) {
                writeWorkspaceState({
                    analysisView: viewId,
                    contextMaximized: false,
                    sidebarCollapsed: false
                });
            }
        }

        function showDetailView(viewId, button) {
            const views = document.getElementsByClassName("detail-view");
            for (let i = 0; i < views.length; i++) {
                views[i].classList.remove("active");
            }

            const buttons = document.getElementsByClassName("detail-tab-button");
            for (let i = 0; i < buttons.length; i++) {
                buttons[i].classList.remove("active");
            }

            const view = document.getElementById(viewId);
            if (view) view.classList.add("active");
            if (button) button.classList.add("active");
        }

        function initializeStickyHeader() {
            const header = document.querySelector(".report-header");
            if (!header) return;

            const scrollPanels = document.querySelectorAll(
                ".analysis-sidebar, .component-panel"
            );

            function updateHeaderShadow() {
                let isScrolled = window.scrollY > 0;

                for (let i = 0; i < scrollPanels.length; i++) {
                    if (scrollPanels[i].scrollTop > 0) {
                        isScrolled = true;
                        break;
                    }
                }

                header.classList.toggle("is-scrolled", isScrolled);
            }

            updateHeaderShadow();
            window.addEventListener("scroll", updateHeaderShadow, { passive: true });

            for (let i = 0; i < scrollPanels.length; i++) {
                scrollPanels[i].addEventListener(
                    "scroll",
                    updateHeaderShadow,
                    { passive: true }
                );
            }
        }

        function showPrimaryReportView(viewId, button) {
            const views = document.getElementsByClassName(
                "primary-report-view"
            );

            for (let index = 0; index < views.length; index++) {
                views[index].classList.remove("active");
                views[index].setAttribute("hidden", "hidden");
            }

            const buttons = document.getElementsByClassName(
                "primary-report-tab"
            );

            for (let index = 0; index < buttons.length; index++) {
                buttons[index].classList.remove("active");
                buttons[index].setAttribute(
                    "aria-selected",
                    "false"
                );
            }

            const selectedView = document.getElementById(
                viewId
            );

            if (selectedView) {
                selectedView.classList.add("active");
                selectedView.removeAttribute("hidden");
                selectedView.scrollTop = 0;
            }

            if (button) {
                button.classList.add("active");
                button.setAttribute(
                    "aria-selected",
                    "true"
                );
            }
        }

        function initializeWorkspace() {
            initializeStickyHeader();

            window.addEventListener("resize", function() {
                const layout = document.querySelector(".analysis-layout");
                if (!layout) return;
                if (window.innerWidth <= 980) {
                    layout.classList.remove("sidebar-collapsed");
                    layout.classList.remove("context-maximized");
                }
                updateContextControls();
            });

            const state = readWorkspaceState();
            initializeSidebarTabs(state.sidebarView);

            if (window.innerWidth > 980) {
                if (state.contextMaximized === true) {
                    toggleContextMaximized(true, false);
                } else if (state.sidebarCollapsed === true) {
                    toggleAnalysisSidebar(true, false);
                } else {
                    updateContextControls();
                }
            } else {
                updateContextControls();
            }

            if (state.analysisView) {
                const savedView = document.getElementById(state.analysisView);
                const savedButton = document.querySelector(
                    '.analysis-nav-button[data-analysis-target="' +
                    state.analysisView + '"]'
                );
                if (savedView && savedButton) {
                    selectAnalysisView(state.analysisView, savedButton, false);
                }
            }

            const firstButton = document.querySelector(".detail-tab-button");
            if (firstButton) {
                showDetailView(firstButton.dataset.target, firstButton);
                return;
            }

            const firstView = document.querySelector(".detail-view");
            if (firstView) firstView.classList.add("active");
        }

        function selectMetric(sectionId, metricKey) {
            const infoDict = window["metricInfo_" + sectionId];
            if (!infoDict || !infoDict[metricKey]) {
                return;
            }

            const info = infoDict[metricKey];
            const thresholds = window.effectiveThresholds
                ? window.effectiveThresholds(info.thresholds)
                : info.thresholds;

            document.getElementById(sectionId + "-info-title").innerText = info.title;
            document.getElementById(sectionId + "-info-type").innerText = info.type;
            document.getElementById(sectionId + "-info-meaning").innerText = info.meaning;
            document.getElementById(sectionId + "-info-interpretation").innerText =
                "Values below " + thresholds.attention + "%: "
                + info.low
                + " Values above " + thresholds.reference + "%: "
                + info.above100;

            document.getElementById(sectionId + "-info-action").innerText =
                "Next diagnostic step: " + info.action;

            const buttons = document.querySelectorAll(
                "#" + sectionId + " .metric-tree-button"
            );

            for (let i = 0; i < buttons.length; i++) {
                buttons[i].classList.remove("active");
            }

            if (event && event.target) {
                event.target.classList.add("active");
            }
        }

        
        function selectMetricCell(
            trigger,
            sectionId,
            metricKey,
            metricLabel,
            traceLabel,
            value
        ) {
            const infoDict = window[
                "metricInfo_" + sectionId
            ];

            if (!infoDict || !infoDict[metricKey]) {
                return;
            }

            const info = infoDict[metricKey];
            const thresholds = window.effectiveThresholds
                ? window.effectiveThresholds(info.thresholds, trigger)
                : info.thresholds;

            let valueText =
                value === null || value === undefined
                    ? "Non-Avail"
                    : value.toFixed(2) + "%";

            if (
                info.indicator
                && value !== null
                && value !== undefined
                && info.unit !== "%"
            ) {
                if (info.unit === "\u00d7") {
                    // Work ratios: 3 significant digits (256x, 26.0x, 7.12x).
                    valueText = (
                        value >= 100 ? value.toFixed(0)
                        : value >= 10 ? value.toFixed(1)
                        : value >= 1 ? value.toFixed(2)
                        : value.toPrecision(3)
                    ) + "\u00d7";
                } else if (info.unit === "s" || info.unit === "MB") {
                    valueText = value.toFixed(3) + " " + info.unit;
                } else {
                    valueText = value.toFixed(0) + " " + info.unit;
                }
            }

            let interpretation = "";

            if (
                value === null
                || value === undefined
            ) {
                interpretation =
                    "Metric is not available for this trace or configuration.";
            } else if (info.indicator) {
                // Indicators have no efficiency thresholds: higher is
                // not necessarily better. Texts that already state their
                // condition ("Below 1: ...", "Above 100%: ...") are shown
                // without the "Low values:" / "High values:" prefix.
                const ranged = function (prefix, text) {
                    text = (text || "").trim();
                    if (!text) {
                        return "";
                    }
                    return "\\n" + (/^(Below|Above)\\b/.test(text)
                        ? text : prefix + text);
                };
                interpretation =
                    "Indicator (not an efficiency). "
                    + (info.reading || "")
                    + ranged("Low values: ", info.low)
                    + ranged("High values: ", info.high);
            } else if (
                value > thresholds.reference
            ) {
                interpretation =
                    info.above100;
            } else if (
                value < thresholds.critical
            ) {
                interpretation =
                    "Critical value. " + info.low;
            } else if (
                value < thresholds.attention
            ) {
                interpretation =
                    "Requires attention. " + info.low;
            } else {
                interpretation =
                    "This component is probably not the dominant bottleneck.";
            }

            document.getElementById(
                "metric-details-title"
            ).innerText = info.title;

            document.getElementById(
                "metric-details-type"
            ).innerText = info.type;

            document.getElementById(
                "metric-details-trace"
            ).innerText = traceLabel;

            document.getElementById(
                "metric-details-value"
            ).innerText = valueText;

            const scalingNote = document.getElementById(
                "metric-details-scaling"
            );

            if (scalingNote) {
                const notes = (window.scalingRatioNotes || {})[metricKey];
                const traceIndex =
                    trigger && trigger.dataset
                        ? trigger.dataset.traceIndex
                        : undefined;
                // Traditional values (table without the workload ratio).
                const override =
                    trigger && trigger.dataset
                        ? trigger.dataset.scalingNote
                        : undefined;
                const text =
                    override !== undefined
                        ? override
                        : notes && traceIndex !== undefined
                        ? notes[traceIndex]
                        : "";

                scalingNote.innerText = text || "";
                scalingNote.hidden = !text;
            }

            document.getElementById(
                "metric-details-definition"
            ).innerText = info.meaning;

            document.getElementById(
                "metric-details-interpretation"
            ).innerText = interpretation;

            document.getElementById(
                "metric-details-action"
            ).innerText = info.action;

            fillComplementaryEvidence(metricKey);

            const modal = document.getElementById(
                "metric-details-modal"
            );

            if (!modal) {
                return;
            }

            modal.hidden = false;
            modal.setAttribute(
                "aria-hidden",
                "false"
            );

            document.body.classList.add(
                "metric-details-open"
            );

            const closeButton = modal.querySelector(
                ".metric-details-close"
            );

            if (closeButton) {
                closeButton.focus();
            }
        }        

        /* Links from a factor of the Heterogeneous Model to the sections
           of the Complementary Metrics view with its evidence
           (window.complementaryEvidence, written by that view). */
        function fillComplementaryEvidence(metricKey) {
            const block = document.getElementById("metric-details-evidence");
            const list = document.getElementById(
                "metric-details-evidence-list");
            if (!block || !list) {
                return;
            }
            const items = (window.complementaryEvidence || {})[metricKey];
            list.innerHTML = "";
            block.hidden = !items || !items.length;
            (items || []).forEach(function (item) {
                const entry = document.createElement("li");
                const link = document.createElement("a");
                link.href = "#device-hwc-cm-" + item.section;
                // The block title (Complementary evidence) says where the
                // links go: the section title only.
                link.textContent = item.title;
                link.addEventListener("click", function (event) {
                    event.preventDefault();
                    goToComplementarySection(item.section);
                });
                entry.appendChild(link);
                entry.appendChild(document.createTextNode(": " + item.text));
                list.appendChild(entry);
            });
        }

        /* Arrow next to a factor of the Heterogeneous Model table: opens
           its section of the Complementary Metrics. The arrow is drawn by
           CSS, so it is not in the CSV files. */
        document.addEventListener("DOMContentLoaded", function () {
            const sections = window.complementaryFactorSections || {};
            Object.keys(sections).forEach(function (key) {
                document.querySelectorAll(
                    ".efficiency-table .metric-value").forEach(
                    function (value) {
                    if (!(value.getAttribute("onclick") || "").includes(
                            "'" + key + "'")) {
                        return;
                    }
                    const name = value.closest("tr").cells[0];
                    if (name.querySelector(".cm-factor-link")) {
                        return;
                    }
                    const link = document.createElement("a");
                    link.className = "cm-factor-link";
                    link.href = "#device-hwc-cm-" + sections[key];
                    link.title = "Open this section of the Complementary "
                        + "Metrics";
                    link.setAttribute("aria-label", link.title);
                    link.setAttribute("data-html2canvas-ignore", "");
                    link.addEventListener("click", function (event) {
                        event.preventDefault();
                        event.stopPropagation();
                        goToComplementarySection(sections[key]);
                    });
                    name.appendChild(link);
                });
            });
        });

        function goToComplementarySection(section) {
            closeMetricDetails();
            const tab = document.querySelector(
                '[data-guided-primary-target="device-hwc"]');
            if (tab) {
                tab.click();
            }
            setTimeout(function () {
                const target = document.getElementById(
                    "device-hwc-cm-" + section);
                if (!target) {
                    return;
                }
                target.open = true;
                // The views scroll inside their panel, not the window.
                let panel = target.parentElement;
                while (panel && !/(auto|scroll)/.test(
                        getComputedStyle(panel).overflowY)) {
                    panel = panel.parentElement;
                }
                if (panel) {
                    panel.scrollTop += target.getBoundingClientRect().top
                        - panel.getBoundingClientRect().top - 8;
                } else {
                    target.scrollIntoView({block: "start"});
                }
            }, 150);
            return false;
        }

        function closeMetricDetails() {
            const modal = document.getElementById(
                "metric-details-modal"
            );

            if (!modal) {
                return;
            }

            modal.hidden = true;
            modal.setAttribute(
                "aria-hidden",
                "true"
            );

            document.body.classList.remove(
                "metric-details-open"
            );
        }

        /* Close the dialog with ESC */
        document.addEventListener(
            "keydown",
            function(event) {
                if (event.key === "Escape") {
                    closeMetricDetails();
                }
            }
        );


        function copyCommand(cmd) {
            navigator.clipboard.writeText(cmd).then(function() {
                alert("Paraver command copied to clipboard.");
            });
        }

        </script>
        </head>

        <body onload="initializeWorkspace()">

        <header class="report-header">
            <div class="report-header-content">
                <div>
                    <div class="report-brand">BasicAnalysis</div>
                    <h1>Performance Report</h1>
                </div>

            </div>
        </header>

        <main class="report-container">""" + """

        {workspace_html}

    """ + """</main>

        <div
            id="metric-details-modal"
            class="metric-details-modal"
            hidden
            aria-hidden="true"
        >
            <div
                class="metric-details-backdrop"
                onclick="closeMetricDetails()"
            ></div>

            <section
                class="metric-details-dialog"
                role="dialog"
                aria-modal="true"
                aria-labelledby="metric-details-title"
            >
                <button
                    type="button"
                    class="metric-details-close"
                    aria-label="Close metric details"
                    onclick="closeMetricDetails()"
                >
                    ×
                </button>

                <div class="metric-details-eyebrow">
                    Metric details
                </div>

                <h2 id="metric-details-title">
                    Metric details
                </h2>

                <div class="metric-details-context">
                    <span id="metric-details-type"></span>
                    <span id="metric-details-trace"></span>
                    <span id="metric-details-value"></span>
                </div>

                <p id="metric-details-scaling" class="metric-details-scaling" hidden></p>

                <div class="metric-details-section">
                    <h3>Definition</h3>
                    <p id="metric-details-definition"></p>
                </div>

                <div class="metric-details-section">
                    <h3>Interpretation</h3>
                    <p id="metric-details-interpretation"></p>
                </div>

                <div class="metric-details-section metric-details-next-step">
                    <h3>Next diagnostic step</h3>
                    <p id="metric-details-action"></p>
                </div>

                <div class="metric-details-section"
                     id="metric-details-evidence" hidden>
                    <h3>Complementary evidence</h3>
                    <ul id="metric-details-evidence-list"></ul>
                </div>
            </section>
        </div>

        <section
            class="basicanalysis-printable-report"
            data-basicanalysis-printable-report
            hidden
        >
            {printable_report_html}
        </section>

        {scaling_notes_script}
        {threshold_script}
        {table_csv_script}
        {report_pptx_script}
        </body>
        </html>
        """

    return(document.replace('{workspace_html}', workspace_html,)
         .replace('{printable_report_html}',printable_report_html,)
         .replace('{scaling_notes_script}', _scaling_notes_script(),)
         .replace('{threshold_script}', _threshold_script(),)
         .replace('{table_csv_script}', _TABLE_CSV_SCRIPT,)
         .replace('{report_pptx_script}', _assessment_pptx_script(),)
         # Last: the code of Plotly is not searched for other fields.
         .replace('{report_libraries}', _report_libraries_html())
      )



def plot_basicanalysis_interactive_report(metrics_result, analysis_result,
                                            report, report_model,
                                            trace_list, trace_processes,
                                            trace_tasks, trace_threads,
                                            trace_mode, cmdl_args):
    """Generate unified interactive HTML report."""

    output_html = os.path.join(os.getcwd(), "basicanalysis_interactive_report.html")

    html_content = build_basicanalysis_interactive_report_html(
        metrics_result,
        analysis_result,
        report,
        report_model,
        trace_list,
        trace_processes,
        trace_tasks,
        trace_threads,
        trace_mode,
        cmdl_args,
    )

    with open(output_html, "w") as output_file:
        output_file.write(html_content)

    print("Interactive report written to {}".format(output_html))

    return output_html


def build_basicanalysis_interactive_report_html(metrics_result,
                                                analysis_result,
                                                report, report_model,
                                                trace_list, trace_processes,
                                                trace_tasks, trace_threads,
                                                trace_mode, cmdl_args):
    """Build the unified interactive HTML report and return it."""

    other_metrics = metrics_result["other_metrics"]

    _set_scaling_context(
        metrics_result, analysis_result.get("raw_data", {}), trace_list)

    model = _report_execution_model(trace_mode, trace_list, metrics_result)

    report_traces = report.get("traces", [])

    trace_labels = _build_report_trace_labels(
        report_traces
    )

    trace_header_note = _build_trace_header_note(
        report,
        trace_labels,
    )

    trace_column_description = (
        _build_trace_column_description(
            report
        )
    )

    device_hwc_html = ""

    if _has_complementary_metrics(metrics_result, trace_list, trace_mode):
        gpu_traces, gpu_labels = _gpu_columns(
            trace_list, trace_labels, trace_mode)
        device_hwc_html = _build_device_hwc_section(
            metrics_result=metrics_result,
            trace_list=gpu_traces,
            trace_labels=gpu_labels,
            trace_header_note=trace_header_note,
            trace_column_description=trace_column_description,
            paraver_views={
                item["trace"]: (item["prv"], item["cuda_calls_cfg"])
                for item in report.get("resources", [])
                if item.get("cuda_calls_cfg")
            },
        )

    io_metrics_html = ""

    if _has_io_metrics(
        other_metrics,
        trace_list,
    ):
        io_metrics_html = _build_io_metrics_section(
            other_metrics=other_metrics,
            trace_list=trace_list,
            trace_labels=trace_labels,
            trace_header_note=trace_header_note,
            trace_column_description=trace_column_description,
        )

    overview_html = _build_comparison_notice_html(
        trace_list, trace_mode) + _build_overview_table_html(
        other_metrics,
        trace_list,
        trace_labels,
        has_gpu=model["has_gpu"],
        device_hwc_factors=metrics_result.get("device_hwc_factors"),
    )

    mod_factors = metrics_result.get("mod_factors", {})
    hybrid_factors = metrics_result.get("hybrid_factors", {})
    hyb_comm_omp_factors = metrics_result.get("hyb_comm_omp_factors", {})

    inner_model = _inner_model_name(trace_mode, trace_list)
    hybrid_metric_info = _build_hybrid_metric_info(inner_model)
    global_metric_info = _build_global_metric_info(
        is_hybrid=model["is_hybrid"]
    )


    if model["has_gpu"]:
        global_keys = [
            "global_eff",
            "parallel_eff",
            "load_balance",
            "comm_eff",
            "comp_scale",
        ]

        global_tree_kind = "global_gpu"

    else:
        global_keys = [
            "global_eff",
            "parallel_eff",
            "load_balance",
            "comm_eff",
            "comp_scale",
            "ipc_scale",
            "inst_scale",
            "freq_scale",
        ]

        global_tree_kind = "global"


    global_filtered_keys = []
    for key in global_keys:
        if key not in mod_factors:
            continue

        for trace in trace_list:
            if _clean_value(_read_metric(mod_factors, key, trace)) is not None:
                global_filtered_keys.append(key)
                break

    global_sources = {key: mod_factors for key in global_filtered_keys}

    global_html = _build_metric_tree_heatmap_section(
        metric_keys=global_filtered_keys,
        metric_info=global_metric_info,
        metric_sources=global_sources,
        trace_list=trace_list,
        trace_labels=trace_labels,
        title="Global Efficiency Metrics",
        section_id="global",
        header_label=APPLICATION,
        tree_kind=global_tree_kind,
        trace_header_note=trace_header_note,
        trace_column_description=trace_column_description,
        show_efficiency_scale=False,
    )


    # ---- Hybrid model tab
    if metrics_result["kind"] == "hybrid":
        hybrid_keys = list(HYBRID_ORDER)

        if inner_model == "OpenMP" and cmdl_args.hyb_mpiomp:
            hybrid_keys += OMP_COMM_ORDER

        hybrid_sources = {}
        for key in HYBRID_ORDER:
            hybrid_sources[key] = hybrid_factors
        for key in OMP_COMM_ORDER:
            hybrid_sources[key] = hyb_comm_omp_factors
        hybrid_html = _build_metric_tree_heatmap_section(
            metric_keys=hybrid_keys,
            metric_info=hybrid_metric_info,
            metric_sources=hybrid_sources,
            trace_list=trace_list,
            trace_labels=trace_labels,
            title="Parallel Programming Model: MPI + {}".format(inner_model),
            section_id="hybrid",
            header_label=hybrid_model_title(inner_model),
            tree_kind="hybrid",
            # Shown below the Application table, which explains the columns.
            trace_header_note="",
            trace_column_description=trace_column_description,
            runtime=inner_model,
            runtime_family=inner_model.lower(),
        )
    else:
        hybrid_html = "<p>Parallel programming model metrics are not available for simple traces.</p>"

    # ---- MPI+GPU execution-domain and device-runtime metrics
    host_html = "<p>Host execution-domain metrics are only available for MPI+GPU traces.</p>"
    device_html = "<p>Device execution-domain metrics are only available for MPI+GPU traces.</p>"

    execution_domains_html = ""

    # MPI+GPU and GPU without MPI share the Host/Device model.
    if (
        metrics_result["kind"] == "hybrid"
        and any(
            is_mpi_gpu_mode(trace_mode[trace])
            or is_host_gpu_mode(trace_mode[trace])
            for trace in trace_list
        )
    ):
        host_factors = metrics_result["host_factors"]
        device_factors = metrics_result["device_factors"]

        host_keys = [
            "host_global_eff",
            "host_parallel_eff",
            "mpi_parallel_eff",
            "mpi_load_balance",
            "mpi_comm_eff",
            "serial_eff",
            "transfer_eff",
            "host_other_eff",
            "dev_offload_eff",
            "host_comp_scale",
            "host_ipc_scale",
            "host_inst_scale",
            "host_freq_scale",
        ]
        device_keys = [
            "dev_global_eff",
            "dev_parallel_eff",
            "dev_load_balance",
            "dev_comm_eff",
            "dev_orches_eff",
            "dev_comp_scale",
        ]

        host_sources = {}
        host_sources = {
            key: host_factors
            for key in host_keys
        }

        device_sources = {key: device_factors for key in device_keys}

        host_filtered_keys = []
        for key in host_keys:
            source = host_sources[key]
            if any(
                _clean_value(_read_metric(source, key, trace)) is not None
                for trace in trace_list
            ):
                host_filtered_keys.append(key)

        device_filtered_keys = []
        for key in device_keys:
            source = device_sources[key]
            if any(
                _clean_value(_read_metric(source, key, trace)) is not None
                for trace in trace_list
            ):
                device_filtered_keys.append(key)

        host_html = _build_metric_tree_heatmap_section(
            metric_keys=host_filtered_keys,
            metric_info=TALP_METRIC_INFO,
            metric_sources=host_sources,
            trace_list=trace_list,
            trace_labels=trace_labels,
            title="Host Efficiency Metrics",
            section_id="host",
            header_label=HOST_DOMAIN,
            tree_kind="host",
            trace_header_note=trace_header_note,
            trace_column_description=trace_column_description,
        )

        device_html = _build_metric_tree_heatmap_section(
            metric_keys=device_filtered_keys,
            metric_info=TALP_METRIC_INFO,
            metric_sources=device_sources,
            trace_list=trace_list,
            trace_labels=trace_labels,
            title="Device Efficiency Metrics",
            section_id="device",
            # Same label as in the Heterogeneous Model, where the
            # traditional Device table is next to this one.
            header_label=(
                DEVICE_DOMAIN + " (workload-adjusted)"
                if _traditional_device_sources(
                    device_sources, metrics_result.get("device_factors"))
                else DEVICE_DOMAIN),
            tree_kind="device",
            trace_header_note=trace_header_note,
            trace_column_description=trace_column_description,
        )

        execution_domains_html = _build_execution_domains_section(
            host_metric_keys=host_filtered_keys,
            device_metric_keys=device_filtered_keys,
            host_sources=host_sources,
            device_sources=device_sources,
            trace_list=trace_list,
            trace_labels=trace_labels,
            trace_header_note=trace_header_note,
            trace_column_description=trace_column_description,
            metrics_result=metrics_result,
            show_runtime_model=model["show_runtime_model"],
        )        

    # ---- OpenMP runtime-specific efficiency metrics
    openmp_filtered_keys = []

    if (
        model["has_omp"]
        and "omp_talp_factors" in metrics_result
    ):
        omp_talp_factors = metrics_result["omp_talp_factors"]

        openmp_filtered_keys = []
        for key in OPENMP_ORDER:
            if key not in omp_talp_factors:
                continue

            for trace in trace_list:
                if _clean_value(_read_metric(omp_talp_factors, key, trace)) is not None:
                    openmp_filtered_keys.append(key)
                    break

        if openmp_filtered_keys:
            openmp_sources = {
                key: omp_talp_factors for key in openmp_filtered_keys
            }

            openmp_metrics_html = _build_metric_tree_heatmap_section(
                metric_keys=openmp_filtered_keys,
                metric_info=OPENMP_METRIC_INFO,
                metric_sources=openmp_sources,
                trace_list=trace_list,
                trace_labels=trace_labels,
                title="OpenMP Efficiency Metrics",
                section_id="openmp",
                header_label="OpenMP",
                tree_kind="openmp",
                trace_header_note=trace_header_note,
                trace_column_description=trace_column_description,
            )
            openmp_html = (
                openmp_metrics_html
                + _build_openmp_runtime_scope_note(
                    is_hybrid=model["is_hybrid"]
                )
            )
        else:
            openmp_html = (
                "<p>OpenMP efficiency metrics are not available for this trace configuration.</p>"
            )
            
    else:
        openmp_html = (
            "<p>OpenMP runtime-specific efficiency metrics are not available "
            "for this trace configuration.</p>"
        )

   
    trace_configuration_section = report_model.get_section(
        "trace-configuration"
    )

    if trace_configuration_section is None:
        raise ValueError(
            "The semantic report does not contain the "
            "'trace-configuration' section."
        )

    trace_config_html = render_trace_configuration(
        trace_configuration_section
    )


    execution_mapping_section = report_model.get_section(
        "execution-mapping"
    )

    if execution_mapping_section is None:
        raise ValueError(
            "The semantic report does not contain the "
            "'execution-mapping' section."
        )

    execution_mapping_html = render_execution_mapping(
        execution_mapping_section,
        trace_configuration_section.payload,
    )


    overview_section = report_model.get_section(
        "overview"
    )

    assessment_section = report_model.get_section(
        "performance-assessment"
    )

    runtime_section = report_model.get_section(
        "runtime-analysis"
    )

    resource_section = report_model.get_section(
        "resource-analysis"
    )

    scalability_section = report_model.get_section(
        "scalability-analysis"
    )


    if overview_section is None:
        raise ValueError(
            "The semantic report does not contain the "
            "'overview' section."
        )

    if assessment_section is None:
        raise ValueError(
            "The semantic report does not contain the "
            "'performance-assessment' section."
        )

    if runtime_section is None:
        raise ValueError(
            "The semantic report does not contain the "
            "'runtime-analysis' section."
        )

    resources_html = _build_resources_table_html(report)


    # --------------------------------------------------
    # Computation Scalability analysis
    # --------------------------------------------------

    computation_scalability_html = ""

    if scalability_section is not None:
        scalability_data = scalability_section.payload
        scalability_analysis = scalability_data.analysis

        scaling_guidance_html = (
            _build_scaling_guidance_html()
        )

        scaling_model_html = _build_scaling_model_html(
            scalability_data.scaling_info
        )

        configuration_description = _build_trace_column_description(
            report
        )

        scaling_trends_html = _build_scaling_trends_section_html(
            scalability_data=scalability_data,
            trace_labels=trace_labels,
            configuration_description=configuration_description,
        )   

        # --------------------------------------------------
        # Step 1: build semantic report views
        # --------------------------------------------------
        scalability_keys = [
            metric.metric_id
            for metric in scalability_analysis.metrics
        ]

        scalability_sources = {
            metric_key: mod_factors
            for metric_key in scalability_keys
        }

        if scalability_keys:
            computation_scalability_trend_html = (
                _build_metric_trend_plot_html(
                    metric_keys=scalability_keys,
                    metric_info=SIMPLE_METRIC_INFO,
                    metric_sources=scalability_sources,
                    trace_list=trace_list,
                    trace_labels=trace_labels,
                    title="Computation Scalability",
                    description=(
                        "Compare Computation Scalability and its available "
                        "IPC, Instruction, and Frequency components across "
                        "the analyzed configurations."
                    ),
                    x_axis_title=trace_column_description,
                    y_axis_title="Scalability (%)",
                    bounded_percentage=False,
                )
            )

            # --------------------------------------------------
            # Scope Explanation Scaling
            # --------------------------------------------------

            scalability_scope_html = """
            <div class="analysis-scope-note">
                <h3>Analysis scope</h3>
                <p>{description}</p>
            </div>
            """.format(
                description=html.escape(
                    scalability_analysis.description
                )
            )

            # --------------------------------------------------
            # Global Efficiency Linear plots
            # --------------------------------------------------
            scalability_factor_keys = [
                "global_eff",
                "parallel_eff",
                "comp_scale",
            ]

            scalability_factor_sources = {
                metric_key: mod_factors
                for metric_key in scalability_factor_keys
            }

            scalability_factors_trend_html = (
                _build_metric_trend_plot_html(
                    metric_keys=scalability_factor_keys,
                    metric_info=SIMPLE_METRIC_INFO,
                    metric_sources=scalability_factor_sources,
                    trace_list=trace_list,
                    trace_labels=trace_labels,
                    title="Global Efficiency",
                    description=(
                        "Compare the evolution of Global Efficiency, "
                        "Parallel Efficiency, and Computation Scalability "
                        "across the analyzed configurations."
                    ),
                    x_axis_title=trace_column_description,
                    y_axis_title="Efficiency / Scalability (%)",
                    bounded_percentage=False,
                )
            )

            # --------------------------------------------------
            # Parallel Efficiency Linear Plot
            # --------------------------------------------------
            parallel_efficiency_keys = [
                "parallel_eff",
                "load_balance",
                "comm_eff",
            ]

            parallel_efficiency_sources = {
                metric_key: mod_factors
                for metric_key in parallel_efficiency_keys
            }

            parallel_efficiency_trend_html = (
                _build_metric_trend_plot_html(
                    metric_keys=parallel_efficiency_keys,
                    metric_info=SIMPLE_METRIC_INFO,
                    metric_sources=parallel_efficiency_sources,
                    trace_list=trace_list,
                    trace_labels=trace_labels,
                    title="Parallel Efficiency",
                    description=(
                        "Compare Load Balance and Communication Efficiency "
                        "to identify which factor contributes most to the "
                        "evolution of Parallel Efficiency across the analyzed "
                        "configurations."
                    ),
                    x_axis_title=trace_column_description,
                )
            )

            # --------------------------------------------------
            # For Scaling Linear Plots
            # --------------------------------------------------

            parallel_runtime_trend_html = ""
            mpi_parallel_trend_html = ""
            inner_parallel_trend_html = ""

            openmp_runtime_trend_html = ""

            communication_trend_html = ""
            mpi_communication_trend_html = ""
            openmp_communication_trend_html = ""

            host_global_trend_html = ""
            host_parallel_trend_html = ""
            device_global_trend_html = ""
            device_parallel_trend_html = ""

            # Parallel Runtime

            if (
                model["has_omp"]
                and "omp_talp_factors" in metrics_result
            ):
                omp_talp_factors = metrics_result["omp_talp_factors"]

                openmp_runtime_sources = {
                    key: omp_talp_factors
                    for key in OPENMP_ORDER
                }

                openmp_runtime_trend_html = (
                    _build_metric_trend_plot_html(
                        metric_keys=OPENMP_ORDER,
                        metric_info=OPENMP_METRIC_INFO,
                        metric_sources=openmp_runtime_sources,
                        trace_list=trace_list,
                        trace_labels=trace_labels,
                        title="OpenMP Runtime-Specific Efficiency",
                        description=(
                            "Compare OpenMP Parallel Efficiency with its "
                            "Serial, Load Balance, and Scheduling components "
                            "across the analyzed configurations."
                        ),
                        x_axis_title=trace_column_description,
                    )
                )


            if model["is_hybrid"]:

                parallel_runtime_keys = [
                    "hybrid_eff",
                    "mpi_parallel_eff",
                    "omp_parallel_eff",
                ]

                parallel_runtime_sources = {
                    key: hybrid_factors
                    for key in parallel_runtime_keys
                }

                parallel_runtime_trend_html = (
                    _build_metric_trend_plot_html(
                        metric_keys=parallel_runtime_keys,
                        metric_info=hybrid_metric_info,
                        metric_sources=parallel_runtime_sources,
                        trace_list=trace_list,
                        trace_labels=trace_labels,
                        title="Parallel Runtime Contribution",
                        description=(
                            "Compare the contribution of MPI and {} to the "
                            "overall Hybrid Parallel Efficiency across the "
                            "analyzed configurations."
                        ).format(inner_model),
                        x_axis_title=trace_column_description,
                    )
                )

                mpi_parallel_keys = [
                    "mpi_parallel_eff",
                    "mpi_load_balance",
                    "mpi_comm_eff",
                ]

                mpi_parallel_sources = {
                    key: hybrid_factors
                    for key in mpi_parallel_keys
                }

                mpi_parallel_trend_html = (
                    _build_metric_trend_plot_html(
                        metric_keys=mpi_parallel_keys,
                        metric_info=hybrid_metric_info,
                        metric_sources=mpi_parallel_sources,
                        trace_list=trace_list,
                        trace_labels=trace_labels,
                        title="MPI Parallel Efficiency",
                        description=(
                            "Compare MPI Parallel Efficiency with MPI Load Balance "
                            "and MPI Communication Efficiency to identify the main "
                            "source of MPI parallel-efficiency loss across the "
                            "analyzed configurations."
                        ),
                        x_axis_title=trace_column_description,
                    )
                )

                inner_parallel_keys = [
                    "omp_parallel_eff",
                    "omp_load_balance",
                    "omp_comm_eff",
                ]

                inner_parallel_sources = {
                    key: hybrid_factors
                    for key in inner_parallel_keys
                }

                inner_parallel_trend_html = (
                    _build_metric_trend_plot_html(
                        metric_keys=inner_parallel_keys,
                        metric_info=hybrid_metric_info,
                        metric_sources=inner_parallel_sources,
                        trace_list=trace_list,
                        trace_labels=trace_labels,
                        title="{} Parallel Efficiency".format(
                            inner_model
                        ),
                        description=(
                            "Compare {0} Parallel Efficiency with {0} Load Balance "
                            "and {0} Communication Efficiency to identify the main "
                            "source of {0} parallel-efficiency loss across the "
                            "analyzed configurations."
                        ).format(
                            inner_model
                        ),
                        x_axis_title=trace_column_description,
                    )
                )

            # Communication Linear Plot
            if not model["is_hybrid"]:

                if model["has_mpi"]:
                    communication_keys = [
                        "comm_eff",
                        "serial_eff",
                        "transfer_eff",
                    ]

                    communication_sources = {
                        key: mod_factors
                        for key in communication_keys
                    }

                    communication_trend_html = (
                        _build_metric_trend_plot_html(
                            metric_keys=communication_keys,
                            metric_info=SIMPLE_METRIC_INFO,
                            metric_sources=communication_sources,
                            trace_list=trace_list,
                            trace_labels=trace_labels,
                            title="Communication Efficiency",
                            description=(
                                "Analyze the evolution of Communication Efficiency "
                                "across the analyzed configurations."
                                if not model["has_mpi"]
                                else
                                "Compare Communication Efficiency with its "
                                "Serialization and Transfer components across "
                                "the analyzed configurations."
                            ),
                            x_axis_title=trace_column_description,
                        )
                    )
            else:
                mpi_communication_keys = [
                    "mpi_comm_eff",
                    "serial_eff",
                    "transfer_eff",
                ]

                mpi_communication_sources = {
                    key: hybrid_factors
                    for key in mpi_communication_keys
                }

                mpi_communication_trend_html = (
                    _build_metric_trend_plot_html(
                        metric_keys=mpi_communication_keys,
                        metric_info=hybrid_metric_info,
                        metric_sources=mpi_communication_sources,
                        trace_list=trace_list,
                        trace_labels=trace_labels,
                        title="MPI Communication Efficiency",
                        description=(
                            "Compare MPI Communication Efficiency with its "
                            "Serialization and Transfer components across "
                            "the analyzed configurations."
                        ),
                        x_axis_title=trace_column_description,
                    )
                )

                if (
                    inner_model == "OpenMP"
                    and cmdl_args.hyb_mpiomp
                ):
                    openmp_communication_keys = [
                        "omp_comm_eff",
                        "omp_serial_eff",
                        "omp_transfer_eff",
                    ]

                    openmp_communication_sources = {
                        "omp_comm_eff": hybrid_factors,
                        "omp_serial_eff": hyb_comm_omp_factors,
                        "omp_transfer_eff": hyb_comm_omp_factors,
                    }

                    openmp_communication_trend_html = (
                        _build_metric_trend_plot_html(
                            metric_keys=openmp_communication_keys,
                            metric_info=hybrid_metric_info,
                            metric_sources=openmp_communication_sources,
                            trace_list=trace_list,
                            trace_labels=trace_labels,
                            title="OpenMP Communication Efficiency",
                            description=(
                                "Compare OpenMP Communication Efficiency with "
                                "its Serialization and Transfer components across "
                                "the analyzed configurations."
                            ),
                            x_axis_title=trace_column_description,
                        )
                    )


            # --------------------------------------------------
            # Host and Device plots
            # --------------------------------------------------
            if (
                model["is_hybrid"]
                and model["has_gpu"]
                and "host_factors" in metrics_result
                and "device_factors" in metrics_result
            ):
                host_factors = metrics_result["host_factors"]
                device_factors = metrics_result["device_factors"]            

                host_global_keys = [
                    "host_global_eff",
                    "host_parallel_eff",
                    "host_comp_scale",
                ]

                host_global_sources = {
                    key: host_factors
                    for key in host_global_keys
                }

                host_global_trend_html = (
                    _build_metric_trend_plot_html(
                        metric_keys=host_global_keys,
                        metric_info=TALP_METRIC_INFO,
                        metric_sources=host_global_sources,
                        trace_list=trace_list,
                        trace_labels=trace_labels,
                        title="Host Global Efficiency",
                        description=(
                            "Compare Host Global Efficiency with Host Parallel "
                            "Efficiency and Host Computation Scalability across "
                            "the analyzed configurations."
                        ),
                        x_axis_title=trace_column_description,
                        y_axis_title="Efficiency/Scalability (%)",
                        bounded_percentage=False,
                    )
                )

                host_parallel_keys = [
                    "host_parallel_eff",
                    "mpi_parallel_eff",
                    "host_other_eff",
                    "dev_offload_eff",
                ]

                host_parallel_sources = {
                    key: host_factors
                    for key in host_parallel_keys
                }

                host_parallel_trend_html = (
                    _build_metric_trend_plot_html(
                        metric_keys=host_parallel_keys,
                        metric_info=TALP_METRIC_INFO,
                        metric_sources=host_parallel_sources,
                        trace_list=trace_list,
                        trace_labels=trace_labels,
                        title="Host Parallel Efficiency",
                        description=(
                            "Compare Host Parallel Efficiency with MPI Parallel "
                            "Efficiency and Offloading Efficiency across "
                            "the analyzed configurations."
                        ),
                        x_axis_title=trace_column_description,
                    )
                )

                device_global_keys = [
                    "dev_global_eff",
                    "dev_parallel_eff",
                    "dev_comp_scale",
                ]

                device_global_sources = {
                    key: device_factors
                    for key in device_global_keys
                }

                device_global_trend_html = (
                    _build_metric_trend_plot_html(
                        metric_keys=device_global_keys,
                        metric_info=TALP_METRIC_INFO,
                        metric_sources=device_global_sources,
                        trace_list=trace_list,
                        trace_labels=trace_labels,
                        title="Device Global Efficiency",
                        description=(
                            "Compare Device Global Efficiency with Device Parallel "
                            "Efficiency and Device Computation Scalability across "
                            "the analyzed configurations."
                        ),
                        x_axis_title=trace_column_description,
                        y_axis_title="Efficiency / Scalability (%)",
                        bounded_percentage=False,
                    )
                )


                device_parallel_keys = [
                    "dev_parallel_eff",
                    "dev_load_balance",
                    "dev_comm_eff",
                    "dev_orches_eff",
                ]

                device_parallel_sources = {
                    key: device_factors
                    for key in device_parallel_keys
                }

                device_parallel_trend_html = (
                    _build_metric_trend_plot_html(
                        metric_keys=device_parallel_keys,
                        metric_info=TALP_METRIC_INFO,
                        metric_sources=device_parallel_sources,
                        trace_list=trace_list,
                        trace_labels=trace_labels,
                        title="Device Parallel Efficiency",
                        description=(
                            "Compare Device Parallel Efficiency with Device Load "
                            "Balance, Device Communication Efficiency, and Device "
                            "Orchestration Efficiency across the analyzed configurations."
                        ),
                        x_axis_title=trace_column_description,
                    )
                )

            # --------------------------------------------------
            # Build Scaling Overview
            # --------------------------------------------------

            scaling_overview_html = (
                _build_scaling_analysis_group(
                    title="Scaling Overview",
                    description=(
                        "Verify the scaling model used for the analysis and compare "
                        "measured Speedup and Efficiency with their ideal behavior."
                    ),
                    content=(
                        scaling_model_html
                        + scaling_trends_html
                    ),
                )
            )

            # --------------------------------------------------
            # Build Global Efficiency Analysis
            # --------------------------------------------------

            global_efficiency_analysis_html = (
                _build_scaling_analysis_group(
                    title="Global Efficiency Analysis",
                    description=(
                        "Analyze how Global Efficiency evolves with scale and "
                        "examine the contribution of Computation Scalability."
                    ),
                    content=(
                        scalability_factors_trend_html
                        + computation_scalability_trend_html
                    ),
                )
            )

            # --------------------------------------------------
            # Build Parallel Efficiency Analysis
            # --------------------------------------------------

            parallel_efficiency_analysis_content = (
                parallel_efficiency_trend_html
                + parallel_runtime_trend_html
                + mpi_parallel_trend_html
                + inner_parallel_trend_html
                + communication_trend_html
                + mpi_communication_trend_html
                + openmp_communication_trend_html
                + openmp_runtime_trend_html
            )

            parallel_efficiency_analysis_html = (
                _build_scaling_analysis_group(
                    title="Parallel Efficiency Analysis",
                    description=(
                        "Analyze the factors affecting Parallel Efficiency and, "
                        "for hybrid applications, identify the contribution of "
                        "each parallel runtime."
                    ),
                    content=parallel_efficiency_analysis_content,
                )
            )

            # --------------------------------------------------
            # Build Parallel Efficiency Analysis
            # --------------------------------------------------

            execution_domain_analysis_content = (
                device_global_trend_html
                + device_parallel_trend_html
                + host_global_trend_html
                + host_parallel_trend_html
            )

            execution_domain_analysis_html = (
                _build_scaling_analysis_group(
                    title="Heterogeneous Model Analysis",
                    description=(
                        "Examine accelerator-related scalability from complementary "
                        "Host and Device execution-domain perspectives."
                    ),
                    content=execution_domain_analysis_content,
                )
            )

            # --------------------------------------------------
            # Compose all scaling plots
            # --------------------------------------------------
            # nsys2prv traces: the Application-model trends (Global and
            # Parallel Efficiency Analysis) and their scope note belong to
            # the Runtime Model, which is not shown.
            if not model["show_runtime_model"]:
                global_efficiency_analysis_html = ""
                parallel_efficiency_analysis_html = ""
                scalability_scope_html = ""

            computation_scalability_html = (
                scaling_guidance_html
                + scaling_overview_html
                + global_efficiency_analysis_html
                + parallel_efficiency_analysis_html
                + execution_domain_analysis_html
                + scalability_scope_html
            )

    # --------------------------------------------------
    # Step 1: build semantic report views
    # --------------------------------------------------

    overview_view_html = _build_overview_view(
        trace_config_html=trace_config_html,
        execution_mapping_html=execution_mapping_html,
        trace_header_note=trace_header_note,
        overview_html=overview_html,
        resources_html=resources_html,
        has_execution_domains=(
            resource_section is not None
        ),
        has_scaling=(
            scalability_section is not None
        ),
        has_runtime_model=model["show_runtime_model"],
    )

    runtime_model_views = _build_parallel_runtime_model_views(
        model=model,
        mod_factors=mod_factors,
        trace_list=trace_list,
        trace_labels=trace_labels,
        trace_header_note=trace_header_note,
        trace_column_description=trace_column_description,
        global_html=global_html,
        hybrid_html=hybrid_html,
        inner_model=inner_model,
    )

    # --------------------------------------------------
    # Step 3: build MPI runtime-specific component analysis
    # --------------------------------------------------
    mpi_html = ""

    if model["has_mpi"]:
        if model["is_hybrid"]:
            mpi_keys = [
                "mpi_parallel_eff",
                "mpi_load_balance",
                "mpi_comm_eff",
                "serial_eff",
                "transfer_eff",
            ]
            mpi_metric_info = hybrid_metric_info
            mpi_sources = {
                key: hybrid_factors for key in mpi_keys
            }
            mpi_tree_kind = "runtime_mpi"
        else:
            mpi_keys = [
                "parallel_eff",
                "load_balance",
                "comm_eff",
                "serial_eff",
                "transfer_eff",
            ]
            mpi_metric_info = SIMPLE_METRIC_INFO
            mpi_sources = {
                key: mod_factors for key in mpi_keys
            }
            mpi_tree_kind = "runtime_global"

        mpi_filtered_keys = []
        for key in mpi_keys:
            source = mpi_sources[key]
            if any(
                _clean_value(_read_metric(source, key, trace)) is not None
                for trace in trace_list
            ):
                mpi_filtered_keys.append(key)

        if mpi_filtered_keys:
            mpi_html = _build_metric_tree_heatmap_section(
                metric_keys=mpi_filtered_keys,
                metric_info=mpi_metric_info,
                metric_sources=mpi_sources,
                trace_list=trace_list,
                trace_labels=trace_labels,
                title="MPI Efficiency Metrics",
                section_id="mpi-runtime",
                header_label=outer_level_name() if model["runtime_model_hybrid"] else "MPI",
                tree_kind=mpi_tree_kind,
                trace_header_note=trace_header_note,
                trace_column_description=trace_column_description,
            )

    # --------------------------------------------------
    # Step 3 revision: accelerator runtime contribution
    # --------------------------------------------------
    accelerator_html = ""

    if model["runtime_model_hybrid"]:
        accelerator_keys = [
            "omp_parallel_eff",
            "omp_load_balance",
            "omp_comm_eff",
        ]
        accelerator_sources = {
            key: hybrid_factors for key in accelerator_keys
        }
        accelerator_filtered_keys = [
            key for key in accelerator_keys
            if any(
                _clean_value(
                    _read_metric(accelerator_sources[key], key, trace)
                ) is not None
                for trace in trace_list
            )
        ]

        if accelerator_filtered_keys:
            accelerator_scope_note = (
                "<div class='analysis-scope-note'>"
                "<h3>Metric scope</h3>"
                "<p>These metrics quantify the {0} contribution within the "
                "Hybrid (MPI+{0}) multiplicative model.{1}</p></div>"
            ).format(
                html.escape(inner_model),
                " Use the Heterogeneous Model view to inspect complementary "
                "Host and Device evidence and determine where the "
                "accelerator-related inefficiency manifests."
                if model["has_gpu"] else "",
            )

            accelerator_metrics_html = _build_metric_tree_heatmap_section(
                metric_keys=accelerator_filtered_keys,
                metric_info=hybrid_metric_info,
                metric_sources=accelerator_sources,
                trace_list=trace_list,
                trace_labels=trace_labels,
                title="{} Runtime Contribution Metrics".format(inner_model),
                section_id="accelerator-runtime",
                header_label=inner_level_name(inner_model),
                tree_kind="runtime_inner",
                trace_header_note=trace_header_note,
                trace_column_description=trace_column_description,
                runtime=inner_model,
                runtime_family=inner_model.lower(),
            )

            accelerator_html = (
                accelerator_metrics_html + accelerator_scope_note
            )

    # nsys2prv traces: no Runtime Model view and no runtime drill-downs.
    if not model["show_runtime_model"]:
        mpi_html = ""
        accelerator_html = ""

    analysis_views = _build_component_views(
        model=model,
        inner_model=inner_model,
        mpi_html=mpi_html,
        accelerator_html=accelerator_html,
        openmp_filtered_keys=openmp_filtered_keys,
        openmp_html=openmp_html,
        host_html=host_html,
        device_html=device_html,
    )

    component_html = {
        "mpi-runtime": mpi_html,
        "openmp-runtime": openmp_html,
        "accelerator-runtime": accelerator_html,
        "host-analysis": host_html,
        "device-analysis": device_html,
    }

    if not model["show_runtime_model"]:
        parallel_runtime_model_html = ""
    elif runtime_model_views:
        parallel_runtime_model_html = runtime_model_views[0]["html"]
    else:
        parallel_runtime_model_html = (
            "<p>No Runtime Model is available.</p>"
        )

    rendered_analysis_html = {
        "overview": overview_view_html,

        "parallel-runtime-model": (
            parallel_runtime_model_html
        ),

        "execution-domains": (
            execution_domains_html
        ),

        "computation-scalability": (
            computation_scalability_html
        ),

        "mpi-runtime": mpi_html,
        "openmp-runtime": openmp_html,
        "accelerator-runtime": accelerator_html,

        "host-analysis": host_html,
        "device-analysis": device_html,
        "io-metrics": io_metrics_html,
        "device-hwc": device_hwc_html,
    }

    analysis_catalogue = build_analysis_catalogue(
        overview_section=overview_section,
        runtime_section=runtime_section,
        resource_section=resource_section,
        scalability_section=scalability_section,
        rendered_html=rendered_analysis_html,
        include_runtime_model=model["show_runtime_model"],
    )

    if USE_GUIDED_ANALYSIS_NAVIGATION:
        workspace_html = render_analysis_navigation(
            catalogue=analysis_catalogue,
        )
    else:
        performance_assessment_html = (
            render_performance_assessment(
                assessment_section=assessment_section,
                runtime_section=runtime_section,
                resource_section=resource_section,
                parallel_runtime_model_html=(
                    parallel_runtime_model_html
                ),
                component_html=component_html,
            )
        )

        workspace_html = _build_primary_report_navigation(
            overview_html=overview_view_html,
            performance_assessment_html=(
                performance_assessment_html
            ),
        )

    printable_report_body = (
        _build_basicanalysis_printable_report_html(
            metrics_result=metrics_result,
            analysis_result=analysis_result,
            report=report,
            report_model=report_model,
            trace_list=trace_list,
            trace_processes=trace_processes,
            trace_tasks=trace_tasks,
            trace_threads=trace_threads,
            trace_mode=trace_mode,
            cmdl_args=cmdl_args,
            scalability_section=scalability_section,
            standalone=False,
        )
    )



    html_content = _build_interactive_report_document(
        workspace_html=workspace_html, printable_report_html=printable_report_body,
    )

    return html_content



def _build_single_runtime_metric_info(runtime_name):
    """Build runtime-labelled metadata for a single-runtime POP model.

    The underlying metric identifiers remain the standard simple-model keys,
    but the printable report explicitly identifies the active runtime so that
    pure MPI, OpenMP, CUDA, and other single-runtime reports use the same
    analytical vocabulary as composed-runtime reports.
    """
    metric_info = METRIC_PROVIDER.clone(SIMPLE_METRIC_INFO)

    runtime_name = runtime_name or "Parallel runtime"

    metric_info["parallel_eff"]["label"] = (
        "{} Parallel efficiency".format(runtime_name)
    )
    metric_info["parallel_eff"]["short_label"] = (
        "{} PE".format(runtime_name)
    )
    metric_info["parallel_eff"]["type"] = (
        "{} runtime metric".format(runtime_name)
    )

    metric_info["load_balance"]["label"] = (
        "  -- {} Load balance".format(runtime_name)
    )
    metric_info["load_balance"]["short_label"] = (
        "{} LB".format(runtime_name)
    )
    metric_info["load_balance"]["type"] = (
        "{} runtime sub-metric".format(runtime_name)
    )

    metric_info["comm_eff"]["label"] = (
        "  -- {} Communication efficiency".format(runtime_name)
    )
    metric_info["comm_eff"]["short_label"] = (
        "{} Comm".format(runtime_name)
    )
    metric_info["comm_eff"]["type"] = (
        "{} runtime sub-metric".format(runtime_name)
    )

    metric_info["serial_eff"]["label"] = (
        "     -- {} Serialization efficiency".format(runtime_name)
    )
    metric_info["serial_eff"]["short_label"] = (
        "{} Ser".format(runtime_name)
    )
    metric_info["serial_eff"]["type"] = (
        "{} communication sub-metric".format(runtime_name)
    )

    metric_info["transfer_eff"]["label"] = (
        "     -- {} Transfer efficiency".format(runtime_name)
    )
    metric_info["transfer_eff"]["short_label"] = (
        "{} Trans".format(runtime_name)
    )
    metric_info["transfer_eff"]["type"] = (
        "{} communication sub-metric".format(runtime_name)
    )

    if runtime_name == "MPI":
        metric_info["parallel_eff"]["meaning"] = (
            "Parallel efficiency of the MPI execution."
        )
        metric_info["load_balance"]["meaning"] = (
            "Efficiency of useful-work distribution across MPI ranks."
        )
        metric_info["comm_eff"]["meaning"] = (
            "Efficiency loss associated with MPI communication."
        )
        metric_info["serial_eff"]["meaning"] = (
            "Efficiency loss caused by MPI serialization or limited overlap."
        )
        metric_info["transfer_eff"]["meaning"] = (
            "Efficiency loss caused by MPI data-transfer overhead."
        )

    return metric_info


def _filter_available_metric_keys(metric_keys, metric_sources,
                                  trace_list):
    """Return only metrics with at least one numeric value."""
    filtered = []

    for key in metric_keys:
        source = metric_sources.get(key, {})
        if any(
            _clean_value(_read_metric(source, key, trace)) is not None
            for trace in trace_list
        ):
            filtered.append(key)

    return filtered


def _build_printable_report_guidance_html(
        has_execution_domains=False,
        has_scaling=False,
        has_runtime_model=True):
    """Explain how to use the printable BasicAnalysis report."""

    workflow_parts = [
        (
            "<strong>Execution Overview</strong> to verify the analyzed "
            "configurations and their general performance characteristics"
        ),
    ]

    if has_runtime_model:
        workflow_parts.append(
            "the <strong>Runtime Model</strong> to identify the "
            "performance factors and parallel runtimes contributing to "
            "efficiency loss"
        )

    if has_execution_domains:
        workflow_parts.append(
            "<strong>Heterogeneous Model</strong> to obtain a complementary "
            "Host/Device perspective and identify where accelerator-related "
            "inefficiencies manifest"
        )

    if has_scaling:
        workflow_parts.append(
            "the <strong>Scaling</strong> section to examine how performance "
            "and efficiency factors evolve across the analyzed configurations"
        )

    workflow_text = _join_workflow_parts(workflow_parts)

    return """
    <div class="print-guidance-note">
        <h3>How to use this report</h3>

        <p>
            BasicAnalysis organizes the performance analysis into
            complementary views. Start with {workflow_text}
        </p>

        <p>
            Within the analytical sections, follow the metric hierarchy
            toward the factors showing the greatest efficiency loss.
            Definitions, interpretation guidance, and typical performance
            issues for the metrics used in the report are provided in
            <strong>Appendix A — Metric Reference</strong>.
        </p>

    </div>
    """.format(
        workflow_text=workflow_text,
    )


def _build_printable_parallel_runtime_model_guidance_html(
        model,
        inner_model):
    """Explain how to interpret the printable Parallel Runtime Model."""

    if model["is_hybrid"]:
        model_note = """
        <p>
            For hybrid executions, the model is multiplicative.
            Hybrid and MPI-level metrics are computed from measured
            execution data, while the <strong>{inner_model}</strong>
            contribution is derived from the multiplicative decomposition
            after accounting for MPI.
        </p>

        <p>
            Because the {inner_model} contribution is derived rather than
            measured as an independent efficiency, some values may exceed
            <strong>100%</strong>. These values should not be interpreted as
            conventional standalone efficiencies; they quantify the derived
            {inner_model} contribution within the hybrid decomposition.
        </p>

        <p>
            The model can be read in two complementary ways:
            <strong>by runtime</strong>, comparing MPI with {inner_model},
            or <strong>by performance factor</strong>, comparing how
            Load Balance and Communication Efficiency are distributed
            across the active runtimes.
        </p>
        """.format(
            inner_model=html.escape(inner_model)
        )
    else:
        model_note = """
        <p>
            For a single parallel runtime, continue from Application
            Efficiency to the runtime-level Parallel Efficiency hierarchy.
            Use Load Balance and Communication Efficiency to distinguish
            workload-distribution losses from communication,
            synchronization, or parallel-runtime overhead.
        </p>
        """

    return """
    <div class="print-guidance-note">
        <h3>How to read this analysis</h3>

        <p>
            Start with <strong>Application Efficiency</strong>.
            Global Efficiency combines losses from
            <strong>Parallel Efficiency</strong> and
            <strong>Computation Scalability</strong>.
            Follow the hierarchy toward the factors showing the greatest
            efficiency loss.
        </p>

        {model_note}
    </div>
    """.format(
        model_note=model_note,
    )


def _build_basicanalysis_printable_report_html(
        metrics_result,
        analysis_result,
        report,
        report_model,
        trace_list,
        trace_processes,
        trace_tasks,
        trace_threads,
        trace_mode,
        cmdl_args,
        scalability_section=None,
        standalone=True):
    """Generate the printable BasicAnalysis HTML report.

    The printable report follows the same analytical workflow as the
    interactive report:

    1. Execution Overview
    2. Parallel Runtime Model
        - Application Efficiency
        - runtime decomposition
    3. Runtime-Specific Analysis, when available
    4. Execution Domains, when available
    5. Scaling, when available
    Appendix A. Metric Reference

    The printable report preserves the analytical order of the
    interactive report while presenting selectable analyses linearly.
    """

    trace_column_description = (
        _build_trace_column_description(
            report
        )
    )

    model = _report_execution_model(
        trace_mode,
        trace_list,
        metrics_result,
    )

    report_traces = report.get("traces", [])

    trace_labels = _build_report_trace_labels(
        report_traces
    )

    trace_header_note = _build_trace_header_note(
        report,
        trace_labels,
    )

    trace_config_html = _build_trace_config_table_html(report)


    execution_mapping_section = report_model.get_section(
        "execution-mapping"
    )

    trace_configuration_section = report_model.get_section(
        "trace-configuration"
    )

    if (
        execution_mapping_section is not None
        and trace_configuration_section is not None
    ):
        execution_mapping_print_html = render_execution_mapping(
            execution_mapping_section,
            trace_configuration_section.payload,
            include_trace_name=False,
        )
    else:
        execution_mapping_print_html = ""


    other_metrics = metrics_result["other_metrics"]
    overview_html = _build_comparison_notice_html(
        trace_list, trace_mode) + _build_overview_table_html(
        other_metrics,
        trace_list,
        trace_labels,
        has_gpu=model["has_gpu"],
        device_hwc_factors=metrics_result.get("device_hwc_factors"),
    )
    efficiency_scale_html = _build_efficiency_scale_html()

    mod_factors = metrics_result.get("mod_factors", {})
    hybrid_factors = metrics_result.get("hybrid_factors", {})
    hyb_comm_omp_factors = metrics_result.get(
        "hyb_comm_omp_factors",
        {},
    )

    inner_model = _inner_model_name(trace_mode, trace_list)
    hybrid_metric_info = _build_hybrid_metric_info(inner_model)
    global_metric_info = _build_global_metric_info(
        is_hybrid=model["is_hybrid"]
    )

    metric_reference = {}

    # nsys2prv traces: the Runtime Model (section 2) and the
    # runtime-specific sections are not shown, and their metrics are kept
    # out of Appendix A.
    show_runtime_model = model["show_runtime_model"]
    runtime_metric_reference = (
        metric_reference if show_runtime_model else {}
    )

    scalability_data = None

    if scalability_section is not None:
        scalability_data = scalability_section.payload

    # --------------------------------------------------
    # 2. Application efficiency analysis
    # --------------------------------------------------
    if model["has_gpu"]:
        global_keys = [
            "global_eff",
            "parallel_eff",
            "load_balance",
            "comm_eff",
            "comp_scale",
        ]
        global_tree = GLOBAL_GPU_TREE
    else:
        global_keys = [
            "global_eff",
            "parallel_eff",
            "load_balance",
            "comm_eff",
            "comp_scale",
            "ipc_scale",
            "inst_scale",
            "freq_scale",
        ]
        global_tree = GLOBAL_TREE

    global_sources = {
        key: mod_factors
        for key in global_keys
    }
    global_filtered_keys = _filter_available_metric_keys(
        global_keys,
        global_sources,
        trace_list,
    )

    _collect_metric_reference(
        runtime_metric_reference,
        global_filtered_keys,
        global_metric_info,
    )

    global_html = _build_printable_metric_section(
        metric_keys=global_filtered_keys,
        metric_info=global_metric_info,
        metric_sources=global_sources,
        trace_list=trace_list,
        trace_labels=trace_labels,
        title="2.1 Application Efficiency",
        tree=global_tree,
        header_label=APPLICATION,
        trace_header_note=trace_header_note,
        trace_column_description=trace_column_description,
        section_kicker="Application-level model",
        section_description=(
            "Application-level efficiency decomposition used to identify whether "
            "the main loss is associated with parallel execution or computation "
            "scalability."
        ),
    )

    # --------------------------------------------------
    # 3. Runtime analysis
    # --------------------------------------------------
    runtime_model_html = ""

    if model["is_hybrid"]:
        hybrid_keys = list(HYBRID_ORDER)
        if inner_model == "OpenMP" and cmdl_args.hyb_mpiomp:
            hybrid_keys += OMP_COMM_ORDER

        hybrid_sources = {
            key: hybrid_factors
            for key in HYBRID_ORDER
        }
        for key in OMP_COMM_ORDER:
            hybrid_sources[key] = hyb_comm_omp_factors

        hybrid_filtered_keys = _filter_available_metric_keys(
            hybrid_keys,
            hybrid_sources,
            trace_list,
        )

        if hybrid_filtered_keys:
            _collect_metric_reference(
                runtime_metric_reference,
                hybrid_filtered_keys,
                hybrid_metric_info,
            )
            runtime_model_html = _build_printable_metric_section(
                metric_keys=hybrid_filtered_keys,
                metric_info=hybrid_metric_info,
                metric_sources=hybrid_sources,
                trace_list=trace_list,
                trace_labels=trace_labels,
                title="2.2 {}".format(
                    hybrid_model_title(inner_model)
                ),
                tree=HYBRID_TREE,
                header_label=hybrid_model_title(inner_model),
                trace_header_note=trace_header_note,
                trace_column_description=trace_column_description,
                section_kicker="Composed runtime model",
                section_description=(
                    "Multiplicative decomposition of Parallel Efficiency "
                    "across the active runtimes."
                ),
            )
    else:
        if model["has_mpi"]:
            runtime_name = "MPI"
        elif model["has_omp"]:
            runtime_name = "OpenMP"
        elif model["has_cuda"]:
            runtime_name = "CUDA"
        else:
            runtime_name = "Parallel Runtime"

        single_runtime_keys = [
            "parallel_eff",
            "load_balance",
            "comm_eff",
            "serial_eff",
            "transfer_eff",
        ]
        single_runtime_sources = {
            key: mod_factors
            for key in single_runtime_keys
        }
        single_runtime_filtered_keys = _filter_available_metric_keys(
            single_runtime_keys,
            single_runtime_sources,
            trace_list,
        )

        if single_runtime_filtered_keys:
            single_runtime_info = _build_single_runtime_metric_info(
                runtime_name
            )
            _collect_metric_reference(
                runtime_metric_reference,
                single_runtime_filtered_keys,
                single_runtime_info,
            )
            runtime_model_html = _build_printable_metric_section(
                metric_keys=single_runtime_filtered_keys,
                metric_info=single_runtime_info,
                metric_sources=single_runtime_sources,
                trace_list=trace_list,
                trace_labels=trace_labels,
                title="2.2 {}".format(runtime_name),
                tree=GLOBAL_PARALLEL_TREE,
                header_label=runtime_name,
                trace_header_note=trace_header_note,
                trace_column_description=trace_column_description,
                section_kicker="Runtime model",
                section_description=(
                    "Runtime-level decomposition of Parallel Efficiency, "
                    "including load balance and communication losses."
                ),
            )

    # --------------------------------------------------
    # Parallel Runtime Guidance
    # -------------------------------------------------- 
    parallel_runtime_guidance_html = (
        _build_printable_parallel_runtime_model_guidance_html(
            model=model,
            inner_model=inner_model,
        )
    )

    # --------------------------------------------------
    # Wrap Global_html and runtime_model_html in Section 2 in PDF
    # --------------------------------------------------    
    parallel_runtime_model_html = """
    <section class="print-analysis-stage">

        <div class="print-section-intro">
            <header class="print-section-header">
                <h2>2 Runtime Model</h2>
            </header>

            {parallel_runtime_guidance_html}
        </div>

        {global_html}

        {runtime_model_html}

        {efficiency_scale_html}
    </section>
    """.format(
        parallel_runtime_guidance_html=parallel_runtime_guidance_html,
        global_html=global_html,
        runtime_model_html=runtime_model_html,
        efficiency_scale_html=efficiency_scale_html,
    )


    # --------------------------------------------------
    # 4. Runtime-specific analysis
    # --------------------------------------------------

    runtime_specific_section_number = 3

    runtime_specific_sections = []
    runtime_specific_index = 1

    # For hybrid executions, expose MPI separately from the composed model.
    if model["is_hybrid"] and model["has_mpi"]:
        mpi_keys = [
            "mpi_parallel_eff",
            "mpi_load_balance",
            "mpi_comm_eff",
            "serial_eff",
            "transfer_eff",
        ]
        mpi_sources = {
            key: hybrid_factors
            for key in mpi_keys
        }
        mpi_filtered_keys = _filter_available_metric_keys(
            mpi_keys,
            mpi_sources,
            trace_list,
        )

        if mpi_filtered_keys:
            _collect_metric_reference(
                runtime_metric_reference,
                mpi_filtered_keys,
                hybrid_metric_info,
            )
            runtime_specific_sections.append(
                _build_printable_metric_section(
                    metric_keys=mpi_filtered_keys,
                    metric_info=hybrid_metric_info,
                    metric_sources=mpi_sources,
                    trace_list=trace_list,
                    trace_labels=trace_labels,
                    title="{}.{} {}".format(
                        runtime_specific_section_number,
                        runtime_specific_index,
                        outer_level_name(),
                    ),
                    tree=MPI_RUNTIME_TREE,
                    header_label=outer_level_name(),
                    trace_header_note=trace_header_note,
                    trace_column_description=trace_column_description,
                    section_kicker="Runtime-specific diagnosis",
                    section_description=(
                        "Isolated diagnosis of MPI load balance, "
                        "serialization, and transfer overhead."
                    ),
                )
            )
            runtime_specific_index += 1

    # Inner level of the Hybrid model: the contribution of X derived from
    # the composed MPI+X model, next to the Outer (MPI) level.
    if model["runtime_model_hybrid"]:
        accelerator_keys = [
            "omp_parallel_eff",
            "omp_load_balance",
            "omp_comm_eff",
        ]
        accelerator_sources = {
            key: hybrid_factors
            for key in accelerator_keys
        }
        accelerator_filtered_keys = _filter_available_metric_keys(
            accelerator_keys,
            accelerator_sources,
            trace_list,
        )

        if accelerator_filtered_keys:
            _collect_metric_reference(
                runtime_metric_reference,
                accelerator_filtered_keys,
                hybrid_metric_info,
            )
            runtime_specific_sections.append(
                _build_printable_metric_section(
                    metric_keys=accelerator_filtered_keys,
                    metric_info=hybrid_metric_info,
                    metric_sources=accelerator_sources,
                    trace_list=trace_list,
                    trace_labels=trace_labels,
                    title="{}.{} {}".format(
                        runtime_specific_section_number,
                        runtime_specific_index,
                        inner_level_name(inner_model),
                    ),
                    tree=INNER_RUNTIME_TREE,
                    header_label=inner_level_name(inner_model),
                    trace_header_note=trace_header_note,
                    trace_column_description=trace_column_description,
                    section_kicker="Runtime contribution",
                    section_description=(
                        "Isolated view of the {} contribution derived from "
                        "the composed MPI+{} runtime model."
                    ).format(inner_model, inner_model),
                )
            )
            runtime_specific_index += 1

    # OpenMP exposes a true isolated runtime-specific model.
    if model["has_omp"] and "omp_talp_factors" in metrics_result:
        omp_talp_factors = metrics_result["omp_talp_factors"]
        openmp_sources = {
            key: omp_talp_factors
            for key in OPENMP_ORDER
        }
        openmp_filtered_keys = _filter_available_metric_keys(
            OPENMP_ORDER,
            openmp_sources,
            trace_list,
        )

        if openmp_filtered_keys:
            _collect_metric_reference(
                runtime_metric_reference,
                openmp_filtered_keys,
                OPENMP_METRIC_INFO,
                runtime="OpenMP",
                runtime_family="openmp",
            )
            runtime_specific_sections.append(
                _build_printable_metric_section(
                    metric_keys=openmp_filtered_keys,
                    metric_info=OPENMP_METRIC_INFO,
                    metric_sources=openmp_sources,
                    trace_list=trace_list,
                    trace_labels=trace_labels,
                    title="{}.{} {}".format(
                        runtime_specific_section_number,
                        runtime_specific_index,
                        "OpenMP runtime"
                        if model["runtime_model_hybrid"]
                        else "OpenMP Runtime-Specific Analysis",
                    ),
                    tree=OPENMP_TREE,
                    header_label="OpenMP",
                    trace_header_note=trace_header_note,
                    trace_column_description=trace_column_description,
                    scope_note_html=_build_openmp_runtime_scope_note(
                        is_hybrid=model["is_hybrid"]
                    ),
                    section_kicker="Runtime-specific diagnosis",
                    section_description=(
                        "Direct diagnosis of serial execution, region load "
                        "balance, and OpenMP scheduling overhead."
                    ),
                )
            )
            runtime_specific_index += 1


    runtime_specific_content_html = "\n".join(
        runtime_specific_sections
    )

    if not show_runtime_model:
        parallel_runtime_model_html = ""
        runtime_specific_content_html = ""

    if runtime_specific_content_html:
        runtime_specific_html = """
        <section class="print-analysis-stage">
            <header class="print-section-header">
                <h2>{section_number} {stage_title}</h2>

                <p class="print-section-description">
                    Continue the analysis within the relevant runtime using
                    runtime-specific efficiency metrics.
                </p>
            </header>

            {runtime_specific_content_html}
        </section>
        """.format(
            section_number=runtime_specific_section_number,
            stage_title=(
                "Hybrid Levels"
                if model["runtime_model_hybrid"]
                else "Runtime-Specific Analysis"
            ),
            runtime_specific_content_html=(
                runtime_specific_content_html
            ),
        )
    else:
        runtime_specific_html = ""


    # --------------------------------------------------
    # Dynamic numbering for optional sections
    # --------------------------------------------------

    has_runtime_specific = bool(
        runtime_specific_content_html
    )

    if not show_runtime_model:
        next_section_number = 2
    elif has_runtime_specific:
        next_section_number = runtime_specific_section_number + 1
    else:
        next_section_number = 3

    execution_domains_section_number = None

    io_section_number = None

    scaling_section_number = None


    # --------------------------------------------------
    # 5. Execution-domain analysis
    # --------------------------------------------------
    execution_domains_html = ""

    if metrics_result.get("kind") == "hybrid" and model["has_gpu"]:
        host_factors = metrics_result.get("host_factors", {})
        device_factors = metrics_result.get("device_factors", {})

        host_keys = [
            "host_global_eff",
            "host_parallel_eff",
            "mpi_parallel_eff",
            "mpi_load_balance",
            "mpi_comm_eff",
            "serial_eff",
            "transfer_eff",
            "host_other_eff",
            "dev_offload_eff",
            "host_comp_scale",
            "host_ipc_scale",
            "host_inst_scale",
            "host_freq_scale",
        ]

        device_keys = [
            "dev_global_eff",
            "dev_parallel_eff",
            "dev_load_balance",
            "dev_comm_eff",
            "dev_orches_eff",
            "dev_comp_scale",
        ]

        host_sources = {}
        host_sources = {
            key: host_factors
            for key in host_keys
        }

        device_sources = {
            key: device_factors
            for key in device_keys
        }

        host_filtered_keys = _filter_available_metric_keys(
            host_keys,
            host_sources,
            trace_list,
        )
        device_filtered_keys = _filter_available_metric_keys(
            device_keys,
            device_sources,
            trace_list,
        )

        if host_filtered_keys:
            _collect_metric_reference(
                metric_reference,
                host_filtered_keys,
                TALP_METRIC_INFO,
            )


        if device_filtered_keys:
            _collect_metric_reference(
                metric_reference,
                device_filtered_keys,
                TALP_METRIC_INFO,
            )


        if host_filtered_keys or device_filtered_keys:

            execution_domains_section_number = (
                next_section_number
            )
            next_section_number += 1

            execution_domains_html = (
                _build_printable_execution_domains_section(
                    host_metric_keys=host_filtered_keys,
                    device_metric_keys=device_filtered_keys,
                    host_sources=host_sources,
                    device_sources=device_sources,
                    trace_list=trace_list,
                    trace_labels=trace_labels,
                    trace_column_description=trace_column_description,
                    section_number=(
                        execution_domains_section_number
                    ),
                    comm_kernels=metrics_result.get("comm_kernels"),
                    notes_html=_build_no_complementary_note_html(
                        metrics_result),
                    device_factors=device_factors,
                )
            )


    # --------------------------------------------------
    # 6. I/O analysis
    # --------------------------------------------------

    io_html = ""

    if _has_io_metrics(
            other_metrics,
            trace_list):

        io_section_number = next_section_number
        next_section_number += 1

        io_metric_sources = {
            metric_key: other_metrics
            for metric_key in IO_ORDER
        }

        io_filtered_keys = _filter_available_metric_keys(
            IO_ORDER,
            io_metric_sources,
            trace_list,
        )

        if io_filtered_keys:
            _collect_metric_reference(
                metric_reference,
                io_filtered_keys,
                IO_METRIC_INFO,
            )

        io_html = _build_printable_io_section(
            other_metrics=other_metrics,
            trace_list=trace_list,
            trace_labels=trace_labels,
            trace_column_description=trace_column_description,
            section_number=io_section_number,
        )


    # --------------------------------------------------
    # 6b. GPU hardware counter analysis
    # --------------------------------------------------

    device_hwc_print_html = ""

    if _has_complementary_metrics(metrics_result, trace_list, trace_mode):

        device_hwc_section_number = next_section_number
        next_section_number += 1

        if _has_device_hwc_metrics(metrics_result, trace_list):
            _collect_metric_reference(
                metric_reference,
                DEVICE_HWC_CHAIN_ORDER + DEVICE_HWC_INDICATOR_ORDER,
                DEVICE_HWC_METRIC_INFO,
            )
        gpu_traces, gpu_labels = _gpu_columns(
            trace_list, trace_labels, trace_mode)
        _, complementary_keys = _build_complementary_cards(
            metrics_result, gpu_traces, gpu_labels, "print-device-hwc",
            printable=True)
        complementary_keys = [key for key in complementary_keys
                              if key in GPU_ASSESSMENT_METRIC_INFO]
        if complementary_keys:
            _collect_metric_reference(
                metric_reference,
                complementary_keys,
                GPU_ASSESSMENT_METRIC_INFO,
            )

        device_hwc_print_html = _build_printable_device_hwc_section(
            metrics_result=metrics_result,
            trace_list=gpu_traces,
            trace_labels=gpu_labels,
            trace_column_description=trace_column_description,
            section_number=device_hwc_section_number,
        )

    # --------------------------------------------------
    # 7. Scaling analysis
    # --------------------------------------------------

    scaling_html = ""

    if scalability_data is not None:

        scaling_section_number = next_section_number
        next_section_number += 1

        scaling_html = _build_printable_scaling_section(
            scalability_data=scalability_data,
            mod_factors=mod_factors,
            hybrid_factors=hybrid_factors,
            hyb_comm_omp_factors=hyb_comm_omp_factors,
            metrics_result=metrics_result,
            model=model,
            inner_model=inner_model,
            hybrid_metric_info=hybrid_metric_info,
            trace_list=trace_list,
            trace_labels=trace_labels,
            trace_column_description=trace_column_description,
            cmdl_args=cmdl_args,
            section_number=scaling_section_number,
        )


    # --------------------------------------------------
    # A. Apendix Metrics
    # --------------------------------------------------
    appendix_html = _build_metric_reference_appendix_html(
        metric_reference
    )

    # --------------------------------------------------
    # Report Guidance
    # --------------------------------------------------
    report_guidance_html = (
        _build_printable_report_guidance_html(
            has_execution_domains=bool(execution_domains_html),
            has_scaling=bool(scaling_html),
            has_runtime_model=show_runtime_model,
        )
    )


    # --------------------------------------------------
    # Body html
    # --------------------------------------------------
    body_html = """
        <header class="print-header">
            <h1>BasicAnalysis Performance Report</h1>
        </header>

         {report_guidance_html}

        <section class="print-overview">
            <header class="print-section-header">
                <h2>1 Execution Overview</h2>      
                <p class="print-section-description">
                    <strong>Execution Overview</strong> summarizes the execution
                    setup, parallel resources, and general performance quantities
                    for the analyzed traces. Use this information to verify the
                    configurations before proceeding with the analytical sections.
                </p>
            </header>

            <div class="print-overview-grid">
                <div class="print-overview-block">
                    <h3>Trace configuration</h3>
                    {command_html}
                    {trace_config_html}
                </div>

                <div class="print-overview-block">
                    <h3>Execution mapping</h3>
                    {execution_mapping_print_html}
                </div>

                <div class="print-overview-block">
                    <h3>General metrics</h3>
                    {trace_header_note}
                    {overview_html}
                </div>

            </div>
        </section>

        {parallel_runtime_model_html}
        {runtime_specific_html}
        {execution_domains_html}
        {io_html}
        {device_hwc_print_html}
        {scaling_html}
        {appendix_html}
    """.format(
        command_html=_command_line_html(),
        trace_config_html=trace_config_html,
        execution_mapping_print_html=execution_mapping_print_html,
        trace_header_note=trace_header_note,
        overview_html=overview_html,
        report_guidance_html=report_guidance_html,
        parallel_runtime_model_html=parallel_runtime_model_html,
        efficiency_scale_html=efficiency_scale_html,
        runtime_specific_html=runtime_specific_html,
        execution_domains_html=execution_domains_html,
        io_html=io_html,
        device_hwc_print_html=device_hwc_print_html,
        scaling_html=scaling_html,
        appendix_html=appendix_html,
    )

    if not standalone:
        return body_html

    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <title>BasicAnalysis Performance Report</title>

        <style>
            @page {{
                size: A4;
                margin: 10mm;
            }}

            @media print {{
                html,
                body {{
                    -webkit-print-color-adjust: exact;
                    print-color-adjust: exact;
                }}
            }}

            * {{ box-sizing: border-box; }}

            body {{
                margin: 0;
                color: #172033;
                font-family: -apple-system, BlinkMacSystemFont, "Segoe UI",
                    Roboto, Helvetica, Arial, sans-serif;
                font-size: 9.4pt;
                line-height: 1.42;
            }}

            .print-header {{
                margin-bottom: 16px;
                padding: 13px 18px;
                background: #17365d;
                color: white;
            }}

            .print-header h1 {{
                margin: 0 0 3px;
                font-size: 20pt;
            }}

            .print-header p {{
                margin: 0;
                color: #d8e7f5;
            }}

            .print-page-section {{
                break-before: auto;
                page-break-before: auto;
            }}

            .print-overview {{
                break-before: auto;
                page-break-before: auto;
            }}

            .print-section-header {{
                break-after: avoid-page;
                page-break-after: avoid;
                margin-bottom: 10px;
            }}

            .print-analysis-stage {{
                margin-top: 18px;
            }}

            .print-execution-domains {{
                margin-top: 18px;
            }}

            .print-section-kicker {{
                margin: 0 0 2px;
                color: #527397;
                font-size: 8pt;
                font-weight: 700;
                letter-spacing: .08em;
                text-transform: uppercase;
            }}

            .print-section-description {{
                margin: -4px 0 7px;
                color: #5c677a;
                font-size: 8.8pt;
            }}

            h2 {{
                margin: 0 0 8px;
                color: #17365d;
                font-size: 16pt;
            }}

            h3 {{
                margin: 12px 0 6px;
                color: #243b58;
                break-after: avoid-page;
                page-break-after: avoid;
            }}

            .print-overview-grid {{
                display: grid;
                grid-template-columns: 1fr;
                gap: 12px;
            }}

            .print-overview-block {{
                break-inside: avoid-page;
                page-break-inside: avoid;
            }}

            .metric-table,
            .efficiency-table,
            .metric-definition-table {{
                width: 100%;
                border-collapse: collapse;
            }}

            .metric-table th,
            .metric-table td,
            .efficiency-table th,
            .efficiency-table td,
            .metric-definition-table th,
            .metric-definition-table td {{
                padding: 4px 6px;
                border: 1px solid #dce3ec;
                vertical-align: top;
            }}

            .metric-table th,
            .efficiency-table th,
            .metric-definition-table th {{
                background: #edf3f9;
                color: #29435f;
                text-align: left;
            }}

            thead {{ display: table-header-group; }}
            tr {{
                break-inside: avoid-page;
                page-break-inside: avoid;
            }}

            .efficiency-table th:not(:first-child),
            .efficiency-table td:not(:first-child) {{
                text-align: center;
            }}

            .metric-name-cell {{
                padding-left: calc(6px + (var(--metric-depth, 0) * 14px)) !important;
            }}

            .metric-value {{
                display: inline-block;
                min-width: 54px;
                padding: 3px 6px;
                border-radius: 999px;
                font-size: 8pt;
                font-weight: 700;
            }}

            .metric-family-global {{
                background: #eef2f7;
                border-left: 4px solid #66788a !important;
            }}
            .metric-family-mpi {{
                background: #eaf3ff;
                border-left: 4px solid #4f86c6 !important;
            }}
            .metric-family-openmp {{
                background: #ecf8ef;
                border-left: 4px solid #4f9d69 !important;
            }}
            .metric-family-cuda {{
                background: #fff1e7;
                border-left: 4px solid #d9823b !important;
            }}
            .metric-family-host {{
                background: #f2edff;
                border-left: 4px solid #8066bf !important;
            }}
            .metric-family-device {{
                background: #e9f7f5;
                border-left: 4px solid #318c82 !important;
            }}

            .metric-table-card {{
                break-inside: auto;
                page-break-inside: auto;
            }}

            .print-analysis-summary {{
                margin-top: 12px;
            }}

            .observation-box {{
                margin: 0;
                padding: 10px 12px;
                border: 1px solid #b7cbe3;
                border-left: 5px solid #4c83bd;
                background: #f4f8ff;
                break-inside: avoid-page;
                page-break-inside: avoid;
            }}

            .observation-box h3 {{ margin-top: 0; }}

            .performance-interpretation p,
            .scaling-interpretation p {{
                margin: 4px 0;
                color: #31465d;
                font-size: 8.8pt;
                line-height: 1.45;
            }}

            .trace-header-note {{
                margin: 0 0 7px;
                color: #5c677a;
                font-size: 8.2pt;
            }}

            .workload-mark {{
                margin-left: 4px;
                color: #b7791f;
            }}

            .scaling-levels {{
                width: 100%;
                border-collapse: collapse;
                margin: 6px 0;
                font-size: 8.2pt;
            }}

            .scaling-levels th,
            .scaling-levels td {{
                padding: 3px 6px;
                border-bottom: 1px solid #d9e0ea;
                text-align: left;
                vertical-align: top;
            }}

            .scaling-level-scope {{
                display: block;
                color: #5c677a;
                font-weight: 400;
            }}

            .report-command,
            .trace-mode-tag {{
                margin: 0 0 6px;
                color: #5c677a;
                font-size: 8.2pt;
            }}

            .report-command code {{
                white-space: pre-wrap;
                word-break: break-all;
            }}

            .analysis-scope-note {{
                margin: 8px 0 10px;
                padding: 10px 12px;
                border: 1px solid #d9c98c;
                border-left: 5px solid #c79a20;
                background: #fffaf0;
                color: #4f452d;
                break-inside: avoid-page;
                page-break-inside: avoid;
            }}

            .analysis-scope-note h3 {{
                margin: 0 0 4px;
                color: #6f5617;
            }}

            .analysis-scope-note p {{ margin: 4px 0; }}

            .efficiency-scale-panel {{
                margin: 0;
                padding: 12px 15px;
                border: 1px solid #d7e0ea;
                border-radius: 8px;
                background: #ffffff;
                break-inside: avoid-page;
                page-break-inside: avoid;
            }}

            .efficiency-scale-header h3 {{ margin: 0 0 2px; }}
            .efficiency-scale-header p {{
                margin: 0 0 8px;
                color: #5c677a;
            }}

            .efficiency-gradient-container {{
                position: relative;
                margin: 8px 8px 20px;
            }}

            .efficiency-gradient {{
                height: 12px;
                border-radius: 8px;
                background: linear-gradient(
                    to right,
                    #b2182b 0%, #ef6548 20%, #fdbb84 40%,
                    #fee8a8 60%, #ffffbf 75%, #d9ef8b 85%,
                    #b8e186 92%, #4dac26 100%
                );
            }}

            .efficiency-gradient-markers {{
                position: relative;
                height: 12px;
                margin-top: 3px;
                color: #5c677a;
                font-size: 7.5pt;
            }}

            .efficiency-gradient-markers span {{
                position: absolute;
                transform: translateX(-50%);
            }}
            .efficiency-gradient-markers span:first-child {{ transform: none; }}
            .efficiency-gradient-markers span:last-child {{ transform: translateX(-100%); }}

            .efficiency-scale-ranges {{
                display: grid;
                grid-template-columns: 60fr 25fr 15fr;
                border: 1px solid #d7e0ea;
            }}

            .scale-range {{
                display: flex;
                justify-content: space-between;
                padding: 5px 8px;
                border-top: 3px solid;
            }}
            .scale-range-critical {{ border-top-color: #ef4444; }}
            .scale-range-attention {{ border-top-color: #f4c76b; }}
            .scale-range-good {{ border-top-color: #69b34c; }}

            .efficiency-above-reference,
            .efficiency-scale-guidance {{
                margin: 7px 0 0;
                color: #4b5f78;
                font-size: 8pt;
            }}

            .efficiency-scale-guidance {{
                padding-top: 6px;
                border-top: 1px solid #d7e0ea;
            }}

            .metric-definition-table {{
                font-size: 8.3pt;
            }}

            .metric-definition-table td:first-child {{
                width: 27%;
                white-space: nowrap;
            }}

            .print-appendix .metric-definition-table td {{
                padding-top: 3px;
                padding-bottom: 3px;
            }}

            .print-page-section {{
                break-before: auto;
                page-break-before: auto;
            }}

            .print-scaling-section {{
                break-before: auto;
                page-break-before: auto;
            }}

            .print-appendix {{
                break-before: page;
                page-break-before: always;
            }}

            .print-analysis-stage {{
                margin-top: 18px;
            }}

            .print-analysis-stage > .print-section-header
            + .print-guidance-note,
            .print-execution-domains > .print-section-header
            + .print-guidance-note,
            .print-scaling-section > .print-section-header
            + .print-guidance-note {{
                break-before: avoid-page;
                page-break-before: avoid;
            }}

            .print-metric-section > .print-section-header {{
                break-after: avoid-page;
                page-break-after: avoid;
            }}

            .print-metric-section .trace-header-note {{
                break-after: avoid-page;
                page-break-after: avoid;
            }}

            .print-execution-domain-label {{
                break-after: avoid-page;
                page-break-after: avoid;
            }}

            .print-execution-domain-label + .trace-header-note {{
                break-after: avoid-page;
                page-break-after: avoid;
            }}



            .print-scaling-section {{
                break-before: auto;
                page-break-before: auto;
            }}

            .scaling-analysis-group {{
                break-inside: auto;
                page-break-inside: auto;
            }}

            .scaling-analysis-group-header {{
                break-after: avoid-page;
                page-break-after: avoid;
            }}

            .scaling-factor-trends {{
                break-inside: avoid-page;
                page-break-inside: avoid;
            }}

            .scaling-factor-trends-header {{
                break-after: avoid-page;
                page-break-after: avoid;
            }}

            .scaling-trends-header {{
                break-after: avoid-page;
                page-break-after: avoid;
            }}

        </style>
    </head>

    <body>
       {body_html}
    </body>
    </html>
    """.format(
    body_html=body_html
    )

    return html_content


def generate_basicanalysis_printable_report(
        metrics_result,
        analysis_result,
        report,
        report_model,
        trace_list,
        trace_processes,
        trace_tasks,
        trace_threads,
        trace_mode,
        cmdl_args):
    """Write the standalone printable BasicAnalysis HTML report."""

    html_content = _build_basicanalysis_printable_report_html(
        metrics_result=metrics_result,
        analysis_result=analysis_result,
        report=report,
        report_model=report_model,
        trace_list=trace_list,
        trace_processes=trace_processes,
        trace_tasks=trace_tasks,
        trace_threads=trace_threads,
        trace_mode=trace_mode,
        cmdl_args=cmdl_args,
    )

    output_html = os.path.join(
        os.getcwd(),
        "basicanalysis_printable_report.html",
    )

    with open(output_html, "w") as output_file:
        output_file.write(html_content)

    print(
        "Printable report written to {}".format(
            output_html
        )
    )

    return output_html
