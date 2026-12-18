"""HTML renderer for the semantic Overview section."""

from __future__ import annotations

import html
from typing import Iterable, Tuple

from ...model import ReportSection, TraceInfo


def _split_trace_mode(mode: str) -> Tuple[str, str]:
    """Split the trace collection mode and programming model.

    Examples
    --------
    ``Detailed+MPI`` becomes ``("Detailed", "MPI")``.

    ``Detailed+MPI+OpenMP`` becomes
    ``("Detailed", "MPI + OpenMP")``.
    """

    parts = str(mode).split("+")

    trace_mode = parts[0]

    if len(parts) > 1:
        programming_model = " + ".join(parts[1:])
    else:
        programming_model = "Unknown"

    return trace_mode, programming_model


def _programming_model_key(programming_model: str) -> str:
    """Return a normalized programming-model identifier."""

    normalized = (
        str(programming_model)
        .upper()
        .replace(" ", "")
    )

    if normalized == "MPI":
        return "mpi"

    if normalized in ("OPENMP", "OMP"):
        return "openmp"

    if normalized == "PTHREADS":
        return "pthreads"

    if normalized == "OMPSS":
        return "ompss"

    if normalized in ("CUDA", "HIP"):
        return "gpu"

    if normalized in (
        "MPI+OPENMP",
        "MPI+OMP",
        "MPI+PTHREADS",
    ):
        return "mpi_threads"

    if normalized == "MPI+OMPSS":
        return "mpi_ompss"

    if normalized in (
        "MPI+CUDA",
        "MPI+HIP",
    ):
        return "mpi_gpu"

    return "generic"


def _overview_model_key(collection_mode: str, programming_model: str) -> str:
    """Return the model key of the overview tables.

    GPU traces generated with nsys2prv have processes without MPI and use
    the MPI+GPU layout (processes x streams per process).
    """

    if collection_mode == "nsys2prv":
        return "tasks_gpu"

    return _programming_model_key(programming_model)


def _trace_resource_columns(
    model_key: str,
) -> Tuple[Tuple[str, str], ...]:
    """Return the resource columns required by one programming model."""

    columns = {
        "mpi": (
            ("tasks", "MPI ranks"),
        ),
        "openmp": (
            ("threads", "Threads"),
        ),
        "pthreads": (
            ("threads", "Threads"),
        ),
        "ompss": (
            ("threads", "Workers"),
        ),
        "gpu": (
            ("devices", "Devices"),
        ),
        "mpi_threads": (
            ("tasks", "MPI ranks"),
            ("threads", "Threads/rank"),
        ),
        "mpi_ompss": (
            ("tasks", "MPI ranks"),
            ("threads", "Workers/rank"),
        ),
        "mpi_gpu": (
            ("tasks", "MPI ranks"),
            ("gpu_streams_per_rank", "Streams/rank"),
            ("devices", "Devices"),
        ),
        "tasks_gpu": (
            ("tasks", "Processes"),
            ("gpu_streams_per_rank", "Streams/process"),
            ("devices", "Devices"),
        ),

        "generic": (
            ("processes", "Parallel units"),
        ),
    }

    return columns.get(
        model_key,
        columns["generic"],
    )


def merge_columns(trace_columns):
    """Columns of a table with traces of one or several programming models:
    those of each trace, without repeating a field."""

    columns = {}
    for fields in trace_columns:
        for field_name, label in fields:
            columns.setdefault(field_name, label)
    return tuple(columns.items())


def _trace_model_key(trace: TraceInfo) -> str:
    """Return the model key of the overview tables for one trace."""

    return _overview_model_key(*_split_trace_mode(trace.mode))


def _execution_mapping_columns(
    model_key: str,
) -> Tuple[Tuple[str, str], ...]:
    """Return mapping columns required by one programming model."""

    columns = {
        "mpi": (
            ("nodes", "Nodes"),
            ("mpi_ranks_per_node", "MPI ranks/node"),
        ),

        "openmp": (
            ("nodes", "Nodes"),
        ),

        "pthreads": (
            ("nodes", "Nodes"),
        ),

        "ompss": (
            ("nodes", "Nodes"),
        ),

        "gpu": (
            ("nodes", "Nodes"),
            ("gpus_per_node", "GPUs/node"),
            ("streams_per_gpu", "Streams/GPU"),
        ),

        "mpi_threads": (
            ("nodes", "Nodes"),
            ("mpi_ranks_per_node", "MPI ranks/node"),
            ("threads_per_rank", "Threads/rank"),
            ("threads_per_node", "Threads/node"),
        ),

        "mpi_ompss": (
            ("nodes", "Nodes"),
            ("mpi_ranks_per_node", "MPI ranks/node"),
            ("threads_per_rank", "Workers/rank"),
            ("threads_per_node", "Workers/node"),
        ),

        "mpi_gpu": (
            ("nodes", "Nodes"),
            ("mpi_ranks_per_node", "MPI ranks/node"),
            ("gpus_per_node", "GPUs/node"),
            ("streams_per_gpu", "Streams/GPU"),
        ),

        "tasks_gpu": (
            ("nodes", "Nodes"),
            ("gpus_per_node", "GPUs/node"),
            ("streams_per_gpu", "Streams/GPU"),
        ),

        "generic": (
            ("nodes", "Nodes"),
        ),
    }

    return columns.get(
        model_key,
        columns["generic"],
    )


def _format_mapping_value(
    mapping,
    field_name: str,
    trace=None,
) -> str:
    """Return a mapping value suitable for the HTML table. A value that is
    not the same on all the nodes, ranks or GPUs (-1) is shown as its mean,
    computed from the totals of the trace."""

    if mapping is None:
        return "-"

    value = getattr(
        mapping,
        field_name,
        None,
    )

    if value == -1:
        total_name, count_name = _MAPPING_MEANS.get(
            field_name, (None, None))
        if trace is None or total_name is None:
            return "Non-uniform"
        count = (getattr(mapping, "nodes", None) if count_name == "nodes"
                 else getattr(trace, count_name, None))
        return mean_text(getattr(trace, total_name, None), count)

    if value is None:
        return "-"

    return str(value)


def mean_text(total, count) -> str:
    """Mean of a quantity that is not the same for all the processes, nodes
    or GPUs (total / count), marked "(mean)", so that mean x count = total.
    "Non-uniform" when the totals are not known."""

    try:
        mean = float(total) / float(count)
    except (TypeError, ValueError, ZeroDivisionError):
        return "Non-uniform"

    if mean <= 0:
        return "Non-uniform"

    return "{} (mean)".format(
        "{:.2f}".format(mean).rstrip("0").rstrip(".")
    )


def mean_streams_per_process_text(gpu_streams, tasks) -> str:
    """Streams per process (or MPI rank) when the processes have different
    numbers of streams: the mean (GPU streams / processes)."""

    return mean_text(gpu_streams, tasks)


# Totals of the mean of each non-uniform mapping value:
# field -> (total attribute of the trace, count: "nodes" of the mapping or
# an attribute of the trace).
_MAPPING_MEANS = {
    "mpi_ranks_per_node": ("tasks", "nodes"),
    "threads_per_rank": ("processes", "tasks"),
    "threads_per_node": ("processes", "nodes"),
    "gpus_per_node": ("devices", "nodes"),
    "gpu_streams_per_node": ("gpu_streams", "nodes"),
    "streams_per_gpu": ("gpu_streams", "devices"),
}


def _format_trace_id(trace: TraceInfo) -> str:
    """Return the user-facing trace identifier."""

    trace_id = trace.trace_id

    if trace_id is None:
        return "T-"

    return "T{}".format(trace_id)


def _format_resource_value(
    trace: TraceInfo,
    field_name: str,
) -> str:
    """Return a resource value suitable for the HTML table."""

    value = getattr(trace, field_name, "-")

    # Threads per rank when the ranks have different numbers of threads:
    # the mean (all the threads of the header / MPI ranks).
    if (
        field_name == "threads"
        and not getattr(trace, "threads_uniform", True)
    ):
        return mean_text(
            getattr(trace, "processes", None),
            getattr(trace, "tasks", None),
        )

    if (
        field_name == "gpu_streams_per_rank"
        and value == -1
    ):
        return mean_streams_per_process_text(
            getattr(trace, "gpu_streams", None),
            getattr(trace, "tasks", None),
        )

    if value is None:
        return "-"

    return str(value)


def _validate_trace_section(section: ReportSection) -> None:
    """Validate that a section can be rendered as trace configuration."""

    if section.section_id != "trace-configuration":
        raise ValueError(
            "Expected section 'trace-configuration', got {!r}.".format(
                section.section_id
            )
        )

    if section.section_type != "overview-traces":
        raise ValueError(
            "Section {!r} has unexpected type {!r}.".format(
                section.section_id,
                section.section_type,
            )
        )


def _validate_mapping_section(
    section: ReportSection,
) -> None:
    """Validate that a section can be rendered as execution mapping."""

    if section.section_id != "execution-mapping":
        raise ValueError(
            "Expected section 'execution-mapping', got {!r}.".format(
                section.section_id
            )
        )

    if section.section_type != "overview-mapping":
        raise ValueError(
            "Section {!r} has unexpected type {!r}.".format(
                section.section_id,
                section.section_type,
            )
        )


def trace_mode_tag_html(collection_mode):
    """Trace mode shared by all the analyzed traces, shown once."""

    return (
        "<p class='trace-mode-tag'><b>Trace mode:</b> "
        "<span>{}</span></p>"
    ).format(html.escape(str(collection_mode)))


def render_trace_configuration(
    section: ReportSection,
) -> str:
    """Render the semantic Trace Configuration section as HTML."""

    _validate_trace_section(section)

    traces = tuple(section.payload or ())

    if not traces:
        return (
            "<p>No trace configuration information available.</p>"
        )

    trace_columns = [
        _trace_resource_columns(_trace_model_key(trace))
        for trace in traces
    ]
    resource_columns = merge_columns(trace_columns)

    # The trace mode is shown once when all traces share it, and as a
    # column only when the analyzed traces have different modes.
    collection_modes = [
        _split_trace_mode(trace.mode)[0]
        for trace in traces
    ]
    show_mode_column = len(set(collection_modes)) > 1

    lines = []

    if not show_mode_column:
        lines.append(trace_mode_tag_html(collection_modes[0]))

    lines.append("<table class='metric-table'>")
    lines.append("<thead>")
    lines.append("<tr>")

    lines.append("<th>ID</th>")
    lines.append("<th>Trace</th>")
    if show_mode_column:
        lines.append("<th>Trace mode</th>")
    lines.append("<th>Programming model</th>")

    for _, label in resource_columns:
        lines.append(
            "<th>{}</th>".format(
                html.escape(label)
            )
        )

    lines.append("</tr>")
    lines.append("</thead>")
    lines.append("<tbody>")

    for trace, own_columns in zip(traces, trace_columns):
        trace_collection_mode, programming_model = (
            _split_trace_mode(trace.mode)
        )

        lines.append("<tr>")

        lines.append(
            "<td><strong>{}</strong></td>".format(
                html.escape(_format_trace_id(trace))
            )
        )

        lines.append(
            "<td><code>{}</code></td>".format(
                html.escape(str(trace.name))
            )
        )

        if show_mode_column:
            lines.append(
                "<td>{}</td>".format(
                    html.escape(trace_collection_mode)
                )
            )

        lines.append(
            "<td>{}</td>".format(
                html.escape(programming_model)
            )
        )

        for field_name, _ in resource_columns:
            value = _format_resource_value(
                trace,
                field_name,
            ) if field_name in dict(own_columns) else "-"

            lines.append(
                "<td>{}</td>".format(
                    html.escape(value)
                )
            )

        lines.append("</tr>")

    lines.append("</tbody>")
    lines.append("</table>")

    return "\n".join(lines)


def render_execution_mapping(
    section: ReportSection,
    traces: Iterable[TraceInfo],
    include_trace_name: bool = True,
) -> str:
    """Render the semantic Execution Mapping section as HTML."""

    _validate_mapping_section(section)

    mappings = tuple(
        section.payload or ()
    )

    traces = tuple(traces)

    if not mappings or not traces:
        return (
            "<p>No execution mapping information available.</p>"
        )

    mapping_columns = merge_columns(
        _execution_mapping_columns(_trace_model_key(trace))
        for trace in traces
    )

    # Map trace IDs to names so the mapping table remains
    # independent from the complete TraceInfo object.
    trace_names = {
        trace.trace_id: trace.name
        for trace in traces
    }
    traces_by_id = {
        trace.trace_id: trace
        for trace in traces
    }

    lines = []

    lines.append("<table class='metric-table'>")
    lines.append("<thead>")
    lines.append("<tr>")

    lines.append("<th>ID</th>")

    if include_trace_name:
        lines.append("<th>Trace</th>")

    for _, label in mapping_columns:
        lines.append(
            "<th>{}</th>".format(
                html.escape(label)
            )
        )

    lines.append("</tr>")
    lines.append("</thead>")
    lines.append("<tbody>")

    for item in mappings:

        trace_id = item.trace_id
        mapping = item.mapping

        lines.append("<tr>")

        lines.append(
            "<td><strong>{}</strong></td>".format(
                html.escape(
                    "T{}".format(trace_id)
                )
            )
        )

        if include_trace_name:
            trace_name = trace_names.get(
                trace_id,
                "-"
            )

            lines.append(
                "<td><code>{}</code></td>".format(
                    html.escape(str(trace_name))
                )
            )

        for field_name, _ in mapping_columns:

            value = _format_mapping_value(
                mapping,
                field_name,
                traces_by_id.get(trace_id),
            )

            lines.append(
                "<td>{}</td>".format(
                    html.escape(value)
                )
            )

        lines.append("</tr>")

    lines.append("</tbody>")
    lines.append("</table>")

    return "\n".join(lines)


def _get_child(
    section: ReportSection,
    child_id: str,
) -> ReportSection:
    """Return one direct child section."""

    for child in section.children:
        if child.section_id == child_id:
            return child

    raise ValueError(
        "Section {!r} does not contain child {!r}.".format(
            section.section_id,
            child_id,
        )
    )


def render_overview(
    section: ReportSection,
) -> str:
    """Render the semantic Overview section.

    Phase 3.2 initially renders only Trace Configuration. The remaining
    semantic Overview subsections will be added incrementally.
    """

    if section.section_id != "overview":
        raise ValueError(
            "Expected section 'overview', got {!r}.".format(
                section.section_id
            )
        )

    trace_section = _get_child(
        section,
        "trace-configuration",
    )

    mapping_section = _get_child(
        section,
        "execution-mapping",
    )

    trace_configuration_html = (
        render_trace_configuration(trace_section)
    )

    execution_mapping_html = (
        render_execution_mapping(
            mapping_section,
            trace_section.payload,
        )
    )

    return """
    <section class="application-panel" aria-label="Application analysis">
        <div class="workspace-panel">
            <h2>{title}</h2>

            <section class="report-section">
                <h3>{trace_title}</h3>
                {trace_configuration_html}
            </section>

            <section class="report-section">
                <h3>{mapping_title}</h3>
                {execution_mapping_html}
            </section>
        </div>
    </section>
    """.format(
        title=html.escape(section.title),
        trace_title=html.escape(
            trace_section.title
        ),
        trace_configuration_html=(
            trace_configuration_html
        ),
        mapping_title=html.escape(
            mapping_section.title
        ),
        execution_mapping_html=(
            execution_mapping_html
        ),
    )