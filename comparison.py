#!/usr/bin/env python3

"""Comparison of traces that use different programming models.

When the analyzed traces do not share the same programming model
(e.g. MPI+CUDA vs MPI, or MPI+CUDA vs MPI+HIP), BasicAnalysis runs in
"comparison mode":

    - Each trace keeps the efficiency metrics of its own programming model.
    - Metrics that do not apply to a programming model are left empty.
    - The traces of each programming model are a group with its own
      reference execution, its first trace: Speedup, Efficiency, scalability
      and scaling detection are computed inside each group.
    - The report is the usual one, with all the traces.

Traces of two tools (Extrae and nsys2prv) are compared in the same way:
the nsys2prv traces are one more group.
"""

from __future__ import print_function, division

import sys
from collections import OrderedDict

from scaling import ScalingInfo
from tracemetadata import (
    is_host_gpu_mode,
    is_mpi_gpu_mode,
    is_nsys2prv_mode,
    NSYS2PRV_TOOL,
    nsys2prv_display_mode,
)


GPU_RUNTIMES = ("CUDA", "HIP")

# Cell content for metrics that do not apply to a programming model.
NOT_APPLICABLE = ''


def get_programming_model(mode):
    """Return the programming model of a trace mode.

    Examples:
        Detailed+MPI+CUDA -> MPI+CUDA
        Burst+MPI         -> MPI
        Sampling          -> Sampling
        nsys2prv+CUDA     -> nsys2prv (the report names only the tool)
        nsys2prv+MPI+CUDA -> nsys2prv+MPI+CUDA
    """
    mode = str(mode)

    if is_nsys2prv_mode(mode):
        return nsys2prv_display_mode(mode)

    for prefix in ("Detailed+", "Burst+"):
        if mode.startswith(prefix):
            return mode[len(prefix):]

    return mode


def is_gpu_model(mode):
    """Return True for MPI+GPU trace modes (MPI+CUDA, MPI+HIP)."""
    return is_mpi_gpu_mode(mode) or get_programming_model(mode) in (
        "MPI+" + runtime for runtime in GPU_RUNTIMES
    )


def has_device_metrics(mode):
    """Return True for trace modes with Host and Device metrics: MPI+GPU,
    GPU without MPI and nsys2prv."""
    return is_gpu_model(mode) or is_host_gpu_mode(mode)


def has_nsys2prv_trace(trace_list, trace_mode):
    """Return True when any trace was generated with nsys2prv."""
    return any(is_nsys2prv_mode(trace_mode[trace]) for trace in trace_list)


# What can be compared between an Extrae and an nsys2prv trace.
NSYS2PRV_COMPARISON_NOTES = (
    "Device metrics: same definitions for Extrae and nsys2prv traces. Kernels "
    "are useful time; memory copies and NCCL kernels are Device "
    "communication. The only difference is memset, which is Device "
    "communication in nsys2prv traces and is not recorded on the GPU in "
    "Extrae traces.",
    "Kernel durations: the tools can measure different durations for the "
    "same kernels. With many very short kernels (a few microseconds) the "
    "difference in Device Parallel Efficiency can be large.",
    "Time in CUDA calls: the Host time of the same calls (kernel launches, "
    "copies, synchronization) can also differ between the tools. With many "
    "short kernels this changes Offloading Efficiency.",
    "Number of GPUs: nsys2prv traces have no node information. When the GPU "
    "metrics rows show that the node is missing, each process is assumed to "
    "use its own GPUs. Check that the number of GPUs is the expected one.",
)

# Added for the nsys2prv traces with and without MPI events.
NSYS2PRV_WITH_MPI_NOTE = (
    "Host metrics of nsys2prv traces with MPI events: the Host useful time is "
    "the elapsed time outside MPI and CUDA calls. nsys2prv traces have no "
    "state records, so this time also includes what Extrae does not count as "
    "useful.")
NSYS2PRV_WITHOUT_MPI_NOTE = (
    "Host metrics of nsys2prv traces without MPI events: the Host useful time "
    "is the elapsed time outside CUDA calls, so the time in MPI, if any, "
    "counts as useful. Their Host Parallel Efficiency and Offloading "
    "Efficiency are not directly comparable with those of traces with MPI "
    "events.")


def nsys2prv_comparison_notes(trace_list, trace_mode):
    """Notes of a comparison with nsys2prv traces, for the runtimes that the
    traces have."""
    modes = [trace_mode[trace] for trace in trace_list
             if is_nsys2prv_mode(trace_mode[trace])]
    notes = list(NSYS2PRV_COMPARISON_NOTES)
    if any(is_mpi_gpu_mode(mode) for mode in modes):
        notes.append(NSYS2PRV_WITH_MPI_NOTE)
    if any(not is_mpi_gpu_mode(mode) for mode in modes):
        notes.append(NSYS2PRV_WITHOUT_MPI_NOTE)
    return notes


def get_second_level_runtime(mode):
    """Return the CPU runtime combined with MPI, or None.

    Examples:
        Detailed+MPI+OpenMP -> OpenMP
        Detailed+MPI        -> None
        Detailed+MPI+CUDA   -> None (GPU runtime)
    """
    model = get_programming_model(mode)

    if not model.startswith("MPI+") or is_gpu_model(mode):
        return None

    return model[len("MPI+"):]


def get_programming_models(trace_list, trace_mode):
    """Return the programming models of the traces, in trace order."""
    models = []

    for trace in trace_list:
        model = get_programming_model(trace_mode[trace])
        if model not in models:
            models.append(model)

    return models


def is_comparison_mode(trace_list, trace_mode):
    """Return True when the traces use different programming models."""
    return (
        len(trace_list) > 1
        and len(get_programming_models(trace_list, trace_mode)) > 1
    )


def _is_supported_mode(mode, with_nsys2prv=False):
    """Comparison mode supports Detailed traces of MPI-based models and
    nsys2prv traces; with nsys2prv traces, also Extrae traces of GPU
    applications without MPI (the same application with both tools)."""
    mode = str(mode)
    return (
        mode == "Detailed+MPI"
        or mode.startswith("Detailed+MPI+")
        or is_nsys2prv_mode(mode)
        or (with_nsys2prv and is_host_gpu_mode(mode))
    )


def check_comparison_support(trace_list, trace_mode):
    """Stop the analysis when a comparison includes unsupported traces.

    Comparison mode supports Detailed traces of MPI-based programming
    models and nsys2prv traces. Burst traces, and other traces without
    MPI, cannot be compared with other programming models.
    """
    if not is_comparison_mode(trace_list, trace_mode):
        return

    with_nsys2prv = has_nsys2prv_trace(trace_list, trace_mode)
    unsupported = [
        trace
        for trace in trace_list
        if not _is_supported_mode(trace_mode[trace], with_nsys2prv)
    ]

    if not unsupported:
        return

    print("==ERROR== The traces use different programming models, but "
          "some of them cannot be compared.")
    print("          Comparison of programming models supports Detailed "
          "traces of MPI-based models")
    print("          (MPI, MPI+OpenMP, MPI+CUDA, MPI+HIP, ...) and "
          "nsys2prv traces.")
    print("")
    print("          Unsupported traces:")
    for trace in unsupported:
        print("            {} ({})".format(trace, trace_mode[trace]))
    print("")
    print("          Please analyze these traces separately.")
    sys.exit(1)


def get_comparison_scaling_info(group_infos):
    """Return the scaling information used in comparison mode.

    There is no scaling between programming models or tools: each group of
    traces has its own scaling information, group_infos (metrics_result
    ["scaling_groups"]). There is scaling analysis when a group has it.
    """
    return ScalingInfo(
        has_scaling_analysis=any(
            info.has_scaling_analysis for info in group_infos),
        detected=None,
        selected="strong",
        selection_mode="implicit",
        overridden=False,
        status_message="Comparison of different programming models",
    )


def trace_groups(trace_list, trace_mode):
    """Groups of the traces of a comparison, one per programming model and
    tool, in order of appearance: {name: traces}. Each group has its own
    reference execution, its first trace. The name is the tool when the only
    difference is the tool (Extrae, nsys2prv), and the programming model
    otherwise (MPI, MPI+OpenMP). One group without name for one model."""
    groups = OrderedDict()
    for trace in trace_list:
        groups.setdefault(
            get_programming_model(trace_mode[trace]), []).append(trace)
    if len(groups) < 2:
        return OrderedDict([('', list(trace_list))])
    tools = [is_nsys2prv_mode(trace_mode[traces[0]])
             for traces in groups.values()]
    if len(groups) == 2 and any(tools) and not all(tools):
        return OrderedDict(
            (NSYS2PRV_TOOL if tool else 'Extrae', traces)
            for tool, traces in zip(tools, groups.values()))
    return groups


def order_by_group(trace_list, trace_mode):
    """Traces with those of each group together, the groups in order of
    appearance and the traces of a group in their order."""
    return [trace for traces in trace_groups(trace_list, trace_mode).values()
            for trace in traces]


def merge_factors(parts):
    """Join {metric: {trace: value}} of the groups of a comparison."""
    merged = OrderedDict()
    for part in parts:
        for key, values in part.items():
            merged.setdefault(key, OrderedDict()).update(values)
    return merged


# Runtime Model of a comparison with MPI and MPI+X traces: metrics of the MPI
# level and the application metrics that give them in a trace with only MPI.
MPI_LEVEL_KEYS = {
    'hybrid_eff': 'parallel_eff',
    'mpi_parallel_eff': 'parallel_eff',
    'mpi_load_balance': 'load_balance',
    'mpi_comm_eff': 'comm_eff',
    'serial_eff': 'serial_eff',
    'transfer_eff': 'transfer_eff',
}


def fill_mpi_level(hybrid_factors, mod_factors, trace_list, trace_mode):
    """MPI level of the traces with only MPI, from their application
    metrics; their rows of the second runtime do not apply and are empty."""
    for trace in trace_list:
        if _trace_kind(trace_mode[trace]) != 'mpi':
            continue
        for key in hybrid_factors:
            source = MPI_LEVEL_KEYS.get(key)
            hybrid_factors[key][trace] = (
                mod_factors[source][trace] if source else NOT_APPLICABLE)


def fill_host_level(host_factors, device_factors, mod_factors,
                    hybrid_factors, trace_list, trace_mode):
    """Host metrics of the traces without GPU, in a comparison with GPU
    traces: their application metrics, and the MPI level of MPI+X traces.
    The metrics of the GPU do not apply."""
    for trace in trace_list:
        kind = _trace_kind(trace_mode[trace])
        if kind not in ('mpi', 'mpi_x'):
            continue
        for key in host_factors:
            if key.startswith('host_') and key[len('host_'):] in mod_factors:
                value = mod_factors[key[len('host_'):]][trace]
            elif key in MPI_LEVEL_KEYS and kind == 'mpi':
                value = mod_factors[MPI_LEVEL_KEYS[key]][trace]
            elif key in MPI_LEVEL_KEYS:
                value = hybrid_factors[key][trace]
            else:
                value = NOT_APPLICABLE
            host_factors[key][trace] = value
        for key in device_factors:
            device_factors[key][trace] = NOT_APPLICABLE


def clear_openmp_factors(omp_talp_factors, trace_list, trace_mode):
    """The OpenMP runtime metrics do not apply to traces without OpenMP."""
    for trace in trace_list:
        if 'OpenMP' not in get_programming_model(trace_mode[trace]):
            for values in omp_talp_factors.values():
                values[trace] = NOT_APPLICABLE


def print_comparison_info(trace_list, trace_mode):
    """Print the comparison-mode notice."""
    models = get_programming_models(trace_list, trace_mode)

    with_nsys2prv = has_nsys2prv_trace(trace_list, trace_mode)

    if with_nsys2prv:
        print("Comparison of Extrae and nsys2prv traces:")
        print("  Trace modes : {}".format(", ".join(models)))
    else:
        print("Comparison of programming models:")
        print("  Programming models : {}".format(", ".join(models)))
    print("  Speedup, Efficiency and scalability metrics: relative to the "
          "first trace of each group")
    for name, traces in trace_groups(trace_list, trace_mode).items():
        print("    {}: {}".format(name, traces[0]))
    if with_nsys2prv:
        for note in nsys2prv_comparison_notes(trace_list, trace_mode):
            print("  " + note)
    print("")


class ComparisonCell(object):
    """One cell of the comparison table.

    value       metric value of the trace
    metric_key  metric of the trace's programming model shown in the cell;
                used to resolve its definition (Metric Details)
    runtime     runtime used to resolve runtime-specific definitions
                (e.g. OpenMP for omp_parallel_eff), or None
    """

    __slots__ = ('value', 'metric_key', 'runtime')

    def __init__(self, value, metric_key, runtime=None):
        self.value = value
        self.metric_key = metric_key
        self.runtime = runtime


def _trace_kind(mode):
    """Classify a trace mode for the comparison table."""
    if is_gpu_model(mode):
        return 'gpu'
    if is_host_gpu_mode(mode):
        return 'host_gpu'
    if get_second_level_runtime(mode) is not None:
        return 'mpi_x'
    return 'mpi'


def build_comparison_cells(trace_list, trace_mode, mod_factors,
                           hybrid_factors, host_factors):
    """Build the application rows of the comparison table.

    Each trace contributes the metrics of its own programming model:

        MPI         -> classic MPI metrics (mod_factors)
        MPI+<CPU>   -> MPI and second-level runtime metrics (hybrid_factors)
        MPI+GPU     -> Host metrics (host_factors)
        GPU without MPI (also nsys2prv) -> Host metrics without the MPI rows

    Device metrics are built by build_comparison_device_cells().

    Rows are included when they apply to at least one trace. Cells of
    traces where the metric does not apply are None.

    Returns:
        list of (label, {trace: ComparisonCell or None})
    """
    has_gpu = any(has_device_metrics(trace_mode[trace]) for trace in trace_list)

    second_level_runtimes = []
    for trace in trace_list:
        runtime = get_second_level_runtime(trace_mode[trace])
        if runtime is not None and runtime not in second_level_runtimes:
            second_level_runtimes.append(runtime)

    def row(label, sources):
        """sources maps a trace kind to (factors, key[, knowledge key])."""
        cells = {}
        for trace in trace_list:
            source = sources.get(_trace_kind(trace_mode[trace]))
            if source is None:
                cells[trace] = None
                continue

            factors, key = source[0], source[1]
            metric_key = source[2] if len(source) > 2 else key
            cells[trace] = ComparisonCell(
                factors[key][trace],
                metric_key,
                get_second_level_runtime(trace_mode[trace]),
            )
        return (label, cells)

    def mpi_row(label, gpu_key, mpi_x_key, mpi_key):
        return row(label, {
            'gpu': (host_factors, gpu_key),
            'mpi_x': (hybrid_factors, mpi_x_key),
            'mpi': (mod_factors, mpi_key),
        })

    if has_gpu:
        top_label = 'Host Parallel efficiency'
    else:
        top_label = 'Parallel efficiency'

    def scaled_row(label, key):
        """Metric of the application and of the Host of GPU traces."""
        return row(label, {
            'gpu': (host_factors, 'host_' + key),
            'host_gpu': (host_factors, 'host_' + key),
            'mpi_x': (mod_factors, key),
            'mpi': (mod_factors, key),
        })

    host = 'Host ' if has_gpu else ''
    rows = [
        scaled_row(host + 'Global efficiency', 'global_eff'),
        # For MPI+<CPU>, Parallel efficiency equals the Hybrid Parallel
        # efficiency (MPI x second-level runtime).
        row(top_label, {
            'gpu': (host_factors, 'host_parallel_eff'),
            'host_gpu': (host_factors, 'host_parallel_eff'),
            'mpi_x': (mod_factors, 'parallel_eff', 'hybrid_eff'),
            'mpi': (mod_factors, 'parallel_eff'),
        }),
        mpi_row('-- MPI Parallel efficiency',
                'mpi_parallel_eff', 'mpi_parallel_eff', 'parallel_eff'),
        mpi_row('   -- MPI Load balance',
                'mpi_load_balance', 'mpi_load_balance', 'load_balance'),
        mpi_row('   -- MPI Communication efficiency',
                'mpi_comm_eff', 'mpi_comm_eff', 'comm_eff'),
        mpi_row('      -- Serialization efficiency',
                'serial_eff', 'serial_eff', 'serial_eff'),
        mpi_row('      -- Transfer efficiency',
                'transfer_eff', 'transfer_eff', 'transfer_eff'),
    ]

    # Second-level CPU runtimes (OpenMP, Pthreads, ...): one block per
    # runtime, filled only for the traces that use it.
    for runtime in second_level_runtimes:
        for label, key in (
                ('-- {} Parallel efficiency', 'omp_parallel_eff'),
                ('   -- {} Load balance', 'omp_load_balance'),
                ('   -- {} Communication efficiency', 'omp_comm_eff')):
            cells = {}
            for trace in trace_list:
                if get_second_level_runtime(trace_mode[trace]) == runtime:
                    cells[trace] = ComparisonCell(
                        hybrid_factors[key][trace], key, runtime
                    )
                else:
                    cells[trace] = None
            rows.append((label.format(runtime), cells))

    if has_gpu:
        rows.append(row('-- Offloading efficiency', {
            'gpu': (host_factors, 'dev_offload_eff'),
            'host_gpu': (host_factors, 'dev_offload_eff'),
        }))

    rows += [
        scaled_row(host + 'Computation scalability', 'comp_scale'),
        scaled_row('-- IPC scalability', 'ipc_scale'),
        scaled_row('-- Instruction scalability', 'inst_scale'),
        scaled_row('-- Frequency scalability', 'freq_scale'),
    ]

    # MPI rows when no trace has MPI (Extrae CUDA and nsys2prv).
    return [(label, cells) for label, cells in rows
            if any(cell is not None for cell in cells.values())]


def build_comparison_device_cells(trace_list, trace_mode, device_factors):
    """Build the Device rows of the comparison table (GPU traces only).

    Returns an empty list when no trace uses a GPU programming model.
    """
    if not any(has_device_metrics(trace_mode[trace]) for trace in trace_list):
        return []

    rows = []
    for label, key in (
            ('DEVICE Global efficiency', 'dev_global_eff'),
            ('DEVICE Parallel efficiency', 'dev_parallel_eff'),
            ('   -- Device Load balance', 'dev_load_balance'),
            ('   -- Device Communication efficiency', 'dev_comm_eff'),
            ('   -- Device Orchestration efficiency', 'dev_orches_eff'),
            ('DEVICE Computation scalability', 'dev_comp_scale')):
        cells = {}
        for trace in trace_list:
            if has_device_metrics(trace_mode[trace]):
                cells[trace] = ComparisonCell(
                    device_factors[key][trace], key
                )
            else:
                cells[trace] = None
        rows.append((label, cells))

    return rows


def _cells_to_values(rows):
    """Convert cell rows into value rows (None -> NOT_APPLICABLE)."""
    return [
        (label, {
            trace: NOT_APPLICABLE if cell is None else cell.value
            for trace, cell in cells.items()
        })
        for label, cells in rows
    ]


def build_comparison_rows(trace_list, trace_mode, mod_factors,
                          hybrid_factors, host_factors):
    """Application rows of the comparison table as values.

    Returns:
        list of (label, {trace: value}); not-applicable cells contain
        NOT_APPLICABLE.
    """
    return _cells_to_values(build_comparison_cells(
        trace_list, trace_mode, mod_factors, hybrid_factors, host_factors,
    ))


def build_comparison_device_rows(trace_list, trace_mode, device_factors):
    """Device rows of the comparison table as values (MPI+GPU only)."""
    return _cells_to_values(build_comparison_device_cells(
        trace_list, trace_mode, device_factors,
    ))
