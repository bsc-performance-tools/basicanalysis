#!/usr/bin/env python3

"""Functions to compute the model metrics."""

from __future__ import print_function, division
import sys
import math

from rawdata import *
from collections import OrderedDict
from metrics import SCALE_ANCHORS, efficiency_scale_position, get_default_provider
from scaling import (
    TRADITIONAL_DEVICE_KEYS,
    DOMAIN_SCALING_KEYS,
    other_metrics_rows,
    scaling_plot_lines,
    get_scaling_info,
    traditional_speedup_and_efficiency,
)
from iometrics import IO_FACTORS_DOC, io_useful_time, print_io_tables
from tracemetadata import (
    nsys2prv_display_mode,
    is_host_gpu_mode,
    is_mpi_cuda_mode,
    is_mpi_gpu_mode,
    is_mpi_hybrid_mode,
    mpi_second_runtime,
    is_nsys2prv_mode,
    print_trace_mode_header,
)
from nsys2prvmetrics import mod_device_hwc_factors_doc
from comparison import (
    NOT_APPLICABLE,
    build_comparison_device_rows,
    build_comparison_rows,
    get_programming_model,
    has_nsys2prv_trace,
)
from configuration import (
    add_plot_trace_ids,
    format_configuration_label,
    format_gpu_configuration_label,
    configuration_caption,
    configuration_description,
    CONFIGURATION_CAPTION_FONTSIZE,
    disambiguate_configuration_labels,
)

# error import variables
error_import_pandas = False
error_import_seaborn = False
error_import_matplotlib = False
error_import_numpy = False

try:
    import numpy as np
except ImportError:
    error_import_numpy = True


try:
    import pandas as pd
except ImportError:
    error_import_pandas = True

try:
    import seaborn as sns
except ImportError:
    error_import_seaborn = True


try:
    import matplotlib.pyplot as plt
except ImportError:
    error_import_matplotlib = True
    

# ----------------------------------------------------------------------
# Experimental metric extensions
# ----------------------------------------------------------------------

# I/O-aware scalability metrics are currently experimental and are not part
# of the documented BasicAnalysis 1.0 metric model.
#
# Raw I/O information is still collected and may be reported for diagnostic
# purposes, but it does not modify the standard efficiency metrics.
ENABLE_IO_AWARE_METRICS = False


# Contains all model factor entries with a printable name.
# This is used to generate and print all model factors, so, if an entry is added,
# it should be added here, too.

other_metrics_doc = OrderedDict([
                    ('elapsed_time', 'Elapsed time (sec)'),
                    ('efficiency', 'Efficiency'),
                    ('speedup', 'Speedup'),
                    ('ipc', 'Average IPC'),
                    ('freq', 'Average frequency (GHz)'),
                    ('flushing', 'Flushing (%)'),

                    # Complementary I/O efficiency metrics.
                    ('io_eff', 'I/O Efficiency (%)'),
                ] + list(IO_FACTORS_DOC.items()))

mod_factors_doc = OrderedDict([('global_eff', 'Global efficiency'),
                               ('parallel_eff', '-- Parallel efficiency'),
                               ('load_balance', '   -- Load balance'),
                               ('comm_eff', '   -- Communication efficiency'),
                               ('serial_eff', '      -- Serialization efficiency'),
                               ('transfer_eff', '      -- Transfer efficiency'),
                               ('comp_scale', '-- Computation scalability'),
                               ('ipc_scale', '   -- IPC scalability'),
                               ('inst_scale', '   -- Instruction scalability'),
                               ('freq_scale', '   -- Frequency scalability')])

mod_factors_scale_plus_io_doc = OrderedDict([('comp_scale', '-- Computation scalability + I/O'),
                               ('ipc_scale', '   -- IPC scalability'),
                               ('inst_scale', '   -- Instruction scalability'),
                               ('freq_scale', '   -- Frequency scalability')])

mod_hybrid_factors_doc = OrderedDict([
                               ('hybrid_eff', '-- Hybrid Parallel efficiency'),
                               ('mpi_parallel_eff', '   -- MPI Parallel efficiency'),
                               ('mpi_load_balance', '      -- MPI Load balance'),
                               ('mpi_comm_eff', '      -- MPI Communication efficiency'),
                               ('serial_eff', '         -- MPI Serialization efficiency'),
                               ('transfer_eff', '         -- MPI Transfer efficiency'),
                               ('omp_parallel_eff', '   -- OpenMP Parallel efficiency'),
                               ('omp_load_balance', '      -- OpenMP Load balance'),
                               ('omp_comm_eff', '      -- OpenMP Communication efficiency')])

mod_hyb_comm_omp_factors_doc = OrderedDict([
                               ('omp_serial_eff', '         -- OpenMP Serialization efficiency'),
                               ('omp_transfer_eff', '         -- OpenMP Transfer efficiency'),])

mod_device_factors_doc = OrderedDict([
                               ('dev_global_eff', 'DEVICE Global efficiency'),
                               ('dev_parallel_eff', '-- Device Parallel efficiency'),
                               ('dev_load_balance', '   == Device Load balance'),
                               ('dev_comm_eff', '   == Device Communication efficiency'),
                               ('dev_orches_eff', '   == Device Orchestration efficiency'),
                               ('dev_comp_scale', '-- Device Computation scalability')])

mod_host_factors_doc = OrderedDict([
                               ('host_global_eff', 'HOST Global efficiency'),
                               ('host_parallel_eff', '-- Host Parallel efficiency'),
                               ('mpi_parallel_eff', '   == MPI Parallel efficiency'),
                               ('mpi_load_balance', '       -- MPI Load balance'),
                               ('mpi_comm_eff', '       -- MPI Communication efficiency'),
                               ('serial_eff', '          -- Serialization efficiency'),
                               ('transfer_eff', '          -- Transfer efficiency'),
                               ('host_other_eff', '   == Host Other Time efficiency'),
                               ('dev_offload_eff', '   == Offloading efficiency'),
                               ('host_comp_scale', '-- Host Computation scalability'),
                               ('host_ipc_scale', '   == IPC scalability'),
                               ('host_inst_scale', '   == Instruction scalability'),
                               ('host_freq_scale', '   == Frequency scalability')])


mod_omp_factors_doc = OrderedDict([
                                ('omp_talp_parallel_eff', '-- OpenMP Parallel Efficiency'),
                                ('omp_talp_serial_eff', '   -- OpenMP Serial Efficiency'),
                                ('omp_talp_load_balance', '   -- OpenMP Load Balance'),
                                ('omp_talp_scheduling_eff', '   -- OpenMP Scheduling Efficiency'),
                            ])


def safe_float_for_plot(value):
    """
    Convert metric values to float for plotting.

    Non-numeric values such as 'Warning!', 'Non-Avail',
    'N/A', or 'NaN' are represented as NaN so that
    heatmaps leave those cells empty.
    """
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan

def create_mod_factors(trace_list):
    """Creates 2D dictionary of the model factors and initializes with an empty
    string. The mod_factors dictionary has the format: [mod factor key][trace].
    """
    global mod_factors_doc
    mod_factors = {}
    for key in mod_factors_doc:
        trace_dict = {}
        for trace_name in trace_list:
            trace_dict[trace_name] = 0.0
        mod_factors[key] = trace_dict

    return mod_factors


def create_mod_factors_scale_io(trace_list):
    """Creates 2D dictionary of the model factors and initializes with an empty
    string. The mod_factors dictionary has the format: [mod factor key][trace].
    """
    global mod_factors_scale_plus_io_doc
    mod_factors_scale_plus_io = {}
    for key in mod_factors_scale_plus_io_doc:
        trace_dict = {}
        for trace_name in trace_list:
            trace_dict[trace_name] = 0.0
        mod_factors_scale_plus_io[key] = trace_dict

    return mod_factors_scale_plus_io


def create_hybrid_mod_factors(trace_list):
    """Creates 2D dictionary of the hybrid model factors and initializes with an empty
    string. The hybrid_factors dictionary has the format: [factor key][trace].
    """
    global mod_hybrid_factors_doc
    hybrid_factors = {}
    for key in mod_hybrid_factors_doc:
        trace_dict = {}
        for trace_name in trace_list:
            trace_dict[trace_name] = 0.0
        hybrid_factors[key] = trace_dict

    return hybrid_factors

def create_hyb_comm_omp_factors(trace_list):
    """Creates 2D dictionary of the hybrid OpenMP communication submetrics factors and initializes with an empty
    string. The hyb_comm_omp_factors_doc dictionary has the format: [factor key][trace].
    """
    global mod_hyb_comm_omp_factors_doc
    hyb_comm_omp_factors = {}
    for key in mod_hyb_comm_omp_factors_doc:
        trace_dict = {}
        for trace_name in trace_list:
            trace_dict[trace_name] = 0.0
        hyb_comm_omp_factors[key] = trace_dict

    return hyb_comm_omp_factors

def create_mod_device_factors(trace_list):
    """Creates 2D dictionary of the device factors at device level and initializes with an empty
    string. The device_factors dictionary has the format: [factor key][trace].
    """
    global mod_device_factors_doc
    device_factors = {}
    for key in mod_device_factors_doc:
        trace_dict = {}
        for trace_name in trace_list:
            trace_dict[trace_name] = 0.0
        device_factors[key] = trace_dict

    return device_factors

def create_mod_host_factors(trace_list):
    """Creates 2D dictionary of the host factors at host level and initializes with an empty
    string. The host_factors dictionary has the format: [factor key][trace].
    """
    global mod_host_factors_doc
    host_factors = {}
    for key in mod_host_factors_doc:
        trace_dict = {}
        for trace_name in trace_list:
            trace_dict[trace_name] = 0.0
        host_factors[key] = trace_dict

    return host_factors


def create_other_metrics(trace_list):
    """Create general and complementary metric dictionaries."""

    global other_metrics_doc

    other_metrics = {}

    for key in other_metrics_doc:
        trace_dict = {}

        for trace_name in trace_list:
            trace_dict[trace_name] = 0.0

        other_metrics[key] = trace_dict

    # Internal I/O activity percentages.
    #
    # These values are used for diagnostics and for deriving the
    # efficiency-oriented I/O metrics, but are not exposed as
    # public BasicAnalysis metrics.
    for key in ('io_mpiio', 'io_posix'):
        other_metrics[key] = {
            trace_name: 0.0
            for trace_name in trace_list
        }

    # Execution units that can perform File I/O (Host units), used by the
    # I/O diagnostics (iometrics.add_io_metrics).
    other_metrics['io_units'] = {
        trace_name: 0
        for trace_name in trace_list
    }

    return other_metrics

def create_omp_talp_factors(trace_list):
    global mod_omp_factors_doc

    omp_talp_factors = {}
    for key in mod_omp_factors_doc:
        trace_dict = {}
        for trace_name in trace_list:
            trace_dict[trace_name] = 0.0
        omp_talp_factors[key] = trace_dict

    return omp_talp_factors

def gpu_useful_per_device(raw_data, trace):
    """Average and maximum useful time of the application level of GPU traces.

    Used for every GPU trace (MPI+GPU, GPU without MPI, nsys2prv). The units
    are the Host threads and the physical devices: the streams of a device
    are flattened, so a device with several streams counts once.
    Returns None when the Host or Device measures are not available, or
    when no kernel time is recorded on the devices (activity not traced).
    """
    try:
        useful_total = (float(raw_data['useful_host'][trace])
                        + float(raw_data['useful_device'][trace]))
        useful_max = max(float(raw_data['useful_host_max'][trace]),
                         float(raw_data['useful_device_max'][trace]))
        devices = int(raw_data['count_devices'][trace])
        units = int(raw_data['count_host_threads'][trace]) + devices
    except (KeyError, TypeError, ValueError):
        return None

    if devices <= 0 or useful_max <= 0.0:
        return None

    if float(raw_data['useful_device'][trace]) <= 0.0:
        return None

    return useful_total / units, useful_max


def get_application_factor_keys(trace_list, trace_mode):
    """
    Return the application-level metric keys that are valid for output.

    For MPI+GPU, Computation Scalability represents the complete
    application (Host + Device useful computation). CPU IPC,
    Instruction, and Frequency Scalability therefore do not form
    a decomposition of this metric and must not be presented as
    its children.
    """

    is_mpi_gpu_analysis = all(
        is_mpi_gpu_mode(trace_mode[trace])
        for trace in trace_list
    )

    if is_mpi_gpu_analysis:
        excluded = {
            'ipc_scale',
            'inst_scale',
            'freq_scale',
        }

        return [
            key
            for key in mod_factors_doc
            if key not in excluded
        ]

    return list(mod_factors_doc.keys())


def _build_hybrid_xaxis_label(
        trace_list,
        trace_mode,
        configuration_labels):
    """
    Build a model-aware description of the configuration notation
    used in hybrid plot x-axis tick labels.

    [Trace ID] is included only when trace IDs are actually present
    in the displayed configuration labels.
    """

    # Detect whether the configuration labels were disambiguated
    # with trace IDs such as:
    #
    #     64 (8x8) [1]
    #     64 (8x8) [2]
    #
    # For MPI+GPU, labels may also contain [4D], [8D], etc.,
    # so checking merely for square brackets is not sufficient.
    show_trace_id = any(
        label.endswith(
            '[{}]'.format(index + 1)
        )
        for index, label in enumerate(configuration_labels)
    )

    # Static plots label every column with the trace ID of the
    # interactive report: [T1], [T2], ...
    show_report_trace_id = any(
        label.endswith(
            '[T{}]'.format(index + 1)
        )
        for index, label in enumerate(configuration_labels)
    )

    if show_report_trace_id:
        trace_id_suffix = ' [Tn = trace ID]'
    elif show_trace_id:
        trace_id_suffix = ' [Trace ID]'
    else:
        trace_id_suffix = ''

    # --------------------------------------------------
    # MPI + GPU
    # --------------------------------------------------

    if all(
            _is_gpu_trace_mode(trace_mode[trace])
            for trace in trace_list
    ):
        return (
            'Configuration: '
            'Processes × GPUs per process'
            + trace_id_suffix
        )

    # --------------------------------------------------
    # MPI + another runtime
    # --------------------------------------------------

    if all(
            is_mpi_hybrid_mode(trace_mode[trace])
            for trace in trace_list
    ):
        runtime_name = mpi_second_runtime(trace_mode[trace_list[0]])

        if runtime_name == 'OpenMP':
            return (
                'Parallel units\n'
                'Configuration: '
                '(MPI ranks × threads/rank)'
                + trace_id_suffix
            )

        return (
            'Parallel units\n'
            'Configuration: '
            '(MPI ranks × {} units/rank)'
            '{}'
        ).format(
            runtime_name,
            trace_id_suffix,
        )

    return 'Parallel units'


def traditional_device_factors(device_factors, raw_data, trace_list, trace):
    """Device Computation Scalability with ratio 1 (useful device time of
    the reference / useful device time of the trace, as in strong scaling)
    and the Device Global Efficiency with it."""

    comp_key = TRADITIONAL_DEVICE_KEYS['dev_comp_scale']
    global_key = TRADITIONAL_DEVICE_KEYS['dev_global_eff']
    for key in (comp_key, global_key):
        device_factors.setdefault(key, {})

    reference = trace_list[0]
    try:
        if not (_device_activity_recorded(raw_data, reference)
                and _device_activity_recorded(raw_data, trace)):
            device_factors[comp_key][trace] = 'Non-Avail'
            device_factors[global_key][trace] = 'Non-Avail'
            return

        comp = (float(raw_data['useful_device'][reference])
                / float(raw_data['useful_device'][trace]) * 100.0)
        device_factors[comp_key][trace] = comp

        parallel = device_factors['dev_parallel_eff'].get(trace)
        if _any_non_avail(parallel, comp):
            device_factors[global_key][trace] = 'Non-Avail'
        else:
            device_factors[global_key][trace] = (
                float(parallel) / 100.0 * comp / 100.0 * 100.0)
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        device_factors[comp_key][trace] = 'NaN'
        device_factors[global_key][trace] = 'NaN'


def _any_non_avail(*values):
    """True when one of the values is Non-Avail (not measured)."""
    return any(value == 'Non-Avail' for value in values)


def offloading_factors(useful, gpu_calls, base):
    """(Offloading Efficiency, Host Other Time Efficiency) in %: U / (U + W)
    (POP) and (U + W) / base, with U the useful Host time, W the Host time in
    GPU calls and base the Host time outside MPI (the whole Host time
    without MPI). Their product is U / base, the part of Host Parallel
    Efficiency outside MPI Parallel Efficiency."""
    busy = useful + gpu_calls
    return (100.0 * useful / busy if busy else 'NaN',
            100.0 * busy / base)


def _device_activity_recorded(raw_data, trace):
    """True when kernel time is recorded on the devices of the trace.

    useful_device = 0 means that the device activity was not traced (e.g.
    OpenACC with an Extrae without the offload patch): the Device factors
    are then Non-Avail, not 0 %.
    """
    try:
        return float(raw_data['useful_device'][trace]) > 0.0
    except (KeyError, TypeError, ValueError):
        return False


def _is_gpu_trace_mode(mode):
    """MPI+GPU, GPU without MPI, and nsys2prv traces."""
    return is_mpi_gpu_mode(mode) or is_host_gpu_mode(mode) or is_nsys2prv_mode(mode)


def _gpu_configuration_label(trace, trace_tasks, raw_data):
    """Label of a GPU configuration, as in the report: processes x GPUs
    per process, e.g. 4 × 1 GPU (configuration.format_gpu_configuration_label).
    """
    return format_gpu_configuration_label(
        processes=trace_tasks[trace],
        devices=raw_data.get('count_devices', {}).get(trace),
    )


def _configuration_header(trace_list, trace_mode):
    """Header of the trace columns of the stdout tables: what the labels
    mean, as in the report ("MPI ranks", "Parallel units (MPI ranks ×
    threads/rank)"...); "Configuration" when the traces have different
    programming models."""
    modes = _known_trace_modes(trace_list, trace_mode)
    return (configuration_description(modes) if modes else None) or 'Configuration'


def _configuration_caption(trace_list, trace_mode):
    """Caption of the static plots: "Configuration: MPI ranks [Tn = trace ID]"."""
    modes = _known_trace_modes(trace_list, trace_mode)
    return configuration_caption(modes) if modes else None


def _known_trace_modes(trace_list, trace_mode):
    """Trace modes of all the traces, or None if one is not known."""
    trace_mode = trace_mode or {}
    if not trace_list or any(trace not in trace_mode for trace in trace_list):
        return None
    return [trace_mode[trace] for trace in trace_list]


def _build_hybrid_configuration_labels(
        trace_list,
        trace_processes,
        trace_tasks,
        trace_threads,
        trace_mode,
        raw_data,
        separator='×'):
    """Build model-aware configuration labels for hybrid output, with the
    separator of the report (56 (14×4))."""

    labels = []

    for trace in trace_list:

        # --------------------------------------------------
        # GPU traces (MPI+GPU, GPU without MPI, nsys2prv): the same
        # label as the report, processes x GPUs per process.
        # --------------------------------------------------

        if _is_gpu_trace_mode(trace_mode[trace]):
            label = _gpu_configuration_label(trace, trace_tasks, raw_data)

        # --------------------------------------------------
        # MPI + other runtime
        # --------------------------------------------------

        elif trace_mode[trace].startswith(
                "Detailed+MPI+"):

            label = format_configuration_label(
                model_key="mpi_threads",
                processes=trace_processes[trace],
                mpi_ranks=trace_tasks[trace],
                inner_units=trace_threads[trace],
                separator=separator,
            )

        # --------------------------------------------------
        # Fallback
        # --------------------------------------------------

        else:
            label = format_configuration_label(
                model_key="generic",
                processes=trace_processes[trace],
                separator=separator,
            )

        labels.append(label)

    # Trace IDs as in the report ([T1], [T2]...), only where two
    # configurations have the same label.
    trace_ids = [
        'T{}'.format(index + 1)
        for index in range(len(trace_list))
    ]

    return disambiguate_configuration_labels(
        labels,
        trace_ids=trace_ids,
    )


def _format_heatmap_metric_labels(labels, output_name):
    """
    Convert the textual hierarchy used by stdout (-- / ==)
    into clean metric names plus indentation levels for plots.
    """

    formatted_labels = []
    indent_levels = []

    is_hybrid_table = 'hybrid' in output_name

    for label in labels:
        raw_label = str(label)

        # Existing metric dictionaries encode hierarchy using
        # leading spaces plus '--' / '==' markers.
        leading_spaces = len(raw_label) - len(raw_label.lstrip())
        text = raw_label.strip()

        has_marker = False

        if text.startswith('=='):
            text = text[2:].strip()
            has_marker = True
        elif text.startswith('--'):
            text = text[2:].strip()
            has_marker = True

        if is_hybrid_table:
            # Hybrid Parallel efficiency is the root of this table.
            if text == 'Hybrid Parallel efficiency':
                level = 0
            else:
                level = int(round(leading_spaces / 3.0))

        else:
            # Global and HOST/DEVICE tables have unmarked root rows.
            if not has_marker:
                level = 0
            elif leading_spaces == 0:
                level = 1
            else:
                level = 1 + int(round(leading_spaces / 3.0))

        formatted_labels.append(text)
        indent_levels.append(level)

    return formatted_labels, indent_levels


def _drop_unavailable_rows(df, separator_row=None):
    """Remove the metrics without a value for any trace.

    E.g. IPC, Instruction and Frequency scalability without hardware
    counters are not plotted. The HOST/DEVICE separator row is moved
    accordingly, and dropped if one side becomes empty.
    """
    available = df.notna().any(axis=1).tolist()

    if separator_row is not None:
        separator_row = sum(available[:separator_row])
        if separator_row in (0, sum(available)):
            separator_row = None

    return df[available], separator_row


def _plot_efficiency_heatmap(df, output_name, separator_row=None, caption=None):
    """
    Render an efficiency table as a publication-quality heatmap.

    Layout:
        metric hierarchy | efficiency values | colorbar

    The metric-label area and data-column widths are computed from
    the actual text so that long metric names and configuration
    headers are not clipped or overlapped.
    """

    # Columns are referenced with the trace ID of the report.
    df = df.copy()
    df.columns = add_plot_trace_ids(list(df.columns))

    df, separator_row = _drop_unavailable_rows(df, separator_row)

    if df.empty:
        return

    nrows, ncols = df.shape

    # --------------------------------------------------
    # Metric hierarchy
    # --------------------------------------------------

    formatted_labels, indent_levels = _format_heatmap_metric_labels(
        df.index,
        output_name,
    )

    # --------------------------------------------------
    # Figure dimensions
    # --------------------------------------------------

    # Estimate the width required by the metric-label column.
    #
    # Hierarchy indentation also consumes horizontal space, so add
    # a few equivalent characters for each indentation level.
    max_metric_chars = max(
        len(label) + level * 3
        for label, level in zip(
            formatted_labels,
            indent_levels,
        )
    )

    # Width reserved for metric names.
    #
    # The multiplication factor is intentionally conservative so
    # that long names such as "Device Communication efficiency"
    # are not clipped.
    label_width = max(
        3.4,
        max_metric_chars * 0.12
    )

    # --------------------------------------------------
    # Configuration/header width
    # --------------------------------------------------

    header_labels = [
        str(column)
        for column in df.columns
    ]

    max_header_chars = max(
        len(label)
        for label in header_labels
    )

    # Minimum width needed for numeric values.
    value_column_width = 1.25

    # Width required by the configuration header.
    #
    # Long labels such as:
    #
    #     36 (8xvar) [8D] [1]
    #
    # therefore produce wider columns than:
    #
    #     64 (8x8)
    #
    # Plus a gap, so that neighbouring headers do not touch (labels
    # such as "8 × 1 GPU [T1]" have many wide characters).
    header_column_width = max(
        1.25,
        max_header_chars * 0.105 + 0.3
    )

    column_width = max(
        value_column_width,
        header_column_width
    )

    data_width = (
        ncols * column_width
    )

    # Independent narrow colorbar.
    colorbar_width = 0.28

    # Small extra spacing for figure boundaries.
    extra_width = 0.35

    figure_width = (
        label_width
        + data_width
        + colorbar_width
        + extra_width
    )

    figure_height = max(
        3.0,
        nrows * 0.54
    )

    # --------------------------------------------------
    # Three-column layout
    # --------------------------------------------------

    fig = plt.figure(
        figsize=(
            figure_width,
            figure_height
        )
    )

    grid = fig.add_gridspec(
        nrows=1,
        ncols=3,
        width_ratios=[
            label_width,
            data_width,
            colorbar_width,
        ],
        wspace=0.04
    )

    # Dedicated axis for metric names.
    label_ax = fig.add_subplot(
        grid[0, 0]
    )

    # Heatmap itself.
    ax = fig.add_subplot(
        grid[0, 1]
    )

    # Dedicated colorbar axis.
    cbar_ax = fig.add_subplot(
        grid[0, 2]
    )

    # --------------------------------------------------
    # Heatmap
    # --------------------------------------------------

    # With --thresholds, the colors follow the thresholds: the values are
    # mapped onto the default thresholds of the scale and annotated as is.
    threshold_override = get_default_provider().threshold_override
    color_data = df
    if threshold_override is not None:
        color_data = df.apply(lambda column: column.map(
            lambda value: value if pd.isna(value)
            else efficiency_scale_position(value, threshold_override)))

    heatmap = sns.heatmap(
        color_data,
        ax=ax,
        cbar_ax=cbar_ax,
        cmap='RdYlGn',
        linewidths=0.6,
        linecolor='white',
        annot=df.values if threshold_override is not None else True,
        vmin=0,
        vmax=100,
        center=75,
        fmt='.2f',
        annot_kws={
            'fontsize': 12
        }
    )

    # --------------------------------------------------
    # Configuration labels
    # --------------------------------------------------

    ax.xaxis.tick_top()
    ax.xaxis.set_label_position(
        'top'
    )

    # Adapt header font slightly when configuration names become long.
    if max_header_chars > 24:
        header_fontsize = 9
    elif max_header_chars > 18:
        header_fontsize = 10
    else:
        header_fontsize = 11

    ax.tick_params(
        axis='x',
        labelsize=header_fontsize,
        rotation=0,
        pad=6,
        length=0
    )

    ax.set_xlabel('')
    ax.set_ylabel('')

    # Metric names are rendered in label_ax, not as heatmap ticks.
    ax.set_yticklabels([])

    ax.tick_params(
        axis='y',
        length=0
    )

    # --------------------------------------------------
    # Metric-label column
    # --------------------------------------------------

    # Match seaborn's vertical coordinate system exactly.
    label_ax.set_ylim(
        nrows,
        0
    )

    label_ax.set_xlim(
        0,
        1
    )

    # No visible axis around the metric-label column.
    label_ax.axis('off')

    # Root metrics begin here.
    base_x = 0.01

    # Horizontal shift for each hierarchy level.
    #
    # Because label_ax has its own width, indentation is independent
    # from the width of the heatmap.
    indent_step = 0.07

    for row, (metric, level) in enumerate(
            zip(
                formatted_labels,
                indent_levels,
            )
    ):
        y = row + 0.5

        label_ax.text(
            base_x + level * indent_step,
            y,
            metric,
            fontsize=12,
            ha='left',
            va='center',
            clip_on=False
        )

    # --------------------------------------------------
    # Optional HOST / DEVICE separator
    # --------------------------------------------------

    if separator_row is not None:
        ax.hlines(
            separator_row,
            *ax.get_xlim(),
            colors='white',
            linewidth=5
        )

    # --------------------------------------------------
    # Colorbar
    # --------------------------------------------------

    cbar = heatmap.collections[0].colorbar

    cbar.ax.tick_params(
        labelsize=10
    )

    cbar.set_label(
        'Percentage (%)',
        fontsize=11,
        labelpad=8
    )

    if threshold_override is not None:
        ticks = [0.0, SCALE_ANCHORS.critical, SCALE_ANCHORS.attention, 100.0]
        cbar.set_ticks(ticks)
        cbar.set_ticklabels([
            '0',
            '{:g}'.format(threshold_override.critical),
            '{:g}'.format(threshold_override.attention),
            '100',
        ])
        cbar.set_label(
            'Percentage (%), thresholds {:g} / {:g}'.format(
                threshold_override.critical, threshold_override.attention),
            fontsize=11,
            labelpad=8
        )

    # What the configuration labels mean, below the table.
    if caption:
        fig.text(0.5, 0.0, caption, ha='center', va='top',
                 fontsize=CONFIGURATION_CAPTION_FONTSIZE)

    # --------------------------------------------------
    # Output
    # --------------------------------------------------

    fig.savefig(
        output_name + '.png',
        dpi=400,
        bbox_inches='tight'
    )

    fig.savefig(
        output_name + '.pdf',
        bbox_inches='tight'
    )

    plt.close(fig)


def compute_model_factors(raw_data, trace_list, trace_processes, trace_mode, list_mpi_procs_count, cmdl_args,
                          trace_resources=None, comparison_info=None):
    """Computes the model factors from the gathered raw data and returns the
    according dictionary of model factors.

    trace_resources: resources of the application in each trace (see
    scaling.application_resources); without it, the parallel units.
    comparison_info: scaling of a comparison (trace_list is one of its
    groups); the metrics relative to a reference are set later, by
    comparison.set_common_reference."""
    if trace_resources is None:
        trace_resources = trace_processes

    mod_factors = create_mod_factors(trace_list)
    hybrid_factors = create_hybrid_mod_factors(trace_list)
    other_metrics = create_other_metrics(trace_list)
    mod_factors_scale_plus_io = create_mod_factors_scale_io(trace_list)
    device_factors = create_mod_device_factors(trace_list)
    host_factors = create_mod_host_factors(trace_list)
    hyb_comm_omp_factors = create_hyb_comm_omp_factors(trace_list)
    omp_talp_factors = create_omp_talp_factors(trace_list)


    # Detect and select the scaling model.
    # Host and device workloads apply to the Host/Device model only.
    scaling_info = comparison_info or get_scaling_info(
        raw_data,
        trace_list,
        trace_resources,
        cmdl_args,
        has_domains=any(
            is_mpi_gpu_mode(trace_mode[trace])
            or (is_host_gpu_mode(trace_mode[trace])
                and cmdl_args.pop_model_to_apply == 'talp')
            for trace in trace_list
        ),
    )

    # Scaling of the application level. The Host and Device metrics use
    # scaling_info.mode('host') and scaling_info.mode('device').
    scaling = scaling_info.selected

    # Loop over all traces
    for trace in trace_list:

        proc_ratio = float(trace_resources[trace]) / float(trace_resources[trace_list[0]])
        # Multiplier of the weak-scaling formulas: the process ratio, or the
        # user workload ratio in workload mode.
        work_ratio = scaling_info.work_ratio(trace, proc_ratio)
   
        total_procs = trace_processes[trace]

        is_mpi_gpu = is_mpi_gpu_mode(trace_mode[trace])
        # nsys2prv traces are not simulated with Dimemas (yet): no
        # Serialization and Transfer.
        no_simulation = cmdl_args.skip_simulation or is_nsys2prv_mode(trace_mode[trace])

        # GPU without MPI (serial host): Host/Device model with the
        # TALP-style metrics. The classic model uses the simple metrics,
        # except in a comparison, which always shows Host and Device.
        is_host_gpu = (
            is_host_gpu_mode(trace_mode[trace])
            and (cmdl_args.pop_model_to_apply == 'talp' or comparison_info)
        )

        # Control OutMPI values no availables
        if math.isnan(float(raw_data['outsidempi_avg'][trace])) or math.isnan(float(raw_data['outsidempi_max'][trace])):
            outmpi_measures = False
        else:
            outmpi_measures = True

        # Host/Device metrics: MPI+GPU with outside-MPI measures, or GPU
        # without MPI.
        host_device_measures = (
            (outmpi_measures and is_mpi_gpu)
            or is_host_gpu
        )

        # Flushing measurements
        try:  # except NaN
            if trace_mode[trace][0:len("Burst")] != 'Burst':
                other_metrics['flushing'][trace] = float(raw_data['flushing_tot'][trace]) \
                                                     / (raw_data['runtime'][trace] * total_procs) * 100.0
            else:
                other_metrics['flushing'][trace] = 0.0
        except:
            other_metrics['flushing'][trace] = 0.0

        # --------------------------------------------------
        # File I/O metrics
        # --------------------------------------------------

        try:
            runtime = float(raw_data['runtime'][trace])

            # File I/O is performed on the Host. For hybrid executions,
            # accelerator execution contexts must therefore not contribute
            # to the aggregate execution capacity used by the I/O metrics.
            host_parallel_units = int(
                raw_data['count_host_threads'][trace]
            )

            if host_parallel_units <= 0:
                host_parallel_units = int(total_procs)

            posix_io_tot = float(
                raw_data['io_tot'][trace]
            )

            mpi_io_tot = float(
                raw_data['mpiio_tot'][trace]
            )

            has_posix_io = posix_io_tot > 0.0
            has_mpi_io = mpi_io_tot > 0.0

        except (TypeError, ValueError):
            runtime = 0.0
            host_parallel_units = 0
            posix_io_tot = 0.0
            mpi_io_tot = 0.0

            has_posix_io = False
            has_mpi_io = False

        # --------------------------------------------------
        # Raw I/O activity percentages
        #
        # Internal quantities used for diagnostics and warning
        # thresholds. They are not public I/O metrics.
        # --------------------------------------------------

        if (
            runtime > 0.0
            and host_parallel_units > 0
            and trace_mode[trace][:5] != 'Burst'
        ):

            other_metrics['io_mpiio'][trace] = (
                mpi_io_tot
                / (runtime * host_parallel_units)
                * 100.0
            )

            other_metrics['io_posix'][trace] = (
                posix_io_tot
                / (runtime * host_parallel_units)
                * 100.0
            )

        else:
            other_metrics['io_mpiio'][trace] = 0.0
            other_metrics['io_posix'][trace] = 0.0

        # Data Access and File Management Efficiency and the I/O
        # diagnostics are computed by iometrics.add_io_metrics.
        other_metrics['io_units'][trace] = host_parallel_units

        # --------------------------------------------------
        # Overall I/O Efficiency
        #
        # Tracer flushing is intentionally excluded because it is
        # instrumentation overhead rather than application File I/O.
        # --------------------------------------------------

        if has_posix_io or has_mpi_io:

            try:
                # Useful time of the Host units only: they perform the
                # File I/O, the GPU streams do not.
                useful_tot = io_useful_time(raw_data, trace)

                io_total = (
                    posix_io_tot
                    + mpi_io_tot
                )

                denominator = (
                    useful_tot
                    + io_total
                )

                if denominator > 0.0:
                    other_metrics['io_eff'][trace] = (
                        useful_tot
                        / denominator
                        * 100.0
                    )

                else:
                    other_metrics[
                        'io_eff'
                    ][trace] = 'Non-Avail'

            except (
                TypeError,
                ValueError,
                ZeroDivisionError,
            ):
                other_metrics['io_eff'][trace] = 'NaN'

        else:
            other_metrics['io_eff'][trace] = 'Non-Avail'

        # Basic efficiency factors. In GPU traces (MPI+GPU, GPU without MPI,
        # nsys2prv) the units are the Host threads and the physical devices,
        # not the streams.
        useful_avg = raw_data['useful_avg'][trace]
        useful_max = raw_data['useful_max'][trace]

        # The raw values of GPU traces are already flattened per device
        # (rawdata.set_gpu_flattened_useful); without the Host or Device
        # measures they are Non-Avail, never the per-stream values.
        if _is_gpu_trace_mode(trace_mode[trace]):
            useful_per_device = gpu_useful_per_device(raw_data, trace)

            if useful_per_device is not None:
                useful_avg, useful_max = useful_per_device
            else:
                useful_avg = useful_max = 'Non-Avail'

        try:  # except NaN
            #if other_metrics['io_posix'][trace] > 0.0 or other_metrics['flushing'][trace] > 5.0:
            #    mod_factors['load_balance'][trace] = float(raw_data['useful_plus_io_avg'][trace]) \
            #                                         / float(raw_data['useful_plus_io_max'][trace]) * 100.0
            #else:
            if _any_non_avail(useful_avg, useful_max):
                mod_factors['load_balance'][trace] = 'Non-Avail'
            else:
                mod_factors['load_balance'][trace] = float(useful_avg) / float(useful_max) * 100.0
        except:
            mod_factors['load_balance'][trace] = 'NaN'

        try:  # except NaN
            #if other_metrics['io_posix'][trace] > 0.0 or other_metrics['flushing'][trace] > 5.0:
            #    mod_factors['comm_eff'][trace] = float(raw_data['useful_plus_io_max'][trace] \
            #                                     / raw_data['runtime'][trace] * 100.0)
            #else:
            if _any_non_avail(useful_max):
                mod_factors['comm_eff'][trace] = 'Non-Avail'
            else:
                mod_factors['comm_eff'][trace] = float(useful_max / raw_data['runtime'][trace] * 100.0)
        except:
            mod_factors['comm_eff'][trace] = 'NaN'

        try:  # except NaN
            if _any_non_avail(mod_factors['load_balance'][trace],
                              mod_factors['comm_eff'][trace]):
                mod_factors['parallel_eff'][trace] = 'Non-Avail'
            elif trace_mode[trace][0:len("Burst")] != 'Burst':
                #if other_metrics['io_posix'][trace] > 0.0 or other_metrics['flushing'][trace] > 5.0:
                #    mod_factors['parallel_eff'][trace] = float(raw_data['useful_plus_io_avg'][trace]) \
                #                                     / float(raw_data['runtime'][trace]) * 100.0
                #else:
                mod_factors['parallel_eff'][trace] = float(mod_factors['load_balance'][trace]) \
                                                     * float(mod_factors['comm_eff'][trace]) / 100.0
            elif trace_mode[trace] == 'Burst+MPI':
                mod_factors['parallel_eff'][trace] = float(raw_data['burst_useful_avg'][trace]) \
                                                     / float(raw_data['runtime'][trace]) * 100.0
        except:
            mod_factors['parallel_eff'][trace] = 'NaN'

        try:  # except NaN
            if len(trace_list) > 1:
                if trace_mode[trace][0:len("Burst")] == 'Burst':
                    if trace_mode[trace_list[0]][0:len("Burst")] == 'Burst':
                        if scaling == 'strong':
                            mod_factors['comp_scale'][trace] = raw_data['burst_useful_tot'][trace_list[0]] \
                                                   / raw_data['burst_useful_tot'][trace] * 100.0
                        else:
                            mod_factors['comp_scale'][trace] = raw_data['burst_useful_tot'][trace_list[0]] \
                                                   / raw_data['burst_useful_tot'][trace] \
                                                   * work_ratio * 100.0
                    else:
                        mod_factors['comp_scale'][trace] = 100.0
                elif host_device_measures and 'Non-Avail' in (
                        raw_data['useful_host'][trace],
                        raw_data['useful_host'][trace_list[0]]):
                    # nsys2prv traces: no state records to measure host
                    # useful, so no host (or application) scalability.
                    host_factors['host_comp_scale'][trace] = 'Non-Avail'
                    mod_factors['comp_scale'][trace] = 'Non-Avail'
                elif host_device_measures:
                    # --------------------------------------------------
                    # Host Computation Scalability
                    # Execution Domains / TALP Host metric
                    # --------------------------------------------------

                    reference = trace_list[0]

                    if scaling_info.mode('host') == 'strong':
                        host_factors['host_comp_scale'][trace] = (
                            float(raw_data['useful_host'][reference])
                            / float(raw_data['useful_host'][trace])
                            * 100.0
                        )
                    else:
                        host_units_ref = int(
                            raw_data['count_host_threads'][reference]
                        )

                        host_units = int(
                            raw_data['count_host_threads'][trace]
                        )

                        host_ratio = (
                            float(host_units)
                            / float(host_units_ref)
                        )

                        host_factors['host_comp_scale'][trace] = (
                            float(raw_data['useful_host'][reference])
                            / float(raw_data['useful_host'][trace])
                            * scaling_info.work_ratio(
                                trace, host_ratio, domain='host')
                            * 100.0
                        )

                    # --------------------------------------------------
                    # Application Computation Scalability
                    # Classic MPI+GPU model:
                    # application useful = host useful + device useful
                    # --------------------------------------------------

                    useful_app_ref = (
                        float(raw_data['useful_host'][reference])
                        + float(raw_data['useful_device'][reference])
                    )

                    useful_app = (
                        float(raw_data['useful_host'][trace])
                        + float(raw_data['useful_device'][trace])
                    )

                    if scaling_info.domain_modes or scaling == 'workload':
                        # Workload given: ideal useful time = the useful
                        # time of each domain in the reference, scaled by
                        # the ratio of the domain (its workload, or its
                        # detected or forced scaling).
                        host_ratio = (
                            float(raw_data['count_host_threads'][trace])
                            / float(raw_data['count_host_threads'][reference])
                        )
                        device_ratio = (
                            float(raw_data['count_devices'][trace])
                            / float(raw_data['count_devices'][reference])
                        )
                        mod_factors['comp_scale'][trace] = (
                            (
                                float(raw_data['useful_host'][reference])
                                * scaling_info.work_ratio(
                                    trace, host_ratio, domain='host')
                                + float(raw_data['useful_device'][reference])
                                * scaling_info.work_ratio(
                                    trace, device_ratio, domain='device')
                            )
                            / useful_app
                            * 100.0
                        )
                    elif scaling == 'strong':
                        mod_factors['comp_scale'][trace] = (
                            useful_app_ref
                            / useful_app
                            * 100.0
                        )
                    else:
                        app_units_ref = (
                            int(raw_data['count_host_threads'][reference])
                            + int(raw_data['count_devices'][reference])
                        )

                        app_units = (
                            int(raw_data['count_host_threads'][trace])
                            + int(raw_data['count_devices'][trace])
                        )

                        app_ratio = (
                            float(app_units)
                            / float(app_units_ref)
                        )

                        mod_factors['comp_scale'][trace] = (
                            useful_app_ref
                            / useful_app
                            * scaling_info.work_ratio(trace, app_ratio)
                            * 100.0
                        )

                    if cmdl_args.debug:
                        print(
                            '==DEBUG== Computation scalability MPI+GPU: '
                            'host_useful={:.2f}, '
                            'device_useful={:.2f}, '
                            'app_useful={:.2f}, '
                            'host_comp_scale={:.2f}, '
                            'app_comp_scale={:.2f}'.format(
                                float(raw_data['useful_host'][trace]),
                                float(raw_data['useful_device'][trace]),
                                useful_app,
                                float(host_factors['host_comp_scale'][trace]),
                                float(mod_factors['comp_scale'][trace]),
                            )
                        )
                elif _any_non_avail(raw_data['useful_tot'][trace_list[0]],
                                    raw_data['useful_tot'][trace]):
                    # GPU traces without the Host or Device measures.
                    mod_factors['comp_scale'][trace] = 'Non-Avail'
                else:
                    if scaling == 'strong':
                        mod_factors['comp_scale'][trace] = float(raw_data['useful_tot'][trace_list[0]]) \
                                                   / float(raw_data['useful_tot'][trace]) * 100.0
                    else:
                        mod_factors['comp_scale'][trace] = float(raw_data['useful_tot'][trace_list[0]]) \
                                                   / float(raw_data['useful_tot'][trace]) * work_ratio * 100.0
            else:
                mod_factors['comp_scale'][trace] = 'Non-Avail'
                host_factors['host_comp_scale'][trace] = 'Non-Avail'

        except:
            mod_factors['comp_scale'][trace] = 'NaN'
            host_factors['host_comp_scale'][trace] = 'NaN'

        # Experimental Computation Scalability including serial I/O
        try:
            if not ENABLE_IO_AWARE_METRICS:
                mod_factors_scale_plus_io['comp_scale'][trace] = 'Non-Avail'

            elif len(trace_list) > 1:
                if other_metrics['io_posix'][trace] > 0.0 or other_metrics['flushing'][trace] > 0.0:
                    io_serial_0 = float(raw_data['io_tot'][trace_list[0]] + raw_data['flushing_tot'][trace_list[0]])
                    io_serial_n = float(raw_data['io_tot'][trace] + raw_data['flushing_tot'][trace])
                    if scaling == 'strong':
                        mod_factors_scale_plus_io['comp_scale'][trace] = float((raw_data['useful_tot'][trace_list[0]]
                                                                      + io_serial_0) / (raw_data['useful_tot'][trace]
                                                                                        + io_serial_n) * 100.0)
                    else:
                        mod_factors_scale_plus_io['comp_scale'][trace] = (float(raw_data['useful_tot'][trace_list[0]])
                                                                          + io_serial_0) \
                                                                     / (float(raw_data['useful_tot'][trace])
                                                                        + io_serial_n) * work_ratio * 100.0
                else:
                    mod_factors_scale_plus_io['comp_scale'][trace] = float(mod_factors['comp_scale'][trace])
            else:
                mod_factors_scale_plus_io['comp_scale'][trace] = 'Non-Avail'
        except:
            mod_factors_scale_plus_io['comp_scale'][trace] = 'NaN'


        try:  # except NaN
            if _any_non_avail(mod_factors['parallel_eff'][trace]) or (
                    len(trace_list) > 1
                    and _any_non_avail(mod_factors['comp_scale'][trace])):
                mod_factors['global_eff'][trace] = 'Non-Avail'
            elif len(trace_list) > 1:
                mod_factors['global_eff'][trace] = float(mod_factors['parallel_eff'][trace]) \
                                                   * float(mod_factors['comp_scale'][trace]) / 100.0
            else:
                mod_factors['global_eff'][trace] = float(mod_factors['parallel_eff'][trace]) * 100.0 / 100.0
        except:
            mod_factors['global_eff'][trace] = 'NaN'

        # Hybrid metrics calculation
            # ------->  MPI metrics
        try:  # except NaN
            if not outmpi_measures:
                hybrid_factors['mpi_load_balance'][trace] = 'Non-Avail'
            elif is_mpi_hybrid_mode(trace_mode[trace]):
                hybrid_factors['mpi_load_balance'][trace] = float(raw_data['outsidempi_avg'][trace]) \
                                                        / float(raw_data['outsidempi_max'][trace]) * 100.0
            else:
                hybrid_factors['mpi_load_balance'][trace] = 'N/A'
        except:
                hybrid_factors['mpi_load_balance'][trace] = 'NaN'

        try:  # except NaN
            if not outmpi_measures:
                hybrid_factors['mpi_comm_eff'][trace] = 'Non-Avail'
            elif is_mpi_hybrid_mode(trace_mode[trace]):
                hybrid_factors['mpi_comm_eff'][trace] = float(raw_data['outsidempi_max'][trace]) \
                                                    / float(raw_data['runtime'][trace]) * 100.0
            else:
                hybrid_factors['mpi_comm_eff'][trace] = 'N/A'
        except:
            hybrid_factors['mpi_comm_eff'][trace] = 'NaN'

        # ------------> BEGIN MPI communication sub-metrics
        try:  # except NaN
            if (not outmpi_measures) or no_simulation:
                hybrid_factors['serial_eff'][trace] = 'Non-Avail'
                if trace_mode[trace] == "Detailed+MPI":
                    mod_factors['serial_eff'][trace] = 'Non-Avail'
                elif is_host_gpu:
                    # GPU without MPI: no MPI communication to simulate.
                    mod_factors['serial_eff'][trace] = 'N/A'
            elif trace_mode[trace] == "Detailed+MPI+OpenMP" and cmdl_args.hyb_mpiomp:
                mod_factors['serial_eff'][trace] = float(raw_data['hybrid_useful_dim'][trace]) \
                                                   / float(raw_data['hybrid_runtime_dim'][trace]) * 100.0
                hybrid_factors['serial_eff'][trace] = float(raw_data['outsidempi_dim'][trace]) \
                / float(raw_data['runtime_dim'][trace]) * 100.0           
            elif trace_mode[trace] == "Detailed+MPI+OpenMP" \
                        or is_mpi_cuda_mode(trace_mode[trace]):
                hybrid_factors['serial_eff'][trace] = float(raw_data['outsidempi_dim'][trace]) \
                                               / float(raw_data['runtime_dim'][trace]) * 100.0
                mod_factors['serial_eff'][trace] = 'N/A'
            elif trace_mode[trace] == "Detailed+MPI":
                mod_factors['serial_eff'][trace] = float(raw_data['useful_dim'][trace]) \
                                                   / float(raw_data['runtime_dim'][trace]) * 100.0
                hybrid_factors['serial_eff'][trace] = 'N/A'
                # Same check as the classic MPI metrics (simplemetrics.py).
                if round(mod_factors['serial_eff'][trace]) > 100:
                    mod_factors['serial_eff'][trace] = 'Warning!'
            elif is_mpi_hybrid_mode(trace_mode[trace]):
                mod_factors['serial_eff'][trace] = 'N/A'
                hybrid_factors['serial_eff'][trace] = 'Non-Avail'
            else:
                mod_factors['serial_eff'][trace] = 'Non-Avail'
                hybrid_factors['serial_eff'][trace] = 'N/A'

            if round(hybrid_factors['serial_eff'][trace]) > 100:
                hybrid_factors['serial_eff'][trace] = 'Warning!'
        except:    
            if trace_mode[trace] == 'Detailed+MPI' or trace_mode[trace] == 'Detailed+MPI+OpenMP' \
                    or is_mpi_cuda_mode(trace_mode[trace]):
                if hybrid_factors['serial_eff'][trace] != 'Non-Avail' and hybrid_factors['serial_eff'][trace] != 'N/A':
                    hybrid_factors['serial_eff'][trace] = 'NaN'

        try:  # except NaN
            if (not outmpi_measures) or no_simulation:
                hybrid_factors['transfer_eff'][trace] = 'Non-Avail'
                if trace_mode[trace] == "Detailed+MPI":
                    mod_factors['transfer_eff'][trace] = 'Non-Avail'
                elif is_host_gpu:
                    mod_factors['transfer_eff'][trace] = 'N/A'
            elif hybrid_factors['serial_eff'][trace] == 'Warning!':
                hybrid_factors['transfer_eff'][trace] = 'Warning!'            
            else:
                if trace_mode[trace] == "Detailed+MPI+OpenMP" and cmdl_args.hyb_mpiomp:
                    mod_factors['transfer_eff'][trace] = float(mod_factors['comm_eff'][trace]) \
                    / float(mod_factors['serial_eff'][trace]) * 100.0
                    hybrid_factors['transfer_eff'][trace] = float(hybrid_factors['mpi_comm_eff'][trace]) \
                    / float(hybrid_factors['serial_eff'][trace]) * 100.0                   
                elif trace_mode[trace] == "Detailed+MPI+OpenMP" \
                        or is_mpi_cuda_mode(trace_mode[trace]):
                    hybrid_factors['transfer_eff'][trace] = float(hybrid_factors['mpi_comm_eff'][trace]) \
                                                        / float(hybrid_factors['serial_eff'][trace]) * 100.0
                    mod_factors['transfer_eff'][trace] = 'N/A'
                elif trace_mode[trace] == "Detailed+MPI":
                    # Same computation as the classic MPI metrics (simplemetrics.py).
                    if mod_factors['serial_eff'][trace] != 'Warning!':
                        mod_factors['transfer_eff'][trace] = float(mod_factors['comm_eff'][trace]) \
                                                             / float(mod_factors['serial_eff'][trace]) * 100.0
                    else:
                        mod_factors['transfer_eff'][trace] = float(raw_data['runtime_dim'][trace]) \
                                                             / float(raw_data['runtime'][trace]) * 100.0
                    if round(mod_factors['transfer_eff'][trace]) > 100:
                        mod_factors['transfer_eff'][trace] = 'Warning!'
                    hybrid_factors['transfer_eff'][trace] = 'N/A'
                elif is_mpi_hybrid_mode(trace_mode[trace]):
                    hybrid_factors['transfer_eff'][trace] = 'Non-Avail'
                    mod_factors['transfer_eff'][trace] = 'N/A'
                else:
                    hybrid_factors['transfer_eff'][trace] = 'N/A'
                    mod_factors['transfer_eff'][trace] = 'Non-Avail'

                if not hybrid_factors['transfer_eff'][trace] == 'Non-Avail':
                    if round(hybrid_factors['transfer_eff'][trace]) > 100:
                        hybrid_factors['transfer_eff'][trace] = 'Warning!'
            
        except:
            if trace_mode[trace] == 'Detailed+MPI' or trace_mode[trace] == 'Detailed+MPI+OpenMP' \
                    or is_mpi_cuda_mode(trace_mode[trace]):
                if hybrid_factors['transfer_eff'][trace] != 'N/A' and hybrid_factors['transfer_eff'][trace] != 'Non-Avail':
                    hybrid_factors['transfer_eff'][trace] = 'NaN'

        # submetrics communication openmp part in hybrid codes
        try:  # except NaN
            if (not outmpi_measures) or no_simulation:
                hyb_comm_omp_factors['omp_transfer_eff'][trace] = 'Non-Avail'
                hyb_comm_omp_factors['omp_serial_eff'][trace] = 'Non-Avail'
            elif trace_mode[trace] == "Detailed+MPI+OpenMP" and cmdl_args.hyb_mpiomp:
                hyb_comm_omp_factors['omp_serial_eff'][trace] = mod_factors['serial_eff'][trace]/hybrid_factors['serial_eff'][trace] * 100.0
                hyb_comm_omp_factors['omp_transfer_eff'][trace] = mod_factors['transfer_eff'][trace]/hybrid_factors['transfer_eff'][trace] * 100.0
            else:
                hyb_comm_omp_factors['omp_transfer_eff'][trace] = 'Non-Avail'
                hyb_comm_omp_factors['omp_serial_eff'][trace] = 'Non-Avail'            
        except:
            hyb_comm_omp_factors['omp_transfer_eff'][trace] = 'NaN'
            hyb_comm_omp_factors['omp_serial_eff'][trace] = 'NaN' 


        # --------------> END MPI communication sub-metrics
        try:  # except NaN
            if not outmpi_measures:
                hybrid_factors['mpi_parallel_eff'][trace] = 'Non-Avail'
            elif is_mpi_hybrid_mode(trace_mode[trace]):
                if raw_data['outsidempi_tot'][trace] == raw_data['outsidempi_tot_diff'][trace]:
                    hybrid_factors['mpi_parallel_eff'][trace] = float(raw_data['outsidempi_tot'][trace] /
                                                                  (raw_data['runtime'][trace]
                                                                   * list_mpi_procs_count[trace]) * 100.0)
                else:
                    hybrid_factors['mpi_parallel_eff'][trace] = float(raw_data['outsidempi_tot_diff'][trace]
                                                                  / (raw_data['runtime'][trace]
                                                                     * trace_processes[trace]) * 100.0)
            else:
                hybrid_factors['mpi_parallel_eff'][trace] = 'N/A'
        except:
            hybrid_factors['mpi_parallel_eff'][trace] = 'NaN'

        # ------->  Metrics for the second parallel paradigm
        try:  # except NaN
            if not outmpi_measures:
                hybrid_factors['omp_comm_eff'][trace] = 'Non-Avail'
            elif is_mpi_hybrid_mode(trace_mode[trace]):
                hybrid_factors['omp_comm_eff'][trace] = float(mod_factors['comm_eff'][trace]) \
                                                        / float(hybrid_factors['mpi_comm_eff'][trace]) * 100.0
            else:
                hybrid_factors['omp_comm_eff'][trace] = 'N/A'
        except:
            hybrid_factors['omp_comm_eff'][trace] = 'NaN'

        try:  # except NaN
            if not outmpi_measures:
                hybrid_factors['omp_load_balance'][trace] = 'Non-Avail'
            elif is_mpi_hybrid_mode(trace_mode[trace]):
                hybrid_factors['omp_load_balance'][trace] = float(mod_factors['load_balance'][trace]) \
                                                            / float(hybrid_factors['mpi_load_balance'][trace]) * 100.0
            else:
                hybrid_factors['omp_load_balance'][trace] = 'N/A'
        except:
            hybrid_factors['omp_load_balance'][trace] = 'NaN'

        try:  # except NaN
            if not outmpi_measures:
                hybrid_factors['omp_parallel_eff'][trace] = 'Non-Avail'
            elif is_mpi_hybrid_mode(trace_mode[trace]):
                hybrid_factors['omp_parallel_eff'][trace] = float(mod_factors['parallel_eff'][trace]) \
                                                            / float(hybrid_factors['mpi_parallel_eff'][trace]) * 100.0
            else:
                hybrid_factors['omp_parallel_eff'][trace] = 'N/A'
        except:
            hybrid_factors['omp_parallel_eff'][trace] = 'NaN'


        # -------> Isolated OpenMP metrics, TALP-style timing model
        try:
            if trace_mode[trace] == 'Detailed+MPI+OpenMP':
                t_no_omp = float(raw_data['time_no_omp'][trace])
                t_serial = float(raw_data['time_omp_serial'][trace])
                t_imbal = float(raw_data['time_omp_imbalance'][trace])
                t_sched = float(raw_data['time_omp_schedule'][trace])

                t_after_serial = t_no_omp + t_serial
                t_after_lb = t_after_serial + t_imbal
                t_total = t_after_lb + t_sched

                if t_total > 0.0:
                    omp_talp_factors['omp_talp_parallel_eff'][trace] = (
                        t_no_omp / t_total * 100.0
                    )
                else:
                    omp_talp_factors['omp_talp_parallel_eff'][trace] = 'NaN'

                if t_after_serial > 0.0:
                    omp_talp_factors['omp_talp_serial_eff'][trace] = (
                        t_no_omp / t_after_serial * 100.0
                    )
                else:
                    omp_talp_factors['omp_talp_serial_eff'][trace] = 'NaN'

                if t_after_lb > 0.0:
                    omp_talp_factors['omp_talp_load_balance'][trace] = (
                        t_after_serial / t_after_lb * 100.0
                    )
                else:
                    omp_talp_factors['omp_talp_load_balance'][trace] = 'NaN'

                if t_total > 0.0:
                    omp_talp_factors['omp_talp_scheduling_eff'][trace] = (
                        t_after_lb / t_total * 100.0
                    )
                else:
                    omp_talp_factors['omp_talp_scheduling_eff'][trace] = 'NaN'
            else:
                omp_talp_factors['omp_talp_parallel_eff'][trace] = 'Non-Avail'
                omp_talp_factors['omp_talp_serial_eff'][trace] = 'Non-Avail'
                omp_talp_factors['omp_talp_load_balance'][trace] = 'Non-Avail'
                omp_talp_factors['omp_talp_scheduling_eff'][trace] = 'Non-Avail'
        except:
            omp_talp_factors['omp_talp_parallel_eff'][trace] = 'NaN'
            omp_talp_factors['omp_talp_serial_eff'][trace] = 'NaN'
            omp_talp_factors['omp_talp_load_balance'][trace] = 'NaN'
            omp_talp_factors['omp_talp_scheduling_eff'][trace] = 'NaN'

  # ------->  HOST metrics
        try:  # except NaN
            if outmpi_measures and is_mpi_gpu:
                host_factors['mpi_parallel_eff'][trace] = hybrid_factors['mpi_parallel_eff'][trace]
                host_factors['mpi_comm_eff'][trace] = hybrid_factors['mpi_comm_eff'][trace]
                host_factors['mpi_load_balance'][trace] = hybrid_factors['mpi_load_balance'][trace]
            elif is_host_gpu:
                host_factors['mpi_parallel_eff'][trace] = 'N/A'
                host_factors['mpi_comm_eff'][trace] = 'N/A'
                host_factors['mpi_load_balance'][trace] = 'N/A'
            else:
                host_factors['mpi_parallel_eff'][trace] = 'Non-Avail'
                host_factors['mpi_comm_eff'][trace] = 'Non-Avail'
                host_factors['mpi_load_balance'][trace] = 'Non-Avail'
        except:
            host_factors['mpi_parallel_eff'][trace] = 'NaN'
            host_factors['mpi_comm_eff'][trace] = 'NaN'
            host_factors['mpi_load_balance'][trace] = 'NaN'

    # ------------> BEGIN MPI communication sub-metrics HOST
        #### HOST Serialization
        try:
            if is_host_gpu:
                host_factors['serial_eff'][trace] = 'N/A'

            elif not outmpi_measures or no_simulation:
                host_factors['serial_eff'][trace] = 'Non-Avail'

            elif is_mpi_cuda_mode(trace_mode[trace]):
                host_factors['serial_eff'][trace] = \
                    hybrid_factors['serial_eff'][trace]

            else:
                host_factors['serial_eff'][trace] = 'Non-Avail'

        except:
            host_factors['serial_eff'][trace] = 'NaN'

        #### HOST Transfer
        try:
            if is_host_gpu:
                host_factors['transfer_eff'][trace] = 'N/A'

            elif not outmpi_measures or no_simulation:
                host_factors['transfer_eff'][trace] = 'Non-Avail'

            elif is_mpi_cuda_mode(trace_mode[trace]):
                host_factors['transfer_eff'][trace] = \
                    hybrid_factors['transfer_eff'][trace]

            else:
                host_factors['transfer_eff'][trace] = 'Non-Avail'

        except:
            host_factors['transfer_eff'][trace] = 'NaN'

    # --------------> END MPI communication sub-metrics HOST
        
        ### Offloading (POP): sum U / sum (U + W), W the Host time in GPU
        ### calls. Host Other Time: sum (U + W) / Host time outside MPI (the
        ### whole Host time without MPI), the loss of the Host time that is
        ### neither useful nor in GPU calls (I/O, no Running state). Host
        ### Parallel Efficiency = MPI Parallel Efficiency x Host Other Time x
        ### Offloading (without MPI: Host Other Time x Offloading).
        useful = base = gpu_calls = None
        try:
            if raw_data['useful_host'][trace] not in ('Non-Avail', 'NaN', 'N/A'):
                useful = float(raw_data['useful_host'][trace])
            if is_host_gpu:
                base = (float(raw_data['runtime'][trace])
                        * int(raw_data['count_host_threads'][trace]))
            elif is_mpi_gpu and outmpi_measures:
                base = float(raw_data['outsidempi_tot'][trace])
            calls = raw_data.get('host_gpu_calls', {}).get(trace)
            if calls not in (None, 'Non-Avail', 'NaN', 'N/A'):
                gpu_calls = float(calls)
        except (KeyError, TypeError, ValueError):
            useful = None
        try:  # except NaN
            if not (is_host_gpu or is_mpi_gpu):
                for key in ('dev_offload_eff', 'host_other_eff'):
                    host_factors[key][trace] = 'N/A'
            elif useful is None or gpu_calls is None or not base:
                # nsys2prv traces (no state records for the useful time) or
                # no GPU calls of the Host in the trace.
                for key in ('dev_offload_eff', 'host_other_eff'):
                    host_factors[key][trace] = 'Non-Avail'
            else:
                (host_factors['dev_offload_eff'][trace],
                 host_factors['host_other_eff'][trace]) = \
                    offloading_factors(useful, gpu_calls, base)
        except:
            host_factors['dev_offload_eff'][trace] = 'NaN'
            host_factors['host_other_eff'][trace] = 'NaN'

        ### Host Parallel Efficiency: sum U / Host time (outside MPI x MPI
        ### Parallel Efficiency), the product of its children.
        try:  # except NaN
            if useful is None or not base:
                host_factors['host_parallel_eff'][trace] = (
                    'N/A' if not (is_host_gpu or is_mpi_gpu) else 'Non-Avail')
            elif is_host_gpu:
                # Serial host: no host parallel-runtime level.
                host_factors['host_parallel_eff'][trace] = 100.0 * useful / base
            else:
                host_factors['host_parallel_eff'][trace] = (
                    host_factors['mpi_parallel_eff'][trace] / 100.0) \
                    * (100.0 * useful / base)
        except:
            host_factors['host_parallel_eff'][trace] = 'NaN'

    # ------->  Devices metrics
        try:  # except NaN
            if not outmpi_measures and not is_host_gpu:
                device_factors['dev_parallel_eff'][trace] = 'Non-Avail'
                device_factors['dev_load_balance'][trace] = 'Non-Avail'
                device_factors['dev_comm_eff'][trace] = 'Non-Avail'
                device_factors['dev_orches_eff'][trace] = 'Non-Avail'
                host_factors['dev_offload_eff'][trace] = 'Non-Avail'
                host_factors['host_other_eff'][trace] = 'Non-Avail'
            elif ((is_mpi_gpu or is_host_gpu)
                  and not _device_activity_recorded(raw_data, trace)):
                # No kernel time recorded: device activity not traced.
                for key in ('dev_parallel_eff', 'dev_load_balance',
                            'dev_comm_eff', 'dev_orches_eff'):
                    device_factors[key][trace] = 'Non-Avail'
            elif is_mpi_gpu or is_host_gpu:
                device_factors['dev_parallel_eff'][trace] = 100 * (float(raw_data['useful_device'][trace])\
                /(int(raw_data['count_devices'][trace])*float(raw_data['runtime'][trace])))

                device_factors['dev_load_balance'][trace] = 100 * ( (float(raw_data['useful_device'][trace])/int(raw_data['count_devices'][trace]))\
                /float(raw_data['useful_device_max'][trace]) )

                device_factors['dev_comm_eff'][trace] = 100 * ( float(raw_data['useful_device_max'][trace])\
                /float(raw_data['useful_memtransf_device_max'][trace]) )
                
                device_factors['dev_orches_eff'][trace] = 100 * ( float(raw_data['useful_memtransf_device_max'][trace]) \
                / float(raw_data['runtime'][trace]) )
            else:
                device_factors['dev_parallel_eff'][trace] = 'N/A'
                device_factors['dev_load_balance'][trace] = 'N/A'
                device_factors['dev_comm_eff'][trace] = 'N/A'
                device_factors['dev_orches_eff'][trace] = 'N/A'   
        except:
            if (raw_data['count_devices'][trace] <= 0 and raw_data['runtime'][trace] <= 0.0):
                device_factors['dev_parallel_eff'][trace] = 'NaN'
            if (raw_data['count_devices'][trace] <= 0):
                device_factors['dev_load_balance'][trace] = 'NaN'
            if (raw_data['useful_memtransf_device_max'][trace]<= 0.0):
                device_factors['dev_comm_eff'][trace] = 'NaN'
            if (raw_data['runtime'][trace] <= 0.0):
                device_factors['dev_orches_eff'][trace] = 'NaN'           
        
        # Device Computation Scalability
        try:
            if host_device_measures and (len(trace_list) > 1) and not (
                    _device_activity_recorded(raw_data, trace_list[0])
                    and _device_activity_recorded(raw_data, trace)):
                device_factors['dev_comp_scale'][trace] = 'Non-Avail'

            elif host_device_measures and (len(trace_list) > 1):

                reference = trace_list[0]

                if scaling_info.mode('device') == 'strong':
                    device_factors['dev_comp_scale'][trace] = (
                        float(raw_data['useful_device'][reference])
                        / float(raw_data['useful_device'][trace])
                        * 100.0
                    )

                else:
                    devices_ref = int(
                        raw_data['count_devices'][reference]
                    )

                    devices = int(
                        raw_data['count_devices'][trace]
                    )

                    device_ratio = (
                        float(devices)
                        / float(devices_ref)
                    )

                    device_factors['dev_comp_scale'][trace] = (
                        float(raw_data['useful_device'][reference])
                        / float(raw_data['useful_device'][trace])
                        * scaling_info.work_ratio(
                            trace, device_ratio, domain='device')
                        * 100.0
                    )

            else:
                device_factors['dev_comp_scale'][trace] = 'Non-Avail'

        except (TypeError, ValueError, ZeroDivisionError):
            device_factors['dev_comp_scale'][trace] = 'NaN'


        # Device Global Efficiency
        try:
            if host_device_measures and _any_non_avail(
                    device_factors['dev_parallel_eff'][trace],
                    device_factors['dev_comp_scale'][trace]
                    if len(trace_list) > 1 else None):
                device_factors['dev_global_eff'][trace] = 'Non-Avail'

            elif host_device_measures:

                if len(trace_list) > 1:
                    device_factors['dev_global_eff'][trace] = (
                        device_factors['dev_parallel_eff'][trace]
                        / 100.0
                    ) * (
                        device_factors['dev_comp_scale'][trace]
                        / 100.0
                    ) * 100.0

                else:
                    device_factors['dev_global_eff'][trace] = (
                        device_factors['dev_parallel_eff'][trace]
                    )

            else:
                device_factors['dev_global_eff'][trace] = 'Non-Avail'

        except (TypeError, ValueError, ZeroDivisionError):
            device_factors['dev_global_eff'][trace] = 'NaN'

        # With a user-defined workload: the traditional Device Computation
        # Scalability and Device Global Efficiency (ratio 1), for the
        # second Device table of the report.
        if (host_device_measures and len(trace_list) > 1
                and scaling_info.mode('device') == 'workload'):
            traditional_device_factors(
                device_factors, raw_data, trace_list, trace)

    # ------->  Global Hybrid Metric
        try:  # except NaN
            if not outmpi_measures:
                hybrid_factors['hybrid_eff'][trace] = 'Non-Avail'

            elif is_mpi_hybrid_mode(trace_mode[trace]):
                hybrid_factors['hybrid_eff'][trace] = float(hybrid_factors['mpi_parallel_eff'][trace]) \
                                            * float(hybrid_factors['omp_parallel_eff'][trace]) / 100.0
            else:
                hybrid_factors['hybrid_eff'][trace] = 'N/A'
        except:
            hybrid_factors['hybrid_eff'][trace] = 'NaN'

    # Basic scalability factors - Computational
        # IPC   
        if (raw_data['useful_ins'][trace] == 'Non-Avail'
            or raw_data['useful_cyc'][trace] == 'Non-Avail'):
            other_metrics['ipc'][trace] = 'Non-Avail'
        else:
            try:
                if float(raw_data['useful_cyc'][trace]) > 0.0:
                    other_metrics['ipc'][trace] = (
                        float(raw_data['useful_ins'][trace])
                        / float(raw_data['useful_cyc'][trace])
                    )
                else:
                    other_metrics['ipc'][trace] = 'Non-Avail'
            except (TypeError, ValueError):
                other_metrics['ipc'][trace] = 'NaN'

        # IPC Scalability
        if len(trace_list) > 1:
            if (
                other_metrics['ipc'][trace] == 'Non-Avail'
                or other_metrics['ipc'][trace_list[0]] == 'Non-Avail'
            ):
                mod_factors['ipc_scale'][trace] = 'Non-Avail'

                if host_device_measures:
                    host_factors['host_ipc_scale'][trace] = 'Non-Avail'

            elif trace_mode[trace][:5] != 'Burst' and trace_mode[trace] != 'Sampling':
                try:
                    mod_factors['ipc_scale'][trace] = (
                        float(other_metrics['ipc'][trace])
                        / float(other_metrics['ipc'][trace_list[0]])
                        * 100.0
                    )

                    if host_device_measures:
                        host_factors['host_ipc_scale'][trace] = \
                            mod_factors['ipc_scale'][trace]
                    else:
                        host_factors['host_ipc_scale'][trace] = 'Non-Avail'

                except (TypeError, ValueError, ZeroDivisionError):
                    mod_factors['ipc_scale'][trace] = 'NaN'
                    host_factors['host_ipc_scale'][trace] = 'NaN'
        else:
            mod_factors['ipc_scale'][trace] = 'Non-Avail'
            host_factors['host_ipc_scale'][trace] = 'Non-Avail'


        # Experimental IPC Scalability including serial I/O
        try:
            if not ENABLE_IO_AWARE_METRICS:
                mod_factors_scale_plus_io['ipc_scale'][trace] = 'Non-Avail'

            elif len(trace_list) > 1:
                if other_metrics['io_posix'][trace] > 0.0 or other_metrics['flushing'][trace] > 0.0:
                    ipc_serial_io_0 = (raw_data['useful_ins'][trace_list[0]] + raw_data['io_ins'][trace_list[0]]
                                       + raw_data['flushing_ins'][trace_list[0]]) \
                                      / (raw_data['useful_cyc'][trace_list[0]] + raw_data['io_cyc'][trace_list[0]]
                                         + raw_data['flushing_cyc'][trace_list[0]])

                    ipc_serial_io_n = (raw_data['useful_ins'][trace] + raw_data['io_ins'][trace]
                                       + raw_data['flushing_ins'][trace])\
                                      / (raw_data['useful_cyc'][trace] + raw_data['io_cyc'][trace]
                                         + raw_data['flushing_cyc'][trace])
                    mod_factors_scale_plus_io['ipc_scale'][trace] = float(ipc_serial_io_n / ipc_serial_io_0 * 100.0)
                else:
                    mod_factors_scale_plus_io['ipc_scale'][trace] = float(mod_factors['ipc_scale'][trace])
            else:
                mod_factors_scale_plus_io['ipc_scale'][trace] = 'Non-Avail'
        except:
            mod_factors_scale_plus_io['ipc_scale'][trace] = 'NaN'

        # Average Frequency
        try:
            if raw_data['frequency'][trace] == 'Non-Avail':
                other_metrics['freq'][trace] = 'Non-Avail'
            else:
                other_metrics['freq'][trace] = (
                    float(raw_data['frequency'][trace]) / 1000.0
                )

        except (TypeError, ValueError):
            other_metrics['freq'][trace] = 'NaN'

        # Frequency Scalability
        try:
            if len(trace_list) > 1:

                reference = trace_list[0]

                if (
                    raw_data['useful_cyc'][trace] == 'Non-Avail'
                    or raw_data['useful_cyc'][reference] == 'Non-Avail'
                    or raw_data['useful_not_0_tot'][trace] == 'NaN'
                    or raw_data['useful_not_0_tot'][reference] == 'NaN'
                    or float(raw_data['useful_cyc'][trace]) <= 0.0
                    or float(raw_data['useful_cyc'][reference]) <= 0.0
                    or float(raw_data['useful_not_0_tot'][trace]) <= 0.0
                    or float(raw_data['useful_not_0_tot'][reference]) <= 0.0
                ):
                    mod_factors['freq_scale'][trace] = 'Non-Avail'

                elif (
                    trace_mode[trace][:5] != 'Burst'
                    and trace_mode[trace] != 'Sampling'
                ):
                    frequency_ref = (
                        float(raw_data['useful_cyc'][reference])
                        / float(raw_data['useful_not_0_tot'][reference])
                    )

                    frequency = (
                        float(raw_data['useful_cyc'][trace])
                        / float(raw_data['useful_not_0_tot'][trace])
                    )

                    mod_factors['freq_scale'][trace] = (
                        frequency
                        / frequency_ref
                        * 100.0
                    )

                else:
                    mod_factors['freq_scale'][trace] = 'Non-Avail'

            else:
                mod_factors['freq_scale'][trace] = 'Non-Avail'

        except (TypeError, ValueError, ZeroDivisionError):
            mod_factors['freq_scale'][trace] = 'NaN'


        # Host Frequency Scalability for MPI+GPU
        try:
            if len(trace_list) > 1 and host_device_measures:

                reference = trace_list[0]

                if (
                    raw_data['useful_cyc'][trace] == 'Non-Avail'
                    or raw_data['useful_cyc'][reference] == 'Non-Avail'
                    or float(raw_data['useful_cyc'][trace]) <= 0.0
                    or float(raw_data['useful_cyc'][reference]) <= 0.0
                    or float(raw_data['useful_host'][trace]) <= 0.0
                    or float(raw_data['useful_host'][reference]) <= 0.0
                ):
                    host_factors['host_freq_scale'][trace] = 'Non-Avail'

                else:
                    host_frequency_ref = (
                        float(raw_data['useful_cyc'][reference])
                        / float(raw_data['useful_host'][reference])
                    )

                    host_frequency = (
                        float(raw_data['useful_cyc'][trace])
                        / float(raw_data['useful_host'][trace])
                    )

                    host_factors['host_freq_scale'][trace] = (
                        host_frequency
                        / host_frequency_ref
                        * 100.0
                    )

            else:
                host_factors['host_freq_scale'][trace] = 'Non-Avail'

        except (TypeError, ValueError, ZeroDivisionError):
            host_factors['host_freq_scale'][trace] = 'NaN'


        # Experimental Frequency Scalability including serial I/O
        try:
            if not ENABLE_IO_AWARE_METRICS:
                mod_factors_scale_plus_io['freq_scale'][trace] = 'Non-Avail'

            elif len(trace_list) > 1:
                if other_metrics['io_posix'][trace] > 0.0 or other_metrics['flushing'][trace] > 0.0:
                    freq_serial_io_0 = (float(raw_data['useful_cyc'][trace_list[0]])
                                        + float(raw_data['io_cyc'][trace_list[0]])
                                        + float(raw_data['flushing_cyc'][trace_list[0]]))\
                                       / (raw_data['useful_not_0_tot'][trace_list[0]]
                                          + float(raw_data['io_tot'][trace_list[0]])
                                          + float(raw_data['flushing_tot'][trace_list[0]])) / 1000

                    freq_serial_io_n = (float(raw_data['useful_cyc'][trace])
                                              + float(raw_data['io_cyc'][trace])
                                              + float(raw_data['flushing_cyc'][trace]))\
                                       / (float(raw_data['useful_not_0_tot'][trace])
                                          + float(raw_data['io_tot'][trace])
                                          + float(raw_data['flushing_tot'][trace])) / 1000
                    mod_factors_scale_plus_io['freq_scale'][trace] = float(freq_serial_io_n / freq_serial_io_0 * 100.0)
                else:
                    mod_factors_scale_plus_io['freq_scale'][trace] = float(mod_factors['freq_scale'][trace])
            else:
                mod_factors_scale_plus_io['freq_scale'][trace] = 'Non-Avail'
        except:
            mod_factors_scale_plus_io['freq_scale'][trace] = 'NaN'

    # Instruction Scalability
        try:
            if len(trace_list) > 1:

                # Hardware counter unavailable in current trace
                # or in the reference trace.
                if (
                    raw_data['useful_ins'][trace] == 'Non-Avail'
                    or raw_data['useful_ins'][trace_list[0]] == 'Non-Avail'
                ):
                    mod_factors['inst_scale'][trace] = 'Non-Avail'
                    host_factors['host_inst_scale'][trace] = 'Non-Avail'

                elif trace_mode[trace][:5] != 'Burst' and trace_mode[trace] != 'Sampling':

                    # The instructions are those of the host units in the
                    # Host/Device model.
                    inst_domain = 'host' if host_device_measures else None

                    if scaling_info.mode(inst_domain) == 'strong':
                        mod_factors['inst_scale'][trace] = (
                            float(raw_data['useful_ins'][trace_list[0]])
                            / float(raw_data['useful_ins'][trace])
                            * 100.0
                        )

                    else:
                        procs_ratio_ins = (
                            float(raw_data['procs_ins'][trace])
                            / float(raw_data['procs_ins'][trace_list[0]])
                        )

                        # The instructions are those of the host units
                        # (Host Instruction Scalability in the Host/Device
                        # model).
                        mod_factors['inst_scale'][trace] = (
                            float(raw_data['useful_ins'][trace_list[0]])
                            / float(raw_data['useful_ins'][trace])
                            * scaling_info.work_ratio(
                                trace, procs_ratio_ins, domain=inst_domain)
                            * 100.0
                        )

                    if host_device_measures:
                        host_factors['host_inst_scale'][trace] = \
                            mod_factors['inst_scale'][trace]
                    else:
                        host_factors['host_inst_scale'][trace] = 'Non-Avail'

                else:
                    mod_factors['inst_scale'][trace] = 'Non-Avail'
                    host_factors['host_inst_scale'][trace] = 'Non-Avail'

            else:
                mod_factors['inst_scale'][trace] = 'Non-Avail'
                host_factors['host_inst_scale'][trace] = 'Non-Avail'

        except (TypeError, ValueError, ZeroDivisionError):
            mod_factors['inst_scale'][trace] = 'NaN'
            host_factors['host_inst_scale'][trace] = 'NaN'


        # Experimental Instruction Scalability including serial I/O
        try:
            if not ENABLE_IO_AWARE_METRICS:
                mod_factors_scale_plus_io['inst_scale'][trace] = 'Non-Avail'

            elif len(trace_list) > 1:
                if other_metrics['io_posix'][trace] > 0.0 or other_metrics['flushing'][trace] > 0.0:
                    useful_ins_plus_io_0 = float(raw_data['useful_ins'][trace_list[0]]) \
                                       + float(raw_data['io_ins'][trace_list[0]]) \
                                       + float(raw_data['flushing_ins'][trace_list[0]])
                    useful_ins_plus_io_n = float(raw_data['useful_ins'][trace]) \
                                       + float(raw_data['io_ins'][trace]) \
                                       + float(raw_data['flushing_ins'][trace])
                    if scaling == 'strong':
                        mod_factors_scale_plus_io['inst_scale'][trace] = float(useful_ins_plus_io_0) \
                                                                 / float(useful_ins_plus_io_n) * 100.0
                    else:
                        procs_ratio_ins = float(raw_data['procs_ins'][trace]) \
                                          / float(raw_data['procs_ins'][trace_list[0]])
                        mod_factors_scale_plus_io['inst_scale'][trace] = float(useful_ins_plus_io_0) \
                                                                         / float(useful_ins_plus_io_n)\
                                                                         * scaling_info.work_ratio(trace, procs_ratio_ins) * 100.0
                else:
                    mod_factors_scale_plus_io['inst_scale'][trace] = float(mod_factors['inst_scale'][trace])
            else:
                mod_factors_scale_plus_io['inst_scale'][trace] = 'Non-Avail'
        except:
            mod_factors_scale_plus_io['inst_scale'][trace] = 'NaN'

       
        try:  # except NaN
            if (host_device_measures
                    and raw_data['useful_host'][trace] == 'Non-Avail'):
                # nsys2prv traces: no host useful time.
                host_factors['host_global_eff'][trace] = 'Non-Avail'
            elif host_device_measures:
                if len(trace_list) > 1:
                    host_factors['host_global_eff'][trace] = (host_factors['host_parallel_eff'][trace]/100) \
                * (host_factors['host_comp_scale'][trace]/100) * 100
                else:
                    host_factors['host_global_eff'][trace] = host_factors['host_parallel_eff'][trace]
            else:
                host_factors['host_global_eff'][trace] = 'Non-Avail'  
        except:
            host_factors['host_global_eff'][trace] = 'NaN'

        try:  # except NaN
            if len(trace_list) > 1:
                if scaling == 'strong':
                    other_metrics['speedup'][trace] = float(raw_data['runtime'][trace_list[0]]
                                                            / raw_data['runtime'][trace])
                else:
                    other_metrics['speedup'][trace] = float(raw_data['runtime'][trace_list[0]]
                                                            / raw_data['runtime'][trace] * work_ratio)
            else:
                other_metrics['speedup'][trace] = 'Non-Avail'
        except:
            other_metrics['speedup'][trace] = 'NaN'

        try:  # except NaN
            other_metrics['elapsed_time'][trace] = float(raw_data['runtime'][trace] * 0.000001)
        except:
            other_metrics['elapsed_time'][trace] = 'NaN'

        try:  # except NaN
            if len(trace_list) > 1:
                #other_metrics['efficiency'][trace] = other_metrics['speedup'][trace] / proc_ratio
                if scaling == 'strong':
                    other_metrics['efficiency'][trace] = raw_data['runtime'][trace_list[0]] \
                                                        / (raw_data['runtime'][trace] * proc_ratio)
                else:
                    other_metrics['efficiency'][trace] = raw_data['runtime'][trace_list[0]] \
                                                        / raw_data['runtime'][trace] \
                                                        * (work_ratio / proc_ratio)
            else:
                other_metrics['efficiency'][trace] = 'Non-Avail'
        except:
            other_metrics['efficiency'][trace] = 'NaN'

        # With a user-defined workload, Speedup and Efficiency above use the
        # workload ratio. The traditional values (elapsed time and resources
        # only) are also kept, for the Execution Overview.
        if scaling == 'workload':
            traditional_speedup_and_efficiency(
                other_metrics, raw_data, trace_list, trace, proc_ratio)

    return (
        mod_factors,
        mod_factors_scale_plus_io,
        hybrid_factors,
        hyb_comm_omp_factors,
        other_metrics,
        device_factors,
        host_factors,
        omp_talp_factors,
        scaling_info,
    )

def print_mod_factors_table(mod_factors, other_metrics, mod_factors_scale_plus_io,
                            hybrid_factors, hyb_comm_omp_factors, device_factors,
                            trace_list, trace_processes, trace_tasks, trace_threads,
                            trace_mode, raw_data, cmdl_args):
    """Prints the model factors table in human readable form on stdout."""
    global mod_factors_doc, mod_hybrid_factors_doc, mod_hyb_comm_omp_factors_doc, mod_device_factors_doc

    show_hyb_comm_omp = cmdl_args.hyb_mpiomp and any(
        trace_mode[trace] == "Detailed+MPI+OpenMP" for trace in trace_list
    )

    warning_io = []
    warning_flush = []
    warning_flush_wrong = []
    warning_simulation = []
    for trace in trace_list:
        if 10.0 <= other_metrics['flushing'][trace] < 15.0:
            warning_flush.append(1)
        elif other_metrics['flushing'][trace] >= 15.0:
            warning_flush_wrong.append(1)
        if other_metrics['io_posix'][trace] >= 5.0:
            warning_io.append(1)
        if hybrid_factors['serial_eff'][trace] == "Warning!" \
                or hybrid_factors['serial_eff'][trace] == "Warning!":
            warning_simulation.append(1)

    if len(warning_flush_wrong) > 0:
        print("WARNING! Flushing in a trace is too high. Disabling standard output metrics...")
        print("         Flushing is an overhead due to the tracer, please review your trace.")
        print('')
        return

    count_mode = 0
    for trace in trace_list:
        if is_mpi_hybrid_mode(trace_mode[trace]):
            count_mode += 1

    if count_mode == len(trace_list):
        del(mod_factors['serial_eff'])
        del(mod_factors['transfer_eff'])
        del(mod_factors_doc['serial_eff'])
        del(mod_factors_doc['transfer_eff'])

    # Update the hybrid parallelism mode
    trace_mode_doc = trace_mode[trace_list[0]]
    if is_mpi_hybrid_mode(trace_mode_doc):
        mod_hybrid_factors_doc['omp_parallel_eff'] = "   -- " + \
                                                     mpi_second_runtime(trace_mode_doc) + " Parallel efficiency"
        mod_hybrid_factors_doc['omp_load_balance'] = "      -- " + \
                                                     mpi_second_runtime(trace_mode_doc) + " Load Balance"
        mod_hybrid_factors_doc['omp_comm_eff'] = "      -- " + \
                                                 mpi_second_runtime(trace_mode_doc) + " Communication efficiency"

    print('\n Overview of the Efficiency metrics:')

    longest_name = len(sorted(mod_hybrid_factors_doc.values(), key=len)[-1])
    if show_hyb_comm_omp:
        longest_name = max(longest_name, len(sorted(mod_hyb_comm_omp_factors_doc.values(), key=len)[-1]))

    configuration_header = _configuration_header(trace_list, trace_mode)
    longest_name = max(longest_name, len(configuration_header))
    line = configuration_header.rjust(longest_name)

    line_trace_mode = 'Trace mode'.rjust(longest_name)

    configuration_labels = _build_hybrid_configuration_labels(
        trace_list,
        trace_processes,
        trace_tasks,
        trace_threads,
        trace_mode,
        raw_data,
    )

    max_len_header = max(
        len(label)
        for label in configuration_labels
    )

    value_to_adjust = max(
        14,
        max_len_header + 1,
    )

    label_xtics = []
    label_trace_mode = []
    mode_string = ""

    for index, trace in enumerate(trace_list):
        line += ' | '
        line_trace_mode += ' | '

        s_xtics = configuration_labels[index]

        label_xtics.append(s_xtics)
        line += s_xtics.rjust(value_to_adjust)

        if trace_mode[trace][0:len("Detailed")] == "Detailed":
            mode_string = trace_mode[trace][len("Detailed+"):]
        elif trace_mode[trace][0:len("Burst")] == "Burst":
            mode_string = trace_mode[trace]
        elif trace_mode[trace] == "Sampling":
            mode_string = trace_mode[trace]
        elif trace_mode[trace].startswith("nsys2prv"):
            mode_string = nsys2prv_display_mode(trace_mode[trace])

        line_trace_mode += mode_string.rjust(value_to_adjust)
        label_trace_mode.append(mode_string)

    print_trace_mode_header(line_trace_mode, label_trace_mode)
    print(''.ljust(len(line), '='))
    print(line)
    line_procs_factors = line

    print(''.ljust(len(line), '='))

    application_factor_keys = get_application_factor_keys(
        trace_list,
        trace_mode,
    )

    for mod_key in application_factor_keys:
        line = mod_factors_doc[mod_key].ljust(longest_name)
        for trace in trace_list:
            line += ' | '
            try:
                line += ('{0:.2f}%'.format(mod_factors[mod_key][trace])).rjust(value_to_adjust)
            except ValueError:
                line += ('{}'.format(mod_factors[mod_key][trace])).rjust(value_to_adjust)
        print(line)

    io_metrics = []
    io_metrics.append(0)
    for mod_key in mod_factors_scale_plus_io_doc:
        for trace in trace_list:
            if mod_factors_scale_plus_io[mod_key][trace] != 0:
                io_metrics.append(1)

    if (
        ENABLE_IO_AWARE_METRICS
        and (len(warning_flush) >= 1 or len(warning_io) >= 1)
        and len(trace_list) > 1
    ):
        print(''.ljust(len(line_procs_factors), '-'))
        for mod_key in mod_factors_scale_plus_io_doc:
            line = mod_factors_scale_plus_io_doc[mod_key].ljust(longest_name)
            for trace in trace_list:
                line += ' | '
                try:
                    line += ('{0:.2f}%'.format(mod_factors_scale_plus_io[mod_key][trace])).rjust(value_to_adjust)
                except ValueError:
                    line += ('{}'.format(mod_factors_scale_plus_io[mod_key][trace])).rjust(value_to_adjust)
            print(line)
        print(''.ljust(len(line_procs_factors), '='))
    else:
        print(''.ljust(len(line_procs_factors), '-'))

    for mod_key in mod_hybrid_factors_doc:
        line = mod_hybrid_factors_doc[mod_key].ljust(longest_name)
        for trace in trace_list:
            line += ' | '
            try:
                if str(hybrid_factors[mod_key][trace]) != 'nan':
                    line += ('{0:.2f}%'.format(hybrid_factors[mod_key][trace])).rjust(value_to_adjust)
                elif str(hybrid_factors[mod_key][trace]) == 'nan':
                    line += ('{}'.format('NaN')).rjust(value_to_adjust)
                else:
                    line += ('{}'.format(hybrid_factors[mod_key][trace])).rjust(value_to_adjust)
            except ValueError:
                line += ('{}'.format(hybrid_factors[mod_key][trace])).rjust(value_to_adjust)
        print(line)

    if show_hyb_comm_omp:
        #print(''.ljust(len(line_procs_factors), '-'))
        for mod_key in mod_hyb_comm_omp_factors_doc:
            line = mod_hyb_comm_omp_factors_doc[mod_key].ljust(longest_name)
            for trace in trace_list:
                line += ' | '
                try:
                    if str(hyb_comm_omp_factors[mod_key][trace]) != 'nan':
                        line += ('{0:.2f}%'.format(hyb_comm_omp_factors[mod_key][trace])).rjust(value_to_adjust)
                    elif str(hyb_comm_omp_factors[mod_key][trace]) == 'nan':
                        line += ('{}'.format('NaN')).rjust(value_to_adjust)
                    else:
                        line += ('{}'.format(hyb_comm_omp_factors[mod_key][trace])).rjust(value_to_adjust)
                except ValueError:
                    line += ('{}'.format(hyb_comm_omp_factors[mod_key][trace])).rjust(value_to_adjust)
            print(line)

    print(''.ljust(len(line_procs_factors), '='))
    if len(warning_simulation) > 0:
        print("===> Warning! Metrics obtained from simulated traces exceed 100%. "
              "Please review original and simulated traces.")
    print('')


#### TALP metrics
def _talp_host_keys(host_factors, trace_list):
    """Host metrics shown in the Host/Device table.

    Metrics that do not apply to any trace are omitted, e.g. the MPI
    metrics of GPU applications without MPI.
    """
    return [
        mod_key
        for mod_key in mod_host_factors_doc
        if not all(
            host_factors[mod_key][trace] == 'N/A'
            for trace in trace_list
        )
    ]


def print_mod_factors_table_talp(mod_factors, other_metrics, mod_factors_scale_plus_io, hybrid_factors,device_factors, host_factors , trace_list,
                            trace_processes, trace_tasks, trace_threads, trace_mode, raw_data):
    """Prints the model factors table in human readable form on stdout."""  
    global mod_factors_doc, mod_hybrid_factors_doc, mod_device_factors_doc,mod_host_factors_doc

    warning_io = []
    warning_flush = []
    warning_flush_wrong = []
    warning_simulation = []
    for trace in trace_list:
        if 10.0 <= other_metrics['flushing'][trace] < 15.0:
            warning_flush.append(1)
        elif other_metrics['flushing'][trace] >= 15.0:
            warning_flush_wrong.append(1)
        if other_metrics['io_posix'][trace] >= 5.0:
            warning_io.append(1)
        if hybrid_factors['serial_eff'][trace] == "Warning!" \
                or hybrid_factors['serial_eff'][trace] == "Warning!":
            warning_simulation.append(1)

    if len(warning_flush_wrong) > 0:
        print("WARNING! Flushing in a trace is too high. Disabling standard output metrics...")
        print("         Flushing is an overhead due to the tracer, please review your trace.")
        print('')
        return

    count_mode = 0
    for trace in trace_list:
        if is_mpi_hybrid_mode(trace_mode[trace]):
            count_mode += 1

    if count_mode == len(trace_list):
        del(mod_factors['serial_eff'])
        del (mod_factors['transfer_eff'])
        del(mod_factors_doc['serial_eff'])
        del (mod_factors_doc['transfer_eff'])

    # Update the hybrid parallelism mode
    trace_mode_doc = trace_mode[trace_list[0]]
    if is_mpi_hybrid_mode(trace_mode_doc):
        mod_hybrid_factors_doc['omp_parallel_eff'] = "   -- " + \
                                                     mpi_second_runtime(trace_mode_doc) + " Parallel efficiency"
        mod_hybrid_factors_doc['omp_load_balance'] = "      -- " + \
                                                     mpi_second_runtime(trace_mode_doc) + " Load Balance"
        mod_hybrid_factors_doc['omp_comm_eff'] = "      -- " + \
                                                 mpi_second_runtime(trace_mode_doc) + " Communication efficiency"
    
    # print('')
    print('\n Overview of the Efficiency metrics:')

    longest_name = len(sorted(mod_hybrid_factors_doc.values(), key=len)[-1])
    
    configuration_header = _configuration_header(trace_list, trace_mode)
    longest_name = max(longest_name, len(configuration_header))
    line = configuration_header.rjust(longest_name)
    line_trace_mode = 'Trace mode'.rjust(longest_name)

    configuration_labels = _build_hybrid_configuration_labels(
        trace_list,
        trace_processes,
        trace_tasks,
        trace_threads,
        trace_mode,
        raw_data,
    )

    max_len_header = max(
        len(label)
        for label in configuration_labels
    )

    value_to_adjust = max(
        14,
        max_len_header + 1,
    )

    label_xtics = []
    label_trace_mode = []
    mode_string = ""

    for index, trace in enumerate(trace_list):
        line += ' | '
        line_trace_mode += ' | '

        s_xtics = configuration_labels[index]

        label_xtics.append(s_xtics)
        line += s_xtics.rjust(value_to_adjust)

        if trace_mode[trace][0:len("Detailed")] == "Detailed":
            mode_string = trace_mode[trace][len("Detailed+"):]
        elif trace_mode[trace][0:len("Burst")] == "Burst":
            mode_string = trace_mode[trace]
        elif trace_mode[trace] == "Sampling":
            mode_string = trace_mode[trace]
        elif trace_mode[trace].startswith("nsys2prv"):
            mode_string = nsys2prv_display_mode(trace_mode[trace])

        line_trace_mode += mode_string.rjust(value_to_adjust)
        label_trace_mode.append(mode_string)

    print_trace_mode_header(line_trace_mode, label_trace_mode)
    print(''.ljust(len(line), '='))
    print(line)
    line_procs_factors = line

    print(''.ljust(len(line), '='))

    io_metrics = []
    io_metrics.append(0)
    for mod_key in mod_factors_scale_plus_io_doc:
        for trace in trace_list:
            if mod_factors_scale_plus_io[mod_key][trace] != 0:
                io_metrics.append(1)

    if (
        ENABLE_IO_AWARE_METRICS
        and (len(warning_flush) >= 1 or len(warning_io) >= 1)
        and len(trace_list) > 1
    ):
        print(''.ljust(len(line_procs_factors), '-'))
        for mod_key in mod_factors_scale_plus_io_doc:
            line = mod_factors_scale_plus_io_doc[mod_key].ljust(longest_name)
            for trace in trace_list:
                line += ' | '
                try:  # except NaN
                    line += ('{0:.2f}%'.format(mod_factors_scale_plus_io[mod_key][trace])).rjust(value_to_adjust)
                except ValueError:
                    line += ('{}'.format(mod_factors_scale_plus_io[mod_key][trace])).rjust(value_to_adjust)
            print(line)
        print(''.ljust(len(line_procs_factors), '='))
    else:
        print(''.ljust(len(line_procs_factors), '-'))
        
    for mod_key in _talp_host_keys(host_factors, trace_list):
        line = mod_host_factors_doc[mod_key].ljust(longest_name)
        for trace in trace_list:
            line += ' | '
            try:  # except NaN
                if str(host_factors[mod_key][trace]) != 'nan':
                    line += ('{0:.2f}%'.format(host_factors[mod_key][trace])).rjust(value_to_adjust)
                elif str(host_factors[mod_key][trace]) == 'nan':
                    line += ('{}'.format('NaN')).rjust(value_to_adjust)
                else:
                    line += ('{}'.format(host_factors[mod_key][trace])).rjust(value_to_adjust)
            except ValueError:
                line += ('{}'.format(host_factors[mod_key][trace])).rjust(value_to_adjust)
        print(line)
## TO Devices metrics
    print(''.ljust(len(line_procs_factors), '-'))
    for mod_key in mod_device_factors_doc:
        line = mod_device_factors_doc[mod_key].ljust(longest_name)
        for trace in trace_list:
            line += ' | '
            try:  # except NaN
                if str(device_factors[mod_key][trace]) != 'nan':
                    line += ('{0:.2f}%'.format(device_factors[mod_key][trace])).rjust(value_to_adjust)
                elif str(device_factors[mod_key][trace]) == 'nan':
                    line += ('{}'.format('NaN')).rjust(value_to_adjust)
                else:
                    line += ('{}'.format(device_factors[mod_key][trace])).rjust(value_to_adjust)
            except ValueError:
                line += ('{}'.format(device_factors[mod_key][trace])).rjust(value_to_adjust)
        print(line)    

#####
    print(''.ljust(len(line_procs_factors), '='))
    if len(warning_simulation) > 0:
        print("===> Warning! Metrics obtained from simulated traces exceed 100%. "
              "Please review original and simulated traces.")
    print('')


def _format_comparison_value(value, number_format):
    """Format a comparison-table cell.

    Numbers use number_format, not-applicable cells stay empty, and
    textual states (Non-Avail, NaN, Warning!) are kept as they are.
    """
    if value == NOT_APPLICABLE:
        return ''

    try:
        if str(value) == 'nan':
            return 'NaN'
        return number_format.format(value)
    except (ValueError, TypeError):
        return '{}'.format(value)


def _get_comparison_rows(mod_factors, hybrid_factors, device_factors,
                         host_factors, trace_list, trace_mode):
    """Return (application rows, device rows) of the comparison table."""
    rows = build_comparison_rows(
        trace_list,
        trace_mode,
        mod_factors,
        hybrid_factors,
        host_factors,
    )

    device_rows = build_comparison_device_rows(
        trace_list,
        trace_mode,
        device_factors,
    )

    return rows, device_rows


def print_comparison_table(mod_factors, hybrid_factors, device_factors,
                           host_factors, other_metrics, trace_list,
                           trace_processes, trace_tasks, trace_threads,
                           trace_mode, raw_data):
    """Print the efficiency metrics of traces with different programming
    models in human readable form on stdout.

    Each trace shows the metrics of its own programming model. Cells of
    metrics that do not apply to a programming model are left empty.
    """
    warning_flush_wrong = []
    warning_simulation = []
    for trace in trace_list:
        if other_metrics['flushing'][trace] >= 15.0:
            warning_flush_wrong.append(1)
        if "Warning!" in (
                hybrid_factors['serial_eff'][trace],
                hybrid_factors['transfer_eff'][trace],
                mod_factors['serial_eff'][trace],
                mod_factors['transfer_eff'][trace]):
            warning_simulation.append(1)

    if len(warning_flush_wrong) > 0:
        print("WARNING! Flushing in a trace is too high. Disabling standard output metrics...")
        print("         Flushing is an overhead due to the tracer, please review your trace.")
        print('')
        return

    rows, device_rows = _get_comparison_rows(
        mod_factors, hybrid_factors, device_factors, host_factors,
        trace_list, trace_mode,
    )

    with_nsys2prv = has_nsys2prv_trace(trace_list, trace_mode)
    print('\n Overview of the Efficiency metrics (comparison of {}):'.format(
        'Extrae and nsys2prv traces' if with_nsys2prv
        else 'programming models'))

    longest_name = max(
        len(label)
        for label, _ in rows + device_rows
    )
    longest_name = max(longest_name, len(mod_hybrid_factors_doc['omp_comm_eff']))

    configuration_labels = _build_hybrid_configuration_labels(
        trace_list,
        trace_processes,
        trace_tasks,
        trace_threads,
        trace_mode,
        raw_data,
    )

    value_to_adjust = max(
        14,
        max(len(label) for label in configuration_labels) + 1,
        max(len(get_programming_model(trace_mode[trace]))
            for trace in trace_list),
    )

    line = 'Configuration'.rjust(longest_name)
    line_trace_mode = 'Trace mode'.rjust(longest_name)

    for index, trace in enumerate(trace_list):
        line += ' | ' + configuration_labels[index].rjust(value_to_adjust)
        line_trace_mode += ' | ' + get_programming_model(
            trace_mode[trace]
        ).rjust(value_to_adjust)

    line_head = line

    print(''.ljust(len(line_head), '='))
    print(line_trace_mode)
    print(line_head)
    print(''.ljust(len(line_head), '='))

    def print_rows(table_rows):
        for label, values in table_rows:
            line = label.ljust(longest_name)
            for trace in trace_list:
                line += ' | ' + _format_comparison_value(
                    values[trace], '{0:.2f}%'
                ).rjust(value_to_adjust)
            print(line)

    print_rows(rows)

    if device_rows:
        print(''.ljust(len(line_head), '-'))
        print_rows(device_rows)

    print(''.ljust(len(line_head), '='))
    print('Empty cells: metric not applicable to the programming model.')
    if with_nsys2prv:
        if any(trace_mode[trace] == 'nsys2prv+CUDA' for trace in trace_list):
            print('nsys2prv traces without MPI events: the time in MPI, if any, '
                  'counts as Host useful time.')
        print('Device metrics: same definitions in both tools (copies and NCCL '
              'kernels are Device communication); Extrae does not record memset '
              'on the GPU.')
        print('Very short kernels: the tools can measure different durations of '
              'the kernels and of the CUDA calls.')
        print('Number of GPUs: nsys2prv traces have no node information; check '
              'that it is the expected one.')
    if len(warning_simulation) > 0:
        print("===> Warning! Metrics obtained from simulated traces exceed 100%. "
              "Please review original and simulated traces.")
    print('')


def print_comparison_csv(mod_factors, hybrid_factors, device_factors,
                         host_factors, trace_list, trace_processes,
                         trace_tasks, trace_threads, trace_mode, raw_data):
    """Print the comparison table in a csv file.

    Same rows as print_comparison_table(). Cells of metrics that do not
    apply to a programming model are left empty.
    """
    delimiter = ';'
    file_path = os.path.join(os.getcwd(), 'comparison_metrics.csv')

    rows, device_rows = _get_comparison_rows(
        mod_factors, hybrid_factors, device_factors, host_factors,
        trace_list, trace_mode,
    )

    configuration_labels = _build_hybrid_configuration_labels(
        trace_list,
        trace_processes,
        trace_tasks,
        trace_threads,
        trace_mode,
        raw_data,
    )

    with open(file_path, 'w') as output:
        line = '"Metric"'
        for label in configuration_labels:
            line += delimiter + '"' + label + '"'
        output.write(line + '\n')

        line = '"Trace mode"'
        for trace in trace_list:
            line += delimiter + get_programming_model(trace_mode[trace])
        output.write(line + '\n')

        for label, values in rows + device_rows:
            line = '"' + label.strip() + '"'
            for trace in trace_list:
                line += delimiter + _format_comparison_value(
                    values[trace], '{0:.6f}'
                )
            output.write(line + '\n')

    print('Comparison metrics written to ' + file_path)


def print_other_metrics_table(
        other_metrics,
        trace_list,
        trace_processes,
        trace_tasks,
        trace_threads,
        trace_mode,
        raw_data):

    """Print general performance indicators and complementary metrics."""

    global other_metrics_doc

    print('Overview of the Efficiency, Speedup, IPC and Frequency:')

    # The I/O factors are printed in their own table.
    longest_name = len(
        sorted(
            [
                label
                for key, label in other_metrics_rows(
                    other_metrics_doc, other_metrics)
                if key not in IO_FACTORS_DOC
            ],
            key=len
        )[-1]
    )

    configuration_header = _configuration_header(trace_list, trace_mode)
    longest_name = max(longest_name, len(configuration_header))
    line = configuration_header.rjust(longest_name)

    # --------------------------------------------------
    # Build hybrid configuration labels
    # --------------------------------------------------

    configuration_labels = _build_hybrid_configuration_labels(
        trace_list,
        trace_processes,
        trace_tasks,
        trace_threads,
        trace_mode,
        raw_data,
    )

    max_len_header = max(
        len(label)
        for label in configuration_labels
    )

    value_to_adjust = max(
        10,
        max_len_header + 1,
    )

    for label in configuration_labels:
        line += ' | '
        line += label.rjust(value_to_adjust)

    print(''.ljust(len(line), '-'))
    print(line)

    line_head = line

    print(''.ljust(len(line), '-'))

    # --------------------------------------------------
    # General performance indicators
    # --------------------------------------------------

    multi_trace_keys = ['speedup', 'ipc', 'freq', 'elapsed_time',
                        'efficiency']
    multi_trace_keys.extend(DOMAIN_SCALING_KEYS)

    for mod_key, label in other_metrics_rows(
            other_metrics_doc, other_metrics):

        line = label.ljust(
            longest_name
        )

        if len(trace_list) > 1:

            if mod_key in multi_trace_keys:

                for trace in trace_list:

                    line += ' | '

                    try:
                        line += (
                            '{0:.2f}'.format(
                                other_metrics[mod_key][trace]
                            )
                        ).rjust(value_to_adjust)

                    except (ValueError, TypeError):
                        line += (
                            '{}'.format(
                                other_metrics[mod_key][trace]
                            )
                        ).rjust(value_to_adjust)

                print(line)

        else:

            if mod_key in [
                'ipc',
                'freq',
                'elapsed_time',
            ]:

                for trace in trace_list:

                    line += ' | '

                    try:
                        line += (
                            '{0:.2f}'.format(
                                other_metrics[mod_key][trace]
                            )
                        ).rjust(value_to_adjust)

                    except (ValueError, TypeError):
                        line += (
                            '{}'.format(
                                other_metrics[mod_key][trace]
                            )
                        ).rjust(value_to_adjust)

                print(line)

    print(''.ljust(len(line_head), '-'))

    # --------------------------------------------------
    # Detect tracer flushing and File I/O activity
    # --------------------------------------------------

    warning_flush = []
    io_detected = False
    significant_io = False

    for trace in trace_list:

        if other_metrics['flushing'][trace] >= 10.0:
            warning_flush.append(1)

        # I/O exists when I/O Efficiency is available.
        if other_metrics['io_eff'][trace] != 'Non-Avail':
            io_detected = True

        # Keep the previous 5% threshold only as an
        # informational indication of significant I/O.
        if (
            other_metrics['io_mpiio'][trace] >= 5.0
            or other_metrics['io_posix'][trace] >= 5.0
        ):
            significant_io = True

    # --------------------------------------------------
    # Tracer flushing information
    # --------------------------------------------------

    if len(warning_flush) > 0:

        print("Overview of tracer's flushing weight:")
        print(''.ljust(len(line_head), '-'))

        line = other_metrics_doc['flushing'].ljust(
            longest_name
        )

        for trace in trace_list:

            line += ' | '

            value = other_metrics['flushing'][trace]

            try:
                line += (
                    '{0:.2f}%'.format(value)
                ).rjust(value_to_adjust)

            except (ValueError, TypeError):
                line += (
                    '{}'.format(value)
                ).rjust(value_to_adjust)

        print(line)

        print(''.ljust(len(line_head), '-'))

    # --------------------------------------------------
    # File I/O efficiency metrics
    # --------------------------------------------------

    if io_detected:

        print_io_tables(
            other_metrics,
            trace_list,
            configuration_labels,
            value_to_adjust,
        )

    # --------------------------------------------------
    # Informational messages
    # --------------------------------------------------

    if len(warning_flush) > 0:
        print(
            'WARNING! Tracer flushing is high and may affect '
            'the measured execution.'
        )

    if significant_io:
        print(
            'INFO: Significant File I/O activity was detected '
            'in the analyzed execution.'
        )

    print('')


def print_efficiency_table(mod_factors, hybrid_factors, hyb_comm_omp_factors,
                           trace_list, trace_processes, trace_tasks, trace_threads,
                           trace_mode, raw_data, cmdl_args):
    """Prints the model factors table in a csv file for the efficiency heatmaps."""
    global mod_factors_doc, mod_hybrid_factors_doc, mod_hyb_comm_omp_factors_doc

    show_hyb_comm_omp = cmdl_args.hyb_mpiomp and any(
        trace_mode[trace] == "Detailed+MPI+OpenMP" for trace in trace_list
    )

    delimiter = ','

    configuration_labels = _build_hybrid_configuration_labels(
        trace_list,
        trace_processes,
        trace_tasks,
        trace_threads,
        trace_mode,
        raw_data,
    )


    file_path = os.path.join(os.getcwd(), 'efficiency_table_global.csv')
    with open(file_path, 'w') as output:

        line = '"Metric"'

        for label in configuration_labels:
            line += delimiter
            line += label        

        output.write(line + '\n')
        application_factor_keys = get_application_factor_keys(
            trace_list,
            trace_mode,
        )

        for mod_key in application_factor_keys:
            if mod_key not in ['speedup', 
                                'ipc', 'freq', 'elapsed_time', 
                                'efficiency', 'flushing', 
                                'io_mpiio', 'io_posix']:

                line = "\"" + mod_factors_doc[mod_key] + "\""

                for trace in trace_list:
                    line += delimiter
                    try:
                        if mod_factors[mod_key][trace] in (
                                "Non-Avail",
                                "Warning!",
                                "N/A",
                                "NaN",
                        ):
                            line += str(mod_factors[mod_key][trace])
                        else:
                            line += '{0:.2f}'.format(
                                mod_factors[mod_key][trace]
                            )
                    except ValueError:
                        line += '{}'.format(mod_factors[mod_key][trace])
                output.write(line + '\n')

        # Create Gnuplot file for efficiency plot
        gp_template = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'cfgs', 'efficiency_table_global.gp')
        content = []

        with open(gp_template) as f:
            content = f.readlines()

        limit_procs = 500 + len(trace_list) * 65

        content = [line.replace('#REPLACE_BY_SIZE', ''.join(['set terminal pngcairo enhanced dashed crop size ',
                                                             str(limit_procs), ',460 font "Latin Modern Roman,14"']))
                   for line in content]

        file_path = os.path.join(os.getcwd(), 'efficiency_table_global.gp')
        with open(file_path, 'w') as f:
            f.writelines(content)

        if len(trace_list) > 1:
            print('Global Efficiency Table written to ' + file_path[:len(file_path) - 3] + '.gp')

    file_path = os.path.join(os.getcwd(), 'efficiency_table_hybrid.csv')
    with open(file_path, 'w') as output:

        line = '"Metric"'

        for label in configuration_labels:
            line += delimiter
            line += label
        output.write(line + '\n')

        for mod_key in mod_hybrid_factors_doc:

        # Preserve the complete hierarchy encoded in the
        # metric description. Do not strip leading spaces.
            line = "\"" + mod_hybrid_factors_doc[mod_key] + "\""

            for trace in trace_list:
                line += delimiter
                try:
                    if hybrid_factors[mod_key][trace] in (
                            "Non-Avail",
                            "Warning!",
                            "N/A",
                            "NaN",
                    ):
                        line += str(hybrid_factors[mod_key][trace])
                    else:
                        line += '{0:.2f}'.format(
                            hybrid_factors[mod_key][trace]
                        )
                except ValueError:
                    line += '{}'.format(hybrid_factors[mod_key][trace])

            output.write(line + '\n')

        if show_hyb_comm_omp:
            for mod_key in mod_hyb_comm_omp_factors_doc:
                line = "\"" + mod_hyb_comm_omp_factors_doc[mod_key] + "\""
                for trace in trace_list:
                    line += delimiter
                    try:
                        if hyb_comm_omp_factors[mod_key][trace] == "Non-Avail" or \
                           hyb_comm_omp_factors[mod_key][trace] == "Warning!":
                            line += '0.00'
                        else:
                            line += '{0:.2f}'.format(hyb_comm_omp_factors[mod_key][trace])
                    except ValueError:
                        line += '{}'.format(hyb_comm_omp_factors[mod_key][trace])
                output.write(line + '\n')

        # Create Gnuplot file for efficiency plot
        gp_template = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'cfgs', 'efficiency_table_hybrid.gp')
        content = []

        with open(gp_template) as f:
            content = f.readlines()

        limit_procs = 510 + len(trace_list) * 80

        content = [line.replace('#REPLACE_BY_SIZE', ''.join(['set terminal pngcairo enhanced dashed crop size ',
                                                             str(limit_procs), ',460 font "Latin Modern Roman,14"']))
                   for line in content]

        file_path = os.path.join(os.getcwd(), 'efficiency_table_hybrid.gp')
        with open(file_path, 'w') as f:
            f.writelines(content)

        if len(trace_list) > 1:
            print('Hybrid Efficiency Table written to ' + file_path[:len(file_path) - 3] + '.gp')


def print_mod_factors_csv(mod_factors, hybrid_factors, trace_list, trace_processes, trace_mode):
    """Prints the model factors table in a csv file."""
    global mod_factors_doc, mod_hybrid_factors_doc

    delimiter = ';'
    # File is stored in the trace directory
    # file_path = os.path.join(os.path.dirname(os.path.realpath(trace_list[0])), 'modelfactors.csv')
    # File is stored in the execution directory
    file_path = os.path.join(os.getcwd(), 'modelfactors.csv')

    with open(file_path, 'w') as output:
        line = "\"Number of processes\""
        for trace in trace_list:
            line += delimiter
            line += str(trace_processes[trace])
        output.write(line + '\n')

        application_factor_keys = get_application_factor_keys(
            trace_list,
            trace_mode,
        )
        for mod_key in application_factor_keys:
            line = "\"" + mod_factors_doc[mod_key].replace('  ', '', 2) + "\""
            for trace in trace_list:
                line += delimiter
                try:  # except NaN
                    line += '{0:.6f}'.format(mod_factors[mod_key][trace])
                except ValueError:
                    line += '{}'.format(mod_factors[mod_key][trace])
            output.write(line + '\n')

        for mod_key in mod_hybrid_factors_doc:
            line = "\"" + mod_hybrid_factors_doc[mod_key].replace('  ', '', 2) + "\""
            for trace in trace_list:
                line += delimiter
                try:  # except NaN
                    line += '{0:.6f}'.format(hybrid_factors[mod_key][trace])
                except ValueError:
                    line += '{}'.format(hybrid_factors[mod_key][trace])
            output.write(line + '\n')

        output.write('#\n')

    print('======== Output Files: Metrics and Plots  ========')
    print('Model factors written to ' + file_path)
    # nsys2prv traces: the report does not show this model (2026-12-02).
    if any(is_nsys2prv_mode(trace_mode.get(trace, "")) for trace in trace_list):
        print('  Note: nsys2prv traces: the Runtime Model of this file is not '
              'shown in the report; use the Heterogeneous Model '
              '(talp_metrics.csv).')


def print_other_metrics_csv(other_metrics, trace_list, trace_processes):
    """Prints the model factors table in a csv file."""
    global other_metrics_doc

    delimiter = ';'
    # File is stored in the trace directory
    # file_path = os.path.join(os.path.dirname(os.path.realpath(trace_list[0])), 'modelfactors.csv')
    # File is stored in the execution directory
    file_path = os.path.join(os.getcwd(), 'other_metrics.csv')

    with open(file_path, 'w') as output:
        line = 'Number of processes'
        for trace in trace_list:
            line += delimiter
            line += str(trace_processes[trace])
        output.write(line + '\n')

        for mod_key, label in other_metrics_rows(
                other_metrics_doc, other_metrics):
            line = label.replace('  ', '', 2)
            for trace in trace_list:
                line += delimiter
                try:  # except NaN
                    line += '{0:.6f}'.format(other_metrics[mod_key][trace])
                except ValueError:
                    line += '{}'.format(other_metrics[mod_key][trace])
            output.write(line + '\n')

        output.write('#\n')

    print('')
    print('======== Output File: Other Metrics ========')
    print(
        'General performance indicators, I/O metrics, and '
        'flushing information written to ' + file_path
    )


def plots_efficiency_table_matplot(trace_list, trace_processes, trace_tasks, trace_threads, trace_mode, cmdl_args):
    # Plotting using python
    # For plotting using python, read the csv file

    file_path = os.path.join(os.getcwd(), 'efficiency_table_hybrid.csv')
    df = pd.read_csv(file_path)
    metrics = df['Metric'].tolist()

    ## remove complete nan columns and put to DF1
    df1 = df.dropna(axis='columns', how='all')

    traces_procs = list(df.keys())[1:]

    

    list_data = []

    for index, rows in df1.iterrows():
        list_temp = []             
        for value in list(rows)[1:]:
            if pd.isna(value):
                list_temp.append(np.nan)
            else:
                numeric_value = safe_float_for_plot(value)

                if pd.isna(numeric_value):
                    list_temp.append(np.nan)
                elif numeric_value == 0.0:
                    list_temp.append(np.nan)
                else:
                    list_temp.append(numeric_value)

        list_data.append(list_temp)

    list_np = np.array(list_data)

    idx = metrics
    cols = traces_procs

    df = pd.DataFrame(
        list_np,
        index=idx,
        columns=cols
    )

    _plot_efficiency_heatmap(df, 'efficiency_table_hybrid_matplot',
                             caption=_configuration_caption(trace_list, trace_mode))


    # General Metrics plot

    file_path = os.path.join(os.getcwd(), 'efficiency_table_global.csv')
    df = pd.read_csv(file_path)

    metrics = df['Metric'].tolist()

    traces_procs = list(df.keys())[1:]

    list_data = []
    for index, rows in df.iterrows():
        list_temp = []
        for value in list(rows)[1:]:
            if pd.isna(value):
                list_temp.append(np.nan)
            else:
                numeric_value = safe_float_for_plot(value)

                if pd.isna(numeric_value):
                    list_temp.append(np.nan)
                elif numeric_value == 0.0:
                    list_temp.append(np.nan)
                else:
                    list_temp.append(numeric_value)

        # print(list_temp)
        list_data.append(list_temp)

    list_np = np.array(list_data)

    idx = metrics
    cols = traces_procs

    df = pd.DataFrame(
        list_np,
        index=idx,
        columns=cols
    )

    _plot_efficiency_heatmap(df, 'efficiency_table_global_matplot',
                             caption=_configuration_caption(trace_list, trace_mode))

def plots_modelfactors_matplot(trace_list, trace_processes,trace_tasks, trace_threads, trace_mode, cmdl_args):
    # Plotting using python
    # For plotting using python, read the csv file
    count_mode = 0
    for trace in trace_list:
        if is_mpi_hybrid_mode(trace_mode[trace]):
            count_mode += 1

    is_mpi_gpu_analysis = all(
        is_mpi_gpu_mode(trace_mode[trace])
        for trace in trace_list
    )

    file_path = os.path.join(os.getcwd(), 'modelfactors.csv')
    df = pd.read_csv(file_path, sep=';')

    traces_procs = list(df.keys())[1:]

    if is_mpi_gpu_analysis:
        # MPI+GPU application output has no IPC/Instruction/Frequency
        # scalability rows under Computation Scalability.
        df_hybrid = df[5:14].dropna(axis='columns', how='all')

    elif count_mode != len(trace_list):
        df_hybrid = df[10:19].dropna(axis='columns', how='all')

    else:
        df_hybrid = df[8:17].dropna(axis='columns', how='all')



    traces_procs_hybrid = list(df_hybrid.keys())[1:]

    #put all data in a list of list
    list_data = []
    for index, rows in df.iterrows():
        list_temp = []
        for value in list(rows)[1:]:
            if value != 'Non-Avail' and value != 'Warning!' and not pd.isna(value):
                list_temp.append(float(value))
            else:
                list_temp.append(0.0)

        list_data.append(list_temp)

    #put hybrid data in a list of list
    list_data_hybrid = []
    for index, rows in df_hybrid.iterrows():
        list_temp = []
        for value in list(rows)[1:]:
            if value != 'Non-Avail' and value != 'Warning!' and not pd.isna(value):
                list_temp.append(float(value))
            else:
                list_temp.append(0.0)

        list_data_hybrid.append(list_temp)

    # To control same number of processes for the header on plots and table
    same_procs = True
    procs_trace_prev = trace_processes[trace_list[0]]
    tasks_trace_prev = trace_tasks[trace_list[0]]
    threads_trace_prev = trace_threads[trace_list[0]]
    for index, trace in enumerate(trace_list):
        tasks = trace_tasks[trace]
        threads = trace_threads[trace]
        if procs_trace_prev == trace_processes[trace] and tasks_trace_prev == tasks \
                and threads_trace_prev == threads:
            same_procs *= True
        else:
            same_procs *= False

    # Set limit for projection
    if cmdl_args.limit:
        limit = cmdl_args.limit
    else:
        limit = str(trace_processes[trace_list[len(trace_list)-1]])

    limit_min = trace_processes[trace_list[0]]

    # To xticks label
    label_xtics = []
    label_xtics_hybrid = []
    for index, trace in enumerate(trace_list):
        tasks = trace_tasks[trace]
        threads = trace_threads[trace]
        if int(limit) == int(limit_min) and same_procs:
            s_xtics = str(trace_processes[trace]) + '[' + str(index + 1) + ']'
        else:
            if is_mpi_hybrid_mode(trace_mode[trace]):
                s_xtics = str(trace_processes[trace]) + '(' + str(tasks) + 'x' + str(threads) + ')'
                label_xtics_hybrid.append(s_xtics+'[' + str(index + 1) + ']')
            else:
                s_xtics = str(trace_processes[trace])
        #if s_xtics in label_xtics:
        s_xtics += '[' + str(index + 1) + ']'
        label_xtics.append(s_xtics)

    ## Global Metrics
    plt.figure()

    if count_mode == len(trace_list):
        max_global = max([max(list_data[0]), max(list_data[1]), max(list_data[2]),
                      max(list_data[3]), max(list_data[4])])
        plt.plot(traces_procs, list_data[0], 'o-', color='black', label='Global Efficiency')
        plt.plot(traces_procs, list_data[1], 's--', color='magenta', label='Parallel Efficiency')
        plt.plot(traces_procs, list_data[2], '*:', color='red', label='Load Balance')
        plt.plot(traces_procs, list_data[3], 'x-.', color='green', label='Communication efficiency')
        plt.plot(traces_procs, list_data[4], 'v--', color='blue', label='Computation scalability')
    else:
        max_global = max([max(list_data[0]), max(list_data[1]), max(list_data[2]),
                          max(list_data[3]), max(list_data[6])])
        plt.plot(traces_procs, list_data[0], 'o-', color='black', label='Global Efficiency')
        plt.plot(traces_procs, list_data[1], 's--', color='magenta', label='Parallel Efficiency')
        plt.plot(traces_procs, list_data[2], '*:', color='red', label='Load Balance')
        plt.plot(traces_procs, list_data[3], 'x-.', color='green', label='Communication efficiency')
        plt.plot(traces_procs, list_data[6], 'v--', color='blue', label='Computation scalability')

    plt.xlabel("Number of Processes")
    plt.ylabel("Efficiency (%)")
    plt.xticks(tuple(traces_procs), tuple(label_xtics))
    # print(max_global)
    if float(max_global) < 100:
        max_global = 100

    plt.ylim(0, max_global+5)
    plt.legend()
    plt.savefig('modelfactors_global_matplot.png', bbox_inches='tight')

    ## Scale Metrics
    plt.figure()

    if is_mpi_gpu_analysis:
        # Application-level Computation Scalability for MPI+GPU
        # has no CPU-only IPC/Instruction/Frequency decomposition.
        max_scale = max(list_data[4])

        plt.plot(
            traces_procs,
            list_data[4],
            'v-',
            color='blue',
            markerfacecolor='blue',
            label='Computation scalability'
        )

    elif count_mode == len(trace_list):
        max_scale = max([
            max(list_data[4]),
            max(list_data[5]),
            max(list_data[6]),
            max(list_data[7])
        ])
        plt.plot(traces_procs, list_data[4], 'v-', color='blue', markerfacecolor='blue', label='Computation scalability')
        plt.plot(traces_procs, list_data[5], 'v--', color='skyblue', label='IPC scalability')
        plt.plot(traces_procs, list_data[6], 'v:', color='gray', label='Instruction scalability')
        plt.plot(traces_procs, list_data[7], 'v-.', color='darkviolet', label='Frequency scalability')
    else:
        max_scale = max([
            max(list_data[6]),
            max(list_data[7]),
            max(list_data[8]),
            max(list_data[9])
        ])
        plt.plot(traces_procs, list_data[6], 'v-', color='blue', markerfacecolor='blue', label='Computation scalability')
        plt.plot(traces_procs, list_data[7], 'v--', color='skyblue', label='IPC scalability')
        plt.plot(traces_procs, list_data[8], 'v:', color='gray', label='Instruction scalability')
        plt.plot(traces_procs, list_data[9], 'v-.', color='darkviolet', label='Frequency scalability')

    plt.xlabel("Number of Processes")
    plt.ylabel("Efficiency (%)")
    plt.xticks(tuple(traces_procs), tuple(label_xtics))
    if float(max_scale) < 100:
        max_scale = 100

    plt.ylim(0, max_scale+5)
    plt.legend()
    plt.savefig('modelfactors_scale_matplot.png', bbox_inches='tight')

    ## Hybrid Metrics

    plt.figure()


    if is_mpi_gpu_analysis:
        max_hybrid = max([
            max(list_data_hybrid[0]),
            max(list_data_hybrid[1]),
            max(list_data_hybrid[2]),
            max(list_data_hybrid[3]),
            max(list_data_hybrid[6]),
            max(list_data_hybrid[7]),
            max(list_data_hybrid[8])
        ])

        runtime_name = mpi_second_runtime(trace_mode[trace_list[0]])

        plt.plot(
            traces_procs_hybrid,
            list_data_hybrid[0],
            's-',
            color='purple',
            label='Hybrid Parallel efficiency'
        )
        plt.plot(
            traces_procs_hybrid,
            list_data_hybrid[1],
            'o--',
            color='green',
            label='MPI Parallel efficiency'
        )
        plt.plot(
            traces_procs_hybrid,
            list_data_hybrid[2],
            'x-.',
            color='lime',
            label='MPI Load balance'
        )
        plt.plot(
            traces_procs_hybrid,
            list_data_hybrid[3],
            '*:',
            color='lightseagreen',
            label='MPI Communication efficiency'
        )
        plt.plot(
            traces_procs_hybrid,
            list_data_hybrid[6],
            'h--',
            color='red',
            label=runtime_name + ' Parallel efficiency'
        )
        plt.plot(
            traces_procs_hybrid,
            list_data_hybrid[7],
            'v-.',
            color='orange',
            label=runtime_name + ' Load Balance'
        )
        plt.plot(
            traces_procs_hybrid,
            list_data_hybrid[8],
            'X:',
            color='salmon',
            label=runtime_name + ' Communication efficiency'
        )

    elif count_mode == len(trace_list):
        max_hybrid = max([max(list_data[8]), max(list_data[9]), max(list_data[10]), max(list_data[11]),
                     max(list_data[14]), max(list_data[15]), max(list_data[16])])
        plt.plot(traces_procs, list_data[8], 's-', color='purple', label='Hybrid Parallel efficiency')
        plt.plot(traces_procs, list_data[9], 'o--', color='green', label='MPI Parallel efficiency')
        plt.plot(traces_procs, list_data[10], 'x-.', color='lime', label='MPI Load balance')
        plt.plot(traces_procs, list_data[11], '*:', color='lightseagreen', label='MPI Communication efficiency')
        plt.plot(traces_procs, list_data[14], 'h--', color='red', label='OpenMP Parallel efficiency')
        plt.plot(traces_procs, list_data[15], 'v-.', color='orange', label='OpenMP Load Balance')
        plt.plot(traces_procs, list_data[16], 'X:', color='salmon', label='OpenMP Communication efficiency')
    else:
        max_hybrid = max([max(list_data_hybrid[0]), max(list_data_hybrid[1]), max(list_data_hybrid[2]),
                          max(list_data_hybrid[3]), max(list_data_hybrid[4]), max(list_data_hybrid[5]),
                          max(list_data_hybrid[6])])
        plt.plot(traces_procs_hybrid, list_data_hybrid[0], 's-', color='purple', label='Hybrid Parallel efficiency')
        plt.plot(traces_procs_hybrid, list_data_hybrid[1], 'o--', color='green', label='MPI Parallel efficiency')
        plt.plot(traces_procs_hybrid, list_data_hybrid[2], 'x-.', color='lime', label='MPI Load balance')
        plt.plot(traces_procs_hybrid, list_data_hybrid[3], '*:', color='lightseagreen', label='MPI Communication efficiency')
        plt.plot(traces_procs_hybrid, list_data_hybrid[4], 'h--', color='red', label='OpenMP Parallel efficiency')
        plt.plot(traces_procs_hybrid, list_data_hybrid[5], 'v-.', color='orange', label='OpenMP Load Balance')
        plt.plot(traces_procs_hybrid, list_data_hybrid[6], 'X:', color='salmon', label='OpenMP Communication efficiency')

    plt.xlabel("Number of Processes")
    plt.ylabel("Efficiency (%)")
    plt.xticks(tuple(traces_procs_hybrid), tuple(label_xtics_hybrid))
    if float(max_hybrid) < 100:
        max_hybrid = 100

    plt.ylim(0, max_hybrid+5)
    plt.legend()
    plt.savefig('modelfactors_hybrid_matplot.png', bbox_inches='tight')

    ## MPI Metrics
    plt.figure()
     
    if count_mode == len(trace_list) and not is_mpi_gpu_analysis: 
        if max(list_data[12]) != 'NaN' and max(list_data[13]) != 'NaN':
            max_mpi = max([max(list_data[9]), max(list_data[10]), max(list_data[11]),
                       max(list_data[12]), max(list_data[13])])
            plt.plot(traces_procs, list_data[9], 's-', color='green', label='MPI Parallel efficiency')
            plt.plot(traces_procs, list_data[10], 'v:', color='lime', label='MPI Load balance')
            plt.plot(traces_procs, list_data[11], 'o-.', color='lightseagreen', label='MPI Communication efficiency')
            plt.plot(traces_procs, list_data[12], linestyle=(0, (3, 10, 1, 10)), marker='s', color='gold',
                 label='Serialization efficiency')
            plt.plot(traces_procs, list_data[13], linestyle=(0, (3, 5, 1, 5)), marker='x', color='tomato',
                     label='Transfer efficiency')
        elif max(list_data[12]) == 'NaN' and max(list_data[13]) == 'NaN':
            max_mpi = max([max(list_data[9]), max(list_data[10]), max(list_data[11])])
            plt.plot(traces_procs, list_data[9], 's-', color='green', label='MPI Parallel efficiency')
            plt.plot(traces_procs, list_data[10], 'v:', color='lime', label='MPI Load balance')
            plt.plot(traces_procs, list_data[11], 'o-.', color='lightseagreen', label='MPI Communication efficiency')
        elif max(list_data[12]) != 'NaN' and max(list_data[13]) == 'NaN':
            max_mpi = max([max(list_data[9]), max(list_data[10]), max(list_data[11]),
                       max(list_data[12])])
            plt.plot(traces_procs, list_data[9], 's-', color='green', label='MPI Parallel efficiency')
            plt.plot(traces_procs, list_data[10], 'v:', color='lime', label='MPI Load balance')
            plt.plot(traces_procs, list_data[11], 'o-.', color='lightseagreen', label='MPI Communication efficiency')
            plt.plot(traces_procs, list_data[12], linestyle=(0, (3, 10, 1, 10)), marker='s', color='gold',
                     label='Serialization efficiency')
        else:
            max_mpi = max([max(list_data[9]), max(list_data[10]), max(list_data[11]),max(list_data[13])])
            plt.plot(traces_procs, list_data[9], 's-', color='green', label='MPI Parallel efficiency')
            plt.plot(traces_procs, list_data[10], 'v:', color='lime', label='MPI Load balance')
            plt.plot(traces_procs, list_data[11], 'o-.', color='lightseagreen', label='MPI Communication efficiency')
            plt.plot(traces_procs, list_data[13], linestyle=(0, (3, 5, 1, 5)), marker='x', color='tomato',
                     label='Transfer efficiency')
    else:
        if max(list_data_hybrid[4]) != 'NaN' and max(list_data_hybrid[5]) != 'NaN':
            max_mpi = max([max(list_data_hybrid[1]), max(list_data_hybrid[2]), max(list_data_hybrid[3]),
                       max(list_data_hybrid[4]), max(list_data_hybrid[5])])
            plt.plot(traces_procs_hybrid, list_data_hybrid[1], 's-', color='green', label='MPI Parallel efficiency')
            plt.plot(traces_procs_hybrid, list_data_hybrid[2], 'v:', color='lime', label='MPI Load balance')
            plt.plot(traces_procs_hybrid, list_data_hybrid[3], 'o-.', color='lightseagreen', label='MPI Communication efficiency')
            plt.plot(traces_procs_hybrid, list_data_hybrid[4], linestyle=(0, (3, 10, 1, 10)), marker='s', color='gold',
                 label='Serialization efficiency')
            plt.plot(traces_procs_hybrid, list_data_hybrid[5], linestyle=(0, (3, 5, 1, 5)), marker='x', color='tomato',
                     label='Transfer efficiency')
        elif max(list_data_hybrid[4]) == 'NaN' and max(list_data_hybrid[5]) == 'NaN':
            max_mpi = max([max(list_data_hybrid[1]), max(list_data_hybrid[2]), max(list_data_hybrid[3])])
            plt.plot(traces_procs_hybrid, list_data_hybrid[1], 's-', color='green', label='MPI Parallel efficiency')
            plt.plot(traces_procs_hybrid, list_data_hybrid[2], 'v:', color='lime', label='MPI Load balance')
            plt.plot(traces_procs_hybrid, list_data_hybrid[3], 'o-.', color='lightseagreen', label='MPI Communication efficiency')
        elif max(list_data_hybrid[4]) != 'NaN' and max(list_data_hybrid[5]) == 'NaN':
            max_mpi = max([max(list_data_hybrid[1]), max(list_data_hybrid[2]), max(list_data_hybrid[3]),
                       max(list_data_hybrid[4])])
            plt.plot(traces_procs_hybrid, list_data_hybrid[1], 's-', color='green', label='MPI Parallel efficiency')
            plt.plot(traces_procs_hybrid, list_data_hybrid[2], 'v:', color='lime', label='MPI Load balance')
            plt.plot(traces_procs_hybrid, list_data_hybrid[3], 'o-.', color='lightseagreen', label='MPI Communication efficiency')
            plt.plot(traces_procs_hybrid, list_data_hybrid[4], linestyle=(0, (3, 10, 1, 10)), marker='s', color='gold',
                     label='Serialization efficiency')
        else:
            max_mpi = max([max(list_data_hybrid[1]), max(list_data_hybrid[2]), max(list_data_hybrid[3]),
                           max(list_data_hybrid[5])])
            plt.plot(traces_procs_hybrid, list_data_hybrid[1], 's-', color='green', label='MPI Parallel efficiency')
            plt.plot(traces_procs_hybrid, list_data_hybrid[2], 'v:', color='lime', label='MPI Load balance')
            plt.plot(traces_procs_hybrid, list_data_hybrid[3], 'o-.', color='lightseagreen', label='MPI Communication efficiency')
            plt.plot(traces_procs_hybrid, list_data_hybrid[5], linestyle=(0, (3, 5, 1, 5)), marker='x', color='tomato',
                     label='Transfer efficiency')

    plt.xlabel("Number of Processes")
    plt.ylabel("Efficiency (%)")
    plt.xticks(tuple(traces_procs_hybrid), tuple(label_xtics_hybrid))
    if float(max_mpi) < 100:
        max_mpi = 100

    plt.ylim(0, max_mpi+5)
    plt.legend()
    plt.savefig('modelfactors_mpi_matplot.png', bbox_inches='tight')


def plots_speedup_matplot(
        trace_list,
        trace_processes,
        trace_tasks,
        trace_threads,
        trace_mode,
        raw_data,
        cmdl_args):
    """
    Plot measured Speedup and Efficiency against their ideal values.

    Numeric x coordinates are kept independent from the displayed
    configuration labels. This allows traces with the same number
    of parallel units to remain individually visible.
    """

    file_path = os.path.join(
        os.getcwd(),
        'other_metrics.csv'
    )

    df = pd.read_csv(
        file_path,
        sep=';'
    )

    # --------------------------------------------------
    # Read metric values
    # --------------------------------------------------

    list_data = []

    for _, rows in df.iterrows():
        list_temp = []

        for value in list(rows)[1:]:

            if pd.isna(value):
                list_temp.append(np.nan)
                continue

            try:
                list_temp.append(float(value))
            except (TypeError, ValueError):
                # Non-Avail, NaN, Warning!, ...
                list_temp.append(np.nan)

        list_data.append(list_temp)

    speedup_lines, ideal_lines, efficiency_lines = scaling_plot_lines(
        df.iloc[:, 0], list_data, raw_data, trace_list, trace_processes)

    # --------------------------------------------------
    # Canonical configuration labels
    # --------------------------------------------------

    configuration_labels = add_plot_trace_ids(_build_hybrid_configuration_labels(
        trace_list,
        trace_processes,
        trace_tasks,
        trace_threads,
        trace_mode,
        raw_data,
    ))

    x_axis_label = _build_hybrid_xaxis_label(
        trace_list,
        trace_mode,
        configuration_labels,
    )

    # --------------------------------------------------
    # Numeric x coordinates
    # --------------------------------------------------

    # The traces are shown in the order of their trace ID (T1, T2, ...),
    # evenly spaced, as the columns of the tables: the labels describe the
    # configurations, which do not always grow in the same direction.
    x_values = list(range(1, len(trace_list) + 1))

    x_label_fontsize = 12
    caption = _configuration_caption(trace_list, trace_mode)
    if caption:
        x_axis_label = caption
        x_label_fontsize = CONFIGURATION_CAPTION_FONTSIZE

    # --------------------------------------------------
    # Ideal values
    # --------------------------------------------------

    ideal_efficiency = [
        1.0
        for _ in trace_list
    ]

    # --------------------------------------------------
    # SPEEDUP
    # --------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(7.2, 4.8),
        constrained_layout=True
    )

    for label, values in speedup_lines:
        ax.plot(
            x_values,
            values,
            marker='o',
            linewidth=2.0,
            markersize=7,
            label=label
        )

    for label, values in ideal_lines:
        ax.plot(
            x_values,
            values,
            marker='o',
            linewidth=1.6,
            markersize=6,
            linestyle='--',
            label=label
        )

    # Annotate measured values.
    for x, y in (
            point for _label, values in speedup_lines
            for point in zip(x_values, values)):

        if pd.isna(y):
            continue

        ax.annotate(
            '{:.2f}'.format(y),
            (x, y),
            textcoords='offset points',
            xytext=(0, 9),
            ha='center',
            fontsize=10
        )

    ax.set_xticks(
        x_values
    )

    ax.set_xticklabels(
        configuration_labels,
        fontsize=11
    )

    ax.set_xlabel(
        x_axis_label,
        fontsize=x_label_fontsize,
        labelpad=10
    )

    ax.set_ylabel(
        'Speedup',
        fontsize=12
    )

    ax.tick_params(
        axis='y',
        labelsize=11
    )


    # Leave enough vertical space for measured-value annotations.
    finite_speedup = [
        value
        for _label, values in speedup_lines
        for value in values
        if not pd.isna(value)
    ]

    finite_ideal_speedup = [
        value
        for _label, values in ideal_lines
        for value in values
        if not pd.isna(value)
    ]

    max_speedup = max(
        finite_speedup + finite_ideal_speedup
    ) if (finite_speedup or finite_ideal_speedup) else 1.0

    upper_limit = max(
        1.10,
        max_speedup * 1.10
    )

    ax.set_ylim(
        0,
        upper_limit
    )

    ax.grid(
        axis='y',
        linewidth=0.5,
        alpha=0.35
    )

    ax.legend(
        fontsize=10,
        frameon=True
    )

    fig.savefig(
        'speedup_matplot.png',
        dpi=400,
        bbox_inches='tight'
    )

    fig.savefig(
        'speedup_matplot.pdf',
        bbox_inches='tight'
    )

    plt.close(fig)

    # --------------------------------------------------
    # EFFICIENCY
    # --------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(7.2, 4.8),
        constrained_layout=True
    )

    for label, values in efficiency_lines:
        ax.plot(
            x_values,
            values,
            marker='o',
            linewidth=2.0,
            markersize=7,
            label=label
        )

    ax.plot(
        x_values,
        ideal_efficiency,
        linewidth=1.6,
        linestyle='--',
        label='Ideal'
    )

    # Annotate measured values.
    for x, y in (
            point for _label, values in efficiency_lines
            for point in zip(x_values, values)):

        if pd.isna(y):
            continue

        ax.annotate(
            '{:.2f}'.format(y),
            (x, y),
            textcoords='offset points',
            xytext=(0, 9),
            ha='center',
            fontsize=10
        )

    ax.set_xticks(
        x_values
    )

    ax.set_xticklabels(
        configuration_labels,
        fontsize=11
    )

    ax.set_xlabel(
        x_axis_label,
        fontsize=x_label_fontsize,
        labelpad=10
    )

    ax.set_ylabel(
        'Efficiency',
        fontsize=12
    )

    ax.tick_params(
        axis='y',
        labelsize=11
    )

    finite_efficiency = [
        value
        for _label, values in efficiency_lines
        for value in values
        if not pd.isna(value)
    ]

    max_efficiency = (
        max(finite_efficiency)
        if finite_efficiency
        else 1.0
    )

    upper_limit = max(
        1.10,
        max_efficiency + 0.10,
        max_efficiency * 1.10
    )

    ax.set_ylim(
        0,
        upper_limit
    )

    ax.grid(
        axis='y',
        linewidth=0.5,
        alpha=0.35
    )

    ax.legend(
        fontsize=10,
        frameon=True
    )

    fig.savefig(
        'efficiency_matplot.png',
        dpi=400,
        bbox_inches='tight'
    )

    fig.savefig(
        'efficiency_matplot.pdf',
        bbox_inches='tight'
    )

    plt.close(fig)


def print_talp_metrics_csv(
        device_factors,
        host_factors,
        trace_list,
        trace_processes,
        trace_tasks,
        trace_threads,
        trace_mode,
        raw_data):
    """Prints the model factors table in a csv file."""
    global mod_device_factors_doc, mod_host_factors_doc

    delimiter = ','
    file_path = os.path.join(os.getcwd(), 'talp_metrics.csv')

    configuration_labels = _build_hybrid_configuration_labels(
        trace_list,
        trace_processes,
        trace_tasks,
        trace_threads,
        trace_mode,
        raw_data,
    )


    with open(file_path, 'w') as output:
        line = '"Metric"'

        for label in configuration_labels:
            line += delimiter
            line += label

        output.write(line + '\n')

        # HOST metrics
        for mod_key in _talp_host_keys(host_factors, trace_list):
            line = "\"" + mod_host_factors_doc[mod_key] + "\""
            for trace in trace_list:
                line += delimiter
                try:
                    if host_factors[mod_key][trace] == "Non-Avail":
                        line += 'Non-Avail'
                    else:
                        line += '{0:.6f}'.format(host_factors[mod_key][trace])

                except ValueError:
                    line += '{}'.format(host_factors[mod_key][trace])
            output.write(line + '\n')


        # DEVICE metrics
        for mod_key in mod_device_factors_doc:
            line = "\"" + mod_device_factors_doc[mod_key] + "\""
            for trace in trace_list:
                line += delimiter
                try:
                    if device_factors[mod_key][trace] == "Non-Avail":
                        line += 'Non-Avail'
                    else:
                        line += '{0:.6f}'.format(device_factors[mod_key][trace])
                except ValueError:
                    line += '{}'.format(device_factors[mod_key][trace])
            output.write(line + '\n')

    print('')
    print('======== Output File: Device Metrics ========')
    print('Device Metrics written to ' + file_path)


def plots_talp_efficiency_table_matplot(
        trace_list,
        trace_processes,
        trace_tasks,
        trace_threads,
        trace_mode,
        raw_data,
        cmdl_args):

    global mod_host_factors_doc

    file_path = os.path.join(
        os.getcwd(),
        'talp_metrics.csv'
    )

    df = pd.read_csv(file_path)

    metrics = df['Metric'].tolist()

    # Remove completely empty columns.
    df1 = df.dropna(
        axis='columns',
        how='all'
    )

    # Canonical configuration labels are already stored
    # in the CSV column names.
    traces_procs = list(df.keys())[1:]

    list_data = []

    for index, rows in df1.iterrows():
        list_temp = []

        for value in list(rows)[1:]:
            if pd.isna(value) or value == 0.0:
                list_temp.append(np.nan)
            else:
                list_temp.append(
                    safe_float_for_plot(value)
                )

        list_data.append(list_temp)

    list_np = np.array(list_data)

    idx = metrics
    cols = traces_procs

    df_plot = pd.DataFrame(
        list_np,
        index=idx,
        columns=cols
    )

    # Host rows written to talp_metrics.csv (rows that do not apply to
    # any trace are omitted).
    host_labels = set(mod_host_factors_doc.values())
    host_rows = sum(1 for metric in metrics if metric in host_labels)

    caption = _configuration_caption(trace_list, trace_mode)

    _plot_efficiency_heatmap(
        df_plot,
        'efficiency_table_talp_matplot',
        separator_row=host_rows,
        caption=caption
    )

    # Host-only and Device-only tables, e.g. for presentations that
    # focus on one execution domain.
    if 0 < host_rows < len(df_plot):
        _plot_efficiency_heatmap(
            df_plot.iloc[host_rows:],
            'efficiency_table_talp_device_matplot',
            caption=caption
        )
        _plot_efficiency_heatmap(
            df_plot.iloc[:host_rows],
            'efficiency_table_talp_host_matplot',
            caption=caption
        )


# --------------------------------------------------------------
# Device hardware counter metrics (nsys2prv GPU metrics)
#
# Complementary view of the Device: how the GPU resources are exercised
# while the device is active. These metrics are not part of the
# multiplicative Host/Device model.
# --------------------------------------------------------------

# Rows of the efficiency heatmap: the multiplicative SM chain. The other
# metrics are indicators (higher is not always better): they are plotted
# in a separate table without the efficiency colour scale.
DEVICE_HWC_HEATMAP_KEYS = (
    'dev_hwc_sm_utilization',
    'dev_hwc_sm_coverage',
    'dev_hwc_sm_issue_eff',
)

DEVICE_HWC_INDICATOR_KEYS = tuple(
    key for key in mod_device_hwc_factors_doc
    if key not in DEVICE_HWC_HEATMAP_KEYS
)

# Neutral colours of the indicator values, as in the interactive report.
DEVICE_HWC_INDICATOR_FACE = '#e7f0fb'
DEVICE_HWC_INDICATOR_TEXT = '#245887'


def has_device_hwc_metrics(device_hwc_factors, trace_list):
    """True if any trace has GPU hardware counter metrics."""
    if not device_hwc_factors:
        return False
    return any(
        device_hwc_factors[key].get(trace, 'Non-Avail') != 'Non-Avail'
        for key in device_hwc_factors
        for trace in trace_list
    )


def format_device_hwc_value(mod_key, value):
    """Text of a hardware counter metric: % or MHz for the clock."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return '{}'.format(value)
    if math.isnan(number):
        return 'NaN'
    if mod_key == 'dev_hwc_gpc_clock':
        return '{0:.0f}'.format(number)
    return '{0:.2f}%'.format(number)


def print_device_hwc_table(device_hwc_factors, trace_list, trace_processes,
                           trace_tasks, trace_threads, trace_mode, raw_data):
    """Print the Device hardware counter metrics on stdout."""
    configuration_labels = _build_hybrid_configuration_labels(
        trace_list,
        trace_processes,
        trace_tasks,
        trace_threads,
        trace_mode,
        raw_data,
    )

    longest_name = max(len(label) for label in mod_device_hwc_factors_doc.values())
    longest_name = max(longest_name, len('Configuration'))
    value_to_adjust = max(14, max(len(label) for label in configuration_labels) + 1)

    configuration_header = _configuration_header(trace_list, trace_mode)
    longest_name = max(longest_name, len(configuration_header))
    line = configuration_header.rjust(longest_name)
    for label in configuration_labels:
        line += ' | ' + label.rjust(value_to_adjust)

    print('\n Overview of the Device hardware counter metrics (GPU metrics sampled '
          'by Nsight Systems,')
    print(' relative to GPU activity; not part of the Host/Device model):')
    print(''.ljust(len(line), '='))
    print(line)
    print(''.ljust(len(line), '='))

    for mod_key, label in mod_device_hwc_factors_doc.items():
        row = label.ljust(longest_name)
        for trace in trace_list:
            row += ' | ' + format_device_hwc_value(
                mod_key, device_hwc_factors[mod_key][trace]
            ).rjust(value_to_adjust)
        print(row)
        if mod_key == 'dev_hwc_gpu_active':
            print(''.ljust(len(line), '-'))

    print(''.ljust(len(line), '='))
    print('')


def print_device_hwc_metrics_csv(device_hwc_factors, trace_list, trace_processes,
                                 trace_tasks, trace_threads, trace_mode, raw_data):
    """Write the Device hardware counter metrics to device_hwc_metrics.csv.

    The clock is written in MHz; the other metrics in %.
    """
    delimiter = ','
    file_path = os.path.join(os.getcwd(), 'device_hwc_metrics.csv')

    configuration_labels = _build_hybrid_configuration_labels(
        trace_list,
        trace_processes,
        trace_tasks,
        trace_threads,
        trace_mode,
        raw_data,
    )

    with open(file_path, 'w') as output:
        output.write('"Metric"' + ''.join(
            delimiter + label for label in configuration_labels) + '\n')

        for mod_key, label in mod_device_hwc_factors_doc.items():
            line = '"' + label + '"'
            for trace in trace_list:
                value = device_hwc_factors[mod_key][trace]
                line += delimiter
                try:
                    line += '{0:.6f}'.format(value)
                except (TypeError, ValueError):
                    line += '{}'.format(value)
            output.write(line + '\n')

    print('======== Output File: Device Hardware Counter Metrics ========')
    print('Device hardware counter metrics written to ' + file_path)
    print('')


def plots_device_hwc_table_matplot(device_hwc_factors, trace_list, trace_processes,
                                   trace_tasks, trace_threads, trace_mode, raw_data):
    """Heatmap of the SM efficiency chain (efficiency_table_device_hwc_matplot)."""
    configuration_labels = _build_hybrid_configuration_labels(
        trace_list,
        trace_processes,
        trace_tasks,
        trace_threads,
        trace_mode,
        raw_data,
    )

    data = [
        [safe_float_for_plot(device_hwc_factors[key][trace]) for trace in trace_list]
        for key in DEVICE_HWC_HEATMAP_KEYS
    ]

    df_plot = pd.DataFrame(
        np.array(data, dtype=float),
        index=[mod_device_hwc_factors_doc[key] for key in DEVICE_HWC_HEATMAP_KEYS],
        columns=configuration_labels,
    )

    _plot_efficiency_heatmap(df_plot, 'efficiency_table_device_hwc_matplot',
                             caption=_configuration_caption(trace_list, trace_mode))


def plots_device_hwc_indicators_matplot(device_hwc_factors, trace_list,
                                        trace_processes, trace_tasks,
                                        trace_threads, trace_mode, raw_data):
    """Table of the hardware counter indicators (table_device_hwc_indicators_matplot).

    Same layout as the efficiency heatmaps, but with a single neutral
    colour: the indicators are not good or bad on their own.
    """
    configuration_labels = _build_hybrid_configuration_labels(
        trace_list,
        trace_processes,
        trace_tasks,
        trace_threads,
        trace_mode,
        raw_data,
    )

    configuration_labels = add_plot_trace_ids(configuration_labels)

    # Indicators without a value for any trace are not plotted.
    indicator_keys = [
        key for key in DEVICE_HWC_INDICATOR_KEYS
        if any(not np.isnan(safe_float_for_plot(device_hwc_factors[key][trace]))
               for trace in trace_list)
    ]
    if not indicator_keys:
        return

    labels = [mod_device_hwc_factors_doc[key] for key in indicator_keys]
    nrows = len(labels)
    ncols = len(configuration_labels)

    label_width = max(3.4, max(len(label) for label in labels) * 0.12)
    max_header_chars = max(len(label) for label in configuration_labels)
    column_width = max(1.25, max_header_chars * 0.105 + 0.3)

    fig = plt.figure(figsize=(label_width + ncols * column_width + 0.35,
                              max(3.0, nrows * 0.54)))
    grid = fig.add_gridspec(nrows=1, ncols=2,
                            width_ratios=[label_width, ncols * column_width],
                            wspace=0.04)
    label_ax = fig.add_subplot(grid[0, 0])
    ax = fig.add_subplot(grid[0, 1])

    for row, key in enumerate(indicator_keys):
        for col, trace in enumerate(trace_list):
            ax.add_patch(plt.Rectangle(
                (col, row), 1, 1,
                facecolor=DEVICE_HWC_INDICATOR_FACE,
                edgecolor='white',
                linewidth=0.6,
            ))
            ax.text(
                col + 0.5, row + 0.5,
                format_device_hwc_value(key, device_hwc_factors[key][trace]),
                ha='center', va='center', fontsize=12,
                color=DEVICE_HWC_INDICATOR_TEXT,
            )

    ax.set_xlim(0, ncols)
    ax.set_ylim(nrows, 0)
    ax.set_xticks([col + 0.5 for col in range(ncols)])
    ax.set_xticklabels(configuration_labels)
    ax.set_yticks([])
    ax.xaxis.tick_top()
    if max_header_chars > 24:
        header_fontsize = 9
    elif max_header_chars > 18:
        header_fontsize = 10
    else:
        header_fontsize = 11
    ax.tick_params(axis='x', labelsize=header_fontsize, rotation=0, pad=6, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    label_ax.set_ylim(nrows, 0)
    label_ax.set_xlim(0, 1)
    label_ax.axis('off')
    for row, label in enumerate(labels):
        label_ax.text(0.01, row + 0.5, label, fontsize=12, ha='left',
                      va='center', clip_on=False)

    caption = _configuration_caption(trace_list, trace_mode)
    if caption:
        fig.text(0.5, 0.0, caption, ha='center', va='top',
                 fontsize=CONFIGURATION_CAPTION_FONTSIZE)

    fig.savefig('table_device_hwc_indicators_matplot.png', dpi=400,
                bbox_inches='tight')
    fig.savefig('table_device_hwc_indicators_matplot.pdf', bbox_inches='tight')
    plt.close(fig)


def print_omp_talp_metrics_csv(omp_talp_factors, trace_list, trace_processes,
                               trace_tasks, trace_threads, trace_mode):
    """Print isolated OpenMP TALP-style metrics for validation."""
    global mod_omp_factors_doc

    delimiter = ';'
    file_path = os.path.join(os.getcwd(), 'omp_talp_metrics.csv')

    with open(file_path, 'w') as output:
        line = '"Number of processes"'
        for trace in trace_list:
            if trace_mode[trace] == "Detailed+MPI+OpenMP":
                label = "{}({}x{})".format(
                    trace_processes[trace],
                    trace_tasks[trace],
                    trace_threads[trace],
                )
            else:
                label = str(trace_processes[trace])

            line += delimiter + label

        output.write(line + '\n')

        for mod_key in mod_omp_factors_doc:
            line = '"' + mod_omp_factors_doc[mod_key] + '"'

            for trace in trace_list:
                line += delimiter
                value = omp_talp_factors[mod_key][trace]

                try:
                    line += '{0:.6f}'.format(value)
                except (ValueError, TypeError):
                    line += '{}'.format(value)

            output.write(line + '\n')

        output.write('#\n')

    print('')
    print('======== Output File: Isolated OpenMP Metrics ========')
    print('OpenMP TALP-style metrics written to ' + file_path)