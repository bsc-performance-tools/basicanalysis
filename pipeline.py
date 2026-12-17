#!/usr/bin/env python3

"""Shared pipeline helpers for BasicAnalysis."""

from __future__ import print_function, division

import io
import subprocess
from collections import OrderedDict
from contextlib import redirect_stdout

import hybridmetrics
from iometrics import add_io_metrics, print_io_metrics_csv, print_io_request_sizes_csv, print_io_files_csv, print_io_access_pattern_csv
import plots
import reportdata
from report import build_analysis_context, build_report_model
import html_to_pdf
import os
from tracemetadata import is_host_gpu_mode, is_nsys2prv_mode
from simulatedtraces import (clear_simulated_metrics,
                             find_inconsistent_simulations,
                             inconsistent_simulation_warnings)
from nsys2prvmetrics import create_device_hwc_factors, comm_kernels_by_trace
import gpuassessment
from scaling import (describe_detected, describe_domains, describe_scaling,
                     workload_table)
from comparison import (
    get_programming_model,
    is_comparison_mode,
    print_comparison_info,
)

from simplemetrics import (
    compute_model_factors,
    print_efficiency_table,
    print_mod_factors_csv,
    print_mod_factors_table,
    print_other_metrics_csv,
    print_other_metrics_table,
    plots_efficiency_table_matplot,
    plots_modelfactors_matplot,
    plots_speedup_matplot,
    print_omp_talp_metrics_csv,
)

# optional dependency flags
error_import_pandas = False
error_import_seaborn = False
error_import_matplotlib = False
error_import_scipy = False
error_import_numpy = False

error_import_plotly = False

error_import_interactiveplots = False
# Reason the interactive report cannot be generated (e.g. a missing
# package such as plotly or yaml), shown to the user.
error_import_interactiveplots_reason = ''

try:
    import interactiveplots
    import comparisonreport
except ImportError as error:
    error_import_interactiveplots = True
    error_import_interactiveplots_reason = str(error)


def print_interactive_report_unavailable():
    """Explain why the interactive HTML report is skipped."""
    print('Plotly/interactiveplots module not available ({}). '
          'Skipping interactive HTML report.'.format(
              error_import_interactiveplots_reason))


try:
    import plotly.graph_objects as go
except ImportError:
    error_import_plotly = True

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

try:
    import scipy.optimize
except ImportError:
    error_import_scipy = True

try:
    import numpy
except ImportError:
    error_import_numpy = True


def count_hybrid_traces(trace_list, trace_mode):
    """Count traces that should use the hybrid metrics path."""
    trace_metrics = 0
    for trace in trace_list:
        if trace_mode[trace].startswith("Detailed+MPI+"):
            trace_metrics += 1
    return trace_metrics


def compute_metrics(analysis_result, trace_list, trace_processes, trace_tasks,
                    trace_threads, trace_mode, cmdl_args, trace_metrics):
    """Compute either hybrid or simple metrics."""
    raw_data = analysis_result["raw_data"]
    list_mpi_procs_count = analysis_result["list_mpi_procs_count"]
    io_data = analysis_result.get("io_data") or {}

    # Traces with different programming models are always compared
    # with the hybrid metrics, which cover every MPI-based model.
    comparison = is_comparison_mode(trace_list, trace_mode)

    if comparison and cmdl_args.metrics != 'hybrid':
        print("==INFO== Traces use different programming models: "
              "hybrid metrics are used for the comparison.")

    # GPU without MPI uses the Host/Device model of the hybrid metrics
    # with the TALP-style metrics; the classic model keeps the simple
    # (flattened) metrics.
    host_gpu = (
        cmdl_args.metrics == 'hybrid'
        and cmdl_args.pop_model_to_apply == 'talp'
        and any(is_host_gpu_mode(trace_mode[trace]) for trace in trace_list)
    )

    if (cmdl_args.metrics == 'hybrid' and trace_metrics > 0) or comparison or host_gpu:
        (
            mod_factors,
            mod_factors_scale_plus_io,
            hybrid_factors,
            hyb_comm_omp_factors,
            other_metrics,
            device_factors,
            host_factors,
            omp_talp_factors,
            scaling_info,
        ) = hybridmetrics.compute_model_factors(
                raw_data,
                trace_list,
                trace_processes,
                trace_mode,
                list_mpi_procs_count,
                cmdl_args,
            )

        add_io_metrics(other_metrics, raw_data, io_data, trace_list)
        kernel_launch_config = gpuassessment.create_kernel_launch_config(
            raw_data, trace_list)

        return _without_simulated_metrics(raw_data, {
            "kind": "hybrid",
            "mod_factors": mod_factors,
            "mod_factors_scale_plus_io": mod_factors_scale_plus_io,
            "hybrid_factors": hybrid_factors,
            "hyb_comm_omp_factors": hyb_comm_omp_factors,
            "other_metrics": other_metrics,
            "device_factors": device_factors,
            "host_factors": host_factors,
            "omp_talp_factors": omp_talp_factors,
            "device_hwc_factors": create_device_hwc_factors(raw_data, trace_list),
            "device_work_factors": gpuassessment.create_device_work_factors(
                raw_data, trace_list, scaling_info),
            "work_ratio_factors": gpuassessment.create_work_ratio_factors(
                raw_data, trace_list, scaling_info),
            "kernel_pct_factors": gpuassessment.create_kernel_pct_factors(
                raw_data, trace_list),
            "sm_groups_factors": gpuassessment.create_sm_group_factors(
                raw_data, trace_list,
                create_device_hwc_factors(raw_data, trace_list)),
            "sm_group_states": {
                trace: gpuassessment.sm_group_state(raw_data, trace)
                for trace in trace_list},
            "host_calls_factors": gpuassessment.create_host_calls_factors(
                raw_data, trace_list),
            "host_offload_factors":
                gpuassessment.create_host_offload_factors(
                    raw_data, trace_list, host_factors),
            "host_call_breakdown": gpuassessment.create_host_call_breakdown(
                raw_data, trace_list),
            "device_comm_breakdown":
                gpuassessment.create_device_comm_breakdown(raw_data, trace_list),
            "comm_kernels": comm_kernels_by_trace(raw_data, trace_list),
            "kernel_launch_config": kernel_launch_config,
            "kernel_scaling": gpuassessment.create_kernel_scaling(
                kernel_launch_config, trace_list),
            "gpu_usage_factors": gpuassessment.create_gpu_usage_factors(
                raw_data, trace_list),
            "gpu_distribution": gpuassessment.create_gpu_distribution(
                raw_data, trace_list),
            "gpu_imbalance": gpuassessment.create_gpu_imbalance(
                raw_data, trace_list, kernel_launch_config),
            "gpu_time": gpuassessment.create_gpu_time(raw_data, trace_list),
            "mpi_gpu_states": gpuassessment.create_mpi_gpu_states(
                raw_data, trace_list),
            # Complementary Metrics: nsys2prv or Extrae view.
            "nsys2prv": any(is_nsys2prv_mode(trace_mode.get(trace, ""))
                            for trace in trace_list),
            "scaling_info": scaling_info,
        }, trace_list, trace_mode, cmdl_args)


    (mod_factors, 
    mod_factors_scale_plus_io, 
    other_metrics, 
    omp_talp_factors,
    scaling_info,
    ) = compute_model_factors(
        raw_data,
        trace_list,
        trace_processes,
        trace_mode,
        list_mpi_procs_count,
        cmdl_args,
    )

    add_io_metrics(other_metrics, raw_data, io_data, trace_list)

    return _without_simulated_metrics(raw_data, {
        "kind": "simple",
        "mod_factors": mod_factors,
        "mod_factors_scale_plus_io": mod_factors_scale_plus_io,
        "other_metrics": other_metrics,
        "omp_talp_factors": omp_talp_factors,
        "device_hwc_factors": create_device_hwc_factors(raw_data, trace_list),
        "scaling_info": scaling_info,
    }, trace_list, trace_mode, cmdl_args)


def _without_simulated_metrics(raw_data, metrics_result, trace_list, trace_mode,
                               cmdl_args):
    """Mark the metrics that Dimemas simulated traces cannot give."""
    simulated = getattr(cmdl_args, "simulated_traces", ())
    if simulated:
        inconsistent = find_inconsistent_simulations(trace_list, simulated, raw_data)
        cmdl_args.inconsistent_simulations = set(inconsistent)
        for line in inconsistent_simulation_warnings(inconsistent):
            print(line)
        clear_simulated_metrics(metrics_result, trace_list, trace_mode, simulated,
                                inconsistent)
    return metrics_result


def print_scaling_info(scaling_info, raw_data=None):
    """Print the scaling model used by the analysis."""

    if (
        scaling_info is None
        or not scaling_info.has_scaling_analysis
    ):
        return

    detected = describe_detected(scaling_info)

    selected, selection = describe_scaling(scaling_info)

    ##print("")
    print("Scaling model:")
    print("  Detected scaling : {}".format(detected))
    print("  Scaling used     : {}".format(selected))
    print("  Selection        : {}".format(selection))

    for domain, used, domain_selection in describe_domains(scaling_info):
        print("  {:<17}: {} ({})".format(
            domain + " scaling", used, domain_selection))

    if (scaling_info.workload_ratios is not None
            or scaling_info.domain_modes):
        columns, rows = workload_table(scaling_info, raw_data=raw_data)
        rows = [(os.path.basename(trace), cells) for trace, cells in rows]
        print("  Workload ratio per trace (reference: first trace):")
        width = max(len(trace) for trace, _cells in rows)
        print("    {:<{w}}".format("Trace", w=width) + "".join(
            "  {:>14}".format(column) for column in columns))
        for trace, cells in rows:
            print("    {:<{w}}".format(trace, w=width) + "".join(
                "  {:>14}".format(
                    "{:g}".format(ratio) if ratio is not None else "weak")
                for _value, ratio, _source in cells))
        sources = [
            "{}: {}".format(column, cells_source)
            for column, cells_source in zip(
                columns, [cell[2] for cell in rows[0][1]])
        ]
        print("    Source: " + "; ".join(sources))

    print("")

def generate_reports(metrics_result, analysis_result, trace_list, trace_processes,
                     trace_tasks, trace_threads, trace_mode, cmdl_args):
    """Generate tables and CSV files."""
    raw_data = analysis_result["raw_data"]

    scaling_info = metrics_result.get("scaling_info")
    print_scaling_info(scaling_info, raw_data)

    comparison = is_comparison_mode(trace_list, trace_mode)
    if comparison:
        print_comparison_info(trace_list, trace_mode)

    if metrics_result["kind"] == "hybrid":
        mod_factors = metrics_result["mod_factors"]
        mod_factors_scale_plus_io = metrics_result["mod_factors_scale_plus_io"]
        hybrid_factors = metrics_result["hybrid_factors"]
        hyb_comm_omp_factors = metrics_result["hyb_comm_omp_factors"]
        other_metrics = metrics_result["other_metrics"]
        device_factors = metrics_result["device_factors"]
        host_factors = metrics_result["host_factors"]
        omp_talp_factors = metrics_result["omp_talp_factors"]

        hybridmetrics.print_other_metrics_table(
            other_metrics,
            trace_list,
            trace_processes,
            trace_tasks,
            trace_threads,
            trace_mode,
            raw_data,
        )

        hybridmetrics.print_other_metrics_csv(other_metrics, trace_list, trace_processes)
        print_io_metrics_csv(other_metrics, trace_list, trace_processes)
        print_io_request_sizes_csv(other_metrics, trace_list)
        print_io_files_csv(other_metrics, trace_list)
        print_io_access_pattern_csv(other_metrics, trace_list)
        
        # MPI+GPU and GPU without MPI share the Host/Device model.
        is_mpi_gpu = (
            trace_mode[trace_list[0]] in (
                "Detailed+MPI+CUDA",
                "Detailed+MPI+HIP",
            )
            or is_host_gpu_mode(trace_mode[trace_list[0]])
        )

        if comparison:
            hybridmetrics.print_comparison_table(
                mod_factors,
                hybrid_factors,
                device_factors,
                host_factors,
                other_metrics,
                trace_list,
                trace_processes,
                trace_tasks,
                trace_threads,
                trace_mode,
                raw_data,
            )
        elif (cmdl_args.pop_model_to_apply == 'talp') and is_mpi_gpu:
            hybridmetrics.print_talp_metrics_csv(
                device_factors,
                host_factors,
                trace_list,
                trace_processes,
                trace_tasks,
                trace_threads,
                trace_mode,
                raw_data,
            )

            hybridmetrics.print_mod_factors_table_talp(
                mod_factors,
                other_metrics,
                mod_factors_scale_plus_io,
                hybrid_factors,
                device_factors,
                host_factors,
                trace_list,
                trace_processes,
                trace_tasks,
                trace_threads,
                trace_mode,
                raw_data,
            )

            # GPU hardware counters (nsys2prv traces with GPU metrics).
            device_hwc_factors = metrics_result.get("device_hwc_factors")
            if hybridmetrics.has_device_hwc_metrics(device_hwc_factors, trace_list):
                hybridmetrics.print_device_hwc_table(
                    device_hwc_factors,
                    trace_list,
                    trace_processes,
                    trace_tasks,
                    trace_threads,
                    trace_mode,
                    raw_data,
                )
                hybridmetrics.print_device_hwc_metrics_csv(
                    device_hwc_factors,
                    trace_list,
                    trace_processes,
                    trace_tasks,
                    trace_threads,
                    trace_mode,
                    raw_data,
                )

            # GPU assessment metrics: Scaling work, percentages over kernel
            # time and Host time split (Complementary Metrics view).
            for name in ('gpu_usage', 'device_work', 'kernel_pct',
                         'sm_groups', 'host_calls', 'host_offload'):
                factors = metrics_result.get(name + "_factors")
                if gpuassessment.has_metrics(factors, trace_list):
                    for printer in (gpuassessment.print_table,
                                    gpuassessment.print_csv):
                        printer(name, factors, trace_list, trace_processes,
                                trace_tasks, trace_threads, trace_mode,
                                raw_data)
            if metrics_result.get("host_call_breakdown"):
                gpuassessment.print_call_breakdown_csv(
                    metrics_result["host_call_breakdown"], trace_list,
                    hybridmetrics._build_hybrid_configuration_labels(
                        trace_list, trace_processes, trace_tasks,
                        trace_threads, trace_mode, raw_data))
            if metrics_result.get("device_comm_breakdown"):
                comm_labels = hybridmetrics._build_hybrid_configuration_labels(
                    trace_list, trace_processes, trace_tasks, trace_threads,
                    trace_mode, raw_data)
                gpuassessment.print_device_comm_breakdown_table(
                    metrics_result["device_comm_breakdown"], trace_list,
                    comm_labels)
                gpuassessment.print_device_comm_breakdown_csv(
                    metrics_result["device_comm_breakdown"], trace_list,
                    comm_labels)
            if metrics_result.get("kernel_launch_config"):
                gpuassessment.print_kernel_launch_config_csv(
                    metrics_result["kernel_launch_config"], trace_list,
                    hybridmetrics._build_hybrid_configuration_labels(
                        trace_list, trace_processes, trace_tasks,
                        trace_threads, trace_mode, raw_data))
            if metrics_result.get("kernel_scaling"):
                gpuassessment.print_kernel_scaling_csv(
                    metrics_result["kernel_scaling"], trace_list,
                    hybridmetrics._build_hybrid_configuration_labels(
                        trace_list, trace_processes, trace_tasks,
                        trace_threads, trace_mode, raw_data))
            if metrics_result.get("gpu_distribution"):
                gpuassessment.print_gpu_distribution_csv(
                    metrics_result["gpu_distribution"], trace_list,
                    hybridmetrics._build_hybrid_configuration_labels(
                        trace_list, trace_processes, trace_tasks,
                        trace_threads, trace_mode, raw_data))
            if metrics_result.get("gpu_imbalance"):
                gpuassessment.print_gpu_imbalance_csv(
                    metrics_result["gpu_imbalance"], trace_list,
                    hybridmetrics._build_hybrid_configuration_labels(
                        trace_list, trace_processes, trace_tasks,
                        trace_threads, trace_mode, raw_data))
        else:
            hybridmetrics.print_mod_factors_table(
                mod_factors, other_metrics, mod_factors_scale_plus_io,
                hybrid_factors, hyb_comm_omp_factors, device_factors,
                trace_list, trace_processes, trace_tasks, trace_threads,
                trace_mode, raw_data, cmdl_args
            )
            hybridmetrics.print_efficiency_table(
                mod_factors,
                hybrid_factors,
                hyb_comm_omp_factors,
                trace_list,
                trace_processes,
                trace_tasks,
                trace_threads,
                trace_mode,
                raw_data,
                cmdl_args,
            )

        hybridmetrics.print_mod_factors_csv(mod_factors, hybrid_factors, trace_list, trace_processes,trace_mode)

        if comparison:
            hybridmetrics.print_comparison_csv(
                mod_factors,
                hybrid_factors,
                device_factors,
                host_factors,
                trace_list,
                trace_processes,
                trace_tasks,
                trace_threads,
                trace_mode,
                raw_data,
            )

        if any(
            trace_mode[trace] == "Detailed+MPI+OpenMP"
            for trace in trace_list
        ):
            hybridmetrics.print_omp_talp_metrics_csv(
                omp_talp_factors,
                trace_list,
                trace_processes,
                trace_tasks,
                trace_threads,
                trace_mode
            )
        
        return

    mod_factors = metrics_result["mod_factors"]
    mod_factors_scale_plus_io = metrics_result["mod_factors_scale_plus_io"]
    other_metrics = metrics_result["other_metrics"]
    omp_talp_factors = metrics_result["omp_talp_factors"]


    print_other_metrics_table(other_metrics, trace_list, trace_processes, trace_mode)
    print_other_metrics_csv(other_metrics, trace_list, trace_processes)
    print_io_metrics_csv(other_metrics, trace_list, trace_processes)
    print_io_request_sizes_csv(other_metrics, trace_list)
    print_io_files_csv(other_metrics, trace_list)
    print_io_access_pattern_csv(other_metrics, trace_list)
    print_mod_factors_table(mod_factors, other_metrics, mod_factors_scale_plus_io, trace_list, trace_processes, trace_mode)
    print_mod_factors_csv(mod_factors, trace_list, trace_processes)

    if any(
        trace_mode[trace] == "Detailed+OpenMP"
        for trace in trace_list
    ):
        print_omp_talp_metrics_csv(
            omp_talp_factors,
            trace_list,
            trace_processes
        )
    
    print_efficiency_table(mod_factors, trace_list, trace_processes, trace_tasks,trace_threads)


def can_plot_tables():
    """Check whether matplotlib-based table plotting is available."""
    return not (error_import_numpy or error_import_pandas or error_import_matplotlib or error_import_seaborn)


def can_plot_lineal():
    """Check whether line plotting is available."""
    return not (error_import_numpy or error_import_scipy)


def generate_hybrid_plots(metrics_result, analysis_result, report,
                            report_model, trace_list, trace_processes,
                            trace_tasks, trace_threads,trace_mode,
                            cmdl_args):
    """Generate plots for hybrid metrics."""
    raw_data = analysis_result["raw_data"]
    mod_factors = metrics_result["mod_factors"]
    hybrid_factors = metrics_result["hybrid_factors"]

    # Efficiency-table, model-factor and speedup plots assume a single
    # programming model. They are not produced when comparing models.
    comparison = is_comparison_mode(trace_list, trace_mode)
    if comparison:
        print('Comparison of programming models: efficiency-table and '
              'scaling plots are not generated.')

    error_plot_table = False
    if not can_plot_tables():
        print('Numpy/Pandas/Matplotlib/Seaborn modules not available. '
              'Skipping efficiency table plotting with python.')
        if len(trace_list) > 1 and not comparison:
            out_ver_gnuplot = subprocess.check_output(["gnuplot", "--version"])
            if 'gnuplot 5.' not in str(out_ver_gnuplot):
                print('It requires gnuplot version 5.0 or higher. '
                      'Skipping efficiency table and lineal plotting with gnuplot.')
            else:
                try:
                    output_gnuplot_g = subprocess.check_output(["gnuplot", "efficiency_table_global.gp"])
                    output_gnuplot_h = subprocess.check_output(["gnuplot", "efficiency_table_hybrid.gp"])
                except Exception:
                    print(output_gnuplot_g)
                    print(output_gnuplot_h)
        error_plot_table = True

    # MPI+GPU and GPU without MPI share the Host/Device model.
    is_mpi_gpu = (
        trace_mode[trace_list[0]] in (
            "Detailed+MPI+CUDA",
            "Detailed+MPI+HIP",
        )
        or is_host_gpu_mode(trace_mode[trace_list[0]])
    )    

    if not error_plot_table:
        if comparison:
            pass  # Efficiency-table plots assume a single programming model.
        elif (cmdl_args.pop_model_to_apply == 'talp') and is_mpi_gpu:
            hybridmetrics.plots_talp_efficiency_table_matplot(
                trace_list, trace_processes, trace_tasks, trace_threads, trace_mode, raw_data, cmdl_args
            )

            device_hwc_factors = metrics_result.get("device_hwc_factors")
            if hybridmetrics.has_device_hwc_metrics(device_hwc_factors, trace_list):
                hybridmetrics.plots_device_hwc_table_matplot(
                    device_hwc_factors, trace_list, trace_processes, trace_tasks,
                    trace_threads, trace_mode, raw_data
                )
                hybridmetrics.plots_device_hwc_indicators_matplot(
                    device_hwc_factors, trace_list, trace_processes, trace_tasks,
                    trace_threads, trace_mode, raw_data
                )
        else:
            hybridmetrics.plots_efficiency_table_matplot(
                trace_list, trace_processes, trace_tasks, trace_threads, trace_mode, cmdl_args
            )

        if not error_import_interactiveplots and comparison:
            comparisonreport.plot_comparison_interactive_report(
                metrics_result,
                report,
                report_model,
                trace_list,
                trace_mode,
                build_model_group_reports(
                    analysis_result,
                    trace_list,
                    trace_processes,
                    trace_tasks,
                    trace_threads,
                    trace_mode,
                    cmdl_args,
                ),
            )
        elif not error_import_interactiveplots:           
            interactiveplots.plot_basicanalysis_interactive_report(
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

        else:
            print_interactive_report_unavailable()

        if len(trace_list) > 1 and not comparison:
            if cmdl_args.pop_model_to_apply == 'classic':
                hybridmetrics.plots_modelfactors_matplot(
                    trace_list, trace_processes, trace_tasks, trace_threads, trace_mode, cmdl_args
                )
            hybridmetrics.plots_speedup_matplot(
                trace_list, trace_processes, trace_tasks, trace_threads, trace_mode, raw_data, cmdl_args
            )

    error_plot_lineal = False
    if not can_plot_lineal():
        print('Scipy/NumPy module not available. Skipping lineal plotting.')
        error_plot_lineal = True

    if not error_plot_lineal:
        if (len(trace_list) > 1 and not comparison
                and cmdl_args.pop_model_to_apply == 'classic'):
            plots.plot_hybrid_metrics(
                mod_factors,
                hybrid_factors,
                trace_list,
                trace_processes,
                trace_tasks,
                trace_threads,
                trace_mode,
                raw_data,
                cmdl_args,
            )
    if len(trace_list) == 1 and (cmdl_args.pop_model_to_apply == 'classic'):
        subprocess.check_output(["rm", "efficiency_table_global.gp"])
        subprocess.check_output(["rm", "efficiency_table_hybrid.gp"])


def generate_simple_plots(metrics_result, analysis_result, report,
                            report_model, trace_list, trace_processes,
                            trace_tasks, trace_threads, trace_mode,
                            cmdl_args):
    """Generate plots for simple metrics."""
    mod_factors = metrics_result["mod_factors"]

    error_plot_table = False
    if not can_plot_tables():
        print('Numpy/Pandas/Matplotlib/Seaborn modules not available. '
              'Skipping efficiency table plotting with python.')
        if len(trace_list) > 1:
            out_ver_gnuplot = subprocess.check_output(["gnuplot", "--version"])
            if 'gnuplot 5.' not in str(out_ver_gnuplot):
                print('It requires gnuplot version 5.0 or higher. '
                      'Skipping efficiency table and lineal plotting with gnuplot.')
            else:
                try:
                    output_gnuplot = subprocess.check_output(["gnuplot", "efficiency_table.gp"])
                except Exception:
                    print(output_gnuplot)
        error_plot_table = True

    if not error_plot_table:
        plots_efficiency_table_matplot(trace_list, trace_processes, trace_tasks, trace_threads, cmdl_args,
                                       trace_mode=trace_mode)
        if not error_import_interactiveplots:
            interactiveplots.plot_basicanalysis_interactive_report(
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

        else:
            print_interactive_report_unavailable()

        if len(trace_list) > 1:
            plots_modelfactors_matplot(
                trace_list, trace_mode, trace_processes, trace_tasks, trace_threads, cmdl_args
            )

    error_plot_lineal = False
    if not can_plot_lineal():
        print('Scipy/NumPy module not available. Skipping lineal plotting.')
        error_plot_lineal = True

    if not error_plot_lineal:
        if len(trace_list) > 1:
            plots.plot_simple_metrics(mod_factors, trace_list, trace_processes, trace_mode, cmdl_args)
            plots_speedup_matplot(trace_list, trace_processes, trace_tasks, trace_threads, cmdl_args,
                                  trace_mode=trace_mode)

    if len(trace_list) == 1:
        subprocess.check_output(["rm", "efficiency_table.gp"])


def build_report_models(metrics_result, analysis_result, trace_list,
                        trace_processes, trace_tasks, trace_threads,
                        trace_mode, cmdl_args):
    """Build the report data, analysis context and semantic report model."""

    report = reportdata.build_report(
        metrics_result,
        analysis_result,
        trace_list,
        trace_processes,
        trace_tasks,
        trace_threads,
        trace_mode,
        cmdl_args,
    )

    # Phase 2: build and validate the new semantic report model in parallel.
    # The existing report dictionary continues to feed interactiveplots.py, so
    # report output and behavior remain unchanged during this integration step.
    analysis_context = build_analysis_context(
        report,
        raw_data=analysis_result.get("raw_data", {}),
        scaling_info=metrics_result.get("scaling_info"),
    )

    report_model = build_report_model(analysis_context)
    report_model.validate()

    return report, analysis_context, report_model


def build_model_group_reports(analysis_result, trace_list, trace_processes,
                              trace_tasks, trace_threads, trace_mode,
                              cmdl_args):
    """Build the standard interactive report of each programming model.

    Used when comparing programming models. The traces of each model are
    analyzed as an independent set: metrics (including scaling between
    traces of the same model) are recomputed for the group, so each report
    matches a standalone analysis of those traces.

    Returns:
        list of {"model", "traces", "html"}, in trace order.
    """
    groups = OrderedDict()
    for trace in trace_list:
        groups.setdefault(
            get_programming_model(trace_mode[trace]), []
        ).append(trace)

    model_reports = []

    for model, group in groups.items():
        # Group metrics are not printed: the terminal and CSV outputs
        # describe the comparison of all traces.
        with redirect_stdout(io.StringIO()):
            group_metrics = compute_metrics(
                analysis_result,
                group,
                trace_processes,
                trace_tasks,
                trace_threads,
                trace_mode,
                cmdl_args,
                count_hybrid_traces(group, trace_mode),
            )

            group_report, _, group_report_model = build_report_models(
                group_metrics,
                analysis_result,
                group,
                trace_processes,
                trace_tasks,
                trace_threads,
                trace_mode,
                cmdl_args,
            )

            group_html = interactiveplots.build_basicanalysis_interactive_report_html(
                group_metrics,
                analysis_result,
                group_report,
                group_report_model,
                group,
                trace_processes,
                trace_tasks,
                trace_threads,
                trace_mode,
                cmdl_args,
            )

        model_reports.append({
            "model": model,
            "traces": group,
            "html": group_html,
        })

    return model_reports


def generate_plots(
    metrics_result,
    analysis_result,
    trace_list,
    trace_processes,
    trace_tasks,
    trace_threads,
    trace_mode,
    cmdl_args,
):
    """Generate all plots."""

    report, analysis_context, report_model = build_report_models(
        metrics_result,
        analysis_result,
        trace_list,
        trace_processes,
        trace_tasks,
        trace_threads,
        trace_mode,
        cmdl_args,
    )

    if cmdl_args.debug:
        print("==DEBUG== Report data model created")
        print("==DEBUG== Report traces:", len(report["traces"]))

        for trace_info in analysis_context.traces:
            print(
                "==DEBUG== Semantic mapping:",
                trace_info.trace_id,
                trace_info.mapping,
            )

        for trace_info in report["traces"]:
            print(
                "==DEBUG== Report mapping:",
                trace_info["id"],
                trace_info.get("mapping"),
            )

        print("==DEBUG== Report resources:", len(report["resources"]))
        print(
            "==DEBUG== Semantic report sections:",
            len(list(report_model.iter_sections())),
        )

        # Temporary Phase 3.1 integration validation
        overview = report_model.get_section("overview")

        mapping_section = report_model.get_section(
            "execution-mapping"
        )

        if mapping_section is not None:
            print("==DEBUG== Execution Mapping section:")

            for item in mapping_section.payload:
                print(
                    "==DEBUG== ",
                    item.trace_id,
                    item.mapping,
                )

        print("\n==DEBUG== Overview section")
        print("==DEBUG== Section ID:", overview.section_id)
        print("==DEBUG== Section type:", overview.section_type)

        print("==DEBUG== Overview children:")
        for child in overview.children:
            print(
                "==DEBUG==  ",
                child.section_id,
                child.section_type,
            )

        print("==DEBUG== General metrics:")
        for metric in overview.payload.general_metrics:
            print(
                "==DEBUG==  ",
                metric.metric_id,
                [
                    (value.trace_id, value.value)
                    for value in metric.values
                ],
            )

        scalability = report_model.get_section(
            "scalability-analysis"
        )

        if scalability is not None:
            scaling_info = scalability.payload.scaling_info

            print("==DEBUG== Scaling detected:", scaling_info.detected)
            print("==DEBUG== Scaling selected:", scaling_info.selected)
            print(
                "==DEBUG== Scaling selection mode:",
                scaling_info.selection_mode,
            )
            print(
                "==DEBUG== Scaling overridden:",
                scaling_info.overridden,
            )


    if metrics_result["kind"] == "hybrid":
        generate_hybrid_plots(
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
    else:
        generate_simple_plots(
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
    

