#!/usr/bin/env python3

"""Common report data model for BasicAnalysis reports."""

from __future__ import print_function, division


import os
import shutil

from outputpaths import PARAVER_DIR, trace_folder_names

from tracemetadata import (
    NSYS2PRV_MPI_MODE,
    get_execution_mapping,
    is_nsys2prv_mode,
    threads_per_task_uniform,
)
import nsys2prvevents

# Useful Duration of nsys2prv traces (cfgs/nsys2prv/generate_useful_duration_cfg.py).
NSYS2PRV_USEFUL_CFG = "useful_duration_nsys2prv.cfg"
# View of the CUDA call breakdown (Complementary Metrics), from cfgs/nsys2prv.
NSYS2PRV_CUDA_CALLS_CFG = os.path.join(
    os.path.dirname(os.path.realpath(__file__)),
    "cfgs", "nsys2prv", "cuda_calls_by_name_host.cfg")
# Traces with MPI events: the host useful intervals are also outside MPI.
NSYS2PRV_MPI_USEFUL_CFG = "useful_duration_nsys2prv_mpi.cfg"

def build_report(metrics_result,
                 analysis_result,
                 trace_list,
                 trace_processes,
                 trace_tasks,
                 trace_threads,
                 trace_mode,
                 cmdl_args):
    """
    Build a common report model to be consumed by HTML, PDF, and future
    report-generation backends.
    """
    
    output_dir = os.getcwd()

    raw_data = analysis_result.get("raw_data", {})

    report = {
        "general": _build_general(metrics_result, cmdl_args),
        "traces": _build_traces(
            trace_list,
            trace_processes,
            trace_tasks,
            trace_threads,
            trace_mode,
            raw_data,
            getattr(cmdl_args, "simulated_traces", ()),
            getattr(cmdl_args, "inconsistent_simulations", ()),
        ),
        "resources": _build_resources(
            trace_list, output_dir, trace_mode,
            getattr(cmdl_args, "nsys2prv_events", None)),
        "metrics": metrics_result,
        "diagnosis": [],
        "evidence": [],
    }

    return report


def _build_general(metrics_result, cmdl_args):
    return {
        "analysis_kind": metrics_result.get("kind", "unknown"),
        "pop_model": getattr(cmdl_args, "pop_model_to_apply", "unknown"),
    }


def _build_traces(trace_list,
                  trace_processes,
                  trace_tasks,
                  trace_threads,
                  trace_mode,
                  raw_data,
                  simulated_traces=(),
                  inconsistent_simulations=()):
    traces = []

    for index, trace in enumerate(trace_list):
        devices = raw_data.get(
            "count_devices", {}
        ).get(trace, 0)

        gpu_streams = raw_data.get(
            "count_gpu_streams", {}
        ).get(trace, 0)

        gpu_streams_per_rank = raw_data.get(
            "gpu_streams_per_rank", {}
        ).get(trace, 0)

        execution_mapping = get_execution_mapping(
            trace,
            trace_mode.get(trace, "unknown"),
        )

        traces.append({
            "id": index + 1,
            "name": os.path.basename(trace),
            "path": trace,
            "mode": trace_mode.get(trace, "unknown"),
            "processes": trace_processes.get(trace, "unknown"),
            "tasks": trace_tasks.get(trace, "unknown"),
            # Threads of the first task; threads_uniform tells whether all
            # the tasks have the same number (trace header).
            "threads": trace_threads.get(trace, "unknown"),
            "threads_uniform": threads_per_task_uniform(trace),
            "devices": devices,
            "gpu_streams": gpu_streams,
            "gpu_streams_per_rank": gpu_streams_per_rank,
            "mapping": execution_mapping,
            "simulated": trace in simulated_traces,
            "inconsistent": trace in inconsistent_simulations,
        })
     

    return traces



def _strip_trace_extension(trace):
    if trace.endswith(".prv.gz"):
        return trace[:-7]
    if trace.endswith(".prv"):
        return trace[:-4]
    return os.path.splitext(trace)[0]


def _cfgs_report_source_dir():
    return os.path.join(
        os.path.dirname(os.path.realpath(__file__)),
        "cfgs-report"
    )


def _ensure_report_cfg(output_dir, cfg_name):
    """
    Copy the report Paraver cfg into the output directory.

    Source:
        <basicanalysis>/cfgs-report/useful_duration.cfg

    Destination:
        <output_dir>/paraver-cfgs/useful_duration.cfg
    """
    src_dir = _cfgs_report_source_dir()
    src_path = os.path.join(src_dir, cfg_name)

    dst_dir = os.path.join(output_dir, PARAVER_DIR)
    dst_path = os.path.join(dst_dir, cfg_name)

    os.makedirs(dst_dir, exist_ok=True)

    if os.path.exists(src_path):
        shutil.copyfile(src_path, dst_path)
    else:
        # Keep report generation alive, but make the missing cfg explicit.
        with open(dst_path, "w") as f:
            f.write("# Missing source cfg: {}\n".format(src_path))

    return dst_path


def _nsys2prv_useful_cfg(trace, output_dir, event_map=None, mpi=False,
                         folder=None):
    """Write the Useful Duration cfg of an nsys2prv trace, with the event
    codes of its .pcf, to <output_dir>/paraver-cfgs/<trace>/useful_duration.cfg.

    Returns its path, or None if the template is missing or the trace has
    not the kernel or CUDA call events.
    """
    return _nsys2prv_trace_cfg(
        trace, output_dir,
        os.path.join(_cfgs_report_source_dir(), NSYS2PRV_MPI_USEFUL_CFG if mpi
                     else NSYS2PRV_USEFUL_CFG),
        "useful_duration", event_map, folder=folder)


def _nsys2prv_cuda_calls_cfg(trace, output_dir, event_map=None, folder=None):
    """Write the CUDA calls by name view of an nsys2prv trace (Host threads,
    one colour per call; the cfg of the CUDA call breakdown), with the event
    codes of its .pcf, to
    <output_dir>/paraver-cfgs/<trace>/cuda_calls_by_name.cfg. Returns its
    path, or None."""
    def open_timeline(text):
        # The paramedir cfg only needs the table; in Paraver the timeline
        # shows when the calls happen (one colour per call).
        return (text.replace("window_open false", "window_open true", 1)
                .replace("window_height 114", "window_height 300", 1))

    return _nsys2prv_trace_cfg(
        trace, output_dir, NSYS2PRV_CUDA_CALLS_CFG, "cuda_calls_by_name",
        event_map, transform=open_timeline, folder=folder)


def _nsys2prv_trace_cfg(trace, output_dir, template, suffix, event_map=None,
                        transform=None, folder=None):
    """Write the cfg template with the event codes of the .pcf of an
    nsys2prv trace to <output_dir>/paraver-cfgs/<trace>/<suffix>.cfg (folder:
    the folder name of the trace, see outputpaths.trace_folder_names).

    Returns its path, or None if the template is missing or the trace has
    not the events of the cfg.
    """
    pcf = _strip_trace_extension(trace) + ".pcf"
    if not os.path.exists(template) or not os.path.exists(pcf):
        return None

    try:
        resolution = nsys2prvevents.resolve_events(pcf, event_map)
    except (OSError, ValueError):
        return None
    codes = {
        nsys2prvevents.ALL_EVENTS[name].code: found.code
        for name, found in resolution.items()
    }

    with open(template) as cfg_file:
        text = cfg_file.read()
    if any(codes.get(code, code) is None
           for code in nsys2prvevents.cfg_reference_codes(text)):
        return None

    dst_dir = os.path.join(output_dir, PARAVER_DIR,
                           folder or trace_folder_names([trace])[trace])
    os.makedirs(dst_dir, exist_ok=True)
    dst_path = os.path.join(dst_dir, "{}.cfg".format(suffix))
    with open(dst_path, "w") as out:
        text = nsys2prvevents.rewrite_cfg(text, codes)
        out.write(transform(text) if transform else text)
    return dst_path


def _build_resources(trace_list, output_dir, trace_mode=None, event_map=None):
    resources = []

    cfg_path = _ensure_report_cfg(output_dir, "useful_duration.cfg")
    folders = trace_folder_names(trace_list)

    for trace in trace_list:
        base = _strip_trace_extension(trace)

        # nsys2prv traces have no states: their own Useful Duration cfg.
        overview_cfg = cfg_path
        cuda_calls_cfg = None
        if trace_mode and is_nsys2prv_mode(trace_mode.get(trace, "")):
            overview_cfg = (
                _nsys2prv_useful_cfg(
                    trace, output_dir, event_map,
                    mpi=trace_mode.get(trace) == NSYS2PRV_MPI_MODE,
                    folder=folders[trace])
                or cfg_path)
            cuda_calls_cfg = _nsys2prv_cuda_calls_cfg(
                trace, output_dir, event_map, folder=folders[trace])

        resources.append({
            "trace": trace,
            "prv": trace,
            "pcf": base + ".pcf",
            "row": base + ".row",
            "overview_cfg": overview_cfg,
            "cuda_calls_cfg": cuda_calls_cfg,
            "cfgs": [],
            "images": [],
        })

    return resources