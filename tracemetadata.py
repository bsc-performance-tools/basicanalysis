#!/usr/bin/env python3

"""Functions to extract metadata information from each trace."""

from __future__ import print_function, division
import os
from outputpaths import data_path
import time
import sys
import math
import re
import fnmatch
import gzip
import multiprocessing
import threading
from multiprocessing import Process
import re
from collections import defaultdict, Counter
from typing import Dict, Tuple, List, Optional

from scaling import build_workload_map, has_workload
from simulatedtraces import (find_overwritten_inputs, is_simulated_trace,
                             simulated_trace_warnings)


TARGET_PAIR_BURST = "40000018:2"
# Byte markers used in PCF files
PCF_SAMPLING = b'    30000'
PCF_MPI = b'   500000'
PCF_PTHREADS = b'   610000'
PCF_OMP = b'   60000'
PCF_OMP_EXCLUDE = b'   60000019'
# OpenMP set/get num threads: Extrae can declare them without any other OpenMP
# event; they do not make it an OpenMP trace.
OMP_NUM_THREADS_CODES = (60000030, 60000031)
PCF_CUDA_1 = b'   630000'
PCF_CUDA_2 = b'   631000'
PCF_CUDA_3 = b'   632000'
PCF_OMPSS = b'   9200001'
PCF_OPENCL_1 = b'   642000'
PCF_OPENCL_2 = b'   6400001'
PCF_OPENCL_3 = b'   641000'
PCF_HIP = b'   635000'

# Regex patterns for trace fallback detection
RX_MPI = re.compile(rb'\n2:\w+:\w+:[1-4]:1:\w+:50000\w\w\w:')
RX_OMP = re.compile(rb'\n2:\w+:\w+:[1-3]:[1-3]:\w+:60000018:')
RX_CUDA = re.compile(rb'\n2:\w+:\w+:[1-3]:[1-3]:\w+:630\w\w\w\w\w:')
RX_PTHREADS = re.compile(rb'\n2:\w+:\w+:[1-3]:[1-3]:\w+:610000\w\w:')
RX_OMPSS = re.compile(rb'\n2:\w+:\w+:[1-3]:[1-3]:\w+:9200001:')
RX_OPENCL = re.compile(rb'\n2:\w+:\w+:[1-3]:[1-3]:\w+:64\w\w\w\w\w\w:')
RX_HIP = re.compile(rb'\n2:\w+:\w+:[1-3]:[1-3]:\w+:635\w{5}:')
# The same runtimes (MPI, OpenMP, CUDA, Pthreads, OmpSs, OpenCL, HIP) in any
# task and thread.
RX_ANY_THREAD = tuple(
    re.compile(rb'\n2:\w+:\w+:\w+:\w+:\w+:(?:\w+:\w+:)*?' + code + rb':')
    for code in (rb'50000\w\w\w', rb'60000018', rb'63[0-2]\w{5}',
                 rb'610000\w\w', rb'9200001', rb'64\w{6}', rb'635\w{5}'))


def get_traces_from_args(cmdl_args):
    """Filters the given list to extract traces, i.e. matching *.prv and sorts
    the traces in ascending order based on the number of processes in the trace.
    Excludes all files other than *.prv and *.prv.gz.
    Dimemas simulated traces are accepted: they are recognized by their content
    (see simulatedtraces) and stored in cmdl_args.simulated_traces.
    Returns list of trace paths and dictionary with the number of processes.
    """

    def get_processes(prv_file):
        return trace_processes[prv_file], trace_tasks[prv_file], trace_threads[prv_file]

    trace_list = [x for x in cmdl_args.trace_list if (fnmatch.fnmatch(x, '*.prv') or fnmatch.fnmatch(x, '*.prv.gz'))]
    if not trace_list:
        print('==Error== could not find any traces matching "', ' '.join(cmdl_args.trace_list))
        sys.exit(1)

    # Workload values are matched with the traces as given by the user.
    build_workload_map(cmdl_args, trace_list)

    trace_processes = dict()
    trace_tasks = dict()
    trace_threads = dict()
    trace_mode = dict()
    trace_task_per_node = dict()

    trace_list_temp = []
    trace_list_removed = []
    for trace in trace_list:
        if float(os.path.getsize(trace)/1024/1024) < float(cmdl_args.max_trace_size):
            trace_list_temp.append(trace)
        else:
            trace_list_removed.append(trace)

    if len(trace_list_temp) < 1:
        print('==Error== All traces exceed the maximum size (', cmdl_args.max_trace_size, 'MiB)')
        for trace_upper in trace_list_removed:
            print(trace_upper)
        sys.exit(1)

    print("Running modelfactors.py for the following traces list:")
    trace_list = trace_list_temp
    for trace in trace_list:
        print(trace)

    if len(trace_list_removed) > 0:
        print("\nFollowing traces were excluded to be analyzed (size >", cmdl_args.max_trace_size, "MiB): ")
        for trace in trace_list_removed:
            print(trace)

    print('\nExtracting metadata from the traces list.')
    # This part could be parallelized
    # t1 = time.perf_counter()

    for trace in trace_list:
        trace_processes[trace], trace_tasks[trace], trace_threads[trace] = get_num_processes(trace,cmdl_args)

    if cmdl_args.order_traces == 'yes' and has_workload(cmdl_args):
        # With a user-defined workload, the user decides the reference
        # (the first trace) and the order of the values.
        print('\nWorkload given: the traces keep the command-line order; '
              'the first trace is the reference.')
    elif cmdl_args.order_traces == 'yes':
        trace_list = sorted(trace_list, key=get_processes)

    t1 = time.perf_counter()
    jobs = []
    manager = multiprocessing.Manager()
    trace_mode = manager.dict()
    for trace in trace_list:
        p_act = Process(target=get_trace_mode, args=(trace, cmdl_args, trace_mode))
        jobs.append(p_act)
        p_act.start()

    for p in jobs:
        p.join()

    t2 = time.perf_counter()

    print('Successfully Metadata Extraction in {0:.1f} seconds.\n'.format(t2 - t1))

    #trace_list_wo_sampling = []
    #for trace in trace_list:
    #    if trace_mode[trace] != 'Sampling':
    #        trace_list_wo_sampling.append(trace)
    #    else:
    #        print("WARNING!!! Modelfactors does not compute metrics for Sampling tracing mode")
    #       print("Trace ", trace, " excluded from the analysis")

    #trace_list = trace_list_wo_sampling
    #if len(trace_list) == 0:
    #    print("All traces were excluded from the analysis")
    #    print("Finishing execution without metrics calculation")
    #    sys.exit(1)

    for trace in trace_list:
        trace_task_per_node[trace] = get_task_per_node(trace)

        # nsys2prv: the execution units are the host threads and GPU streams
        # of the processes with GPU streams (the GPU hardware-metrics threads
        # and the processes without streams are not considered).
        if is_nsys2prv_mode(trace_mode[trace]):
            from nsys2prvmetrics import get_nsys2prv_resources
            resources = get_nsys2prv_resources(trace)
            if resources is not None:
                (trace_processes[trace], trace_tasks[trace],
                 trace_threads[trace]) = resources
           
    simulated = set(trace for trace in trace_list if is_simulated_trace(trace))
    cmdl_args.simulated_traces = simulated

    if not getattr(cmdl_args, 'skip_simulation', False):
        clashes = find_overwritten_inputs(trace_list, trace_processes, simulated)
        if clashes:
            for sim_trace, trace in clashes:
                print('==Error== the ideal simulation of', trace,
                      'would overwrite the input trace', sim_trace)
            print('==Error== analyze these traces in separate runs, rename the '
                  'simulated trace, or use -skip-simul.')
            sys.exit(1)

    print("Starting Analysis for the following sorted traces list:")
    print_overview(trace_list, trace_processes, trace_tasks, trace_threads, trace_mode, trace_task_per_node)
    for line in simulated_trace_warnings(trace_list, trace_mode, simulated):
        print(line)
    if simulated:
        print()
    check_supported_models(trace_list, trace_mode)
    return trace_list, trace_processes, trace_tasks, trace_threads, trace_task_per_node, trace_mode


def _read_header_line(prv_file):
    """Return the '#Paraver' header line of a .prv or .prv.gz trace."""
    opener = gzip.open if prv_file.endswith(".prv.gz") else open
    with opener(prv_file, 'rt') as tracefile:
        for line in tracefile:
            if line.startswith("#Paraver"):
                return line.rstrip('\n')
    raise ValueError(f"Paraver header not found in {prv_file}")


# Header after the date: <time>[_<unit>]:<nodes>[(<cpus>)]:<n_appl>:<appl>...
# where the first application is <n_tasks>[:](<threads>:<node>,...).
# Extrae writes '1:4(1:1,...)'; nsys2prv writes '0:1:2:(1:1,6:1)', with
# 0 nodes, no CPU list and a ':' before the task list.
_HEADER_RE = re.compile(
    r"^#Paraver \([^)]*\):[^:]+:(?P<nodes>\d+)(?:\((?P<cpus>[^)]*)\))?"
    r":(?P<n_appl>\d+):(?P<n_tasks>\d+):?\((?P<tasks>[^)]*)\)"
)


def parse_trace_header(prv_file):
    """Parse the resources and the first application of the trace header.

    Returns a dict with:
      nodes:            number of nodes declared in the header (may be 0)
      cpus_per_node:    list with the CPUs of each node (may be empty)
      tasks:            number of tasks of the first application
      threads_per_task: list with the threads of each task
      node_per_task:    list with the node of each task
    """
    line = _read_header_line(prv_file)
    match = _HEADER_RE.match(line)
    if not match:
        raise ValueError(f"Unsupported Paraver header in {prv_file}: {line[:200]}")

    cpus = match.group('cpus')
    task_entries = [t.split(':') for t in match.group('tasks').split(',') if t]

    return {
        'nodes': int(match.group('nodes')),
        # Dimemas writes a trailing comma in the CPU list: '8(8,8,)'.
        'cpus_per_node': [int(c) for c in cpus.split(',') if c] if cpus else [],
        'tasks': int(match.group('n_tasks')),
        'threads_per_task': [int(t[0]) for t in task_entries],
        'node_per_task': [int(t[1]) for t in task_entries],
    }


def threads_per_task_uniform(prv_file):
    """Whether all the tasks (MPI ranks) of the trace header have the same
    number of threads. True when the header cannot be read."""
    try:
        threads = parse_trace_header(prv_file)['threads_per_task']
    except (OSError, ValueError):
        return True
    return len(set(threads)) <= 1


def get_num_processes(prv_file, cmdl_args):
    """Gets the number of processes in a trace from the trace header.
    Please note: return value needs to be integer because this function is also
    used as sorting key.
    """
    if cmdl_args.debug:
        print("Trace File ", prv_file)

    header = parse_trace_header(prv_file)
    total_procs = sum(header['threads_per_task'])
    threads = header['threads_per_task'][0]

    return int(total_procs), int(header['tasks']), int(threads)


def get_tasks_threads(prv_file):
    """Gets the tasks and the maximum threads per task from the .prv file.
      """
    header = parse_trace_header(prv_file)
    return int(header['tasks']), int(max(header['threads_per_task']))


def get_task_per_node(prv_file):
    """Gets the number of processes and nodes in a trace from the 
    corresponding .prv or .row file. If .row exists, tasks and nodes
     are taken from row; otherwise, they are taken from .prv.
    """
    if prv_file.endswith(".prv.gz"):
        row_path = prv_file[:-7] + '.row'
    else:
        row_path = prv_file[:-4] + '.row'

    tasks = 0
    nodes = 1
    if os.path.exists(row_path):
        with open(row_path) as tracefile:
            for line in tracefile:
                if "LEVEL CPU SIZE" in line:
                    tasks = int(line[15:])
                if "LEVEL NODE SIZE" in line:
                    nodes = int(line[15:])
        if tasks == 0:
            # No LEVEL CPU section (e.g. nsys2prv): use the header tasks.
            tasks = parse_trace_header(prv_file)['tasks']
        return int(math.ceil(int(tasks) / max(int(nodes), 1)))

    header = parse_trace_header(prv_file)
    if header['cpus_per_node']:
        return int(header['cpus_per_node'][0])
    return int(header['tasks'])

def human_readable(size, precision=1):
    """Converts a given size in bytes to the value in human readable form."""
    suffixes = ['B', 'KB', 'MB', 'GB', 'TB']
    suffixIndex = 0
    while size > 1024 and suffixIndex < 4:
        suffixIndex += 1
        size = size / 1024.0
    return "%.*f%s" % (precision, size, suffixes[suffixIndex])


def print_overview(trace_list, trace_processes, trace_tasks, trace_threads, trace_mode, trace_task_per_node):
    """Prints an overview of the traces that will be processed."""
    #print('Running', os.path.basename(__file__), 'for the following traces:')

    file_path = data_path('traces_metadata.txt')
    with open(file_path, 'w') as output:
        for index, trace in enumerate(trace_list):
            line = '[' + str(index+1) + '] ' + trace

            line += ', ' + str(trace_processes[trace]) \
                    + '(' + str(trace_tasks[trace]) + 'x' + str(trace_threads[trace]) + ')' + ' processes'
            line += ', ' + str(trace_task_per_node[trace]) + ' tasks per node'
            line += ', ' + human_readable(os.path.getsize(trace))
            line += ', ' + str(trace_mode[trace]) + ' mode'
            print(line)
            output.write(line + '\n')

    print('======== Output Files: Traces metadata ========')
    print('Traces metadata written to ' + file_path)
    print('')


def get_device_count(prv_file):
    """Gets the count of *node+device* from row files.
    Now we distinguish devices by node too:
      CUDA-D1.S1-as04r1b15  -> as04r1b15:D1
      CUDA-D1.S1-as04r1b16  -> as04r1b16:D1
    """
    row_file = True

    if prv_file[-4:] == ".prv":
        if os.path.exists(prv_file[:-4] + '.row'):
            tracefile = open(prv_file[:-4] + '.row')
        else:
            tracefile = prv_file[:-4]
            row_file = False
    elif prv_file[-7:] == ".prv.gz":
        if os.path.exists(prv_file[:-7] + '.row'):
            tracefile = open(prv_file[:-7] + '.row')
        else:
            tracefile = prv_file[:-7]
            row_file = False

    devices = set()
    if row_file:
        # NEW: capture both D# and node from lines like:
        #   CUDA-D1.S2-as04r1b15
        #        ^^^       ^^^^^
        #        D1        as04r1b15
        pattern = re.compile(r"CUDA-(D\d+)\.[^-]*-([^\s]+)")
        for line in tracefile:
            match = pattern.search(line)
            if match:
                dev  = match.group(1)   # e.g. "D1"
                node = match.group(2)   # e.g. "as04r1b15"
                key = f"{node}:{dev}"   # unique per node+device
                devices.add(key)
    else:
        print(".row file is needed to obtain the count of devices.")

    if row_file:
        tracefile.close()
    return len(devices)

def _iter_thread_section_lines(prv_file):
    """Yield stripped lines belonging to the LEVEL THREAD section."""
    in_threads = False

    if prv_file[-4:] == ".prv":
        tracefile = prv_file[:-4] + '.row'
    elif prv_file[-7:] == ".prv.gz":
        tracefile = prv_file[:-7] + '.row'
    
    with open(tracefile, "r", encoding="utf-8") as f:
        for raw in f:
            s = raw.strip()
            if s.startswith("LEVEL THREAD SIZE"):
                in_threads = True
                continue
            if not in_threads:
                continue
            if s.startswith("LEVEL "):  # next section (safety)
                break
            if s:  # skip empty
                yield s


def _parse_row_cpu_nodes(prv_file: str) -> Dict[int, str]:
    """
    Parse LEVEL CPU section from the .row file associated with prv_file.

    Returns:
        { cpu_index: node_name }
    """
    row_file = prv_file[:-4] + ".row" if prv_file.endswith(".prv") else prv_file[:-7] + ".row"

    cpu_to_node: Dict[int, str] = {}
    in_cpu_section = False
    cpu_index = 0

    with open(row_file) as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue

            if line.startswith("LEVEL CPU SIZE"):
                in_cpu_section = True
                cpu_index = 0
                continue

            if in_cpu_section and line.startswith("LEVEL "):
                break

            if not in_cpu_section:
                continue

            cpu_index += 1

            # Examples:
            #   1.as07r1b02
            #   01.as07r4b27
            if "." in line:
                _, node = line.split(".", 1)
                cpu_to_node[cpu_index] = node.strip()

    return cpu_to_node


def _node_from_thread_label(thread_label: str, cpu_to_node: Dict[int, str]) -> Optional[str]:
    """
    From:
        THREAD 1.3.1
    infer:
        task_idx = 3
    and return the node for that task.
    """
    m = re.match(r"^THREAD\s+(\d+)\.(\d+)\.(\d+)\s*$", thread_label)
    if not m:
        return None

    task_idx = int(m.group(2))
    return cpu_to_node.get(task_idx)


def _representative_mapping_value(values):
    """
    Return a representative value for a per-node/per-resource mapping.

    Returns:
        None -> no mapping information available
        int  -> uniform mapping
        -1   -> non-uniform mapping
    """

    values = list(values)

    if not values:
        return None

    if len(set(values)) == 1:
        return values[0]

    return -1


def _get_host_mapping_from_row(prv_file):
    """
    Extract Host execution placement from the .row hierarchy.

    Host execution contexts are rows of the form:

        THREAD application.task.thread

    The LEVEL THREAD and LEVEL CPU sections are interpreted
    positionally to associate each Host thread with a node.

    Returns:
        {
            "ranks_by_node": {
                node: {task_ids},
            },
            "threads_by_rank": {
                task_id: count,
            },
            "threads_by_node": {
                node: count,
            },
            "nodes": {node_names},
        }
    """

    cpu_to_node = _parse_row_cpu_nodes(prv_file)

    ranks_by_node = defaultdict(set)
    threads_by_rank = defaultdict(int)
    threads_by_node = defaultdict(int)
    nodes = set()

    position = 0

    thread_re = re.compile(
        r"^THREAD\s+(\d+)\.(\d+)\.(\d+)\s*$"
    )

    for line in _iter_thread_section_lines(prv_file):
        position += 1

        node = cpu_to_node.get(position)

        if node is not None:
            nodes.add(node)

        match = thread_re.match(line)

        # Ignore GPU execution objects here.
        if match is None:
            continue

        task_id = int(match.group(2))

        threads_by_rank[task_id] += 1

        if node is not None:
            ranks_by_node[node].add(task_id)
            threads_by_node[node] += 1

    return {
        "ranks_by_node": dict(ranks_by_node),
        "threads_by_rank": dict(threads_by_rank),
        "threads_by_node": dict(threads_by_node),
        "nodes": nodes,
    }


def get_execution_mapping(prv_file, trace_mode):
    """
    Extract a representative execution mapping from a Paraver trace.

    The function summarizes how execution resources are distributed
    across nodes. Only fields meaningful for the detected programming
    model are populated.

    Values:
        None -> not applicable or unavailable
        -1   -> non-uniform mapping
        int  -> uniform mapping value

    Returns:
        {
            "nodes": ...,
            "mpi_ranks_per_node": ...,
            "threads_per_rank": ...,
            "threads_per_node": ...,
            "gpus_per_node": ...,
            "gpu_streams_per_node": ...,
            "streams_per_gpu": ...,
        }
    """

    mapping = {
        "nodes": None,
        "mpi_ranks_per_node": None,
        "threads_per_rank": None,
        "threads_per_node": None,
        "gpus_per_node": None,
        "gpu_streams_per_node": None,
        "streams_per_gpu": None,
    }

    # --------------------------------------------------
    # Check .row availability
    # --------------------------------------------------

    if is_nsys2prv_mode(trace_mode):
        from nsys2prvmetrics import get_nsys2prv_execution_mapping
        return get_nsys2prv_execution_mapping(prv_file)

    if prv_file.endswith(".prv"):
        row_file = prv_file[:-4] + ".row"

    elif prv_file.endswith(".prv.gz"):
        row_file = prv_file[:-7] + ".row"

    else:
        return mapping

    if not os.path.exists(row_file):
        return mapping

    # --------------------------------------------------
    # Programming-model classification
    # --------------------------------------------------

    mode_parts = str(trace_mode).split("+")

    has_mpi = "MPI" in mode_parts

    has_gpu = (
        "CUDA" in mode_parts
        or "HIP" in mode_parts
    )

    has_cpu_second_level = (
        has_mpi
        and not has_gpu
        and any(
            runtime in mode_parts
            for runtime in (
                "OpenMP",
                "Pthreads",
                "OmpSs",
            )
        )
    )

    # --------------------------------------------------
    # Host mapping
    # --------------------------------------------------

    host_mapping = _get_host_mapping_from_row(
        prv_file
    )

    nodes = host_mapping["nodes"]

    if nodes:
        mapping["nodes"] = len(nodes)

    # --------------------------------------------------
    # MPI ranks per node
    # --------------------------------------------------

    if has_mpi:
        ranks_per_node = [
            len(rank_ids)
            for rank_ids
            in host_mapping["ranks_by_node"].values()
        ]

        mapping["mpi_ranks_per_node"] = (
            _representative_mapping_value(
                ranks_per_node
            )
        )

    # --------------------------------------------------
    # CPU second-level runtime
    #
    # MPI+OpenMP / MPI+Pthreads / MPI+OmpSs
    # --------------------------------------------------

    if has_cpu_second_level:

        threads_per_rank = list(
            host_mapping["threads_by_rank"].values()
        )

        mapping["threads_per_rank"] = (
            _representative_mapping_value(
                threads_per_rank
            )
        )

        threads_per_node = list(
            host_mapping["threads_by_node"].values()
        )

        mapping["threads_per_node"] = (
            _representative_mapping_value(
                threads_per_node
            )
        )

    # --------------------------------------------------
    # GPU mapping
    # --------------------------------------------------

    if has_gpu:

        device_mapping = get_device_stream_id_mapping(
            prv_file
        )

        devices_by_node = defaultdict(int)
        streams_by_node = defaultdict(int)
        streams_per_device = []

        for device_key, device_info in (
            device_mapping.items()
        ):
            try:
                node, _device = device_key.split(
                    ":",
                    1
                )
            except ValueError:
                continue

            stream_count = int(device_info[0])

            devices_by_node[node] += 1
            streams_by_node[node] += stream_count
            streams_per_device.append(
                stream_count
            )

        mapping["gpus_per_node"] = (
            _representative_mapping_value(
                devices_by_node.values()
            )
        )

        mapping["gpu_streams_per_node"] = (
            _representative_mapping_value(
                streams_by_node.values()
            )
        )

        mapping["streams_per_gpu"] = (
            _representative_mapping_value(
                streams_per_device
            )
        )

    return mapping


# --------------------------------------------------------------
# GPU programming models without MPI.
#
# The host side has no MPI level. These traces use the Host/Device
# model with the TALP-style metrics (--pop_model_to_apply talp).
# --------------------------------------------------------------

# --------------------------------------------------------------
# Traces generated with nsys2prv (NVIDIA Nsight Systems).
#
# They are analyzed with their own configurations. Without MPI events
# they use the Host/Device model of GPU applications without MPI; with
# the MPI events of nsys2prv -t mpi_event_trace (Extrae codes
# 50000001-50000005), the MPI+CUDA model.
# --------------------------------------------------------------

# First part of the trace mode, as 'Detailed' or 'Burst' in Extrae traces.
NSYS2PRV_TOOL = 'nsys2prv'
NSYS2PRV_MPI_MODE = 'nsys2prv+MPI+CUDA'

HOST_GPU_MODES = (
    'Detailed+CUDA',
    'Detailed+HIP',
    'nsys2prv+CUDA',
)

MPI_GPU_MODES = (
    'Detailed+MPI+CUDA',
    'Detailed+MPI+HIP',
    NSYS2PRV_MPI_MODE,
)


def is_mpi_gpu_mode(mode):
    """Return True for MPI+GPU programming models (Extrae or nsys2prv)."""
    return mode in MPI_GPU_MODES


def is_mpi_hybrid_mode(mode):
    """Return True for MPI combined with a second runtime (MPI+OpenMP,
    MPI+CUDA, ...), from Extrae or nsys2prv: the hybrid model with an MPI
    level and a level of the second runtime."""
    return str(mode).startswith('Detailed+MPI+') or mode == NSYS2PRV_MPI_MODE


def mpi_second_runtime(mode):
    """Name of the runtime combined with MPI (OpenMP, CUDA, ...)."""
    mode = str(mode)
    return mode[mode.index('MPI+') + len('MPI+'):] if 'MPI+' in mode else ''


def is_mpi_cuda_mode(mode):
    """Return True for MPI+CUDA traces (Extrae or nsys2prv)."""
    return mode in ('Detailed+MPI+CUDA', NSYS2PRV_MPI_MODE)


def is_host_gpu_mode(mode):
    """Return True for GPU programming models without MPI."""
    return mode in HOST_GPU_MODES


def is_nsys2prv_mode(mode):
    """Return True for traces generated with nsys2prv."""
    return str(mode).split('+')[0] == NSYS2PRV_TOOL


# Programming models without a performance model in BasicAnalysis: a GPU
# runtime together with a host-threading runtime (e.g. MPI+OpenMP+CUDA,
# MPI+Pthreads+CUDA, OpenMP+CUDA). Their metrics would mix the Hybrid and
# Heterogeneous models without a defined decomposition.
_GPU_RUNTIMES = ('CUDA', 'HIP', 'OpenCL')
_HOST_THREADING_RUNTIMES = ('OpenMP', 'Pthreads', 'OmpSs')


def unsupported_model(mode):
    """Return why a trace mode has no performance model, or None."""
    runtimes = str(mode).split('+')[1:]
    gpu = [runtime for runtime in runtimes if runtime in _GPU_RUNTIMES]
    threading = [runtime for runtime in runtimes if runtime in _HOST_THREADING_RUNTIMES]
    if gpu and threading:
        return ('a GPU runtime ({}) together with a host-threading runtime ({})'
                .format(', '.join(gpu), ', '.join(threading)))
    return None


def check_supported_models(trace_list, trace_mode):
    """Stop before computing when a trace has no performance model."""
    unsupported = [(trace, unsupported_model(trace_mode[trace]))
                   for trace in trace_list]
    unsupported = [(trace, reason) for trace, reason in unsupported if reason]
    if not unsupported:
        return
    print('==ERROR== BasicAnalysis has no performance model for the programming '
          'model of these traces:')
    for trace, reason in unsupported:
        print('            {}'.format(trace))
        print('              Trace mode: {} ({})'.format(trace_mode[trace], reason))
    print('          The metrics are not computed. Supported GPU models: CUDA or HIP, '
          'with or without MPI,')
    print('          without a CPU threading runtime (OpenMP, Pthreads, OmpSs).')
    sys.exit(1)


def nsys2prv_display_mode(mode):
    """Trace mode shown for an nsys2prv trace: only the tool when CUDA is the
    only runtime (nsys2prv traces are CUDA traces), and the tool with all the
    runtimes when there are more (nsys2prv+MPI+CUDA)."""
    return NSYS2PRV_TOOL if mode == 'nsys2prv+CUDA' else str(mode)


def print_trace_mode_header(line_trace_mode, trace_mode_labels):
    """Print the trace mode of the stdout efficiency table.

    When all the traces share it, it is printed once ("Trace mode: MPI+CUDA")
    instead of a row that repeats it in every column."""
    if trace_mode_labels and len(set(trace_mode_labels)) == 1:
        print('Trace mode: ' + trace_mode_labels[0])
    else:
        print(line_trace_mode)


# nsys2prv thread with the sampled GPU hardware metrics: Metrics GPU0.
NSYS2PRV_METRICS_LABEL_RE = re.compile(r"^Metrics GPU\d+\s*$")


# --------------------------------------------------------------
# GPU stream labels in the LEVEL THREAD section of a .row file.
# Shared by device and stream counting so both recognize the
# same formats.
# --------------------------------------------------------------

# New format: GPU_<uuid>.<stream>
GPU_UUID_LABEL_RE = re.compile(r"^GPU_([^.]+)(?:\.(\d+))?\s*$")

# Legacy format: CUDA-D1.S2-as04r1b15 (HIP: HIP-D1.S2-nid006767)
CUDA_LEGACY_LABEL_RE = re.compile(r"^(?:CUDA|HIP)-(D\d+)\.[^-]*-([^\s]+)\s*$")

# New Extrae generic GPU format: GPU-D1.S2
GPU_DEVICE_LABEL_RE = re.compile(r"^GPU-(D\d+)\.S(\d+)\s*$")


def is_gpu_stream_label(label) -> bool:
    """Return True if a .row thread label identifies a GPU stream."""
    label = str(label).strip()
    return any(
        regex.match(label)
        for regex in (
            GPU_UUID_LABEL_RE,
            CUDA_LEGACY_LABEL_RE,
            GPU_DEVICE_LABEL_RE,
        )
    )


def get_device_stream_id_mapping(
    prv_file,
    start_id: int = 1,
    pad: int = 3
) -> Dict[str, Tuple[int, List[str]]]:
    """
    Supports three row formats:

    Legacy CUDA / HIP:
        CUDA-D1.S1-as07r1b02
        HIP-D1.S1-nid006767
        -> as07r1b02:D1

    UUID-based:
        GPU_a2f80454.1
        -> as07r4b27:a2f80454

    Generic Extrae GPU:
        GPU-D1.S1
        -> <node>:D1
        where <node> is obtained positionally from LEVEL CPU.
    """
    THREAD_RE = re.compile(r"^THREAD\s+\d+\.\d+\.\d+\s*$")
    GPU_RE = GPU_UUID_LABEL_RE
    CUDA_RE = CUDA_LEGACY_LABEL_RE
    GPU_DEVICE_RE = GPU_DEVICE_LABEL_RE

    dev_to_ids: Dict[str, List[str]] = defaultdict(list)
    next_id = start_id

    cpu_to_node = _parse_row_cpu_nodes(prv_file)
    current_thread = None

    def fmt(n: int) -> str:
        return str(n).zfill(pad)

    for s in _iter_thread_section_lines(prv_file):
        s = s.strip()

        if THREAD_RE.match(s):
            current_thread = s
            _ = fmt(next_id)  # THREAD line consumes an ID
            next_id += 1
            continue

        # --------------------------------------------------------
        # New UUID-based format:
        #   GPU_a2f80454.1
        # Node is inferred from the current THREAD line.
        # --------------------------------------------------------
        m_gpu = GPU_RE.match(s)
        if m_gpu:
            gpu_uuid = m_gpu.group(1)

            # LEVEL THREAD and LEVEL CPU are positional.
            # The current GPU object corresponds to entry next_id
            # in LEVEL CPU.
            node = cpu_to_node.get(next_id)

            if node is not None:
                key = f"{node}:{gpu_uuid}"
                dev_to_ids[key].append(fmt(next_id))

            next_id += 1
            continue


        # New Extrae format:
        # GPU-D1.S2
        m_gpu_device = GPU_DEVICE_RE.match(s)
        if m_gpu_device:
            dev = m_gpu_device.group(1)  # D1

            # LEVEL CPU and LEVEL THREAD are positional.
            node = cpu_to_node.get(next_id)

            if node is not None:
                key = f"{node}:{dev}"
                dev_to_ids[key].append(fmt(next_id))

            next_id += 1
            continue

        # --------------------------------------------------------
        # Legacy format:
        #   CUDA-D1.S2-as04r1b15
        # Node is encoded directly in the CUDA label.
        # --------------------------------------------------------
        m_cuda = CUDA_RE.match(s)
        if m_cuda:
            dev = m_cuda.group(1)   # D1
            node = m_cuda.group(2)  # as04r1b15

            key = f"{node}:{dev}"
            dev_to_ids[key].append(fmt(next_id))

            next_id += 1
            continue

    out: Dict[str, Tuple[int, List[str]]] = {}

    def dev_sort_key(k: str):
        node, dev = k.split(":", 1)

        # Legacy devices: D1, D2, ...
        if re.match(r"^D\d+$", dev):
            return (node, 0, int(dev[1:]))

        # UUID devices
        return (node, 1, dev)

    for key in sorted(dev_to_ids.keys(), key=dev_sort_key):
        ids_sorted = sorted(dev_to_ids[key], key=lambda x: int(x))
        out[key] = (len(ids_sorted), ids_sorted)

    return out


def _open_trace_text(prv_file):
    """Open .prv or .prv.gz as text."""
    if prv_file.endswith(".prv"):
        return open(prv_file, "rt")
    if prv_file.endswith(".prv.gz"):
        return gzip.open(prv_file, "rt")
    raise ValueError(f"Unsupported trace format: {prv_file}")


def _open_trace_binary(prv_file):
    """Open .prv or .prv.gz as binary stream."""
    if prv_file.endswith(".prv"):
        return open(prv_file, "rb")
    if prv_file.endswith(".prv.gz"):
        return gzip.open(prv_file, "rb")
    raise ValueError(f"Unsupported trace format: {prv_file}")


def _detect_burst_mode(prv_file):
    """
    Detect Burst mode by scanning event pairs in the trace.
    Returns 'Burst' or 'Detailed'.
    """
    with _open_trace_text(prv_file) as tracefile:
        for line in tracefile:
            line_splitted = line.split(":")
            if line_splitted[0] != "2" or len(line_splitted) <= 6:
                continue

            values = line_splitted[6:]
            for i in range(0, len(values) - 1, 2):
                if values[i] == "40000018" and values[i + 1].strip() == "2":
                    return "Burst"

    return "Detailed"


def _detect_mode_from_pcf(file_pcf, base_mode):
    """
    Detect trace programming model from .pcf file.
    Returns a mode string like:
    'Sampling'
    'Detailed+MPI+CUDA'
    'Burst+MPI+OpenMP'
    """
    # The spaces between the first column and the code change: four in Extrae,
    # one or three in nsys2prv versions and in the .pcf rewritten by tools
    # that cut or filter traces. So take the codes, written as in Extrae.
    from nsys2prvevents import parse_pcf_event_types
    types = b''.join(b'\n0    %d ' % code
                     for code, _label in parse_pcf_event_types(file_pcf)
                     if code not in OMP_NUM_THREADS_CODES)
    return _runtimes_of_event_types(types, base_mode)


def _runtimes_of_event_types(mm, base_mode):
    """Trace mode from the event types of a .pcf (bytes)."""
    mode_trace = base_mode

    if base_mode != NSYS2PRV_TOOL and mm.find(PCF_SAMPLING) != -1:
        return 'Sampling'

    has_mpi = mm.find(PCF_MPI) != -1
    has_pthreads = mm.find(PCF_PTHREADS) != -1
    has_omp = (mm.find(PCF_OMP) != -1 and
               mm.find(PCF_OMP_EXCLUDE) != mm.find(PCF_OMP))
    has_cuda = (mm.find(PCF_CUDA_1) != -1 or
                mm.find(PCF_CUDA_2) != -1 or
                mm.find(PCF_CUDA_3) != -1)
    has_hip = mm.find(PCF_HIP) != -1
    has_ompss = mm.find(PCF_OMPSS) != -1
    has_opencl = (mm.find(PCF_OPENCL_1) != -1 or
                  mm.find(PCF_OPENCL_2) != -1 or
                  mm.find(PCF_OPENCL_3) != -1)

    if has_mpi:
        mode_trace += '+MPI'
    if has_pthreads:
        mode_trace += '+Pthreads'
    elif has_omp:
        mode_trace += '+OpenMP'

    if has_cuda:
        mode_trace += '+CUDA'
    if has_ompss:
        mode_trace += '+OmpSs'
    if has_opencl:
        mode_trace += '+OpenCL'
    if has_hip:
        mode_trace += '+HIP'

    return mode_trace


def _detect_mode_from_trace_streaming(prv_file, base_mode, chunk_size=8 * 1024 * 1024, overlap=1024,
                                      any_thread=False):
    """
    Fallback detection from the trace itself.
    Reads .prv/.prv.gz in chunks instead of loading the whole file.
    any_thread: the events can be in any task and thread (nsys2prv: MPI and
    CUDA are called from threads with any number).
    """
    rx_mpi, rx_omp, rx_cuda, rx_pthreads, rx_ompss, rx_opencl, rx_hip = (
        RX_ANY_THREAD if any_thread else
        (RX_MPI, RX_OMP, RX_CUDA, RX_PTHREADS, RX_OMPSS, RX_OPENCL, RX_HIP))

    mode_trace = base_mode

    found_mpi = False
    found_omp = False
    found_cuda = False
    found_pthreads = False
    found_ompss = False
    found_opencl = False
    found_hip = False

    tail = b''

    with _open_trace_binary(prv_file) as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break

            data = tail + chunk

            if not found_mpi and rx_mpi.search(data):
                found_mpi = True
            if not found_omp and rx_omp.search(data):
                found_omp = True
            if not found_cuda and rx_cuda.search(data):
                found_cuda = True
            if not found_pthreads and rx_pthreads.search(data):
                found_pthreads = True
            if not found_ompss and rx_ompss.search(data):
                found_ompss = True
            if not found_opencl and rx_opencl.search(data):
                found_opencl = True
            if not found_hip and rx_hip.search(data):
                found_hip = True

            if (found_mpi and found_omp and found_cuda and found_pthreads and
                    found_ompss and found_opencl and found_hip):
                break

            tail = data[-overlap:]

    if found_mpi:
        mode_trace += '+MPI'
    if found_pthreads:
        mode_trace += '+Pthreads'
    elif found_omp:
        mode_trace += '+OpenMP'

    if found_cuda:
        mode_trace += '+CUDA'
    if found_ompss:
        mode_trace += '+OmpSs'
    if found_opencl:
        mode_trace += '+OpenCL'
    if found_hip:
        mode_trace += '+HIP'

    return mode_trace


# Event labels written by nsys2prv and never by Extrae (Extrae labels
# 63000001 as "CUDA memory transfer" and has no NCCL event).
NSYS2PRV_PCF_LABELS = (
    b'CUDA memcpy kernel',
    b'NCCL kernel',
)


def is_nsys2prv_pcf(file_pcf):
    """Return True if the .pcf file was generated by nsys2prv.

    nsys2prv traces have no state records, so their .pcf has no STATES
    section (Extrae always writes one), and they use event labels that
    Extrae does not use.
    """
    with open(file_pcf, 'rb') as pcf:
        content = pcf.read()

    has_states = re.search(rb'^STATES\s*$', content, re.MULTILINE) is not None
    if has_states:
        return False

    if any(label in content for label in NSYS2PRV_PCF_LABELS):
        return True

    # Newer or older nsys2prv versions may rename these events: look for the
    # label patterns of the nsys2prv events (nsys2prvevents.FIXED_EVENTS).
    from nsys2prvevents import FIXED_EVENTS, parse_pcf_event_types
    patterns = [re.compile(spec.pattern, re.IGNORECASE)
                for name, spec in FIXED_EVENTS.items()
                if name in ('memcpy', 'nccl') and spec.pattern]
    return any(pattern.search(label.strip())
               for _code, label in parse_pcf_event_types(file_pcf)
               for pattern in patterns)


def get_trace_mode(prv_file, cmdl_args, trace_mode):
    """
    Gets the trace mode by detecting:
      - Burst vs Detailed from trace events
      - Programming model from .pcf if available and requested
      - Otherwise fallback to trace-content detection
    """
    if prv_file.endswith(".prv"):
        file_pcf = prv_file[:-4] + '.pcf'
    elif prv_file.endswith(".prv.gz"):
        file_pcf = prv_file[:-7] + '.pcf'
    else:
        raise ValueError(f"Unsupported trace format: {prv_file}")

    # The tool changes how the trace is measured, not how the parallel
    # runtimes are found: the same detection for Extrae and nsys2prv.
    nsys2prv = os.path.exists(file_pcf) and is_nsys2prv_pcf(file_pcf)
    base_mode = NSYS2PRV_TOOL if nsys2prv else _detect_burst_mode(prv_file)

    if os.path.exists(file_pcf) and cmdl_args.trace_mode_detection == 'pcf':
        mode_trace = _detect_mode_from_pcf(file_pcf, base_mode)
    else:
        mode_trace = _detect_mode_from_trace_streaming(
            prv_file, base_mode, any_thread=nsys2prv)

    if nsys2prv and not any(
            runtime in _GPU_RUNTIMES for runtime in mode_trace.split('+')):
        # Nsight Systems traces are GPU traces, also without a kernel.
        mode_trace += '+CUDA'

    trace_mode[prv_file] = mode_trace
