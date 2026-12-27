#!/usr/bin/env python3

"""Functions to extract rawdata from each trace."""

from __future__ import print_function, division
import os
from outputpaths import (SCRATCH_DIR, clean_scratch, data_path,
                         remove_empty_dir, remove_scratch_file, trace_cfg_dir,
                         trace_folder,
                         trace_folder_names)
import time
import math
import gzip
import shutil
import json
import re
from utils import which
from collections import OrderedDict, defaultdict
from nsys2prvmetrics import (process_one_nsys2prv_trace, optional_raw_data_doc,
                              resolve_comm_kernels, print_comm_kernels,
                              short_kernel_name)
import extraegpu
import gpuidle
from tracemetadata import human_readable, get_tasks_threads, get_device_stream_id_mapping, get_execution_mapping, is_gpu_stream_label, is_host_gpu_mode, is_nsys2prv_mode, CUDA_LEGACY_LABEL_RE
from utils import (complementary_enabled, run_command, move_files, remove_files,
                   create_temp_folder)
from simulatedtraces import skip_resimulation
from dimemasdim import mark_first_bursts


# Contains all raw data entries with a printable name.
# This is used to generate and print all raw data, so, if an entry is added, it
# should be added here, too.
raw_data_doc = OrderedDict([('runtime', 'Runtime (us)'),
                            ('runtime_dim', 'Runtime (ideal)'),
                            ('hybrid_runtime_dim', 'Hybrid Runtime (ideal)'),
                            ('useful_avg', 'Useful duration (average)'),
                            ('useful_max', 'Useful duration (maximum)'),
                            ('useful_tot', 'Useful duration (total)'),
                            ('useful_io_tot', 'Useful duration of the Host units, which perform File I/O (total)'),
                            ('useful_dim', 'Useful duration (ideal, max)'),
                            ('hybrid_useful_dim', 'Hybrid Useful duration (ideal, max)'),
                            ('useful_ins', 'Useful instructions (total)'),
                            ('useful_cyc', 'Useful cycles (total)'),
                            ('frequency', 'Average frequency (cycles/us)'),
                            ('outsidempi_avg', 'Outside MPI duration (average)'),
                            ('outsidempi_max', 'Outside MPI duration (maximum)'),
                            ('outsidempi_dim', 'Outside MPI duration (ideal,maximum)'),
                            ('hybrid_outsidempi_dim', 'Hybrid Outside MPI duration (ideal,maximum)'),
                            ('outsidempi_tot', 'Outside MPI duration (total)'),
                            ('mpicomm_tot', 'Communication MPI duration (total)'),
                            ('outsidempi_tot_diff', 'Outside MPI duration rescaled (total*threads)'),
                            ('flushing_avg', 'Flushing duration (average)'),
                            ('flushing_max', 'Flushing duration (maximum)'),
                            ('flushing_tot', 'Flushing duration (total)'),
                            ('flushing_cyc', 'Flushing cycles (total)'),
                            ('flushing_ins', 'Flushing instructions (total)'),
                            ('io_tot', 'Posix I/O duration (total)'),
                            ('io_max', 'Posix I/O duration (maximum)'),
                            ('io_avg', 'Posix I/O duration (avg)'),
                            ('io_std', 'Posix I/O duration (std)'),
                            ('io_cyc', 'Posix I/O cycles (total)'),
                            ('io_ins', 'Posix I/O instructions (total)'),
                            ('useful_plus_io_avg', 'Serial I/O plus useful duration (avg)'),
                            ('useful_plus_io_max', 'Serial I/O plus useful duration (max)'),
                            ('io_state_tot', 'state I/O duration (total)'),
                            ('io_state_avg', 'state I/O duration (avg)'),
                            ('io_state_max', 'state I/O duration (maximum)'),
                            ('mpiio_tot', 'MPI I/O duration (total)'),
                            ('mpiio_max', 'MPI I/O duration (maximum)'),
                            ('mpiio_avg', 'MPI I/O duration (avg)'),
                            ('mpiio_std', 'MPI I/O duration (std)'),
                            ('mpiio_cyc', 'MPI I/O cycles (total)'),
                            ('mpiio_ins', 'MPI I/O instructions (total)'),
                            ('burst_useful_tot', 'Burst Useful (total)'),
                            ('burst_useful_max', 'Burst Useful (max)'),
                            ('burst_useful_avg', 'Burst Useful (avg)'),
                            ('useful_not_0_avg', 'Useful duration not 0 inst (average)'),
                            ('useful_not_0_max', 'Useful duration not 0 inst (maximum)'),
                            ('useful_not_0_tot', 'Useful duration not 0 inst (total)'),
                            ('procs_ins', 'Procs with instructions (total)'),
                            ('useful_host', 'Useful Total duration on the Host'),
                            ('useful_host_max', 'Useful duration on the Host (maximum)'),
                            ('useful_hybrid_gpu_tot', 'Hybrid MPI+GPU useful duration (total)'),
                            ('useful_hybrid_gpu_avg', 'Hybrid MPI+GPU useful duration (average)'),
                            ('useful_hybrid_gpu_max', 'Hybrid MPI+GPU useful duration (maximum)'),
                            ('useful_device', 'Useful duration on the device'),
                            ('useful_device_max', 'Useful duration on the device (maximum)'),
                            ('useful_memtransf_device', 'Useful+MemoryTransfer on the device'),
                            ('useful_memtransf_device_max', 'Useful+MemoryTransfer on the device (maximum)'),
                            ('count_devices', 'Count of Devices'),
                            ('count_host_threads', 'Count of Host Threads'),
                            ('count_gpu_streams', 'Count of GPU streams'),
                            ('gpu_streams_per_rank', 'GPU streams per MPI rank'),
                            ('time_no_omp', 'Useful + MPI time.'),
                            ('time_omp_imbalance', 'Time lost due to load imbalance among OpenMP threads.'),
                            ('time_omp_schedule', 'Time spent in OpenMP scheduling and fork/join.'),
                            ('time_omp_serial', 'Serial OpenMP loss from inactive threads outside parallel regions.')
                            ])


IO_OPERATIONS = (
    'read',
    'write',
    'open',
    'close',
    'lseek',
)


# Request-size distribution of the read and write calls (POSIX, ANSI C, and
# MPI-IO). Interval j holds the requests of [2^(j-1), 2^j) bytes; the last
# one also the larger requests (as cfgs/io-*-size-pow2-*.cfg, which show the
# same intervals in Paraver for POSIX and ANSI C).
IO_CALL_EVENT = 40000004
IO_SIZE_EVENT = 40000011
MPIIO_CALL_EVENT = 50000005
MPIIO_SIZE_EVENT = 50000110
IO_REQUEST_SIZE_APIS = ('posix', 'mpiio')
IO_REQUEST_SIZE_INTERVALS = 32
IO_REQUEST_SIZE_OPERATIONS = ('read', 'write')

# Values of the I/O calls event in Extrae.
IO_REQUEST_SIZE_FAMILIES = {
    'read': (1, 3, 5, 7, 9),     # read, fread, pread, readv, preadv
    'write': (2, 4, 6, 8, 10),   # write, fwrite, pwrite, writev, pwritev
}

# Files accessed by the POSIX and ANSI C calls. Extrae records the
# descriptor of every call (40000010; fileno() of the stream for ANSI C),
# and the file name only on open and fopen (40000059, the returned
# descriptor in the same record). MPI-IO records neither the file nor the
# handle.
IO_DESCRIPTOR_EVENT = 40000010
IO_FILE_NAME_EVENT = 40000059
IO_OPEN_CALLS = (11, 12)       # open, fopen
IO_CLOSE_CALLS = (14, 15)      # close, fclose

# Access pattern of the POSIX and ANSI C reads and writes. Extrae records
# the offset argument of the seeks (40000075, without whence; only recent
# Extrae versions) and the descriptor type of the reads and writes
# (40000013), but not the offset of the reads and writes: it is rebuilt
# from the open (position 0), the seeks, and the request sizes. The
# pread/pwrite family does not record its offset argument.
IO_OFFSET_EVENT = 40000075
IO_DESCRIPTOR_TYPE_EVENT = 40000013
IO_SEEK_CALLS = (16, 17)                 # lseek, fseek
IO_POSITIONED_CALLS = (5, 6, 9, 10)      # pread, pwrite, preadv, pwritev
IO_NON_FILE_DESCRIPTOR_TYPES = (2, 3, 4)  # socket, FIFO or pipe, terminal
IO_ACCESS_PATTERN_CLASSES = (
    'first', 'consecutive', 'strided', 'forward', 'backward', 'unknown')


SUMMARY_KEYS = {"Total", "Average", "Maximum", "Minimum", "StDev", "Num.", "Avg/Max", "Num. Cells"}

# ----------------------------------------------------------------------
# Helper functions to adding serialization for distributed analysis.
# ----------------------------------------------------------------------

def get_trace_output_dir(path_dest, trace):
    """Return a stable per-trace output directory."""
    base = os.path.basename(trace)
    if base.endswith(".prv.gz"):
        base = base[:-7]
    elif base.endswith(".prv"):
        base = base[:-4]
    return os.path.join(path_dest, base)

def save_trace_result(result, output_path):
    with open(output_path, 'w') as f:
        json.dump(result, f, indent=2, sort_keys=True)


def load_trace_result(input_path):
    with open(input_path) as f:
        return json.load(f)


def get_trace_result_path(output_dir, trace, cmdl_args=None):
    """<output_dir>/<trace folder name>.rawdata.json (traces with the same
    name in different folders get different files)."""
    return os.path.join(output_dir,
                        trace_folder(trace, cmdl_args) + '.rawdata.json')


def count_host_threads_from_row(row_path):
    """
    Count host execution threads from the LEVEL THREAD section.

    Host execution contexts are explicitly labelled:
        THREAD app.task.thread

    GPU execution contexts may use different labels, for example:
        CUDA-D1.S1-node
        GPU_<uuid>.1
        GPU-D1.S1

    Returns:
        Number of host execution threads.
    """
    thread_to_label = parse_row_thread_labels(row_path)

    return sum(
        1
        for label in thread_to_label.values()
        if str(label).strip().startswith("THREAD ")
    )

def count_created_host_threads(timings_path, has_pcf=False):
    """Host threads that exist in the trace, from timings.stats.csv (time
    of each thread in each state): the THREAD rows with time in some state
    other than "Not created". A thread of the .row that is "Not created"
    during the whole trace (for example, threads started after the cut of
    the trace) is not a Host unit. Returns (created, not created), or None
    when the statistics have no "Not created" column or no THREAD row."""
    label = 'Not created' if has_pcf else 'Unknown state 2'
    created = not_created = 0
    column = None
    with open(timings_path) as stats:
        for line_num, raw_line in enumerate(stats):
            fields = raw_line.rstrip('\n').split('\t')
            if line_num == 0:
                if label not in fields:
                    return None
                column = fields.index(label)
                continue
            if not fields[0].strip().startswith('THREAD '):
                continue
            values = []
            for index, value in enumerate(fields[1:], start=1):
                if index == column or not value.strip():
                    continue
                try:
                    values.append(float(value))
                except ValueError:
                    continue
            if any(value > 0.0 for value in values):
                created += 1
            else:
                not_created += 1
    if created + not_created == 0:
        return None
    return created, not_created


# ----------------------------------------------------------------------
# Helper functions to parser data from paramedir outputs.
# ----------------------------------------------------------------------

def iter_stats_lines(path, skip_header=False):
    with open(path) as f:
        if skip_header:
            next(f, None)
        for line in f:
            yield line.rstrip('\n')


def get_parts(line, sep=None):
    parts = line.split(sep)
    return parts


def parse_total_average_max(path):
    total = None
    avg = None
    maximum = None

    for line in iter_stats_lines(path):
        parts = line.split()

        if len(parts) < 2:
            continue

        key = parts[0]

        try:
            value = float(parts[1])
        except (ValueError, IndexError):
            continue

        if key == 'Total':
            total = value
        elif key == 'Average':
            avg = value
        elif key == 'Maximum':
            maximum = value

    return total, avg, maximum


def parse_host_useful_by_row(path):
    """Useful time (us) of each Host thread row (THREAD a.t.h) of
    useful_host.stats.csv: OrderedDict {row label: us}."""
    values = OrderedDict()
    if not path or not os.path.exists(path):
        return values
    with open(path) as stats_file:
        for raw_line in stats_file:
            parts = raw_line.rstrip('\n').split('\t')
            label = parts[0].strip()
            if not label.startswith('THREAD '):
                continue
            for field in parts[1:]:
                try:
                    values[label] = float(field.strip())
                    break
                except ValueError:
                    continue
    return values


def host_units_time(useful_by_row, calls_by_unit, mpi_by_unit, with_mpi):
    """Time of each Host unit for the Host time model (us): [{'unit',
    'useful_us', 'calls_us': {group: us} or None, 'mpi_us'}], the Host
    threads with useful time or GPU calls, in trace order. The GPU calls
    and MPI are measured on the main thread of each process (a.t.1); the
    other threads have only useful time (calls_us None)."""
    labels = list(useful_by_row)
    labels += [label for label in calls_by_unit if label not in useful_by_row]
    units = []
    for label in sorted(labels, key=lambda text: [
            int(part) for part in re.findall(r'\d+', text)]):
        useful = useful_by_row.get(label, 0.0)
        calls = calls_by_unit.get(label)
        if not useful and calls is None:
            continue
        units.append({
            'unit': label.replace('THREAD ', '', 1),
            'useful_us': useful,
            'calls_us': dict(calls) if calls is not None else None,
            'mpi_us': (mpi_by_unit.get(label, 0.0) if with_mpi else 0.0),
        })
    return units


def parse_host_useful_stats(path):
    """
    Parse useful_host.stats.csv using only real host execution rows.

    Host rows are identified by labels of the form:
        THREAD app.task.thread

    GPU rows (GPU_*, GPU-*, CUDA-*, ...) are ignored even if Paraver
    reports a non-zero value for them. This is important for cut traces,
    where boundary effects may produce small spurious Running values on
    GPU rows.

    Returns:
        (total, maximum)

    where:
        total   = sum of useful duration across host threads
        maximum = maximum useful duration among host threads
    """

    host_values = []

    with open(path) as f:
        for raw_line in f:
            line = raw_line.rstrip('\n')

            if not line:
                continue

            # useful_host.stats.csv is tab-separated.
            parts = line.split('\t')

            if not parts:
                continue

            row_label = parts[0].strip()

            # Keep only host execution contexts.
            if not row_label.startswith('THREAD '):
                continue

            value = None

            # Find the first numeric field after the row label.
            for field in parts[1:]:
                field = field.strip()

                if not field:
                    continue

                try:
                    value = float(field)
                    break
                except ValueError:
                    continue

            if value is not None:
                host_values.append(value)

    if not host_values:
        return None, None

    return (
        sum(host_values),
        max(host_values),
    )

def is_host_row_label(label):
    """True for the rows of host execution threads, labelled
    THREAD app.task.thread. GPU stream rows have other labels (GPU-D1.S1,
    CUDA-D1.S1, GPU_<uuid>.1, ...)."""
    return label.strip().startswith('THREAD ')


def parse_stats_rows(path, skip_header=True):
    """(label, value) of the object rows of a single-column paramedir stats
    file, without the summary rows (Total, Average, ...). value is the first
    number after the label, or None."""
    rows = []

    for line in iter_stats_lines(path, skip_header=skip_header):
        parts = line.split('\t')
        label = parts[0].strip()

        if not label or label in SUMMARY_KEYS:
            continue

        value = None

        for field in parts[1:]:
            field = field.strip()

            if not field:
                continue

            try:
                value = float(field)
            except ValueError:
                pass
            break

        rows.append((label, value))

    return rows


def host_row_filter(labels):
    """Function that keeps the host rows among labels.

    Hardware counters are read on the host threads only. Extrae may write a
    few counter values on the GPU stream rows (for example when it closes
    them), which the counter configurations would multiply by every kernel
    of the stream. When no row has a host label (custom row labels), all
    the rows are kept.
    """
    if any(is_host_row_label(label) for label in labels):
        return is_host_row_label

    return lambda label: True


def parse_host_total_as_int(path):
    """Sum of the host rows of a single-column stats file (see
    host_row_filter), as an integer."""
    rows = parse_stats_rows(path)
    is_counted = host_row_filter([label for label, _ in rows])

    return int(sum(
        value for label, value in rows
        if value is not None and not math.isnan(value) and is_counted(label)
    ))


def parse_positive_value_sum(path, skip_header=True):
    """Sum of the positive values of the host rows (see host_row_filter), or
    None when no host row has a positive value."""
    total, count_positive, _ = parse_positive_value_sum_and_mask(
        path, skip_header=skip_header)

    return total


def parse_positive_value_sum_and_mask(path, skip_header=True):
    """Sum and number of the positive values of the host rows (see
    host_row_filter), and a mask with one entry per row with a value: 1 for
    a host row with a positive value, 0 otherwise. Returns (None, 0, []) when
    no host row has a positive value."""
    rows = parse_stats_rows(path, skip_header=skip_header)
    is_counted = host_row_filter([label for label, _ in rows])

    total = 0.0
    mask = []
    count_positive = 0

    for label, value in rows:
        if value is None or math.isnan(value):
            continue

        if value > 0.0 and is_counted(label):
            total += value
            count_positive += 1
            mask.append(1)
        else:
            mask.append(0)

    # No process/thread reported instructions:
    # treat the hardware counter as unavailable.
    if count_positive == 0:
        return None, 0, []

    return total, count_positive, mask


def parse_tab_totals_row(path):
    """
    Reads files where 'Total' row contains one value per rank/process.
    Returns list of totals from the Total row.
    """
    with open(path) as f:
        for raw_line in f:
            line = raw_line.rstrip('\n')
            parts = line.split('\t')
            if not parts:
                continue
            if parts[0] == 'Total':
                values = [float(x) for x in parts[1:] if x != '']
                return values
    return []

def parse_tab_total_row_values(path):
    """
    Extract numeric values from the 'Total' row of a tab-separated stats file.
    """
    with open(path) as f:
        for raw_line in f:
            line = raw_line.rstrip('\n')
            parts = line.split('\t')
            if not parts:
                continue
            if parts[0] == 'Total':
                return [float(x) for x in parts[1:] if x != '']
    return []

def parse_timings_stats(path, instructions_mask=None, posixio_totals=None, has_pcf=False):
    """
    Parse timings.stats in one pass.

    Returns a dict with:
      useful_tot, useful_avg, useful_max,
      useful_io_tot (Host rows only: the units that perform File I/O),
      useful_not_0_tot, useful_not_0_avg, useful_not_0_max,
      io_state_tot, io_state_avg, io_state_max,
      useful_plus_io_avg, useful_plus_io_max
    """

    result = {
        'useful_tot': 'NaN',
        'useful_avg': 'NaN',
        'useful_max': 'NaN',
        'useful_io_tot': 'NaN',
        'useful_not_0_tot': 'NaN',
        'useful_not_0_avg': 'NaN',
        'useful_not_0_max': 'NaN',
        'io_state_tot': 0.0,
        'io_state_avg': 0.0,
        'io_state_max': 0.0,
        'useful_plus_io_avg': 0.0,
        'useful_plus_io_max': 0.0,
    }

    useful_not_0_values = []
    useful_plus_io = []
    # Host rows (THREAD app.task.thread); GPU stream rows do no File I/O.
    useful_host_values = []

    io_index = None
    data_row_index = 0

    with open(path) as f:
        for line_num, raw_line in enumerate(f):
            line = raw_line.rstrip('\n')
            line_list = line.split('\t')

            if not line_list or all(x == '' for x in line_list):
                continue

            # Header row: locate IO column once
            if line_num == 0:
                if has_pcf:
                    try:
                        io_index = line_list.index("I/O")
                    except ValueError:
                        io_index = None
                else:
                    try:
                        io_index = line_list.index("Unknown state 12")
                    except ValueError:
                        io_index = None
                continue

            key = line_list[0].strip()

            if key == 'Total':
                if len(line_list) > 1:
                    result['useful_tot'] = float(line_list[1])
                if io_index is not None and io_index < len(line_list) and line_list[io_index] != '':
                    result['io_state_tot'] = float(line_list[io_index])

            elif key == 'Average':
                if len(line_list) > 1:
                    result['useful_avg'] = float(line_list[1])
                if io_index is not None and io_index < len(line_list) and line_list[io_index] != '':
                    result['io_state_avg'] = float(line_list[io_index])

            elif key == 'Maximum':
                if len(line_list) > 1:
                    result['useful_max'] = float(line_list[1])
                if io_index is not None and io_index < len(line_list) and line_list[io_index] != '':
                    result['io_state_max'] = float(line_list[io_index])

            elif key in ('Minimum', 'StDev', 'Avg/Max', 'Num. Cells') or key.startswith('Num.'):
                continue

            else:
                # Per-rank / per-thread data row
                if len(line_list) <= 1 or line_list[1] == '':
                    continue

                useful_value = float(line_list[1])

                if key.startswith('THREAD'):
                    useful_host_values.append(useful_value)

                # useful_not_0_* based on instructions mask
                if instructions_mask is not None and data_row_index < len(instructions_mask):
                    if instructions_mask[data_row_index] == 1:
                        useful_not_0_values.append(useful_value)

                # useful_plus_io_* based on POSIX-IO totals
                if io_index is not None:
                    posixio_value = 0.0
                    if posixio_totals is not None and data_row_index < len(posixio_totals):
                        posixio_value = float(posixio_totals[data_row_index])
                    useful_plus_io.append(useful_value + posixio_value)

                data_row_index += 1

    # Final reductions
    if useful_host_values:
        result['useful_io_tot'] = float(sum(useful_host_values))

    if useful_not_0_values:
        result['useful_not_0_tot'] = float(sum(useful_not_0_values))
        result['useful_not_0_avg'] = float(sum(useful_not_0_values) / len(useful_not_0_values))
        result['useful_not_0_max'] = float(max(useful_not_0_values))

    if useful_plus_io:
        result['useful_plus_io_avg'] = float(sum(useful_plus_io) / len(useful_plus_io))
        result['useful_plus_io_max'] = float(max(useful_plus_io))

    return result


def parse_outside_mpi_stats(path, runtime_value):
    """
    Parse outside_mpi.stats for a real trace.

    Returns:
      {
        'outsidempi_tot_diff': ...,
        'outsidempi_tot': ...,
        'outsidempi_avg': ...,
        'outsidempi_max': ...,
        'mpicomm_tot': ...,
        'mpi_proc_count': ...,
      }
    """
    result = {
        'outsidempi_tot_diff': 'NaN',
        'outsidempi_tot': 'NaN',
        'outsidempi_avg': 'NaN',
        'outsidempi_max': 'NaN',
        'mpicomm_tot': 'NaN',
        'mpi_proc_count': 0,
    }
    
    # a list of outsidempi of MPI processes
    list_outside_mpi = []
    # a list of number of threads per MPI process
    list_thread_outside_mpi = []

    init_count_thread = False
    count_threads = 1

    total_row = None

    with open(path) as f:
        next(f, None)  # skip header

        for raw_line in f:
            line = raw_line.rstrip('\n')
            parts = line.split('\t')

            if not parts or parts[0] == '':
                continue

            key = parts[0]

            # Capture summary Total row for MPI communication totals
            if key == 'Total':
                total_row = parts
                continue

            # Skip summary/stat rows
            if key in SUMMARY_KEYS:
                continue

            if len(parts) < 2 or parts[1] == '':
                continue

            value = float(parts[1])

            # Original logic:
            # - values different from runtime_value are "outside MPI" representative rows
            # - values equal to runtime_value count extra threads of the current MPI task, because this means it is a thread.
            if value != runtime_value:
                list_outside_mpi.append(value)

                if len(list_outside_mpi) > 1:
                    list_thread_outside_mpi.append(count_threads)

                count_threads = 1
            else:
                if len(list_outside_mpi) == 1 and not init_count_thread:
                    count_threads = 2
                    init_count_thread = True
                else:
                    count_threads += 1

    if list_outside_mpi:
        list_thread_outside_mpi.append(count_threads)

        equal_threads = all(
            list_thread_outside_mpi[i] == list_thread_outside_mpi[i + 1]
            for i in range(len(list_thread_outside_mpi) - 1)
        )

        if not equal_threads:
            rescaled_outside_mpi = [
                list_outside_mpi[i] * list_thread_outside_mpi[i]
                for i in range(len(list_outside_mpi))
            ]

            result['outsidempi_tot_diff'] = sum(rescaled_outside_mpi)
            result['outsidempi_tot'] = sum(list_outside_mpi)

            total_threads = sum(list_thread_outside_mpi)
            
            if total_threads != 0:
                result['outsidempi_avg'] = sum(rescaled_outside_mpi) / total_threads
            else:
                result['outsidempi_avg'] = 'NaN'

            result['outsidempi_max'] = max(list_outside_mpi)
        else:
            result['outsidempi_tot_diff'] = sum(list_outside_mpi)
            result['outsidempi_tot'] = sum(list_outside_mpi)

            if len(list_outside_mpi) != 0:
                result['outsidempi_avg'] = sum(list_outside_mpi) / len(list_outside_mpi)
            else:
                result['outsidempi_avg'] = 'NaN'

            result['outsidempi_max'] = max(list_outside_mpi)
            result['mpi_proc_count'] = len(list_outside_mpi)
        
        
    # MPI communication total from Total row
    if total_row is not None and len(total_row) > 2:
        list_mpi_tot = [float(x) for x in total_row[2:] if x != '']
        result['mpicomm_tot'] = sum(list_mpi_tot)

    return result


def parse_outside_mpi_stats_gpu(path):
    """
    Parse outside_mpi.stats for an MPI+GPU execution.

    OutsideMPI is interpreted strictly at MPI-rank level. One representative
    Host thread (THREAD app.task.1) is used for each MPI rank. GPU stream
    execution contexts are therefore excluded from the MPI-level population.

    Returns:
      {
        'outsidempi_tot_diff': ...,
        'outsidempi_tot': ...,
        'outsidempi_avg': ...,
        'outsidempi_max': ...,
        'mpicomm_tot': ...,
        'mpi_proc_count': ...,
      }
    """

    result = {
        'outsidempi_tot_diff': 'NaN',
        'outsidempi_tot': 'NaN',
        'outsidempi_avg': 'NaN',
        'outsidempi_max': 'NaN',
        'mpicomm_tot': 'NaN',
        'mpi_proc_count': 0,
    }

    outside_mpi_by_rank = []
    total_row = None

    with open(path) as f:
        next(f, None)  # skip header

        for raw_line in f:
            line = raw_line.rstrip('\n')
            parts = line.split('\t')

            if not parts or parts[0] == '':
                continue

            key = parts[0].strip()

            # Preserve Total row for MPI communication totals.
            if key == 'Total':
                total_row = parts
                continue

            if key in SUMMARY_KEYS:
                continue

            if not key.startswith('THREAD '):
                continue

            if len(parts) < 2 or parts[1] == '':
                continue

            # MPI-rank representative:
            # THREAD app.task.1
            try:
                thread_id = key.split()[1]
                thread_fields = thread_id.split('.')

                if len(thread_fields) != 3:
                    continue

                if thread_fields[2] != '1':
                    continue

                value = float(parts[1])

            except (IndexError, ValueError):
                continue

            outside_mpi_by_rank.append(value)

    if outside_mpi_by_rank:
        outside_total = sum(outside_mpi_by_rank)
        mpi_proc_count = len(outside_mpi_by_rank)

        result['outsidempi_tot'] = outside_total

        # For MPI+GPU no execution-context weighting is applied.
        # Keep both totals identical so downstream MPI metrics use
        # the rank-based formulation.
        result['outsidempi_tot_diff'] = outside_total

        result['outsidempi_avg'] = (
            outside_total
            / mpi_proc_count
        )

        result['outsidempi_max'] = max(
            outside_mpi_by_rank
        )

        result['mpi_proc_count'] = mpi_proc_count

    # MPI communication total from the Total row.
    if total_row is not None and len(total_row) > 2:
        list_mpi_tot = [
            float(value)
            for value in total_row[2:]
            if value != ''
        ]

        result['mpicomm_tot'] = sum(list_mpi_tot)

    return result


def parse_tab_stats(path):
    """
    Parse stats files where rows are:
    Total / Average / Maximum and values are tab-separated per rank.
    """
    values = []

    result = {
        'tot': 0.0,
        'avg': 0.0,
        'max': 0.0,
        'std': 0.0
    }

    with open(path) as f:
        for raw_line in f:
            line = raw_line.rstrip('\n')
            parts = line.split('\t')

            if not parts:
                continue

            key = parts[0]

            if key == 'Total':
                values = [float(x) for x in parts[1:] if x != '']
                result['tot'] = sum(values)

            elif key == 'Average':
                if values:
                    result['avg'] = result['tot'] / len(values)

                    if len(values) > 1:
                        mean = result['avg']
                        variance = sum((x - mean) ** 2 for x in values) / len(values)
                        result['std'] = math.sqrt(variance)
                    else:
                        result['std'] = 0.0
                else:
                    result['avg'] = 0.0
                    result['std'] = 0.0

            elif key == 'Maximum':
                if values:
                    result['max'] = max(values)

    return result


def parse_outside_mpi_sim_stats(path):
    """
    Parse outside_mpi.stats for a simulated trace.

    Returns:
      {
        'outsidempi_dim': float
      }
    """
    result = {
        'outsidempi_dim': 0.0
    }

    list_outside_mpi = []
    max_time_outside_mpi = 0.0

    with open(path) as f:
        next(f, None)  # skip header

        for raw_line in f:
            line = raw_line.rstrip('\n')
            parts = line.split('\t')

            if not parts or parts[0] == '':
                continue

            key = parts[0]

            if key in SUMMARY_KEYS:
                continue

            if len(parts) < 2 or parts[1] == '':
                continue

            try:
                value = float(parts[1])
            except ValueError:
                continue

            # Keep original behavior:
            # representative MPI-task rows are THREAD x.y.1
            if key.startswith("THREAD "):
                thread_id = key.split()[1]
                thread_fields = thread_id.split(".")
                if len(thread_fields) >= 3 and thread_fields[2] == '1':
                    list_outside_mpi.append(value)

                if key == "THREAD 1.1.1":
                    max_time_outside_mpi = value

    if list_outside_mpi:
        result['outsidempi_dim'] = max(list_outside_mpi)
    else:
        result['outsidempi_dim'] = max_time_outside_mpi

    return result

def parse_burst_useful_stats(path):
    """
    Parse burst_useful.stats from the Total row.
    """
    result = {
        'tot': 'NaN',
        'avg': 'NaN',
        'max': 'NaN',
    }

    totals = parse_tab_total_row_values(path)

    if totals:
        result['tot'] = sum(totals)
        result['avg'] = sum(totals) / len(totals)
        result['max'] = max(totals)

    return result

def parse_tab_total_row_values_or_empty(path):
    if os.path.exists(path):
        return parse_tab_total_row_values(path)
    return []


def parse_average_frequency_histogram(path):
    """
    Compute the time-weighted average frequency from the
    Cycles-per-us 2D histogram generated by frequency_avg_value.cfg.

    Histogram columns have the form:

        [lower..upper)

    Example:

        [3,583.34..3,753.53)

    Each row contains the time of a thread in each frequency bin. Only the
    host rows are added (see host_row_filter): the GPU stream rows have no
    meaningful frequency.

    Returns:
        Average frequency in cycles/us, or None when no valid
        histogram data is available.
    """

    bin_midpoints = []
    row_times = []

    with open(path) as f:
        for raw_line in f:
            line = raw_line.rstrip('\n')

            if not line:
                continue

            parts = line.split('\t')

            if not parts:
                continue

            key = parts[0].strip()

            # --------------------------------------------------
            # Histogram header
            # --------------------------------------------------
            if not bin_midpoints:

                candidate_midpoints = []

                for field in parts[1:]:

                    field = field.strip()

                    if not field:
                        continue

                    if (
                        field.startswith('[')
                        and '..' in field
                    ):
                        # Remove interval delimiters:
                        #
                        # [3,583.34..3,753.53)
                        #       ->
                        # 3,583.34..3,753.53

                        interval = field[1:].rstrip(')]')

                        bounds = interval.split('..')

                        if len(bounds) != 2:
                            continue

                        try:
                            lower = float(
                                bounds[0].replace(',', '')
                            )

                            upper = float(
                                bounds[1].replace(',', '')
                            )

                        except ValueError:
                            continue

                        candidate_midpoints.append(
                            (lower + upper) / 2.0
                        )

                if candidate_midpoints:
                    bin_midpoints = candidate_midpoints
                    continue

            # --------------------------------------------------
            # Time per frequency bin of each row
            # --------------------------------------------------
            if not key or key in SUMMARY_KEYS:
                continue

            values = []

            for field in parts[1:]:

                field = field.strip()

                if not field:
                    continue

                try:
                    values.append(float(field))
                except ValueError:
                    values.append(0.0)

            row_times.append((key, values))

    is_counted = host_row_filter([key for key, _ in row_times])
    total_times = []

    for key, values in row_times:
        if not is_counted(key):
            continue

        for index, value in enumerate(values):
            if index < len(total_times):
                total_times[index] += value
            else:
                total_times.append(value)

    if not bin_midpoints or not total_times:
        return None

    count = min(
        len(bin_midpoints),
        len(total_times)
    )

    weighted_sum = 0.0
    accumulated_time = 0.0

    for index in range(count):

        frequency = bin_midpoints[index]
        duration = total_times[index]

        if duration <= 0.0:
            continue

        weighted_sum += (
            frequency * duration
        )

        accumulated_time += duration

    if accumulated_time <= 0.0:
        return None

    return (
        weighted_sum
        / accumulated_time
    )


def parse_io_operations_stats(path):
    """Parse per-operation I/O statistics generated by Paraver.

    The input CSV contains one column per I/O operation and summary rows
    including Total, Average, and Maximum.

    Returns:
        dict: Statistics indexed by I/O operation, for example:
            {
                'read': {
                    'tot': 0.0,
                    'avg': 0.0,
                    'max': 0.0,
                },
                ...
            }
    """
    row_to_key = {
        'Total': 'tot',
        'Average': 'avg',
        'Maximum': 'max',
    }

    stats = {}

    with open(path) as f:
        header = f.readline().rstrip('\n').split('\t')

        operations = [
            column.strip().removesuffix('()')
            for column in header[1:]
            if column.strip()
        ]

        for operation in operations:
            stats[operation] = {
                'tot': 0.0,
                'avg': 0.0,
                'max': 0.0,
            }

        for line in f:
            fields = line.rstrip('\n').split('\t')

            if not fields:
                continue

            row_name = fields[0].strip()

            if row_name not in row_to_key:
                continue

            stat_key = row_to_key[row_name]

            for operation, value in zip(operations, fields[1:]):
                if value.strip():
                    stats[operation][stat_key] = float(value)

    return stats


def parse_io_call_table(path):
    """Parse a Paraver table with one row per execution unit and one column
    per I/O call (POSIX/ANSI C or MPI-IO).

    The per-unit rows are kept because the I/O metrics need per-unit sums
    of several calls (e.g. the maximum of read + write time), which cannot
    be derived from the per-call summary rows.

    Returns:
        dict: {
            'units': ['THREAD 1.1.1', ...],
            'calls': {'read': [value per unit, ...], ...},
        }
        The call names are the column labels without the trailing '()'.
    """
    table = {
        'units': [],
        'calls': {},
    }

    with open(path) as f:
        header = f.readline().rstrip('\n').split('\t')

        columns = [
            column.strip().removesuffix('()')
            for column in header[1:]
        ]

        rows = []

        for line in f:
            fields = line.rstrip('\n').split('\t')

            if not fields or not fields[0].startswith('THREAD'):
                continue

            table['units'].append(fields[0].strip())
            rows.append(fields[1:])

    for index, call in enumerate(columns):
        if not call:
            continue

        values = []

        for row in rows:
            value = row[index].strip() if index < len(row) else ''
            values.append(float(value) if value else 0.0)

        table['calls'][call] = values

    return table


def io_requests_trace_path(trace_name):
    """Temporary trace with only the I/O call, size, descriptor, descriptor
    type, file name, and offset events."""
    return trace_name + '.io_requests.prv'


def trace_has_io_call_events(trace_name_control):
    """True when the .pcf declares the I/O calls event (40000004) or the
    MPI-IO event (50000005). Without a .pcf, the I/O events are filtered
    anyway."""
    pcf = trace_name_control + '.pcf'

    if not os.path.exists(pcf):
        return True

    events = (str(IO_CALL_EVENT), str(MPIIO_CALL_EVENT))

    with open(pcf, errors='replace') as f:
        return any(event in line for line in f for event in events)


def filter_io_request_events(trace, trace_name, trace_name_control, cfgs,
                             cmdl_args):
    """Write a temporary trace that keeps only the I/O call and size events
    of POSIX/ANSI C and MPI-IO, and the descriptor, descriptor type, file
    name, and seek offset of the POSIX/ANSI C calls
    (cfgs/io-requests-filter.xml), for the request-size distribution, the
    files accessed, and the access pattern. Paraver reads the full trace; the
    requests and files are then taken from the much smaller filtered
    trace."""
    if not trace_has_io_call_events(trace_name_control):
        return

    run_command(
        ['paramedir', '-f', '-o', io_requests_trace_path(trace_name), trace,
         cfgs['io_requests_filter']],
        cmdl_args,
    )


def remove_io_requests_trace(trace_name):
    """Remove the temporary trace written by filter_io_request_events."""
    base = io_requests_trace_path(trace_name)[:-4]

    for extension in ('.prv', '.pcf', '.row'):
        if os.path.exists(base + extension):
            os.remove(base + extension)


def _trace_time_to_us(header):
    """Factor from the time unit of a .prv header to microseconds."""
    fields = header.split(':')

    if len(fields) > 1 and '(' in fields[0]:
        # '#Paraver (dd/mm/yyyy at hh:mm):<end time>[_ns|_us]:...'
        end_time = header.split('):', 1)[1].split(':', 1)[0]
    else:
        end_time = fields[1] if len(fields) > 1 else ''

    if end_time.endswith('_ns'):
        return 1e-3

    return 1.0


def request_size_interval(size):
    """Power-of-two interval index of a request: interval j holds the sizes
    [2^(j-1), 2^j); the last interval also holds the larger requests."""
    return min(int(size).bit_length(), IO_REQUEST_SIZE_INTERVALS)


def parse_pcf_event_values(pcf_path, event_type):
    """Labels of the values of an event type in a .pcf file: {value: label}."""
    values = {}

    if not os.path.exists(pcf_path):
        return values

    event_type = str(event_type)
    types = []
    in_types = False
    in_values = False

    with open(pcf_path, errors='replace') as f:
        for raw_line in f:
            line = raw_line.strip()

            if line == 'EVENT_TYPE':
                types = []
                in_types = True
                in_values = False
                continue

            if line == 'VALUES':
                in_types = False
                in_values = event_type in types
                continue

            if not line:
                in_types = False
                in_values = False
                continue

            if in_types:
                fields = line.split(None, 2)

                if len(fields) >= 2:
                    types.append(fields[1])
            elif in_values:
                # The label is the rest of the line (file names may contain
                # spaces).
                fields = line.split(None, 1)

                if len(fields) < 2:
                    continue

                try:
                    values[int(fields[0])] = fields[1].strip()
                except ValueError:
                    continue

    return values


def _mpiio_request_calls(labels):
    """Read and write MPI-IO calls by value of the MPI-IO event:
    {value: (operation, kind)}, where kind is 'call' (the call carries the
    request), 'begin' (split collective: carries the request), or 'end'
    (split collective: completes the request of the last 'begin')."""
    calls = {}

    for value, label in labels.items():
        name = label.lower()

        if name.startswith('mpi_file_read'):
            operation = 'read'
        elif name.startswith('mpi_file_write'):
            operation = 'write'
        else:
            continue

        if name.endswith('_begin'):
            kind = 'begin'
        elif name.endswith('_end'):
            kind = 'end'
        else:
            kind = 'call'

        calls[value] = (operation, kind)

    return calls


def parse_io_requests_trace(path):
    """Requests of the read and write calls per power-of-two size interval
    and API, from the filtered trace.

    POSIX and ANSI C: a call starts with a non-zero value of the I/O calls
    event (40000004), with the I/O size event (40000011) in the same record,
    and ends with the value 0.

    MPI-IO: a call starts with a non-zero value of the MPI-IO event
    (50000005), with the MPI-IO size event (50000110: count times the size
    of the datatype, the requested bytes), and ends with the value 0. The
    read and write calls are identified by their labels in the .pcf file of
    the trace. A split collective (*_begin and *_end) is one request: its
    size is that of the *_begin call, and its time is that of both calls.

    Calls without size or with size 0 are not counted. When a call starts
    before the previous call of the same API and thread has ended (unclosed
    or nested calls, rare in Extrae traces), the later call replaces the
    earlier one, which is not counted.

    Returns:
        dict: {api: {operation: {interval index: {'count', 'time',
        'bytes'}}}}, api in ('posix', 'mpiio'), time in microseconds.
    """
    posix_calls = {}

    for operation, values in IO_REQUEST_SIZE_FAMILIES.items():
        for value in values:
            posix_calls[value] = (operation, 'call')

    mpiio_calls = _mpiio_request_calls(
        parse_pcf_event_values(path[:-4] + '.pcf', MPIIO_CALL_EVENT))

    apis = (
        ('posix', str(IO_CALL_EVENT), str(IO_SIZE_EVENT), posix_calls),
        ('mpiio', str(MPIIO_CALL_EVENT), str(MPIIO_SIZE_EVENT), mpiio_calls),
    )

    requests = {
        api: {operation: {} for operation in IO_REQUEST_SIZE_OPERATIONS}
        for api, _, _, _ in apis
    }
    open_calls = {api: {} for api, _, _, _ in apis}
    # Interval of the last *_begin of each thread and operation, which the
    # *_end call completes.
    pending_begin = {}
    time_to_us = 1.0

    with open(path) as f:
        for line_number, line in enumerate(f):
            if line_number == 0:
                time_to_us = _trace_time_to_us(line)
                continue

            if not line.startswith('2:'):
                continue

            fields = line.rstrip('\n').split(':')
            events = dict(zip(fields[6::2], fields[7::2]))
            thread = (fields[2], fields[3], fields[4])
            timestamp = int(fields[5])

            for api, call_event, size_event, calls in apis:
                if call_event not in events:
                    continue

                value = int(events[call_event])

                if value != 0:
                    size = events.get(size_event)
                    open_calls[api][thread] = (
                        calls.get(value),
                        timestamp,
                        int(size) if size is not None else 0,
                    )
                    continue

                call = open_calls[api].pop(thread, None)

                if call is None or call[0] is None:
                    continue

                (operation, kind), start, size = call
                duration = (timestamp - start) * time_to_us

                if kind == 'end':
                    stats = pending_begin.pop((api, thread, operation), None)

                    if stats is not None:
                        stats['time'] += duration

                    continue

                if size <= 0:
                    continue

                stats = requests[api][operation].setdefault(
                    request_size_interval(size),
                    {'count': 0.0, 'time': 0.0, 'bytes': 0.0},
                )
                stats['count'] += 1
                stats['time'] += duration
                stats['bytes'] += size

                if kind == 'begin':
                    pending_begin[(api, thread, operation)] = stats

    return requests


def merge_io_request_intervals(*interval_sets):
    """Add the intervals of several APIs of one operation."""
    merged = {}

    for intervals in interval_sets:
        for index, stats in intervals.items():
            total = merged.setdefault(
                index, {'count': 0.0, 'time': 0.0, 'bytes': 0.0})

            for key in total:
                total[key] += stats[key]

    return merged


def build_io_request_size_bins(intervals):
    """Bins of one operation, in increasing size, from the intervals of
    parse_io_requests_trace:

        [{'min': 256, 'max': 512, 'count': ..., 'time': ..., 'bytes': ...}]

    'max' is None for the last interval (2 GiB or more).
    """
    bins = []

    for index in sorted(intervals):
        stats = intervals[index]
        bins.append({
            'min': 2 ** (index - 1),
            'max': 2 ** index if index < IO_REQUEST_SIZE_INTERVALS else None,
            'count': stats['count'],
            'time': stats['time'],
            'bytes': stats['bytes'],
        })

    return bins


def _new_file_access():
    return {
        'opens': 0.0,
        'time': 0.0,
        'processes': set(),
        # Bytes read and written by each process: {process: bytes}.
        'bytes_by_process': {},
        'read': {'requests': 0.0, 'bytes': 0.0, 'time': 0.0,
                 'processes': set()},
        'write': {'requests': 0.0, 'bytes': 0.0, 'time': 0.0,
                  'processes': set()},
    }


def _valid_descriptor(value):
    """False for the descriptor of a failed open (-1, or 2^64 - 1 in some
    Extrae versions)."""
    try:
        return 0 <= int(value) < 2 ** 63
    except (TypeError, ValueError):
        return False


def parse_io_files_trace(path):
    """Files accessed by the POSIX and ANSI C calls, from the filtered trace.

    An open or fopen call records the file name and the returned descriptor;
    the following calls of the same process on that descriptor, until it is
    closed, are calls on that file. Calls on a descriptor without an open in
    the trace (standard input and output, files opened before the tracing
    starts or with calls that Extrae does not instrument, such as openat or
    dup) are collected as 'unnamed'. Descriptors are per process, so the
    threads of a process share them. A call is counted when it ends; a call
    that starts before the previous call of the same thread has ended
    replaces it, as in parse_io_requests_trace.

    For each file: the opens, the time of all the calls on the file (us),
    the processes that call on it, the bytes read and written by each
    process, and the requests, bytes, time, and processes of the read and
    write calls (calls with size 0 are not requests).

    Returns:
        dict: {'files': {name: stats}, 'unnamed': stats}, with the
        processes as sorted lists of [application, task] numbers and
        'bytes_by_process' as a sorted list of [application, task, bytes].
    """
    names = parse_pcf_event_values(path[:-4] + '.pcf', IO_FILE_NAME_EVENT)
    operations = {
        value: operation
        for operation, values in IO_REQUEST_SIZE_FAMILIES.items()
        for value in values
    }
    call_event = str(IO_CALL_EVENT)
    size_event = str(IO_SIZE_EVENT)
    descriptor_event = str(IO_DESCRIPTOR_EVENT)
    name_event = str(IO_FILE_NAME_EVENT)

    files = {}
    unnamed = _new_file_access()
    # File of each open descriptor: {(application, task, descriptor): name}.
    descriptors = {}
    # Call in progress of each thread: (stats, operation, start).
    open_calls = {}
    time_to_us = 1.0

    with open(path) as f:
        for line_number, line in enumerate(f):
            if line_number == 0:
                time_to_us = _trace_time_to_us(line)
                continue

            if not line.startswith('2:'):
                continue

            fields = line.rstrip('\n').split(':')
            events = dict(zip(fields[6::2], fields[7::2]))

            if call_event not in events:
                continue

            process = (int(fields[2]), int(fields[3]))
            thread = (fields[2], fields[3], fields[4])
            timestamp = int(fields[5])
            value = int(events[call_event])

            if value == 0:
                call = open_calls.pop(thread, None)

                if call is None:
                    continue

                stats, process, is_open, operation, size, start = call
                duration = (timestamp - start) * time_to_us
                stats['time'] += duration
                stats['processes'].add(process)

                if is_open:
                    stats['opens'] += 1

                if operation is not None:
                    stats[operation]['requests'] += 1
                    stats[operation]['bytes'] += size
                    stats[operation]['time'] += duration
                    stats[operation]['processes'].add(process)
                    stats['bytes_by_process'][process] = (
                        stats['bytes_by_process'].get(process, 0.0) + size)

                continue

            descriptor = events.get(descriptor_event)
            key = process + (descriptor,)
            is_open = value in IO_OPEN_CALLS

            if is_open and name_event in events:
                name = names.get(int(events[name_event]),
                                 events[name_event])
                stats = files.setdefault(name, _new_file_access())

                if _valid_descriptor(descriptor):
                    descriptors[key] = name
            elif is_open:
                # Open without a file name (Extrae sometimes omits it).
                descriptors.pop(key, None)
                stats = unnamed
            elif key in descriptors:
                stats = files[descriptors[key]]
            else:
                stats = unnamed

            if value in IO_CLOSE_CALLS:
                descriptors.pop(key, None)

            operation = operations.get(value)
            size = int(events.get(size_event, 0))

            if size <= 0:
                operation = None

            # Counted when the call ends; a call that starts before the
            # previous one of the thread has ended replaces it (as in
            # parse_io_requests_trace).
            open_calls[thread] = (stats, process, is_open, operation, size,
                                  timestamp)

    def finish(stats):
        stats['processes'] = [list(p) for p in sorted(stats['processes'])]
        stats['bytes_by_process'] = [
            list(p) + [size]
            for p, size in sorted(stats['bytes_by_process'].items())
        ]

        for operation in IO_REQUEST_SIZE_OPERATIONS:
            stats[operation]['processes'] = [
                list(p) for p in sorted(stats[operation]['processes'])]

        return stats

    return {
        'files': {name: finish(stats) for name, stats in files.items()},
        'unnamed': finish(unnamed),
    }


def _distinct_bytes(regions):
    """Bytes covered by the union of the regions [start, end)."""
    distinct = 0
    end = None

    for start, stop in sorted(regions):
        if end is None or start >= end:
            distinct += stop - start
            end = stop
        elif stop > end:
            distinct += stop - end
            end = stop

    return distinct


def parse_io_access_pattern_trace(path):
    """Access pattern of the POSIX and ANSI C reads and writes, from the
    filtered trace.

    The position of each descriptor of a process (the threads share it) is
    rebuilt: an open or fopen sets it to 0, a seek to the recorded offset
    (SEEK_SET assumed: Extrae does not record whence), and a read or write
    starts at the position and advances it by its requested size. A seek
    without an offset (Extrae versions without the offset event) makes the
    position unknown until the next open; a descriptor without a traced
    open has no position until its first seek with an offset.

    Each request is compared with the previous request of the same kind on
    the descriptor, through gap = offset - end of the previous request:
    'first' (no previous request), 'consecutive' (gap 0), 'strided' (gap
    not 0 and equal to the previous gap), 'forward' (gap > 0), 'backward'
    (gap < 0), or 'unknown' (no position, or a call of the pread/pwrite
    family, whose offset is not recorded; these calls do not move the
    position). Requests on sockets, pipes, and terminals have no position
    and are not classified. Requests of size 0 are not counted. Times are
    counted when the call ends; a call that starts before the previous call
    of the same thread has ended replaces it, as in
    parse_io_requests_trace.

    Returns:
        dict: {
            'read'/'write': {class: {'requests', 'bytes', 'time'}},
            'files': {name: {'read'/'write': {class: {...}}}},
            'unnamed': {'read'/'write': {class: {...}}},
            'non_file': {'read'/'write': requests on non-file descriptors},
            'seeks': {'calls', 'with_offset', 'to_current',
                      'to_current_time', 'time'},
            'reaccess': {'read'/'write': {'bytes', 'distinct'}},
        }
        with the time in microseconds. 'files' has the classes of the
        requests of each file, and 'unnamed' those of the descriptors
        without a file name (the groups of parse_io_files_trace). 'reaccess'
        compares, per process and file, the bytes moved by the requests
        with a known offset with the distinct bytes they cover.
    """
    names = parse_pcf_event_values(path[:-4] + '.pcf', IO_FILE_NAME_EVENT)
    operations = {
        value: operation
        for operation, values in IO_REQUEST_SIZE_FAMILIES.items()
        for value in values
    }
    call_event = str(IO_CALL_EVENT)
    size_event = str(IO_SIZE_EVENT)
    descriptor_event = str(IO_DESCRIPTOR_EVENT)
    name_event = str(IO_FILE_NAME_EVENT)
    offset_event = str(IO_OFFSET_EVENT)
    type_event = str(IO_DESCRIPTOR_TYPE_EVENT)

    def new_pattern():
        return {
            operation: {
                name: {'requests': 0.0, 'bytes': 0.0, 'time': 0.0}
                for name in IO_ACCESS_PATTERN_CLASSES
            }
            for operation in IO_REQUEST_SIZE_OPERATIONS
        }

    pattern = new_pattern()
    # Classes of the requests of each file name, and of the descriptors
    # without a file name.
    file_patterns = {}
    unnamed_pattern = new_pattern()
    non_file = {operation: 0.0 for operation in IO_REQUEST_SIZE_OPERATIONS}
    seeks = {'calls': 0.0, 'with_offset': 0.0, 'to_current': 0.0,
             'to_current_time': 0.0, 'time': 0.0}

    # State of each descriptor of a process, (application, task,
    # descriptor): 'position' (None when unknown), 'file' (key of the
    # accessed regions), and per operation the end and the gap of the last
    # request.
    streams = {}
    # Regions [start, end) of the requests with a known offset, per
    # operation and (application, task, file).
    regions = {operation: {} for operation in IO_REQUEST_SIZE_OPERATIONS}
    # Descriptors without a file name are told apart by a counter.
    unnamed_files = [0]
    # Call in progress of each thread: (stats of the request, of all the
    # files and of its file, or None; its size; whether a seek goes to the
    # current position or None; start).
    open_calls = {}
    time_to_us = 1.0

    def new_stream(position, file_key):
        return {'position': position, 'file': file_key,
                'end': {}, 'gap': {}}

    def unnamed_file():
        unnamed_files[0] += 1
        return ('unnamed', unnamed_files[0])

    with open(path) as f:
        for line_number, line in enumerate(f):
            if line_number == 0:
                time_to_us = _trace_time_to_us(line)
                continue

            if not line.startswith('2:'):
                continue

            fields = line.rstrip('\n').split(':')
            events = dict(zip(fields[6::2], fields[7::2]))

            if call_event not in events:
                continue

            thread = (fields[2], fields[3], fields[4])
            timestamp = int(fields[5])
            value = int(events[call_event])

            if value == 0:
                call = open_calls.pop(thread, None)

                if call is None:
                    continue

                stats, size, to_current, start = call
                duration = (timestamp - start) * time_to_us

                if stats is not None:
                    for class_stats in stats:
                        class_stats['requests'] += 1
                        class_stats['bytes'] += size
                        class_stats['time'] += duration
                elif to_current is not None:
                    seeks['time'] += duration

                    if to_current:
                        seeks['to_current_time'] += duration

                continue

            descriptor = events.get(descriptor_event)
            key = (fields[2], fields[3], descriptor)
            stats = None
            size = 0
            to_current = None

            if value in IO_OPEN_CALLS:
                if _valid_descriptor(descriptor):
                    if name_event in events:
                        name = names.get(int(events[name_event]),
                                         events[name_event])
                        file_key = ('file', name)
                    else:
                        file_key = unnamed_file()

                    streams[key] = new_stream(0, file_key)
            elif value in IO_CLOSE_CALLS:
                streams.pop(key, None)
            elif value in IO_SEEK_CALLS:
                seeks['calls'] += 1
                stream = streams.get(key)

                if stream is None:
                    stream = streams[key] = new_stream(None, unnamed_file())

                if offset_event in events:
                    offset = int(events[offset_event])
                    seeks['with_offset'] += 1
                    to_current = stream['position'] == offset
                    stream['position'] = offset

                    if to_current:
                        seeks['to_current'] += 1
                else:
                    to_current = False
                    stream['position'] = None
            elif value in operations:
                operation = operations[value]
                size = int(events.get(size_event, 0))

                if size > 0 and int(events.get(type_event, 0)) in (
                        IO_NON_FILE_DESCRIPTOR_TYPES):
                    non_file[operation] += 1
                elif size > 0:
                    stream = streams.get(key)

                    if (value in IO_POSITIONED_CALLS or stream is None
                            or stream['position'] is None):
                        name = 'unknown'
                    else:
                        offset = stream['position']
                        previous_end = stream['end'].get(operation)

                        if previous_end is None:
                            name = 'first'
                        else:
                            gap = offset - previous_end

                            if gap == 0:
                                name = 'consecutive'
                            elif gap == stream['gap'].get(operation):
                                name = 'strided'
                            elif gap > 0:
                                name = 'forward'
                            else:
                                name = 'backward'

                            stream['gap'][operation] = gap

                        stream['end'][operation] = offset + size
                        stream['position'] = offset + size
                        regions[operation].setdefault(
                            (fields[2], fields[3], stream['file']), []
                        ).append((offset, offset + size))

                    if stream is not None and stream['file'][0] == 'file':
                        file_pattern = file_patterns.setdefault(
                            stream['file'][1], new_pattern())
                    else:
                        file_pattern = unnamed_pattern

                    stats = (pattern[operation][name],
                             file_pattern[operation][name])

            # Counted when the call ends; a call that starts before the
            # previous one of the thread has ended replaces it.
            open_calls[thread] = (stats, size, to_current, timestamp)

    reaccess = {}

    for operation in IO_REQUEST_SIZE_OPERATIONS:
        moved = 0
        distinct = 0

        for accessed in regions[operation].values():
            moved += sum(stop - start for start, stop in accessed)
            distinct += _distinct_bytes(accessed)

        reaccess[operation] = {'bytes': float(moved),
                               'distinct': float(distinct)}

    result = {operation: pattern[operation]
              for operation in IO_REQUEST_SIZE_OPERATIONS}
    result['files'] = file_patterns
    result['unnamed'] = unnamed_pattern
    result['non_file'] = non_file
    result['seeks'] = seeks
    result['reaccess'] = reaccess

    return result


def flushing_stats_has_data(path):
    with open(path) as f:
        for line in f:
            if '\tBegin\t' in line or '\tvalue 1\t' in line:
                return True
    return False

def create_raw_data(trace_list):
    """Creates 2D dictionary of the raw input data and initializes with zero.
    The raw_data dictionary has the format: [raw data key][trace].
    """
    global raw_data_doc
    raw_data = {}
    for key in raw_data_doc:
        trace_dict = {}
        for trace_name in trace_list:
            trace_dict[trace_name] = 0.0

        raw_data[key] = trace_dict

    # Optional raw data (GPU hardware counters of nsys2prv traces, --comm-kernels).
    for key in optional_raw_data_doc:
        raw_data[key] = {trace_name: 'Non-Avail' for trace_name in trace_list}

    return raw_data

# Functions to extract GPU IDs

def create_trace_raw_data():
    """Create flat raw-data dict for a single trace."""
    trace_raw_data = {key: 0.0 for key in raw_data_doc}
    trace_raw_data.update({key: 'Non-Avail' for key in optional_raw_data_doc})
    return trace_raw_data


def create_io_raw_data():
    """Create raw I/O characterization data for a single trace."""
    return {
        'operations': {
            operation: {
                'time': {
                    'tot': 0.0,
                    'avg': 0.0,
                    'max': 0.0,
                },
                'count': {
                    'tot': 0.0,
                    'avg': 0.0,
                    'max': 0.0,
                },
            }
            for operation in IO_OPERATIONS
        },
        # Read and write requests per power-of-two size interval (see
        # build_io_request_size_bins), of all the APIs and by API.
        'request_size': {
            'read': {
                'bins': [],
                'bins_by_api': {},
            },
            'write': {
                'bins': [],
                'bins_by_api': {},
            },
        },
        # Files accessed by the POSIX and ANSI C calls (see
        # parse_io_files_trace). None when the trace was not filtered.
        'file_access': None,
        # Access pattern of the POSIX and ANSI C reads and writes (see
        # parse_io_access_pattern_trace). None when the trace was not
        # filtered.
        'access_pattern': None,
        # Per-unit time and count of every traced I/O call, by API
        # (see parse_io_call_table). Empty when the trace has no calls of
        # that API.
        'calls': {
            'posix': {
                'time': None,
                'count': None,
            },
            'mpiio': {
                'time': None,
                'count': None,
            },
        },
    }


def get_trace_names(trace, trace_process_count):
    """Return (trace_name_control, trace_name) for .prv / .prv.gz traces."""
    if trace.endswith(".prv.gz"):
        trace_name_control = trace[:-7]
        trace_name = trace[:-7] + '_' + str(trace_process_count) + 'P'
    elif trace.endswith(".prv"):
        trace_name_control = trace[:-4]
        trace_name = trace[:-4] + '_' + str(trace_process_count) + 'P'
    else:
        raise ValueError(f"Unsupported trace format: {trace}")

    return trace_name_control, trace_name


# ----------------------------------------------------------------------
# GPU stream parsing and row-based device mapping
# ----------------------------------------------------------------------
def mpi_rank_from_thread_object(thread_obj):
    """
    Extract MPI rank/task index from Paraver thread object:
        THREAD app.task.thread
    Returns zero-based rank index.
    """
    try:
        obj = thread_obj.split()[1]
        parts = obj.split(".")
        if len(parts) != 3:
            return None
        task_idx = int(parts[1])
        return task_idx - 1
    except Exception:
        return None

def normalize_thread_object(value):
    """
    Normalize Paraver thread ids to the canonical form:
        THREAD x.y.z

    Examples:
      "1.1.2"         -> "THREAD 1.1.2"
      "THREAD 1.1.2"  -> "THREAD 1.1.2"
    """
    s = str(value).strip()
    if not s.startswith("THREAD "):
        s = f"THREAD {s}"
    return s


def parse_row_thread_labels(row_path):
    """
    Parse the LEVEL THREAD section of a .row file.

    The interpretation is positional.

    Example:
        THREAD 1.1.1
        GPU_a2f80454.1
        GPU_a2f80454.2
        GPU_a2f80454.3

    becomes:
        {
            "THREAD 1.1.1": "THREAD 1.1.1",
            "THREAD 1.1.2": "GPU_a2f80454.1",
            "THREAD 1.1.3": "GPU_a2f80454.2",
            "THREAD 1.1.4": "GPU_a2f80454.3",
        }

    Returns:
        dict mapping Paraver thread object -> label_or_self
    """
    thread_to_label = {}

    in_thread_section = False
    current_prefix = None   # tuple like ("1", "1")
    current_index = None    # integer like 1

    with open(row_path) as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue

            if line.startswith("LEVEL THREAD SIZE"):
                in_thread_section = True
                current_prefix = None
                current_index = None
                continue

            if in_thread_section and line.startswith("LEVEL "):
                break

            if not in_thread_section:
                continue

            if line.startswith("THREAD "):
                obj = line.split()[1]   # e.g. 1.2.1
                parts = obj.split('.')
                if len(parts) != 3:
                    continue

                a, b, c = parts
                current_prefix = (a, b)
                try:
                    current_index = int(c)
                except ValueError:
                    current_prefix = None
                    current_index = None
                    continue

                # Header object maps to itself
                thread_obj = f"THREAD {a}.{b}.{current_index}"
                thread_to_label[thread_obj] = thread_obj

            else:
                # This line defines the next thread object in the same block
                if current_prefix is None or current_index is None:
                    continue

                current_index += 1
                a, b = current_prefix
                thread_obj = f"THREAD {a}.{b}.{current_index}"
                thread_to_label[thread_obj] = line
    ## print("LABEL: ", thread_to_label)
    return thread_to_label


def count_gpu_streams_by_mpi_rank(row_path):
    """
    Count GPU streams associated with each MPI rank from the Paraver .row file.

    Returns:
        {
            "total_streams": int,
            "streams_per_rank": int,
            "streams_by_rank": dict,
        }

    streams_per_rank values:
        0  -> no GPU streams detected
        >0 -> homogeneous number of streams per MPI rank
        -1 -> non-uniform number of streams across MPI ranks
    """
    thread_to_label = parse_row_thread_labels(row_path)

    streams_by_rank = defaultdict(int)

    for thread_obj, label in thread_to_label.items():
        if not is_gpu_stream_label(label):
            continue

        rank_id = mpi_rank_from_thread_object(thread_obj)
        if rank_id is None:
            continue

        streams_by_rank[rank_id] += 1

    total_streams = sum(streams_by_rank.values())

    counts = list(streams_by_rank.values())

    if not counts:
        streams_per_rank = 0
    elif len(set(counts)) == 1:
        streams_per_rank = counts[0]
    else:
        streams_per_rank = -1

    return {
        "total_streams": total_streams,
        "streams_per_rank": streams_per_rank,
        "streams_by_rank": dict(streams_by_rank),
    }


def parse_row_cpu_nodes(row_path):
    """
    Parse LEVEL CPU section of a .row file.

    Returns:
        dict mapping CPU index (1-based) -> node name
    """
    cpu_to_node = {}

    in_cpu_section = False
    cpu_index = 0

    with open(row_path) as f:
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

            if "." in line:
                _, node = line.split(".", 1)
                cpu_to_node[cpu_index] = node.strip()

    return cpu_to_node


def device_uuid_from_row_label(label):
    """
    Convert:
        GPU_a2f80454.1
    into:
        a2f80454

    Returns None for non-GPU labels such as 'THREAD 1.1.1'.
    """
    label = label.strip()

    if not label.startswith("GPU_"):
        return None

    body = label[len("GPU_"):]  # a2f80454.1

    if "." in body:
        gpu_uuid, _stream_id = body.split(".", 1)
    else:
        gpu_uuid = body

    gpu_uuid = gpu_uuid.strip()
    return gpu_uuid if gpu_uuid else None


def parse_row_thread_nodes(row_path):
    """
    Map each Paraver thread object to its node using the positional
    correspondence between LEVEL THREAD and LEVEL CPU.

    For the new Extrae GPU row format, LEVEL THREAD and LEVEL CPU
    entries describe the same execution objects in the same order.

    Returns:
        {
            "THREAD 1.1.1": "nid005274",
            "THREAD 1.1.2": "nid005274",
            ...
            "THREAD 1.5.1": "nid005307",
            "THREAD 1.5.2": "nid005307",
            ...
        }
    """
    cpu_to_node = parse_row_cpu_nodes(row_path)
    thread_to_node = {}

    in_thread_section = False
    current_prefix = None
    current_index = None
    position = 0

    with open(row_path) as f:
        for raw_line in f:
            line = raw_line.strip()

            if not line:
                continue

            if line.startswith("LEVEL THREAD SIZE"):
                in_thread_section = True
                current_prefix = None
                current_index = None
                position = 0
                continue

            if in_thread_section and line.startswith("LEVEL "):
                break

            if not in_thread_section:
                continue

            # Every entry in LEVEL THREAD corresponds to one
            # positional entry in LEVEL CPU.
            position += 1
            node = cpu_to_node.get(position)

            if line.startswith("THREAD "):
                obj = line.split()[1]
                parts = obj.split(".")

                if len(parts) != 3:
                    continue

                a, b, c = parts
                current_prefix = (a, b)

                try:
                    current_index = int(c)
                except ValueError:
                    current_prefix = None
                    current_index = None
                    continue

                thread_obj = f"THREAD {a}.{b}.{current_index}"

            else:
                if current_prefix is None or current_index is None:
                    continue

                current_index += 1
                a, b = current_prefix
                thread_obj = f"THREAD {a}.{b}.{current_index}"

            if node is not None:
                thread_to_node[thread_obj] = node

    return thread_to_node


def node_from_thread_object(thread_obj, cpu_to_node):
    """
    Infer node from Paraver thread object:
        THREAD 1.3.2
    """
    try:
        obj = thread_obj.split()[1]
        parts = obj.split(".")
        if len(parts) != 3:
            return None

        _app, task_idx, _thread_idx = parts
        task_idx = int(task_idx)
    except (IndexError, ValueError):
        return None

    return cpu_to_node.get(task_idx)

def build_thread_to_device_map_from_row(row_path):
    thread_to_label = parse_row_thread_labels(row_path)
    cpu_to_node = parse_row_cpu_nodes(row_path)
    thread_to_node = parse_row_thread_nodes(row_path)

    thread_to_device = {}

    for thread_obj, label in thread_to_label.items():
        device_key = device_key_from_row_label(
            label,
            thread_obj=thread_obj,
            cpu_to_node=cpu_to_node,
            thread_to_node=thread_to_node
        )

        if device_key is not None:
            thread_to_device[thread_obj] = device_key

    return thread_to_device


def parse_gpu_stream_stats(path, active_values=None, value_tol=1e-9, positive_only=False):
    """
    Parse a paramedir stream stats/csv file with rows like:
        1.1.2,START,DURATION,VALUE
    or
        THREAD 1.1.2,START,DURATION,VALUE

    Args:
        active_values: iterable of accepted values, e.g. (3.0, 7.0)
        positive_only: if True, keep rows with value > 0

    Returns:
        list of (thread_obj, start, end)
    where thread_obj is normalized to:
        "THREAD x.y.z"
    """
    intervals = []
    # The file has one row per burst, but few threads and values: each one is
    # checked once.
    threads = {}
    accepted = {}

    def is_accepted(text):
        try:
            value = float(text)
        except ValueError:
            return False
        if positive_only:
            return not value <= 0.0
        return active_values is None or any(
            abs(value - v) <= value_tol for v in active_values)

    with open(path) as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue

            if '\t' in line:
                parts = line.split('\t')
            elif ';' in line:
                parts = line.split(';')
            else:
                parts = line.split(',')

            if len(parts) < 4:
                continue

            if parts[3] not in accepted:
                accepted[parts[3]] = is_accepted(parts[3])
            if not accepted[parts[3]]:
                continue

            try:
                start = float(parts[1])
                duration = float(parts[2])
            except ValueError:
                continue

            if duration <= 0.0:
                continue

            if parts[0] not in threads:
                threads[parts[0]] = normalize_thread_object(parts[0].strip())
            thread_obj = threads[parts[0]]

            end = start + duration
            intervals.append((thread_obj, start, end))

    return intervals


def merge_intervals(intervals):
    """
    intervals: list of (start, end)
    returns a merged list of non-overlapping intervals.
    """
    if not intervals:
        return []

    intervals = sorted(intervals, key=lambda x: (x[0], x[1]))
    merged = [list(intervals[0])]

    for start, end in intervals[1:]:
        last_start, last_end = merged[-1]

        if start <= last_end:
            if end > last_end:
                merged[-1][1] = end
        else:
            merged.append([start, end])

    return [(s, e) for s, e in merged]


def subtract_intervals(intervals, mask_intervals):
    """
    Subtract mask_intervals from intervals.

    Both inputs are lists of (start, end). They do not need to be merged,
    but this function assumes normal interval semantics with start < end.

    Returns:
        list of (start, end) pieces from intervals not covered by mask_intervals
    """
    if not intervals:
        return []

    if not mask_intervals:
        return list(intervals)

    intervals = merge_intervals(intervals)
    mask_intervals = merge_intervals(mask_intervals)

    result = []
    j = 0

    for start, end in intervals:
        current = start

        while j < len(mask_intervals) and mask_intervals[j][1] <= current:
            j += 1

        k = j
        while k < len(mask_intervals):
            mstart, mend = mask_intervals[k]

            if mstart >= end:
                break

            if mstart > current:
                result.append((current, min(mstart, end)))

            current = max(current, mend)
            if current >= end:
                break

            k += 1

        if current < end:
            result.append((current, end))

    return result


def interval_union_length(intervals_a, intervals_b):
    """
    Return the total length of the union of two interval lists.
    """
    return sum_intervals(merge_intervals(list(intervals_a) + list(intervals_b)))


def sum_intervals(intervals):
    return sum(end - start for start, end in intervals)


def device_key_from_row_label(
    label,
    thread_obj=None,
    cpu_to_node=None,
    thread_to_node=None
):
    """
    Support legacy, UUID-based, and new generic GPU labels.

    Legacy:
        CUDA-D1.S1-as07r1b02 -> as07r1b02:D1
        HIP-D1.S1-nid006767  -> nid006767:D1

    UUID:
        GPU_a2f80454.1 -> <node>:a2f80454

    New Extrae:
        GPU-D1.S1 -> <node>:D1
    """
    label = label.strip()

    # ---------------------------------------------------------
    # UUID-based format
    # Keep current behavior for backwards compatibility.
    # ---------------------------------------------------------
    if label.startswith("GPU_"):
        body = label[len("GPU_"):]
        gpu_uuid = body.split(".", 1)[0]

        node = None

        if thread_obj is not None and thread_to_node is not None:
            node = thread_to_node.get(thread_obj)

        if node is None:
            return None

        return f"{node}:{gpu_uuid}"

    # ---------------------------------------------------------
    # New Extrae generic GPU format:
    #     GPU-D1.S1
    #
    # Node comes from positional LEVEL THREAD <-> LEVEL CPU
    # correspondence.
    # ---------------------------------------------------------
    if label.startswith("GPU-"):
        body = label[len("GPU-"):]          # D1.S1
        device_part = body.split(".", 1)[0] # D1

        node = None
        if thread_obj is not None and thread_to_node is not None:
            node = thread_to_node.get(thread_obj)

        if node is None:
            return None

        return f"{node}:{device_part}"

    # ---------------------------------------------------------
    # Legacy CUDA / HIP format
    # Node is already encoded in the label.
    # ---------------------------------------------------------
    match = CUDA_LEGACY_LABEL_RE.match(label)
    if match:
        device_part, node_part = match.group(1), match.group(2)

        return f"{node_part}:{device_part}"

    return None


def set_gpu_flattened_useful(trace_raw_data, host_units, devices,
                             available=True, trace_name=''):
    """Application-level useful time of a GPU trace, streams flattened.

    For every GPU trace (MPI+GPU, GPU without MPI, nsys2prv) and every
    option (-m simple/hybrid, -pop-model classic/talp), the units of the
    Application level are the Host units and the physical devices: the
    useful time of a device is the union of the kernels of all its streams,
    so a device with several streams counts once. Sets useful_tot,
    useful_avg and useful_max from useful_host(_max) and useful_device(_max).

    When the Host or Device measures are not available (no .row file, no
    stream or Host statistics) the three values are Non-Avail: the
    per-thread values would count each stream as a unit.

    When no kernel time is recorded on any device (useful_device = 0, e.g.
    OpenACC traced with an Extrae without the offload patch), the device
    activity was not traced: the three values are Non-Avail and a warning
    is printed, instead of counting the devices as idle units.
    Returns True when the values were set.
    """
    try:
        if not available:
            raise ValueError('GPU measures not available')
        useful_host = float(trace_raw_data['useful_host'])
        useful_host_max = float(trace_raw_data['useful_host_max'])
        useful_device = float(trace_raw_data['useful_device'])
        useful_device_max = float(trace_raw_data['useful_device_max'])
        units = int(host_units) + int(devices)
        useful_max = max(useful_host_max, useful_device_max)
        if int(devices) > 0 and useful_device <= 0.0:
            print('==WARNING== {}No kernel time recorded on the GPU streams: '
                  'the device activity was not traced, so the Application '
                  'and Device efficiencies are Non-Avail.'.format(
                      trace_name + ': ' if trace_name else ''))
            raise ValueError('no device activity recorded')
        if int(devices) <= 0 or units <= 0 or useful_max <= 0.0:
            raise ValueError('no units or no useful time')
    except (KeyError, TypeError, ValueError):
        for key in ('useful_tot', 'useful_avg', 'useful_max'):
            trace_raw_data[key] = 'Non-Avail'
        return False

    useful_tot = useful_host + useful_device
    trace_raw_data['useful_tot'] = useful_tot
    trace_raw_data['useful_avg'] = useful_tot / units
    trace_raw_data['useful_max'] = useful_max
    return True


# Kernel event of the GPU streams in Extrae traces (--comm-kernels). The
# code changes with the Extrae version and the runtime, so it is found by
# its label in the .pcf ("CUDA kernel execution", "HIP kernel execution",
# "CUDA kernel" in older versions), else by the usual codes. The launch on
# the host ("kernel instantiation") is not the kernel event.
EXTRAE_KERNEL_LABEL_RE = re.compile(r'^(CUDA|HIP) kernel( execution)?$',
                                    re.IGNORECASE)
EXTRAE_KERNEL_REFERENCE_CODES = (63000006, 63500006)
EXTRAE_KERNEL_VALUES_CFG = 'kernel_values_streams.cfg'

# NCCL kernels are Device communication, as in nsys2prv traces. Extrae can
# record them with their own event ("NCCL kernel execution", found by its
# label) or with the kernel event, where they are found by name
# (ncclKernel_..., ncclDevKernel_...).
EXTRAE_NCCL_LABEL_RE = re.compile(r'^(NCCL|RCCL) kernel( execution)?$',
                                  re.IGNORECASE)
NCCL_KERNEL_NAME_RE = re.compile(r'(nccl|rccl)(Dev)?Kernel', re.IGNORECASE)
EXTRAE_NCCL_VALUES_CFG = 'nccl_values_streams.cfg'


def resolve_extrae_kernel_code(pcf_path):
    """Code of the kernel event of an Extrae GPU trace, or None."""
    from nsys2prvevents import parse_pcf_event_types
    types = parse_pcf_event_types(pcf_path)
    for code, label in types:
        if EXTRAE_KERNEL_LABEL_RE.match(str(label).strip()):
            return int(code)
    codes = {int(code) for code, _label in types}
    for code in EXTRAE_KERNEL_REFERENCE_CODES:
        if code in codes:
            return code
    return None


def resolve_extrae_nccl(pcf_path, kernel_code):
    """NCCL kernels of an Extrae GPU trace.

    Returns (code of the NCCL kernel event or None, {value: name} of the
    NCCL kernels in the names of the kernel event).
    """
    from nsys2prvevents import parse_pcf_event_types
    nccl_code = None
    for code, label in parse_pcf_event_types(pcf_path):
        if EXTRAE_NCCL_LABEL_RE.match(str(label).strip()):
            nccl_code = int(code)
            break
    named, _unmatched = resolve_comm_kernels(
        pcf_path, kernel_code, [('NCCL', NCCL_KERNEL_NAME_RE)])
    return nccl_code, named


def write_extrae_kernel_values_cfg(root_dir, kernel_code, dest_dir,
                                   name=EXTRAE_KERNEL_VALUES_CFG):
    """Copy of kernel_values_streams.cfg with the kernel event of the trace
    (or its NCCL kernel event, with another file name)."""
    from nsys2prvevents import rewrite_cfg
    with open(os.path.join(root_dir, EXTRAE_KERNEL_VALUES_CFG)) as cfg_file:
        text = cfg_file.read()
    os.makedirs(dest_dir, exist_ok=True)
    path = os.path.join(dest_dir, name)
    with open(path, 'w') as out:
        out.write(rewrite_cfg(text, {EXTRAE_KERNEL_REFERENCE_CODES[0]: kernel_code}))
    return path


def comm_kernel_display_names(comm_kernels):
    """Short names of the kernels found, once each, in order."""
    names = []
    for name in comm_kernels.values():
        short = short_kernel_name(name)
        if short not in names:
            names.append(short)
    return names


def aggregate_gpu_metrics_from_stream_stats(useful_stats_path, memtransfer_stats_path, row_path,
                                            comm_kernel_stats_path=None,
                                            comm_kernel_values=(),
                                            nccl_stats_path=None,
                                            nccl_kernel_values=(),
                                            notcreated_stats_path=None):
    """
    Aggregate GPU metrics per device using the .row file as the authoritative
    mapping from Paraver thread objects to CUDA device labels.

    Definitions implemented explicitly:

      useful_device:
          flattened useful computation per device
          = | union(useful intervals from all streams in the device) |

      useful_memtransf_device:
          useful + non-overlapped memtransfer per device
          = |useful_flat| + |memtransfer_flat minus useful_flat|

    This matches the interpretation:
      - overlapping useful across streams is counted once
      - transfer overlapping useful is considered computation
      - only transfer not already covered by useful adds extra duration

    Useful computation is the Running state (1) of the GPU stream threads,
    which coincides with kernel execution. Memory transfers are the state 17
    (Memory transfer) intervals of the GPU stream threads.

    Both states also appear on host threads (host computation, and the host
    side of synchronous copies); those intervals are not device activity and
    are ignored.

    --comm-kernels: comm_kernel_stats_path is the kernel of each burst of the
    streams (kernel_values_streams.cfg) and comm_kernel_values the kernels
    given with the option. Per stream, the Running time of these kernels is
    taken out of the useful time and added to the communication of the
    device, as the memory transfers. Without them the result is the same as
    before.

    NCCL kernels are always communication: nccl_stats_path is the NCCL
    kernel event of the streams (every burst is an NCCL kernel), and
    nccl_kernel_values the kernels with an NCCL name in
    comm_kernel_stats_path.

    notcreated_stats_path: the Not created state (2) of the streams; a GPU is
    not created while all its streams are not created, before its first
    kernel or transfer or after its last one (per_device
    'not_created_intervals').
    """
    thread_to_device = build_thread_to_device_map_from_row(row_path)
    host_threads = {
        thread_obj
        for thread_obj, label in parse_row_thread_labels(row_path).items()
        if str(label).strip().startswith('THREAD ')
    }

    useful_rows = parse_gpu_stream_stats(useful_stats_path, positive_only=True)

    comm_kernels_by_stream = defaultdict(list)
    if (comm_kernel_values and comm_kernel_stats_path
            and os.path.exists(comm_kernel_stats_path)):
        for thread_obj, start, end in parse_gpu_stream_stats(
                comm_kernel_stats_path,
                active_values=[float(value) for value in comm_kernel_values]):
            if thread_obj in thread_to_device:
                comm_kernels_by_stream[thread_obj].append((start, end))

    nccl_by_stream = defaultdict(list)
    nccl_rows = []
    if nccl_stats_path and os.path.exists(nccl_stats_path):
        nccl_rows.extend(parse_gpu_stream_stats(nccl_stats_path,
                                                positive_only=True))
    if (nccl_kernel_values and comm_kernel_stats_path
            and os.path.exists(comm_kernel_stats_path)):
        nccl_rows.extend(parse_gpu_stream_stats(
            comm_kernel_stats_path,
            active_values=[float(value) for value in nccl_kernel_values]))
    for thread_obj, start, end in nccl_rows:
        if thread_obj in thread_to_device:
            nccl_by_stream[thread_obj].append((start, end))

    useful_by_rank = defaultdict(list)

    if memtransfer_stats_path and os.path.exists(memtransfer_stats_path):
        memtransfer_rows = parse_gpu_stream_stats(memtransfer_stats_path, positive_only=True)
    else:
        memtransfer_rows = []

    useful_by_device = defaultdict(list)
    memtransfer_by_device = defaultdict(list)

    unknown_useful_threads = set()
    unknown_memtransfer_threads = set()

    running_by_stream = defaultdict(list)
    for thread_obj, start, end in useful_rows:
        device_key = thread_to_device.get(thread_obj)
        if device_key is None:
            if thread_obj not in host_threads:
                unknown_useful_threads.add(thread_obj)
            continue
        running_by_stream[thread_obj].append((start, end))

    # Useful time of each stream: Running, without the kernels given with
    # --comm-kernels (they go to the communication of the device).
    kernel_by_device = defaultdict(list)
    comm_kernel_by_device = defaultdict(list)
    nccl_by_device = defaultdict(list)
    # A stream can have only NCCL kernels, not recorded as Running.
    for thread_obj in nccl_by_stream:
        running_by_stream.setdefault(thread_obj, [])
    for thread_obj, running in running_by_stream.items():
        device_key = thread_to_device[thread_obj]
        useful = merge_intervals(running)
        kernel_by_device[device_key].extend(useful)
        if thread_obj in nccl_by_stream:
            nccl = merge_intervals(nccl_by_stream[thread_obj])
            # The Running time of the NCCL kernels, or the time of their
            # events when the trace records them with another state.
            nccl = (subtract_intervals(useful,
                                       subtract_intervals(useful, nccl))
                    or nccl)
            useful = subtract_intervals(useful, nccl)
            nccl_by_device[device_key].extend(nccl)
            memtransfer_by_device[device_key].extend(nccl)
        if thread_obj in comm_kernels_by_stream:
            comm_kernel = subtract_intervals(
                useful, subtract_intervals(
                    useful, comm_kernels_by_stream[thread_obj]))
            useful = subtract_intervals(useful, comm_kernel)
            comm_kernel_by_device[device_key].extend(comm_kernel)
            memtransfer_by_device[device_key].extend(comm_kernel)

        useful_by_device[device_key].extend(useful)

        rank_id = mpi_rank_from_thread_object(thread_obj)
        if rank_id is not None:
            useful_by_rank[rank_id].extend(useful)


    for thread_obj, start, end in memtransfer_rows:
        device_key = thread_to_device.get(thread_obj)
        if device_key is None:
            if thread_obj not in host_threads:
                unknown_memtransfer_threads.add(thread_obj)
            continue
        memtransfer_by_device[device_key].append((start, end))

    all_devices = sorted(set(useful_by_device.keys()) | set(memtransfer_by_device.keys()))

    streams_of_device = defaultdict(list)
    for thread_obj, device_key in thread_to_device.items():
        streams_of_device[device_key].append(thread_obj)
    not_created_by_stream = defaultdict(list)
    if notcreated_stats_path and os.path.exists(notcreated_stats_path):
        for thread_obj, start, end in parse_gpu_stream_stats(
                notcreated_stats_path, positive_only=True):
            if thread_obj in thread_to_device:
                not_created_by_stream[thread_obj].append((start, end))

    result = {
        'useful_device_total': 0.0,
        'useful_device_max': 0.0,
        'useful_memtransf_device_total': 0.0,
        'useful_memtransf_device_max': 0.0,
        'comm_kernel_total': 0.0,
        'nccl_total': 0.0,
        'kernel_total': 0.0,
        'per_device': {},
        'useful_device_by_rank': {},
        'unknown_useful_threads': sorted(unknown_useful_threads),
        'unknown_memtransfer_threads': sorted(unknown_memtransfer_threads),
    }


    for device_key in all_devices:
        useful_raw = useful_by_device.get(device_key, [])
        memtransfer_raw = memtransfer_by_device.get(device_key, [])

        # 1) Flatten useful per device
        useful_flat = merge_intervals(useful_raw)
        useful_total = sum_intervals(useful_flat)

        # 2) Flatten memtransfer per device
        memtransfer_flat = merge_intervals(memtransfer_raw)
        memtransfer_total = sum_intervals(memtransfer_flat)

        # 3) Keep only transfer not already covered by useful
        memtransfer_only = subtract_intervals(memtransfer_flat, useful_flat)
        memtransfer_only_total = sum_intervals(memtransfer_only)

        # 4) Useful + memory transfer according to TALP explanation
        useful_memtransf_total = useful_total + memtransfer_only_total

        # Kernels given with --comm-kernels, and all the kernels.
        comm_kernel_total = sum_intervals(
            merge_intervals(comm_kernel_by_device.get(device_key, [])))
        result['comm_kernel_total'] += comm_kernel_total
        nccl_total = sum_intervals(
            merge_intervals(nccl_by_device.get(device_key, [])))
        result['nccl_total'] += nccl_total
        result['kernel_total'] += sum_intervals(
            merge_intervals(kernel_by_device.get(device_key, [])))

        # Not created: all the streams of the device not created yet (or
        # anymore), outside its useful and transfer time.
        streams = streams_of_device.get(device_key) or []
        not_created = None
        for thread_obj in streams:
            intervals = merge_intervals(not_created_by_stream.get(thread_obj,
                                                                  []))
            not_created = (intervals if not_created is None else
                           subtract_intervals(not_created, subtract_intervals(
                               not_created, intervals)))
            if not not_created:
                break
        not_created = subtract_intervals(
            subtract_intervals(not_created or [], useful_flat),
            memtransfer_only)
        # Only before the first activity of the GPU (kernel or transfer) and
        # after the last one: some Extrae versions also write Not created in
        # the gaps between the kernels of a stream that exists (SIESTA,
        # 59600 gaps in one stream), which are idle time.
        busy = merge_intervals(list(useful_flat) + list(memtransfer_flat))
        if busy:
            first, last = busy[0][0], busy[-1][1]
            not_created = [(start, end) for start, end in not_created
                           if end <= first or start >= last]

        result['per_device'][device_key] = {
            'not_created_intervals': not_created,
            'useful_total': useful_total,
            'memtransfer_total': memtransfer_total,
            'memtransfer_only_total': memtransfer_only_total,
            'useful_memtransf_total': useful_memtransf_total,
            'comm_kernel_total': comm_kernel_total,
            'nccl_total': nccl_total,
            'useful_intervals_merged': useful_flat,
            'memtransfer_intervals_merged': memtransfer_flat,
            'memtransfer_only_intervals': memtransfer_only,
        }

        result['useful_device_total'] += useful_total
        result['useful_memtransf_device_total'] += useful_memtransf_total

        if useful_total > result['useful_device_max']:
            result['useful_device_max'] = useful_total

        if useful_memtransf_total > result['useful_memtransf_device_max']:
            result['useful_memtransf_device_max'] = useful_memtransf_total

    # ------------------------------------------------------------
    # Rank-level GPU useful aggregation.
    # This is used by the classic MPI+GPU hybrid model:
    # Useful_hybrid_rank[i] = Useful_host_rank[i] + Useful_device_rank[i]
    # ------------------------------------------------------------
    for rank_id, intervals in useful_by_rank.items():
        useful_rank_flat = merge_intervals(intervals)
        result['useful_device_by_rank'][rank_id] = sum_intervals(useful_rank_flat)

    return result

# ----------------------------------------------------------------------
# JOBS setting depending on Memory and traces size.
# ----------------------------------------------------------------------

def get_available_memory_bytes():
    try:
        with open('/proc/meminfo') as f:
            for line in f:
                if line.startswith('MemAvailable:'):
                    return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None

def estimate_mem_per_worker_bytes(trace_list, cmdl_args):
    if cmdl_args.mem_per_worker_gb is not None:
        return int(cmdl_args.mem_per_worker_gb * (1024 ** 3))

    estimates = []
    for trace in trace_list:
        size = os.path.getsize(trace)

        if trace.endswith('.prv.gz'):
            estimate = max(2 * 1024**3, 4 * size)
        else:
            estimate = max(1 * 1024**3, 2 * size)

        estimates.append(estimate)

    return max(estimates) if estimates else 1 * 1024**3

def resolve_job_count(trace_list, cmdl_args):
    core_count = os.cpu_count() or 1
    trace_cap = len(trace_list)

    available_mem = get_available_memory_bytes()
    if available_mem is not None:
        usable_mem = int(0.8 * available_mem)
        mem_per_worker = estimate_mem_per_worker_bytes(trace_list, cmdl_args)
        memory_cap = max(1, usable_mem // mem_per_worker)
    else:
        memory_cap = core_count

    hard_cap = min(trace_cap, core_count, memory_cap)

    if str(cmdl_args.jobs).lower() == 'auto':
        jobs = hard_cap
    else:
        requested_jobs = max(1, int(cmdl_args.jobs))
        jobs = min(requested_jobs, hard_cap)

    return max(1, jobs), {
        'trace_cap': trace_cap,
        'core_cap': core_count,
        'memory_cap': memory_cap,
        'available_mem': available_mem,
    }


# ----------------------------------------------------------------------
# Main functions to processes rawdata.
# ----------------------------------------------------------------------
def init_cfgs():
    """Build cfg dictionary once."""
    cfgs = {}
    cfgs['root_dir'] = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'cfgs')
    cfgs['timings'] = os.path.join(cfgs['root_dir'], 'timings.cfg')
    cfgs['runtime'] = os.path.join(cfgs['root_dir'], 'runtime_app.cfg')
    cfgs['cycles'] = os.path.join(cfgs['root_dir'], 'cycles.cfg')
    cfgs['instructions'] = os.path.join(cfgs['root_dir'], 'instructions.cfg')
    cfgs['frequency_avg'] = os.path.join(cfgs['root_dir'],'frequency_avg_value.cfg')
    cfgs['flushing'] = os.path.join(cfgs['root_dir'], 'flushing.cfg')
    cfgs['mpi_io'] = os.path.join(cfgs['root_dir'], 'mpi-io-reverse.cfg')
    cfgs['outside_mpi'] = os.path.join(cfgs['root_dir'], 'mpi-call-outside.cfg')
    cfgs['io_call'] = os.path.join(cfgs['root_dir'], 'io-call-reverse.cfg')
    cfgs['io_cycles'] = os.path.join(cfgs['root_dir'], 'io-call-cycles.cfg')
    cfgs['io_inst'] = os.path.join(cfgs['root_dir'], 'io-call-instructions.cfg')
    cfgs['mpiio_cycles'] = os.path.join(cfgs['root_dir'], 'mpi-io-cycles.cfg')
    cfgs['mpiio_inst'] = os.path.join(cfgs['root_dir'], 'mpi-io-instructions.cfg')
    cfgs['flushing_cycles'] = os.path.join(cfgs['root_dir'], 'flushing-cycles.cfg')
    cfgs['flushing_inst'] = os.path.join(cfgs['root_dir'], 'flushing-inst.cfg')
    cfgs['burst_useful'] = os.path.join(cfgs['root_dir'], 'burst_useful.cfg')
    

    # Global GPU stream extractors
    ### CUDA
    cfgs['useful_host'] = os.path.join(cfgs['root_dir'], 'useful_host.cfg')
    # Useful computation on the GPU streams: state 1 (Running), for CUDA and
    # HIP. The kernel event code changes between Extrae versions.
    cfgs['useful_streams'] = os.path.join(cfgs['root_dir'], 'useful_streams_state.cfg')
    # Memory transfers: state 17 (Memory transfer), for CUDA and HIP. The
    # transfer event code changes between Extrae versions.
    cfgs['memtransfer_streams'] = os.path.join(cfgs['root_dir'], 'memtransfer_streams_state.cfg')
    cfgs['notcreated_streams'] = os.path.join(cfgs['root_dir'], 'notcreated_streams_state.cfg')

    ### HIP
    cfgs['useful_host_hip'] = os.path.join(cfgs['root_dir'], 'useful_host_hip.cfg')
    cfgs['useful_streams_hip'] = os.path.join(cfgs['root_dir'], 'useful_streams_state.cfg')
    cfgs['memtransfer_streams_hip'] = os.path.join(cfgs['root_dir'], 'memtransfer_streams_state.cfg')

    # OpenMP TALP-style timing extractors
    cfgs['omp_useful_regions'] = os.path.join(cfgs['root_dir'], '2d-Useful-duration-in-parallelregion.cfg')
    cfgs['mpi_time'] = os.path.join(cfgs['root_dir'], 'mpi-time.cfg')
    cfgs['omp_sched_fork_join'] = os.path.join(cfgs['root_dir'], 'sched_fork_join.cfg')
    cfgs['useful_duration'] = os.path.join(cfgs['root_dir'], 'useful-duration.cfg')
    cfgs['useful_outside_omp'] = os.path.join(cfgs['root_dir'], 'useful_outside_omp.cfg')

    # I/O cfgs
    cfgs['io_calls_time'] = os.path.join(cfgs['root_dir'], 'io-calls-time.cfg')
    cfgs['io_calls_count'] = os.path.join(cfgs['root_dir'], 'io-calls-count.cfg')
    cfgs['mpiio_calls_time'] = os.path.join(cfgs['root_dir'], 'mpiio-calls-time.cfg')
    cfgs['mpiio_calls_count'] = os.path.join(cfgs['root_dir'], 'mpiio-calls-count.cfg')
    cfgs['io_requests_filter'] = os.path.join(cfgs['root_dir'], 'io-requests-filter.xml')

    return cfgs

def parse_omp_region_imbalance(path):
    """
    Parse a table where:
      rows    = OpenMP threads
      columns = OpenMP parallel regions
      values  = useful time per thread in each region

    Returns:
      {
        'useful_in_regions': total useful time inside OpenMP regions,
        'imbalance': total imbalance time across regions,
      }
    """
    rows = []

    with open(path) as f:
        for raw_line in f:
            line = raw_line.rstrip('\n')
            parts = line.split('\t')

            if not parts:
                continue

            key = parts[0].strip()

            if key in SUMMARY_KEYS:
                continue

            if not key.startswith('THREAD '):
                continue

            values = []
            for value in parts[1:]:
                if value == '':
                    continue
                try:
                    values.append(float(value))
                except ValueError:
                    pass

            if values:
                rows.append(values)

    if not rows:
        return {
            'useful_in_regions': 0.0,
            'imbalance': 0.0,
        }

    ncols = max(len(row) for row in rows)

    useful_total = 0.0
    imbalance_total = 0.0

    for col in range(ncols):
        col_values = []
        for row in rows:
            if col < len(row):
                col_values.append(row[col])
            else:
                col_values.append(0.0)

        max_value = max(col_values)
        useful_total += sum(col_values)
        imbalance_total += sum(max_value - value for value in col_values)

    return {
        'useful_in_regions': useful_total,
        'imbalance': imbalance_total,
    }


def parse_master_thread_values(path, skip_header=True):
    """
    Parse per-thread stats and return values only for OpenMP master threads.

    Master thread convention:
        THREAD app.task.1

    Returns:
        dict mapping task id -> value
        example: {"1": 212540.69, "2": 90248.95}
    """
    values = {}

    with open(path) as f:
        if skip_header:
            next(f, None)

        for raw_line in f:
            line = raw_line.rstrip('\n')
            parts = line.split('\t')

            if not parts:
                continue

            key = parts[0].strip()

            if key in SUMMARY_KEYS:
                continue

            if not key.startswith("THREAD "):
                continue

            thread_id = key.split()[1]
            thread_parts = thread_id.split(".")

            if len(thread_parts) != 3:
                continue

            app_id, task_id, thread_idx = thread_parts

            if thread_idx != "1":
                continue

            value = 0.0
            for field in parts[1:]:
                if field == "":
                    continue
                try:
                    value += float(field)
                except ValueError:
                    pass

            values[task_id] = value

    return values


def process_one_trace(trace, trace_process_count, trace_task_per_node_value,
                      trace_mode_value, trace_tasks_value, trace_threads_value,
                      cmdl_args, cfgs, dimemas_available, path_dest,):
    """
    Analyze one trace and return isolated per-trace results.

    Returns:
      {
        "trace": trace,
        "trace_mode": trace_mode_value,
        "trace_process_count": trace_process_count,
        "trace_task_per_node": trace_task_per_node_value,
        "trace_tasks": trace_tasks_value,
        "trace_threads": trace_threads_value,
        "raw_data": trace_raw_data,
        "io_data": trace_io_data,
        "mpi_proc_count": int or None,
      }
    """
    if is_nsys2prv_mode(trace_mode_value):
        return process_one_nsys2prv_trace(
            trace, trace_process_count, trace_task_per_node_value,
            trace_mode_value, trace_tasks_value, trace_threads_value,
            cmdl_args, cfgs, path_dest)

    trace_raw_data = create_trace_raw_data()
    trace_io_data = create_io_raw_data()

    # Dimemas is not run again on a simulated trace with worker threads or GPU
    # streams (see simulatedtraces).
    skip_simulation = (cmdl_args.skip_simulation
                       or skip_resimulation(trace, trace_mode_value, cmdl_args))

    mpi_proc_count = None

    execution_mapping = get_execution_mapping(
        trace,
        trace_mode_value,
    )


    # Create process-specific scratch directory
    base_name = os.path.basename(trace)
    if base_name.endswith(".prv.gz"):
        base_name = base_name[:-7]
    elif base_name.endswith(".prv"):
        base_name = base_name[:-4]

    # Intermediate files are written in the scratch folder of the trace
    # (trace_name is a prefix there); the trace folder is only read.
    local_path_dest = os.path.join(path_dest, trace_folder(trace, cmdl_args))
    os.makedirs(local_path_dest, exist_ok=True)
    trace_cfgs_dir = trace_cfg_dir(trace, cmdl_args)

    trace_name_control, trace_name = get_trace_names(trace, trace_process_count)
    trace_name = os.path.join(local_path_dest, os.path.basename(trace_name))
    row_path = trace_name_control + '.row'

    if os.path.exists(row_path):
        trace_raw_data['count_host_threads'] = \
            count_host_threads_from_row(row_path)
    else:
        trace_raw_data['count_host_threads'] = 0

    time_tot = time.time()

    line = 'Analyzing ' + os.path.basename(trace)
    line += ' (' + str(trace_process_count) + ' processes'
    line += ', ' + str(trace_task_per_node_value) + ' tasks per node'
    line += ', ' + str(trace_mode_value) + ' mode'
    line += ', ' + human_readable(os.path.getsize(trace)) + ')'
    print(line)

    is_detailed_mpi = trace_mode_value[:12] == 'Detailed+MPI'
    is_burst_mpi = trace_mode_value[:9] == 'Burst+MPI'
    is_detailed_mpi_family = trace_mode_value in (
        'Detailed+MPI',
        'Detailed+MPI+OpenMP',
        'Detailed+MPI+CUDA',
    )
 
    is_openmp = trace_mode_value in (
        'Detailed+OpenMP',
        'Detailed+MPI+OpenMP',
    )

    is_mpi_omp = (
        trace_mode_value == 'Detailed+MPI+OpenMP'
    )

    is_cuda = trace_mode_value in ('Detailed+MPI+CUDA', 'Detailed+CUDA')
    is_hip = trace_mode_value in ('Detailed+MPI+HIP', 'Detailed+HIP')

    is_mpi_gpu = trace_mode_value in ('Detailed+MPI+CUDA', 'Detailed+MPI+HIP')

    # GPU without MPI. The Host useful time and the per-device aggregation
    # are computed with every option, because the Application level of all
    # GPU traces flattens the streams of each device; the Host/Device model
    # itself is used only with the TALP-style metrics (hybridmetrics).
    is_host_gpu = is_host_gpu_mode(trace_mode_value)

    if getattr(cmdl_args, 'comm_kernels', None) and not (is_mpi_gpu or is_host_gpu):
        print('==WARNING== --comm-kernels is only used with GPU traces; '
              'ignored for this trace.')

    mapping_devices = None
    trace_sim = ''
    trace_name_sim = ''
    
    gpu_useful_stats = None
    extrae_gpu_runs = {}
    complementary = complementary_enabled(cmdl_args)
    gpu_memtransfer_stats = None
    gpu_notcreated_stats = None
    gpu_comm_kernel_stats = None
    gpu_nccl_stats = None
    comm_kernels = OrderedDict()
    nccl_kernels = OrderedDict()
    nccl_code = None
    time_pmd_sim = 0.0

    # ------------------------------------------------------------
    # 1) Run paramedir on original trace
    # ------------------------------------------------------------
    cmd_base = ['paramedir', trace]

    cmd_base.extend([cfgs['timings'], trace_name + '.timings.stats.csv'])
    cmd_base.extend([cfgs['runtime'], trace_name + '.runtime.stats.csv'])
    cmd_base.extend([cfgs['cycles'], trace_name + '.cycles.stats.csv'])
    cmd_base.extend([cfgs['instructions'], trace_name + '.instructions.stats.csv'])
    cmd_base.extend([cfgs['flushing'], trace_name + '.flushing.stats.csv'])
    cmd_base.extend([cfgs['io_call'], trace_name + '.posixio_call.stats.csv'])
    cmd_base.extend([cfgs['io_cycles'], trace_name + '.posixio-cycles.stats.csv'])
    cmd_base.extend([cfgs['io_inst'], trace_name + '.posixio-inst.stats.csv'])
    cmd_base.extend([cfgs['flushing_cycles'], trace_name + '.flushing-cycles.stats.csv'])
    cmd_base.extend([cfgs['flushing_inst'], trace_name + '.flushing-inst.stats.csv'])
    cmd_base.extend([cfgs['frequency_avg'],trace_name + '.frequency_avg.stats.csv'])

    ## new I/O cfgs
    cmd_base.extend([cfgs['io_calls_time'], trace_name + '.io_calls_time.stats.csv'])
    cmd_base.extend([cfgs['io_calls_count'], trace_name + '.io_calls_count.stats.csv'])


    if is_detailed_mpi:
        cmd_base.extend([cfgs['mpi_io'], trace_name + '.mpi_io.stats.csv'])
        cmd_base.extend([cfgs['outside_mpi'], trace_name + '.outside_mpi.stats.csv'])
        cmd_base.extend([cfgs['mpiio_cycles'], trace_name + '.mpiio-cycles.stats.csv'])
        cmd_base.extend([cfgs['mpiio_inst'], trace_name + '.mpiio-inst.stats.csv'])
        cmd_base.extend([cfgs['mpiio_calls_time'], trace_name + '.mpiio_calls_time.stats.csv'])
        cmd_base.extend([cfgs['mpiio_calls_count'], trace_name + '.mpiio_calls_count.stats.csv'])


    if is_burst_mpi:
        cmd_base.extend([cfgs['burst_useful'], trace_name + '.burst_useful.stats.csv'])

    
    if is_cuda:
        useful_host_cfg = cfgs['useful_host']
        useful_streams_cfg = cfgs['useful_streams']
        memtransfer_streams_cfg = cfgs['memtransfer_streams']

    elif is_hip:
        useful_host_cfg = cfgs['useful_host_hip']
        useful_streams_cfg = cfgs['useful_streams_hip']
        memtransfer_streams_cfg = cfgs['memtransfer_streams_hip']    
    
    
    
    if is_host_gpu or is_mpi_gpu:
        cmd_base.extend([
            useful_host_cfg,
            trace_name + '.useful_host.stats.csv'
        ])

        # Count GPU devices
        mapping_devices = get_device_stream_id_mapping(trace)
        gpu_devices = len(mapping_devices)

        trace_raw_data['count_devices'] = gpu_devices

        print("==> Count of devices: ", gpu_devices)

        # Count GPU streams from the Paraver .row hierarchy
        if os.path.exists(row_path):
            gpu_stream_info = count_gpu_streams_by_mpi_rank(row_path)

            trace_raw_data['count_gpu_streams'] = (
                gpu_stream_info['total_streams']
            )

            trace_raw_data['gpu_streams_per_rank'] = (
                gpu_stream_info['streams_per_rank']
            )

            print(
                "==> Count of GPU streams: ",
                gpu_stream_info['total_streams']
            )

            if gpu_stream_info['streams_per_rank'] == -1:
                print(
                    "==> GPU streams per MPI rank: non-uniform"
                )
            else:
                print(
                    "==> GPU streams per MPI rank: ",
                    gpu_stream_info['streams_per_rank']
                )

            if cmdl_args.debug:
                print(
                    "==DEBUG== GPU streams by MPI rank: ",
                    gpu_stream_info['streams_by_rank']
                )

        else:
            trace_raw_data['count_gpu_streams'] = 0
            trace_raw_data['gpu_streams_per_rank'] = 0

            print(
                "==WARNING== Cannot count GPU streams: "
                "{} not found.".format(row_path)
            )

        gpu_useful_stats = (
            trace_name + '.useful_streams.stats.csv'
        )

        gpu_memtransfer_stats = (
            trace_name + '.memtransfer_streams.stats.csv'
        )

        cmd_base.extend([
            useful_streams_cfg,
            gpu_useful_stats
        ])

        cmd_base.extend([
            memtransfer_streams_cfg,
            gpu_memtransfer_stats
        ])

        # Not created state of the GPU streams: the time before a GPU has
        # any stream is part of its idle time (Device time model).
        gpu_notcreated_stats = trace_name + '.notcreated_streams.stats.csv'
        cmd_base.extend([cfgs['notcreated_streams'], gpu_notcreated_stats])

        # Complementary Metrics of Extrae GPU traces: CUDA/HIP and MPI calls
        # of the Host, kernels and their launch configuration (cfgs with the
        # event codes of the .pcf of the trace).
        extrae_gpu_codes = extraegpu.resolve_codes(trace_name_control + '.pcf')
        # Without the Complementary Metrics, only the GPU calls of the Host:
        # W of Offloading Efficiency.
        extrae_gpu_runs = extraegpu.prepare_cfgs(
            trace_name, extrae_gpu_codes, with_mpi=is_mpi_gpu,
            names=None if complementary else ('gpu_calls_time',),
            cfg_dir=trace_cfgs_dir)
        for extrae_cfg, extrae_stats in extrae_gpu_runs.values():
            cmd_base.extend([extrae_cfg, extrae_stats])
        # --comm-kernels: kernels taken as Device communication. Their
        # values are found by name in the .pcf; one more timeline gives the
        # kernel of each burst of the streams (only when a name matches).
        kernel_code = resolve_extrae_kernel_code(trace_name_control + '.pcf')
        if getattr(cmdl_args, 'comm_kernels', None):
            comm_kernels, comm_unmatched = resolve_comm_kernels(
                trace_name_control + '.pcf', kernel_code, cmdl_args.comm_kernels)
            if kernel_code is None:
                print('==WARNING== --comm-kernels: no kernel event in the .pcf; '
                      'all kernels are useful time.')
            else:
                print_comm_kernels(comm_kernels, comm_unmatched,
                                   display_name=short_kernel_name)

        # NCCL kernels: always Device communication, by their own event or
        # by their name in the kernel event. Kernels given by the user with
        # --comm-kernels are reported with the option.
        nccl_code, nccl_kernels = resolve_extrae_nccl(
            trace_name_control + '.pcf', kernel_code)
        for value in comm_kernels:
            nccl_kernels.pop(value, None)
        kernel_cfgs_dir = trace_cfgs_dir
        if comm_kernels or nccl_kernels:
            gpu_comm_kernel_stats = trace_name + '.kernel_values_streams.stats.csv'
            cmd_base.extend([
                write_extrae_kernel_values_cfg(
                    cfgs['root_dir'], kernel_code, kernel_cfgs_dir),
                gpu_comm_kernel_stats
            ])
        if nccl_code is not None:
            gpu_nccl_stats = trace_name + '.nccl_values_streams.stats.csv'
            cmd_base.extend([
                write_extrae_kernel_values_cfg(
                    cfgs['root_dir'], nccl_code, kernel_cfgs_dir,
                    name=EXTRAE_NCCL_VALUES_CFG),
                gpu_nccl_stats
            ])

  
    if is_openmp:
        cmd_base.extend([
            cfgs['omp_useful_regions'],
            trace_name + '.omp_useful_regions.stats.csv'
        ])

        cmd_base.extend([
            cfgs['omp_sched_fork_join'],
            trace_name + '.omp_sched_fork_join.stats.csv'
        ])

        cmd_base.extend([
            cfgs['useful_duration'],
            trace_name + '.useful_duration.stats.csv'
        ])

        cmd_base.extend([
            cfgs['useful_outside_omp'],
            trace_name + '.useful_outside_omp.stats.csv'
        ])

    if is_mpi_omp:
        cmd_base.extend([
            cfgs['mpi_time'],
            trace_name + '.mpi_time.stats.csv'
        ])

    time_base = time.time()
    run_command(cmd_base, cmdl_args)
    filter_io_request_events(
        trace, trace_name, trace_name_control, cfgs, cmdl_args)
    time_base = time.time() - time_base


    if cmdl_args.debug:
        print(
            "==DEBUG== Execution mapping:",
            trace,
            execution_mapping,
        )


    # ------------------------------------------------------------
    # 2) Optional Dimemas simulation
    # ------------------------------------------------------------
    if dimemas_available and not skip_simulation:
        if is_detailed_mpi_family and os.path.exists(trace_name + '.outside_mpi.stats.csv'):
            time_dim = time.time()

            trace_sim = create_ideal_trace(
                trace,
                trace_process_count,
                trace_task_per_node_value,
                trace_mode_value,
                trace_tasks_value,
                trace_threads_value,
                cmdl_args,
                out_dir=local_path_dest
            )

            if trace_sim:
                trace_name_sim = trace_sim[:-4]

            time_dim = time.time() - time_dim
            if trace_sim != '':
                print('Successfully created simulated trace with Dimemas in {0:.1f} seconds.'.format(time_dim))
            else:
                print('Failed to create simulated trace with Dimemas.')
            
            if cmdl_args.hyb_mpiomp and trace_mode_value == 'Detailed+MPI+OpenMP':
                time_dim = time.time()
                cmdl_args.ideal_omp = True
                cmdl_args.simulation_openmp = True
                hybrid_trace_sim = create_ideal_trace(
                    trace,
                    trace_process_count,
                    trace_task_per_node_value,
                    trace_mode_value,
                    trace_tasks_value,
                    trace_threads_value,
                    cmdl_args,
                    "_hybrid",
                    out_dir=local_path_dest
                )

                if hybrid_trace_sim:
                    hybrid_trace_name_sim = hybrid_trace_sim[:-4]
                else:
                    hybrid_trace_name_sim = ""

                time_dim = time.time() - time_dim
                if hybrid_trace_sim != '':
                    print('Successfully created Hybrid simulated trace with Dimemas in {0:.1f} seconds.'.format(time_dim))
                else:
                    print('Failed to create Hybrid simulated trace with Dimemas.')

    if dimemas_available and os.path.exists(trace_name + '.outside_mpi.stats.csv') and not skip_simulation:
        if is_detailed_mpi_family and trace_sim != '':
            cmd_ideal = ['paramedir', trace_sim]
            cmd_ideal.extend([cfgs['timings'], trace_name_sim + '.timings.stats.csv'])
            cmd_ideal.extend([cfgs['runtime'], trace_name_sim + '.runtime.stats.csv'])
            cmd_ideal.extend([cfgs['outside_mpi'], trace_name_sim + '.outside_mpi.stats.csv'])

            time_pmd_sim = time.time()
            run_command(cmd_ideal, cmdl_args)
            time_pmd_sim = time.time() - time_pmd_sim
            #print(f'Simulated trace analyzed with paramedir in: {time_pmd_sim:.1f} s')
        
        if cmdl_args.hyb_mpiomp and trace_mode_value == 'Detailed+MPI+OpenMP':
            if is_detailed_mpi_family and hybrid_trace_sim != '':
                cmd_ideal = ['paramedir', hybrid_trace_sim]
                cmd_ideal.extend([cfgs['timings'], hybrid_trace_name_sim + '.timings.stats.csv'])
                cmd_ideal.extend([cfgs['runtime'], hybrid_trace_name_sim + '.runtime.stats.csv'])
                cmd_ideal.extend([cfgs['outside_mpi'], hybrid_trace_name_sim + '.outside_mpi.stats.csv'])

                time_pmd_sim_hybrid = time.time()
                run_command(cmd_ideal, cmdl_args)
                time_pmd_sim = time_pmd_sim + (time.time() - time_pmd_sim_hybrid)

                    
    # ------------------------------------------------------------
    # 3) Validate generated files
    # ------------------------------------------------------------
    error_timing = 0
    error_counters = 0
    error_ideal = 0
    error_ideal_hybrid = 0

    if not os.path.exists(trace_name + '.timings.stats.csv') or \
            not os.path.exists(trace_name + '.runtime.stats.csv'):
        print('==ERROR== Failed to compute timing information with paramedir.')
        error_timing = 1

    if not os.path.exists(trace_name + '.outside_mpi.stats.csv') and trace_mode_value[:5] != 'Burst' \
            and 'MPI' in trace_mode_value:
        print('==ERROR== Failed to compute outside MPI timing information with paramedir.')
        error_timing = 1


    if not os.path.exists(trace_name + '.cycles.stats.csv') or \
            not os.path.exists(trace_name + '.instructions.stats.csv'):
        print('==ERROR== Failed to compute counter information with paramedir.')
        error_counters = 1

    if dimemas_available and not skip_simulation:
        if is_detailed_mpi_family and os.path.exists(trace_name + '.outside_mpi.stats.csv'):
            if trace_sim == '' or \
                    not os.path.exists(trace_name_sim + '.timings.stats.csv') or \
                    not os.path.exists(trace_name_sim + '.runtime.stats.csv') or \
                    not os.path.exists(trace_name_sim + '.outside_mpi.stats.csv'):
                print('==ERROR== Failed to compute simulated timing information with paramedir.')
                error_ideal = 1
                trace_sim = ''
            
            if cmdl_args.hyb_mpiomp and trace_mode_value == 'Detailed+MPI+OpenMP':
                if hybrid_trace_sim == '' or \
                        not os.path.exists(hybrid_trace_name_sim + '.timings.stats.csv') or \
                        not os.path.exists(hybrid_trace_name_sim + '.runtime.stats.csv') or \
                        not os.path.exists(hybrid_trace_name_sim + '.outside_mpi.stats.csv'):
                    print('==ERROR== Failed to compute simulated timing information with paramedir.')
                    error_ideal_hybrid = 1
                    hybrid_trace_sim = ''
    else:
        error_ideal = 0
        error_ideal_hybrid = 0

    if error_timing or error_counters or error_ideal or error_ideal_hybrid:
        print('Failed to analyze trace with paramedir')
    else:
        print('Successfully analyzed trace with paramedir in {0:.1f} seconds.'.format(time_base + time_pmd_sim))

    # ------------------------------------------------------------
    # 4) Parse output files
    # ------------------------------------------------------------
    time_prs = time.time()

    # useful_cyc
    if os.path.exists(trace_name + '.cycles.stats.csv'):
        useful_cyc = parse_positive_value_sum(
            trace_name + '.cycles.stats.csv',
            skip_header=True
        )

        if useful_cyc is None:
            trace_raw_data['useful_cyc'] = 'Non-Avail'
        else:
            trace_raw_data['useful_cyc'] = useful_cyc
    else:
        trace_raw_data['useful_cyc'] = 'Non-Avail'


    # Average frequency
    frequency_path = trace_name + '.frequency_avg.stats.csv'

    if os.path.exists(frequency_path):

        frequency_avg = parse_average_frequency_histogram(
            frequency_path
        )

        if frequency_avg is not None:
            trace_raw_data['frequency'] = frequency_avg
        else:
            trace_raw_data['frequency'] = 'Non-Avail'

    else:
        trace_raw_data['frequency'] = 'Non-Avail'


    if (
        cmdl_args.debug
        and trace_raw_data['frequency'] != 'Non-Avail'
    ):
        print(
            '==DEBUG== Average frequency: '
            '{:.2f} cycles/us ({:.4f} GHz)'.format(
                float(trace_raw_data['frequency']),
                float(trace_raw_data['frequency']) / 1000.0
            )
        )


    # useful_ins + procs_ins + instructions mask
    procs_ins = 0
    content_insttructions = []

    if os.path.exists(trace_name + '.instructions.stats.csv'):

        useful_ins, procs_ins, content_insttructions = \
            parse_positive_value_sum_and_mask(
                trace_name + '.instructions.stats.csv',
                skip_header=True
            )

        if useful_ins is None:
            trace_raw_data['useful_ins'] = 'Non-Avail'
            trace_raw_data['procs_ins'] = 0
            content_insttructions = []
        else:
            trace_raw_data['useful_ins'] = float(useful_ins)
            trace_raw_data['procs_ins'] = procs_ins

    else:
        trace_raw_data['useful_ins'] = 'Non-Avail'
        trace_raw_data['procs_ins'] = 0
        content_insttructions = []


    io_count_path = trace_name + '.io_calls_count.stats.csv'
    io_time_path = trace_name + '.io_calls_time.stats.csv'


    io_count_exists = os.path.exists(io_count_path)
    io_time_exists = os.path.exists(io_time_path)

    # POSIX I/O operation counts
    if io_count_exists:
        io_count_stats = parse_io_operations_stats(io_count_path)

        for operation in IO_OPERATIONS:
            if operation in io_count_stats:
                trace_io_data['operations'][operation]['count'].update(
                    io_count_stats[operation]
                )

    # POSIX I/O operation times
    if io_time_exists:
        io_time_stats = parse_io_operations_stats(io_time_path)

        for operation in IO_OPERATIONS:
            if operation in io_time_stats:
                trace_io_data['operations'][operation]['time'].update(
                    io_time_stats[operation]
                )

    # Per-unit time and count of every traced I/O call
    for api, stat, path in (
        ('posix', 'time', io_time_path),
        ('posix', 'count', io_count_path),
        ('mpiio', 'time', trace_name + '.mpiio_calls_time.stats.csv'),
        ('mpiio', 'count', trace_name + '.mpiio_calls_count.stats.csv'),
    ):
        if os.path.exists(path):
            trace_io_data['calls'][api][stat] = parse_io_call_table(path)

    # Read and write requests per power-of-two size interval
    if os.path.exists(io_requests_trace_path(trace_name)):
        requests = parse_io_requests_trace(io_requests_trace_path(trace_name))

        for operation in IO_REQUEST_SIZE_OPERATIONS:
            trace_io_data['request_size'][operation]['bins'] = (
                build_io_request_size_bins(merge_io_request_intervals(*[
                    requests[api][operation] for api in IO_REQUEST_SIZE_APIS
                ]))
            )
            trace_io_data['request_size'][operation]['bins_by_api'] = {
                api: build_io_request_size_bins(requests[api][operation])
                for api in IO_REQUEST_SIZE_APIS
            }

        # Files accessed by the POSIX and ANSI C calls
        trace_io_data['file_access'] = parse_io_files_trace(
            io_requests_trace_path(trace_name))

        # Access pattern of the POSIX and ANSI C reads and writes
        trace_io_data['access_pattern'] = parse_io_access_pattern_trace(
            io_requests_trace_path(trace_name))

        if not cmdl_args.debug:
            remove_io_requests_trace(trace_name)

    # POSIX-IO aggregates
    posixio_totals = None
    if os.path.exists(trace_name + '.posixio_call.stats.csv'):
        posixio_totals = parse_tab_total_row_values(trace_name + '.posixio_call.stats.csv')
        posix_stats = parse_tab_stats(trace_name + '.posixio_call.stats.csv')
        trace_raw_data['io_tot'] = posix_stats['tot']
        trace_raw_data['io_avg'] = posix_stats['avg']
        trace_raw_data['io_max'] = posix_stats['max']
        trace_raw_data['io_std'] = posix_stats['std']
    else:
        trace_raw_data['io_tot'] = 0.0
        trace_raw_data['io_avg'] = 0.0
        trace_raw_data['io_max'] = 0.0
        trace_raw_data['io_std'] = 0.0

    # timings.stats
    if os.path.exists(trace_name + '.timings.stats.csv'):
        timings_data = parse_timings_stats(
            trace_name + '.timings.stats.csv',
            instructions_mask=content_insttructions if procs_ins != 0 else None,
            posixio_totals=posixio_totals,
            has_pcf=os.path.exists(trace_name_control + '.pcf')
        )

        trace_raw_data['useful_tot'] = timings_data['useful_tot']
        trace_raw_data['useful_avg'] = timings_data['useful_avg']
        trace_raw_data['useful_max'] = timings_data['useful_max']
        trace_raw_data['useful_io_tot'] = timings_data['useful_io_tot']
        trace_raw_data['useful_not_0_tot'] = timings_data['useful_not_0_tot']
        trace_raw_data['useful_not_0_avg'] = timings_data['useful_not_0_avg']
        trace_raw_data['useful_not_0_max'] = timings_data['useful_not_0_max']
        trace_raw_data['io_state_tot'] = timings_data['io_state_tot']
        trace_raw_data['io_state_avg'] = timings_data['io_state_avg']
        trace_raw_data['io_state_max'] = timings_data['io_state_max']
        trace_raw_data['useful_plus_io_avg'] = timings_data['useful_plus_io_avg']
        trace_raw_data['useful_plus_io_max'] = timings_data['useful_plus_io_max']

        # Host units: only the Host threads of the .row that exist in the
        # trace (the others are "Not created" during the whole trace).
        threads = count_created_host_threads(
            trace_name + '.timings.stats.csv',
            has_pcf=os.path.exists(trace_name_control + '.pcf'))
        # Without a .row file the labels do not tell the Host threads from
        # the GPU streams: the count of the .row is kept (0).
        if (threads is not None and threads[0] > 0
                and trace_raw_data.get('count_host_threads', 0) > 0):
            created, not_created = threads
            if not_created:
                print('==> Host threads: {} ({} more in the .row are "Not '
                      'created" during the whole trace and are not '
                      'counted)'.format(created, not_created))
            trace_raw_data['count_host_threads'] = created
    else:
        trace_raw_data['useful_tot'] = 'NaN'
        trace_raw_data['useful_avg'] = 'NaN'
        trace_raw_data['useful_max'] = 'NaN'
        trace_raw_data['useful_io_tot'] = 'NaN'
        trace_raw_data['useful_not_0_tot'] = 'NaN'
        trace_raw_data['useful_not_0_avg'] = 'NaN'
        trace_raw_data['useful_not_0_max'] = 'NaN'
        trace_raw_data['io_state_tot'] = 'NaN'
        trace_raw_data['io_state_avg'] = 'NaN'
        trace_raw_data['io_state_max'] = 'NaN'
        trace_raw_data['useful_plus_io_avg'] = 'NaN'
        trace_raw_data['useful_plus_io_max'] = 'NaN'

    # runtime
    if os.path.exists(trace_name + '.runtime.stats.csv'):
        _, runtime_avg, _ = parse_total_average_max(trace_name + '.runtime.stats.csv')
        trace_raw_data['runtime'] = runtime_avg
    else:
        trace_raw_data['runtime'] = 'NaN'

    # outside_mpi
    if os.path.exists(trace_name + '.outside_mpi.stats.csv') and is_detailed_mpi:

        if is_mpi_gpu:
            outside_data = parse_outside_mpi_stats_gpu(
                trace_name + '.outside_mpi.stats.csv'
            )

        else:
            outside_data = parse_outside_mpi_stats(
                trace_name + '.outside_mpi.stats.csv',
                trace_raw_data['runtime']
            )
        trace_raw_data['outsidempi_tot_diff'] = outside_data['outsidempi_tot_diff']
        trace_raw_data['outsidempi_tot'] = outside_data['outsidempi_tot']
        trace_raw_data['outsidempi_avg'] = outside_data['outsidempi_avg']
        trace_raw_data['outsidempi_max'] = outside_data['outsidempi_max']
        trace_raw_data['mpicomm_tot'] = outside_data['mpicomm_tot']
        if outside_data['mpi_proc_count'] > 0:
            mpi_proc_count = outside_data['mpi_proc_count']
    else:
        trace_raw_data['outsidempi_tot_diff'] = 'NaN'
        trace_raw_data['outsidempi_tot'] = 'NaN'
        trace_raw_data['outsidempi_avg'] = 'NaN'
        trace_raw_data['outsidempi_max'] = 'NaN'
        trace_raw_data['mpicomm_tot'] = 'NaN'

    # flushing
    if os.path.exists(trace_name + '.flushing.stats.csv'):
        with open(trace_name + '.flushing.stats.csv') as f:
            content = f.readlines()
            flushing_exist = ('\tBegin\t\n' in content) or ('\tvalue 1\t\n' in content)

        if flushing_exist:
            flushing_tot, flushing_avg, flushing_max = parse_total_average_max(trace_name + '.flushing.stats.csv')
            trace_raw_data['flushing_tot'] = float(flushing_tot)
            trace_raw_data['flushing_avg'] = float(flushing_avg)
            trace_raw_data['flushing_max'] = float(flushing_max)
        else:
            trace_raw_data['flushing_tot'] = 0.0
            trace_raw_data['flushing_avg'] = 0.0
            trace_raw_data['flushing_max'] = 0.0
    else:
        trace_raw_data['flushing_tot'] = 0.0
        trace_raw_data['flushing_avg'] = 0.0
        trace_raw_data['flushing_max'] = 0.0

    # total-only counters
    trace_raw_data['flushing_cyc'] = parse_host_total_as_int(trace_name + '.flushing-cycles.stats.csv') \
        if os.path.exists(trace_name + '.flushing-cycles.stats.csv') else 0.0
    trace_raw_data['flushing_ins'] = parse_host_total_as_int(trace_name + '.flushing-inst.stats.csv') \
        if os.path.exists(trace_name + '.flushing-inst.stats.csv') else 0.0
    trace_raw_data['io_cyc'] = parse_host_total_as_int(trace_name + '.posixio-cycles.stats.csv') \
        if os.path.exists(trace_name + '.posixio-cycles.stats.csv') else 0.0
    trace_raw_data['io_ins'] = parse_host_total_as_int(trace_name + '.posixio-inst.stats.csv') \
        if os.path.exists(trace_name + '.posixio-inst.stats.csv') else 0.0
    trace_raw_data['mpiio_cyc'] = parse_host_total_as_int(trace_name + '.mpiio-cycles.stats.csv') \
        if os.path.exists(trace_name + '.mpiio-cycles.stats.csv') and is_detailed_mpi else 0.0
    trace_raw_data['mpiio_ins'] = parse_host_total_as_int(trace_name + '.mpiio-inst.stats.csv') \
        if os.path.exists(trace_name + '.mpiio-inst.stats.csv') and is_detailed_mpi else 0.0

    # mpi_io aggregates
    if os.path.exists(trace_name + '.mpi_io.stats.csv') and is_detailed_mpi:
        mpiio_stats = parse_tab_stats(trace_name + '.mpi_io.stats.csv')
        trace_raw_data['mpiio_tot'] = mpiio_stats['tot']
        trace_raw_data['mpiio_avg'] = mpiio_stats['avg']
        trace_raw_data['mpiio_max'] = mpiio_stats['max']
        trace_raw_data['mpiio_std'] = mpiio_stats['std']
    else:
        trace_raw_data['mpiio_tot'] = 0.0
        trace_raw_data['mpiio_avg'] = 0.0
        trace_raw_data['mpiio_max'] = 0.0
        trace_raw_data['mpiio_std'] = 0.0

    # GPU metrics
    gpu_measures = False
    if ((is_mpi_gpu or is_host_gpu) and os.path.exists(row_path)):
        trace_raw_data['useful_device'] = 0.0
        trace_raw_data['useful_device_max'] = 0.0
        trace_raw_data['useful_memtransf_device'] = 0.0
        trace_raw_data['useful_memtransf_device_max'] = 0.0
        gpu_agg = {}

        # Kernels counted as Device communication (NCCL, --comm-kernels) are
        # not part of the kernel profile, as in nsys2prv traces.
        comm_values = list(comm_kernels) + list(nccl_kernels)
        comm_names = list(comm_kernels.values()) + list(nccl_kernels.values())
        # Size of each copy, for the Device communication operations.
        copy_sizes = {}
        if complementary:
            extrae_gpu_stats = {name: stats_path for name, (_cfg, stats_path)
                                in extrae_gpu_runs.items()}
            trace_raw_data.update(
                extraegpu.host_split(extrae_gpu_stats, with_mpi=is_mpi_gpu))
            trace_raw_data.update(extraegpu.mpi_gpu_state(extrae_gpu_stats))
            trace_raw_data.update(
                extraegpu.kernel_duration_bins(extrae_gpu_stats))
            if extrae_gpu_runs:
                trace_raw_data.update(extraegpu.scan_transfers(
                    trace, build_thread_to_device_map_from_row(row_path),
                    sizes=copy_sizes))
            trace_raw_data.update(extraegpu.stream_usage(extrae_gpu_stats))
            if comm_values:
                trace_raw_data.update(extraegpu.compute_kernel_usage(
                    gpu_comm_kernel_stats,
                    build_thread_to_device_map_from_row(row_path), comm_values))
            trace_raw_data['extrae_kernels'] = extraegpu.parse_kernels(
                extrae_gpu_stats, comm_names=comm_names)
        else:
            trace_raw_data['complementary_skipped'] = True
            # Only W of Offloading Efficiency (Host time in GPU calls).
            host_calls = extraegpu.host_split(
                {name: stats_path for name, (_cfg, stats_path)
                 in extrae_gpu_runs.items()}, with_mpi=False)
            if 'host_gpu_calls' in host_calls:
                trace_raw_data['host_gpu_calls'] = \
                    host_calls['host_gpu_calls']

        if gpu_useful_stats and os.path.exists(gpu_useful_stats):
            time_gpu_agg = time.time()
            gpu_agg = aggregate_gpu_metrics_from_stream_stats(
                gpu_useful_stats,
                gpu_memtransfer_stats,
                row_path,
                comm_kernel_stats_path=gpu_comm_kernel_stats,
                comm_kernel_values=list(comm_kernels),
                nccl_stats_path=gpu_nccl_stats,
                nccl_kernel_values=list(nccl_kernels),
                notcreated_stats_path=gpu_notcreated_stats,
            )
            if gpu_agg['nccl_total'] > 0.0:
                print('==> NCCL kernels: {0:.3f} s (Device communication, not '
                      'useful time)'.format(gpu_agg['nccl_total'] / 1e6))
            if comm_kernels:
                trace_raw_data['comm_kernel_time'] = gpu_agg['comm_kernel_total']
                trace_raw_data['kernel_time_all'] = gpu_agg['kernel_total']
                # Names for the report (not written to rawdata.csv).
                trace_raw_data['comm_kernels'] = comm_kernel_display_names(comm_kernels)
                print('==> Time of these kernels: {0:.3f} s (Device communication, '
                      'not useful time)'.format(gpu_agg['comm_kernel_total'] / 1e6))
                if gpu_agg['comm_kernel_total'] <= 0.0:
                    print('==WARNING== --comm-kernels: these kernels do not run on '
                          'the GPU streams of this trace.')
            time_gpu_agg = time.time() - time_gpu_agg
            print('Successfully aggregated GPU time in {0:.1f} seconds.'.format(time_gpu_agg))    
            
            if cmdl_args.debug:
                for dev, vals in gpu_agg['per_device'].items():
                    print(
                        f'==DEBUG== {dev}: '
                        f'useful={vals["useful_total"]:.2f}, '
                        f'memtransfer={vals["memtransfer_total"]:.2f}, '
                        f'memtransfer_only={vals["memtransfer_only_total"]:.2f}, '
                        f'useful_plus_memtransfer={vals["useful_memtransf_total"]:.2f}')

            trace_raw_data['useful_device'] = gpu_agg['useful_device_total']
            trace_raw_data['useful_device_max'] = gpu_agg['useful_device_max']
            trace_raw_data['useful_memtransf_device'] = gpu_agg['useful_memtransf_device_total']
            trace_raw_data['useful_memtransf_device_max'] = gpu_agg['useful_memtransf_device_max']
            gpu_measures = True
            if complementary:
                # Work of each GPU (Complementary Metrics of Extrae traces).
                thread_to_device = build_thread_to_device_map_from_row(row_path)
                trace_raw_data['extrae_gpus'] = extraegpu.per_gpu(
                    extrae_gpu_stats,
                    [(thread_obj, thread_to_device.get(thread_obj))
                     for thread_obj in parse_row_thread_labels(row_path)],
                    {device: values['useful_total']
                     for device, values in gpu_agg['per_device'].items()},
                    comm_names=comm_names)
                # Device communication operations by name (Complementary
                # Metrics; not written to rawdata.csv).
                trace_raw_data['device_comm_by_name'] = extraegpu.device_comm(
                    trace, trace_name_control + '.pcf', gpu_agg['per_device'],
                    thread_to_device, transfer_stats=gpu_memtransfer_stats,
                    kernel_stats=gpu_comm_kernel_stats, nccl_stats=gpu_nccl_stats,
                    nccl_code=nccl_code, nccl_kernels=nccl_kernels,
                    comm_kernels=comm_kernels, copy_sizes=copy_sizes,
                    split=trace_raw_data.setdefault('device_comm_split', {}))
                # Time of each GPU (computation, communication, idle) and what
                # the Host does during the idle time (Complementary Metrics).
                if (trace_raw_data['runtime'] != 'NaN'
                        and gpu_agg['useful_device_total'] > 0.0):
                    trace_raw_data['gpu_time'] = extraegpu.gpu_time(
                        trace, trace_name_control + '.pcf', extrae_gpu_codes,
                        gpu_agg['per_device'], thread_to_device,
                        float(trace_raw_data['runtime']), with_mpi=is_mpi_gpu)

            if gpu_agg['unknown_useful_threads']:
                print('==WARNING== Unknown useful thread ids: ' +
                      ', '.join(gpu_agg['unknown_useful_threads'][:10]))

            if gpu_agg['unknown_memtransfer_threads']:
                print('==WARNING== Unknown memtransfer thread ids: ' +
                      ', '.join(gpu_agg['unknown_memtransfer_threads'][:10]))


        ## host_useful_values = []

        if os.path.exists(trace_name + '.useful_host.stats.csv'):
            useful_host_total, useful_host_max = parse_host_useful_stats(
                trace_name + '.useful_host.stats.csv'
            )

            if useful_host_total is not None and useful_host_max is not None:
                trace_raw_data['useful_host'] = float(useful_host_total)
                trace_raw_data['useful_host_max'] = float(useful_host_max)
                # Host time model (Offloading Efficiency): U, W and MPI of
                # each Host unit (Complementary Metrics).
                if trace_raw_data.get('host_units_calls'):
                    trace_raw_data['host_units'] = host_units_time(
                        parse_host_useful_by_row(
                            trace_name + '.useful_host.stats.csv'),
                        trace_raw_data['host_units_calls'],
                        trace_raw_data.get('host_units_mpi') or {},
                        is_mpi_gpu)
            else:
                trace_raw_data['useful_host'] = 0.0
                trace_raw_data['useful_host_max'] = 0.0
                gpu_measures = False
            
            if cmdl_args.debug:
                paraver_total, _, paraver_max = parse_total_average_max(
                    trace_name + '.useful_host.stats.csv'
                )

                print(
                    '==DEBUG== Host useful: '
                    'filtered_total={:.2f}, '
                    'Paraver_total={:.2f}, '
                    'filtered_max={:.2f}, '
                    'Paraver_max={:.2f}'.format(
                        useful_host_total,
                        paraver_total,
                        useful_host_max,
                        paraver_max,
                    )
                )
        else:
            trace_raw_data['useful_host'] = 0.0
            trace_raw_data['useful_host_max'] = 0.0
            gpu_measures = False

    # Application level of GPU traces: Host units + physical devices, the
    # streams of each device flattened (Non-Avail without the measures).
    if is_mpi_gpu or is_host_gpu:
        set_gpu_flattened_useful(
            trace_raw_data,
            trace_raw_data.get('count_host_threads', 0),
            trace_raw_data.get('count_devices', 0),
            available=gpu_measures,
            trace_name=os.path.basename(trace_name),
        )

    # OpenMP TALP-style raw timings
    if is_openmp:    
        # Useful inside OpenMP parallel regions + imbalance
        if os.path.exists(trace_name + '.omp_useful_regions.stats.csv'):
            omp_region_data = parse_omp_region_imbalance(
                trace_name + '.omp_useful_regions.stats.csv'
            )
            trace_raw_data['time_omp_imbalance'] = omp_region_data['imbalance']
        else:
            trace_raw_data['time_omp_imbalance'] = 'NaN'

        # OpenMP scheduling/fork-join overhead
        if os.path.exists(trace_name + '.omp_sched_fork_join.stats.csv'):
            sched_stats = parse_tab_stats(trace_name + '.omp_sched_fork_join.stats.csv')
            trace_raw_data['time_omp_schedule'] = sched_stats['tot']
        else:
            trace_raw_data['time_omp_schedule'] = 'NaN'

        # Useful outside OpenMP parallel regions
        if os.path.exists(trace_name + '.useful_outside_omp.stats.csv'):
            useful_outside_stats = parse_tab_stats(
                trace_name + '.useful_outside_omp.stats.csv'
            )
            useful_outside_omp = useful_outside_stats['tot']
        else:
            useful_outside_omp = 0.0

        # MPI time      

        mpi_time = 0.0

        if is_mpi_omp and os.path.exists(
            trace_name + '.mpi_time.stats.csv'
        ):
            mpi_time_stats = parse_tab_stats(
                trace_name + '.mpi_time.stats.csv'
            )
            mpi_time = mpi_time_stats['tot']


        # T_no_OMP = all useful computation + MPI time
        useful_total = float(trace_raw_data['useful_tot'])
        trace_raw_data['time_no_omp'] = useful_total + mpi_time

        # Serial OpenMP loss:
        # for each MPI rank, useful/MPI time executed by the master thread
        # outside OpenMP parallel regions is projected to inactive worker threads.

        useful_outside_by_master = {}
        if os.path.exists(trace_name + '.useful_outside_omp.stats.csv'):
            useful_outside_by_master = parse_master_thread_values(
                trace_name + '.useful_outside_omp.stats.csv'
            )

        mpi_by_master = {}

        if is_mpi_omp and os.path.exists(
            trace_name + '.mpi_time.stats.csv'
        ):
            mpi_by_master = parse_master_thread_values(
                trace_name + '.mpi_time.stats.csv'
            )


        threads_per_rank = max(int(trace_threads_value), 1)

        time_omp_serial = 0.0
        all_task_ids = set(useful_outside_by_master.keys()) | set(mpi_by_master.keys())

        for task_id in all_task_ids:
            serial_active = (
                useful_outside_by_master.get(task_id, 0.0)
                + mpi_by_master.get(task_id, 0.0)
            )

            time_omp_serial += (
                serial_active * max(threads_per_rank - 1, 0)
            )

        trace_raw_data['time_omp_serial'] = time_omp_serial
    else:
        trace_raw_data['time_no_omp'] = 'Non-Avail'
        trace_raw_data['time_omp_imbalance'] = 'Non-Avail'
        trace_raw_data['time_omp_schedule'] = 'Non-Avail'
        trace_raw_data['time_omp_serial'] = 'Non-Avail'

    # burst mode
    if trace_mode_value == 'Burst+MPI':
        if os.path.exists(trace_name + '.burst_useful.stats.csv'):
            totals = parse_tab_total_row_values(trace_name + '.burst_useful.stats.csv')
            if totals:
                trace_raw_data['burst_useful_tot'] = sum(totals)
                trace_raw_data['burst_useful_avg'] = sum(totals) / len(totals)
                trace_raw_data['burst_useful_max'] = max(totals)
            else:
                trace_raw_data['burst_useful_avg'] = 'NaN'
                trace_raw_data['burst_useful_max'] = 'NaN'
                trace_raw_data['burst_useful_tot'] = 'NaN'
        else:
            trace_raw_data['burst_useful_avg'] = 'NaN'
            trace_raw_data['burst_useful_max'] = 'NaN'
            trace_raw_data['burst_useful_tot'] = 'NaN'
    else:
        trace_raw_data['burst_useful_avg'] = 0.0
        trace_raw_data['burst_useful_max'] = 0.0
        trace_raw_data['burst_useful_tot'] = 0.0

    # simulated trace metrics
    if is_detailed_mpi_family and (dimemas_available and os.path.exists(trace_name + '.outside_mpi.stats.csv') and not skip_simulation):
        if os.path.exists(trace_name_sim + '.timings.stats.csv'):
            _, _, useful_dim_max = parse_total_average_max(trace_name_sim + '.timings.stats.csv')
            trace_raw_data['useful_dim'] = float(useful_dim_max)
        else:
            trace_raw_data['useful_dim'] = 'NaN'

        if os.path.exists(trace_name_sim + '.runtime.stats.csv'):
            _, runtime_sim_avg, _ = parse_total_average_max(trace_name_sim + '.runtime.stats.csv')
            trace_raw_data['runtime_dim'] = float(runtime_sim_avg)
        else:
            trace_raw_data['runtime_dim'] = 'NaN'

        if os.path.exists(trace_name_sim + '.outside_mpi.stats.csv'):
            # keep current logic for now; refactor later if desired
            with open(trace_name_sim + '.outside_mpi.stats.csv') as f:
                content = f.readlines()
                list_outside_mpi = []
                init_count_thread = False
                count_threads = 1
                max_time_outside_mpi = 0.0

                for line1 in content[1:(len(content) - 8)]:
                    line_parts = line1.split("\t")
                    if line_parts:
                        if line_parts[0] != 'Num. Cells' and line_parts[0] != 'Total' and line_parts[0] != 'Average' \
                                and line_parts[0] != 'Maximum' and line_parts[0] != 'StDev' \
                                and line_parts[0] != 'Avg/Max' and line_parts[0] != '\n':
                            if line_parts[0].split(".")[2] == '1':
                                list_outside_mpi.append(float(line_parts[1]))
                                if len(list_outside_mpi) > 1:
                                    pass
                                count_threads = 1
                            else:
                                if len(list_outside_mpi) == 1 and not init_count_thread:
                                    count_threads = 2
                                    init_count_thread = True
                                else:
                                    count_threads += 1

                            if line_parts[0] == "THREAD 1.1.1":
                                max_time_outside_mpi = float(line_parts[1])

                if len(list_outside_mpi) != 0:
                    trace_raw_data['outsidempi_dim'] = max(list_outside_mpi)
                else:
                    trace_raw_data['outsidempi_dim'] = max_time_outside_mpi
        else:
            trace_raw_data['outsidempi_dim'] = 0.0
    else:
        trace_raw_data['useful_dim'] = 'Non-Avail'
        trace_raw_data['runtime_dim'] = 'Non-Avail'
        trace_raw_data['outsidempi_dim'] = 'Non-Avail'


    # HYBRID Simulated trace metrics 
    if is_detailed_mpi_family and (dimemas_available and os.path.exists(trace_name + '.outside_mpi.stats.csv') and not skip_simulation):
        if cmdl_args.hyb_mpiomp and trace_mode_value == 'Detailed+MPI+OpenMP':        
            if os.path.exists(hybrid_trace_name_sim + '.timings.stats.csv'):
                _, _, useful_dim_max = parse_total_average_max(hybrid_trace_name_sim + '.timings.stats.csv')
                trace_raw_data['hybrid_useful_dim'] = float(useful_dim_max)
            else:
                trace_raw_data['hybrid_useful_dim'] = 'NaN'

            if os.path.exists(hybrid_trace_name_sim + '.runtime.stats.csv'):
                _, runtime_sim_avg, _ = parse_total_average_max(hybrid_trace_name_sim + '.runtime.stats.csv')
                trace_raw_data['hybrid_runtime_dim'] = float(runtime_sim_avg)
            else:
                trace_raw_data['hybrid_runtime_dim'] = 'NaN'

            if os.path.exists(hybrid_trace_name_sim + '.outside_mpi.stats.csv'):
                # keep current logic for now; refactor later if desired
                with open(hybrid_trace_name_sim + '.outside_mpi.stats.csv') as f:
                    content = f.readlines()
                    list_outside_mpi = []
                    init_count_thread = False
                    count_threads = 1
                    max_time_outside_mpi = 0.0

                    for line1 in content[1:(len(content) - 8)]:
                        line_parts = line1.split("\t")
                        if line_parts:
                            if line_parts[0] != 'Num. Cells' and line_parts[0] != 'Total' and line_parts[0] != 'Average' \
                                    and line_parts[0] != 'Maximum' and line_parts[0] != 'StDev' \
                                    and line_parts[0] != 'Avg/Max' and line_parts[0] != '\n':
                                if line_parts[0].split(".")[2] == '1':
                                    list_outside_mpi.append(float(line_parts[1]))
                                    if len(list_outside_mpi) > 1:
                                        pass
                                    count_threads = 1
                                else:
                                    if len(list_outside_mpi) == 1 and not init_count_thread:
                                        count_threads = 2
                                        init_count_thread = True
                                    else:
                                        count_threads += 1

                                if line_parts[0] == "THREAD 1.1.1":
                                    max_time_outside_mpi = float(line_parts[1])

                    if len(list_outside_mpi) != 0:
                        trace_raw_data['hybrid_outsidempi_dim'] = max(list_outside_mpi)
                    else:
                        trace_raw_data['hybrid_outsidempi_dim'] = max_time_outside_mpi
            else:
                trace_raw_data['hybrid_outsidempi_dim'] = 0.0
    else:
        trace_raw_data['hybrid_useful_dim'] = 'Non-Avail'
        trace_raw_data['hybrid_runtime_dim'] = 'Non-Avail'
        trace_raw_data['hybrid_outsidempi_dim'] = 'Non-Avail'


    # ------------------------------------------------------------
    # 5) Move generated files
    # ------------------------------------------------------------
    if is_detailed_mpi_family and (dimemas_available and os.path.exists(trace_name + '.outside_mpi.stats.csv')) and not skip_simulation:
        move_files(trace_name + '.dimemas_ideal.cfg', local_path_dest, cmdl_args)
        move_files(trace_name + '.dim', local_path_dest, cmdl_args)
        if trace_sim != '':
            move_files(trace_name_sim + '.timings.stats.csv', local_path_dest, cmdl_args)
            move_files(trace_name_sim + '.runtime.stats.csv', local_path_dest, cmdl_args)
            move_files(trace_name_sim + '.outside_mpi.stats.csv', local_path_dest, cmdl_args)
            move_files(trace_sim, local_path_dest, cmdl_args)
            move_files(trace_sim[:-4] + '.pcf', local_path_dest, cmdl_args)
            move_files(trace_sim[:-4] + '.row', local_path_dest, cmdl_args)

        if cmdl_args.hyb_mpiomp and trace_mode_value == 'Detailed+MPI+OpenMP':
            if hybrid_trace_sim != '':
                move_files(hybrid_trace_name_sim + '.timings.stats.csv', local_path_dest, cmdl_args)
                move_files(hybrid_trace_name_sim + '.runtime.stats.csv', local_path_dest, cmdl_args)
                move_files(hybrid_trace_name_sim + '.outside_mpi.stats.csv', local_path_dest, cmdl_args)
                move_files(hybrid_trace_sim, local_path_dest, cmdl_args)
                move_files(hybrid_trace_sim[:-4] + '.pcf', local_path_dest, cmdl_args)
                move_files(hybrid_trace_sim[:-4] + '.row', local_path_dest, cmdl_args)          

    
    # .pcf and .row written by prv2dim next to the .dim (scratch folder).
    remove_scratch_file(trace_name + '.row', local_path_dest)
    remove_scratch_file(trace_name + '.pcf', local_path_dest)
    move_files(trace_name + '.timings.stats.csv', local_path_dest, cmdl_args)
    move_files(trace_name + '.runtime.stats.csv', local_path_dest, cmdl_args)
    move_files(trace_name + '.cycles.stats.csv', local_path_dest, cmdl_args)
    move_files(trace_name + '.instructions.stats.csv', local_path_dest, cmdl_args)
    move_files(trace_name + '.flushing.stats.csv', local_path_dest, cmdl_args)
    move_files(trace_name + '.posixio-cycles.stats.csv', local_path_dest, cmdl_args)
    move_files(trace_name + '.posixio-inst.stats.csv', local_path_dest, cmdl_args)
    move_files(trace_name + '.flushing-cycles.stats.csv', local_path_dest, cmdl_args)
    move_files(trace_name + '.flushing-inst.stats.csv', local_path_dest, cmdl_args)
    move_files(trace_name + '.frequency_avg.stats.csv', local_path_dest, cmdl_args)
    
    # new I/O cfgs
    move_files(trace_name + '.io_calls_time.stats.csv', local_path_dest, cmdl_args)
    move_files(trace_name + '.io_calls_count.stats.csv', local_path_dest, cmdl_args)
    move_files(trace_name + '.mpiio_calls_time.stats.csv', local_path_dest, cmdl_args)
    move_files(trace_name + '.mpiio_calls_count.stats.csv', local_path_dest, cmdl_args)


    if is_detailed_mpi:
        move_files(trace_name + '.mpi_io.stats.csv', local_path_dest, cmdl_args)
        move_files(trace_name + '.posixio_call.stats.csv', local_path_dest, cmdl_args)
        move_files(trace_name + '.outside_mpi.stats.csv', local_path_dest, cmdl_args)
        move_files(trace_name + '.mpiio-cycles.stats.csv', local_path_dest, cmdl_args)
        move_files(trace_name + '.mpiio-inst.stats.csv', local_path_dest, cmdl_args)

    if is_burst_mpi:
        move_files(trace_name + '.2dh_BurstEff.stats.csv', local_path_dest, cmdl_args)
        move_files(trace_name + '.burst_useful.stats.csv', local_path_dest, cmdl_args)

    if is_mpi_gpu or is_host_gpu:
        if os.path.exists(trace_name + '.useful_host.stats.csv'):
            move_files(trace_name + '.useful_host.stats.csv', local_path_dest, cmdl_args)
        if os.path.exists(trace_name + '.useful_streams.stats.csv'):
            move_files(trace_name + '.useful_streams.stats.csv', local_path_dest, cmdl_args)
        if os.path.exists(trace_name + '.useful_streams.stats.legend.csv'):
            move_files(trace_name + '.useful_streams.stats.legend.csv', local_path_dest, cmdl_args)
        if os.path.exists(trace_name + '.memtransfer_streams.stats.csv'):
            move_files(trace_name + '.memtransfer_streams.stats.csv', local_path_dest, cmdl_args)
        if os.path.exists(trace_name + '.memtransfer_streams.stats.legend.csv'):
            move_files(trace_name + '.memtransfer_streams.stats.legend.csv', local_path_dest, cmdl_args)
        for suffix in ('.notcreated_streams.stats.csv',
                       '.notcreated_streams.stats.legend.csv'):
            if os.path.exists(trace_name + suffix):
                move_files(trace_name + suffix, local_path_dest, cmdl_args)
        for extrae_cfg, extrae_stats in extrae_gpu_runs.values():
            move_files(extrae_stats, local_path_dest, cmdl_args)
        for suffix in ('.kernel_values_streams.stats.csv',
                       '.kernel_values_streams.stats.legend.csv',
                       '.nccl_values_streams.stats.csv',
                       '.nccl_values_streams.stats.legend.csv'):
            if os.path.exists(trace_name + suffix):
                move_files(trace_name + suffix, local_path_dest, cmdl_args)

    if is_openmp:
        if os.path.exists(trace_name + '.omp_useful_regions.stats.csv'):
            move_files(trace_name + '.omp_useful_regions.stats.csv', local_path_dest, cmdl_args)
        if os.path.exists(trace_name + '.mpi_time.stats.csv'):
            move_files(trace_name + '.mpi_time.stats.csv', local_path_dest, cmdl_args)
        if os.path.exists(trace_name + '.omp_sched_fork_join.stats.csv'):
            move_files(trace_name + '.omp_sched_fork_join.stats.csv', local_path_dest, cmdl_args)
        if os.path.exists(trace_name + '.useful_duration.stats.csv'):
            move_files(trace_name + '.useful_duration.stats.csv', local_path_dest, cmdl_args)
        if os.path.exists(trace_name + '.useful_outside_omp.stats.csv'):
            move_files(trace_name + '.useful_outside_omp.stats.csv', local_path_dest, cmdl_args)


    if trace.endswith(".prv.gz"):
        remove_unzipped_trace(trace_name_control, local_path_dest)
    remove_empty_dir(trace_cfgs_dir)
    clean_scratch(local_path_dest, getattr(cmdl_args, 'scratch', 'all'))

    time_prs = time.time() - time_prs
    time_tot = time.time() - time_tot

    print('Finished successfully in {0:.1f} seconds.'.format(time_tot))

    print('')

    return {
        "trace": trace,
        "trace_mode": trace_mode_value,
        "trace_process_count": trace_process_count,
        "trace_task_per_node": trace_task_per_node_value,
        "trace_tasks": trace_tasks_value,
        "trace_threads": trace_threads_value,
        "execution_mapping": execution_mapping,
        "raw_data": trace_raw_data,
        "io_data": trace_io_data,
        "mpi_proc_count": mpi_proc_count,
    }



# Function use in Multiprocessing Pool (Parallel traces processing)
def _process_one_trace_wrapper(args):
    return process_one_trace(*args)

# Helper to distributed analysis
def merge_trace_results(results, trace_list):
    raw_data = create_raw_data(trace_list)
    io_data = {}
    list_mpi_procs_count = {}

    for result in results:
        trace = result["trace"]
        trace_raw_data = result["raw_data"]

        for key in raw_data_doc:
            raw_data[key][trace] = trace_raw_data[key]

        # Optional raw data, absent in results saved by older versions.
        for key in optional_raw_data_doc:
            raw_data[key][trace] = trace_raw_data.get(key, 'Non-Avail')

        # Host threads with CUDA calls left out of the Host metrics
        # (nsys2prv), for the report; not written to rawdata.csv.
        raw_data.setdefault('host_threads_not_analyzed', {})[trace] = \
            trace_raw_data.get('host_threads_not_analyzed', [])
        # CUDA call breakdown of the Host units (nsys2prv), for the report
        # and host_cuda_call_breakdown.csv; not written to rawdata.csv.
        raw_data.setdefault('host_calls_by_name', {})[trace] = \
            trace_raw_data.get('host_calls_by_name', {})
        # Kernels given with --comm-kernels, for the report; not
        # written to rawdata.csv.
        raw_data.setdefault('comm_kernels', {})[trace] = \
            trace_raw_data.get('comm_kernels', [])
        # Device communication operations by name (nsys2prv), for the
        # report and device_communication_breakdown.csv; not written to
        # rawdata.csv.
        raw_data.setdefault('device_comm_by_name', {})[trace] = \
            trace_raw_data.get('device_comm_by_name', {})
        # Device communication time outside compute kernels of each GPU by
        # part (Communication loss split); not written to rawdata.csv.
        raw_data.setdefault('device_comm_split', {})[trace] = \
            trace_raw_data.get('device_comm_split', {})
        # Kernels and launch configuration (Extrae GPU traces), for the
        # report and kernel_launch_config.csv; not written to rawdata.csv.
        # GPU counters by type of the kernels of each sample (nsys2prv), for
        # the report; not written to rawdata.csv.
        raw_data.setdefault('sm_groups', {})[trace] = \
            trace_raw_data.get('sm_groups', {})
        raw_data.setdefault('extrae_kernels', {})[trace] = \
            trace_raw_data.get('extrae_kernels', [])
        # Work of each GPU (Extrae GPU traces), for the report and
        # gpu_distribution.csv; not written to rawdata.csv.
        raw_data.setdefault('extrae_gpus', {})[trace] = \
            trace_raw_data.get('extrae_gpus', [])
        # Time of each GPU and Host activity during its idle time, for the
        # report and gpu_distribution.csv; not written to rawdata.csv.
        raw_data.setdefault('gpu_time', {})[trace] = \
            trace_raw_data.get('gpu_time', [])
        # Time of each Host unit (U, W, MPI), for the Host time model of the
        # report; not written to rawdata.csv.
        raw_data.setdefault('host_units', {})[trace] = \
            trace_raw_data.get('host_units', [])
        # Analyzed with --no-complementary; not written to rawdata.csv.
        raw_data.setdefault('complementary_skipped', {})[trace] = \
            trace_raw_data.get('complementary_skipped', False)

        io_data[trace] = result["io_data"]

        if result["mpi_proc_count"] is not None:
            list_mpi_procs_count[trace] = result["mpi_proc_count"]

    return raw_data, io_data, list_mpi_procs_count



def run_trace_analyses_locally(trace_list, trace_processes, trace_task_per_node,
                               trace_mode, trace_tasks, trace_threads, cmdl_args):
    dimemas_available = which('Dimemas') is not None
    cfgs = init_cfgs()
    path_dest = create_temp_folder(SCRATCH_DIR, cmdl_args)
    if not getattr(cmdl_args, 'trace_folders', None):
        cmdl_args.trace_folders = trace_folder_names(trace_list)

    results = []

    jobs, jobs_info = resolve_job_count(trace_list, cmdl_args)

    print(
        f"Using {jobs} worker(s) "
        f"(traces={jobs_info['trace_cap']}, "
        f"cores={jobs_info['core_cap']}, "
        f"memory_cap={jobs_info['memory_cap']})"
    )

    if jobs == 1:
        for trace in trace_list:
            result = process_one_trace(
                trace=trace,
                trace_process_count=trace_processes[trace],
                trace_task_per_node_value=trace_task_per_node[trace],
                trace_mode_value=trace_mode[trace],
                trace_tasks_value=trace_tasks[trace],
                trace_threads_value=trace_threads[trace],
                cmdl_args=cmdl_args,
                cfgs=cfgs,
                dimemas_available=dimemas_available,
                path_dest=path_dest
            )
            results.append(result)
    else:
        from multiprocessing import Pool

        print(f"Running with {jobs} parallel workers")

        args_list = []
        for trace in trace_list:
            args_list.append((
                trace,
                trace_processes[trace],
                trace_task_per_node[trace],
                trace_mode[trace],
                trace_tasks[trace],
                trace_threads[trace],
                cmdl_args,
                cfgs,
                dimemas_available,
                path_dest
            ))

        with Pool(processes=jobs) as pool:
            results = pool.map(_process_one_trace_wrapper, args_list)

    return results

def run_trace_analyses_to_files(trace_list, trace_processes, trace_task_per_node,
                                trace_mode, trace_tasks, trace_threads, cmdl_args,
                                output_dir):
    results = run_trace_analyses_locally(
        trace_list,
        trace_processes,
        trace_task_per_node,
        trace_mode,
        trace_tasks,
        trace_threads,
        cmdl_args,
    )

    os.makedirs(output_dir, exist_ok=True)

    paths = []
    for result in results:
        path = get_trace_result_path(output_dir, result["trace"], cmdl_args)
        save_trace_result(result, path)
        paths.append(path)

    return paths


def merge_trace_result_files(result_paths, trace_list):
    results = [load_trace_result(path) for path in result_paths]
    return merge_trace_results(results, trace_list)


def reconstruct_trace_metadata(results, order_traces='yes'):
    """Rebuild trace metadata dictionaries from serialized per-trace results."""
    if order_traces == 'yes':
        results = sorted(results, key=lambda r: r["trace_process_count"])

    trace_list = []
    trace_processes = {}
    trace_tasks = {}
    trace_threads = {}
    trace_task_per_node = {}
    trace_mode = {}

    for result in results:
        trace = result["trace"]
        trace_list.append(trace)
        trace_processes[trace] = result["trace_process_count"]
        trace_tasks[trace] = result["trace_tasks"]
        trace_threads[trace] = result["trace_threads"]
        trace_task_per_node[trace] = result["trace_task_per_node"]
        trace_mode[trace] = result["trace_mode"]

    return (
        trace_list,
        trace_processes,
        trace_tasks,
        trace_threads,
        trace_task_per_node,
        trace_mode,
    )

###############################

def gather_raw_data(trace_list, trace_processes, trace_task_per_node,
                    trace_mode, trace_tasks, trace_threads, cmdl_args):
    results = run_trace_analyses_locally(
        trace_list,
        trace_processes,
        trace_task_per_node,
        trace_mode,
        trace_tasks,
        trace_threads,
        cmdl_args,
    )
    return merge_trace_results(results, trace_list)

def remove_unzipped_trace(trace_name_control, scratch_dir):
    """Remove the .prv decompressed from a .prv.gz trace for Dimemas, and
    the copies of its .pcf and .row, from the scratch folder of the trace.
    Only files inside scratch_dir are removed."""
    base = os.path.join(scratch_dir, os.path.basename(trace_name_control))
    for name in (base, base + '.unzipped'):
        for extension in ('.prv', '.pcf', '.row'):
            if os.path.exists(name + extension):
                remove_scratch_file(name + extension, scratch_dir)


def create_ideal_trace(trace, processes, task_per_node, trace_mode,trace_tasks, trace_threads, cmdl_args, suffix='', out_dir=None):
    """Runs prv2dim and dimemas with ideal configuration for given trace.

    The .dim, the Dimemas cfg and the simulated trace are written in out_dir
    (the scratch folder of the trace; default: the folder of the trace). A
    .prv.gz trace is decompressed in out_dir, with a copy of its .pcf and
    .row; the trace and its folder are only read.
    """
    if trace[-7:] == ".prv.gz":
        trace_name = trace[:-7]
    else:
        trace_name = trace[:-4]
    folder = out_dir if out_dir else os.path.dirname(trace_name)
    out_name = os.path.join(folder, os.path.basename(trace_name))
    base = out_name + '_' + str(processes) + 'P' + suffix
    trace_dim = out_name + '_' + str(processes) + 'P' + '.dim'
    trace_sim = base + '.sim.prv'
    if trace[-4:] == ".prv":
        trace_prv = trace
    else:
        trace_prv = out_name + '.prv'
        if os.path.realpath(trace_prv) == os.path.realpath(trace_name + '.prv'):
            # Never write over a .prv of the trace folder.
            trace_prv = out_name + '.unzipped.prv'
        with gzip.open(trace, 'rb') as f_in:
            with open(trace_prv, 'wb') as f_out:
                shutil.copyfileobj(f_in, f_out)
        # prv2dim reads the .pcf and .row next to the .prv.
        for extension in ('.pcf', '.row'):
            if os.path.exists(trace_name + extension):
                shutil.copyfile(trace_name + extension,
                                trace_prv[:-4] + extension)
    cmd = ['prv2dim', trace_prv, trace_dim]

    run_command(cmd, cmdl_args)

    if os.path.isfile(trace_dim):
        if cmdl_args.debug:
            print('==DEBUG== Created file ' + trace_dim)
    else:
        print('==Error== ' + trace_dim + 'could not be created.')
        return

    # Dimemas draws a CPU burst as Running only after the first event of the
    # thread: in cut traces the first burst of each thread would be lost from
    # the ideal useful time (Serialization too low, Transfer too high).
    try:
        first_bursts = mark_first_bursts(
            trace_dim, trace_name + '.pcf', prv_path=trace_prv)
    except (OSError, ValueError) as error:
        first_bursts = None
        print('==WARNING== {}: could not check the CPU bursts before the '
              'first event ({}); the ideal simulation may miss them.'.format(
                  os.path.basename(trace_dim), error))
    if first_bursts:
        print('==WARNING== {}: {} thread(s) start with CPU time before their '
              'first event (maximum {:.6f} s, task {}), as in cut traces. '
              'Dimemas does not draw it as Running, so BasicAnalysis inserted '
              'the event type {} (value 0) at its start for the ideal '
              'simulation.'.format(
                  os.path.basename(trace), first_bursts['threads'],
                  first_bursts['max_lost'], first_bursts['max_thread'][0] + 1,
                  first_bursts['event_type']))

    # Create Dimemas configuration
    cfg_dir = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'cfgs')

    content = []
    if (trace_mode != 'Detailed+MPI+CUDA'):
        with open(os.path.join(cfg_dir, 'dimemas_ideal.cfg')) as f:
            content = f.readlines()
    else:
        with open(os.path.join(cfg_dir, 'dimemas_ideal_gpu.cfg')) as f:
            content = f.readlines()

    #print("Procs: ", processes, "Task Per Node: ", task_per_node, "Trace Tasks: " ,trace_tasks, "Trace Threads: ", trace_threads, "\n")

    if trace_mode != 'Detailed+MPI+CUDA':
        content = [line.replace('REPLACE_BY_CPUS_PER_NODE', str(trace_threads)) for line in content]
        content = [line.replace('REPLACE_BY_NTASKS', str(trace_tasks)) for line in content]
    content = [line.replace('REPLACE_BY_COLLECTIVES_PATH', os.path.join(cfg_dir, 'dimemas.collectives')) for line in
               content]
    # MPI+CUDA needs a different Dimemas configuration file
    if trace_mode == 'Detailed+MPI+CUDA':
        task_mpi, threads_2nd = get_tasks_threads(trace)
        #print("Task MPI: ", task_mpi, "Threads: ",threads_2nd, "\n")

        # Each node runs one task: a CPU per thread is enough. With a CPU per
        # task, the CPUs of the simulated trace grow with the square of the
        # tasks, and so does the memory of paramedir.
        content = [line.replace('REPLACE_BY_CPUS_PER_NODE', str(threads_2nd)) for line in content]
        content = [line.replace('REPLACE_BY_NTASKS', str(task_mpi)) for line in content]
        line_accelerator = ''
        # Create a line per each CUDA Thread
        for i in range(int(task_mpi)):
            line_accelerator += '"accelerator node information" {' + str(i) + ', ' + str(threads_2nd) \
                                + ', 0.0, 0.0, 0.0, 0, 1.0};;\n'
        content = [line.replace('REPLACE_ACCELERATORS', line_accelerator) for line in content]

    dimemas_cfg = out_name + '_' + str(processes) + 'P' + '.dimemas_ideal.cfg'
    with open(dimemas_cfg, 'w') as f:
        f.writelines(content)

    if trace_mode == 'Detailed+MPI+CUDA':
        if cmdl_args.simulation_cuda:
            print('==WARNING== --simulation_cuda: the simulation of CUDA in '
                  'Dimemas can stop before the end of the trace without an '
                  'error. Do not use the MPI Serialization and Transfer '
                  'efficiencies of this run; run BasicAnalysis without this '
                  'option to get them.')
            cmd = ['Dimemas', '-S', '32k', '--dim', trace_dim, '-p', trace_sim, dimemas_cfg]
        else:
            cmd = ['Dimemas', '-S', '32k', '--disable-cuda', '--dim', trace_dim, '-p', trace_sim, dimemas_cfg]
    elif trace_mode == 'Detailed+MPI+OpenMP':
        if cmdl_args.simulation_openmp and cmdl_args.ideal_omp :
            cmd = ['Dimemas', '-S', '32k', '--ideal-openmp', '--dim', trace_dim, '-p', trace_sim, dimemas_cfg]
        elif cmdl_args.simulation_openmp:
            cmd = ['Dimemas', '-S', '32k', '--dim', trace_dim, '-p', trace_sim, dimemas_cfg]
        else:
            cmd = ['Dimemas', '-S', '32k', '--disable-openmp', '--dim', trace_dim, '-p', trace_sim, dimemas_cfg]
    else:
        cmd = ['Dimemas', '-S', '32k', '--dim', trace_dim, '-p', trace_sim, dimemas_cfg]

    #run_command(cmd, cmdl_args)
    result_exit_code_command = run_command(cmd, cmdl_args)

    if result_exit_code_command == 1001:
        if trace_mode == 'Detailed+MPI+CUDA':
            if cmdl_args.simulation_cuda:
                cmd = ['Dimemas', '-S', '256k', '--dim', trace_dim, '-p', trace_sim, dimemas_cfg]
            else:
                cmd = ['Dimemas', '-S', '256k', '--disable-cuda', '--dim', trace_dim, '-p', trace_sim, dimemas_cfg]
        elif trace_mode == 'Detailed+MPI+OpenMP':
            if cmdl_args.simulation_openmp and cmdl_args.ideal_omp :
                cmd = ['Dimemas', '-S', '256k', '--ideal-openmp', '--dim', trace_dim, '-p', trace_sim, dimemas_cfg]
            elif cmdl_args.simulation_openmp:
                cmd = ['Dimemas', '-S', '256k', '--dim', trace_dim, '-p', trace_sim, dimemas_cfg]
            else:
                cmd = ['Dimemas', '-S', '256k', '--disable-openmp', '--dim', trace_dim, '-p', trace_sim, dimemas_cfg]
        else:
            cmd = ['Dimemas', '-S', '256k', '--dim', trace_dim, '-p', trace_sim, dimemas_cfg]

        result_exit_code_command = run_command(cmd, cmdl_args)


    if os.path.isfile(trace_sim) and (result_exit_code_command == 0):
        if cmdl_args.debug:
            print('==DEBUG== Created file ' + trace_sim)
        return trace_sim
    else:
        if (result_exit_code_command == 1001):
            print('==ERROR== ' + trace_sim + ' is incomplete.')
            remove_files(trace_sim, cmdl_args)
            remove_files(trace_sim[:-4] + '.pcf', cmdl_args)
            remove_files(trace_sim[:-4] + '.row', cmdl_args)          
        else:
            print('==ERROR== ' + trace_sim + ' could not be created.')
        return ''

def print_raw_data_table(raw_data, trace_list, trace_processes):
    """Prints the raw data table in human readable form on stdout."""
    global raw_data_doc

    print('Overview of the collected raw data:')

    longest_name = len(sorted(raw_data_doc.values(), key=len)[-1])

    line = ''.rjust(longest_name)
    for trace in trace_list:
        line += ' | '
        line += str(trace_processes[trace]).rjust(15)
    print(''.ljust(len(line), '-'))
    print(line)

    print(''.ljust(len(line), '-'))
    final_line_raw_data = ''.ljust(len(line), '-')

    for data_key in raw_data_doc:
        line = raw_data_doc[data_key].ljust(longest_name)
        for trace in trace_list:
            line += ' | '
            if raw_data[data_key][trace] != "Non-Avail" and raw_data[data_key][trace] != 'NaN':
                line += str(round((raw_data[data_key][trace]),2)).rjust(15)
            else:
                line += str(raw_data[data_key][trace]).rjust(15)
        print(line)
    print(final_line_raw_data)
    print('')


def print_raw_data_csv(raw_data, trace_list, trace_processes):
    """Prints the model factors table in a csv file."""
    global raw_data_doc

    delimiter = ';'
    # File is stored in the trace directory
    # file_path = os.path.join(os.path.dirname(os.path.realpath(trace_list[0])), 'modelfactors.csv')
    # File is stored in the execution directory
    file_path = data_path('rawdata.csv')

    with open(file_path, 'w') as output:
        line = 'Number of processes'
        for trace in trace_list:
            line += delimiter
            line += str(trace_processes[trace])
        output.write(line + '\n')

        # Optional raw data is only written when a trace has it.
        optional_keys = [
            key for key in optional_raw_data_doc
            if any(raw_data.get(key, {}).get(trace, 'Non-Avail') != 'Non-Avail'
                   for trace in trace_list)
        ]
        raw_labels = OrderedDict(raw_data_doc)
        raw_labels.update((key, optional_raw_data_doc[key]) for key in optional_keys)

        for raw_key in raw_labels:
            line = '#' + raw_labels[raw_key]
            for trace in trace_list:
                line += delimiter
                try:  # except NaN
                    line += '{0:.2f}'.format(raw_data[raw_key][trace])
                except ValueError:
                    line += '{}'.format(raw_data[raw_key][trace])
            output.write(line + '\n')

    print('======== Output Files: Traces raw data and intermediate data ========')
    print('Raw data written to ' + file_path)
    file_path_intermediate = os.path.join(os.getcwd(), SCRATCH_DIR)
    if os.path.isdir(file_path_intermediate):
        print('Intermediate files written to ' + file_path_intermediate)
    else:
        print('Intermediate files not kept (--scratch none)')
    print('')