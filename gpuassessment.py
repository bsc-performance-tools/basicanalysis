#!/usr/bin/env python3

"""GPU assessment metrics (doc/design/gpu_assessment_metrics.rst, step 1).

Metrics that the POP assessments of GPU applications compute by hand next
to the Device side of the Host/Device model:

Device work (with two or more traces): the kernel time, the Device
Computation Scalability without the workload or resource ratio, and the
scalability of the amount of work measured by the GPU hardware counters
(Tensor Core activity and DRAM data read and written), scaled as the Device
Computation Scalability. They are indicators next to the model, not
factors of it.

  Kernel Time                    G (sum over devices)
  Comp. scalability unscaled     G_ref / G
  <counter> scalability          I_ref / I x workload ratio

where I is the integral of the counter over the trace (all devices): the
Tensor Active integral is proportional to the Tensor Core work, the DRAM
bandwidth integrals to the bytes read and written, and the SM Issue
integral to the instructions issued. Above 100% the trace does less of that
work per unit of workload than the reference.

Percentages over kernel time: the same counter integrals divided by the
kernel time, the average of each counter during the kernels (decided with
the POP assessment team on 2026-11-30, next to the averages over the time
with the GPU active of the hardware counter view):

  <counter> relative to Kernel Time   I / G

The counters are sampled for the whole GPU and are about 0 when the GPU is
idle, so the integral over the trace is the integral during the kernels;
copies by the copy engines outside kernels add DRAM traffic.

Host time split (nsys2prv traces): the time of the host units inside each
group of CUDA calls (kernel launches, synchronization, CUDA memory, CUDA
graph management, other), and outside CUDA calls (Python, the inference
engine, the application), in % of the host time.

The labels of the tables below are the names of metrics/definitions.yaml
(tests/test_gpu_assessment.py checks it).
"""

from __future__ import print_function, division

import bisect
import math
import os
import re
from collections import OrderedDict, defaultdict


NS_PER_US = 1000.0

# Groups of CUDA runtime/driver calls, found by the call name (the value
# labels of the CUDA call event in the .pcf, which do not change between
# nsys2prv versions even when the values do). The first matching group is
# used: cudaGraphLaunch is a launch, cudaGraphInstantiate a graph call.
CUDA_CALL_GROUP_PATTERNS = (
    ('launch', re.compile(r'launch', re.IGNORECASE)),
    ('sync', re.compile(r'synchronize|query', re.IGNORECASE)),
    ('memory', re.compile(
        r'memcpy|memset|malloc|free|hostalloc|hostregister|memprefetch|memadvise',
        re.IGNORECASE)),
    ('graph', re.compile(r'graph|begincapture|endcapture', re.IGNORECASE)),
)

CUDA_CALL_GROUPS = ('launch', 'sync', 'memory', 'graph', 'other')

# Kernel duration ranges of Extrae GPU traces (the cfgs are in
# extraegpu.KERNEL_DURATION_BINS, same keys): key, label of the range.
KERNEL_DURATION_BINS = OrderedDict([
    ('lt10us', 'below 10 us'),
    ('10_100us', '10-100 us'),
    ('100us_1ms', '100 us-1 ms'),
    ('ge1ms', '1 ms or more'),
])

# Raw data of the host time split (only written when a trace has it).
host_calls_raw_data_doc = OrderedDict(
    [('host_calls_units', 'Host units of the CUDA call split')]
    + [('host_calls_' + group,
        'Time of the Host units in {} CUDA calls (total, us)'.format(group))
       for group in CUDA_CALL_GROUPS]
    + [('host_gpu_calls', 'Time of the Host units in GPU calls, W of '
        'Offloading Efficiency (total, us)'),
       ('host_calls_mpi', 'Time of the Host units in MPI calls (total, us)'),
       ('host_calls_mpi_count', 'Number of MPI calls of the Host units'),
       # Extrae MPI + GPU traces (extraegpu.mpi_gpu_state): time of the
       # processes, added over them.
       ('mpi_gpu_idle', 'Time of the processes with the Host in MPI and '
        'no kernel on their GPU streams (total, us)'),
       ('mpi_gpu_busy', 'Time of the processes with the Host in MPI and '
        'a kernel on their GPU streams (total, us)'),
       ('nompi_gpu_idle', 'Time of the processes with the Host outside MPI '
        'and no kernel on their GPU streams (total, us)'),
       ('nompi_gpu_busy', 'Time of the processes with the Host outside MPI '
        'and a kernel on their GPU streams (total, us)')]
    + [('kernel_time_bin_' + key,
        'Kernel time of the executions of {} (total over the streams, us)'
        .format(label)) for key, label in KERNEL_DURATION_BINS.items()]
    + [('transfer_h2d_count', 'Host-to-Device transfers (total)'),
       ('transfer_h2d_bytes', 'Bytes of the Host-to-Device transfers'),
       ('transfer_d2h_count', 'Device-to-Host transfers (total)'),
       ('transfer_d2h_bytes', 'Bytes of the Device-to-Host transfers'),
       # nsys2prv traces.
       ('transfer_d2d_count', 'Device-to-Device transfers (total)'),
       ('transfer_d2d_bytes', 'Bytes of the Device-to-Device transfers'),
       ('kernel_streams_total', 'GPU streams with kernels (total over the '
        'processes)'),
       ('kernel_stream_processes', 'Processes with GPU streams with kernels'),
       ('stream_active_time', 'Time of the processes with at least one '
        'stream running kernels (total, us)'),
       ('stream_concurrent_time', 'Time of the processes with two or more '
        'streams running kernels (total, us)'),
       ('stream_max_concurrent', 'Most streams of a process running kernels '
        'at once')]
)

mod_host_calls_doc = OrderedDict([
    ('host_time_framework', 'Host Time Outside CUDA Calls'),
    ('host_time_outside_calls', 'Host Time Outside MPI and GPU Calls'),
    ('host_time_mpi', 'Host Time in MPI Calls'),
    ('host_time_launch', 'Host Time in Kernel Launch Calls'),
    ('host_time_sync', 'Host Time in Synchronization Calls'),
    ('host_time_memory', 'Host Time in CUDA Memory Calls'),
    ('host_time_graph', 'Host Time in CUDA Graph Management Calls'),
    ('host_time_other', 'Host Time in Other CUDA Calls'),
])

# Offloading Efficiency: the Host time outside MPI, its base, split into
# the useful computation (the factor) and the causes of the loss; the parts
# add up to 100%. The synchronization is split by the state of the Device
# when the Host activity during it is known (gpuidle).
mod_host_offload_doc = OrderedDict([
    ('offload_useful', 'Useful Host Computation (= Offloading Efficiency)'),
    ('offload_sync_busy', 'Synchronization Calls, Device Working'),
    ('offload_sync_idle', 'Synchronization Calls, Device Idle'),
    ('offload_sync', 'Synchronization Calls'),
    ('offload_launch', 'Kernel Launch Calls'),
    ('offload_memory', 'Memory Calls'),
    ('offload_graph', 'Graph Management Calls'),
    ('offload_other', 'Other GPU Calls'),
    ('offload_not_useful', 'Other Host Time, Neither Useful nor GPU Calls'),
])

# GPU usage (Complementary Metrics). Extrae GPU traces: from the Running and
# Memory transfer states of the GPU streams and the kernel table
# (extrae_kernels). The Device communication outside compute kernels (D =
# B - G, with B the busy and G the compute kernel time) and its three bases
# are computed for all GPU traces (Extrae and nsys2prv).
mod_gpu_usage_doc = OrderedDict([
    ('dev_transfer_time', 'Device Communication Outside Compute Kernels (s)'),
    ('dev_gpu_busy', 'GPU Busy'),
    # Mean per GPU, in seconds: read next to the execution time.
    ('dev_execution_time', 'Execution Time (s)'),
    ('dev_compute_time_mean', 'Compute Kernels per GPU, Mean (s)'),
    ('dev_comm_time_mean',
     'Communication Outside Compute Kernels per GPU, Mean (s)'),
    # Time of the GPUs (N x T): computation, communication (dev_transfer_
    # gpu_pct) and idle, with the idle time by Host activity (gpuidle).
    ('dev_compute_gpu_pct', 'Compute Kernels (% of GPU Time)'),
    ('dev_idle_pct', 'GPU Idle (% of GPU Time)'),
    ('dev_idle_time', 'GPU Idle Time per GPU, Mean (s)'),
    ('dev_idle_min', 'GPU Idle, Least Idle GPU'),
    ('dev_idle_max', 'GPU Idle, Most Idle GPU'),
    ('dev_idle_outside', 'GPU Idle, Host Outside MPI and GPU Calls'),
    ('dev_idle_mpi', 'GPU Idle, Host in MPI Calls'),
    ('dev_idle_launch', 'GPU Idle, Host in Kernel Launch Calls'),
    ('dev_idle_sync', 'GPU Idle, Host in Synchronization Calls'),
    ('dev_idle_memory', 'GPU Idle, Host in Memory Calls'),
    ('dev_idle_graph', 'GPU Idle, Host in Graph Management Calls'),
    ('dev_idle_other', 'GPU Idle, Host in Other GPU Calls'),
    ('dev_kernel_launches', 'Kernel Launches'),
    ('dev_kernel_mean', 'Mean Kernel Duration (us)'),
    ('dev_kernel_concurrency', 'Kernel Concurrency'),
    # Streams of each process (Extrae GPU traces).
    ('dev_streams_per_process', 'Streams with Kernels per Process'),
    ('dev_stream_overlap', 'Kernel-Active Time with Two or More Streams '
     'Busy'),
    ('dev_stream_max_concurrent', 'Most Streams of a Process Running Kernels '
     'at Once'),
    # Kernel time by duration of the kernel executions (% of the kernel time
    # added over the streams).
    ('dev_kernel_time_lt10us', 'Kernel Time in Kernels Below 10 us'),
    ('dev_kernel_time_10_100us', 'Kernel Time in Kernels of 10-100 us'),
    ('dev_kernel_time_100us_1ms', 'Kernel Time in Kernels of 100 us-1 ms'),
    ('dev_kernel_time_ge1ms', 'Kernel Time in Kernels of 1 ms or More'),
    # Transfers between the Host and the GPUs.
    ('dev_transfer_busy_pct',
     'Device Communication Outside Compute Kernels (% of GPU Busy)'),
    ('dev_transfer_gpu_pct',
     'Device Communication Outside Compute Kernels (% of GPU Time)'),
    ('dev_transfer_kernel_pct',
     'Device Communication Outside Compute Kernels (% of Compute Kernel '
     'Time)'),
    ('dev_h2d_transfers', 'Host-to-Device Transfers'),
    ('dev_h2d_volume', 'Host-to-Device Volume (MB)'),
    ('dev_h2d_mean_size', 'Mean Host-to-Device Transfer Size (bytes)'),
    ('dev_d2h_transfers', 'Device-to-Host Transfers'),
    ('dev_d2h_volume', 'Device-to-Host Volume (MB)'),
    ('dev_d2h_mean_size', 'Mean Device-to-Host Transfer Size (bytes)'),
    ('dev_d2d_transfers', 'Device-to-Device Transfers'),
    ('dev_d2d_volume', 'Device-to-Device Volume (MB)'),
    ('dev_d2d_mean_size', 'Mean Device-to-Device Transfer Size (bytes)'),
    # Work of each GPU (Extrae GPU traces).
    ('dev_processes_per_gpu', 'Processes per GPU'),
    ('dev_gpu_active_mean', 'Kernel-Active Time per GPU, Mean (s)'),
    ('dev_gpu_active_max', 'Kernel-Active Time per GPU, Maximum (s)'),
    ('dev_gpu_active_balance', 'Kernel-Active Time per GPU, Mean / Maximum '
     '(%)'),
    ('dev_gpu_launch_balance', 'Kernel Launches per GPU, Mean / Maximum '
     '(%)'),
    ('dev_gpu_kernel_mean_spread', 'Mean Kernel Duration, Longest / '
     'Shortest over the GPUs'),
    ('dev_busiest_launches_diff', 'Kernel Launches of the Busiest GPU vs '
     'the Mean (%)'),
    ('dev_busiest_duration_diff', 'Mean Kernel Duration of the Busiest GPU '
     'vs All the GPUs (%)'),
    # GPU activity during the Host MPI calls (Extrae MPI + GPU traces).
    ('dev_no_kernel_in_mpi', 'No Kernel Running During Host MPI'),
    ('dev_mpi_in_no_kernel', 'Host in MPI While No Kernel Runs'),
    ('dev_launches_per_mpi', 'Kernel Launches per MPI Call'),
    ('host_time_between_mpi', 'Mean Host Time Between MPI Calls (us)'),
])

mod_device_work_doc = OrderedDict([
    ('dev_kernel_time', 'Kernel Time (s)'),
    ('dev_comp_scale_unscaled', 'Device Computation Scalability (unscaled)'),
    ('dev_tensor_work_scale', 'Tensor Core Activity Scalability'),
    ('dev_dram_read_scale', 'DRAM Read Volume Scalability'),
    ('dev_dram_write_scale', 'DRAM Write Volume Scalability'),
    ('dev_sm_issue_work_scale', 'SM Issue Activity Scalability'),
    ('dev_sm_issue_seconds', 'SM Issue Time at Full Use (s)'),
    ('dev_tensor_seconds', 'Tensor Core Time at Full Use (s)'),
    ('dev_dram_read_seconds', 'DRAM Read Time at Peak Rate (s)'),
    ('dev_dram_write_seconds', 'DRAM Write Time at Peak Rate (s)'),
])

# Counter integral (raw data key) of each work scalability.
DEVICE_WORK_INTEGRALS = OrderedDict([
    ('dev_tensor_work_scale', 'hwc_tensor_active_int'),
    ('dev_dram_read_scale', 'hwc_dram_read_unweighted_int'),
    ('dev_dram_write_scale', 'hwc_dram_write_unweighted_int'),
    ('dev_sm_issue_work_scale', 'hwc_sm_issue_int'),
])

# The same integrals as a time: the seconds that the work of each counter
# takes with the counter at 100%. The integrals are in % x ns and, as the
# kernel time, added over the GPUs, so seconds = kernel time x the counter
# relative to the kernel time.
DEVICE_WORK_SECONDS = OrderedDict([
    ('dev_sm_issue_seconds', 'hwc_sm_issue_int'),
    ('dev_tensor_seconds', 'hwc_tensor_active_int'),
    ('dev_dram_read_seconds', 'hwc_dram_read_unweighted_int'),
    ('dev_dram_write_seconds', 'hwc_dram_write_unweighted_int'),
])
PCT_NS_PER_SECOND = 1.0e11

# Work ratios for the report (I / I_ref, as the "scaled counts" of the POP
# assessments): how many times the work of the reference each execution does,
# read against the expected ratio (the workload ratio). Not in the CSV files
# nor the standard output, which keep the scalabilities.
mod_work_ratio_doc = OrderedDict([
    ('dev_workload_ratio', 'Workload Ratio'),
    ('dev_kernel_time_ratio', 'Kernel Time Ratio'),
    ('dev_sm_issue_ratio', 'SM Issue Activity Ratio'),
    ('dev_tensor_ratio', 'Tensor Core Activity Ratio'),
    ('dev_dram_read_ratio', 'DRAM Read Volume Ratio'),
    ('dev_dram_write_ratio', 'DRAM Write Volume Ratio'),
    # Extrae GPU traces (kernel table and stream states).
    ('dev_kernel_launches_ratio', 'Kernel Launches Ratio'),
    ('dev_kernel_mean_ratio', 'Mean Kernel Duration Ratio'),
    ('dev_transfer_time_ratio', 'Transfer Time Ratio'),
])

WORK_RATIO_INTEGRALS = OrderedDict([
    ('dev_sm_issue_ratio', 'hwc_sm_issue_int'),
    ('dev_tensor_ratio', 'hwc_tensor_active_int'),
    ('dev_dram_read_ratio', 'hwc_dram_read_unweighted_int'),
    ('dev_dram_write_ratio', 'hwc_dram_write_unweighted_int'),
])

# Average of each counter during the kernels (counter integral / kernel time).
mod_kernel_pct_doc = OrderedDict([
    ('dev_tensor_kernel_pct', 'Tensor Core Activity relative to Kernel Time'),
    ('dev_dram_read_kernel_pct', 'DRAM Read Bandwidth relative to Kernel Time'),
    ('dev_dram_write_kernel_pct', 'DRAM Write Bandwidth relative to Kernel Time'),
    ('dev_sm_issue_kernel_pct', 'SM Issue Activity relative to Kernel Time'),
    ('dev_tensor_compute_pct', 'Tensor Core Activity during Compute Kernels Only (estimate)'),
    ('dev_dram_read_compute_pct', 'DRAM Read Bandwidth during Compute Kernels Only (estimate)'),
    ('dev_dram_write_compute_pct', 'DRAM Write Bandwidth during Compute Kernels Only (estimate)'),
    ('dev_sm_issue_compute_pct', 'SM Issue Activity during Compute Kernels Only (estimate)'),
    ('dev_compute_only_coverage', 'Compute Kernel Time in Samples without Communication Kernels'),
])

# SM Utilization by type of kernel: each counter sample has computation
# kernels only, communication kernels only (NCCL, --comm-kernels), both at
# the same time, or none.
SM_GROUPS = OrderedDict([
    ('compute', 'Only Computation Kernels'),
    ('comm', 'Only Communication Kernels'),
    ('both', 'Computation and Communication Kernels'),
])
mod_sm_groups_doc = OrderedDict(
    [('dev_sm_share_' + group, 'Counter Samples with ' + label)
     for group, label in SM_GROUPS.items()]
    + [('dev_sm_share_none', 'Counter Samples without Kernels')]
    + [('dev_sm_{}_{}'.format(group, metric), '{}, {}'.format(name, label))
       for group, label in SM_GROUPS.items()
       for metric, name in (('utilization', 'SM Utilization'),
                            ('coverage', 'SM Coverage'),
                            ('issue_eff', 'SM Issue Efficiency'))]
    + [('dev_sm_whole_use', 'SM Use over the Whole Execution')])
# A group with fewer samples than this has no values.
SM_GROUP_MIN_SAMPLES = 20
# The communication kernels do not use the Tensor Cores. When their samples
# have more than this part of the Tensor Core activity of the samples with
# computation only, and this one is at least SM_GROUP_MIN_TENSOR (%), the
# counters and the kernels are out of step.
SM_GROUP_MAX_COMM_TENSOR = 0.25
SM_GROUP_MIN_TENSOR = 2.0

KERNEL_PCT_INTEGRALS = OrderedDict([
    ('dev_tensor_kernel_pct', 'hwc_tensor_active_int'),
    ('dev_dram_read_kernel_pct', 'hwc_dram_read_unweighted_int'),
    ('dev_dram_write_kernel_pct', 'hwc_dram_write_unweighted_int'),
    ('dev_sm_issue_kernel_pct', 'hwc_sm_issue_int'),
])

# Estimate during the compute kernels only: integral in the counter samples
# without communication kernels, relative to GR Active in those samples.
COMPUTE_PCT_INTEGRALS = OrderedDict([
    ('dev_tensor_compute_pct', 'hwc_compute_only_tensor_active_int'),
    ('dev_dram_read_compute_pct', 'hwc_compute_only_dram_read_unweighted_int'),
    ('dev_dram_write_compute_pct', 'hwc_compute_only_dram_write_unweighted_int'),
    ('dev_sm_issue_compute_pct', 'hwc_compute_only_sm_issue_int'),
])
# The estimate is shown when the samples without communication kernels hold
# at least this share of the compute kernel time (%) and GR Active agrees
# with the kernel-busy time of the samples (mean difference, points): with
# counters and kernel events out of step the estimate is not reliable.
COMPUTE_PCT_MIN_COVERAGE = 10.0
COMPUTE_PCT_MAX_GR_GAP = 10.0

UNAVAILABLE = ('Non-Avail', 'NaN', 'N/A', None)


def classify_cuda_call(name):
    """Group of a CUDA call name: launch, sync, memory, graph or other
    (mpi for the MPI calls of the Extrae breakdown)."""
    if name.startswith('MPI_'):
        return 'mpi'
    for group, pattern in CUDA_CALL_GROUP_PATTERNS:
        if pattern.search(name):
            return group
    return 'other'


def parse_cuda_calls_by_name(path, labels, scale=NS_PER_US):
    """Time of each thread inside each CUDA call, from the analyzer of
    cuda_calls_by_name_host.cfg (one column per call, in nanoseconds), or,
    with scale=1, the number of calls of cuda_call_count_by_name_host.cfg.

    labels: [(thread_obj, .row label), ...] in thread order. The rows of the
    table are the threads in this order; if their number differs, only the
    rows labelled 'THREAD a.t.h' are used.

    Returns {thread_obj: {call name: time in us (value / scale)}}.
    """
    if not path or not os.path.exists(path):
        return {}

    with open(path) as stats_file:
        header = stats_file.readline().rstrip('\n').split('\t')
        calls = [column.strip() for column in header[1:]]
        rows = []
        for raw_line in stats_file:
            fields = raw_line.rstrip('\n').split('\t')
            if not fields[0].strip():
                break
            rows.append((fields[0].strip(), fields[1:]))

    def to_us(fields):
        times = {}
        for call, text in zip(calls, fields):
            if not call:
                continue
            try:
                value = float(text)
            except ValueError:
                continue
            if value:
                times[call] = value / scale
        return times

    result = {}
    if len(rows) == len(labels):
        for (thread_obj, _label), (_row, fields) in zip(labels, rows):
            result[thread_obj] = to_us(fields)
    else:
        for row_label, fields in rows:
            if row_label.startswith('THREAD '):
                result[row_label] = to_us(fields)
    return result


def host_calls_by_name(times_by_thread, counts_by_thread, host_threads):
    """CUDA call breakdown of the Host units: {call name: {'time_us',
    'count'}}, added over the Host units; count is None when the counts are
    not available (older results, no count cfg)."""
    calls = OrderedDict()
    for thread_obj in host_threads:
        counts = counts_by_thread.get(thread_obj)
        for call, time_us in times_by_thread.get(thread_obj, {}).items():
            entry = calls.setdefault(call, {'time_us': 0.0, 'count': 0.0})
            entry['time_us'] += time_us
            if counts is None or entry['count'] is None:
                entry['count'] = None
            else:
                entry['count'] += counts.get(call, 0.0)
    return calls


def host_call_group_times(calls_by_thread, host_threads):
    """Time of the host units in each group of CUDA calls (total, us)."""
    totals = OrderedDict((group, 0.0) for group in CUDA_CALL_GROUPS)
    for thread_obj in host_threads:
        for call, time_us in calls_by_thread.get(thread_obj, {}).items():
            group = classify_cuda_call(call)
            if group in totals:
                totals[group] += time_us
    return totals


def _number(value):
    if value in UNAVAILABLE:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


def _raw(raw_data, key, trace):
    return raw_data.get(key, {}).get(trace, 'Non-Avail')


def _reference_of(raw_data, trace_list, comparison):
    """Function with the reference trace of a raw value: the first trace, and
    in a comparison the first one that has the value (the counters are only
    in nsys2prv traces)."""
    def reference(key):
        if comparison:
            for trace in trace_list:
                if _number(_raw(raw_data, key, trace)):
                    return trace
        return trace_list[0]
    return reference


def create_device_work_factors(raw_data, trace_list, scaling_info,
                               comparison=False):
    """Device work metrics: {metric key: {trace: value}}."""
    factors = OrderedDict(
        (key, {trace: 'Non-Avail' for trace in trace_list})
        for key in mod_device_work_doc
    )
    if not trace_list:
        return factors

    reference_of = _reference_of(raw_data, trace_list, comparison)
    reference = reference_of('useful_device')
    multi = len(trace_list) > 1
    device_mode = scaling_info.mode('device') if scaling_info else 'strong'

    for trace in trace_list:
        devices = _number(_raw(raw_data, 'count_devices', trace))
        kernel_time = _number(_raw(raw_data, 'useful_device', trace))
        if not devices or kernel_time is None:
            continue

        factors['dev_kernel_time'][trace] = kernel_time / 1.0e6
        for key, integral_key in DEVICE_WORK_SECONDS.items():
            integral = _number(_raw(raw_data, integral_key, trace))
            if integral is not None:
                factors[key][trace] = integral / PCT_NS_PER_SECOND
        if not multi:
            continue

        devices_ref = _number(_raw(raw_data, 'count_devices', reference))
        try:
            work_ratio = scaling_info.work_ratio(
                trace, devices / devices_ref, domain='device')
        except (AttributeError, TypeError, ZeroDivisionError, KeyError):
            work_ratio = 1.0

        kernel_ref = _number(_raw(raw_data, 'useful_device', reference))
        if device_mode == 'strong':
            factors['dev_comp_scale_unscaled'][trace] = 'N/A'
        elif kernel_ref is not None and kernel_time > 0:
            factors['dev_comp_scale_unscaled'][trace] = (
                100.0 * kernel_ref / kernel_time)
        else:
            factors['dev_comp_scale_unscaled'][trace] = 'NaN'

        for key, integral_key in DEVICE_WORK_INTEGRALS.items():
            integral = _number(_raw(raw_data, integral_key, trace))
            integral_ref = _number(_raw(
                raw_data, integral_key, reference_of(integral_key)))
            if integral is None or integral_ref is None:
                continue
            factors[key][trace] = (
                100.0 * integral_ref / integral * work_ratio
                if integral > 0 else 'NaN')

    return factors


def create_work_ratio_factors(raw_data, trace_list, scaling_info,
                              comparison=False):
    """Work ratios of the report: {metric key: {trace: I / I_ref}}.

    The workload row is the expected ratio, the multiplier of the Device
    Computation Scalability (workload ratio, device ratio with weak scaling,
    1 with strong scaling), so each scalability = workload / ratio. Only with
    more than one trace.
    """
    factors = OrderedDict(
        (key, {trace: 'Non-Avail' for trace in trace_list})
        for key in mod_work_ratio_doc
    )
    if len(trace_list) < 2:
        return factors

    reference_of = _reference_of(raw_data, trace_list, comparison)
    reference = reference_of('useful_device')
    devices_ref = _number(_raw(raw_data, 'count_devices', reference))
    kernel_ref = _number(_raw(raw_data, 'useful_device', reference))
    for trace in trace_list:
        devices = _number(_raw(raw_data, 'count_devices', trace))
        kernel_time = _number(_raw(raw_data, 'useful_device', trace))
        if not devices or not devices_ref or kernel_time is None:
            continue
        try:
            work_ratio = scaling_info.work_ratio(
                trace, devices / devices_ref, domain='device')
        except (AttributeError, TypeError, ZeroDivisionError, KeyError):
            work_ratio = 1.0
        factors['dev_workload_ratio'][trace] = work_ratio
        if kernel_ref:
            factors['dev_kernel_time_ratio'][trace] = kernel_time / kernel_ref
        for key, integral_key in WORK_RATIO_INTEGRALS.items():
            integral = _number(_raw(raw_data, integral_key, trace))
            integral_ref = _number(_raw(
                raw_data, integral_key, reference_of(integral_key)))
            if integral is None or integral_ref is None:
                continue
            factors[key][trace] = (integral / integral_ref
                                   if integral_ref > 0 else 'NaN')
        for key, value, value_ref in _extrae_work(raw_data, trace,
                                                  reference):
            factors[key][trace] = (value / value_ref if value_ref
                                   else 'NaN')

    # Without any counter or kernel ratio, the workload row alone says
    # nothing: leave the table empty.
    if not any(factors[key][trace] not in UNAVAILABLE
               for key in factors if key != 'dev_workload_ratio'
               for trace in trace_list):
        for trace in trace_list:
            factors['dev_workload_ratio'][trace] = 'Non-Avail'
    return factors


def _extrae_work(raw_data, trace, reference):
    """(ratio key, value, reference value) of the Extrae work: kernel
    launches, mean kernel duration (kernel time on the streams / launches)
    and transfer time outside kernels. Empty when a trace has no kernel
    table (nsys2prv traces)."""
    def work(name):
        kernels = (raw_data.get('extrae_kernels') or {}).get(name) or []
        launches = [entry.get('launches') for entry in kernels]
        if not kernels or any(count is None for count in launches) \
                or not sum(launches):
            return None
        busy = _number(_raw(raw_data, 'useful_memtransf_device', name))
        kernel = _number(_raw(raw_data, 'useful_device', name))
        transfer = (max(0.0, busy - kernel)
                    if busy is not None and kernel is not None else None)
        stream_time = sum(entry['time_us'] for entry in kernels)
        return {'dev_kernel_launches_ratio': sum(launches),
                'dev_kernel_mean_ratio': stream_time / sum(launches),
                'dev_transfer_time_ratio': transfer}

    values, values_ref = work(trace), work(reference)
    if values is None or values_ref is None:
        return []
    return [(key, values[key], values_ref[key]) for key in values
            if values[key] is not None and values_ref[key] is not None]


def format_ratio(value):
    """Text of a work ratio: 3 significant digits and x (256x, 26.0x,
    7.12x, 0.512x)."""
    number = _number(value)
    if number is None:
        return '{}'.format(value)
    if number >= 100:
        return '{0:.0f}\u00d7'.format(number)
    if number >= 10:
        return '{0:.1f}\u00d7'.format(number)
    if number >= 1:
        return '{0:.2f}\u00d7'.format(number)
    return '{0:.3g}\u00d7'.format(number)


def create_kernel_pct_factors(raw_data, trace_list):
    """Percentages over kernel time: {metric key: {trace: %}}.

    Each value is the counter integral of all the devices (% x ns) divided
    by the kernel time of all the devices (useful_device, us), so the
    average of the counter during the kernels, in % as the counter.
    Non-Avail without counters or kernel time; NaN with zero kernel time.
    With --comm-kernels the time of all the kernels is used
    (kernel_time_all): the counters are sampled for the whole GPU, so their
    integrals include the kernels counted as communication.
    """
    factors = OrderedDict(
        (key, {trace: 'Non-Avail' for trace in trace_list})
        for key in mod_kernel_pct_doc
    )
    for trace in trace_list:
        kernel_time = _number(_raw(raw_data, 'kernel_time_all', trace))
        if kernel_time is None:
            kernel_time = _number(_raw(raw_data, 'useful_device', trace))
        if kernel_time is None:
            continue
        for key, integral_key in KERNEL_PCT_INTEGRALS.items():
            integral = _number(_raw(raw_data, integral_key, trace))
            if integral is None:
                continue
            factors[key][trace] = (
                integral / (kernel_time * NS_PER_US)
                if kernel_time > 0 else 'NaN')
    for trace in trace_list:
        _compute_only_factors(factors, raw_data, trace)
    return factors


def _compute_only_factors(factors, raw_data, trace):
    """Estimate of the counters during the compute kernels only
    (COMPUTE_PCT_INTEGRALS), with the share of the compute kernel time it is
    based on. Non-Avail when that share is below COMPUTE_PCT_MIN_COVERAGE or
    GR Active differs from the kernel-busy time by more than
    COMPUTE_PCT_MAX_GR_GAP points on average."""
    pure_time = _number(_raw(raw_data, 'hwc_compute_only_time', trace))
    compute_time = _number(_raw(raw_data, 'hwc_compute_kernel_time', trace))
    gap = _number(_raw(raw_data, 'hwc_busy_gr_gap', trace))
    gr = _number(_raw(raw_data, 'hwc_compute_only_gr_active_int', trace))
    if pure_time is None or not compute_time:
        return
    coverage = 100.0 * pure_time / compute_time
    factors['dev_compute_only_coverage'][trace] = coverage
    if (coverage < COMPUTE_PCT_MIN_COVERAGE or gap is None
            or gap > COMPUTE_PCT_MAX_GR_GAP or not gr):
        return
    for key, integral_key in COMPUTE_PCT_INTEGRALS.items():
        integral = _number(_raw(raw_data, integral_key, trace))
        if integral is not None:
            factors[key][trace] = 100.0 * integral / gr


def sm_group_state(raw_data, trace):
    """Whether the GPU counters of a trace can be separated by type of
    kernel: 'compute' (no communication kernels: nothing to separate),
    'separated', or 'unaligned' (the counters and the kernels are out of
    step, so the groups are not reliable)."""
    groups = (raw_data.get('sm_groups') or {}).get(trace) or {}
    comm = groups.get('comm') or {}
    both = groups.get('both') or {}
    if not comm.get('time') and not both.get('time'):
        return 'compute'
    gap = _number(_raw(raw_data, 'hwc_busy_gr_gap', trace))
    if gap is None or gap > COMPUTE_PCT_MAX_GR_GAP:
        return 'unaligned'

    def tensor(group):
        return (group.get('tensor_active', 0.0) / group['gr_active']
                if group.get('gr_active') else None)

    in_comm, in_compute = tensor(comm), tensor(groups.get('compute') or {})
    if (in_comm is not None and in_compute is not None
            and 100.0 * in_compute >= SM_GROUP_MIN_TENSOR
            and in_comm > SM_GROUP_MAX_COMM_TENSOR * in_compute):
        return 'unaligned'
    return 'separated'


def create_sm_group_factors(raw_data, trace_list, device_hwc_factors):
    """SM Utilization, SM Coverage and SM Issue Efficiency by type of the
    kernels that run in each counter sample (mod_sm_groups_doc): {metric
    key: {trace: %}}.

    Without communication kernels the values with computation kernels are
    the ones of the whole GPU (device_hwc_factors). When the counters cannot
    be separated (sm_group_state), only the use over the whole execution,
    GPU Active x SM Utilization, has a value."""
    factors = OrderedDict(
        (key, {trace: 'Non-Avail' for trace in trace_list})
        for key in mod_sm_groups_doc)

    def whole(metric, trace):
        return _number((device_hwc_factors.get('dev_hwc_' + metric)
                        or {}).get(trace))

    for trace in trace_list:
        active = whole('gpu_active', trace)
        utilization = whole('sm_utilization', trace)
        if active is None or utilization is None:
            continue
        factors['dev_sm_whole_use'][trace] = active * utilization / 100.0
        state = sm_group_state(raw_data, trace)
        if state == 'compute':
            for metric in ('utilization', 'coverage', 'issue_eff'):
                value = whole('sm_' + metric, trace)
                if value is not None:
                    factors['dev_sm_compute_' + metric][trace] = value
        groups = (raw_data.get('sm_groups') or {}).get(trace) or {}
        total = sum(group.get('time', 0.0) for group in groups.values())
        if state == 'unaligned' or not total:
            continue
        for name, group in groups.items():
            factors['dev_sm_share_' + name][trace] = (
                100.0 * group.get('time', 0.0) / total)
            if (name == 'none' or state == 'compute'
                    or group.get('samples', 0) < SM_GROUP_MIN_SAMPLES):
                continue
            gr_active = group.get('gr_active')
            sms_active = group.get('sms_active')
            issue = group.get('sm_issue', 0.0)
            prefix = 'dev_sm_' + name
            if gr_active:
                factors[prefix + '_utilization'][trace] = (
                    100.0 * issue / gr_active)
                factors[prefix + '_coverage'][trace] = (
                    100.0 * (sms_active or 0.0) / gr_active)
            if sms_active:
                factors[prefix + '_issue_eff'][trace] = (
                    100.0 * issue / sms_active)
    return factors


def create_host_calls_factors(raw_data, trace_list):
    """Host time split: {metric key: {trace: % of the host time}}."""
    factors = OrderedDict(
        (key, {trace: 'Non-Avail' for trace in trace_list})
        for key in mod_host_calls_doc
    )
    for trace in trace_list:
        units = _number(_raw(raw_data, 'host_calls_units', trace))
        runtime = _number(_raw(raw_data, 'runtime', trace))
        groups = {group: _number(_raw(raw_data, 'host_calls_' + group, trace))
                  for group in CUDA_CALL_GROUPS}
        if not units or not runtime or any(v is None for v in groups.values()):
            continue
        host_time = units * runtime
        for group, time_us in groups.items():
            factors['host_time_' + group][trace] = 100.0 * time_us / host_time
        # Extrae traces with MPI: the MPI calls are a part of the split, and
        # the rest is outside MPI and GPU calls.
        mpi = _number(_raw(raw_data, 'host_calls_mpi', trace))
        outside = max(0.0, 100.0 - 100.0 * (sum(groups.values())
                                            + (mpi or 0.0)) / host_time)
        if mpi is None:
            factors['host_time_framework'][trace] = outside
        else:
            factors['host_time_mpi'][trace] = 100.0 * mpi / host_time
            factors['host_time_outside_calls'][trace] = outside
    return factors


def create_host_offload_factors(raw_data, trace_list, host_factors):
    """Parts of U + W, the base of Offloading Efficiency (POP): {metric key:
    {trace: %}}. The useful part U is the factor itself (host_factors); the
    GPU calls W come from the Host time split. offload_not_useful is apart,
    in % of the Host time outside MPI: the Host time neither useful nor in
    GPU calls (I/O, time without a Running state), the loss of Host Other
    Time Efficiency. Non-Avail without the factors or the split, or when
    they do not fit in the Host time."""
    factors = OrderedDict(
        (key, {trace: 'Non-Avail' for trace in trace_list})
        for key in mod_host_offload_doc
    )
    for trace in trace_list:
        offload = _number(
            ((host_factors or {}).get('dev_offload_eff') or {}).get(trace))
        other = _number(
            ((host_factors or {}).get('host_other_eff') or {}).get(trace))
        units = _number(_raw(raw_data, 'host_calls_units', trace))
        runtime = _number(_raw(raw_data, 'runtime', trace))
        groups = {group: _number(_raw(raw_data, 'host_calls_' + group, trace))
                  for group in CUDA_CALL_GROUPS}
        if offload is None or other is None or not units or not runtime \
                or any(value is None for value in groups.values()):
            continue
        calls = sum(groups.values())
        if calls <= 0 or offload >= 100.0:
            continue
        if other > 100.0 + OFFLOAD_MAX_EXCESS:
            continue
        # U + W from W and the factor: W = (100 - OE) % of U + W.
        busy = calls / (1.0 - offload / 100.0)
        shares = {group: 100.0 * time_us / busy
                  for group, time_us in groups.items()}
        for group, share in shares.items():
            factors['offload_' + group][trace] = share
        factors['offload_useful'][trace] = offload
        factors['offload_not_useful'][trace] = max(0.0, 100.0 - other)
        # Synchronization while the Device works and while it is idle.
        gpus = _raw(raw_data, 'gpu_time', trace)
        gpus = [gpu for gpu in gpus if gpu.get('busy') and gpu.get('idle')] \
            if isinstance(gpus, list) else []
        working, idle = (sum(gpu[part].get('sync', 0.0) * gpu.get('hosts', 1)
                             for gpu in gpus) for part in ('busy', 'idle'))
        if working + idle > 0:
            share = shares['sync'] / (working + idle)
            factors['offload_sync_busy'][trace] = share * working
            factors['offload_sync_idle'][trace] = share * idle
            factors['offload_sync'][trace] = 'Non-Avail'
    return factors


def create_device_scaling_model(raw_data, trace_list, device_factors):
    """Kernel time model of Device Computation Scalability, the first figure
    of its section: {trace: {'kernel_s', 'expected_s', 'devices', 'dcs'}}.
    kernel_s is the useful time of all the GPUs (sum of K_g); expected_s the
    kernel time expected from the reference, K * DCS: the kernel time of the
    reference in strong scaling, scaled by the work in weak and workload
    scaling (DCS = expected / K). Empty with less than two executions with
    the factor."""
    result = OrderedDict()
    factor = (device_factors or {}).get('dev_comp_scale') or {}
    for trace in trace_list:
        kernel = _number(_raw(raw_data, 'useful_device', trace))
        dcs = factor.get(trace)
        if not kernel or not isinstance(dcs, (int, float)) \
                or isinstance(dcs, bool) or dcs <= 0.0:
            continue
        kernel_s = kernel / 1e6
        result[trace] = {
            'kernel_s': kernel_s,
            'expected_s': kernel_s * dcs / 100.0,
            'devices': _number(_raw(raw_data, 'count_devices', trace)),
            'dcs': dcs,
        }
    return result if len(result) > 1 else OrderedDict()


def create_host_time_model(raw_data, trace_list):
    """Host time model of each execution (POP Tools Metrics, Figure 3), for
    the Offloading Efficiency section: {trace: {'runtime_s', 'with_mpi',
    'units': [{'unit', 'useful_s', 'calls_s': {part: s} or None, 'mpi_s',
    'other_s'}]}}. Parts of the GPU calls: the groups of CUDA_CALL_GROUPS,
    with the synchronization split into 'sync_busy' and 'sync_idle' (the
    Device of the unit works or is idle) when the unit drives one GPU and
    that GPU has one Host unit. other_s: Host time neither useful, nor in
    GPU calls nor in MPI (the loss of Host Other Time Efficiency)."""
    result = OrderedDict()
    for trace in trace_list:
        units = (raw_data.get('host_units') or {}).get(trace) or []
        runtime = _number(_raw(raw_data, 'runtime', trace))
        if not units or not runtime:
            continue
        with_mpi = _number(_raw(raw_data, 'host_calls_mpi', trace)) is not None
        # GPUs of each Host unit (gpu_time: 'host_threads' of each GPU).
        gpus_of = defaultdict(list)
        gpus = _raw(raw_data, 'gpu_time', trace)
        for gpu in gpus if isinstance(gpus, list) else []:
            for host in gpu.get('host_threads') or []:
                gpus_of[str(host).replace('THREAD ', '', 1)].append(gpu)
        rows = []
        for unit in units:
            calls = unit.get('calls_us')
            parts = None
            if calls is not None:
                parts = OrderedDict(
                    (group, calls.get(group, 0.0) / 1.0e6)
                    for group in CUDA_CALL_GROUPS)
                own = gpus_of.get(unit['unit']) or []
                if (len(own) == 1 and len(own[0].get('host_threads') or []) == 1
                        and own[0].get('busy') and own[0].get('idle')):
                    busy = own[0]['busy'].get('sync', 0.0)
                    idle = own[0]['idle'].get('sync', 0.0)
                    if busy + idle > 0 and parts['sync'] > 0:
                        sync = parts.pop('sync')
                        parts['sync_busy'] = sync * busy / (busy + idle)
                        parts['sync_idle'] = sync * idle / (busy + idle)
            useful = unit['useful_us'] / 1.0e6
            mpi = (unit.get('mpi_us') or 0.0) / 1.0e6
            used = useful + mpi + (sum(parts.values()) if parts else 0.0)
            rows.append({
                'unit': unit['unit'], 'useful_s': useful, 'calls_s': parts,
                'mpi_s': mpi,
                'other_s': max(0.0, runtime / 1.0e6 - used)})
        result[trace] = {'runtime_s': runtime / 1.0e6, 'with_mpi': with_mpi,
                         'units': rows}
    return result


def create_host_call_breakdown(raw_data, trace_list):
    """CUDA call breakdown of the Host units, for the report and
    host_cuda_call_breakdown.csv: a list of {'call', 'group', 'traces':
    {trace: {'time_us', 'pct', 'count', 'mean_us', 'outside_mpi_pct',
    'count_per_host', 'time_per_host_s'}}}, the calls with the
    largest share of the Host time (largest over the traces) first. pct is
    in % of the Host time (H x T), as the Host Time Decomposition, and
    outside_mpi_pct in % of the Host time outside MPI (None for the MPI
    calls), as Offloading Efficiency; count and
    mean_us are None without the counts."""
    calls = OrderedDict()
    for trace in trace_list:
        by_name = (raw_data.get('host_calls_by_name') or {}).get(trace) or {}
        units = _number(_raw(raw_data, 'host_calls_units', trace))
        runtime = _number(_raw(raw_data, 'runtime', trace))
        if not by_name or not units or not runtime:
            continue
        host_time = units * runtime
        outside_mpi = host_time - (
            _number(_raw(raw_data, 'host_calls_mpi', trace)) or 0.0)
        for call, entry in by_name.items():
            count = entry.get('count')
            row = calls.setdefault(call, {
                'call': call, 'group': classify_cuda_call(call),
                'traces': {}})
            row['traces'][trace] = {
                'time_us': entry['time_us'],
                'pct': 100.0 * entry['time_us'] / host_time,
                'count': count,
                'mean_us': (entry['time_us'] / count) if count else None,
                'outside_mpi_pct': (
                    100.0 * entry['time_us'] / outside_mpi
                    if outside_mpi > 0 and row['group'] != 'mpi' else None),
                'count_per_host': (count / units if count is not None
                                   else None),
                # Accumulated time of the call per Host process (s): calls
                # per process x mean duration.
                'time_per_host_s': entry['time_us'] / units / 1.0e6,
            }
    return sorted(
        calls.values(),
        key=lambda row: -max(v['pct'] for v in row['traces'].values()))


CUDA_CALL_GROUP_LABELS = OrderedDict([
    ('launch', 'Launch'), ('sync', 'Sync'), ('memory', 'Memory'),
    ('graph', 'Graph'), ('other', 'Other calls'), ('mpi', 'MPI'),
])


def _device_comm_bases(factors, trace, devices, runtime, compute, busy):
    """Device communication outside compute kernels D = B - G (SIESTA
    requirements addendum, FR-05.1) and its bases: GPU time N x T, GPU busy
    time B = G + D and compute kernel time G. compute (G) and busy (B):
    per device, the time with a compute kernel / with a compute kernel or a
    communication operation, added over the devices (us; the values of
    Device Communication Efficiency). Not computed without device activity
    (G = 0: device activity not traced)."""
    if busy is None or not compute:
        return
    comm = max(0.0, busy - compute)
    factors['dev_transfer_time'][trace] = comm / 1.0e6
    factors['dev_transfer_kernel_pct'][trace] = 100.0 * comm / compute
    if busy > 0:
        factors['dev_transfer_busy_pct'][trace] = 100.0 * comm / busy
    if devices and runtime:
        factors['dev_gpu_busy'][trace] = 100.0 * busy / (devices * runtime)
        factors['dev_transfer_gpu_pct'][trace] = (
            100.0 * comm / (devices * runtime))
        factors['dev_execution_time'][trace] = runtime / 1.0e6
        factors['dev_compute_time_mean'][trace] = compute / devices / 1.0e6
        factors['dev_comm_time_mean'][trace] = comm / devices / 1.0e6


def create_gpu_usage_factors(raw_data, trace_list):
    """GPU usage of Extrae GPU traces: {metric key: {trace: value}}.

    useful_device and useful_memtransf_device are, added over the devices,
    the union of the kernel (Running) intervals of the streams of a device,
    without and with the memory transfers (us). The kernel table gives the
    kernel time added over the streams and the launches."""
    factors = OrderedDict(
        (key, {trace: 'Non-Avail' for trace in trace_list})
        for key in mod_gpu_usage_doc
    )
    for trace in trace_list:
        devices = _number(_raw(raw_data, 'count_devices', trace))
        runtime = _number(_raw(raw_data, 'runtime', trace))
        busy_kernel = _number(_raw(raw_data, 'useful_device', trace))
        busy = _number(_raw(raw_data, 'useful_memtransf_device', trace))
        _device_comm_bases(factors, trace, devices, runtime, busy_kernel,
                           busy)
        _gpu_idle_factors(factors, raw_data, trace, runtime)
        kernels = (raw_data.get('extrae_kernels') or {}).get(trace) or []
        if not kernels:
            continue
        stream_time = sum(entry['time_us'] for entry in kernels)
        launches = [entry.get('launches') for entry in kernels]
        if busy_kernel:
            factors['dev_kernel_concurrency'][trace] = (
                stream_time / busy_kernel)
        if all(count is not None for count in launches) and sum(launches):
            factors['dev_kernel_launches'][trace] = sum(launches)
            factors['dev_kernel_mean'][trace] = stream_time / sum(launches)
        _mpi_gpu_activity(factors, raw_data, trace, launches)
        bins = {key: _number(_raw(raw_data, 'kernel_time_bin_' + key, trace))
                for key in KERNEL_DURATION_BINS}
        if all(value is not None for value in bins.values()) \
                and sum(bins.values()) > 0:
            for key, value in bins.items():
                factors['dev_kernel_time_' + key][trace] = (
                    100.0 * value / sum(bins.values()))
        streams = _number(_raw(raw_data, 'kernel_streams_total', trace))
        processes = _number(_raw(raw_data, 'kernel_stream_processes', trace))
        if streams is not None and processes:
            factors['dev_streams_per_process'][trace] = streams / processes
        active = _number(_raw(raw_data, 'stream_active_time', trace))
        overlap = _number(_raw(raw_data, 'stream_concurrent_time', trace))
        if active and overlap is not None:
            factors['dev_stream_overlap'][trace] = 100.0 * overlap / active
            factors['dev_stream_max_concurrent'][trace] = _number(
                _raw(raw_data, 'stream_max_concurrent', trace))
        for direction in ('h2d', 'd2h', 'd2d'):
            count = _number(_raw(raw_data, 'transfer_{}_count'.format(
                direction), trace))
            volume = _number(_raw(raw_data, 'transfer_{}_bytes'.format(
                direction), trace))
            if count is None:
                continue
            factors['dev_{}_transfers'.format(direction)][trace] = count
            if volume is None:
                continue
            factors['dev_{}_volume'.format(direction)][trace] = volume / 1.0e6
            if count:
                factors['dev_{}_mean_size'.format(direction)][trace] = (
                    volume / count)
        _gpu_distribution_factors(factors, raw_data, trace)
    return factors


def _gpu_idle_factors(factors, raw_data, trace, runtime):
    """Computation, idle time and idle time by Host activity, in % of the
    time of the GPUs (raw data gpu_time, gpuidle.gpu_time_split). With the
    communication outside compute kernels they add up to 100%. The MPI part
    only when the Host makes MPI calls."""
    gpus = _raw(raw_data, 'gpu_time', trace) or []
    if not isinstance(gpus, list) or not gpus or not runtime:
        return
    total = len(gpus) * runtime
    factors['dev_compute_gpu_pct'][trace] = (
        100.0 * sum(gpu['compute_us'] for gpu in gpus) / total)
    factors['dev_idle_pct'][trace] = (
        100.0 * sum(gpu['idle_us'] for gpu in gpus) / total)
    factors['dev_idle_time'][trace] = (
        sum(gpu['idle_us'] for gpu in gpus) / len(gpus) / 1.0e6)
    if len(gpus) > 1:
        # 100% - minimum = Device Orchestration Efficiency.
        idle = [gpu['idle_us'] for gpu in gpus]
        factors['dev_idle_min'][trace] = 100.0 * min(idle) / runtime
        factors['dev_idle_max'][trace] = 100.0 * max(idle) / runtime
    if any(gpu['idle'] is None for gpu in gpus):
        return
    with_mpi = _number(_raw(raw_data, 'host_calls_mpi', trace)) is not None
    for group in gpus[0]['idle']:
        if group == 'mpi' and not with_mpi:
            continue
        factors['dev_idle_' + group][trace] = (
            100.0 * sum(gpu['idle'][group] for gpu in gpus) / total)


def create_gpu_time(raw_data, trace_list):
    """Computation and communication outside compute kernels of each GPU,
    for the Device Communication Efficiency section, and the idle time by
    Host activity, for the Device Orchestration Efficiency section: {trace:
    [{'device', 'compute_s', 'comm_s', 'idle_s', 'idle_pct', 'idle_split':
    {group: % of the runtime} or None, 'busy_split': the same while the GPU
    works, 'runtime_s', 'comm_split'}]}; idle_pct in % of the runtime. The
    MPI part only when the Host makes MPI calls. comm_split: comm_s split by
    the parts of COMM_SPLIT_PARTS ({part: s}, raw data device_comm_split),
    adjusted to add up to comm_s (the time not covered by the operations
    found in 'other'); None without the split."""

    def comm_split(split, comm_us):
        if not split or comm_us <= 0.0:
            return None
        total = sum(split.values())
        # Both are the communication outside compute kernels; the intervals
        # of the two can differ by rounding (or operations not found).
        scale = min(1.0, comm_us / total) if total > 0.0 else 0.0
        result = OrderedDict((part, scale * split[part] / 1.0e6)
                             for part in COMM_SPLIT_PARTS if split.get(part))
        rest = (comm_us - scale * total) / 1.0e6
        # More than 0.1% of D: kept as its own part.
        if rest > 1.0e-3 * comm_us / 1.0e6:
            result['other'] = result.get('other', 0.0) + rest
        elif result:
            last = next(reversed(result))
            result[last] += max(0.0, rest)
        return result

    def percentages(split, runtime, with_mpi):
        if not runtime or split is None:
            return None
        return OrderedDict((group, 100.0 * value / runtime)
                           for group, value in split.items()
                           if group != 'mpi' or with_mpi)
    result = OrderedDict()
    for trace in trace_list:
        gpus = _raw(raw_data, 'gpu_time', trace) or []
        if not isinstance(gpus, list) or not gpus:
            continue
        runtime = _number(_raw(raw_data, 'runtime', trace))
        with_mpi = _number(
            _raw(raw_data, 'host_calls_mpi', trace)) is not None
        splits = (raw_data.get('device_comm_split') or {}).get(trace) or {}
        result[trace] = [{
            'device': gpu['device'],
            'compute_s': gpu['compute_us'] / 1.0e6,
            'comm_s': gpu['comm_us'] / 1.0e6,
            'idle_s': gpu['idle_us'] / 1.0e6,
            # Part of the idle time with the GPU not created (Extrae).
            'not_created_s': (gpu['not_created_us'] / 1.0e6
                              if gpu.get('not_created_us') is not None
                              else None),
            'idle_pct': (100.0 * gpu['idle_us'] / runtime
                         if runtime else None),
            'idle_split': percentages(gpu.get('idle'), runtime, with_mpi),
            'busy_split': percentages(gpu.get('busy'), runtime, with_mpi),
            'runtime_s': runtime / 1.0e6 if runtime else None,
            'comm_split': comm_split(splits.get(gpu['device']),
                                     gpu['comm_us']),
        } for gpu in gpus]
    return result


def _gpu_distribution_factors(factors, raw_data, trace):
    """Summary of the work of each GPU (raw data extrae_gpus): processes
    per GPU, kernel-active time per GPU (mean, maximum, mean / maximum =
    Device Load Balance), launches per GPU (mean / maximum) and the spread
    of the mean kernel duration over the GPUs (longest / shortest)."""
    gpus = [gpu for gpu in (_raw(raw_data, 'extrae_gpus', trace) or [])
            if isinstance(gpu, dict)]
    if not gpus:
        return
    count = float(len(gpus))
    factors['dev_processes_per_gpu'][trace] = sum(
        gpu['processes'] for gpu in gpus) / count
    active = [gpu['active_us'] for gpu in gpus]
    factors['dev_gpu_active_mean'][trace] = sum(active) / count / 1.0e6
    factors['dev_gpu_active_max'][trace] = max(active) / 1.0e6
    if max(active) > 0:
        factors['dev_gpu_active_balance'][trace] = (
            100.0 * sum(active) / count / max(active))
    launches = [gpu['launches'] for gpu in gpus]
    if all(value is not None for value in launches) and max(launches) > 0:
        factors['dev_gpu_launch_balance'][trace] = (
            100.0 * sum(launches) / count / max(launches))
        means = [gpu['kernel_time_us'] / gpu['launches'] for gpu in gpus
                 if gpu['launches']]
        if means and min(means) > 0:
            factors['dev_gpu_kernel_mean_spread'][trace] = (
                max(means) / min(means))
        # Busiest GPU (largest kernel-active time) against the GPUs: kernel
        # time ratio = launches ratio x mean duration ratio.
        busiest = max(gpus, key=lambda gpu: gpu['active_us'])
        total_time = sum(gpu['kernel_time_us'] for gpu in gpus)
        if count > 1 and busiest['launches'] and total_time > 0:
            mean_launches = sum(launches) / count
            mean_duration = total_time / sum(launches)
            factors['dev_busiest_launches_diff'][trace] = (
                100.0 * (busiest['launches'] / mean_launches - 1.0))
            factors['dev_busiest_duration_diff'][trace] = (
                100.0 * (busiest['kernel_time_us'] / busiest['launches']
                         / mean_duration - 1.0))


# Kernels of the Device Load Balance plot; the others are added in one row.
GPU_IMBALANCE_ROWS = 10


def create_gpu_imbalance(raw_data, trace_list, kernel_config):
    """Kernels that make the busiest GPU (largest kernel-active time, the
    maximum of the Device Load Balance) different from the mean of the GPUs,
    for the report and gpu_imbalance_kernels.csv.

    Returns {'busiest': {trace: device}, 'kernels': [{'kernel', 'display',
    'traces': {trace: {'busiest_us', 'mean_us', 'diff_us'}}}]}, the largest
    difference (in absolute value, over the executions) first; diff_us > 0:
    the busiest GPU spends more time in the kernel. Kernel times are added
    over the streams of the GPU. Only executions with two or more GPUs; {}
    without them. kernel_config: create_kernel_launch_config (names)."""
    display = {row['kernel']: row['display'] for row in kernel_config or []}
    busiest_gpus = OrderedDict()
    kernels = OrderedDict()
    for trace in trace_list:
        gpus = [gpu for gpu in (_raw(raw_data, 'extrae_gpus', trace) or [])
                if isinstance(gpu, dict)]
        if len(gpus) < 2 or not any(gpu.get('kernels') for gpu in gpus):
            continue
        busiest = max(gpus, key=lambda gpu: gpu['active_us'])
        busiest_gpus[trace] = busiest['device']
        names = OrderedDict((name, None) for gpu in gpus
                            for name in gpu.get('kernels') or {})
        for name in names:
            most = (busiest.get('kernels') or {}).get(name, 0.0)
            mean = sum((gpu.get('kernels') or {}).get(name, 0.0)
                       for gpu in gpus) / float(len(gpus))
            row = kernels.setdefault(name, {
                'kernel': name, 'display': display.get(name, name),
                'traces': {}})
            row['traces'][trace] = {'busiest_us': most, 'mean_us': mean,
                                    'diff_us': most - mean}
    if not busiest_gpus:
        return {}
    return {'busiest': busiest_gpus, 'kernels': sorted(
        kernels.values(), key=lambda row: -max(
            abs(entry['diff_us']) for entry in row['traces'].values()))}


def print_gpu_imbalance_csv(imbalance, trace_list, trace_labels):
    """Write gpu_imbalance_kernels.csv: per execution and kernel, the kernel
    time of the busiest GPU, the mean of the GPUs and the difference."""
    if not imbalance:
        return
    file_path = os.path.join(os.getcwd(), 'gpu_imbalance_kernels.csv')
    with open(file_path, 'w') as output:
        output.write('Execution,Busiest GPU,Kernel,'
                     'Kernel Time on the Busiest GPU (ms),'
                     'Mean Kernel Time per GPU (ms),Difference (ms)\n')
        for trace, label in zip(trace_list, trace_labels):
            for row in imbalance['kernels']:
                entry = row['traces'].get(trace)
                if entry is None:
                    continue
                output.write('"{}","{}","{}",{:.6f},{:.6f},{:.6f}\n'.format(
                    label, imbalance['busiest'][trace],
                    row['kernel'].replace('"', '""'),
                    entry['busiest_us'] / 1.0e3, entry['mean_us'] / 1.0e3,
                    entry['diff_us'] / 1.0e3))
    print('======== Output File: GPU Imbalance by Kernel ========')
    print('GPU imbalance by kernel written to {}'.format(file_path))


def create_gpu_distribution(raw_data, trace_list):
    """Work of each GPU of the Extrae GPU traces, for the report and
    gpu_distribution.csv: {trace: [{'device', 'processes', 'active_s',
    'active_pct_max', 'kernel_time_s', 'launches', 'mean_us'}]} in the
    order of the GPUs; active_pct_max is the kernel-active time in % of the
    GPU with the most."""
    result = OrderedDict()
    for trace in trace_list:
        gpus = [gpu for gpu in (_raw(raw_data, 'extrae_gpus', trace) or [])
                if isinstance(gpu, dict)]
        if not gpus:
            continue
        most = max(gpu['active_us'] for gpu in gpus)
        times = _raw(raw_data, 'gpu_time', trace)
        times = ({entry['device']: entry for entry in times}
                 if isinstance(times, list) else {})
        result[trace] = [{
            'device': gpu['device'],
            'processes': gpu['processes'],
            'active_s': gpu['active_us'] / 1.0e6,
            'active_pct_max': (100.0 * gpu['active_us'] / most
                               if most > 0 else None),
            'kernel_time_s': gpu['kernel_time_us'] / 1.0e6,
            'launches': gpu['launches'],
            'mean_us': (gpu['kernel_time_us'] / gpu['launches']
                        if gpu['launches'] else None),
            'comm_s': (times[gpu['device']]['comm_us'] / 1.0e6
                       if gpu['device'] in times else None),
            'idle_s': (times[gpu['device']]['idle_us'] / 1.0e6
                       if gpu['device'] in times else None),
            'idle_by_host_s': {
                group: value / 1.0e6 for group, value in
                ((times.get(gpu['device']) or {}).get('idle') or {}).items()},
        } for gpu in gpus]
    return result


# Columns of gpu_distribution.csv with the idle time by Host activity.
GPU_IDLE_COLUMNS = [
    ('outside', 'Idle with the Host Outside MPI and GPU Calls (s)'),
    ('mpi', 'Idle with the Host in MPI Calls (s)'),
    ('launch', 'Idle with the Host in Kernel Launch Calls (s)'),
    ('sync', 'Idle with the Host in Synchronization Calls (s)'),
    ('memory', 'Idle with the Host in Memory Calls (s)'),
    ('graph', 'Idle with the Host in Graph Management Calls (s)'),
    ('other', 'Idle with the Host in Other GPU Calls (s)'),
]


def print_gpu_distribution_csv(rows, trace_list, trace_labels):
    """Write gpu_distribution.csv: one row per GPU of each execution."""
    if not rows:
        return
    file_path = os.path.join(os.getcwd(), 'gpu_distribution.csv')
    with open(file_path, 'w') as output:
        output.write('Execution,GPU,Processes,Kernel-Active Time (s),'
                     'Kernel-Active Time (% of the busiest GPU),'
                     'Kernel Time added over the streams (s),'
                     'Kernel Launches,Mean Kernel Duration (us),'
                     'Communication Outside Compute Kernels (s),'
                     'Idle Time (s),'
                     + ','.join(name for _group, name in GPU_IDLE_COLUMNS)
                     + '\n')
        for trace, label in zip(trace_list, trace_labels):
            for gpu in rows.get(trace, []):
                split = gpu.get('idle_by_host_s') or {}
                output.write('"{}","{}",{},{:.6f},{},{:.6f},{},{},{},{},{}\n'.format(
                    label, gpu['device'], gpu['processes'], gpu['active_s'],
                    '' if gpu['active_pct_max'] is None
                    else '{:.2f}'.format(gpu['active_pct_max']),
                    gpu['kernel_time_s'],
                    '' if gpu['launches'] is None
                    else '{:.0f}'.format(gpu['launches']),
                    '' if gpu['mean_us'] is None
                    else '{:.3f}'.format(gpu['mean_us']),
                    *('' if gpu.get(key) is None else '{:.6f}'.format(gpu[key])
                      for key in ('comm_s', 'idle_s')),
                    ','.join('{:.6f}'.format(split[group])
                             if group in split else ''
                             for group, _name in GPU_IDLE_COLUMNS)))
    print('======== Output File: GPU Distribution ========')
    print('GPU distribution written to {}'.format(file_path))


def _mpi_gpu_activity(factors, raw_data, trace, launches):
    """GPU activity during the Host MPI calls (Extrae MPI + GPU traces),
    from the time of the processes in each combination of Host in MPI and
    kernel running on their streams (mpi_gpu_*), the MPI calls and the
    kernel launches."""
    idle_mpi = _number(_raw(raw_data, 'mpi_gpu_idle', trace))
    busy_mpi = _number(_raw(raw_data, 'mpi_gpu_busy', trace))
    idle_other = _number(_raw(raw_data, 'nompi_gpu_idle', trace))
    if idle_mpi is not None and busy_mpi is not None \
            and idle_mpi + busy_mpi > 0:
        factors['dev_no_kernel_in_mpi'][trace] = (
            100.0 * idle_mpi / (idle_mpi + busy_mpi))
    if idle_mpi is not None and idle_other is not None \
            and idle_mpi + idle_other > 0:
        factors['dev_mpi_in_no_kernel'][trace] = (
            100.0 * idle_mpi / (idle_mpi + idle_other))
    calls = _number(_raw(raw_data, 'host_calls_mpi_count', trace))
    if not calls:
        return
    if all(count is not None for count in launches) and launches:
        factors['dev_launches_per_mpi'][trace] = sum(launches) / calls
    units = _number(_raw(raw_data, 'host_calls_units', trace))
    runtime = _number(_raw(raw_data, 'runtime', trace))
    mpi = _number(_raw(raw_data, 'host_calls_mpi', trace))
    if units and runtime and mpi is not None:
        factors['host_time_between_mpi'][trace] = max(
            0.0, units * runtime - mpi) / calls


def create_kernel_launch_config(raw_data, trace_list):
    """Kernel launch configuration of Extrae GPU traces, for the report and
    kernel_launch_config.csv: a list of {'kernel', 'short', 'traces':
    {trace: {'pct', 'launches', 'mean_us', 'min_us', 'max_us', 'grid_min',
    'grid_max', 'block_min', 'block_max'}}}, the kernels with the largest
    share of the kernel time first. pct is in % of the kernel time of the
    execution; min_us and max_us are the shortest and longest execution."""
    kernels = OrderedDict()
    for trace in trace_list:
        entries = (raw_data.get('extrae_kernels') or {}).get(trace) or []
        total = sum(entry['time_us'] for entry in entries)
        if not total:
            continue
        for entry in entries:
            row = kernels.setdefault(entry['name'], {
                'kernel': entry['name'], 'short': entry['short'],
                'traces': {}})
            launches = entry.get('launches')
            row['traces'][trace] = {
                'pct': 100.0 * entry['time_us'] / total,
                'time_us': entry['time_us'],
                'launches': launches,
                'mean_us': (entry['time_us'] / launches
                            if launches else None),
                'min_us': entry.get('duration_min'),
                'max_us': entry.get('duration_max'),
                'grid_min': entry.get('grid_min'),
                'grid_max': entry.get('grid_max'),
                'block_min': entry.get('block_min'),
                'block_max': entry.get('block_max'),
            }
    rows = sorted(
        kernels.values(),
        key=lambda row: -max(v['pct'] for v in row['traces'].values()))
    # Different kernels can have the same short name (one per lambda of a
    # C++ template): number the repeats in the order of the table.
    seen = {}
    repeated = {row['short'] for row in rows
                if sum(r['short'] == row['short'] for r in rows) > 1}
    for row in rows:
        if row['short'] in repeated:
            seen[row['short']] = seen.get(row['short'], 0) + 1
            row['display'] = '{} #{}'.format(row['short'], seen[row['short']])
        else:
            row['display'] = row['short']
    return rows


def _size_text(low, high):
    if low is None or high is None:
        return 'Non-Avail'
    if low == high:
        return '{0:.0f}'.format(low)
    return '{0:.0f}-{1:.0f}'.format(low, high)


# Share of the added kernel time is only given when the kernel time changes
# by at least this fraction of the reference (otherwise the shares of a tiny
# change are large and meaningless).
KERNEL_SCALING_MIN_CHANGE = 0.01


def create_kernel_scaling(kernels, trace_list):
    """Per-kernel scaling of Extrae GPU traces (two or more executions),
    for the report and kernel_scaling.csv, from the kernel launch
    configuration (create_kernel_launch_config): a list of {'kernel',
    'display', 'ref_pct', 'traces': {trace: {'time_ratio', 'launches_ratio',
    'mean_ratio', 'added_share', 'status'}}} for the traces after the
    reference (the first one).

    The ratios are value / value of the reference (None when the kernel or
    the value is missing in one of them; status 'new' or 'absent' then).
    added_share is the % of the change of the kernel time (sum of the kernel
    times of the streams, T - T_ref) that comes from the kernel:
    100 x (t - t_ref) / (T - T_ref); None when the kernel time changes by
    less than KERNEL_SCALING_MIN_CHANGE of the reference. The kernels with
    the largest share of the added kernel time come first."""
    if len(trace_list) < 2 or not kernels:
        return []
    reference = trace_list[0]
    totals = {trace: sum(row['traces'][trace]['time_us'] for row in kernels
                         if trace in row['traces'])
              for trace in trace_list}
    if not totals[reference]:
        return []

    def ratio(value, value_ref):
        if value is None or not value_ref:
            return None
        return value / value_ref

    rows = []
    for row in kernels:
        entry_ref = row['traces'].get(reference)
        out = {'kernel': row['kernel'], 'display': row['display'],
               'ref_pct': entry_ref['pct'] if entry_ref else 0.0,
               'traces': OrderedDict()}
        for trace in trace_list[1:]:
            if not totals[trace]:
                continue
            entry = row['traces'].get(trace)
            time = entry['time_us'] if entry else 0.0
            time_ref = entry_ref['time_us'] if entry_ref else 0.0
            change = totals[trace] - totals[reference]
            status = ('new' if entry_ref is None
                      else 'absent' if entry is None else '')
            out['traces'][trace] = {
                'time_ratio': ratio(time, time_ref) if not status else None,
                'launches_ratio': (ratio(entry.get('launches'),
                                         entry_ref.get('launches'))
                                   if not status else None),
                'mean_ratio': (ratio(entry.get('mean_us'),
                                     entry_ref.get('mean_us'))
                               if not status else None),
                'added_share': (100.0 * (time - time_ref) / change
                                if abs(change) >= KERNEL_SCALING_MIN_CHANGE
                                * totals[reference] else None),
                'status': status,
            }
        rows.append(out)

    def weight(row):
        shares = [abs(v['added_share']) for v in row['traces'].values()
                  if v['added_share'] is not None]
        return (-(max(shares) if shares else 0.0), -row['ref_pct'])
    return sorted(rows, key=weight)


def print_kernel_scaling_csv(rows, trace_list, trace_labels, group=''):
    """Write kernel_scaling.csv: one row per kernel, with its % of the
    kernel time of the reference and, per execution after the reference,
    the time, launches and mean duration ratios and the % of the added
    kernel time. group: name of the group of traces of a comparison, with its
    own reference and its own file (kernel_scaling_<group>.csv)."""
    if not rows:
        return
    file_path = os.path.join(os.getcwd(), 'kernel_scaling{}.csv'.format(
        '_' + group.replace('+', '_') if group else ''))
    header = ['"Kernel"', '"Full name"',
              '"{} % Kernel time"'.format(trace_labels[0])]
    for label in trace_labels[1:]:
        header += ['"{} Time ratio"'.format(label),
                   '"{} Launches ratio"'.format(label),
                   '"{} Mean duration ratio"'.format(label),
                   '"{} % of added kernel time"'.format(label)]

    def text(value, status=''):
        if value is None:
            return status or 'Non-Avail'
        return '{0:.6f}'.format(value)
    with open(file_path, 'w') as output:
        output.write(','.join(header) + '\n')
        for row in rows:
            line = ['"{}"'.format(row['display'].replace('"', "'")),
                    '"{}"'.format(row['kernel'].replace('"', "'")),
                    '{0:.6f}'.format(row['ref_pct'])]
            for trace in trace_list[1:]:
                entry = row['traces'].get(trace)
                if entry is None:
                    line += ['Non-Avail'] * 4
                    continue
                line += [text(entry['time_ratio'], entry['status']),
                         text(entry['launches_ratio'], entry['status']),
                         text(entry['mean_ratio'], entry['status']),
                         text(entry['added_share'])]
            output.write(','.join(line) + '\n')
    print('======== Output File: Kernel Scaling ========')
    print('Kernel Scaling written to {}'.format(file_path))
    print('')


def print_kernel_launch_config_csv(kernels, trace_list, trace_labels):
    """Write kernel_launch_config.csv: one row per kernel, with, per trace,
    the % of the kernel time, launches, mean, minimum and maximum duration
    (us), grid (blocks per grid) and block (threads per block); a range when
    it changes."""
    if not kernels:
        return
    file_path = os.path.join(os.getcwd(), 'kernel_launch_config.csv')
    header = ['"Kernel"', '"Full name"']
    for label in trace_labels:
        header += ['"{} % Kernel time"'.format(label),
                   '"{} Launches"'.format(label),
                   '"{} Mean duration (us)"'.format(label),
                   '"{} Min duration (us)"'.format(label),
                   '"{} Max duration (us)"'.format(label),
                   '"{} Grid (blocks)"'.format(label),
                   '"{} Block (threads)"'.format(label)]
    with open(file_path, 'w') as output:
        output.write(','.join(header) + '\n')
        for row in kernels:
            line = ['"{}"'.format(row['display'].replace('"', "'")),
                    '"{}"'.format(row['kernel'].replace('"', "'"))]
            for trace in trace_list:
                entry = row['traces'].get(trace)
                if entry is None:
                    line += ['0.000000', '0', '', '', '', '', '']
                    continue
                line.append('{0:.6f}'.format(entry['pct']))
                line.append('{0:.0f}'.format(entry['launches'])
                            if entry['launches'] is not None else 'Non-Avail')
                for key in ('mean_us', 'min_us', 'max_us'):
                    line.append('{0:.3f}'.format(entry[key])
                                if entry.get(key) is not None
                                else 'Non-Avail')
                line.append(_size_text(entry['grid_min'], entry['grid_max']))
                line.append(_size_text(entry['block_min'],
                                       entry['block_max']))
            output.write(','.join(line) + '\n')
    print('======== Output File: Kernel Launch Configuration ========')
    print('Kernel Launch Configuration written to {}'.format(file_path))
    print('')


def print_call_breakdown_csv(breakdown, trace_list, trace_labels):
    """Write host_cuda_call_breakdown.csv: one row per CUDA call, with its
    group and, per trace, the % of the Host time, the number of calls and
    the mean duration (us)."""
    if not breakdown:
        return
    file_path = os.path.join(os.getcwd(), 'host_cuda_call_breakdown.csv')
    header = ['"Call"', '"Group"']
    for label in trace_labels:
        header += ['"{} % Host time"'.format(label),
                   '"{} Calls"'.format(label),
                   '"{} Mean duration (us)"'.format(label)]
    with open(file_path, 'w') as output:
        output.write(','.join(header) + '\n')
        for row in breakdown:
            line = ['"{}"'.format(row['call']),
                    '"{}"'.format(CUDA_CALL_GROUP_LABELS[row['group']])]
            for trace in trace_list:
                entry = row['traces'].get(trace)
                if entry is None:
                    line += ['0.000000', '0', '']
                    continue
                line.append('{0:.6f}'.format(entry['pct']))
                line.append('{0:.0f}'.format(entry['count'])
                            if entry['count'] is not None else 'Non-Avail')
                line.append('{0:.3f}'.format(entry['mean_us'])
                            if entry['mean_us'] is not None else 'Non-Avail')
            output.write(','.join(line) + '\n')
    print('======== Output File: CUDA Call Breakdown ========')
    print('CUDA Call Breakdown written to {}'.format(file_path))
    print('')


# Device communication breakdown (nsys2prv): the operations that make the
# Device communication time, by name. Types in the order of the table.
DEVICE_COMM_TYPES = OrderedDict([
    ('nccl', 'NCCL'),
    ('memory', 'Memory'),
    ('comm_kernel', 'Kernel (--comm-kernels)'),
])


# Size ranges of the copies (bytes, upper limit excluded; None: no limit),
# for the plot Copies by size: factors of 16.
COMM_SIZE_RANGES = OrderedDict([
    (256, 'below 256 B'),
    (4096, '256 B to 4 KB'),
    (65536, '4 KB to 64 KB'),
    (1 << 20, '64 KB to 1 MB'),
    (16 << 20, '1 MB to 16 MB'),
    (None, '16 MB or more'),
])
# Logarithmic histograms of the durations and sizes: bins per power of 2
# (each bin about 9% wide). The median is read from them.
HISTOGRAM_BINS_PER_OCTAVE = 8
# Directions of the copies (Extrae: from the communication of the copy).
COPY_DIRECTIONS = OrderedDict([('h2d', 'Host-to-Device'),
                               ('d2h', 'Device-to-Host'),
                               ('d2d', 'Device-to-Device')])


def _histogram_bin(value):
    """Bin of a positive value in the logarithmic histograms."""
    return int(math.floor(HISTOGRAM_BINS_PER_OCTAVE
                          * math.log(max(value, 1e-9), 2)))


def histogram_add(histogram, value):
    """Count value in histogram ({bin: count})."""
    key = _histogram_bin(value)
    histogram[key] = histogram.get(key, 0) + 1


def histogram_median(histogram, low=None, high=None):
    """Median of the values of a histogram ([[bin, count]] or {bin: count}):
    the centre of the bin of the median value, within [low, high] (the
    minimum and maximum of the values, when known); None when it is
    empty."""
    pairs = sorted((int(key), count) for key, count in (
        histogram.items() if isinstance(histogram, dict) else histogram))
    total = sum(count for _key, count in pairs)
    if not total:
        return None
    seen = 0
    for key, count in pairs:
        seen += count
        if 2 * seen >= total:
            value = 2.0 ** ((key + 0.5) / HISTOGRAM_BINS_PER_OCTAVE)
            if low is not None:
                value = max(value, low)
            if high is not None:
                value = min(value, high)
            return value
    return None


def size_range_index(size):
    """Index in COMM_SIZE_RANGES of a size in bytes."""
    for index, limit in enumerate(COMM_SIZE_RANGES):
        if limit is None or size < limit:
            return index
    return len(COMM_SIZE_RANGES) - 1


def _copy_size(sizes, thread_obj, start, end):
    """(size, direction) of the copy of a stream that runs from start to end
    (us): the one of sizes ({thread_obj: ([time us], [(size, direction)])},
    times sorted) in [start, end], with the two decimals of a us of the
    timelines. None without it."""
    times, values = sizes.get(thread_obj, ((), ()))
    index = bisect.bisect_right(times, end + 0.02) - 1
    if index >= 0 and times[index] >= start - 0.02:
        return values[index]
    return None


# Parts of the Device communication time outside compute kernels (D) of
# each GPU, in the order in which they take the time they share: the time of
# a part is what it adds to the previous ones (device_comm_split).
COMM_SPLIT_PARTS = OrderedDict([
    ('nccl', 'NCCL'),
    ('comm_kernel', 'communication kernels'),
    ('d2d', 'copies Device-to-Device'),
    ('h2d', 'copies Host-to-Device'),
    ('d2h', 'copies Device-to-Host'),
    ('memset', 'memset'),
    ('memory', 'other memory operations'),
    # D not covered by the operations found (create_gpu_time).
    ('other', 'other communication'),
])
# Words of the name of a memory operation that give its part, when the
# trace does not give the direction of the copy.
_COMM_NAME_PARTS = (
    ('memset', ('memset',)),
    ('d2d', ('dtod', 'device-to-device', 'ptop', 'peer', 'd2d')),
    ('h2d', ('htod', 'host-to-device', 'h2d')),
    ('d2h', ('dtoh', 'device-to-host', 'd2h')),
)


def comm_split_part(kind, name, direction=None):
    """Part of COMM_SPLIT_PARTS of a Device communication operation: its
    type for NCCL and --comm-kernels kernels; for memory operations the
    direction of the copy ('h2d', 'd2h', 'd2d', 'memset') or, without it,
    the words of its name; 'memory' for the others."""
    if kind != 'memory':
        return kind
    if direction in COMM_SPLIT_PARTS:
        return direction
    text = str(name).lower()
    for part, words in _COMM_NAME_PARTS:
        if any(word in text for word in words):
            return part
    return 'memory'


def device_comm_split(intervals_by_device, useful_by_device):
    """Device communication time outside compute kernels of each GPU, split
    by the parts of COMM_SPLIT_PARTS: {device: {part: us}}, only the parts
    with time. intervals_by_device: {device: {part: [(start, end)]}} in us
    (device_comm_by_name, part_intervals); useful_by_device: {device:
    [(start, end)]}, the compute kernels. The parts add up to the time of
    the union of the operations outside compute kernels: time shared by
    several parts goes to the first one of COMM_SPLIT_PARTS."""
    from rawdata import merge_intervals, subtract_intervals, sum_intervals
    result = OrderedDict()
    for device, parts in intervals_by_device.items():
        useful = (useful_by_device or {}).get(device, [])
        covered = []
        previous = 0.0
        split = OrderedDict()
        for part in COMM_SPLIT_PARTS:
            if not parts.get(part):
                continue
            covered = merge_intervals(list(covered) + list(parts[part]))
            outside = sum_intervals(subtract_intervals(covered, useful))
            if outside - previous > 0.0:
                split[part] = outside - previous
            previous = outside
        result[device] = split
    return result


def device_comm_by_name(stream_to_device, nccl_rows=(), nccl_names=None,
                        memcpy_rows=(), memory_names=None,
                        comm_kernel_rows=(), comm_kernel_names=None,
                        useful_by_device=None, memcpy_sizes=None,
                        part_intervals=None):
    """Device communication operations of one trace, by name: {name:
    {'type', 'time_us', 'count', 'outside_us', 'overlap_us', 'min_us',
    'max_us', 'time_histogram'}}, added over the GPU streams. The memory
    operations with a size also have {'sized', 'bytes', 'size_min',
    'size_max', 'size_histogram', 'ranges'}: the operations with a size,
    their bytes, and per range of COMM_SIZE_RANGES [operations, time us,
    bytes]. Histograms: [[bin, count]] (histogram_median).

    memcpy_sizes: {thread_obj: ([time us], [(size, direction)])}, the copies
    of each stream with their time on the stream, sorted (scan_transfers of
    Extrae and nsys2prv traces). A memory operation takes the size of the
    copy of its stream that falls in it. With a direction (Extrae, where
    the operation is the call, e.g. cudaMemcpy), the name of the operation
    gets it, e.g. 'cudaMemcpy (Host-to-Device)'.

    *_rows: (thread_obj, start, end, value) in us, one row per operation
    (timelines of nccl_values_streams.cfg, memcpy_streams.cfg and
    kernel_values_streams.cfg). *_names: {value: name} from the .pcf; only
    the values in memory_names / comm_kernel_names are taken (the memory
    operations and the --comm-kernels kernels). An NCCL value without a
    label is named 'NCCL kernel <value>'. Rows of threads that are not GPU
    streams are left out. time_us is the duration of the operations.

    useful_by_device: {device: [(start, end)]} in us, the useful computation
    of each GPU. With it, the time of each operation on each GPU (streams
    merged) is split into outside_us, the part outside compute kernels that
    Device Communication Efficiency loses, and overlap_us, the part at the
    same time as compute kernels. Operations that overlap each other count
    in each of them.

    part_intervals: a dict that gets the intervals of the operations of each
    GPU by part of COMM_SPLIT_PARTS ({device: {part: [(start, end)]}}), for
    device_comm_split; several calls can add to the same dict.
    """
    from rawdata import merge_intervals, subtract_intervals, sum_intervals

    result = OrderedDict()
    intervals = {}

    def add(rows, kind, names, only_named):
        for thread_obj, start, end, value in rows:
            if thread_obj not in stream_to_device or value <= 0.0:
                continue
            name = (names or {}).get(int(value))
            if name is None:
                if only_named:
                    continue
                name = 'NCCL kernel {:g}'.format(value)
            copy = (_copy_size(memcpy_sizes, thread_obj, start, end)
                    if kind == 'memory' and memcpy_sizes else None)
            if copy is not None and copy[1] in COPY_DIRECTIONS:
                name = '{} ({})'.format(name, COPY_DIRECTIONS[copy[1]])
            duration = max(end - start, 0.0)
            entry = result.setdefault(
                name, {'type': kind, 'time_us': 0.0, 'count': 0,
                       'min_us': duration, 'max_us': duration,
                       'time_histogram': {}})
            entry['time_us'] += duration
            entry['count'] += 1
            entry['min_us'] = min(entry['min_us'], duration)
            entry['max_us'] = max(entry['max_us'], duration)
            histogram_add(entry['time_histogram'], duration)
            if copy is not None:
                size = float(copy[0])
                if 'sized' not in entry:
                    entry.update(sized=0, bytes=0.0, size_min=size,
                                 size_max=size, size_histogram={},
                                 ranges=[[0, 0.0, 0.0]
                                         for _limit in COMM_SIZE_RANGES])
                entry['sized'] += 1
                entry['bytes'] += size
                entry['size_min'] = min(entry['size_min'], size)
                entry['size_max'] = max(entry['size_max'], size)
                histogram_add(entry['size_histogram'], size)
                part = entry['ranges'][size_range_index(size)]
                part[0] += 1
                part[1] += duration
                part[2] += size
            if end > start:
                intervals.setdefault(name, {}).setdefault(
                    stream_to_device[thread_obj], []).append((start, end))
                if part_intervals is not None:
                    part = comm_split_part(
                        kind, name, copy[1] if copy is not None else None)
                    part_intervals.setdefault(
                        stream_to_device[thread_obj], {}).setdefault(
                            part, []).append((start, end))

    add(nccl_rows, 'nccl', nccl_names, only_named=False)
    add(memcpy_rows, 'memory', memory_names, only_named=True)
    add(comm_kernel_rows, 'comm_kernel', comm_kernel_names, only_named=True)
    for name, entry in result.items():
        entry['outside_us'] = entry['overlap_us'] = 0.0
        for device, rows in intervals.get(name, {}).items():
            merged = merge_intervals(rows)
            outside = sum_intervals(subtract_intervals(
                merged, (useful_by_device or {}).get(device, [])))
            entry['outside_us'] += outside
            entry['overlap_us'] += sum_intervals(merged) - outside
        # Lists, as they are written in the raw data (JSON).
        for key in ('time_histogram', 'size_histogram'):
            if key in entry:
                entry[key] = sorted([bin_, count] for bin_, count
                                    in entry[key].items())
    return result


def _ratio_to_first(entry, first, key):
    """entry[key] / first[key]; None without both values."""
    if not entry or not first or not first.get(key) \
            or entry.get(key) is None:
        return None
    return entry[key] / first[key]


def create_device_comm_breakdown(raw_data, trace_list, groups=None):
    """Device communication breakdown, for the report and
    device_communication_breakdown.csv: a list of {'operation', 'type',
    'traces': {trace: {'time_us', 'count', 'calls_per_gpu', 'mean_us',
    'pct', 'outside_pct', 'overlap_pct', 'calls_ratio', 'mean_ratio',
    'median_us', 'min_us', 'max_us'}}}, and for the operations with a size
    {'sized', 'bytes', 'size_median', 'size_min', 'size_max', 'ranges'}
    (device_comm_by_name; None in raw data without them), grouped by type (NCCL, memory, --comm-kernels), the
    operations with the largest share first. pct is the time of the
    operation in % of the GPU time (GPUs x elapsed time); calls_per_gpu is
    the number of operations divided by the GPUs. groups: lists of traces
    with their own first execution (comparisons). outside_pct and
    overlap_pct split the time of the operation, in % of the GPU time, into
    outside compute kernels (what Device Communication Efficiency loses)
    and at the same time as them. The ratios are to the first execution
    (None for it or when it does not have the operation)."""
    rows = OrderedDict()
    for trace in trace_list:
        by_name = (raw_data.get('device_comm_by_name') or {}).get(trace) or {}
        devices = _number(_raw(raw_data, 'count_devices', trace))
        runtime = _number(_raw(raw_data, 'runtime', trace))
        if not by_name or not devices or not runtime:
            continue
        gpu_time = devices * runtime
        for name, entry in by_name.items():
            row = rows.setdefault(name, {
                'operation': name, 'type': entry['type'], 'traces': {}})
            count = entry['count']
            row['traces'][trace] = {
                'time_us': entry['time_us'],
                'count': count,
                'calls_per_gpu': count / devices,
                'mean_us': entry['time_us'] / count if count else None,
                'pct': 100.0 * entry['time_us'] / gpu_time,
                'outside_pct': 100.0 * entry['outside_us'] / gpu_time,
                'overlap_pct': 100.0 * entry['overlap_us'] / gpu_time,
                'median_us': histogram_median(
                    entry.get('time_histogram') or [], entry.get('min_us'),
                    entry.get('max_us')),
                'min_us': entry.get('min_us'),
                'max_us': entry.get('max_us'),
            }
            if entry.get('sized'):
                row['traces'][trace].update(
                    sized=entry['sized'], bytes=entry['bytes'],
                    size_median=histogram_median(
                        entry['size_histogram'], entry['size_min'],
                        entry['size_max']),
                    size_min=entry['size_min'], size_max=entry['size_max'],
                    ranges=entry['ranges'])
    reference = {trace: traces[0] for traces in groups or [trace_list]
                 for trace in traces}
    for row in rows.values():
        for trace, entry in row['traces'].items():
            first = row['traces'].get(reference[trace])
            for key, value in (('calls_ratio', 'calls_per_gpu'),
                               ('mean_ratio', 'mean_us')):
                entry[key] = (None if trace == reference[trace]
                              else _ratio_to_first(entry, first, value))
    order = list(DEVICE_COMM_TYPES)
    return sorted(
        rows.values(),
        key=lambda row: (order.index(row['type']) if row['type'] in order
                         else len(order),
                         -max(v['pct'] for v in row['traces'].values())))


def _device_comm_cell(entry):
    """Text of one operation in one trace: calls per GPU x mean = % GPU time
    (% outside compute kernels)."""
    if entry is None:
        return '-'
    mean = entry['mean_us']
    return '{0:,.1f} x {1} = {2:.2f}% ({3:.2f}%)'.format(
        entry['calls_per_gpu'],
        '{0:,.1f} us'.format(mean) if mean is not None else '-',
        entry['pct'], entry['outside_pct'])


def print_device_comm_breakdown_table(breakdown, trace_list, trace_labels):
    """Print the Device communication breakdown on stdout: per operation and
    trace, operations per GPU x mean duration = % of the GPU time."""
    if not breakdown:
        return
    names = ['{} ({})'.format(row['operation'],
                              DEVICE_COMM_TYPES.get(row['type'], row['type']))
             for row in breakdown]
    cells = [[_device_comm_cell(row['traces'].get(trace)) for trace in trace_list]
             for row in breakdown]
    head = 'Operation (type)'
    longest = max([len(name) for name in names] + [len(head)])
    width = max([len(label) for label in trace_labels]
                + [len(cell) for row in cells for cell in row] + [14])
    line = head.ljust(longest) + ''.join(
        ' | ' + label.rjust(width) for label in trace_labels)
    print('\n Device communication breakdown: operations per GPU x mean duration'
          ' = % of the GPU time\n (GPUs x elapsed time); in brackets, the '
          'part outside compute kernels:')
    print(''.ljust(len(line), '='))
    print(line)
    print(''.ljust(len(line), '='))
    for name, row in zip(names, cells):
        print(name.ljust(longest) + ''.join(' | ' + c.rjust(width) for c in row))
    print(''.ljust(len(line), '='))
    print('')


def print_device_comm_breakdown_csv(breakdown, trace_list, trace_labels):
    """Write device_communication_breakdown.csv: one row per operation, with
    its type and, per trace, the % of the GPU time, the operations per GPU,
    the mean, median and maximum duration (us), the time outside and at the
    same time as compute kernels and, for the operations with a size (memory
    copies and memset), the bytes and the median and maximum size. The
    median is read from a histogram (within about 9%). With sizes, also
    writes device_copy_sizes.csv (print_device_copy_sizes_csv)."""
    if not breakdown:
        return
    file_path = os.path.join(os.getcwd(), 'device_communication_breakdown.csv')
    header = ['"Operation"', '"Type"']
    for label in trace_labels:
        header += ['"{} % GPU time"'.format(label),
                   '"{} Calls per GPU"'.format(label),
                   '"{} Mean duration (us)"'.format(label),
                   '"{} Outside compute kernels (% GPU time)"'.format(label),
                   '"{} Overlap with compute kernels (% GPU time)"'.format(
                       label),
                   '"{} Median duration (us)"'.format(label),
                   '"{} Maximum duration (us)"'.format(label),
                   '"{} Bytes"'.format(label),
                   '"{} Median size (bytes)"'.format(label),
                   '"{} Maximum size (bytes)"'.format(label)]
    with open(file_path, 'w') as output:
        output.write(','.join(header) + '\n')
        for row in breakdown:
            line = ['"{}"'.format(row['operation']),
                    '"{}"'.format(DEVICE_COMM_TYPES.get(row['type'], row['type']))]
            for trace in trace_list:
                entry = row['traces'].get(trace)
                if entry is None:
                    line += ['0.000000', '0', '', '0.000000', '0.000000',
                             '', '', '', '', '']
                    continue
                line.append('{0:.6f}'.format(entry['pct']))
                line.append('{0:.2f}'.format(entry['calls_per_gpu']))
                line.append('{0:.3f}'.format(entry['mean_us'])
                            if entry['mean_us'] is not None else '')
                line.append('{0:.6f}'.format(entry['outside_pct']))
                line.append('{0:.6f}'.format(entry['overlap_pct']))
                for key, form in (('median_us', '{0:.3f}'),
                                  ('max_us', '{0:.3f}'), ('bytes', '{0:.0f}'),
                                  ('size_median', '{0:.0f}'),
                                  ('size_max', '{0:.0f}')):
                    value = entry.get(key)
                    line.append(form.format(value) if value is not None
                                else '')
            output.write(','.join(line) + '\n')
    print('======== Output File: Device Communication Breakdown ========')
    print('Device Communication Breakdown written to {}'.format(file_path))
    print('')
    print_device_copy_sizes_csv(breakdown, trace_list, trace_labels)


def print_device_copy_sizes_csv(breakdown, trace_list, trace_labels):
    """Write device_copy_sizes.csv: per memory operation with a size and
    range of COMM_SIZE_RANGES, per trace, the operations, their time (us)
    and their bytes. Nothing without sizes."""
    rows = [row for row in breakdown
            if any(entry.get('ranges') for entry in row['traces'].values())]
    if not rows:
        return
    file_path = os.path.join(os.getcwd(), 'device_copy_sizes.csv')
    header = ['"Operation"', '"Size range"']
    for label in trace_labels:
        header += ['"{} Operations"'.format(label),
                   '"{} Time (us)"'.format(label),
                   '"{} Bytes"'.format(label)]
    with open(file_path, 'w') as output:
        output.write(','.join(header) + '\n')
        for row in rows:
            for index, label in enumerate(COMM_SIZE_RANGES.values()):
                line = ['"{}"'.format(row['operation']), '"{}"'.format(label)]
                for trace in trace_list:
                    ranges = (row['traces'].get(trace) or {}).get('ranges')
                    count, time_us, size = (ranges[index] if ranges
                                            else (0, 0.0, 0.0))
                    line += ['{0:.0f}'.format(count),
                             '{0:.3f}'.format(time_us),
                             '{0:.0f}'.format(size)]
                output.write(','.join(line) + '\n')
    print('======== Output File: Device Copy Sizes ========')
    print('Device Copy Sizes written to {}'.format(file_path))
    print('')


def has_metrics(factors, trace_list):
    """True if any trace has a value (not Non-Avail/N/A) in the factors."""
    return bool(factors) and any(
        factors[key].get(trace, 'Non-Avail') not in ('Non-Avail', 'N/A')
        for key in factors for trace in trace_list)


def _shown_keys(factors, doc, trace_list):
    """Keys with a value in some trace (the others are not printed)."""
    return [key for key in doc
            if any(factors[key].get(trace, 'Non-Avail') not in ('Non-Avail', 'N/A')
                   for trace in trace_list)]


def format_value(key, value):
    """Text of a value: seconds for the kernel time, % otherwise."""
    number = _number(value)
    if number is None:
        return '{}'.format(value)
    if (key in ('dev_kernel_time', 'dev_transfer_time')
            or key in DEVICE_WORK_SECONDS):
        return '{0:.3f}'.format(number)
    if key in ('dev_execution_time', 'dev_compute_time_mean',
               'dev_comm_time_mean'):
        # Short traces: at least three significant digits.
        decimals = 3
        while decimals < 7 and 0 < abs(number) < 10 ** (2 - decimals):
            decimals += 1
        return '{0:.{1}f}'.format(number, decimals)
    if key == 'dev_kernel_launches':
        return '{0:,.0f}'.format(number)
    if key in ('dev_kernel_mean', 'host_time_between_mpi'):
        return '{0:,.1f}'.format(number)
    if key in ('dev_h2d_transfers', 'dev_d2h_transfers',
               'dev_d2d_transfers', 'dev_h2d_mean_size',
               'dev_d2h_mean_size', 'dev_d2d_mean_size'):
        return '{0:,.0f}'.format(number)
    if key in ('dev_h2d_volume', 'dev_d2h_volume', 'dev_d2d_volume'):
        return '{0:,.3f}'.format(number)
    if key == 'dev_launches_per_mpi':
        return '{0:,.2f}'.format(number)
    if key == 'dev_kernel_concurrency':
        return '{0:.2f}'.format(number)
    if key in ('dev_streams_per_process', 'dev_processes_per_gpu'):
        return '{0:.1f}'.format(number)
    if key in ('dev_gpu_active_mean', 'dev_gpu_active_max',
               'dev_idle_time'):
        return '{0:.3f}'.format(number)
    if key in ('dev_busiest_launches_diff', 'dev_busiest_duration_diff'):
        # Without the sign of a difference that rounds to zero.
        return '{0:+.1f}%'.format(round(number, 1) or 0.0)
    if key == 'dev_gpu_kernel_mean_spread':
        return '{0:.2f}'.format(number)
    if key == 'dev_stream_max_concurrent':
        return '{0:.0f}'.format(number)
    if key in mod_work_ratio_doc:
        return format_ratio(number)
    return '{0:.2f}%'.format(number)


# The useful time and the GPU calls can exceed the Host time outside MPI by
# this (points of %) before the split is discarded: rounding and calls that
# start in a Running state.
OFFLOAD_MAX_EXCESS = 0.5

TABLES = {
    'host_offload': {
        'doc': mod_host_offload_doc,
        'title': (' Offloading Efficiency: Host time outside MPI, useful '
                  'computation and\n causes of the loss (in %, adds up to '
                  '100%):'),
        'csv': 'device_offload_breakdown.csv',
        'csv_title': 'Offloading Breakdown',
    },
    'gpu_usage': {
        'doc': mod_gpu_usage_doc,
        'title': (' GPU usage over the execution (Extrae): transfers outside '
                  'kernels, GPU busy,\n launches, mean kernel duration, '
                  'kernel concurrency, streams per process,\n kernel time by '
                  'kernel duration, '
                  'transfers and GPU activity during the Host MPI calls:'),
        'csv': 'gpu_usage_metrics.csv',
        'csv_title': 'GPU Usage',
    },
    'device_work': {
        'doc': mod_device_work_doc,
        'title': (' Scaling work: kernel time and scalability of the work measured by the '
                  'GPU hardware counters\n (indicators next to the Device Computation '
                  'scalability; not factors of the model):'),
        'csv': 'device_work_metrics.csv',
        'csv_title': 'Device Work Metrics',
    },
    'kernel_pct': {
        'doc': mod_kernel_pct_doc,
        'title': (' Percentages over kernel time: GPU hardware counters '
                  'relative to kernel time\n (counter integral / kernel '
                  'time, in % as the counter):'),
        'csv': 'device_kernel_time_metrics.csv',
        'csv_title': 'Percentages over Kernel Time',
    },
    'sm_groups': {
        'doc': mod_sm_groups_doc,
        'title': (' SM Utilization by type of kernel: GPU counter samples '
                  'with computation kernels,\n communication kernels (NCCL) '
                  'or both (shares in % of the samples):'),
        'csv': 'sm_utilization_by_kernel_type.csv',
        'csv_title': 'SM Utilization by Type of Kernel',
    },
    'host_calls': {
        'doc': mod_host_calls_doc,
        'title': (' Host time split: time of the Host units outside CUDA calls '
                  'and in each group\n of CUDA calls, in % of the '
                  'Host time:'),
        'csv': 'host_cuda_calls.csv',
        'csv_title': 'Host Time Split',
    },
}


def print_table(name, factors, trace_list, trace_processes, trace_tasks,
                trace_threads, trace_mode, raw_data):
    """Print a GPU assessment table (TABLES[name]) on stdout."""
    import hybridmetrics

    doc = TABLES[name]['doc']
    keys = _shown_keys(factors, doc, trace_list)
    if not keys:
        return

    labels = hybridmetrics._build_hybrid_configuration_labels(
        trace_list, trace_processes, trace_tasks, trace_threads, trace_mode,
        raw_data)
    header = hybridmetrics._configuration_header(trace_list, trace_mode)
    longest = max([len(doc[key]) for key in keys] + [len(header)])
    width = max(14, max(len(label) for label in labels) + 1)

    line = header.rjust(longest) + ''.join(' | ' + l.rjust(width) for l in labels)
    print('\n' + TABLES[name]['title'])
    print(''.ljust(len(line), '='))
    print(line)
    print(''.ljust(len(line), '='))
    for key in keys:
        row = doc[key].ljust(longest)
        for trace in trace_list:
            row += ' | ' + format_value(key, factors[key][trace]).rjust(width)
        print(row)
        if key in ('dev_comp_scale_unscaled', 'host_time_framework',
                   'host_time_outside_calls'):
            print(''.ljust(len(line), '-'))
    print(''.ljust(len(line), '='))
    print('')


def print_csv(name, factors, trace_list, trace_processes, trace_tasks,
              trace_threads, trace_mode, raw_data):
    """Write a GPU assessment table (TABLES[name]) to its CSV file.

    The kernel time is written in seconds; the other metrics in %.
    """
    import hybridmetrics

    doc = TABLES[name]['doc']
    keys = _shown_keys(factors, doc, trace_list)
    if not keys:
        return

    labels = hybridmetrics._build_hybrid_configuration_labels(
        trace_list, trace_processes, trace_tasks, trace_threads, trace_mode,
        raw_data)
    file_path = os.path.join(os.getcwd(), TABLES[name]['csv'])
    with open(file_path, 'w') as output:
        output.write('"Metric"' + ''.join(',' + label for label in labels) + '\n')
        for key in keys:
            line = '"' + doc[key] + '"'
            for trace in trace_list:
                value = factors[key][trace]
                number = _number(value)
                line += ',' + ('{0:.6f}'.format(number) if number is not None
                               else '{}'.format(value))
            output.write(line + '\n')

    print('======== Output File: {} ========'.format(TABLES[name]['csv_title']))
    print('{} written to {}'.format(TABLES[name]['csv_title'], file_path))
    print('')
