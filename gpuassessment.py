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

import math
import os
import re
from collections import OrderedDict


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

# Raw data of the host time split (only written when a trace has it).
host_calls_raw_data_doc = OrderedDict(
    [('host_calls_units', 'Host units of the CUDA call split')]
    + [('host_calls_' + group,
        'Time of the Host units in {} CUDA calls (total, us)'.format(group))
       for group in CUDA_CALL_GROUPS]
)

mod_host_calls_doc = OrderedDict([
    ('host_time_framework', 'Host Time Outside CUDA Calls'),
    ('host_time_launch', 'Host Time in Kernel Launch Calls'),
    ('host_time_sync', 'Host Time in Synchronization Calls'),
    ('host_time_memory', 'Host Time in CUDA Memory Calls'),
    ('host_time_graph', 'Host Time in CUDA Graph Management Calls'),
    ('host_time_other', 'Host Time in Other CUDA Calls'),
])

mod_device_work_doc = OrderedDict([
    ('dev_kernel_time', 'Kernel Time (s)'),
    ('dev_comp_scale_unscaled', 'Device Computation Scalability (unscaled)'),
    ('dev_tensor_work_scale', 'Tensor Core Activity Scalability'),
    ('dev_dram_read_scale', 'DRAM Read Volume Scalability'),
    ('dev_dram_write_scale', 'DRAM Write Volume Scalability'),
    ('dev_sm_issue_work_scale', 'SM Issue Activity Scalability'),
])

# Counter integral (raw data key) of each work scalability.
DEVICE_WORK_INTEGRALS = OrderedDict([
    ('dev_tensor_work_scale', 'hwc_tensor_active_int'),
    ('dev_dram_read_scale', 'hwc_dram_read_unweighted_int'),
    ('dev_dram_write_scale', 'hwc_dram_write_unweighted_int'),
    ('dev_sm_issue_work_scale', 'hwc_sm_issue_int'),
])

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
])

KERNEL_PCT_INTEGRALS = OrderedDict([
    ('dev_tensor_kernel_pct', 'hwc_tensor_active_int'),
    ('dev_dram_read_kernel_pct', 'hwc_dram_read_unweighted_int'),
    ('dev_dram_write_kernel_pct', 'hwc_dram_write_unweighted_int'),
    ('dev_sm_issue_kernel_pct', 'hwc_sm_issue_int'),
])

UNAVAILABLE = ('Non-Avail', 'NaN', 'N/A', None)


def classify_cuda_call(name):
    """Group of a CUDA call name: launch, sync, memory, graph or other."""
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
            totals[classify_cuda_call(call)] += time_us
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


def create_device_work_factors(raw_data, trace_list, scaling_info):
    """Device work metrics: {metric key: {trace: value}}."""
    factors = OrderedDict(
        (key, {trace: 'Non-Avail' for trace in trace_list})
        for key in mod_device_work_doc
    )
    if not trace_list:
        return factors

    reference = trace_list[0]
    multi = len(trace_list) > 1
    device_mode = scaling_info.mode('device') if scaling_info else 'strong'

    for trace in trace_list:
        devices = _number(_raw(raw_data, 'count_devices', trace))
        kernel_time = _number(_raw(raw_data, 'useful_device', trace))
        if not devices or kernel_time is None:
            continue

        factors['dev_kernel_time'][trace] = kernel_time / 1.0e6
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
            integral_ref = _number(_raw(raw_data, integral_key, reference))
            if integral is None or integral_ref is None:
                continue
            factors[key][trace] = (
                100.0 * integral_ref / integral * work_ratio
                if integral > 0 else 'NaN')

    return factors


def create_work_ratio_factors(raw_data, trace_list, scaling_info):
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

    reference = trace_list[0]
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
            integral_ref = _number(_raw(raw_data, integral_key, reference))
            if integral is None or integral_ref is None:
                continue
            factors[key][trace] = (integral / integral_ref
                                   if integral_ref > 0 else 'NaN')

    # Without any counter or kernel ratio, the workload row alone says
    # nothing: leave the table empty.
    if not any(factors[key][trace] not in UNAVAILABLE
               for key in factors if key != 'dev_workload_ratio'
               for trace in trace_list):
        for trace in trace_list:
            factors['dev_workload_ratio'][trace] = 'Non-Avail'
    return factors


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
        factors['host_time_framework'][trace] = max(
            0.0, 100.0 - 100.0 * sum(groups.values()) / host_time)
    return factors


def create_host_call_breakdown(raw_data, trace_list):
    """CUDA call breakdown of the Host units, for the report and
    host_cuda_call_breakdown.csv: a list of {'call', 'group', 'traces':
    {trace: {'time_us', 'pct', 'count', 'mean_us'}}}, the calls with the
    largest share of the Host time (largest over the traces) first. pct is
    in % of the Host time (H x T), as the Host Time Decomposition; count and
    mean_us are None without the counts."""
    calls = OrderedDict()
    for trace in trace_list:
        by_name = (raw_data.get('host_calls_by_name') or {}).get(trace) or {}
        units = _number(_raw(raw_data, 'host_calls_units', trace))
        runtime = _number(_raw(raw_data, 'runtime', trace))
        if not by_name or not units or not runtime:
            continue
        host_time = units * runtime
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
            }
    return sorted(
        calls.values(),
        key=lambda row: -max(v['pct'] for v in row['traces'].values()))


CUDA_CALL_GROUP_LABELS = OrderedDict([
    ('launch', 'Launch'), ('sync', 'Sync'), ('memory', 'Memory'),
    ('graph', 'Graph'), ('other', 'Other calls'),
])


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


def device_comm_by_name(stream_to_device, nccl_rows=(), nccl_names=None,
                        memcpy_rows=(), memory_names=None,
                        comm_kernel_rows=(), comm_kernel_names=None):
    """Device communication operations of one trace, by name: {name:
    {'type', 'time_us', 'count'}}, added over the GPU streams.

    *_rows: (thread_obj, start, end, value) in us, one row per operation
    (timelines of nccl_values_streams.cfg, memcpy_streams.cfg and
    kernel_values_streams.cfg). *_names: {value: name} from the .pcf; only
    the values in memory_names / comm_kernel_names are taken (the memory
    operations and the --comm-kernels kernels). An NCCL value without a
    label is named 'NCCL kernel <value>'. Rows of threads that are not GPU
    streams are left out. The time of each operation is its duration: it
    can overlap with kernels of other streams (it is not the time that
    Device Communication Efficiency loses).
    """
    result = OrderedDict()

    def add(rows, kind, names, only_named):
        for thread_obj, start, end, value in rows:
            if thread_obj not in stream_to_device or value <= 0.0:
                continue
            name = (names or {}).get(int(value))
            if name is None:
                if only_named:
                    continue
                name = 'NCCL kernel {:g}'.format(value)
            entry = result.setdefault(
                name, {'type': kind, 'time_us': 0.0, 'count': 0})
            entry['time_us'] += max(end - start, 0.0)
            entry['count'] += 1

    add(nccl_rows, 'nccl', nccl_names, only_named=False)
    add(memcpy_rows, 'memory', memory_names, only_named=True)
    add(comm_kernel_rows, 'comm_kernel', comm_kernel_names, only_named=True)
    return result


def create_device_comm_breakdown(raw_data, trace_list):
    """Device communication breakdown, for the report and
    device_communication_breakdown.csv: a list of {'operation', 'type',
    'traces': {trace: {'time_us', 'count', 'calls_per_gpu', 'mean_us',
    'pct'}}}, grouped by type (NCCL, memory, --comm-kernels), the
    operations with the largest share first. pct is the time of the
    operation in % of the GPU time (GPUs x elapsed time); calls_per_gpu is
    the number of operations divided by the GPUs."""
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
            }
    order = list(DEVICE_COMM_TYPES)
    return sorted(
        rows.values(),
        key=lambda row: (order.index(row['type']) if row['type'] in order
                         else len(order),
                         -max(v['pct'] for v in row['traces'].values())))


def _device_comm_cell(entry):
    """Text of one operation in one trace: calls per GPU x mean = % GPU time."""
    if entry is None:
        return '-'
    mean = entry['mean_us']
    return '{0:,.1f} x {1} = {2:.2f}%'.format(
        entry['calls_per_gpu'],
        '{0:,.1f} us'.format(mean) if mean is not None else '-',
        entry['pct'])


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
          ' = % of the GPU time\n (GPUs x elapsed time); the operations can '
          'overlap with kernels of other streams:')
    print(''.ljust(len(line), '='))
    print(line)
    print(''.ljust(len(line), '='))
    for name, row in zip(names, cells):
        print(name.ljust(longest) + ''.join(' | ' + c.rjust(width) for c in row))
    print(''.ljust(len(line), '='))
    print('')


def print_device_comm_breakdown_csv(breakdown, trace_list, trace_labels):
    """Write device_communication_breakdown.csv: one row per operation, with
    its type and, per trace, the % of the GPU time, the operations per GPU
    and the mean duration (us)."""
    if not breakdown:
        return
    file_path = os.path.join(os.getcwd(), 'device_communication_breakdown.csv')
    header = ['"Operation"', '"Type"']
    for label in trace_labels:
        header += ['"{} % GPU time"'.format(label),
                   '"{} Calls per GPU"'.format(label),
                   '"{} Mean duration (us)"'.format(label)]
    with open(file_path, 'w') as output:
        output.write(','.join(header) + '\n')
        for row in breakdown:
            line = ['"{}"'.format(row['operation']),
                    '"{}"'.format(DEVICE_COMM_TYPES.get(row['type'], row['type']))]
            for trace in trace_list:
                entry = row['traces'].get(trace)
                if entry is None:
                    line += ['0.000000', '0', '']
                    continue
                line.append('{0:.6f}'.format(entry['pct']))
                line.append('{0:.2f}'.format(entry['calls_per_gpu']))
                line.append('{0:.3f}'.format(entry['mean_us'])
                            if entry['mean_us'] is not None else '')
            output.write(','.join(line) + '\n')
    print('======== Output File: Device Communication Breakdown ========')
    print('Device Communication Breakdown written to {}'.format(file_path))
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
    if key == 'dev_kernel_time':
        return '{0:.3f}'.format(number)
    if key in mod_work_ratio_doc:
        return format_ratio(number)
    return '{0:.2f}%'.format(number)


TABLES = {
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
        if key in ('dev_comp_scale_unscaled', 'host_time_framework'):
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
