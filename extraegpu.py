"""Complementary data of Extrae GPU traces (CUDA and HIP).

Paraver cfgs in cfgs/extrae-gpu, run in the paramedir call of each trace:

- gpu_calls_time / gpu_calls_count: time and number of the CUDA/HIP library
  calls of each thread (one column per call);
- mpi_calls_time / mpi_calls_count: the same for the MPI calls;
- kernel_time / kernel_count: time and number of executions of each kernel
  on each GPU stream;
- kernel_grid_min/max, kernel_block_min/max: grid size (blocks per grid) and
  block size (threads per block) of each kernel;
- kernel_duration_min/max: shortest and longest execution of each kernel;
- kernel_duration_bin_*: time of the kernel executions in each duration range
  (KERNEL_DURATION_BINS), from the template kernel_duration_bin.cfg;
- stream_concurrency: time of each process with 1, 2, ... of its streams
  running kernels at once;
- mpi_gpu_state: time of each process with the Host in MPI or not and a
  kernel running on its GPU streams or not (MPI traces).

The event codes change with the Extrae version (the kernel event is 63000006
in some versions and 63000009 in others; HIP uses 63500000...), so each cfg
is rewritten with the codes found by their label in the .pcf of the trace.
A cfg whose event is not in the .pcf is not run.

The transfers between the Host and the GPUs (communications with a size
between the Host and the GPU streams) are read from the .prv
(scan_transfers): a Paraver table of communications has one column per
partner, so its size grows with the square of the number of threads.

With them, rawdata.py writes for the trace:

- host_calls_units / host_calls_<group> / host_calls_mpi / host_calls_by_name:
  the Host time split of the Complementary Metrics view (as nsys2prv, plus
  MPI);
- extrae_kernels: one entry per kernel (time, launches, grid, block);
- mpi_gpu_*: the time of the processes in each combination of Host in MPI
  and kernel running (mpi_gpu_state);
- kernel_time_bin_*: the kernel time in each duration range;
- transfer_*: number and bytes of the transfers in each direction;
- kernel_streams_* / stream_*: streams with kernels per process and the
  time with several of them running kernels at once.
"""

import bisect
import os
import re
from collections import OrderedDict

import gpuidle
from nsys2prvevents import parse_pcf_event_types, rewrite_cfg
from gpuassessment import (classify_cuda_call, device_comm_by_name,
                           device_comm_split,
                           host_call_group_times, host_calls_by_name,
                           parse_cuda_calls_by_name, NS_PER_US)
from nsys2prvmetrics import (_pcf_values, _trace_units_per_us,
                             kernel_profile, parse_nsys2prv_timeline,
                             short_kernel_name)
from prvscan import event_records, record_blocks, thread_keys

CFG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       'cfgs', 'extrae-gpu')

# Reference codes written in the cfgs, and the .pcf labels that give the
# code of the trace (first match in .pcf order).
REFERENCE_CODES = OrderedDict([
    ('calls', 63000000),
    ('kernel', 63000006),
    ('grid', 63000011),
    ('block', 63000012),
])
LABEL_PATTERNS = {
    'calls': re.compile(r'^(CUDA|HIP) library call$', re.IGNORECASE),
    'kernel': re.compile(r'^(CUDA|HIP) kernel( execution)?$', re.IGNORECASE),
    'grid': re.compile(r'kernel blocks per grid$', re.IGNORECASE),
    'block': re.compile(r'kernel threads per block$', re.IGNORECASE),
}

# cfg name: events it needs (MPI codes are the same in all versions).
CFGS = OrderedDict([
    ('gpu_calls_time', ('calls',)),
    ('gpu_calls_count', ('calls',)),
    ('mpi_calls_time', ()),
    ('mpi_calls_count', ()),
    ('kernel_time', ('kernel',)),
    ('kernel_count', ('kernel',)),
    ('kernel_grid_min', ('kernel', 'grid')),
    ('kernel_grid_max', ('kernel', 'grid')),
    ('kernel_block_min', ('kernel', 'block')),
    ('kernel_block_max', ('kernel', 'block')),
    ('kernel_duration_min', ('kernel',)),
    ('kernel_duration_max', ('kernel',)),
    ('mpi_gpu_state', ('kernel',)),
    ('stream_concurrency', ('kernel',)),
])
# Communication with a size: 3:cpu:appl:task:thread:logical send:physical
# send:cpu:appl:task:thread:logical receive:physical receive:size:tag. The
# kernel launches are communications of size 0.
# Groups: sender, physical send time, receiver, physical receive time, size.
_COMM_RE = re.compile(
    rb'\n3:\d+:(\d+:\d+:\d+):\d+:(\d+)'
    rb':\d+:(\d+:\d+:\d+):\d+:(\d+):([1-9]\d*):')

# Ranges of the kernel duration distribution: (key, lowest ns, highest ns),
# the highest excluded. The first starts at 1 ns: the control window is 0
# outside the kernels. Each range is a cfg written from the template
# kernel_duration_bin.cfg (paramedir histograms have bins of fixed width).
KERNEL_DURATION_BINS = (
    ('lt10us', 1, 10000),
    ('10_100us', 10000, 100000),
    ('100us_1ms', 100000, 1000000),
    ('ge1ms', 1000000, 10 ** 15),
)
for _key, _low, _high in KERNEL_DURATION_BINS:
    CFGS['kernel_duration_bin_' + _key] = ('kernel',)
BIN_TEMPLATE = 'kernel_duration_bin'
MPI_CFGS = ('mpi_calls_time', 'mpi_calls_count', 'mpi_gpu_state')

# MPI calls (the codes of mpi_calls_time.cfg).
MPI_CALL_CODES = (50000001, 50000002, 50000003)

# Columns of mpi_gpu_state (value = MPI + 2 x kernel): raw data key.
MPI_GPU_STATES = OrderedDict([
    ('0', 'nompi_gpu_idle'),
    ('1', 'mpi_gpu_idle'),
    ('2', 'nompi_gpu_busy'),
    ('3', 'mpi_gpu_busy'),
])


def resolve_codes(pcf_path):
    """{name: code in the trace or None} for REFERENCE_CODES, from the
    labels of the .pcf."""
    codes = {name: None for name in REFERENCE_CODES}
    for code, label in parse_pcf_event_types(pcf_path):
        for name, pattern in LABEL_PATTERNS.items():
            if codes[name] is None and pattern.search(label.strip()):
                codes[name] = code
    return codes


def prepare_cfgs(trace_name, codes, with_mpi, names=None, cfg_dir=None):
    """Write the cfgs of the trace (event codes of its .pcf) as
    <trace_name>.extrae_<cfg>.cfg. Returns {cfg name: (cfg path, stats
    path)} of the cfgs to run; with names, only those (without the
    Complementary Metrics, the GPU calls of the Host for Offloading
    Efficiency). With cfg_dir, the cfgs are written there as
    extrae_<cfg>.cfg (paraver-cfgs/<trace>/)."""
    runs = OrderedDict()
    mapping = {REFERENCE_CODES[name]: code
               for name, code in codes.items() if code is not None}
    for name, needs in CFGS.items():
        if names is not None and name not in names:
            continue
        if name in MPI_CFGS and not with_mpi:
            continue
        if any(codes.get(event) is None for event in needs):
            continue
        text = _cfg_text(name)
        text = rewrite_cfg(text, mapping)
        if cfg_dir:
            cfg_path = os.path.join(cfg_dir, 'extrae_' + name + '.cfg')
        else:
            cfg_path = trace_name + '.extrae_' + name + '.cfg'
        with open(cfg_path, 'w') as out:
            out.write(text)
        runs[name] = (cfg_path, trace_name + '.extrae_' + name + '.stats.csv')
    return runs


def _cfg_text(name):
    """Text of the cfg of name: its file in CFG_DIR, or the duration bin
    template with the range of the bin."""
    for key, low, high in KERNEL_DURATION_BINS:
        if name == 'kernel_duration_bin_' + key:
            with open(os.path.join(CFG_DIR, BIN_TEMPLATE + '.cfg')) as cfg_file:
                text = cfg_file.read()
            return (text.replace('BIN_MIN', '{0:.12f}'.format(low))
                    .replace('BIN_MAX', '{0:.12f}'.format(high))
                    .replace('BIN_DELTA', '{0:.12f}'.format(high - low)))
    with open(os.path.join(CFG_DIR, name + '.cfg')) as cfg_file:
        return cfg_file.read()


def _read_table(path):
    """Rows of a paramedir 2D table: (header columns, [(row label,
    fields)]), without the summary rows (Total, Average...)."""
    if not path or not os.path.exists(path):
        return [], []
    with open(path, errors='replace') as stats_file:
        header = stats_file.readline().rstrip('\n').split('\t')
        rows = []
        for raw_line in stats_file:
            fields = raw_line.rstrip('\n').split('\t')
            if not fields[0].strip():
                break
            rows.append((fields[0].strip(), fields[1:]))
    return [column.strip() for column in header[1:]], rows


def _number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def is_host_row(label):
    """Host thread of a process: THREAD a.t.1 (the GPU streams are GPU-D...
    rows, or other THREAD rows without a .row file)."""
    return bool(re.match(r'^THREAD \d+\.\d+\.1$', label))


def host_rows(stats_path):
    """Labels of the Host rows of a 2D table."""
    _header, rows = _read_table(stats_path)
    return [label for label, _fields in rows if is_host_row(label)]


def parse_kernels(stats, comm_names=()):
    """Kernels of the GPU streams: list of {'name', 'short', 'time_us',
    'launches', 'grid_min', 'grid_max', 'block_min', 'block_max',
    'duration_min', 'duration_max'} (None when not in the trace; durations
    in us), added over the streams, largest time first.

    stats: {cfg name: stats path} (kernel_time, kernel_count,
    kernel_grid_min/max, kernel_block_min/max, kernel_duration_min/max).
    comm_names: kernels counted as Device communication (NCCL,
    --comm-kernels), left out."""
    comm_names = {name.strip() for name in comm_names}
    header, time_rows = _read_table(stats.get('kernel_time'))
    if not header:
        return []
    # The rows are matched by position: all the tables have the threads in
    # the same order, and the labels of the streams can repeat (CUDA-D1.S1
    # in every process with older Extrae versions).
    tables = {}
    for name in ('kernel_count', 'kernel_grid_min', 'kernel_grid_max',
                 'kernel_block_min', 'kernel_block_max',
                 'kernel_duration_min', 'kernel_duration_max'):
        table_header, rows = _read_table(stats.get(name))
        if len(rows) == len(time_rows):
            tables[name] = (table_header, rows)

    kernels = OrderedDict()
    for position, (row_label, fields) in enumerate(time_rows):
        if is_host_row(row_label):
            continue
        for column, (kernel, text) in enumerate(zip(header, fields)):
            time_ns = _number(text)
            if not kernel or not time_ns or kernel in comm_names:
                continue
            entry = kernels.setdefault(kernel, {
                'name': kernel, 'short': short_kernel_name(kernel),
                'time_us': 0.0, 'launches': None, 'grid_min': None,
                'grid_max': None, 'block_min': None, 'block_max': None,
                'duration_min': None, 'duration_max': None})
            entry['time_us'] += time_ns / NS_PER_US
            for name, (table_header, table) in tables.items():
                if kernel not in table_header:
                    continue
                index = table_header.index(kernel)
                row_fields = table[position][1]
                value = _number(row_fields[index]) \
                    if index < len(row_fields) else None
                if value is None:
                    continue
                if name == 'kernel_count':
                    entry['launches'] = (entry['launches'] or 0.0) + value
                    continue
                if name.startswith('kernel_duration_'):
                    value /= NS_PER_US
                key = name[len('kernel_'):]
                old = entry[key]
                if old is None:
                    entry[key] = value
                elif key.endswith('_min'):
                    entry[key] = min(old, value)
                else:
                    entry[key] = max(old, value)
    return sorted(kernels.values(), key=lambda entry: -entry['time_us'])


def host_split(stats, with_mpi):
    """Host time split of the Host rows (THREAD a.t.1): raw data
    {'host_calls_units', 'host_calls_<group>', 'host_calls_mpi',
    'host_calls_by_name'}; {} without the GPU call tables."""
    if not stats.get('gpu_calls_time') or not os.path.exists(
            stats['gpu_calls_time']):
        return {}
    hosts = host_rows(stats['gpu_calls_time'])
    if not hosts:
        return {}
    labels = []  # rows matched by their label
    calls = parse_cuda_calls_by_name(stats['gpu_calls_time'], labels)
    counts = parse_cuda_calls_by_name(stats.get('gpu_calls_count'), labels,
                                      scale=1.0)
    raw = {'host_calls_units': len(hosts)}
    groups = host_call_group_times(calls, hosts)
    for group, time_us in groups.items():
        raw['host_calls_' + group] = time_us
    # W of Offloading Efficiency: Host time in GPU calls (us), the groups
    # of the Host time split.
    raw['host_gpu_calls'] = sum(groups.values())
    # The same for each Host unit (Host time model of the report).
    raw['host_units_calls'] = OrderedDict(
        (host, host_call_group_times(calls, [host])) for host in hosts)
    by_name = host_calls_by_name(calls, counts, hosts)
    if with_mpi:
        mpi_calls = parse_cuda_calls_by_name(stats.get('mpi_calls_time'),
                                             labels)
        mpi_counts = parse_cuda_calls_by_name(stats.get('mpi_calls_count'),
                                              labels, scale=1.0)
        raw['host_calls_mpi'] = sum(
            sum(mpi_calls.get(host, {}).values()) for host in hosts)
        raw['host_units_mpi'] = OrderedDict(
            (host, sum(mpi_calls.get(host, {}).values())) for host in hosts)
        if mpi_counts:
            raw['host_calls_mpi_count'] = sum(
                sum(mpi_counts.get(host, {}).values()) for host in hosts)
        by_name.update(host_calls_by_name(mpi_calls, mpi_counts, hosts))
    raw['host_calls_by_name'] = by_name
    return raw


def mpi_gpu_state(stats):
    """Time of the processes (us, added over them) in each combination of
    Host in MPI and kernel running on their GPU streams: raw data
    {'nompi_gpu_idle', 'mpi_gpu_idle', 'nompi_gpu_busy', 'mpi_gpu_busy'};
    {} without the table (traces without MPI)."""
    header, rows = _read_table(stats.get('mpi_gpu_state'))
    if not header or not rows:
        return {}
    raw = {}
    for column, key in MPI_GPU_STATES.items():
        if column not in header:
            raw[key] = 0.0
            continue
        index = header.index(column)
        raw[key] = sum(
            (_number(fields[index]) or 0.0) if index < len(fields) else 0.0
            for _label, fields in rows) / NS_PER_US
    return raw


def kernel_duration_bins(stats):
    """Kernel time (us, added over the GPU streams) in each duration range
    of KERNEL_DURATION_BINS: raw data {'kernel_time_bin_<key>'}; {} without
    the tables."""
    raw = {}
    for key, _low, _high in KERNEL_DURATION_BINS:
        header, rows = _read_table(stats.get('kernel_duration_bin_' + key))
        if not header:
            return {}
        raw['kernel_time_bin_' + key] = sum(
            (_number(fields[0]) or 0.0) if fields else 0.0
            for label, fields in rows if not is_host_row(label)) / NS_PER_US
    return raw


def scan_transfers(prv_file, streams, sizes=None):
    """Host-to-Device and Device-to-Host transfers, added over the GPU
    streams, read from the .prv: raw data {'transfer_<h2d|d2h>_count',
    '_bytes'}.

    sizes: a dict that gets, per stream, the copies with their time on the
    stream (us) and their size and direction: {thread_obj: ([time], [(size,
    'h2d' or 'd2h')])}, times sorted (gpuassessment.device_comm_by_name). The
    time on the stream is the end of the copy there: the physical receive
    time of a Host-to-Device copy, the physical send time of a
    Device-to-Host one. Each one falls in a state Memory transfer of the
    stream (checked on CloverLeaf, LULESH and Laplace traces).

    A communication with a size received by a GPU stream is a Host-to-Device
    transfer, and one sent by a GPU stream is a Device-to-Host transfer. The
    MPI messages are between Host threads. streams: the GPU stream threads
    ('THREAD a.t.th'); without them (a .row without the names of the GPUs),
    every thread except the first one of each process."""
    wanted = {stream.split(' ', 1)[1].replace('.', ':').encode()
              for stream in streams}

    def is_stream(thread):
        if wanted:
            return thread in wanted
        return not thread.endswith(b':1')

    from nsys2prvmetrics import _trace_units_per_us
    scale = _trace_units_per_us(prv_file)
    copies = {}
    h2d, d2h = [0, 0], [0, 0]
    for block in record_blocks(prv_file):
        for sender, sent, receiver, received, size in _COMM_RE.findall(block):
            size = int(size)
            for thread, time_, kind, entry in (
                    (receiver, received, 'h2d', h2d),
                    (sender, sent, 'd2h', d2h)):
                if is_stream(thread):
                    entry[0] += 1
                    entry[1] += size
                    if sizes is not None:
                        copies.setdefault(thread, []).append(
                            (int(time_) / scale, size, kind))
    if sizes is not None:
        for thread, items in copies.items():
            items.sort()
            thread_obj = 'THREAD ' + thread.decode().replace(':', '.')
            sizes[thread_obj] = ([item[0] for item in items],
                                 [(item[1], item[2]) for item in items])
    raw = {}
    for direction, values in (('h2d', h2d), ('d2h', d2h)):
        for name, value in zip(('count', 'bytes'), values):
            raw['transfer_{}_{}'.format(direction, name)] = float(value)
    return raw


def stream_usage(stats):
    """Streams of the processes: raw data {'kernel_streams_total',
    'kernel_stream_processes'} (streams with kernel time and processes with
    them, from kernel_time: the stream rows follow the Host row of their
    process) and {'stream_active_time', 'stream_concurrent_time',
    'stream_max_concurrent'} (us with at least one / two or more streams of
    a process running kernels, added over the processes, and the most
    streams at once, from stream_concurrency). Each part is left out
    without its table."""
    raw = {}
    _header, rows = _read_table(stats.get('kernel_time'))
    if rows:
        per_process = []
        for label, fields in rows:
            if is_host_row(label):
                per_process.append(0)
            elif per_process and sum(_number(text) or 0.0
                                     for text in fields) > 0:
                per_process[-1] += 1
        used = [count for count in per_process if count]
        raw['kernel_streams_total'] = float(sum(used))
        raw['kernel_stream_processes'] = float(len(used))
    header, rows = _read_table(stats.get('stream_concurrency'))
    if header:
        active = concurrent = 0.0
        most = 0.0
        for index, column in enumerate(header):
            level = _number(column)
            if not level:
                continue
            time_ns = sum((_number(fields[index]) or 0.0)
                          if index < len(fields) else 0.0
                          for _label, fields in rows)
            active += time_ns
            if level >= 2:
                concurrent += time_ns
            if time_ns > 0:
                most = max(most, level)
        raw['stream_active_time'] = active / NS_PER_US
        raw['stream_concurrent_time'] = concurrent / NS_PER_US
        raw['stream_max_concurrent'] = most
    return raw


def compute_kernel_usage(kernel_values_path, stream_to_device, comm_values):
    """Duration ranges and streams (raw data of kernel_duration_bins and
    stream_usage) without the kernels counted as Device communication
    (comm_values: their values in the kernel event), from the timeline of
    the kernel of each burst (kernel_values_streams.cfg), as in nsys2prv
    traces."""
    profile = kernel_profile(parse_nsys2prv_timeline(kernel_values_path), {},
                             stream_to_device, comm_values=comm_values)
    return {key: value for key, value in profile.items()
            if key not in ('extrae_kernels', 'extrae_gpus')}


def per_gpu(stats, thread_devices, active_by_device, comm_names=()):
    """Work of each GPU: list of {'device', 'processes', 'active_us',
    'kernel_time_us', 'launches', 'kernels'}, in the order of the devices.
    kernels: {kernel name: kernel time in us, added over the streams}.

    thread_devices: [(thread object 'THREAD a.t.s', device key or None)] in
    the order of the .row (the order of the rows of the tables);
    active_by_device: {device key: kernel-active time in us} (the Running
    state of the streams of the GPU merged, as the Device Load Balance).
    kernel_time_us is added over the streams (it can exceed active_us when
    streams overlap); launches from kernel_count (None without it).
    comm_names: kernels counted as Device communication, left out."""
    comm_names = {name.strip() for name in comm_names}
    if not active_by_device:
        return []
    gpus = OrderedDict(
        (device, {'device': device, 'processes': set(),
                  'active_us': float(active_by_device[device]),
                  'kernel_time_us': 0.0, 'launches': None, 'kernels': {}})
        for device in sorted(active_by_device, key=_natural_key))
    for name, key, scale in (('kernel_time', 'kernel_time_us', NS_PER_US),
                             ('kernel_count', 'launches', 1.0)):
        header, rows = _read_table(stats.get(name))
        if len(rows) != len(thread_devices):
            continue
        for (label, fields), (thread_obj, device) in zip(rows,
                                                         thread_devices):
            if device not in gpus or is_host_row(label):
                continue
            values = {kernel: (_number(text) or 0.0) / scale
                      for kernel, text in zip(header, fields)
                      if kernel and kernel not in comm_names}
            value = sum(values.values())
            gpu = gpus[device]
            if name == 'kernel_time':
                for kernel, time_us in values.items():
                    if time_us > 0:
                        gpu['kernels'][kernel] = (
                            gpu['kernels'].get(kernel, 0.0) + time_us)
            gpu[key] = (gpu[key] or 0.0) + value
            if value > 0:
                gpu['processes'].add(_task_of(thread_obj))
    result = []
    for gpu in gpus.values():
        gpu['processes'] = len(gpu['processes'])
        result.append(gpu)
    return result


def gpu_time(prv_file, pcf_path, codes, per_device, thread_to_device, runtime,
             with_mpi):
    """Time of each GPU (computation, communication, idle) and the calls of
    the Host during the idle time (gpuidle.gpu_time_split), from the MPI and
    CUDA/HIP calls of the Host thread (a.t.1) of each process with GPU
    streams. per_device: from rawdata.aggregate_gpu_metrics_from_stream_stats;
    runtime in us."""
    hosts = sorted({gpuidle.task_of(thread) + '.1'
                    for thread in thread_to_device}, key=_natural_key)
    calls_code = codes.get('calls')
    groups = {int(value): classify_cuda_call(name) for value, name
              in _pcf_values(pcf_path, calls_code).items()}
    mpi_codes = MPI_CALL_CODES if with_mpi else ()

    def group_of(code, value):
        return 'mpi' if code in mpi_codes else groups.get(value, 'other')

    result = gpuidle.gpu_time_split(
        OrderedDict((device, (per_device[device]['useful_intervals_merged'],
                              per_device[device]['memtransfer_only_intervals']))
                    for device in sorted(per_device, key=_natural_key)),
        thread_to_device,
        gpuidle.scan_host_calls(prv_file, (calls_code,) + tuple(mpi_codes),
                                hosts, scale=_trace_units_per_us(prv_file)),
        hosts, runtime, group_of)
    # Part of the idle time with the GPU not created (all its streams in the
    # Not created state), inside the execution.
    for gpu in result:
        intervals = per_device[gpu['device']].get('not_created_intervals')
        if intervals is not None:
            gpu['not_created_us'] = sum(
                max(0.0, min(end, runtime) - max(start, 0.0))
                for start, end in intervals)
    return result


# Memory transfers of the GPU streams: the event with the name of the call
# (cudaMemcpy, cudaMemcpyAsync, hipMemcpy...). Its code changes with the
# version of Extrae, so it is found by its label.
TRANSFER_LABEL = re.compile(r'^(CUDA|HIP) memory transfer$', re.IGNORECASE)
UNNAMED_TRANSFER = 'Memory transfer'


def _timeline(path):
    """Rows of a paramedir timeline (thread, start, duration, value) with a
    positive value: [(thread_obj, start, end, value)]; [] without file."""
    from rawdata import normalize_thread_object
    rows = []
    if not path or not os.path.exists(path):
        return rows
    with open(path) as timeline:
        for line in timeline:
            parts = line.rstrip('\n').split('\t')
            if line.startswith('#') or len(parts) < 4:
                continue
            start, duration, value = (_number(text) for text in parts[1:4])
            if start is None or not duration or not value or value < 0:
                continue
            rows.append((normalize_thread_object(parts[0].strip()), start,
                         start + duration, value))
    return rows


def _transfer_events(prv_file, code, threads):
    """Records of the memory transfer event (code) of the GPU streams, in
    time order: {thread_obj: ([time us], [value])}, the end (0) included.
    The records are sorted by time: they are not always in time order in
    the file (SIESTA 8N, Extrae: some copies of a stream are written after
    later ones), so a start cannot be paired with the next end of the
    file."""
    key = str(int(code)).encode()
    scale = _trace_units_per_us(prv_file)
    wanted = thread_keys(threads)
    records = {}
    for thread, time_, events in event_records(prv_file, [code]):
        thread_obj = wanted.get(thread)
        if thread_obj is None:
            continue
        for index in range(0, len(events) - 1, 2):
            if events[index] == key:
                records.setdefault(thread_obj, []).append(
                    (int(time_) / scale, float(events[index + 1])))
    result = {}
    for thread_obj, items in records.items():
        # At the same time, the end of a copy before the start of the next.
        items.sort()
        result[thread_obj] = ([item[0] for item in items],
                              [item[1] for item in items])
    return result


def _named_transfers(rows, events):
    """Transfers (rows of the state Memory transfer) with the value of the
    memory transfer event at the start of each one: the last record of the
    event of its stream up to its start (_transfer_events); 0.5 (no event,
    UNNAMED_TRANSFER) when it is the end (0) or there is none."""
    result = []
    for thread_obj, start, end, _state in rows:
        times, values = events.get(thread_obj, ((), ()))
        # The timelines have two decimals of a us.
        index = bisect.bisect_right(times, start + 0.02) - 1
        name_value = values[index] if index >= 0 and values[index] > 0 \
            else 0.5
        result.append((thread_obj, start, end, name_value))
    return result


def device_comm(prv_file, pcf_path, per_device, thread_to_device,
                transfer_stats=None, kernel_stats=None, nccl_stats=None,
                nccl_code=None, nccl_kernels=None, comm_kernels=None,
                copy_sizes=None, split=None):
    """Device communication operations by name (gpuassessment.
    device_comm_by_name), as in nsys2prv traces: the memory transfers of the
    streams, the NCCL kernels and the --comm-kernels kernels.

    per_device: from rawdata.aggregate_gpu_metrics_from_stream_stats. *_stats:
    the timelines that it reads (state Memory transfer; kernel of each burst;
    NCCL kernel event). nccl_kernels, comm_kernels: {value of the kernel
    event: name}. copy_sizes: the sizes of the copies (scan_transfers).
    split: a dict that gets the communication time outside compute kernels
    of each GPU by part (gpuassessment.device_comm_split)."""
    transfers_rows = [row for row in _timeline(transfer_stats)
                      if row[0] in thread_to_device]
    names = {0: UNNAMED_TRANSFER}
    if transfers_rows:
        code = next((code for code, label in parse_pcf_event_types(pcf_path)
                     if TRANSFER_LABEL.search(label.strip())), None)
        events = {}
        if code is not None:
            names.update((int(value), name) for value, name
                         in _pcf_values(pcf_path, code).items() if int(value))
            events = _transfer_events(prv_file, code, thread_to_device)
        transfers_rows = _named_transfers(transfers_rows, events)

    kernel_rows = _timeline(kernel_stats)
    nccl_kernels = {int(value): name
                    for value, name in (nccl_kernels or {}).items()}
    comm_kernels = {int(value): name
                    for value, name in (comm_kernels or {}).items()}

    def by_name(rows, values):
        return [row for row in rows if int(row[3]) in values]

    def short(values):
        return {int(value): short_kernel_name(name)
                for value, name in values.items()}

    useful = {device: values['useful_intervals_merged']
              for device, values in per_device.items()}
    part_intervals = {}
    parts = [device_comm_by_name(
        thread_to_device, useful_by_device=useful,
        part_intervals=part_intervals, **arguments)
        for arguments in (
            {'nccl_rows': _timeline(nccl_stats),
             'nccl_names': (short(_pcf_values(pcf_path, nccl_code))
                            if nccl_code is not None else {})},
            {'nccl_rows': by_name(kernel_rows, nccl_kernels),
             'nccl_names': short(nccl_kernels)},
            {'memcpy_rows': transfers_rows, 'memory_names': names,
             'memcpy_sizes': copy_sizes},
            {'comm_kernel_rows': by_name(kernel_rows, comm_kernels),
             'comm_kernel_names': short(comm_kernels)})]
    result = OrderedDict()
    for part in parts:
        for name, entry in part.items():
            result.setdefault(name, entry)
    if split is not None:
        split.update(device_comm_split(part_intervals, useful))
    return result


def _task_of(thread_obj):
    """Task of a thread object 'THREAD a.t.s' ('a.t')."""
    parts = str(thread_obj).split()[-1].split('.')
    return '.'.join(parts[:2])


def _natural_key(text):
    """Sort key with the numbers as numbers (node1:D2 before node1:D10)."""
    return [int(part) if part.isdigit() else part
            for part in re.split(r'(\d+)', str(text))]
