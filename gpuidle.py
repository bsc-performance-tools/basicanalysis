"""Time of each GPU: computation, communication and idle, with the idle time
split by what the Host does at that moment (Extrae and nsys2prv GPU traces).

For the Device Communication Efficiency and Device Orchestration Efficiency
sections of the Complementary Metrics. For each GPU:

    T = G + D + I
    G  time with a compute kernel running (useful computation);
    D  time with a communication operation and no compute kernel;
    I  idle: nothing recorded on the GPU streams.

The idle time I is split by the call the Host thread of the process that uses
the GPU is in at that moment: MPI, or a group of CUDA/HIP calls (launch,
synchronization, memory, graph, other), or outside all of them (the Host does
other work and does not feed the GPU). With several processes on one GPU, I is
shared in equal parts among their Hosts.

The busy time G + D is split in the same way: both splits added are the time
of the Host.

The split says what happens at the same time, not what causes the idle time.
"""

from collections import OrderedDict, defaultdict
from operator import itemgetter

from prvscan import event_records, thread_keys

try:
    import numpy
except ImportError:  # optional: the same results, slower
    numpy = None

NS_PER_US = 1000.0

# Parts of the idle time. A moment in two calls at once (a CUDA call made
# inside an MPI call) counts in the first one of this order.
IDLE_GROUPS = ('mpi', 'launch', 'sync', 'memory', 'graph', 'other')
OUTSIDE = 'outside'


# The lists of intervals have millions of elements in a large trace. With
# numpy they are arrays of (start, end) rows. The sums are made one after the
# other (cumsum), as in the loops, so both ways give the same digits.

def _array(intervals):
    """Array of (start, end) rows of a list of intervals."""
    if isinstance(intervals, numpy.ndarray):
        return intervals
    return numpy.array([(item[0], item[1]) for item in intervals],
                       dtype=float).reshape(-1, 2)


def _sum(values):
    return float(numpy.cumsum(values)[-1]) if len(values) else 0.0


def merge(intervals):
    """Sorted union of intervals: (start, end) rows."""
    if numpy is not None:
        rows = _array(intervals)
        rows = rows[rows[:, 1] > rows[:, 0]]
        if not len(rows):
            return rows
        rows = rows[numpy.argsort(rows[:, 0], kind='stable')]
        last_end = numpy.maximum.accumulate(rows[:, 1])
        first = numpy.ones(len(rows), dtype=bool)
        first[1:] = rows[1:, 0] > last_end[:-1]
        last = numpy.append(first[1:], True)
        return numpy.column_stack((rows[first, 0], last_end[last]))
    merged = []
    for start, end in sorted((item[0], item[1]) for item in intervals):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            if end > merged[-1][1]:
                merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def _union(first, second):
    """Union of two lists of intervals."""
    if numpy is not None:
        return merge(numpy.concatenate((_array(first), _array(second))))
    return merge(list(first) + list(second))


def complement(merged, end):
    """Gaps of merged intervals in [0, end]."""
    if numpy is not None:
        merged = _array(merged)
        merged = merged[merged[:, 0] < end]
        starts = numpy.maximum(numpy.append(0.0, merged[:, 1]), 0.0)
        ends = numpy.append(merged[:, 0], end)
        gaps = ends > starts
        return numpy.column_stack((starts[gaps], ends[gaps]))
    gaps = []
    current = 0.0
    for start, stop in merged:
        if start >= end:
            break
        if start > current:
            gaps.append((current, start))
        current = max(current, stop)
    if current < end:
        gaps.append((current, end))
    return gaps


def overlap(first, second):
    """Length of the intersection of two lists of merged intervals."""
    if numpy is not None:
        first, second = _array(first), _array(second)
        # Intervals of second that touch each one of first: from low to high.
        low = numpy.searchsorted(second[:, 1], first[:, 0], side='right')
        high = numpy.searchsorted(second[:, 0], first[:, 1], side='left')
        count = numpy.maximum(high - low, 0)
        index = numpy.repeat(numpy.arange(len(first)), count)
        before = numpy.cumsum(count) - count
        other = numpy.arange(len(index)) - before[index] + low[index]
        return _sum(numpy.minimum(first[index, 1], second[other, 1])
                    - numpy.maximum(first[index, 0], second[other, 0]))
    total = 0.0
    i = j = 0
    while i < len(first) and j < len(second):
        start = max(first[i][0], second[j][0])
        end = min(first[i][1], second[j][1])
        if end > start:
            total += end - start
        if first[i][1] < second[j][1]:
            i += 1
        else:
            j += 1
    return total


def length(intervals):
    if numpy is not None:
        intervals = _array(intervals)
        return _sum(intervals[:, 1] - intervals[:, 0])
    return sum(end - start for start, end in intervals)


def task_of(thread_obj):
    """Process of a thread object: 'THREAD 1.2.3' -> 'THREAD 1.2'."""
    return thread_obj.rsplit('.', 1)[0]


def scan_host_calls(prv_file, codes, threads, scale=NS_PER_US):
    """Calls of the Host threads read from the .prv: {thread: [(start, end,
    code, value)]} in us.

    codes: events whose value is the call at its start and 0 at its end;
    threads: the Host thread objects ('THREAD a.t.th'); scale: units of the
    trace in one us. The records are put in time order (nsys2prv traces are
    not always in order); as in Paraver (Last Evt Val), a new call ends the
    previous one of the same event."""
    codes = [code for code in codes if code is not None]
    wanted = thread_keys(threads)
    if not codes or not wanted:
        return {}
    by_code = {str(int(code)).encode(): int(code) for code in codes}
    events = defaultdict(list)
    for key, time, fields in event_records(prv_file, codes):
        thread = wanted.get(key)
        if thread is None:
            continue
        for index in range(0, len(fields) - 1, 2):
            code = by_code.get(fields[index])
            if code is not None:
                events[(thread, code)].append(
                    (float(time), int(fields[index + 1])))

    calls = defaultdict(list)
    for (thread, code), records in events.items():
        # Stable: records of the same time keep the order of the file.
        records.sort(key=itemgetter(0))
        rows = calls[thread]
        start = value = None
        for time, new in records:
            if value and time > start:
                rows.append((start / scale, time / scale, code, value))
            start, value = time, new
    return {thread: rows for thread, rows in calls.items() if rows}


def gpu_time_split(busy_by_device, thread_devices, host_calls, host_threads,
                   runtime, group_of):
    """Time of each GPU: list of {'device', 'compute_us', 'comm_us',
    'idle_us', 'idle': {group: us}, 'busy': {group: us}}, in the order of
    busy_by_device; 'idle' and 'busy': the Host activity while the GPU is
    idle and while it works; 'hosts': number of Host threads of the GPU.

    busy_by_device: {device: (compute intervals, communication-only
    intervals)} in us; thread_devices: {GPU stream thread: device};
    host_calls: from scan_host_calls; host_threads: the Host thread of each
    process; runtime: elapsed time in us; group_of(code, value): group of a
    call (IDLE_GROUPS). 'idle' and 'busy' are None when the Host thread of a GPU is not
    known or no call of the Host threads was found."""
    host_of_task = {task_of(thread): thread for thread in host_threads}
    hosts_of_device = defaultdict(list)
    for thread, device in thread_devices.items():
        host = host_of_task.get(task_of(thread))
        if host is not None and host not in hosts_of_device[device]:
            hosts_of_device[device].append(host)

    # Union of the calls of each Host thread up to each group: the time of a
    # group is what it adds to the previous ones.
    covers = {}
    for host in host_threads:
        by_group = defaultdict(list)
        for start, end, code, value in host_calls.get(host, ()):
            by_group[group_of(code, value)].append((start, end))
        union = []
        covers[host] = []
        for group in IDLE_GROUPS:
            if by_group.get(group):
                union = _union(union, by_group[group])
            covers[host].append((group, union))

    def host_split(hosts, intervals):
        """Time of each group in the intervals, mean over the Hosts."""
        split = OrderedDict((group, 0.0) for group in (OUTSIDE,) + IDLE_GROUPS)
        total = length(intervals)
        for host in hosts:
            previous = 0.0
            last = None
            for group, union in covers[host]:
                # A group without calls has the union of the previous one.
                if union is not last:
                    covered = overlap(intervals, union)
                    split[group] += (covered - previous) / len(hosts)
                    previous, last = covered, union
            split[OUTSIDE] += (total - previous) / len(hosts)
        return split

    result = []
    for device, (compute, comm) in busy_by_device.items():
        busy = _union(compute, comm)
        gaps = complement(busy, runtime)
        idle = length(gaps)
        hosts = hosts_of_device.get(device) or []
        known = bool(hosts and host_calls)
        compute_us = length(merge(compute))
        result.append({
            'device': device,
            'compute_us': compute_us,
            'comm_us': max(0.0, length(busy) - compute_us),
            'idle_us': idle,
            'idle': host_split(hosts, gaps) if known else None,
            'busy': host_split(hosts, busy) if known else None,
            'hosts': len(hosts),
            'host_threads': list(hosts),
        })
    return result
