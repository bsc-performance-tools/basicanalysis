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

import gzip
from collections import OrderedDict, defaultdict

NS_PER_US = 1000.0

# Parts of the idle time. A moment in two calls at once (a CUDA call made
# inside an MPI call) counts in the first one of this order.
IDLE_GROUPS = ('mpi', 'launch', 'sync', 'memory', 'graph', 'other')
OUTSIDE = 'outside'


def merge(intervals):
    """Sorted union of intervals, as a list of (start, end)."""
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


def complement(merged, end):
    """Gaps of merged intervals in [0, end]."""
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
    codes = {str(int(code)) for code in codes if code is not None}
    wanted = {tuple(thread.split(' ', 1)[1].split('.')): thread
              for thread in threads}
    if not codes or not wanted:
        return {}
    markers = [':' + code + ':' for code in codes]
    events = defaultdict(list)
    opener = gzip.open if prv_file.endswith('.gz') else open
    with opener(prv_file, 'rt') as prv:
        for line in prv:
            if not line.startswith('2:'):
                continue
            head = line.split(':', 6)
            thread = wanted.get(tuple(head[2:5]))
            if thread is None or not any(mark in line for mark in markers):
                continue
            fields = head[6].rstrip().split(':')
            time = float(head[5])
            for index in range(0, len(fields) - 1, 2):
                if fields[index] in codes:
                    events[(thread, fields[index])].append(
                        (time, int(fields[index + 1])))

    calls = defaultdict(list)
    for (thread, code), records in events.items():
        # Stable: records of the same time keep the order of the file.
        records.sort(key=lambda record: record[0])
        start = value = None
        for time, new in records:
            if value and time > start:
                calls[thread].append((start / scale, time / scale,
                                      int(code), value))
            start, value = time, new
    return dict(calls)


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
                union = merge(union + by_group[group])
            covers[host].append((group, union))

    def host_split(hosts, intervals):
        """Time of each group in the intervals, mean over the Hosts."""
        split = OrderedDict((group, 0.0) for group in (OUTSIDE,) + IDLE_GROUPS)
        total = length(intervals)
        for host in hosts:
            previous = 0.0
            for group, union in covers[host]:
                covered = overlap(intervals, union)
                split[group] += (covered - previous) / len(hosts)
                previous = covered
            split[OUTSIDE] += (total - previous) / len(hosts)
        return split

    result = []
    for device, (compute, comm) in busy_by_device.items():
        busy = merge(list(compute) + list(comm))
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
        })
    return result
