"""Make Dimemas draw the CPU bursts that come before the first event.

Dimemas 5.6.0 writes a CPU burst of a thread as Running in the simulated
trace only after the thread has processed an event of type != 0
(``first_event_arrived`` in Simulator/sched/schedule.c). The bursts before
that event are simulated, so the simulated runtime is correct, but no state
is written for them, and the useful time of the ideal simulation misses them.

Extrae traces have events (hardware counters) at the start of every thread,
so this does not happen in a complete trace. In a cut trace each thread
starts in the middle of a computation: its first burst, up to the first MPI
call, is lost, and the Serialization Efficiency is too low (Transfer too
high).

prv2dim turns every interval outside MPI into a CPU burst, whatever its
state, so the .dim alone does not say whether that first burst is
computation: a trace cut inside an MPI call starts with the rest of the call,
and some threads start in another state. The measured trace decides: only
the threads whose time before their first event is Running (state 1) in the
.prv are corrected.

``mark_first_bursts`` inserts, in the .dim written by prv2dim, one event
with value 0 just before the first such burst of each affected thread. The
event type is one that is not in the trace (.dim and .pcf) and that Dimemas
does not treat in a special way. In Dimemas an event of value 0 of a type
with no open module is a no-op (module_exit), so the only change in the
simulation is that the bursts are drawn Running. The bursts inside the
initial idle block of prv2dim (event type 0, values 1 and 0) are drawn Idle
by Dimemas whatever the event; they are not counted.

When no thread is affected the .dim is left untouched (byte-identical).
"""

import os
import re

# Event type used as the "first event". When the trace already uses it, the
# next lower free type is taken.
FIRST_EVENT_TYPE = 99999999

# Event types (and ranges) that Dimemas or BasicAnalysis treat specially.
_RESERVED_TYPES = {0, 6998, 6999, 7001, 7003}
_RESERVED_RANGES = (
    (40000000, 40999999),   # Extrae internal (trace init, flushing, I/O)
    (50000000, 50999999),   # MPI calls (read by the BasicAnalysis cfgs)
    (60000000, 69999999),   # OpenMP, CUDA, OpenCL
    (70000000, 89999999),   # MPI caller and caller line
)

_HEADER_OFFSET_RE = re.compile(rb'^(#DIMEMAS:".*":\d+,)(\d+)(:)')


def _is_reserved(event_type):
    if event_type in _RESERVED_TYPES:
        return True
    return any(low <= event_type <= high for low, high in _RESERVED_RANGES)


def pcf_event_types(pcf_path):
    """Event types declared in a Paraver .pcf (empty set if not readable)."""
    types = set()
    try:
        with open(pcf_path, errors='replace') as pcf:
            in_types = False
            for line in pcf:
                stripped = line.strip()
                if stripped == 'EVENT_TYPE':
                    in_types = True
                    continue
                if not stripped or stripped == 'VALUES':
                    in_types = False
                    continue
                if in_types:
                    fields = stripped.split()
                    if len(fields) >= 2 and fields[1].isdigit():
                        types.add(int(fields[1]))
    except OSError:
        pass
    return types


def choose_event_type(used_types):
    """First free, non-reserved event type from FIRST_EVENT_TYPE down."""
    candidate = FIRST_EVENT_TYPE
    while candidate in used_types or _is_reserved(candidate):
        candidate -= 1
    return candidate


def scan_dim(dim_path):
    """Find the threads whose CPU time before their first event is lost.

    Returns (insert_at, lost, used_types):
      insert_at: {line number: (task, thread)} of the first burst > 0 of each
                 affected thread (outside the initial idle block, before any
                 event of type != 0);
      lost:      {(task, thread): seconds of CPU time before the first event};
      used_types: event types present in the .dim.
    """
    seen_event = set()
    idle_open = set()
    insert_at = {}
    lost = {}
    used_types = set()
    with open(dim_path, 'rb') as dim:
        for number, line in enumerate(dim):
            if line.startswith(b'20:'):
                fields = line.split(b':')
                if len(fields) < 5:
                    continue
                key = (fields[1], fields[2])
                event_type = int(fields[3])
                used_types.add(event_type)
                if event_type == 0:
                    if int(fields[4]) != 0:
                        idle_open.add(key)
                    else:
                        idle_open.discard(key)
                else:
                    seen_event.add(key)
            elif line.startswith(b'1:'):
                fields = line.split(b':')
                if len(fields) < 4:
                    continue
                key = (fields[1], fields[2])
                if key in seen_event or key in idle_open:
                    continue
                duration = float(fields[3])
                if duration <= 0.0:
                    continue
                if key not in lost:
                    insert_at[number] = key
                    lost[key] = 0.0
                lost[key] += duration
    return insert_at, lost, used_types


RUNNING_STATE = 1


def prv_time_before_first_event(prv_path):
    """Per thread of the .prv, the time before its first event.

    Returns {(task, thread): (running, total)} in seconds, with task and
    thread 0-based as in the .dim: total is the time from the start of the
    trace to the first event of the thread (type != 0), running the part of
    it in the Running state. A thread without events gets the Running time of
    the whole trace. The trace is read only until every thread has had its
    first event (records are sorted by time).
    """
    def key(fields):
        return (str(int(fields[3]) - 1).encode(), str(int(fields[4]) - 1).encode())

    with open(prv_path, 'rb') as prv:
        header = prv.readline()
        threads = _prv_thread_count(header)
        first_event = {}
        running = {}
        for line in prv:
            if line.startswith(b'2:'):
                fields = line.split(b':')
                thread = key(fields)
                if thread in first_event:
                    continue
                types = fields[6::2]
                if any(int(event_type) != 0 for event_type in types):
                    first_event[thread] = int(fields[5])
                    if threads and len(first_event) >= threads:
                        break
            elif line.startswith(b'1:'):
                fields = line.split(b':')
                thread = key(fields)
                if thread in first_event:
                    continue
                if int(fields[7]) == RUNNING_STATE:
                    running.setdefault(thread, []).append(
                        (int(fields[5]), int(fields[6])))
    result = {}
    for thread in set(first_event) | set(running):
        intervals = running.get(thread, [])
        total = first_event.get(thread)
        if total is None:
            total = max((end for _, end in intervals), default=0)
        # Only the Running time before the first event counts (a Running
        # record can start at the first event or continue after it).
        run = sum(max(0, min(end, total) - begin) for begin, end in intervals)
        result[thread] = (run / 1e9, total / 1e9)
    return result


def _prv_thread_count(header):
    """Number of threads of application 1 in a .prv header (0 if unknown)."""
    match = re.search(rb'\):\d+:(\d+)\(([^)]*)\)', header)
    if not match:
        return 0
    try:
        return sum(int(part.split(b':')[0]) for part in match.group(2).split(b','))
    except ValueError:
        return 0


def _rewrite(dim_path, out_path, insert_at, event_type):
    """Write the .dim with the events inserted and the offsets moved.

    The "s:" lines at the end give, per task, the byte offset of the first
    record of each of its threads ("s:task:offset_thread0:offset_thread1...")
    and the header gives the offset of the "s:" lines. Each offset is moved to
    the new position of the record it pointed to, or to the inserted event
    when the event goes just before that record.
    """
    with open(dim_path, 'rb') as src:
        header = src.readline()
        match = _HEADER_OFFSET_RE.match(header)
        if not match:
            raise ValueError('unexpected .dim header: {!r}'.format(header[:80]))
        src.seek(int(match.group(2)))
        offset_lines = []
        for line in src:
            if not line.startswith(b's:'):
                raise ValueError('unexpected .dim offset line: {!r}'.format(
                    line[:80]))
            fields = line.rstrip(b'\n').split(b':')
            offset_lines.append((fields[1], [int(value) for value in fields[2:]]))
    targets = {offset for _, offsets in offset_lines for offset in offsets}

    moved = {}
    with open(dim_path, 'rb') as src, open(out_path, 'wb') as dst:
        src.readline()
        dst.write(header)
        old_position = position = len(header)
        # Line numbers in insert_at count the header as line 0.
        for number, line in enumerate(src, start=1):
            if line.startswith(b's:'):
                break
            if old_position in targets:
                moved[old_position] = position
            if number in insert_at:
                task, thread = insert_at[number]
                event = b'20:' + task + b':' + thread + b':' + \
                    str(event_type).encode() + b':0\n'
                dst.write(event)
                position += len(event)
            dst.write(line)
            position += len(line)
            old_position += len(line)
        offsets_start = position
        for task, offsets in offset_lines:
            dst.write(b's:' + task + b':' + b':'.join(
                str(moved[offset]).encode() for offset in offsets) + b'\n')

    # The header holds the offset of the "s:" lines, padded with spaces.
    new_header = match.group(1) + str(offsets_start).encode() + match.group(3) + \
        header[match.end():]
    if len(new_header) != len(header):
        # Keep the header length (the offsets count it): adjust the padding.
        trimmed = new_header.rstrip(b'\n').rstrip(b' ')
        padding = len(header) - 1 - len(trimmed)
        if padding >= 0:
            new_header = trimmed + b' ' * padding + b'\n'
    if len(new_header) != len(header):
        raise ValueError('no room in the .dim header for the new offset')
    with open(out_path, 'r+b') as dst:
        dst.write(new_header)


# A thread is corrected when at least this share of the time before its
# first event is Running in the measured trace.
RUNNING_SHARE = 0.5


def mark_first_bursts(dim_path, pcf_path=None, prv_path=None):
    """Insert a first event before the bursts Dimemas would not draw.

    With prv_path, only the threads whose time before the first event is
    mostly Running in the measured trace are corrected. Returns a dict with
    'threads' (corrected threads), 'max_lost' (seconds), 'max_thread'
    ((task, thread), 0-based as in the .dim), 'event_type' and 'skipped'
    (threads left as they are because that time is not computation), or
    None when no thread is corrected (the .dim is not changed).
    """
    insert_at, lost, used_types = scan_dim(dim_path)
    skipped = 0
    if insert_at and prv_path:
        measured = prv_time_before_first_event(prv_path)
        for number, thread in list(insert_at.items()):
            running, total = measured.get(thread, (0.0, 0.0))
            if total <= 0.0 or running < RUNNING_SHARE * total:
                del insert_at[number]
                del lost[thread]
                skipped += 1
    if not insert_at:
        return None
    if pcf_path:
        used_types |= pcf_event_types(pcf_path)
    event_type = choose_event_type(used_types)

    tmp_path = dim_path + '.first-event.tmp'
    try:
        _rewrite(dim_path, tmp_path, insert_at, event_type)
        os.replace(tmp_path, dim_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    max_thread = max(lost, key=lost.get)
    return {
        'threads': len(lost),
        'max_lost': lost[max_thread],
        'max_thread': tuple(int(value) for value in max_thread),
        'event_type': event_type,
        'skipped': skipped,
    }
