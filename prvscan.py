"""Fast reading of the records of a .prv trace.

Reading a large trace line by line in Python is slow. The trace is read in
blocks, and only the records needed are searched in each block; the other
lines are never split or converted. Only one block is in
memory at a time, so the memory does not depend on the size of the trace.
"""

import gzip

BLOCK_BYTES = 16 * 1024 * 1024


def record_blocks(prv_file, block_bytes=BLOCK_BYTES):
    """Blocks of bytes with whole records of the trace (.prv or .prv.gz).

    Each block starts and ends with a new line, so the expression of a
    record can start with '\\n' (much faster than '^'). The first block also
    has the header."""
    opener = gzip.open if prv_file.endswith('.gz') else open
    with opener(prv_file, 'rb') as prv:
        rest = b'\n'
        while True:
            data = prv.read(block_bytes)
            if not data:
                break
            data = rest + data
            end = data.rfind(b'\n')
            # The new line is the end of this block and the start of the next.
            rest = data[end:]
            if end > 0:
                yield data[:end + 1]
        if len(rest) > 1:
            yield rest + b'\n'


def event_records(prv_file, codes):
    """Event records of the trace with at least one of the event codes, in the
    order of the file: (thread, time, events), with the thread 'a:t:th' and
    the time as bytes, and events the list [code, value, code, value...] of
    the record, as bytes.

    The codes are searched in the text of the block, and only the lines with
    one of them are read. A value equal to a code is found too: the caller
    must look at the codes of the events."""
    marks = [':{}:'.format(code).encode()
             for code in sorted({int(code) for code in codes})]
    for block in record_blocks(prv_file):
        find, rfind = block.find, block.rfind
        starts = set()
        for mark in marks:
            at = find(mark)
            while at >= 0:
                starts.add(rfind(b'\n', 0, at) + 1)
                at = find(mark, find(b'\n', at))
        for start in sorted(starts):
            # 2:cpu:appl:task:thread:time:code:value[:code:value...]
            if block.startswith(b'2:', start):
                fields = block[start:find(b'\n', start)].split(b':', 6)
                yield (b':'.join(fields[2:5]), fields[5],
                       fields[6].split(b':'))


def thread_keys(threads):
    """{thread as in event_records: thread object}, for the thread objects
    'THREAD a.t.th'."""
    return {thread.split(' ', 1)[1].replace('.', ':').encode(): thread
            for thread in threads}
