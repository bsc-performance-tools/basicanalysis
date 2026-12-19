"""Fast reading of the records of a .prv trace.

Reading a large trace line by line in Python is slow. The trace is read in
blocks, and a regular expression finds in each block only the records
needed; the other lines are never split or converted. Only one block is in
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
