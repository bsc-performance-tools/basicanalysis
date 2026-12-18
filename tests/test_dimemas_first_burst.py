"""Dimemas does not draw the CPU bursts before the first event of a thread.

dimemasdim.mark_first_bursts inserts one event (value 0, a type absent from
the trace) before the first such burst, and recomputes the .dim offsets.
"""

import os
import shutil
import tempfile
import unittest

from dimemasdim import (
    FIRST_EVENT_TYPE,
    _is_reserved,
    choose_event_type,
    mark_first_bursts,
    pcf_event_types,
    prv_time_before_first_event,
    scan_dim,
)


def read(path, mode='r'):
    with open(path, mode) as f:
        return f.read()


def write_dim(path, tasks):
    """Write a .dim with correct offsets. tasks: list of record lists."""
    # As prv2dim: the header is padded with spaces at the end of the line.
    count = len(tasks)
    ones = ','.join('1' for _ in tasks)

    def header_template_format(offset):
        text = '#DIMEMAS:"t.dim":1,{}:{}({}),0,0,0'.format(offset, count, ones)
        return text + ' ' * (60 - len(text)) + '\n'

    header_len = len(header_template_format(0))
    body, offsets, position = [], [], header_len
    body.append('d:1:1:{}\n'.format(count))
    position += len(body[-1])
    for records in tasks:
        offsets.append(position)
        for record in records:
            body.append(record + '\n')
            position += len(body[-1])
    header = header_template_format(position)
    assert len(header) == header_len
    with open(path, 'w') as dim:
        dim.write(header)
        dim.writelines(body)
        for task, offset in enumerate(offsets):
            dim.write('s:{}:{}\n'.format(task, offset))


def check_offsets(test, path):
    """The header and the s: lines must point to the right bytes."""
    data = read(path, 'rb')
    header = data.split(b'\n', 1)[0]
    s_offset = int(header.split(b',', 1)[1].split(b':', 1)[0])
    test.assertTrue(data[s_offset:].startswith(b's:0:'))
    for line in data[s_offset:].decode().splitlines():
        _, task, *offsets = line.split(':')
        for thread, offset in enumerate(offsets):
            record = data[int(offset):].split(b'\n', 1)[0].decode()
            test.assertEqual(record.split(':')[1:3], [task, str(thread)],
                             record)


def write_threaded_dim(path, tasks):
    """tasks: list of tasks, each a list of per-thread record lists."""
    count = len(tasks)
    threads = ','.join(str(len(t)) for t in tasks)

    def header(offset):
        text = '#DIMEMAS:"t.dim":1,{}:{}({}),0,0,0'.format(offset, count, threads)
        return text + ' ' * (70 - len(text)) + '\n'

    position = len(header(0))
    body, s_lines = [], []
    for number, thread_records in enumerate(tasks):
        offsets = []
        for records in thread_records:
            offsets.append(position)
            for record in records:
                body.append(record + '\n')
                position += len(body[-1])
        s_lines.append('s:{}:{}\n'.format(number, ':'.join(map(str, offsets))))
    with open(path, 'w') as dim:
        dim.write(header(position))
        dim.writelines(body)
        dim.writelines(s_lines)


# Thread 1 of each task: prv2dim initial idle block, then the records.
CUT_TASK = [
    '1:{t}:0:0.000000000', '20:{t}:0:0:1', '1:{t}:0:0.000000000',
    '20:{t}:0:0:0', '1:{t}:0:4.334080910', '20:{t}:0:50000001:4',
    '1:{t}:0:0.000010000', '20:{t}:0:50000001:0', '1:{t}:0:1.500000000',
]
COMPLETE_TASK = [
    '1:{t}:0:0.000000000', '20:{t}:0:0:1', '1:{t}:0:0.000367114',
    '20:{t}:0:0:0', '20:{t}:0:42000050:0', '1:{t}:0:0.078268568',
    '20:{t}:0:50000003:19', '1:{t}:0:0.000020000', '20:{t}:0:50000003:0',
]


def task(template, number):
    return [record.format(t=number) for record in template]


def write_prv(path, first_state, first_burst_ns=4334080910, tasks=2):
    """A .prv where each task starts in first_state until its first event."""
    threads = ','.join('1:{}'.format(t + 1) for t in range(tasks))
    lines = ['#Paraver (03/12/26 at 10:50):9000000000_ns:1({}):1:{}({}),0'
             .format(tasks, tasks, threads)]
    for t in range(1, tasks + 1):
        lines.append('1:1:1:{t}:1:0:{e}:{s}'.format(t=t, e=first_burst_ns,
                                                   s=first_state))
    for t in range(1, tasks + 1):
        # A Running record that starts at the first event, then the event.
        lines.append('1:1:1:{t}:1:{e}:{f}:1'.format(
            t=t, e=first_burst_ns, f=first_burst_ns + 1000))
        lines.append('2:1:1:{t}:1:{e}:50000001:{v}'.format(
            t=t, e=first_burst_ns, v=0 if first_state != 1 else 4))
    with open(path, 'w') as prv:
        prv.write('\n'.join(lines) + '\n')


class FirstBurstTest(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.dim = os.path.join(self.dir, 't.dim')

    def tearDown(self):
        shutil.rmtree(self.dir)

    def test_complete_trace_is_not_changed(self):
        write_dim(self.dim, [task(COMPLETE_TASK, 0), task(COMPLETE_TASK, 1)])
        before = read(self.dim, 'rb')
        self.assertIsNone(mark_first_bursts(self.dim))
        self.assertEqual(read(self.dim, 'rb'), before)

    def test_idle_block_burst_is_not_counted(self):
        # The 0.000367 s inside the initial idle block is drawn Idle anyway.
        write_dim(self.dim, [task(COMPLETE_TASK, 0)])
        insert_at, lost, _ = scan_dim(self.dim)
        self.assertEqual(insert_at, {})
        self.assertEqual(lost, {})

    def test_cut_trace_gets_one_event_per_thread(self):
        write_dim(self.dim, [task(CUT_TASK, 0), task(CUT_TASK, 1)])
        result = mark_first_bursts(self.dim)
        self.assertEqual(result['threads'], 2)
        self.assertAlmostEqual(result['max_lost'], 4.33408091)
        self.assertEqual(result['event_type'], FIRST_EVENT_TYPE)

        lines = read(self.dim).splitlines()
        for number in ('0', '1'):
            records = [l for l in lines if l.split(':')[1:2] == [number]
                       and not l.startswith(('d:', 's:'))]
            # The event comes just before the first burst, after the idle
            # block, and only once.
            index = records.index('20:{}:0:99999999:0'.format(number))
            self.assertEqual(records[index - 1], '20:{}:0:0:0'.format(number))
            self.assertEqual(records[index + 1],
                             '1:{}:0:4.334080910'.format(number))
            self.assertEqual(
                sum(1 for r in records if ':99999999:' in r), 1)
        check_offsets(self, self.dim)

    def test_only_affected_threads_change(self):
        write_dim(self.dim, [task(COMPLETE_TASK, 0), task(CUT_TASK, 1)])
        result = mark_first_bursts(self.dim)
        self.assertEqual(result['threads'], 1)
        self.assertEqual(result['max_thread'], (1, 0))
        text = read(self.dim)
        self.assertNotIn('20:0:0:99999999:0', text)
        self.assertIn('20:1:0:99999999:0', text)
        check_offsets(self, self.dim)

    def test_measured_running_is_corrected(self):
        # Cut inside a computation: Running (1) up to the first MPI call.
        write_dim(self.dim, [task(CUT_TASK, 0), task(CUT_TASK, 1)])
        prv = os.path.join(self.dir, 't.prv')
        write_prv(prv, first_state=1)
        result = mark_first_bursts(self.dim, prv_path=prv)
        self.assertEqual(result['threads'], 2)
        self.assertEqual(result['skipped'], 0)

    def test_cut_inside_mpi_is_not_changed(self):
        # Cut inside MPI_Waitall (state 8): the first burst of the .dim is
        # the rest of the call, not computation.
        write_dim(self.dim, [task(CUT_TASK, 0), task(CUT_TASK, 1)])
        before = read(self.dim, 'rb')
        prv = os.path.join(self.dir, 't.prv')
        write_prv(prv, first_state=8)
        self.assertIsNone(mark_first_bursts(self.dim, prv_path=prv))
        self.assertEqual(read(self.dim, 'rb'), before)

    def test_running_after_the_first_event_is_not_counted(self):
        prv = os.path.join(self.dir, 't.prv')
        write_prv(prv, first_state=8)
        measured = prv_time_before_first_event(prv)
        self.assertEqual(measured[(b'0', b'0')], (0.0, 4.33408091))
        write_prv(prv, first_state=1)
        measured = prv_time_before_first_event(prv)
        self.assertEqual(measured[(b'1', b'0')], (4.33408091, 4.33408091))

    def test_offsets_of_every_thread_are_moved(self):
        # MPI+OpenMP: the offset line holds one offset per thread.
        worker = ['1:{t}:1:0.020000000', '20:{t}:1:60000001:1',
                  '1:{t}:1:0.500000000', '20:{t}:1:60000001:0']
        tasks = []
        for number in range(2):
            master = task(CUT_TASK, number)
            tasks.append([master, [r.format(t=number) for r in worker]])
        write_threaded_dim(self.dim, tasks)
        check_offsets(self, self.dim)
        result = mark_first_bursts(self.dim)
        # The master and the worker of each task start before any event.
        self.assertEqual(result['threads'], 4)
        check_offsets(self, self.dim)
        text = read(self.dim)
        self.assertIn('20:1:1:99999999:0\n1:1:1:0.020000000', text)

    def test_existing_event_type_is_not_reused(self):
        records = task(CUT_TASK, 0) + ['20:0:0:99999999:7']
        pcf = os.path.join(self.dir, 't.pcf')
        with open(pcf, 'w') as f:
            f.write('EVENT_TYPE\n0    99999998    User event\n\n')
        write_dim(self.dim, [records])
        result = mark_first_bursts(self.dim, pcf)
        self.assertEqual(result['event_type'], 99999997)
        self.assertIn('20:0:0:99999997:0', read(self.dim))
        check_offsets(self, self.dim)

    def test_reserved_types_are_skipped(self):
        self.assertEqual(choose_event_type({FIRST_EVENT_TYPE}),
                         FIRST_EVENT_TYPE - 1)
        self.assertEqual(choose_event_type({99999999, 99999998}), 99999997)
        for reserved in (0, 6999, 7001, 40000003, 50000001, 60000001,
                         63000006, 64000000, 70000001, 89999999):
            self.assertTrue(_is_reserved(reserved), reserved)
        self.assertFalse(_is_reserved(59999999))
        self.assertFalse(_is_reserved(FIRST_EVENT_TYPE))

    def test_pcf_event_types(self):
        pcf = os.path.join(self.dir, 'a.pcf')
        with open(pcf, 'w') as f:
            f.write('STATES\n1 Running\n\nEVENT_TYPE\n'
                    '0    50000001    MPI Point-to-point\n'
                    '9    42000050    PAPI_TOT_INS\n'
                    'VALUES\n0 End\n1 MPI_Send\n\n'
                    'EVENT_TYPE\n0    1000    user\n')
        self.assertEqual(pcf_event_types(pcf), {50000001, 42000050, 1000})
        self.assertEqual(pcf_event_types(os.path.join(self.dir, 'no.pcf')),
                         set())


if __name__ == '__main__':
    unittest.main()
