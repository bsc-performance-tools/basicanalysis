"""Device communication breakdown of nsys2prv traces (Complementary Metrics,
section "Where the Device Communication Time Goes").

The ring case (1 GEMM per send/recv) is the reference: per iteration each of
the N GPUs does N-1 SendRecv steps, so 4 GPUs -> 3 steps and 16 GPUs -> 15
steps per iteration; the section must give these counts per GPU and the mean
duration of each step."""

import csv
import os
import tempfile
import unittest

import gpuassessment
from gpuassessment import (create_device_comm_breakdown, device_comm_by_name,
                           print_device_comm_breakdown_csv)

NCCL = {46: 'ncclDevKernel_SendRecv', 44: 'ncclDevKernel_AllReduce_Sum_f32_RING_LL'}
MEMORY = {40: 'CUDA memcpy Device-to-Host', 42: 'CUDA memset'}


def ring_rows(gpus, iterations, step_us):
    """NCCL SendRecv rows of a ring: per GPU stream, (gpus-1) steps per
    iteration, one after the other."""
    rows = []
    for gpu in range(gpus):
        thread = 'THREAD 1.{}.2'.format(gpu + 1)
        start = 0.0
        for _ in range(iterations * (gpus - 1)):
            rows.append((thread, start, start + step_us, 46.0))
            start += 2 * step_us
    return rows


def streams(gpus):
    return {'THREAD 1.{}.2'.format(g + 1): (1, g) for g in range(gpus)}


class DeviceCommByNameTests(unittest.TestCase):

    def test_ring_counts_and_time(self):
        result = device_comm_by_name(streams(4), nccl_rows=ring_rows(4, 10, 400.0),
                                     nccl_names=NCCL)
        entry = result['ncclDevKernel_SendRecv']
        self.assertEqual(entry['type'], 'nccl')
        self.assertEqual(entry['count'], 4 * 10 * 3)
        self.assertAlmostEqual(entry['time_us'], 4 * 10 * 3 * 400.0)

    def test_rows_outside_streams_are_left_out(self):
        rows = [('THREAD 1.1.2', 0.0, 10.0, 46.0),
                ('THREAD 1.1.1', 0.0, 10.0, 46.0)]  # Host thread
        result = device_comm_by_name(streams(1), nccl_rows=rows, nccl_names=NCCL)
        self.assertEqual(result['ncclDevKernel_SendRecv']['count'], 1)

    def test_unnamed_nccl_value_keeps_its_value(self):
        result = device_comm_by_name(
            streams(1), nccl_rows=[('THREAD 1.1.2', 0.0, 5.0, 77.0)],
            nccl_names=NCCL)
        self.assertIn('NCCL kernel 77', result)

    def test_only_memory_operations_and_comm_kernels(self):
        result = device_comm_by_name(
            streams(1),
            memcpy_rows=[('THREAD 1.1.2', 0.0, 2.0, 40.0),
                         ('THREAD 1.1.2', 3.0, 4.0, 42.0),
                         ('THREAD 1.1.2', 5.0, 9.0, 99.0)],  # not a memory op
            memory_names=MEMORY,
            comm_kernel_rows=[('THREAD 1.1.2', 10.0, 70.0, 49.0)],
            comm_kernel_names={49: 'vectorized_elementwise_kernel'})
        self.assertEqual(list(result), ['CUDA memcpy Device-to-Host',
                                        'CUDA memset',
                                        'vectorized_elementwise_kernel'])
        self.assertEqual(result['vectorized_elementwise_kernel']['type'],
                         'comm_kernel')
        self.assertAlmostEqual(
            result['vectorized_elementwise_kernel']['time_us'], 60.0)

    def test_sizes_of_the_copies(self):
        # Extrae: the operation is the call; the copy gives its direction.
        # Copies of 4 B (10 us) and one of 32 MB (5 ms); a copy without a
        # communication keeps the name of the call.
        rows = [('THREAD 1.1.2', 100.0 * k, 100.0 * k + 10.0, 3.0)
                for k in range(9)]
        rows.append(('THREAD 1.1.2', 1000.0, 6000.0, 3.0))
        rows.append(('THREAD 1.1.2', 7000.0, 7001.0, 3.0))
        sizes = {'THREAD 1.1.2': (
            [100.0 * k + 10.0 for k in range(9)] + [1000.0],
            [(4, 'd2h')] * 9 + [(32 << 20, 'h2d')])}
        result = device_comm_by_name(
            streams(1), memcpy_rows=rows, memory_names={3: 'cudaMemcpy'},
            memcpy_sizes=sizes)
        self.assertEqual(sorted(result), [
            'cudaMemcpy', 'cudaMemcpy (Device-to-Host)',
            'cudaMemcpy (Host-to-Device)'])
        d2h = result['cudaMemcpy (Device-to-Host)']
        self.assertEqual((d2h['count'], d2h['sized'], d2h['bytes']),
                         (9, 9, 36.0))
        self.assertEqual(d2h['ranges'][0], [9, 90.0, 36.0])
        self.assertEqual(result['cudaMemcpy (Host-to-Device)']['ranges'][5],
                         [1, 5000.0, float(32 << 20)])
        self.assertNotIn('sized', result['cudaMemcpy'])
        rows = create_device_comm_breakdown(
            {'device_comm_by_name': {'t': result},
             'count_devices': {'t': 1.0}, 'runtime': {'t': 1e4}}, ['t'])
        entry = [row for row in rows if row['operation']
                 == 'cudaMemcpy (Device-to-Host)'][0]['traces']['t']
        # All equal: the median is the value (within the minimum and the
        # maximum).
        self.assertAlmostEqual(entry['median_us'], 10.0)
        self.assertAlmostEqual(entry['size_median'], 4.0)
        self.assertEqual(entry['size_max'], 4.0)

    def test_histogram_median(self):
        histogram = {}
        for value in [1.0] * 5 + [1000.0] * 4:
            gpuassessment.histogram_add(histogram, value)
        self.assertAlmostEqual(gpuassessment.histogram_median(histogram),
                               1.0, delta=0.1)
        for value in [1000.0] * 2:
            gpuassessment.histogram_add(histogram, value)
        self.assertAlmostEqual(gpuassessment.histogram_median(histogram),
                               1000.0, delta=100.0)
        self.assertIsNone(gpuassessment.histogram_median([]))
        self.assertEqual([gpuassessment.size_range_index(size) for size in
                          (0, 255, 256, 4096, 1 << 20, 16 << 20, 1 << 40)],
                         [0, 0, 1, 2, 4, 5, 5])

    def test_split_outside_and_overlap(self):
        # SendRecv 0-100 and 200-300 us, compute 50-250: 50 + 50 us outside.
        # memset on two streams at once: 10 us of the GPU, 20 us added.
        two = {'THREAD 1.1.2': 'd', 'THREAD 1.1.3': 'd'}
        result = device_comm_by_name(
            two, nccl_rows=[('THREAD 1.1.2', 0.0, 100.0, 46.0),
                            ('THREAD 1.1.2', 200.0, 300.0, 46.0)],
            nccl_names=NCCL,
            memcpy_rows=[('THREAD 1.1.2', 400.0, 410.0, 42.0),
                         ('THREAD 1.1.3', 400.0, 410.0, 42.0)],
            memory_names=MEMORY, useful_by_device={'d': [(50.0, 250.0)]})
        sendrecv = result['ncclDevKernel_SendRecv']
        self.assertAlmostEqual(sendrecv['time_us'], 200.0)
        self.assertAlmostEqual(sendrecv['outside_us'], 100.0)
        self.assertAlmostEqual(sendrecv['overlap_us'], 100.0)
        self.assertAlmostEqual(result['CUDA memset']['time_us'], 20.0)
        self.assertAlmostEqual(result['CUDA memset']['outside_us'], 10.0)

    def test_extrae_transfers_take_the_name_of_their_event(self):
        import extraegpu
        rows = [('THREAD 1.1.2', 10.0, 20.0, 17.0),
                ('THREAD 1.1.2', 30.0, 40.0, 17.0),
                ('THREAD 1.2.2', 10.0, 20.0, 17.0)]
        events = {'THREAD 1.1.2': ([10.004, 20.0, 30.0, 40.0],
                                   [3.0, 0.0, 7.0, 0.0])}
        self.assertEqual([row[3] for row in extraegpu._named_transfers(
            rows, events)], [3.0, 7.0, 0.5])

    def test_extrae_transfer_events_out_of_order(self):
        # SIESTA 8N: the records of a stream are not always in time order.
        # Paired in the order of the file, the copy at 100 us lost its name.
        import extraegpu
        prv = ('#Paraver (01/01/26 at 00:00):1000_ns:1(1):1:1(2:1)\n'
               '2:1:1:1:2:100000:63000001:4:63000004:2850816\n'
               '2:1:1:1:2:50000:63000001:3\n'
               '2:1:1:1:2:60000:63000001:0\n'
               '2:1:1:1:2:170000:63000001:0\n'
               '2:1:1:1:1:100000:63000001:9\n')    # Host row: left out
        with tempfile.NamedTemporaryFile('w', suffix='.prv') as f:
            f.write(prv)
            f.flush()
            events = extraegpu._transfer_events(f.name, 63000001,
                                                {'THREAD 1.1.2': 'D1'})
        self.assertEqual(events, {'THREAD 1.1.2': (
            [50.0, 60.0, 100.0, 170.0], [3.0, 0.0, 4.0, 0.0])})
        rows = [('THREAD 1.1.2', 50.0, 60.0, 17.0),
                ('THREAD 1.1.2', 100.0, 170.0, 17.0),
                ('THREAD 1.1.2', 180.0, 190.0, 17.0)]
        self.assertEqual([row[3] for row in extraegpu._named_transfers(
            rows, events)], [3.0, 4.0, 0.5])

    def test_nothing_without_rows(self):
        self.assertEqual(device_comm_by_name(streams(2)), {})


class DeviceCommBreakdownTests(unittest.TestCase):

    def raw(self):
        small = device_comm_by_name(
            streams(4), nccl_rows=ring_rows(4, 10, 400.0), nccl_names=NCCL,
            memcpy_rows=[('THREAD 1.1.2', 0.0, 1.0, 42.0)], memory_names=MEMORY)
        large = device_comm_by_name(
            streams(16), nccl_rows=ring_rows(16, 10, 2000.0), nccl_names=NCCL)
        return {
            'device_comm_by_name': {'4.prv': small, '16.prv': large},
            'count_devices': {'4.prv': 4, '16.prv': 16},
            'runtime': {'4.prv': 20000.0, '16.prv': 320000.0},
        }

    def test_steps_per_gpu_and_mean(self):
        rows = create_device_comm_breakdown(self.raw(), ['4.prv', '16.prv'])
        sendrecv = rows[0]
        self.assertEqual(sendrecv['operation'], 'ncclDevKernel_SendRecv')
        self.assertAlmostEqual(sendrecv['traces']['4.prv']['calls_per_gpu'], 30.0)
        self.assertAlmostEqual(sendrecv['traces']['16.prv']['calls_per_gpu'], 150.0)
        self.assertAlmostEqual(sendrecv['traces']['4.prv']['mean_us'], 400.0)
        self.assertAlmostEqual(sendrecv['traces']['16.prv']['mean_us'], 2000.0)
        # Ratios to the first execution: 5x the calls, 5x the duration.
        self.assertIsNone(sendrecv['traces']['4.prv']['calls_ratio'])
        self.assertAlmostEqual(sendrecv['traces']['16.prv']['calls_ratio'], 5.0)
        self.assertAlmostEqual(sendrecv['traces']['16.prv']['mean_ratio'], 5.0)
        # 30 x 400 us of 20000 us per GPU = 60 %.
        self.assertAlmostEqual(sendrecv['traces']['4.prv']['pct'], 60.0)

    def test_nccl_before_memory(self):
        rows = create_device_comm_breakdown(self.raw(), ['4.prv', '16.prv'])
        self.assertEqual([row['type'] for row in rows], ['nccl', 'memory'])
        self.assertNotIn('16.prv', rows[1]['traces'])

    def test_empty_without_data(self):
        self.assertEqual(create_device_comm_breakdown({}, ['a.prv']), [])

    def test_csv(self):
        rows = create_device_comm_breakdown(self.raw(), ['4.prv', '16.prv'])
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                print_device_comm_breakdown_csv(rows, ['4.prv', '16.prv'],
                                                ['4 GPUs', '16 GPUs'])
                with open(os.path.join('data-csv', 'device_communication_breakdown.csv')) as f:
                    table = list(csv.reader(f))
            finally:
                os.chdir(cwd)
        self.assertEqual(table[0][:3], ['Operation', 'Type', '4 GPUs % GPU time'])
        self.assertEqual(table[1][:5], ['ncclDevKernel_SendRecv', 'NCCL',
                                        '60.000000', '30.00', '400.000'])
        self.assertEqual(table[0][7:12], [
            '4 GPUs Median duration (us)', '4 GPUs Maximum duration (us)',
            '4 GPUs Bytes', '4 GPUs Median size (bytes)',
            '4 GPUs Maximum size (bytes)'])
        # All the steps take 400 us: median and maximum.
        self.assertEqual(table[1][7:9], ['400.000', '400.000'])
        # Memory row: no operation in the second trace.
        self.assertEqual(table[2][12:], ['0.000000', '0', '', '0.000000',
                                         '0.000000', '', '', '', '', ''])


class DeviceCommReportTests(unittest.TestCase):

    def test_section_table(self):
        from interactiveplots import _build_device_comm_html
        rows = create_device_comm_breakdown(
            DeviceCommBreakdownTests().raw(), ['4.prv', '16.prv'])
        html = _build_device_comm_html(rows, ['4.prv', '16.prv'],
                                       ['4 GPUs', '16 GPUs'])
        self.assertIn('ncclDevKernel_SendRecv', html)
        self.assertIn('Calls per GPU', html)
        self.assertIn('2\u00a0ms', html)
        self.assertIn('Median', html)
        # memset (below 1 % of the GPU time) is only in the CSV.
        self.assertIn('1 operation below 1% of the GPU time is only in', html)
        self.assertNotIn('<code>CUDA memset</code>', html)
        self.assertNotIn('cm-device-comm-small', _build_device_comm_html(
            rows, ['4.prv', '16.prv'], ['4 GPUs', '16 GPUs'], printable=True))
        self.assertEqual(_build_device_comm_html([], ['a'], ['A']), '')

    def test_bar_one_segment_per_operation(self):
        from interactiveplots import (_build_device_comm_bar_html,
                                      _build_device_comm_html)
        rows = create_device_comm_breakdown(
            DeviceCommBreakdownTests().raw(), ['4.prv', '16.prv'])
        bar = _build_device_comm_bar_html(rows, ['4.prv', '16.prv'],
                                          ['4 GPUs', '16 GPUs'])
        self.assertIn('ncclDevKernel_SendRecv', bar)
        self.assertIn('calls per GPU', bar)
        self.assertIn('cm-host-bar', _build_device_comm_html(
            rows, ['4.prv', '16.prv'], ['4 GPUs', '16 GPUs']))
        self.assertEqual(_build_device_comm_bar_html([], ['a'], ['A']), '')

    def test_bar_merges_the_small_operations(self):
        from interactiveplots import (DEVICE_COMM_BAR_COLOURS,
                                      _build_device_comm_bar_html)
        rows = [{'operation': 'op{}'.format(i), 'type': 'nccl',
                 'traces': {'a': {'pct': 20.0 - i, 'outside_pct': 20.0 - i,
                                  'overlap_pct': 0.0, 'calls_per_gpu': 1.0,
                                  'mean_us': 1.0}}}
                for i in range(len(DEVICE_COMM_BAR_COLOURS) + 2)]
        bar = _build_device_comm_bar_html(rows, ['a'], ['A'])
        self.assertIn('Other operations', bar)
        self.assertNotIn('op{}'.format(len(rows) - 1), bar)

    def test_bar_small_operations_go_to_other(self):
        from interactiveplots import _build_device_comm_bar_html
        rows = [{'operation': name, 'type': kind,
                 'traces': {'a': {'pct': pct, 'outside_pct': pct,
                                  'overlap_pct': 0.0, 'calls_per_gpu': 1.0,
                                  'mean_us': 1.0}}}
                for name, kind, pct in (('big_memset', 'memory', 0.5),
                                        ('SendRecv', 'nccl', 60.0),
                                        ('buffer_kernel', 'comm_kernel', 13.0))]
        bar = _build_device_comm_bar_html(rows, ['a'], ['A'])
        self.assertIn('buffer_kernel', bar)
        self.assertIn('Other operations', bar)
        self.assertNotIn('big_memset', bar)

    def test_communication_factor_links_to_the_section(self):
        from interactiveplots import (COMPLEMENTARY_EVIDENCE,
                                      COMPLEMENTARY_SECTIONS)
        self.assertIn('device_comm', COMPLEMENTARY_SECTIONS)
        self.assertEqual(COMPLEMENTARY_EVIDENCE['dev_comm_eff'][0][0],
                         'device_comm')

    def test_view_shown_with_only_the_breakdown(self):
        from interactiveplots import _has_complementary_metrics
        result = {'device_comm_breakdown': [{'operation': 'x'}]}
        self.assertTrue(_has_complementary_metrics(result, ['a.prv']))


if __name__ == '__main__':
    unittest.main()
