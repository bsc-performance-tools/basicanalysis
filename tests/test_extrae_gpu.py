"""Complementary data of Extrae GPU traces (extraegpu.py): event codes
from the .pcf, kernel table and Host time split from the paramedir tables,
and the kernel launch configuration of the report."""

import gzip
import json
import os
import tempfile
import unittest

import extraegpu
import gpuassessment
import interactiveplots
import prvscan

PCF_513 = """EVENT_TYPE
0    63000000    CUDA library call
VALUES
1 cudaLaunch

EVENT_TYPE
0    63000011    CUDA Kernel blocks per grid
0    63000012    CUDA Kernel threads per block
0    63000006    CUDA kernel execution
0    63000009    CUDA kernel instantiation

"""

PCF_HIP = """EVENT_TYPE
0    63500000    HIP library call
0    63500011    HIP Kernel blocks per grid
0    63500012    HIP Kernel threads per block
0    63500009    HIP kernel instantiation
0    63500006    HIP kernel execution

"""

PCF_OLD = """EVENT_TYPE
0   63000000    CUDA library call
0    63000006    CUDA kernel

"""

KERNEL = 'void k [void k<&(PdV_kernel(int))>]'


def table(rows, columns):
    text = '\t' + '\t'.join(columns) + '\t\n'
    for label, values in rows:
        text += label + '\t' + '\t'.join(str(v) for v in values) + '\t\n'
    return text + '\n' + 'Total\t' + '\t'.join('0' for _ in columns) + '\n'


class ExtraeGpuTest(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.dir.cleanup()

    def write(self, name, text):
        path = os.path.join(self.dir.name, name)
        with open(path, 'w') as out:
            out.write(text)
        return path

    def test_codes_from_pcf_labels(self):
        self.assertEqual(
            extraegpu.resolve_codes(self.write('a.pcf', PCF_513)),
            {'calls': 63000000, 'kernel': 63000006, 'grid': 63000011,
             'block': 63000012})
        self.assertEqual(
            extraegpu.resolve_codes(self.write('h.pcf', PCF_HIP)),
            {'calls': 63500000, 'kernel': 63500006, 'grid': 63500011,
             'block': 63500012})
        self.assertEqual(
            extraegpu.resolve_codes(self.write('o.pcf', PCF_OLD)),
            {'calls': 63000000, 'kernel': 63000006, 'grid': None,
             'block': None})

    def test_cfgs_with_trace_codes(self):
        codes = extraegpu.resolve_codes(self.write('h.pcf', PCF_HIP))
        runs = extraegpu.prepare_cfgs(os.path.join(self.dir.name, 'h'),
                                      codes, with_mpi=False)
        self.assertNotIn('mpi_calls_time', runs)
        with open(runs['kernel_grid_max'][0]) as cfg:
            text = cfg.read()
        self.assertIn('evt_type 1 63500006', text)
        self.assertIn('evt_type 1 63500011', text)
        self.assertNotIn('mpi_gpu_state', runs)
        runs = extraegpu.prepare_cfgs(os.path.join(self.dir.name, 'h'),
                                      codes, with_mpi=True)
        with open(runs['mpi_gpu_state'][0]) as cfg:
            text = cfg.read()
        self.assertIn('evt_type 1 63500006', text)
        self.assertIn('evt_type 3 50000001 50000002 50000003', text)
        # Without grid and block events, only the kernel time and count.
        codes = extraegpu.resolve_codes(self.write('o.pcf', PCF_OLD))
        runs = extraegpu.prepare_cfgs(os.path.join(self.dir.name, 'o'),
                                      codes, with_mpi=True)
        self.assertIn('mpi_calls_time', runs)
        self.assertIn('kernel_time', runs)
        self.assertNotIn('kernel_grid_min', runs)

    def test_short_kernel_names(self):
        self.assertEqual(extraegpu.short_kernel_name(KERNEL), 'PdV_kernel')
        self.assertEqual(
            extraegpu.short_kernel_name('void lulesh_kernel(int, double*)'),
            'lulesh_kernel')
        # Older Extrae abbreviates the label: the full name is in brackets.
        self.assertEqual(
            extraegpu.short_kernel_name(
                'CalcVolu..el<true> [CalcVolumeForceForElems_kernel<true>]'),
            'CalcVolumeForceForElems_kernel<true>')

    def test_kernels_added_over_streams(self):
        # Same stream label in both processes (older Extrae .row files):
        # the rows of the tables are matched by position. The kernel event
        # on the Host rows (older Extrae) is not counted.
        labels = ['THREAD 1.1.1', 'CUDA-D1.S1', 'THREAD 1.2.1', 'CUDA-D1.S1']
        columns = [KERNEL, 'b']

        def stats_table(name, values):
            return self.write(name, table(list(zip(labels, values)), columns))

        stats = {
            'kernel_time': stats_table('t', [[500, 0], [3000, 1000], [0, 0],
                                             [1000, 0]]),
            'kernel_count': stats_table('c', [[2, 0], [2, 1], [0, 0],
                                              [2, 0]]),
            'kernel_grid_min': stats_table('gn', [[0, 0], [256, 31], [0, 0],
                                                  [128, 0]]),
            'kernel_grid_max': stats_table('gx', [[0, 0], [256, 31], [0, 0],
                                                  [128, 0]]),
            # Durations in ns; the Host rows are not counted.
            'kernel_duration_min': stats_table('dn', [[100, 0],
                                                      [1000, 1000],
                                                      [0, 0], [400, 0]]),
            'kernel_duration_max': stats_table('dx', [[9000, 0],
                                                      [2000, 1000],
                                                      [0, 0], [600, 0]]),
        }
        kernels = extraegpu.parse_kernels(stats)
        self.assertEqual([k['short'] for k in kernels], ['PdV_kernel', 'b'])
        self.assertAlmostEqual(kernels[0]['time_us'], 4.0)
        self.assertEqual(kernels[0]['launches'], 4.0)
        self.assertEqual((kernels[0]['grid_min'], kernels[0]['grid_max']),
                         (128.0, 256.0))
        self.assertIsNone(kernels[0]['block_min'])
        self.assertAlmostEqual(kernels[0]['duration_min'], 0.4)
        self.assertAlmostEqual(kernels[0]['duration_max'], 2.0)
        self.assertAlmostEqual(kernels[1]['duration_max'], 1.0)
        # NCCL and --comm-kernels kernels are not part of the profile.
        kernels = extraegpu.parse_kernels(stats, comm_names=[KERNEL])
        self.assertEqual([k['short'] for k in kernels], ['b'])

    def test_kernel_usage_without_comm_kernels(self):
        # Kernel 2 is Device communication: not in the duration ranges nor
        # in the streams. Timeline: thread, start, duration (ns), value.
        path = self.write('kv', ''.join(
            'THREAD 1.1.{}\t{}\t{}\t{}\n'.format(*row) for row in [
                (2, 0, 5000, 1), (2, 5000, 5000, 0), (2, 10000, 20000, 2),
                (3, 0, 20000, 2), (3, 20000, 50000, 1)]))
        devices = {'THREAD 1.1.2': 'n1:D1', 'THREAD 1.1.3': 'n1:D1'}
        every = extraegpu.compute_kernel_usage(path, devices, [])
        self.assertAlmostEqual(every['kernel_time_bin_10_100us'], 90.0)
        self.assertGreater(every['stream_concurrent_time'], 0.0)
        raw = extraegpu.compute_kernel_usage(path, devices, [2])
        self.assertAlmostEqual(raw['kernel_time_bin_lt10us'], 5.0)
        self.assertAlmostEqual(raw['kernel_time_bin_10_100us'], 50.0)
        self.assertEqual(raw['kernel_streams_total'], 2.0)
        self.assertEqual(raw['stream_concurrent_time'], 0.0)
        self.assertNotIn('extrae_kernels', raw)

    def test_host_split_with_mpi(self):
        calls = ['cudaLaunch', 'cudaDeviceSynchronize']
        stats = {
            'gpu_calls_time': self.write('g', table(
                [('THREAD 1.1.1', [1000, 4000]), ('GPU-D1.S1', [0, 0])],
                calls)),
            'gpu_calls_count': self.write('gc', table(
                [('THREAD 1.1.1', [10, 2]), ('GPU-D1.S1', [0, 0])], calls)),
            'mpi_calls_time': self.write('m', table(
                [('THREAD 1.1.1', [2000])], ['MPI_Waitall'])),
            'mpi_calls_count': self.write('mc', table(
                [('THREAD 1.1.1', [4])], ['MPI_Waitall'])),
        }
        raw = extraegpu.host_split(stats, with_mpi=True)
        self.assertEqual(raw['host_calls_units'], 1)
        self.assertAlmostEqual(raw['host_calls_launch'], 1.0)
        self.assertAlmostEqual(raw['host_calls_sync'], 4.0)
        self.assertAlmostEqual(raw['host_calls_mpi'], 2.0)
        self.assertEqual(raw['host_calls_by_name']['MPI_Waitall'],
                         {'time_us': 2.0, 'count': 4.0})
        self.assertEqual(gpuassessment.classify_cuda_call('MPI_Waitall'),
                         'mpi')
        self.assertNotIn('host_calls_mpi',
                         extraegpu.host_split(stats, with_mpi=False))

    def test_kernel_launch_config_and_report(self):
        raw = {'extrae_kernels': {'t': [
            {'name': KERNEL, 'short': 'PdV_kernel', 'time_us': 300.0,
             'launches': 3.0, 'grid_min': 115200.0, 'grid_max': 115200.0,
             'block_min': 256.0, 'block_max': 256.0,
             'duration_min': 50.0, 'duration_max': 1250.5},
            {'name': KERNEL + '2', 'short': 'PdV_kernel', 'time_us': 100.0,
             'launches': 1.0, 'grid_min': 31.0, 'grid_max': 64.0,
             'block_min': 256.0, 'block_max': 256.0}]}}
        rows = gpuassessment.create_kernel_launch_config(raw, ['t'])
        self.assertEqual([r['display'] for r in rows],
                         ['PdV_kernel #1', 'PdV_kernel #2'])
        self.assertAlmostEqual(rows[0]['traces']['t']['pct'], 75.0)
        self.assertAlmostEqual(rows[0]['traces']['t']['mean_us'], 100.0)
        self.assertEqual(rows[1]['traces']['t']['min_us'], None)
        # The Extrae view: the kernel profile in Device Computation
        # Scalability; the launch configuration table and Kernel Time
        # Distribution are removed (meeting 2026-12-21; the values are in
        # kernel_launch_config.csv).
        metrics = {'kernel_launch_config': rows}
        self.assertTrue(interactiveplots._has_complementary_metrics(
            metrics, ['t'], {'t': 'Detailed+MPI+CUDA'}))
        cards, _keys = interactiveplots._build_complementary_cards(
            metrics, ['t'], ['T'], 'device-hwc')
        self.assertIn("data-slide-figure='computation'",
                      cards['kernel_plot'])
        self.assertNotIn('kernel_config', cards)
        self.assertNotIn('characterization', cards)
        self.assertFalse(interactiveplots._has_complementary_metrics(
            {}, ['t'], {'t': 'Detailed+MPI+CUDA'}))


    def test_gpu_usage(self):
        # 2 devices, 10 s: kernels 8 s (union per device, added), kernels or
        # transfers 10 s; kernel time on the streams 12 s in 6 launches.
        raw = {'count_devices': {'t': 2.0}, 'runtime': {'t': 10.0e6},
               'useful_device': {'t': 8.0e6},
               'useful_memtransf_device': {'t': 10.0e6},
               'extrae_kernels': {'t': [
                   {'time_us': 9.0e6, 'launches': 4.0},
                   {'time_us': 3.0e6, 'launches': 2.0}]}}
        factors = gpuassessment.create_gpu_usage_factors(raw, ['t'])
        self.assertAlmostEqual(factors['dev_transfer_time']['t'], 2.0)
        self.assertAlmostEqual(factors['dev_gpu_busy']['t'], 50.0)
        self.assertEqual(factors['dev_kernel_launches']['t'], 6.0)
        self.assertAlmostEqual(factors['dev_kernel_mean']['t'], 2.0e6)
        self.assertAlmostEqual(factors['dev_kernel_concurrency']['t'], 1.5)
        # Traces without the kernel table (nsys2prv): only the Device
        # communication outside compute kernels and its bases.
        raw['extrae_kernels'] = {}
        factors = gpuassessment.create_gpu_usage_factors(raw, ['t'])
        self.assertAlmostEqual(factors['dev_gpu_busy']['t'], 50.0)
        self.assertEqual(factors['dev_kernel_launches']['t'], 'Non-Avail')

    def test_device_comm_bases(self):
        # Example of the SIESTA requirements addendum (FR-05.1): G = 10 ms,
        # D = 5 ms, N x T = 100 ms -> 5%, 33.3% and 50%.
        raw = {'count_devices': {'t': 2.0}, 'runtime': {'t': 50.0e3},
               'useful_device': {'t': 10.0e3},
               'useful_memtransf_device': {'t': 15.0e3}}
        factors = gpuassessment.create_gpu_usage_factors(raw, ['t'])
        self.assertAlmostEqual(factors['dev_transfer_time']['t'], 0.005)
        self.assertAlmostEqual(factors['dev_transfer_gpu_pct']['t'], 5.0)
        self.assertAlmostEqual(factors['dev_transfer_busy_pct']['t'],
                               100.0 / 3)
        self.assertAlmostEqual(factors['dev_transfer_kernel_pct']['t'], 50.0)
        self.assertAlmostEqual(factors['dev_gpu_busy']['t'], 15.0)
        # Mean of the 2 GPUs, in seconds.
        self.assertAlmostEqual(factors['dev_execution_time']['t'], 0.05)
        self.assertAlmostEqual(factors['dev_compute_time_mean']['t'], 0.005)
        self.assertAlmostEqual(factors['dev_comm_time_mean']['t'], 0.0025)
        for value, text in ((5.5176, '5.518'), (0.0025, '0.00250'),
                            (0.0, '0.000')):
            self.assertEqual(gpuassessment.format_value(
                'dev_comm_time_mean', value), text)
        # No compute kernel time (device activity not traced): Non-Avail.
        raw['useful_device'] = {'t': 0.0}
        factors = gpuassessment.create_gpu_usage_factors(raw, ['t'])
        self.assertEqual(factors['dev_transfer_kernel_pct']['t'], 'Non-Avail')
        self.assertEqual(factors['dev_gpu_busy']['t'], 'Non-Avail')


    def test_mpi_gpu_state(self):
        # Two processes; columns = MPI + 2 x kernel, in ns.
        path = self.write('s.csv', table(
            [('TASK 1.1', [6000, 3000, 9000, 1000, 0]),
             ('TASK 1.2', [4000, 1000, 11000, 0, 0])],
            ['0', '1', '2', '3', '4']))
        raw = extraegpu.mpi_gpu_state({'mpi_gpu_state': path})
        self.assertAlmostEqual(raw['nompi_gpu_idle'], 10.0)
        self.assertAlmostEqual(raw['mpi_gpu_idle'], 4.0)
        self.assertAlmostEqual(raw['nompi_gpu_busy'], 20.0)
        self.assertAlmostEqual(raw['mpi_gpu_busy'], 1.0)
        self.assertEqual(extraegpu.mpi_gpu_state({}), {})
        # 2 Host units, 20 us each, 5 us in 10 MPI calls, 30 launches.
        raw.update({'host_calls_mpi_count': 10.0, 'host_calls_units': 2.0,
                    'runtime': 20.0, 'host_calls_mpi': 5.0})
        raw = {key: {'t': value} for key, value in raw.items()}
        raw['extrae_kernels'] = {'t': [{'time_us': 21.0, 'launches': 30.0}]}
        factors = gpuassessment.create_gpu_usage_factors(raw, ['t'])
        self.assertAlmostEqual(factors['dev_no_kernel_in_mpi']['t'], 80.0)
        self.assertAlmostEqual(
            factors['dev_mpi_in_no_kernel']['t'], 100.0 * 4.0 / 14.0)
        self.assertAlmostEqual(factors['dev_launches_per_mpi']['t'], 3.0)
        self.assertAlmostEqual(factors['host_time_between_mpi']['t'], 3.5)
        # Without MPI: Non-Avail, and no section in the view.
        for key in ('mpi_gpu_idle', 'mpi_gpu_busy', 'host_calls_mpi_count'):
            del raw[key]
        factors = gpuassessment.create_gpu_usage_factors(raw, ['t'])
        self.assertEqual(factors['dev_no_kernel_in_mpi']['t'], 'Non-Avail')
        self.assertEqual(factors['dev_launches_per_mpi']['t'], 'Non-Avail')


    def test_kernel_duration_bins(self):
        # One cfg per range from the template, with the code of the trace.
        self.assertEqual([key for key, _low, _high
                          in extraegpu.KERNEL_DURATION_BINS],
                         list(gpuassessment.KERNEL_DURATION_BINS))
        codes = extraegpu.resolve_codes(self.write('h.pcf', PCF_HIP))
        runs = extraegpu.prepare_cfgs(os.path.join(self.dir.name, 'h'),
                                      codes, with_mpi=False)
        with open(runs['kernel_duration_bin_10_100us'][0]) as cfg:
            text = cfg.read()
        self.assertIn('Analyzer2D.Minimum: 10000.000000000000', text)
        self.assertIn('Analyzer2D.Maximum: 100000.000000000000', text)
        self.assertIn('evt_type 1 63500006', text)
        self.assertNotIn('BIN_', text)
        # Kernel time per range (ns), Host rows not counted.
        stats = {}
        for i, (key, _low, _high) in enumerate(
                extraegpu.KERNEL_DURATION_BINS):
            stats['kernel_duration_bin_' + key] = self.write(
                key + '.csv', table([('THREAD 1.1.1', [999]),
                                     ('GPU-D1.S1', [1000 * (i + 1)]),
                                     ('GPU-D1.S2', [1000 * (i + 1)])],
                                    ['range']))
        raw = extraegpu.kernel_duration_bins(stats)
        self.assertAlmostEqual(raw['kernel_time_bin_lt10us'], 2.0)
        self.assertAlmostEqual(raw['kernel_time_bin_ge1ms'], 8.0)
        self.assertEqual(extraegpu.kernel_duration_bins({}), {})
        # % of the kernel time (20 us in all).
        raw = {key: {'t': value} for key, value in raw.items()}
        raw['extrae_kernels'] = {'t': [{'time_us': 20.0, 'launches': 2.0}]}
        factors = gpuassessment.create_gpu_usage_factors(raw, ['t'])
        self.assertAlmostEqual(factors['dev_kernel_time_lt10us']['t'], 10.0)
        self.assertAlmostEqual(factors['dev_kernel_time_ge1ms']['t'], 40.0)
        del raw['kernel_time_bin_ge1ms']
        factors = gpuassessment.create_gpu_usage_factors(raw, ['t'])
        self.assertEqual(factors['dev_kernel_time_lt10us']['t'], 'Non-Avail')


    # Process 1: Host thread 1 and streams 2 and 3; process 2: the same.
    COMMS = (
        '#Paraver (01/01/26 at 00:00):1000_ns:1(4):1:2(3:1,3:1)\n'
        '1:1:1:1:1:0:1000:1\n'
        '3:1:1:1:1:10:10:1:1:1:2:20:20:0:7\n'          # kernel launch
        '3:1:1:1:1:30:30:1:1:1:2:40:40:2000:7\n'       # H2D, small
        '3:1:1:1:1:31:31:1:1:1:3:41:41:2048:7\n'       # H2D, large
        '3:1:1:1:2:50:50:1:1:1:1:60:60:4096:7\n'       # D2H
        '3:1:1:1:1:70:70:2:1:2:1:80:80:9999:7\n'       # MPI message
        '2:2:1:2:1:85:63000000:3:1:1\n'
        '3:2:1:2:1:90:90:2:1:2:2:95:95:100:7')         # H2D, end of the file

    def test_scan_transfers(self):
        path = self.write('trace.prv', self.COMMS)
        streams = {'THREAD 1.1.2': 'D1', 'THREAD 1.1.3': 'D1',
                   'THREAD 1.2.2': 'D2', 'THREAD 1.2.3': 'D2'}
        sizes = {}
        raw = extraegpu.scan_transfers(path, streams, sizes=sizes)
        self.assertEqual(raw, {
            'transfer_h2d_count': 3.0, 'transfer_h2d_bytes': 4148.0,
            'transfer_d2h_count': 1.0, 'transfer_d2h_bytes': 4096.0})
        # Each copy at its end on the stream (us): the receive of a
        # Host-to-Device copy, the send of a Device-to-Host one.
        self.assertEqual(sizes['THREAD 1.1.2'],
                         ([0.04, 0.05], [(2000, 'h2d'), (4096, 'd2h')]))
        self.assertEqual(sizes['THREAD 1.1.3'], ([0.041], [(2048, 'h2d')]))
        self.assertEqual(sizes['THREAD 1.2.2'], ([0.095], [(100, 'h2d')]))
        self.assertEqual(len(sizes), 3)
        # Without the names of the GPUs: all but the first thread.
        self.assertEqual(extraegpu.scan_transfers(path, {}), raw)
        # Only the streams of the list: not the helper threads of the Host.
        raw = extraegpu.scan_transfers(path, {'THREAD 1.2.2': 'D2'})
        self.assertEqual(raw['transfer_h2d_bytes'], 100.0)
        self.assertEqual(raw['transfer_d2h_count'], 0.0)

    def test_record_blocks_do_not_cut_records(self):
        path = self.write('blocks.prv', self.COMMS)
        zipped = path + '.gz'
        with gzip.open(zipped, 'wt') as out:
            out.write(self.COMMS)
        lines = self.COMMS.encode().split(b'\n')
        for name in (path, zipped):
            for size in (1, 7, 50, 10 ** 6):
                found = []
                for block in prvscan.record_blocks(name, size):
                    self.assertEqual((block[:1], block[-1:]),
                                     (b'\n', b'\n'))
                    found += block[1:-1].split(b'\n')
                self.assertEqual(found, lines)

    def test_event_records(self):
        path = self.write('events.prv', (
            '#Paraver (01/01/26 at 00:00):1000_ns:1(4):1:2(3:1,3:1)\n'
            '1:1:1:1:1:0:63000000:1\n'              # state: not an event
            '2:1:1:1:1:10:63000000:3\n'
            '2:1:1:1:2:20:7:1:63000006:5:63000000:0\n'  # both codes
            '2:1:1:2:1:30:630000001:5\n'            # another code
            '2:1:1:2:1:40:8:9:63000006:0'))         # end of the file
        self.assertEqual(
            list(prvscan.event_records(path, [63000006, 63000000])),
            [(b'1:1:1', b'10', [b'63000000', b'3']),
             (b'1:1:2', b'20', [b'7', b'1', b'63000006', b'5', b'63000000',
                                b'0']),
             (b'1:2:1', b'40', [b'8', b'9', b'63000006', b'0'])])
        self.assertEqual(list(prvscan.event_records(path, [])), [])
        self.assertEqual(prvscan.thread_keys(['THREAD 1.2.3']),
                         {b'1:2:3': 'THREAD 1.2.3'})

    def test_transfer_indicators(self):
        raw = {'transfer_h2d_count': 6.0, 'transfer_h2d_bytes': 5000.0,
               'transfer_d2h_count': 2.0, 'transfer_d2h_bytes': 2e6}
        raw = {key: {'t': value} for key, value in raw.items()}
        raw.update({'count_devices': {'t': 1.0}, 'runtime': {'t': 100.0},
                    'useful_device': {'t': 20.0},
                    'useful_memtransf_device': {'t': 25.0},
                    'extrae_kernels': {'t': [{'time_us': 20.0,
                                              'launches': 2.0}]}})
        factors = gpuassessment.create_gpu_usage_factors(raw, ['t'])
        # 5 of 25 busy: 20% (5% of the elapsed time).
        self.assertAlmostEqual(factors['dev_transfer_busy_pct']['t'], 20.0)
        self.assertEqual(factors['dev_h2d_transfers']['t'], 6.0)
        self.assertAlmostEqual(factors['dev_h2d_volume']['t'], 0.005)
        self.assertAlmostEqual(factors['dev_h2d_mean_size']['t'], 5000 / 6)
        self.assertAlmostEqual(factors['dev_d2h_mean_size']['t'], 1.0e6)
        self.assertEqual(gpuassessment.format_value(
            'dev_h2d_mean_size', 5000 / 6), '833')
        self.assertNotIn('dev_h2d_small_pct', factors)


    def test_stream_usage(self):
        # Process 1: 2 streams with kernels (and one without); process 2: 1.
        # The kernel event on a Host row (older Extrae) is not a stream.
        labels = ['THREAD 1.1.1', 'GPU-D1.S1', 'GPU-D1.S2', 'GPU-D1.S3',
                  'THREAD 1.2.1', 'GPU-D1.S1']
        kernel_time = self.write('kt', table(
            list(zip(labels, [[5, 0], [100, 0], [0, 30], [0, 0], [0, 0],
                              [50, 0]])), [KERNEL, 'b']))
        # Time with 1, 2, 3 streams busy (ns), per process.
        concurrency = self.write('sc', table(
            [('TASK 1.1', [6000, 3000, 1000]), ('TASK 1.2', [10000, 0, 0])],
            ['1', '2', '3']))
        raw = extraegpu.stream_usage({'kernel_time': kernel_time,
                                      'stream_concurrency': concurrency})
        self.assertEqual(raw['kernel_streams_total'], 3.0)
        self.assertEqual(raw['kernel_stream_processes'], 2.0)
        self.assertAlmostEqual(raw['stream_active_time'], 20.0)
        self.assertAlmostEqual(raw['stream_concurrent_time'], 4.0)
        self.assertEqual(raw['stream_max_concurrent'], 3.0)
        self.assertEqual(extraegpu.stream_usage({}), {})
        raw = {key: {'t': value} for key, value in raw.items()}
        raw['extrae_kernels'] = {'t': [{'time_us': 20.0, 'launches': 2.0}]}
        factors = gpuassessment.create_gpu_usage_factors(raw, ['t'])
        self.assertAlmostEqual(factors['dev_streams_per_process']['t'], 1.5)
        self.assertAlmostEqual(factors['dev_stream_overlap']['t'], 20.0)
        self.assertEqual(factors['dev_stream_max_concurrent']['t'], 3.0)


    def test_evidence_links(self):
        # The Metric Details of the factors link to the sections of the
        # Extrae view that are shown, the section of the factor first.
        import json
        bodies = {'kernel_plot': 'x', 'gpu_time': 'x', 'copy_sizes': 'x',
                  'host_calls': 'x', 'host_mpi': 'x'}
        html_text = interactiveplots._evidence_and_sections(
            bodies, 'device-hwc', extrae=True)
        evidence = json.loads(html_text.split(
            'window.complementaryEvidence = ')[1].split(';</script>')[0])
        self.assertEqual(
            [item['section'] for item in evidence['dev_orches_eff']],
            ['orchestration', 'computation', 'host_calls'])
        self.assertIn('what the Host does during it',
                      evidence['dev_orches_eff'][0]['text'])
        self.assertEqual(
            [item['section'] for item in evidence['dev_comm_eff']],
            ['device_comm'])
        # Without the Work per GPU section: no link for the Device Load
        # Balance; with it, the link.
        self.assertNotIn('dev_load_balance', evidence)
        with_gpus = interactiveplots._complementary_evidence(
            interactiveplots._complementary_section_numbers(
                dict(bodies, gpu_plot='x')), extrae=True)
        self.assertEqual([item['section'] for item in
                          with_gpus['dev_load_balance']],
                         ['gpu_distribution'])
        # The Other Views are not the evidence of a factor.
        self.assertNotIn('other_comm', json.dumps(evidence))
        self.assertEqual(
            [item['section'] for item in evidence['dev_comp_scale']],
            ['computation'])
        # Without the idle time, the streams and Host MPI: no section.
        del bodies['host_mpi']
        evidence = interactiveplots._complementary_evidence(
            interactiveplots._complementary_section_numbers(bodies),
            extrae=True)
        self.assertNotIn('orchestration', [item['section'] for item in
                                      evidence['dev_orches_eff']])
        # The nsys2prv view keeps its own links.
        evidence = interactiveplots._complementary_evidence(
            interactiveplots._complementary_section_numbers(
                dict(bodies, idle='x')))
        self.assertEqual(
            [item['section'] for item in evidence['dev_orches_eff']],
            ['orchestration', 'computation', 'host_calls'])


    def test_mpi_gpu_states_bar(self):
        raw = {'mpi_gpu_idle': {'a': 10.0, 'b': 'Non-Avail'},
               'mpi_gpu_busy': {'a': 0.0, 'b': 1.0},
               'nompi_gpu_busy': {'a': 60.0, 'b': 1.0},
               'nompi_gpu_idle': {'a': 30.0, 'b': 1.0}}
        states = gpuassessment.create_mpi_gpu_states(raw, ['a', 'b'])
        self.assertEqual(list(states), ['a'])
        self.assertAlmostEqual(states['a']['mpi_gpu_idle'], 10.0)
        self.assertAlmostEqual(sum(states['a'].values()), 100.0)
        bar = interactiveplots._build_mpi_gpu_states_bar_html(
            states, ['a', 'b'], ['A', 'B'])
        self.assertIn('Host in MPI, no kernel', bar)
        self.assertIn('60.0%', bar)
        self.assertEqual(interactiveplots._build_mpi_gpu_states_bar_html(
            {}, ['a'], ['A']), '')

    def test_counters_plot(self):
        pct = {'dev_sm_issue_kernel_pct': {'a': 2.5, 'b': 10.0},
               'dev_dram_read_kernel_pct': {'a': 75.0, 'b': 77.0}}
        plot = interactiveplots._build_counters_plot_html(
            pct, {'dev_hwc_gpc_clock': {'a': 1930.0, 'b': 1760.0}},
            ['a', 'b', 'c'], ['A', 'B', 'C'])
        self.assertIn('75.0%', plot)
        self.assertNotIn('Tensor Core"', plot)
        self.assertIn('1,930', plot)
        self.assertIn('Without counter values: C.', plot)
        # The counters include the NCCL kernels: a note (0% is a value too).
        self.assertNotIn('NCCL', plot)
        for coverage, noted in ((0.0, True), (41.0, True), (100.0, False)):
            note = interactiveplots._build_counters_plot_html(
                dict(pct, dev_compute_only_coverage={'a': coverage}), {},
                ['a', 'b', 'c'], ['A', 'B', 'C'])
            self.assertEqual('(NCCL)</strong>: A.' in note, noted)
        self.assertEqual(interactiveplots._build_counters_plot_html(
            {}, {}, ['a'], ['A']), '')
        # Elapsed time = relative to GPU Active x GPU Active; three tabs.
        hwc = {'dev_hwc_dram_read': {'a': 80.0}, 'dev_hwc_gpu_active':
               {'a': 50.0}}
        plot = interactiveplots._build_counters_plot_html(
            pct, hwc, ['a'], ['A'], {}, {'active': '<p>TABLE</p>'})
        self.assertIn('40.0%', plot)
        self.assertIn('80.0%', plot)
        for tab in ('Elapsed time', 'Kernel time', 'GPU Active'):
            self.assertIn('>{}</button>'.format(tab), plot)
        self.assertIn("cm-microarch", plot)
        self.assertLess(plot.index('>GPU Active</button>'),
                        plot.index('<p>TABLE</p>'))

    def test_kernels_that_add_time(self):
        def entry(time, launches):
            return {'time_us': time * 1e6, 'launches': launches,
                    'mean_us': time * 1e6 / launches}
        kernels = [
            {'kernel': 'big', 'display': 'big', 'traces': {
                'a': entry(10.0, 10.0), 'b': entry(9.5, 40.0)}},
            {'kernel': 'pack', 'display': 'pack', 'traces': {
                'a': entry(0.2, 100.0), 'b': entry(1.2, 600.0)}},
            {'kernel': 'new', 'display': 'new', 'traces': {
                'b': entry(0.5, 5.0)}}]
        self.assertEqual(
            [row['kernel'] for row in
             interactiveplots._kernels_that_add_time(kernels, ['a', 'b'])],
            ['pack', 'new'])
        bar = interactiveplots._build_kernel_added_bar_html(
            kernels, ['a', 'b'], ['A', 'B'])
        self.assertIn('All the other kernels (1)', bar)
        self.assertIn('(+1 s)', bar)
        # 1.7 of 11.2 s; they add 1.5 s and the total grows 1.0 s.
        self.assertIn('these 2 kernels take <strong>15.2% of the kernel time',
                      bar)
        self.assertIn('more than the whole increase (1 s)', bar)
        sentence = interactiveplots._kernel_growth_sentence
        kernels[0]['traces']['b'] = entry(10.5, 40.0)
        self.assertIn('75% of its increase', sentence(
            kernels, kernels[1:], ['a', 'b'], ['A', 'B']))
        # The kernels add the whole increase (only rounding apart): not
        # "more than the whole increase".
        kernels[0]['traces']['b'] = entry(10.0 - 1e-9, 40.0)
        whole = sentence(kernels, kernels[1:], ['a', 'b'], ['A', 'B'])
        self.assertIn('100% of its increase', whole)
        self.assertNotIn('more than', whole)
        kernels[0]['traces']['b'] = entry(8.0, 40.0)
        self.assertIn('does not grow', sentence(
            kernels, kernels[1:], ['a', 'b'], ['A', 'B']))
        # Their launches and duration: in the plot of Kernel Time
        # Distribution, also when they are not among the largest kernels.
        for row in kernels:
            for value in row['traces'].values():
                value['pct'] = 1.0
        plot = interactiveplots._build_kernel_config_plot_html(
            kernels[:1] * interactiveplots.KERNEL_CONFIG_PLOT_ROWS
            + kernels[1:], ['a', 'b'], ['A', 'B'])
        self.assertIn('The last 2 kernel(s) are not among the largest', plot)
        self.assertIn('"pack"', plot)
        self.assertNotIn('The last', interactiveplots._build_kernel_config_plot_html(
            kernels, ['a', 'b'], ['A', 'B']))
        # One execution, or no kernel that grows.
        self.assertEqual(interactiveplots._build_kernel_added_bar_html(
            kernels, ['a'], ['A']), '')
        self.assertIn('No kernel takes more time',
                      interactiveplots._build_kernel_added_bar_html(
                          kernels[:1], ['a', 'b'], ['A', 'B']))

    def test_copy_sizes_plot(self):
        # Two executions; in b, 9 copies of 4 B (1 ms) and one of 32 MB
        # (9 ms).
        def entry(ranges):
            return {'ranges': ranges, 'sized': sum(r[0] for r in ranges)}
        empty = [[0, 0.0, 0.0] for _r in gpuassessment.COMM_SIZE_RANGES]
        b = [list(r) for r in empty]
        b[0], b[5] = [9, 1000.0, 36.0], [1, 9000.0, 32.0 * 2 ** 20]
        rows = [{'operation': 'cudaMemcpy (Device-to-Host)', 'type': 'memory',
                 'traces': {'a': entry(empty), 'b': entry(b)}},
                {'operation': 'ncclKernel', 'type': 'nccl',
                 'traces': {'a': {}, 'b': {}}}]
        plot = interactiveplots._build_copy_sizes_html(rows, ['a', 'b'],
                                                       ['A', 'B'])
        self.assertIn('cudaMemcpy (Device-to-Host)', plot)
        self.assertNotIn('ncclKernel', plot)
        self.assertIn('device_copy_sizes.csv', plot)
        # 90% of the copies, 10% of the time below 256 B.
        self.assertIn('[90.0,0.0,0.0,0.0,0.0,10.0]', plot.replace(' ', ''))
        self.assertIn('[10.0,0.0,0.0,0.0,0.0,90.0]', plot.replace(' ', ''))
        self.assertEqual(interactiveplots._build_copy_sizes_html(
            rows[1:], ['a', 'b'], ['A', 'B']), '')
        self.assertEqual(interactiveplots._build_copy_sizes_html(
            [], ['a'], ['A']), '')
        colours = [c for c, _t in interactiveplots.DEVICE_COMM_BAR_COLOURS]
        self.assertEqual(len(colours), len(set(colours)))

    def test_plot_kernel_names(self):
        names = interactiveplots._plot_kernel_names
        limit = interactiveplots.KERNEL_PLOT_NAME_CHARS
        # Kernels of one library: first word, then what they do not share.
        labels = names(['nvjet_sm90_tst_256x8_64x6_4x1_v_bz_TNT',
                        'nvjet_sm90_tst_128x8_64x12_4x1_v_bz_splitK_TNT',
                        'k1'])
        self.assertEqual(labels[0], 'nvjet\u2026256x8_64x6_4x1_v_bz_TNT')
        self.assertTrue(labels[1].startswith('nvjet\u2026128x8_'))
        self.assertTrue(labels[1].endswith('splitK_TNT'))
        self.assertLessEqual(len(labels[1]), limit)
        self.assertEqual(labels[2], 'k1')
        # Without a short first word: cut in the middle.
        label = names(['x' * 30 + 'abcdefghij' + 'y' * 30])[0]
        self.assertEqual(len(label), limit)
        # Two names equal once shortened keep their own rows.
        labels = names(['a' * 20 + 'x' + 'b' * 20, 'a' * 20 + 'y' + 'b' * 20])
        self.assertEqual(len(set(labels)), 2)
        self.assertTrue(labels[0].endswith('#1'))

    def test_short_kernel_names_in_the_tables(self):
        name = ('sm90_xmma_gemm_f64f64_f64f64_f64_tn_n_tilesize32x32x32_'
                'stage5_warpsize2x2x1_tensor16x8x16_execute_kernel__5x_cublas')
        kernels = [{'kernel': name, 'display': name, 'traces': {
            'a': {'pct': 60.0, 'launches': 10, 'mean_us': 5.0,
                  'time_us': 50.0}}}]
        short = interactiveplots._kernel_plot_labels(kernels)[name]
        self.assertLess(len(short), len(name))
        # The kernel profile plot shows the short name on the axis and the
        # full name in the hover (and in kernel_launch_config.csv).
        kernels[0]['plot_label'] = short
        plot = interactiveplots._build_kernel_config_plot_html(
            kernels, ['a'], ['A'])
        self.assertIn(json.dumps(short)[1:-1], plot)
        self.assertIn('["{}",'.format(name), plot)

    def test_kernel_config_plot(self):
        kernels = [{'kernel': 'k1', 'display': 'k1', 'traces': {
            'a': {'pct': 90.0, 'launches': 10.0, 'mean_us': 900.0,
                  'min_us': 800.0, 'max_us': 1000.0}}},
                   {'kernel': 'k2', 'display': 'k2', 'traces': {
            'a': {'pct': 10.0, 'launches': 1000.0, 'mean_us': 1.0,
                  'min_us': None, 'max_us': None}}}]
        plot = interactiveplots._build_kernel_config_plot_html(
            kernels, ['a'], ['A'])
        self.assertIn('A kernel can take a large share', plot)
        self.assertIn('runs many times (Instances)', plot)
        self.assertIn('mean, line: min. to max.', plot)
        self.assertIn('arrayminus', plot)
        # Bars and points in the same groups (else the bars are not drawn).
        self.assertEqual(plot.count('"offsetgroup":"0"'), 3)
        self.assertEqual(interactiveplots._duration_gap(2.0, 5.0), 3.0)
        self.assertEqual(interactiveplots._duration_gap(None, 5.0), 0.0)
        self.assertEqual(interactiveplots._duration_gap(0.0, 5.0), 0.0)
        self.assertEqual(interactiveplots._build_kernel_config_plot_html(
            [], ['a'], ['A']), '')
        # Three tabs with the same kernels; the first one open.
        self.assertEqual(plot.count("role='tab'"), 3)
        self.assertEqual(plot.count("role='tabpanel'"), 3)
        self.assertEqual(plot.count(" hidden>"), 2)
        for name in ('Kernel time', 'Instances', 'Duration of one instance'):
            self.assertIn('>{}</button>'.format(name), plot)

    def test_tabs(self):
        tabs = interactiveplots._cm_tabs_html
        self.assertEqual(tabs([], 'x'), '')
        # One view, or empty views left out: no tabs.
        self.assertEqual(tabs([('A', '<p>a</p>'), ('B', '')], 'x'),
                         '<p>a</p>')
        html = tabs([('A', '<p>a</p>'), ('B', '<p>b</p>')], 'x')
        self.assertIn("aria-selected='true'", html)
        self.assertIn('showComplementaryTab(this)', html)
        # Printable report: all the views, without the buttons.
        printable = interactiveplots._cm_tabs_printable(html)
        self.assertNotIn(' hidden>', printable)
        self.assertIn("cm-tab-list' style='display:none'", printable)


    def test_per_gpu(self):
        # Two processes share GPU n1:D1 (stream rows 2 and 4), the third has
        # n1:D2; the tables have the rows in the order of the .row.
        labels = ['THREAD 1.1.1', 'GPU-D1.S1', 'THREAD 1.2.1', 'GPU-D1.S1',
                  'THREAD 1.3.1', 'GPU-D2.S1']
        threads = [('THREAD 1.1.1', None), ('THREAD 1.1.2', 'n1:D1'),
                   ('THREAD 1.2.1', None), ('THREAD 1.2.2', 'n1:D1'),
                   ('THREAD 1.3.1', None), ('THREAD 1.3.2', 'n1:D2')]
        kernel_time = self.write('kt', table(list(zip(labels, [
            [5000, 0], [3000, 1000], [0, 0], [2000, 0], [0, 0],
            [1000, 1000]])), ['k1', 'k2']))
        kernel_count = self.write('kc', table(list(zip(labels, [
            [9, 0], [3, 1], [0, 0], [4, 0], [0, 0], [1, 1]])), ['k1', 'k2']))
        gpus = extraegpu.per_gpu(
            {'kernel_time': kernel_time, 'kernel_count': kernel_count},
            threads, {'n1:D2': 2.0, 'n1:D1': 5.0})
        self.assertEqual([gpu['device'] for gpu in gpus], ['n1:D1', 'n1:D2'])
        self.assertEqual(gpus[0]['processes'], 2)
        self.assertAlmostEqual(gpus[0]['kernel_time_us'], 6.0)
        self.assertEqual(gpus[0]['launches'], 8.0)
        self.assertEqual(gpus[1]['processes'], 1)
        self.assertEqual(extraegpu.per_gpu({}, threads, {}), [])
        compute = extraegpu.per_gpu(
            {'kernel_time': kernel_time, 'kernel_count': kernel_count},
            threads, {'n1:D2': 2.0, 'n1:D1': 5.0}, comm_names=['k2'])
        self.assertAlmostEqual(compute[0]['kernel_time_us'], 5.0)
        self.assertEqual(compute[0]['launches'], 7.0)
        # The tables of another trace (other rows): only the active time.
        other = extraegpu.per_gpu({'kernel_time': kernel_time},
                                  threads[:2], {'n1:D1': 5.0})
        self.assertIsNone(other[0]['launches'])
        self.assertEqual(other[0]['kernel_time_us'], 0.0)

        raw = {'extrae_gpus': {'t': gpus}, 'extrae_kernels': {
            't': [{'time_us': 6.0, 'launches': 8.0}]}}
        factors = gpuassessment.create_gpu_usage_factors(raw, ['t'])
        self.assertAlmostEqual(factors['dev_processes_per_gpu']['t'], 1.5)
        self.assertAlmostEqual(factors['dev_gpu_active_mean']['t'], 3.5e-6)
        # Mean / maximum of the kernel-active time = Device Load Balance.
        self.assertAlmostEqual(factors['dev_gpu_active_balance']['t'], 70.0)
        self.assertAlmostEqual(factors['dev_gpu_launch_balance']['t'], 62.5)
        # Mean kernel duration 0.75 us (D1) and 1 us (D2).
        self.assertAlmostEqual(
            factors['dev_gpu_kernel_mean_spread']['t'], 1.0 / 0.75)
        # Busiest GPU D1: 8 launches (mean 5) of 0.75 us (all: 8 us / 10);
        # kernel time ratio 6/4 = launches ratio x mean duration ratio.
        launches = factors['dev_busiest_launches_diff']['t']
        duration = factors['dev_busiest_duration_diff']['t']
        self.assertAlmostEqual(launches, 60.0)
        self.assertAlmostEqual(duration, -6.25)
        self.assertAlmostEqual(
            (1 + launches / 100) * (1 + duration / 100), 1.5)
        self.assertEqual(gpuassessment.format_value(
            'dev_busiest_launches_diff', 60.0), '+60.0%')
        self.assertEqual(gpuassessment.format_value(
            'dev_busiest_launches_diff', -0.01), '+0.0%')
        # Kernels behind the busiest GPU: k1 5 us (mean 3), k2 1 us (mean 1).
        imbalance = gpuassessment.create_gpu_imbalance(raw, ['t'], [
            {'kernel': 'k1', 'display': 'K1'}])
        self.assertEqual(imbalance['busiest'], {'t': 'n1:D1'})
        self.assertEqual([row['display'] for row in imbalance['kernels']],
                         ['K1', 'k2'])
        self.assertAlmostEqual(
            imbalance['kernels'][0]['traces']['t']['diff_us'], 2.0)
        self.assertAlmostEqual(
            imbalance['kernels'][1]['traces']['t']['diff_us'], 0.0)
        bars = interactiveplots._build_gpu_imbalance_plot_html(
            imbalance, ['t'], ['T1'])
        self.assertIn('busiest GPU: n1:D1', bars)
        self.assertIn('All the kernels', bars)
        # One GPU: nothing to compare.
        one = {'extrae_gpus': {'t': gpus[:1]}}
        self.assertEqual(gpuassessment.create_gpu_imbalance(
            one, ['t'], []), {})
        self.assertEqual(interactiveplots._build_gpu_imbalance_plot_html(
            {}, ['t'], ['T1']), '')
        rows = gpuassessment.create_gpu_distribution(raw, ['t'])
        self.assertAlmostEqual(rows['t'][1]['active_pct_max'], 40.0)
        self.assertAlmostEqual(rows['t'][0]['mean_us'], 0.75)
        plot = interactiveplots._build_gpu_distribution_plot_html(
            rows, ['t'], ['T1'])
        self.assertIn('Useful computation time (s)', plot)
        self.assertIn('n1:D2', plot)
        # One plot, without the kernel instances (in the tooltip), and the
        # band from the mean to the maximum in orange.
        self.assertNotIn('"yaxis2"', plot)
        self.assertIn('kernel instances, mean', plot)
        self.assertIn('"fillcolor":"#ed7d31"', plot)
        self.assertIn('max. \\u2212 mean = ', plot)
        # Few GPUs: a narrower plot area, so that the bars are not too wide.
        self.assertIn('"domain":[0.0,0.25]', plot)
        self.assertEqual(interactiveplots.CM_PROFILE_MAX_WIDTH, 1000)
        self.assertIn('gpu_distribution.csv', plot)
        self.assertIn('"showticklabels":true', plot)
        # More than 16 GPUs in one execution: the names are still shown, in
        # every execution (vertical and smaller).
        many = dict(rows, u=[dict(rows['t'][0], device='n%d:D1' % index)
                             for index in range(20)])
        plot = interactiveplots._build_gpu_distribution_plot_html(
            many, ['t', 'u'], ['T1', 'T2'])
        self.assertIn('"tickfont":{"size":10},"showticklabels":true,'
                      '"tickangle":-90', plot)
        self.assertEqual(interactiveplots._build_gpu_distribution_plot_html(
            {}, ['t'], ['T1']), '')


    def test_kernel_scaling(self):
        # Reference a: k1 60 us (6 launches), k2 40 us (4); b: k1 60 us
        # (12 launches), k2 100 us (5), new k3 20 us. Added time 80 us.
        def kernel(name, time, launches):
            return {'name': name, 'short': name, 'time_us': time,
                    'launches': launches}
        raw = {'extrae_kernels': {
            'a': [kernel('k1', 60.0, 6.0), kernel('k2', 40.0, 4.0)],
            'b': [kernel('k2', 100.0, 5.0), kernel('k1', 60.0, 12.0),
                  kernel('k3', 20.0, 1.0)]}}
        config = gpuassessment.create_kernel_launch_config(raw, ['a', 'b'])
        rows = gpuassessment.create_kernel_scaling(config, ['a', 'b'])
        self.assertEqual([row['kernel'] for row in rows], ['k2', 'k3', 'k1'])
        k2 = rows[0]['traces']['b']
        self.assertAlmostEqual(k2['time_ratio'], 2.5)
        self.assertAlmostEqual(k2['launches_ratio'], 1.25)
        self.assertAlmostEqual(k2['mean_ratio'], 2.0)
        self.assertAlmostEqual(k2['added_share'], 75.0)
        self.assertEqual(rows[1]['traces']['b']['status'], 'new')
        self.assertIsNone(rows[1]['traces']['b']['time_ratio'])
        self.assertAlmostEqual(rows[1]['traces']['b']['added_share'], 25.0)
        k1 = rows[2]['traces']['b']
        self.assertAlmostEqual(k1['time_ratio'], 1.0)
        self.assertAlmostEqual(k1['mean_ratio'], 0.5)
        self.assertAlmostEqual(k1['added_share'], 0.0)
        self.assertAlmostEqual(rows[0]['ref_pct'], 40.0)
        # Nothing with a single execution (the report table is removed;
        # the values are in kernel_scaling.csv).
        self.assertEqual(gpuassessment.create_kernel_scaling(config, ['a']),
                         [])
        # A change below 1% of the reference: no shares.
        raw['extrae_kernels']['b'] = [kernel('k1', 60.5, 6.0),
                                      kernel('k2', 40.0, 4.0)]
        config = gpuassessment.create_kernel_launch_config(raw, ['a', 'b'])
        rows = gpuassessment.create_kernel_scaling(config, ['a', 'b'])
        self.assertIsNone(rows[0]['traces']['b']['added_share'])


    def test_work_ratios(self):
        raw = {'count_devices': {'a': 1.0, 'b': 2.0},
               'useful_device': {'a': 10.0, 'b': 12.0},
               'useful_memtransf_device': {'a': 11.0, 'b': 16.0},
               'extrae_kernels': {
                   'a': [{'time_us': 10.0, 'launches': 10.0}],
                   'b': [{'time_us': 12.0, 'launches': 40.0}]}}
        factors = gpuassessment.create_work_ratio_factors(
            raw, ['a', 'b'], None)
        self.assertAlmostEqual(factors['dev_kernel_time_ratio']['b'], 1.2)
        self.assertAlmostEqual(factors['dev_kernel_launches_ratio']['b'], 4.0)
        self.assertAlmostEqual(factors['dev_kernel_mean_ratio']['b'], 0.3)
        self.assertAlmostEqual(factors['dev_transfer_time_ratio']['b'], 4.0)
        self.assertEqual(factors['dev_kernel_launches_ratio']['a'], 1.0)


if __name__ == '__main__':
    unittest.main()
