import os
import tempfile
import unittest

import gpuassessment
from gpuassessment import (
    classify_cuda_call,
    create_device_work_factors,
    create_host_calls_factors,
    create_kernel_pct_factors,
    has_metrics,
    host_call_group_times,
    parse_cuda_calls_by_name,
)


class FakeScaling(object):
    def __init__(self, mode, ratios=None):
        self._mode = mode
        self.ratios = ratios or {}

    def mode(self, domain=None):
        return self._mode

    def work_ratio(self, trace, resource_ratio, domain=None):
        if self._mode == 'workload':
            return self.ratios[trace]
        if self._mode == 'strong':
            return 1.0
        return resource_ratio


class ClassifyCudaCallTest(unittest.TestCase):

    def test_groups(self):
        cases = {
            'cudaLaunchKernel_v7000': 'launch',
            'cuLaunchKernelEx': 'launch',
            'cudaGraphLaunch_v10000': 'launch',
            'cudaDeviceSynchronize_v3020': 'sync',
            'cudaStreamSynchronize_v3020': 'sync',
            'cudaEventQuery_v3020': 'sync',
            'cudaMemcpyAsync_v3020': 'memory',
            'cudaMemsetAsync_v3020': 'memory',
            'cudaMalloc_v3020': 'memory',
            'cudaHostAlloc_v3020': 'memory',
            'cudaGraphInstantiateWithFlags_v11040': 'graph',
            'cudaStreamBeginCapture_v10000': 'graph',
            'cudaStreamIsCapturing_v10000': 'other',
            'cuKernelGetName': 'other',
            'cudaStreamWaitEvent_v3020': 'other',
        }
        for name, group in cases.items():
            self.assertEqual(classify_cuda_call(name), group, name)


class ParseCudaCallsTest(unittest.TestCase):

    def _write(self, text):
        handle, path = tempfile.mkstemp(suffix='.csv')
        with os.fdopen(handle, 'w') as out:
            out.write(text)
        self.addCleanup(os.remove, path)
        return path

    TABLE = (
        '\tcudaLaunchKernel_v7000\tcudaDeviceSynchronize_v3020\tcudaMalloc_v3020\t\n'
        'THREAD 1.1.1\t0.00\t2000.00\t0.00\t\n'
        'THREAD 1.2.1\t11000.00\t3000.00\t500.00\t\n'
        'CUDA-D0.S7\t0.00\t0.00\t0.00\t\n'
        '\n'
        'Total\t11000.00\t5000.00\t500.00\t\n'
    )

    def test_rows_matched_with_labels(self):
        labels = [('THREAD 1.1.1', 'THREAD 1.1.1'), ('THREAD 1.2.1', 'THREAD 1.2.1'),
                  ('THREAD 1.2.2', 'CUDA-D0.S7')]
        calls = parse_cuda_calls_by_name(self._write(self.TABLE), labels)
        self.assertEqual(calls['THREAD 1.2.1'],
                         {'cudaLaunchKernel_v7000': 11.0,
                          'cudaDeviceSynchronize_v3020': 3.0,
                          'cudaMalloc_v3020': 0.5})
        self.assertEqual(calls['THREAD 1.2.2'], {})

    def test_fallback_to_thread_rows(self):
        calls = parse_cuda_calls_by_name(self._write(self.TABLE), [])
        self.assertEqual(sorted(calls), ['THREAD 1.1.1', 'THREAD 1.2.1'])

    def test_missing_file(self):
        self.assertEqual(parse_cuda_calls_by_name('/nonexistent.csv', []), {})

    def test_group_times_of_host_units(self):
        labels = [('THREAD 1.1.1', 'THREAD 1.1.1'), ('THREAD 1.2.1', 'THREAD 1.2.1'),
                  ('THREAD 1.2.2', 'CUDA-D0.S7')]
        calls = parse_cuda_calls_by_name(self._write(self.TABLE), labels)
        groups = host_call_group_times(calls, ['THREAD 1.2.1'])
        self.assertEqual(list(groups), list(gpuassessment.CUDA_CALL_GROUPS))
        self.assertEqual(groups['launch'], 11.0)
        self.assertEqual(groups['sync'], 3.0)
        self.assertEqual(groups['memory'], 0.5)
        self.assertEqual(groups['other'], 0.0)


def _raw(traces):
    keys = ('count_devices', 'useful_device', 'kernel_time_all', 'hwc_tensor_active_int',
            'hwc_dram_read_unweighted_int', 'hwc_dram_write_unweighted_int',
            'hwc_sm_issue_int', 'runtime', 'host_calls_units') + tuple(
                'host_calls_' + g for g in gpuassessment.CUDA_CALL_GROUPS) + ('host_calls_mpi',)
    raw = {key: {} for key in keys}
    for trace, values in traces.items():
        for key in keys:
            raw[key][trace] = values.get(key, 'Non-Avail')
    return raw


class DeviceWorkTest(unittest.TestCase):

    RAW = _raw({
        'b1': {'count_devices': 1, 'useful_device': 2.0e6,
               'hwc_tensor_active_int': 100.0,
               'hwc_dram_read_unweighted_int': 50.0,
               'hwc_dram_write_unweighted_int': 10.0},
        'b256': {'count_devices': 1, 'useful_device': 16.0e6,
                 'hwc_tensor_active_int': 12800.0,
                 'hwc_dram_read_unweighted_int': 400.0,
                 'hwc_dram_write_unweighted_int': 1280.0},
    })

    def test_workload_scaled(self):
        scaling = FakeScaling('workload', {'b1': 1.0, 'b256': 256.0})
        factors = create_device_work_factors(self.RAW, ['b1', 'b256'], scaling)
        self.assertEqual(list(factors), list(gpuassessment.mod_device_work_doc))
        self.assertAlmostEqual(factors['dev_kernel_time']['b256'], 16.0)
        self.assertAlmostEqual(factors['dev_comp_scale_unscaled']['b1'], 100.0)
        self.assertAlmostEqual(factors['dev_comp_scale_unscaled']['b256'], 12.5)
        # Tensor work grows 128x for a workload 256x: 200%.
        self.assertAlmostEqual(factors['dev_tensor_work_scale']['b256'], 200.0)
        self.assertAlmostEqual(factors['dev_dram_read_scale']['b256'], 3200.0)
        self.assertAlmostEqual(factors['dev_dram_write_scale']['b256'], 200.0)
        self.assertAlmostEqual(factors['dev_tensor_work_scale']['b1'], 100.0)

    def test_strong_scaling_has_no_unscaled_row(self):
        factors = create_device_work_factors(
            self.RAW, ['b1', 'b256'], FakeScaling('strong'))
        self.assertEqual(factors['dev_comp_scale_unscaled']['b256'], 'N/A')
        self.assertAlmostEqual(factors['dev_tensor_work_scale']['b256'], 100.0 / 128)

    def test_single_trace_only_kernel_time(self):
        factors = create_device_work_factors(
            self.RAW, ['b1'], FakeScaling('strong'))
        self.assertAlmostEqual(factors['dev_kernel_time']['b1'], 2.0)
        self.assertEqual(factors['dev_tensor_work_scale']['b1'], 'Non-Avail')

    def test_without_counters_or_devices(self):
        raw = _raw({
            'a': {'count_devices': 1, 'useful_device': 1.0e6},
            'b': {'count_devices': 1, 'useful_device': 2.0e6},
            'cpu': {'count_devices': 0, 'useful_device': 0.0},
        })
        factors = create_device_work_factors(
            raw, ['a', 'b', 'cpu'], FakeScaling('weak'))
        self.assertEqual(factors['dev_tensor_work_scale']['b'], 'Non-Avail')
        self.assertEqual(factors['dev_kernel_time']['cpu'], 'Non-Avail')
        self.assertAlmostEqual(factors['dev_comp_scale_unscaled']['b'], 50.0)

    def test_extrae_cpu_traces_have_no_metrics(self):
        raw = _raw({'p4': {'count_devices': 0}, 'p8': {'count_devices': 0}})
        factors = create_device_work_factors(
            raw, ['p4', 'p8'], FakeScaling('strong'))
        self.assertFalse(has_metrics(factors, ['p4', 'p8']))


class WorkRatioTest(unittest.TestCase):
    """Work ratios of the report (I / I_ref), read against the workload."""

    def test_ratios_and_workload_row(self):
        scaling = FakeScaling('workload', {'b1': 1.0, 'b256': 256.0})
        factors = gpuassessment.create_work_ratio_factors(
            DeviceWorkTest.RAW, ['b1', 'b256'], scaling)
        self.assertEqual(list(factors), list(gpuassessment.mod_work_ratio_doc))
        self.assertAlmostEqual(factors['dev_workload_ratio']['b256'], 256.0)
        self.assertAlmostEqual(factors['dev_kernel_time_ratio']['b256'], 8.0)
        self.assertAlmostEqual(factors['dev_tensor_ratio']['b256'], 128.0)
        self.assertAlmostEqual(factors['dev_dram_read_ratio']['b256'], 8.0)
        self.assertAlmostEqual(factors['dev_dram_write_ratio']['b256'], 128.0)
        self.assertAlmostEqual(factors['dev_tensor_ratio']['b1'], 1.0)
        self.assertEqual(factors['dev_sm_issue_ratio']['b256'], 'Non-Avail')
        # Same information as the scalabilities: workload / ratio.
        work = create_device_work_factors(
            DeviceWorkTest.RAW, ['b1', 'b256'], scaling)
        for ratio_key, scale_key in (
                ('dev_tensor_ratio', 'dev_tensor_work_scale'),
                ('dev_dram_read_ratio', 'dev_dram_read_scale'),
                ('dev_dram_write_ratio', 'dev_dram_write_scale')):
            self.assertAlmostEqual(
                100.0 * 256.0 / factors[ratio_key]['b256'],
                work[scale_key]['b256'])

    def test_strong_scaling_expects_the_same_work(self):
        factors = gpuassessment.create_work_ratio_factors(
            DeviceWorkTest.RAW, ['b1', 'b256'], FakeScaling('strong'))
        self.assertAlmostEqual(factors['dev_workload_ratio']['b256'], 1.0)

    def test_single_trace_has_no_ratios(self):
        factors = gpuassessment.create_work_ratio_factors(
            DeviceWorkTest.RAW, ['b1'], FakeScaling('strong'))
        self.assertFalse(gpuassessment.has_metrics(factors, ['b1']))

    def test_cpu_traces_have_no_ratios(self):
        raw = _raw({'p4': {'count_devices': 0}, 'p8': {'count_devices': 0}})
        factors = gpuassessment.create_work_ratio_factors(
            raw, ['p4', 'p8'], FakeScaling('strong'))
        self.assertFalse(gpuassessment.has_metrics(factors, ['p4', 'p8']))

    def test_format(self):
        fmt = gpuassessment.format_ratio
        self.assertEqual(fmt(256.0), '256\u00d7')
        self.assertEqual(fmt(98.94), '98.9\u00d7')
        self.assertEqual(fmt(7.123), '7.12\u00d7')
        self.assertEqual(fmt(1.0), '1.00\u00d7')
        self.assertEqual(fmt(0.5123), '0.512\u00d7')
        self.assertEqual(
            gpuassessment.format_value('dev_dram_read_ratio', 26.04),
            '26.0\u00d7')


class SmIssueWorkTest(unittest.TestCase):

    def test_sm_issue_work_scalability(self):
        raw = _raw({
            'b1': {'count_devices': 1, 'useful_device': 2.0e6,
                   'hwc_sm_issue_int': 40.0},
            'b256': {'count_devices': 1, 'useful_device': 16.0e6,
                     'hwc_sm_issue_int': 2560.0},
        })
        factors = create_device_work_factors(
            raw, ['b1', 'b256'], FakeScaling('workload', {'b1': 1.0, 'b256': 256.0}))
        # Instructions issued grow 64x for a workload 256x: 400%.
        self.assertAlmostEqual(factors['dev_sm_issue_work_scale']['b256'], 400.0)
        self.assertAlmostEqual(factors['dev_sm_issue_work_scale']['b1'], 100.0)


class DeviceWorkSecondsTest(unittest.TestCase):

    def test_work_in_seconds(self):
        # Kernel time 2 s; DRAM read at 50% of the peak: 1 s at peak rate.
        raw = _raw({'b1': {'count_devices': 1, 'useful_device': 2.0e6,
                           'hwc_dram_read_unweighted_int': 50 * 2.0e9}})
        factors = create_device_work_factors(raw, ['b1'],
                                             FakeScaling('strong'))
        self.assertAlmostEqual(factors['dev_dram_read_seconds']['b1'], 1.0)
        self.assertEqual(factors['dev_tensor_seconds']['b1'], 'Non-Avail')
        self.assertEqual(
            gpuassessment.format_value('dev_dram_read_seconds', 1.0), '1.000')


class KernelPercentTest(unittest.TestCase):
    """Counter integral (% x ns, all devices) / kernel time (us, all
    devices): the average of the counter during the kernels."""

    def test_average_during_kernels(self):
        # 2 s of kernels; Tensor Active 30% during them = 30 x 2e9 % x ns.
        raw = _raw({'t': {'useful_device': 2.0e6,
                          'hwc_tensor_active_int': 30.0 * 2.0e9,
                          'hwc_dram_read_unweighted_int': 75.0 * 2.0e9,
                          'hwc_dram_write_unweighted_int': 5.0 * 2.0e9,
                          'hwc_sm_issue_int': 10.0 * 2.0e9}})
        factors = create_kernel_pct_factors(raw, ['t'])
        self.assertEqual(list(factors), list(gpuassessment.mod_kernel_pct_doc))
        self.assertAlmostEqual(factors['dev_tensor_kernel_pct']['t'], 30.0)
        self.assertAlmostEqual(factors['dev_dram_read_kernel_pct']['t'], 75.0)
        self.assertAlmostEqual(factors['dev_dram_write_kernel_pct']['t'], 5.0)
        self.assertAlmostEqual(factors['dev_sm_issue_kernel_pct']['t'], 10.0)
        self.assertTrue(has_metrics(factors, ['t']))

    def test_single_trace_is_enough(self):
        raw = _raw({'t': {'useful_device': 1.0e6, 'hwc_tensor_active_int': 1.0e9}})
        factors = create_kernel_pct_factors(raw, ['t'])
        self.assertAlmostEqual(factors['dev_tensor_kernel_pct']['t'], 1.0)
        self.assertEqual(factors['dev_dram_read_kernel_pct']['t'], 'Non-Avail')

    def test_comm_kernels_use_all_kernel_time(self):
        # --comm-kernels: the counters include the kernels counted as
        # communication, so the base is the time of all the kernels.
        raw = _raw({'t': {'useful_device': 0.5e6, 'kernel_time_all': 1.0e6,
                          'hwc_tensor_active_int': 1.0e9}})
        factors = create_kernel_pct_factors(raw, ['t'])
        self.assertAlmostEqual(factors['dev_tensor_kernel_pct']['t'], 1.0)

    def test_without_kernels_or_counters(self):
        raw = _raw({'idle': {'useful_device': 0.0, 'hwc_tensor_active_int': 5.0},
                    'cpu': {'runtime': 10.0}})
        factors = create_kernel_pct_factors(raw, ['idle', 'cpu'])
        self.assertEqual(factors['dev_tensor_kernel_pct']['idle'], 'NaN')
        self.assertEqual(factors['dev_tensor_kernel_pct']['cpu'], 'Non-Avail')
        self.assertFalse(has_metrics(factors, ['cpu']))


class HostCallsTest(unittest.TestCase):

    def test_split_adds_to_100(self):
        raw = _raw({'t': {'runtime': 1000.0, 'host_calls_units': 2,
                          'host_calls_launch': 200.0, 'host_calls_sync': 100.0,
                          'host_calls_memory': 50.0, 'host_calls_graph': 0.0,
                          'host_calls_other': 50.0}})
        factors = create_host_calls_factors(raw, ['t'])
        self.assertAlmostEqual(factors['host_time_launch']['t'], 10.0)
        self.assertAlmostEqual(factors['host_time_sync']['t'], 5.0)
        self.assertAlmostEqual(factors['host_time_framework']['t'], 80.0)
        self.assertAlmostEqual(
            sum(factors[k]['t'] for k in gpuassessment.mod_host_calls_doc
                if factors[k]['t'] != 'Non-Avail'), 100.0)
        self.assertEqual(factors['host_time_mpi']['t'], 'Non-Avail')
        self.assertEqual(factors['host_time_outside_calls']['t'], 'Non-Avail')
        self.assertTrue(has_metrics(factors, ['t']))

    def test_extrae_split_with_mpi(self):
        # Extrae MPI+CUDA: the MPI calls are a part of the split, and the
        # rest is outside MPI and GPU calls (not outside CUDA calls).
        raw = _raw({'t': {'runtime': 1000.0, 'host_calls_units': 2,
                          'host_calls_launch': 200.0, 'host_calls_sync': 100.0,
                          'host_calls_memory': 50.0, 'host_calls_graph': 0.0,
                          'host_calls_other': 50.0, 'host_calls_mpi': 300.0}})
        factors = create_host_calls_factors(raw, ['t'])
        self.assertAlmostEqual(factors['host_time_mpi']['t'], 15.0)
        self.assertAlmostEqual(factors['host_time_outside_calls']['t'], 65.0)
        self.assertEqual(factors['host_time_framework']['t'], 'Non-Avail')
        self.assertAlmostEqual(
            sum(factors[k]['t'] for k in gpuassessment.mod_host_calls_doc
                if factors[k]['t'] != 'Non-Avail'), 100.0)

    def offload_raw(self, **extra):
        # 2 Hosts x 1000 us, 400 in MPI: base 1600 us.
        values = {'runtime': 1000.0, 'host_calls_units': 2,
                  'host_calls_launch': 160.0, 'host_calls_sync': 800.0,
                  'host_calls_memory': 80.0, 'host_calls_graph': 0.0,
                  'host_calls_other': 0.0, 'host_calls_mpi': 400.0}
        values.update(extra)
        return _raw({'t': values})

    def test_offload_split(self):
        # Base 1600 us outside MPI; U 480 us, W 1040 us (launch 160, sync
        # 800, memory 80): Offloading = 480 / 1520, Host Other Time =
        # 1520 / 1600; the other Host time 80 us = 5% of the base.
        host = {'dev_offload_eff': {'t': 100.0 * 480 / 1520},
                'host_other_eff': {'t': 95.0}}
        create = gpuassessment.create_host_offload_factors
        factors = create(self.offload_raw(), ['t'], host)
        self.assertAlmostEqual(factors['offload_useful']['t'],
                               100.0 * 480 / 1520)
        self.assertAlmostEqual(factors['offload_launch']['t'],
                               100.0 * 160 / 1520)
        self.assertAlmostEqual(factors['offload_sync']['t'],
                               100.0 * 800 / 1520)
        self.assertAlmostEqual(factors['offload_not_useful']['t'], 5.0)
        # Synchronization by the state of the Device, weighted by the Hosts.
        raw = self.offload_raw()
        raw['gpu_time'] = {'t': [
            {'busy': {'sync': 300.0}, 'idle': {'sync': 100.0}, 'hosts': 1},
            {'busy': {'sync': 300.0}, 'idle': {'sync': 100.0}, 'hosts': 1}]}
        factors = create(raw, ['t'], host)
        self.assertAlmostEqual(factors['offload_sync_busy']['t'],
                               0.75 * 100.0 * 800 / 1520)
        self.assertEqual(factors['offload_sync']['t'], 'Non-Avail')
        # U + W parts add up to 100%; the other Host time is apart.
        self.assertAlmostEqual(sum(
            values['t'] for key, values in factors.items()
            if values['t'] != 'Non-Avail' and key != 'offload_not_useful'),
            100.0)
        # Without the factors: no split.
        for host in ({}, {'dev_offload_eff': {'t': 'Non-Avail'},
                          'host_other_eff': {'t': 95.0}},
                     {'dev_offload_eff': {'t': 30.0}}):
            factors = create(self.offload_raw(), ['t'], host)
            self.assertFalse(has_metrics(factors, ['t']))

    def test_offloading_follows_pop(self):
        # U 480, W 1040, 1600 us outside MPI: Offloading = U / (U + W),
        # Host Other Time = (U + W) / 1600; the product is U / 1600.
        from hybridmetrics import offloading_factors
        offload, other = offloading_factors(480.0, 1040.0, 1600.0)
        self.assertAlmostEqual(offload, 100.0 * 480 / 1520)
        self.assertAlmostEqual(other, 95.0)
        self.assertAlmostEqual(offload * other / 100.0, 30.0)

    def test_device_scaling_model(self):
        import interactiveplots as ip
        # K of all the GPUs in us; DCS of the factors: expected = K * DCS.
        raw = {'useful_device': {'a': 4.0e6, 'b': 5.0e6, 'c': 3.0e6},
               'count_devices': {'a': 4, 'b': 8, 'c': 16}}
        factors = {'dev_comp_scale': {'a': 100.0, 'b': 80.0,
                                      'c': 'Non-Avail'}}
        model = gpuassessment.create_device_scaling_model(
            raw, ['a', 'b', 'c'], factors)
        self.assertEqual(list(model), ['a', 'b'])
        self.assertAlmostEqual(model['b']['kernel_s'], 5.0)
        self.assertAlmostEqual(model['b']['expected_s'], 4.0)
        html = ip._build_device_scaling_model_html(model, ['a', 'b'],
                                                   ['A', 'B'])
        for text in ('Useful: expected kernel time',
                     'Computation Scalability loss: extra kernel time',
                     'Expected kernel time (reference)', 'DCS 80.0%'):
            self.assertIn(text, html)
        self.assertNotIn('per unit of work', html)
        # Workload scaling: b does 256 times the work of a; the bars are
        # the kernel time per unit of work, the mark the reference.
        work = {'a': dict(model['a']), 'b': dict(
            model['b'], dcs=2048.0, expected_s=5.0 * 20.48)}
        html = ip._build_device_scaling_model_html(work, ['a', 'b'],
                                                   ['A', 'B'])
        self.assertIn('per unit of work', html)
        # In % of the reference (100%), the seconds next to it.
        self.assertIn('(0.1953 s)', html)
        self.assertIn('% of the kernel time of the reference (100%)', html)
        # One execution with the factor: no figure.
        self.assertEqual(gpuassessment.create_device_scaling_model(
            raw, ['a'], factors), {})
        self.assertEqual(ip._build_device_scaling_model_html(
            {'a': model['a']}, ['a'], ['A']), '')

    def test_host_units_of_the_raw_data(self):
        from rawdata import host_units_time
        units = host_units_time(
            {'THREAD 1.10.1': 5.0, 'THREAD 1.2.1': 7.0, 'THREAD 1.2.2': 0.0,
             'THREAD 1.2.3': 3.0},
            {'THREAD 1.2.1': {'launch': 1.0}, 'THREAD 1.10.1': {}},
            {'THREAD 1.2.1': 2.0}, with_mpi=True)
        # Natural order; threads without useful time or calls left out.
        self.assertEqual([unit['unit'] for unit in units],
                         ['1.2.1', '1.2.3', '1.10.1'])
        self.assertEqual(units[0]['mpi_us'], 2.0)
        self.assertIsNone(units[1]['calls_us'])
        self.assertEqual(units[2]['mpi_us'], 0.0)

    def test_host_time_model(self):
        import interactiveplots as ip
        raw = self.offload_raw()
        raw['host_units'] = {'t': [
            {'unit': '1.1.1', 'useful_us': 300.0, 'mpi_us': 200.0,
             'calls_us': {'launch': 80.0, 'sync': 400.0, 'memory': 20.0}},
            {'unit': '1.2.1', 'useful_us': 180.0, 'mpi_us': 200.0,
             'calls_us': {'launch': 80.0, 'sync': 400.0, 'memory': 60.0}},
            {'unit': '1.1.2', 'useful_us': 50.0, 'mpi_us': 0.0,
             'calls_us': None}]}
        # Process 1 drives one GPU: its synchronization is split 3:1.
        raw['gpu_time'] = {'t': [
            {'host_threads': ['1.1.1'], 'busy': {'sync': 300.0},
             'idle': {'sync': 100.0}}]}
        model = gpuassessment.create_host_time_model(raw, ['t'])['t']
        first, second, third = model['units']
        self.assertAlmostEqual(first['calls_s']['sync_busy'], 300.0e-6)
        self.assertAlmostEqual(first['calls_s']['sync_idle'], 100.0e-6)
        self.assertNotIn('sync', first['calls_s'])
        self.assertAlmostEqual(second['calls_s']['sync'], 400.0e-6)
        # E = 1000 us: U + W + MPI + other.
        self.assertAlmostEqual(first['other_s'], 0.0)
        self.assertAlmostEqual(second['other_s'], 80.0e-6)
        self.assertIsNone(third['calls_s'])
        html = ip._build_host_time_model_html({'t': model}, ['t'], ['T'])
        for text in ('Useful (U)', 'Offloading loss: sync., Device working',
                     'Offloading loss: synchronization', 'MPI', 'T1', 'T2',
                     'T1.2', 'only useful time',
                     # The key: the loss and the factor over all the units.
                     'Offloading loss = GPU calls W = ',
                     'Offloading Efficiency = '):
            self.assertIn(text, html)
        useful = sum(unit['useful_s'] for unit in model['units'])
        calls = sum(sum((unit['calls_s'] or {}).values())
                    for unit in model['units'])
        self.assertIn('Offloading Efficiency = {0:.1f}%'.format(
            100.0 * useful / (useful + calls)), html)
        self.assertNotIn('Offloading loss: graph calls', html)
        self.assertEqual(ip._build_host_time_model_html({}, ['t'], ['T']),
                         '')

    def test_offload_section(self):
        import interactiveplots as ip
        raw = self.offload_raw()
        raw['host_calls_by_name'] = {'t': {
            'cudaDeviceSynchronize': {'time_us': 800.0, 'count': 4},
            'cudaLaunch': {'time_us': 160.0, 'count': 40},
            'MPI_Waitall': {'time_us': 400.0, 'count': 4}}}
        rows = gpuassessment.create_host_call_breakdown(raw, ['t'])
        by_call = {row['call']: row['traces']['t'] for row in rows}
        self.assertAlmostEqual(
            by_call['cudaLaunch']['outside_mpi_pct'], 10.0)
        self.assertAlmostEqual(by_call['cudaLaunch']['count_per_host'], 20.0)
        # Accumulated time per Host process = calls x mean duration.
        launch = by_call['cudaLaunch']
        self.assertAlmostEqual(launch['time_per_host_s'] * 1e6,
                               launch['count_per_host'] * launch['mean_us'])
        self.assertIsNone(by_call['MPI_Waitall']['outside_mpi_pct'])
        plot = ip._build_host_calls_plot_html(rows, ['t'], ['T'])
        self.assertIn('cudaLaunch', plot)
        self.assertIn('>Accumulated time</button>', plot)
        self.assertNotIn('>Share</button>', plot)
        self.assertIn('% of the Host time outside MPI', plot)
        self.assertNotIn('MPI_Waitall', plot)
        self.assertEqual(ip._build_host_calls_plot_html([], ['t'], ['T']), '')
        html = ip._build_device_hwc_section({
            'host_calls_factors': create_host_calls_factors(raw, ['t']),
            'host_offload_factors': gpuassessment.create_host_offload_factors(
                raw, ['t'], {'dev_offload_eff': {'t': 30.0},
                             'host_other_eff': {'t': 95.0}}),
            'host_call_breakdown': rows}, ['t'], ['T'], trace_header_note='')
        # The table of the parts of U + W, without the old bar of the mean.
        self.assertIn('<summary>Parts of U + W (useful computation and GPU '
                      'calls)<', html)
        self.assertNotIn('Useful computation = factor', html)
        # The whole Host time with MPI, folded, with the GPU call profile
        # in the same block, under the table; no rows with 0.00%.
        self.assertIn('<summary>Whole Host time (MPI included) and GPU call '
                      'profile<', html)
        block = html[html.index('<summary>Whole Host time'):]
        self.assertLess(block.index("'host_time_launch'"),
                        block.index('GPU call profile</strong>'))
        self.assertIn('>Calls</button>', block)
        self.assertEqual(html.count('<summary>GPU call profile'), 0)
        self.assertNotIn("'offload_graph'", html)

    def test_traces_without_split(self):
        raw = _raw({'extrae': {'runtime': 1000.0}})
        factors = create_host_calls_factors(raw, ['extrae'])
        self.assertEqual(factors['host_time_framework']['extrae'], 'Non-Avail')
        self.assertFalse(has_metrics(factors, ['extrae']))


class FormatTest(unittest.TestCase):

    def test_format(self):
        self.assertEqual(gpuassessment.format_value('dev_kernel_time', 6.6671), '6.667')
        self.assertEqual(gpuassessment.format_value('host_time_launch', 11.284), '11.28%')
        self.assertEqual(gpuassessment.format_value('host_time_launch', 'Non-Avail'),
                         'Non-Avail')


class CallBreakdownTest(unittest.TestCase):
    """CUDA call breakdown of the Host units: time and number of calls of
    each call name, as % of the Host time with the mean duration."""

    def test_counts_parsed_without_scaling(self):
        with tempfile.NamedTemporaryFile('w', suffix='.csv',
                                         delete=False) as stats:
            stats.write('\tcudaLaunchKernel\tcudaDeviceSynchronize\t\n'
                        'THREAD 1.1.1\t5\t2\t\n')
        try:
            counts = gpuassessment.parse_cuda_calls_by_name(
                stats.name, [('1.1.1', 'THREAD 1.1.1')], scale=1.0)
        finally:
            os.unlink(stats.name)
        self.assertEqual(counts, {'1.1.1': {'cudaLaunchKernel': 5.0,
                                            'cudaDeviceSynchronize': 2.0}})

    def test_breakdown(self):
        times = {'1.1.1': {'cudaLaunchKernel': 40.0,
                           'cudaDeviceSynchronize': 300.0},
                 '2.1.1': {'cudaLaunchKernel': 60.0},
                 '1.2.1': {'cudaLaunchKernel': 1000.0}}
        counts = {'1.1.1': {'cudaLaunchKernel': 10.0,
                            'cudaDeviceSynchronize': 3.0},
                  '2.1.1': {'cudaLaunchKernel': 15.0}}
        # Only the Host units count (1.2.1 is not one).
        by_name = gpuassessment.host_calls_by_name(
            times, counts, ['1.1.1', '2.1.1'])
        self.assertEqual(by_name['cudaLaunchKernel'],
                         {'time_us': 100.0, 'count': 25.0})
        raw_data = {'host_calls_by_name': {'a': by_name},
                    'host_calls_units': {'a': 2},
                    'runtime': {'a': 1000.0}}
        rows = gpuassessment.create_host_call_breakdown(raw_data, ['a'])
        self.assertEqual([row['call'] for row in rows],
                         ['cudaDeviceSynchronize', 'cudaLaunchKernel'])
        self.assertEqual(rows[0]['group'], 'sync')
        launch = rows[1]['traces']['a']
        self.assertAlmostEqual(launch['pct'], 5.0)     # 100 / (2 x 1000)
        self.assertAlmostEqual(launch['mean_us'], 4.0)  # 100 us / 25 calls

        # Without the counts (older results): times only.
        by_name = gpuassessment.host_calls_by_name(times, {}, ['1.1.1'])
        self.assertIsNone(by_name['cudaLaunchKernel']['count'])

        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                gpuassessment.print_call_breakdown_csv(rows, ['a'], ['T1'])
                with open(os.path.join('data-csv', 'host_cuda_call_breakdown.csv')) as handle:
                    lines = handle.read().splitlines()
            finally:
                os.chdir(cwd)
        self.assertEqual(lines[0], '"Call","Group","T1 % Host time",'
                         '"T1 Calls","T1 Mean duration (us)"')
        self.assertEqual(lines[2], '"cudaLaunchKernel","Launch",5.000000,'
                         '25,4.000')


class LabelsFollowDefinitionsTest(unittest.TestCase):
    """The table labels (report, standard output, CSV files) are the names
    of metrics/definitions.yaml."""

    def test_labels_are_definition_names(self):
        import yaml
        from metrics.knowledge_base import DISPLAY_NAMES
        path = os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), 'metrics', 'definitions.yaml')
        with open(path) as handle:
            metrics = yaml.safe_load(handle)['metrics']
        docs = (gpuassessment.mod_device_work_doc,
                gpuassessment.mod_work_ratio_doc,
                gpuassessment.mod_kernel_pct_doc,
                gpuassessment.mod_sm_groups_doc,
                gpuassessment.mod_host_calls_doc,
                gpuassessment.mod_host_offload_doc)
        for doc in docs:
            for key, label in doc.items():
                name = metrics[key]['name']
                for old, shown in DISPLAY_NAMES.items():
                    name = name.replace(old, shown)
                expected = name
                if (key == 'dev_kernel_time'
                        or key in gpuassessment.DEVICE_WORK_SECONDS):
                    expected += ' (s)'
                self.assertEqual(label, expected, key)


if __name__ == '__main__':
    unittest.main()
