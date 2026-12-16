import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest import mock

from nsys2prvmetrics import (
    HWC_KEYS,
    compute_device_hwc_factors,
    create_device_hwc_factors,
    hwc_raw_data_doc,
    init_nsys2prv_cfgs,
    mod_device_hwc_factors_doc,
    parse_nsys2prv_hwc_integral,
)
from rawdata import create_raw_data, merge_trace_results, print_raw_data_csv


# Integrals (value x ns) of the vLLM b1 trace (Jesus's nsys2prv traces),
# computed with the hwc cfgs and checked against the .prv events.
B1_INTEGRALS = {
    'gr_active': 810115606573.0,
    'sms_active': 376165746411.0,
    'sm_issue': 20711797914.0,
    'tensor_active': 18640608063.0,
    'warps_in_flight': 56296122509.0,
    'unallocated_warps': 320784319318.0,
    'gpc_clock': 1543387258012957147136.0,
    'dram_read_unweighted': 537330952012.0,
    'dram_write_unweighted': 23523783757.0,
}
B1_RUNTIME_US = 53664645.850


def _raw_data(trace, integrals, runtime=B1_RUNTIME_US, devices=1):
    raw_data = {'runtime': {trace: runtime}, 'hwc_devices': {trace: devices}}
    for key, value in integrals.items():
        raw_data['hwc_' + key + '_int'] = {trace: value}
    return raw_data


class HwcIntegralParserTests(unittest.TestCase):

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self._tmpdir.cleanup()

    def _write(self, rows):
        path = os.path.join(self._tmpdir.name, 'hwc.stats.csv')
        with open(path, 'w') as f:
            f.write('\t1\t\n')
            for label, value in rows:
                f.write('{}\t{}\t\n'.format(label, value))
            f.write('\nNum. Cells\t1.00\t\nTotal\t0\t\n')
        return path

    def test_single_device(self):
        path = self._write([
            ('THREAD 1.1.1', '0.00'),
            ('CUDA-D0.S7', '0.00'),
            ('Metrics GPU0', '810115606573.00'),
        ])
        self.assertEqual(parse_nsys2prv_hwc_integral(path), (810115606573.0, 1))

    def test_devices_are_added(self):
        path = self._write([
            ('Metrics GPU0', '100.00'),
            ('CUDA-D1.S7', '0.00'),
            ('Metrics GPU1', '50.00'),
        ])
        self.assertEqual(parse_nsys2prv_hwc_integral(path), (150.0, 2))

    def test_without_metrics_threads(self):
        path = self._write([('THREAD 1.1.1', '0.00')])
        self.assertIsNone(parse_nsys2prv_hwc_integral(path))

    def test_missing_file(self):
        self.assertIsNone(parse_nsys2prv_hwc_integral(
            os.path.join(self._tmpdir.name, 'missing.csv')))
        self.assertIsNone(parse_nsys2prv_hwc_integral(None))

    def test_one_cfg_per_counter(self):
        root = os.path.join(os.path.dirname(__file__), '..', 'cfgs')
        cfgs = init_nsys2prv_cfgs(root)
        for key in HWC_KEYS:
            self.assertTrue(os.path.exists(cfgs['hwc_' + key]), key)


class HwcFactorsTests(unittest.TestCase):

    def test_b1_values(self):
        factors = compute_device_hwc_factors(_raw_data('b1', B1_INTEGRALS), 'b1')

        expected = {
            'dev_hwc_gpu_active': 15.10,
            'dev_hwc_sm_utilization': 2.56,
            'dev_hwc_sm_coverage': 46.43,
            'dev_hwc_sm_issue_eff': 5.51,
            'dev_hwc_achieved_occupancy': 14.97,
            'dev_hwc_tensor_activity': 2.30,
            'dev_hwc_dram_read': 66.33,
            'dev_hwc_dram_write': 2.90,
            'dev_hwc_gpc_clock': 1905.14,
        }
        self.assertEqual(list(factors), list(mod_device_hwc_factors_doc))
        for key, value in expected.items():
            self.assertAlmostEqual(factors[key], value, places=2, msg=key)

    def test_sm_utilization_is_coverage_times_issue(self):
        factors = compute_device_hwc_factors(_raw_data('b1', B1_INTEGRALS), 'b1')
        self.assertAlmostEqual(
            factors['dev_hwc_sm_utilization'],
            factors['dev_hwc_sm_coverage'] * factors['dev_hwc_sm_issue_eff'] / 100.0)

    def test_gpu_active_divides_by_devices(self):
        integrals = dict(B1_INTEGRALS, gr_active=2 * B1_INTEGRALS['gr_active'])
        factors = compute_device_hwc_factors(
            _raw_data('t', integrals, devices=2), 't')
        self.assertAlmostEqual(factors['dev_hwc_gpu_active'], 15.10, places=2)

    def test_gpu_active_uses_the_period_of_the_integrals(self):
        # The trace ends before the last samples (declared end shorter than
        # the period covered by the integrals): GPU Active uses the latter.
        raw_data = _raw_data('b1', B1_INTEGRALS, runtime=B1_RUNTIME_US / 2)
        raw_data['hwc_elapsed'] = {'b1': B1_RUNTIME_US}
        factors = compute_device_hwc_factors(raw_data, 'b1')
        self.assertAlmostEqual(factors['dev_hwc_gpu_active'], 15.10, places=2)

    def test_clock_already_in_mhz(self):
        integrals = dict(B1_INTEGRALS)
        integrals['gpc_clock'] = 1905.0 * B1_INTEGRALS['gr_active']
        factors = compute_device_hwc_factors(_raw_data('t', integrals), 't')
        self.assertAlmostEqual(factors['dev_hwc_gpc_clock'], 1905.0)

    def test_results_saved_without_the_dram_integrals(self):
        # Results saved before these integrals existed: only the DRAM
        # metrics are Non-Avail.
        integrals = dict(B1_INTEGRALS)
        del integrals['dram_read_unweighted'], integrals['dram_write_unweighted']
        factors = compute_device_hwc_factors(_raw_data('b1', integrals), 'b1')
        self.assertEqual(factors['dev_hwc_dram_read'], 'Non-Avail')
        self.assertEqual(factors['dev_hwc_dram_write'], 'Non-Avail')
        self.assertAlmostEqual(factors['dev_hwc_tensor_activity'], 2.30, places=2)

    def test_dram_in_partly_busy_samples(self):
        # Two 100 us samples: busy all the time at 80 % of the peak DRAM
        # bandwidth, then busy half the time at the same bandwidth, so the
        # sample reports GR Active 50 % and DRAM 40 %. While active the
        # bandwidth is 80 %; weighting DRAM by GR Active would give 66.7 %.
        period = 100000.0
        integrals = {key: 1.0 for key in HWC_KEYS}
        integrals['gr_active'] = (100.0 + 50.0) * period
        integrals['dram_read_unweighted'] = (80.0 + 40.0) * period
        integrals['dram_write_unweighted'] = 0.0
        factors = compute_device_hwc_factors(
            _raw_data('t', integrals, runtime=200.0), 't')
        self.assertAlmostEqual(factors['dev_hwc_dram_read'], 80.0)
        self.assertEqual(factors['dev_hwc_dram_write'], 0.0)
        self.assertAlmostEqual(factors['dev_hwc_gpu_active'], 75.0)

    def test_dram_times_gpu_active_is_the_average_over_the_run(self):
        # The average over the whole run (integral / elapsed time) is the
        # average while active times GPU Active.
        factors = compute_device_hwc_factors(_raw_data('b1', B1_INTEGRALS), 'b1')
        run_average = B1_INTEGRALS['dram_read_unweighted'] / (B1_RUNTIME_US * 1000.0)
        self.assertAlmostEqual(
            factors['dev_hwc_dram_read'] * factors['dev_hwc_gpu_active'] / 100.0,
            run_average)

    def test_without_counters(self):
        raw_data = {'runtime': {'t': 10.0}}
        factors = compute_device_hwc_factors(raw_data, 't')
        self.assertTrue(all(value == 'Non-Avail' for value in factors.values()))

    def test_idle_gpu(self):
        integrals = {key: 0.0 for key in HWC_KEYS}
        factors = compute_device_hwc_factors(_raw_data('t', integrals), 't')
        self.assertEqual(factors['dev_hwc_gpu_active'], 0.0)
        self.assertEqual(factors['dev_hwc_sm_utilization'], 'NaN')
        self.assertEqual(factors['dev_hwc_gpc_clock'], 'NaN')

    def test_create_for_trace_list(self):
        raw_data = _raw_data('b1', B1_INTEGRALS)
        for key in raw_data:
            raw_data[key]['extrae'] = 'Non-Avail'
        factors = create_device_hwc_factors(raw_data, ['b1', 'extrae'])
        self.assertAlmostEqual(factors['dev_hwc_sm_coverage']['b1'], 46.43, places=2)
        self.assertEqual(factors['dev_hwc_sm_coverage']['extrae'], 'Non-Avail')


class HwcRawDataTests(unittest.TestCase):

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self._cwd = os.getcwd()
        os.chdir(self._tmpdir.name)

    def tearDown(self):
        os.chdir(self._cwd)
        self._tmpdir.cleanup()

    def _rawdata_csv(self, raw_data, trace_list):
        with contextlib.redirect_stdout(io.StringIO()):
            print_raw_data_csv(raw_data, trace_list, {t: 1 for t in trace_list})
        with open('rawdata.csv') as f:
            return f.read()

    def test_rawdata_csv_without_counters_is_unchanged(self):
        raw_data = create_raw_data(['t'])
        content = self._rawdata_csv(raw_data, ['t'])
        for label in hwc_raw_data_doc.values():
            self.assertNotIn(label, content)

    def test_rawdata_csv_with_counters(self):
        raw_data = create_raw_data(['t', 'u'])
        raw_data['hwc_devices']['t'] = 1
        raw_data['hwc_elapsed']['t'] = B1_RUNTIME_US
        for key in HWC_KEYS:
            raw_data['hwc_' + key + '_int']['t'] = B1_INTEGRALS[key]
        content = self._rawdata_csv(raw_data, ['t', 'u'])
        for label in hwc_raw_data_doc.values():
            self.assertIn(label, content)
        self.assertIn('#GPUs with sampled hardware counters;1.00;Non-Avail', content)

    def test_merge_results_saved_without_counters(self):
        from rawdata import raw_data_doc
        result = {
            'trace': 't',
            'raw_data': {key: 0.0 for key in raw_data_doc},
            'io_data': {},
            'mpi_proc_count': None,
        }
        raw_data, _io, _mpi = merge_trace_results([result], ['t'])
        for key in hwc_raw_data_doc:
            self.assertEqual(raw_data[key]['t'], 'Non-Avail')


H = "<h3 class='gpu-assessment-heading'>"


class HwcOutputTests(unittest.TestCase):

    def setUp(self):
        raw_data = _raw_data('b1', B1_INTEGRALS)
        for key in raw_data:
            raw_data[key]['extrae'] = 'Non-Avail'
        self.factors = create_device_hwc_factors(raw_data, ['b1', 'extrae'])

    def test_has_metrics(self):
        from hybridmetrics import has_device_hwc_metrics
        self.assertTrue(has_device_hwc_metrics(self.factors, ['b1', 'extrae']))
        self.assertFalse(has_device_hwc_metrics(self.factors, ['extrae']))
        self.assertFalse(has_device_hwc_metrics(None, ['b1']))

    def test_value_format(self):
        from hybridmetrics import format_device_hwc_value
        self.assertEqual(format_device_hwc_value('dev_hwc_gpc_clock', 1905.14), '1905')
        self.assertEqual(format_device_hwc_value('dev_hwc_sm_coverage', 46.4336), '46.43%')
        self.assertEqual(format_device_hwc_value('dev_hwc_sm_coverage', 'Non-Avail'), 'Non-Avail')
        self.assertEqual(format_device_hwc_value('dev_hwc_sm_coverage', float('nan')), 'NaN')

    def test_indicator_plot(self):
        from hybridmetrics import (
            DEVICE_HWC_HEATMAP_KEYS,
            DEVICE_HWC_INDICATOR_KEYS,
            plots_device_hwc_indicators_matplot,
        )
        self.assertEqual(
            list(DEVICE_HWC_HEATMAP_KEYS) + list(DEVICE_HWC_INDICATOR_KEYS),
            sorted(mod_device_hwc_factors_doc,
                   key=lambda k: (k not in DEVICE_HWC_HEATMAP_KEYS,
                                  list(mod_device_hwc_factors_doc).index(k))))
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmpdir:
            os.chdir(tmpdir)
            try:
                with mock.patch('hybridmetrics._build_hybrid_configuration_labels',
                                return_value=['5 (1x4) [1D]']):
                    plots_device_hwc_indicators_matplot(
                        self.factors, ['b1'], {}, {}, {}, {}, {})
                for ext in ('png', 'pdf'):
                    self.assertTrue(os.path.exists(
                        'table_device_hwc_indicators_matplot.' + ext))
            finally:
                os.chdir(cwd)

    def test_talp_domain_plots(self):
        from hybridmetrics import plots_talp_efficiency_table_matplot
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmpdir:
            os.chdir(tmpdir)
            try:
                with open('talp_metrics.csv', 'w') as f:
                    f.write('"Metric",A,B\n'
                            '"HOST Global efficiency",81.66,42.06\n'
                            '"-- Host Parallel efficiency",81.66,52.87\n'
                            '"DEVICE Global efficiency",12.55,6.46\n'
                            '"-- Device Parallel efficiency",12.55,54.56\n')
                plots_talp_efficiency_table_matplot(
                    ['a', 'b'], {}, {}, {}, {}, {}, None)
                for name in ('talp', 'talp_host', 'talp_device'):
                    self.assertTrue(os.path.exists(
                        'efficiency_table_{}_matplot.png'.format(name)), name)
            finally:
                os.chdir(cwd)

    def test_report_view(self):
        from interactiveplots import _build_device_hwc_section, _has_device_hwc_metrics
        metrics_result = {'device_hwc_factors': self.factors}
        self.assertTrue(_has_device_hwc_metrics(metrics_result, ['b1']))
        self.assertFalse(_has_device_hwc_metrics(metrics_result, ['extrae']))
        self.assertFalse(_has_device_hwc_metrics({}, ['b1']))

        html = _build_device_hwc_section(
            metrics_result, ['b1'], ['T1'], trace_header_note='')
        self.assertIn('SM Utilization', html)
        self.assertIn('1905\u00a0MHz', html)
        self.assertIn('46.43%', html)

    def test_complementary_metrics_layout(self):
        """Numbered sections in the order of the analysis: GPU Execution
        Characterization, SM Utilization, GPU Resource Activity (with a
        normalization selector), Device Workload and Scalability (Ratios /
        Scalability, two or more traces) and Host Time Decomposition."""
        from interactiveplots import (_build_device_hwc_section,
                                      _build_execution_domains_section)
        factors = {key: dict(values, b2=values['b1'])
                   for key, values in self.factors.items()}
        metrics_result = {
            'device_hwc_factors': factors,
            'device_factors': {'dev_comp_scale': {'b1': 100.0, 'b2': 125.0}},
            'device_work_factors': {
                'dev_kernel_time': {'b1': 1.76, 'b2': 2.82},
                'dev_dram_read_scale': {'b1': 100.0, 'b2': 133.3}},
            'work_ratio_factors': {
                'dev_workload_ratio': {'b1': 1.0, 'b2': 2.0},
                'dev_dram_read_ratio': {'b1': 1.0, 'b2': 1.5}},
            'kernel_pct_factors': {
                'dev_dram_read_kernel_pct': {'b1': 75.2, 'b2': 76.8},
                'dev_tensor_kernel_pct': {'b1': 2.13, 'b2': 30.3}},
            'host_calls_factors': {
                'host_time_framework': {'b1': 86.2, 'b2': 31.9}},
        }
        html = _build_device_hwc_section(
            metrics_result, ['b1', 'b2'], ['T1', 'T2'], trace_header_note='')
        # The titles are also named in "How to read this view": look only at
        # the blocks after it.
        body = html[html.index('</details>'):]
        # Times first, then the GPU counters (meeting 2026-12-11): the
        # SM Utilization Efficiency is a part (h4) of the last section.
        headings = ["<h3 class='gpu-assessment-heading'>Host Runtime Activity<",
                    "<h3 class='gpu-assessment-heading'>Algorithmic Operation Counts (Normalized)<",
                    "<h3 class='gpu-assessment-heading'>Microarchitectural Resource Utilization During Active Periods<",
                    "<h4 class='cm-part-heading'>SM Utilization Efficiency<"]
        positions = [body.index(text) for text in headings]
        self.assertEqual(positions, sorted(positions))
        # One title per table: no numbers, no questions.
        self.assertNotIn("cm-question", body)
        self.assertNotIn(H + "1. ", body)
        # No Read: lines: the Metric Details explain each value.
        self.assertNotIn('<strong>Read:</strong>', body)
        self.assertIn('2.00\u00d7', html)
        self.assertIn('75.20%', html)
        self.assertNotIn('>GPU Hardware Counters<', html)

        # Compute and memory intensity: both normalizations of each unit, compute before
        # memory, rows tagged for the selector (Kernel time | GPU
        # activity, Kernel time first).
        use = body[body.index("<h3 class='gpu-assessment-heading'>Microarchitectural Resource Utilization During Active Periods<"):body.index("<h4 class='cm-part-heading'>SM Utilization Efficiency<")]
        rows = [use.index(key) for key in (
            "'dev_tensor_kernel_pct'", "'dev_hwc_tensor_activity'",
            "'dev_dram_read_kernel_pct'", "'dev_hwc_dram_read'")]
        self.assertEqual(rows, sorted(rows))
        self.assertLess(use.index('>Memory: DRAM Read Bandwidth'), rows[2])
        self.assertIn("data-cm-mode='kernel'", use)
        self.assertIn("<tr class='cm-norm-kernel'>", use)
        self.assertIn("<tr class='cm-norm-gpu'>", use)
        self.assertNotIn(">Both<", use)
        self.assertLess(use.index(">Kernel time<"),
                        use.index(">GPU activity<"))

        # Work growth: ratios shown first, scalability as the other view,
        # with the Device Computation Scalability of the model.
        work = body[body.index("<h3 class='gpu-assessment-heading'>Algorithmic Operation Counts (Normalized)<"):body.index("<h3 class='gpu-assessment-heading'>Microarchitectural Resource Utilization During Active Periods<")]
        # A group with rows of one normalization only: its heading is hidden
        # with them (no heading without rows in the other view).
        import interactiveplots
        card = interactiveplots._build_grouped_indicator_card_html(
            [('Mixed', [('a', 'A', 'kernel'), ('b', 'B', 'gpu')]),
             ('Basis', [('c', 'C', 'compute')])],
            {key: {key: {'t': 1.0}} for key in 'abc'}, ['t'], ['T'],
            section_id='device-hwc', header=None, intro=None,
            export_name='x', table_label='X')
        self.assertIn("<tr class='gpu-assessment-group'>", card)
        self.assertIn("<tr class='gpu-assessment-group cm-norm-compute'>",
                      card)
        # No trends plot: the SM Utilization Efficiency table has the values.
        self.assertNotIn('SM Utilization Trends', body)
        self.assertIn("data-cm-mode='ratios'", work)
        self.assertLess(work.index('cm-view-ratios'),
                        work.index('cm-view-scalability'))
        ratios = work[work.index('cm-view-ratios'):
                      work.index('cm-view-scalability')]
        self.assertIn("'dev_dram_read_ratio'", ratios)
        self.assertNotIn('%', ratios.split('</thead>')[1])
        scalability = work[work.index('cm-view-scalability'):]
        # Device Computation Scalability is a factor of the Heterogeneous
        # Model: shown there, not in this table (only its unscaled value).
        self.assertNotIn("'dev_comp_scale'", scalability)
        self.assertNotIn('125.00%', scalability)
        self.assertIn("'dev_dram_read_scale'", scalability)

        # The values open the Metric Details of this view.
        self.assertIn("selectMetricCell(this, 'device-hwc', "
                      "'dev_dram_read_kernel_pct'", html)
        self.assertIn('"dev_dram_read_ratio"', html)

        # Evidence for the Metric Details of the factors (no box in the
        # view), with the anchors of the sections.
        self.assertNotIn('From the Heterogeneous Model', body)
        self.assertIn("id='device-hwc-cm-host_calls'", body)
        evidence = json.loads(html.split(
            'window.complementaryEvidence = ')[1].split(';</script>')[0])
        self.assertEqual(
            [item['section'] for item in evidence['dev_comp_scale']],
            ['workload', 'activity'])
        # Device Offload Efficiency (Host domain): the Host time split.
        self.assertEqual([item['section'] for item in evidence['dev_offload_eff']],
                         ['host_calls'])
        self.assertEqual(evidence['host_parallel_eff'][0]['title'],
                         'Host Runtime Activity')

        # One trace: no workload section.
        single = _build_device_hwc_section(
            metrics_result, ['b1'], ['T1'], trace_header_note='')
        single_body = single[single.index('</details>'):]
        self.assertNotIn('Algorithmic Operation Counts (Normalized)<', single_body)
        self.assertIn("<h3 class='gpu-assessment-heading'>Host Runtime Activity<", single_body)
        # Without the workload section, its links are left out.
        single_evidence = json.loads(single_body.split(
            'window.complementaryEvidence = ')[1].split(';</script>')[0])
        self.assertEqual(
            [item['section'] for item in single_evidence['dev_comp_scale']],
            ['activity'])

        # They are not in the Heterogeneous Model view.
        execution_html = _build_execution_domains_section(
            [], [], {}, {}, ['b1'], ['T1'], '', metrics_result=metrics_result)
        self.assertNotIn('Algorithmic Operation Counts', execution_html)
        self.assertNotIn('Host Runtime Activity', execution_html)

    def test_printable_complementary_metrics(self):
        """The printable report has the same sections without selectors:
        both normalizations and the ratios."""
        from interactiveplots import _build_printable_device_hwc_section
        factors = {key: dict(values, b2=values['b1'])
                   for key, values in self.factors.items()}
        metrics_result = {
            'device_hwc_factors': factors,
            'device_work_factors': {
                'dev_dram_read_scale': {'b1': 100.0, 'b2': 133.3}},
            'work_ratio_factors': {
                'dev_workload_ratio': {'b1': 1.0, 'b2': 2.0}},
            'kernel_pct_factors': {
                'dev_dram_read_kernel_pct': {'b1': 75.2, 'b2': 76.8}},
        }
        html = _build_printable_device_hwc_section(
            metrics_result, ['b1', 'b2'], ['T1', 'T2'], '', 5)
        self.assertLess(html.index("<h3 class='gpu-assessment-heading'>Microarchitectural Resource Utilization During Active Periods<"),
                        html.index("<h4 class='cm-part-heading'>SM Utilization Efficiency<"))
        self.assertIn("<h3 class='gpu-assessment-heading'>Algorithmic Operation Counts (Normalized)<", html)
        self.assertNotIn('cm-switch', html)
        self.assertIn("'dev_dram_read_kernel_pct'", html)
        self.assertIn("'dev_hwc_dram_read'", html)
        self.assertIn("'dev_workload_ratio'", html)
        self.assertNotIn("'dev_dram_read_scale'", html)
        self.assertNotIn('From the Heterogeneous Model', html)
        self.assertNotIn('window.complementaryEvidence', html)

    def test_host_calls_bar(self):
        """Host Time Decomposition: a stacked bar per execution above the
        table, labels only on the large segments, legend with the short
        names in the fixed order."""
        from interactiveplots import (_build_host_calls_bar_html,
                                      _build_device_hwc_section)
        factors = {
            'host_time_framework': {'b1': 86.16, 'b2': 31.86},
            'host_time_launch': {'b1': 12.87, 'b2': 3.28},
            'host_time_sync': {'b1': 0.13, 'b2': 64.27},
            'host_time_memory': {'b1': 0.27, 'b2': 0.22},
            'host_time_graph': {'b1': 0.0, 'b2': 0.0},
            'host_time_other': {'b1': 0.57, 'b2': 0.37},
        }
        bar = _build_host_calls_bar_html(factors, ['b1', 'b2'], ['T1', 'T2'])
        self.assertIn("class='cm-host-bar'", bar)
        names = [bar.index('"name":"{}"'.format(name)) for name in
                 ('Outside CUDA', 'Launch', 'Sync', 'Memory', 'Other calls')]
        self.assertEqual(names, sorted(names))
        # A part that is 0 in every execution has no segment.
        self.assertNotIn('"name":"Graph"', bar)
        self.assertIn('"86.2%"', bar)
        self.assertNotIn('"0.1%"', bar)
        self.assertEqual(_build_host_calls_bar_html({}, ['b1'], ['T1']), '')

        html = _build_device_hwc_section(
            {'host_calls_factors': factors}, ['b1', 'b2'], ['T1', 'T2'],
            trace_header_note='')
        body = html[html.index('</details>'):]
        self.assertLess(body.index("class='cm-host-bar'"),
                        body.index("'host_time_framework'"))

    def test_metric_details_ranged_texts(self):
        """Interpretation of the indicators: texts that state their own
        condition ("Below 1: ...") are shown without the "Low values:"
        prefix, one per line. The script is in a Python string, so the
        newline and the regex must reach the browser escaped."""
        from interactiveplots import _build_interactive_report_document
        html = _build_interactive_report_document("")
        self.assertIn('return "\\n" + (/^(Below|Above)\\b/.test(text)', html)
        self.assertIn('ranged("High values: ", info.high)', html)

    def test_call_breakdown_card(self):
        """Expandable CUDA call breakdown under the Host table: the calls
        with the largest share first, a dash for a call missing in a trace,
        open in the printable report."""
        from interactiveplots import _build_call_breakdown_html
        rows = [
            {'call': 'cudaEventSynchronize', 'group': 'sync',
             'traces': {'b2': {'time_us': 8e6, 'pct': 64.2, 'count': 293,
                               'mean_us': 27302.5}}},
            {'call': 'cudaLaunchKernel', 'group': 'launch',
             'traces': {'b1': {'time_us': 2e5, 'pct': 6.3, 'count': 52256,
                               'mean_us': 3.8},
                        'b2': {'time_us': 2e5, 'pct': 1.8, 'count': 60988,
                               'mean_us': 3.8}}},
        ]
        html = _build_call_breakdown_html(rows, ['b1', 'b2'], ['T1', 'T2'])
        self.assertIn("<details class='cm-call-breakdown'>", html)
        self.assertIn('CUDA call breakdown (2 of 2 calls)', html)
        self.assertLess(html.index('cudaEventSynchronize'),
                        html.index('cudaLaunchKernel'))
        self.assertIn('52,256', html)
        self.assertIn('27,302.5', html)
        self.assertIn("<td colspan='3'>\u2013</td>", html)
        self.assertIn('host_cuda_call_breakdown.csv', html)
        # Warning about the timeline at full zoom.
        self.assertIn('frequent short calls fill the timeline', html)
        printable = _build_call_breakdown_html(rows, ['b1', 'b2'],
                                               ['T1', 'T2'], printable=True)
        self.assertIn("<details class='cm-call-breakdown' open>", printable)
        self.assertEqual(_build_call_breakdown_html([], ['b1'], ['T1']), '')
        # Paraver command of each execution with its view (not printed).
        views = {'b2': ('/t/b2.prv', '/o/cfgs-report/b2.cuda_calls_by_name.cfg')}
        html = _build_call_breakdown_html(rows, ['b1', 'b2'], ['T1', 'T2'],
                                          paraver_views=views)
        self.assertIn('Copy Paraver command: T2', html)
        self.assertNotIn('Copy Paraver command: T1', html)
        self.assertIn('wxparaver &quot;/t/b2.prv&quot; '
                      '&quot;/o/cfgs-report/b2.cuda_calls_by_name.cfg&quot;',
                      html)
        self.assertNotIn('Copy Paraver command', _build_call_breakdown_html(
            rows, ['b1', 'b2'], ['T1', 'T2'], printable=True,
            paraver_views=views))

    def test_view_without_counter_samples(self):
        """Traces without GPU counters keep the indicators from events."""
        from interactiveplots import (_build_device_hwc_section,
                                      _has_complementary_metrics)
        metrics_result = {
            'device_work_factors': {'dev_kernel_time': {'b1': 1.76}},
            'host_calls_factors': {'host_time_framework': {'b1': 86.2}},
        }
        self.assertTrue(_has_complementary_metrics(metrics_result, ['b1']))
        self.assertFalse(_has_complementary_metrics({}, ['b1']))
        # Only nsys2prv traces: Extrae GPU traces (kernel time from events)
        # will get their own view.
        self.assertTrue(_has_complementary_metrics(
            metrics_result, ['b1'], {'b1': 'nsys2prv+CUDA'}))
        self.assertFalse(_has_complementary_metrics(
            metrics_result, ['b1'], {'b1': 'Detailed+MPI+CUDA'}))
        html = _build_device_hwc_section(
            metrics_result, ['b1'], ['T1'], trace_header_note='')
        # Without counters: characterization (kernel time) and Host only
        # (the titles are also listed in "How to read this view").
        body = html[html.index('</details>'):]
        self.assertIn("<h3 class='gpu-assessment-heading'>Kernel Time and Profiling<", body)
        self.assertIn("<h3 class='gpu-assessment-heading'>Host Runtime Activity<", body)
        self.assertNotIn('data-export-name="device-hwc"', html)
        self.assertNotIn('During Active Periods<', body)
        self.assertNotIn('SM Issue Efficiency<', body)
        self.assertNotIn('device-hwc-patterns', html)
        self.assertNotIn('efficiency-scale-panel', html)

    def test_report_indicator_details(self):
        import json
        import re
        from interactiveplots import _build_device_hwc_section
        html = _build_device_hwc_section(
            {'device_hwc_factors': self.factors}, ['b1'], ['T1'],
            trace_header_note='')

        # Indicator values open the Metric Details of the view.
        self.assertIn(
            "selectMetricCell(this, 'device-hwc', 'dev_hwc_gpc_clock'", html)

        info = json.loads(re.search(
            r'window\["metricInfo_device-hwc"\] = (\{.*?\});\n', html).group(1))
        self.assertTrue(info['dev_hwc_gpc_clock']['indicator'])
        self.assertEqual(info['dev_hwc_gpc_clock']['unit'], 'MHz')
        self.assertEqual(info['dev_hwc_dram_read']['unit'], '%')
        self.assertTrue(info['dev_hwc_dram_read']['action'])
        self.assertIn('SM Issue Efficiency', info['dev_hwc_dram_read']['reading'])
        # Analysis focus collapsed in the view, with both normalizations.
        self.assertIn('<details class="analysis-guide-note device-hwc-scope">', html)
        self.assertIn('<em>Relative to kernel\n                time</em>', html)
        # Diagnostic path collapsed in the view.
        self.assertIn("<details class=\"analysis-guide-note device-hwc-patterns\">\n"
                      "        <summary>Diagnostic path</summary>", html)
        self.assertIn('not sufficient evidence of power or', html)
        # The path follows the diagnostic workflow of the User Guide.
        self.assertLess(html.index('Low SM Coverage</strong>'),
                        html.index('High SM Coverage + low SM Issue Efficiency'))
        self.assertLess(html.index('High SM Coverage + low SM Issue Efficiency'),
                        html.index('Low Achieved Occupancy</strong>'))
        # The SM chain keeps the efficiency interpretation.
        self.assertNotIn('indicator', info['dev_hwc_sm_utilization'])


class ComplementaryEvidenceLinkTests(unittest.TestCase):
    """Metric Details > Complementary evidence: the links are the section
    titles, without a repeated "Complementary Metrics:" prefix (meeting
    with the POP team, 2026-12-11)."""

    def test_links_are_the_section_titles(self):
        import interactiveplots as ip
        document = ip._build_interactive_report_document("<p>views</p>")
        self.assertIn("link.textContent = item.title;", document)
        self.assertNotIn('"Complementary Metrics: " + item.title', document)


if __name__ == '__main__':
    unittest.main()

