"""Split of the Device communication time outside compute kernels (D) of each
GPU by operation, and of the Communication loss of the Device time model
(Complementary Metrics, Device Communication Efficiency).

The parts of each GPU add up to its D: time shared by several operations goes
to the first part of COMM_SPLIT_PARTS (NCCL first). The Communication loss,
max(K + D) - max K, is split in the shares of D of the GPU with max(K + D)."""

import json
import re
import unittest

import gpuassessment
import interactiveplots as ip
from gpuassessment import (comm_split_part, device_comm_by_name,
                           device_comm_split)

NCCL = {46: 'ncclDevKernel_SendRecv'}
MEMORY = {40: 'CUDA memcpy Host-to-Device', 41: 'CUDA memcpy Device-to-Host',
          42: 'CUDA memset', 43: 'cudaMemcpy'}


class PartTests(unittest.TestCase):

    def test_part_of_each_operation(self):
        self.assertEqual(comm_split_part('nccl', 'ncclDevKernel_SendRecv'),
                         'nccl')
        self.assertEqual(comm_split_part('comm_kernel', 'copy_kernel'),
                         'comm_kernel')
        # The direction of the copy first, then the words of the name.
        self.assertEqual(comm_split_part('memory', 'cudaMemcpy', 'd2h'), 'd2h')
        self.assertEqual(comm_split_part('memory', 'CUDA memcpy HtoD'), 'h2d')
        self.assertEqual(comm_split_part('memory', 'CUDA memcpy PtoP'), 'd2d')
        self.assertEqual(comm_split_part('memory', 'CUDA memset'), 'memset')
        self.assertEqual(comm_split_part('memory', 'cudaMemcpy'), 'memory')


class SplitTests(unittest.TestCase):

    def test_parts_add_up_to_the_union_outside_kernels(self):
        # NCCL 0-10 and a copy 5-15 on the same GPU, a compute kernel 12-20:
        # the copy only adds 10-12; the union outside kernels is 12 us.
        parts = {}
        device_comm_by_name(
            {'THREAD 1.1.2': 'g0', 'THREAD 1.1.3': 'g0'},
            nccl_rows=[('THREAD 1.1.2', 0.0, 10.0, 46.0)], nccl_names=NCCL,
            memcpy_rows=[('THREAD 1.1.3', 5.0, 15.0, 40.0)],
            memory_names=MEMORY, part_intervals=parts)
        self.assertEqual(sorted(parts['g0']), ['h2d', 'nccl'])
        split = device_comm_split(parts, {'g0': [(12.0, 20.0)]})
        self.assertEqual(list(split['g0']), ['nccl', 'h2d'])
        self.assertAlmostEqual(split['g0']['nccl'], 10.0)
        self.assertAlmostEqual(split['g0']['h2d'], 2.0)

    def test_parts_inside_kernels_are_left_out(self):
        parts = {}
        device_comm_by_name(
            {'THREAD 1.1.2': 'g0'},
            memcpy_rows=[('THREAD 1.1.2', 0.0, 4.0, 42.0)],
            memory_names=MEMORY, part_intervals=parts)
        split = device_comm_split(parts, {'g0': [(0.0, 10.0)]})
        self.assertEqual(split['g0'], {})

    def test_direction_of_the_copy(self):
        # Extrae: the operation is the call; the direction comes from the
        # copy of the stream that falls in it.
        parts = {}
        device_comm_by_name(
            {'THREAD 1.1.2': 'g0'},
            memcpy_rows=[('THREAD 1.1.2', 0.0, 4.0, 43.0)],
            memory_names=MEMORY, part_intervals=parts,
            memcpy_sizes={'THREAD 1.1.2': ([1.0], [(1024, 'd2d')])})
        self.assertEqual(list(parts['g0']), ['d2d'])


def gpu_time_raw(splits):
    """Two GPUs: g0 with K 3 s, D 2 s; g1 with K 4 s, D 0.5 s; E 6 s."""
    return {'gpu_time': {'t': [
        {'device': 'g0', 'compute_us': 3.0e6, 'comm_us': 2.0e6,
         'idle_us': 1.0e6, 'idle': None},
        {'device': 'g1', 'compute_us': 4.0e6, 'comm_us': 0.5e6,
         'idle_us': 1.5e6, 'idle': None}]},
        'runtime': {'t': 6.0e6}, 'device_comm_split': {'t': splits}}


class GpuTimeTests(unittest.TestCase):

    def test_split_adds_up_to_d(self):
        rows = gpuassessment.create_gpu_time(gpu_time_raw({
            'g0': {'nccl': 1.5e6, 'h2d': 0.5e6},
            # Operations found for 0.3 s of 0.5 s: the rest is 'other'.
            'g1': {'d2h': 0.3e6}}), ['t'])['t']
        self.assertEqual(rows[0]['comm_split'], {'nccl': 1.5, 'h2d': 0.5})
        self.assertAlmostEqual(rows[1]['comm_split']['d2h'], 0.3)
        self.assertAlmostEqual(rows[1]['comm_split']['other'], 0.2)

    def test_split_larger_than_d_is_scaled(self):
        rows = gpuassessment.create_gpu_time(gpu_time_raw({
            'g0': {'nccl': 3.0e6, 'h2d': 1.0e6}}), ['t'])['t']
        self.assertAlmostEqual(rows[0]['comm_split']['nccl'], 1.5)
        self.assertAlmostEqual(rows[0]['comm_split']['h2d'], 0.5)
        self.assertIsNone(rows[1]['comm_split'])

    def test_without_split(self):
        raw = gpu_time_raw({})
        del raw['device_comm_split']
        rows = gpuassessment.create_gpu_time(raw, ['t'])['t']
        self.assertIsNone(rows[0]['comm_split'])


def figure_traces(html):
    """Traces of the first plotly figure of a block of HTML."""
    match = re.search(r'Plotly\.newPlot\(\s*"[^"]+",\s*', html)
    data, _end = json.JSONDecoder().raw_decode(html, match.end())
    return data


class PlotTests(unittest.TestCase):

    def rows(self):
        return gpuassessment.create_gpu_time(gpu_time_raw({
            'g0': {'nccl': 1.5e6, 'h2d': 0.5e6}, 'g1': {'d2h': 0.5e6}}),
            ['t'])

    def test_device_model_splits_the_communication_loss(self):
        html = ip._build_device_model_html(self.rows(), ['t'], ['T'], 'comm')
        parts = {trace['name']: trace['x'] for trace in figure_traces(html)
                 if trace['name'].startswith('Communication loss')}
        # Loss = max(K + D) - max K = 5 - 4 = 1 s = 16.67% of E, in the
        # shares of D of g0 (the GPU with max(K + D)): 75% NCCL, 25% H2D.
        self.assertEqual(sorted(parts), [
            'Communication loss: NCCL',
            'Communication loss: copies Host-to-Device'])
        self.assertAlmostEqual(parts['Communication loss: NCCL'][0],
                               100.0 * 0.75 / 6.0)
        self.assertAlmostEqual(
            parts['Communication loss: copies Host-to-Device'][0],
            100.0 * 0.25 / 6.0)
        self.assertIn('of the Communication loss', html)

    def test_other_sections_keep_one_communication_loss(self):
        html = ip._build_device_model_html(self.rows(), ['t'], ['T'],
                                           'load_balance')
        names = [trace['name'] for trace in figure_traces(html)]
        self.assertIn('Communication loss', names)
        self.assertNotIn('Communication loss: NCCL', names)

    def test_device_model_legend_in_every_execution(self):
        # The legend of each execution, not only of the last one: the
        # traces of the hidden executions are not in the legend anyway.
        rows = self.rows()
        rows['u'] = rows['t']
        traces = figure_traces(ip._build_device_model_html(
            rows, ['t', 'u'], ['T', 'U'], 'comm'))
        first = [trace for trace in traces if trace.get('visible') is False]
        self.assertTrue(first)
        self.assertTrue(all(trace.get('showlegend', True) for trace in traces))

    def test_device_model_width_capped(self):
        # On big screens the time models do not follow the browser width.
        html = ip._build_device_model_html(self.rows(), ['t'], ['T'], 'comm')
        self.assertIn("cm-time-model", html)
        self.assertGreaterEqual(ip.CM_TIME_MODEL_MAX_WIDTH, 1000)

    def test_gpu_time_split_by_operation(self):
        html = ip._build_gpu_time_html(self.rows(), ['t'], ['T'])
        series = {trace['name']: trace['y'] for trace in figure_traces(html)
                  if trace['name'].startswith('Communication')}
        self.assertEqual(series, {
            'Communication: NCCL': [1.5, 0.0],
            'Communication: copies Host-to-Device': [0.5, 0.0],
            'Communication: copies Device-to-Host': [0.0, 0.5]})

    def test_gpu_time_without_split(self):
        rows = gpuassessment.create_gpu_time(
            dict(gpu_time_raw({}), device_comm_split={}), ['t'])
        html = ip._build_gpu_time_html(rows, ['t'], ['T'])
        names = [trace['name'] for trace in figure_traces(html)]
        self.assertIn('Communication not overlapping with computation', names)


if __name__ == '__main__':
    unittest.main()
