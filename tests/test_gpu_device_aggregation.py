import os
import tempfile
import contextlib
import io
import unittest

from hybridmetrics import _device_activity_recorded, gpu_useful_per_device
from rawdata import aggregate_gpu_metrics_from_stream_stats


# 1 MPI rank with 1 host thread and 2 streams of the same device.
ROW = """\
LEVEL CPU SIZE 3
1.node1
2.node1
3.node1

LEVEL NODE SIZE 1
node1

LEVEL THREAD SIZE 3
THREAD 1.1.1
CUDA-D1.S1-node1
CUDA-D1.S2-node1
"""

# Paramedir timeline export: thread, start, duration, value.
# Useful (Running state):
#  - stream 1 from 0 to 100, stream 2 from 50 to 150 (kernels);
#  - host thread from 0 to 500: host computation, ignored.
USEFUL = """\
#paramedir timeline
1.1.1\t0\t500\t1
1.1.2\t0\t100\t1
1.1.2\t100\t100\t0
1.1.3\t50\t100\t1
"""

# Memory transfer (state 17, value 1):
#  - stream 1 from 140 to 200: 140-150 overlaps the kernel on stream 2,
#    so only 150-200 (50 us) is a non-overlapped transfer;
#  - host thread from 300 to 400: host side of a synchronous copy, ignored.
MEMTRANSFER = """\
#paramedir timeline
1.1.1\t300\t100\t1
1.1.2\t140\t60\t1
1.1.2\t200\t100\t0
"""


class GpuDeviceAggregationTests(unittest.TestCase):

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self._tmpdir.cleanup()

    def _write(self, name, content):
        path = os.path.join(self._tmpdir.name, name)
        with open(path, "w") as f:
            f.write(content)
        return path

    def _aggregate(self):
        return aggregate_gpu_metrics_from_stream_stats(
            self._write("useful.csv", USEFUL),
            self._write("memtransfer.csv", MEMTRANSFER),
            self._write("trace.row", ROW),
        )

    def test_useful_is_union_of_streams(self):
        result = self._aggregate()
        self.assertAlmostEqual(result["useful_device_total"], 150.0)

    def test_only_non_overlapped_stream_transfers_count(self):
        result = self._aggregate()
        # useful 150 + non-overlapped transfer 50; host interval ignored.
        self.assertAlmostEqual(result["useful_memtransf_device_total"], 200.0)

    def test_not_created_needs_all_the_streams(self):
        # Stream 1 not created from 300 to 500, stream 2 from 0 to 50 and
        # from 280 to 600; the host thread is ignored. The GPU is not
        # created only when both streams are: 300 to 500, after its last
        # transfer (200).
        result = aggregate_gpu_metrics_from_stream_stats(
            self._write("useful.csv", USEFUL),
            self._write("memtransfer.csv", MEMTRANSFER),
            self._write("trace.row", ROW),
            notcreated_stats_path=self._write("notcreated.csv", (
                "#paramedir timeline\n"
                "1.1.1\t0\t900\t1\n"
                "1.1.2\t300\t200\t1\n"
                "1.1.3\t0\t50\t1\n"
                "1.1.3\t280\t320\t1\n")),
        )
        device = next(iter(result["per_device"].values()))
        self.assertEqual(device["not_created_intervals"], [(300.0, 500.0)])
        # Without the file: no time with the GPU not created.
        device = next(iter(self._aggregate()["per_device"].values()))
        self.assertEqual(device["not_created_intervals"], [])

    def test_not_created_between_kernels_is_idle(self):
        # Kernels from 100 to 200 and from 400 to 500 on stream 1; both
        # streams in Not created from 0 to 100 (before the GPU exists), from
        # 250 to 350 (a gap between kernels, as some Extrae versions write
        # it) and from 500 to 700 (after the last kernel).
        result = aggregate_gpu_metrics_from_stream_stats(
            self._write("useful2.csv", "#paramedir timeline\n"
                        "1.1.2\t100\t100\t1\n1.1.2\t400\t100\t1\n"),
            None, self._write("trace.row", ROW),
            notcreated_stats_path=self._write("notcreated2.csv", (
                "#paramedir timeline\n"
                "1.1.2\t0\t100\t1\n1.1.2\t250\t100\t1\n"
                "1.1.2\t500\t200\t1\n"
                "1.1.3\t0\t700\t1\n")),
        )
        device = next(iter(result["per_device"].values()))
        self.assertEqual(device["not_created_intervals"],
                         [(0.0, 100.0), (500.0, 700.0)])

    def test_host_intervals_are_not_reported(self):
        result = self._aggregate()
        self.assertEqual(result["unknown_memtransfer_threads"], [])
        self.assertEqual(result["unknown_useful_threads"], [])


# Kernel of each burst (kernel_values_streams.cfg, --comm-kernels):
#  - stream 1: kernel 5 from 0 to 60 (a communication kernel), kernel 7
#    from 60 to 100;
#  - stream 2: kernel 7 from 50 to 150.
KERNEL_VALUES = """\
#paramedir timeline
1.1.1\t0\t500\t0
1.1.2\t0\t60\t5
1.1.2\t60\t40\t7
1.1.2\t100\t100\t0
1.1.3\t50\t100\t7
"""


class GpuCommKernelsTests(GpuDeviceAggregationTests):
    """--comm-kernels on Extrae traces."""

    def _aggregate_comm(self, values):
        return aggregate_gpu_metrics_from_stream_stats(
            self._write("useful.csv", USEFUL),
            self._write("memtransfer.csv", MEMTRANSFER),
            self._write("trace.row", ROW),
            comm_kernel_stats_path=self._write("kernels.csv", KERNEL_VALUES),
            comm_kernel_values=values,
        )

    def test_without_comm_kernels_nothing_changes(self):
        before = self._aggregate()
        after = self._aggregate_comm([])
        for key in ("useful_device_total", "useful_memtransf_device_total",
                    "useful_device_max", "useful_device_by_rank"):
            self.assertEqual(before[key], after[key])
        self.assertAlmostEqual(after["comm_kernel_total"], 0.0)
        self.assertAlmostEqual(after["kernel_total"], 150.0)

    def test_comm_kernel_moves_to_communication(self):
        result = self._aggregate_comm([5])
        # Stream 1 useful 60-100, stream 2 50-150: the GPU is useful 50-150
        # (the comm kernel 50-60 overlaps a kernel of stream 2).
        self.assertAlmostEqual(result["useful_device_total"], 100.0)
        self.assertAlmostEqual(result["useful_device_by_rank"][0], 100.0)
        self.assertAlmostEqual(result["comm_kernel_total"], 60.0)
        self.assertAlmostEqual(result["kernel_total"], 150.0)
        # Communication 0-60 and 140-200; outside useful: 0-50 and 150-200.
        self.assertAlmostEqual(result["useful_memtransf_device_total"], 200.0)

    def test_kernel_not_in_list_stays_useful(self):
        result = self._aggregate_comm([9])
        self.assertAlmostEqual(result["useful_device_total"], 150.0)
        self.assertAlmostEqual(result["comm_kernel_total"], 0.0)


# NCCL kernel event of the streams: stream 1, 0 to 60.
NCCL_VALUES = """\
1.1.2\t0\t60\t14
1.1.2\t60\t440\t0
"""


class GpuNcclKernelsTests(GpuDeviceAggregationTests):
    """NCCL kernels of Extrae traces: always Device communication."""

    def _aggregate_nccl(self, useful=USEFUL, **kwargs):
        return aggregate_gpu_metrics_from_stream_stats(
            self._write("useful.csv", useful),
            self._write("memtransfer.csv", MEMTRANSFER),
            self._write("trace.row", ROW), **kwargs)

    def _check(self, result):
        self.assertAlmostEqual(result["useful_device_total"], 100.0)
        self.assertAlmostEqual(result["nccl_total"], 60.0)
        self.assertAlmostEqual(result["useful_memtransf_device_total"], 200.0)
        self.assertAlmostEqual(result["comm_kernel_total"], 0.0)

    def test_by_event(self):
        self._check(self._aggregate_nccl(
            nccl_stats_path=self._write("nccl.csv", NCCL_VALUES)))

    def test_by_name(self):
        self._check(self._aggregate_nccl(
            comm_kernel_stats_path=self._write("kernels.csv", KERNEL_VALUES),
            nccl_kernel_values=[5]))

    def test_event_not_recorded_as_running(self):
        # Stream 1 runs only 60-100; the NCCL event 0-60 has another state.
        useful = "1.1.2\t60\t40\t1\n1.1.3\t50\t100\t1\n"
        self._check(self._aggregate_nccl(
            useful=useful,
            nccl_stats_path=self._write("nccl.csv", NCCL_VALUES)))

    def test_with_comm_kernels_each_kernel_counts_once(self):
        result = self._aggregate_nccl(
            comm_kernel_stats_path=self._write("kernels.csv", KERNEL_VALUES),
            comm_kernel_values=[7],
            nccl_stats_path=self._write("nccl.csv", NCCL_VALUES))
        self.assertAlmostEqual(result["useful_device_total"], 0.0)
        self.assertAlmostEqual(result["nccl_total"], 60.0)
        self.assertAlmostEqual(result["comm_kernel_total"], 100.0)

    def test_event_defined_without_bursts_changes_nothing(self):
        result = self._aggregate_nccl(
            nccl_stats_path=self._write("nccl.csv", "1.1.2\t0\t500\t0\n"))
        self.assertAlmostEqual(result["useful_device_total"], 150.0)
        self.assertAlmostEqual(result["nccl_total"], 0.0)

    def test_resolve_from_pcf(self):
        from rawdata import resolve_extrae_nccl
        pcf = self._write("t.pcf", """\
EVENT_TYPE
0   63000006 CUDA kernel execution
0   63000016 NCCL kernel execution
VALUES
0   End
3   my_kernel [my_kernel(int)]
14   ncclKernel_Reduce_RING_LL_Sum_double [ncclKernel_Reduce()]
15   ncclDevKernel_AllGather_RING_LL

EVENT_TYPE
0   63000017 NCCL kernel execution source code line
VALUES
0   End

EVENT_TYPE
0   68000000 NCCL call
VALUES
2   ncclReduce
""")
        code, named = resolve_extrae_nccl(pcf, 63000006)
        self.assertEqual(code, 63000016)
        self.assertEqual(sorted(named), [14, 15])

        old = self._write("old.pcf", """\
EVENT_TYPE
0   63000006 CUDA kernel
VALUES
0   End
3   my_kernel
""")
        self.assertEqual(resolve_extrae_nccl(old, 63000006), (None, {}))


PCF_TEMPLATE = """\
EVENT_TYPE
0    {launch}    {kind} kernel instantiation
VALUES
0 End
1 launch_name

EVENT_TYPE
0    {code}    {label}
VALUES
0 End
2 void clover::par_ranged1d_kernel [void clover::par_ranged1d_kernel<__nv_hdl_wrapper_t<false, __nv_dl_tag<void (*)(global_variables&), &(clover_pack_message_left(global_variables&)), 1u>, void (int)> >(clover::Range1d)]
3 device_packleftBuffer
"""


class ExtraeKernelEventTests(unittest.TestCase):

    def _code(self, **fields):
        from rawdata import resolve_extrae_kernel_code
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "trace.pcf")
            with open(path, "w") as f:
                f.write(PCF_TEMPLATE.format(**fields))
            return resolve_extrae_kernel_code(path)

    def test_cuda_kernel_execution(self):
        self.assertEqual(self._code(launch=63000009, kind="CUDA", code=63000006,
                                    label="CUDA kernel execution"), 63000006)

    def test_older_label_and_other_code(self):
        self.assertEqual(self._code(launch=63000006, kind="CUDA", code=63000009,
                                    label="CUDA kernel"), 63000009)

    def test_hip(self):
        self.assertEqual(self._code(launch=63500009, kind="HIP", code=63500006,
                                    label="HIP kernel execution"), 63500006)

    def test_short_names(self):
        from nsys2prvmetrics import short_kernel_name
        from rawdata import parse_pcf_event_values
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "trace.pcf")
            with open(path, "w") as f:
                f.write(PCF_TEMPLATE.format(launch=63000009, kind="CUDA",
                                            code=63000006,
                                            label="CUDA kernel execution"))
            names = parse_pcf_event_values(path, 63000006)
        self.assertEqual(short_kernel_name(names[2]), "clover_pack_message_left")
        self.assertEqual(short_kernel_name(names[3]), "device_packleftBuffer")
        self.assertEqual(short_kernel_name("vectorized_elementwise_kernel"),
                         "vectorized_elementwise_kernel")


class GpuUsefulPerDeviceTests(unittest.TestCase):

    @staticmethod
    def _raw_data(**changes):
        # XSHELLS, 32 processes and 32 GPUs with several streams each.
        values = {
            'useful_host': 25432.40,
            'useful_host_max': 895.03,
            'useful_device': 1053165.80,
            'useful_device_max': 33117.99,
            'count_host_threads': 32,
            'count_devices': 32,
        }
        values.update(changes)
        return {key: {'t': value} for key, value in values.items()}

    def test_units_are_host_threads_and_physical_devices(self):
        useful_avg, useful_max = gpu_useful_per_device(
            self._raw_data(), 't')
        runtime = 51477.827

        self.assertAlmostEqual(useful_avg, 1078598.20 / 64)
        self.assertEqual(useful_max, 33117.99)
        load_balance = useful_avg / useful_max
        comm_eff = useful_max / runtime
        self.assertAlmostEqual(load_balance * 100.0, 50.89, places=2)
        self.assertAlmostEqual(comm_eff * 100.0, 64.33, places=2)
        # The product is the Hybrid Parallel Efficiency of H + D units.
        self.assertAlmostEqual(load_balance * comm_eff,
                               1078598.20 / (64 * runtime))

    def test_maximum_can_be_on_the_host(self):
        _, useful_max = gpu_useful_per_device(
            self._raw_data(useful_host_max=40000.0), 't')

        self.assertEqual(useful_max, 40000.0)

    def test_not_available(self):
        for changes in ({'useful_host': 'Non-Avail'},
                        {'useful_device_max': 'Non-Avail'},
                        {'count_devices': 0},
                        {'useful_host_max': 0.0, 'useful_device_max': 0.0}):
            self.assertIsNone(
                gpu_useful_per_device(self._raw_data(**changes), 't'))

        self.assertIsNone(gpu_useful_per_device({}, 't'))

    def test_no_device_activity_recorded(self):
        # energy_storms OpenACC, unpatched Extrae: a GPU stream row without
        # kernels. Not an idle GPU (LB 50 %) but activity not traced.
        raw_data = self._raw_data(useful_device=0.0, useful_device_max=0.0,
                                  count_host_threads=1, count_devices=1)
        self.assertIsNone(gpu_useful_per_device(raw_data, 't'))
        self.assertFalse(_device_activity_recorded(raw_data, 't'))
        self.assertTrue(_device_activity_recorded(self._raw_data(), 't'))
        self.assertFalse(_device_activity_recorded(
            self._raw_data(useful_device='Non-Avail'), 't'))

    def test_one_idle_device_is_imbalance(self):
        # Kernels on one GPU only: an idle GPU is a real Load Balance loss.
        useful_avg, useful_max = gpu_useful_per_device(
            self._raw_data(useful_host=0.0, useful_host_max=0.0,
                           useful_device=100.0, useful_device_max=100.0,
                           count_host_threads=0, count_devices=2), 't')
        self.assertAlmostEqual(useful_avg / useful_max, 0.5)

    def test_nsys2prv_streams_of_one_gpu_count_once(self):
        # vLLM Width rep0_full b1 (nsys2prv): 1 host thread, 1 GPU with 4
        # streams. Counting each stream as a unit gave 5 units and a Load
        # Balance of 32.97 %; with the GPU as one unit there are 2 units.
        raw_data = self._raw_data(
            useful_host=2710960.52,
            useful_host_max=2710960.52,
            useful_device=1758512.93,
            useful_device_max=1758512.93,
            count_host_threads=1,
            count_devices=1,
        )
        useful_avg, useful_max = gpu_useful_per_device(raw_data, 't')

        self.assertAlmostEqual(useful_avg, (2710960.52 + 1758512.93) / 2)
        self.assertEqual(useful_max, 2710960.52)
        self.assertAlmostEqual(useful_avg / useful_max * 100.0, 82.43,
                               places=2)



if __name__ == "__main__":
    unittest.main()


class SetGpuFlattenedUsefulTests(unittest.TestCase):
    """Raw Application-level useful time of every GPU trace and option."""

    @staticmethod
    def _raw():
        # vLLM Width rep0_full b1: 1 host thread, 1 GPU with 4 streams.
        return {
            'useful_host': 2710960.52,
            'useful_host_max': 2710960.52,
            'useful_device': 1758512.93,
            'useful_device_max': 1758512.93,
            'useful_tot': 1.0, 'useful_avg': 1.0, 'useful_max': 1.0,
        }

    def test_units_are_host_units_and_devices(self):
        from rawdata import set_gpu_flattened_useful
        raw = self._raw()
        self.assertTrue(set_gpu_flattened_useful(raw, 1, 1))
        self.assertAlmostEqual(raw['useful_tot'], 4469473.45)
        self.assertAlmostEqual(raw['useful_avg'], 4469473.45 / 2)
        self.assertEqual(raw['useful_max'], 2710960.52)

    def test_non_avail_without_measures(self):
        from rawdata import set_gpu_flattened_useful
        cases = [
            ({}, 1, 1, False),                       # no .row / stats
            ({'useful_host': 'Non-Avail'}, 1, 1, True),  # nsys2prv no host
            ({}, 1, 0, True),                        # no device found
        ]
        for changes, host_units, devices, available in cases:
            raw = self._raw()
            raw.update(changes)
            self.assertFalse(set_gpu_flattened_useful(
                raw, host_units, devices, available=available))
            for key in ('useful_tot', 'useful_avg', 'useful_max'):
                self.assertEqual(raw[key], 'Non-Avail')

    def test_non_avail_without_device_activity(self):
        from rawdata import set_gpu_flattened_useful
        raw = self._raw()
        raw.update(useful_device=0.0, useful_device_max=0.0)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertFalse(set_gpu_flattened_useful(
                raw, 1, 1, trace_name='energy_storms_acc.prv'))
        for key in ('useful_tot', 'useful_avg', 'useful_max'):
            self.assertEqual(raw[key], 'Non-Avail')
        self.assertIn('==WARNING== energy_storms_acc.prv: No kernel time',
                      out.getvalue())
