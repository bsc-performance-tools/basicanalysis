import re
import os
import tempfile
import unittest

from configuration import format_configuration_label
from nsys2prvmetrics import (
    aggregate_nsys2prv_device_metrics,
    classify_nsys2prv_threads,
    get_nsys2prv_execution_mapping,
    get_nsys2prv_resources,
    parse_nsys2prv_host_calls,
    parse_nsys2prv_timeline,
    resolve_comm_kernels,
    select_comm_kernel_rows,
    select_host_units,
    streams_per_task_value,
    trace_header_end_us,
)
from utils import read_comm_kernels
from tracemetadata import (
    is_host_gpu_mode,
    is_nsys2prv_mode,
    is_nsys2prv_pcf,
    parse_trace_header,
)


# nsys2prv header: 0 nodes, no CPU list, ':' before the task list.
# Task 1: 1 thread (idle process); task 2: host thread, 4 streams and the
# GPU metrics thread.
NSYS2PRV_HEADER = "#Paraver (11/08/2026 at 23:07):53664645850_ns:0:1:2:(1:1,6:1)\n"

NSYS2PRV_ROW = """\
LEVEL NODE SIZE 1
node1

LEVEL TASK SIZE 2
TASK 1.1
TASK 1.2

LEVEL THREAD SIZE 7
THREAD 1.1.1
THREAD 1.2.1
CUDA-D0.S7
CUDA-D0.S13
CUDA-D0.S21
CUDA-D0.S25
Metrics GPU0
"""

NSYS2PRV_PCF = """\
DEFAULT_OPTIONS

EVENT_TYPE
0   63000001 CUDA memcpy kernel
VALUES
0   End
3   CUDA memcpy Device-to-Device
6   CUDA memset

EVENT_TYPE
0   63000007 NCCL kernel
"""

EXTRAE_PCF = """\
DEFAULT_OPTIONS

STATES
0    Idle
1    Running
17   Memory transfer

EVENT_TYPE
0   63000001 CUDA memory transfer
"""


class TraceHeaderTests(unittest.TestCase):

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self._tmpdir.cleanup()

    def _write(self, name, content):
        path = os.path.join(self._tmpdir.name, name)
        with open(path, "w") as f:
            f.write(content)
        return path

    def test_extrae_header(self):
        prv = self._write(
            "extrae.prv",
            "#Paraver (16/05/2025 at 19:33):674177237_ns:2(4,4):1:"
            "4(2:1,2:1,1:2,1:2),5\n",
        )
        header = parse_trace_header(prv)
        self.assertEqual(header["nodes"], 2)
        self.assertEqual(header["cpus_per_node"], [4, 4])
        self.assertEqual(header["tasks"], 4)
        self.assertEqual(header["threads_per_task"], [2, 2, 1, 1])
        self.assertEqual(header["node_per_task"], [1, 1, 2, 2])

    def test_dimemas_header_with_trailing_comma(self):
        prv = self._write(
            "sim.prv",
            "#Paraver (10/05/22 at 04:07):2308018051_ns:2(1,1,):1:"
            "2(1:1,1:2),3\n",
        )
        header = parse_trace_header(prv)
        self.assertEqual(header["cpus_per_node"], [1, 1])
        self.assertEqual(header["tasks"], 2)

    def test_nsys2prv_header(self):
        prv = self._write("nsys.prv", NSYS2PRV_HEADER)
        header = parse_trace_header(prv)
        self.assertEqual(header["nodes"], 0)
        self.assertEqual(header["cpus_per_node"], [])
        self.assertEqual(header["tasks"], 2)
        self.assertEqual(header["threads_per_task"], [1, 6])
        self.assertEqual(header["node_per_task"], [1, 1])


class Nsys2prvDetectionTests(unittest.TestCase):

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self._tmpdir.cleanup()

    def _write(self, name, content):
        path = os.path.join(self._tmpdir.name, name)
        with open(path, "w") as f:
            f.write(content)
        return path

    def test_nsys2prv_pcf_is_detected(self):
        self.assertTrue(is_nsys2prv_pcf(self._write("n.pcf", NSYS2PRV_PCF)))

    def test_extrae_pcf_is_not_detected(self):
        self.assertFalse(is_nsys2prv_pcf(self._write("e.pcf", EXTRAE_PCF)))

    def test_pcf_without_states_or_nsys2prv_labels_is_not_detected(self):
        # e.g. some Dimemas-simulated traces have no STATES section.
        pcf = "DEFAULT_OPTIONS\n\nEVENT_TYPE\n0   50000001 MPI Point-to-point\n"
        self.assertFalse(is_nsys2prv_pcf(self._write("s.pcf", pcf)))

    def test_nsys2prv_mode_uses_the_host_gpu_model(self):
        self.assertTrue(is_nsys2prv_mode("nsys2prv+CUDA"))
        self.assertTrue(is_host_gpu_mode("nsys2prv+CUDA"))
        self.assertFalse(is_nsys2prv_mode("Detailed+CUDA"))

    def test_resources_of_the_processes_with_streams(self):
        # Process 2: 1 host thread + 4 streams (Metrics GPU0 excluded);
        # process 1 has no streams and is not considered.
        prv = self._write("t.prv", NSYS2PRV_HEADER)
        self._write("t.row", NSYS2PRV_ROW)
        self.assertEqual(get_nsys2prv_resources(prv), (5, 1, 5))

    def test_execution_mapping(self):
        prv = self._write("m.prv", NSYS2PRV_HEADER)
        self._write("m.row", NSYS2PRV_ROW)
        mapping = get_nsys2prv_execution_mapping(prv)
        self.assertEqual(mapping["nodes"], 1)
        self.assertEqual(mapping["gpus_per_node"], 1)
        self.assertEqual(mapping["gpu_streams_per_node"], 4)
        self.assertEqual(mapping["streams_per_gpu"], 4)

    def test_header_end_time(self):
        prv = self._write("end.prv", NSYS2PRV_HEADER)
        self.assertAlmostEqual(trace_header_end_us(prv), 53664645.850)

        prv = self._write("end_us.prv", NSYS2PRV_HEADER.replace(
            "53664645850_ns", "53664645_us"))
        self.assertAlmostEqual(trace_header_end_us(prv), 53664645.0)

        # Without a time unit the end time is not used.
        prv = self._write("end_nounit.prv", NSYS2PRV_HEADER.replace(
            "53664645850_ns", "53664645850"))
        self.assertIsNone(trace_header_end_us(prv))

    def test_resources_without_row_file(self):
        prv = self._write("norow.prv", NSYS2PRV_HEADER)
        self.assertIsNone(get_nsys2prv_resources(prv))


# Two processes, each with one host thread, two streams, and the metrics
# thread of its GPU. Both are on node 1 and use device 0.
TWO_TASKS_HEADER = "#Paraver (19/10/2026 at 17:00):10000000000_ns:0:1:2:(4:1,4:1)\n"


def _two_tasks_row(devices=("D0", "D0"), metrics=True):
    lines = ["LEVEL NODE SIZE 1", "node1", "", "LEVEL THREAD SIZE 8"]
    for device in devices:
        lines += [
            "THREAD 1.1.1",
            "CUDA-{}.S7".format(device),
            "CUDA-{}.S13".format(device),
            "Metrics GPU{}".format(device[1:]) if metrics else "THREAD 1.1.4",
        ]
    return "\n".join(lines) + "\n"


class Nsys2prvGpuIdentityTests(unittest.TestCase):

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.prv = os.path.join(self._tmpdir.name, "g.prv")
        self.row = os.path.join(self._tmpdir.name, "g.row")
        with open(self.prv, "w") as f:
            f.write(TWO_TASKS_HEADER)

    def tearDown(self):
        self._tmpdir.cleanup()

    def _classify(self, row):
        with open(self.row, "w") as f:
            f.write(row)
        return classify_nsys2prv_threads(self.prv, self.row)

    def test_missing_nodes_are_detected_with_the_metrics_threads(self):
        # Two GPU metrics threads but a single node:device GPU: the
        # processes ran on different nodes.
        threads = self._classify(_two_tasks_row())

        self.assertEqual(threads["gpu_identity"], "process")
        self.assertEqual(threads["node_gpus"], 1)
        self.assertEqual(
            sorted(set(threads["streams"].values())),
            ["node1:T1.D0", "node1:T2.D0"],
        )
        # The streams of a process stay on the same GPU.
        self.assertEqual(threads["streams"]["THREAD 1.1.2"],
                         threads["streams"]["THREAD 1.1.3"])

    def test_different_devices_keep_the_node_identity(self):
        threads = self._classify(_two_tasks_row(devices=("D0", "D1")))

        self.assertEqual(threads["gpu_identity"], "node")
        self.assertEqual(sorted(set(threads["streams"].values())),
                         ["node1:D0", "node1:D1"])
        self.assertFalse(threads["gpu_shared_unverified"])

    def test_shared_gpu_without_metrics_cannot_be_verified(self):
        threads = self._classify(_two_tasks_row(metrics=False))

        self.assertEqual(threads["gpu_identity"], "node")
        self.assertEqual(set(threads["streams"].values()), {"node1:D0"})
        self.assertTrue(threads["gpu_shared_unverified"])

    def test_execution_mapping_counts_the_gpus_of_each_process(self):
        with open(self.row, "w") as f:
            f.write(_two_tasks_row())
        mapping = get_nsys2prv_execution_mapping(self.prv)

        self.assertEqual(mapping["nodes"], 1)
        self.assertEqual(mapping["gpus_per_node"], 2)
        self.assertEqual(mapping["streams_per_gpu"], 2)


class Nsys2prvThreadsTests(unittest.TestCase):

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.prv = os.path.join(self._tmpdir.name, "t.prv")
        self.row = os.path.join(self._tmpdir.name, "t.row")
        with open(self.prv, "w") as f:
            f.write(NSYS2PRV_HEADER)
        with open(self.row, "w") as f:
            f.write(NSYS2PRV_ROW)

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_classification(self):
        threads = classify_nsys2prv_threads(self.prv, self.row)

        self.assertEqual(threads["host"], ["THREAD 1.1.1", "THREAD 1.2.1"])
        self.assertEqual(threads["metrics"], ["THREAD 1.2.6"])
        self.assertEqual(
            threads["streams"],
            {
                "THREAD 1.2.2": "node1:D0",
                "THREAD 1.2.3": "node1:D0",
                "THREAD 1.2.4": "node1:D0",
                "THREAD 1.2.5": "node1:D0",
            },
        )
        self.assertEqual(threads["gpu_tasks"], {2})
        self.assertEqual(threads["gpu_host"], ["THREAD 1.2.1"])
        self.assertEqual(threads["streams_per_task"], {2: 4})
        self.assertEqual(streams_per_task_value(threads), 4)

    def test_host_calls_by_thread_order(self):
        # Analyzer rows use the .row labels, in thread order (ns).
        threads = classify_nsys2prv_threads(self.prv, self.row)
        path = os.path.join(self._tmpdir.name, "calls.csv")
        with open(path, "w") as f:
            f.write("\t1\t\n")
            f.write("THREAD 1.1.1\t194665240.00\t\n")
            f.write("THREAD 1.2.1\t9841791235.00\t\n")
            for label in ("CUDA-D0.S7", "CUDA-D0.S13", "CUDA-D0.S21",
                          "CUDA-D0.S25", "Metrics GPU0"):
                f.write(label + "\t0.00\t\n")
            f.write("\nTotal\t10036456475.00\t\n")

        calls = parse_nsys2prv_host_calls(path, threads)

        self.assertAlmostEqual(calls["THREAD 1.2.1"], 9841791.235)
        self.assertAlmostEqual(calls["THREAD 1.1.1"], 194665.24)
        self.assertEqual(calls["THREAD 1.2.2"], 0.0)

    def test_streams_per_task_non_uniform(self):
        threads = {"streams_per_task": {1: 2, 2: 4}}
        self.assertEqual(streams_per_task_value(threads), -1)


class Nsys2prvLabelTests(unittest.TestCase):

    def test_label_follows_the_mpi_gpu_format(self):
        label = format_configuration_label(
            model_key="tasks_gpu", processes=5, mpi_ranks=1,
            streams_per_rank=4, devices=1)
        self.assertEqual(label, "5 (1x4) [1D]")

    def test_label_with_non_uniform_streams(self):
        label = format_configuration_label(
            model_key="tasks_gpu", processes=9, mpi_ranks=2,
            streams_per_rank=-1, devices=2)
        self.assertEqual(label, "9 (2xvar) [2D]")


class Nsys2prvAggregationTests(unittest.TestCase):

    STREAMS = {
        "THREAD 1.2.2": "node1:D0",
        "THREAD 1.2.3": "node1:D0",
        "THREAD 1.2.4": "node1:D1",
    }

    def test_device_metrics(self):
        kernels = [
            # Device D0: two streams overlapping, union 0-150.
            ("THREAD 1.2.2", 0.0, 100.0, 1.0),
            ("THREAD 1.2.3", 50.0, 150.0, 1.0),
            # Host thread: ignored.
            ("THREAD 1.2.1", 0.0, 500.0, 1.0),
            # Device D1.
            ("THREAD 1.2.4", 0.0, 40.0, 1.0),
        ]
        memcpy = [
            # D0: copy 140-200 overlaps the kernel until 150 -> 50 us.
            ("THREAD 1.2.2", 140.0, 200.0, 5.0),
            # D0: memset 300-310 -> memory operation, communication.
            ("THREAD 1.2.3", 300.0, 310.0, 6.0),
            # D1: Device-to-Host copy 100-120 -> 20 us.
            ("THREAD 1.2.4", 100.0, 120.0, 4.0),
        ]
        nccl = [
            # D1: NCCL kernel 200-230 -> communication, 30 us.
            ("THREAD 1.2.4", 200.0, 230.0, 1.0),
        ]

        result = aggregate_nsys2prv_device_metrics(
            kernels, memcpy, nccl, self.STREAMS)

        d0 = result["per_device"]["node1:D0"]
        d1 = result["per_device"]["node1:D1"]

        self.assertAlmostEqual(d0["useful_total"], 150.0)
        self.assertAlmostEqual(d0["memtransfer_only_total"], 60.0)
        self.assertAlmostEqual(d1["useful_total"], 40.0)
        self.assertAlmostEqual(d1["memtransfer_only_total"], 50.0)

        self.assertAlmostEqual(result["useful_device_total"], 190.0)
        self.assertAlmostEqual(result["useful_device_max"], 150.0)
        self.assertAlmostEqual(result["useful_memtransf_device_total"], 300.0)
        self.assertAlmostEqual(result["useful_memtransf_device_max"], 210.0)

        # Per stream, for the Parallel Runtime Model: kernels of each
        # stream only (memset and copies are not useful time).
        self.assertEqual(
            result["useful_by_stream"],
            {"THREAD 1.2.2": 100.0, "THREAD 1.2.3": 100.0,
             "THREAD 1.2.4": 40.0},
        )

    def test_comm_kernels(self):
        """--comm-kernels: the kernels given move from useful time to
        Device communication; overlap with another stream stays useful."""
        kernels = [
            # D0: stream 2 kernels 0-100 (0-40 is the comm kernel), stream 3
            # kernel 20-30 overlaps the comm kernel.
            ("THREAD 1.2.2", 0.0, 100.0, 1.0),
            ("THREAD 1.2.3", 20.0, 30.0, 1.0),
            ("THREAD 1.2.4", 0.0, 40.0, 1.0),
        ]
        kernel_values = [
            ("THREAD 1.2.2", 0.0, 40.0, 49.0),
            ("THREAD 1.2.2", 40.0, 100.0, 47.0),
            ("THREAD 1.2.3", 20.0, 30.0, 47.0),
            ("THREAD 1.2.4", 0.0, 40.0, 47.0),
        ]
        comm_rows = select_comm_kernel_rows(kernel_values, [49])
        self.assertEqual(comm_rows, [("THREAD 1.2.2", 0.0, 40.0, 49.0)])

        result = aggregate_nsys2prv_device_metrics(
            kernels, [], [], self.STREAMS, comm_kernel_rows=comm_rows)
        d0 = result["per_device"]["node1:D0"]
        # Useful: 40-100 of stream 2 + 20-30 of stream 3 = 70.
        self.assertAlmostEqual(d0["useful_total"], 70.0)
        # Communication 0-40, of which 20-30 overlaps useful: 30 only.
        self.assertAlmostEqual(d0["memtransfer_only_total"], 30.0)
        self.assertAlmostEqual(d0["comm_kernel_total"], 40.0)
        self.assertAlmostEqual(result["comm_kernel_total"], 40.0)
        # All the kernels (for the counters over kernel time): 100 + 40.
        self.assertAlmostEqual(result["kernel_total"], 140.0)
        self.assertEqual(result["useful_by_stream"]["THREAD 1.2.2"], 60.0)
        self.assertEqual(result["useful_by_stream"]["THREAD 1.2.3"], 10.0)
        # D1 unchanged.
        self.assertAlmostEqual(
            result["per_device"]["node1:D1"]["useful_total"], 40.0)

        # Without comm kernels: the same as before the option.
        plain = aggregate_nsys2prv_device_metrics(kernels, [], [], self.STREAMS)
        self.assertAlmostEqual(plain["per_device"]["node1:D0"]["useful_total"], 100.0)
        self.assertAlmostEqual(plain["comm_kernel_total"], 0.0)

    def test_resolve_comm_kernels(self):
        pcf = """EVENT_TYPE
0   63000006 CUDA kernel
VALUES
0   End
47   sm90_xmma_gemm_bf16bf16_bf16f32_cublas
49   vectorized_elementwise_kernel
50   unrolled_elementwise_kernel

"""
        with tempfile.TemporaryDirectory() as tmpdir:
            pcf_path = os.path.join(tmpdir, "t.pcf")
            with open(pcf_path, "w") as out:
                out.write(pcf)
            patterns_path = os.path.join(tmpdir, "comm.txt")
            with open(patterns_path, "w") as out:
                out.write("# ring exchange\n\nVECTORIZED_elementwise\ncross_device_reduce\n")
            patterns = read_comm_kernels(patterns_path)
            matched, unmatched = resolve_comm_kernels(pcf_path, 63000006, patterns)
            self.assertEqual(dict(matched), {49: "vectorized_elementwise_kernel"})
            self.assertEqual(unmatched, ["cross_device_reduce"])
            # A regular expression: both elementwise kernels.
            matched, _ = resolve_comm_kernels(
                pcf_path, 63000006, [("x", re.compile("^(vectorized|unrolled)_"))])
            self.assertEqual(list(matched), [49, 50])
            # Without kernel event: nothing.
            self.assertEqual(resolve_comm_kernels(pcf_path, None, patterns)[0], {})
            # Invalid pattern or empty file: error.
            with open(patterns_path, "w") as out:
                out.write("gemm(\n")
            with self.assertRaises(ValueError):
                read_comm_kernels(patterns_path)
            with open(patterns_path, "w") as out:
                out.write("# nothing\n")
            with self.assertRaises(ValueError):
                read_comm_kernels(patterns_path)

    def test_timeline_in_nanoseconds(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "k.csv")
            with open(path, "w") as f:
                f.write("#paramedir:Nanoseconds\n")
                f.write("1.2.2\t0.00\t1000.00\t0.00\n")
                f.write("1.2.2\t1000.00\t1500.00\t1.00\n")

            rows = parse_nsys2prv_timeline(path)

        self.assertEqual(rows, [("THREAD 1.2.2", 1.0, 2.5, 1.0)])

    def test_missing_timeline(self):
        # paramedir writes no file when the events are not in the trace.
        self.assertEqual(parse_nsys2prv_timeline("/nonexistent.csv"), [])


# Two processes with three host threads each (one drives the GPU, the other
# two are helper threads recorded by Nsight Systems) and one stream.
HELPERS_HEADER = "#Paraver (09/11/2026 at 10:00):1000000_ns:0:1:2:(4:1,4:1)\n"

HELPERS_ROW = """\
LEVEL NODE SIZE 1
node1

LEVEL THREAD SIZE 8
THREAD 1.1.1
THREAD 1.1.2
THREAD 1.1.3
CUDA-D0.S7
THREAD 1.2.1
THREAD 1.2.2
THREAD 1.2.3
CUDA-D1.S7
"""


class TestNsys2prvHostUnits(unittest.TestCase):
    """One host unit per process, so that the helper threads, which never
    call CUDA, do not count as useful Host time."""

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.prv = os.path.join(self._tmpdir.name, "h.prv")
        with open(self.prv, "w") as f:
            f.write(HELPERS_HEADER)
        with open(os.path.join(self._tmpdir.name, "h.row"), "w") as f:
            f.write(HELPERS_ROW)
        self.threads = classify_nsys2prv_threads(
            self.prv, os.path.join(self._tmpdir.name, "h.row"))

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_all_host_threads_are_classified(self):
        self.assertEqual(len(self.threads["gpu_host"]), 6)

    def test_resources_count_one_host_unit_per_process(self):
        # 2 host units + 2 streams, 2 processes, 2 units per process.
        self.assertEqual(get_nsys2prv_resources(self.prv), (4, 2, 2))

    def test_thread_with_most_cuda_time_is_selected(self):
        # The GPU thread is not always the first one (THREAD 1.2.3 here).
        calls = {"THREAD 1.1.1": 900.0, "THREAD 1.1.3": 2.0,
                 "THREAD 1.2.1": 1.0, "THREAD 1.2.3": 800.0}
        self.assertEqual(select_host_units(self.threads, calls),
                         ["THREAD 1.1.1", "THREAD 1.2.3"])

    def test_without_cuda_calls_the_first_thread_is_selected(self):
        self.assertEqual(select_host_units(self.threads, {}),
                         ["THREAD 1.1.1", "THREAD 1.2.1"])


if __name__ == "__main__":
    unittest.main()


class Nsys2prvCfgFilterTests(unittest.TestCase):
    """The cfgs of the fixed nsys2prv events select them by code only.

    nsys2prv renamed 63000006 from "CUDA kernel" to "CUDA kernel execution";
    paramedir drops a filter whose label is not in the .pcf, and the Device
    useful time became 0.
    """

    CFG_DIR = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), 'cfgs', 'nsys2prv')

    def test_fixed_events_have_no_label(self):
        expected = {
            'kernels_streams.cfg': '63000006',
            'memcpy_streams.cfg': '63000001',
            'nccl_streams.cfg': '63000007',
            'nccl_values_streams.cfg': '63000007',
            'cuda_calls_host.cfg': '63000000',
        }
        for name, code in expected.items():
            with open(os.path.join(self.CFG_DIR, name)) as cfg:
                content = cfg.read()
            self.assertIn('window_filter_module evt_type 1 ' + code, content,
                          name)
            self.assertNotIn('window_filter_module evt_type_label', content,
                             name)


class CommKernelsReportTests(unittest.TestCase):

    def test_note_lists_kernels_per_execution(self):
        from interactiveplots import _build_comm_kernels_note_html
        from nsys2prvmetrics import comm_kernels_by_trace
        raw = {
            'comm_kernels': {'a.prv': ['vectorized_elementwise_kernel'],
                             'b.prv': []},
            'comm_kernel_time': {'a.prv': 154389.94, 'b.prv': 'Non-Avail'},
        }
        found = comm_kernels_by_trace(raw, ['a.prv', 'b.prv'])
        self.assertEqual(list(found), ['a.prv'])
        self.assertAlmostEqual(found['a.prv'][1], 0.15438994)
        note = _build_comm_kernels_note_html(found, ['a.prv', 'b.prv'],
                                             ['4 GPUs', '8 GPUs'])
        self.assertIn('--comm-kernels', note)
        self.assertIn('<strong>4 GPUs</strong>', note)
        self.assertIn('vectorized_elementwise_kernel', note)
        self.assertIn('(0.154 s)', note)
        self.assertNotIn('8 GPUs', note)
        # Without the option: nothing.
        self.assertEqual(_build_comm_kernels_note_html({}, ['a.prv'], ['x']), '')
