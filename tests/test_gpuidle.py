"""Time of each GPU and what the Host does while it is idle (gpuidle.py)."""

import os
import tempfile
import unittest

import gpuassessment
import gpuidle
import interactiveplots as ip

HOST = "THREAD 1.1.1"
STREAM = "THREAD 1.1.2"
GROUPS = {1: "launch", 4: "sync"}


def group_of(code, value):
    return "mpi" if code == 50000001 else GROUPS.get(value, "other")


class ScanTests(unittest.TestCase):

    def test_calls_in_time_order(self):
        # Records out of order, several events in a record, another thread,
        # and a call that ends where the next one starts.
        text = ("#Paraver (01/01/2026 at 00:00):9000_ns:0:1:1(2:0)\n"
                "2:0:1:1:1:5000:63000000:4\n"
                "2:0:1:1:1:7000:63000000:0\n"
                "2:0:1:1:1:1000:42000050:9:63000000:1\n"
                "2:0:1:1:1:2000:63000000:0\n"
                "2:0:1:1:1:2000:63000000:1\n"
                "2:0:1:1:1:3000:63000000:0\n"
                "2:0:1:1:2:1000:63000000:1\n"
                "1:0:1:1:1:0:9000:1\n")
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "t.prv")
            with open(path, "w") as handle:
                handle.write(text)
            calls = gpuidle.scan_host_calls(path, [63000000, None], [HOST])
        self.assertEqual(calls, {HOST: [(1.0, 2.0, 63000000, 1),
                                        (2.0, 3.0, 63000000, 1),
                                        (5.0, 7.0, 63000000, 4)]})


class SplitTests(unittest.TestCase):

    def split(self, busy, calls, devices=None, hosts=(HOST,)):
        return gpuidle.gpu_time_split(
            busy, devices or {STREAM: "n:D1"}, calls, list(hosts), 100.0,
            group_of)

    def test_parts_add_up_to_the_elapsed_time(self):
        # Busy [10,40) compute, [40,50) communication; idle 50 us.
        gpu = self.split(
            {"n:D1": ([(10.0, 30.0), (20.0, 40.0)], [(40.0, 50.0)])},
            {HOST: [(5.0, 15.0, 63000000, 1),      # 5 idle
                    (45.0, 60.0, 63000000, 4),     # 10 idle
                    (70.0, 80.0, 50000001, 3),     # 10 in MPI
                    (75.0, 90.0, 63000000, 1)]})[0]  # 10 after the MPI call
        self.assertEqual((gpu["compute_us"], gpu["comm_us"], gpu["idle_us"]),
                         (30.0, 10.0, 60.0))
        self.assertEqual(gpu["idle"]["mpi"], 10.0)
        self.assertEqual(gpu["idle"]["launch"], 15.0)
        self.assertEqual(gpu["idle"]["sync"], 10.0)
        self.assertEqual(gpu["idle"]["outside"], 25.0)
        self.assertAlmostEqual(sum(gpu["idle"].values()), gpu["idle_us"])

    def test_gpu_shared_by_two_processes(self):
        other = "THREAD 1.2.1"
        gpu = self.split(
            {"n:D1": ([(0.0, 50.0)], [])},
            {HOST: [(50.0, 100.0, 63000000, 4)]},
            devices={STREAM: "n:D1", "THREAD 1.2.2": "n:D1"},
            hosts=(HOST, other))[0]
        self.assertEqual(gpu["idle"]["sync"], 25.0)
        self.assertEqual(gpu["idle"]["outside"], 25.0)

    def test_without_host_calls_there_is_no_split(self):
        gpu = self.split({"n:D1": ([(0.0, 50.0)], [])}, {})[0]
        self.assertEqual(gpu["idle_us"], 50.0)
        self.assertIsNone(gpu["idle"])


class FactorTests(unittest.TestCase):

    def raw(self, idle, **extra):
        raw = {"gpu_time": {"t": [{
            "device": "n:D1", "compute_us": 30.0, "comm_us": 10.0,
            "idle_us": 60.0, "idle": idle}, {
            "device": "n:D2", "compute_us": 50.0, "comm_us": 0.0,
            "idle_us": 50.0, "idle": idle}]},
            "runtime": {"t": 100.0}}
        raw.update(extra)
        return raw

    def test_factors(self):
        idle = {"outside": 40.0, "mpi": 0.0, "launch": 15.0}
        factors = gpuassessment.create_gpu_usage_factors(
            self.raw(idle), ["t"])
        self.assertAlmostEqual(factors["dev_compute_gpu_pct"]["t"], 40.0)
        self.assertAlmostEqual(factors["dev_idle_pct"]["t"], 55.0)
        self.assertAlmostEqual(factors["dev_idle_outside"]["t"], 40.0)
        # No MPI row in traces without Host MPI time.
        self.assertEqual(factors["dev_idle_mpi"]["t"], "Non-Avail")
        factors = gpuassessment.create_gpu_usage_factors(
            self.raw(idle, host_calls_mpi={"t": 1.0}), ["t"])
        self.assertEqual(factors["dev_idle_mpi"]["t"], 0.0)
        factors = gpuassessment.create_gpu_usage_factors(
            self.raw(None), ["t"])
        self.assertAlmostEqual(factors["dev_idle_pct"]["t"], 55.0)
        self.assertEqual(factors["dev_idle_outside"]["t"], "Non-Avail")
        self.assertEqual(ip._build_gpu_idle_bar_html(factors, ["t"], ["T"]),
                         "")

    def test_gpu_with_each_maximum(self):
        rows = gpuassessment.create_gpu_time({"gpu_time": {"t": [
            {"device": "n:D1", "compute_us": 3.0e6, "comm_us": 3.0e6,
             "idle_us": 0.0, "idle": None},
            {"device": "n:D2", "compute_us": 4.0e6, "comm_us": 1.0e6,
             "idle_us": 1.0e6, "idle": None}]}}, ["t"])
        html = ip._build_gpu_time_html(rows, ["t"], ["T"])
        row = html[html.index("<tbody>"):]
        self.assertLess(row.index("4.0000 s"), row.index("n:D2"))
        self.assertLess(row.index("6.0000 s"), row.index("n:D1"))
        self.assertIn("66.67%", row)
        self.assertEqual(ip._build_gpu_time_html({}, ["t"], ["T"]), "")
        self.assertIn("cm-gpu-plot", html)
        # One GPU: the table without the plot.
        html = ip._build_gpu_time_html({"t": rows["t"][:1]}, ["t"], ["T"])
        self.assertNotIn("cm-gpu-plot", html)
        self.assertIn("50.00%", html)


if __name__ == "__main__":
    unittest.main()
