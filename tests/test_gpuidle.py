"""Time of each GPU and what the Host does while it is idle (gpuidle.py)."""

import os
import tempfile
import random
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
        # The Host while the GPU works: [10,15) launch, [45,50) sync.
        self.assertEqual(gpu["busy"]["launch"], 5.0)
        self.assertEqual(gpu["busy"]["sync"], 5.0)
        self.assertEqual(gpu["busy"]["outside"], 30.0)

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
        self.assertIsNone(gpu["busy"])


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
        self.assertAlmostEqual(factors["dev_idle_min"]["t"], 50.0)
        self.assertAlmostEqual(factors["dev_idle_max"]["t"], 60.0)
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
        self.assertAlmostEqual(factors["dev_idle_time"]["t"], 55.0e-6)
        rows = gpuassessment.create_gpu_time(self.raw(None), ["t"])
        self.assertEqual(ip._build_gpu_idle_bar_html(rows, ["t"], ["T"]), "")

    def test_table_rows(self):
        raw = self.raw({"outside": 55.0, "graph": 0.0})
        factors = gpuassessment.create_gpu_usage_factors(raw, ["t"])
        factors["dev_idle_time"]["t"] = 1.27
        html = ip._build_grouped_indicator_card_html(
            [(None, [("dev_idle_time", "Idle in seconds")])],
            {"dev_idle_time": factors}, ["t"], ["T"],
            section_id="x", header=None, intro=None, export_name="x",
            table_label="T", card_class="")
        self.assertIn("1.270\u00a0s", html)
        self.assertNotIn("1.270%", html)

    def test_device_and_host_bars(self):
        raw = self.raw({"outside": 45.0, "launch": 10.0})
        for gpu in raw["gpu_time"]["t"]:
            gpu["busy"] = {"outside": 5.0, "sync": 40.0}
        rows = gpuassessment.create_gpu_time(raw, ["t"])
        html = ip._build_gpu_idle_bar_html(rows, ["t"], ["T"])
        for text in ("Device: idle", "Host: launching",
                     "Host: synchronization", "Seconds"):
            self.assertIn(text, html)
        self.assertNotIn("Host: MPI", html)
        self.assertEqual(ip._build_gpu_idle_bar_html({}, ["t"], ["T"]), "")

    def test_idle_time_of_each_gpu(self):
        idle = {"outside": 40.0, "mpi": 0.0, "launch": 10.0, "graph": 0.0}
        raw = self.raw(idle)
        rows = gpuassessment.create_gpu_time(raw, ["t"])
        self.assertAlmostEqual(rows["t"][0]["idle_pct"], 60.0)
        self.assertEqual(list(rows["t"][0]["idle_split"]),
                         ["outside", "launch", "graph"])
        html = ip._build_gpu_idle_table_html(rows, ["t"], ["T"])
        # The least idle GPU is marked; groups without time have no column.
        self.assertIn("<code>n:D2</code> least idle", html)
        self.assertIn("Host launching", html)
        self.assertNotIn("Host in graph calls", html)
        # The colours are the idle time; the rest of the bar, the GPU
        # working, is empty: grey is "Device: idle" in the plot of the GPUs.
        self.assertIn("GPU idle time, by Host activity", html)
        self.assertIn("The empty part is the time the GPU works", html)
        self.assertIn("background:#ffffff;border:1px solid", html)
        self.assertNotIn("#e5e7eb", html)
        # Without the Host calls: the idle time only.
        rows = gpuassessment.create_gpu_time(self.raw(None), ["t"])
        html = ip._build_gpu_idle_table_html(rows, ["t"], ["T"])
        self.assertIn("60.00%", html)
        self.assertIn("<th>GPU idle time</th>", html)
        self.assertNotIn("Host launching", html)
        # One GPU: the mean is its value; no table, no minimum, no maximum.
        raw["gpu_time"]["t"] = raw["gpu_time"]["t"][:1]
        rows = gpuassessment.create_gpu_time(raw, ["t"])
        self.assertEqual(
            ip._build_gpu_idle_table_html(rows, ["t"], ["T"]), "")
        factors = gpuassessment.create_gpu_usage_factors(raw, ["t"])
        self.assertEqual(factors["dev_idle_min"]["t"], "Non-Avail")

    def test_gpu_with_each_maximum(self):
        rows = gpuassessment.create_gpu_time({"gpu_time": {"t": [
            {"device": "n:D1", "compute_us": 3.0e6, "comm_us": 3.0e6,
             "idle_us": 0.0, "idle": None},
            {"device": "n:D2", "compute_us": 4.0e6, "comm_us": 1.0e6,
             "idle_us": 1.0e6, "idle": None}]}}, ["t"])
        html = ip._build_gpu_time_html(rows, ["t"], ["T"])
        # The plot marks both maxima, without the table.
        self.assertNotIn("<tbody>", html)
        self.assertIn("max. 6 s", html)
        self.assertEqual(ip._build_gpu_time_html({}, ["t"], ["T"]), "")
        self.assertIn("cm-gpu-plot", html)
        # One GPU: the table without the plot.
        html = ip._build_gpu_time_html({"t": rows["t"][:1]}, ["t"], ["T"])
        self.assertNotIn("cm-gpu-plot", html)
        self.assertIn("50.00%", html)


class WithAndWithoutNumpyTest(unittest.TestCase):
    """The functions on intervals have a version with numpy and one without
    it: the results must be exactly the same."""

    def setUp(self):
        if gpuidle.numpy is None:
            self.skipTest('numpy is not installed')

    @staticmethod
    def both(function):
        fast = function()
        numpy, gpuidle.numpy = gpuidle.numpy, None
        try:
            return fast, function()
        finally:
            gpuidle.numpy = numpy

    def check(self, function):
        fast, slow = self.both(function)
        if not isinstance(slow, float):
            fast = [tuple(row) for row in fast]
            slow = [tuple(row) for row in slow]
        self.assertEqual(fast, slow)

    def test_same_results(self):
        rng = random.Random(7)
        for case in range(300):
            # Few different times, so there are many equal limits, empty
            # intervals and empty lists.
            limit = rng.choice((5, 40, 1000))
            lists = []
            for _ in range(2):
                rows = []
                for _ in range(rng.choice((0, 1, 5, 40))):
                    start = rng.randint(0, limit) / 3.0
                    rows.append((start, start + rng.randint(0, 9) / 7.0))
                lists.append(rows)
            first, second = lists
            self.check(lambda: gpuidle.merge(first))
            self.check(lambda: gpuidle.complement(
                gpuidle.merge(first), limit / 4.0))
            self.check(lambda: gpuidle.overlap(
                gpuidle.merge(first), gpuidle.merge(second)))
            self.check(lambda: float(gpuidle.length(gpuidle.merge(first))))

    def test_same_split_of_the_gpu_time(self):
        rng = random.Random(3)
        host = 'THREAD 1.1.1'

        def rows(count):
            starts = [rng.uniform(0, 900) for _ in range(count)]
            return [(start, start + rng.uniform(0, 20)) for start in starts]

        busy = {'D1': (rows(50), rows(20)), 'D2': ([], [])}
        calls = {host: [row + (1, rng.randint(1, 6)) for row in rows(200)]}
        groups = dict(enumerate(gpuidle.IDLE_GROUPS[:4], start=1))
        fast, slow = self.both(lambda: gpuidle.gpu_time_split(
            busy, {'THREAD 1.1.2': 'D1', 'THREAD 1.1.3': 'D2'}, calls, [host],
            1000.0, lambda _code, value: groups.get(value, 'other')))
        self.assertEqual(fast, slow)
        self.assertIsInstance(fast[0]['idle_us'], float)


if __name__ == "__main__":
    unittest.main()
