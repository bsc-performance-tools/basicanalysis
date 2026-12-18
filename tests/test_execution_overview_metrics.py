"""General metrics of the Execution Overview: traditional and
workload-adjusted Efficiency/Speedup, Host and Device IPC/frequency."""

import unittest

import interactiveplots as ip
from scaling import traditional_speedup_and_efficiency

T1, T2 = "a.prv", "b.prv"
TRACES = [T1, T2]


def _other_metrics(**extra):
    metrics = {
        "elapsed_time": {T1: 10.0, T2: 4.0},
        "efficiency": {T1: 1.0, T2: 0.9},
        "speedup": {T1: 1.0, T2: 3.6},
        "ipc": {T1: 1.5, T2: 1.4},
        "freq": {T1: 2.1, T2: 2.0},
    }
    metrics.update(extra)
    return metrics


class TraditionalValuesTests(unittest.TestCase):

    def test_values_use_elapsed_time_and_resources_only(self):
        other = {}
        raw = {"runtime": {T1: 10.0e6, T2: 4.0e6}}
        traditional_speedup_and_efficiency(other, raw, TRACES, T1, 1.0)
        traditional_speedup_and_efficiency(other, raw, TRACES, T2, 4.0)

        self.assertAlmostEqual(other["speedup_traditional"][T1], 1.0)
        self.assertAlmostEqual(other["speedup_traditional"][T2], 2.5)
        self.assertAlmostEqual(other["efficiency_traditional"][T2], 0.625)

    def test_single_trace_is_not_available(self):
        other = {}
        traditional_speedup_and_efficiency(
            other, {"runtime": {T1: 1.0}}, [T1], T1, 1.0)
        self.assertEqual(other["speedup_traditional"][T1], "Non-Avail")


class OverviewTableTests(unittest.TestCase):

    def _html(self, other, **kwargs):
        return ip._build_overview_table_html(
            other, TRACES, ["T1", "T2"], **kwargs)

    def test_without_workload_one_efficiency_and_speedup(self):
        html = self._html(_other_metrics())

        self.assertIn("Efficiency (-)", html)
        self.assertIn("Speedup (×)", html)
        self.assertNotIn("Workload-adjusted", html)
        self.assertIn("Average IPC (inst/cycle)", html)
        self.assertNotIn("Host average", html)
        self.assertNotIn("Device average", html)

    def test_with_workload_traditional_and_adjusted(self):
        html = self._html(_other_metrics(
            efficiency_traditional={T1: 1.0, T2: 0.62},
            speedup_traditional={T1: 1.0, T2: 2.5},
        ))

        rows = [row for row in html.split("<tr>")
                if "</td>" in row and "colspan" not in row]
        labels = [row.split("</td>")[0].replace("<td>", "").split(" <span")[0].strip()
                  for row in rows]
        self.assertEqual(labels[1:5], [
            "Efficiency (-)",
            "Speedup (×)",
            "Workload-adjusted efficiency (-)",
            "Workload-adjusted speedup (×)",
        ])
        self.assertIn("<td>0.62</td>", html)
        self.assertIn("<td>2.50</td>", html)
        self.assertIn("<td>3.60</td>", html)

    def test_gpu_traces_show_host_and_device(self):
        html = self._html(
            _other_metrics(ipc={T1: "Non-Avail", T2: "Non-Avail"},
                           freq={T1: "Non-Avail", T2: "Non-Avail"}),
            has_gpu=True,
            device_hwc_factors={
                "dev_hwc_gpc_clock": {T1: 1834.0, T2: "NaN"}},
        )

        self.assertIn("Host average IPC (inst/cycle)", html)
        self.assertIn("Host average frequency (GHz)", html)
        self.assertIn("Device average frequency (GHz)", html)
        self.assertIn("<td>1.83</td>", html)
        self.assertNotIn("Device average IPC", html)

    def test_gpu_traces_without_counters(self):
        html = self._html(_other_metrics(), has_gpu=True)

        self.assertIn("Host average IPC (inst/cycle)", html)
        self.assertIn("<td>1.50</td>", html)
        device_row = html.split("Device average frequency (GHz)")[1]
        self.assertEqual(device_row.split("</tr>")[0].count("Non-Avail"), 2)


if __name__ == "__main__":
    unittest.main()
