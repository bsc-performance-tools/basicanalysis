"""Resources of GPU traces: scaling detection, and Speedup and Efficiency of
the Host and of the Device."""

import io
import os
import sys
import unittest

from collections import OrderedDict
from contextlib import redirect_stdout
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from interactiveplots import _build_scaling_trends_section_html  # noqa: E402
from report.sections.scalability_analysis import ScalingTrendValue  # noqa: E402
from scaling import (  # noqa: E402
    ScalingInfo,
    add_domain_scaling,
    application_resources,
    get_scaling_info,
    other_metrics_rows,
    scaling_plot_lines,
)

A, B = "a.prv", "b.prv"


def resources(devices, processes=(1288, 3428)):
    raw_data = {"count_devices": dict(zip((A, B), devices))}
    return application_resources(
        raw_data, [A, B], dict(zip((A, B), processes)))


class ApplicationResourcesTests(unittest.TestCase):

    def test_gpu_traces_count_the_gpus(self):
        # (GPUs, rows of the trace) of real executions.
        cases = {
            "ranks and GPUs double (SIESTA Extrae)": ((4, 8), (1288, 3428)),
            "same, other tool (SIESTA nsys2prv)": ((4, 8), (64, 128)),
            "same ranks, more GPUs (LULESH)": ((1, 4), (397, 397)),
            "same resources, more nodes (SOD2D)": ((4, 4), (16, 16)),
            "more ranks on the same GPUs": ((4, 4), (8, 16)),
        }
        for name, (devices, rows) in cases.items():
            with self.subTest(case=name):
                self.assertEqual(resources(devices, rows),
                                 dict(zip((A, B), devices)))

    def test_traces_without_gpus_keep_the_parallel_units(self):
        for devices in ((0, 0), (0.0, 0.0), ("Non-Avail", "Non-Avail")):
            with self.subTest(devices=devices):
                self.assertEqual(resources(devices, (16, 32)), {A: 16, B: 32})
        self.assertEqual(
            application_resources({}, [A], {A: 16}), {A: 16})

    def test_streams_do_not_change_the_detected_scaling(self):
        raw_data = {
            "count_devices": {A: 4, B: 8},
            "useful_ins": {A: 100.0, B: 200.0},
            "runtime": {A: 10.0, B: 8.0},
            "useful_avg": {A: 5.0, B: 5.0},
        }
        args = SimpleNamespace(scaling="auto", debug=False)
        rows = {A: 1288, B: 3428}

        def detected(units):
            with redirect_stdout(io.StringIO()):
                return get_scaling_info(raw_data, [A, B], units, args).detected

        # Instructions per resource are constant: weak scaling.
        self.assertEqual(detected(rows), "strong")
        self.assertEqual(detected(application_resources(
            raw_data, [A, B], rows)), "weak")


class DomainScalingTests(unittest.TestCase):
    """Host and Device Speedup and Efficiency."""

    def scaling(self, time, host, gpus, rows=None, mode="strong",
                domain_ratios=None, traces=(A, B)):
        raw_data = {
            "runtime": dict(zip(traces, time)),
            "count_host_threads": dict(zip(traces, host)),
            "count_devices": dict(zip(traces, gpus)),
        }
        info = ScalingInfo(has_scaling_analysis=True, detected=mode,
                           selected=mode, selection_mode="auto",
                           overridden=False)
        for domain, ratio in (domain_ratios or {}).items():
            info.domain_modes[domain] = "workload"
            info.domain_workload_ratios[domain] = {A: 1.0, B: ratio}
        other = {}
        add_domain_scaling(other, raw_data, list(traces),
                           dict(zip(traces, rows or host)), info)
        return other

    def check(self, other, **expected):
        for key, value in expected.items():
            self.assertAlmostEqual(other[key][B], value, places=3, msg=key)

    def test_real_cases(self):
        # (time, Host units, GPUs) -> (Host, Device) Efficiency
        cases = {
            "more GPUs, same ranks (LULESH)":
                ((3.234, 1), (27, 27), (1, 4), 3.234, 0.8085),
            "ranks and GPUs grow (CloverLeaf)":
                ((1.755, 1), (4, 16), (4, 16), 0.4387, 0.4387),
            "many Host threads (SIESTA Extrae)":
                ((1.855, 1), (72, 720), (4, 32), 0.1855, 0.2319),
            "same resources (SOD2D)":
                ((0.926, 1), (4, 4), (4, 4), 0.926, 0.926),
            "more ranks on the same GPUs":
                ((1.5, 1), (4, 8), (4, 4), 0.75, 1.5),
            "fewer resources":
                ((0.5, 1), (8, 4), (4, 2), 1.0, 1.0),
        }
        for name, (time, host, gpus, host_eff, dev_eff) in cases.items():
            with self.subTest(case=name):
                self.check(self.scaling(time, host, gpus),
                           host_speedup=time[0], dev_speedup=time[0],
                           host_efficiency=host_eff, dev_efficiency=dev_eff)

    def test_weak_scaling_uses_the_units_of_each_domain(self):
        other = self.scaling((1, 1.25), (4, 16), (4, 8), mode="weak")
        self.check(other, host_speedup=3.2, host_efficiency=0.8,
                   dev_speedup=1.6, dev_efficiency=0.8)

    def test_workload_of_each_domain(self):
        other = self.scaling((1, 2), (1, 1), (1, 2),
                             domain_ratios={"host": 1.0, "device": 4.0})
        self.check(other, host_speedup=0.5, host_efficiency=0.5,
                   dev_speedup=2.0, dev_efficiency=1.0,
                   dev_efficiency_traditional=0.25)

    def test_trace_without_gpus_has_only_the_host(self):
        other = self.scaling((2, 1), (0, 0), (0, 0), rows=(16, 32))
        self.check(other, host_speedup=2.0, host_efficiency=1.0)
        self.assertEqual(other["dev_efficiency"][B], "")
        self.assertEqual(other["resources_host"], {A: 16, B: 32})

    def test_one_trace(self):
        other = self.scaling((2,), (4,), (4,), traces=(A,))
        for key in ("host_speedup", "dev_efficiency"):
            self.assertEqual(other[key][A], "Non-Avail")

    def test_missing_host_units(self):
        other = self.scaling((2, 1), (0, 0), (4, 8), rows=(8, 16))
        self.assertEqual(other["host_efficiency"][B], "Non-Avail")
        self.check(other, dev_efficiency=1.0)

    def test_output_rows(self):
        doc = OrderedDict([("elapsed_time", "Elapsed"),
                           ("efficiency", "Efficiency"),
                           ("speedup", "Speedup"), ("ipc", "IPC")])
        self.assertEqual(other_metrics_rows(doc, {}), list(doc.items()))
        other = self.scaling((2, 1), (4, 8), (4, 8))
        self.assertEqual(
            [label for _key, label in other_metrics_rows(doc, other)],
            ["Elapsed", "Host Efficiency", "Host Speedup",
             "Device Efficiency", "Device Speedup", "IPC"])


class ScalingPlotTests(unittest.TestCase):

    def test_static_lines(self):
        raw_data = {"count_host_threads": {A: 27, B: 27},
                    "count_devices": {A: 1, B: 4}}
        names = ["Host Efficiency", "Host Speedup", "Device Efficiency",
                 "Device Speedup"]
        rows = [[1, 3.2], [1, 3.2], [1, 0.8], [1, 3.2]]
        speedup, ideal, efficiency = scaling_plot_lines(
            names, rows, raw_data, [A, B], {A: 397, B: 397})
        self.assertEqual(speedup, [("Measured", [1, 3.2])])
        self.assertEqual(ideal, [("Ideal (Host)", [1, 1]),
                                 ("Ideal (Device)", [1, 4])])
        self.assertEqual([label for label, _v in efficiency],
                         ["Measured (Host)", "Measured (Device)"])

    def test_static_lines_without_gpus(self):
        speedup, ideal, _efficiency = scaling_plot_lines(
            ["Efficiency", "Speedup"], [[1, 0.9], [1, 1.8]], {}, [A, B],
            {A: 4, B: 8})
        self.assertEqual(speedup, [("Measured", [1, 1.8])])
        self.assertEqual(ideal, [("Ideal", [1, 2])])

    def test_report_panels(self):
        trends = (ScalingTrendValue(1, 8, 1.0, 1.0),
                  ScalingTrendValue(2, 16, 1.1, 0.55))
        data = SimpleNamespace(trend_values=trends, device_trend_values=())
        html = _build_scaling_trends_section_html(data, ["4", "8"], "")
        self.assertEqual(html.count('class="scaling-trends-panel"'), 1)
        data.device_trend_values = trends
        html = _build_scaling_trends_section_html(data, ["4", "8"], "")
        self.assertEqual(html.count('class="scaling-trends-panel"'), 2)
        self.assertLess(html.index("<h3>Device"), html.index("<h3>Host"))


if __name__ == "__main__":
    unittest.main()
