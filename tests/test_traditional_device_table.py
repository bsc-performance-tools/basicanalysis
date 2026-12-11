"""Heterogeneous Model with a user-defined workload: the Device
(traditional) table next to the Device (workload-adjusted) one (meeting
with the POP team, 2026-12-11). Checked on the ring traces with
--workload 1,2,4: 51.45 % / 2 = 25.72 %, Global 16.45 % x 25.72 % = 4.23 %."""

import unittest

import interactiveplots as ip
from hybridmetrics import traditional_device_factors
from scaling import TRADITIONAL_DEVICE_KEYS

T1, T2 = "a.prv", "b.prv"
TRACES = [T1, T2]
DEVICE_KEYS = ["dev_global_eff", "dev_parallel_eff", "dev_load_balance",
               "dev_comm_eff", "dev_orches_eff", "dev_comp_scale"]


def _device_factors():
    return {
        "dev_global_eff": {T1: 57.0, T2: 8.46},
        "dev_parallel_eff": {T1: 57.0, T2: 16.45},
        "dev_load_balance": {T1: 98.9, T2: 99.0},
        "dev_comm_eff": {T1: 59.1, T2: 16.7},
        "dev_orches_eff": {T1: 97.6, T2: 99.6},
        "dev_comp_scale": {T1: 100.0, T2: 51.45},
    }


class TraditionalDeviceFactorsTests(unittest.TestCase):

    def test_ratio_one_and_global_product(self):
        factors = _device_factors()
        raw = {"useful_device": {T1: 4.0, T2: 15.55}}
        for trace in TRACES:
            traditional_device_factors(factors, raw, TRACES, trace)

        comp = factors["dev_comp_scale_traditional"]
        self.assertAlmostEqual(comp[T1], 100.0)
        self.assertAlmostEqual(comp[T2], 4.0 / 15.55 * 100.0)
        self.assertAlmostEqual(
            factors["dev_global_eff_traditional"][T2],
            16.45 * comp[T2] / 100.0)
        # The workload-adjusted values are unchanged.
        self.assertEqual(factors["dev_comp_scale"][T2], 51.45)

    def test_no_device_activity_is_not_available(self):
        factors = _device_factors()
        raw = {"useful_device": {T1: 4.0, T2: 0.0}}
        traditional_device_factors(factors, raw, TRACES, T2)
        self.assertEqual(
            factors["dev_comp_scale_traditional"][T2], "Non-Avail")


class DeviceTablesTests(unittest.TestCase):

    def _section(self, factors):
        sources = {key: factors for key in DEVICE_KEYS}
        return ip._build_execution_domains_section(
            host_metric_keys=[],
            device_metric_keys=DEVICE_KEYS,
            host_sources={},
            device_sources=sources,
            trace_list=TRACES,
            trace_labels=["T1", "T2"],
            trace_header_note="",
            metrics_result={"device_factors": factors},
        )

    def test_without_workload_one_device_table(self):
        html = self._section(_device_factors())
        self.assertNotIn("Device (traditional)", html)
        self.assertNotIn("workload-adjusted", html)
        self.assertIn(">Device</th>", html)

    def test_with_workload_two_device_tables(self):
        factors = _device_factors()
        factors["dev_comp_scale_traditional"] = {T1: 100.0, T2: 25.72}
        factors["dev_global_eff_traditional"] = {T1: 57.0, T2: 4.23}
        html = self._section(factors)

        traditional = html.index(">Device (traditional)</th>")
        adjusted = html.index(">Device (workload-adjusted)</th>")
        self.assertLess(traditional, adjusted)
        traditional_table = html[traditional:adjusted]
        self.assertIn("25.72%", traditional_table)
        self.assertIn("4.23%", traditional_table)
        self.assertNotIn("51.45%", traditional_table)
        self.assertIn("51.45%", html[adjusted:])
        # Its own export card, outside the Host + Device export group.
        self.assertIn(
            'data-export-name="execution-domains-device-traditional"', html)

    def test_traditional_sources_only_replace_two_factors(self):
        factors = _device_factors()
        factors["dev_comp_scale_traditional"] = {T1: 100.0, T2: 25.72}
        factors["dev_global_eff_traditional"] = {T1: 57.0, T2: 4.23}
        sources = ip._traditional_device_sources(
            {key: factors for key in DEVICE_KEYS}, factors)

        for key in DEVICE_KEYS:
            expected = (factors[TRADITIONAL_DEVICE_KEYS[key]]
                        if key in TRADITIONAL_DEVICE_KEYS else factors[key])
            self.assertEqual(sources[key][key], expected)
        self.assertIsNone(ip._traditional_device_sources(
            {key: _device_factors() for key in DEVICE_KEYS},
            _device_factors()))

    def test_traditional_table_has_no_workload_marks(self):
        saved = dict(ip._SCALING_CONTEXT)
        try:
            ip._SCALING_CONTEXT["workload"] = {
                "dev_comp_scale": "Workload ratio", "dev_global_eff": "W"}
            ip._SCALING_CONTEXT["notes"] = {
                "dev_comp_scale": {"1": "Scaling ratio: 2"}}
            ip._SCALING_CONTEXT.setdefault("dimmed", frozenset())
            sources = {key: _device_factors() for key in DEVICE_KEYS}
            traditional = ip._build_efficiency_table_html(
                DEVICE_KEYS, ip.TALP_METRIC_INFO, sources, TRACES,
                ["T1", "T2"], "execution-domains",
                workload_adjusted=False)
            adjusted = ip._build_efficiency_table_html(
                DEVICE_KEYS, ip.TALP_METRIC_INFO, sources, TRACES,
                ["T1", "T2"], "execution-domains")
        finally:
            ip._SCALING_CONTEXT.clear()
            ip._SCALING_CONTEXT.update(saved)

        self.assertNotIn("workload-mark", traditional)
        self.assertIn("data-scaling-note=", traditional)
        self.assertIn("workload-mark", adjusted)
        self.assertNotIn("data-scaling-note=", adjusted)


if __name__ == "__main__":
    unittest.main()
