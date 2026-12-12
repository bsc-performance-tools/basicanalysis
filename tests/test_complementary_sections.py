"""Complementary Metrics view organised in the order of the analysis
(meeting with the POP team 2026-12-11, SIESTA requirements addendum):
times first (Extrae and nsys2prv), then the GPU hardware counters."""

import unittest

import interactiveplots as ip

H = "<h3 class='gpu-assessment-heading'>"


class SectionOrderTests(unittest.TestCase):

    def test_order_and_titles(self):
        self.assertEqual(
            [spec["title"] for spec in ip.COMPLEMENTARY_SECTIONS.values()],
            ["Kernel Time and Profiling", "Kernel Scalability",
             "Kernel Distribution Across Devices",
             "Device Communication and Transfers", "GPU Orchestration",
             "Host Runtime Activity",
             "Average Microarchitectural Resource Utilization",
             "Algorithmic Operation Counts (Normalized)",
             "Microarchitectural Resource Utilization During Active "
             "Periods"])

    def test_parts_go_in_one_section(self):
        bodies = {"characterization": "<p>K</p>", "kernel_config": "<p>C</p>",
                  "transfers": "<p>T</p>", "activity": "<p>A</p>",
                  "sm": "<p>S</p>"}
        html = ip._complementary_sections_html(bodies)
        self.assertEqual(html.count(H), 3)
        first = html[html.index(H + "Kernel Time"):
                     html.index(H + "Device Communication")]
        self.assertLess(first.index("<p>K</p>"),
                        first.index("Kernel Launch Configuration</h4>"))
        self.assertIn("<p>C</p>", first)
        self.assertIn("id='device-hwc-cm-device_comm'", html)
        last = html[html.index(H + "Microarchitectural"):]
        self.assertLess(last.index("<p>A</p>"),
                        last.index("SM Utilization Efficiency</h4>"))
        self.assertEqual(
            list(ip._complementary_section_numbers(bodies)),
            ["characterization", "device_comm", "activity"])

    def test_part_without_content_has_no_subtitle(self):
        html = ip._complementary_sections_html({"characterization": "x"})
        self.assertNotIn("Kernel Launch Configuration", html)


def _extrae_result(traditional=False):
    traces = ["a", "b"]
    usage = {
        "dev_kernel_launches": {"a": 100, "b": 200},
        "dev_kernel_mean": {"a": 10.0, "b": 5.0},
        "dev_gpu_busy": {"a": 60.0, "b": 50.0},
        "dev_transfer_time": {"a": 0.01, "b": 0.02},
        "dev_h2d_transfers": {"a": 4, "b": 8},
    }
    result = {
        "kernel_launch_config": [{
            "kernel": "k", "display": "k",
            "traces": {t: {"pct": 100.0, "launches": 1} for t in traces}}],
        "gpu_usage_factors": usage,
        "device_work_factors": {
            "dev_kernel_time": {"a": 1.0, "b": 1.1},
            "dev_comp_scale_unscaled": {"a": 100.0, "b": 90.0}},
        "work_ratio_factors": {
            "dev_workload_ratio": {"a": 1.0, "b": 2.0},
            "dev_kernel_time_ratio": {"a": 1.0, "b": 1.1},
            "dev_transfer_time_ratio": {"a": 1.0, "b": 2.0}},
    }
    if traditional:
        result["device_factors"] = {
            "dev_comp_scale_traditional": {"a": 100.0, "b": 90.0}}
    return result, traces


class ExtraeCardsTests(unittest.TestCase):

    def test_transfers_in_device_communication(self):
        result, traces = _extrae_result()
        cards, _keys = ip._build_complementary_cards(
            result, traces, ["A", "B"], "device-hwc")
        self.assertNotIn("dev_h2d_transfers", cards["characterization"])
        self.assertNotIn("dev_gpu_busy", cards["characterization"])
        self.assertIn("'dev_h2d_transfers'", cards["transfers"])
        self.assertIn("'dev_transfer_time_ratio'", cards["transfers"])
        self.assertIn("'dev_kernel_time_ratio'", cards["kernel_scaling"])
        self.assertNotIn("dev_transfer_time_ratio", cards["kernel_scaling"])

    def test_unscaled_scalability_only_without_traditional_table(self):
        result, traces = _extrae_result()
        cards, _keys = ip._build_complementary_cards(
            result, traces, ["A", "B"], "device-hwc")
        self.assertIn("'dev_comp_scale_unscaled'", cards["kernel_scaling"])
        # With a user-defined workload it is the Device (traditional)
        # table of the Heterogeneous Model.
        result, traces = _extrae_result(traditional=True)
        cards, _keys = ip._build_complementary_cards(
            result, traces, ["A", "B"], "device-hwc")
        self.assertNotIn("dev_comp_scale_unscaled", cards["kernel_scaling"])
        self.assertIn("'dev_kernel_time_ratio'", cards["kernel_scaling"])


if __name__ == "__main__":
    unittest.main()
