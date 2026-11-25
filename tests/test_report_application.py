"""Application name and details shown in the report header."""

import unittest

import interactiveplots as ip


class ReportApplicationName(unittest.TestCase):

    def test_common_words_of_the_trace_names(self):
        traces = ["../t/sod2d-hip-1node.iterpart.prv",
                  "../t/sod2d-hip-4node.iterpart.prv",
                  "../t/sod2d-hip-8node.iterpart.prv"]
        self.assertEqual(ip.report_application_name(traces), "sod2d-hip")

    def test_nsys2prv_names(self):
        traces = ["ring_1n4g_g1_ov0_hwc.foa.prv",
                  "ring_2n8g_g1_ov0_hwc.foa.prv"]
        self.assertEqual(ip.report_application_name(traces), "ring")

    def test_never_a_partial_word(self):
        traces = ["trace_16.prv", "trace_128.prv"]
        self.assertEqual(ip.report_application_name(traces), "trace")

    def test_one_trace_keeps_its_name(self):
        self.assertEqual(
            ip.report_application_name(["/x/lulesh_64.prv.gz"]), "lulesh_64")

    def test_no_common_words(self):
        self.assertIsNone(ip.report_application_name(["a_1.prv", "b_1.prv"]))

    def test_app_name_option_wins(self):
        traces = ["run_1.prv", "run_2.prv"]
        self.assertEqual(
            ip.report_application_name(traces, " SOD2D "), "SOD2D")

    def test_no_traces(self):
        self.assertIsNone(ip.report_application_name([]))


class ReportHeaderDetails(unittest.TestCase):

    def test_model_and_number_of_traces(self):
        traces = ["a.prv", "b.prv"]
        modes = {"a.prv": "Detailed+MPI+HIP", "b.prv": "Detailed+MPI+HIP"}
        self.assertEqual(ip.report_header_details(traces, modes),
                         "MPI + HIP · 2 traces")

    def test_nsys2prv_and_mixed_models(self):
        traces = ["a.prv", "b.prv"]
        modes = {"a.prv": "nsys2prv+CUDA", "b.prv": "Detailed+MPI"}
        self.assertEqual(ip.report_header_details(traces, modes),
                         "CUDA (nsys2prv) · MPI · 2 traces")

    def test_header_html_is_escaped(self):
        block = ip._report_application_html("<app>", "1 trace")
        self.assertIn("&lt;app&gt;", block)
        self.assertNotIn("<app>", block)


if __name__ == "__main__":
    unittest.main()
