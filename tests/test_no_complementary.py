"""--no-complementary: only the efficiency metrics of GPU traces."""

import contextlib
import io
import unittest
from types import SimpleNamespace

import interactiveplots
import pipeline
from hybridmetrics import offloading_factors
from nsys2prvmetrics import (HWC_KEYS, compute_device_hwc_factors,
                             host_gpu_call_time)
from utils import build_argument_parser, complementary_enabled

TRACE = "a.prv"
MODE = {TRACE: "nsys2prv+CUDA"}


def metrics_result(complementary):
    return {"complementary": complementary, "nsys2prv": True,
            "device_comm_breakdown": [{"name": "copy"}]}


class OptionTests(unittest.TestCase):

    def test_calculated_by_default(self):
        parser = build_argument_parser()
        self.assertTrue(complementary_enabled(parser.parse_args([TRACE])))
        self.assertFalse(complementary_enabled(
            parser.parse_args(["--no-complementary", TRACE])))
        self.assertTrue(complementary_enabled(SimpleNamespace()))


class OutputTests(unittest.TestCase):

    def test_message_instead_of_the_tables(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            pipeline.print_complementary_metrics(
                metrics_result(False), [TRACE], {}, {}, {}, MODE, {})
        self.assertIn("--no-complementary", output.getvalue())

    def test_report_without_the_view(self):
        self.assertTrue(interactiveplots._has_complementary_metrics(
            metrics_result(True), [TRACE], MODE))
        self.assertFalse(interactiveplots._has_complementary_metrics(
            metrics_result(False), [TRACE], MODE))

    def test_note_of_the_report(self):
        note = interactiveplots._build_no_complementary_note_html
        self.assertIn("--no-complementary", note(metrics_result(False)))
        self.assertEqual(note(metrics_result(True)), "")
        self.assertEqual(note(None), "")


class FrequencyTests(unittest.TestCase):

    def factors(self, skipped):
        raw_data = {"hwc_" + key + "_int": {TRACE: "Non-Avail"}
                    for key in HWC_KEYS}
        raw_data["hwc_gr_active_int"] = {TRACE: 100.0}
        raw_data["hwc_gpc_clock_int"] = {TRACE: 100.0 * 1.9e9}
        raw_data["complementary_skipped"] = {TRACE: skipped}
        return compute_device_hwc_factors(raw_data, TRACE)

    def test_only_the_device_frequency(self):
        factors = self.factors(True)
        self.assertAlmostEqual(factors["dev_hwc_gpc_clock"], 1900.0)
        self.assertEqual({value for key, value in factors.items()
                          if key != "dev_hwc_gpc_clock"}, {"Non-Avail"})

    def test_incomplete_counters_give_no_metrics(self):
        self.assertEqual(set(self.factors(False).values()), {"Non-Avail"})


class HostGpuCallTests(unittest.TestCase):
    """W of Offloading Efficiency without the CUDA calls by name."""

    def test_calls_of_the_host_units_only(self):
        calls = {"T1": 30.0, "T2": 20.0, "aux": 99.0}
        self.assertEqual(host_gpu_call_time(calls, ["T1", "T2"], {}), 50.0)

    def test_calls_inside_mpi_are_not_counted(self):
        calls = {"T1": 30.0, "T2": 20.0}
        self.assertEqual(
            host_gpu_call_time(calls, ["T1", "T2"], {"T1": 5.0}), 45.0)

    def test_offloading_available(self):
        # nsys2prv without MPI: U = E - W, so Host Other Time = 100 %.
        runtime, calls = 100.0, {"T1": 40.0}
        useful = runtime - calls["T1"]
        offload, other = offloading_factors(
            useful, host_gpu_call_time(calls, ["T1"], {}), runtime)
        self.assertAlmostEqual(offload, 60.0)
        self.assertAlmostEqual(other, 100.0)


if __name__ == "__main__":
    unittest.main()
