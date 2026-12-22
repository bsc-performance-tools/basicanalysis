import argparse
import collections
import io
import unittest

from contextlib import redirect_stdout

from comparison import (
    NOT_APPLICABLE,
    build_comparison_cells,
    build_comparison_device_cells,
    build_comparison_device_rows,
    build_comparison_rows,
    check_comparison_support,
    fill_host_level,
    fill_mpi_level,
    get_comparison_scaling_info,
    get_programming_model,
    get_second_level_runtime,
    is_comparison_mode,
    is_gpu_model,
    merge_factors,
    print_comparison_info,
    set_common_reference,
    trace_groups,
)


CUDA = "cuda.prv"
HIP = "hip.prv"
MPI = "mpi.prv"
OMP = "mpi_omp.prv"
NSYS = "nsys.prv"


def _factors(keys, values):
    """Create a [metric key][trace] dictionary."""
    return {
        key: dict(values)
        for key in keys
    }


class ProgrammingModelTests(unittest.TestCase):

    def test_get_programming_model(self):
        self.assertEqual(get_programming_model("Detailed+MPI+CUDA"), "MPI+CUDA")
        self.assertEqual(get_programming_model("Detailed+MPI"), "MPI")
        self.assertEqual(get_programming_model("Burst+MPI"), "MPI")
        self.assertEqual(get_programming_model("Sampling"), "Sampling")

    def test_gpu_and_second_level_runtime(self):
        self.assertTrue(is_gpu_model("Detailed+MPI+CUDA"))
        self.assertTrue(is_gpu_model("Detailed+MPI+HIP"))
        self.assertFalse(is_gpu_model("Detailed+MPI+OpenMP"))

        self.assertEqual(get_second_level_runtime("Detailed+MPI+OpenMP"), "OpenMP")
        self.assertIsNone(get_second_level_runtime("Detailed+MPI"))
        self.assertIsNone(get_second_level_runtime("Detailed+MPI+CUDA"))


class ComparisonModeTests(unittest.TestCase):

    def test_same_model_is_not_comparison(self):
        trace_mode = {"a": "Detailed+MPI", "b": "Detailed+MPI"}
        self.assertFalse(is_comparison_mode(["a", "b"], trace_mode))

    def test_single_trace_is_not_comparison(self):
        self.assertFalse(is_comparison_mode([CUDA], {CUDA: "Detailed+MPI+CUDA"}))

    def test_different_models_are_comparison(self):
        trace_mode = {CUDA: "Detailed+MPI+CUDA", MPI: "Detailed+MPI"}
        self.assertTrue(is_comparison_mode([CUDA, MPI], trace_mode))

    def test_cuda_vs_hip_is_comparison(self):
        trace_mode = {CUDA: "Detailed+MPI+CUDA", HIP: "Detailed+MPI+HIP"}
        self.assertTrue(is_comparison_mode([CUDA, HIP], trace_mode))

    def test_burst_vs_detailed_same_model_is_not_comparison(self):
        trace_mode = {"a": "Burst+MPI", "b": "Detailed+MPI"}
        self.assertFalse(is_comparison_mode(["a", "b"], trace_mode))

    def test_burst_trace_in_comparison_stops(self):
        trace_mode = {CUDA: "Detailed+MPI+CUDA", "burst.prv": "Burst+MPI"}

        output = io.StringIO()
        with redirect_stdout(output), self.assertRaises(SystemExit):
            check_comparison_support([CUDA, "burst.prv"], trace_mode)

        self.assertIn("burst.prv (Burst+MPI)", output.getvalue())

    def test_supported_comparison_does_not_stop(self):
        trace_mode = {CUDA: "Detailed+MPI+CUDA", MPI: "Detailed+MPI"}
        check_comparison_support([CUDA, MPI], trace_mode)

    def test_nsys2prv_with_extrae_does_not_stop(self):
        for mode in ("Detailed+MPI+CUDA", "Detailed+CUDA"):
            trace_mode = {CUDA: mode, NSYS: "nsys2prv+CUDA"}
            self.assertTrue(is_comparison_mode([CUDA, NSYS], trace_mode))
            check_comparison_support([CUDA, NSYS], trace_mode)
            output = io.StringIO()
            with redirect_stdout(output):
                print_comparison_info([CUDA, NSYS], trace_mode)
            self.assertIn("Extrae and nsys2prv", output.getvalue())
            self.assertIn("traces without MPI events", output.getvalue())

    def test_nsys2prv_with_mpi_has_the_mpi_rows(self):
        trace_mode = {CUDA: "Detailed+MPI+CUDA", NSYS: "nsys2prv+MPI+CUDA"}
        traces = [CUDA, NSYS]
        self.assertTrue(is_comparison_mode(traces, trace_mode))
        check_comparison_support(traces, trace_mode)
        output = io.StringIO()
        with redirect_stdout(output):
            print_comparison_info(traces, trace_mode)
        self.assertIn("traces with MPI events", output.getvalue())
        self.assertNotIn("traces without MPI events", output.getvalue())
        factors = collections.defaultdict(lambda: {CUDA: 80.0, NSYS: 70.0})
        rows = dict(build_comparison_rows(
            traces, trace_mode, factors, factors, factors))
        self.assertEqual(rows['-- MPI Parallel efficiency'][NSYS], 70.0)
        self.assertEqual(rows['-- Offloading efficiency'][NSYS], 70.0)

    def test_gpu_without_mpi_and_burst_still_stop(self):
        for trace_mode in (
                {CUDA: "Detailed+CUDA", MPI: "Detailed+MPI"},
                {NSYS: "nsys2prv+CUDA", MPI: "Burst+MPI"}):
            with redirect_stdout(io.StringIO()), \
                    self.assertRaises(SystemExit):
                check_comparison_support(list(trace_mode), trace_mode)

    def test_nsys2prv_model_name(self):
        self.assertEqual(get_programming_model("nsys2prv+CUDA"), "nsys2prv")


class _ComparisonFixture(unittest.TestCase):
    """Factor dictionaries for one MPI+CUDA, one MPI and one MPI+OpenMP trace."""

    def setUp(self):
        self.trace_mode = {
            CUDA: "Detailed+MPI+CUDA",
            MPI: "Detailed+MPI",
            OMP: "Detailed+MPI+OpenMP",
        }

        self.mod_factors = _factors(
            ("parallel_eff", "load_balance", "comm_eff",
             "serial_eff", "transfer_eff", "global_eff", "comp_scale",
             "ipc_scale", "inst_scale", "freq_scale"),
            {CUDA: 1.0, MPI: 2.0, OMP: 3.0},
        )
        self.hybrid_factors = _factors(
            ("mpi_parallel_eff", "mpi_load_balance", "mpi_comm_eff",
             "serial_eff", "transfer_eff", "omp_parallel_eff",
             "omp_load_balance", "omp_comm_eff"),
            {CUDA: 10.0, MPI: 'N/A', OMP: 30.0},
        )
        self.host_factors = _factors(
            ("host_parallel_eff", "mpi_parallel_eff", "mpi_load_balance",
             "mpi_comm_eff", "serial_eff", "transfer_eff",
             "host_other_eff", "dev_offload_eff", "host_global_eff",
             "host_comp_scale",
             "host_ipc_scale", "host_inst_scale", "host_freq_scale"),
            {CUDA: 100.0, MPI: 'Non-Avail', OMP: 'Non-Avail'},
        )
        self.device_factors = _factors(
            ("dev_parallel_eff", "dev_load_balance", "dev_comm_eff",
             "dev_orches_eff", "dev_global_eff", "dev_comp_scale"),
            {CUDA: 50.0, MPI: 'N/A', OMP: 'N/A'},
        )



class ComparisonRowsTests(_ComparisonFixture):

    def _rows(self, trace_list):
        return dict(build_comparison_rows(
            trace_list,
            self.trace_mode,
            self.mod_factors,
            self.hybrid_factors,
            self.host_factors,
        ))

    def test_each_trace_uses_its_own_model_metrics(self):
        rows = self._rows([CUDA, MPI, OMP])

        mpi_pe = rows['-- MPI Parallel efficiency']
        self.assertEqual(mpi_pe[CUDA], 100.0)  # host_factors
        self.assertEqual(mpi_pe[MPI], 2.0)     # mod_factors
        self.assertEqual(mpi_pe[OMP], 30.0)    # hybrid_factors

        top = rows['Host Parallel efficiency']
        self.assertEqual(top[CUDA], 100.0)
        self.assertEqual(top[MPI], 2.0)
        self.assertEqual(top[OMP], 3.0)

        scalability = rows['Host Computation scalability']
        self.assertEqual(scalability, {CUDA: 100.0, MPI: 2.0, OMP: 3.0})

    def test_not_applicable_cells_are_empty(self):
        rows = self._rows([CUDA, MPI, OMP])

        omp_pe = rows['-- OpenMP Parallel efficiency']
        self.assertEqual(omp_pe[CUDA], NOT_APPLICABLE)
        self.assertEqual(omp_pe[MPI], NOT_APPLICABLE)
        self.assertEqual(omp_pe[OMP], 30.0)

        offload = rows['-- Offloading efficiency']
        self.assertEqual(offload[CUDA], 100.0)
        self.assertEqual(offload[MPI], NOT_APPLICABLE)
        self.assertEqual(offload[OMP], NOT_APPLICABLE)

    def test_cpu_only_comparison_uses_parallel_efficiency_label(self):
        rows = self._rows([MPI, OMP])

        self.assertIn('Parallel efficiency', rows)
        self.assertNotIn('Host Parallel efficiency', rows)
        self.assertNotIn('-- Offloading efficiency', rows)

        device_rows = build_comparison_device_rows(
            [MPI, OMP], self.trace_mode, self.device_factors
        )
        self.assertEqual(device_rows, [])

    def test_device_rows_only_filled_for_gpu_traces(self):
        device_rows = dict(build_comparison_device_rows(
            [CUDA, MPI], self.trace_mode, self.device_factors
        ))

        device_pe = device_rows['DEVICE Parallel efficiency']
        self.assertEqual(device_pe[CUDA], 50.0)
        self.assertEqual(device_pe[MPI], NOT_APPLICABLE)


class Nsys2prvRowsTests(_ComparisonFixture):

    def test_nsys2prv_has_host_and_device_but_no_mpi_rows(self):
        self.trace_mode[NSYS] = "nsys2prv+CUDA"
        self.host_factors['host_parallel_eff'][NSYS] = 70.0
        self.host_factors['dev_offload_eff'][NSYS] = 70.0
        self.host_factors['host_other_eff'][NSYS] = 100.0
        for key in ('host_global_eff', 'host_comp_scale', 'host_ipc_scale',
                    'host_inst_scale', 'host_freq_scale'):
            self.host_factors[key][NSYS] = 70.0
        for values in self.device_factors.values():
            values[NSYS] = 40.0
        rows = dict(build_comparison_rows(
            [CUDA, NSYS], self.trace_mode, self.mod_factors,
            self.hybrid_factors, self.host_factors))
        self.assertEqual(rows['Host Parallel efficiency'][NSYS], 70.0)
        self.assertEqual(rows['-- Offloading efficiency'][NSYS], 70.0)
        for label, values in rows.items():
            if 'MPI' in label or 'Serial' in label or 'Transfer' in label:
                self.assertEqual(values[NSYS], NOT_APPLICABLE, label)
                self.assertEqual(values[CUDA], 100.0, label)
        for _label, values in build_comparison_device_rows(
                [CUDA, NSYS], self.trace_mode, self.device_factors):
            self.assertEqual(values, {CUDA: 50.0, NSYS: 40.0})
        # No trace with MPI: no MPI rows.
        self.trace_mode[CUDA] = "Detailed+CUDA"
        labels = [label for label, _values in build_comparison_rows(
            [CUDA, NSYS], self.trace_mode, self.mod_factors,
            self.hybrid_factors, self.host_factors)]
        self.assertEqual(labels, [
            'Host Global efficiency', 'Host Parallel efficiency',
            '-- Host Other Time efficiency', '-- Offloading efficiency',
            'Host Computation scalability',
            '-- IPC scalability', '-- Instruction scalability',
            '-- Frequency scalability'])


class ComparisonCellsTests(_ComparisonFixture):
    """Cells refer to the metric of each trace's own programming model."""

    def _cells(self, trace_list):
        return dict(build_comparison_cells(
            trace_list,
            self.trace_mode,
            self.mod_factors,
            self.hybrid_factors,
            self.host_factors,
        ))

    def test_cells_use_the_metric_of_each_model(self):
        cells = self._cells([CUDA, MPI, OMP])

        load_balance = cells['   -- MPI Load balance']
        self.assertEqual(load_balance[CUDA].metric_key, 'mpi_load_balance')
        self.assertEqual(load_balance[MPI].metric_key, 'load_balance')
        self.assertEqual(load_balance[OMP].metric_key, 'mpi_load_balance')

        top = cells['Host Parallel efficiency']
        self.assertEqual(top[CUDA].metric_key, 'host_parallel_eff')
        self.assertEqual(top[MPI].metric_key, 'parallel_eff')
        self.assertEqual(top[OMP].metric_key, 'hybrid_eff')
        self.assertEqual(top[OMP].runtime, 'OpenMP')

    def test_not_applicable_cells_are_none(self):
        cells = self._cells([CUDA, MPI, OMP])

        omp_pe = cells['-- OpenMP Parallel efficiency']
        self.assertIsNone(omp_pe[CUDA])
        self.assertIsNone(omp_pe[MPI])
        self.assertEqual(omp_pe[OMP].metric_key, 'omp_parallel_eff')
        self.assertEqual(omp_pe[OMP].runtime, 'OpenMP')

        device_cells = dict(build_comparison_device_cells(
            [CUDA, MPI], self.trace_mode, self.device_factors
        ))
        self.assertIsNone(device_cells['DEVICE Parallel efficiency'][MPI])
        self.assertEqual(
            device_cells['DEVICE Parallel efficiency'][CUDA].metric_key,
            'dev_parallel_eff',
        )


class TraceGroupsTests(unittest.TestCase):
    """Each programming model or tool is a group."""

    MODES = {"e4": "Detailed+MPI+CUDA", "n4": "nsys2prv+MPI+CUDA",
             "e8": "Detailed+MPI+CUDA", "n8": "nsys2prv+MPI+CUDA"}

    def test_groups_keep_the_order_of_the_traces(self):
        self.assertEqual(
            dict(trace_groups(list(self.MODES), self.MODES)),
            {"Extrae": ["e4", "e8"], "nsys2prv": ["n4", "n8"]})
        self.assertEqual(
            list(trace_groups([MPI, OMP], {MPI: "Detailed+MPI",
                                           OMP: "Detailed+MPI+OpenMP"})),
            ["MPI", "MPI+OpenMP"])
        self.assertEqual(
            dict(trace_groups(["e4", "e8"], self.MODES)), {"": ["e4", "e8"]})

    def test_merge_factors(self):
        self.assertEqual(
            merge_factors([{"pe": {"a": 1}}, {"pe": {"b": 2}, "lb": {"b": 3}}]),
            {"pe": {"a": 1, "b": 2}, "lb": {"b": 3}})

    def test_mpi_and_host_levels_of_traces_without_gpu(self):
        modes = {CUDA: "Detailed+MPI+CUDA", MPI: "Detailed+MPI",
                 OMP: "Detailed+MPI+OpenMP"}
        mod = _factors(("global_eff", "parallel_eff", "load_balance",
                        "comm_eff", "serial_eff", "transfer_eff"),
                       {CUDA: 1.0, MPI: 2.0, OMP: 3.0})
        hybrid = _factors(("hybrid_eff", "mpi_parallel_eff",
                           "omp_parallel_eff"),
                          {CUDA: 10.0, MPI: 'N/A', OMP: 30.0})
        host = _factors(("host_global_eff", "mpi_parallel_eff",
                         "dev_offload_eff"),
                        {CUDA: 100.0, MPI: 0.0, OMP: 0.0})
        device = _factors(("dev_parallel_eff",),
                          {CUDA: 50.0, MPI: 0.0, OMP: 0.0})
        traces = list(modes)
        fill_host_level(host, device, mod, hybrid, traces, modes)
        fill_mpi_level(hybrid, mod, traces, modes)
        self.assertEqual(hybrid["mpi_parallel_eff"],
                         {CUDA: 10.0, MPI: 2.0, OMP: 30.0})
        self.assertEqual(hybrid["omp_parallel_eff"],
                         {CUDA: 10.0, MPI: NOT_APPLICABLE, OMP: 30.0})
        self.assertEqual(host["host_global_eff"],
                         {CUDA: 100.0, MPI: 2.0, OMP: 3.0})
        self.assertEqual(host["mpi_parallel_eff"],
                         {CUDA: 100.0, MPI: 2.0, OMP: 30.0})
        self.assertEqual(host["dev_offload_eff"],
                         {CUDA: 100.0, MPI: NOT_APPLICABLE,
                          OMP: NOT_APPLICABLE})
        self.assertEqual(device["dev_parallel_eff"],
                         {CUDA: 50.0, MPI: NOT_APPLICABLE,
                          OMP: NOT_APPLICABLE})


class CommonReferenceTests(unittest.TestCase):
    """Strong scaling relative to the first trace, in every comparison."""

    MODES = {"mpi": "Detailed+MPI", "c1": "Detailed+MPI+CUDA",
             "n1": "nsys2prv+MPI+CUDA"}
    RAW = {
        "runtime": {"mpi": 100.0, "c1": 50.0, "n1": 40.0},
        "useful_tot": {"mpi": 800.0, "c1": 0.0, "n1": 0.0},
        "useful_not_0_tot": {"mpi": 800.0, "c1": 900.0, "n1": "Non-Avail"},
        "useful_host": {"mpi": "Non-Avail", "c1": 200.0, "n1": 160.0},
        "useful_device": {"mpi": "Non-Avail", "c1": 60.0, "n1": 30.0},
        "useful_ins": {"mpi": 1600.0, "c1": 200.0, "n1": "Non-Avail"},
        "useful_cyc": {"mpi": 1600.0, "c1": 400.0, "n1": "Non-Avail"},
        "count_devices": {"mpi": "Non-Avail", "c1": 4, "n1": 4},
        "count_host_threads": {"mpi": 0, "c1": 4, "n1": 4}}

    def _compute(self, traces, **options):
        args = argparse.Namespace(scaling="auto", debug=False, **options)
        units = {trace: 8 if trace == "mpi" else 4 for trace in traces}
        info = get_comparison_scaling_info(self.RAW, traces, units, args)
        mod = {key: {} for key in ("comp_scale", "inst_scale", "ipc_scale",
                                   "freq_scale", "global_eff")}
        mod["parallel_eff"] = {trace: 50.0 for trace in traces}
        host = {"host_" + key: {} for key in mod}
        host["host_parallel_eff"] = {trace: 50.0 for trace in traces}
        device = {"dev_parallel_eff": {trace: 10.0 for trace in traces},
                  "dev_comp_scale": {}, "dev_global_eff": {}}
        other = {"ipc": {"mpi": 1.0, "c1": 0.5, "n1": "Non-Avail"},
                 "speedup": {}, "efficiency": {}}
        set_common_reference(self.RAW, traces, self.MODES, units, info, mod,
                             host, device, other)
        return info, mod, host, device, other

    def test_tools_relative_to_the_first_trace(self):
        info, _mod, host, device, other = self._compute(["c1", "n1"])
        self.assertEqual((info.selected, info.selection_mode),
                         ("strong", "comparison"))
        self.assertEqual(host["host_comp_scale"], {"c1": 100.0, "n1": 125.0})
        self.assertEqual(host["host_global_eff"], {"c1": 50.0, "n1": 62.5})
        self.assertEqual(device["dev_comp_scale"], {"c1": 100.0, "n1": 200.0})
        self.assertEqual(device["dev_global_eff"], {"c1": 10.0, "n1": 20.0})
        self.assertEqual(host["host_ipc_scale"]["n1"], "Non-Avail")
        self.assertEqual(other["speedup"], {"c1": 1.0, "n1": 1.25})

    def test_device_relative_to_the_first_trace_with_gpu(self):
        _info, mod, host, device, _other = self._compute(["mpi", "c1", "n1"])
        self.assertEqual(mod["comp_scale"]["mpi"], 100.0)
        self.assertEqual(host["host_comp_scale"]["c1"], 400.0)
        self.assertEqual(device["dev_comp_scale"], {"c1": 100.0, "n1": 200.0})
        # The factors explain the Computation Scalability.
        self.assertAlmostEqual(
            host["host_ipc_scale"]["c1"] * host["host_inst_scale"]["c1"]
            * host["host_freq_scale"]["c1"] / 1e4,
            host["host_comp_scale"]["c1"])

    def test_weak_is_ignored_and_the_workload_is_used(self):
        args = argparse.Namespace(scaling="weak", debug=False)
        with redirect_stdout(io.StringIO()) as out:
            info = get_comparison_scaling_info(
                self.RAW, ["c1", "n1"], {"c1": 4, "n1": 4}, args)
        self.assertIn("--scaling weak ignored", out.getvalue())
        self.assertEqual(info.selected, "strong")
        info, _mod, host, _device, other = self._compute(
            ["c1", "n1"], workload_map={"c1": 1.0, "n1": 2.0},
            workload_option="--workload")
        self.assertEqual(info.selected, "workload")
        self.assertEqual(host["host_comp_scale"]["n1"], 250.0)
        self.assertEqual(other["speedup"]["n1"], 2.5)


class SingleReportTests(unittest.TestCase):
    """A comparison uses the report of any other analysis."""

    def setUp(self):
        import interactiveplots
        self.ip = interactiveplots
        context = dict(interactiveplots._SCALING_CONTEXT)
        self.addCleanup(interactiveplots._SCALING_CONTEXT.update, context)

    def test_labels_name_the_group(self):
        traces = [
            {"id": 1, "mode": "Detailed+MPI+CUDA", "tasks": 4, "devices": 4},
            {"id": 2, "mode": "nsys2prv+MPI+CUDA", "tasks": 4, "devices": 4},
            {"id": 3, "mode": "nsys2prv+MPI+CUDA", "tasks": 4, "devices": 4}]
        labels = self.ip._build_report_trace_labels(traces)
        self.assertTrue(labels[0].endswith(" GPU [Extrae]"), labels)
        self.assertIn("[T2]", labels[1])
        self.assertTrue(labels[1].endswith("[nsys2prv]"), labels)
        # One model: no group.
        self.assertNotIn("nsys2prv", " ".join(
            self.ip._build_report_trace_labels(traces[1:])))

    def test_lines_are_not_joined_between_groups(self):
        self.ip._SCALING_CONTEXT["groups"] = [
            ("Extrae", [0, 2], None), ("nsys2prv", [1, 3], None)]
        labels, values = self.ip._split_lines(
            ["a", "b", "c", "d"], [1, 2, 3, 4])
        self.assertEqual(values, [1, 3, None, 2, 4])
        self.assertEqual(labels, ["a", "c", "c", "b", "d"])
        self.ip._SCALING_CONTEXT["groups"] = [("", [0, 1, 2, 3], None)]
        self.assertEqual(self.ip._split_lines(["a", "b"], [1, 2]),
                         [["a", "b"], [1, 2]])

    def test_notice_names_the_reference(self):
        modes = TraceGroupsTests.MODES
        notice = self.ip._build_comparison_notice_html(list(modes), modes)
        self.assertIn("Reference: <code>e4</code>", notice)
        self.assertNotIn("<code>n4</code>", notice)
        self.assertEqual(self.ip._build_comparison_notice_html(
            ["e4", "e8"], modes), "")
        modes = {MPI: "Detailed+MPI", CUDA: "Detailed+MPI+CUDA"}
        notice = self.ip._build_comparison_notice_html([MPI, CUDA], modes)
        self.assertIn("Reference of the Device metrics: <code>{}</code>".format(
            CUDA), notice)

    def test_inner_level_with_two_runtimes(self):
        modes = {MPI: "Detailed+MPI", OMP: "Detailed+MPI+OpenMP",
                 CUDA: "Detailed+MPI+CUDA"}
        self.assertEqual(self.ip._inner_model_name(modes, [MPI, OMP, CUDA]),
                         "OpenMP/CUDA")

    def test_complementary_columns_only_with_gpu(self):
        modes = {MPI: "Detailed+MPI", CUDA: "Detailed+MPI+CUDA"}
        self.assertEqual(self.ip._gpu_columns([MPI, CUDA], ["A", "B"], modes),
                         ([CUDA], ["B"]))


if __name__ == "__main__":
    unittest.main()
