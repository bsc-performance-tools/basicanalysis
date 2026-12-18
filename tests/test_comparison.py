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
    clear_reference_metrics,
    comparison_title,
    get_comparison_scaling_info,
    get_programming_model,
    get_second_level_runtime,
    is_comparison_mode,
    is_gpu_model,
    print_comparison_info,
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

    def test_titles(self):
        self.assertEqual(get_programming_model("nsys2prv+CUDA"), "nsys2prv")
        self.assertEqual(comparison_title(
            [CUDA, NSYS], {CUDA: "Detailed+MPI+CUDA", NSYS: "nsys2prv+CUDA"}),
            "Extrae and nsys2prv Comparison")
        self.assertEqual(comparison_title(
            [CUDA, MPI], {CUDA: "Detailed+MPI+CUDA", MPI: "Detailed+MPI"}),
            "Programming Model Comparison")

    def test_scaling_info_disables_scaling_analysis(self):
        scaling_info = get_comparison_scaling_info()
        self.assertFalse(scaling_info.has_scaling_analysis)
        self.assertEqual(scaling_info.selected, "strong")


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
             "serial_eff", "transfer_eff"),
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
             "dev_offload_eff"),
            {CUDA: 100.0, MPI: 'Non-Avail', OMP: 'Non-Avail'},
        )
        self.device_factors = _factors(
            ("dev_parallel_eff", "dev_load_balance", "dev_comm_eff",
             "dev_orches_eff"),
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
        self.assertEqual(labels, ['Host Parallel efficiency',
                                  '-- Offloading efficiency'])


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


class ClearReferenceMetricsTests(unittest.TestCase):

    def test_reference_metrics_become_not_applicable(self):
        trace_list = [CUDA, MPI]
        mod_factors = _factors(
            ("global_eff", "comp_scale", "parallel_eff"),
            {CUDA: 90.0, MPI: 0.0},
        )
        other_metrics = _factors(
            ("efficiency", "speedup"),
            {CUDA: 1.0, MPI: 0.5},
        )

        clear_reference_metrics(trace_list, {
            'mod_factors': mod_factors,
            'other_metrics': other_metrics,
        })

        self.assertEqual(mod_factors['comp_scale'][MPI], 'N/A')
        self.assertEqual(mod_factors['global_eff'][CUDA], 'N/A')
        self.assertEqual(other_metrics['efficiency'][MPI], 'N/A')

        # Per-trace metrics and runtime Speedup are kept.
        self.assertEqual(mod_factors['parallel_eff'][CUDA], 90.0)
        self.assertEqual(other_metrics['speedup'][MPI], 0.5)



class PrintedComparisonTests(unittest.TestCase):
    """The printed tables are split so that no column is cut."""

    def _tables(self, count, printable):
        import comparisonreport as cr
        from types import SimpleNamespace

        traces = ["t{}.prv".format(i) for i in range(count)]
        labels = ["{} x 1 GPU [T{}]".format(i, i + 1) for i in range(count)]
        mode = {trace: "Detailed+MPI+CUDA" for trace in traces}
        cells = {
            trace: SimpleNamespace(metric_key="host_parallel_eff", value=50.0)
            for trace in traces
        }
        rows = [("Host Parallel efficiency", cells, False)]

        groups = (cr._print_trace_groups(traces, labels) if printable
                  else [(traces, labels)])
        return labels, [
            cr._build_comparison_table_html(
                rows, group, names, mode, printable=printable)
            for group, names in groups
        ]

    def test_up_to_eight_traces_in_one_table(self):
        _labels, tables = self._tables(8, True)
        self.assertEqual(len(tables), 1)

    def test_more_traces_are_split_and_none_is_lost(self):
        labels, tables = self._tables(18, True)
        self.assertEqual([t.count("pmc-column-model") for t in tables],
                         [8, 8, 2])
        for table in tables:
            self.assertEqual(table.count(">Metric</th>"), 1)
        for label in labels:
            self.assertEqual(
                sum(table.count(label + "<br>") for table in tables), 1)

    def test_model_report_is_loaded_when_its_tab_is_shown(self):
        # A report drawn in a hidden frame has overlapping legends and
        # titles: the frame gets it the first time its tab is shown.
        import comparisonreport as cr
        workspace = cr._build_workspace_html(
            "<p>comparison</p>",
            [{"model": "MPI+CUDA", "traces": ["a.prv"],
              "html": "<html><body>report</body></html>"}],
            title="Comparison")
        self.assertIn("data-srcdoc=", workspace)
        self.assertNotIn(" srcdoc=", workspace)
        self.assertIn("frame.srcdoc = frame.getAttribute(\"data-srcdoc\")",
                      cr.COMPARISON_SCRIPT)

    def test_device_table_first_then_host(self):
        # As in the report of one set of traces: Device table, Host table.
        import comparisonreport as cr
        rows = [("Host PE", {}, False), ("-- Offloading", {}, False),
                ("DEVICE PE", {}, True), ("-- Device LB", {}, True)]
        parts = cr._comparison_table_parts(rows)
        self.assertEqual([label for label, _c, _d in parts[0][1]],
                         ["DEVICE PE", "-- Device LB"])
        self.assertIn("Heterogeneous Model: Device", parts[0][0])
        self.assertIn("Heterogeneous Model: Host", parts[1][0])
        self.assertEqual([label for label, _c, _d in parts[1][1]],
                         ["Host PE", "-- Offloading"])
        # Without GPUs: one table, no heading.
        self.assertEqual(cr._comparison_table_parts(rows[:2]),
                         [("", rows[:2])])

    def test_comparison_prints_in_landscape(self):
        import comparisonreport as cr
        self.assertIn("size: A4 landscape", cr.COMPARISON_STYLE)


if __name__ == "__main__":
    unittest.main()
