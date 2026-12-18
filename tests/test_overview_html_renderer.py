import unittest

from report.model import ExecutionMappingInfo, ReportSection, TraceInfo
from report.renderer.html import (
    render_execution_mapping,
    render_trace_configuration,
)
from report.sections.overview import OverviewExecutionMapping


class TestOverviewHtmlRenderer(unittest.TestCase):

    def test_render_mpi_trace_configuration(self):
        section = ReportSection(
            section_id="trace-configuration",
            title="Trace configuration",
            section_type="overview-traces",
            payload=(
                TraceInfo(
                    trace_id=1,
                    name="case.prv",
                    path="/tmp/case.prv",
                    mode="Detailed+MPI",
                    processes=16,
                    tasks=16,
                    threads=1,
                    devices=0,
                    gpu_streams=0,
                    gpu_streams_per_rank=0,
                ),
            ),
        )

        rendered = render_trace_configuration(section)

        self.assertIn(
            "<table class='metric-table'>",
            rendered,
        )
        self.assertIn("<th>MPI ranks</th>", rendered)
        self.assertIn("<strong>T1</strong>", rendered)
        self.assertIn("<code>case.prv</code>", rendered)
        # One trace mode for all the traces: shown once, not as a column.
        self.assertIn(
            "<b>Trace mode:</b> <span>Detailed</span>", rendered)
        self.assertNotIn("<th>Trace mode</th>", rendered)
        self.assertIn("<td>MPI</td>", rendered)
        self.assertIn("<td>16</td>", rendered)

    def test_render_mpi_openmp_trace_configuration(self):
        section = ReportSection(
            section_id="trace-configuration",
            title="Trace configuration",
            section_type="overview-traces",
            payload=(
                TraceInfo(
                    trace_id=2,
                    name="hybrid.prv",
                    path="/tmp/hybrid.prv",
                    mode="Detailed+MPI+OpenMP",
                    processes=32,
                    tasks=8,
                    threads=4,
                    devices=0,
                    gpu_streams=0,
                    gpu_streams_per_rank=0,
                ),
            ),
        )

        rendered = render_trace_configuration(section)

        # Parallel units (MPI ranks x threads/rank) are not shown: they
        # follow from the other columns.
        self.assertNotIn("Parallel units", rendered)
        self.assertNotIn("<td>32</td>", rendered)
        self.assertIn("<th>MPI ranks</th>", rendered)
        self.assertIn("<th>Threads/rank</th>", rendered)
        self.assertIn("<td>MPI + OpenMP</td>", rendered)
        self.assertIn("<td>8</td>", rendered)
        self.assertIn("<td>4</td>", rendered)

    def _nsys2prv_section(self, gpu_streams_per_rank, gpu_streams=9):
        return ReportSection(
            section_id="trace-configuration",
            title="Trace configuration",
            section_type="overview-traces",
            payload=(
                TraceInfo(
                    trace_id=1,
                    name="ring.prv",
                    path="/tmp/ring.prv",
                    mode="nsys2prv+CUDA",
                    processes=2,
                    tasks=2,
                    threads=1,
                    devices=2,
                    gpu_streams=gpu_streams,
                    gpu_streams_per_rank=gpu_streams_per_rank,
                ),
            ),
        )

    def test_streams_per_process_non_uniform_shows_the_mean(self):
        rendered = render_trace_configuration(self._nsys2prv_section(-1))

        self.assertIn("<th>Streams/process</th>", rendered)
        self.assertIn("<td>4.5 (mean)</td>", rendered)
        # GPU streams = Streams/process x processes: not repeated.
        self.assertNotIn("GPU streams", rendered)
        self.assertIn("<th>Devices</th>", rendered)
        self.assertNotIn("Non-uniform", rendered)
        self.assertNotIn("Parallel units", rendered)

    def test_streams_per_process_uniform_is_unchanged(self):
        rendered = render_trace_configuration(
            self._nsys2prv_section(4, gpu_streams=8))

        self.assertIn("<td>4</td>", rendered)
        self.assertNotIn("(mean)", rendered)

    def test_mean_streams_text(self):
        from report.renderer.html.overview import (
            mean_streams_per_process_text)

        self.assertEqual(mean_streams_per_process_text(8, 2), "4 (mean)")
        self.assertEqual(mean_streams_per_process_text(10, 3), "3.33 (mean)")
        self.assertEqual(mean_streams_per_process_text(None, 3),
                         "Non-uniform")
        self.assertEqual(mean_streams_per_process_text(8, 0), "Non-uniform")

    def _mapping(self, trace, **values):
        section = ReportSection(
            section_id="execution-mapping",
            title="Execution mapping",
            section_type="overview-mapping",
            payload=(
                OverviewExecutionMapping(
                    trace_id=trace.payload[0].trace_id,
                    mapping=ExecutionMappingInfo(**values),
                ),
            ),
        )
        return render_execution_mapping(section, trace.payload)

    def test_mapping_non_uniform_values_show_the_mean(self):
        # 9 streams on 2 GPUs of 2 nodes.
        rendered = self._mapping(
            self._nsys2prv_section(-1),
            nodes=2, gpus_per_node=1, gpu_streams_per_node=-1,
            streams_per_gpu=-1,
        )

        self.assertIn("<td>4.5 (mean)</td>", rendered)
        self.assertNotIn("Non-uniform", rendered)
        self.assertNotIn("GPU streams/node", rendered)
        self.assertIn("<th>Streams/GPU</th>", rendered)
        self.assertIn("<th>GPUs/node</th>", rendered)

    def test_mapping_mpi_openmp_means(self):
        trace = ReportSection(
            section_id="trace-configuration",
            title="Trace configuration",
            section_type="overview-traces",
            payload=(
                TraceInfo(
                    trace_id=1, name="h.prv", path="/tmp/h.prv",
                    mode="Detailed+MPI+OpenMP", processes=10, tasks=3,
                    threads=4,
                ),
            ),
        )
        rendered = self._mapping(
            trace, nodes=2, mpi_ranks_per_node=-1, threads_per_rank=-1,
            threads_per_node=-1,
        )

        self.assertIn("<td>1.5 (mean)</td>", rendered)   # 3 ranks / 2 nodes
        self.assertIn("<td>3.33 (mean)</td>", rendered)  # 10 threads / 3
        self.assertIn("<td>5 (mean)</td>", rendered)     # 10 threads / 2

    def test_mapping_uniform_values_unchanged(self):
        rendered = self._mapping(
            self._nsys2prv_section(4, gpu_streams=8),
            nodes=1, gpus_per_node=2, gpu_streams_per_node=8,
            streams_per_gpu=4,
        )

        self.assertNotIn("(mean)", rendered)
        self.assertIn("<td>4</td>", rendered)

    def _hybrid_section(self, threads_uniform):
        return ReportSection(
            section_id="trace-configuration",
            title="Trace configuration",
            section_type="overview-traces",
            payload=(
                TraceInfo(
                    trace_id=1, name="h.prv", path="/tmp/h.prv",
                    mode="Detailed+MPI+OpenMP", processes=10, tasks=4,
                    threads=4, threads_uniform=threads_uniform,
                ),
            ),
        )

    def test_threads_per_rank_non_uniform_shows_the_mean(self):
        # Ranks with 4, 2, 2 and 2 threads: 10 threads / 4 ranks.
        rendered = render_trace_configuration(self._hybrid_section(False))

        self.assertIn("<th>Threads/rank</th>", rendered)
        self.assertIn("<td>2.5 (mean)</td>", rendered)
        self.assertNotIn("<td>4</td>", rendered.split("<td>4</td>", 1)[1])

    def test_threads_per_rank_uniform_unchanged(self):
        rendered = render_trace_configuration(self._hybrid_section(True))

        self.assertNotIn("(mean)", rendered)

    def test_threads_uniformity_from_trace_header(self):
        import os
        import tempfile
        from tracemetadata import threads_per_task_uniform

        def header(tasks):
            handle = tempfile.NamedTemporaryFile(
                "w", suffix=".prv", delete=False)
            handle.write(
                "#Paraver (20/10/2026 at 10:00):100000_ns:1(8):1:{}({}),0\n"
                .format(len(tasks), ",".join(
                    "{}:1".format(n) for n in tasks)))
            handle.close()
            self.addCleanup(os.unlink, handle.name)
            return handle.name

        self.assertTrue(threads_per_task_uniform(header([2, 2, 2])))
        self.assertFalse(threads_per_task_uniform(header([4, 2, 2])))
        self.assertTrue(threads_per_task_uniform("/nonexistent.prv"))

    def test_render_empty_trace_configuration(self):
        section = ReportSection(
            section_id="trace-configuration",
            title="Trace configuration",
            section_type="overview-traces",
            payload=(),
        )

        rendered = render_trace_configuration(section)

        self.assertEqual(
            rendered,
            "<p>No trace configuration information available.</p>",
        )

    def test_reject_wrong_section(self):
        section = ReportSection(
            section_id="general-metrics",
            title="General metrics",
            section_type="overview-metrics",
            payload=(),
        )

        with self.assertRaises(ValueError):
            render_trace_configuration(section)


if __name__ == "__main__":
    unittest.main()