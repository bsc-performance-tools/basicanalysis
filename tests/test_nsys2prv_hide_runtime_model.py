"""nsys2prv traces: the report does not show the Runtime Model.

Decision 2026-12-02: for nsys2prv traces the Runtime Model (Application
Efficiency over the host threads and GPU streams taken as equal units, and
the Hybrid MPI+X levels) is left out of the report, because it conflicts
with the Heterogeneous Model (Host/Device). modelfactors.csv keeps the
values.
"""

import unittest

from interactiveplots import (
    _build_execution_overview_guidance_html,
    _build_printable_report_guidance_html,
    _report_execution_model,
)
from report.renderer.html import (
    build_analysis_catalogue,
    render_analysis_navigation,
)
# Module import, so that its test class is not collected again here.
from tests import test_analysis_catalogue as catalogue_tests


class ExecutionModelFlagTest(unittest.TestCase):

    def test_nsys2prv_hides_runtime_model(self):
        model = _report_execution_model(
            {"a.prv": "nsys2prv+CUDA", "b.prv": "nsys2prv+CUDA"},
            ["a.prv", "b.prv"],
            {"kind": "hybrid"},
        )
        self.assertFalse(model["show_runtime_model"])

    def test_extrae_mpi_cuda_keeps_runtime_model(self):
        model = _report_execution_model(
            {"a.prv": "Detailed+MPI+CUDA"},
            ["a.prv"],
            {"kind": "hybrid"},
        )
        self.assertTrue(model["show_runtime_model"])

    def test_one_nsys2prv_trace_hides_it_for_the_report(self):
        model = _report_execution_model(
            {"a.prv": "Detailed+MPI+CUDA", "b.prv": "nsys2prv+CUDA"},
            ["a.prv", "b.prv"],
            {"kind": "hybrid"},
        )
        self.assertFalse(model["show_runtime_model"])


class CatalogueWithoutRuntimeModelTest(unittest.TestCase):

    def _catalogue(self, include_runtime_model):
        overview, runtime, resource, scalability = (
            catalogue_tests.AnalysisCatalogueTests._build_sections(
                catalogue_tests.AnalysisCatalogueTests()._mpi_cuda_report_data(
                    trace_count=2)
            )
        )
        return build_analysis_catalogue(
            overview_section=overview,
            runtime_section=runtime,
            resource_section=resource,
            scalability_section=scalability,
            rendered_html={},
            include_runtime_model=include_runtime_model,
        )

    def test_runtime_model_and_drilldowns_left_out(self):
        catalogue = self._catalogue(include_runtime_model=False)
        self.assertEqual(
            [view.view_id for view in catalogue.views],
            [
                "overview",
                "execution-domains",
                "computation-scalability",
                "device-analysis",
                "host-analysis",
            ],
        )

    def test_default_keeps_runtime_model(self):
        catalogue = self._catalogue(include_runtime_model=True)
        self.assertTrue(catalogue.has_view("parallel-runtime-model"))
        self.assertTrue(catalogue.has_view("mpi-runtime"))

    def test_navigation_renders_without_runtime_model(self):
        html_text = render_analysis_navigation(
            self._catalogue(include_runtime_model=False))
        self.assertIn("Heterogeneous Model", html_text)
        self.assertNotIn('data-view-id="parallel-runtime-model"', html_text)


class GuidanceWithoutRuntimeModelTest(unittest.TestCase):

    def test_overview_guidance(self):
        text = _build_execution_overview_guidance_html(
            has_execution_domains=True, has_scaling=True,
            has_runtime_model=False)
        self.assertNotIn("Runtime Model", text)
        self.assertIn("Heterogeneous Model", text)

    def test_printable_guidance(self):
        text = _build_printable_report_guidance_html(
            has_execution_domains=True, has_scaling=False,
            has_runtime_model=False)
        self.assertNotIn("Runtime Model", text)
        self.assertIn("Then use <strong>Heterogeneous Model", text)

    def test_overview_only(self):
        text = _build_printable_report_guidance_html(
            has_runtime_model=False)
        self.assertIn("general performance characteristics.", text)
        self.assertNotIn("Then use", text)

    def test_default_keeps_runtime_model_text(self):
        text = _build_execution_overview_guidance_html()
        self.assertIn("Runtime Model", text)


if __name__ == "__main__":
    unittest.main()
