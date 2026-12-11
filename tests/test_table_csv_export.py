"""CSV export of the report tables (meeting 2026-12-11).

Every table of the report views gets a CSV button, and the Export menu
saves all of them in one ZIP. The CSV is built in the browser from the
tables of the page (window.BasicAnalysisCsv), so these tests check that
the script, the menu option and the exclusions are in the HTML; the
contents were checked in a browser on the ring traces.
"""

import unittest

import interactiveplots as ip
from report.renderer.html import (
    build_analysis_catalogue,
    render_analysis_navigation,
)
# Module import, so that its test class is not collected again here.
from tests import test_analysis_catalogue as catalogue_tests


class TableCsvScriptTests(unittest.TestCase):

    def test_document_includes_script_once(self):
        document = ip._build_interactive_report_document("<p>views</p>")
        self.assertEqual(document.count("window.BasicAnalysisCsv"), 1)
        self.assertNotIn("{table_csv_script}", document)

    def test_script_skips_printable_report_and_metric_details(self):
        script = ip._TABLE_CSV_SCRIPT
        self.assertIn("[data-basicanalysis-printable-report]", script)
        self.assertIn("#metric-details-modal", script)
        self.assertIn("data-no-csv", script)

    def test_script_uses_full_precision_values(self):
        # Efficiency cells carry data-value with 10 decimals; the CSV
        # keeps 6, as the CSV files of the output folder.
        self.assertIn("[data-value]", ip._TABLE_CSV_SCRIPT)
        self.assertIn("1e6", ip._TABLE_CSV_SCRIPT)

    def test_button_left_out_of_png_and_print(self):
        script = ip._TABLE_CSV_SCRIPT
        self.assertIn("data-html2canvas-ignore", script)
        self.assertIn("@media print", script)

    def test_paraver_command_table_has_no_csv(self):
        table = ip._build_resources_table_html({
            "resources": [{
                "prv": "a.prv",
                "overview_cfg": "cfgs/useful_duration.cfg",
            }],
        })
        self.assertIn("data-no-csv", table)


class ExportMenuCsvTests(unittest.TestCase):

    def _navigation(self):
        overview, runtime, resource, scalability = (
            catalogue_tests.AnalysisCatalogueTests._build_sections(
                catalogue_tests.AnalysisCatalogueTests()._mpi_cuda_report_data(
                    trace_count=2)
            )
        )
        return render_analysis_navigation(build_analysis_catalogue(
            overview_section=overview,
            runtime_section=runtime,
            resource_section=resource,
            scalability_section=scalability,
            rendered_html={},
        ))

    def test_menu_has_all_tables_csv_option(self):
        html_text = self._navigation()
        self.assertIn("data-guided-export-all-csv", html_text)
        self.assertIn("All tables (CSV, ZIP)", html_text)
        self.assertIn("exportAllTablesAsCsvZip", html_text)
        self.assertIn("basicanalysis-tables-csv.zip", html_text)


if __name__ == "__main__":
    unittest.main()
