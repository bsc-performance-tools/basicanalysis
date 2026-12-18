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
        self.assertEqual(document.count("window.BasicAnalysisCsv = {"), 1)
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


class AssessmentSlidesTests(unittest.TestCase):
    """Assessment slides: the browser fills the layouts of the template
    embedded in the report (checked in a browser on the ring, LULESH,
    CloverLeaf and BTIO reports, and with the PowerPoint validator)."""

    def test_document_embeds_script_and_pop_template(self):
        document = ip._build_interactive_report_document("<p>views</p>")
        self.assertEqual(
            document.count("window.BasicAnalysisAssessmentPptx = {deckBlob:"), 1)
        self.assertIn('id="ba-pptx-template" data-name="pop3.pptx"',
                      document)
        self.assertNotIn("{report_pptx_script}", document)
        self.assertNotIn("pptxgen", document)

    def test_template_is_the_pop_pptx(self):
        import base64
        import io
        import zipfile
        script = ip._assessment_pptx_script()
        start = script.index(">") + 1
        data = base64.b64decode(script[start:script.index("</script>")])
        names = zipfile.ZipFile(io.BytesIO(data)).namelist()
        self.assertIn("ppt/presentation.xml", names)
        with open(ip.ASSESSMENT_TEMPLATE_PPTX, "rb") as handle:
            self.assertEqual(data, handle.read())

    def test_missing_template_leaves_the_export_out(self):
        self.assertEqual(
            ip._assessment_pptx_script("/nonexistent/template.pptx"), "")

    def test_script_cannot_close_its_script_element(self):
        script = ip._assessment_pptx_script()
        body = script[script.index("<script>\n") + 9:]
        self.assertEqual(body.count("</script"), 1)

    def test_script_uses_template_layouts(self):
        with open(ip._ASSESSMENT_PPTX_JS) as handle:
            js = handle.read()
        for layout in ("Title Only", "Title and Content", "Section Header"):
            self.assertIn('"' + layout + '"', js)
        # Kept template slides and the guidance box removed.
        self.assertIn("We need your help", js)
        self.assertIn("Why is important", js)
        self.assertIn("BasicAnalysisEfficiencyCardPng", js)
        self.assertIn("createFolders: false", js)

    def test_slides_of_the_complementary_metrics(self):
        with open(ip._ASSESSMENT_PPTX_JS) as handle:
            js = handle.read()
        # Each section with a factor has its slides, when it is not green.
        for name, spec in ip.COMPLEMENTARY_SECTIONS.items():
            if spec.get("factor"):
                self.assertIn('["{}", "{}"]'.format(name, spec["factor"]), js)
        self.assertIn("notGreen", js)
        self.assertIn("[data-slide-figure]", js)

    def test_slide_figure_marks_only_plots(self):
        self.assertEqual(ip._slide_figure("computation", ""), "")
        self.assertEqual(ip._slide_figure("computation", "<p>a</p>"),
                         "<p>a</p>")
        plot = "<p>a</p><div class='plotly-graph-div'></div>"
        self.assertEqual(
            ip._slide_figure("computation", plot),
            "<div data-slide-figure='computation'>" + plot + "</div>")

    def test_menu_has_assessment_slides_option(self):
        html_text = ExportMenuCsvTests()._navigation()
        self.assertIn("data-guided-export-pptx", html_text)
        self.assertIn("Assessment slides (PowerPoint)", html_text)
        self.assertIn("BasicAnalysisAssessmentPptx", html_text)
        self.assertIn("window.BasicAnalysisEfficiencyCardPng", html_text)


class TableImageColumnsNoteTests(unittest.TestCase):
    """The exported table images have no "Columns:" footer: the text goes
    in the PNG metadata and in the slide notes and alt text (checked in a
    browser on the ring report: PNG, ZIP and slides)."""

    def test_png_export_has_no_footer_and_writes_metadata(self):
        nav = ExportMenuCsvTests()._navigation()
        self.assertNotIn("appendExportFooter", nav)
        self.assertNotIn("export-table-footer", nav)
        self.assertIn("setExportColumnsNote", nav)
        self.assertIn("exportColumnsNote", nav)
        # iTXt chunks with Title and Description.
        self.assertIn('"iTXt"', nav)
        self.assertIn("Description: exportCard.dataset.exportColumnsNote", nav)
        self.assertIn("window.BasicAnalysisEfficiencyCardColumns", nav)

    def test_footer_style_removed(self):
        document = ip._build_interactive_report_document("<p>views</p>")
        self.assertNotIn(".export-table-footer", document)

    def test_slides_put_columns_in_notes_and_alt_text(self):
        with open(ip._ASSESSMENT_PPTX_JS) as handle:
            js = handle.read()
        self.assertIn("BasicAnalysisEfficiencyCardColumns", js)
        self.assertIn("notesSlide", js)
        self.assertIn("descrs:", js)


if __name__ == "__main__":
    unittest.main()
