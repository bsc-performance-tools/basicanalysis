"""The plots of the interactive report work without internet: Plotly is
written in the HTML file. Only the libraries of the exports are loaded."""

import re
import unittest

from plotly.offline import get_plotlyjs

import interactiveplots as ip


class ReportLibrariesTests(unittest.TestCase):

    def setUp(self):
        self.document = ip._build_interactive_report_document("<p>views</p>")

    def test_plotly_of_the_python_package_is_in_the_report(self):
        code = get_plotlyjs().replace("</script", "<\\/script")
        self.assertEqual(self.document.count(code), 1)
        self.assertNotIn("{report_libraries}", self.document)

    def test_only_the_export_libraries_are_loaded_in_the_background(self):
        page = self.document.replace(
            get_plotlyjs().replace("</script", "<\\/script"), "")
        loaded = re.findall(
            r"<(?:script|link|img)[^>]*(?:src|href)=.?http[^>]*>", page)
        self.assertEqual(loaded, [
            '<script async src="{}">'.format(address)
            for address in ip.EXPORT_LIBRARIES])


if __name__ == "__main__":
    unittest.main()
