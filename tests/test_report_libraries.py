"""The plots of the interactive report work without internet: Plotly is
written in the HTML file. The libraries of the exports are written too when
the user saved them (get_export_libraries.py), and loaded from internet
otherwise."""

import contextlib
import hashlib
import io
import os
import re
import tempfile
import unittest
from unittest import mock

from plotly.offline import get_plotlyjs

import get_export_libraries as libraries
import interactiveplots as ip


class ReportLibrariesTests(unittest.TestCase):

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = os.path.join(folder.name, "export_libraries")
        self.code = b"window.JSZip = 1; '</script>';"
        self.library = ("zip.js", "https://example.org/zip.js",
                        hashlib.sha256(self.code).hexdigest(), "MIT")
        for target in (libraries, ip):
            patch = mock.patch.object(
                target, "EXPORT_LIBRARIES", (self.library,))
            patch.start()
            self.addCleanup(patch.stop)
        patch = mock.patch.object(libraries, "LIBRARIES_DIR", self.folder)
        patch.start()
        self.addCleanup(patch.stop)

    def _download(self, content):
        output = io.StringIO()
        with mock.patch.object(libraries, "urlopen",
                               side_effect=lambda *_a, **_k:
                               io.BytesIO(content)) as opened, \
                contextlib.redirect_stdout(output):
            complete = libraries.download_libraries()
        return complete, opened.call_count, output.getvalue()

    def _loaded(self):
        plotly = get_plotlyjs().replace("</script", "<\\/script")
        document = ip._build_interactive_report_document("<p>views</p>")
        self.assertEqual(document.count(plotly), 1)
        self.assertNotIn("{report_libraries}", document)
        page = document.replace(plotly, "")
        return page, re.findall(
            r"<(?:script|link|img)[^>]*(?:src|href)=.?http[^>]*>", page)

    def test_without_the_folder_only_the_exports_need_internet(self):
        _page, loaded = self._loaded()
        self.assertEqual(
            loaded, ['<script async src="https://example.org/zip.js">'])

    def test_saved_libraries_are_written_in_the_report(self):
        self.assertEqual(self._download(self.code)[:2], (True, 1))
        page, loaded = self._loaded()
        self.assertEqual(loaded, [])
        self.assertIn("window.JSZip = 1; '<\\/script>';", page)
        # A second run does not download them again.
        self.assertEqual(self._download(self.code)[:2], (True, 0))

    def test_copy_image_after_plotly_and_before_the_plots(self):
        # The copy of a plot wraps Plotly.newPlot: after the library, before
        # the plots; with the toolbar button and Ctrl+C.
        plotly = get_plotlyjs().replace("</script", "<\\/script")
        document = ip._build_interactive_report_document("<p>views</p>")
        copy = document.index("window.BasicAnalysisCopyPlot = copyPlot")
        self.assertLess(document.index(plotly), copy)
        self.assertLess(copy, document.index("<p>views</p>"))
        self.assertIn("modeBarButtonsToAdd", ip.PLOT_COPY_SCRIPT)
        self.assertIn('"keydown"', ip.PLOT_COPY_SCRIPT)
        self.assertIn("ClipboardItem", ip.PLOT_COPY_SCRIPT)

    def test_a_wrong_file_is_not_saved_nor_used(self):
        complete, _count, output = self._download(b"other")
        self.assertFalse(complete)
        self.assertIn("https://example.org/zip.js", output)
        self.assertFalse(os.path.exists(os.path.join(self.folder, "zip.js")))
        os.makedirs(self.folder, exist_ok=True)
        with open(os.path.join(self.folder, "zip.js"), "wb") as handle:
            handle.write(b"other")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            _page, loaded = self._loaded()
        self.assertIn("==Warning==", out.getvalue())
        self.assertEqual(len(loaded), 1)


if __name__ == "__main__":
    unittest.main()
