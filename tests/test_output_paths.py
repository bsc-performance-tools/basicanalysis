"""Output folders and --scratch (outputpaths.py)."""

import os
import tempfile
import unittest

import outputpaths
from utils import build_argument_parser


class OutputFolderTests(unittest.TestCase):

    def test_paths_create_the_folders(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(outputpaths.data_path('modelfactors.csv', tmp),
                             os.path.join(tmp, 'data-csv', 'modelfactors.csv'))
            self.assertEqual(outputpaths.plot_path('speedup_matplot.png', tmp),
                             os.path.join(tmp, 'plots-images', 'speedup_matplot.png'))
            self.assertEqual(outputpaths.gnuplot_path('modelfactors.gp', tmp),
                             os.path.join(tmp, 'gnuplot-files', 'modelfactors.gp'))
            for folder in ('data-csv', 'plots-images', 'gnuplot-files'):
                self.assertTrue(os.path.isdir(os.path.join(tmp, folder)))

    def test_paths_default_to_the_working_folder(self):
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                self.assertEqual(
                    outputpaths.data_path('rawdata.csv'),
                    os.path.join(os.getcwd(), 'data-csv', 'rawdata.csv'))
            finally:
                os.chdir(cwd)

    def test_gnuplot_script_reads_data_csv(self):
        """A script run inside gnuplot-files/ reads ../data-csv/ and writes
        its image to ../plots-images/."""
        lines = ['set output "./efficiency_table-global.png"\n',
                 "plot 'efficiency_table_global.csv' \\\n",
                 "  'efficiency_table_global.csv' using 1:2\n",
                 'set title "unchanged"\n']
        self.assertEqual(outputpaths.gnuplot_relative(lines), [
            'set output "../plots-images/efficiency_table-global.png"\n',
            "plot '../data-csv/efficiency_table_global.csv' \\\n",
            "  '../data-csv/efficiency_table_global.csv' using 1:2\n",
            'set title "unchanged"\n'])


class ScratchTests(unittest.TestCase):

    FILES = ('app_8P.dim', 'app_8P.sim.prv', 'app_8P.sim.pcf',
             'app_8P.sim.row', 'app_8P.dimemas_ideal.cfg',
             'app.timings.stats.csv', 'app_8P.sim.timings.stats.csv')

    def _scratch(self, tmp):
        trace_dir = os.path.join(tmp, 'scratch_out_basicanalysis', 'app')
        os.makedirs(os.path.join(trace_dir, 'cfgs-comm-kernels'))
        for name in self.FILES:
            open(os.path.join(trace_dir, name), 'w').close()
        return trace_dir

    def test_all_keeps_everything(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace_dir = self._scratch(tmp)
            outputpaths.clean_scratch(trace_dir, 'all')
            self.assertEqual(len(os.listdir(trace_dir)), len(self.FILES) + 1)

    def test_stats_removes_only_the_simulation(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace_dir = self._scratch(tmp)
            outputpaths.clean_scratch(trace_dir, 'stats')
            self.assertEqual(sorted(os.listdir(trace_dir)), [
                'app.timings.stats.csv', 'app_8P.dimemas_ideal.cfg',
                'app_8P.sim.timings.stats.csv', 'cfgs-comm-kernels'])

    def test_none_removes_the_trace_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace_dir = self._scratch(tmp)
            other = os.path.join(tmp, 'scratch_out_basicanalysis', 'other')
            os.makedirs(other)
            outputpaths.clean_scratch(trace_dir, 'none')
            self.assertFalse(os.path.exists(trace_dir))
            # Another trace still uses the scratch folder.
            self.assertTrue(os.path.isdir(other))
            outputpaths.clean_scratch(other, 'none')
            self.assertFalse(os.path.exists(
                os.path.join(tmp, 'scratch_out_basicanalysis')))

    def test_option_default_is_all(self):
        parser = build_argument_parser()
        self.assertEqual(parser.parse_args(['a.prv']).scratch, 'all')
        self.assertEqual(
            parser.parse_args(['--scratch', 'stats', 'a.prv']).scratch, 'stats')


if __name__ == '__main__':
    unittest.main()
