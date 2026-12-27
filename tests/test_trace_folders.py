"""Outputs of each trace in its own folder, and the trace folder only read:
folder names, safe removal, and the Dimemas files in the scratch folder."""

import contextlib
import gzip
import hashlib
import io
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import outputpaths
import rawdata
import utils


def _snapshot(folder):
    """{relative path: sha1} of every file under folder."""
    files = {}
    for root, _dirs, names in os.walk(folder):
        for name in names:
            path = os.path.join(root, name)
            with open(path, 'rb') as handle:
                files[os.path.relpath(path, folder)] = hashlib.sha1(
                    handle.read()).hexdigest()
    return files


class FolderNameTests(unittest.TestCase):

    def test_unique_names_are_kept(self):
        self.assertEqual(
            outputpaths.trace_folder_names(['r/a.prv', 'r/b.prv.gz']),
            {'r/a.prv': 'a', 'r/b.prv.gz': 'b'})

    def test_same_name_in_two_folders(self):
        names = outputpaths.trace_folder_names(['run1/app.prv', 'run2/app.prv'])
        self.assertNotEqual(names['run1/app.prv'], names['run2/app.prv'])
        for name in names.values():
            self.assertRegex(name, r'^app-[0-9a-f]{6}$')

    def test_prv_and_prv_gz_with_the_same_name(self):
        names = outputpaths.trace_folder_names(['r/app.prv', 'r/app.prv.gz'])
        self.assertNotEqual(names['r/app.prv'], names['r/app.prv.gz'])

    def test_names_do_not_depend_on_the_order(self):
        """Every task of a batch job gives the same name to a trace."""
        traces = ['run1/app.prv', 'run2/app.prv', 'other.prv']
        self.assertEqual(outputpaths.trace_folder_names(traces),
                         outputpaths.trace_folder_names(traces[::-1]))

    def test_same_trace_twice_is_not_a_repeated_name(self):
        self.assertEqual(
            outputpaths.trace_folder_names(['r/app.prv', 'r/../r/app.prv']),
            {'r/app.prv': 'app', 'r/../r/app.prv': 'app'})

    def test_trace_folder_uses_the_names_of_the_run(self):
        args = SimpleNamespace(trace_folders={'run1/app.prv': 'app-123456'})
        self.assertEqual(outputpaths.trace_folder('run1/app.prv', args),
                         'app-123456')
        self.assertEqual(outputpaths.trace_folder('x/b.prv', args), 'b')
        self.assertEqual(outputpaths.trace_folder('x/b.prv'), 'b')

    def test_result_files_of_traces_with_the_same_name(self):
        traces = ['run1/app.prv', 'run2/app.prv']
        args = SimpleNamespace(
            trace_folders=outputpaths.trace_folder_names(traces))
        paths = {rawdata.get_trace_result_path('out', t, args) for t in traces}
        self.assertEqual(len(paths), 2)
        self.assertEqual(rawdata.get_trace_result_path('out', 'r/b.prv'),
                         os.path.join('out', 'b.rawdata.json'))


class SafeRemovalTests(unittest.TestCase):

    def test_file_outside_the_scratch_folder_is_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = os.path.join(tmp, 'app.prv')
            scratch = os.path.join(tmp, 'scratch_out_basicanalysis', 'app')
            os.makedirs(scratch)
            open(trace, 'w').close()
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertFalse(outputpaths.remove_scratch_file(trace, scratch))
            self.assertTrue(os.path.exists(trace))
            self.assertIn('Not removed', output.getvalue())
            # Through a relative path or a link to the trace folder.
            link = os.path.join(scratch, 'link')
            os.symlink(tmp, link)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertFalse(outputpaths.remove_scratch_file(
                    os.path.join(link, 'app.prv'), scratch))
                self.assertFalse(outputpaths.remove_scratch_file(
                    os.path.join(scratch, '..', '..', 'app.prv'), scratch))
            self.assertTrue(os.path.exists(trace))

    def test_file_inside_the_scratch_folder_is_removed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'app_8P.pcf')
            open(path, 'w').close()
            self.assertTrue(outputpaths.remove_scratch_file(path, tmp))
            self.assertFalse(os.path.exists(path))
            self.assertFalse(outputpaths.remove_scratch_file(path, tmp))

    def test_move_to_its_own_folder_keeps_the_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'app_8P.timings.stats.csv')
            with open(path, 'w') as handle:
                handle.write('data')
            utils.move_files(path, tmp, SimpleNamespace(debug=False))
            with open(path) as handle:
                self.assertEqual(handle.read(), 'data')


class IdealTraceInScratchTests(unittest.TestCase):
    """prv2dim and Dimemas write in the scratch folder; the trace folder is
    not changed (mocked tools: they create their output files)."""

    def _run(self, trace, scratch):
        args = SimpleNamespace(debug=False, simulation_cuda=False,
                               simulation_openmp=False, ideal_omp=False)
        commands = []

        def run(command, _args):
            commands.append(command)
            if command[0] == 'prv2dim':
                self.assertTrue(os.path.exists(command[1]))
                # prv2dim reads the .pcf next to the .prv.
                self.assertTrue(os.path.exists(command[1][:-4] + '.pcf'))
                open(command[2], 'w').close()
            else:
                sim = command[command.index('-p') + 1]
                for extension in ('.prv', '.pcf', '.row'):
                    open(sim[:-4] + extension, 'w').close()
            return 0

        with mock.patch.object(rawdata, 'run_command', run), \
                mock.patch.object(rawdata, 'mark_first_bursts',
                                  return_value=None), \
                contextlib.redirect_stdout(io.StringIO()):
            sim = rawdata.create_ideal_trace(
                trace, 8, 4, 'Detailed+MPI', '8', '1', args, out_dir=scratch)
        return sim, commands

    def _trace_folder(self, tmp, gz=False, with_prv=False):
        folder = os.path.join(tmp, 'traces')
        os.makedirs(folder)
        text = b'#Paraver (01/01/2026 at 00:00):1000_ns:1(8):1:8(1:1)\n'
        if gz:
            with gzip.open(os.path.join(folder, 'app.prv.gz'), 'wb') as handle:
                handle.write(text)
        if with_prv or not gz:
            with open(os.path.join(folder, 'app.prv'), 'wb') as handle:
                handle.write(b'the original trace\n')
        for extension in ('.pcf', '.row'):
            with open(os.path.join(folder, 'app' + extension), 'w') as handle:
                handle.write('original ' + extension)
        return folder

    def test_prv_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = self._trace_folder(tmp)
            before = _snapshot(folder)
            scratch = os.path.join(tmp, 'scratch_out_basicanalysis', 'app')
            os.makedirs(scratch)
            sim, commands = self._run(os.path.join(folder, 'app.prv'), scratch)
            self.assertEqual(_snapshot(folder), before)
            self.assertEqual(sim, os.path.join(scratch, 'app_8P.sim.prv'))
            self.assertEqual(commands[0][1], os.path.join(folder, 'app.prv'))
            self.assertEqual(sorted(os.listdir(scratch)), [
                'app_8P.dim', 'app_8P.dimemas_ideal.cfg', 'app_8P.sim.pcf',
                'app_8P.sim.prv', 'app_8P.sim.row'])

    def test_prv_gz_trace_with_a_prv_of_the_same_name(self):
        """The .prv next to the .prv.gz is neither written nor removed."""
        with tempfile.TemporaryDirectory() as tmp:
            folder = self._trace_folder(tmp, gz=True, with_prv=True)
            before = _snapshot(folder)
            scratch = os.path.join(tmp, 'scratch_out_basicanalysis', 'app')
            os.makedirs(scratch)
            sim, commands = self._run(os.path.join(folder, 'app.prv.gz'),
                                      scratch)
            self.assertEqual(_snapshot(folder), before)
            self.assertEqual(commands[0][1], os.path.join(scratch, 'app.prv'))
            with open(os.path.join(scratch, 'app.pcf')) as handle:
                self.assertEqual(handle.read(), 'original .pcf')
            rawdata.remove_unzipped_trace(os.path.join(folder, 'app'), scratch)
            self.assertEqual(_snapshot(folder), before)
            for name in ('app.prv', 'app.pcf', 'app.row'):
                self.assertFalse(os.path.exists(os.path.join(scratch, name)))
            self.assertTrue(os.path.exists(sim))

    def test_without_scratch_folder_never_writes_over_the_prv(self):
        """Without out_dir (old callers), a .prv.gz is decompressed to
        <name>.unzipped.prv, not over a .prv of the trace folder."""
        with tempfile.TemporaryDirectory() as tmp:
            folder = self._trace_folder(tmp, gz=True, with_prv=True)
            with open(os.path.join(folder, 'app.prv'), 'rb') as handle:
                original = handle.read()
            _sim, commands = self._run(os.path.join(folder, 'app.prv.gz'), None)
            self.assertEqual(commands[0][1],
                             os.path.join(folder, 'app.unzipped.prv'))
            with open(os.path.join(folder, 'app.prv'), 'rb') as handle:
                self.assertEqual(handle.read(), original)


if __name__ == '__main__':
    unittest.main()
