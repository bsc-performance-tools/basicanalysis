"""Machine of the ideal simulation of MPI+CUDA traces (Dimemas)."""

import contextlib
import io
import os
import re
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import rawdata


class IdealMachineTests(unittest.TestCase):

    def simulate(self, tasks, threads, simulation_cuda=False):
        """The configuration of Dimemas and the text printed."""
        args = SimpleNamespace(debug=False, simulation_cuda=simulation_cuda,
                               simulation_openmp=False, ideal_omp=False)
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as folder:
            trace = os.path.join(folder, "t.prv")

            def run(command, _args):
                if command[0] == "prv2dim":
                    open(command[2], "w").close()
                return 0

            with mock.patch.object(rawdata, "run_command", run), \
                    mock.patch.object(rawdata, "mark_first_bursts",
                                      return_value=None), \
                    mock.patch.object(rawdata, "get_tasks_threads",
                                      return_value=(tasks, threads)), \
                    contextlib.redirect_stdout(output):
                rawdata.create_ideal_trace(
                    trace, tasks * threads, 4, "Detailed+MPI+CUDA", str(tasks),
                    str(threads), args)
            with open(os.path.join(
                    folder, "t_{}P.dimemas_ideal.cfg".format(
                        tasks * threads))) as handle:
                return handle.read(), output.getvalue()

    def test_cpus_do_not_grow_with_the_tasks(self):
        tasks, threads = 1024, 4
        machine, _output = self.simulate(tasks, threads)
        node = re.search(r'^"multi node information" \{0, (\d+), "", (\d+),',
                         machine, re.MULTILINE)
        self.assertEqual(node.groups(), (str(tasks), str(threads)))
        self.assertIn('{"1 TASKS_PER_NODE"}', machine)

    def test_warning_with_the_simulation_of_cuda(self):
        self.assertNotIn("--simulation_cuda", self.simulate(2, 4)[1])
        self.assertIn("==WARNING== --simulation_cuda",
                      self.simulate(2, 4, simulation_cuda=True)[1])


if __name__ == "__main__":
    unittest.main()
