"""Machine of the ideal simulation of MPI+CUDA traces (Dimemas)."""

import os
import re
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import rawdata


class IdealMachineTests(unittest.TestCase):

    def test_cpus_do_not_grow_with_the_tasks(self):
        tasks, threads = 1024, 4
        args = SimpleNamespace(debug=False, simulation_cuda=False,
                               simulation_openmp=False, ideal_omp=False)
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
                    mock.patch("builtins.print"):
                rawdata.create_ideal_trace(
                    trace, 4096, 4, "Detailed+MPI+CUDA", str(tasks),
                    str(threads), args)
            with open(os.path.join(
                    folder, "t_4096P.dimemas_ideal.cfg")) as handle:
                machine = handle.read()
        node = re.search(r'^"multi node information" \{0, (\d+), "", (\d+),',
                         machine, re.MULTILINE)
        self.assertEqual(node.groups(), (str(tasks), str(threads)))
        self.assertIn('{"1 TASKS_PER_NODE"}', machine)


if __name__ == "__main__":
    unittest.main()
