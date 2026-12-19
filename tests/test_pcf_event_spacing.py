"""Programming model of an Extrae trace from its .pcf, with any spacing."""

import os
import tempfile
import unittest

from tracemetadata import _detect_mode_from_pcf

MPI = [(9, 50000001, "MPI Point-to-point"), (9, 50000002, "MPI Collective")]
CUDA = [(0, 63000000, "CUDA library call")]


class PcfSpacingTests(unittest.TestCase):

    def mode(self, types, spaces):
        text = "STATES\n0    Idle\n1    Running\n\n"
        for colour, code, label in types:
            text += "EVENT_TYPE\n{}{}{}{}{}\nVALUES\n0   End\n\n\n".format(
                colour, " " * spaces, code, " " * spaces, label)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "t.pcf")
            with open(path, "w") as handle:
                handle.write(text)
            return _detect_mode_from_pcf(path, "Detailed")

    def test_same_model_with_any_spacing(self):
        cases = {
            "Detailed+MPI": MPI,
            "Detailed+MPI+CUDA": MPI + CUDA,
            "Detailed+MPI+HIP": MPI + [(0, 63500000, "HIP library call")],
            "Detailed+MPI+OpenMP": MPI + [(0, 60000018, "Executed OpenMP")],
            "Detailed+CUDA": CUDA,
        }
        for spaces in (1, 3, 4):
            for mode, types in cases.items():
                with self.subTest(mode=mode, spaces=spaces):
                    self.assertEqual(self.mode(types, spaces), mode)

    def test_number_of_threads_is_not_openmp(self):
        calls = [(0, 60000030, "OpenMP set num threads"),
                 (0, 60000031, "OpenMP get num threads")]
        for spaces in (1, 4):
            self.assertEqual(self.mode(MPI + calls, spaces), "Detailed+MPI")

    def test_values_are_not_event_types(self):
        types = MPI + [(0, 40000001, "Other\nVALUES\n1    63000000 (x)")]
        self.assertEqual(self.mode(types, 4), "Detailed+MPI")


if __name__ == "__main__":
    unittest.main()
