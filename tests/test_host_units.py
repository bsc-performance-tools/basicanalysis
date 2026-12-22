"""Host units of Extrae traces: the Host threads of the .row that exist in
the trace. Threads that are "Not created" during the whole trace (SIESTA
Extrae: 68 of 72 threads in a cut trace) are not Host units."""

import os
import tempfile
import unittest

import rawdata


# timings.stats.csv as paramedir writes it: time of each thread in each
# state, then the summary rows.
TIMINGS = (
    "\tRunning\tNot created\tSynchronization\tGroup Communication\t\n"
    "THREAD 1.1.1\t4061031.39\t0.00\t662479.97\t750155.74\t\n"
    "THREAD 1.1.2\t0.00\t6308580.78\t0.00\t0.00\t\n"
    "THREAD 1.1.3\t0.00\t6308580.78\t0.00\t0.00\t\n"
    # Created during the trace: it exists, although it is idle.
    "THREAD 1.1.4\t0.00\t1000.00\t5000.00\t0.00\t\n"
    # GPU streams are not Host threads.
    "GPU-D1.S1\t2000.00\t0.00\t0.00\t0.00\t\n"
    "THREAD 1.2.1\t3594000.00\t0.00\t667000.00\t1212000.00\t\n"
    "\n"
    "Total\t7655031.39\t12618161.56\t1334479.97\t1962155.74\t\n"
    "Average\t1531006.28\t2523632.31\t266895.99\t392431.15\t\n"
)


class CreatedHostThreadsTests(unittest.TestCase):

    def write(self, text):
        handle = tempfile.NamedTemporaryFile(
            "w", suffix=".stats.csv", delete=False)
        handle.write(text)
        handle.close()
        self.addCleanup(os.remove, handle.name)
        return handle.name

    def test_not_created_threads_are_not_host_units(self):
        path = self.write(TIMINGS)
        self.assertEqual(
            rawdata.count_created_host_threads(path, has_pcf=True), (3, 2))

    def test_without_pcf_the_state_has_no_name(self):
        path = self.write(TIMINGS.replace("Not created", "Unknown state 2"))
        self.assertEqual(
            rawdata.count_created_host_threads(path, has_pcf=False), (3, 2))
        # With a .pcf the label is "Not created": no column, no count.
        self.assertIsNone(
            rawdata.count_created_host_threads(path, has_pcf=True))

    def test_without_not_created_column(self):
        # Every thread exists during the whole trace: the column is missing
        # and the count of the .row is kept.
        path = self.write("\tRunning\tSynchronization\t\n"
                          "THREAD 1.1.1\t10.0\t2.0\t\n")
        self.assertIsNone(
            rawdata.count_created_host_threads(path, has_pcf=True))


if __name__ == "__main__":
    unittest.main()
