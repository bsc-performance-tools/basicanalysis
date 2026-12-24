"""Split of the traces among the tasks of a batch job (tasksplit)."""

import unittest

import tasksplit


class SplitTests(unittest.TestCase):

    def test_largest_first_balanced_by_size(self):
        traces = ["a", "b", "c", "d", "e"]
        sizes = [10, 70, 30, 40, 20]
        # b (70) -> 0; d (40) -> 1; c (30) -> 1 (loads 70/70); e (20) ->
        # 0, the lowest of a tie; a (10) -> 1 (loads 90/80).
        self.assertEqual(tasksplit.split_traces(traces, sizes, 2),
                         [["b", "e"], ["d", "c", "a"]])

    def test_every_trace_once_whatever_the_count(self):
        traces = ["t{}".format(i) for i in range(7)]
        sizes = [5, 1, 9, 3, 3, 8, 2]
        for count in range(1, 10):
            tasks = tasksplit.split_traces(traces, sizes, count)
            self.assertEqual(len(tasks), count)
            self.assertEqual(sorted(sum(tasks, [])), sorted(traces))

    def test_more_tasks_than_traces(self):
        tasks = tasksplit.split_traces(["a", "b"], [1, 2], 4)
        self.assertEqual(tasks, [["b"], ["a"], [], []])

    def test_same_split_in_every_task(self):
        traces = ["x", "y", "z"]
        sizes = {"x": 3, "y": 3, "z": 1}
        selected = [tasksplit.select_task_traces(traces, i, 2, sizes.get)
                    for i in range(2)]
        self.assertEqual(selected, [["x", "z"], ["y"]])

    def test_invalid_task(self):
        for index, count in ((2, 2), (-1, 2), (0, 0)):
            with self.assertRaises(tasksplit.TaskSplitError):
                tasksplit.select_task_traces(["a"], index, count, len)


class SlurmTests(unittest.TestCase):

    def test_srun_task(self):
        self.assertEqual(
            tasksplit.task_from_slurm({"SLURM_PROCID": "3",
                                       "SLURM_NTASKS": "8"})[:2], (3, 8))

    def test_array_task_from_its_first_index(self):
        environ = {"SLURM_ARRAY_TASK_ID": "12", "SLURM_ARRAY_TASK_MIN": "10",
                   "SLURM_ARRAY_TASK_MAX": "13",
                   "SLURM_ARRAY_TASK_COUNT": "4",
                   # The array wins over the srun variables of its job.
                   "SLURM_PROCID": "0", "SLURM_NTASKS": "1"}
        self.assertEqual(tasksplit.task_from_slurm(environ)[:2], (2, 4))

    def test_array_with_gaps_is_refused(self):
        for environ in ({"SLURM_ARRAY_TASK_ID": "2",
                         "SLURM_ARRAY_TASK_MIN": "0",
                         "SLURM_ARRAY_TASK_MAX": "6",
                         "SLURM_ARRAY_TASK_STEP": "2"},
                        {"SLURM_ARRAY_TASK_ID": "3",
                         "SLURM_ARRAY_TASK_MIN": "0",
                         "SLURM_ARRAY_TASK_MAX": "7",
                         "SLURM_ARRAY_TASK_COUNT": "3"}):
            with self.assertRaises(tasksplit.TaskSplitError):
                tasksplit.task_from_slurm(environ)

    def test_outside_slurm(self):
        with self.assertRaises(tasksplit.TaskSplitError):
            tasksplit.task_from_slurm({})
        with self.assertRaises(tasksplit.TaskSplitError):
            tasksplit.task_from_slurm({"SLURM_PROCID": "x",
                                       "SLURM_NTASKS": "2"})


if __name__ == "__main__":
    unittest.main()
