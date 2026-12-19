"""Plots and tables of the GPUs with many GPUs (Complementary Metrics)."""

import unittest

import interactiveplots as ip


def distribution(count, busiest):
    """Rows of create_gpu_distribution: the GPU busiest has more work."""
    active = [1.0 - index * 1e-4 for index in range(count)]
    active[busiest] = 2.0
    return [{"device": "n:g{:04d}".format(index), "processes": 1,
             "active_s": value, "active_pct_max": 50.0 * value,
             "launches": 10, "mean_us": 5.0}
            for index, value in enumerate(active)]


def idle(count, least):
    return [{"device": "n:g{:04d}".format(index),
             "idle_pct": 5.0 if index == least else 20.0 + index * 0.01,
             "idle_split": {"mpi": 5.0}, "compute_s": 1.0 + index * 1e-4,
             "comm_s": 0.5 if index == least else 0.1}
            for index in range(count)]


class RowTests(unittest.TestCase):

    def test_up_to_64_gpus_all_the_rows_in_their_order(self):
        self.assertEqual(ip._gpu_row_groups([3.0] * 64, "a", "b"),
                         [("", list(range(64)))])

    def test_both_ends_and_the_median(self):
        values = [float(value) for value in range(101)]
        (first, top), (_median, middle), (last, low) = ip._gpu_row_groups(
            values, "The {} first", "The {} last")
        self.assertEqual((first, last), ("The 10 first", "The 10 last"))
        self.assertEqual(top, list(range(100, 90, -1)))
        self.assertEqual([values[index] for index in middle], [50.0])
        self.assertEqual(low, list(range(9, -1, -1)))

    def test_the_busiest_gpu_is_in_the_table(self):
        # It is after the first 64 GPUs.
        page = ip._build_gpu_distribution_html(
            {"t": distribution(1000, 900)}, ["t"], ["T"])
        self.assertLess(page.index("n:g0900"), page.index("n:g0000"))
        self.assertEqual(page.count("<code>n:g"), 21)
        self.assertIn("Median GPU", page)

    def test_the_least_idle_gpu_is_the_first(self):
        page = ip._build_gpu_idle_table_html(
            {"t": idle(1000, 900)}, ["t"], ["T"])
        self.assertLess(page.index("n:g0900"), page.index("n:g0000"))
        self.assertEqual(page.count("<code>n:g"), 21)


class AxisTests(unittest.TestCase):

    shown = [("few", "F"), ("many", "M")]

    def test_few_gpus_keep_the_current_axis(self):
        rows = {"few": [0] * 8, "many": [0] * 64}
        self.assertEqual(
            ip._gpu_axis_settings(rows, self.shown, "x", ["xaxis"]), [{}, {}])

    def test_one_axis_for_each_view(self):
        rows = {"few": [0] * 8, "many": [0] * 1000}
        few, many = ip._gpu_axis_settings(
            rows, self.shown, "Sorted", ["xaxis", "xaxis2"])
        self.assertEqual(few["xaxis2.type"], "category")
        self.assertEqual(many["xaxis2.type"], "linear")
        self.assertEqual(many["xaxis.type"], "linear")
        self.assertEqual(many["xaxis2.title.text"], "Sorted")
        self.assertNotIn("xaxis.title.text", many)

    def test_plots(self):
        rows = {"few": distribution(8, 3), "many": distribution(1000, 900)}
        page = ip._build_gpu_distribution_plot_html(
            rows, ["few", "many"], ["F", "M"])
        self.assertIn("max. 2 s: n:g0900", page)
        page = ip._build_gpu_time_html(
            {"few": idle(8, 2), "many": idle(1000, 900)},
            ["few", "many"], ["F", "M"])
        self.assertIn("n:g0900", page)
        self.assertIn("max. computation", page)


if __name__ == "__main__":
    unittest.main()
