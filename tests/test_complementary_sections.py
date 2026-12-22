"""Complementary Metrics view organised in the order of the analysis
(meeting with the POP team 2026-12-11, SIESTA requirements addendum):
times first (Extrae and nsys2prv), then the GPU hardware counters."""

import unittest

import interactiveplots as ip

H = "<h3 class='gpu-assessment-heading'>"


class SectionOrderTests(unittest.TestCase):

    def test_order_and_titles(self):
        # Efficiency Metrics (one section per factor), then Other Views
        # (meeting with Jesús 2026-12-21).
        self.assertEqual(
            [spec["title"] for spec in ip.COMPLEMENTARY_SECTIONS.values()],
            ["Device Load Balance", "Device Communication Efficiency",
             "Device Orchestration Efficiency", "Offloading Efficiency",
             "Device Computation Scalability", "Kernels",
             "Device Communication Operations", "GPUs and Streams"])
        self.assertEqual(
            [name for name, spec in ip.COMPLEMENTARY_SECTIONS.items()
             if spec.get("group") == "other"],
            ["other_kernels", "other_comm", "other_gpus"])
        for spec in ip.COMPLEMENTARY_SECTIONS.values():
            self.assertTrue(spec["question"].endswith("?"))
            # Each factor section has its factor; Other Views have none.
            self.assertEqual("factor" in spec, spec.get("group") != "other")

    def test_blocks_go_in_one_section(self):
        bodies = {"kernel_plot": "<p>C</p>", "device_comm": "<p>O</p>",
                  "copy_sizes": "<p>T</p>", "gpu_time": "<p>G</p>",
                  "counters": "<p>A</p>", "sm": "<p>S</p>",
                  "counters_missing": "<p>N</p>"}
        html = ip._complementary_sections_html(bodies)
        self.assertEqual(html.count(H), 3)
        # The sections are closed; inside, every block has its title and
        # only the first one is open.
        self.assertEqual(html.count("<details id='device-hwc-cm-"), 3)
        self.assertNotIn("class='cm-section' open", html)
        self.assertEqual(html.count("<details class='cm-block' "), 6)
        self.assertEqual(html.count("<details class='cm-block' open "), 3)
        self.assertLess(html.index("<p>C</p>"), html.index("<p>A</p>"))
        self.assertLess(html.index("<p>A</p>"), html.index("<p>S</p>"))
        self.assertEqual(html.count("How to read this section"), 3)
        self.assertIn("SM Utilization = SM Coverage", html)
        self.assertEqual(
            list(ip._complementary_section_numbers(bodies)),
            ["device_comm", "computation", "other_comm"])
        # One heading per group, before its first section.
        self.assertEqual(html.count("class='cm-group-heading'"), 2)
        self.assertLess(html.index(">Efficiency Metrics<"),
                        html.index("device-hwc-cm-device_comm"))
        self.assertLess(html.index("device-hwc-cm-computation"),
                        html.index(">Other Views<"))
        self.assertLess(html.index(">Other Views<"),
                        html.index("device-hwc-cm-other_comm"))
        # Without Other Views, no heading for them.
        self.assertNotIn(">Other Views<", ip._complementary_sections_html(
            {"gpu_time": "<p>G</p>"}))
        # Printed: everything open, without the reading guides.
        printed = ip._complementary_sections_html(
            bodies, id_prefix="print-device-hwc")
        self.assertEqual(printed.count("<details "), 9)
        self.assertEqual(printed.count("' open ontoggle"), 9)
        self.assertNotIn("How to read this section", printed)

    def test_reading_guide_follows_the_blocks(self):
        for name, spec in ip.COMPLEMENTARY_SECTIONS.items():
            order = [part for part, title in spec["blocks"] if title]
            read = [item[0] for item in spec["reading"] if item[0]]
            self.assertEqual(list(dict.fromkeys(read)), order, name)
            every = [part for other in ip.COMPLEMENTARY_SECTIONS.values()
                     for part, _title in other["blocks"]]
            for item in spec["reading"]:
                if len(item) > 3:
                    self.assertIn(item[3][0], every)

    def test_reading_guide_only_of_the_shown_blocks(self):
        read = ip._complementary_reading_html
        # MPI only with MPI calls; two or more executions; links to the
        # Other Views only when they have content.
        self.assertNotIn("Is it MPI?", read("orchestration", {
            "host_orchestration": "H"}))
        self.assertIn("Is it MPI?", read("orchestration", {
            "host_orchestration": "H",
            "host_calls": "Host Time in MPI Calls"}))
        self.assertNotIn("grow", read("other_comm", {"device_comm": "D"}))
        self.assertIn("grow", read("other_comm", {
            "device_comm": "<th>Execution</th>"}))
        self.assertNotIn("Other Views", read("device_comm", {"gpu_time": "G"}))
        self.assertIn("Other Views", read("device_comm", {
            "gpu_time": "G", "device_comm": "D"}))
        self.assertIn("Which kernels make the kernel time grow?", read(
            "computation", {"kernel_plot": "<p>P</p>",
                            "kernel_added": [("Extrae", "<p>E</p>")]}))
        self.assertNotIn("grow", read("computation", {
            "kernel_plot": "<p>P</p>", "kernel_added": [("Extrae", "")]}))

    def test_one_block_per_group_of_a_comparison(self):
        html = ip._complementary_section_body("other_kernels", {
            "kernel_added": [("Extrae", "<p>E</p>"), ("nsys2prv", "<p>V</p>")]})
        self.assertIn("Kernel profile (total time), Extrae traces<", html)
        self.assertIn("Kernel profile (total time), nsys2prv traces<", html)
        self.assertEqual(html.count("<summary>"), 2)

    def test_every_body_has_one_title(self):
        titles = [title for spec in ip.COMPLEMENTARY_SECTIONS.values()
                  for _name, title in spec["blocks"] if title]
        self.assertEqual(len(titles), len(set(titles)))
        self.assertFalse([title for title in titles if "?" in title])


class Nsys2prvTransfersTest(unittest.TestCase):

    PRV = ("#Paraver (01/01/2026 at 00:00):100_ns:0:1:1(3:0)\n"
           # The end of a copy has the value 0; memset (6) is not a copy.
           "2:0:1:1:2:10:63000001:5:63000002:4096\n"
           "2:0:1:1:2:20:63000001:0:63000002:0\n"
           "2:0:1:1:2:30:63000001:5:63000002:100\n"
           "2:0:1:1:2:40:63000001:6:63000002:8\n"
           "2:0:1:1:3:50:63000001:3:63000002:2048\n"
           # Not a GPU stream.
           "2:0:1:1:1:60:63000001:5:63000002:7\n"
           # Without size.
           "2:0:1:1:2:70:63000001:4\n")

    def test_scan_transfers(self):
        import tempfile
        from nsys2prvmetrics import scan_transfers
        kinds = {"d2d": 3, "d2h": 4, "h2d": 5, "memset": 6}
        with tempfile.NamedTemporaryFile("w", suffix=".prv") as prv:
            prv.write(self.PRV)
            prv.flush()
            sizes = {}
            raw = scan_transfers(prv.name, 63000001, 63000002, kinds,
                                 ["THREAD 1.1.2", "THREAD 1.1.3"],
                                 sizes=sizes)
            self.assertEqual(scan_transfers(
                prv.name, None, None, kinds, []), {})
        self.assertEqual(raw, {
            "transfer_h2d_count": 2.0, "transfer_h2d_bytes": 4196.0,
            "transfer_d2d_count": 1.0, "transfer_d2d_bytes": 2048.0,
            "transfer_d2h_count": 1.0})
        # The size of each copy and memset of each stream, in time order;
        # the copy without size is left out.
        self.assertEqual(sizes["THREAD 1.1.2"][1],
                         [(4096.0, None), (100.0, None), (8.0, None)])
        self.assertEqual(sizes["THREAD 1.1.3"][1], [(2048.0, None)])
        self.assertEqual(sorted(sizes), ["THREAD 1.1.2", "THREAD 1.1.3"])


def _extrae_result(traditional=False):
    traces = ["a", "b"]
    usage = {
        "dev_kernel_launches": {"a": 100, "b": 200},
        "dev_kernel_mean": {"a": 10.0, "b": 5.0},
        "dev_gpu_busy": {"a": 60.0, "b": 50.0},
        "dev_transfer_time": {"a": 0.01, "b": 0.02},
        "dev_comm_time_mean": {"a": 0.005, "b": 0.005},
        "dev_h2d_transfers": {"a": 4, "b": 8},
    }
    result = {
        "kernel_launch_config": [{
            "kernel": "k", "display": "k",
            "traces": {t: {"pct": 100.0, "launches": 1} for t in traces}}],
        "gpu_usage_factors": usage,
        "device_work_factors": {
            "dev_kernel_time": {"a": 1.0, "b": 1.1},
            "dev_comp_scale_unscaled": {"a": 100.0, "b": 90.0}},
        "work_ratio_factors": {
            "dev_workload_ratio": {"a": 1.0, "b": 2.0},
            "dev_kernel_time_ratio": {"a": 1.0, "b": 1.1},
            "dev_transfer_time_ratio": {"a": 1.0, "b": 2.0}},
    }
    if traditional:
        result["device_factors"] = {
            "dev_comp_scale_traditional": {"a": 100.0, "b": 90.0}}
    return result, traces


class ExtraeCardsTests(unittest.TestCase):

    def test_transfers_in_device_communication(self):
        result, traces = _extrae_result()
        cards, _keys = ip._build_complementary_cards(
            result, traces, ["A", "B"], "device-hwc")
        # Kernel Time Distribution, its launch configuration and the change
        # of the kernel time are removed (meeting 2026-12-21).
        for name in ("characterization", "kernel_config", "kernel_scaling",
                     "gpu_distribution"):
            self.assertNotIn(name, cards)
        # Without the breakdown of the operations, no copies by size.
        self.assertEqual(cards["copy_sizes"], "")
        self.assertIn("'dev_transfer_time_ratio'", cards["comm_weight"])

    def test_comm_weight_note_and_missing_ratio(self):
        result, traces = _extrae_result()
        cards, _keys = ip._build_complementary_cards(
            result, traces, ["A", "B"], "device-hwc")
        self.assertIn("100% minus the communication as % of the GPU busy "
                      "time", cards["comm_weight"])
        # The times are the mean of the GPUs; the time added over the GPUs
        # and GPU Busy, without a base in their names, are not in the table.
        self.assertIn("'dev_comm_time_mean'", cards["comm_weight"])
        self.assertNotIn("'dev_transfer_time'", cards["comm_weight"])
        self.assertNotIn("'dev_gpu_busy'", cards["comm_weight"])
        # No communication in the first execution: a dash, not NaN.
        result["work_ratio_factors"]["dev_transfer_time_ratio"] = {
            "a": "NaN", "b": 2.0}
        cards, _keys = ip._build_complementary_cards(
            result, traces, ["A", "B"], "device-hwc")
        self.assertIn("no ratio'>\u2013</td>", cards["comm_weight"])
        self.assertNotIn(">NaN<", cards["comm_weight"])
        # No communication at all (SOD2D): no row.
        result["work_ratio_factors"]["dev_transfer_time_ratio"] = {
            "a": "NaN", "b": "NaN"}
        cards, _keys = ip._build_complementary_cards(
            result, traces, ["A", "B"], "device-hwc")
        self.assertNotIn("dev_transfer_time_ratio", cards["comm_weight"])

    def test_orchestration_tables_keep_what_the_plots_do_not_show(self):
        result, traces = _extrae_result()
        usage = result["gpu_usage_factors"]
        for key in ("dev_compute_gpu_pct", "dev_idle_pct", "dev_idle_time",
                    "dev_idle_min", "dev_idle_max", "dev_idle_mpi"):
            usage[key] = {"a": 10.0, "b": 20.0}
        for key in ("dev_no_kernel_in_mpi", "dev_launches_per_mpi"):
            usage[key] = {"a": 50.0, "b": 60.0}
        # Without the plots: the whole tables.
        cards, _keys = ip._build_complementary_cards(
            result, traces, ["A", "B"], "device-hwc")
        self.assertIn("dev_compute_gpu_pct", cards["idle"])
        self.assertIn("dev_idle_mpi", cards["idle"])
        # With them: only the rows that they do not show.
        gpu = {"device": "n:g0", "runtime_s": 1.0, "compute_s": 0.5,
               "comm_s": 0.1, "idle_pct": 40.0, "idle_split": {"mpi": 30.0},
               "busy_split": {"other": 60.0}}
        result["gpu_time"] = {trace: [dict(gpu)] for trace in traces}
        result["mpi_gpu_states"] = {trace: {
            "mpi_gpu_idle": 40.0, "mpi_gpu_busy": 5.0, "nompi_gpu_busy": 45.0,
            "nompi_gpu_idle": 10.0} for trace in traces}
        cards, _keys = ip._build_complementary_cards(
            result, traces, ["A", "B"], "device-hwc")
        # The idle table has no plot: always the whole table.
        self.assertIn("dev_idle_min", cards["idle"])
        self.assertIn("dev_compute_gpu_pct", cards["idle"])
        self.assertIn("dev_idle_mpi", cards["idle"])
        self.assertIn("Host in MPI, no kernel", cards["host_mpi"])
        self.assertIn("From the plot", cards["host_mpi"])
        self.assertNotIn("dev_no_kernel_in_mpi", cards["host_mpi"])
        # A plot without an execution: the whole table.
        del result["mpi_gpu_states"]["b"]
        cards, _keys = ip._build_complementary_cards(
            result, traces, ["A", "B"], "device-hwc")
        self.assertNotIn("From the plot", cards["host_mpi"])

    def test_kernel_time_change_without_ratios(self):
        """Other Views: what changes, with real values; the instances and
        duration of the kernels are in Device Computation Scalability."""
        result, traces = _extrae_result()
        kernel = result["kernel_launch_config"][0]["traces"]
        kernel["a"].update(time_us=1.0e6, mean_us=1.0e6)
        kernel["b"].update(time_us=3.0e6, launches=3, mean_us=1.0e6)
        cards, _keys = ip._build_complementary_cards(
            result, traces, ["A", "B"], "device-hwc")
        body = "".join(html for _group, html in cards["kernel_added"])
        self.assertIn("Kernel time of each execution", body)
        self.assertIn("are in Device Computation Scalability.", body)
        self.assertNotIn("_ratio'", body)
        self.assertNotIn("\u00d7", body.replace("\\u00d7", "\u00d7"))
        # The kernel time across executions is only in this section.
        self.assertNotIn("kernel_profile", cards)
        self.assertNotIn("kernel_profile", ip.COMPLEMENTARY_PART_SECTION)
        # One execution: nothing changes.
        cards, _keys = ip._build_complementary_cards(
            result, traces[:1], ["A"], "device-hwc")
        self.assertEqual(cards["kernel_added"], [])
        # The share, instances and duration of the kernels: in Device
        # Computation Scalability, also with one execution.
        self.assertIn("Instances", cards["kernel_plot"])
        self.assertEqual(ip.COMPLEMENTARY_PART_SECTION["kernel_plot"],
                         "computation")


class Nsys2prvKernelProfileTests(unittest.TestCase):
    """nsys2prv traces: the kernel profile from the kernel of each execution
    on the GPU streams (kernel_values_streams.cfg)."""

    def test_profile(self):
        from nsys2prvmetrics import kernel_profile
        s1, s2, s3 = "THREAD 1.1.2", "THREAD 1.1.3", "THREAD 1.2.2"
        streams = {s1: "n1:D1", s2: "n1:D1", s3: "n1:D2"}
        rows = [
            (s1, 0.0, 5.0, 1.0),      # A, 5 us
            (s1, 10.0, 2010.0, 2.0),  # B, 2 ms
            (s2, 3.0, 8.0, 1.0),      # A, overlaps s1 for 2 us
            (s3, 0.0, 50.0, 1.0),     # A, 50 us
            (s3, 60.0, 70.0, 9.0),    # comm kernel: left out
            ("THREAD 1.1.1", 0.0, 9.0, 1.0),  # Host thread: left out
        ]
        raw = kernel_profile(rows, {"1": "A", "2": "B", "9": "C"}, streams,
                             comm_values=[9], useful_by_device={"n1:D1": 2008.0})
        kernels = {k["name"]: k for k in raw["extrae_kernels"]}
        self.assertEqual(list(kernels), ["B", "A"])
        self.assertEqual(kernels["A"]["launches"], 3.0)
        self.assertAlmostEqual(kernels["A"]["time_us"], 60.0)
        self.assertEqual(kernels["A"]["duration_min"], 5.0)
        self.assertEqual(kernels["A"]["duration_max"], 50.0)
        self.assertIsNone(kernels["A"]["grid_min"])
        self.assertAlmostEqual(raw["kernel_time_bin_lt10us"], 10.0)
        self.assertAlmostEqual(raw["kernel_time_bin_10_100us"], 50.0)
        self.assertAlmostEqual(raw["kernel_time_bin_ge1ms"], 2000.0)
        # Process 1.1: two streams; 1.2: one stream.
        self.assertEqual(raw["kernel_streams_total"], 3.0)
        self.assertEqual(raw["kernel_stream_processes"], 2.0)
        self.assertAlmostEqual(raw["stream_concurrent_time"], 2.0)
        self.assertAlmostEqual(raw["stream_active_time"], 8.0 + 2000.0 + 50.0)
        self.assertEqual(raw["stream_max_concurrent"], 2.0)
        gpus = {g["device"]: g for g in raw["extrae_gpus"]}
        self.assertEqual(gpus["n1:D1"]["active_us"], 2008.0)
        self.assertEqual(gpus["n1:D1"]["launches"], 3.0)
        self.assertEqual(gpus["n1:D2"]["active_us"], 50.0)
        self.assertEqual(gpus["n1:D2"]["processes"], 1)
        self.assertEqual(kernel_profile([], {}, streams), {})

    def test_scan_pairs_starts_and_ends_in_file_order(self):
        import os
        import tempfile
        from nsys2prvmetrics import scan_kernel_rows
        # Kernel 7 ends at 2500 ns; kernel 8 starts at 2000 ns (record
        # written later): both keep their full duration. Thread 1.1.1 is
        # not a stream.
        text = ("#Paraver (01/01/2026 at 00:00):9000_ns:0:1:1(3:0)\n"
                "2:0:1:1:2:1000:63000006:7\n"
                "2:0:1:1:2:2500:63000006:0\n"
                "2:0:1:1:2:2000:63000006:8:9101:4\n"
                "2:0:1:1:2:4000:63000006:0\n"
                "2:0:1:1:1:1000:63000006:7\n"
                "2:0:1:1:1:5000:63000006:0\n")
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "t.prv")
            with open(path, "w") as handle:
                handle.write(text)
            rows = scan_kernel_rows(path, 63000006, {"THREAD 1.1.2"})
        self.assertEqual(rows, [("THREAD 1.1.2", 1.0, 2.5, 7.0),
                                ("THREAD 1.1.2", 2.0, 4.0, 8.0)])

    def test_nsys2prv_profile_is_not_the_extrae_view(self):
        result = {"kernel_launch_config": [{"kernel": "k"}],
                  "nsys2prv": True}
        self.assertTrue(ip._has_kernel_profile(result))
        self.assertFalse(ip._is_extrae_complementary(result))
        result["nsys2prv"] = False
        self.assertTrue(ip._is_extrae_complementary(result))


if __name__ == "__main__":
    unittest.main()


class ComputeOnlyCountersTests(unittest.TestCase):
    """Estimate of the GPU counters during the compute kernels only."""

    def test_samples_without_communication_kernels(self):
        from nsys2prvmetrics import compute_only_counters
        # Samples of 100 us: [0,100) compute only, [100,200) NCCL only,
        # [200,300) half compute half NCCL (not kept).
        samples = {"THREAD 1.1.3": [
            (0.0, {"gr_active": 100.0, "sm_issue": 20.0}),
            (100.0, {"gr_active": 100.0, "sm_issue": 2.0}),
            (200.0, {"gr_active": 100.0, "sm_issue": 11.0}),
            (300.0, {"gr_active": 0.0, "sm_issue": 0.0}),
        ]}
        raw = compute_only_counters(
            samples, {"THREAD 1.1.3": "node0:D0"},
            [("node0:D0", 0.0, 100.0), ("node0:D0", 200.0, 250.0)],
            [("node0:D0", 100.0, 200.0), ("node0:D0", 250.0, 300.0)])
        self.assertEqual(raw["hwc_compute_only_time"], 100.0)
        self.assertEqual(raw["hwc_compute_kernel_time"], 150.0)
        self.assertEqual(raw["hwc_compute_only_sm_issue_int"], 20.0 * 100e3)
        self.assertEqual(raw["hwc_compute_only_gr_active_int"], 100.0 * 100e3)
        self.assertAlmostEqual(raw["hwc_busy_gr_gap"], 0.0)

    def test_groups_of_samples(self):
        from nsys2prvmetrics import sample_group
        self.assertEqual(sample_group(0.0, 0.0, 0.0), "none")
        self.assertEqual(sample_group(100.0, 0.0, 0.0), "compute")
        self.assertEqual(sample_group(96.0, 4.0, 0.0), "compute")
        self.assertEqual(sample_group(0.0, 30.0, 0.0), "comm")
        self.assertEqual(sample_group(50.0, 50.0, 0.0), "both")
        # All the computation with communication at the same time.
        self.assertEqual(sample_group(100.0, 100.0, 100.0), "both")

    def _sm_raw(self, comm_tensor=1.0, samples=50):
        def group(time, coverage, issue, tensor, count=samples):
            return {"time": time, "samples": count,
                    "gr_active": 100.0 * time, "sms_active": coverage * time,
                    "sm_issue": issue * time, "tensor_active": tensor * time}
        return {"hwc_busy_gr_gap": {"t": 0.5}, "sm_groups": {"t": {
            "compute": group(400.0, 95.0, 19.0, 60.0),
            "comm": group(300.0, 6.0, 1.2, comm_tensor),
            "both": group(200.0, 60.0, 9.0, 30.0),
            "none": {"time": 100.0, "samples": samples}}}}

    def test_sm_utilization_by_type_of_kernel(self):
        import gpuassessment as ga
        hwc = {"dev_hwc_gpu_active": {"t": 90.0},
               "dev_hwc_sm_utilization": {"t": 10.0},
               "dev_hwc_sm_coverage": {"t": 50.0},
               "dev_hwc_sm_issue_eff": {"t": 20.0}}
        raw = self._sm_raw()
        self.assertEqual(ga.sm_group_state(raw, "t"), "separated")
        factors = ga.create_sm_group_factors(raw, ["t"], hwc)
        self.assertEqual(list(factors), list(ga.mod_sm_groups_doc))
        for key, value in (("dev_sm_share_compute", 40.0),
                           ("dev_sm_share_none", 10.0),
                           ("dev_sm_compute_coverage", 95.0),
                           ("dev_sm_compute_issue_eff", 20.0),
                           ("dev_sm_compute_utilization", 19.0),
                           ("dev_sm_comm_coverage", 6.0),
                           ("dev_sm_both_utilization", 9.0),
                           ("dev_sm_whole_use", 9.0)):
            self.assertAlmostEqual(factors[key]["t"], value, msg=key)
        # Tensor Core activity with communication only: out of step.
        raw = self._sm_raw(comm_tensor=50.0)
        self.assertEqual(ga.sm_group_state(raw, "t"), "unaligned")
        factors = ga.create_sm_group_factors(raw, ["t"], hwc)
        self.assertEqual(factors["dev_sm_compute_coverage"]["t"], "Non-Avail")
        self.assertEqual(factors["dev_sm_share_comm"]["t"], "Non-Avail")
        self.assertAlmostEqual(factors["dev_sm_whole_use"]["t"], 9.0)
        # GR Active does not agree with the kernels.
        raw = self._sm_raw()
        raw["hwc_busy_gr_gap"]["t"] = 25.0
        self.assertEqual(ga.sm_group_state(raw, "t"), "unaligned")
        # Few samples: no values of the group.
        factors = ga.create_sm_group_factors(
            self._sm_raw(samples=5), ["t"], hwc)
        self.assertEqual(factors["dev_sm_comm_coverage"]["t"], "Non-Avail")
        # Without communication kernels: the values of the whole GPU.
        raw = self._sm_raw()
        raw["sm_groups"]["t"].update(comm={}, both={})
        self.assertEqual(ga.sm_group_state(raw, "t"), "compute")
        factors = ga.create_sm_group_factors(raw, ["t"], hwc)
        self.assertEqual(factors["dev_sm_compute_coverage"]["t"], 50.0)
        self.assertEqual(factors["dev_sm_comm_coverage"]["t"], "Non-Avail")

    def test_sm_table_of_the_report(self):
        import gpuassessment as ga
        hwc = {"dev_hwc_gpu_active": {"t": 90.0},
               "dev_hwc_sm_utilization": {"t": 10.0},
               "dev_hwc_sm_coverage": {"t": 50.0},
               "dev_hwc_sm_issue_eff": {"t": 20.0}}
        def page(tensors):
            raw = {"hwc_busy_gr_gap": {}, "sm_groups": {}}
            for trace, tensor in tensors.items():
                one = self._sm_raw(comm_tensor=tensor)
                raw["hwc_busy_gr_gap"][trace] = 0.5
                raw["sm_groups"][trace] = one["sm_groups"]["t"]
            traces = list(tensors)
            values = {key: {trace: value["t"] for trace in traces}
                      for key, value in hwc.items()}
            result = {
                "device_hwc_factors": values,
                "sm_groups_factors": ga.create_sm_group_factors(
                    raw, traces, values),
                "sm_group_states": {trace: ga.sm_group_state(raw, trace)
                                    for trace in traces}}
            return (ip._build_device_hwc_section(
                        result, traces, traces, trace_header_note=""),
                    ip._build_printable_device_hwc_section(
                        result, traces, traces, "", 5))

        coloured = "SM Utilization Efficiency, only computation kernels"
        # Separated: colours for the computation, the rest as context.
        for html in page({"t": 1.0}):
            self.assertIn(coloured, html)
            self.assertIn("'dev_sm_comm_coverage'", html)
            self.assertNotIn("Not separated", html)
        # Some execution not separated: it says so in the coloured table.
        for html in page({"t": 1.0, "u": 50.0}):
            self.assertIn(coloured, html)
            self.assertGreaterEqual(html.count("Not separated"), 4)
        # None separated: only the values of the whole GPU, no colours.
        for html in page({"t": 50.0}):
            self.assertNotIn(coloured, html)
            self.assertNotIn("<table class='efficiency-table'>", html)
            self.assertNotIn("'dev_sm_comm_coverage'", html)
            self.assertIn("<strong>Not separated</strong>: t.", html)
            for key in ("'dev_hwc_sm_utilization'", "'dev_hwc_sm_coverage'",
                        "'dev_hwc_sm_issue_eff'", "'dev_sm_whole_use'"):
                self.assertIn(key, html)

    def test_factors_and_guards(self):
        from collections import OrderedDict
        import gpuassessment
        raw = {"hwc_compute_only_time": {"t": 100.0},
               "hwc_compute_kernel_time": {"t": 150.0},
               "hwc_busy_gr_gap": {"t": 0.5},
               "hwc_compute_only_gr_active_int": {"t": 1.0e7},
               "hwc_compute_only_sm_issue_int": {"t": 2.0e6}}
        factors = gpuassessment.create_kernel_pct_factors(raw, ["t"])
        self.assertAlmostEqual(factors["dev_compute_only_coverage"]["t"],
                               100.0 * 100 / 150)
        self.assertAlmostEqual(factors["dev_sm_issue_compute_pct"]["t"], 20.0)
        # Counters out of step with the kernels: no estimate.
        raw["hwc_busy_gr_gap"] = {"t": 25.0}
        factors = gpuassessment.create_kernel_pct_factors(raw, ["t"])
        self.assertEqual(factors["dev_sm_issue_compute_pct"]["t"], "Non-Avail")
        # Too little compute time in samples without communication kernels.
        raw["hwc_busy_gr_gap"] = {"t": 0.5}
        raw["hwc_compute_only_time"] = {"t": 5.0}
        factors = gpuassessment.create_kernel_pct_factors(raw, ["t"])
        self.assertEqual(factors["dev_sm_issue_compute_pct"]["t"], "Non-Avail")
        self.assertAlmostEqual(factors["dev_compute_only_coverage"]["t"],
                               100.0 * 5 / 150)



class DeviceModelTests(unittest.TestCase):
    """Device time model (POP Tools Metrics, Figures 4 and 16-19): the first
    figure of the Device factor sections."""

    @staticmethod
    def _rows(count=4):
        # SIESTA covid-8k, 4 GPUs (Extrae): Device Load Balance 98.90%,
        # Communication 78.96%, Orchestration 14.32%, Parallel 11.18%.
        values = [(0.713089, 0.190032), (0.709067, 0.190170),
                  (0.701366, 0.190051), (0.697381, 0.189297)]
        return [{"device": "n1:D{}".format(index + 1), "compute_s": k,
                 "comm_s": d, "idle_s": 6.308581 - k - d,
                 "runtime_s": 6.308581}
                for index, (k, d) in enumerate(values[:count])]

    def test_values_give_the_factors(self):
        values = ip._device_model_values(self._rows())
        runtime = values["runtime"]
        k = [row[0] for row in values["gpus"]]
        self.assertAlmostEqual(100 * sum(k) / (4 * runtime), 11.1788, 3)
        self.assertAlmostEqual(100 * sum(k) / (4 * values["max_k"]),
                               98.8973, 3)
        self.assertAlmostEqual(100 * values["max_k"] / values["max_kd"],
                               78.9583, 3)
        self.assertAlmostEqual(100 * values["max_kd"] / runtime, 14.3158, 3)
        for row in values["gpus"]:
            # Measured K + D + I and the factor parts both add up to E.
            self.assertAlmostEqual(sum(row[:3]), runtime)
            self.assertAlmostEqual(row[0] + sum(row[3:]), runtime)
        # The GPU with max(K + D) is the least idle; its idle time is the
        # Orchestration part.
        least = values["least_idle"]
        self.assertEqual(least, 0)
        self.assertAlmostEqual(values["gpus"][least][2],
                               values["gpus"][0][5])

    def test_focus_and_device_times_only(self):
        rows = {"a": self._rows(), "b": self._rows(2)}
        html = ip._build_device_model_html(rows, ["a", "b"], ["A", "B"],
                                           "load_balance")
        self.assertIn("max&nbsp;K &minus; K<sub>g</sub>", html)
        # The measured time only in the hover.
        self.assertIn("Measured: K %{customdata[2]:.4f} s", html)
        self.assertNotIn("compacted", html)
        # Orchestration: GPU idle time, without the Host activity (it is
        # in the Host activity plot).
        html = ip._build_device_model_html(rows, ["a", "b"], ["A", "B"],
                                           "orchestration")
        # The part of the factor in its colour, the others in solid light
        # colours (no transparency: the legend has the colour of the bars).
        self.assertIn('"color":"#4caf50"', html)
        self.assertIn('"color":"%s"' % ip._model_colour("#5b9bd5", False),
                      html)
        self.assertNotIn('"#5b9bd5"', html)
        self.assertNotIn('"opacity"', html)
        self.assertNotIn("Host: MPI", html)
        self.assertIn("next block, Host activity during the Orchestration time", html)
        self.assertEqual(ip._build_device_model_html({}, ["a"], ["A"],
                                                     "comm"), "")

    def test_orchestration_split_into_idle_and_not_created(self):
        # The least idle GPU (D1) is not created during 1.0 s of its idle
        # time: the Orchestration part is split; not in the other sections.
        rows = self._rows()
        rows[0]["not_created_s"] = 1.0
        html = ip._build_device_model_html({"a": rows}, ["a"], ["A"],
                                           "orchestration")
        self.assertIn("Orchestration loss: not created", html)
        self.assertIn("Orchestration loss: idle", html)
        self.assertIn("GPU not created", html)
        html = ip._build_device_model_html({"a": rows}, ["a"], ["A"],
                                           "comm")
        self.assertNotIn("not created", html)
        # Without the Not created time: one Orchestration part.
        html = ip._build_device_model_html({"a": self._rows()}, ["a"], ["A"],
                                           "orchestration")
        self.assertNotIn("Orchestration loss: idle", html)

    def test_host_activity_during_the_idle_time(self):
        # Idle time of each GPU split by its Host thread (% of the runtime):
        # one trace per activity with idle time, all in green with a texture,
        # and the dashed line at the Orchestration part (least idle GPU, D1).
        rows = self._rows()
        for gpu in rows:
            idle_pct = 100.0 * gpu["idle_s"] / gpu["runtime_s"]
            gpu["idle_split"] = {"outside": 0.75 * idle_pct,
                                 "sync": 0.25 * idle_pct, "mpi": 0.0}
        html = ip._build_orchestration_host_html({"a": rows}, ["a"], ["A"])
        self.assertIn("Host: other work", html)
        self.assertIn("Host: synchronization", html)
        self.assertNotIn("Host: MPI", html)
        self.assertIn("#4caf50", html)
        # The same bars as the Device time model: the Orchestration part
        # (5.405 s in every GPU) split 75% / 25%, in % of E.
        import json, re
        data = [json.loads("[" + x + "]") for x in re.findall(
            r'"name":"Host: other work".*?"x":\[([^\]]*)\]', html)][0]
        for value in data:
            self.assertAlmostEqual(
                value, 100.0 * 0.75 * 5.40550 / rows[0]["runtime_s"], 2)
        self.assertIn("(0.9031 s)", html)
        self.assertIn("E = 100%", html)
        # The key: the Orchestration loss and the factor, max (K + D) / E.
        self.assertIn("Orchestration loss = ", html)
        self.assertIn("Device Orchestration Efficiency = ", html)
        # Without the Host activity: no figure.
        self.assertEqual(ip._build_orchestration_host_html(
            {"a": self._rows()}, ["a"], ["A"]), "")

    def test_many_gpus(self):
        rows = [dict(row, device="n{}:D1".format(index))
                for index, row in enumerate(self._rows() * 10)]
        values = ip._device_model_values(rows)
        shown, labels = ip._device_model_shown_gpus(rows, values)
        self.assertLessEqual(len(shown), 4)
        self.assertEqual(labels[0], "n0:D1 (max. K, max. K + D)")

    def test_first_figure_of_the_device_sections(self):
        for section, block in (("gpu_distribution", "model_load_balance"),
                               ("device_comm", "model_comm"),
                               ("orchestration", "model_orchestration")):
            blocks = ip.COMPLEMENTARY_SECTIONS[section]["blocks"]
            self.assertEqual(blocks[0][0], block)
