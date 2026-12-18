GPU Assessment Metrics from the vLLM POP Assessment
===================================================

:Status: Part of step 1 and the Host time split of step 4 implemented,
         sent to Jesús for validation (see `State on 2026-11-27`_); the
         rest is a proposal, for review by the team
:Date: 2026-11-19 (state updated 2026-11-27)
:Branch: ``feature/gpu-assessment-metrics``
:Source: Jesús Labarta, *POP3_AR_078 vLLM efficiency study*
         (``Multiverse_assessment.v6``, 74 slides, nsys2prv traces of
         PyTorch and vLLM, three Llama models, batch sizes 1 to 512, one
         H100)
:Related: ``workload_scaling.rst``, ``device_computation_scalability.rst``
          (branch ``feature/device-scalability``)

This document compares the metrics that Jesús used in his assessment of
vLLM with the metrics of BasicAnalysis, and proposes, in order, what to add
so that BasicAnalysis produces his tables and the indicators he used to
explain them.


Decided on 2026-11-30 (meeting with Jesús)
------------------------------------------

Jesús computed his averages as integral / total time; BasicAnalysis divides
by the GR Active integral. Instead of choosing one, the three bases are
kept, each for its own question, in a **Complementary Metrics** view
(formerly *GPU Hardware Counters*), in this order:

#. **Scaling Work**: integrals over the whole execution, as scalabilities
   (Tensor Core work, DRAM bytes read and written, SM issues), plus the
   kernel time. Formerly *Device work* in the Heterogeneous Model view.
#. **Percentages over Kernel Time**: counter integral / total kernel time
   (same four counters).
#. **Microarchitectural Resource Utilization**: counter integral / GR Active
   integral (GPU Active, Achieved Occupancy, Tensor Core Activity, DRAM
   read and write bandwidth, GPC clock).
#. **SM Utilization Efficiency** (title of the SM table; SM Issue
   Efficiency explained more clearly). Placed after the counter averages
   (requested after the first version, 2026-11-30).
#. **Host time split** at the end, only for the Host units. The host
   threads that are not Host units are hidden: not shown in the report,
   only listed in the standard output (the Useful Duration cfg of
   *Validate in Paraver* still shows every thread that calls CUDA).

2026-12-03, after the review of the definitions: in the report, the counters
are grouped by **type** instead of by base, one table per type, because the
integral of a compute counter is time with the unit active and that of a DRAM
counter is bytes, and mixed in one table their rows read alike. Tables:
*Kernel Time and GPU Activity* (kernel time, Device Computation scalability
not scaled, GPU Active, Achieved Occupancy, GPC clock), *Compute* (SM issue,
Tensor Core) and *Memory* (DRAM read, write), each counter with three rows
(scalability, during kernels, while the GPU is active). The three bases and
the CSV files are unchanged. To tell Jesús (it changes the layout agreed on
2026-11-30).

Same day, second step (the tables were still hard to read): one question
per table, each with one kind of quantity and a "Read:" line. The work
scalabilities are shown as work ratios I / I_ref (26.0x, Jesús's "scaled
counts") next to a Workload row (the multiplier of the Device Computation
Scalability), so that the meaning (amortized or not) is read directly; the
scalabilities stay in the CSV files and the standard output. Questions: How
much more work than the reference? / How intensely do the kernels use the
GPU units? / Is the GPU kept busy? / Do the SMs issue instructions while the
GPU is active? / Where do the Host units spend their time?

2026-12-04, review of the definitions (ce4fcf6): the names follow
``definitions.yaml`` (the dated entries above keep the names of their day).
Device Computation Scalability (unscaled), Tensor Core Activity and SM Issue
Activity (instead of *work*), DRAM Read/Write Volume, percentages *relative
to Kernel Time* (instead of *during kernels*), Host Time Outside CUDA Calls
(instead of *framework*), in CUDA Memory Calls and in CUDA Graph Management
Calls. SMs Active is averaged over all the SMs, in the same samples as GR
Active (checked on the vLLM Width traces); DRAM bandwidth above 100% may come
from traffic outside graphics/compute engine activity. The labels of the
report, the standard output and the CSV files follow these names since
57ed5ab (a test keeps them equal to ``definitions.yaml``).

2026-12-05, new layout of the view (proposal
*BasicAnalysis_Complementary_Metrics_Design*, phase 2): the order of the
sections follows the analysis, not the order agreed on 2026-11-30. Numbered
sections, each with a title, an analytical question and a "Read:" line
(the Read: lines were removed on 2026-12-05: the Metric Details already
explain the values):
1 GPU Execution Characterization (context), 2 SM Utilization (efficiency
table, diagnostic path, trend), 3 GPU Resource Activity (selector Both /
Kernel time / GPU activity), 4 Device Workload and Scalability (two or more
traces; selector Ratios / Scalability, the scalability view adds the Device
Computation Scalability of the model), 5 Host Time Decomposition. The
printable report has no selectors (both normalizations and the ratios).
Next phases: 3 stacked Host bar (done on the same day: one bar per
execution above the table, categorical colours in a fixed order) and CUDA
call breakdown (done: time, calls and mean duration per call name; counts
from the new cfg ``cuda_call_count_by_name_host.cfg`` in the same paramedir
run; ``host_cuda_call_breakdown.csv`` and an expandable table of the top 15),
4 links from the model factors to the evidence (done: Complementary
evidence in the Metric Details of the four factors, map
``COMPLEMENTARY_EVIDENCE`` in interactiveplots.py; a box with the same map
at the top of the view was tried and removed, too much text for the team; per-trace
``cfgs-report/<trace>.cuda_calls_by_name.cfg`` with the timeline open and a
Paraver command button per execution).

Implemented on ``feature/gpu-assessment-metrics`` (2026-12-01, see the
release notes). Also from the meeting, not done yet: the hybrid approach
must not interfere with the heterogeneous model (compute only the model
requested on the command line; a fix for later); group related metrics
(instruction-related: Tensor Core and issue activity) and consider absolute
instruction counts (they need the clock and the SM count, or a metric set
with instruction counters). Request to the Paraver team (not ours): an
option to hide and show synchronized views.


State on 2026-11-27
-------------------

Implemented on ``feature/gpu-assessment-metrics`` (377f906, with
``devel`` 62fb313 merged in), not yet in ``devel``. Sent to Jesús as a
package (code, results of his vLLM Width eager b1 and b256 traces cut to
``chop1`` with ``--workload 1,256``, and a LEEME in Spanish with eight
questions), without ``feature/device-scalability`` (step 2 goes in a
second package). The definitions are in the User Guide, section *Device
Work and Host Time Split* of ``06_metrics.rst``.

Done
~~~~

* **Device work** (from step 1), a table under the Device table of the
  Heterogeneous Model view, in the standard output and in
  ``device_work_metrics.csv``: kernel time :math:`G_c`, Device Computation
  Scalability not scaled :math:`G_r / G_c`, and the scalability of the
  Tensor Core work and of the DRAM data read and written,
  :math:`C_X = \frac{I_{X,r}}{I_{X,c}} \cdot \frac{w_c}{w_r}`. They are
  indicators, not factors of the model.
* **Host time split** (from step 4), nsys2prv only: time of the Host
  units outside CUDA calls (framework) and in kernel launch,
  synchronization, memory, CUDA graph and other CUDA calls, in % of the
  Host time, grouped by the call names of the ``.pcf``. A table under the
  Host table (one row per part, one column per trace), in the standard
  output and in ``host_cuda_calls.csv``, with the cfg
  ``cfgs/nsys2prv/cuda_calls_by_name_host.cfg``. On 2026-11-27 the grouped
  bar plot above the table was removed so that the reader focuses on the
  definitions; other plots can be added later.
* Also on the branch: a Useful Duration timeline for nsys2prv traces in
  *Validate in Paraver*, and the list of host threads with CUDA calls that
  are not Host units (with the reason), in the standard output (removed
  from the report on 2026-12-02, as agreed on 2026-11-30).

Values on his traces (b1, b256): kernel time 6.667 s and 56.602 s;
Device Computation Scalability not scaled 100 % and 11.78 %; Tensor Core,
DRAM read and DRAM write work scalability 207.21 %, 3113.27 % and
645.09 % for b256; framework 87.50 % and 33.50 %, launch 11.28 % and
2.85 %, synchronization 0.18 % and 57.22 %. His slide 45 gives 86.95 %
framework and 12.05 % launch for b1, on a different region of the trace.

Changes from the proposal
~~~~~~~~~~~~~~~~~~~~~~~~~

* The scaled counts are given in scalability form (100 % = the work grows
  as the workload), not as his ratio :math:`I_{X,c} / I_{X,r}`; one is the
  workload ratio divided by the other. Our ratios are a bit larger than in
  his deck (123.5×, 8.22× and 39.7× against about 115×, 7.9× and 32×): the
  region or the integral may differ. The first question of the LEEME asks
  him which form he prefers and how he computed his values.
* The indicators are in their own tables (Device work, Host time split),
  not rows of the Device table or a "Checks" table.
* Not done from step 1: the **throughput speedup** and the **scaled
  averages** (the averages wait for open question 1).
* The Host time split was done before the rest of step 4, because it only
  needs the CUDA calls already read for the Host metrics.

Next
~~~~

* Wait for his answers (the LEEME repeats the open questions below and
  adds the one on the scalability form) and adjust the definitions.
* Second package: step 2, after merging ``devel`` into
  ``feature/device-scalability`` and matching the kernels across traces by
  name (the values of the kernel events differ per nsys2prv trace).
* Then steps 3 to 5 and the Paraver views, in the order of the proposal,
  once the team approves the branch for ``devel``.


Context
-------

The assessment explains the throughput, time to first token and time per
output token of the inference with the Device side of the TALP
heterogeneous model. The tables of the assessment (slides 15 to 24 and 48
to 53) were *"manually computed: paraver cfgs → excel"*, for the full step
and for the decode phase. The losses are then explained with timelines and
statistics of kernels (computation) and of the kernel launches
(orchestration).

His table has five blocks:

1. **Model**: Total, Parallel, Load Balance, Communication, Orchestration
   Efficiency and Computation Efficiency scaled by the batch size.
2. **Checks**: Normalized total, Elapsed, Time based efficiency, Kernel
   time, Computation Efficiency not scaled.
3. **Scaled counts**: TC ops, Bytes read, Bytes written, SM issues, relative
   to the reference and scaled by the batch size.
4. **Scaled averages**: TC active, BW read, BW write, SM issue rate, active
   SMs, relative to the reference.
5. **Averages**: the same five quantities in %.


What BasicAnalysis has today
----------------------------

.. list-table::
   :header-rows: 1
   :widths: 35 40 25

   * - Assessment
     - BasicAnalysis
     - Where
   * - Total, Par., LB, Comm., Orch. Eff.
     - Device Global, Parallel, Load Balance, Communication, Orchestration
       Efficiency
     - ``devel``
   * - Comp. Eff. (scaled by bs)
     - Device Computation Scalability with ``--workload``
     - ``devel``
   * - Elapsed
     - Runtime
     - ``devel``
   * - Averages (TC, BW read/write, SM issue, active SMs)
     - Tensor Core Activity, DRAM Read/Write Bandwidth, SM Utilization, SM
       Coverage (weighted by GR Active)
     - ``devel``
   * - Scaled count of SM issues
     - Device Instruction Scalability (with IPC and Frequency)
     - ``feature/device-scalability``
   * - Kernel signatures (slide 27)
     - Table of kernel families ("Which kernels change the device time?")
     - ``feature/device-scalability``
   * - Normalized total, Time based eff., Kernel time, Comp. Eff. not
       scaled, scaled counts of TC and bytes, scaled averages
     - —
     - new (step 1)
   * - Phases (full step, prefill, decode)
     - — (only by cutting the trace)
     - new (step 3)
   * - Kernels in flight, inter-launch time, host time split, CUDA graphs
     - —
     - new (step 4)
   * - Statistics per kernel and per class of kernel
     - —
     - new (step 5)
   * - Paraver views of the assessment (histograms, profiles, sampled
       timelines)
     - only ``useful_duration.cfg`` in ``cfgs-report/``; the GPU cfgs of
       BasicAnalysis compute numbers, they are not views
     - new (see `Paraver views for GPU traces`_)

The averages may not be the same quantity: ours are weighted by GR Active
(average while the GPU is active), and his normalization is the open
question 1.

**Possible error in the assessment.** In the table of slide 15, vLLM Depth
bs=1 has a Time based efficiency of 2.995; from its elapsed time it is
4560116 / 1972937 = 2.311, which agrees with the Normalized total (2.316).


Proposal, in order
------------------

Each step is usable on its own and is validated with the vLLM traces before
the next one.

Step 1: complete the model table
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

All quantities come from data that BasicAnalysis already computes (kernel
time and counter integrals). With :math:`c` a trace, :math:`r` the
reference, :math:`T` the elapsed time, :math:`G = \sum_i G_i` the kernel
time of all devices, :math:`N` the number of devices and :math:`w` the
workload given with ``--workload`` (1 when not given):

* **Throughput speedup** (his *Time based eff.*):
  :math:`S_c = \frac{T_r}{T_c} \cdot \frac{w_c}{w_r}`.
* **Normalized total**: :math:`DGE_c / DGE_r`. Since
  :math:`DGE_c = \frac{G_r}{N_c\,T_c}\,\frac{w_c}{w_r}`, the Normalized
  total equals :math:`S_c \cdot N_r / N_c`: with the same number of devices
  it is the same number as the throughput speedup. In the assessment both
  rows differ slightly because the values come from different runs. We
  propose to show only the throughput speedup, and to say in the guide why
  the Normalized total is not needed.
* **Kernel time** :math:`G_c` (µs), and the **Device Computation
  Scalability not scaled** :math:`G_r / G_c` next to the scaled one when
  ``--workload`` is given.
* **Scaled counts** of a counter :math:`X` with integral :math:`I_X` (the
  Paraver integral of the counter, as in the GPU Hardware Counters view):
  :math:`C_X = \frac{I_{X,r}}{I_{X,c}} \cdot \frac{w_c}{w_r}`, for Tensor
  Active (TC ops), DRAM Read (bytes read) and DRAM Write (bytes written).
  Above 100 % the case does less of that work per unit of workload than the
  reference. They are indicators next to the Device Computation
  Scalability, not factors of it. SM issues is already the Device
  Instruction Scalability of step 2.
* **Scaled averages** :math:`A_{X,c} / A_{X,r}` of the five averages,
  once open question 1 fixes the normalization.

Where: Heterogeneous Model view (rows of the Device table and a "Checks"
table), ``device_metrics.csv``, ``results.json``. Only for GPU traces, and
the scaled quantities only with two or more traces.

Step 2: bring ``feature/device-scalability`` to ``devel``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The branch splits the Device Computation Scalability as the CPU model:
Device IPC × Instruction × Frequency Scalability with GPU counters (IPC
split into Coverage × Active Issue Rate), Work × Throughput without them,
and adds the table of kernel families. It is his "scaled count of SM
issues" and close to his kernel signatures. It needs the review and
approval of the team, then a merge of ``devel`` into it (the branch is from
2026-11-05) and the validation with the vLLM traces of step 1.

Step 3: analysis per NVTX region
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

His tables are given for the full step and for the decode phase. The
nsys2prv traces have the NVTX ranges of the benchmark (event 9600, values
such as ``rep0_full``, ``rep0_ttft``, ``warmup_0``). Proposal: an option
``--region <NVTX label>`` that restricts all the metrics to the time
intervals of that range (one or several instances), computed as today on
the trace cut to those intervals. Decode would be ``rep0_full`` without
``rep0_ttft`` (open question 2). Today the user has to cut the trace by
hand in Paraver.

Step 4: orchestration indicators
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The assessment explains the low Orchestration Efficiency at small batch
sizes with the kernel launches. The nsys2prv traces have what is needed:
the CUDA calls on the host threads (event 63000000, values such as
``cudaLaunchKernel``, ``cudaGraphLaunch``), the kernels on the streams, the
communication lines from each launch to its kernel, and the Correlation ID
(event 9200).

* **Kernels in flight**: number of kernels launched and not finished, as a
  function of time; report its average and the % of the time the queue is
  empty while the host is running (slide 33: "queue builds and drains",
  "unable to fill the queue").
* **Inter-launch time**: time between consecutive kernel launch calls of a
  host thread, with the **kernel duration**; report median and mean of both
  and the **% of kernels (and of kernel time) shorter than the median
  inter-launch time** (slide 37, "twilight zone"). When kernels are shorter
  than the inter-launch time, the device waits for the host and the
  Orchestration Efficiency falls.
* **Host time split**: % of the host time in the framework (outside CUDA
  calls), in launch calls, in synchronization and memory calls, and in
  graph calls (slide 45: 86.95 % framework, 12.05 % launches).
* **CUDA graphs**: number of graph instantiations and launches, and kernels
  per graph launch (slides 44 to 55).

Where: Heterogeneous Model view, below the Device table, as indicators of
the Orchestration Efficiency; a Paraver cfg for the kernels-in-flight
timeline (deeper analysis in the analyzer).

Step 5: statistics per kernel and per class
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **Per kernel family** (families as in step 2): number of instances, % of
  kernel time, average duration, and the counters averaged over the time
  of the kernel (TC active, DRAM read/write, active SMs). The averages are
  approximate: the counters are sampled (every 100 µs in these traces) and
  not synchronized with the kernels (slide 27). Slide 66: these statistics
  "would be useful for kernel engineering".
* **Per class** (GEMM, attention, data reshuffle, other) by name patterns
  in a configurable file, with the same columns, compared across traces
  (slides 28 and 29).

Where: GPU Hardware Counters view and ``device_kernels.csv``.


Paraver views for GPU traces
----------------------------

A second result of the assessment, as important as the metrics, is the set
of Paraver views used to explain them. On GPUs the granularity is very fine
(kernels of a few µs to a few hundred µs, millions of them in a run), so a
plain timeline shows little: at the zoom of a full step every pixel holds
hundreds of kernels. The assessment uses three kinds of views that solve
this:

* **histograms** (2D analyzer with bins of duration), such as the kernel
  duration and the inter-launch time between 0 and 200 µs;
* **profiles per kernel** (2D analyzer with one row per kernel name and
  statistics as columns), such as the kernel signatures;
* **timelines sampled in windows** (for example the Parallel Efficiency
  every 250 µs), which turn the fine grain into a curve.

These views are hard to build by hand in Paraver (event codes that change
between nsys2prv versions, semantic functions, bins, colours), and they are
also hard to read when the trace is large. BasicAnalysis can provide them
in two ways:

1. **cfgs ready to open** in ``cfgs-report/``, rewritten for each trace
   with its event codes (as ``nsys2prvevents.py`` does today for the metric
   cfgs), opened from the report and from the analyzer (Phase 3 of
   ``desktop_app.rst``), next to the metric they explain;
2. **the histograms and profiles as plots** in the report and the
   analyzer: BasicAnalysis runs the 2D analyzer of the cfg with paramedir
   and plots the result (zoomable in the analyzer, log scale for
   durations), so the analyst sees the distribution without opening the
   trace, and opens Paraver only to go to the time intervals.

Views of the assessment
~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 30 12 34 10 14

   * - View
     - Kind
     - Explains
     - Slides
     - BasicAnalysis
   * - NVTX ranges (structure: iterations, prefill, decode)
     - timeline
     - phases; step 3 (regions)
     - 10–12
     - new
   * - CUDA calls on the host and kernels on the streams, with the
       launch → kernel lines
     - timeline
     - Orchestration: who waits for whom
     - 10, 33–36, 54
     - new (our cfgs give only numbers)
   * - Kernels coloured by name
     - timeline
     - structure, different kernels per case
     - 10–12, 27
     - new
   * - Tensor core active, DRAM read and write BW, active SMs, SM issue
       rate
     - timelines
     - Computation; GPU Hardware Counters view
     - 10, 30, 58
     - new (Jesús has a cfg)
   * - Parallel Efficiency every 250 µs
     - sampled timeline
     - where the Device Parallel Efficiency is lost
     - 10–12, 33–36
     - new
   * - Kernels in flight
     - timeline
     - Orchestration; step 4
     - 33–36, 45–46
     - new
   * - Kernel duration
     - timeline
     - Orchestration (short kernels)
     - 33–36
     - new
   * - **Histogram of kernel duration** (0–200 µs)
     - histogram
     - Orchestration and Computation; step 4
     - 37–38
     - new
   * - **Histogram of inter-launch time** (0–200 µs)
     - histogram
     - Orchestration ("twilight zone"); step 4
     - 37–39
     - new
   * - Histogram of GEMM duration coloured by kernel
     - 3D histogram
     - different GEMM kernels per model and batch size
     - 37
     - new
   * - **Kernel signatures**: instances, average duration, TC active,
       read/write BW, active SMs per kernel
     - profile
     - Computation; step 5
     - 27, 61
     - new (family table on the device-scalability branch)
   * - Kernel classes (GEMM, attention, reshuffle, other)
     - profile + plot
     - Computation; step 5
     - 28–29
     - new
   * - Graph creation/deletion, graph launch, graph ID
     - timelines
     - CUDA graphs; step 4
     - 54
     - new
   * - TALP Device and GPU profiles (useful and data movement per GPU)
     - profile
     - the Device model itself
     - 73
     - computed (Jesús has a cfg)

Proposal
~~~~~~~~

* Each step of the proposal adds the views it relies on: step 3 the NVTX
  ranges; step 4 the calls and kernels, kernels in flight, kernel duration,
  the two histograms, Parallel Efficiency every 250 µs and the graph views;
  step 5 the kernel signatures, the kernel classes and the GEMM histogram;
  the counter timelines go with step 1.
* The **histograms of kernel duration and inter-launch time** and the
  **kernel signatures** are also plotted in the report (GPU views), as they
  are the views that Paraver shows worst at GPU granularity.
* The cfgs are written for nsys2prv and for Extrae CUDA/HIP traces (their
  event codes differ), and are listed in the deeper-analysis actions of the
  metric they explain (``definitions.yaml`` ``next_steps``), so the
  analyzer can open them.
* Start from Jesús's cfgs (``hwc_counters_app_level.cfg``,
  ``aggregated_metric_per_phase.cfg``, ``TALP_model_D_and_G_profiles.cfg``
  and its Extrae version), and ask him for the cfgs of the histograms,
  kernels in flight and kernel signatures.


Open questions (for Jesús)
--------------------------

1. How are the *Averages* normalized: over the elapsed time, the kernel
   time, or GR Active? (This is his email 3, still open.)
2. Decode: is it the full step without the TTFT range, or a range of its
   own?
3. The name patterns of the kernel classes (GEMM, attention, reshuffle).
4. Which statistic of the inter-launch time does he want (median, mean,
   histogram)?
5. Can he share the traces of the 12 cases of slide 15, to validate step 1
   against his numbers? (We have Width bs=1 and bs=256, eager.)
6. Slide 15, vLLM Depth bs=1: Time based efficiency 2.995 or 2.311?
7. Can he share the cfgs of the views of the assessment (histograms of
   kernel duration and inter-launch time, kernels in flight, Parallel
   Efficiency every 250 µs, kernel signatures, graphs)?


Validation
----------

* Step 1: the 12 cases of slide 15 (or the vLLM Width traces we have)
  against his table; the throughput speedup against the tokens per second
  of the benchmark (slide 8).
* Step 3: the decode values against slides 23 and 48.
* Step 4: slide 45 (86.95 % / 12.05 %) and the queue length 8.2 of slide 33.
* Views: each cfg opened in Paraver on the vLLM traces shows the same
  picture as the slide it comes from.
* All steps: also an Extrae CUDA trace (CloverLeaf) for the parts that do
  not depend on nsys2prv, and no change for traces without GPU.
