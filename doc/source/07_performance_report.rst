Performance Report
==================

BasicAnalysis generates an interactive performance report that organizes the
analysis into complementary views. Each view addresses a different question
about the application's performance and helps progressively narrow down the
factors responsible for efficiency loss.

The report is intended to support a hierarchical analysis workflow. Start with
the Execution Overview to verify the analyzed configurations, then use the
Runtime Model to identify the main sources of efficiency loss. For hybrid
applications, its Outer and Inner levels give a more detailed view of each
parallel runtime, while the Heterogeneous Model identifies where accelerator-related
inefficiencies manifest. For *nsys2prv* traces the report does not show the
Runtime Model, and the Heterogeneous Model is the starting point of the
analysis (see :doc:`06_metrics`). For *nsys2prv* traces with GPU metrics, GPU Hardware
Counters shows how the GPU resources are exercised while the device is
active. I/O Analysis provides a complementary view of the weight of File I/O
and of its Data Access and File Management components. Finally, the Scaling view shows
how performance and efficiency factors evolve across the analyzed
configurations.

Throughout this workflow, Metric Details provides contextual guidance to
help interpret the reported metrics and continue the performance diagnosis.

These views are complementary and may use different analytical scopes. Not all
metrics shown in the report belong to the same multiplicative efficiency model.

The following sections describe the report interface, the purpose of each
analysis view, and the functionality available to support the performance
analysis.


Report Interface
----------------

The BasicAnalysis performance report is organized around the following primary
analysis views, shown when they apply to the analyzed traces:

* **Execution Overview**
* **Runtime Model**: the model of the parallel runtime of the application,
  for example *MPI*, *OpenMP*, or *CUDA*, or *Hybrid (MPI+X)* when the
  application combines MPI with a second runtime (MPI+OpenMP, MPI+CUDA,
  MPI+HIP). Not shown for *nsys2prv* traces, whose model is the
  Heterogeneous Model
* **Heterogeneous Model** (formerly *Host/Device Model*), for accelerator
  applications
* **Complementary Metrics** (*nsys2prv* traces: GPU hardware counters when
  the trace has GPU metrics, kernel time, Host time split)
* **I/O Analysis**
* **Scaling**

Use the navigation bar shown in
:numref:`fig-report-report-main-navigation` to move between the different
report views.

.. _fig-report-report-main-navigation:

.. figure:: images/report-main-navigation.png
   :width: 90%
   :align: center
   :alt: BasicAnalysis performance report main navigation

   Performance report navigation.

For hybrid applications, the Outer (MPI) and Inner (X) levels of the Hybrid
model are opened from the **Hybrid levels** selector of the Runtime Model
rather than as separate primary views.

The first column of every efficiency table names the model or level of that
table, for example *Application*, *Hybrid (MPI+CUDA)*, *Outer (MPI)*,
*Device*, or *Host*. The other columns are the analyzed configurations. For
GPU applications the configuration is given as processes × GPUs per process,
for example ``4 × 1 GPU``, in every table, as in the standard output, the
CSV files, and the static plots; the GPU streams are listed in the
Execution Overview. When the GPUs are shared by the processes, the label gives
both totals, for example ``8 (4 GPUs)``.

Metric values in the interactive efficiency tables can be clicked to open the
**Metric Details** view. This view provides the metric definition,
interpretation of the observed value, and recommended next diagnostic steps.
The Metric Details functionality is described later in this chapter.

The Execution Overview starts with the note **How to use this report**, and
the analytical views with the note **How to read this view**, which also
recalls how to open the Metric Details. The notes are collapsed by default;
click the title to expand them.

The controls on the right side of the navigation bar provide access to the
complementary split view and to the report export functions. These features
are also described later in this chapter.


.. _sec:report-thresholds:

Efficiency thresholds
~~~~~~~~~~~~~~~~~~~~~

Each view with efficiency tables shows the **Efficiency interpretation**
scale with its thresholds: Critical, Attention, and Good. Below the scale,
the **Thresholds** slider has two handles: the left one is the Critical
threshold (values below it are Critical) and the right one the Good
threshold (values from it are Good). The colored bands of the slider show
the three ranges, and each handle shows its value. Moving a handle changes
the thresholds of that view: its efficiency tables, its scale, and the
interpretation in Metric Details of its values follow the new values while
the handle moves. The handles can also be moved with the keyboard (Tab to
select a handle, then the arrow keys, in steps of 0.5%). The handles cannot
cross: the Critical threshold stays below the Good threshold.

Each view keeps its own thresholds, because each view analyzes a different
performance model: changing the thresholds of the Heterogeneous Model, for
example, does not change the colors of the Runtime Model.

The browser remembers the thresholds of each view for that report, and a
note under the scale shows that the view uses custom thresholds, so that
they are not mistaken for the thresholds of the report. **Reset** restores
the thresholds the report was generated with: 60% and 85%, or those given
with ``--thresholds`` (see :doc:`03_running_basicanalysis`). The thresholds
of the report are the ones to share: another person opening the report sees
them, not the ones chosen in your browser.

Tables exported as PNG images use the colors shown in their view. The
printed report and the static figures written by BasicAnalysis use the
thresholds of the report.


Execution Overview
------------------

The **Execution Overview**, shown in
:numref:`fig-report-execution-overview`, is the starting point of the analysis.
It summarizes the execution configuration and general performance
characteristics of the analyzed traces.

.. _fig-report-execution-overview:

.. figure:: images/report-execution-overview.png
   :width: 75%
   :align: center
   :alt: BasicAnalysis Execution Overview

   Execution Overview.

Before interpreting efficiency metrics, verify that the reported trace
configuration corresponds to the intended experiment. When all the traces
have the same trace mode (for example *Detailed*, or *nsys2prv*), it is shown
once above the table; a **Trace mode** column appears only when the analyzed
traces have different modes. In particular, check the
programming model, parallel resources, and accelerator configuration when
applicable. The tables give only the values that cannot be computed from the
others: the parallel units (MPI ranks × threads or streams per rank, used in
the column headers of the efficiency tables), the number of GPU streams
(MPI ranks × Streams/rank) and the GPU streams per node (GPUs/node ×
Streams/GPU) are not repeated. When a value is not the same for all the
processes, nodes or GPUs (for example a different number of GPU streams per
process, or of threads per MPI rank, as given in the trace header), it is
shown as the mean, marked *(mean)*: the mean times the number of processes,
nodes or GPUs is the total.

The General Metrics table provides the main execution quantities used to
compare the analyzed configurations, including elapsed time, Speedup,
Efficiency, IPC, and processor frequency when available:

* with a user-defined workload (``--workload``), Efficiency and Speedup are
  shown twice: the traditional values, from the elapsed times and the
  resources only, and the **Workload-adjusted** values, which use the
  workload ratio (see :doc:`06_metrics`);
* in GPU traces, IPC and frequency are given separately for the Host and the
  Device: **Host average IPC** and **Host average frequency**, from the CPU
  hardware counters of the Host threads (Extrae traces), and **Device average
  frequency**, the GPC clock of the GPU hardware counters (nsys2prv traces
  with GPU metrics), averaged while the GPU is active. There is no Device
  IPC: the GPU metrics recorded by Nsight Systems have no instruction
  counter.

When several execution configurations are analyzed, these values provide an
initial indication of whether application performance improves as resources
increase. The detailed efficiency and scaling views should then be used to
identify which factors explain the observed behavior.


Runtime Model
-------------

The **Runtime Model** view, shown in
:numref:`fig-report-parallel-runtime-model`, identifies the performance factors
and parallel runtimes contributing to efficiency loss.

.. _fig-report-parallel-runtime-model:

.. figure:: images/report-parallel-runtime-model.png
   :width: 85%
   :align: center
   :alt: BasicAnalysis Runtime Model

   Runtime Model view.

Start with **Global Efficiency** in the *Application* table and follow its
child metrics toward the lowest-efficiency factors. Global Efficiency
separates losses associated with Parallel Efficiency from changes in
Computation Scalability.

With a single parallel runtime, the view shows only the model of that runtime,
for example the *MPI* table with its Load Balance and Communication
Efficiency.

When the application combines MPI with a second runtime, the view shows the
**Hybrid (MPI+X)** model, for example *Hybrid (MPI+CUDA)*, which decomposes
Parallel Efficiency across the two runtimes: the **Outer** level is MPI and
the **Inner** level is the second runtime X.

The model can therefore be read in two complementary ways:

* **by performance factor**, following Global Efficiency toward Parallel
  Efficiency, Load Balance, Communication Efficiency, and Computation
  Scalability; or
* **by runtime**, comparing the contributions of the Outer (MPI) and Inner
  (X) levels.

The performance-factor hierarchy identifies what type of efficiency loss is
present, while the runtime decomposition helps determine which parallel
runtime contributes to the observed loss.

In the interactive report, metric values are selectable. Clicking a metric
value opens its definition, interpretation, and recommended next diagnostic
step.


Outer and Inner Levels
----------------------

When a level of the Hybrid model requires closer investigation, select it
from the **Hybrid levels** selector: **Outer (MPI)** or **Inner (X)**, for
example **Inner (CUDA)**. A split view opens, displaying the metrics of the
selected level while keeping the Runtime Model visible for context. For
MPI+OpenMP applications, the selector also offers **OpenMP runtime**, with
the isolated OpenMP metrics. An example for the OpenMP parallel runtime is
shown in :numref:`fig-report-runtime-analysis`.

.. _fig-report-runtime-analysis:

.. figure:: images/report-runtime-analysis.png
   :width: 90%
   :align: center
   :alt: BasicAnalysis runtime-specific analysis

   Runtime-specific analysis.

The selected level opens in the detailed-analysis panel while the Runtime
Model remains visible for context.

The available metrics depend on the programming model. For example:

* **Outer (MPI)** examines MPI Load Balance and Communication Efficiency,
  including Serialization and Transfer Efficiency when available.
* **Inner (X)** displays the contribution of the second runtime (OpenMP,
  CUDA, or HIP) derived from the Hybrid model.
* **OpenMP runtime** provides the isolated OpenMP Serial, Load Balance, and
  Scheduling efficiencies. These are measured directly on the OpenMP
  runtime, not derived from the Hybrid model, so their values differ from the
  Inner (OpenMP) level.

The levels are intended to explain the runtime contributions identified in
the Runtime Model. Their metrics may therefore use a different analytical
scope from the application-level metrics.


Heterogeneous Model
-------------------

For accelerator applications, the **Heterogeneous Model** view provides
a complementary analysis of where performance inefficiencies manifest by
separating the execution into **Device** and **Host** domains, following the
TALP model. The Device metrics are shown first.

.. _fig-report-execution-domains:

.. figure:: images/report-execution-domains_1.png
   :width: 80%
   :align: center
   :alt: BasicAnalysis Heterogeneous Model view

   Heterogeneous Model: Host and Device metrics.

:numref:`fig-report-execution-domains` shows an example of the Heterogeneous
Model.

The Device domain characterizes accelerator execution through Device Parallel
Efficiency and its Load Balance, Communication, and Orchestration components,
together with Device Computation Scalability.

The Host domain characterizes CPU-side execution, including Host Parallel
Efficiency, accelerator offload behavior, and Host Computation Scalability.

For Device metrics, GPU stream activity is first mapped and flattened to the
corresponding physical devices. Consequently, the Device analysis represents
physical accelerator activity rather than treating individual GPU streams as
independent parallel execution units.

Host and Device are complementary execution domains and are **not** components
of a common multiplicative efficiency model. Therefore, Host Global Efficiency
and Device Global Efficiency must be interpreted independently and must not be
multiplied to obtain the application Global Efficiency.

Use the Runtime Model to determine **which runtime contributes to the
efficiency loss**, and the Heterogeneous Model view to determine **where
accelerator-related inefficiencies manifest**.

A low Host or Device metric identifies where a performance loss becomes
visible. Detailed runtime or trace analysis may still be required to determine
the underlying cause.


.. _complementary-metrics-view:

Complementary Metrics
---------------------

The **Complementary Metrics** view gathers the metrics next to the
Heterogeneous Model, for *nsys2prv* and Extrae GPU traces. It complements
the Device metrics of the Heterogeneous Model, which characterize how
effectively the accelerator is kept supplied with useful work over the
execution. The sections follow the order of the analysis: first the
**times** (kernels, transfers, Host calls), then, with GPU hardware
counters, **how the GPU units are used** (run averages, operation counts,
and utilization during the active periods). Each section has a title that
says what it shows; the Metric Details of each value explain how to read
it. Only the sections with values are shown, in this order:

.. list-table:: Sections of the Complementary Metrics view
   :header-rows: 1
   :widths: 40 15 15

   * - Section
     - Extrae
     - *nsys2prv*
   * - Kernel Time and Profiling
     - ✓
     - ✓ (no grid and block sizes)
   * - Kernel Scalability (several executions)
     - ✓
     - ✓
   * - Kernel Distribution Across Devices
     - ✓
     - ✓
   * - Device Communication and Transfers
     - transfers
     - operations
   * - GPU Orchestration (MPI executions)
     - ✓
     -
   * - Host Runtime Activity
     - ✓
     - ✓
   * - Average Microarchitectural Resource Utilization
     -
     - ✓ (counters)
   * - Algorithmic Operation Counts (Normalized) (several executions)
     -
     - ✓ (counters)
   * - Microarchitectural Resource Utilization During Active Periods
     -
     - ✓ (counters)

Extrae traces do not have GPU hardware counters yet, so sections 7 to 9 are
shown only for *nsys2prv* traces with GPU metrics.

.. _fig-report-gpu-hardware-counters:

.. figure:: images/report-gpu-hardware-counters.png
   :width: 70%
   :align: center
   :alt: BasicAnalysis Complementary Metrics view: Kernel Time and Profiling with the Kernel Launch Configuration

   Complementary Metrics (vLLM Llama-3.1-Minitron-4B Width, batch size 1
   and 256, ``--workload 1,256``, *nsys2prv* traces): Kernel Time and
   Profiling, with the kernel time by duration and the Kernel Launch
   Configuration.

.. _fig-report-complementary-sm-host:

.. figure:: images/report-complementary-sm-host.png
   :width: 70%
   :align: center
   :alt: BasicAnalysis Complementary Metrics view: Host Runtime Activity

   Complementary Metrics (same executions): Host Runtime Activity, the Host
   time split with the CUDA call breakdown (collapsed).

The view, shown in :numref:`fig-report-gpu-hardware-counters` and
:numref:`fig-report-complementary-sm-host`, includes:

1. **Kernel Time and Profiling**: the time the GPUs run kernels, the
   kernel launches, the mean kernel duration, the kernel
   concurrency per GPU, the streams of each process that run kernels (and
   how often two or more run at once), a bar of the kernel time by kernel
   duration, and the **Kernel Launch Configuration**: the kernels with the
   most kernel time, their launches, mean and minimum–maximum duration, and
   in Extrae traces the grid and block sizes (all of them in
   ``kernel_launch_config.csv``). In *nsys2prv* traces the kernel executions
   are read from the kernel events of the GPU streams in the ``.prv`` (start
   and end of each execution; the records are not always in time order and
   kernels of a stream can overlap, so each start is paired with the next
   end of its stream); the Kernel Concurrency can then be slightly above 1.
2. **Kernel Scalability** (several executions): the Workload Ratio, the
   Kernel Time Ratio, the Kernel Launches Ratio and the Mean Kernel
   Duration Ratio (× the reference), and the
   **Per-Kernel Scaling** table: each kernel compared with the reference,
   with the kernels that add the most kernel time first (all of them in
   ``kernel_scaling.csv``). Read each ratio against the Workload Ratio:
   equal, the work grows as the workload; lower, it is amortized; higher,
   each unit of workload needs more. With weak scaling, a **Scalability**
   selector also shows the Device Computation Scalability (unscaled), the
   measured kernel time only; with a user-defined workload it is the
   **Device (traditional)** table of the Heterogeneous Model.
3. **Kernel Distribution Across Devices**: the processes
   per GPU, the mean and maximum kernel-active time per GPU (their ratio is
   the Device Load Balance), the balance of the launches and the spread of
   the mean kernel duration, with a table per execution of each GPU.
4. **Device Communication and Transfers**: first, for both trace types,
   the GPU Busy time (compute kernels or communication), the
   **Communication Time Outside Compute Kernels** :math:`D = B - G` (the
   time that lowers the Device Communication Efficiency), and :math:`D`
   relative to three bases: the **GPU time** :math:`D/(N \cdot T)`, the
   **GPU busy time** :math:`D/(G+D)` and the **compute kernel time**
   :math:`D/G`. A communication that is a small share of the elapsed time
   can still be large next to the computation of the GPUs, and that is what
   lowers the factor. For example, in the ring benchmark (*nsys2prv*, 4, 8
   and 16 GPUs) the communication outside compute kernels is 70.8%, 505%
   and 644% of the compute kernel time, consistent with Device Communication
   Efficiency 59.1%, 16.7% and 13.6%; in CloverLeaf (Extrae, CUDA) it stays
   below 0.3% of the compute kernel time. In Extrae traces, then the
   transfers between the Host and the GPUs in each direction (number,
   volume, mean size, share below 2 KB), with the Transfer Time Ratio for
   several executions. In *nsys2prv* traces, then the
   operations that the Heterogeneous Model counts as Device communication,
   one row per name: NCCL kernels (``ncclDevKernel_SendRecv``,
   ``ncclDevKernel_AllReduce_...``), memory copies and memset, and the
   kernels given with ``--comm-kernels``. A stacked bar per execution shows
   the time of the operations in % of the GPU time (GPUs × elapsed time),
   one colour per operation with at least 1% (the others in one grey
   segment; hover a segment for the calls per GPU and the mean duration).
   Below, the table gives for each execution the operations per GPU, their
   mean duration (µs) and their % of the GPU time. Read the operations per GPU against what
   the application does, and the mean duration across executions: more
   operations per GPU and slower operations both lower the Device
   Communication Efficiency (see :ref:`gpu-assessment-indicators`).
5. **GPU Orchestration** (Extrae MPI executions): whether the GPU streams
   of a process run kernels while its Host is in MPI (No Kernel Running
   During Host MPI; Host in MPI While No Kernel Runs), the kernel launches
   per MPI call and the mean Host time between MPI calls. Host MPI time with
   idle GPUs lowers the Device Orchestration Efficiency, not the Device
   Communication Efficiency.
6. **Host Runtime Activity**: whether the host is
   computing, launching, waiting or copying (in Extrae traces, also in MPI). The time of the Host units
   outside CUDA calls and in each group of CUDA calls, as a stacked bar per execution (the
   colours identify the parts, they do not rate them; hover a segment for
   its value) above the table with the values. Below, the expandable **CUDA
   call breakdown** lists the calls with the largest share of the Host time,
   with the number of calls and their mean duration (see
   :ref:`gpu-assessment-indicators`); it is open in the printable report.
   Its buttons copy, for each execution, the command that opens the trace in
   Paraver with the view ``cfgs-report/<trace>.cuda_calls_by_name.cfg``
   (timeline of the Host threads with one colour per CUDA call, and the
   table of the time in each call). At full zoom, each pixel of the timeline
   covers milliseconds and takes the colour of any call inside it, so
   frequent short calls fill the timeline even when most of the time is
   outside CUDA calls. For example, the vLLM inference with batch size 1
   makes about 280,000 CUDA calls in 3.1 s: every pixel has a call, while
   the calls take only 13.8% of the Host time. Zoom in to see the gaps, and
   read the time in the table of the view. The host threads that are not Host units
   are not shown in the report; they are listed in the standard output.

7. **Average Microarchitectural Resource Utilization** (GPU hardware
   counters): run averages over the execution: GPU Active (a consistency
   check with the kernel events), Achieved Occupancy (run average, not per
   kernel) and GPC Clock.
8. **Algorithmic Operation Counts (Normalized)** (GPU hardware counters,
   several executions; see :ref:`gpu-assessment-indicators`): whether the
   work measured by the counters grows as the workload, less or more. Two
   views chosen with a selector. **Ratios** (default): how many times the
   work of the reference each execution does (×): Workload Ratio, SM Issue
   Activity Ratio, Tensor Core Activity Ratio, DRAM Read and Write Volume
   Ratio, read against the Workload Ratio and the Kernel Time Ratio of
   section 2. **Scalability** (%): the scalability of each counter
   (Workload Ratio / ratio).
9. **Microarchitectural Resource Utilization During Active Periods** (GPU
   hardware counters): which units the kernels stress. For
   each unit, the activity relative to kernel time (integral / kernel time)
   and relative to GPU activity (integral / GR Active integral), in % of its
   cycles (compute: SM Issue Activity, Tensor Core
   Activity) or of the peak sustained DRAM bandwidth (memory: DRAM Read and
   Write Bandwidth). The counters are sampled for the whole GPU, so they
   also count the communication kernels (NCCL, ``--comm-kernels``), which
   are not in the kernel time: read the values relative to kernel time when
   the Communication Time Outside Compute Kernels (section 4) is small. A
   third row, **during compute kernels only (estimate)**, keeps only the
   counter samples (100 µs by default) in which compute kernels take at
   least 95% of the kernel-busy time, and divides each counter by GR Active
   in those samples. The row *Compute kernel time in samples without
   communication kernels* gives the share of the compute kernel time the
   estimate is based on. The estimate is Non-Avail when that share is below
   10%, or when GR Active and the kernel-busy time of the samples differ by
   more than 10 points on average (counters and kernel events out of step).
   Without communication kernels it equals the value relative to GPU
   activity. Example, ring on 4 GPUs (57% of the GPU time in compute
   kernels, 40% in NCCL kernels only): SM Issue Activity 13.5% relative to
   kernel time, 7.8% relative to GPU activity, 14.2% during compute kernels
   only (41% of the compute kernel time); Tensor Core Activity 55.3%, 32.2%
   and 66.8%. On 16 GPUs only 1.6% of the compute kernel time is in samples
   without NCCL kernels, so there is no estimate. A selector shows all the
   normalizations (default), only kernel time (with the estimate) or only
   GPU activity. The row of SM Issue Activity relative to GPU activity is
   SM Utilization. DRAM values above 100% can come from copy-engine
   transfers outside compute activity.
   Below, the **SM Utilization Efficiency**: SM Utilization, the degree to which the
   SMs issue instructions while the GPU is active (not a fraction of the peak instruction
   throughput), and its factors **SM Coverage** (are the available SMs given
   work?) and **SM Issue Efficiency** (in what fraction of the cycles of the
   active SMs is an instruction issued, or do their warps wait?). They use
   the same efficiency colour scale as the other views. The collapsible
   **Diagnostic path** (click it to show it; open in the printable report)
   summarizes the diagnostic workflow of
   :ref:`gpu-hardware-counter-metrics` (SM Coverage, then SM Issue
   Efficiency, explained with Achieved Occupancy and the DRAM bandwidth, and
   finally Tensor Core Activity and the GPC Clock as context) to formulate
   hypotheses to investigate in the trace with Paraver, not to assign a root
   cause. With several executions, the subsection **SM Utilization Trends**
   plots SM Utilization and its factors per execution.

With GPU hardware
counters, the collapsible **Analysis focus** at the end of the view
summarizes how the counters are sampled and normalized (relative to kernel
time and relative to GPU activity), what GR Active includes, and where the
Host time comes from. The indicators are not efficiencies: a higher value is not
necessarily better, so they are shown in a single neutral colour, and their
Metric Details explain how to read each indicator and what low and high
values mean, instead of giving an efficiency verdict. The printable report
has the same sections without the selectors: it shows both normalizations
and the ratios.

The Metric Details of Host Parallel Efficiency, Device Offload Efficiency,
Device Load Balance, Device Orchestration Efficiency, Device Communication
Efficiency and Device Computation Scalability, opened from the
Heterogeneous Model, end with **Complementary evidence**: the sections of
this view with the evidence of the factor and what to look for there, with
links that open each section. They are evidence to formulate hypotheses,
not a decomposition of the factor.

As in the other views, click any value to open its Metric Details.

The hardware counter values in the rows *Relative to GPU activity* are
divided by the GR Active integral; GPU Active itself is averaged over the
execution time. They are not part of the multiplicative efficiency model and are
not valid per kernel. See :ref:`gpu-hardware-counter-metrics` for their
definitions.


I/O Analysis
------------

The **I/O Analysis** view provides a complementary characterization of the
File I/O (POSIX, ANSI C, and MPI-IO calls) captured in the analyzed traces.

.. _fig-report-io-analysis:

.. figure:: images/report-io-analysis.png
   :width: 90%
   :align: center
   :alt: BasicAnalysis I/O efficiency table

   Efficiency table of the I/O Analysis view for five executions with
   112 MPI processes and different I/O chunk sizes.

The **I/O Analysis** view is shown in
:numref:`fig-report-io-analysis`. Its efficiency table starts with **Global
I/O Efficiency**, the I/O cost on the critical path of the
execution, which is the product of:

* **I/O Efficiency**, the time spent in I/O, itself the product of **Data
  Access Efficiency** (read and write calls) and **File Management
  Efficiency** (open, close, seek, and control calls); and
* **I/O Load Balance**, the waiting caused by an uneven distribution of the
  I/O time across the units.

The lowest factor identifies the aspect of the I/O to investigate. The I/O
efficiencies use the same thresholds as the other efficiencies, unless
others are set for them in ``metrics/definitions.yaml`` (see :ref:`I/O
Efficiency <io-efficiency-thresholds>`); the efficiency scale of the view
shows the thresholds in use.

With several executions, the **I/O Efficiency Trends** plot follows the
efficiency table. Below them, the **I/O diagnostics** are shown in four
cards, in reading order. Each card starts with a short note on how to read
it and shows the diagnostics as plots, one bar per execution; hovering over
a bar shows its value, and the **Values** link under each plot opens the
table of the plotted values:

* **Where is the I/O time spent?** The share of the I/O time of each call
  (read and write, the Data Access calls, and open, close, seek, and
  control, the File Management calls) and, when an execution uses MPI-IO,
  of each API, as one stacked bar per execution. Then the average and
  maximum I/O time fractions, the participation, and the load balance of
  Data Access, read, write, File Management, and open.
* **Which calls take the time?** The time, number of operations, and mean
  duration (logarithmic scale) of each kind of call, and the share of
  redundant seeks (seeks to the position the descriptor already has).
* **What requests are made?** The volume and the mean request size
  (logarithmic scale) of the read and write calls; the request-size
  coverage is in the values. The *request-size histograms* below show, for
  the calls of every API (POSIX, ANSI C, and MPI-IO), the share of the
  requests (top panel) and of the time (bottom panel) in each power-of-two
  size interval. Compare the two panels: an interval with few requests and
  much of the time holds the expensive requests. Hovering over a bar shows
  the number of requests, the time, and the bytes. See
  :ref:`requests <io-request-sizes>`. Above the *access pattern* plots, a
  legend explains each class with the color of its bars. The plots show, for
  the reads and the writes of the POSIX and ANSI C calls to regular files,
  the share of the requests, of the bytes, and of the time that are
  consecutive, strided, forward, backward, first, or with an unknown
  offset, as one stacked bar per execution and quantity; the values add the
  volume in consecutive requests, the volume re-accessed, and the offset
  coverage. See :ref:`access pattern <io-access-pattern>`.
* **Which files are accessed?** A table with the files accessed, maximum
  processes per file, volume moved by the main process of each file, and
  file-name coverage. Then, for each execution, the I/O time of the ten
  files with the most I/O time (POSIX and ANSI C calls), split into read,
  write, and the other calls, with the share of the bytes moved by the main
  process of the file at the end of each bar. The last bar collects the
  calls on descriptors without an open in the trace. Hovering over a bar
  shows the full path, the processes, the bytes read and written, and the
  share of the bytes read and written in consecutive requests (the access
  pattern of the file; also in the values); all the files are in
  ``io_files.csv``. See :ref:`files <io-files>` and :ref:`access pattern
  <io-access-pattern>`.

The printable report shows the plots without the tables of values.
These values are not efficiencies, so they have no color scale; rows of
calls or APIs that no execution uses are omitted. The same diagnostics are
written to ``io_metrics.csv``; see :ref:`I/O diagnostics <io-diagnostics>`.
The standard output shows only the I/O efficiencies, followed by a message
pointing to this view and to the ``io_*.csv`` files.

The I/O metrics are reported independently from the hierarchical
performance-efficiency model and must not be interpreted as additional
multiplicative components of Global Efficiency, Parallel Efficiency, or
Computation Scalability. When no File I/O is detected, they are reported as
``Non-Avail``.

Use the I/O Analysis view when File I/O represents a relevant fraction of the
execution or when the distribution of I/O activity requires further
investigation. Detailed trace analysis or specialized I/O tools may be required
to determine the underlying cause of an observed I/O limitation.


Scaling
-------

The **Scaling** view analyzes how performance and efficiency factors evolve
across the analyzed execution configurations.

:numref:`fig-report-scaling-performance` shows the first part of the Scaling
view, which reports the detected and selected scaling model and compares the
measured Speedup and Efficiency with their ideal behavior.

When a workload is given (``--workload``, ``--host-workload``,
``--device-workload``), or the analysis has Host and Device domains, the
**Scaling model** is a table with one row per level: **Application**
(Speedup, Efficiency, and, with a single domain, the scalability metrics),
**Host**, and **Device**. Each row gives the scaling used (user-defined
workload, weak scaling with the resource of its ratio, or strong scaling),
how it was chosen, and the ratio of each trace. Weak scaling is shown only
when it was detected or forced for that level. In the efficiency tables,
the metrics computed with a workload ratio are marked with a warning sign, whose
tooltip gives the option and the ratios. With a user-defined workload, the
Heterogeneous Model shows the **Device (traditional)** table, computed
without the workload ratio, above the **Device (workload-adjusted)** table;
the two differ only in Device Computation Scalability and Device Global
Efficiency (see :doc:`06_metrics`).

.. _fig-report-scaling-performance:

.. figure:: images/report-scaling-performance.png
   :width: 90%
   :align: center
   :alt: BasicAnalysis scaling model, speedup, and efficiency plots

   Scaling model and performance trends.

The remaining plots show how the efficiency hierarchy and complementary
runtime/domain metrics evolve across configurations.
:numref:`fig-report-scaling-metrics` shows an example of one of these metric
trends.

.. _fig-report-scaling-metrics:

.. figure:: images/report-scaling-metrics.png
   :width: 90%
   :align: center
   :alt: BasicAnalysis efficiency-factor scaling trends

   Efficiency-factor scaling trends.

Depending on the programming model and the available performance data, these
can include:

* Global Efficiency, Parallel Efficiency, and Computation Scalability.
* Load Balance and Communication Efficiency.
* Computation Scalability and its available IPC, Instruction, and Frequency
  components.
* Runtime-specific Parallel Efficiency contributions.
* MPI Load Balance, Communication, Serialization, and Transfer Efficiency.
* Host metrics of the Heterogeneous Model.
* Device metrics of the Heterogeneous Model.
* I/O-related metrics when available.

Computation Scalability and its associated factors are evaluated relative to a
reference execution. A value of 100% indicates behavior equivalent to the
reference under the selected scaling model, values below 100% indicate
degradation, and values above 100% indicate improvement.

Other efficiency metrics shown in the Scaling view retain their own metric
definitions. Their trends should be interpreted by examining how the metric
value changes across configurations rather than assuming that every plotted
metric is normalized to the reference execution.

Use the trends to identify which factors degrade as the application scales. A
degrading metric identifies where the scalability loss becomes visible, but it
does not by itself establish the root cause. Further trace analysis may be
required to explain the observed behavior.


Metric Details
--------------

The interactive report provides additional information for each performance
metric through the **Metric Details** view. This information helps users
understand the meaning of a metric value and identify the next steps for
further performance analysis.

To open the Metric Details view, click a metric value in any of the interactive
efficiency tables. A dialog is displayed for the selected metric and execution,
as shown :numref:`fig-report-metrics-details`.

.. _fig-report-metrics-details:

.. figure:: images/report-metrics-details.png
   :align: center
   :width: 95%
   :alt: Metric Details view for Device Offload Efficiency

   Metric Details view for Device Offload Efficiency. The dialog provides the
   metric definition, interpretation of the selected value, and recommended
   next diagnostic steps.

The dialog identifies the metric, its analysis context, the selected execution,
and the corresponding metric value. It then provides:

* **Definition** -- explains what the metric measures from a performance-analysis
  perspective.

* **Interpretation** -- explains how to interpret the observed value. When
  applicable, the interpretation also accounts for the efficiency range
  associated with the value (for example, critical or low efficiency).

* **Next diagnostic step** -- recommends the subsequent analysis to investigate
  the performance factor represented by the metric, including related metrics
  or execution domains that should be examined.

The information presented in **Metric Details** is adapted to the selected
metric and its analysis context. This is particularly relevant for hybrid
applications, where the report distinguishes between application-level metrics,
contributions from the different parallel runtimes (Runtime Model), and
Host and Device metrics (Heterogeneous Model).


Comparing Complementary Views
-----------------------------

:numref:`fig-report-split-view` shows the split-view option, which allows two
analysis views to be displayed simultaneously.

.. _fig-report-split-view:

.. figure:: images/report-split-view.png
   :width: 100%
   :align: center
   :alt: BasicAnalysis complementary split-view analysis

   Complementary split-view analysis.

This is useful when evidence from two analytical perspectives should be
compared directly, for example:

* Runtime Model with Scaling;
* Runtime Model with Heterogeneous Model;
* Runtime Model with I/O Analysis;
* Heterogeneous Model with Scaling; or
* Execution Overview with a detailed analytical view.

The two views remain analytically independent. The split layout is intended to
facilitate comparison, not to imply that the metrics shown in both panels
belong to the same multiplicative model.


Exporting Report Content
------------------------

The export control provides several ways to save analysis results.

.. _fig-report-export-menu:

.. figure:: images/report-export-menu.png
   :width: 90%
   :align: center
   :alt: BasicAnalysis report export menu

   Report export menu.

Depending on the active analysis, efficiency tables can be exported as PNG
images. Multiple tables can also be exported together, and all available
efficiency tables can be saved in a ZIP archive. In the GPU Hardware
Counters view, the exported table includes the indicators below SM
Utilization and its factors. The exported tables keep the trace
identifiers of the columns (``[T1]``, ``[T2]``, ...), so that they can be
referenced in papers and slides.

The image is the table as shown in the report, without text below it. What
the columns are (for example *Columns: Processes × GPUs per process*) is
written in the PNG file as metadata, with the table title: the
``Description`` and ``Title`` fields, which image tools show (for example
``exiftool table.png``) but which are not drawn in the image.

Every table of the report views can also be saved as CSV, to reuse the values
in a spreadsheet or a script:

* the **Download CSV** button at the top left of a table saves that table;
* **All tables (CSV, ZIP)**, in the **Data** group of the export menu, saves
  every table of the report in one ZIP archive, one file per table, named
  after the view and the table (for example
  ``heterogeneous-model--execution-domains-device.csv``).

The efficiency values are written with six decimals, not rounded as in the
report, and without the ``%`` sign. Other cells are written as shown in the
report. The indentation of the metric hierarchy is kept as two spaces per
level, and a header that spans several columns is repeated in each of them.
The files are UTF-8 with a byte order mark, so that spreadsheets read the
``×`` and ``µ`` signs correctly. The table of Paraver commands of the
Execution Overview has no CSV button.

:numref:`fig-report-export-menu` shows the export menu in the Heterogeneous
Model view: PNG images of the efficiency tables, CSV files of all the tables,
the printable report and the assessment slides. The **Download CSV** button
of the Device table is at its top left.

**Assessment slides (PowerPoint)**, in the **Report** group of the export menu,
saves ``basicanalysis-assessment-slides.pptx``: the start of an assessment deck
on the POP assessment template, with the BasicAnalysis results placed as the
analysts use them in assessments, not the whole report:

* the title, *We need your help* and closing slides of the template, for the
  analyst to complete (report number, code, analyst);
* **Background**: the programming model and the configuration of each trace,
  with the fields of the template to complete (customer, code and version,
  input, software environment, hardware platform);
* **Scalability**: the speedup and efficiency plots, when there are several
  traces;
* **Efficiency metrics**: one slide per efficiency table of the report (the
  Runtime Model or the Heterogeneous Model tables, the GPU hardware counters,
  the I/O metrics), as the image of the PNG export, with room for comments
  beside it; what the columns are is in the speaker notes of the slide and
  in the alternative text of the image;
* **Detailed analysis based on eff. metrics** and **Conclusions and
  suggestions**, empty for the analyst.

The slides are those of the template itself: the template file is included in
the report, and the export fills its layouts (Title Only, Title and Content,
Section Header). The guidance slides and the internal slides of the template
are not included. The export is made in the browser, from the report as it is
shown, so the efficiency thresholds changed in the report are kept in the
table images. The template is ``assessment_templates/pop3.pptx`` in the
BasicAnalysis folder.

The complete report can be exported using **Print / Save as PDF**. This
generates the printable report from the current analysis data and opens the
browser print dialog, where the report can be saved as PDF.

PDF generation is therefore initiated explicitly from the interactive report;
BasicAnalysis does not automatically generate a PDF during normal execution.


.. _sec:report-programming-model-comparison:

Programming Model Comparison
----------------------------

When the analyzed traces use different programming models (see
:ref:`sec:comparing-programming-models`), the report is organized into tabs
instead of the views described above:

* **Programming Model Comparison**, which compares all the analyzed traces.
* One tab per programming model, for example **MPI**, **MPI+OpenMP**, or
  **MPI+CUDA**, with the complete report of the traces of that model.

.. _fig-report-programming-model-comparison:

.. figure:: images/report-programming-model-comparison.png
   :width: 100%
   :align: center
   :alt: BasicAnalysis Programming Model Comparison

   Programming Model Comparison of MPI, MPI+OpenMP, and MPI+CUDA executions.

When *nsys2prv* traces are compared with Extrae traces, the first tab is named
**Extrae and nsys2prv Comparison** and explains the differences between the
metrics of both tools.

The **Programming Model Comparison** tab contains:

* the programming models compared and the reference execution used for
  Speedup;
* the trace configuration and execution mapping of all the traces;
* general metrics: elapsed time, Speedup, average IPC, and average frequency;
* the efficiency metrics of each trace, organized as described in
  :ref:`sec:methodology-programming-model-comparison`; and
* I/O metrics, when File I/O activity is detected.

In the efficiency table, shown in
:numref:`fig-report-programming-model-comparison`, each column shows the
metrics of the programming model of the corresponding trace. Hatched cells
correspond to metrics that do not apply to that programming model, such as the
OpenMP metrics of an MPI+CUDA execution. Device metrics are grouped after the
Host metrics.

Metric values can be clicked to open **Metric Details**. Each value opens the
description of the metric of its own programming model. For example, in the
MPI Load Balance row, the value of an MPI execution describes Load Balance,
while the value of an MPI+CUDA execution describes the MPI Load Balance of the
Host.

Each programming-model tab contains the complete report of the traces of that
model, analyzed as an independent set: Execution Overview, Runtime Model,
Heterogeneous Model, I/O Analysis, and, when the tab contains several
traces, Scaling. The report of each tab is the same report that BasicAnalysis
generates when those traces are analyzed alone, and it provides its own
navigation, Metric Details, and export functions.

The **Print comparison** button prints the Programming Model Comparison tab
or saves it as PDF, in landscape pages. With more than eight traces, the
General metrics and Efficiency metrics tables are printed in parts of up to
eight traces, and each part repeats the Metric column. The report of each programming model is printed from its
own export menu.

A typical comparison starts in the Programming Model Comparison tab to
identify which implementation shows the largest efficiency losses and in which
factor, and continues in the tab of that programming model to analyze the
losses in detail.


Following the Analysis Workflow
-------------------------------

The report views are designed to be used together rather than as independent
analyses. A typical analysis follows this progression:

#. **Verify the executions** in the Execution Overview.
#. **Identify the dominant efficiency loss** using Global Efficiency and its
   hierarchy.
#. **Determine the responsible parallel runtime** using the Runtime Model.
#. **Explain the runtime contribution** using the Outer and Inner levels of
   the Hybrid model.
#. For accelerator applications, **identify where the inefficiency manifests**
   using the Host and Device metrics of the Heterogeneous Model.
#. When File I/O activity is relevant, **evaluate its weight and distribution**
   using I/O Analysis.
#. **Examine how the relevant factors evolve** across configurations in the
   Scaling view.
#. Use detailed trace analysis or specialized performance tools when additional
   evidence is required to determine the underlying cause.

This workflow is not strictly linear. The different views provide
complementary evidence and may use different analytical scopes.

The Execution Overview establishes the context of the experiment. The
hierarchical performance model identifies whether a significant performance
loss exists and which broad factor dominates. The Runtime Model and its
Outer and Inner levels attribute and explain parallel-runtime losses.
The Heterogeneous Model localizes accelerator-related inefficiencies to
the Device or Host side. I/O Analysis independently characterizes the contribution and
distribution of File I/O activity. Finally, the Scaling view shows how these
relevant performance characteristics evolve as the execution configuration
changes.

Together, these views progressively narrow the analysis from identifying a
performance problem to determining which factors, runtimes, execution domains,
or complementary activities should be investigated in greater detail.