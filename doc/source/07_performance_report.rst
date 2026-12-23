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
* **Complementary Metrics**, for GPU traces: one section per factor of the
  Heterogeneous Model, with the evidence that explains it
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


.. _sec:report-internet-access:

Using the report with and without internet
------------------------------------------

The report is one HTML file, ``basicanalysis_interactive_report.html``. It can
be copied or sent by e-mail, and opened with any recent browser with JavaScript
enabled. The results are always in the file. With internet access, or with the
export libraries described below, all its functions are available.

.. list-table:: Functions of the report without internet access.
   :header-rows: 1
   :widths: 56 22 22

   * - Function
     - Without the export libraries
     - With the export libraries
   * - Tables of every view, Metric Details, thresholds and split view
     - ✓
     - ✓
   * - Interactive plots (Scaling, Complementary Metrics and I/O Analysis),
       and the image of one plot with its camera button
     - ✓
     - ✓
   * - CSV file of one table, with its download icon
     - ✓
     - ✓
   * - **Print / Save as PDF**
     - ✓
     - ✓
   * - **Current efficiency table (PNG)**
     - –
     - ✓
   * - **All efficiency tables (ZIP)**
     - –
     - ✓
   * - **All tables (CSV, ZIP)**
     - –
     - ✓
   * - **Assessment slides (PowerPoint)**
     - –
     - ✓

An export that is not available shows a message and changes nothing in the
report. Open the same file on a computer with internet access to use it: the
analysis does not have to be repeated.

**Requirements.** The plots use the Plotly library of the ``plotly`` Python
package, version 5.12 or later, which is written in the report when it is
generated. It adds 4 to 5 MB to the file.

**Export libraries (optional).** The exports marked with – use two JavaScript
libraries, *html2canvas* (MIT licence) and *JSZip* (MIT or GPLv3 licence).
BasicAnalysis does not distribute them, and the browser loads them from
``cdn.jsdelivr.net`` when the report is opened. To use these exports without
internet, run this script once on a computer with internet access:

.. code-block:: bash

   get_export_libraries.py

It saves the two libraries in the ``export_libraries`` folder of the
BasicAnalysis installation, after checking that they are the official files. The
reports generated from then on contain them (0.3 MB). For an installation
without internet access, run the script in another copy of BasicAnalysis and copy
the ``export_libraries`` folder.

**Reports of earlier versions.** In the reports generated with version
2026.09.17 and earlier, the plots also need internet access. Without it, their
place is empty. Open them with internet access, or generate them again with the
current version.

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
* in GPU traces, Efficiency and Speedup are given for the Device (GPUs) and
  for the Host (processes and threads), and the **Resources** rows show what
  they count: GPUs, Host processes and threads, and also the number of nodes
  (not available in *nsys2prv* traces), because the Efficiency does not include
  the idle part of the nodes (see :doc:`06_metrics`);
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

   Heterogeneous Model: Device and Host metrics (CloverLeaf, MPI+CUDA, 4, 8
   and 16 GPUs).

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

The **Complementary Metrics** view explains the factors of the Heterogeneous
Model, for Extrae and *nsys2prv* GPU traces. The Heterogeneous Model says
which factor loses efficiency; this view explains it, with the question to
answer and the plots and tables that help to answer it. The values are
indicators and evidence, not new factors of the model. The sections are in
two groups:

* **Efficiency Metrics**: one section per factor, with the direct evidence of
  that factor;
* **Other Views**: the details of specific components and operations (the
  kernels, the communication operations, the GPUs and the streams). They are
  not the evidence of one factor; the sections of the factors link to them.

Start from the factor that loses the most, read its section, and then
confirm the hypothesis in the trace with Paraver.

.. list-table:: Sections of the Complementary Metrics view
   :header-rows: 1
   :widths: 28 44 14 14

   * - Section
     - Question
     - Extrae
     - *nsys2prv*
   * - **Efficiency Metrics**
     -
     -
     -
   * - Device Load Balance
     - Do all the GPUs have the same useful computation time?
     - ✓
     - ✓
   * - Device Communication Efficiency
     - How much do the GPUs communicate without computing?
     - ✓
     - ✓
   * - Device Orchestration Efficiency
     - Are the GPUs idle, and what does the Host do meanwhile?
     - ✓
     - ✓
   * - Offloading Efficiency
     - Which GPU calls take the time of the Host?
     - ✓
     - ✓
   * - Device Computation Scalability
     - Which kernels take the time, and why does it change: more work, or a
       different use of the GPU?
     - kernels
     - kernels and GPU counters
   * - **Other Views**
     -
     -
     -
   * - Kernels
     - Which kernels make the difference between the GPUs and between the
       executions?
     - ✓
     - ✓
   * - Device Communication Operations
     - Which communication operations take the time of the GPUs?
     - ✓
     - ✓
   * - GPUs and Streams
     - How idle is each GPU, and do the streams of a process run at the same
       time?
     - ✓
     - ✓

The view starts with the sections closed, each with its question
(:numref:`fig-report-complementary-overview`). Click a section to open it, or
go to it from the Heterogeneous Model: the small arrow next to a factor in the
Device and Host tables opens the section of that factor. The values of the
factors are in those tables and are not repeated here.

.. _fig-report-complementary-overview:

.. figure:: images/report-complementary-overview.png
   :width: 90%
   :align: center
   :alt: BasicAnalysis Complementary Metrics view: the sections closed

   Complementary Metrics: the sections and their questions.

Each section has:

* **How to read this section**: the questions to answer, in the order of the
  blocks. Each answer starts with the name of the block to look at, and only
  the questions of the blocks shown are listed;
* its **blocks**, with the plots and tables
  (:numref:`fig-report-gpu-hardware-counters`). Click the title of a block to
  open or close it. The first one is open.

Only the sections and blocks with values are shown. When Extrae and *nsys2prv*
traces are compared, the blocks that match the kernels by name are separate
for each tool. The printable report has all the sections and blocks open.

.. _fig-report-gpu-hardware-counters:

.. figure:: images/report-gpu-hardware-counters.png
   :width: 90%
   :align: center
   :alt: BasicAnalysis Complementary Metrics view: Device Computation Scalability

   Complementary Metrics (vLLM Llama-3.1-Minitron-4B Width, batch size 1 [T1]
   and 256 [T2], *nsys2prv* traces): the kernel profile of Device Computation
   Scalability.

.. _fig-report-complementary-sm-host:

.. figure:: images/report-complementary-sm-host.png
   :width: 85%
   :align: center
   :alt: BasicAnalysis Complementary Metrics view: Offloading Efficiency

   Complementary Metrics (same executions): Offloading Efficiency, with **How
   to read this section** open.


Device time model
~~~~~~~~~~~~~~~~~

The first figure of Device Load Balance, Device Communication Efficiency and
Device Orchestration Efficiency is the **Device time model**, the graphical
definition of the Device factors (see :ref:`gpu-assessment-indicators`). It
has one bar per GPU with its execution time :math:`E` split by factor: the
useful computation :math:`K_g` (at least one compute kernel running, in blue),
**Load Balance loss** :math:`\max K - K_g` (orange), **Communication loss**
:math:`\max (K + D) - \max K` (magenta) and **Orchestration loss**
:math:`E - \max (K + D)` (green), with :math:`D` the communication not
overlapping with computation. The axis is in % of :math:`E` (100%), so
executions with different execution times can be compared. Arrows under the
bars mark :math:`\max K`, :math:`\max (K + D)` and :math:`E`, in % and in
seconds. The tooltip of each part gives its time in seconds and the measured
time of the GPU, the useful computation :math:`K_g`, the data movement
:math:`D_g` and the idle time :math:`I_g`; a second plot with these times
would take too much space with many GPUs.

**The coloured parts are lost time: the longer the part, the lower the
efficiency of its factor.** The parts are named "loss" in the legend, and a
key above the plot gives the loss of the factor of the section and the factor
with its formula. In SIESTA with 16 GPUs: "Communication loss = 3.14% of E →
Device Communication Efficiency = 72.7% (= max K / max (K + D))". The factors
are ratios of maxima, so they are not 100% minus their own part, except
Orchestration (100% minus the Orchestration loss, the arrow
:math:`\max (K + D)`). The keys give the values of the Heterogeneous Model.

The part of the factor of the section is in full colour, and the others in
light colours (solid colours, the same as in the legend). Device Load Balance is :math:`\overline{K} / \max K`, Device
Communication Efficiency :math:`\max K / \max (K + D)` and Device
Orchestration Efficiency :math:`\max (K + D) / E`. The Communication and
Orchestration parts are the same in every GPU, because they come from the
maxima over all the GPUs. With more than 16 GPUs, the figure has only the
busiest GPU (max K), the least idle one (max K + D), the median and the least
busy one; all the GPUs are in ``gpu_distribution.csv``. For example, in SIESTA
with 4 GPUs (Extrae), :math:`\max K` = 0.7131 s, :math:`\max (K + D)` =
0.9031 s and :math:`E` = 6.309 s: Communication 78.96% and Orchestration
14.32%, the values of the Heterogeneous Model.


Device Load Balance
~~~~~~~~~~~~~~~~~~~

**Useful computation time of each GPU** is a plot with a dashed line at the
mean and the busiest GPU in a darker colour. The band in orange, from the mean
to the maximum, is the useful computation that the other GPUs lack to reach
the busiest one; its size and Device Load Balance (the mean divided by the
maximum) are above the plot. With several executions, buttons select the
execution. The height of the plot follows the length of the GPU names, and
with few GPUs the plot is narrower, so that the bars are not too wide (also in
*Computation and communication of each GPU*). Hover
a GPU to see its values and its kernel instances; all the GPUs are in
``gpu_distribution.csv``. A kernel instance is one execution of a kernel on
the GPU. More instances in the busiest GPU point to
the distribution of the work; the same instances with more time, to longer
kernels (the size of the problem in that GPU) or to a slower GPU. The busiest
GPU and the mean of the GPUs, in numbers, are in ``gpu_usage_metrics.csv``,
and the kernels that make the difference are in Other Views.

With more than 64 GPUs, one bar per GPU cannot be read. The plots of the GPUs
in this section and in Device Communication Efficiency are then curves, with
the GPUs sorted from the highest to the lowest value; hover the curve to see
the name and the values of a GPU. The shape says what kind of imbalance it is:

* **a peak on the left and then a flat curve**: a few GPUs have more time than
  the rest. Look at these GPUs and their nodes;
* **a slope along the curve**: the work is spread unevenly over the GPUs. Look
  at the distribution of the work.

The instances are in the same order as the computation time: instances that
fall with the curve point to the distribution of the work, and flat instances
to longer kernels.


Device Communication Efficiency
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In this section the **Communication loss** of the Device time model is split
by the operations that make it, one texture per operation, all in magenta:
NCCL, communication kernels (``--comm-kernels``), copies Device-to-Device,
Host-to-Device and Device-to-Host, memset and other memory operations. The
loss, :math:`\max (K + D) - \max K`, is set by the GPU with
:math:`\max (K + D)`, so it is split in the shares of the operations in
:math:`D` of that GPU. The tooltip of each part gives its time in % of
:math:`E`, in seconds and in % of the Communication loss. In SIESTA with 16
GPUs (Extrae), the Communication loss of 3.14% of :math:`E` is 1.81% copies
Host-to-Device and 1.33% copies Device-to-Host: the data movement between the
Host and the GPUs, not communication between GPUs.

:math:`D` of each GPU is split as follows: the time of each operation outside
compute kernels, and time shared by several operations (for example a copy
at the same time as an NCCL kernel on another stream) goes to the first of
the list above, so the parts add up to :math:`D`. Time of :math:`D` that no
operation found explains (more than 0.1% of :math:`D`) is the part "other
communication".

**Computation and communication of each GPU** shows the useful computation and
the **communication not overlapping with computation** (magenta, as in the
Device time model): the communication time in which the GPU runs no compute
kernel, split by operation in the same way. Communication at the same time as
compute kernels counts as computation. The factor is the maximum computation
divided by the maximum of both added, and the plot marks the two GPUs that
give these maximums; hover a GPU to see its values. With one GPU per
execution, a table gives the values instead of the plot. The operations that
take the communication time, also at the same time as compute kernels, are in
Other Views.

**Amount of communication** gives, as the mean of the GPUs, the
execution time, the time in compute kernels :math:`K` and the communication
time not overlapping with computation :math:`D`. Then it gives this communication as %
of three times, each one with its own question:

* **the execution time**: how much of the whole run is it?
* **the GPU busy time** (:math:`K + D`): when the GPU works, how much of it is
  communication?
* **the compute kernel time**: how much communication is there for each second
  of kernels?

The factor compares the communication with the time the GPU works, not with
the whole run: Device Communication Efficiency is about 100% minus the
communication as % of the GPU busy time, which is the same as
:math:`1 / (1 + D/K)`. The factor uses the GPUs with the maximum times, so it
can differ from the mean of the GPUs. For example, in SIESTA with 4 GPUs
(*nsys2prv*), each GPU computes 0.402 s and communicates 0.197 s of a run of
5.518 s. The communication is 3.6% of the run but 32.9% of the GPU busy time,
which gives about 67.1%; Device Communication Efficiency is 67.4%.

In Extrae traces with several executions, the last row is the ratio of the
communication time, added over the GPUs, to the first execution. Without
communication in the first execution it is shown as "–", and without
communication in any execution the row is left out.


Device Orchestration Efficiency
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Device time model: Orchestration** is the figure of the section, described
above. The Orchestration part (green) is :math:`E - \max (K + D)`: the time
in which the GPU with the least idle time neither computes nor moves data.
Like the factor, it depends only on the times of the Device. In this section
it is split into:

* **not created**: the GPU does not exist yet, or anymore. In Extrae traces,
  the time before the first kernel or transfer of the GPU, or after the last
  one, with all its streams in the state *Not created*. It appears in full
  traces (the start of the application), not in traces cut to the part with
  GPU work. Some Extrae versions also write *Not created* between the
  kernels of a stream; that time is idle;
* **idle**: the rest.

What the Host does during the idle time is in the next block.

**Host activity during the Orchestration time** is the same figure as the
Device time model above: the same GPUs, the same axis and the same parts, the
other factors in light colours. Only the Orchestration part changes: in each GPU it is
split by what the Host thread of its process does while the GPU is idle, with
one texture per activity: other work (no MPI or GPU call), MPI, launching,
synchronization, memory calls, graph calls and other GPU calls. So each green
part is the same time as in the first figure. The tooltip gives the time of
each activity and its share of the Orchestration loss. The button **Zoom:
Orchestration part** shows only that part, for executions where it is short.

For the least idle GPU the Orchestration part is its whole idle time, so its
split is measured. The other GPUs are idle longer: the device model gives
their extra idle time to Load Balance and Communication, and the trace does
not tell which idle intervals make the Orchestration part. Their split uses
the shares of the Host activities in their whole idle time; the measured times
are in *Idle time of each GPU*, in Other Views. The Host activity is what
happens at the same time, not necessarily the cause of the idle time.

Example: in the ring trace (nsys2prv, 8 GPUs, 2 nodes) the Orchestration part
is 0.97 ms, under 1% of the execution time; with the zoom, most of it is spent
by the Host in synchronization calls.

Reading the textures:

* **Idle with the Host in other work**: the Host does not feed the GPU. Look
  for work that can be moved to the GPU or done while a kernel runs.
* **Idle with the Host in MPI**: the GPU waits for the communication of the
  Host. It lowers this factor, not the Device Communication Efficiency.
* **Idle with the Host launching**: the kernels are shorter than the time to
  launch them.
* **Idle with the Host in synchronization**: the Host is in a waiting call
  although no work runs on its GPU.

The table **Idle time of the GPUs** gives the mean computation, communication
and idle time of the GPUs, the idle time of the least idle GPU (it gives the
factor) and of the most idle one, and the mean idle time split by Host
activity. When the least and the most idle GPU have similar values, all the
GPUs are equally idle; when they are very different, see Device Load Balance.
With GPU counters, *GPU Active* checks the idle time from another source: it
is close to 100% minus the mean idle time. The same split for each GPU, and
the streams of each process, are in Other Views.

The MPI time of the Host while its GPU is idle is in *Host activity during
the Orchestration time* (texture "Host: MPI"), for Extrae and nsys2prv traces;
the values of the former block *Kernels running during Host MPI* (No Kernel
Running During Host MPI, Host in MPI While No Kernel Runs, kernel launches per
MPI call, mean Host time between MPI calls) are in ``gpu_usage_metrics.csv``.
In the interactive report only the first block of a section is open at the
start.


Offloading Efficiency
~~~~~~~~~~~~~~~~~~~~~

**Host time model: Offloading** is the first figure of the section, as the
Device time model in the Device factors. It follows the CPU execution model of
the POP document (Figures 3 and 14): one bar per Host unit over the execution
time E, in % of E (the time in seconds in the tooltip), with its useful
computation U (blue) and its time in GPU calls W
(green, one texture per type of call: launching, synchronization, memory,
graph and other calls). Offloading Efficiency is :math:`\sum U / \sum (U +
W)`, the parts in full colour. The GPU calls are named **Offloading loss** in
the legend: the longer the green part, the lower Offloading Efficiency. A key
above the plot gives the loss and the factor over all the Host units, for
example in SIESTA with 16 GPUs "Offloading loss = GPU calls W = 33.38% of U + W
→ Offloading Efficiency = 66.6%". MPI and the other Host time (I/O, time without a
Running state) are light red: they are not part of this factor, but of MPI Parallel
Efficiency and Host Other Time Efficiency. When a Host unit drives one GPU, its
synchronization is split into the time while its Device works and while it is
idle. The tooltip gives U / (U + W) of each unit. With more than 16 Host
units, only the units with the lowest, the median and the highest
U / (U + W) and the one with the most other time are drawn. In Extrae traces
the GPU calls are measured on the main thread of each process; the other Host
threads have only useful time.

Example: in the Laplace trace (Extrae, one GPU, no MPI) most of the Host time
is in memory calls, and Offloading Efficiency is 25.4%; in SIESTA (Extrae, 4
GPUs) the Host computes most of the time and the GPU calls are mostly kernel
launches and synchronization while the Device is idle (72.4%).

The table **Parts of U + W (useful computation and GPU calls)**
(:numref:`fig-report-complementary-sm-host`) splits U + W, the base of the
factor, into parts that add up to 100%, for each execution. The useful Host computation is the
Offloading Efficiency, and the other parts are its loss:

* **Synchronization while the Device works**: the Host waits for the kernels.
  It is expected when the Host has nothing else to do.
* **Synchronization while the Device is idle**: the Host waits, but no kernel
  or communication runs on its GPU.
* **Kernel launch**, **memory** and **other GPU calls**: the cost of managing
  the Device. It matters when the kernels are short.

The table also gives the other Host time, in % of the Host time outside MPI:
100% minus Host Other Time Efficiency, not part of this factor. The values are
in ``device_offload_breakdown.csv``.

**Whole Host time (MPI included) and GPU call profile** splits the whole Host
time, with the MPI calls when the trace has them, and has the GPU call profile
under its table. All the calls, MPI included, with their share
of the whole Host time, are in ``host_cuda_call_breakdown.csv``, as the note
under the GPU call profile says. In *nsys2prv* traces, the buttons of that
note copy the command that opens each trace in Paraver with the view
``cfgs-report/<trace>.cuda_calls_by_name.cfg``: a timeline of the Host threads
with one colour per call, and the table of the time in each call. At full
zoom, each pixel covers milliseconds and takes the colour of any call inside
it, so frequent short calls seem to fill the timeline: zoom in to see the
gaps, and read the time in the table. The Host threads that are not Host units
are not shown in the report; they are listed in the standard output.

The **GPU call profile** shows the GPU calls with the most Host time in three
tabs with the same calls in the same order, as the kernel profile: the
**accumulated time** (all the calls added up, in % of the Host time outside
MPI; the tooltip gives it in seconds per Host process, which is calls ×
duration of one call), the number of **calls** per Host process and the mean
**duration of one call** (log scale). Without the number
of calls, only the accumulated time is shown. The GPU call profile and the
kernel profile (and the plots of Microarchitectural Resource Utilization) are
at most 1,000 px wide, so that on big screens the bars stay next to the names. A call takes a large share because it is
made many times, as the launches of short kernels, or because each one is
long, as waiting for the Device. It is Host time, not the duration of the
operation on the Device.


Device Computation Scalability
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Kernel time model: Computation Scalability** is the first figure of the
section with two or more executions, in the style of the Device time model
(the POP document has no figure for this factor). One bar per execution
shows its kernel time :math:`K`, added over all its GPUs, in % of the kernel
time expected from the reference (the first execution): its kernel time in
strong scaling, scaled by the work in weak and workload scaling. The light
blue part is the expected time, up to 100%. The purple part is the extra
kernel time, named **Computation Scalability loss**: the longer the purple
part, the lower Device Computation Scalability = expected / :math:`K` (the bar
is 100% / DCS), as the key above the plot says. A
black mark shows the expected time (100%); the seconds are in the label and
in the tooltip; when the execution is faster, its bar ends before the mark and
the factor is above 100%. When the executions do different work (weak or
workload scaling), each bar is the kernel time divided by the work relative to
the reference, so the mark is the kernel time of the reference in every
execution; the measured :math:`K` and the work are in the tooltip. For
example, for vLLM with batch sizes 1 and 256 (``--workload 1,256``), the
kernel time per unit of work is 1.759 s and 0.048 s (2.7% of the reference):
Device Computation Scalability 3672%. In SIESTA with 4, 8 and 16 GPUs, the
bars are 100%, 104.3% and 178.7% (DCS 100%, 95.9% and 56.0%). The next blocks tell which kernels make the
difference and whether they do more work or use the GPU less.

**Kernel profile (kernel time, instances and duration)**
(:numref:`fig-report-gpu-hardware-counters`) follows (it is the first figure
with one execution), because the
Device factors are based on the useful computation time, which is the time of
the compute kernels. It shows the kernels with the most kernel time, in three
tabs with the same kernels in the same order: the **kernel time** (s), the
number of **instances** (executions of the kernel on the GPU), and the
**duration of one instance** (mean, and a line from the minimum to the
maximum, in logarithmic scale). The tooltip of any tab gives all the values of
the kernel, with its share of the kernel time. In the printed report the three
views are shown one after the other. The kernel time is the measured duration of all the
instances of a kernel, added up. A kernel can take a large share because it
runs many times or because each instance is long.

* Many instances of a few microseconds point to launch overhead: the GPU gets
  little work per launch.
* A wide range next to the mean shows instances of very different length.

With several executions, the plot also has, after the largest kernels, those
whose time grows the most from the first execution, so that their instances
and duration can be read here; Kernel profile (total time), in Other Views,
shows how much time they add. All the kernels, with the grid (blocks per grid)
and the block (threads per block) in Extrae traces, are in
``kernel_launch_config.csv``; the change of the time of each kernel is in
``kernel_scaling.csv``.

Long kernel names are shortened in the plots, with the same name everywhere;
hover a name to see it complete. In *nsys2prv* traces, the instances are read
from the kernel events of the GPU streams. Their records are not always in
time order and the kernels of a stream can overlap, so each start is paired
with the next end of its stream.

With GPU hardware counters (*nsys2prv* traces with GPU metrics), two blocks
show how the kernels use the GPU (see :ref:`gpu-assessment-indicators`):

* **Microarchitectural Resource Utilization**: the SM Issue, Tensor Core,
  DRAM Read and DRAM Write counters relative to three bases, one tab each,
  one bar per execution. All come from the same integrals of the counters,
  added over the GPUs:

  - **Elapsed time**: the average over the whole execution, with GPU Active
    in the first row; each value is the one relative to GPU Active × GPU
    Active. In vLLM with batch size 1, DRAM Read is 70.0% while the GPU is
    active and 42.1% of the elapsed time (GPU Active 60.1%).
  - **Kernel time**: during the compute kernels. High memory activity with
    low computation points to kernels limited by the device memory; low
    values of both, to kernels that do not use the GPU fully.
  - **GPU Active**: while the compute engines are active (for SM Issue, the
    SM Utilization), with the table of Tensor Core Activity, Achieved
    Occupancy and DRAM bandwidth and their Metric Details. GPU Active
    includes the communication kernels, and the kernel time does not, so the
    two bases give different values when the application uses NCCL. In the
    ring with 16 GPUs, Tensor Core Activity is 59.4% of the kernel time, but
    7.97% while the GPU is active.

  The GPC Clock is below the tabs, as context. The table **Time at full use**
  gives the work of the same counters as the **seconds at full use**: the
  time that the same work would take with the resource at 100% (also in the
  tooltip of the bars). Compare its growth with the growth of the kernel
  time, in the first row. Similar growth points to more work; when the
  kernel time grows more than all of them, the kernels use the GPU less.
* **SM utilization**: SM Utilization and its factors, SM Coverage (are the
  available SMs given work?) and SM Issue Efficiency (do the active SMs issue
  instructions, or do their warps wait?). It is the only table of the section
  with the colours of the efficiencies.

All these values describe the whole execution; they are not valid for one
kernel. See :ref:`gpu-hardware-counter-metrics` for their definitions.

The counters are sampled for the whole GPU and also count the communication
kernels (NCCL, ``--comm-kernels``). The colours of the SM table are therefore
only for the samples in which **only computation kernels** run. A second
table, without colours, has the samples with only communication kernels, with
both, and the whole GPU. The cells say *Not separated* when the counters and
the kernel events are out of step and the samples cannot be assigned to a type
of kernel. These values are in ``sm_utilization_by_kernel_type.csv``.

The table without colours also has **GPU Active**, and the **SM use over the
whole execution**, which is GPU Active × SM Utilization. GPU Active is not an
efficiency of the kernels: the idle time of the GPU is explained in Device
Orchestration Efficiency.

DRAM values above 100% can come from copies made while no kernel runs.
Extrae traces do not have GPU hardware counters: for them, this section has
only the kernel profile.

At the end of the SM utilization block, the **Diagnostic path** summarizes the
workflow of :ref:`gpu-hardware-counter-metrics`, and the **Analysis focus**
how the counters are sampled and normalized. Both are closed until they are
clicked.


Other Views
~~~~~~~~~~~

**Kernels**

* **Kernel profile (total time)**, with several executions: the kernel time of
  each execution in seconds, with the kernels that grow the most in colour (at
  most 8) and the others in grey. They are not always the kernels that take
  the most time; the sentence above the plot says how much of the time and of
  the increase they explain. Their instances and duration are in the kernel
  profile of Device Computation Scalability. A kernel adds time when it has
  more instances and their duration does not decrease in the same proportion,
  or when each instance is longer.
* **Kernel profile (busiest GPU minus the mean)**: the difference of the kernel
  time between the busiest GPU and the mean of the GPUs, kernel by kernel
  (``gpu_imbalance_kernels.csv``). It says which kernels make the busiest GPU
  of Device Load Balance different.

**Device Communication Operations**

**Communication operations** shows which operations take the time: NCCL
kernels, memory copies, memset (only *nsys2prv* traces) and the kernels given
with ``--comm-kernels``. Only the time **not overlapping** with compute kernels
lowers Device Communication Efficiency; the **overlap** is communication at
the same time as compute kernels.
As the statistics of *nsys*, the table gives for each operation the calls per
GPU, the mean, median and maximum duration and, for copies and memset, the
total, median and maximum size. The mean alone can describe none of the
operations: for example, 31 copies of a few bytes and one of 384 MB have a
mean that is far from all of them, while the median and the maximum show the
two kinds. The median is read from a histogram, so it is accurate to about 9%.
With several executions, the table has one row per execution, and the calls
per GPU and the mean duration have their ratio to the first execution: more
operations per GPU and slower operations both lower the factor. The table has
the operations with at least 1% of the GPU time; all of them are in
``device_communication_breakdown.csv``.

In Extrae traces the memory operation is the call (for example,
``cudaMemcpy``), and the direction of each copy is read from its communication
record: the table shows, for example, ``cudaMemcpy (Host-to-Device)``. The
duration of a copy is its state *Memory transfer* on the GPU stream. In
*nsys2prv* traces the operation already has the direction, and the size needs
the *Memcopy size* event; without it, only the time is shown.

**Copies by size** shows, for each memory operation with a size, the % of its
copies, of their time and of their bytes in each range of size (below 256 B,
256 B to 4 KB, 4 KB to 64 KB, 64 KB to 1 MB, 1 MB to 16 MB, 16 MB or more).
Many small copies with a large share of the time and few bytes are dominated
by the fixed cost of each copy: group them. For example, in a Laplace solver
(Extrae, MPI+CUDA with streams), 8,000 copies of 4 bytes from the GPU (one
value per iteration) take 30% of the time of the copies and move almost no
data. The values are in ``device_copy_sizes.csv``.

**GPUs and Streams**

* **Idle time of each GPU**: the split of Device Orchestration Efficiency for
  each GPU (with more than 64 GPUs, the 10 least idle, the median and the 10
  most idle). The coloured part of each small bar is the idle time of the GPU,
  the value beside it, and each colour is what the Host does meanwhile; the
  empty part is the time the GPU works.
* **Streams of each process**: the streams that run kernels and how often two
  or more run at once.


Links with the Heterogeneous Model
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In the Device and Host tables, the small arrow next to a factor opens its section
of this view. The Metric Details of Host Parallel Efficiency, Offloading
Efficiency, Device Load Balance, Device Orchestration Efficiency, Device
Communication Efficiency and Device Computation Scalability end with
**Complementary evidence**: links to the sections of this view with the
evidence of the factor, and what to look for there.

Click any value of the tables to open its Metric Details. Except for the SM
Utilization Efficiency, the values have a single neutral colour, because a
higher value is not necessarily better; their Metric Details explain what low
and high values mean. The values that are only in the plots show them when the
mouse is over them.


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
measured Speedup and Efficiency with their ideal behavior. In GPU traces there
is one pair of plots for the Device and one for the Host, each with the ideal
Speedup of its units.

When a workload is given (``--workload``, ``--host-workload``,
``--device-workload``), or the analysis has Host and Device domains, the
**Scaling model** is a table with one row per level: **Application** (with a
single domain, Speedup, Efficiency, and the scalability metrics), **Host**,
and **Device** (the Speedup, Efficiency, and scalability metrics of each
domain). Each row gives the scaling used (user-defined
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
   :alt: Metric Details view for Offloading Efficiency

   Metric Details view for Offloading Efficiency. The dialog provides the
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

* the download icon at the top right of a table (*Download this table as CSV*)
  saves that table;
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
the printable report and the assessment slides. The download
icon of each table is at its top right.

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
* **Efficiency metrics**: the efficiency tables as the images of the PNG
  export, with room for comments beside them; what the columns are is in the
  speaker notes of the slide and in the alternative text of the image. With
  GPU traces, only the tables of the Heterogeneous Model; without GPUs, every
  efficiency table of the report;
* **Detailed analysis based on eff. metrics**: with GPU traces, the plots of
  the Complementary Metrics of each factor that is not green in some
  execution (Efficiency Metrics only), with its value and its question. Without GPUs, it is empty for the analyst;
* **Conclusions and suggestions**, empty for the analyst.

The slides are those of the template itself: the template file is included in
the report, and the export fills its layouts (Title Only, Title and Content,
Section Header). The guidance slides and the internal slides of the template
are not included. The export is made in the browser, from the report as it is
shown, so the efficiency thresholds changed in the report are kept in the
table images, and they decide which factors have plots. The Runtime Model
tables and the plots of the green factors can be added by hand: the efficiency
tables and the plots of the report can be saved as images. The template is ``assessment_templates/pop3.pptx`` in the
BasicAnalysis folder.

The complete report can be exported using **Print / Save as PDF**. This
generates the printable report from the current analysis data and opens the
browser print dialog, where the report can be saved as PDF. The tables and
plots are fitted to the width of the page, and a table with too many columns is
printed in parts that repeat its first column.

PDF generation is therefore initiated explicitly from the interactive report;
BasicAnalysis does not automatically generate a PDF during normal execution.


.. _sec:report-programming-model-comparison:

Programming Model Comparison
----------------------------

When the analyzed traces use different programming models (see
:ref:`sec:comparing-programming-models`), the report has the same views as any
other analysis, with all the traces in each table and plot. The differences
are:

* **Column names.** Each trace is named with its configuration and its group:
  the programming model, for example ``16 [MPI]`` and
  ``4 × 1 GPU [MPI+CUDA]``, or the tool when Extrae and *nsys2prv* traces of the
  same programming model are compared, ``4 × 1 GPU [Extrae]`` and
  ``4 × 1 GPU [nsys2prv]``.
* **Reference.** Speedup, Efficiency, and the scalability metrics use strong
  scaling and are relative to the first trace. A notice in the Execution
  Overview names it, and the reference of the Device metrics when the first
  trace has no GPU. With Extrae and *nsys2prv* traces, it also explains the
  differences between the metrics of both tools.
* **Empty cells** are metrics that do not apply to a trace, such as the Device
  metrics of an MPI execution. When some traces use GPUs, the Speedup and
  Efficiency of the traces without GPUs are in the Host rows, with all their
  processes and threads as units.
* **Scaling.** The lines of the plots are not joined between groups. The kernels
  whose time grows, in the Complementary Metrics, are shown per group.

.. _fig-report-programming-model-comparison:

.. figure:: images/report-programming-model-comparison.png
   :width: 100%
   :align: center
   :alt: BasicAnalysis comparison of programming models

   Heterogeneous Model of MPI, MPI+OpenMP, and MPI+CUDA executions.

The views available depend on the traces:

* When at least one trace uses GPUs, the report has the **Heterogeneous Model**
  view, shown in :numref:`fig-report-programming-model-comparison`. The Host
  metrics of the traces without GPU are those of the whole application, as
  described in :ref:`sec:methodology-programming-model-comparison`. The
  **Complementary Metrics** view has only the traces with GPU.
* In the **Runtime Model** view, the MPI level of an MPI trace is given by its
  application metrics, and the Inner level is empty. When the traces have
  different second runtimes, the Inner level names them, for example
  ``OpenMP/CUDA``, and each column shows the metrics of its own runtime. As in any
  analysis with *nsys2prv* traces, this view is not shown when one of the
  traces is an *nsys2prv* trace.

A typical comparison uses the efficiency tables to identify which
implementation has the largest efficiency losses and in which factor, and the
Scaling view to see how the losses of each one evolve.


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