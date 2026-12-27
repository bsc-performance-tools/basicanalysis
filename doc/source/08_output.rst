Output
======

BasicAnalysis generates several complementary outputs from the analyzed
Paraver traces. These include numerical results, static visualizations, an
interactive performance report, and intermediate data produced during the
analysis.

The exact files generated depend on the programming model, the available
performance data, the number of analyzed traces, and the selected analysis
options.


.. _output-folders:

Output Folders
--------------

The working directory keeps the reports and the run log; the other outputs
are written to one folder per kind:

.. code-block:: text

   basicanalysis_interactive_report.html
   basicanalysis.log
   data-csv/                    CSV files and traces_metadata.txt
   plots-images/                static plots and efficiency tables (PNG, PDF)
   gnuplot-files/               Gnuplot scripts (.gp)
   paraver-cfgs/                Paraver cfgs to open the traces
   paraver-cfgs/<trace>/        cfgs written for one trace (its event codes)
   scratch_out_basicanalysis/   intermediate files of each trace
   scratch_out_basicanalysis/<trace>/

A folder is created only when the run writes a file to it.

``<trace>`` is the name of the trace without ``.prv`` or ``.prv.gz``. When
traces in different folders have the same name (for example
``run1/app.prv`` and ``run2/app.prv``), a short code of the full path of
each trace is added (``app-80cab0``, ``app-cbcc42``), so that their files do
not mix. The code depends only on the path of the trace, so it does not
change between runs.

BasicAnalysis only reads the folders of the traces: it writes no file there
and removes none, so the traces can be in a read-only folder. A ``.prv.gz``
trace is decompressed for Dimemas in the scratch folder of the trace, and
this copy is removed after the analysis. The PowerPoint
slides are made by the report in the browser and saved where the browser
saves downloads.


Performance Report
------------------

The main output of BasicAnalysis is the interactive performance report:

.. code-block:: text

   basicanalysis_interactive_report.html

The report provides a guided view of the performance analysis through the
Execution Overview, Runtime Model (Hybrid (MPI+X) with its Outer and Inner
levels for MPI+X applications), Heterogeneous Model, I/O Analysis, and
Scaling views, as applicable to the
analyzed execution.

The available views depend on the programming model and performance data. For
example, the Heterogeneous Model view is available for accelerator
applications, while I/O Analysis reports I/O Efficiency and its Data Access
and File Management factors when POSIX, ANSI C, or MPI-IO calls are detected
in the traces. When multiple execution
configurations are analyzed, the report also provides scaling information and
performance trends.

Metric values in the report are interactive. Selecting a metric opens its
definition, interpretation, and recommended next diagnostic steps.

Efficiency tables can be exported from the report as PNG images, and every
table of the report can be saved as CSV, one table or all of them in a ZIP
archive. The efficiency tables, the scaling plots and the plots that explain
the factors with losses can be saved as assessment slides on the POP template
(PowerPoint), and the report can be printed or saved
as a PDF using the browser.

The **Validate in Paraver** section of the Execution Overview copies, for
each trace, the command that opens it in Paraver with the Useful Duration
timeline (the duration of each useful computation burst). The cfgs are
written to the ``paraver-cfgs/`` folder of the output directory:
``useful_duration.cfg`` for Extrae traces (based on the *Running* state),
and ``<trace>/useful_duration.cfg`` for each *nsys2prv* trace (see
:ref:`Output Folders <output-folders>` for ``<trace>``), which also
gets ``<trace>/cuda_calls_by_name.cfg`` (the view of the GPU calls of
Offloading Efficiency in the Complementary Metrics, with the CUDA call event
code of the trace).
*nsys2prv*
traces have no states, so their timeline is built from events: the CUDA
kernels on the GPU streams, and the intervals outside CUDA calls on the host
threads that call CUDA, with the event codes found in the ``.pcf`` of the
trace. Its useful time is the useful time of BasicAnalysis (the Host useful
time and the kernel time of the Heterogeneous Model), and, as for Extrae
traces, the bursts are painted with a gradient where zero is not painted
(*Not Null Gradient Color*). The interval before the first CUDA event of a
thread has no duration in Paraver, so it is not painted, although it is
useful time. For traces with MPI events, the host intervals are also outside
MPI calls (template ``cfgs-report/useful_duration_nsys2prv_mpi.cfg`` of the
BasicAnalysis folder, generated with
``--mpi``); the timeline covers the whole trace, while the metrics use the
region from the end of ``MPI_Init`` to the start of ``MPI_Finalize`` by
default, so the useful time of the timeline also includes ``MPI_Init``
time outside MPI calls. The host threads that call CUDA but are not Host units (see
:ref:`gpu-assessment-indicators`; they are listed in the standard output)
are also shown. The cfg is generated with
``cfgs/nsys2prv/generate_useful_duration_cfg.py``, which can also write a
0/1 version with an analyzer to check it with paramedir.

When the analyzed traces use different programming models, or were generated
with Extrae and *nsys2prv*, the report has the same views, with the group of
each trace in the column names.

See :doc:`07_performance_report` for a detailed description of the report,
its analytical views, and its export capabilities.


Numerical Output
----------------

BasicAnalysis writes the numerical results of the analysis to CSV files in the
``data-csv/`` folder of the output directory.

The main files include:

``rawdata.csv``
   Contains the aggregated performance measurements extracted or constructed
   from the input traces and used to compute the performance metrics. These
   include timing and hardware-counter measurements and, when applicable,
   runtime-specific, I/O, and accelerator-related quantities.

``other_metrics.csv``
   Contains complementary performance quantities such as elapsed time,
   Speedup, Efficiency, IPC, processor frequency, tracer flushing information,
   and I/O Efficiency with its Data Access and File Management factors. In
   analyses with GPU traces, the rows *Host Efficiency*, *Host Speedup*,
   *Device Efficiency*, and *Device Speedup* replace *Efficiency* and
   *Speedup*.

``io_metrics.csv``
   Written when File I/O is detected. Contains I/O Efficiency, its factors,
   and the I/O diagnostics: time fractions, participation, contributions,
   load balance, the time, count, and mean duration of each group of I/O
   calls, the read and write volume, mean request size, and
   request-size coverage, the files accessed, maximum processes per
   file, volume moved by the main process of each file, and file-name
   coverage, and the volume in consecutive requests, volume re-accessed,
   and offset coverage of the reads and writes, and the share of redundant
   seeks.

``io_request_sizes.csv``
   Written when the traces have read or write requests. One row per
   execution, operation, API (POSIX/ANSI C or MPI-IO), and power-of-two
   request-size interval, with the number of requests, time, bytes, and
   their shares of the
   operation.

``io_files.csv``
   Written when the traces have POSIX or ANSI C calls. One row per
   execution and file accessed, in decreasing I/O time, with the processes,
   opens, I/O time, the requests, bytes, time, and processes of the reads
   and writes, the bytes of the main process and their share, the
   shares of the I/O time and of the bytes, and the access pattern of the
   reads and writes of the file (share of the requests and of the bytes of
   each class). The row *(descriptors without a
   traced open)* collects the calls on descriptors without an open in the
   trace.

``io_access_pattern.csv``
   Written when the traces have POSIX or ANSI C reads or writes to regular
   files. One row per execution, operation, and access-pattern class
   (first, consecutive, strided, forward, backward, unknown offset), with
   the number of requests, bytes, time, and their shares of the operation.

``modelfactors.csv``
   Contains the application-level hierarchical efficiency and scalability
   factors computed by BasicAnalysis.

``efficiency_table*.csv``
   Contains efficiency metrics arranged in the format used to generate the
   corresponding static efficiency tables. The exact filename depends on the
   performance model being analyzed.

Additional model-specific CSV files may also be generated. For example,
OpenMP analyses can generate ``omp_talp_metrics.csv``, while MPI+GPU analyses
using the Heterogeneous Model can generate
``talp_metrics.csv``. For *nsys2prv* traces with GPU metrics, BasicAnalysis
also writes ``device_hwc_metrics.csv`` with the GPU hardware counter metrics
(percentages, and the GPC clock in MHz) and adds the integrals of the
counters to ``rawdata.csv``, and ``device_kernel_time_metrics.csv`` with the
averages of the counters during the kernels (Percentages over Kernel Time, in
%), the estimates during compute kernels only and the share of the compute
kernel time they are based on (the integrals of these samples are in
``rawdata.csv``), and ``sm_utilization_by_kernel_type.csv`` with the SM
Utilization of the counter samples with computation kernels, with
communication kernels and with both. GPU traces also give
``device_work_metrics.csv`` (Scaling Work: kernel time and the work of the
counters in seconds, and the work scalabilities in %),
``device_offload_breakdown.csv`` (U + W, the Host time in useful computation
or in GPU calls, the base of the Offloading Efficiency, in %: the useful
computation and each cause of the loss; and the other Host time, in % of the
Host time outside MPI), ``host_cuda_calls.csv`` (Host time split in %), with the
time of each group of CUDA calls in ``rawdata.csv``, and
``host_cuda_call_breakdown.csv`` (CUDA call breakdown: per call and trace,
the % of the Host time, the number of calls and the mean duration in µs),
and ``device_communication_breakdown.csv`` (Device communication breakdown:
per NCCL kernel, memory operation or ``--comm-kernels`` kernel and trace,
the % of the GPU time, the operations per GPU, the mean, median and maximum
duration in µs, and for copies and memset the bytes and the median and
maximum size) and ``device_copy_sizes.csv`` (per memory operation with a
size, range of size and trace: the operations, their time in µs and their
bytes)
(see :ref:`gpu-assessment-indicators`). GPU traces (Extrae and *nsys2prv*)
also give ``gpu_usage_metrics.csv``: the execution time, the compute kernels
and the communication outside compute kernels in seconds (mean of the GPUs),
GPU Busy and the Device communication
outside compute kernels, in seconds and in % of the GPU time, of the GPU
busy time and of the compute kernel time, the idle time of the GPUs by what
the Host does meanwhile, the kernel launches and durations, the kernel time
by duration, the streams per process and the memory copies in each direction
(number, volume and mean size); for Extrae traces also the
GPU activity during Host MPI. GPU traces also give ``kernel_launch_config.csv``
(per kernel and trace: % of the kernel time, launches, mean, minimum and
maximum duration, and for Extrae traces the grid and block sizes),
``kernel_scaling.csv`` (per kernel, compared with the reference),
``gpu_distribution.csv`` (per GPU and trace: processes, kernel-active time,
launches, mean kernel duration, communication outside compute kernels, and
idle time by what the Host does meanwhile) and ``gpu_imbalance_kernels.csv``
(per kernel and trace: the kernel time on the busiest GPU compared with the
mean of the GPUs).

When the analyzed traces use different programming models, BasicAnalysis
also writes:

``comparison_metrics.csv``
   Contains the comparison of the efficiency metrics of the traces, with the
   same rows as the comparison table printed on the terminal. Cells of
   metrics that do not apply to a programming model are empty. The
   reference-based metrics of this file, ``modelfactors.csv``, and
   ``other_metrics.csv`` are relative to the first trace. ``kernel_scaling.csv`` is written once per group, for example
   ``kernel_scaling_Extrae.csv`` and ``kernel_scaling_nsys2prv.csv``.

The availability of individual files and metrics depends on the programming
model, the information contained in the traces, the number of analyzed
execution configurations, and the selected analysis options.


Static Visualizations
---------------------

BasicAnalysis generates static visualizations of the performance metrics when
the required Python plotting dependencies are available.

Static plots are written to the ``plots-images/`` folder. Efficiency tables
are generated as both PNG and PDF files. Depending on the
performance model, the output includes files such as:

.. code-block:: text

   efficiency_table-matplot.png
   efficiency_table-matplot.pdf

or the corresponding global, hybrid, runtime-specific, or Heterogeneous
Model variants. For the Heterogeneous Model, ``efficiency_table_talp_matplot``
shows the Host and Device metrics together, and
``efficiency_table_talp_host_matplot`` and
``efficiency_table_talp_device_matplot`` show each execution domain on its
own, for example for presentations that focus on the host or on the device.
For *nsys2prv* traces with GPU metrics,
``efficiency_table_device_hwc_matplot`` shows SM Utilization and its
factors, and ``table_device_hwc_indicators_matplot`` shows the indicators
(GPU Active, Achieved Occupancy, Tensor Core Activity, DRAM Read and Write
Bandwidth and GPC Clock) with a single neutral colour, since they are not
efficiencies.

Each column of the static plots is labelled with its configuration, with
the same label as in the report (for GPU applications, processes × GPUs per
process, for example ``4 × 1 GPU``), and the trace identifier used in the
interactive report (``[T1]``, ``[T2]``, ...). A small caption below
each plot says what the labels mean, with the same text as the *Trace
columns* note of the report: for example *Configuration: MPI ranks*,
*Configuration: Parallel units (MPI ranks × threads/rank)*, or
*Configuration: Processes × GPUs per process* (``8 × 1 GPU`` alone could
also be read as 8 processes on one GPU). The standard output tables use the
same text as the header of the configuration column. When the traces have
different programming models, the columns have no common meaning and no
caption is shown. The trace identifiers
are used
so that the same trace can be referenced in a paper or in slides, even when
several traces have the same configuration. Metrics without a value for
any trace (for example IPC, Instruction and Frequency scalability when the
traces have no hardware counters) are not shown in the static efficiency
tables; the CSV files keep all the metrics.

When multiple execution configurations are analyzed, BasicAnalysis also
generates plots showing the evolution of performance metrics across the
configurations. In the Speedup and Efficiency plots, the configurations are
placed in the order of their trace identifier (``T1``, ``T2``, ...), evenly
spaced, as the columns of the tables; in GPU traces, they show the Host and
the Device lines when they are different. These include Speedup and Efficiency plots and, depending on
the programming model and available data, plots for:

* Global Efficiency and Parallel Efficiency;
* Load Balance and Communication Efficiency;
* Computation Scalability and its available factors;
* runtime-specific efficiency factors; and
* Host and Device metrics of the Heterogeneous Model.

Some multi-configuration analyses also generate Gnuplot ``.gp`` files
containing plotting instructions and the corresponding metric data, in the
``gnuplot-files/`` folder. Run them from that folder: the efficiency table
scripts read their CSV file from ``../data-csv/`` and write the image to
``../plots-images/``.

I/O metric plots are provided within the interactive report and are not
generated as separate static visualization files.

When the analyzed traces use different programming models, the static
efficiency tables and the scaling plots are not generated, because they
assume a single programming model. The comparison is available in the
terminal output, in ``comparison_metrics.csv``, and in the interactive report.


Run Log
-------

``basicanalysis.log``
   Contains the BasicAnalysis version, the date, the host, the working
   directory, and the command line of the run, followed by its standard
   output, warnings, and error messages, and the time when the run finished.
   The name can be changed with ``-o, --output <file>``, and the file is not
   written with ``--no-log``. See :ref:`sec:run-log`.


Intermediate Analysis Files
---------------------------

BasicAnalysis stores the intermediate data produced while analyzing each trace
under:

.. code-block:: text

   scratch_out_basicanalysis/

A separate subdirectory is created for each analyzed trace
(``scratch_out_basicanalysis/<trace>/``, see Output Folders). These
directories contain the Paraver/paramedir statistics used to derive timing,
hardware-counter, I/O, runtime-specific, and accelerator measurements.
paramedir, prv2dim, and Dimemas write them there directly.

The cfgs that BasicAnalysis writes for a trace, with the event codes of its
``.pcf`` (GPU calls, kernels, and NCCL or ``--comm-kernels`` kernels of
Extrae GPU traces; the views and hardware-counter cfgs of *nsys2prv*
traces), are written to ``paraver-cfgs/<trace>/``, so they can be opened in
Paraver with the trace and are kept with any ``--scratch`` value.

For accelerator traces, the intermediate data can also include Host,
GPU-stream, and memory-transfer statistics. GPU stream activity is subsequently
mapped and flattened to physical devices when constructing the Device
measurements used by the performance metrics.

OpenMP analyses include additional timing data used to characterize serial
execution, parallel-region load balance, and scheduling and fork/join
overhead.

When Dimemas simulation is applicable, Dimemas is available, and simulation
has not been disabled, the corresponding trace directory also contains the
simulation input, configuration, simulated trace, and paramedir statistics
obtained from the simulated execution.

These files represent intermediate analysis data. The summarized measurements
and computed metrics intended for direct inspection are provided separately by
the CSV files in ``data-csv/``. BasicAnalysis does not read the intermediate
files again in later runs: each run computes them again.

The Dimemas files are as large as the trace (the ``.dim`` input and the
simulated ``.sim.prv`` trace with its ``.sim.pcf`` and ``.sim.row``), so for
large traces the folder takes about twice the size of the traces. The
``--scratch`` option selects what is kept after the analysis of each trace:

``--scratch all`` (default)
   Keeps every intermediate file.

``--scratch stats``
   Removes the ``.dim``, ``.sim.prv``, ``.sim.pcf`` and ``.sim.row`` files of
   the Dimemas simulation. The Dimemas configuration
   (``<trace>_<N>P.dimemas_ideal.cfg``), to check the simulation, and the
   paramedir statistics, of the trace and of the simulation, are kept.

``--scratch none``
   Removes the folder of each trace after its analysis, and
   ``scratch_out_basicanalysis`` when it is left empty.