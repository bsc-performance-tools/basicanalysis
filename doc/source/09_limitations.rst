Limitations
===========

This section summarizes the main limitations of the current BasicAnalysis
methodology and implementation. Metric-specific availability conditions are
described in :doc:`06_metrics`.


Simulation-Derived Metrics
--------------------------

Serialization Efficiency and Transfer Efficiency rely on an ideal execution
simulated with *Dimemas*. These metrics are therefore available only for
programming models and runtime events supported by the current BasicAnalysis
and *Dimemas* simulation workflow.

**BasicAnalysis** currently uses *Dimemas* simulation for MPI, MPI+OpenMP, and
MPI+CUDA applications.

For MPI+HIP applications, MPI Communication Efficiency can be computed from
the measured execution, but Serialization Efficiency and Transfer Efficiency
are reported as ``Non-Avail``. The current BasicAnalysis-*Dimemas* workflow
has not been validated for HIP accelerator events, and BasicAnalysis therefore
does not use simulation-derived communication submetrics for these
executions.

Simulation-derived metrics are also unavailable when *Dimemas* is not
installed, when the required simulation cannot be completed, or when
simulation is explicitly disabled with the ``--skip-simulation`` option.

.. _cut-traces-simulation:

Cut Traces and the Ideal Simulation
-----------------------------------

*Dimemas* writes a computation burst of a thread as Running in the simulated
trace only after that thread has processed its first event (other than the
idle markers that *prv2dim* writes at the start of each process). The bursts
before that event are simulated, so the ideal execution time is correct, but
no state is written for them. Serialization Efficiency takes the useful
computation of the ideal execution from the Running state of the simulated
trace, so these bursts would be missing.

In a complete *Extrae* trace this does not happen: every thread has events
(hardware counters) at its start. In a trace cut inside a computation phase
(for example, one iteration selected in Paraver), every process starts with a
long burst before its first event. Without a correction, Serialization
Efficiency is too low and Transfer Efficiency too high, and it can exceed 100%
(reported as ``Warning!``).

BasicAnalysis therefore checks the *Dimemas* trace (``.dim``) written by
*prv2dim* and the measured trace. *prv2dim* writes every interval outside MPI
as a computation burst, whatever its state; the measured trace decides
whether the time before the first event is computation. A trace cut inside an
MPI call starts with the rest of that call, and a thread can start in another
state: these threads are left as they are (that time is not useful
computation, and their first event makes *Dimemas* draw what follows). For
each thread whose time before its first event is mostly Running in the
measured trace, BasicAnalysis inserts one event, with value 0 and an event type that is not in the trace
and that *Dimemas* does not treat in a special way, just before that first
burst. In *Dimemas*, this event only marks that the thread has started: the
simulated execution time, the communications, and the other events do not
change, and the first bursts are drawn as Running. The standard output prints
a warning with the number of threads, the longest burst, and the event type
used. When no thread is affected, the ``.dim`` file is not changed.

Example: TLAB with 4 MPI processes, a 95.8 s cut inside one iteration whose
first bursts last 0.19 to 4.33 s. Without the correction, Serialization
Efficiency was 95.33% and Transfer Efficiency 102.37% (``Warning!``). With
it, they are 99.96% and 97.62%, which agrees with the ideal-network speedup
:math:`T_{ideal}/T` computed independently of the first burst.

A cut is still best started at an instant when every process is inside a
blocking MPI call, for example inside a synchronizing collective such as
``MPI_Allreduce``. A cut inside a non-blocking call (``MPI_Isend``,
``MPI_Irecv``...) separates a request from its completion, and *prv2dim* warns
about unmatched communications.

.. _simulated-traces-limitations:

Traces Simulated with Dimemas
-----------------------------

A trace simulated with *Dimemas* (for example, an ideal network or a faster
CPU) can be given as input. The metrics then describe the simulated execution,
and the following limitations apply:

* For a pure MPI simulation, *Dimemas* is run again on the simulated trace,
  as on any trace, and Serialization Efficiency and Transfer Efficiency are
  computed. *Dimemas* keeps the computation and the dependencies of the
  processes: with the same CPU speed, Serialization Efficiency stays that of
  the original trace, and Transfer Efficiency shows the effect of the
  simulated network (100% for an ideal network). Comparing them with the
  original trace compares the two networks.
* *Dimemas* simulates the MPI level: the main thread of each process, its
  computation, and its MPI calls. OpenMP and Pthreads worker threads and GPU
  streams have no states in the simulated trace, and the GPU stream labels do
  not identify the device. For MPI+OpenMP, MPI+Pthreads, MPI+CUDA, and MPI+HIP
  simulations, only the MPI-level metrics (MPI Parallel Efficiency, MPI Load
  Balance, MPI Communication Efficiency) are reported, and the average IPC only
  covers the main threads. *Dimemas* is not run again on these
  traces: its ideal simulation of a trace without the worker threads is wrong,
  so Serialization and Transfer Efficiency are reported as ``Non-Avail``.
* Hardware counters are copied unchanged from the original trace. IPC,
  frequency, and the Computation Scalability factors are consistent with the
  simulated time only when the simulation keeps the CPU speed (CPU ratio 1).
  With a faster CPU, for example, the same cycles take less time and Frequency
  Scalability grows by the CPU ratio.
* Average frequency is reported as ``Non-Avail``. It is computed as cycles per
  microsecond between counter events: *Dimemas* changes that time (the MPI
  time shrinks with the simulated network) while the cycles keep their
  measured values, which gives impossible values (33.9 GHz against 3.47 GHz in
  an ideal simulation of SIESTA). IPC and Frequency Scalability, computed over
  the useful time, are not affected.
* Some *Dimemas* outputs, observed with MPI+CUDA simulations, contain state
  records that end long after the end time of their own header. When the
  measured runtime exceeds the header end time by more than 1%, no metrics are
  reported for that trace.


Number of Parallel Runtimes
---------------------------

The Runtime Model has been validated for applications with up to two
parallel runtime levels, such as MPI+OpenMP and MPI+GPU.

Applications that combine a GPU runtime (CUDA, HIP, OpenCL) with a CPU
threading runtime (OpenMP, Pthreads, OmpSs), with or without MPI, for
example MPI+OpenMP+CUDA, have no performance model in BasicAnalysis: their
metrics would mix the Hybrid and Heterogeneous models without a defined
decomposition. BasicAnalysis prints the trace mode detected for each of these
traces and stops before computing any metric. The same check is done by
``analyze_trace.py`` and ``compute_metrics_from_merged.py``.

Which metrics can be computed for these applications is still to be
decided.


Hierarchical Execution Model
----------------------------

The Runtime Model assumes a hierarchical organization of the parallel
runtimes. For hybrid applications, MPI is considered the outer parallel level
and the second runtime, such as OpenMP, CUDA, or HIP, the inner parallel level.

The multiplicative runtime decomposition therefore assumes that the execution
of the inner parallel runtime is compatible with this hierarchical
organization.

For example, in an MPI+OpenMP application, when the master thread executes MPI
calls outside an OpenMP parallel region, the remaining OpenMP worker threads
are considered inactive. The corresponding unused thread capacity can then be
attributed to the OpenMP serial component.

Applications whose runtime behavior substantially violates the assumed
hierarchical organization, for example through concurrent useful activity
across runtime levels that the model treats as mutually exclusive, may not be
fully represented by the runtime decomposition.


Heterogeneous Model of GPU Applications
---------------------------------------

The Heterogeneous Model for MPI+CUDA and MPI+HIP applications
depends on the accelerator activity represented in the Paraver trace.

GPU traces can contain multiple execution streams associated with the same
physical device. BasicAnalysis maps these streams to physical devices and
flattens overlapping useful-computation and memory-transfer intervals before
constructing the Device metrics.

Consequently, the correctness of the Device metrics depends on BasicAnalysis
being able to identify the GPU streams and map them to their corresponding
physical devices from the trace information.

Device activity that is not represented in the trace, or accelerator
configurations for which the stream-to-device mapping cannot be established
correctly, cannot be fully characterized by the Device metrics of the
Heterogeneous Model.


.. _sec:gpu-trace-sources:

GPU Trace Sources: Extrae and nsys2prv
--------------------------------------

BasicAnalysis computes the Host and Device metrics for GPU traces generated
with Extrae and with *nsys2prv*. Both sources provide the metrics, but they
record different information, so some quantities are obtained under
different assumptions. The definitions are described in :doc:`06_metrics`.

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - Quantity
     - Extrae
     - nsys2prv
   * - Useful Device time
     - *Running* state of the GPU streams (kernel execution), without the NCCL
       kernels
     - Kernel events (``63000006``) of the GPU streams
   * - Device communication
     - *Memory transfer* state of the GPU streams and NCCL kernels (found by
       their event or their name)
     - Memory copies and ``memset`` (``63000001``) and NCCL kernels
       (``63000007``)
   * - ``memset`` on the device
     - Not recorded on the GPU streams: not counted as useful time or
       communication; it appears as idle device time
     - Counted as a memory operation (communication)
   * - ``memset`` on the host
     - Time in the call: Offloading loss
     - Time in the call: Offloading loss
   * - Number and size of the memory copies
     - From the communications between the Host and the GPU streams. Some
       calls may be missing: in one application, ``cudaMemcpy2DAsync`` was
       not recorded
     - From the ``Memcopy size`` event (``63000002``), with the copies
       between GPUs
   * - Useful Host time
     - *Running* state of the host threads
     - Elapsed time minus the time in CUDA calls
   * - Host hardware counters (IPC, instructions, frequency)
     - Available when recorded
     - Not available
   * - GPU hardware counters
     - Not available
     - Available when the report includes GPU metrics (``Metrics GPU<n>``
       threads)
   * - MPI level (MPI+CUDA)
     - *Running* state outside MPI and MPI events
     - MPI events (``50000001``-``50000005``) of ``nsys2prv -t
       mpi_event_trace``; region from the end of ``MPI_Init`` to the start of
       ``MPI_Finalize`` by default
   * - *Dimemas* simulation
     - Available for MPI+CUDA
     - Not available

**Assumptions for nsys2prv traces**

* **Useful Host time.** Without state records, the useful Host time is the
  elapsed time minus the time inside CUDA runtime and driver calls (and MPI
  calls, when the trace has MPI events). It includes any Host time outside
  those calls, such as interpreter, waiting,
  or I/O time in Python applications. Offloading Efficiency is therefore
  an upper bound of the efficiency that would be obtained with state records.
* **One Host unit per process.** Each process with GPU streams is analyzed
  through the thread with the most time inside CUDA calls; the helper threads
  recorded by Nsight Systems are not Host units. In applications where
  several threads of a process launch GPU work, only the busiest one is
  analyzed.
* **Processes without GPU streams.** Only the processes with GPU streams are
  analyzed as Host. Processes that do not offload work to the accelerator are
  reported in the standard output and are not included in the metrics. When
  their threads call CUDA (for example, a driver process that synchronizes
  the GPU), they are listed in the standard output, with the reason.
* **Memory operations.** Following the TALP device model, ``memset`` and all
  memory copies count as communication. *nsys2prv* does not distinguish
  Device-to-Device copies within a GPU from copies between GPUs, so both are
  counted as communication.
* **MPI events.** Without the MPI events (``nsys2prv -t mpi_event_trace``),
  the time in MPI calls is counted as useful Host time and the MPI level is
  not computed. With them, a rank is represented by its thread that calls
  MPI; applications that call MPI from several threads of a process are
  not modelled.
* **Region of interest.** For traces with MPI events, the metrics are
  computed by default from the end of ``MPI_Init`` to the start of
  ``MPI_Finalize`` (``--nsys2prv-whole-trace`` analyzes the whole trace).
  Otherwise the metrics are computed over the whole trace,
  which BasicAnalysis assumes is the region of interest, as for Extrae
  traces. When the trace includes initialization (for example, loading model
  weights), that phase is part of the metrics, and it can dominate them: in
  a vLLM benchmark, the inference phases started at 38.6 s of a 53.7 s
  trace. The trace should therefore be cut to the region of interest with
  the Paraver Cutter before the analysis; the NVTX ranges recorded by
  *nsys2prv* (event ``9600``) show where the application phases start and
  end. BasicAnalysis reports one set of metrics for the analyzed trace and
  does not break them down per NVTX range: comparing phases is part of the
  detailed analysis in Paraver.
* **No Runtime Model in the report.** The report shows only the
  Heterogeneous Model for *nsys2prv* traces. The Runtime Model combines
  the Host units and the devices in a single Load Balance and Global
  Efficiency, which conflict with the Host and Device metrics. Its values remain in ``modelfactors.csv``. When a report
  includes Extrae and *nsys2prv* traces, the Runtime Model is not shown
  for any of them.
* **Event codes.** The events are looked up in the ``.pcf`` of each trace
  by their known labels, a label pattern, or their usual code (see
  :ref:`sec:nsys2prv-events`). An event with both a new code and a new
  label is not found: BasicAnalysis warns, and its code must be given with
  ``--nsys2prv-events``. When the ``.pcf`` uses the same code for two events
  (*nsys2prv* has written ``9500`` for an NVTX domain and for a network
  metric), paramedir cannot tell them apart, and BasicAnalysis warns if one
  of them is an event it uses.
* **Programming models and validation.** Only CUDA is supported; the
  configurations use the CUDA event types of *nsys2prv*. The metrics have
  been validated with single-GPU traces and with a multi-node trace of 32
  GPUs (one GPU per process, NCCL collectives); several GPUs per process and
  shared GPUs are covered by the implementation but have not yet been
  validated with real traces.
* **Nodes.** *nsys2prv* does not record the node of each process: traces
  merged from several nodes place every process on the same node, and the
  device numbers repeat on each node. When the trace has more
  ``Metrics GPU<n>`` threads than GPUs identified by node and device number,
  BasicAnalysis assumes that each process uses its own GPUs (processes do not
  share a GPU). Without GPU metrics threads this cannot be checked: processes
  with the same device number are then analyzed as sharing the GPU, and
  BasicAnalysis prints a warning.
* **Trace metadata.** The ``.row`` file is required to identify the GPU
  streams, the GPU metrics threads, and the host threads.
* **GPU hardware counters.** The GPU metrics are sampled for the whole GPU
  (every 100 µs by default), so they cannot be attributed reliably to
  individual kernels, which are often shorter than the sampling period or
  run concurrently on several streams. BasicAnalysis reports them as
  averages while the GPU is active (each counter integral divided by the GR
  Active integral; the GPC clock weighted by GR Active), which do not need
  that attribution; they are not valid per kernel. Additional assumptions:

  * The sampled values are integers, so low percentages (for example, SM
    Issue) lose precision.
  * An idle GPU reports GR Active = 1%, never 0%, with SMs Active and SM
    Issue = 0. *nsys2prv* copies the values of the Nsight Systems report
    unchanged, so this floor comes from Nsight Systems; no official Nsight
    documentation of it has been found. These samples are included in the
    GR Active integral, so GPU Active is slightly overestimated and the
    metrics divided by GR Active (SM Coverage, SM Utilization, Tensor Core
    Activity, DRAM bandwidth, and GPC Clock) are slightly underestimated. The
    effect grows with the idle time: in the vLLM traces analyzed, the idle
    samples are 5.1% of the GR Active integral for a mostly idle GPU (SM
    Coverage 46.43% instead of 48.92%) and 0.8% for a busy GPU (94.42%
    instead of 95.18%). SM Issue Efficiency and Achieved Occupancy are not
    affected.
  * The DRAM bandwidth averages assume that the DRAM traffic happens while
    GR Active is above 0. Copies done by the copy engines outside kernels
    (host-device and peer copies) move data through DRAM with GR Active
    about 0, so they raise DRAM Read and Write Bandwidth, which can then
    exceed 100% in executions dominated by copies.
  * The GPC clock is recorded in Hz although its label says MHz;
    BasicAnalysis converts averages above 10\ :sup:`5` to MHz.
  * The control window of the configurations assumes that the GPC clock is
    sampled during the whole execution.
  * The integrals cover the whole trace as loaded by Paraver, including the
    samples written after the end declared in the header, and the last
    sample of each GPU is extended until the end of the trace. GPU Active is
    computed over that same period. When the sampling of the GPUs ends at
    different times, GPU Active is overestimated (in a 32-GPU trace, 97.06%
    instead of 93.36% for the measured samples only).
  * With several GPUs, the counters of all ``Metrics GPU<n>`` threads are
    added.
  * The *Avg* variants of the warp counters are not used: values that
    underflow (for example, 4294967293) have been observed.

**Limitations for Extrae traces**

* The device-side execution of ``cudaMemset`` and ``cudaMemsetAsync`` is not
  recorded on the GPU streams; only the host-side call is recorded. Its
  device time therefore lowers Device Orchestration Efficiency instead of
  Device Communication Efficiency.
* Extrae does not record the direction of memory copies, so Device-to-Device
  copies within a GPU are counted as communication, as in *nsys2prv* traces.

The differences between the two sources are small in the traces analyzed so
far, but they should be considered when comparing Extrae and *nsys2prv*
traces of the same application.


.. _limitations-io:

I/O Analysis
------------

The I/O metrics characterize the time of the File I/O captured in the
trace: the POSIX, ANSI C, and MPI-IO calls recorded by Extrae, classified into
Data Access and File Management.

The following assumptions and limitations apply:

* **Nested calls.** Extrae does not trace, by default, the POSIX calls
  performed inside MPI-IO calls. BasicAnalysis assumes this default; if the
  internal POSIX calls were traced, their time would be counted twice.
* **MPI_File_open in Fortran.** Extrae does not instrument the Fortran
  ``mpi_file_open``. In Fortran applications that use MPI-IO, the time of the
  opens counts as useful time, which increases I/O Efficiency, File
  Management Efficiency, and the useful time of the execution, and the Open
  metrics do not include it. BasicAnalysis prints a warning, and adds a note
  to the *Which calls take the time?* card of the report, when a trace has
  ``MPI_File_close`` calls but no ``MPI_File_open`` calls.
* **I/O library computation.** The CPU work of I/O libraries (for example
  HDF5 compression or metadata handling) is not distinguished from the
  application computation and counts as useful time. A library that spends
  more CPU time therefore increases I/O Efficiency.
* **Descriptor types.** Calls on non-file descriptors (standard output,
  sockets, pipes) are counted as File I/O; only the access pattern
  excludes them.
* **I/O not visible in the trace.** Extrae instruments only some of the I/O
  calls (checked in Extrae 5.1.3 and 5.1.10). The time of the other calls
  counts as useful time, which increases I/O Efficiency:

  * Calls that flush data: ``fsync``, ``fdatasync``, ``fflush``, and
    ``MPI_File_sync``. A write can return as soon as the data is in the
    page cache, so these calls can hold most of the cost of writing.
  * Metadata calls: ``stat``, ``unlink``, ``rename``, ``mkdir``,
    ``ftruncate``, and ``MPI_File_delete``.
  * Other calls: ``creat``, ``openat``, ``dup``, ``MPI_File_seek``, and
    ``MPI_File_set_view``.
  * Formatted C I/O: ``fprintf``, ``fscanf``, ``fgets``, and similar calls
    are not instrumented, and the reads and writes that they perform may not
    be visible either.
  * Memory-mapped I/O (``mmap``), asynchronous I/O (``aio_*``), the
    nonblocking MPI-IO calls (``MPI_File_iread``, ``MPI_File_iwrite``), and
    I/O performed by threads that are not instrumented.

* **Whole-execution aggregation.** The metrics describe the whole execution;
  applications with distinct I/O phases (for example, a write phase and a
  read phase) should be inspected per phase in Paraver.
* **Critical path.** I/O Load Balance and Global I/O Efficiency
  assume that the units synchronize after each kind of I/O call, so that the
  others wait for the slowest unit. When the I/O of a unit overlaps the
  computation of the others, they underestimate the efficiency.
* **Request sizes.** The volume and the request-size distribution include
  the read and write calls whose request size is recorded in the trace (see
  the request-size coverage). The MPI-IO size is the requested size (count
  times the datatype size), which may be more than the bytes read at the end
  of a file. The nonblocking MPI-IO calls (``MPI_File_iread``,
  ``MPI_File_iwrite``) are not instrumented by Extrae. Zero-byte requests
  are not counted. When
  a call starts before the previous call of the same thread has ended
  (unclosed or nested calls, rare in Extrae traces), only the later call is
  counted.
* **Files.** Only the POSIX and ANSI C calls are attributed to files: MPI-IO
  records neither the file name nor the file handle. A call is attributed
  through its descriptor to the last ``open`` or ``fopen`` of the process
  that returned it; calls on descriptors opened before the tracing starts
  or with calls that Extrae does not instrument (``openat``, ``creat``,
  ``dup``), and after an ``open`` or ``fopen`` without a file name in the
  trace, are not attributed to a file (see the file-name coverage). Files
  are identified by the name passed to ``open``: the same file opened with
  different paths (relative and absolute, or through links) appears as
  several files. A failed ``open`` counts as an open of the file.
* **Access pattern.** The offset of the reads and writes is rebuilt from
  the ``open`` calls, the seeks, and the request sizes. Extrae records the
  seek offset without its origin (``whence``): every seek is taken as
  absolute (``SEEK_SET``), so a relative seek (``SEEK_CUR``, ``SEEK_END``)
  misplaces the following requests of the descriptor, and so does
  ``rewind``, which is not instrumented. The seek offset is
  recorded only by recent Extrae versions; with older versions, the
  position is unknown after the first seek. The size is the requested size,
  so a short read advances the position too far. The open flags are not
  recorded: the writes to a file opened with ``O_APPEND`` go to its end,
  whatever the position. The ``pread``/``pwrite`` family, MPI-IO, and
  descriptors without a traced ``open`` (until their first seek) have no
  known offset (see the offset coverage). ``fread``/``fwrite`` show the
  pattern presented to the C library, before its buffering. The pattern is
  given per process: how the regions of several processes fit together in a
  shared file is not analyzed.

These metrics do not characterize achieved I/O bandwidth, storage-system
utilization, or filesystem contention. They identify whether File I/O has a
significant execution-time contribution, which component (Data Access or
File Management) is responsible, and how it is distributed, but they do not
by themselves determine the underlying storage-system cause.

When I/O activity represents a significant performance factor, detailed trace
analysis or specialized I/O performance-analysis tools may be required for
further diagnosis.


.. _sec:limitations-comparison:

Comparison of Programming Models
--------------------------------

The comparison of executions that use different programming models is
supported for Detailed traces of MPI-based programming models, such as MPI,
MPI+OpenMP, MPI+CUDA, and MPI+HIP, and for *nsys2prv* traces. Burst traces and
other traces without MPI cannot be included in such a comparison and must be
analyzed separately (Extrae traces of GPU applications without MPI can be
compared with *nsys2prv* traces).

In *nsys2prv* traces without MPI events, Host Parallel Efficiency and
Offloading Efficiency count the time in MPI as useful and are not directly
comparable with those of Extrae traces. With MPI events, both tools have the
same Host factors. The Device metrics have the same
definitions in both tools, except that ``memset`` on the GPU is not recorded in
Extrae traces. Differences between the two tools also
include their different overhead and, when the traces are cut, the region that
each one covers.

The duration of the kernels can also differ. In SIESTA (4 to 32 GPUs, the same
region and practically the same number of kernels with both tools), every
kernel was on average 5.4 to 5.7 microseconds longer in the Extrae traces. The
mean kernel duration in the *nsys2prv* traces was only 5 to 7 microseconds, so
the Device useful time of the Extrae traces was 1.8 to 2.2 times larger, and
Device Parallel Efficiency was higher (for example, 11.2% and 7.3% with 4
GPUs). Compare the number of kernels and their mean duration before
interpreting a difference in the Device metrics.

The time of the CUDA calls on the Host differs too. In the same SIESTA traces, a
kernel launch took about 12 microseconds in Extrae and 3.2 to 3.6 microseconds
in *nsys2prv*, and the Host time in CUDA calls was about 3 times larger in
Extrae. Offloading Efficiency was 64% to 77% in Extrae and 91% to 94% in
*nsys2prv*. Part of this difference comes from the time in MPI, which is
excluded in Extrae traces and counts as useful in *nsys2prv* traces. The rest
comes from the longer CUDA calls. The two values should therefore not be
compared directly.

Scalability metrics, Global Efficiency, Efficiency, and the detection of the
scaling model are not computed across programming models, because they would
compare computation performed on different kinds of resources. Speedup is
computed relative to the first trace and should be interpreted as a comparison
of elapsed times. When the compared executions solve different problems or
problem sizes, Speedup does not represent a performance improvement of the
same computation.

The comparison relates metrics that represent the same performance factor in
each programming model, but these metrics may be computed from different
quantities. For example, the MPI metrics of an MPI execution are based on
useful computation, while those of a hybrid execution are based on the time
spent outside MPI. Small differences between executions should therefore be
interpreted with care.

The interactive report embeds the complete report of each programming model.
When many programming models are compared, the report file is therefore
larger than the report of a single analysis.
