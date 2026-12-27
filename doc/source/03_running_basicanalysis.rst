.. _cha:running-basicanalysis:

Running BasicAnalysis
#####################

This chapter describes how to run the standard BasicAnalysis workflow and
configure the analysis.

For workflows in which trace analysis and metric computation need to be
performed independently, see :doc:`04_staged_workflow`.




Standard workflow
=================

The standard BasicAnalysis workflow is executed with ``modelfactors.py``:

.. code-block:: sh

   modelfactors.py [options] <list-of-traces>

The command accepts one or more Paraver traces in either uncompressed
``.prv`` format or compressed ``.prv.gz`` format.

BasicAnalysis writes its outputs (the Performance Report, the run log, and
the folders ``data-csv``, ``plots-images``, ``gnuplot-files``,
``paraver-cfgs`` and ``scratch_out_basicanalysis``; see :doc:`08_output`) in
the working directory. Run it from the folder of the traces or another working
folder, not from the BasicAnalysis folder:

.. code-block:: sh

   cd <folder of the traces>
   <basicanalysis-dir>/modelfactors.py <trace>.prv

When the working directory is the BasicAnalysis folder, the outputs would be
mixed with the BasicAnalysis files, so BasicAnalysis stops before the analysis
with a message that shows the command to use.

Trace filenames can be specified explicitly:

.. code-block:: sh

   modelfactors.py trace_1.prv trace_2.prv trace_3.prv

Wildcard expressions can also be used, for example:

.. code-block:: sh

   modelfactors.py *.prv

or for compressed traces:

.. code-block:: sh

   modelfactors.py *.prv.gz

BasicAnalysis automatically filters the input list to retain valid Paraver
traces, including compressed traces.

Traces simulated with *Dimemas* can also be analyzed. BasicAnalysis
recognizes them by their content, whatever their name, even when they are
copied without their ``.row`` file: *Dimemas* writes the date of the trace
header with a two-digit year (``#Paraver (05/11/26 at 14:47)``), while Extrae,
nsys2prv, and Paraver keep four digits; and the ``.row`` file written by
*Dimemas* starts with ``LEVEL SYSTEM SIZE 1`` followed by ``unnamed_1 ()``.
The name ``*.sim.prv`` is only used when the header cannot be read. The
metrics then describe the simulated execution, and a warning in the standard
output and in the report explains what *Dimemas* simulates (see
:ref:`simulated-traces-limitations`). When the ideal simulation of an input
trace would overwrite another input trace (``x.prv`` and ``x_<N>P.sim.prv``
given together), BasicAnalysis stops: analyze them in separate runs, rename
the simulated trace, or use ``--skip-simulation``.

By default, traces are ordered according to their parallel configuration
before the metrics are computed. When several execution configurations are
provided, BasicAnalysis uses them to evaluate performance and scalability
trends.


Metric workflow
===============

BasicAnalysis automatically selects the metric workflow according to the
programming models detected in the analyzed traces.

If all traces correspond to simple execution models, BasicAnalysis uses the
simple metric workflow. If at least one trace contains hybrid parallelism,
BasicAnalysis uses the hybrid metric workflow.

Therefore, users normally do not need to select the metric workflow
explicitly.

The metric workflow can be controlled manually with:

.. code-block:: text

   -m, --metrics {simple,hybrid}

The available modes are:

``simple``
   Force the use of the simple metric workflow.

``hybrid``
   Allow BasicAnalysis to use the hybrid metric workflow when required by the
   detected trace modes. If all analyzed traces correspond to simple
   execution models, BasicAnalysis automatically uses the simple metric
   workflow.

The default is ``hybrid``.


Scaling model
=============

The scaling model can be selected with:

.. code-block:: text

   -s, --scaling {weak,strong,auto}

The available modes are:

``strong``
   Use the strong-scaling formulation when computing scalability metrics.

``weak``
   Use the weak-scaling formulation when computing scalability metrics.

``auto``
   Let BasicAnalysis determine the scaling behavior from the analyzed
   executions.

The default is ``auto``.

User-defined workload
---------------------

When the workload of each execution is known, for example the batch size of
an inference or training run, it can be given instead of a scaling model:

.. code-block:: text

   --workload W1,W2,...

The values are the workload of each trace: sizes (for example batch sizes)
or ratios (for example ``1,4,16``). The workload ratio of each trace is its
value divided by the value of the reference trace, so both forms give the
same result. All values must be greater than zero, and the number of values
must be the same as the number of traces.

The values are matched, in order, with the ``.prv`` traces as they are given
on the command line. With a workload, the traces are **not sorted**: they
keep the command-line order, and the first trace is the reference. Shell
wildcards expand in alphabetical order (``b1``, ``b128``, ``b16``, ``b2``,
...), so the traces should be listed explicitly in the same order as the
values. The ratio used for each trace is printed in the scaling model
summary and shown in the **Scaling** section of the report, and the
**Metric details** of each scalability metric show the ratio used for that
metric and trace. In the efficiency tables of the report, the metrics
computed with a workload ratio are marked with a warning sign; its tooltip
gives the option and the ratios. With the distributed workflow
(:doc:`04_staged_workflow`), the order is set when the results are merged:
run ``merge_trace_results.py`` with ``--no-sort`` and the traces in the order
of the values, which ``compute_metrics_from_merged.py`` then matches with
the trace list of the merged file.

``--workload`` cannot be combined with ``--scaling weak`` or
``--scaling strong``.

For example, four vLLM runs on the same GPU with batch sizes 1, 8, 64, and
256:

.. code-block:: bash

   modelfactors.py --workload 1,8,64,256 \
       vllm_b1.prv vllm_b8.prv vllm_b64.prv vllm_b256.prv

Host and Device workloads
~~~~~~~~~~~~~~~~~~~~~~~~~

In the Heterogeneous Model (MPI+GPU, GPU without MPI, and nsys2prv traces), the
Host and the Device can have their own workload, when the work of one of
them does not grow like the workload of the application:

.. code-block:: text

   --host-workload W1,W2,...
   --device-workload W1,W2,...

The values follow the same rules as ``--workload``. Each scalability metric
uses the ratio of its level:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Options given
     - Ratio used
   * - ``--workload`` only
     - The same ratio for the Host, the Device, and the application
       (Speedup, Scaling Efficiency, and application Computation
       Scalability).
   * - ``--workload`` and ``--host-workload`` or ``--device-workload``
     - Each domain its own workload; the domain without one, and the
       application, the ``--workload`` ratio.
   * - ``--device-workload`` only
     - Device: its workload. Speedup and Scaling Efficiency: the Device
       workload. Host: the scaling detected from the Host measurements only
       (Host instructions, average Host useful time, and runtime), or the one
       forced with ``--scaling``: ratio 1 in strong scaling, ratio of Host
       threads in weak scaling.
   * - ``--host-workload`` only
     - Host: its workload. Device: the scaling detected from the Device
       measurements only, or the one forced with ``--scaling``. Speedup and
       Scaling Efficiency: the detected or forced scaling.

``--scaling`` can be combined with ``--host-workload`` or
``--device-workload`` when ``--workload`` is not given: it sets the scaling
of the domain without a workload. Application Computation Scalability
combines the useful time of both domains, each scaled by its ratio:

.. math::

   CompScale = \frac{U^{H}_{0} \cdot r_H + U^{D}_{0} \cdot r_D}
                    {U^{H}_{n} + U^{D}_{n}}

For example, if the GPU work grows with the batch size while the Host does
the same steps for every batch:

.. code-block:: bash

   modelfactors.py --device-workload 1,8,64,256 \
       vllm_b1.prv vllm_b8.prv vllm_b64.prv vllm_b256.prv

When only ``--workload`` is given, the Host takes the application workload,
which may not describe the work of the Host. The report then shows the Host
scalability metrics dimmed, and their Metric details say that the Host
workload was assumed.

In execution models with a single domain (MPI, MPI+OpenMP, OpenMP or
pthreads, Burst mode), ``--host-workload`` and ``--device-workload`` are
ignored with a warning.

With ``--workload`` or ``--device-workload``, the automatic detection of the
application is not used. The **Scaling model** of the report then lists,
for each level (Application, and Host and Device in the Heterogeneous
Model), the scaling used, how it was chosen (given with a workload option,
assumed from ``--workload``, forced with ``--scaling``, or detected from the
measurements of that level), and the ratio of each trace. The
reference is the first execution, as in weak and strong scaling (see
:doc:`05_methodology`).

The scaling model affects the computation and interpretation of scalability
metrics. The detected and selected scaling models are reported in the
**Scaling** section of the performance report.

See :doc:`05_methodology` and :doc:`06_metrics` for the definition and
interpretation of the scalability metrics.


Selecting the MPI+GPU metric model
==================================

For MPI+GPU applications, BasicAnalysis computes both the classic
multiplicative model and the TALP-based model.

The model displayed in the standard output can be selected with:

.. code-block:: text

   -pop-model, --pop_model_to_apply {classic,talp}

The available models are:

``classic``
   Display the classic multiplicative model in the standard output.

``talp``
   Display the TALP-based model in the standard output.

The default is ``talp``.

This option affects the model presented in the standard output. The
interactive Performance Report provides access to both models, allowing
users to inspect the complementary information provided by each one.

The classic and TALP-based models, including the Heterogeneous Model
(Host and Device metrics) associated with the TALP-based model, are
described in :doc:`05_methodology` and :doc:`06_metrics`.


Dimemas simulation
==================

Some communication-efficiency metrics require information obtained from an
idealized execution simulated with Dimemas.

Simulation can be disabled with:

.. code-block:: text

   -skip-simul, --skip-simulation

When this option is used, BasicAnalysis does not run the Dimemas simulation.
Metrics that depend on simulated execution information may consequently be
reported as unavailable.

The Dimemas input and simulated traces are kept in
``scratch_out_basicanalysis``. To save disk space with large traces, remove
them after the analysis of each trace with:

.. code-block:: text

   --scratch {all,stats,none}

``stats`` removes the ``.dim`` and simulated trace files and keeps the
Dimemas configuration and the statistics; ``none`` removes the intermediate
files of each trace. The default, ``all``, keeps everything (see
:doc:`08_output`).

Additional simulation options are available for traces containing OpenMP or
CUDA activity:

.. code-block:: text

   -somp, --simulation_openmp
   -scuda, --simulation_cuda

``--simulation_openmp``
   Enable simulation of OpenMP events.

``--simulation_cuda``
   Enable simulation of CUDA events. This option is experimental: see the
   warning below.

.. warning::

   With ``--simulation_cuda``, Dimemas can stop before the end of the trace
   without reporting an error (seen with Dimemas 5.6.0, at the first kernel
   launch). The MPI Serialization and Transfer efficiencies of that run are
   then wrong, even when their values look normal. Do not use them: run
   BasicAnalysis without this option, which is the default.

The role of Dimemas, the idealized execution, and the metrics that depend on
simulation are described in :doc:`06_metrics`.


Trace-mode detection
====================

BasicAnalysis automatically determines the programming and tracing mode of
the analyzed traces.

The source used for trace-mode detection can be selected with:

.. code-block:: text

   -tmd, --trace_mode_detection {pcf,prv}

``pcf``
   Detect the trace mode using the Paraver configuration file. This is the
   default.

``prv``
   Inspect the trace itself to determine the available instrumentation.
   This mode is useful for customized traces, such as filtered or cut traces,
   whose contents may no longer correspond exactly to the original ``.pcf``
   description.

The default is ``pcf``.


Trace ordering
==============

By default, BasicAnalysis orders the analyzed traces according to their
parallel configuration.

To keep the order of the command line instead, use:

.. code-block:: text

   --no-sort

With ``--workload``, ``--host-workload``, or ``--device-workload``, the
traces always keep the command-line order, so ``--no-sort`` is implied.

The former option ``-ord, --order_traces {yes,not}`` is still accepted, with
a warning, and will be removed in a future release: ``-ord not`` is
``--no-sort``.

Trace ordering is particularly relevant when several configurations are
analyzed because the first execution is used as the reference for several
relative performance and scalability metrics.

Preserving the input order is also useful when the analyzed traces are not a
scaling study, for example when comparing executions with the same parallel
resources but different problems, or executions that use different
programming models (see :ref:`sec:comparing-programming-models`). In these
cases, list the trace to be used as reference first and use ``--no-sort``.


.. _sec:comparing-programming-models:

Comparing programming models
============================

BasicAnalysis can compare executions that use different programming models,
for example a new MPI+CUDA implementation of an application with its legacy
MPI or MPI+OpenMP version, or the MPI+CUDA and MPI+HIP versions of the same
application.

The comparison is activated automatically when more than one trace is
analyzed and the traces do not all use the same programming model. No
additional option is required:

.. code-block:: sh

   modelfactors.py app_mpi.prv app_mpi_cuda.prv app_mpi_openmp.prv

When all traces use the same programming model, BasicAnalysis performs the
usual analysis and its output is not affected.

In the comparison:

* Each trace is described with the efficiency metrics of its own programming
  model. Metrics that do not apply to a programming model, such as Device
  metrics for an MPI execution, are left empty.
* Speedup, Efficiency, Global Efficiency, and the scalability metrics always use
  strong scaling and are relative to the first trace of the analysis. The
  scaling is not detected, and ``--scaling weak`` is ignored with a warning.
  When the executions do not solve the same problem, give their workloads with
  ``--workload``.
* A metric that the first trace does not have is relative to the first trace
  that has it. For example, after an MPI trace, the Device metrics are relative
  to the first trace with GPUs.
* The interactive report is the usual one, with all the traces. Each column is
  named with its group, for example ``8 [MPI]`` and ``4 × 1 GPU [MPI+CUDA]``.

By default, traces are ordered according to their parallel configuration (see
`Trace ordering`_), which also decides the reference. To choose the reference,
list it first and preserve the input order:

.. code-block:: sh

   modelfactors.py --no-sort app_mpi_8.prv app_mpi_16.prv \
                   app_cuda_1N.prv app_cuda_2N.prv

The comparison is supported for **Detailed** traces of MPI-based programming
models, such as MPI, MPI+OpenMP, MPI+CUDA, and MPI+HIP, and for *nsys2prv*
traces. If a trace set with different programming models contains a Burst
trace or another trace without MPI, BasicAnalysis stops and lists the traces
that cannot be compared. These traces should be analyzed separately.

Extrae and *nsys2prv* traces of the same application can be compared in the
same way:

.. code-block:: sh

   modelfactors.py --no-sort app_extrae_1N.prv app_extrae_2N.prv \
                   app_nsys_1N.prv app_nsys_2N.prv

Extrae traces of GPU applications without MPI are also accepted in this case.
All of them are relative to the first trace of the list.
Compare regions of the execution that are
equivalent in both tools. *nsys2prv* traces have the MPI metrics when they were
converted with the MPI events (``nsys2prv -t mpi_event_trace``), and the tools can measure different durations (see
:ref:`sec:methodology-programming-model-comparison`).

The comparison always uses the hybrid metric workflow, which covers all
MPI-based programming models, even when ``--metrics simple`` is selected.

The comparison is also available in the staged workflow
(:doc:`04_staged_workflow`). The methodology of the comparison is described in
:ref:`sec:methodology-programming-model-comparison`, and the corresponding
report views in :ref:`sec:report-programming-model-comparison`.


Parallel trace analysis
=======================

Independent traces can be analyzed concurrently to reduce the total analysis
time.

The number of concurrent workers is controlled with:

.. code-block:: text

   --jobs <number|auto>

``1``
   Analyze traces sequentially. This is the default.

``<number>``
   Analyze up to the specified number of traces concurrently.

``auto``
   Let BasicAnalysis determine an appropriate number of concurrent workers
   according to the available resources.

The estimated memory available to each worker can be controlled with:

.. code-block:: text

   --mem-per-worker-gb <value>

This option overrides the automatic memory estimate used when determining
parallel trace-processing capacity.

Parallel processing applies to independent trace analyses; it does not change
the performance metrics computed for each trace.


.. _sec:run-log:

Saving the standard output
==========================

The first line of the standard output is the command line of the run, as a
reference of the output that follows; the Execution Overview of the report
shows it too.

BasicAnalysis saves the command line and the standard output of each run in
``basicanalysis.log``, in the current directory. The output is also shown in
the console as usual. The file starts with the BasicAnalysis version, the
date, the host, the working directory, and the command line, quoted so that
it can be pasted in a shell to repeat the run, and ends with the time when
the run finished and its elapsed time. Warnings and error messages are also
saved. A new run in the same directory replaces the file.

.. code-block:: text

   -o, --output <file>

Save the log in ``<file>`` instead of ``basicanalysis.log``. ``--log <file>``,
the former name of this option, is still accepted.

.. code-block:: text

   --no-log

Do not save the log.


Efficiency thresholds
=====================

The efficiency values are classified as **Critical** below 60%,
**Attention** from 60% to 85%, and **Good** from 85%. These thresholds set
the colors of the efficiency tables, in the report and in the static
figures, and the interpretation shown in Metric Details. They can be
changed with:

.. code-block:: text

   --thresholds <critical>,<attention>

For example, ``--thresholds 50,80`` classifies the values below 50% as
Critical and the values from 80% as Good. The values must satisfy
``0 < critical < attention <= 100``. The thresholds apply to every
efficiency metric, including those with their own thresholds in
``metrics/definitions.yaml``, and are printed in the standard output. They do
not change the metric values or the CSV files.

The colors keep the same scale whatever the thresholds: the critical
threshold always falls on the orange-yellow boundary and the attention
threshold on the yellow-green boundary of the scale.

The thresholds can also be changed in each view of the report, without
running BasicAnalysis again (see :ref:`sec:report-thresholds`).


.. _sec:nsys2prv-events:

Event codes of nsys2prv traces
==============================

The labels, and sometimes the codes, of the events written by *nsys2prv*
change between *nsys2prv* versions, Nsight Systems versions, and machines
(for example, the GPU kernel event ``63000006`` was ``CUDA kernel`` and is
now ``CUDA kernel execution``). BasicAnalysis therefore looks up each event
it needs in the ``.pcf`` file of each trace: first by its known labels, then
by a label pattern (for example ``HIP kernel``), and finally by its usual
code, when only the label changed. The hardware counters are only looked up
by their name, never by code, because their codes depend on the sampled
metric set. Their names also depend on the metric set: some sets add the unit
(``GR Active [Throughput %]``) and others do not (``GR Active``), and some
write ``SMs Active`` and others ``SM Active``; both forms are accepted. When
the ``.pcf`` declares the counters but the trace has no sample of them,
BasicAnalysis says so in a warning. The
configurations are then rewritten for that trace with the codes found and
without labels. The standard output lists the code found for each event and
how it was found:

.. code-block:: text

   ==> nsys2prv events found in the .pcf:
       kernel             63000006   "CUDA kernel execution" (label)
       memcpy             63000001   "CUDA memcpy kernel" (label)
       ...
       memcpy values      d2d=3, d2h=4, h2d=5, memset=6 (value labels)

For traces converted with the MPI events (``nsys2prv -t mpi_event_trace``),
the region analyzed goes from the end of ``MPI_Init`` to the start of
``MPI_Finalize``, as Extrae records it, and it is printed in the standard
output. To analyze the whole trace instead:

.. code-block:: text

   --nsys2prv-whole-trace

When an event has both a new code and a new label, it is not found, and
BasicAnalysis prints a warning. Its code (or its label) can then be given in
a file:

.. code-block:: text

   --nsys2prv-events <file>

with one ``name = code`` or ``name = "label"`` line per event, for example:

.. code-block:: text

   # traces of machine X
   kernel = 63000009
   memcpy = "CUDA memcpy kernel"

The names are ``kernel``, ``memcpy``, ``nccl``, ``cuda_calls``, and the
hardware counters ``gpc_clock``, ``gr_active``, ``sms_active``,
``sm_issue``, ``tensor_active``, ``warps_in_flight``,
``unallocated_warps``, ``dram_read``, and ``dram_write``.

The same lookup can rewrite your own Paraver configurations for a trace:

.. code-block:: text

   python3 nsys2prvevents.py --pcf <trace>.pcf [--reference <old trace>.pcf] \
       [--nsys2prv-events <file>] [-o <folder>] <cfg> [<cfg> ...]

Without ``--reference``, the configurations are taken to use the usual
codes (``63000006`` for the kernels...). With ``--reference``, the ``.pcf``
of a trace the configurations already work with, every event of the
configurations is translated, including events BasicAnalysis does not use
(for example NVTX), by its label. The rewritten configurations are written
to ``cfgs-<trace name>`` (or the folder given with ``-o``), and the codes
used are printed.


.. _sec:no-complementary:

Efficiency metrics only (GPU traces)
====================================

For GPU traces, BasicAnalysis also calculates the *Complementary Metrics*,
which explain the factors of the Heterogeneous Model. They take an important
part of the analysis time. When only the efficiency metrics are needed:

.. code-block:: text

   --no-complementary

The efficiency metrics do not change. The report has no *Complementary
Metrics* view, and the CSV files of the view are not written. In
``rawdata.csv``, the values used only by them are ``Non-Avail``. The standard
output and the *Heterogeneous Model* view say that they were not calculated;
run BasicAnalysis again without the option to get them.

In a distributed analysis, give the option to ``analyze_trace.py``, which
does the work that the option saves. If one of the traces was analyzed with
it, the report has no *Complementary Metrics* for any trace.

.. _sec:comm-kernels:

Kernels counted as Device communication
=======================================

The Device communication is the time of the memory transfers of the GPU
streams (the *Memory transfer* state in Extrae traces, and the memory
copies and memsets in *nsys2prv* traces) and of the NCCL kernels, which are
found automatically with both tools. Every other kernel is useful time. Some
communication kernels are ordinary kernels, for example the kernels that
pack and unpack the buffers of an MPI halo exchange, the all-reduce kernels
of a framework, or a kernel that copies or accumulates the buffer of each
step of a ring exchange. They can be counted as Device communication with:

.. code-block:: text

   --comm-kernels <file>

with one pattern per line: a part of the kernel name or a regular
expression, case ignored. Lines starting with ``#`` are comments, for
example:

.. code-block:: text

   # halo exchange: pack and unpack the MPI buffers (CloverLeaf)
   clover_(un)?pack_message
   # ring exchange: buffer kernel of each ring step (nsys2prv)
   vectorized_elementwise_kernel

The patterns are Python regular expressions, so a line can select kernels
more precisely:

.. code-block:: text

   # only this kernel: ^ and $ fix the start and the end of the name
   ^vectorized_elementwise_kernel$
   # two kernels in one line
   all_reduce|all_gather
   # \ before ( ) [ ] . * + ? to find them as characters
   void copy_buffer\(float\*

A pattern can select more kernels than expected (``elementwise_kernel``
also selects ``unrolled_elementwise_kernel``): check the list of kernels in
the standard output. A line that is not a valid regular expression stops
BasicAnalysis with its line number.

The patterns are searched in the names of the kernels in the ``.pcf`` of
each trace, because the kernel ids change from trace to trace. In Extrae
traces the name is the full C++ name of the kernel, with its template
arguments, so a pattern can use any part of it (``clover_pack_message``
above is inside the name of a lambda). The standard output lists the
kernels found in each trace, with a short name, and their time, and warns
about patterns without a kernel in a trace:

.. code-block:: text

   ==> Kernels counted as Device communication (--comm-kernels):
       23: clover_pack_message_right
       24: clover_pack_message_left
       ...
   ==> Time of these kernels: 0.242 s (Device communication, not useful time)

The report lists them, with their time, for each execution under the Device
table of the *Heterogeneous Model* view.

The time of these kernels moves from the Device useful time to the Device
communication, which changes the Device Load Balance, Communication
Efficiency, Computation Scalability and Kernel Time. While they overlap a
kernel of another stream of the same GPU, the GPU stays useful. In Extrae traces, the
Runtime Model changes too, because its useful time includes the Device
useful time; the Host metrics do not change. The kernel profile of the
*Complementary Metrics* leaves these kernels out. In *nsys2prv* traces, the
hardware counters relative to Kernel Time keep the time of all the kernels,
because the counters are sampled for the whole GPU and include them. ``rawdata.csv`` gives the time
of these kernels and of all the kernels. The option is only used with GPU
traces; with other traces BasicAnalysis prints a warning and ignores it.


Maximum trace size
==================

The maximum input trace size accepted by BasicAnalysis can be controlled with:

.. code-block:: text

   -ms, --max_trace_size <MiB>

The default maximum size is 1024 MiB.

Traces larger than the configured limit are excluded from the analysis.
BasicAnalysis reports the traces that have been excluded. If every input trace
exceeds the limit, the analysis terminates without computing metrics.


Debug information
=================

Additional diagnostic information can be enabled with:

.. code-block:: text

   -d, --debug

This option is useful when validating trace detection, metric computation, or
report generation.


Version information
===================

The installed BasicAnalysis version can be displayed with:

.. code-block:: text

   -v, --version

For example:

.. code-block:: text

   $ modelfactors.py --version
   modelfactors.py 26.11.dev (8443d5d)

The version follows the format ``YY.MM[.N]`` (two-digit year and month). The
first release of a month is ``YY.MM``, for example ``26.11``, and the next
releases of the same month add a number: ``26.11.1``, ``26.11.2``. Between
releases, the version is the next release with ``.dev``. The value in
parentheses is the commit of the code: it is read from the git clone, or
written by ``git archive`` when a package is made from the repository, so
that every copy of BasicAnalysis can be identified. It is also written at
the beginning of the run log (see :ref:`sec:run-log`). Releases up to
``2026.09.17`` used the format ``YYYY.MM.DD``.


Command-line help
=================

The complete set of options supported by the installed BasicAnalysis version
can always be obtained with:

.. code-block:: sh

   modelfactors.py --help

The command-line help should be considered the authoritative reference for
the options available in a particular BasicAnalysis version.