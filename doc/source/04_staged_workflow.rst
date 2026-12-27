.. _cha:staged-workflow:

Staged Analysis Workflow
########################

BasicAnalysis can separate trace processing from metric computation by using
a staged analysis workflow.

Instead of analyzing all traces and computing the final metrics in a single
``modelfactors.py`` execution, the analysis can be divided into three
independent stages:

#. **Trace analysis**: analyze each Paraver trace and generate a raw-data JSON
   file.
#. **Raw-data merge**: combine the per-trace raw-data files into a single
   merged dataset.
#. **Metric computation**: compute the efficiency metrics and other performance
   indicators, tables, plots, and performance report.

The workflow can be summarized as:

.. graphviz:: graphs/04_basic_analysis_workflow.dot
   :align: center

The staged workflow is particularly useful when analyzing multiple large or
computationally expensive traces. Because each trace is analyzed independently,
trace processing can be distributed across different jobs or compute nodes.
This is especially useful when trace processing or simulation requires
significant memory or execution time.

The independent per-trace results also make the analysis more flexible. Once
a trace has been successfully analyzed, its raw-data file can be preserved and
reused in subsequent stages. If a trace needs to be reanalyzed, only that trace
has to be processed again, and the resulting raw-data files can then be merged
without repeating the other trace analyses.

Finally, separating trace processing from metric computation allows the final
metrics and reports to be regenerated from previously extracted raw data
without processing the original traces again.


Trace analysis
==============

The first stage is performed with ``analyze_trace.py``:

.. code-block:: sh

   analyze_trace.py [options] [trace_list ...]

The command accepts Paraver traces in both uncompressed ``.prv`` format and
compressed ``.prv.gz`` format.

For example:

.. code-block:: sh

   analyze_trace.py trace_1.prv trace_2.prv trace_3.prv

Compressed traces can be analyzed directly:

.. code-block:: sh

   analyze_trace.py trace_1.prv.gz trace_2.prv.gz

Wildcard expressions can also be used:

.. code-block:: sh

   analyze_trace.py *.prv

The trace-analysis stage performs the operations required to prepare the raw
performance information for each execution. Depending on the selected
analysis model, this includes:

* validating the input trace;
* detecting the programming model and trace mode;
* extracting performance data from the trace; and
* running the required Dimemas simulations when applicable.

Each successfully analyzed trace produces an independent raw-data JSON file.
These files contain the information required by the later metric-computation
stage, so the original trace does not need to be analyzed again when only the
final metrics or reports need to be regenerated.


Analysis configuration
----------------------

The trace-analysis stage supports the analysis options that affect raw-data
extraction and simulation, including trace-mode detection, simulation
configuration, trace-size limits, and parallel processing of independent
traces.

For example:

.. code-block:: sh

   analyze_trace.py --jobs auto *.prv

can analyze independent traces concurrently.

The main analysis options are described in :doc:`03_running_basicanalysis`.
The complete set of options supported by the installed version can be obtained
with:

.. code-block:: sh

   analyze_trace.py --help

``analyze_trace.py`` saves its command line and standard output only when
``-o, --output <file>`` is given, because the per-trace jobs may run in the
same directory; give each job its own file, for example
``-o analyze_trace_1.log``. ``compute_metrics_from_merged.py`` saves them in
``basicanalysis.log`` by default (see :ref:`sec:run-log`).

The raw data of each trace is written to ``<trace>.rawdata.json`` in
``--output-dir``, with the folder name of the trace (see
:ref:`Output Folders <output-folders>`): traces with the same name in
different folders get different files when they are analyzed by the same
command, or by the tasks of the same batch job. Analyzed by separate
commands, give each command its own ``--output-dir``.


Merging raw data
================

After the required traces have been analyzed, their raw-data JSON files can be
combined with ``merge_trace_results.py``:

.. code-block:: sh

   merge_trace_results.py --output merged_rawdata.json <rawdata-files>

For example:

.. code-block:: sh

   merge_trace_results.py --output merged_rawdata.json *.rawdata.json


By default, the merge stage orders traces according to the number of
processes. Use ``--no-sort`` to keep the order of the command line (the
former ``-ord not`` is still accepted). Note that ``--output`` of
``merge_trace_results.py`` is the merged JSON file, not a log.

The merge operation combines the independent trace-analysis results into a
single dataset that can be used for comparative and scalability analysis.

The merged file preserves the information required for metric computation,
including the analyzed trace set, trace metadata, raw performance data, and
parallel-configuration information.

Raw-data files do not need to have been generated in the same
``analyze_trace.py`` execution. This makes it possible to analyze traces
independently or to replace the raw data corresponding to a trace that needed
to be reanalyzed.

The available command-line options can be displayed with:

.. code-block:: sh

   merge_trace_results.py --help


Computing metrics from merged data
==================================

The final stage computes the performance metrics and generates the analysis
results from the merged raw-data file:

.. code-block:: sh

   compute_metrics_from_merged.py --merged-input merged_rawdata.json [options]

For example:

.. code-block:: sh

   compute_metrics_from_merged.py --merged-input merged_rawdata.json

This stage does not analyze the original Paraver traces. It consumes the
previously extracted raw data and computes the final efficiency metrics,
tables, plots, and interactive performance report.

This separation is useful when the metric configuration or report generation
needs to be repeated without rerunning the more expensive trace-analysis
stage.


Metric configuration
--------------------

Options that affect final metric computation can be specified at this stage.
These include the metric workflow, scaling model, and the performance model
used for MPI+GPU applications.

For example:

.. code-block:: sh

   compute_metrics_from_merged.py \
       --merged-input merged_rawdata.json \
       --scaling strong

or:

.. code-block:: sh

   compute_metrics_from_merged.py \
       --merged-input merged_rawdata.json \
       -pop-model classic

The complete set of options can be displayed with:

.. code-block:: sh

   compute_metrics_from_merged.py --help


Reanalyzing failed traces
=========================

One of the main advantages of the staged workflow is that an unsuccessful
trace analysis does not require all traces to be processed again.

For example, suppose three traces are analyzed:

.. code-block:: sh

   analyze_trace.py trace_1.prv trace_2.prv trace_3.prv

and the analysis succeeds for ``trace_1`` and ``trace_3`` but fails for
``trace_2``.

After resolving the problem affecting ``trace_2``, only that trace needs to
be analyzed again:

.. code-block:: sh

   analyze_trace.py trace_2.prv

The available raw-data files can then be merged:

.. code-block:: sh

   merge_trace_results.py --output merged_rawdata.json *.rawdata.json

and the final metrics regenerated:

.. code-block:: sh

   compute_metrics_from_merged.py --merged-input merged_rawdata.json

The successful analyses of ``trace_1`` and ``trace_3`` therefore do not need
to be repeated.


Complete example
================

A complete staged analysis can be performed as follows.

First, analyze the traces:

.. code-block:: sh

   analyze_trace.py trace_1.prv trace_2.prv trace_3.prv

Second, merge the generated raw-data files:

.. code-block:: sh

   merge_trace_results.py --output merged_rawdata.json *.rawdata.json

Finally, compute the performance metrics and generate the reports:

.. code-block:: sh

   compute_metrics_from_merged.py --merged-input merged_rawdata.json

The resulting analysis follows the same performance-analysis methodology as
the standard BasicAnalysis workflow. The difference is that raw-data
extraction and final metric computation are performed as independent stages.


Running on several nodes
========================

``analyze_trace.py`` can run as several tasks of a batch job, for example
one task per node. Every task receives the same list of traces and analyzes
its share of them; the raw-data files are then merged and the metrics are
computed once, after all the tasks have finished.

The traces are split by size: the largest trace first, each trace to the
task with the least size so far, so that the most expensive analyses start
first and the tasks finish at similar times. Every task computes the same
split from the trace list, so the tasks do not need to communicate. A task
with no trace (more tasks than traces) finishes without analyzing anything.

The task is taken from SLURM with ``--slurm``:

* in a job array (``sbatch --array``), from ``SLURM_ARRAY_TASK_ID``,
  counted from the first index of the array; the array must be a range with
  step 1, for example ``--array=0-7``;
* otherwise, from ``SLURM_PROCID`` and ``SLURM_NTASKS`` (the tasks of
  ``srun``).

With other schedulers, give the task with ``--task-index <i>`` (from 0) and
``--task-count <n>``.

The tasks can write in the same working directory and ``--output-dir``.
``--scratch stats`` or ``--scratch none`` save disk space on the shared
file system: each task cleans the intermediate files of its traces.
Give each task its own log file with ``-o``. Inside a task, ``--jobs auto``
still analyzes its traces in parallel on the cores of its node.


One job with ``srun``
---------------------

``srun`` starts one task per node and returns when all of them have
finished; the rest of the job script, which runs once, merges the raw data
and computes the metrics:

.. code-block:: sh

   #!/bin/bash
   #SBATCH --job-name=basicanalysis
   #SBATCH --nodes=4
   #SBATCH --ntasks-per-node=1
   #SBATCH --cpus-per-task=112
   #SBATCH --time=02:00:00

   BA=/path/to/basicanalysis

   # Run in the folder of the traces (not in the BasicAnalysis folder).
   cd /path/to/traces

   # 1. Trace analysis: each task analyzes its share of the traces.
   srun bash -c "$BA/analyze_trace.py --slurm --jobs auto \
       --output-dir rawdata -o analyze_trace_\${SLURM_PROCID}.log *.prv"

   # 2. and 3. Once: merge the raw data and compute the metrics.
   $BA/merge_trace_results.py --output merged_rawdata.json \
       rawdata/*.rawdata.json
   $BA/compute_metrics_from_merged.py --merged-input merged_rawdata.json

The ``bash -c`` runs the command in each task, so that ``SLURM_PROCID``
gives each task its own log file. Replace ``*.prv`` with the list of
traces; every task must receive the same list.


A job array and a dependent job
-------------------------------

Each task of the array is an independent job, scheduled when resources are
available. A second job, which starts only when all the tasks have finished
successfully, merges the raw data and computes the metrics.

``analyze.sh``:

.. code-block:: sh

   #!/bin/bash
   #SBATCH --job-name=ba-analyze
   #SBATCH --array=0-3
   #SBATCH --nodes=1
   #SBATCH --cpus-per-task=112
   #SBATCH --time=02:00:00

   BA=/path/to/basicanalysis
   cd /path/to/traces
   $BA/analyze_trace.py --slurm --jobs auto --output-dir rawdata \
       -o analyze_trace_${SLURM_ARRAY_TASK_ID}.log *.prv

``metrics.sh``:

.. code-block:: sh

   #!/bin/bash
   #SBATCH --job-name=ba-metrics
   #SBATCH --nodes=1
   #SBATCH --time=00:30:00

   BA=/path/to/basicanalysis
   cd /path/to/traces
   $BA/merge_trace_results.py --output merged_rawdata.json \
       rawdata/*.rawdata.json
   $BA/compute_metrics_from_merged.py --merged-input merged_rawdata.json

Submit them with a dependency:

.. code-block:: sh

   jobid=$(sbatch --parsable analyze.sh)
   sbatch --dependency=afterok:${jobid} metrics.sh

If a task fails, the metrics job does not start. Analyze the traces of that
task again (``--task-index``/``--task-count``, or ``sbatch --array`` with
its index), then submit ``metrics.sh``.


Choosing between the workflows
==============================

The standard workflow with ``modelfactors.py`` is convenient for direct
analysis when all traces can be processed in a single execution.

The staged workflow is preferable when:

* a large number of traces must be analyzed;
* individual trace analyses are expensive;
* traces are processed at different times or on different systems;
* failed traces need to be reanalyzed independently;
* the traces are analyzed on several nodes of a cluster; or
* metrics and reports need to be regenerated without repeating trace
  processing.

Both workflows ultimately use the same BasicAnalysis metric models and
performance-analysis methodology.