# Release Notes

## Unreleased

### Versioning

- New version format **YY.MM[.N]**: two-digit year and month, without the
  day. The first release of a month is `YY.MM` (for example `26.11`), and the
  next releases of the same month add a number: `26.11.1`, `26.11.2`. Tags
  are `vYY.MM[.N]`. Earlier releases used `YYYY.MM.DD` (the last one is
  `2026.09.17`), so tools that sort versions as numbers place `26.11` before
  them.
- Between releases, the version is the next release with `.dev`, for example
  `26.11.dev`. `--version` and the run log also show the commit of the code,
  for example `26.11.dev (8443d5d)`, read from the git clone or written by
  `git archive` in packages made from the repository.
- `2026.10.05` was prepared but never released: its changes are now part of
  this release.
- The design notes in `doc/design/` are internal and are no longer included
  in the packages made with `git archive` (`export-ignore`).
- The packages made with `git archive` include only the User Guide PDF
  (`doc/BasicAnalysisDocumentation.pdf`), not the documentation sources
  (`doc/source/`, `Makefile`, `make.bat`, `doc/README.md`). Some e-mail
  servers rejected the packages because of `make.bat`.

### New Features

- `--scratch {all,stats,none}`: what is kept in `scratch_out_basicanalysis`
  after the analysis of each trace. `stats` removes the Dimemas input and
  simulated trace (`.dim`, `.sim.prv`, `.sim.pcf`, `.sim.row`; about twice
  the size of the traces) and keeps the Dimemas configuration and the
  paramedir statistics; `none` removes the intermediate files. Default
  `all` (unchanged).
- Staged workflow on several nodes: `analyze_trace.py --slurm` runs as
  several tasks of a SLURM job (`srun` tasks or a job array), and each task
  analyzes its share of the traces, split by size with the largest first.
  The raw data is then merged and the metrics are computed once. Other
  schedulers: `--task-index` and `--task-count`. Job-script examples in the
  User Guide (Staged Analysis Workflow).
- Interactive report: copy a plot as a picture to paste it in slides,
  documents or e-mails, with the new *Copy image* button of the plot toolbar
  or with Ctrl+C (Cmd+C) with the mouse over the plot (meeting with the POP
  team). The picture is the plot as shown, at most 960 px wide so that its
  text is not too small on a slide (at twice that resolution), without its
  buttons and with the name of the execution shown. With text selected,
  Ctrl+C copies the text as before. No new library: the browser clipboard
  and the Plotly library of the report.
- **MPI in nsys2prv traces (MPI+CUDA model).** Traces converted with the
  MPI events (`nsys2prv -t mpi_event_trace`, Extrae codes
  `50000001`-`50000005`) are detected as `nsys2prv+MPI+CUDA` and analyzed
  with the MPI+CUDA model of Extrae traces: MPI Load Balance and MPI
  Communication Efficiency from the time outside MPI calls of each rank,
  and the Host useful time outside CUDA calls and MPI calls (the CUDA calls
  inside MPI calls, for example with CUDA-aware MPI, counted once; both
  printed per Host unit). By default the region analyzed goes from the end
  of `MPI_Init` to the start of `MPI_Finalize`, as Extrae records it:
  Nsight Systems records the whole process, and `MPI_Init` can dominate the
  MPI metrics (four ranks on GH200: MPI Communication Efficiency 85.7 % over
  the whole trace, 96.5 % in the region). `--nsys2prv-whole-trace` analyzes
  the whole trace. The Useful Duration timeline of *Validate in Paraver*
  has an MPI version (`cfgs-report/useful_duration_nsys2prv_mpi.cfg`).
  Serialization and Transfer are not available (no *Dimemas* simulation).
  nsys2prv traces without MPI events are analyzed as before.
- **Same detection of the parallel runtimes for Extrae and nsys2prv traces.**
  The trace mode of an *nsys2prv* trace is the tool with all the runtimes
  found in the trace (`nsys2prv+MPI+CUDA`), with the same event types as for
  Extrae traces and also with `--trace_mode_detection prv`. A combination
  without a performance model (for example MPI+OpenMP+CUDA) stops with the
  same message for both tools. The Complementary Metrics of *nsys2prv* traces
  with MPI events also have the MPI calls: Host time split, GPU idle time with
  the Host in MPI, and the time in each MPI call.
- **Device Offload Efficiency** is now shown as **Offloading Efficiency** in
  the report, the standard output, the CSV files and the User Guide. Its
  value does not change. Scripts that read `talp_metrics.csv` by the name of
  the row must use the new one.
- **Complementary Metrics view** (formerly *GPU Hardware Counters*), for
  Extrae and *nsys2prv* GPU traces: the evidence that explains the factors of
  the Heterogeneous Model. It starts with one closed section per factor, with
  the question to answer. Inside, *How to read this section* says in which
  plot or table to look for each question, and each plot or table opens with
  its title. An arrow next to each factor of the Heterogeneous Model table
  opens its section. The printed report has everything open. The sections are
  in two groups, **Efficiency Metrics** (one section per factor, with its
  direct evidence) and **Other Views** (details of the kernels, the
  communication operations, the GPUs and the streams):
  - The Device factors start with the **Device time model** of their factor.
  - **Device Load Balance**: useful computation time and kernel instances of
    each GPU (`gpu_distribution.csv`).
  - **Device Communication Efficiency**: computation and communication not
    overlapping with computation of each GPU, and the communication time
    relative to the execution time, the GPU busy time and the compute kernel
    time.
  - **Device Orchestration Efficiency**: the idle time of the GPUs, split by what the Host does meanwhile, and, in
    Extrae traces, the kernels that run during Host MPI.
  - **Offloading Efficiency**: the Host time outside MPI split into useful
    computation and the causes of the loss (`device_offload_breakdown.csv`),
    the split of the whole Host time, and the GPU calls with the most Host
    time.
  - **Device Computation Scalability**: the kernels with the most kernel time
    (share, instances, duration of one instance; `kernel_launch_config.csv`,
    with the grid and block sizes in Extrae traces), with the kernels whose
    time grows the most (`kernel_scaling.csv`). With GPU hardware counters,
    the work of the kernels as seconds at full use, the counters relative to
    the kernel time and relative to GPU Active, and the SM Utilization
    Efficiency.
  - Other Views: **Kernels** (kernel time of each execution, and the kernels
    that make the busiest GPU different, `gpu_imbalance_kernels.csv`),
    **Device Communication Operations** (by name: NCCL kernels, memory
    copies, memset, `--comm-kernels`, with their calls and duration,
    `device_communication_breakdown.csv`, and the copies by size) and **GPUs
    and Streams** (idle time of each GPU, streams of each process).

  The Device work and the Host time split move here from the Heterogeneous
  Model view. The other values are in `gpu_usage_metrics.csv`. The host
  threads that are not Host units are only in the standard output.
- GPU hardware counters with three bases, each for a different question: the
  whole execution (work, in `device_work_metrics.csv`: seconds at full use and
  scalabilities), the kernel time (`device_kernel_time_metrics.csv`) and GPU
  Active (`device_hwc_metrics.csv`, as before). The definitions explain what a
  value above 100% means.
- SM Utilization by type of kernel: the counters are sampled for the whole GPU
  and also count the communication kernels (NCCL, `--comm-kernels`), so the SM
  Utilization Efficiency has colours only for the samples with only
  computation kernels. The samples with communication kernels and the whole
  GPU are in a table without colours (`sm_utilization_by_kernel_type.csv`).
  When the counters and the kernel events are out of step, the values are not
  separated.
- `device_kernel_time_metrics.csv` and the standard output also have an
  estimate of SM Issue, Tensor Core and DRAM activity **during compute kernels
  only**, with the share of the compute kernel time it is based on. Non-Avail
  below 10%. In the ring with 4 GPUs, SM Issue is 14.2%, and 13.5% relative to
  the kernel time.
- The kernel executions of *nsys2prv* traces are read from the kernel events of
  the GPU streams in the `.prv`, pairing each start with the next end of its
  stream (the records are not always in time order and kernels of a stream can
  overlap). Checked on vLLM: 111,830 kernels, as the launch calls of the Host.
- The tooltip and the Metric Details of the Host metrics that use the
  `--workload` ratio say how to change it (`--host-workload` or
  `--device-workload`).
- Heterogeneous Model with a user-defined workload: two Device tables,
  **Device (traditional)** (Device Computation Scalability with ratio 1,
  measured device time only, and the Device Global Efficiency with it) and
  **Device (workload-adjusted)** (as before, with the warning marks). The
  traditional table has no warning marks and its Metric Details say that the
  ratio is 1. Also in the printable report, the PNG/CSV exports and the
  assessment slides; `modelfactors.csv` is unchanged.
- Extrae and nsys2prv traces can be analyzed together (before, BasicAnalysis
  stopped with "some of them cannot be compared"). The output explains the
  differences: in nsys2prv traces without MPI events the time in MPI counts as
  Host useful time, memset on the GPU is not recorded in Extrae traces, and
  both tools can measure different durations for very short kernels and for the
  CUDA calls. nsys2prv traces have no node information, so the output also
  explains how their number of GPUs is obtained.
- **Comparisons (programming models, or Extrae and nsys2prv) use the report of
  any other analysis**, with all the traces in the same views, instead of one
  tab with all the traces and one tab per group. The name of each column
  includes its group, for example `4 × 1 GPU [nsys2prv]`.
- **Comparisons: strong scaling, relative to the first trace.** Speedup,
  Efficiency, Global Efficiency, and the scalability metrics of all the traces
  have the same reference (before, only Speedup, and the others were `N/A`).
  The Device metrics are relative to the first trace with GPUs. The scaling is
  not detected, and `--scaling weak` is ignored with a warning. The comparison
  table and `comparison_metrics.csv` have new rows with the Global Efficiency
  and the scalability of the Host and the Device. The CSV files of the
  Complementary Metrics are also written, with one `kernel_scaling_<group>.csv`
  per programming model or tool.
- Trace configuration and Execution mapping of a comparison: the columns of all
  the programming models (before, only those of the first trace, so the GPUs
  could be missing).
- Complementary Metrics: eight colours for the executions in the plots (before
  six, so the seventh execution had the colour of the first one).
- Printable report: the tables of the Execution Overview are fitted to the page
  (before, with many traces the last columns were cut).
- Exported table images (PNG, ZIP and assessment slides) are the tables as
  shown in the report: the "Columns: ..." line is no longer drawn below the
  table. It is written in the PNG metadata (Description, with the table
  title in Title) and, in the assessment slides, in the speaker notes and
  the alternative text of the image.
- Assessment slides: **Assessment slides (PowerPoint)** in the export menu
  saves `basicanalysis-assessment-slides.pptx` on the POP assessment template
  (`assessment_templates/pop3.pptx`, included in the report): the template's
  title, *We need your help* and closing slides, and new slides on its layouts
  with the Background (programming model and traces), the Scalability plots,
  the efficiency tables (images, as in the assessments), the Detailed
  analysis and empty Conclusions slides. With GPU traces, the tables are those
  of the Heterogeneous Model, and the Detailed analysis has the plots of the
  Complementary Metrics for the factors that are not green. Made in the
  browser from the report as shown.
- Print / Save as PDF: the tables and plots are fitted to the width of the
  page, and a table with too many columns is printed in parts that repeat its
  first column.
- The plots of the interactive report work without internet. The report now
  contains the Plotly library of the installed `plotly` Python package (4 to
  5 MB; before, it was loaded from internet, and without it the plots were
  empty). `plotly` 5.12 or later is required.
- The PNG, ZIP and assessment slides exports of the report need internet, and
  show a message without it. To use them without internet, run the new script
  `get_export_libraries.py` once: it saves their two libraries, which
  BasicAnalysis does not distribute, and the new reports contain them.
- CSV export of the report tables. Each table of the interactive report has
  a small download icon at its top right, and the export menu has
  **All tables (CSV, ZIP)**, which saves every table in one ZIP archive, one
  file per table named after the view and the table. Efficiency values are written with six decimals; other
  cells as shown in the report.
- Execution Overview: the Trace configuration and Execution mapping tables
  no longer repeat values that follow from the other columns (parallel units,
  GPU streams, GPU streams/node). A value that is not the same for all the
  processes, nodes or GPUs (e.g. Streams/process, Streams/GPU, MPI
  ranks/node, Threads/rank from the trace header) shows the mean, marked "(mean)", instead of "Non-uniform". With `--workload`, the General metrics show the traditional
  Efficiency and Speedup and the workload-adjusted ones. In GPU traces, IPC
  and frequency are shown for the Host (CPU counters) and the Device (GPC
  clock of the nsys2prv GPU metrics).
- NCCL kernels are Device communication in Extrae traces too, as in nsys2prv
  traces. Before, they counted as Device useful time, because the Running state
  does not tell which kernel runs. They are found automatically by their event
  ("NCCL kernel execution") or by their name (`ncclKernel_...`,
  `ncclDevKernel_...`), and the standard output shows their time. Traces
  without NCCL kernels give the same results as before.
- `--comm-kernels FILE` for GPU traces (Extrae and nsys2prv): kernels
  counted as Device communication instead of useful time, given by name (one
  pattern per line, part of the name or regular expression), for
  communication kernels that are not memory transfers, for example the
  kernels that pack and unpack the buffers of an MPI halo exchange or
  framework all-reduce kernels. The names are searched in the `.pcf` of each
  trace (the kernel event of Extrae traces is found by its label: CUDA or
  HIP). The standard output and the report (under the Device table of the
  Heterogeneous Model view) list the kernels found and their time, and
  `rawdata.csv` gives the time of these kernels and of all the kernels. In
  Extrae traces the Runtime Model changes too. The kernel profile of the
  Complementary Metrics leaves out the communication kernels (these and the
  NCCL kernels) with both tools, and in nsys2prv traces the hardware counters
  relative to Kernel Time keep the time of all the kernels. New cfgs
  `cfgs/kernel_values_streams.cfg` (Extrae) and
  `cfgs/nsys2prv/kernel_values_streams.cfg` (kernel of each burst), only run
  with the option. Validated against the `.prv` on CloverLeaf (Extrae 5.1.3,
  4/8/16 GPUs) and on ring traces (nsys2prv).
- Useful Duration timeline for nsys2prv traces in **Validate in Paraver**.
  The Extrae `useful_duration.cfg` uses the Running state, which nsys2prv
  traces do not have, so Paraver showed an empty timeline. Each nsys2prv
  trace now gets `cfgs-report/<trace>.useful_duration.cfg`, built from
  events (CUDA kernels on the GPU streams, intervals outside CUDA calls on
  the host threads that call CUDA) with the event codes of its `.pcf`; its
  useful time equals the Host useful time and kernel time of BasicAnalysis.
  Template `cfgs-report/useful_duration_nsys2prv.cfg`, generated by
  `cfgs/nsys2prv/generate_useful_duration_cfg.py`. Painted as *Not Null
  Gradient Color*, as the Extrae cfg.
- Host threads not analyzed (nsys2prv traces): the host threads that call
  CUDA but are not Host units (their process has no GPU streams, or another
  thread drives its GPUs) are listed with their time in CUDA calls and the
  reason, in the standard output (not in the report, as agreed with the POP
  assessment team on 2026-11-30: the report shows only the Host units).
  Before, only the number of processes without
  GPU streams was printed, while those threads appeared in the Useful
  Duration timeline. Threads with less than 1 % of the runtime each in CUDA calls
  are counted in one sentence (FOA ring: 8 threads listed instead of 88).
- GPU assessment indicators in the Heterogeneous Model (from the POP
  assessment of vLLM inference with nsys2prv traces). **Device work**: kernel
  time, Device Computation Scalability (unscaled), and the scalability of the
  Tensor Core activity and of the DRAM data read and written, from the integrals
  of the GPU hardware counters, scaled by the workload ratio as the Device
  Computation Scalability. **Host time split** (nsys2prv): time of the Host
  units outside CUDA calls and in kernel launch, synchronization, CUDA
  memory, CUDA graph management, and other CUDA calls, grouped by the call names of the
  `.pcf`, with a new Paraver configuration
  (`nsys2prv/cuda_calls_by_name_host.cfg`). Shown under the Device and Host
  tables of the Heterogeneous Model view as two tables (with Metric
  Details), in the standard output, and in the new `device_work_metrics.csv`
  and `host_cuda_calls.csv`.
- Adjustable efficiency thresholds. `--thresholds CRITICAL,ATTENTION`
  (default 60,85) sets the thresholds of every efficiency metric: the colors
  of the efficiency tables of the report and of the static heatmaps, the
  labels of the efficiency scales, and the interpretation in Metric Details.
  In the report, the two handles of the **Thresholds** slider under the
  efficiency scale of each view (Critical, Good) change the thresholds of
  that view without running BasicAnalysis again, while the handle moves,
  with the mouse or the keyboard; each view keeps its own thresholds, the
  browser remembers them for that report, a note shows that the view uses
  custom thresholds, and **Reset** restores the thresholds of the report.
  The printed report keeps the thresholds of the report. The metric values
  and the CSV files do not change.
- New File I/O performance model. The traced POSIX, ANSI C, and MPI-IO calls
  are classified into **Data Access** (calls that move or commit data: read
  and write calls of every API) and **File Management** (open, close, seek,
  and control calls), and **I/O Efficiency** is decomposed as
  `I/O Efficiency = Data Access Efficiency x File Management Efficiency`.
  **Global I/O Efficiency** = I/O Efficiency x **I/O Load Balance**
  estimates the I/O cost when the units wait for the slowest one after each
  kind of I/O call (the critical-path I/O time adds, for each kind of call,
  the time of the unit that spends the most time in it).
  I/O diagnostics explain where the I/O time is spent: average and maximum
  I/O time fraction, I/O participation, MPI-IO and POSIX/ANSI C
  contributions, Read/Write and Open/Close/Seek/Control contributions, load
  balance among the units that perform I/O (Data Access, Read, Write, File
  Management, and Open), and the time, number of operations, and mean
  duration of each group of calls. The factors are shown in the standard
  output, `other_metrics.csv`, and the I/O Analysis view of the report; the
  diagnostics in a table of the I/O Analysis view (without efficiency
  colors) and the new `io_metrics.csv`. The time
  and number of MPI-IO calls are obtained with two new Paraver
  configurations (`mpiio-calls-time.cfg`, `mpiio-calls-count.cfg`).
- Request sizes of the read and write calls (POSIX, ANSI C, and MPI-IO;
  an MPI-IO split collective is one request): volume, mean
  request size, request-size coverage, and the request-size distribution in
  power-of-two intervals (share of the requests, of the time, and of the
  bytes), identical for every execution. They are shown in the standard
  output, the I/O diagnostics and new *Request sizes* histograms (share of
  the requests and of the time per interval, one bar per execution) of the
  I/O Analysis view, `io_metrics.csv`, and the new `io_request_sizes.csv`
  (by API). The
  requests are read from a temporary trace with only the I/O events,
  written by Paraver (`cfgs/io-requests-filter.xml`); the histograms
  `cfgs/io-*-size-pow2-*.cfg` show the same intervals in Paraver for the
  POSIX and ANSI C calls.
- Files accessed by the POSIX and ANSI C calls (MPI-IO records no file):
  files accessed, maximum processes per file, volume moved by the main
  process of each file (100% when each file is read and written by one
  process), and file-name coverage of the volume. Each call is attributed
  to its file through its descriptor and the file name of the open that
  returned it. They are shown in the I/O diagnostics, a new *Files* table
  of the I/O Analysis view (the ten files with the most I/O time of each
  execution), `io_metrics.csv`, and the new
  `io_files.csv` (every file). The temporary trace of the requests also
  keeps the descriptor and file name events.
- Access pattern of the POSIX and ANSI C reads and writes to regular files:
  each request is first, consecutive, strided, forward, backward, or with
  an unknown offset with respect to the previous request of the same kind
  on the same descriptor, as shares of the requests, bytes, and time. The
  offsets are rebuilt from the opens, the seek offsets (recorded only by
  recent Extrae versions; taken as absolute), and the request sizes. New
  diagnostics: volume in consecutive requests, volume re-accessed, and
  offset coverage of the reads and writes, and redundant seeks (seeks to
  the current position). Shown in the *What requests are made?* and *Which
  calls take the time?* cards, `io_metrics.csv`, and
  the new `io_access_pattern.csv`. The report (above the plots) explains
  the meaning of each class.
  The pattern is also given per file: the share of the bytes read and
  written in consecutive requests in the files table of the report, and
  every class in `io_files.csv`. The temporary trace of the requests also
  keeps the descriptor type and seek offset events.
- The I/O Analysis view shows, after the efficiency table and its trends,
  four cards in reading order, each with a short note on how to read it and
  the diagnostics as plots (the values in a collapsible table): *Where is
  the I/O time spent?* (share of the I/O time of each call and API, time
  fractions, participation, and load balance), *Which calls take the
  time?* (time, operations, and mean duration of each call), *What requests
  are made?* (volume, mean request size, and the request-size histograms),
  and *Which files are accessed?* (file diagnostics and the I/O time of the
  files with the most I/O time).
- Classification thresholds can be set per metric in
  `metrics/definitions.yaml` (`thresholds: critical, attention`); the cell
  colors and the efficiency scale of the report follow the thresholds of
  each metric. The I/O efficiencies use the same thresholds as the other
  efficiencies (Critical below 60%, Good from 85%); stricter thresholds for
  I/O can be set this way.
- Add Device metrics for traces generated with nsys2prv from NVIDIA Nsight
  Systems reports (CUDA). These traces are detected automatically and
  analyzed with their own configurations, without changing the analysis of
  Extrae traces. Following the TALP device model, useful Device time is
  taken from the kernel events, and Device communication from the memory
  operations (copies and `memset`) and NCCL kernel events.
  nsys2prv does not record the node of each process: in traces merged from
  several nodes, every process is on the same node and the device numbers
  repeat. When the trace has more GPU metrics threads than GPUs identified by
  node and device number, each process is assumed to use its own GPUs, so
  GPUs of different nodes are not merged (a multi-node trace of 32 GPUs was
  analyzed as 4 GPUs before). Without GPU metrics threads this cannot be
  checked, and a warning is printed.
  The execution time is the end declared in the trace header: nsys2prv can
  write GPU metric samples after it, and Paraver then extends the trace to
  the last event, which made the period without application activity count
  as idle Device time and as useful Host time.
- Add Host metrics for nsys2prv traces: Device Offload efficiency, Host
  Parallel efficiency and Host Computation scalability. Since these traces
  have no state records, the useful host time is the elapsed time minus the
  time in CUDA calls. Only the processes with GPU streams are analyzed.
- Show the configuration of nsys2prv traces with the same format as
  MPI+GPU traces, `units (processes x streams per process) [devices]`
  (e.g. `5 (1x4) [1D]`), and report the devices, GPU streams, streams per
  process and host threads in the standard output.
- Compute the Parallel Runtime Model of nsys2prv traces over host threads
  and GPU streams, as for GPU applications without MPI in Extrae traces, and
  show their processes, streams per process and execution mapping in the
  Execution Overview of the interactive report.
- Add GPU hardware counter metrics for nsys2prv traces whose Nsight Systems
  report includes GPU metrics: SM Utilization and its factors SM Coverage
  and SM Issue Efficiency, and the indicators GPU Active, Achieved Occupancy
  (run average over all kernels), Tensor Core Activity, DRAM Read and Write
  Bandwidth and GPC Clock. They are averages over the whole execution
  weighted by the GPU activity, are complementary to the Heterogeneous Model
  (not part of it), and are shown in the standard output, in
  `device_hwc_metrics.csv`, in the `efficiency_table_device_hwc_matplot`
  heatmap, in the `table_device_hwc_indicators_matplot` table of
  indicators, and in the new *GPU Hardware Counters* view of the interactive
  report, whose PNG export includes the indicators below the efficiency
  table. The metrics of Extrae traces do not change.
  `rawdata.csv` contains the integrals of the counters, including the DRAM
  read and write bandwidth without the GR Active weighting, which are
  proportional to the amount of data read and written (for comparing
  executions on the same GPU model).
- User-defined workload scaling: `--workload W1,W2,...`, one value per trace
  (sizes, such as batch sizes, or ratios), in command-line order. The
  scalability metrics, Speedup, and Scaling Efficiency are relative to the
  first trace, scaled by the workload ratio of each trace in place of the
  ratio of processes, Host threads, or devices. This covers experiments in
  which the workload changes but the resources do not, such as several batch
  sizes on the same GPU. With a workload, the traces are not sorted: the
  first trace given is the reference.
  In the Heterogeneous Model, the Host and the Device can have their own
  workload (`--host-workload`, `--device-workload`). A domain without its
  own workload takes that of `--workload`; without `--workload`, its scaling
  is detected from the measurements of that domain only, or forced with
  `--scaling`, and Speedup and Scaling Efficiency use the Device workload.
  The Application Computation Scalability uses the ideal useful time of both
  domains. The ratio of each trace and level is printed in the scaling model
  summary and shown in the Scaling section of the report, and the Metric
  details of each scalability metric show the ratio used. When the Host
  takes the application workload, the Host scalability metrics are dimmed
  in the report.
- The command line and the standard output of each run are saved in
  `basicanalysis.log` (BasicAnalysis version, date, host, working directory,
  command line, the output with warnings and errors, and the finishing time),
  while the output is still shown in the console. `-o, --output <file>`
  changes the file and `--no-log` disables it. `compute_metrics_from_merged.py`
  writes the same log; `analyze_trace.py` writes it only with `-o`, because
  the per-trace jobs of the staged workflow may share a directory. The first
  line of the standard output is the command line of the run, which the
  Execution Overview of the report also shows.

- Event codes of nsys2prv traces found in each trace. The labels, and
  sometimes the codes, of the nsys2prv events change between nsys2prv and
  Nsight Systems versions. BasicAnalysis looks up each event it needs in the
  `.pcf` of each trace (known labels, then a label pattern, then the usual
  code), rewrites its configurations for that trace with the codes found,
  and lists them in the standard output. The values of the memory copy
  event are also found by their labels. An event with a new code and a new
  label is reported, and its code can be given with
  `--nsys2prv-events FILE`. `python3 nsys2prvevents.py` rewrites other
  Paraver configurations (for example, the user's own) for a trace in the
  same way, optionally translating every event from the `.pcf` of a trace
  the configurations already work with (`--reference`).
- Add the comparison of executions that use different programming models,
  for example a new MPI+CUDA implementation with its MPI or MPI+OpenMP
  version, or MPI+CUDA with MPI+HIP. Each trace is described with the
  efficiency metrics of its own programming model. The comparison is shown
  in the terminal, written to `comparison_metrics.csv`, and presented in a
  new *Programming Model Comparison* tab of the interactive report, together
  with the complete report of each programming model. See *Comparing
  programming models* in the User Guide.
- Add Host/Device metrics and the Execution Domains view for GPU
  applications without MPI (CUDA and HIP with a serial host).
  `--pop_model_to_apply classic` keeps the previous metrics.

### Changes

- **Output folders**: the working directory keeps only the reports and the
  run log. CSV files and `traces_metadata.txt` go to `data-csv/`, static
  plots to `plots-images/`, Gnuplot scripts to `gnuplot-files/` (they read
  `../data-csv/`), and the Paraver cfgs to `paraver-cfgs/` (before:
  `cfgs-report/`). Scripts that read `modelfactors.csv` or other outputs
  from the working directory must use the new folders.
- **The folders of the traces are only read**: paramedir, prv2dim and
  Dimemas write the intermediate files directly in
  `scratch_out_basicanalysis/<trace>/` (before: next to the trace, then
  moved), so the traces can be in a read-only folder. A `.prv.gz` trace is
  decompressed there (before: next to the trace, where a `.prv` with the
  same name was overwritten and then removed).
- **Traces with the same name** in different folders (`run1/app.prv`,
  `run2/app.prv`) get their own folders, with a short code of the path
  (`app-80cab0`): scratch, Paraver cfgs, and the per-trace JSON of the
  staged workflow (before: the files of one trace replaced the other's).
- **Paraver cfgs of each trace in `paraver-cfgs/<trace>/`**: the cfgs with
  the event codes of the trace (Extrae GPU traces, `--comm-kernels`/NCCL,
  *nsys2prv* views and counters; before in the scratch folder) and the
  Useful Duration and CUDA calls views of *nsys2prv* traces (before:
  `<trace>.useful_duration.cfg`).
- **Offloading Efficiency follows the POP definition**: ΣU / Σ(U + W), with U
  the useful Host time and W the Host time in GPU calls (before: U / the Host
  time outside MPI). New Host factor **Host Other Time Efficiency** =
  Σ(U + W) / the Host time outside MPI (the whole Host time without MPI): its
  loss is the Host time that is neither useful nor in GPU calls (I/O, time
  without a Running state). Host Parallel Efficiency = MPI Parallel
  Efficiency × Host Other Time Efficiency × Offloading Efficiency, with the
  same values as before. MPI Parallel Efficiency keeps the time outside MPI as
  its useful time (POP counts the other Host time in the Parallel Efficiency
  branch): explained in the User Guide. In *nsys2prv* traces with MPI, the
  CUDA calls inside MPI calls are MPI time, not W. The new row is in
  `talp_metrics.csv`, the tables and the comparisons. In
  `device_offload_breakdown.csv` the parts are % of U + W, and the other Host
  time (renamed *Other Host Time, Neither Useful nor GPU Calls*) is % of the
  time outside MPI; the call labels lose "(Outside MPI)".
- Reviewed definitions of the Complementary Metrics (Metric Details and User
  Guide). SM Coverage and SM Issue Efficiency state that SMs Active is
  averaged over all the SMs and SM Issue over all the SM sub-partitions, in
  the same samples as GR Active (checked on the vLLM Width traces: the warps
  in flight plus the unallocated warps equal SMs Active in every sample). The
  DRAM read and write bandwidth explain that values above 100% may come from
  DRAM traffic outside graphics/compute engine activity (copy engines) and do
  not imply that the peak was exceeded. Names aligned with the definitions: Device Computation
  Scalability (unscaled), Tensor Core Activity Scalability and Ratio, SM
  Issue Activity Scalability and Ratio, DRAM Read/Write Volume Ratio,
  percentages *relative to Kernel Time*, Host Time Outside CUDA Calls, in
  CUDA Memory Calls and in CUDA Graph Management Calls.
- CUDA call breakdown of the Host units (nsys2prv): for each CUDA call, the
  % of the Host time, the number of calls and the mean duration, in the new
  `host_cuda_call_breakdown.csv` and, for the 15 calls with the largest
  share, in a closed part of the Offloading Efficiency section. The
  number of calls comes from the new cfg
  `nsys2prv/cuda_call_count_by_name_host.cfg`, run in the same paramedir
  call as the others. vLLM Width `rep0_full`: the counts equal the call
  events of the traces.
- Navigation from the Heterogeneous Model to the Complementary Metrics: the
  Metric Details of Host Parallel Efficiency, Offloading Efficiency, Device
  Load Balance, Device Orchestration Efficiency, Device Communication
  Efficiency and Device Computation Scalability end with Complementary evidence: the sections with their
  evidence and what to look for, with links that open each section.
- User Guide: the current model names are used throughout (Runtime Model
  instead of Parallel Runtime Model; Heterogeneous Model instead of Host/Device
  Execution Domains), and the GPU example of the Metrics chapter uses the
  tables of the Complementary Metrics view, with the same vLLM executions as
  the report screenshots (`rep0_full`, `--workload 1,256`).
- Report: the Metric Details badge of the Host and Device metrics reads
  *Heterogeneous Model* (was *Execution Domain*), and that of the I/O
  metrics *I/O* (was *Io*); the Scaling view headings read *Heterogeneous
  Model: Host* and *Heterogeneous Model: Device*. Internal names (keys,
  view ids, files) are unchanged.
- Shorter Metric Details for the 31 metrics of the Complementary Metrics
  view: the interpretation (reading, low, high, above 100%) and the next
  steps (1-2 per metric) in `metrics/definitions.yaml` say the same in less
  than half the text; definitions and names unchanged. References updated
  to Device Communication Efficiency and the CUDA call breakdown.
- For each nsys2prv trace, `cfgs-report/<trace>.cuda_calls_by_name.cfg`
  (timeline of the Host threads with one colour per CUDA call and the table
  of the time per call, with the event code of the trace), with a button per
  execution in the CUDA call breakdown that copies the Paraver command.
  The note of the breakdown warns that at full zoom the timeline is filled
  by frequent short calls even when most of the time is outside CUDA calls
  (zoom in, or read the table of the view).
- nsys2prv traces: the report no longer shows the Runtime Model (Application
  Efficiency and the Hybrid levels), in the interactive views, the
  printable report, and the Scaling view (Global and Parallel Efficiency
  Analysis). Its Load Balance and Global Efficiency, computed over the
  Host units and the devices together, conflicted with the Heterogeneous
  Model, which is now the model of these reports. The values
  are still written to `modelfactors.csv` (with a note in the standard
  output) and to the static `efficiency_matplot` table. Extrae traces are
  not affected.
- GPU configurations are labelled as processes × GPUs per process
  (`4 × 1 GPU`) also in the standard output, the CSV files (column names of
  `talp_metrics.csv`, `device_hwc_metrics.csv`...), and the static plots, as
  in the report, instead of `units (processes x streams) [devices]`
  (`48 (8x5) [8D]`). The header of the configuration column of the standard
  output tables is *Processes × GPUs per process*. Configurations with the
  same label get the trace identifier of the report (`[T1]`, `[T2]`) instead
  of `[1]`, `[2]`. Scripts that read those CSV columns by name must use the
  new labels.
- The configuration labels say what they mean in every output, with the
  text of the *Trace columns* note of the report (*MPI ranks*, *Threads*,
  *Parallel units (MPI ranks × threads/rank)*, *MPI ranks × GPUs per rank*,
  *Processes × GPUs per process*...): as the header of the configuration
  column of the standard output tables, instead of *Configuration* or
  *Processes [Trace Order]*, and as a small caption below the static plots
  and as the x-axis label of the Speedup, Efficiency and model factor plots.
  The columns of the static plots of every model carry the trace identifier
  of the report (`[T1]`, `[T2]`...), the Speedup and Efficiency plots place
  the configurations in that order, evenly spaced, instead of by number of
  execution units, and hybrid configurations use the separator of the report
  (`56 (14×4)` instead of `56 (14x4)`, also in the CSV column names).

- Workload indicators in the report. The metrics computed with a
  user-defined workload ratio are marked with ⚠ in the efficiency tables
  and in the General metrics (Speedup, Efficiency); the tooltip gives the
  option and the ratios. With a workload, or with Host and Device domains,
  the Scaling model is a table with one row per level (Application, Host,
  Device) giving the scaling used, how it was chosen (given, assumed from
  `--workload`, forced, or detected from the measurements of that level),
  and the ratio of each trace.

- `--no-sort` keeps the traces in the order of the command line (in
  `modelfactors.py`, `analyze_trace.py`, `compute_metrics_from_merged.py`,
  and `merge_trace_results.py`). It replaces `-ord, --order_traces`, still
  accepted with a deprecation warning. With a user-defined workload the
  traces are never sorted.
- `--log <file>` is now `-o, --output <file>`; `--log` is still accepted.
- Traces whose programming model has no performance model in BasicAnalysis,
  a GPU runtime together with a CPU threading runtime (for example
  MPI+OpenMP+CUDA or MPI+Pthreads+CUDA), stop the analysis with their trace
  mode before any metric is computed.

- Report views and tables. The navigation bar has the **Runtime Model** and
  **Heterogeneous Model** (formerly *Host/Device Model*) views. The Runtime
  Model shows the model of the runtime of the application (for example
  *MPI*), or **Hybrid (MPI+X)** for applications that combine MPI with a
  second runtime, whose levels **Outer (MPI)** and **Inner (X)** open from
  the **Hybrid levels** selector; MPI+OpenMP applications now also have the
  Inner (OpenMP) level, next to the isolated **OpenMP runtime** metrics.
  The first column of every efficiency table names its model (*Application*,
  *Hybrid (MPI+CUDA)*, *Device*, *Host*...), replacing the *Metric* header
  and the separate HOST and DEVICE labels. GPU configurations are labelled
  as processes × GPUs per process (``4 × 1 GPU``) in every table of the
  report. The trace mode is shown once when all the traces share it, in the
  report and in the standard output (``Trace mode: MPI+CUDA``), and nsys2prv
  traces show ``nsys2prv``. The view identifiers, CSV files, and metric
  names do not change.

- **Shorter I/O section in the standard output.** It now shows only the I/O
  efficiencies, followed by a message saying that the other I/O metrics
  (diagnostics, request sizes, access pattern, and files) are in the I/O
  Analysis view of the interactive report and in the `io_*.csv` files. The
  report and the CSV files do not change.
- **Warning for the MPI_File_open calls that are not traced.** Extrae does
  not instrument the Fortran `mpi_file_open`, so its time counts as useful
  time and the Open metrics do not include it. When a trace has
  `MPI_File_close` calls but no `MPI_File_open` calls, BasicAnalysis prints a
  warning and adds a note to the *Which calls take the time?* card of the
  report. The limitation is documented in the User Guide.
- **I/O metrics replaced.** MPI I/O Efficiency, MPI I/O Load Balance, POSIX
  I/O Efficiency, and POSIX I/O Load Balance are no longer reported; they
  are replaced by Data Access and File Management Efficiency and the I/O
  diagnostics (the API-specific efficiencies by the I/O time fractions and
  the MPI-IO and POSIX/ANSI C contributions, the API-specific load balances
  by the per-operation load balances). In
  `other_metrics.csv`, the four rows are replaced by Data Access and File
  Management Efficiency, I/O Load Balance, and Global I/O
  Efficiency. The
  other metrics do not change; in the standard output, the first column of
  the general-indicators table is narrower because its longest label was
  removed.
- **I/O Efficiency in GPU applications.** The I/O efficiencies compare the
  I/O time with the useful time of the Host execution units, the units that
  perform File I/O. Previously, I/O Efficiency in GPU traces also counted
  the kernel time of the GPU streams as useful time and was overestimated
  (SPH-EXA, 64 ranks: 99.51% before, 94.58% now). The I/O Efficiency of
  traces without GPUs does not change. `rawdata.csv` has a new row, *Useful
  duration of the Host units, which perform File I/O (total)*.
- The linear request-size histograms (`hist-read-size-count.cfg`,
  `hist-write-size-count.cfg`) and the byte histograms (`hist-read-bytes.cfg`,
  `hist-write-bytes.cfg`) are no longer computed: they counted only the
  `read` and `write` calls, and no metric used them. They are replaced by
  the request-size distribution.
- The histograms of the opens per file (`hist-filename-burst.cfg`,
  `hist-filename-time.cfg`) are no longer computed: no metric used them,
  and the files accessed are now obtained from all the POSIX and ANSI C
  calls.
- The I/O diagnostics include every traced I/O call, including the ANSI C
  (`fread`, `fwrite`, `fopen`, `fclose`, `fseek`) and the vector and
  positional POSIX calls, which the previous per-operation raw data ignored.

### Improvements

- Complementary Metrics, Other Views, Kernels: the plot *Kernel profile
  (busiest GPU minus the mean)* is removed, and so is its link from Device
  Load Balance (feedback from the POP team). The kernel time of the busiest
  GPU and of the mean, kernel by kernel, stays in
  `gpu_imbalance_kernels.csv`; Device Load Balance still shows the kernel
  instances of each GPU in the tooltip of its plot.
- Complementary Metrics: the time models (*Device time model* of Device
  Load Balance, Communication and Orchestration, *Host activity during the
  Orchestration time*, *Host time model*, *Kernel time model*) are at most
  1,200 px wide instead of the width of the browser, so the bars are no
  longer stretched on big screens when there are few GPUs or Host units
  (meeting with the POP team).
- Complementary Metrics: new figure *Device time model*, the first figure of
  Device Load Balance, Device Communication Efficiency and Device
  Orchestration Efficiency, as in the definitions of the POP metrics. One bar
  per GPU with its execution time split by factor (useful K, Load Balance
  max K - K, Communication max(K + D) - max K, Orchestration E - max(K + D)),
  with the part of the section in full colour and the others in solid light
  colours (the same in the legend); the
  measured useful, data movement and idle time of the GPU are in the
  tooltip. Only Device times. In Device Orchestration Efficiency, the
  Orchestration part is split into the time with the GPU not created (Extrae:
  all its streams in *Not created* before its first kernel or transfer or
  after its last one; new paramedir view `notcreated_streams_state.cfg`) and
  idle.
- Complementary Metrics, Device Orchestration Efficiency: new figure *Host
  activity during the Orchestration time*, after the Device time model. The
  same bars, with the Orchestration part of each GPU split by what the Host
  thread of its process does while the GPU is idle (one texture per
  activity; measured for the least idle GPU, shares of the whole idle time
  for the others), and a button to zoom to the Orchestration part.
  It replaces the plot of *Time of the GPUs and Host activity* (mean bars of
  the Device and the Host); its table stays, as *Idle time of the GPUs*, with
  all its rows.
- Complementary Metrics, first figure of each section (Device time model,
  Host time model, kernel time model): the axis is in % (of the execution
  time E, or of the expected kernel time for Device Computation
  Scalability) instead of seconds, so executions with different times can
  be compared; the seconds are in the tooltip and in the labels of the
  arrows. The coloured parts are named as losses in the legend (Load Balance
  loss, Communication loss, Orchestration loss, Offloading loss,
  Computation Scalability loss), and a key above each plot gives the loss
  of the factor of the section and the factor with its formula (feedback
  from the POP team). The arrow max (K + D) is magenta,
  the colour of Communication Eff.
- Complementary Metrics: the GPU call profile, the kernel profile and the
  plots of Microarchitectural Resource Utilization are at most 1,000 px
  wide instead of the width of the browser, so they are no
  longer too wide on big screens (feedback from the POP team).
- Complementary Metrics, plots with one bar per GPU (*Useful computation
  time of each GPU*, *Computation and communication of each GPU*): with few
  GPUs the plot area is narrower (about 70 px per GPU, at least a quarter
  of the width), so the bars are no longer too wide; the height follows
  the GPU names (feedback from the POP team).
- Complementary Metrics, Device Communication Efficiency: in *Computation
  and communication of each GPU*, the communication is magenta, as
  Communication Eff. in the Device time model (it was orange, the colour of
  Load Balance).
- Complementary Metrics, Device Communication Efficiency: the block
  *Amount of communication* is removed: the Device time model and
  *Computation and communication of each GPU* show its times, and its
  values (mean times of the GPUs, communication as % of the execution,
  GPU busy and compute kernel time) stay in `gpu_usage_metrics.csv`.
- Complementary Metrics, Device Orchestration Efficiency: the block
  *Kernels running during Host MPI* is removed also for Extrae traces (it
  was already removed for nsys2prv): the Host MPI time while the GPU is idle
  is in *Host activity during the Orchestration time*. Its values stay in
  `gpu_usage_metrics.csv`.
- Complementary Metrics, Device Communication Efficiency: the
  Communication loss of the Device time model is split by the operations
  that make it (NCCL, communication kernels, copies Device-to-Device,
  Host-to-Device and Device-to-Host, memset, other memory operations), one
  texture per operation, in the shares of the communication of the GPU with
  max (K + D). *Computation and communication of each GPU* splits the
  communication of every GPU in the same way. Time shared by several
  operations goes to the first one of the list, so the parts add up to the
  communication not overlapping with computation (Extrae and nsys2prv).
- Complementary Metrics, Device Load Balance: *Useful computation time of
  each GPU* is one plot (the kernel instances are in the tooltip, no longer
  a second plot), with the band from the mean to the maximum in orange (the
  colour of Load Balance in the Device time model) and
  its size and Device Load Balance above the plot; the height follows the
  GPU names instead of a fixed height.
- Complementary Metrics, Offloading Efficiency: the GPU call profile is in
  three tabs (accumulated time in % of the Host time outside MPI, with the
  seconds per process in the tooltip; calls; duration of one call), as the
  kernel profile,
  and goes in the block of the whole Host time, under its table (*Whole Host
  time (MPI included) and GPU call profile*; meeting with the POP team,
  2026-12-21).
- Complementary Metrics, Device Computation Scalability: new block
  *Microarchitectural Resource Utilization* (meeting with the POP team,
  2026-12-21), in place of *Work of the kernels (GPU counters, in seconds)*
  and the two blocks *Computational resources and device memory*: SM Issue,
  Tensor Core, DRAM Read and DRAM Write relative to the elapsed time (new:
  the value relative to GPU Active x GPU Active, with GPU Active in the
  first row), to the kernel time and to GPU Active (SM Utilization for SM
  Issue), one tab each. The GPU Active tab keeps its table with the Metric
  Details; the table *Time at full use* (seconds) is under the tabs, and
  the seconds are also in the tooltip.
- Complementary Metrics, Device Computation Scalability: the kernel profile
  (kernel time, instances and duration) is split into three tabs, one per
  view, each with the full width (meeting with the POP team, 2026-12-21);
  the first view is the kernel time in seconds instead of the share (the
  share is in the tooltip). Generic tabs for the views of a block.
- Complementary Metrics, Device Computation Scalability: new first figure
  *Kernel time model: Computation Scalability* (two or more executions):
  one bar per execution with its kernel time added over all its GPUs, the
  part expected from the reference in light blue (scaled by the work in
  weak and workload scaling) and the extra kernel time in purple, with a
  mark at the expected time and the factor at the end of each bar. With
  different work (weak or workload scaling), the bars are the kernel time per
  unit of work.
- Complementary Metrics, Offloading Efficiency: new first figure *Host time
  model: Offloading*, as the CPU execution model of the POP document: one bar
  per Host unit over the execution time, with U (blue), W (green, one texture
  per type of call; synchronization split by the state of the Device when the
  unit drives one GPU), and MPI and the other Host time in light red. Up to 16
  units; with more, the lowest, median and highest U / (U + W) and the one
  with most other time. Extrae: W and MPI of the main thread of each process.
  It replaces the bar of the mean (*Host time: useful computation and GPU
  calls*); its table stays, as *Parts of U + W*.
- Complementary Metrics reorganised (meeting with the POP team, 2026-12-21):
  *Efficiency Metrics* keep the direct evidence of each factor, and the
  details go to the new *Other Views*: Kernel profile (total time), Kernel
  profile (busiest GPU minus the mean), Communication operations, Copies by
  size, Idle time of each GPU and Streams of each process. The section
  *Kernel Time Distribution* is removed: its kernel profile is now the first
  block of Device Computation Scalability. Removed blocks: Kernel profile
  (launch configuration), Kernel profile (change of the time) and Busiest GPU
  and mean of the GPUs (their values stay in `kernel_launch_config.csv`,
  `kernel_scaling.csv` and `gpu_usage_metrics.csv`). Renamed in the report:
  *Communication outside compute kernels* is *Communication not overlapping
  with computation* (the same value), *Host time outside MPI* is *Host time:
  useful computation and GPU calls*, and the kernel *launches* are kernel
  *instances*. The CSV files keep their names and labels. The PowerPoint
  export has no separate kernel slide: the kernel profile goes with Device
  Computation Scalability when that factor is not green.
- Faster analysis of GPU traces, with the same values. In Extrae traces, the
  transfers between the Host and the GPUs are read directly from the `.prv`,
  instead of with six Paraver tables that grow with the square of the number
  of threads. In Extrae and *nsys2prv* traces, the events of the trace are
  read faster, and the GPU time is compared with the Host calls with `numpy`
  (without it, the analysis gives the same values but is slower). SIESTA with
  32 GPUs: Extrae trace (850 MB) 312 s instead of 469 s, with 1.1 GB of
  temporary files instead of 2.8 GB; *nsys2prv* trace (660 MB) 102 s instead
  of 117 s.
- MPI+CUDA traces with many ranks need much less memory, with the same
  values. In the machine of the ideal *Dimemas* simulation, each node (one
  rank) has one CPU per thread instead of one per rank: with 1024 ranks,
  `paramedir` needed more than 7 GB to read the simulated trace, and now
  1.2 GB. Without enough memory, Serialization and Transfer were missing.
- `--simulation_cuda` prints a warning: the simulation of CUDA in *Dimemas*
  can stop before the end of the trace without an error, and the MPI
  Serialization and Transfer efficiencies are then wrong. The option is
  disabled by default, so the normal results are not affected.
- New option `--no-complementary` for GPU traces: only the efficiency
  metrics, with the same values, and a shorter analysis. The report has no
  Complementary Metrics view, and its CSV files are not written. SIESTA with
  32 GPUs: 203 s instead of 312 s (Extrae) and 32 s instead of 102 s
  (*nsys2prv*). By default, the Complementary Metrics are still calculated.
- Complementary Metrics with more than 64 GPUs: the plots with one bar per GPU
  (Device Load Balance and Device Communication Efficiency) are curves with
  the GPUs sorted by their value, so that one slow GPU or an uneven
  distribution of the work can be seen with thousands of GPUs. The table
  *Idle time of each GPU* has the 10 GPUs at each end and the median one,
  instead of the first 64.
- *Idle time of each GPU*: the time the GPU works is the empty part of the
  small bars. It was grey, the colour of the idle time in the plot of the
  GPUs. The title and the note say that the coloured part is the idle time.
- Offloading Efficiency: the table *GPU call profile (all the values)* is
  removed. It also had the MPI calls, and its GPU calls repeated the plot
  above it. A note under the plot says that all the calls, MPI included, are
  in ``host_cuda_call_breakdown.csv``; in *nsys2prv* traces it keeps the
  buttons that copy the Paraver command of each execution.
- Device Orchestration Efficiency: the tables under the plots keep only what
  the plots do not show. *Time of the GPUs* keeps the mean idle time (in
  seconds and as % of the execution time) and the least and most idle GPU,
  and its labels say what each % refers to; *GPU activity and Host MPI* keeps
  the kernel launches per MPI call and the mean Host time between MPI calls,
  with a note on how to read the two MPI shares in the plot. When a plot is
  missing for an execution, the table has all its rows. All the values are
  still in ``gpu_usage_metrics.csv``.
- Complementary Metrics, kernels: the tables *Kernel profile (launch
  configuration)* and *Kernel profile (change of the time)* use the short
  kernel names of the plots, so that long names (cuBLAS, CUTLASS) do not
  push the values out of the page. Hover a name to see it complete; the CSV
  files keep the full names. The columns *Grid* and *Block* of the launch
  configuration are left out when no execution has them (*nsys2prv*
  traces), instead of "Non-Avail" in every row.
- Complementary Metrics, kernels: each question in one section. Kernel Time
  Distribution shows each execution; which kernels change the kernel time
  between executions, and why, is only in Device Computation Scalability.
  The interactive plot *Kernel profile (selected kernels)* of Kernel Time
  Distribution is removed: the stacked bar *Kernel profile (total time)*
  shows the same kernels. The plot *Kernel profile (number of launches and
  duration)* of Device Computation Scalability is removed: it repeated the
  kernel profile of Kernel Time Distribution, which now also has the kernels
  whose time grows the most. The table *Kernel profile (change of the time)*
  keeps only the % of the change of each kernel; its time, launches and
  duration are in the plot above it and in ``kernel_scaling.csv``.
- Device Communication Efficiency, table *Amount of communication*
  (before, *Communication time relative to the GPU time, busy time and kernel
  time*): it starts with the execution time, the compute kernels and the
  communication outside compute kernels in seconds, as the mean of the GPUs,
  and then gives the communication as % of the execution time, the GPU busy
  time and the compute kernel time. A note says how they give the factor
  (about 100% minus the communication as % of the GPU busy time). The ratio
  to the first execution shows "–" instead of "NaN" when the first execution
  has no communication, and is left out when no execution has it.
- Device Communication Efficiency: the table *Communication operations* gives,
  as the statistics of *nsys*, the mean, median and maximum duration of each
  operation and, for copies and memset, the total, median and maximum size;
  one row per operation and execution, with the operations of at least 1% of
  the GPU time (the closed table of the smaller ones is removed; all are in
  `device_communication_breakdown.csv`, which has the new columns). In
  Extrae traces, the memory operations show the direction of the copies
  (for example `cudaMemcpy (Host-to-Device)`). The new plot *Copies by size*
  gives the % of the copies, of their time and of their bytes in six ranges
  of size (also in the new `device_copy_sizes.csv`). It replaces *Transfers
  between the Host and the GPUs* and the share of transfers below 2 KB, a
  limit taken from one assessment (removed from the report,
  `gpu_usage_metrics.csv` and the definitions). The sizes come from the same
  reading of the trace as before.
- The table *Values of each GPU* of Device Load Balance is no longer in the
  report: it repeated the values of the plot of the same section. All the GPUs
  are in `gpu_distribution.csv`, as before. In the same way, the table of the
  maxima under *Computation and communication of each GPU* (Device
  Communication Efficiency) is shown only with one GPU per execution, when
  there is no plot.
- Larger efficiency values in the interactive report, so that the number
  fills the colored badge (asked by the POP assessment team, who use captures
  of the report in their assessments). The values now have the size of the
  metric names (15-18 px, depending on the window width;
  `--metric-font-size`) in the efficiency tables, the Heterogeneous Model
  view and the GPU counter indicators; before, the values were 14-17 px,
  and 12 px in the Heterogeneous Model view. Badges with very long values
  (such as `17485.41%`) grow slightly. The printable report does not
  change.
- Label the columns of the static plots (efficiency tables, Speedup and
  Efficiency) with the trace identifier of the interactive report (`[T1]`,
  `[T2]`, ...), so that each trace can be referenced in papers and slides,
  also when several traces have the same configuration. The PNG export of
  the interactive report also keeps the trace identifiers. The CSV files
  and the standard output do not change.
- Static efficiency tables no longer show the metrics that have no value
  for any trace (e.g. IPC, Instruction and Frequency scalability when the
  traces have no hardware counters).
- Add Host-only and Device-only efficiency tables of the Heterogeneous Model
  (`efficiency_table_talp_host_matplot` and
  `efficiency_table_talp_device_matplot`), in addition to the combined
  `efficiency_table_talp_matplot`, e.g. for presentations that focus on one
  execution domain.
- Interactive report: rename the *Execution Domains* view to *Host/Device
  Model*, show the Device metrics before the Host metrics, and
  collapse the *How to read this view* notes and the *How to use this
  report* note by default (click to expand). The hint on how to open the
  Metric Details is now part of the *How to read this view* notes instead of
  a line above each table.
- Identify useful Device computation by the *Running* state on the GPU
  streams, which corresponds to kernel execution, for CUDA and HIP. A single
  configuration now serves both runtimes and does not depend on the kernel
  event code used by the Extrae version. In cut traces, kernels already
  running at the beginning of the trace are now also counted.
- The message shown when the interactive report cannot be generated now
  includes the cause, such as a missing Python package (`plotly` or `yaml`).

### Fixes

- nsys2prv traces with `--no-complementary`: Offloading Efficiency and Host
  Other Time Efficiency were Non-Avail, because the Host time in CUDA calls
  (W) was taken only from the CUDA calls by name, which are read only for
  the Complementary Metrics. W now comes from the Host time in CUDA calls
  that is always read; the values are the same as with the Complementary
  Metrics (vLLM b1/b256: Offloading 86.2% / 31.9%, Host Other Time 100%).
- Complementary Metrics, Device time models (Load Balance, Communication,
  Orchestration) and *Host activity during the Orchestration time*: the
  legend was shown only for the last execution; it is now shown for
  every execution selected with the buttons.
- Extrae GPU traces: the Host threads of the `.row` file that are "Not
  created" during the whole trace were counted as Host units. In SIESTA
  (Extrae, 4 processes with 1 GPU each, a cut of one step), the `.row` file
  has 72 Host threads and only 4 exist in the trace: the Application Parallel
  Efficiency was 3.8% instead of 35.7%, and the CUDA Parallel Efficiency and
  Load Balance were also too low. The count is also used by Offloading
  Efficiency without MPI, the Host and Application Computation Scalability
  with weak scaling or `--workload`, the I/O metrics and the Scaling view.
  The Host units are now the threads that exist in the trace; the standard
  output prints how many are left out. The useful time, the metrics with MPI
  (Host Parallel Efficiency, Offloading Efficiency) and the Device metrics do
  not change, nor do *nsys2prv* traces.
- Extrae GPU traces: Device communication operations named "Memory transfer"
  although the trace has the name of the call (for example
  `cudaMemcpyAsync`). The records of the event with the name are not always
  in time order in the file (SIESTA 8N: 281 of 110,752 copies), and a start
  was paired with the end of another copy. The name is now the value of the
  event at the start of each copy, with the records sorted by time. The time
  of the operations does not change.
- Extrae traces whose `.pcf` was rewritten by another tool, with one space
  before the event codes, are now detected with their programming model. GPU
  traces with such a `.pcf` were analyzed as "Detailed mode", each GPU stream
  counted as a process, with wrong efficiencies and no warning. Before this
  fix, `--trace_mode_detection prv` was needed.
- Standard output: the time of "Finished successfully" of an Extrae GPU trace
  counted the aggregation of the GPU time twice.
- Printed report: a plot with a long legend no longer covers the title and the
  text of the next one.
- **Host and Device Speedup and Efficiency in traces with GPUs.** Efficiency and
  the ideal Speedup counted every row of the trace as a resource, including the
  GPU streams, so they depended on the number of streams (SIESTA, from 4 to 8
  GPUs: ideal Speedup 2.66 instead of 2) or did not see the GPUs (LULESH, 27
  ranks from 1 to 4 GPUs: Efficiency 3.23). Traces with GPUs now have two
  values: Host (units: Host processes and threads) and Device (units: GPUs;
  LULESH 0.81).
  - **Report:** four rows in *General metrics*, with the number of nodes, GPUs,
    and Host units, and Device and Host plots in the Scaling view.
  - **`other_metrics.csv` and standard output:** *Host Efficiency*, *Host
    Speedup*, *Device Efficiency*, and *Device Speedup* replace *Efficiency* and
    *Speedup*. Scripts that read these two rows must use the new names.
  - **Scaling detection** of the application, and its weak-scaling Computation
    Scalability with `-pop-model classic` or `-m simple`, use the number of GPUs
    instead of the rows of the trace.
  - Traces without GPUs do not change. In a comparison with GPU traces, their
    values are in the Host rows.
- GPU traces: the Application level now takes the Host units and the
  physical devices as units, with the streams of a device flattened, for
  every trace source (Extrae MPI+GPU, Extrae GPU without MPI, nsys2prv) and
  every option (`-m simple`/`hybrid`, `-pop-model classic`/`talp`). Only
  Extrae MPI+GPU with the default options did it before: each GPU stream
  was counted as a unit otherwise, so a GPU with several streams lowered
  the Load Balance (vLLM, 1 host thread and 1 GPU with 4 streams: 32.97 %
  instead of 82.43 %). The *Useful duration (total, average, maximum)* rows
  of `rawdata.csv` now hold these values for GPU traces. Without the Host or
  Device measures, Load Balance, Communication, Parallel and Global
  Efficiency and Computation Scalability are Non-Avail instead of being
  computed per stream. The Heterogeneous Model (Host and Device) does not
  change.
- GPU traces with no kernel time recorded on the devices (OpenACC traced
  with an Extrae without the offload support): the Application-level and
  Device factors are Non-Avail, with a warning, instead of a Load Balance of
  50 % (the GPU counted as an idle unit) and a Device Parallel Efficiency of
  0 %.
- `-m simple` and `-pop-model classic` stopped with an error on nsys2prv
  traces when drawing the efficiency plots (Non-Avail scalability factors);
  the plots now draw the values that are not numbers as 0.
- **Serialization Efficiency too low and Transfer Efficiency too high on
  traces cut inside a computation phase.** Dimemas draws a computation burst
  as Running only after the first event of the thread, so in a cut trace the
  first burst of each process (up to its first MPI call) was missing from the
  ideal useful time; Transfer Efficiency could exceed 100% (`Warning!`).
  BasicAnalysis now inserts, in the `.dim` file, one event (value 0, a type
  that is not in the trace) before that burst, only for the threads whose
  time before their first event is Running in the measured trace (a trace
  cut inside an MPI call is left as it is). The simulated execution time,
  communications and other events do not change, and a warning names the
  threads, the longest burst and the event type. TLAB, 4 MPI processes, cut
  inside one iteration: Serialization 95.33% → 99.96%, Transfer `Warning!` →
  97.62%. Complete Extrae traces are not changed. See the User Guide,
  chapter 9, "Cut Traces and the Ideal Simulation".
- **DRAM Read and Write Bandwidth of nsys2prv traces were too low**, the
  more so with short kernels. They were computed as
  `∫(DRAM × GR Active) / ∫GR Active`, but each 100 µs sample already reports
  the bandwidth diluted by the idle part of the sample, so the samples where
  the GPU is busy only part of the time were discounted twice. They are now
  `∫DRAM / ∫GR Active`, as Tensor Core Activity and the SM metrics: the
  bandwidth while the GPU is active, whatever the kernel granularity, and
  multiplied by GPU Active it gives the average over the whole execution.
  In the vLLM Width bs=1 trace (chop1) DRAM Read goes from 54.12% to 66.33%
  and DRAM Write from 1.55% to 2.90%. The GR-weighted DRAM cfgs are removed
  (two paramedir analyzers fewer). Results saved by earlier versions without
  the DRAM integrals (`hwc_dram_*_unweighted_int`) give the DRAM metrics as
  Non-Avail. New limitation documented: copies by the copy engines outside
  kernels raise the DRAM averages. The vLLM example of the User Guide
  (chapter 6) and its figures are updated, and the report, the standard
  output and the limitations now say that the counter values are averages
  while the GPU is active.
- **GPU hardware counters of nsys2prv traces with other metric sets were not
  found**, and the GPU Hardware Counters view was empty. The lookup only knew
  the counter names with their unit (`GR Active [Throughput %]`,
  `GPC Clock Frequency [MHz]`) and `SMs Active`; other metric sets write
  `GR Active`, `GPC Clock Frequency` and `SM Active`, with other codes (for
  example the FOA ring traces: GR Active 9411, DRAM Read 9419). Each counter
  is now found by its name with or without a unit in brackets; the whole name
  must match, so similar counters (`SYS Clock Frequency`) are not taken.
- The warning shown when the GPU hardware counters cannot be computed now
  gives the reason: counters missing from the `.pcf`, or a trace whose `.pcf`
  and `.row` declare the counters but that has no sample of them.
- **Running BasicAnalysis from its own folder crashed at the end** with
  `shutil.SameFileError` while copying `cfgs-report/useful_duration.cfg`, and
  no report was written; the outputs were also mixed with the code.
  BasicAnalysis now stops before the analysis when the working directory is
  the BasicAnalysis folder, and shows the command to run it from the folder
  of the traces (`modelfactors.py`, `analyze_trace.py`,
  `compute_metrics_from_merged.py`).
- **Device metrics of nsys2prv traces were 0 or NaN with newer nsys2prv
  versions.** nsys2prv renamed the GPU kernel event (`63000006`) from
  `CUDA kernel` to `CUDA kernel execution`, and paramedir drops a filter whose
  label is not in the `.pcf`: no kernel was found, and the Device useful
  time was 0. The configurations of the CUDA events now select them by code
  only, and BasicAnalysis warns when no kernel is found.
- **Memory operations of some nsys2prv traces were not counted as Device
  communication.** The values of the memory copy event (`63000001`) were
  assumed to be 3 to 6 (Device-to-Device, Device-to-Host, Host-to-Device,
  memset), as in the vLLM traces, but other nsys2prv versions number them
  differently (35 to 38 in an axolotl fine-tuning trace, 39 to 42 in NCCL
  ring traces of 2026-11), and their copies and memsets were ignored. The
  values are now found by their labels in the `.pcf`. Only Device
  Communication and Device Orchestration efficiency change, and only in
  those traces: in the axolotl trace (32 GPUs) the ignored operations
  overlapped kernels almost entirely (Device Communication efficiency
  97.08% -> 97.06%).
- **Device Offload Efficiency of nsys2prv traces counted the helper threads
  as useful Host time.** Nsight Systems records every thread of a process
  (for example, 7 per process in NCCL ring benchmarks), and the threads that
  never call CUDA counted as 100% useful, so Device Offload Efficiency stayed
  around 86–88% whatever the application did. Each process with GPU streams
  is now one Host unit: the thread with the most time inside CUDA calls,
  printed in the standard output. In a 4-GPU ring benchmark, Device Offload
  Efficiency changes from 88.06% to 17.00%. The change also applies to Host
  Parallel and Global Efficiency, the Parallel Runtime Model, and the number
  of units in the configuration label. Traces with one host thread per
  process (for example, vLLM) give the same values.

- **Traces simulated with Dimemas were rejected by name, but analyzed
  without any warning when renamed.** They are now recognized by their content (the two-digit year that Dimemas
  writes in the trace header, and the `.row` written by Dimemas), also when
  copied or renamed without their `.row`, and
  analyzed with a warning in the standard output and in the report. For pure
  MPI simulations, Serialization and Transfer are computed as for any trace:
  compared with the original trace, Transfer shows the effect of the simulated
  network. Hardware-counter metrics are only valid when the simulation keeps
  the CPU speed, and Average frequency is not available (Dimemas changes the
  time between counter events but keeps the measured cycles). For MPI+OpenMP, MPI+Pthreads, and MPI+GPU simulations only
  the MPI-level metrics are reported, without Serialization and Transfer,
  because Dimemas does not simulate the worker threads or the GPU streams. No metrics are reported for a simulated
  trace whose records end after the end time of its header. BasicAnalysis stops
  when the ideal simulation of an input trace would overwrite another input.

- **Parallel Runtime Model of MPI+CUDA and MPI+HIP counted GPU streams as
  resources.** The application level now uses the Host threads and the physical
  devices, as the User Guide describes, in both `-pop-model` options.
  - **Affected, MPI+CUDA and MPI+HIP only:** Parallel Efficiency, Load Balance,
    and Communication Efficiency; Hybrid Parallel Efficiency; the CUDA or HIP
    Parallel Efficiency, Load Balance, and Communication Efficiency; and Global
    Efficiency. The change is large when a device has several streams
    (for example, CUDA Parallel Efficiency from 25.10% to 49.15%), and small with
    one stream per device.
  - **Classic model:** its rows did not multiply, because Hybrid Parallel
    Efficiency and Global Efficiency were per device and the other rows per
    stream. They now multiply.
  - **Interactive report:** these values no longer depend on `-pop-model`.
  - **Not affected:** the MPI metrics, Computation Scalability, the Host and
    Device metrics, and every other programming model.
- Fixed the Parallel Runtime Model of the interactive report for GPU
  applications without MPI: it showed an empty *MPI + X* model instead of
  the CUDA (or HIP) Parallel Runtime Model. Serialization and Transfer
  efficiency are now reported as not applicable (`N/A`) for these
  applications instead of 0.
- Fixed the reading of trace headers without CPU information, such as those
  written by nsys2prv (0 nodes), which stopped the analysis.
- Fixed the automatic scaling detection when some indicators are not
  available (e.g. useful time or instructions), which stopped the analysis
  of several traces. Unavailable indicators no longer vote.
- Fixed the hardware-counter metrics of GPU traces, which also counted the
  rows of the GPU streams. Extrae writes a few counter values on the stream
  rows when it closes them (the counters of the host thread), and the
  counter configurations counted them again for every kernel of the stream,
  so the useful cycles and instructions were overestimated by about 10^6.
  The useful instructions and cycles, the flushing, I/O, and MPI-IO cycles
  and instructions, and the average frequency now use the host threads
  only (rows labelled `THREAD`). Affected metrics, only in GPU traces:
  Average IPC, Average frequency, and IPC, Instruction, and Frequency
  Scalability (CloverLeaf CUDA, 4 GPUs: IPC 3.88 before, 3.17 now;
  frequency 2.40 GHz before, 2.73 GHz now). CPU traces do not change.
- Fixed two Paraver configurations of the OpenMP Runtime-Specific metrics
  whose analyzer ranges had been saved for a specific trace, so that values
  outside the range were silently ignored: the MPI time of MPI+OpenMP
  executions ignored `MPI_Send`, `MPI_Recv` and MPI calls with identifiers
  above 33, and the useful time outside OpenMP parallel regions ignored bursts
  longer than 0.13 s. Only the OpenMP Runtime-Specific metrics are affected
  (OpenMP Parallel, Serial, Load Balance and Scheduling Efficiency), mainly
  the OpenMP Serial Efficiency, which was overestimated (e.g. 98.61% instead
  of 89.58% in a Laplace MPI+OpenMP execution). The application-level
  metrics, the Parallel Runtime Model, and the Host/Device metrics do not
  change.
- Fixed the analyzer range of the bytes read and written by I/O calls, which
  ignored calls larger than 420,000 bytes or smaller than 8 bytes. These
  values are not used by the current metrics or report views.
- Fixed the detection of GPU memory transfers for traces generated with
  Extrae versions that record transfers with a different event code. Device
  memory transfers are now identified by the *Memory transfer* state on the
  GPU streams, for CUDA and HIP. In affected traces, Device Communication
  Efficiency was reported as 100% and Device Orchestration Efficiency was
  slightly underestimated.
- Fixed the number of GPU streams reported as 0 for traces with legacy CUDA
  and HIP thread labels (`CUDA-D<n>.S<m>-<node>`, `HIP-D<n>.S<m>-<node>`).
  For HIP traces, the number of devices and the Device metrics were also
  affected.


## 2026.09.17

This is a corrective release addressing issues identified in the staged
analysis workflow introduced in version 2026.09.15.

### Fixes

- Fixed staged trace analysis to support multiple input traces while generating
  an independent raw-data JSON file for each trace.
- Fixed the merge of per-trace raw-data JSON files.
- Fixed the preservation of execution-mapping information when generating
  reports through the staged workflow.
- Corrected staged-workflow commands, options, and usage examples in the
  User Guide and README.


## 2026.09.15

> **Versioning:** Starting with this release, BasicAnalysis adopts
> Calendar Versioning (CalVer) using the `YYYY.MM.DD` format.

### New Features

- Add the interactive **Performance Report**, organizing BasicAnalysis results
  into complementary analysis views:
  - Execution Overview
  - Parallel Runtime Model
  - Runtime-Specific Analysis
  - Execution Domains
  - I/O Analysis
  - Scaling
  - Metric Details

- Add the **Parallel Runtime Model** to identify the contribution of the active
  parallel runtimes to Parallel Efficiency in hybrid applications.

- Add interactive **Runtime-Specific Analysis** for investigating the
  efficiency metrics associated with individual parallel runtimes.

- Add **MPI+HIP support**, including HIP runtime analysis and Host/Device
  execution-domain metrics.

- Add the **I/O Analysis** view to the interactive Performance Report,
  providing complementary analysis of MPI-I/O and POSIX/ANSI C File I/O
  activity.

- Add **Metric Details** with metric definitions, interpretation guidance,
  typical causes of performance losses, and recommended next analysis steps.

- Add interactive **Scaling** analysis to the Performance Report, including the
  detected scaling model, Speedup and Efficiency, and metric trends across
  execution configurations.

- Add **complementary split-view analysis**, allowing two report views to be
  inspected simultaneously.

- Add report export capabilities, including efficiency-table export as PNG,
  multi-table export as ZIP, and printable report generation for saving as PDF.

### Improvements

- Extend Host Computation Scalability with Host-side IPC, Instruction, and
  Frequency scalability diagnostics.

- Refine weak-scaling normalization of Host and Device Computation Scalability
  so that each execution domain is normalized using its corresponding resource
  population: Host execution units for the Host domain and physical devices
  for the Device domain.

- Extend File I/O analysis with the new API-specific **MPI I/O Efficiency**,
  **MPI I/O Load Balance**, **POSIX I/O Efficiency**, and
  **POSIX I/O Load Balance** metrics.

- Add a `requirements.txt` file with the recommended Python dependencies to
  simplify the setup of the BasicAnalysis environment.

### Bug Fixes

- Fix GPU device identification and stream-to-device mapping for accelerator
  traces using different GPU label formats in Paraver `.row` files.
  BasicAnalysis now supports both current and legacy GPU labels, ensuring that
  GPU stream activity is correctly associated with the corresponding physical
  devices.

- Fix **Average Frequency** computation to correctly derive the average
  processor frequency from the available hardware-counter measurements.

- Fix **Frequency Scalability** computation for MPI+GPU applications so that
  frequency changes are evaluated using the corresponding host-side frequency
  measurements across execution configurations.

### Documentation

- Add a comprehensive **BasicAnalysis User Guide** covering:
  - installation and prerequisites;
  - command-line options;
  - direct and staged analysis workflows;
  - the performance-analysis methodology;
  - application-level and runtime-specific metrics;
  - Host/Device execution-domain metrics;
  - File I/O metrics;
  - the interactive Performance Report;
  - generated output; and
  - current methodological and implementation limitations.

- Rewrite and update the README to describe the current BasicAnalysis
  methodology, supported programming models, analysis workflow, and
  Performance Report.

- Update installation instructions and Python dependency information.


## 0.5.1

### Bug Fixes

- Fix GPU device mapping to support the new UUID-based identification in .row files, ensuring compatibility with MPI+GPU traces generated by version 5.0.6 and later.



## 0.5.0

### New Features

- Add `--hyb-mpiomp` support to compute serialization and transfer efficiencies at the OpenMP level for hybrid MPI+OpenMP codes. This allows reporting Serialization and Transfer separately at MPI and OpenMP levels.
- Add `--ideal-omp` option to generate simulated MPI+OpenMP traces with ideal OpenMP behavior. In this mode, Dimemas ignores the duration of OpenMP runtime events, so any remaining duration is due to implicit synchronization. This option impacts the Serialization and Transfer metrics.
- Add support to split workflow execution, allowing users to analyze traces, merge intermediate results, and compute metrics in separate steps. This is useful when analyzing many traces and only rerunning failed traces before merging and recomputing the final metrics.

### Bug Fixes

- Fix device metrics computation when memory transfer events are not present in the analyzed traces.
- Fix frequency computation.



## 0.4.1

### Bug Fixes
- Fixed computation of offloading metric.



## 0.4.0

### New Features
- Added POP model selection: classic or TALP (TALP only for MPI+CUDA trace mode)
- Enabled Serialization and Transfer Efficiency for hybrid MPI+CUDA applications
- Added --skip-simulation to bypass Dimemas simulation
- Added advanced OpenMP/CUDA simulation flags (expert use only; not recommended for general users)

### Bug Fixes and Improvements
- Fixed trace mode detection.
- Improved handling of incomplete simulations.
- Improved error detection and diagnostics. Error logs are now preserved to simplify debugging and interaction with tool developers.


