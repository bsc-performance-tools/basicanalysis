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

- **Device Offload Efficiency** is now shown as **Offloading Efficiency** in
  the report, the standard output, the CSV files and the User Guide. Its
  value does not change. Scripts that read `talp_metrics.csv` by the name of
  the row must use the new one.
- Device Computation Scalability section of the Complementary Metrics
  (*nsys2prv* traces with GPU metrics): new table **How much work do the
  kernels do?**, with the work of the SM Issue, Tensor Core and DRAM counters
  as the seconds it takes at 100% of each resource, next to the kernel time.
  `device_work_metrics.csv` has the new rows. The table **Counters while the
  GPU is active** replaces the tables with the values of the counters: the
  values relative to the kernel time are in the plot and in
  `device_kernel_time_metrics.csv`.
- Device Communication Efficiency section: the plot **Transfers between the
  Host and the GPUs** (number of transfers and volume) is open, and it is
  also available for *nsys2prv* traces that record the size of the copies
  (*Memcopy size*), with the copies between GPUs. `gpu_usage_metrics.csv`
  has the new rows. In SIESTA, the Extrae trace has fewer copies than the
  *nsys2prv* one, because it does not record `cudaMemcpy2DAsync`.
- Kernel Time Distribution no longer has the folded part with the time by
  duration, launches and concurrency of all the kernels: the plot and the
  table of the kernels have more detail. The values are still in
  `gpu_usage_metrics.csv`.
- The tooltip and the Metric Details of the Host metrics that use the
  `--workload` ratio say how to change it (`--host-workload` or
  `--device-workload`).
- Complementary Metrics > Microarchitectural Resource Utilization During
  Active Periods: the selector has two views, **Kernel time** (default) and
  **GPU activity**, without the *Both* view, and the SM Utilization Trends
  plot is removed (its values are in the SM Utilization Efficiency table).
  The printable report still shows both normalizations.
- Complementary Metrics > Microarchitectural Resource Utilization During
  Active Periods (*nsys2prv* traces with GPU metrics): new row **during
  compute kernels only (estimate)** for SM Issue, Tensor Core and DRAM read
  and write activity, from the counter samples without communication
  kernels (NCCL, `--comm-kernels`), with the share of the compute kernel
  time it is based on. Non-Avail below 10% or when the counters and the
  kernel events are out of step. The rows relative to kernel time now say
  that the counters also count the communication kernels.
  `device_kernel_time_metrics.csv` has the new rows. Checked on ring (4
  GPUs: SM issue 14.2% during compute kernels vs 13.5% relative to kernel
  time and 7.8% relative to GPU activity; 16 GPUs: Non-Avail, 1.6%) and
  vLLM (no communication kernels: equal to relative to GPU activity).
- Complementary Metrics for *nsys2prv* traces: the kernel profile of the
  Extrae view — kernel launches, mean kernel duration, kernel concurrency,
  kernel time by duration, streams per process, Kernel Launch Configuration
  (launches, mean, minimum and maximum duration; no grid and block sizes
  yet), Kernel Scalability with the Per-Kernel Scaling, and Kernel
  Distribution Across Devices — with `kernel_launch_config.csv`,
  `kernel_scaling.csv` and `gpu_distribution.csv`. The kernel executions are
  read from the kernel events of the GPU streams in the `.prv`, pairing each
  start with the next end of its stream (the records are not always in time
  order and kernels of a stream can overlap; a Paraver timeline of the
  kernel value cuts them). Checked on vLLM (111,830 kernels = Host launch
  calls; kernel time = the sum of the durations in the trace) and ring.
- Complementary Metrics > Device Communication and Transfers, for Extrae
  and *nsys2prv* traces: the Communication Time Outside Compute Kernels
  (D = busy time - compute kernel time, the time behind the Device
  Communication Efficiency) relative to three bases: the GPU time (GPUs x
  elapsed time), the GPU busy time and the compute kernel time (FR-05.1 of
  the SIESTA requirements addendum). In `gpu_usage_metrics.csv` (now also
  written for *nsys2prv* traces) with the rows renamed from "Transfer Time
  Outside Kernels" to "Device Communication Outside Compute Kernels".
- Complementary Metrics for Extrae GPU traces too (merged from
  `feature/extrae-complementary`): kernel launches and durations, kernel
  time by duration, streams per process, Kernel Launch Configuration,
  per-kernel scaling, work per GPU, transfers between the Host and the GPUs,
  GPU activity during Host MPI and the Host time per runtime (MPI and GPU
  calls), with new CSV files (`kernel_launch_config.csv`,
  `kernel_scaling.csv`, `gpu_distribution.csv`, `gpu_usage_metrics.csv`).
  The GPU hardware counter sections will follow when Extrae records them.
- Complementary Metrics reorganised in the order of the analysis (meeting
  with the POP team, SIESTA requirements addendum), the same for Extrae and
  *nsys2prv* traces: first the times — Kernel Time and Profiling, Kernel
  Scalability, Kernel Distribution Across Devices, Device Communication and
  Transfers, GPU Orchestration, Host Runtime Activity — then the GPU
  hardware counters — Average Microarchitectural Resource Utilization,
  Algorithmic Operation Counts (Normalized), Microarchitectural Resource
  Utilization During Active Periods (with the SM Utilization Efficiency).
  The Device Computation Scalability (unscaled) row is no longer shown with
  a user-defined workload (it is the Device (traditional) table of the
  Heterogeneous Model). The CSV files are unchanged.
- Heterogeneous Model with a user-defined workload: two Device tables,
  **Device (traditional)** (Device Computation Scalability with ratio 1,
  measured device time only, and the Device Global Efficiency with it) and
  **Device (workload-adjusted)** (as before, with the warning marks). The
  traditional table has no warning marks and its Metric Details say that the
  ratio is 1. Also in the printable report, the PNG/CSV exports and the
  assessment slides; `modelfactors.csv` is unchanged.
- Metric Details > Complementary evidence: the links show the section title
  only, without the repeated "Complementary Metrics:" prefix.
- Where the Device Communication Time Goes: new section of the Complementary
  Metrics view for nsys2prv traces, with the operations that the
  Heterogeneous Model counts as Device communication, by name (NCCL kernels
  such as `ncclDevKernel_SendRecv`, memory copies and memset, kernels given
  with `--comm-kernels`): a stacked bar per execution (% of the GPU time,
  one colour per operation with at least 1%) and a table with the
  operations per GPU, mean duration and % of the GPU time. The Metric Details of the Device Communication
  Efficiency link to it first. Also in the standard output and in the new
  file `device_communication_breakdown.csv`. New cfg
  `cfgs/nsys2prv/nccl_values_streams.cfg` (NCCL kernel of each burst).
  Validated against the `.prv` on the ring traces (4 and 16 GPUs: 30 and
  150 SendRecv per GPU, 404 and 1,963 µs on average, the same as the events);
  the other results are unchanged (vLLM CSV files identical).
- Extrae and nsys2prv traces can be analyzed together (before, BasicAnalysis
  stopped with "some of them cannot be compared"). The report has an
  **Extrae and nsys2prv Comparison** tab with all the traces and one tab per
  tool with its complete analysis. The output explains the differences:
  nsys2prv traces have no MPI information (the time in MPI counts as Host
  useful time), memset on the GPU is not recorded in Extrae traces, and
  both tools can measure different durations for very short kernels and for the
  CUDA calls. nsys2prv traces have no node information, so the output also
  explains how their number of GPUs is obtained.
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
  one slide per efficiency table (image, as in the assessments) and empty
  Detailed analysis and Conclusions slides. Made in the browser from the
  report as shown.
- CSV export of the report tables. Each table of the interactive report has
  a **Download CSV** button at its top left, and the export menu has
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

- **Complementary Metrics view** (formerly *GPU Hardware Counters*),
  organized as agreed with the POP assessment team on 2026-11-30. The GPU
  hardware counters are shown with three bases, each answering a different
  question: **Scaling Work** (integrals over the whole execution, as
  scalabilities: Tensor Core activity, DRAM read and write volume, and the
  new **SM Issue Activity Scalability**), the new **Percentages over Kernel Time**
  (counter integral / kernel time: Tensor Core activity, DRAM read and write
  bandwidth, and SM issue activity during the kernels; also on the standard
  output and in `device_kernel_time_metrics.csv`), and **Microarchitectural
  Resource Utilization** (the averages while the GPU is active, as before).
  In the report, each table answers one question, with a **Read:** line on
  how to read it, and holds one kind of quantity: **How much more work than
  the reference?** (work ratios, shown as 26.0x the reference, next to a
  Workload row, as the "scaled counts" of the POP assessments), **How
  intensely do the kernels use the GPU units?** (% of cycles for instructions
  issued and Tensor Cores, % of peak bandwidth for DRAM read and write, during
  kernels and while the GPU is active), **Is the GPU kept busy?** (kernel time,
  GPU Active, Achieved Occupancy, clock), **Do the SMs issue instructions while
  the GPU is active?** (SM Utilization Efficiency) and **Where do the Host
  units spend their time?** (Host time split). The CSV files and the standard
  output keep the scalabilities and the groups by base.
  The SM table, after them, is titled **SM Utilization Efficiency**, with a
  clearer explanation of SM Issue Efficiency. The Device work table (now Scaling
  Work) and the **Host time split** move from the Heterogeneous Model view to
  this view, the Host time split at the end. The host threads that are not
  Host units are no longer shown in the report, only in the standard output.
  The view is also shown for GPU
  traces without hardware counters when they have kernel time or a Host time
  split. vLLM Width `rep0_full`: DRAM read bandwidth relative to kernel time 75.24% at
  batch size 1 and 76.81% at batch size 256. The definitions (Metric
  Details) state that the share of the Host time outside CUDA calls is the
  Host useful time (equal to the Host Parallel Efficiency without MPI), that
  the Tensor Core activity is the time with the Tensor Cores active
  (comparable between executions only with the same clock), what a percentage over
  kernel time above 100% means, and that GPU Active, unlike the other
  resource utilization indicators, is averaged over the execution time.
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
- Complementary Metrics labels follow the reviewed definitions in the report,
  the standard output and the first column of `device_work_metrics.csv`,
  `device_kernel_time_metrics.csv` and `host_cuda_calls.csv` (for example
  *SM Issue Activity Ratio* instead of *Instructions issued*, *Relative to
  kernel time* and *Relative to GPU activity* instead of *During kernels* and
  *While the GPU is active*, *Host Time Outside CUDA Calls* instead of
  *Outside CUDA calls (framework)*). A test keeps the labels equal to the
  names of `definitions.yaml`. The values do not change.
- Complementary Metrics view in the order of the analysis, with numbered
  sections, each with an analytical question and a **Read:** line: **1. GPU
  Execution Characterization** (Kernel Time, GPU Active, Achieved Occupancy,
  GPC Clock), **2. SM Utilization** (SM Utilization, SM Coverage, SM Issue
  Efficiency, Diagnostic path, trend), **3. GPU Resource Activity** (each
  unit relative to kernel time and relative to GPU activity, with a selector
  Both / Kernel time / GPU activity), **4. Device Workload and Scalability**
  (two or more executions; selector Ratios / Scalability, the second view
  with the Device Computation Scalability and the counter scalabilities)
  and **5. Host Time Decomposition**. The printable report has the same
  sections without selectors. The CSV files, the standard output and the
  values do not change.
- Host Time Decomposition: a stacked bar per execution above the table (one
  colour per part, in a fixed order checked for colour-vision deficiencies;
  the values of the large parts inside the bar, all of them in the tooltip
  and in the table).
- CUDA call breakdown of the Host units (nsys2prv): for each CUDA call, the
  % of the Host time, the number of calls and the mean duration, in the new
  `host_cuda_call_breakdown.csv` and, for the 15 calls with the largest
  share, in an expandable table under the Host Time Decomposition. The
  number of calls comes from the new cfg
  `nsys2prv/cuda_call_count_by_name_host.cfg`, run in the same paramedir
  call as the others. vLLM Width `rep0_full`: the counts equal the call
  events of the traces.
- Navigation from the Heterogeneous Model to the Complementary Metrics: the
  Metric Details of Host Parallel Efficiency, Device Offload Efficiency,
  Device Orchestration Efficiency, Device Communication Efficiency and Device Computation
  Scalability end with Complementary evidence: the sections with their
  evidence and what to look for, with links that open each section.
- Complementary Metrics view: each table has one title that says what it
  tells the analyst, in this order: GPU Usage Over the Execution, Compute
  and Memory Intensity, Work Growth with the Workload, SM Utilization
  Efficiency (with SM Utilization Trends as its subsection) and Where the
  Host Time Goes, without numbers, questions or Read: lines (the Metric
  Details explain each value).
- The Scalability view of Work Growth with the Workload no longer repeats
  Device Computation Scalability (a factor of the Heterogeneous Model, shown
  there); it keeps its unscaled value.
- The Complementary Metrics view is shown only for *nsys2prv* traces. Extrae
  GPU traces no longer show it (it had only the kernel time and its ratio);
  those values are still written to `device_work_metrics.csv`.
- User Guide: the Complementary Metrics view is shown in two new screenshots
  (GPU usage, intensity and work growth; SM utilization and Host time).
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
- The Analysis focus of the Complementary Metrics is shorter, collapsible
  (open in the printable report) and up to date: both normalizations of the
  counters (kernel time and GPU activity), GR Active without the copy
  engines, and the Host time from the CUDA call events. The Diagnostic path of SM Utilization is collapsible (closed;
  open in the printable report).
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

- **Print comparison** (comparison of programming models): the tables were cut
  at the right margin in the PDF, so the last traces were missing. The
  comparison is now printed in landscape pages, the tables fit the page width,
  and with more than eight traces the metric tables are printed in parts.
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


