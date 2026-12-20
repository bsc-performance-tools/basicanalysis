Device communication operations: time and size
==============================================

Status: implemented on feature/device-comm-operations (2026-12-20).

Goal
----

Show each Device communication operation with the distribution of its time
and of its size, as ``nsys stats`` does (``cuda_gpu_mem_time_sum`` and
``cuda_gpu_mem_size_sum``), and the copies by size range. One section
replaces the two of today in Device Communication Efficiency:

* *Communication operations*: calls per GPU, mean duration, outside and
  overlap; operations below 1% of the GPU time in a second, closed table.
* *Transfers between the Host and the GPUs*: number, volume, mean size and
  share below 2 KB.

The mean alone can describe none of the operations. Example of the user
(``nsys stats``): 32 Device-to-Host copies, 85.5 ms; median 320 ns, maximum
85.5 ms, mean 2.67 ms: one copy of 384 MB takes almost all the time.

The 2 KB limit comes from one assessment (POP3_AR_070, NEMO GPU: "transfers
< 2KB: 71%"). It is removed from the tool: the size ranges replace it.

Data: duration and size of each copy
------------------------------------

Checked on the traces (scripts in the session scratchpad, not in the repo):

* **Extrae.** A copy is a communication with a size between the Host row
  and a stream row (Host-to-Device: received by the stream; Device-to-Host:
  sent by it). On the stream rows, each state *Memory transfer* (17)
  contains exactly one copy, at its end on the stream: the duration of the
  state is the duration of the copy. The Host rows also have state 17 (the
  ``cudaMemcpy`` call), without copies.

  ===================================  ======  =================  ==========
  Trace (Extrae)                       Copies  Inside one state   States with
                                                                  two copies
  ===================================  ======  =================  ==========
  CloverLeaf 4p+4d (5.0.6)                 16  16                 0
  LULESH 27 ranks, 4 GPUs              12 576  12 576             0
  Laplace MPI+CUDA streams 1N (5.0.6)   8 008  8 008              0
  Laplace CUDA streams, 4 GPUs          8 003  8 003              0
  ===================================  ======  =================  ==========

  Extrae records memset only on the Host: no memset row for Extrae.

* **nsys2prv.** The record of the start of a copy has the operation
  (``CUDA memcpy kernel``, 63000001) and the size (``Memcopy size``,
  63000002); the end is the next 63000001 = 0 of the same row. In two ring
  traces (2n8g, 4n16g) every copy and memset has a size and an end. Without
  the size event (older nsys2prv), only the time is shown.

* NCCL kernels and ``--comm-kernels`` kernels have a time, no size.

Both readers already go through every copy (``extraegpu.scan_transfers``,
``nsys2prvmetrics.scan_transfers``): the new values come from the same
reading, without another pass over the trace.

Raw data
--------

Per trace and operation (the names of ``device_comm_by_name``): count, total
time, minimum, maximum, total bytes, and two histograms with logarithmic bins
(8 bins per power of 2, about 9% wide): one of the durations, one of the
sizes. The median is read from the histogram (within its bin); exact values
are not kept, so memory does not grow with millions of copies. The histogram
of the size ranges of the plot also adds the time of the copies of each
range.

Report
------

**Communication operations** (one table, the operations with the largest
time first and at least 1% of the GPU time, else the 5 largest; all in
``device_communication_breakdown.csv``); one row per operation and execution,
so that the table does not grow wider with the executions:

* Operation and type (memory, NCCL, ``--comm-kernels``); in Extrae traces the
  memory operation (the call) gets the direction of its copies, for example
  ``cudaMemcpy (Host-to-Device)``.
* Time: calls per GPU, mean, median, maximum.
* Outside and overlap with compute kernels (% of the GPU time).
* Size (copies and memset only): total, median, maximum.

With several executions, the ratio to the first one stays below calls and
mean. Outside and overlap stay: only BasicAnalysis has them, and they decide
the factor.

**Copies by size** (plot): size ranges below 256 B, 256 B--4 KB,
4--64 KB, 64 KB--1 MB, 1--16 MB, 16 MB or more; three bars per range: % of
the copies, % of their time and % of the bytes; one panel per memory
operation with a size, buttons per execution. The values are also in
``device_copy_sizes.csv``.

Example, Laplace MPI+CUDA streams 1N (Extrae 5.0.6):

==============  =====  ==========  =========  =========  =========  =======  ======  ======
Operation       Calls  Total time  Mean       Median     Max        Size     Median  Max
==============  =====  ==========  =========  =========  =========  =======  ======  ======
Host-to-Device      8  206.2 ms    25 778 us  25 806 us  25 961 us  2.00 GB  256 MB  256 MB
Device-to-Host  8 000  88.5 ms     11.1 us    11.0 us    30.3 us    31 KB    4 B     4 B
==============  =====  ==========  =========  =========  =========  =======  ======  ======

==========  ========  ======  =======
Size range  % copies  % time  % bytes
==========  ========  ======  =======
< 256 B     99.9%     30.0%   0.0%
>= 16 MB    0.1%      70.0%   100.0%
==========  ========  ======  =======

The 8 000 copies of 4 bytes (one value per iteration) take 30% of the copy
time and move nothing: the fixed cost of each copy.

Removed
-------

* The section *Transfers between the Host and the GPUs* (its plot and table).
* The rows ``dev_<dir>_small_pct`` and the raw data
  ``transfer_<dir>_large_count``; ``SMALL_TRANSFER_BYTES``; the cfgs
  ``extrae-gpu/transfer_{h2d,d2h}_large_count.cfg`` if nothing else uses them.
  Number, volume and mean size of each direction stay in
  ``gpu_usage_metrics.csv``.

Checks
------

* Counts, bytes, minimum and maximum against the ``.prv`` (scripts above) in
  CloverLeaf, LULESH, Laplace (Extrae) and ring (nsys2prv).
* Total time per operation equal to ``device_comm_by_name`` today.
* Analysis time of SIESTA (8 traces) not longer than with devel.
* Report with one GPU, with many GPUs, and printable report.
