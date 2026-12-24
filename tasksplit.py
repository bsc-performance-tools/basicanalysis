"""Split the traces of a staged analysis among the tasks of a job.

analyze_trace.py can run as several tasks of a batch job (SLURM srun tasks
or job-array tasks, or any scheduler with --task-index/--task-count). Every
task receives the same trace list and computes the same split, so no
communication between the tasks is needed: each one analyzes its own traces
and writes their raw-data files; the job then merges them and computes the
metrics once (merge_trace_results.py, compute_metrics_from_merged.py).

The split balances the size of the traces: the largest trace first, each
trace to the task with the least size so far (longest-processing-time
rule), so that the analyses of the largest traces start first and the
tasks finish at similar times.
"""

from __future__ import print_function, division

import os


class TaskSplitError(ValueError):
    """The task index or count is missing or not valid."""


def _int_variable(environ, name):
    value = environ.get(name)
    if value is None or value == "":
        return None
    try:
        return int(value)
    except ValueError:
        raise TaskSplitError(
            "{}={!r} is not an integer.".format(name, value))


def task_from_slurm(environ=None):
    """(index, count, description) of this task from the SLURM variables.

    A job-array task (sbatch --array) uses its array index, from the first
    index of the array; the array must be a contiguous range with step 1
    (for example --array=0-7). Otherwise a task of srun uses SLURM_PROCID
    and SLURM_NTASKS. Raises TaskSplitError outside a SLURM task."""
    environ = os.environ if environ is None else environ
    array_id = _int_variable(environ, "SLURM_ARRAY_TASK_ID")
    if array_id is not None:
        first = _int_variable(environ, "SLURM_ARRAY_TASK_MIN")
        last = _int_variable(environ, "SLURM_ARRAY_TASK_MAX")
        step = _int_variable(environ, "SLURM_ARRAY_TASK_STEP") or 1
        count = _int_variable(environ, "SLURM_ARRAY_TASK_COUNT")
        if first is None or last is None:
            raise TaskSplitError(
                "SLURM_ARRAY_TASK_MIN and SLURM_ARRAY_TASK_MAX are not set.")
        if step != 1 or (count is not None and count != last - first + 1):
            raise TaskSplitError(
                "The job array must be a contiguous range with step 1 (for "
                "example --array=0-7).")
        return (array_id - first, last - first + 1,
                "SLURM array task {} of {}-{}".format(array_id, first, last))
    index = _int_variable(environ, "SLURM_PROCID")
    count = _int_variable(environ, "SLURM_NTASKS")
    if index is None or count is None:
        raise TaskSplitError(
            "--slurm needs a SLURM task: SLURM_PROCID and SLURM_NTASKS (srun) "
            "or SLURM_ARRAY_TASK_ID (sbatch --array) are not set.")
    return index, count, "SLURM task {} of {}".format(index, count)


def check_task(index, count):
    """Raise TaskSplitError if index is not one of count tasks."""
    if count is None or count < 1:
        raise TaskSplitError("The task count must be at least 1.")
    if index is None or not 0 <= index < count:
        raise TaskSplitError(
            "The task index must be between 0 and {} (task count {}).".format(
                count - 1, count))


def split_traces(traces, sizes, count):
    """The traces of each of count tasks: [[trace, ...], ...].

    The largest trace first (ties: the order of traces), each to the task
    with the least size so far (ties: the lowest task). The traces of a task
    are in the order they were assigned, the largest first."""
    order = sorted(range(len(traces)), key=lambda i: (-sizes[i], i))
    loads = [0] * count
    tasks = [[] for _ in range(count)]
    for i in order:
        task = min(range(count), key=lambda t: (loads[t], t))
        tasks[task].append(traces[i])
        loads[task] += sizes[i]
    return tasks


def select_task_traces(traces, index, count, size_of=os.path.getsize):
    """The traces that task index of count analyzes (split_traces by file
    size)."""
    check_task(index, count)
    sizes = [size_of(trace) for trace in traces]
    return split_traces(traces, sizes, count)[index]
