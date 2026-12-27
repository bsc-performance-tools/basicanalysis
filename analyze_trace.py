#!/usr/bin/env python3

"""Analyze Paraver traces and save independent per-trace rawdata results."""

from __future__ import print_function, division

import sys

from rawdata import run_trace_analyses_to_files
from tracemetadata import get_traces_from_args
from tasksplit import TaskSplitError, check_task, select_task_traces, task_from_slurm
from outputpaths import trace_folder_names
from utils import build_argument_parser, check_installation, start_run_log, check_working_directory


def parse_args():
    parser = build_argument_parser()
    parser.description = (
        "Analyze Paraver traces and save independent per-trace rawdata results."
    )

    parser.add_argument(
        "--output-dir",
        default=".",
        help=(
            "Directory where the per-trace JSON results will be written "
            "(default: current directory)"
        )
    )

    tasks = parser.add_argument_group(
        "Several tasks of a batch job",
        "Run analyze_trace.py as several tasks with the same trace list: "
        "each task analyzes its share of the traces (balanced by size, the "
        "largest first). Merge the raw-data files and compute the metrics "
        "after all the tasks have finished."
    )
    tasks.add_argument(
        "--slurm",
        action="store_true",
        help=(
            "Take the task from SLURM: SLURM_ARRAY_TASK_ID in a job array "
            "(sbatch --array=0-N), otherwise SLURM_PROCID and SLURM_NTASKS "
            "(srun)"
        )
    )
    tasks.add_argument(
        "--task-index",
        type=int,
        metavar="I",
        help="Index of this task, from 0 (other schedulers)"
    )
    tasks.add_argument(
        "--task-count",
        type=int,
        metavar="N",
        help="Number of tasks (other schedulers)"
    )

    args = parser.parse_args()
    explicit = (args.task_index is not None, args.task_count is not None)
    if args.slurm and any(explicit):
        parser.error("--slurm cannot be combined with --task-index/--task-count")
    if any(explicit) and not all(explicit):
        parser.error("--task-index and --task-count must be given together")
    return args


def task_of_run(cmdl_args):
    """(index, count, description) of this task, or None for a single run.
    Stops with an error message if the task is not valid."""
    try:
        if cmdl_args.slurm:
            index, count, description = task_from_slurm()
        elif cmdl_args.task_index is not None:
            index, count = cmdl_args.task_index, cmdl_args.task_count
            description = "task {} of {}".format(index, count)
        else:
            return None
        check_task(index, count)
    except TaskSplitError as error:
        print("==ERROR== {}".format(error))
        sys.exit(1)
    return index, count, description


def main():
    cmdl_args = parse_args()
    task = task_of_run(cmdl_args)
    check_working_directory()
    # Per-trace jobs may share a directory: log only when --log is given.
    start_run_log(cmdl_args, default_file=None)

    check_installation(cmdl_args)

    (
        trace_list,
        trace_processes,
        trace_tasks,
        trace_threads,
        trace_task_per_node,
        trace_mode,
    ) = get_traces_from_args(cmdl_args)

    if not trace_list:
        raise RuntimeError("No valid traces available for analysis.")

    # Several tasks: this task analyzes its share of the traces. The split
    # is made after reading the metadata of all the traces, so that the
    # options matched with the trace list (--workload) see the whole list.
    # Folder names of the outputs of each trace, from the whole list, so
    # that all the tasks give the same name to a trace.
    cmdl_args.trace_folders = trace_folder_names(trace_list)
    if task is not None:
        index, count, description = task
        trace_list = select_task_traces(trace_list, index, count)
        print("\n{}: {} trace(s) to analyze{}".format(
            description, len(trace_list),
            "" if trace_list else " (more tasks than traces)"))
        for trace in trace_list:
            print("  {}".format(trace))
        if not trace_list:
            return

    result_paths = run_trace_analyses_to_files(
        trace_list,
        trace_processes,
        trace_task_per_node,
        trace_mode,
        trace_tasks,
        trace_threads,
        cmdl_args,
        cmdl_args.output_dir,
    )

    for path in result_paths:
        print("Per-trace rawdata result written to {}".format(path))


if __name__ == "__main__":
    main()