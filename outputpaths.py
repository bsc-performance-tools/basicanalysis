"""Folders of the BasicAnalysis outputs.

The working folder keeps only the reports and the log; the other outputs go
to one subfolder per kind:

    data-csv/                   CSV tables and traces_metadata.txt
    plots-images/               Matplotlib plots (.png, .pdf)
    gnuplot-files/              Gnuplot scripts (.gp); they read ../data-csv/
    paraver-cfgs/               Paraver cfgs to open the traces
    scratch_out_basicanalysis/  intermediate files of each trace
"""

import hashlib
import os
import re
import shutil

DATA_DIR = "data-csv"
PLOTS_DIR = "plots-images"
GNUPLOT_DIR = "gnuplot-files"
PARAVER_DIR = "paraver-cfgs"
SCRATCH_DIR = "scratch_out_basicanalysis"


def output_path(folder, name, base_dir=None):
    """Path of the output file name in folder of base_dir (default: the
    working folder). Creates the folder."""
    directory = os.path.join(base_dir or os.getcwd(), folder)
    os.makedirs(directory, exist_ok=True)
    return os.path.join(directory, name)


def data_path(name, base_dir=None):
    """Path of a CSV table (or traces_metadata.txt)."""
    return output_path(DATA_DIR, name, base_dir)


def plot_path(name, base_dir=None):
    """Path of a Matplotlib plot."""
    return output_path(PLOTS_DIR, name, base_dir)


def gnuplot_path(name, base_dir=None):
    """Path of a Gnuplot script."""
    return output_path(GNUPLOT_DIR, name, base_dir)


def gnuplot_dir(base_dir=None):
    """gnuplot-files/: the folder to run the Gnuplot scripts from."""
    return os.path.dirname(gnuplot_path("x", base_dir))


def remove_gnuplot_file(name, base_dir=None):
    """Remove a Gnuplot script that is not needed (single trace), and
    gnuplot-files/ when it is left empty."""
    path = gnuplot_path(name, base_dir)
    if os.path.exists(path):
        os.remove(path)
    try:
        os.rmdir(os.path.dirname(path))
    except OSError:
        pass


_GNUPLOT_CSV = re.compile(r"'(?:\./)?([^'/]+\.csv)'")
_GNUPLOT_OUTPUT = re.compile(r'set output "(?:\./)?([^"/]+)"')


def gnuplot_relative(lines):
    """Point the CSV files and the output image of Gnuplot script lines to
    the output folders, for a script run inside gnuplot-files/."""
    data = "'../{}/\\1'".format(DATA_DIR)
    image = 'set output "../{}/\\1"'.format(PLOTS_DIR)
    return [_GNUPLOT_OUTPUT.sub(image, _GNUPLOT_CSV.sub(data, line))
            for line in lines]


# Files of the ideal Dimemas simulation: the .dim trace and the simulated
# Paraver trace. They are as large as the trace; --scratch stats removes them.
SIMULATION_SUFFIXES = (".dim", ".sim.prv", ".sim.pcf", ".sim.row")


def clean_scratch(trace_dir, mode):
    """Apply --scratch to the scratch folder of one trace.

    all: keep everything. stats: remove the simulation files and keep the
    Dimemas cfgs and the paramedir tables. none: remove the folder of the
    trace, and scratch_out_basicanalysis when it is left empty.
    """
    if mode == "all" or not os.path.isdir(trace_dir):
        return
    if mode == "none":
        shutil.rmtree(trace_dir, ignore_errors=True)
        try:
            os.rmdir(os.path.dirname(trace_dir))
        except OSError:
            pass  # Other traces still use it.
        return
    for name in os.listdir(trace_dir):
        if name.endswith(SIMULATION_SUFFIXES):
            os.remove(os.path.join(trace_dir, name))


def _trace_base(trace):
    """Name of a trace without the folder and the .prv/.prv.gz extension."""
    base = os.path.basename(trace)
    for extension in (".prv.gz", ".prv"):
        if base.endswith(extension):
            return base[:-len(extension)]
    return base


def trace_folder_names(traces):
    """{trace: folder name} for the outputs of each trace.

    The folder name is the name of the trace. When traces in different
    folders have the same name, a short code of the full path of the trace is
    added (app-3f2a1c), so that their files do not mix. The name depends
    only on the paths, not on the order of the traces, so that every task of
    a batch job gives the same name to a trace.
    """
    paths = {}
    for trace in traces:
        paths.setdefault(_trace_base(trace), set()).add(
            os.path.realpath(trace))
    names = {}
    for trace in traces:
        base = _trace_base(trace)
        if len(paths[base]) > 1:
            code = hashlib.sha1(
                os.path.realpath(trace).encode("utf-8")).hexdigest()[:6]
            base = "{}-{}".format(base, code)
        names[trace] = base
    return names


def trace_folder(trace, cmdl_args=None):
    """Folder name of one trace, from the names of all the traces of the run
    (cmdl_args.trace_folders) when they are known."""
    names = getattr(cmdl_args, "trace_folders", None) or {}
    return names.get(trace) or trace_folder_names([trace])[trace]


def trace_cfg_dir(trace, cmdl_args=None, base_dir=None):
    """paraver-cfgs/<trace>/: the Paraver cfgs written for one trace."""
    directory = os.path.join(base_dir or os.getcwd(), PARAVER_DIR,
                             trace_folder(trace, cmdl_args))
    os.makedirs(directory, exist_ok=True)
    return directory


def remove_empty_dir(directory):
    """Remove directory if nothing was written to it."""
    try:
        os.rmdir(directory)
    except OSError:
        pass


def inside(path, folder):
    """True when path is inside folder (after resolving links)."""
    path = os.path.realpath(path)
    folder = os.path.realpath(folder)
    return os.path.commonpath([path, folder]) == folder and path != folder


def remove_scratch_file(path, scratch_dir):
    """Remove a file written by BasicAnalysis in scratch_dir. Files outside
    scratch_dir (for example a trace) are never removed."""
    if not inside(path, scratch_dir):
        print("==WARNING== Not removed (outside {}): {}".format(
            scratch_dir, path))
        return False
    try:
        os.remove(path)
    except OSError:
        return False
    return True
