"""Folders of the BasicAnalysis outputs.

The working folder keeps only the reports and the log; the other outputs go
to one subfolder per kind:

    data-csv/                   CSV tables and traces_metadata.txt
    plots-images/               Matplotlib plots (.png, .pdf)
    gnuplot-files/              Gnuplot scripts (.gp); they read ../data-csv/
    paraver-cfgs/               Paraver cfgs to open the traces
    scratch_out_basicanalysis/  intermediate files of each trace
"""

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
