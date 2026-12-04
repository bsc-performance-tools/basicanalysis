BasicAnalysis Desktop: Architecture and Technology
==================================================

:Status: Prototype on the branch ``feature/desktop-app`` (last commit
         ``3feb793``), not merged into ``devel``
:Date: 2026-12-04
:Scope: Architecture and technology of the application. The full design
        note (``doc/design/desktop_app.rst``) also records the decisions,
        phases and risks.

BasicAnalysis Desktop is a Tauri v2 application (Rust backend, React front
end) that runs on the analyst's laptop and works on the results that
BasicAnalysis produces on the cluster.

* **Today** it shows the same views as the HTML report (performance models,
  efficiency tables, scaling plots, metric details with formulas) in
  dockable panels, and opens Paraver on a trace with the cfg behind a
  metric.
* **Goal**: lead the analyst from a performance loss to the right BSC tool
  (Paraver, Dimemas, Clustering), bring the result back, and add it to a
  POP assessment. Running those tools is why it needs a desktop framework
  with a backend, not a web page.
* **Unchanged**: the Python analysis on the cluster and the static HTML
  report. Users without the application still get a complete report.


Architecture
------------

.. figure:: images/desktop_app_architecture.*
   :width: 100%

   Architecture of the application and reason for each technology. Solid
   boxes are in the prototype; dashed boxes are planned, with the phase of
   the design note in brackets.

The two sides share one contract, the results folder:

1. **Cluster**: BasicAnalysis runs as today (Python scripts and paramedir)
   on the large traces, and writes the results folder: CSV files, the
   static HTML report, ``cfgs-report/`` and ``results.json``.
2. **Results folder**: copied to the laptop (``scp``, ``rsync``; over SSH
   from the application later). The large traces stay on the cluster;
   Paraver on the laptop uses a cut copy.
3. **Rust backend**: reads ``results.json`` and starts the BSC tools with
   argument lists, never through a shell.
4. **Tauri IPC**: the front end calls the backend only through Tauri
   commands (``invoke``); long tasks will report progress as events.
5. **Front end**: a React application in the system WebView, with the
   views of the HTML report in dockable panels. Built with Vite, it also
   runs in a plain browser without the backend.


Technology stack
----------------

The metric logic stays in Python; the application is a thin Rust backend
plus a React front end. Versions are those pinned in
``desktop/package.json`` and ``desktop/src-tauri/Cargo.toml``.

.. list-table::
   :header-rows: 1
   :widths: 20 28 52

   * - Layer
     - Technology (version)
     - Why
   * - Analysis (cluster)
     - Python 3 + paramedir, unchanged
     - Clusters have no graphical environment and users cannot install
       software there.
   * - Data contract
     - ``results.json``, versioned schema (v1)
     - One machine-readable file with everything the report shows; the
       application never needs the large traces.
   * - Desktop framework
     - Tauri 2 (API 2.12, CLI 2.12)
     - Native installer on the system WebView (deb 4.3 MB, no bundled
       browser); a Rust backend can run the BSC tools; same framework as
       MemDive at BSC.
   * - Backend
     - Rust 2021, serde / serde_json, tauri-plugin-dialog
     - What a web page cannot do: read project files, start programs;
       later SSH and an MCP server.
   * - UI
     - React 19.3
     - Each view is a component sharing the selected metric and the
       thresholds.
   * - Layout
     - dockview-react 8.9
     - Dockable panels: views side by side, tabs, layout chosen by the
       user.
   * - Plots
     - Plotly.js basic bundle 4.3
     - Zoomable; same library as the HTML report, so the plots look the
       same.
   * - Formulas
     - KaTeX 0.19
     - Renders the LaTeX of ``definitions.yaml`` offline, fonts bundled.
   * - Metric texts
     - js-yaml 4.1 on ``metrics/definitions.yaml``
     - One source for the report, the standard output and the
       application.
   * - Build
     - Vite 8.3 + @vitejs/plugin-react
     - Fast development server; the same front end also runs in a plain
       browser without the backend.

WebViews used by Tauri: WebKitGTK on Linux, WKWebView on macOS, WebView2 on
Windows. Only Linux (deb, AppImage) is built today.


Data contract: ``results.json``
-------------------------------

The results folder is the only interface between the cluster and the
laptop. Every BasicAnalysis run writes ``results.json`` next to the CSV
files (``resultsjson.py``, ``write_results_json``); an error there never
stops the run.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Top-level key
     - Content
   * - ``schema``, ``schema_version``
     - Format name and version (1). The application checks it: a newer
       application opens older results; an older one warns.
   * - ``basicanalysis``
     - Version and commit that produced the file
   * - ``run``
     - Date, command line, directory, analysis kind, options, scaling mode
   * - ``configuration_meaning``
     - What the configuration label means, e.g. Processes × GPUs per
       process
   * - ``traces``
     - One entry per trace: id (T1, T2...), name, path, mode, processes,
       threads, devices
   * - ``overview``
     - The overview tables of the report
   * - ``models``
     - Every metric of every model, per trace: key, name, parent
       (hierarchy), unit, value or Non-Avail with its reason
   * - ``raw_data``
     - The content of ``rawdata.csv``, keyed the same way
   * - ``files``
     - Relative paths of the HTML report and of ``cfgs-report/`` (the
       Paraver cfgs)

The metric texts (definition, formula, interpretation, next steps) are not
copied into the file: the front end imports ``metrics/definitions.yaml``
from the repository at build time. The file is also meant for user scripts
and a future MCP server, which today must parse CSV files whose labels
change.


Front end
---------

A React single-page application in ``desktop/src/``, laid out with
dockview: every view is a panel that can be docked side by side, stacked
as a tab, or closed.

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - File
     - Role
   * - ``App.jsx``
     - Application shell, dockview layout and shared state (a React
       context with the selected metric and the thresholds)
   * - ``Sidebar.jsx``
     - Left menu with the views of the HTML report
   * - ``views.js``
     - Outline of each view: which models, tables and plots it shows
   * - ``data.js``
     - Reads ``results.json`` and ``definitions.yaml``; builds the tables
       and the metric guidance
   * - ``backend.js``
     - The only place that calls Rust (``invoke``); detects whether it
       runs inside Tauri
   * - ``panels/``
     - ViewPanel, ModelTable, MetricPanel (details with KaTeX formulas),
       ScalingPanel and Plot (Plotly), Thresholds (slider), TracesPanel,
       PanelBoundary (error boundary per panel)

* **Browser mode**: ``npm run dev`` serves the same front end in a plain
  browser. Without the backend, ``backend.js`` reads the file itself and
  shows the Paraver command to copy instead of running it. This is used
  for development and for headless screenshot tests.
* **Adding a view**: an entry in ``views.js`` plus, if needed, a panel
  component; the data comes from the keys of ``results.json``.
* **Open points** for a front-end expert: the state shared between panels
  (a context today), saving the dockview layout with a project, WebKitGTK
  differences on Linux, and testing the views beyond screenshots.


Back end
--------

The Rust backend (``desktop/src-tauri/src/lib.rs``, about 180 lines)
exposes two Tauri commands, registered with ``generate_handler!``. The
front end reaches them only through ``invoke``; the capabilities of the
window allow only the core APIs and the open-file dialog.

.. list-table::
   :header-rows: 1
   :widths: 20 35 45

   * - Command
     - Arguments
     - What it does
   * - ``open_results``
     - ``path`` (folder or file)
     - Reads ``results.json`` and returns it as JSON
   * - ``open_paraver``
     - results folder, trace path, trace name, cfg
     - Starts ``wxparaver`` on the trace with a cfg of ``cfgs-report/``

* **Starting tools**: ``std::process::Command`` with an argument list,
  never a shell. ``wxparaver`` is found in the ``PATH`` or under
  ``PARAVER_HOME``. If the trace is not where ``results.json`` says
  (results copied from the cluster), the command returns
  ``TRACE_NOT_FOUND`` and the front end asks the user to locate it.
* **Planned**: long tasks (paramedir, Dimemas, re-running BasicAnalysis) as
  sidecars whose progress is sent to the front end as Tauri events; SSH to
  the cluster; a local MCP server for AI assistants. All metric logic stays
  in Python.
* **Security rules**: no generic "run any command"; files only inside the
  opened results folder or picked by the user; labels and notes from
  results folders are shown as text, never as HTML.


Repository layout, build and run
--------------------------------

The application lives in ``desktop/`` of the BasicAnalysis repository; the
Python core gains only the export.

::

    basicanalysis/
    |-- resultsjson.py            writes results.json (cluster side)
    |-- modelfactors.py           calls write_results_json after the plots
    |-- metrics/definitions.yaml  metric texts, also read by the app
    |-- tests/test_resultsjson.py
    `-- desktop/
        |-- src/                  React front end
        |   `-- panels/           tables, metric details, plots, thresholds
        |-- src-tauri/            Rust backend and Tauri configuration
        |-- examples/             results.json of Laplace MPI and MPI+OpenMP
        |-- html-viewer/          first plain HTML/JS viewer
        `-- package.json, vite.config.js, README.md

Development needs Rust (``rustup``), Node.js LTS and the Tauri system
libraries (on Ubuntu 22.04: ``libwebkit2gtk-4.1-dev``,
``build-essential``, ``libssl-dev``, ``libayatana-appindicator3-dev``,
``librsvg2-dev``, ``libxdo-dev``). Users of the installed application need
none of them.

::

    cd desktop
    npm install            # once
    npm run tauri dev      # application window (first build: minutes)
    npm run tauri build    # .deb and AppImage, in
                           # src-tauri/target/release/bundle/
    npm run dev            # browser mode at http://localhost:5173/


