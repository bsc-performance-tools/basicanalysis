# BasicAnalysis Design Documents (Work in Progress)

This directory contains the design documents of BasicAnalysis features that
are being defined or validated. They are **not** part of the User Guide: the
Sphinx sources are in `doc/source/`, so these documents are not included in
the HTML or PDF documentation.

Each document records the proposed metrics and definitions, the open
questions, and the validation performed with real traces. Formulas and
thresholds in these documents may change and must not be taken as the
behaviour of the released tool.

## Life cycle

1. **Design**: the document is created here and discussed.
2. **Implementation**: the feature is developed on its own branch, and the
   document is updated with the decisions and validation results.
3. **Validated**: the definitions that are implemented and validated are
   moved to the User Guide (mainly `06_metrics.rst`, and `09_limitations.rst`
   for the assumptions), and the release notes are updated. The design
   document is then removed or marked as implemented, with a reference to
   the User Guide section.

## Documents

| Document | Status | Branch |
|----------|--------|--------|
| [I/O Performance Model and Diagnostic Metrics](io_performance_model.rst) | Implementation in progress (factors, time diagnostics, request sizes, and files done) | `feature/io-metrics` |
| [GPU Metrics: States, Events, and the `.row` File](gpu_states_events_row.rst) | Decision recorded; future work proposed (Paraver views, fallback without `.row`) | — |
| [BasicAnalysis Desktop Application (Tauri)](desktop_app.rst) | Design, for review by the team | `feature/desktop-app` |
| [BasicAnalysis Desktop: Architecture and Technology](desktop_app_architecture_overview.rst) | Overview of the architecture and technology of the prototype, without the decisions (for colleagues) | `feature/desktop-app` |
