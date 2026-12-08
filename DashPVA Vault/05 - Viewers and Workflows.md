---
tags:
  - gui
  - viewers
  - workflows
---

# Viewers and Workflows

## Launcher

`DashPVA run` opens `viewer/launcher/launcher.py`. Its registry groups available processes into configuration, live visualization, post-analysis, tools, and Bayesian sections. Entries are filtered by installed edition. The launcher tracks child processes, exposes logs, and supports update checks.

## Workflow

`DashPVA setup` opens the central profile and processor manager. Use it to choose the active configuration, edit profiles, and start/stop managed metadata and analysis consumers. See [[03 - Configuration and Profiles]].

## Area Detector Viewer

Source: `src/dashpva/viewer/area_det/`

Primary live 2D detector interface. It connects directly to an NTNDArray channel and provides:

- image display and levels,
- detector/statistics status,
- configurable ROIs and ROI plotting,
- masks and painting tools,
- waterfall history,
- beam-profile fitting,
- scan/alignment/bin caches and HDF5 saving,
- optional HKL/RSM integration,
- launch points into downstream analysis.

Panel-specific behavior belongs to docks such as `stats_dock.py`, `roi_dock.py`, `mask_dock.py`, `waterfall_dock.py`, and `beam_fit_dock.py`.

## Workbench

Source: `src/dashpva/viewer/workbench/`

Offline analysis environment for HDF5 and image files. It includes:

- lazy file/dataset browsing,
- asynchronous dataset loading,
- session restoration,
- 1D, 2D, and 3D workspaces,
- playback and levels,
- ROI management, statistics, math, and per-ROI plots,
- 3D slices and HKL-aware visualization,
- volume metadata and structure inspection.

The window exposes guarded forwards such as `image_view`, `current_2d_data`, and `get_current_frame_data()` while `Workspace2D` owns the actual 2D viewer. This is the reference pattern for keeping windows as coordinators.

## HKL 3D Viewer

Source: `src/dashpva/viewer/hkl3d/`

Displays reciprocal-space points/volumes from live analysis output. Its configuration depends on effective HKL mappings and detector geometry. Live rolling previews are sampled visualizations and should not be treated as quantitative scan output.

## RSM Volume Builder

Source: `src/dashpva/viewer/rsmgrid/`

Merges one or more scans into a regular reciprocal-space volume. It manages geometry/axis choices, grid shape and bounds, preview, validation, session data, and output transport. The grid preview gives visual feedback on requested shape and thinning.

## pyFAI 1D Reduction

Source: `src/dashpva/viewer/pyFAI_analysis.py`

Consumes live images, applies detector calibration/masks, performs azimuthal integration, shows 1D and waterfall output, saves results, and can publish a reduced stream for the phase fitter.

## XRD Phase Fitter

Source: `src/dashpva/viewer/phase_fitter.py`

Fits crystalline phases against 1D diffraction patterns. It can operate on files or a live pyFAI output channel. The heavy `ssrl-xrd-tools` dependency is part of standalone/full installs, not the lean area-detector tier.

## Bayesian Scan

Source: `src/dashpva/viewer/bayesian/`

Adaptive multidimensional scanning built around blop/Ax/BoTorch. It maps configured motors/objectives into signal adapters, gathers measurements, updates the model, proposes new points, visualizes slices/surfaces, and can move to selected or best-known coordinates. Setups and UI state are persisted separately from the core profile configuration.

## Scan Monitor

Source: `src/dashpva/viewer/scan_view.py`

Tracks scan progress, plots current values, manages start/stop controls, and triggers HDF5 saving when configured. It currently derives directly from `QMainWindow` rather than the standard `BaseWindow` pattern, so treat source behavior as authoritative when extending it.

## HDF5 Viewer and tools

- `hdf_viewer/interactive.py` — focused HDF5 browsing and image display.
- `viewer/tools/file_convert.py` — conversion into the standard HDF5 structure.
- `viewer/tools/metadata_converter_gui.py` — metadata conversion UI.

## Built-in documentation

`BaseWindow` provides a Documentation menu action. It discovers `doc/index.html` first or `doc/README.md` beside the viewer module. Existing viewer docs live under area-detector, HKL 3D, RSM grid, and Workbench directories.

See [[07 - Developer Guide]] before adding a window or dock.
