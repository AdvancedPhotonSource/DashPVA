---
tags:
  - architecture
  - dashpva
---

# System Overview

## What the system does

DashPVA serves two related use cases:

1. **Live beamline operation** — consume detector frames and EPICS metadata, display previews, compute analysis products, and write scan data.
2. **Post-experiment analysis** — inspect HDF5/images, build reciprocal-space volumes, fit diffraction phases, and explore 1D/2D/3D datasets.

The executable entry point is `DashPVA = dashpva.cli:cli` in `pyproject.toml`. Most CLI commands launch a GUI or processor as a separate Python subprocess, keeping tools independently restartable.

## Major layers

```mermaid
flowchart TB
    CLI[Click CLI / Launcher] --> Views[PyQt Viewers]
    CLI --> Workflow[PVA Workflow]
    Workflow --> Consumers[pvapy HPC Consumers]
    Sources[Area Detector + EPICS PVs] --> Consumers
    Sources --> Views
    Consumers --> Channels[PVA Output Channels]
    Channels --> Views
    Views --> Utils[Shared Analysis Utilities]
    Views --> HDF5[HDF5 Writer]
    Profiles[(SQLite Profiles)] --> Settings[settings.py]
    TOML[TOML Config] --> Settings
    Settings --> Views
    Settings --> Workflow
    Settings --> Consumers
```

### Presentation

- `src/dashpva/viewer/` contains application windows and their components.
- `src/dashpva/gui/` contains Qt Designer `.ui` files and the shared QSS theme.
- `BaseWindow` supplies common menus, logging, status UI, state persistence, documentation, and session restoration.
- `BaseDock` standardizes dock placement, namespaced object names, and Windows-menu registration.

### Runtime processing

- `src/dashpva/consumers/` contains pvapy processors, metadata associators, analysis consumers, and simulation IOCs.
- `BaseHpcProcessor` centralizes image codec handling, compression/decompression, counters, logging, and pvapy lifecycle hooks.
- `BaseMetaAssociator` samples metadata channels and attaches timestamp-compatible values as NDAttributes.
- `BaseAnalysisProcessor` adds image, ROI, and NDAttribute parsing for analysis consumers.

### Shared domain logic

- `src/dashpva/utils/` holds HDF5, PVA reading, frame delivery, RSM geometry/gridding, masks, metadata conversion, statistics, fitting, and volume I/O.
- Utilities should remain usable without embedding viewer-specific presentation behavior.

### Configuration and persistence

- `src/dashpva/settings.py` exposes the effective runtime configuration.
- `src/dashpva/database/` persists profiles and application defaults in SQLite.
- `QSettings` stores machine-local window geometry, dock layouts, and named widget inputs.
- HDF5 output follows the NeXus structure declared by `settings.HDF5_STRUCTURE`.

## Two pipeline models

### Interactive

```mermaid
flowchart LR
    AD[Area Detector Viewer] -->|PVA channel| PyFAI[pyFAI 1D Reduction]
    PyFAI -->|published 1D pattern| Phase[XRD Phase Fitter]
```

Each tool is an independent process. The operator chooses calibration, masks, thresholds, or phases. Use this model when human choices are part of the analysis.

### Managed high-throughput

```mermaid
flowchart LR
    Detector --> Assoc[Metadata Associator]
    Assoc --> Collector
    Collector --> Analysis[RSM / Analysis Consumer]
    Analysis --> Viewer[HKL 3D or other client]
```

The Workflow UI selects profiles and orchestrates pvapy consumers. Use this path when every frame must pass through an automated chain.

## Important ownership rule

Top-level windows are thin coordinators:

- A **workspace** owns its image/plot viewer, controls, levels, hover behavior, and playback.
- A **dock** owns the computation and presentation for its panel.
- Shared state belongs to the window and is exposed through narrow properties or forwarding methods.
- Components access shared state through `self.main_window`, not by reaching into sibling component internals.

This rule is most visible in the Workbench, but applies to every viewer.

## Related notes

- [[03 - Configuration and Profiles]]
- [[04 - Data Pipelines]]
- [[05 - Viewers and Workflows]]
- [[07 - Developer Guide]]
