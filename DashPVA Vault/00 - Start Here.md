---
aliases:
  - DashPVA Vault
tags:
  - dashpva
  - index
---

# DashPVA

DashPVA is a Python 3.11–3.12 desktop platform for streaming, analyzing, and visualizing synchrotron X-ray data. It combines PyQt interfaces, EPICS/PVA data transport, pvapy high-performance consumers, HDF5/NeXus persistence, reciprocal-space calculations, and offline analysis tools.

## Read this vault

1. [[01 - System Overview]] — architectural orientation and major runtime paths.
2. [[02 - Installation and Commands]] — editions, setup, launch commands, and simulators.
3. [[03 - Configuration and Profiles]] — DB-first configuration and runtime resolution.
4. [[04 - Data Pipelines]] — interactive and managed frame-processing flows.
5. [[05 - Viewers and Workflows]] — what each application window does.
6. [[06 - Data Storage and HDF5]] — acquisition caches, metadata, and NeXus output.
7. [[07 - Developer Guide]] — extension rules, tests, styling, persistence, and viewer docs format.
8. [[08 - Repository Map]] — directory-level source index.
9. [[09 - Operations and Troubleshooting]] — practical startup and diagnosis.

## Active work

- [[10 - Issue 86 Widget State Persistence]] — steps, status, and log for #86.
- [[11 - MCP Server]] — MCP tools that wrap existing DashPVA methods; log and tests.
- [[11 - PR 195 Associator tolist Removal Testing]] — how the #195 `.tolist()` speed fix was tested (bench, profile, round-trip, results).

## Fast paths

```bash
bash install.sh --full
DashPVA run
```

For a local detector demonstration, use two terminals:

```bash
DashPVA sim
DashPVA detector --pv pvapy:image
```

For offline analysis:

```bash
DashPVA workbench
```

## Architectural invariants

- `src/dashpva/settings.py` is the runtime configuration boundary.
- Database profiles are primary; TOML remains a supported secondary source.
- Standalone windows inherit `BaseWindow`; dock panels inherit `BaseDock`.
- A window coordinates; workspaces own viewers; docks own panel-specific logic.
- Cosmetic widget styles belong in `src/dashpva/gui/theme.qss`.
- All actual h5py write logic belongs in `src/dashpva/utils/hdf5_writer.py`.
- GUI frame delivery is intentionally latest-frame/coalesced, not a lossless acquisition queue.

## Primary source entry points

- Project overview: `README.md`
- Package metadata: `pyproject.toml`
- CLI: `src/dashpva/cli.py`
- Runtime settings: `src/dashpva/settings.py`
- Launcher: `src/dashpva/viewer/launcher/launcher.py`
- Workflow manager: `src/dashpva/workflow/workflow.py`
- Contributor rules: `AGENTS.md`

> [!note]
> These notes describe the repository as reviewed on 2026-11-16. Source code remains authoritative.
