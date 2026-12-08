---
tags:
  - dashpva
  - branches
  - release
updated: 2026-12-08
---

# dev-osayi vs main

Snapshot: `origin/main` @ `c530acc` vs `origin/dev-osayi` @ `26a5cc4` (fetched 2026-12-08).

- dev-osayi is **ahead** by 71 commits (57 excluding merges): 94 files, +14,987 / −1,639. About 2,300 of the added lines are the vault notes and `HANDOFF.md`.
- dev-osayi is **not missing anything from main.** The 6 main-only commits are PR merge commits plus `eb9152d`, which is the same change as `f2483f6` on dev-osayi. The content of #195 and #197 is already on dev-osayi.
- The two branches have several merge bases because of earlier `Merge origin/main into dev-osayi` commits. Squash-merge or rebase when promoting so the duplicate commits don't come along ([[project_dev_osayi_squash_to_main]]).

Compare yourself:
```bash
git fetch origin
git log --oneline origin/main..origin/dev-osayi
git diff --stat origin/main...origin/dev-osayi
```

---

## What dev-osayi adds over main

### MCP server + remote control (new)
- `2fd0a9a` add: MCP tools to list, inspect and control running viewers and the workbench
- `dd8f249` add: workbench remote commands for files, datasets, 1D, 2D, 3D, ROIs, tabs and docks (`viewer/workbench/remote_commands.py`)
- `357388d` add: user-only remote-control socket so the MCP server can drive open viewers (`viewer/core/remote_control.py`)
- `40df319` add: DashPVA MCP server with profile, config, HDF5, peak-fit and viewer-launch tools (`src/dashpva/mcp/server.py`)
- `1c504a1` add: MCP server tool tests
- `a9b27a7` add: remote commands for the phase fitter, RSM grid builder, HDF5 viewer and Bayesian viewers
- `8c93972` add: remote commands for the area detector, HKL 3D, scan monitor and pyFAI viewers
- `61989e8` change: log why a remote-control socket fails and keep test sockets in a short temp dir
- `840a151` fix: skip MCP and workbench remote tests when their optional extras are missing
- Also pushed on its own as `add/mcp-workbench` (same tip `a9b27a7`) for a standalone PR
- See [[11 - MCP Server]]

### Window/session persistence (#85 parts 2–3)
- `3471497` add: session restore in BaseWindow. Files and folders that were open when the window closed are reopened on launch, behind a cancellable progress dialog
- `fc00a64` change: sessions restore asynchronously, with progress in the status bar
- `90ff6d6` fix: workbench sessions restore with lazy file structures
- `3ec28c2` Refactor: named-input persistence moved from UiStateMixin into BaseWindow
- `dd13718` / `0ed6617` / `a1b9994` / `a1dfbb6`: UiStateMixin was added, tested, mixed into the scan monitor, then removed again (superseded by BaseWindow)
- `0aeb635` change: AGENTS.md persistence section now describes BaseWindow-owned geometry/dock state

### Workbench
- `91768ea` fix: workbench colormaps are applied through the image view
- `4bfb5cd` add: frame motor positions shown in the Workbench (2D info dock)
- `7021ccd` / `41223c2` add: save a workbench ROI to multiple files or a whole folder
- `ab8051b` / `fd14f1e` add: tracked ROI batches + batch membership management
- `f1ae7d1` add: ROI saves write per-frame ComX/ComY to `/entry/data/rois/info`
- `5c17b6e` fix: duplicate workbench ROIs are preserved
- `38b9d88` fix: ROI geometry fields are independent of each other
- `f2483f6` fix: saved ROIs stay linked to their source dataset (same as main's `eb9152d`, #191)

### HKL 3D viewer / live grid
- `0b31075` change: HKL viewer has a single connect toggle, a compact connection row, a scrollable dock column, remembered layout, and a working reset camera
- `1f32f68` change: live grid is start/pause/resume with "new grid…" and "save volume…". Bounds follow the consumer's observed HKL range until start; manual bounds sit under grid settings
- `702a787` change: live grid reuses angle→q under motor readback jitter and treats energy as per-frame geometry, so energy scans no longer stop the grid
- `6c8de9b` change: grid consumer attaches a per-frame RSM, so per-frame and realtime views work beside the live grid
- New `viewer/hkl3d/live_grid_volume.py`

### Workflow / consumers
- `d3abd88` / `a8fabe0` add: workflow shows queue/cache memory estimates and asks before starting consumers with high-memory buffers
- `fde91d4` add: each consumer's output and exit code go to rotating logs next to `general.log`
- `b37978c` change: consumer logs go through LogMixin (`set_log_manager` / `get_logger` take a `log_file`)

### DashAnalysis / notebooks
- `211edc7` add: `load_data` returns raw frames and a tab-completable NeXus entry tree; `load_3d` computes HKL points
- `e6e13e6` change: the quickstart splits loading into `data_raw` / `data`
- `c0a26f6` change: simpler DashAnalysis loading and slice navigation
- `1dc434f` add: raw ROI and capacitance analysis; `fa1095b` documents it in the quickstart
- `5b43e01` change: `plot_raw_roi` becomes `remove_background` (per-frame background mean removed, flexible peak/background ROI inputs, frame_range, x/y_range)
- `847d27d` fix: 2D slices lay pixels along the labelled axes (HL/KL were transposed with a flipped sign)
- `9ff0ec5` add: 3D slice toolbar (step, tilt, reset)
- `2baebac` / `d6fcf7d` add: quickstart slice explorer, point-cloud camera/zoom notes, 3D slice → 2D cell
- `5ae7a16` add: `notebooks` extra (pyvista, trame, ipykernel, ipympl, ipywidgets), pulled in by standalone

### Scripts / docs
- `5ff0209` add: `scripts/transpose_h5.py` transposes `entry/data/data` across files or folders
- `8d45728` add: AGENTS.md ask-first install prompt, testing section, box-layout alignment rule
- `75d19a2` remove: `feat:` prefix and `ca_monitor_registry.py` from AGENTS.md (prefix unused, file deleted)

### Handoff docs
- `c1f4f2e` add: `HANDOFF.md`, an index of every archived branch with status, restore steps and known gotchas
- `795c1f4` / `41b1a40` add: this vault and the final work update presentation ([[13 - Work Update Presentation]])
- `876ff90` / `7bc08cc` / `63d3358` / `26a5cc4` change: docs point at the archive folders and the standalone MCP branch

### Before promoting to main
- [ ] `pyproject.toml` / `uv.lock` changed (notebooks extra): run `uv lock` again and bump the version from the last release
- [ ] `.codex/WORKBENCH_ROI_PR_SPLIT.md` is in the diff. Decide whether it belongs on main
- [ ] Commit `1dc434f` uses the `feat:` prefix (against the convention). Reword it if squashing
- [ ] Decide whether the vault notes and `HANDOFF.md` belong on main or stay on dev-osayi only

---

## Work not on dev-osayi

Everything else is kept as local branches only (not on `origin`), in three folders. Five ready branches were merged into dev-osayi on 2026-12-08. See `HANDOFF.md` at the repo root for the per-branch table.

| Folder | Branches | Meaning |
|---|---|---|
| `archive/osayi/ready/` (local only) | 15 | Done; 5 merged into dev-osayi, 10 conflict and need a manual rebase |
| `archive/osayi/unfinished/` (local only) | 24 | WIP and experimental work (incl. bounded metadata processor, workflow builder, PyQt6/PySide6 ports) |
| `archive/osayi/superseded/` (local only) | 14 | Older work that was redone on dev-osayi; not on `origin` |

---

## My 5 most recent PRs merged into main

| PR | Merged | Branch | Title |
|----|--------|--------|-------|
| [#195](https://github.com/AdvancedPhotonSource/DashPVA/pull/195) | 2026-12-01 | `fix/associator-tolist-removal` | fix: associators pass compressed frames as numpy arrays instead of lists ([[11 - PR 195 Associator tolist Removal Testing]]) |
| [#197](https://github.com/AdvancedPhotonSource/DashPVA/pull/197) | 2026-12-01 | `remove/load-dataset-btn` | Remove Load Dataset button from the workbench Data Structure dock |
| [#191](https://github.com/AdvancedPhotonSource/DashPVA/pull/191) | 2026-12-01 | `fix/workbench-saved-roi-reappears` | fix: restore saved Workbench ROIs |
| [#198](https://github.com/AdvancedPhotonSource/DashPVA/pull/198) | 2026-11-16 | `remove/launcher-2d-scan-viz` | remove: 2D Scan Visualization button from the launcher |
| [#172](https://github.com/AdvancedPhotonSource/DashPVA/pull/172) | 2026-10-06 | `add/85-p1-window-layout-persistence` | add: machine-local window layout persistence (#85, part 1) |

All five are already on dev-osayi.
