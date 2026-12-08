# DashPVA handoff

Notes for the next maintainer. Everything here comes from git history as of 2026-12-08.

## Branch flow

`main` <- `dev` <- `dev-osayi`. `dev-osayi` is the integration branch: finished work lands there first, then is promoted to `main`.

`dev-osayi` is **64 commits ahead of `main`** (50 excluding merge commits, 78 files, +12.7k / -1.6k lines). Main themes:

- Remote-control socket and MCP server so an AI assistant can drive every viewer and the Workbench (area detector, HKL 3D, scan monitor, pyFAI, phase fitter, RSM grid builder, HDF5 viewer, Bayesian). Also pushed on its own as `add/mcp-workbench` (same tip, `a9b27a7`) for a standalone PR.
- BaseWindow-owned persistence: geometry, docks, named inputs and session restore (#85 parts 1 to 4)
- Workbench ROI tools: save to many files, ROI batches, per-frame center of mass, motor positions
- Live HKL 3D grid (start/pause/resume), viewer layout and connect toggle
- Workflow memory estimates and rotating consumer logs
- DashAnalysis notebook work: raw loader, `remove_background`, 3D slice explorer
- AGENTS.md refresh (install prompt, testing, persistence rules)

Promote with a squash-merge or rebase: earlier `Merge origin/main into dev-osayi` commits left several merge bases, so a plain merge replays duplicates. `git log --oneline origin/main..origin/dev-osayi` lists everything.

## Archived work

Every local branch with commits not on `dev-osayi`, and every dirty worktree, was saved as a **local branch on the original developer's machine only; none of these are on `origin`**. Unfinished work (the WIP and Experimental groups below) is under `archive/osayi/unfinished/<original-branch-name>`, Near-ready work under `archive/osayi/ready/<original-branch-name>`, and Likely superseded work under `archive/osayi/superseded/<original-branch-name>`. Dirty worktrees were committed first as `wip: uncommitted changes preserved before handoff`; those commits are counted as "+ WIP" and the date for such branches is the last real commit (for WIP-only branches it is the preservation date, 2026-12-08).

Extra refs:

- `archive/osayi/unfinished/fix-ioc-param`: was a detached worktree (`.trees/fix-ioc-param`)
- `archive/osayi/unfinished/main-checkout-untracked`: untracked files from the main checkout (`tests/unit/test_file_browser_persistence.py`, `notebooks/EPICS_Basics.ipynb`, `pv_configs/pvapy simulation.toml`, `pv_configs/s6lambda1.toml`)
- `archive/osayi/unfinished/add/bounded-metadata-processor` also holds the offline benchmark in `benchmarks/assoc_bench/`

Counts: Near-ready 15 (6 of them now merged into dev-osayi), WIP 20, Experimental 4, Likely superseded 14 (53 local refs).

Unmerged commits are counted against `origin/dev-osayi` (`git cherry`, WIP commit separate).


### Near-ready

Small and recent. On 2026-12-08 each was cherry-picked onto dev-osayi: 5 applied cleanly and passed the full test suite, and `fix/intel-mac-torch` was merged by hand (marked **Merged**); the other 9 conflict with later dev-osayi work and need a manual rebase.

| Ref | What it does | Last commit | Unmerged | Worktree |
|---|---|---|---|---|
| `archive/osayi/ready/add/85-p2-ui-state-mixin-ad` | **Merged into dev-osayi 2026-12-08.** Area detector saves all dock inputs through BaseWindow persistence, plus a note that inputs need an object name. Small, recent follow-up to the persistence work already on dev-osayi. | 2026-12-01 | 4 | `trees/ui-state` |
| `archive/osayi/ready/add/area-det-docs` | In-app documentation pages: area detector plus new pages for bayesian, phase fitter, pyFAI, scan view, ViT, HKL 3D and RSM grid viewers. | 2026-11-03 | 2 + WIP | `trees/ad-doc` |
| `archive/osayi/ready/fix/workbench-histogram-ticks` | Workbench histogram gradient matches the selected colormap. Check against the colormap fix already on dev-osayi before applying. | 2026-10-30 | 1 | - |
| `archive/osayi/ready/fix/notebook-quickstart` | Newer DashAnalysis quickstart work: load_data file_range, remove_background peak/background ROIs, plot_capacitance for bluesky master files. Earlier parts are already on dev-osayi. | 2026-10-21 | 4 | - |
| `archive/osayi/ready/fix/area-det-close-while-live` | Cleans up PV poller threads and camonitors when the area detector closes during a live stream, so nothing outlives the window. | 2026-10-09 | 5 | - |
| `archive/osayi/ready/fix/hkl-calculation-throttle` | Throttles live HKL updates to 500 ms and de-duplicates repeated HKL error logs; restores explicit HKL.SPEC energy/UB channels. | 2026-10-09 | 3 | - |
| `archive/osayi/ready/change/retire-3d-slice-window` | Removes the old 3D slice window, its button, controls dialog and .ui files (a post-analysis loader outside the live pipeline). | 2026-09-16 | 1 | - |
| `archive/osayi/ready/ci/version-bump` | **Merged into dev-osayi 2026-12-08.** Workflow that patch-bumps pyproject.toml on each merge to main (skips merges that already bumped). | 2026-09-16 | 1 | - |
| `archive/osayi/ready/change/remove-dead-code` | **Merged into dev-osayi 2026-12-08.** Removes the unreferenced hkl_slice_2d_view and the duplicate "2D Scan Visualization" launcher entry. | 2026-09-14 | 2 | - |
| `archive/osayi/ready/fix/mouse-move-throttle` | Throttles mouse readouts in the area detector, ViT viewer and workbench 3D drags; moves the HKL toggle to an "Enable HKL" checkbox. | 2026-09-14 | 3 | - |
| `archive/osayi/ready/fix/intel-mac-torch` | **Merged into dev-osayi 2026-12-08** (torch pins only; its 1.0.7 version bump was dropped since dev-osayi is at 1.1.0). Pins torch on Intel macOS (upstream dropped wheels) and sets a floor elsewhere. | 2026-08-28 | 1 | - |
| `archive/osayi/ready/ci/ruff-check` | GitHub Action that runs ruff on every PR, plus the cleanup that gives it a green baseline. | 2026-07-29 | 2 | `.trees/ci-ruff` |
| `archive/osayi/ready/fix/mask-dock-consolidation` | Moves area-detector mask handlers and wiring from the viewer into docks/mask_dock.py (follows the dock-owns-its-logic rule). | 2026-07-23 | 1 | - |
| `archive/osayi/ready/issue/84` | **Merged into dev-osayi 2026-12-08.** Colors the PV input box by connection status. | 2026-07-21 | 1 | `.trees/issue-84` |
| `archive/osayi/ready/fix/rsm-receiver-queue` | **Merged into dev-osayi 2026-12-08.** Gives the RSM analysis consumer a receiver queue so slow processing does not drop frames (single commit). | 2026-07-15 | 1 | - |

### WIP

Unfinished, large or stacked work. Several branches share the same base commits (the issue/118 chain), so expect the same commits to show up in more than one ref.

| Ref | What it does | Last commit | Unmerged | Worktree |
|---|---|---|---|---|
| `archive/osayi/unfinished/add/bounded-metadata-processor` | Metadata processor that averages motor readings over each frame exposure instead of taking the latest one; includes the offline benchmark in benchmarks/assoc_bench/. | 2026-12-08 | 0 + WIP | `trees/bounded-metadata-processor` |
| `archive/osayi/unfinished/change/workbench-lazy-tree` | Workbench file tree loads HDF5 structure lazily, with a unit test. dev-osayi already has lazy structures for session restore; this extends the tree itself. | 2026-12-08 | 0 + WIP | `.trees/workbench-lazy-tree` |
| `archive/osayi/unfinished/issue/71` | Workflow/viewer config cleanup: simplifies workflow.py and settings.py config handling and removes a settings test. Uncommitted work only; review before reuse. | 2026-12-08 | 0 + WIP | `.trees/issue-71` |
| `archive/osayi/unfinished/change/workflow-modular-ui` | Workflow window redesign: Workflow Builder page with four pipeline blocks, split into config/runtime/dialog/UI modules. Early draft. | 2026-11-16 | 1 | `.trees/workflow-modular-ui` |
| `archive/osayi/unfinished/fix/area-det-close-crash` | Tears down the area detector live view on close and adds is_closing to BaseWindow; stacked on the issue/118 chain (see also area-det-close-while-live). | 2026-09-18 | 13 | `.trees/area-det-close` |
| `archive/osayi/unfinished/issue/96` | Workbench annotation dock: annotation overlays, frame ranges, ROI list and range picker. | 2026-09-18 | 6 | - |
| `archive/osayi/unfinished/issue/96-2d-info-readout` | Workbench 2D hover readout helper, intensity-peak navigation, Load Dataset button removal. Layout persistence part overlaps BaseWindow work already on dev-osayi. | 2026-09-18 | 6 | - |
| `archive/osayi/unfinished/feat/slice-extract` | Same slice-extraction family as slice-extract plus a camera-view overlay on the Workbench 3D view. | 2026-09-16 | 8 | - |
| `archive/osayi/unfinished/slice-extract` | 3D slice extraction and 3D folder playback (prefetch buffer, movie list), camera presets; superset of the issue/118 slice work. | 2026-09-16 | 10 | `.trees/slice-extract` |
| `archive/osayi/unfinished/pr-138-review` | Review branch for PR 138: unbinned detector calibration, unit normalization and tilt, config-tree fixes. | 2026-08-14 | 7 | - |
| `archive/osayi/unfinished/issue/99` | Moves HPC processor base classes to consumers/core and adds BaseAnalysisProcessor; WIP touches workflow memory/UI settings. | 2026-08-12 | 4 + WIP | `.trees/issue-99` |
| `archive/osayi/unfinished/issue/132` | Builds HKL sample/detector circles dynamically from HKL.AXES by role and migrates TOML/DB defaults off fixed circle keys. Related to the arm-detector TODO below; check what dev-osayi settings.py already does. | 2026-08-11 | 7 | - |
| `archive/osayi/unfinished/fix-ioc-param` | RSM IOC parameter rework: new ioc_rsm_store.py, ioc_rsm_parameter.py changes, CLI hook and profile seed updates. Was a detached worktree (.trees/fix-ioc-param). | 2026-08-11 | 3 + WIP | `.trees/fix-ioc-param` |
| `archive/osayi/unfinished/add/slice-save-export` | Slice extraction family plus saving and reloading slice orientation metadata. | 2026-07-21 | 12 | `.trees/slice-save-export` |
| `archive/osayi/unfinished/fix/axis-digits-scan-trigger` | Axis digit settings in HKL viewers; stacked on the issue/118 chain. | 2026-07-15 | 11 + WIP | `.trees/axis-digits` |
| `archive/osayi/unfinished/issue/118` | Base of the 3D-slice/area-detector chain: live 3D slice extraction + Slice 2D dock, slice_raster, software ROIs and line cuts, mask drawing tools, PVA frame throttle, receiver queue. | 2026-07-15 | 11 | `.trees/issue-118` |
| `archive/osayi/unfinished/worktree-hkl3d-input-qsettings` | HKL 3D input persistence via QSettings; stacked on the issue/118 chain. | 2026-07-15 | 11 + WIP | `.claude/worktrees/hkl3d-input-qsettings` |
| `archive/osayi/unfinished/feat/performance-monitor` | Process manager dialog and scan view performance readouts; stacked on the issue/118 chain. | 2026-07-10 | 9 + WIP | `.trees/performance-monitor` |
| `archive/osayi/unfinished/hotfix-19` | Reader-side HKL camonitor so scans save HKL without the associator, HKL template config, scalar-values dock (WIP). | 2026-07-02 | 2 + WIP | `.trees/hotfix-19` |
| `archive/osayi/unfinished/main-checkout-untracked` | Loose files from the main checkout: file-browser persistence test, EPICS basics notebook, two pv_configs TOMLs (s6lambda1, pvapy simulation). | 2026-12-08 | 0 + WIP | main checkout |

### Experimental

Exploratory. Not intended to merge as-is.

| Ref | What it does | Last commit | Unmerged | Worktree |
|---|---|---|---|---|
| `archive/osayi/unfinished/change/pyqt6` | Port of the app from PyQt5 to PyQt6 (about 100 files). Uncommitted work only. | 2026-12-08 | 0 + WIP | `.trees/pyqt6` |
| `archive/osayi/unfinished/change/pyside6` | Port of the app from PyQt5 to PySide6 (about 130 files). Uncommitted work only. | 2026-12-08 | 0 + WIP | `trees/pyside6` |
| `archive/osayi/unfinished/workspace-3d-taichi` | Experimental Taichi-based 3D point-cloud workspace for the Workbench. | 2026-07-14 | 9 + WIP | `.trees/workspace-3d-taichi` |
| `archive/osayi/unfinished/dash-ai` | Plugin scaffold for AI tooling: SAM segmentation model and a chatbot model. Weights are not in git (see gotchas). | 2026-05-26 | 1 + WIP | `.trees/dash-ai` |

### Likely superseded

Older work whose themes were redone on dev-osayi. **These are local only, not on `origin`.** The table is kept as a record; a couple have a leftover piece that was noted.

| Ref | What it does | Last commit | Unmerged | Worktree |
|---|---|---|---|---|
| `archive/osayi/superseded/add/workbench-reusable-rois` | Reusable workbench ROIs and multi-file extraction. dev-osayi has ROI batches and multi-file ROI save, which cover the same ground. | 2026-10-07 | 1 | - |
| `archive/osayi/superseded/change/remove-unreferenced-ui` | Same two removals as change/remove-dead-code; use that one. | 2026-09-16 | 2 | - |
| `archive/osayi/superseded/issue/85` | Original #85 persistence branch (28 commits) plus ROI geometry written to the HDF5 file. Persistence parts superseded by add/85-p1..p4 on dev-osayi; the ROI write helper may be worth checking. | 2026-09-14 | 28 | - |
| `archive/osayi/superseded/change/base-window-restore` | BaseWindow restores geometry, docks, inputs and session itself. Superseded by add/85-p1..p4 and the UiStateMixin-into-BaseWindow refactor, all on dev-osayi. Same tip as change/ui-state-persistence. | 2026-09-11 | 23 | - |
| `archive/osayi/superseded/change/scan-monitor` | Scan Monitor rework as a BaseWindow subclass on top of the persistence stack. Persistence parts superseded; scan-flag adoption and dead-code removals may still be worth picking. | 2026-09-11 | 25 | - |
| `archive/osayi/superseded/change/ui-state-persistence` | Earlier persistence stack, identical tip to change/base-window-restore. Superseded by the same dev-osayi work. | 2026-09-11 | 23 | - |
| `archive/osayi/superseded/fix/cpu-usage-hkl-mouse` | "Enable HKL" checkbox in the Mouse Position dock; included in fix/mouse-move-throttle. | 2026-08-31 | 1 | `.trees/cpu-usage` |
| `archive/osayi/superseded/fix/hkl3d-cpu-usage` | 35-commit HKL 3D branch. Live grid, IOC caput adoption, close gate and orientation guide are already on dev-osayi in rewritten form. Colormap combo and a few smaller fixes may remain. | 2026-08-31 | 35 | `.trees/hkl3d-cpu` |
| `archive/osayi/superseded/issue/94` | Throttles HKL calculation to 10 Hz; superseded by fix/hkl-calculation-throttle. | 2026-06-30 | 2 + WIP | `.trees/issue-94` |
| `archive/osayi/superseded/documentation` | Older docs and Config tab edit tracking (diff-confirm on apply). Docs superseded by add/area-det-docs and the documentation dialog on dev-osayi; Config tab edit tracking may remain unmerged. | 2026-06-23 | 4 + WIP | `.trees/documentation` |
| `archive/osayi/superseded/path-fixes` | Single Config tab edit-tracking commit, also contained in documentation. | 2026-06-22 | 1 | - |
| `archive/osayi/superseded/fix/settings-path` | BaseHpcProcessor and BaseMetaAssociator base classes; superseded by issue/99 and consumers/core on dev-osayi. | 2026-06-05 | 1 | - |
| `archive/osayi/superseded/pv_actions` | June CA-metadata and pv_actions fixes, since reworked on dev-osayi. | 2026-06-03 | 6 + WIP | `.trees/pv_actions` |
| `archive/osayi/superseded/issue/76` | Conda-deactivate fix for install and a scan_view monitor fix; install.sh and later work cover both. | 2026-05-26 | 2 | - |

## Open PRs

| PR | Branch → base | State | Notes |
|---|---|---|---|
| #200 | `change/agents-md-refresh` → main | open | Content already on dev-osayi |
| #199 | `add/85-p3-session-restore` → `add/85-p2-ui-state-mixin` | open | #85 part 3; stacked on #193; content on dev-osayi |
| #193 | `add/85-p2-ui-state-mixin` → main | open, review required | #85 part 2; content on dev-osayi |
| #192 | `fix/workbench-2d-info-motor-positions` → main | open | Content already on dev-osayi |
| #176 | `fix/hkl-calculation-throttle` → main | open, review required, mergeable | Not on dev-osayi (conflicts there); arrives via main |
| #175 | `fix/area-det-close-while-live` → main | open | Not on dev-osayi (conflicts there); arrives via main |

The PR branches are the original branch names on `origin`, untouched by the archive.

## Plan: persistence (#85) and widget state (#86)

Full detail, per-control table and log: `DashPVA Vault/10 - Issue 86 Widget State Persistence.md`.

### #85 — window layout, named inputs, sessions, file-browser dirs

| Part | Branch / PR | State (2026-12-08) |
|---|---|---|
| p1 window geometry + dock layout | #172 | Merged to main |
| p2 named inputs in BaseWindow | #193 → main | In review. Area Detector moved onto BaseWindow; its follow-up (`archive/osayi/ready/add/85-p2-ui-state-mixin-ad`) is merged into dev-osayi. HKL 3D still fails gonzaldi's close/reopen test. |
| p3 session restore (Workbench) | #199 → #193 | In review; on dev-osayi |
| p4 last PONI/CIF dirs survive restart | none yet | **Uncommitted, in a local git stash**: `248d90d` ("add/85-p4-file-browser-dirs WIP", 2026-12-03) — `settings.py` (`DEFAULT_BROWSE_DIR`), `phase_fitter.py`, `pyFAI_analysis.py`. Its test `tests/unit/test_file_browser_persistence.py` is in `archive/osayi/unfinished/main-checkout-untracked`. |

Next for #85:

1. Get #193 reviewed and merged, then #199.
2. p4: on a branch from dev-osayi, `git stash apply 248d90d`, **discard its `hpc_metadata_consumer.py` change** (a debug print switched on), add the test file from the archive branch, make `tests/unit/test_file_browser_persistence.py` pass, open a PR stacked on #199.
3. Merge order: #193 → #199 → p4.

### #86 — per-viewer widget state (builds on #85)

#77 was closed (not planned), so its Area Detector toggle list now belongs to #86. No #86 code exists yet.

| Part | Scope | Key point |
|---|---|---|
| 1 | Area Detector colormap | Hardcoded `viridis` and reapplied per frame; save on change, restore before the first frame |
| 2 | Area Detector levels + autoscale | Persist autoscale; with autoscale off, restored min/max must survive incoming frames |
| 3 | Area Detector toggles (old #77 list) | Autoscale, log scale, threshold, freeze, display ROIs, transpose, pixel order are not saved at runtime (unnamed widgets); only plotting frequency is. Fix the ones that don't persist. |
| 4 | HKL 3D intensity + colormap | `sbox_min/max_intensity` overwritten on the first frame; LUT colormap hardcoded. Restored values must win. |
| 5 | Viewers not on BaseWindow | Scan Monitor, Bayesian (decide in/out), HKL3DSliceWindow, ViT, AnalysisWindow, DockWindow — agree scope with the reviewer |
| 6 | Close-out | Close/reopen unit tests per part, manual checklist, per-control owner table in the issue, close #86 with evidence |

Open questions: does Part 5 include Bayesian? Colormap/levels per detector prefix or per viewer? Persist levels while autoscale is on?

## Restore one

These branches are local only, so this works only in the original checkout (or a copy of it):

```bash
git switch -c <b> archive/osayi/<folder>/<b>
git rebase dev-osayi
```

`<folder>` is `ready`, `unfinished` or `superseded` (for example `git switch -c issue/118 archive/osayi/unfinished/issue/118`). Keep the original name with its slashes (for example `fix/foo`). Drop the `wip: uncommitted changes preserved before handoff` commit or squash it into a real commit message before opening a PR. For the issue/118 chain, rebase the base branch first, then the ones stacked on it.

Worktree paths in the tables are relative to the repo root and may no longer exist on another machine.

## Known gotchas

- **dash-ai SAM weights are not in git.** `sam_vit_b_01ec64.pth`, `sam_vit_l_0b3195.pth` and `sam_vit_h_4b8939.pth` must be downloaded from Meta's segment-anything release.
- **Remote-control tests need a short temp path.** The Unix socket path must stay under about 104 characters, so a long pytest temp directory makes them fail. Run `pytest --basetemp=<short path>`.
- **`mcp` is pinned `<2`.** A venv with mcp 2.x breaks `tests/unit/test_mcp_server.py`. Run `uv sync --extra full --extra mcp`.
- **`test_bayesian_primary_combo` can fail on local data.** It fails when a local `dashpva.db` holds a malformed Bayesian setup in the active profile. That is local data, not a code bug.
- **Open TODO: RSM arm detectors with more than 2 detector circles.** The code assumed `range(1, 3)` and was waiting on the scientists to say how many circles they need. A grep of `src/` on dev-osayi finds no literal `range(1, 3)` now and `settings.py` builds `HKL_DETECTOR_CIRCLES` dynamically, so check whether `issue/132`-style work already covers it before starting.
- **Bounded metadata processor boundary bug.** A reading exactly on the edge between two frames is counted in both averages: `<=` should be `<`. Fix before opening its PR.
- **Worktree tests.** In a git worktree, run pytest with `PYTHONPATH=$PWD/src`, otherwise it imports `dashpva` from the main checkout.
- **CI.** `.github/workflows/ci.yml` runs pytest with only `--extra area-det --group dev` on PRs and pushes to `main`, so optional-extra tests are skipped there. Run the full set locally.
