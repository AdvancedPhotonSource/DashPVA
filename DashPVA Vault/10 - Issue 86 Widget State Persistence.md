---
tags:
  - dashpva
  - issue
  - persistence
issue: 86
status: in-progress
updated: 2026-12-08
---

# Issue #86 — Persist widget state across viewer open/close

GitHub: https://github.com/AdvancedPhotonSource/DashPVA/issues/86
Related: #85 (machine-local layout, QSettings), #77 (closed — not planned), #156 (tracker)

## Goal

Close a viewer and reopen it, and it shows what it showed before: the same colormap, intensity/level values, and toggles. Settings are stored in `QSettings` and handled by `BaseWindow`.

## Acceptance criteria (from the issue)

- [ ] Area Detector: the colormap matches what was set before closing
- [ ] Area Detector: the intensity/level values match what was set before closing
- [ ] HKL3D: the intensity/level values match what was set before closing
- [ ] Any viewer: the same persistence across open/close

## Scope / ownership

- **#77 was closed on 2026-10-30 (not planned).** TOML is no longer a config source. Its toggle list (colormap, autoscale, log scale, crosshair, threshold, freeze, display ROIs, transpose, pixel order, plotting frequency) **now belongs to #86**, stored in QSettings.
- **#85** covers window geometry, dock layout, named inputs, session restore, and file-browser directories. #86 builds on it; don't duplicate that work here.
- pecomyint's comment (2026-09-08): narrow #86 to the per-viewer controls #85 doesn't cover, list who owns persistence for each control, and keep the issue open until close/reopen tests pass.

## Steps — 7 parts in total

### Part 0 — Prerequisite: finish the #85 stack (not #86 work, but #86 depends on it)

| Part | Branch | PR | State |
|---|---|---|---|
| 85 p1 window layout | `add/85-p1-window-layout-persistence` | — | local branch |
| 85 p2 named inputs in BaseWindow | `add/85-p2-ui-state-mixin` | #193 | ready for review, base `main`; Area Detector moved onto BaseWindow (`ff66e99`); HKL 3D still fails gonzaldi's test |
| 85 p3 session restore (Workbench) | `add/85-p3-session-restore` | #199 | open, stacked on #193 |
| 85 p4 file-browser dirs (PONI/CIF) | dev-osayi `30cf4b7` | — | merged into dev-osayi 2026-12-08 from stash `248d90d`; no PR yet |

- [x] Commit p4 (on dev-osayi `30cf4b7`)
- [ ] Open the p4 PR stacked on #199
- [ ] Merge order: #193 → #199 → p4

### Part 1 — Area Detector colormap
- Today: hardcoded `viridis` (`area_det_viewer.py` ~L318–335), and it's reapplied on new frames (~L2544).
- [ ] Save the colormap when it changes; restore it in `__init__` before the first frame
- [ ] Make sure the frame-update path reapplies the *current* colormap, not the default

### Part 2 — Area Detector levels + autoscale
- Today: `min_setting_val`/`max_setting_val` may be restored by the p2 widget walk, but autoscale overwrites them on the next frame (~L2551, ~L2605).
- [ ] Persist the autoscale toggle
- [ ] When autoscale is off, restored min/max must survive incoming frames
- [ ] Test: set levels, close, reopen, start a stream → levels unchanged

### Part 3 — Area Detector toggles (the old #77 list)
- Found 2026-12-01: autoscale, log scale, threshold, freeze, display ROIs, transpose and pixel order (C/F) are **not** saved as named inputs at runtime. They're in `imageshow.ui` but aren't found under those names when the window runs. Plotting frequency is saved.
- [ ] For each toggle, check whether the p2 named-input walk already persists it: log scale, crosshair, threshold, freeze, display ROIs, transpose, pixel order, plotting frequency
- [ ] Fix only the ones that don't persist (unnamed widget, or overwritten during startup)

### Part 4 — HKL3D intensity + colormap
- Today: `sbox_min_intensity`/`sbox_max_intensity` are overwritten from data on the first frame (`hkl_3d_viewer.py` ~L429, ~L519), and the LUT colormap is hardcoded `viridis` (~L525).
- [ ] Restored user values must win over first-frame auto values
- [ ] Persist the LUT colormap
- Watch: PR #190 (HKL3D layout) also touches this window; coordinate with it

### Part 5 — "Any viewer": windows not on BaseWindow yet
These don't get BaseWindow persistence today:
- `ScanMonitorWindow` (`scan_view.py`) — planned to move to BaseWindow in a later #85 part
- `BayesianViewer` — intentionally separate (Catppuccin); decide in or out of scope
- `HKL3DSliceWindow`, `VitViewerWindow`, `AnalysisWindow`, `DockWindow`
- [ ] Agree with the reviewer on which of these count for #86, then move them to BaseWindow or add persistence

Already done:
- Workbench colormap, dataset, tab, and frame → #85 p3 (`session_view`)

### Part 6 — Close-out
- [ ] Unit tests for each part (close/reopen round-trip)
- [ ] Manual checklist run against every acceptance criterion
- [ ] Edit the #86 issue body: add the per-control owner table, link #85 for the items it covers
- [ ] Close #86 with evidence (PR links + test results)

## Per-control status

| Viewer | Control | Owner | Status |
|---|---|---|---|
| Area Detector | geometry / docks | #85 p2 (BaseWindow) | moved onto BaseWindow in #193 (`ff66e99`), in review |
| Area Detector | named inputs (normalization, ROI show, plotting frequency, min/max, splitter) | #85 p2 (BaseWindow) | done in #193, in review; `pv_prefix` skipped |
| Area Detector | last prefix in connect dialog | own QSettings | done |
| Area Detector | manual ROIs | #85 | done (`_save_manual_rois`) |
| Area Detector | colormap | #86 Part 1 | not started |
| Area Detector | min/max levels | #86 Part 2 | partial — overwritten by autoscale (verify) |
| Area Detector | #77 toggles | #86 Part 3 | not saved — only plotting frequency is (see Part 3) |
| HKL3D | min/max intensity | #86 Part 4 | not started — overwritten on first frame |
| HKL3D | colormap | #86 Part 4 | not started |
| HKL3D | layout | #85 / PR #190 | in review |
| Workbench | colormap / frame / dataset | #85 p3 | in review (#199) |
| pyFAI / Phase Fitter | last PONI/CIF dir | #85 p4 | on dev-osayi, no PR yet |
| Scan Monitor, Bayesian, others | all | #86 Part 5 | scope TBD |

## Open questions
- [ ] Does Part 5 include Bayesian, or is it excluded the same way it is for styling?
- [ ] Should colormap and levels be stored per detector prefix (like manual ROIs) or globally per viewer?
- [ ] Should levels be persisted at all while autoscale is on, or only in manual mode?

## How to keep this note current
- When something changes, add a dated line to the Log below
- Tick the Part checkboxes as each one merges, and update the Per-control status table
- Update `updated:` and `status:` at the top (`in-progress` → `done` when #86 closes)

## Log
- **2026-12-08** — #85 p4 merged into dev-osayi from stash `248d90d` (`30cf4b7`, debug print in `hpc_metadata_consumer.py` dropped); pyFAI MCP `load_poni` adapted (`624c9bb`). Full suite 1041 passed.
- **2026-12-01** — Area Detector moved onto `BaseWindow` persistence in #193 (`ff66e99`): removed `persist_state = False` and its own geometry/dock keys, set `dock_state_version`, skipped `pv_prefix`. This is now the standard format; see [[07 - Developer Guide#Standard format: follow the Area Detector]]. #193 marked ready for review. A local merge of `main` into the branch is not pushed yet.
- **2026-12-01** — Note created. #77 is closed, so #86 now owns the Area Detector toggles. #85 p2/p3 are in review; p4 is uncommitted on `add/85-p4-file-browser-dirs`. No #86-specific code exists yet.
