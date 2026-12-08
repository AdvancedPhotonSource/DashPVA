---
tags:
  - dashpva
  - presentation
updated: 2026-12-08
---

# DashPVA — Work Update

December 2026 — final update and handoff

**Delivered:** 5 PRs merged into `main`.
**Ready to promote:** 50 changes (64 commits including merges) on the development branch (`dev-osayi`) that aren't on main yet. They're tested and ready to be promoted to main.
**Preserved for handoff:** all other unmerged work is saved on `archive/osayi/*` branches (see section 10).

---

## 1. Delivered to main

| PR | What it does | Why it matters |
|----|--------------|----------------|
| **#195** | Associators now pass compressed detector frames as arrays instead of converting them to Python lists | **Frame processing went from about 95 ms to about 9 ms per frame at 1024×1024, roughly 10× faster.** At 512×512 the pipeline went from about 44 fps to about 340 fps. |
| **#191** | Saved Workbench ROIs reappear when you reopen the dataset | Before, a saved ROI was written to the file but disappeared after a reload, so users lost their regions of interest. |
| **#172** | Windows reopen at the size, position and dock layout they were closed at | Users no longer rearrange every viewer each time they launch it. This is part 1 of the persistence project (#85). |
| **#197** | Removed the redundant "Load Dataset" button from the Workbench | Clicking an item in the file tree already loads it, so the extra button was confusing. |
| **#198** | Removed the duplicate "2D Scan Visualization" launcher button | It opened the same tool as Scan Monitor. The launcher is cleaner now. |

---

## 1a. Deep dive: PR #195, 10× faster frame compression

### The problem

The Metadata Associator attaches motor and scan metadata to every detector frame. When compression is on, it lz4-compresses each frame and puts the compressed bytes back into the frame before sending it on.

The old code put the bytes back with `.tolist()`. That turns a numpy array (one block of memory) into a Python list with **one separate Python object per byte**. A 1-megapixel frame becomes about a million Python ints, and pvaccess then copies them in one at a time.

```text
Before:  numpy array ──tolist()──▶ ~1,000,000 Python ints ──one by one──▶ frame    ~80–98 ms
After:   numpy array ───────────────── one block copy ──────────────────▶ frame    ~0.3–0.7 ms
```

The compression itself only takes about 10 ms. **Nearly 90% of the time per frame went into converting the result to a list.**

### The fix

One line in each associator, plus removing an outdated comment:

- `src/dashpva/consumers/hpc/meta/hpc_metadata_consumer.py` (`compress_image`)
- `src/dashpva/consumers/hpc/meta/hpc_mca_associator.py`

```diff
- # PvAccess expects a list
- pvObject['value'] = ({'ubyteValue': arr_u8.tolist()},)
+ pvObject['value'] = ({'ubyteValue': arr_u8},)
```

pvaccess accepts a numpy array directly, so the conversion was never needed. The comment saying it expects a list was wrong.

### How the problem was found

I found it while speed-testing a different processing technique: the **bounded metadata processor**, on a separate branch (`add/bounded-metadata-processor`, see section 9).

1. **Something looked off:** I was running speed tests on the bounded processor with an offline benchmark (`bench.py`), and the numbers were odd. Without compression a frame took under half a millisecond (0.41 ms). With compression on it jumped to about 85 ms, far more than lz4 compression should cost. The current processor showed the same jump (0.23 ms → 85 ms), so the cause was in code they share.
2. **Digging in:** I profiled the run with cProfile. `compress_image` took about 95 ms per frame, and most of that was the `.tolist()` conversion and writing the list back, not lz4 itself.
3. **Confirming it:** timing each step of `compress_image` pinned it down:

| Step (1024×1024 frame) | Time |
|---|---|
| read the frame's value | 0.01 ms |
| lz4 compress | ~10 ms |
| write back as a Python list (old) | **~98 ms** |
| write back as a numpy array (fix) | **~0.3 ms** |

4. **The fix:** removing `.tolist()` made frame processing **about 10× faster**, for the bounded processor and the current one alike, because they share `compress_image`.

### Results

| Frame size | Before | After | Speed-up |
|---|---|---|---|
| 512×512 | ~21–23 ms (~44 fps) | ~3 ms (~340 fps) | ~7× |
| 1024×1024 | ~80–95 ms | ~8–12 ms | ~10× |

The bigger the frame, the bigger the gain. **The data is unchanged:** the bytes written are identical, and the image decompresses back to the original exactly.

Re-checked on 2026-12-03 (machine load varies, so the numbers move a little):

```text
bench, old .tolist() code:   85.5 ms per frame
bench, fixed code:           12.1 ms per frame
write as list: 77.3 ms | write as array: 0.74 ms
same bytes: True | image round-trips: True
```

### Automated test: the offline benchmark

`benchmarks/assoc_bench/bench.py` runs the real associator code with no detector or IOC needed:

- It builds fake detector frames (a uint16 image) and fake motor readings: 5 readings per exposure at 10 fps
- It feeds them through both metadata processors and times every frame
- It prints the average time per frame and, for a few random frames, what metadata each processor saved

Flags:

- `--frames N`: number of frames (default 300)
- `--size N`: image size in pixels per side (default 1024)
- `--compress`: include lz4 compression in the timing, which is where the fix matters
- `--show N`: print N random frames
- `--seed N`: pick the same random frames every run

**Note:** the benchmark is committed in `benchmarks/assoc_bench/` on `archive/osayi/unfinished/add/bounded-metadata-processor`, not on `dev-osayi`. It imports the bounded processor, which only exists on that branch, so check the branch out first. No pytest unit test for the fix has been committed yet. That's a good follow-up so CI catches it if `.tolist()` ever comes back.

### How to run it manually

#### A. Offline benchmark (no detector needed)

```bash
git fetch origin archive/osayi/unfinished/add/bounded-metadata-processor
git switch -c add/bounded-metadata-processor origin/archive/osayi/unfinished/add/bounded-metadata-processor
export TMPDIR=~/tmp

# 1. After the fix: expect about 8–12 ms per frame at 1024×1024
PYTHONPATH=$PWD/src python benchmarks/assoc_bench/bench.py --compress --show 1 --seed 1

# 2. Smaller frames: expect about 3 ms per frame
PYTHONPATH=$PWD/src python benchmarks/assoc_bench/bench.py --size 512 --compress --show 1 --seed 1

# 3. Before the fix: load the old .tolist() version in place of the real module (expect about 80–95 ms)
PYTHONPATH=$PWD/src ../../.venv/bin/python -c "
import sys, runpy, importlib.util as u
name = 'dashpva.consumers.hpc.meta.hpc_metadata_consumer'
spec = u.spec_from_file_location(name, 'benchmarks/assoc_bench/old_consumer.py')
m = u.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)
sys.argv = ['bench.py', '--compress', '--show', '0']
runpy.run_path('benchmarks/assoc_bench/bench.py', run_name='__main__')
"
```

What to look for: the **SPEED** line. Before is about 85 ms; after is about 12 ms or less.

#### B. Data check: same bytes, image unchanged

```bash
TMPDIR=~/tmp .venv/bin/python -c "
import numpy as np, pvaccess as pva, lz4.block, time
img = np.random.default_rng(0).integers(0, 50, (1024, 1024), dtype=np.uint16)
u8 = np.frombuffer(lz4.block.compress(img.tobytes(), store_size=False), dtype=np.uint8)
nt = pva.NtNdArray()
t=time.perf_counter(); nt['value'] = ({'ubyteValue': u8.tolist()},); old=(time.perf_counter()-t)*1000
a = np.asarray(nt['value'][0]['ubyteValue']).copy()
t=time.perf_counter(); nt['value'] = ({'ubyteValue': u8},); new=(time.perf_counter()-t)*1000
b = np.asarray(nt['value'][0]['ubyteValue'])
out = np.frombuffer(lz4.block.decompress(b.tobytes(), uncompressed_size=img.nbytes), dtype=np.uint16).reshape(img.shape)
print(f'write as list: {old:.1f} ms | write as array: {new:.2f} ms')
print('same bytes:', np.array_equal(a, b), '| image round-trips:', np.array_equal(out, img))
"
```

Expected output: `same bytes: True | image round-trips: True`

#### C. Live detector

1. Run `DashPVA run` and open the **Workflow** window.
2. Pick a detector profile, for example `s6lambda1` (Lambda) or `6idxrayeye` (X-ray eye camera), and make sure compression is on.
3. Start the **Metadata Associator**, then the **Collector**.
4. Start the detector acquiring.
5. Watch the associator's processed frame rate. It should keep up with the detector rate instead of falling behind.
6. Open the output in the Workbench and confirm the images look normal.

#### D. Lint and unit tests

```bash
ruff check src/dashpva/consumers/hpc/meta/
PYTHONPATH=$PWD/src python -m pytest -q tests/unit -k "metadata or associator or compress or codec or mca"
grep -rn "tolist()},)" src/dashpva/consumers/hpc/meta/    # should print nothing on main
```

---

## 2. Ready on dev-osayi: AI assistant integration (MCP server)

**What:** An MCP server that lets an AI assistant work with DashPVA directly. Now on `dev-osayi`, with remote-control commands for every viewer. Also on its own branch, `add/mcp-workbench`, so it can go up as a standalone PR.

- Reads the beamline profiles, configuration and HDF5 files
- Runs peak fits and 1D analysis
- Launches viewers and drives an open Workbench: opens files, picks datasets, moves 3D slices, adds and measures ROIs, changes colormaps and levels
- Remote-control commands for every viewer, not just the Workbench: area detector, HKL 3D, scan monitor, pyFAI, phase fitter, RSM grid builder, HDF5 viewer and Bayesian
- Talks to the viewers through a local, user-only control channel, so nobody else on the machine can drive your session

**Why it matters:** A scientist can ask in plain language, for example "open this scan, put an ROI on the peak and fit it", and the assistant does it in the real viewer.

---

## 3. In progress: viewers remember your work

Continues the persistence project (#85).

- **Session restore:** files and folders that were open when a window closed come back on the next launch. Progress shows while they load, and you can cancel.
- **Remembered inputs:** fields, paths and settings are saved per viewer.
- **Fixes along the way:**
  - Large files in a restored session now load quickly because the file structure is read on demand
  - Workbench colormaps now apply correctly

**Why it matters:** Users pick up where they left off instead of re-opening and re-configuring everything.

---

## 4. In progress: Workbench ROI tools

- **Save one ROI to many files at once,** or to a whole folder
- **ROI batches:** related ROIs are tracked as a group, and you can add or remove members
- **Center of mass per frame:** ROI saves record the center of mass (X/Y) for every frame
- **Motor positions** are shown for the current frame
- **Fixes:**
  - Duplicate ROIs are no longer merged together
  - Editing one ROI geometry field no longer changes the others
  - ROIs stay linked to their source dataset

**Why it matters:** Analysis that used to repeat the same steps file by file now takes one step.

---

## 5. In progress: live 3D reciprocal-space (HKL) viewer

- **Live grid controls:** start, pause and resume, plus "new grid" and "save volume"
- **Automatic bounds:** the grid follows the HKL range seen in the data until you start it. You can still set bounds by hand.
- **Fixes:**
  - **Energy scans no longer stop the live grid.** Energy is now treated as per-frame geometry.
  - Small motor readback jitter no longer forces the angle→q conversion to be recomputed
  - Per-frame and realtime views now work alongside the live grid
- **Layout:** a single connect button, a compact connection row, a remembered layout, and a working reset-camera button

**Why it matters:** Users can watch the reciprocal-space map build during a live scan, including energy scans, which used to break it.

---

## 6. In progress: workflow reliability

- **Memory estimates:** the Workflow window shows how much memory each consumer's queues and caches will use, and asks before starting a high-memory configuration
- **Consumer logs:** each consumer's output and exit code are saved to rotating log files next to the main log

**Why it matters:** Problems are caught before they crash a run, and when something does fail there's a log to diagnose it from.

---

## 7. In progress: analysis notebooks (DashAnalysis)

- **Loading:** a new raw-data loader with a browsable NeXus tree, and a separate 3D HKL loader
- **Background removal:** a new `remove_background` function removes the background frame by frame. Peak and background regions can be a box, pixel points, a saved ROI or a drawing.
- **Fix:** 2D slices now line up with their labelled axes. HL and KL slices used to be transposed and flipped.
- **3D slice explorer:** a toolbar to step, tilt and reset the slicing plane
- **Setup:** a single install option (`notebooks` extra) pulls in all the notebook dependencies
- **Utility script:** transposes the image data across many HDF5 files at once

**Why it matters:** Scientists can do reproducible offline analysis in Jupyter with the same data model as the live tools.

---

## 8. Early work: Workflow window redesign

Status: early draft, not on the development branch. Preserved on `archive/osayi/unfinished/change/workflow-modular-ui` (see section 10).

**What's changing:** the Workflow window, which sets up and runs the data pipeline, moves from one long form to a visual **Workflow Builder**.

- **Two modes:** a **Configuration** page for profiles and settings, and a **Workflow Builder** page for running the pipeline
- **Pipeline blocks:** the pipeline appears as four connected blocks: **Simulation Source → Metadata Associator → Collector → Analysis**
  - Each block shows a short description, its own live status, and its input and output channels
  - Each block has its own Run and Stop buttons
- **No startup wizard:** blocks whose channels match connect automatically, so you configure and run only the blocks you need
- **Detail tabs:** selecting a block opens its settings and output underneath
- **Configuration page:** settings are grouped into a section list instead of one long tree
- **Code:** the old 1,500-line workflow file is split into separate parts (configuration, runtime, dialogs, UI components) with new tests, and the window now uses the shared DashPVA window base

**Why it matters:**

- The pipeline is easier to understand at a glance: you can see what's running, what's connected, and what's failing
- New users don't have to step through every stage
- The code is easier to maintain and extend

---

## 9. In progress: bounded metadata processor (more accurate motor positions)

Status: preserved on `archive/osayi/unfinished/add/bounded-metadata-processor` (originally worktree `trees/bounded-metadata-processor`). Not on the development branch and no PR yet. **This is the work that led to the PR #195 speed fix.**

### The problem

A detector frame is exposed over a window of time, for example 100 ms. Motors keep moving and reporting positions during that window. The current associator saves **whatever the most recent motor reading was** when the frame arrives. So the saved position is the one at the *end* of the exposure, not one that represents the whole exposure.

### What the bounded processor does

- Reads the detector's **acquire time** from the profile (`METADATA.CA.ACQUIRE_TIME`) to work out each frame's exposure window
- Keeps a short history of every metadata reading (2 seconds)
- Saves the **average of the readings that fell inside that frame's exposure**
- Falls back to the latest value, with a warning, if the profile has no acquire-time channel

Benchmark example: a motor moving at constant speed, 5 readings per 100 ms exposure:

```text
Frame 17   exposure covers 1.700 to 1.800 s
  Motor readings during exposure: 1.710, 1.730, 1.750, 1.770, 1.790
  Current processor saved: 1.790   (last reading)
  Bounded processor saved: 1.750   (average, the middle of the exposure)
```

### Why it matters

- **More accurate motor positions in the data.** In a continuous (fly) scan, each frame's position matches what the detector actually saw. That feeds directly into HKL / reciprocal-space maps.
- **Practically no cost.** After the #195 fix, averaging adds only about 0.2 ms per frame. That's the argument for making it the default.

### Remaining before a PR

- **Boundary bug:** a reading exactly on the edge between two frames can be counted in both averages (`<=` should be `<`)
- Rebase the archive branch onto `dev-osayi` and open a PR, with its unit tests (`test_hpc_bounded_metadata_consumer.py`)
- Turn the benchmark in `benchmarks/assoc_bench/` into a test

---

## 10. Handoff: where everything lives

**`dev-osayi`** is the integration branch (flow: `main` ← `dev` ← `dev-osayi`). It holds all finished work: 50 changes ahead of main, 78 files, 20 new test files. Promote it to main with a squash-merge or rebase.

**`archive/osayi/*`** holds the unmerged work worth keeping: 39 branches on `origin`. The 24 unfinished ones (WIP and Experimental) are under `archive/osayi/unfinished/<original-branch-name>`, the 15 near-ready ones are under `archive/osayi/ready/<original-branch-name>`. The 14 likely-superseded ones were kept as local branches only, not on `origin`. Uncommitted work in worktrees was committed first as `wip: uncommitted changes preserved before handoff`.

| Group | Branches | Meaning |
|---|---|---|
| Near-ready (`ready/`) | 15 | Small and recent, should rebase cleanly |
| WIP (`unfinished/`) | 20 | Unfinished or stacked work, including the workflow builder, bounded processor and the 3D slice chain |
| Experimental (`unfinished/`) | 4 | PyQt6 and PySide6 ports, Taichi 3D, dash-ai SAM plugin |
| Likely superseded (local only) | 14 | Older work redone on `dev-osayi`, mostly the persistence stacks |

**Read `HANDOFF.md`** at the repo root first. It lists every archive branch with a one-line description, last commit date, unmerged commit count and status, and has the restore commands and known gotchas (SAM weights not committed, short pytest `--basetemp`, mcp pinned `<2`, the bounded processor boundary bug, the arm-detector TODO).

Restore one branch:

```bash
git fetch origin archive/osayi/<b>
git switch -c <b> origin/archive/osayi/<b>
git rebase origin/dev-osayi
```

---

## Summary

| | Count |
| --- | --- |
| PRs merged to main (recent) | 5 |
| Changes ready on dev branch | 50 (64 commits including merges) |
| Files touched on dev branch | 78 (+12,700 / −1,600 lines) |
| New automated test files | 20 |
| Branches preserved as `archive/osayi/*` on origin | 39 (+14 superseded kept local) |

**Highlights**

- About **10× faster** frame compression in the metadata pipeline
- **AI assistant control** of every DashPVA viewer
- Viewers **remember sessions and layouts**
- **Live HKL grid** now works through energy scans
- **Workflow Builder** redesign is underway (early draft)
- **Bounded metadata processor:** motor positions averaged over each exposure (and the reason the 10× speed fix was found)

**Next steps** (for whoever takes over)

1. Promote `dev-osayi` to main as a release
2. Finish the bounded metadata processor (fix the `<=` boundary bug) and open its PR
3. Finish the Workflow Builder redesign and bring it to the development branch
4. Continue the persistence project (#85, remaining parts) and check the persistence archive branches for anything not yet redone
5. Triage the near-ready archive branches using `HANDOFF.md`
6. Support arm detectors with more than 2 circles in the RSM (waiting on input from the scientists)
