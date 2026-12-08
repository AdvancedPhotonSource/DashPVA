---
tags:
  - dashpva
  - pr
  - performance
  - associator
pr: 195
status: merged
updated: 2026-12-02
---

# PR #195 — How the associator `.tolist()` removal was tested

GitHub: https://github.com/AdvancedPhotonSource/DashPVA/pull/195
Branch: `fix/associator-tolist-removal` (worktree `trees/tolist-removal`, based on `origin/main` @ `1922f21`)
Merged: `c530acc8`. Reviewer: gonzaldi.

## The change

There is one line in each associator:

- `src/dashpva/consumers/hpc/meta/hpc_metadata_consumer.py` (`compress_image`, ~L345). The outdated "PvAccess expects a list" comment was also removed.
- `src/dashpva/consumers/hpc/meta/hpc_mca_associator.py` (~L311)

```diff
- pvObject['value'] = ({'ubyteValue': arr_u8.tolist()},)
+ pvObject['value'] = ({'ubyteValue': arr_u8},)
```

## How it was found

This came out of speed-testing the old processor (`HpcAdMetadataProcessor`) against the new bounded one (`HpcBoundedMetadataProcessor`) in `trees/bounded-metadata-processor`.

1. **Offline benchmark script:** `~/tmp/assoc_bench/bench.py`. It builds fake NTNDArray frames (`pva.NtNdArray`, uint16 image) plus fake metadata readings (a motor moving smoothly, with 5 readings per exposure, at 10 fps). It feeds both processors through a fake queue and times each frame.
   - Flags: `--frames` (300), `--size` (1024 → size×size image), `--compress` (include lz4 `compress_image` in the timing), `--show N` (print N random frames side by side), `--seed` (repeatable picks)
2. **Profiling** with compression on (`prof2.py`, cProfile, 40 frames at 1024×1024): `compress_image` took about 95 ms per frame. Inside it, `ndarray.tolist` and the list write-back dominated, and lz4 itself took about 8–10 ms.
3. **Timing each step** of `compress_image` on a 1024×1024 frame:

| Step | Time |
|---|---|
| read `pvObject['value']` | 0.01 ms |
| lz4 compress | ~10.4 ms |
| write back as Python list (old code) | **~98 ms** |
| write back as numpy array (fix) | **~0.3 ms** |

## Correctness check

The test writes the numpy array into the frame, reads it back, and lz4-decompresses it:

```python
nt['value'] = ({'ubyteValue': u8},)
back = np.asarray(nt['value'][0]['ubyteValue'])
out = np.frombuffer(lz4.block.decompress(back.tobytes(), uncompressed_size=img.nbytes), dtype=np.uint16)
# bytes identical: True | image round-trips: True
```

## Speed results (offline, lz4 included)

Run against the fixed code:

```bash
PYTHONPATH=$PWD/src python ~/tmp/assoc_bench/bench.py --compress --show 1 --seed 1
PYTHONPATH=$PWD/src python ~/tmp/assoc_bench/bench.py --size 512 --compress --show 1 --seed 1
```

To get "before" numbers, the pre-fix module (`git show HEAD:…/hpc_metadata_consumer.py > ~/tmp/assoc_bench/old_consumer.py`) was loaded under the real module name, and the same bench was run with `runpy`.

| Frame size | Processor | Before | After |
|---|---|---|---|
| 1024×1024 | old | ~76–95 ms | 9.0 ms |
| 1024×1024 | bounded | ~76–95 ms | 7.7 ms |
| 512×512 | old | 22.9 ms (~44 fps) | 2.9 ms (~340 fps) |
| 512×512 | bounded | 20.2 ms (~50 fps) | 3.1 ms (~320 fps) |

That's roughly 10× faster at 1 MP and 7× at 512². The gain grows with frame size.

## Lint + unit tests (on the PR branch)

```bash
ruff check src/dashpva/consumers/hpc/meta/          # All checks passed
PYTHONPATH=$PWD/src python -m pytest -q tests/unit -k "metadata or associator or compress or codec or mca"
grep -rn "tolist()},)" src/dashpva/consumers/hpc/meta/   # no matches left
```

All selected tests passed: 94 in the bounded worktree, 80 on the PR branch.

## Live detector test

The Metadata Associator was also run with the fix on two live detectors, using their DB profiles in `dashpva.db`:

- `s6lambda1` (Lambda, PV `s6lambda1:Pva1:Image`)
- `6idxrayeye` (6-ID X-ray eye camera)

Not recorded: frame rates / `processedFrameRate` before and after, frame size, and what was checked (images, HDF5 output).

## Not tested

- **No MCA bench.** The MCA associator got the same one-line change, but only the metadata consumer was timed.

## Related findings from the same session

- **MCA codec bug (separate issue):** `hpc_mca_associator.py` still sets `pvObject['codec']['name'] = ...` as a nested assignment, which can be silently lost. This is the same bug fixed for the metadata consumer on `fix/associator-codec-collector-dc`. It isn't fixed by #195.
- **Bounded processor boundary bug:** in `_samples_in_acquisition_window`, `window_start <= sample.timestamp` can count a reading in two frames' averages. Using `<` would fix it.
- Once `.tolist()` was removed, the bounded processor's averaging cost (~0.2 ms extra per frame) became negligible. That's the argument for making it the default.
