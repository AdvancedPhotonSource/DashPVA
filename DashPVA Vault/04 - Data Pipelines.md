---
tags:
  - pva
  - epics
  - pipelines
  - consumers
---

# Data Pipelines

## Transport vocabulary

- **PVA channel** — structured Process Variable Access stream, commonly NTNDArray detector data.
- **CA PV** — Channel Access scalar/array metadata source.
- **NDAttribute** — metadata attached to a detector frame.
- **pvapy HPC consumer** — processor managed by pvapy's image-processing framework.
- **Collector** — pipeline stage that distributes frames to configured consumers.

## Managed detector pipeline

```mermaid
sequenceDiagram
    participant D as Detector PVA
    participant M as Metadata PVs
    participant A as Metadata Associator
    participant C as Collector
    participant R as Analysis Consumer
    participant V as Viewer
    D->>A: NTNDArray frame
    M->>A: timestamped CA/PVA values
    A->>A: accept values within tolerance
    A->>C: frame + NDAttributes
    C->>R: distributed frame
    R->>R: decompress and compute
    R->>V: analysis output channel
```

`BaseMetaAssociator` keeps the current value for each configured metadata channel. For each frame it compares timestamps after the configured offset, converts supported values into PVA scalar/array attributes, and attaches only values inside the tolerance. Missing or stale routine metadata is counted as discarded; errors go to durable logs.

## Consumer hierarchy

### `BaseHpcProcessor`

Located at `src/dashpva/consumers/core/base_hpc.py`. It provides:

- pvapy `AdImageProcessor` integration,
- numpy/PVA type maps,
- uncompressed, LZ4, bitshuffle-LZ4, and Blosc handling,
- processing and metadata counters,
- startup announcements for the Workflow console,
- durable error logging,
- standard pvapy statistics hooks.

Subclasses implement `process(pvObject)` and update the output channel.

### `BaseMetaAssociator`

Located at `src/dashpva/consumers/core/base_meta_associator.py`. It monitors configured metadata channels and appends accepted values to frame attributes.

Implementations under `consumers/hpc/meta/` include metadata, MCA, and passthrough processors.

### `BaseAnalysisProcessor`

Located at `src/dashpva/consumers/core/base_analysis_processor.py`. It adds image state, ROI defaults, image-type detection, and NDAttribute parsing.

Implementations under `consumers/hpc/analysis/` include RSM, live RSM gridding, vectorized, and spontaneous analysis consumers.

## Preview delivery is intentionally lossy

`src/dashpva/utils/frame_delivery.py` separates GUI responsiveness from ordered scientific processing:

- `FramePacket.capture()` freezes arrays/mappings into owned immutable payloads and enforces a byte budget.
- `LatestFrame` holds one current packet and at most one pending GUI wakeup.
- Publishing a newer frame while a wakeup is pending supersedes the older preview.
- Resetting increments a stream epoch so frames from a previous channel/session are rejected.

This keeps a busy detector from flooding the Qt event queue. It does **not** promise lossless display. Ordered scan, alignment, binning, and acquisition caches remain separate and must be used for quantitative data.

## Reciprocal-space processing

The RSM path combines:

- effective HKL/geometry configuration from `settings.py`,
- detector images and associated motor/energy metadata,
- geometry conversion in `utils/rsm_geometry.py` and `utils/rsm_converter.py`,
- point selection/sampling,
- live or offline gridding in `utils/rsm_gridder.py`, `rsm_live_grid.py`, and `rsm_grid_transport.py`,
- display in HKL 3D or the Workbench.

Live gridding is stateful and therefore constrained to one analysis consumer in the Workflow UI.

## Interactive reduction chain

The area detector viewer can launch pyFAI analysis with a source PV. `PyFAIAnalysisWindow`:

- receives and decompresses images,
- applies PONI calibration and optional masks,
- performs 1D azimuthal integration,
- displays pattern and waterfall views,
- can publish reduced q/intensity/sigma data,
- can launch the phase fitter against that output.

This path favors operator interaction over headless throughput.

## Simulation paths

- `consumers/caIOC_servers/ad_sim_server_modified.py` publishes random or file-backed detector frames.
- `probe_sim_server.py` publishes a moving analytical probe with optional noise and truth PVs.
- `sim_rsm_data.py` publishes synthetic RSM-related CA records.
- `ioc_rsm_parameter.py` exposes canonical profile parameters through an IOC, in GUI or headless mode.

See [[02 - Installation and Commands]] for launch commands and [[06 - Data Storage and HDF5]] for persistence.
