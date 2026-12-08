---
tags:
  - hdf5
  - nexus
  - data
---

# Data Storage and HDF5

## Ownership boundary

All actual h5py write behavior belongs to:

`src/dashpva/utils/hdf5_writer.py`

`src/dashpva/utils/hdf5_handler.py` is only a Qt `QObject` gateway. Its slots construct `HDF5Writer`, delegate saving, and translate completion callbacks into signals. Do not add dataset/group creation logic to the handler.

## Save flow

```mermaid
flowchart LR
    Reader[PVAReader caches] --> Handler[HDF5Handler Qt slot]
    Handler --> Writer[HDF5Writer]
    Settings[settings.HDF5_STRUCTURE] --> Writer
    Writer --> Temp[temporary HDF5]
    Writer --> Output[final HDF5]
```

`HDF5Writer.save_caches_to_h5()` reads acquisition caches from the associated reader and can independently control cache clearing, temporary output, final output, and an output-path override.

## NeXus layout

The static schema is `settings.HDF5_STRUCTURE`. Its central shape is:

```text
/entry                         NXentry
  /instrument                 NXinstrument
    /source                   NXsource
    /detector                 NXdetector
  /sample                     NXsample
    /geometry                 NXtransformations
    /ub_matrix                NXcollection
  /data                       NXdata
    /data                     detector signal
  /metadata
```

The writer applies NX classes, signal/default attributes, links, units, and transformation chains based on available data and effective configuration.

## Metadata normalization

The writer:

- merges frame attributes into time-series metadata,
- reverse-maps configured PV names into structured semantic paths,
- writes scan PV datasets and literal values,
- builds HKL series,
- applies axis-number and transformation metadata,
- sanitizes names used in NeXus paths.

Motor positions are written using resolved axis labels such as ETA, MU, CHI, and PHI. Raw motor PV strings are not stored as axis names; channels without a configured axis-label mapping are skipped.

## Readers and loaders

- `utils/pva_reader.py` receives live PVA data, owns caches, emits Qt-facing signals, and coordinates frame delivery.
- `utils/hdf5_loader.py` loads existing HDF5 content for viewers.
- `utils/volume_io.py` handles gridded volume persistence and metadata.
- `hdf_viewer/` and the Workbench provide different levels of interactive inspection.

## Quantitative versus preview data

Do not confuse a GUI preview with saved acquisition data. The preview path may intentionally skip or supersede frames to keep the interface responsive. Scientific caches and writer input are separate ordered structures. See [[04 - Data Pipelines]].

## Relevant tests

- `tests/unit/test_metadata_binding.py`
- `tests/unit/test_naxis_data_chain.py`
- `tests/unit/test_volume_io.py`
- `tests/unit/test_rsm_gridder_roundtrip.py`
- `tests/unit/test_reader_frame_errors.py`
- `tests/unit/test_frame_delivery.py`
- `tests/unit/test_preview_delivery.py`
