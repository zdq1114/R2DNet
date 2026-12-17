# R2DNet: Learning High-Resolution Land Cover From Coarse Labels Through Reliable Region Diffusion

R2DNet is a weakly supervised semantic segmentation pipeline for refining coarse land-cover labels with high-resolution remote-sensing imagery. 

![R2DNet framework](assets/framework.png)

- a resolution-preserving (RP) segmentation network;
- offline reliable region generation (RRG) from FastSLIC partitions and
  global single-nearest-neighbor spectral consistency;
- online semantic region diffusion (SRD) during training


## Project layout 

```text
configs/                 Common settings and dataset configurations
data/                    CSV manifests and dataset notes
scripts/preprocessing/   Offline global RRG cache generation
scripts/training/        R2DNet training entry point
scripts/testing/         Sliding-window inference and evaluation
scripts/tools/           Metric summarization
src/r2dnet/              Model, RRG, SRD, training, and inference code
tests/                    Core regression tests
```

## Installation

Python 3.10 or newer is required. Create or activate a Python environment,
then install the dependencies listed in `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

The entry-point scripts add the local `src` directory to `PYTHONPATH`, so an
editable/developer installation of this repository is not required.

## Datasets

R2DNet is evaluated on three high-resolution land-cover datasets. Each
protocol contains high-resolution imagery, a spatially aligned coarse label
used for weak supervision, and a high-resolution reference used only for
evaluation. Raw rasters are not redistributed in this repository. Download
the source data and update the paths in the CSV manifests before running the
preprocessing, training, or testing scripts.

### Chesapeake

![Chesapeake dataset examples](assets/chesapeake.png)

The Chesapeake protocol pairs four-band NAIP imagery with NLCD coarse labels
and high-resolution Chesapeake Conservancy land-cover references. Experiments
are provided for Delaware (DE), Maryland (MD), New York (NY), Pennsylvania
(PA), Virginia (VA), and West Virginia (WV).

- **High-resolution imagery:** NAIP RGB-NIR aerial imagery.
- **Weak supervision:** NLCD land-cover labels.
- **Evaluation reference:** Chesapeake Conservancy high-resolution labels.
- **Download:** [Chesapeake Land Cover on LILA BC](https://lila.science/datasets/chesapeakelandcover).

### Poland

![Poland dataset examples](assets/poland.png)

The Poland protocol uses three-band RGB imagery, ESA WorldCover as coarse
supervision, and aligned high-resolution land-cover references. The network
is trained on the native ESA WorldCover classes; the common four-class mapping
is applied only during evaluation.

- **High-resolution imagery:** RGB aerial or satellite image tiles.
- **Weak supervision:** ESA WorldCover labels.
- **Evaluation reference:** aligned high-resolution land-cover labels.
- **Download:** [Poland dataset](https://drive.google.com/file/d/1qz1r5IQ-bkpUJN52GeGwvCFcbsaRu1Gs/view?usp=sharing).

### France

![France dataset examples](assets/france.png)

The France protocol is constructed from FLAIR imagery and reference masks.
Each source image contains RGB, NIR, and DSM bands; R2DNet reads the first four
RGB-NIR bands and excludes DSM. ESA WorldCover 2021 provides the coarse weak
supervision.

- **High-resolution imagery:** FLAIR RGB-NIR aerial imagery.
- **Weak supervision:** ESA WorldCover 2021 labels.
- **Evaluation reference:** FLAIR high-resolution land-cover masks.
- **Download:** [FLAIR](https://ignf.github.io/FLAIR/) and [ESA WorldCover](https://esa-worldcover.org/).

## Data manifests

The code reads GeoTIFF paths from CSV manifests. Two schemas are supported:

```csv
image_fn,label_fn
/path/to/image.tif,/path/to/coarse_label.tif
```

or, when an aligned high-resolution reference is available:

```csv
scene_id,image_fn,label_fn,reference_fn,label_source
scene_001,/path/image.tif,/path/coarse.tif,/path/reference.tif,source_name
```

The included manifests record the paths used for the paper experiments. Edit
the paths to match the local dataset locations before training. Raw imagery
and labels are not distributed by this repository.

Configuration files are intentionally flat. `configs/_base.yaml` contains
dataset-independent R2DNet, FastSLIC, SRD, and optimizer settings. Each
`*_rrg_srd.yaml` contains the complete dataset-dependent protocol, including
paths, chip sampling, bands, normalization, class definitions, label mappings,
RRG cache location, and output directory.

## Offline RRG cache

Build the global FastSLIC reliable-region cache before training. For example,
for Chesapeake NY:

```bash
python scripts/preprocessing/build_rrg_cache.py \
  --config configs/chesapeake/chesapeake_ny_rrg_srd.yaml \
  --output-dir outputs/rrg_cache/chesapeake/ny/fastslic_global_1nn \
  --device cpu \
  --partition-size 256 \
  --segment-batch-size 16 \
  --region-workers 8 \
  --skip-visualization
```

Use the `rrg_cache_dir` specified by the selected YAML configuration as the
cache output directory.

## Training

```bash
python scripts/training/train.py \
  --config configs/chesapeake/chesapeake_ny_rrg_srd.yaml
```

Equivalent final configurations are provided for all released protocols.
Checkpoints are written every 20 epochs and at epoch 100 according to the
configuration.

Resume training with:

```bash
python scripts/training/train.py \
  --config configs/chesapeake/chesapeake_ny_rrg_srd.yaml \
  --resume outputs/chesapeake/ny/r2dnet/epoch_0060.pth
```

## Inference and evaluation

```bash
python scripts/testing/test.py \
  --config configs/chesapeake/chesapeake_ny_rrg_srd.yaml \
  --checkpoint outputs/chesapeake/ny/r2dnet/epoch_0100.pth \
  --input data/chesapeake/csv/Chesapeake_ny_test.csv \
  --batch-size 32
```

When `--output-dir` is omitted, predictions are saved under
`<train.output_dir>/infer`. The test script writes native-class predictions,
four-class products, per-scene metrics, and an aggregate metric report.

## Metric summary

```bash
python scripts/tools/summarize_inference_metrics.py \
  outputs/chesapeake/ny/r2dnet/infer \
  --names R2DNet \
  --no-show-scenes
```

## Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -p 'test_*.py' -v
```

## License

No license has been selected yet. Add the intended license before publishing
the repository.
