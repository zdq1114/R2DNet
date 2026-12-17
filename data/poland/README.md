# Poland ESA manifests

`csv/esa/poland_all.csv` contains the image and ESA WorldCover coarse-label
pairs used for training. `poland_evaluation.csv` contains scenes with aligned
high-resolution references. The fields are:

```csv
scene_id,image_fn,label_fn,reference_fn,label_source
```

The Poland images contain three RGB bands. Dataset-specific label mappings,
normalization statistics, and four-class evaluation mappings are defined in
`configs/poland/poland_esa_rrg_srd.yaml`.

The manifests contain the paths used on the experiment server. Replace the
dataset-root prefix with the local Poland dataset location.
