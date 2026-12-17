# Chesapeake manifests

This directory contains the train and test CSV manifests used for Delaware,
Maryland, New York, Pennsylvania, Virginia, and West Virginia. Each row stores
an aligned NAIP image and NLCD coarse-label pair:

```csv
image_fn,label_fn
/path/to/image.tif,/path/to/nlcd.tif
```

The released files contain the absolute paths used for the paper experiments.
Replace their dataset-root prefix with the local Chesapeake installation path.
Raw imagery and labels are not included.
