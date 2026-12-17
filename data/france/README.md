# France manifest

`csv/france_all.csv` indexes the 150 FLAIR mosaic triplets used in the
paper. Each triplet contains a five-band RGB+NIR+DSM image, an ESA WorldCover
coarse label, and an aligned FLAIR reference. R2DNet reads bands 1--4 and does
not use DSM.

The manifest fields are:

```csv
scene_id,image_fn,label_fn,reference_fn,label_source
```

The included CSV contains the paths used on the experiment server. Replace
the dataset-root prefix with the local France location. Raw rasters are
not included.
