# paths.json skipped from public bundle

The original `paths.json` (~51 MB) lists the 391,374 image paths used for the
224 px-resolution-control extraction (Tab. S18). It exceeds the <10 MB
per-file rule of the public bundle.

Reconstruction: re-derive from the `Ensemble_Fishes_Dataset/` image tree using
`metadata/species_taxonomy_table.csv` joined with the per-species image folders.
The script `scripts/python/extract_dinov3_7b_224px_v1.1.py` regenerates this
list automatically from the dataset root.
