# Data

`python scripts/download_data.py` downloads the public **Pothole Detection v4** dataset
(90 road images with pothole polygons, Roboflow Universe, **CC BY 4.0**) from its Hugging Face mirror
`keremberke/pothole-segmentation` into `data/raw/`.

`scripts/train.py` pools the original 80/5/5 split and re-splits it reproducibly (seed 42) into
**62 train / 14 val / 14 test** images, so the test set is big enough to report meaningful metrics.

Use your own data: export any dataset in COCO segmentation format into `data/raw/<split>/` (images +
`_annotations.coco.json`) and run the same scripts. Nothing else changes.

Attribution: "Pothole Detection Dataset", Roboflow Universe (imacs-pothole-detection-wo8mu), CC BY 4.0.
