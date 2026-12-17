# Vessel localization experiment

All arrays and annotations are obtained on demand from [jfloresf/sen2ms-optical](https://huggingface.co/datasets/jfloresf/sen2ms-optical/tree/878772d858d31d6a491d1ecf459b821b68377351) at revision `878772d858d31d6a491d1ecf459b821b68377351`. [images.json](images.json) and [refined_hashes.json](refined_hashes.json) are local reproducibility manifests of file identifiers and SHA-256 hashes only. The two Parquet file hashes are in [ship_boxes.py](../../oilwatch/ship_boxes.py). No source pixels, per-image annotations, third-party overlays or network weights are distributed here. Local copies and previews belong under the ignored cache and outputs directories.

## Provenance and limits

The export describes 1,553 single-class vessel boxes derived from YOLO annotations, lists MIT and includes explicit negative image records. The [Earle et al. record](https://doi.org/10.5281/zenodo.15571607) describes 1,093 boxes and lists CC BY 4.0. The relationship is unverified. Attribute the actual export separately. Do not assume its license resolves any earlier rights. Review the applicable terms before downloading or redistributing. Five-band overlaps reveal label disagreement, including US pairs 402/413 and 473/477. Only the term vessel is supported. Explicit exporter negatives still carry annotation risk.

## Local replay

Use Python 3.11 and the versions in [requirements-vision.txt](../../requirements-vision.txt). PyTorch handles the CPU models. PyArrow reads the export tables. The first run retrieves public data files from the pinned revision. No pretrained model is downloaded. A corrupt cached file raises an error. Investigate the mismatch before changing pins. Run the ship commands from the repository root with `--offline` once the cache is populated.

```sh
python -m oilwatch.ship_boxes --threads 5 --save
python -m oilwatch.ship_boxes --threads 1 --save
python -m oilwatch.refined --save
python -m oilwatch.refined --uncapped-development --save
python -m oilwatch.translation
```

- The first two commands write `outputs/ships/metrics.json` and `outputs/ships/single_thread/metrics.json` and corresponding local comparison images. Both use all 367 DEN/train patches, the 119 USA/val patches, the original cutoff and seed 421. CPU thread count is scoped to the call and restored. Both repeats under each setting agreed here, while the two settings produced different results.
- [refined.py](../../oilwatch/refined.py) reads the 1,061 pinned Danish and US patches, verifies the image-level counts and empty flags, checks for identical shifted intersections and groups them by connected component. The matched fit and calibration sets have 285 and 82 DEN/train patches. Models choose separate thresholds from 0.15 through 0.80 using only calibration F1, with ties resolved toward the larger threshold. DEN/val and USA/train are reserved after excluding components shared with other pools. The exporter’s split names are not instructions to fit on USA/train.
- `outputs/refined/metrics.json` contains the split rosters, excluded identifiers, calibration sweeps, per-patch confusion counts, exact-overlap sensitivity and model parameters. `uncapped_development.json` compares uncapped spread on development only. [translation.py](../../oilwatch/translation.py) uses the existing cache and measures development-only sensitivity to ±16 pixel shifts with all reference boxes retained.
- An earlier, unmatched run also scored the final Danish and US evaluation pools. The revised predictions did not change. The original comparator was refit on the same training and calibration groups as the revised detector. These are repeated, exploratory comparisons, with no verified prospective test.
- The original and revised CNN experiments run separately from the Rotterdam dashboard. No external box is linked to a Rotterdam vessel or to a trading position. All exact-overlap checks are limited to integral translations with at least one common nonconstant 8 × 8 pixel window. Absence of a match does not guarantee geographic or temporal independence.

See the [written analysis](../../REPORT.md) for limitations and full paired counts.
