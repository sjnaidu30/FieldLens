# Accepted experimental OCR checkpoint

The active experimental checkpoint is the geometry-aware seven-segment
classifier evaluated at 7/40 exact readings on the provisional 40-image set.
It preserves the four exact readings from the saved production baseline and
adds three exact readings. It is not integrated into production.

## Reproduction

Run from the repository root with the existing environment, YOLO weights,
validation images, and frozen benchmark comparison file:

```powershell
python -m scripts.experimental_ocr.evaluate_geometry_classifier `
  --output-dir scripts/experimental_ocr/evaluation_outputs/geometry_run_new
```

The output directory must be new. The evaluator keeps YOLO detection and crop
selection, `production_otsu` preprocessing, production segmentation, decimal
handling, and reading reconstruction fixed. Only digit classification is
compared. The classifier implementation is in `geometry_classifier.py`;
`recognition.py` supplies aspect-preserving candidate normalization.

The committed reference evidence is in
`evaluation_outputs/geometry_boundary_fix_run_1/`: the report, per-image
comparison, and input hashes. A second run produced identical output files.
The benchmark uses provisional manual readings and is not an independently
verified accuracy estimate.

## Rejected preprocessing experiment

Gaussian background normalization followed by local adaptive thresholding
scored 0/40 in two identical full runs and regressed all seven checkpoint-correct
images. It is not part of this checkpoint and must not become the default.
