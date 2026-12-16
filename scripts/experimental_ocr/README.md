# Experimental OCR v2

This package is isolated from the production pipeline. It reuses the existing
YOLO checkpoint, display class ID, seven-segment digit templates, and saved
baseline predictions; it does not change production modules, weights, images,
labels, or historical result files.

## Algorithm

1. Apply CLAHE, bilateral/median noise suppression, and adaptive Gaussian
   thresholding to both foreground polarities. Select the polarity with a
   plausible foreground ratio and tall-component structure.
2. Filter tiny connected components, estimate the display digit band from the
   horizontal foreground profile, and build a smoothed, height-normalized
   vertical profile. Bridge only scale-relative small gaps; split wide runs
   at sufficiently deep projection valleys. Do not prescribe a three-digit
   count.
3. Normalize each proposed region with aspect ratio preserved and padding.
   Measure the existing seven-segment geometry at nearby spatial offsets,
   score all ten known patterns, and reject weak or ambiguous matches instead
   of forcing the nearest digit. A narrow `1` requires both a slender aspect
   ratio and sustained vertical support in the upper and lower halves, with
   vertical runs substantially longer than horizontal runs; width alone
   cannot trigger the classification.
   When a candidate touches the preprocessed ROI boundary and disagrees with
   the production classifier, retain a recognized production result or reject
   the unsupported geometry result. Rejected narrow fragments use the
   production pipeline's existing fragment-discard rule during reconstruction.
4. Detect compact lower-band decimal components separately from digit
   proposals and associate a unique point with the preceding candidate.
   Keep original digit strings and leading zeros during reconstruction.

## Evaluation

Run from the repository root:

```powershell
python -m scripts.experimental_ocr.evaluate
```

The evaluator uses the 40 primary candidates in the benchmark manifest and
processes the two uncertain images into a separate diagnostic CSV. The default
output directory is `scripts/experimental_ocr/evaluation_outputs`; it refuses
to overwrite it. Use `--output-dir` for a new, non-existing directory beneath
`scripts/experimental_ocr`.

All inference and generated evaluation artifacts remain within this
experimental area. The historical prediction CSV is read-only and serves as
the old-algorithm baseline.

Run focused synthetic tests with:

```powershell
python -m unittest scripts.experimental_ocr.tests.test_experimental_ocr
```

Evaluate the isolated geometry classifier against production on identical
detections, crops, preprocessing, segmentation, and decimal handling:

```powershell
python -m scripts.experimental_ocr.evaluate_geometry_classifier `
  --output-dir scripts/experimental_ocr/evaluation_outputs/geometry_run_new
```

The evaluator requires a new output directory and refuses to overwrite an
existing one. Its per-image CSV includes the saved baseline, same-run
production, and experimental predictions, plus candidate-level diagnostics
and input hashes. To check repeatability, run the command again with a distinct
directory and compare generated file hashes.

The background-normalized mode is a rejected experiment: its two reproducible
40-image runs scored 0/40 and regressed all seven readings from the accepted
checkpoint. Keep `production_otsu` as the active default; do not promote this
mode. Its implementation and output are retained locally for historical
analysis, but it is not selectable through the accepted checkpoint evaluator.

Threshold and geometry constants are general-purpose initial settings, not
validated performance claims. The benchmark is provisional and must not be
used to tune this implementation.
