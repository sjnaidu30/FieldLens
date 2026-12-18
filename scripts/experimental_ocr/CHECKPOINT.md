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

# PARSeq Recognition Improvement — December 18, 2026

## Development benchmark results

The production PARSeq baseline was evaluated against the frozen extended
FieldLens benchmark, containing 152 unique images, of which 143 have
visible displays.

| Configuration | Exact readings | Accuracy |
|---|---:|---:|
| Original PARSeq | 83/143 | 58.04% |
| Global crop normalization | 90/143 | 62.94% |
| Confidence gate — Run 02 | 93/143 | 65.03% |
| Strict confidence gate — Run 03 | 105/143 | 73.43% |

**Measured improvement:**
- 22 additional exact readings.
- +15.38 percentage points over the original baseline.
- Zero regressions against the original predictions.
- 145/145 original predictions reproduced during A/B evaluation.

## Recognition strategy

1. Generate the original YOLO display crop.
2. Generate a content-aware crop with aspect-ratio-preserving normalization.
3. Run pretrained PARSeq on both variants.
4. Validate predictions against the numeric reading format:
   digits 0–9 and an optional decimal point.
5. Prefer the only valid candidate when the other is invalid.
6. When both valid predictions differ, select using mean token confidence.
7. Retain the original prediction on confidence ties.
8. Abstain when neither prediction is valid.
9. Canonicalize a decimal comma only when both variants independently
   produce the same decimal-comma string.

Leading zeros and decimal placement are preserved. Invalid characters are
never silently stripped.

## Run 03 output statistics

| Metric | Result |
|---|---:|
| Original predictions selected | 102 |
| Normalized predictions selected | 33 |
| Decimal-comma canonicalizations | 2 |
| Abstentions | 8 |
| Valid numeric outputs | 137 |
| No-display cases | 7 |
| Confidence comparisons | 26 |
| Invalid OCR_RESULT outputs | 0 |

## Reproducibility

Results:
`results/parseq_zero_shot/extended_162_run02/parseq_confidence_gate_run03/`

Key files:
- `confidence_gate_predictions.csv`
- `confidence_gate_report.md`

The original benchmark, source images, labels and model weights were
not modified.

## Limitations

73.43% is a development-benchmark result. The normalization and selection
policy were developed using this same cohort. It is not an independently
validated estimate of production accuracy.

Run 03 is the best experimental recognition checkpoint as of
December 18, 2026. Production integration remains subject to independent
validation.
