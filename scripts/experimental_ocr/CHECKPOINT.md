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

# PARSeq Fine-Tuned Regression Evaluation — December 22, 2026

## Evaluation setup

A 40-image recognizer-only regression cohort was evaluated using three
checkpoints:
- Original pretrained PARSeq.
- Fine-tuned BEST checkpoint (epoch 1, step 196).
- Fine-tuned SWA checkpoint (`last.ckpt`).

The evaluation compared raw decoding with numeric-constrained decoding
for the fine-tuned checkpoints. The numeric output alphabet was restricted
to digits 0–9, the decimal point, and EOS.

### Crop provenance

The evaluation used a mixed crop-source strategy:
- 35 images used the existing YOLO display bounding boxes.
- 5 images from the `100089` family used manually reviewed display boxes.

The five manual corrections were stored separately in:
`results/100089_manual_bbox_corrections.csv`

The CSV stores bounding boxes as pixel coordinates in the original images.
These corrections are applied only by the regression evaluator; they are
not converted into or written back as YOLO training labels.

Original YOLO annotation files and training data were not modified.
The evaluator records `crop_source`, crop width, and crop height for
each image.

## Results

| Configuration | Exact matches | Exact accuracy | CER | Format validity |
|---|---:|---:|---:|---:|
| Pretrained raw | 33/40 | 82.50% | 7.38% | 92.50% |
| BEST raw | 35/40 | 87.50% | 4.92% | 97.50% |
| BEST constrained | 35/40 | 87.50% | 4.92% | 100.00% |
| SWA raw | 38/40 | 95.00% | 1.64% | 97.50% |
| SWA constrained | 39/40 | 97.50% | 0.82% | 100.00% |

SWA constrained decoding achieved:
- 39/40 exact readings.
- 0.82% character error rate.
- 40/40 format-valid predictions.
- 2/2 exact decimal readings.
- 37/38 exact integer readings.

## Error analysis

The only remaining SWA-constrained mismatch was:

| Image | Ground truth | Prediction |
|---|---:|---:|
| `03_07_2026_05_17_32_PM (1).jpg` | 004 | 009 |

All evaluated fine-tuned configurations predicted `009` for this image.
Numeric constraints did not correct the visual recognition error.

All five manually corrected `100089` images were recognized exactly
as `000` by the pretrained raw, BEST constrained, and SWA raw/constrained
configurations.

## Reproducibility

Evaluator:
`scripts/experimental_ocr/evaluate_parseq_gt_regression.py`

Manual correction record:
`results/100089_manual_bbox_corrections.csv`

Results:
`results/parseq_gt_regression_2026-12-22_run03/`

Output files:
- `predictions.csv`
- `summary.json`

The evaluation used the existing BEST and SWA checkpoints without
retraining or modifying model weights.

## Limitations

The 40-image cohort has been used in previous OCR experiments and is
not an untouched independent test set.

This is a recognizer-only evaluation on supplied display crops, not
an end-to-end measurement of YOLO detection plus OCR accuracy.
Because five images use manually corrected boxes, the result must
not be presented as fully automatic pipeline accuracy.

The 97.50% result is a regression-cohort result under the documented
mixed crop-source setup. Independent validation is still required
before claiming production accuracy.
