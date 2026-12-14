# FieldLens Project Handoff

## Objective and current state

FieldLens reads multimeter display values from photographs. The active
development goal is to improve exact end-to-end readings while preserving
leading zeros and decimal positions. The current best experimental result is
8/40 exact readings on a provisional, manually labeled benchmark. This is not
an independently validated estimate of field accuracy.

The accepted geometry-aware experimental checkpoint is committed as
`dc4ea395d3c03c12fd2e1d863a9dc18c13e136d3` and scored 7/40. The later
grayscale-aware variant scores 8/40, preserves all seven geometry-checkpoint
correct readings, and corrects `IMG-20260705-WA0052.jpg` from `001` to `003`.
The historical production baseline remains 4/40; it is distinct from the
direct 7/40-to-8/40 experiment comparison. Neither experimental variant is
integrated into production.

## Architecture

```text
Photograph
  -> Ultralytics YOLO detector
  -> highest-confidence display box and crop
  -> 3x cubic resize, grayscale, CLAHE, bilateral filtering
  -> fixed display ROI and global Otsu threshold
  -> production digit segmentation
  -> seven-segment digit classification
  -> decimal association and reading reconstruction
```

The production CLI is `scripts/run_fieldlens.py`. It loads
`models/fieldlens/best.pt`, uses class `0` for `multimeter` and class `1` for
`display`, and defaults to detector confidence `0.25`. The display crop is
selected from display detections by confidence. Production preprocessing and
recognition are implemented under `src/fieldlens/recognition/`.

The experimental checkpoint lives under `scripts/experimental_ocr/`. The
evaluator holds detection, crop selection, preprocessing, segmentation,
decimal handling, and reading reconstruction fixed; only digit classification
differs. It defaults to the geometry classifier (7/40) and offers an isolated
`--classifier grayscale` variant (8/40). The latter samples the unenhanced
grayscale display ROI at existing candidate bounds and scores seven-segment
templates using local background contrast. It only reconsiders wide candidates
accepted as `1` by the geometry classifier's vertical-one shortcut; narrow
ones and all other geometry decisions are preserved. `production_otsu` remains
the active preprocessing mode. The rejected adaptive method is not selected.

## Repository and data

- `src/fieldlens/recognition/`: production digit segmentation and classifier.
- `scripts/run_fieldlens.py`: production end-to-end detection and OCR runner.
- `scripts/experimental_ocr/`: isolated experiments, evaluator, tests, and
  checkpoint evidence.
- `models/fieldlens/best.pt`: local trained YOLO checkpoint; SHA-256
  `0743b0cd14892242ad36196caac7c8888712cb56dc7a8c876c586df7c7965a06`.
- `data.yaml`: dataset root and class mapping.
- `dataset/images/{train,val}` and `dataset/labels/{train,val}`: local dataset.
  At handoff, the configured train split has 167 image files and 167 label
  files; validation has 42 image files and 42 label files.

Labels use YOLO rows of `class_id x_center y_center width height`, with
normalized box coordinates. The configured class IDs are `0: multimeter` and
`1: display`. Images, labels, and model weights are not part of the accepted
checkpoint commit. A sampled training annotation contains entries for both
classes; the counts above are file counts, not a separate pairing validation.

The exact-reading benchmark has 40 primary images. Its frozen manual readings
are provisional and may share historical labeling/review lineage. The
comparison file SHA-256 is
`04c25545198e1904eb61d2a9e44dfb10c8e4fa54eb904a8810fcd0c29e59693a`. The
benchmark manifest SHA-256 is
`fd924d3170a6bce1085c575064f1db46d1ea81d4c00b6ce8286862d2b9c9ff9f`.
Evaluation requires those local inputs and the model checkpoint.

## Production and experimental results

- Saved production baseline: 4/40 exact readings.
- Experimental OCR v2: 0/40; rejected.
- Initial geometry classifier: 4/40, with two corrections and two regressions
  against the saved baseline.
- Revised geometry classifier: 7/40, preserving all four saved-baseline
  exact readings and adding three.
- Gaussian background normalization plus local adaptive thresholding: 0/40
  in two identical full runs; it regressed all seven checkpoint-correct
  readings and remains rejected.

The revised checkpoint report assigns five failures to detection, 20 to
candidate-count mismatch, and eight to decoding. Candidate-count mismatch is
only a stage-assignment proxy; it does not prove segmentation is the cause for
each image. Do not treat these categories as a verified root-cause census.

Reproduce the accepted grayscale-aware checkpoint from the repository root,
using a fresh output directory:

```powershell
python -m scripts.experimental_ocr.evaluate_geometry_classifier `
  --classifier grayscale `
  --output-dir scripts/experimental_ocr/evaluation_outputs/grayscale_aware_reproduction
```

The canonical grayscale run's per-image comparison and input hashes are under
`scripts/experimental_ocr/evaluation_outputs/grayscale_aware_run_1/`. A second
full run in `grayscale_aware_run_2/` produced byte-identical comparison,
report, and input-hash files. The preceding 7/40 geometry checkpoint's
per-image comparison is under
`scripts/experimental_ocr/evaluation_outputs/geometry_boundary_fix_run_1/`.

## Known issues and blockers

- The provisional benchmark remains small and is not independent ground
  truth.
- Detection misses, merged or fragmented candidates, and digit decoding
  errors remain. Candidate counts alone do not identify their underlying
  cause.
- The grayscale experiment does not fix known zero-versus-eight cases whose
  existing segmentation merges several digits into one candidate. Their
  predictions remain unchanged; more segmentation evidence is needed.
- In `03_07_2026_04_09_40_PM.jpg`, three visible digits are represented by one
  broad candidate with a shallow projection valley. The observed Otsu
  threshold was 126 and about 74% of the ROI was dark foreground. The
  background-normalization/adaptive-threshold attempt did not produce a
  reliable correction; it reduced overall exact accuracy to 0/40.
- Full evaluation is not reproducible from the commit alone because the model,
  dataset images, and benchmark inputs are local and uncommitted.

## Git and authorship state

- Branch: `copilot/ocr-bounds-alignment`.
- Configured author: `sjnaidu30 <sjnaidu30@gmail.com>`.
- The grayscale-aware checkpoint is committed on this branch with its
  classifier, evaluator option, focused regression tests, project records,
  registry entry, and one canonical run's per-image and input-hash evidence.
  The duplicate run, models, dataset images, and unrelated experiments were
  not included; nothing was pushed.
- Other pre-existing untracked files and directories remain outside that
  commit. Do not stage unrelated outputs, model weights, or dataset files.

## Next task

Preserve the accepted 8/40 grayscale-aware checkpoint and all eight correct
readings. Select the next experiment only from a confirmed remaining failure
mechanism in the saved per-image evidence. Do not revisit rejected adaptive
thresholding, seam splitting, joint decoding, or orientation normalization.
Any later experiment must change one stage only, preserve the current correct
readings, run the full benchmark twice into fresh directories, and remain
experimental unless explicitly approved.
