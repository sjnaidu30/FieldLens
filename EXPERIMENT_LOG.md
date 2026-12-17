# FieldLens Experiment Log

The benchmark contains 40 primary photographs with provisional manual
readings. Exact accuracy is an engineering comparison metric, not an
independently validated real-world accuracy estimate. Dates and source
revisions are marked `UNKNOWN` where the available run records do not establish
them.

## 1. Saved production baseline

- **Hypothesis / purpose:** Establish the existing end-to-end OCR result as a
  comparator.
- **Modification:** None; used saved production predictions and frozen
  comparison data.
- **Result:** 4/40 exact readings.
- **Stage evidence:** The later v2 report assigns five cases to detection, 21
  to candidate-count mismatch, and ten to decoding for the saved baseline.
  Candidate-count mismatch is a proxy, not proof of segmentation failure.
- **Tests / reproducibility:** No distinct baseline test or repeated-run
  record is available.
- **Decision:** Preserve as the production comparison baseline.

## 2. Experimental OCR v2

- **Hypothesis:** Adaptive foreground selection, profile-based segmentation,
  and ambiguity-aware template matching could address variability in display
  images.
- **Modification:** Added an isolated end-to-end experimental pipeline with
  adaptive threshold polarities, component filtering, horizontal-band
  estimation, smoothed vertical projections, candidate normalization, and
  template scoring.
- **Result:** 0/40 exact readings versus the saved baseline's 4/40. The report
  assigns five detection failures, 33 candidate-count mismatch failures, and
  two decoding failures.
- **Regressions:** All four saved-baseline exact readings were incorrect:
  `1000340931.jpg`, `16593.jpg`, `EN (2).jpg`, and
  `IMG-20260603-WA0022.jpg`.
- **Tests / reproducibility:** No reliable test-pass count or repeated-run
  comparison is recorded.
- **Decision:** Reject; keep the experiment isolated from production.

## 3. Initial geometry classifier

- **Hypothesis:** Spatial segment evidence and aspect-preserving candidate
  normalization would better represent seven-segment digits than fixed
  occupancy windows alone.
- **Modification:** Added an isolated geometry-aware experimental classifier.
- **Result:** 4/40 exact readings.
- **Corrections:** `1000500639.jpg` and `NE-B-63956.jpeg`.
- **Regressions:** `EN (2).jpg` and `IMG-20260603-WA0022.jpg`.
- **Tests:** 11 focused tests passed; the benchmark acceptance requirement
  failed because two saved-baseline exact readings regressed.
- **Decision:** Do not accept this version; investigate the four disagreements.

## 4. Four-image disagreement investigation and revised geometry classifier

- **Hypothesis:** The candidate-level disagreements were related to boundary
  candidates and narrow-fragment reconciliation rather than a need to change
  preprocessing or segmentation.
- **Modification:** Added a conservative boundary fallback and aligned
  rejected narrow-fragment handling with existing reconstruction behavior.
  The change remained in the experimental classifier.
- **Result:** 7/40 exact readings. The three improvements over the saved
  baseline were `1000500639.jpg`, `1719296052453.jpeg`, and
  `NE-B-63956.jpeg`. All four saved-baseline exact readings were preserved;
  no baseline regressions were recorded.
- **Tests / reproducibility:** 23 tests passed at checkpoint acceptance. Two
  full evaluations produced identical results.
- **Decision:** Accept as the experimental checkpoint only; do not integrate
  into production.
- **Evidence:** `scripts/experimental_ocr/evaluation_outputs/geometry_boundary_fix_run_1/`
  and `scripts/experimental_ocr/CHECKPOINT.md`.

## 5. Merged-digit segmentation investigation

- **Hypothesis:** A geometrically constrained seam might split adjacent
  digits when vertical projection valleys are shallow.
- **Evidence:** In `03_07_2026_04_09_40_PM.jpg`, three visible digits form one
  broad candidate and the vertical projection valley is shallow. The
  production Otsu mask used threshold 126 and classified about 74% of the ROI
  as dark foreground.
- **Modification / result:** No accepted splitter was added. The existing
  evidence did not establish a reliable separator, and the adaptive
  preprocessing attempt did not resolve this case. No full benchmark result
  is attributed to a segmentation-only implementation.
- **Tests / reproducibility:** Not run for a splitter implementation; none was
  accepted.
- **Decision:** Do not fabricate a split. More direct grayscale-to-mask
  evidence is required before changing segmentation.

## 6. Gaussian background normalization and local adaptive threshold

- **Hypothesis:** Normalize the display background, then apply local adaptive
  thresholding to avoid Otsu foreground flooding while retaining thin digit
  strokes.
- **Modification:** Added an optional experimental foreground method. The
  committed evaluator was restored to its `production_otsu`-only path; the
  alternative remains local and is not the active default.
- **Result:** 0/40 exact readings in each of two full runs, compared with the
  accepted 7/40 checkpoint. The method regressed all seven checkpoint-correct
  images:
  `1000340931.jpg`, `1000500639.jpg`, `16593.jpg`,
  `1719296052453.jpeg`, `EN (2).jpg`, `IMG-20260603-WA0022.jpg`, and
  `NE-B-63956.jpeg`.
- **Tests / reproducibility:** The two runs' reports, input-hash manifests,
  and per-image comparison CSVs are byte-identical. No experiment-specific
  test count is asserted here.
- **Decision:** Reject. Do not make this the default or integrate it.
- **Evidence:** `scripts/experimental_ocr/evaluation_outputs/background_normalized_adaptive_run_1/`
  and `.../background_normalized_adaptive_run_2/`.

## 7. Original-grayscale segment evidence

- **Date / source state:** 2026-12-14; evaluated from the working tree based
  on `dc4ea395d3c03c12fd2e1d863a9dc18c13e136d3`.
- **Hypothesis:** For wide candidates that the geometry classifier's
  vertical-one shortcut calls `1`, local grayscale contrast at seven segment
  positions may distinguish a real seven-segment digit from a narrow-one
  shape cue.
- **Modification:** Added an isolated grayscale classifier option to the
  experimental evaluator. It maps each existing candidate bound to the
  unenhanced grayscale display ROI, estimates each segment's local background
  from a surrounding ring, and compares normalized active and inactive
  evidence against all ten digit templates. It is considered only for
  geometry results tagged `geometry:vertical-one` with aspect ratio above
  `0.30`; narrow ones and all other geometry decisions remain unchanged.
  Candidate template cost must be at most `0.42`, with a best-to-runner-up
  margin of at least `0.05`. Default evaluator mode remains `geometry`.
- **Representative evidence:** For the final candidate in
  `IMG-20260705-WA0052.jpg`, the geometry result was `1`; grayscale evidence
  was `a=1.000, b=0.369, c=0.315, d=0.943, e=0.126, f=0.064, g=0.766`.
  The selected template was `3`, with cost `0.25671` and margin `0.05379`.
  The full reading changed from the accepted checkpoint's `001` to `003`.
- **Result:** 8/40 exact readings, compared directly with the accepted
  geometry checkpoint's 7/40. `IMG-20260705-WA0052.jpg` was the one new exact
  reading. All seven prior exact readings were preserved; no checkpoint
  regressions were observed. The historical production baseline remains
  4/40 and is a separate comparison.
- **Other cases:** The known zero-versus-eight failures with merged
  multi-digit candidates were unchanged; this classifier does not alter
  segmentation.
- **Tests / reproducibility:** 38 experimental OCR tests passed. Two complete
  40-image runs had byte-identical `per_image_comparison.csv`,
  `evaluation_report.md`, and `input_hashes.json`. Canonical run 1 comparison
  SHA-256:
  `8c06f718216acb025f2177b4b878ca0eb4845835f93b7d05ec4234c3b9ea5f51`.
  Its input-hash manifest SHA-256:
  `f79094bde76f12945da8840d03a4156d92b5a77af58d0f59b9ed9717b040e379`.
- **Decision:** Accept as the best experimental checkpoint. Do not integrate
  into production without separate approval.
- **Canonical evidence:** `scripts/experimental_ocr/evaluation_outputs/grayscale_aware_run_1/per_image_comparison.csv`
  and `input_hashes.json`. Run 2 remains available locally at
  `scripts/experimental_ocr/evaluation_outputs/grayscale_aware_run_2/`; its
  duplicate outputs are not part of the checkpoint commit.

## Current decision

The best experimental checkpoint is 8/40 using the optional grayscale-aware
classifier, with all eight exact readings preserved in its two deterministic
runs. Production remains unchanged at the 4/40 historical baseline. The next
experiment should target a confirmed remaining failure mechanism without
revisiting rejected adaptive preprocessing, seam splitting, joint decoding,
or orientation normalization.
