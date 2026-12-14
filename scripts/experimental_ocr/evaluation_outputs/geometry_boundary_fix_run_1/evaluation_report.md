# Geometry classifier evaluation

The frozen manual readings are provisional labels; this report does not treat them as independently verified ground truth.

- Primary images evaluated: 40
- Saved baseline exact readings: 4/40
- Same-run production exact readings: 4/40
- Experimental exact readings: 7/40
- Experimental detection failures: 5
- Experimental segmentation-count failures: 20
- Experimental decoding failures: 8
- Experimental correct readings: 7
- Leading-zero cases preserved: 21/36
- Decimal readings exact: 1/2
- Improvements over saved baseline: 1000500639.jpg, 1719296052453.jpeg, NE-B-63956.jpeg
- Regressions against saved baseline: none
- Regressions against same-run production: none

All predictions use the same YOLO detections, display crops, preprocessing, segmentation, and decimal handling; only the digit classifier differs.
