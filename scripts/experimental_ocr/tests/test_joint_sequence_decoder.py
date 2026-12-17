import unittest

import numpy as np

from scripts.experimental_ocr.joint_sequence_decoder import (
    SequenceHypothesis,
    _ReconstructionEvidence,
    _rasterize_sequence,
    _score_reconstruction,
)


class JointSequenceReconstructionTests(unittest.TestCase):
    def _hypothesis(
        self,
        reading: str,
        positions: tuple[int, ...],
        target_gap: int = 10,
    ) -> SequenceHypothesis:
        cell_width = 60
        band = (0, 100)
        return SequenceHypothesis(
            reading,
            0.0,
            tuple((x, x + cell_width) for x in positions),
            tuple(0.0 for _ in reading),
            band,
            cell_width,
            target_gap,
            0.0,
            0.0,
            1.0,
            1.0,
            0.0,
        )

    def _evidence(
        self,
        hypothesis: SequenceHypothesis,
        image_width: int,
    ) -> _ReconstructionEvidence:
        mask, _ = _rasterize_sequence(
            hypothesis.reading,
            hypothesis.digit_bounds,
            hypothesis.band,
            hypothesis.cell_width,
            image_width,
        )
        return _ReconstructionEvidence(mask, float(np.sum(mask)))

    def test_perfect_reconstruction_is_normalized_across_digit_counts(self) -> None:
        one = self._hypothesis("0", (0,))
        three = self._hypothesis("000", (0, 70, 140))

        one_score = _score_reconstruction(
            one,
            self._evidence(one, 80),
        )
        three_score = _score_reconstruction(
            three,
            self._evidence(three, 220),
        )

        self.assertAlmostEqual(one_score.normalized_score, 1.0)
        self.assertAlmostEqual(three_score.normalized_score, 1.0)

    def test_unsupported_additional_cell_reduces_complete_sequence_score(self) -> None:
        supported = self._hypothesis("000", (0, 70, 140))
        extra_cell = self._hypothesis("0000", (0, 70, 140, 210))
        evidence = self._evidence(supported, 290)

        supported_score = _score_reconstruction(supported, evidence)
        extra_cell_score = _score_reconstruction(extra_cell, evidence)

        self.assertLess(extra_cell_score.normalized_score, supported_score.normalized_score)
        self.assertAlmostEqual(extra_cell_score.unsupported_cell_fraction, 0.25)

    def test_unexplained_foreground_reduces_recall(self) -> None:
        hypothesis = self._hypothesis("0", (0,))
        foreground = self._evidence(hypothesis, 120).foreground.copy()
        foreground[0:10, 100:110] = 1.0
        evidence = _ReconstructionEvidence(foreground, float(np.sum(foreground)))

        score = _score_reconstruction(hypothesis, evidence)

        self.assertLess(score.foreground_recall, 1.0)
        self.assertGreater(score.unexplained_foreground_fraction, 0.0)

    def test_inconsistent_interdigit_spacing_reduces_score(self) -> None:
        regular = self._hypothesis("00", (0, 70))
        irregular = self._hypothesis("00", (0, 90))

        regular_score = _score_reconstruction(
            regular,
            self._evidence(regular, 170),
        )
        irregular_score = _score_reconstruction(
            irregular,
            self._evidence(irregular, 190),
        )

        self.assertLess(irregular_score.spacing_consistency, regular_score.spacing_consistency)
        self.assertLess(irregular_score.normalized_score, regular_score.normalized_score)


if __name__ == "__main__":
    unittest.main()
