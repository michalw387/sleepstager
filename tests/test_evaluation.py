import numpy as np
import pytest

from sleepstager.evaluation import score
from sleepstager.stages import Stage


def test_perfect_predictions() -> None:
    labels = np.array([0, 1, 2, 3, 4], dtype=np.int8)
    scores = score(labels, labels)
    assert scores.macro_f1 == 1
    assert scores.kappa == 1


def test_always_predicting_one_stage_scores_low() -> None:
    expected = np.array([2] * 8 + [0, 1], dtype=np.int8)
    scores = score(expected, np.full(10, 2, dtype=np.int8))
    assert scores.kappa == 0
    assert scores.f1_by_stage[Stage.N2] == pytest.approx(16 / 18)
    assert scores.macro_f1 == pytest.approx(16 / 18 / 5)


def test_confusion_matrix_has_expert_stages_in_rows() -> None:
    scores = score(np.array([1], dtype=np.int8), np.array([4], dtype=np.int8))
    assert scores.confusion[Stage.N1, Stage.REM] == 1
