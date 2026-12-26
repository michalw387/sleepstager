import json
from pathlib import Path

import numpy as np
import pytest

from sleepstager.epochs import UNSCORED
from sleepstager.evaluation import NightPrediction, evaluate, save_report, score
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


def night(subject: int, expected: list[int], predicted: list[int]) -> NightPrediction:
    return NightPrediction(
        subject, np.array(expected, dtype=np.int8), np.array(predicted, dtype=np.int8)
    )


SLEEP = [0] * 100 + [1] * 10 + [2] * 10 + [3] * 10 + [4] * 10 + [0] * 100


def test_mistakes_far_from_sleep_count_only_in_the_full_recording() -> None:
    predicted = SLEEP.copy()
    predicted[0] = 2
    report = evaluate([night(0, SLEEP, predicted)])
    assert report.sleep_period.macro_f1 == 1
    assert report.full_recording.macro_f1 < 1


def test_unscored_epochs_do_not_count() -> None:
    expected = SLEEP.copy()
    expected[115] = UNSCORED
    assert evaluate([night(0, expected, SLEEP)]).full_recording.macro_f1 == 1


def test_nights_of_one_person_are_scored_together() -> None:
    wrong = [0] * len(SLEEP)
    report = evaluate([night(1, SLEEP, SLEEP), night(1, SLEEP, wrong), night(2, SLEEP, SLEEP)])
    assert report.f1_by_subject.keys() == {1, 2}
    assert report.f1_by_subject[1] < report.f1_by_subject[2] == 1


def test_awakenings_error_is_the_mean_absolute_difference() -> None:
    restless = SLEEP.copy()
    restless[112] = restless[125] = 0
    report = evaluate([night(0, SLEEP, restless), night(0, SLEEP, SLEEP)])
    assert report.awakenings_error == 1


def test_results_are_saved_by_name(tmp_path: Path) -> None:
    path = tmp_path / "results" / "validation.json"
    report = evaluate([night(0, SLEEP, SLEEP)])
    save_report(path, "first", report)
    save_report(path, "second", report)
    save_report(path, "first", report, {"margin": 60})
    saved = json.loads(path.read_text())
    assert list(saved) == ["first", "second"]
    assert saved["first"]["settings"] == {"margin": 60}
    assert saved["first"]["full_recording"]["macro_f1"] == 1
