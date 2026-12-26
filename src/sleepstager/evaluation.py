"""Metrics for comparing sleep staging models."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score

from sleepstager.analysis import fill_unscored
from sleepstager.epochs import UNSCORED, Labels, sleep_window
from sleepstager.stages import Stage
from sleepstager.summary import summarise

CLASSES = [int(stage) for stage in Stage]
DEFAULT_RESULTS = Path("results/validation.json")


@dataclass(frozen=True)
class Scores:
    macro_f1: float
    kappa: float
    f1_by_stage: dict[Stage, float]
    confusion: NDArray[np.int64]  # rows: expert, columns: model


def score(expected: Labels, predicted: Labels) -> Scores:
    """Compare predictions with expert labels. Every stage counts equally in macro F1."""
    by_stage = f1_score(expected, predicted, labels=CLASSES, average=None, zero_division=0)
    return Scores(
        macro_f1=float(by_stage.mean()),
        kappa=float(cohen_kappa_score(expected, predicted, labels=CLASSES)),
        f1_by_stage={stage: float(by_stage[stage]) for stage in Stage},
        confusion=confusion_matrix(expected, predicted, labels=CLASSES),
    )


def format_scores(name: str, scores: Scores) -> str:
    stages = "  ".join(f"{stage.name} {f1:.2f}" for stage, f1 in scores.f1_by_stage.items())
    return f"{name:<30} macro F1 {scores.macro_f1:.3f}  kappa {scores.kappa:.3f}  |  {stages}"


@dataclass(frozen=True)
class NightPrediction:
    """Expert labels and predictions for every epoch of a full recording."""

    subject: int
    expected: Labels
    predicted: Labels


@dataclass(frozen=True)
class Report:
    """How one model did on a set of nights. The same for every model, so they can be compared."""

    sleep_period: Scores
    full_recording: Scores
    f1_by_subject: dict[int, float]  # macro F1 in the sleep period
    awakenings_error: float  # mean absolute difference per night


def _score_nights(nights: Sequence[NightPrediction], sleep_only: bool) -> Scores:
    windows = [sleep_window(n.expected) if sleep_only else slice(None) for n in nights]
    expected = np.concatenate([n.expected[w] for n, w in zip(nights, windows, strict=True)])
    predicted = np.concatenate([n.predicted[w] for n, w in zip(nights, windows, strict=True)])
    scored = expected != UNSCORED
    return score(expected[scored], predicted[scored])


def _awakenings(labels: Labels) -> int:
    return summarise(fill_unscored(labels)).awakenings


def evaluate(nights: Sequence[NightPrediction]) -> Report:
    return Report(
        sleep_period=_score_nights(nights, sleep_only=True),
        full_recording=_score_nights(nights, sleep_only=False),
        f1_by_subject={
            subject: _score_nights([n for n in nights if n.subject == subject], True).macro_f1
            for subject in sorted({n.subject for n in nights})
        },
        awakenings_error=float(
            np.mean([abs(_awakenings(n.predicted) - _awakenings(n.expected)) for n in nights])
        ),
    )


def format_report(name: str, report: Report) -> str:
    subjects = list(report.f1_by_subject.values())
    return "\n".join(
        [
            format_scores(f"{name}, sleep period", report.sleep_period),
            format_scores(f"{name}, full recording", report.full_recording),
            f"  by subject: {min(subjects):.3f} to {max(subjects):.3f}, sd {np.std(subjects):.3f};"
            f" awakenings off by {report.awakenings_error:.1f} per night",
        ]
    )


def _scores_to_json(scores: Scores) -> dict[str, Any]:
    return {
        "macro_f1": round(scores.macro_f1, 4),
        "kappa": round(scores.kappa, 4),
        "f1_by_stage": {stage.name: round(f1, 4) for stage, f1 in scores.f1_by_stage.items()},
        "confusion": scores.confusion.tolist(),
    }


def save_report(
    path: Path, name: str, report: Report, settings: Mapping[str, Any] | None = None
) -> None:
    """Add a model to the results file, replacing its earlier result."""
    results = json.loads(path.read_text()) if path.exists() else {}
    results[name] = {
        "settings": dict(settings or {}),
        "sleep_period": _scores_to_json(report.sleep_period),
        "full_recording": _scores_to_json(report.full_recording),
        "f1_by_subject": {str(s): round(f1, 4) for s, f1 in report.f1_by_subject.items()},
        "awakenings_error": round(report.awakenings_error, 2),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2) + "\n")
