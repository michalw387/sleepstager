"""Metrics for comparing sleep staging models."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score

from sleepstager.epochs import Labels
from sleepstager.stages import Stage

CLASSES = [int(stage) for stage in Stage]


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
