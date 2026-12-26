"""Stage a recording that has no expert labels, using a saved model."""

from pathlib import Path

import joblib
from pydantic import BaseModel
from sklearn.ensemble import HistGradientBoostingClassifier

from sleepstager.epochs import (
    EPOCH_SECONDS,
    UNSCORED,
    Labels,
    RecordingError,
    load_epochs,
    load_labels,
)
from sleepstager.features import band_powers
from sleepstager.stages import Stage
from sleepstager.summary import Summary, summarise

MIN_EPOCHS = 60  # 30 minutes; sleep statistics make no sense for less


class Analysis(BaseModel):
    epoch_seconds: int = EPOCH_SECONDS
    stages: list[str]
    confidence: list[float]  # probability the model gives to the chosen stage
    expert: list[str | None] | None = None  # known only for the sample recordings
    summary: Summary
    expert_summary: Summary | None = None


def save_model(model: HistGradientBoostingClassifier, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def fill_unscored(labels: Labels) -> list[Stage]:
    """Extend the previous stage over epochs the expert did not score.

    These are mostly body movements. Counting them as wake would add awakenings.
    """
    stages: list[Stage] = []
    for label in labels:
        previous = stages[-1] if stages else Stage.WAKE
        stages.append(previous if label == UNSCORED else Stage(label))
    return stages


def analyse(recording: Path, model_path: Path, hypnogram: Path | None = None) -> Analysis:
    epochs = load_epochs(recording)
    if len(epochs) < MIN_EPOCHS:
        minutes = MIN_EPOCHS * EPOCH_SECONDS // 60
        raise RecordingError("too_short", f"The recording must be at least {minutes} minutes long")

    # Loading a joblib file can run code, so the path must only come from our configuration.
    model: HistGradientBoostingClassifier = joblib.load(model_path)
    probabilities = model.predict_proba(band_powers(epochs))
    stages = [Stage(label) for label in model.classes_[probabilities.argmax(axis=1)]]

    expert = expert_summary = None
    if hypnogram is not None:
        labels = load_labels(hypnogram, len(epochs))
        expert = [None if label == UNSCORED else Stage(label).name for label in labels]
        expert_summary = summarise(fill_unscored(labels))
    return Analysis(
        stages=[stage.name for stage in stages],
        confidence=probabilities.max(axis=1).round(3).tolist(),
        expert=expert,
        summary=summarise(stages),
        expert_summary=expert_summary,
    )
