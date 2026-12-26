"""Stage a recording that has no expert labels, using a saved model."""

from pathlib import Path

import numpy as np
import onnxruntime
from numpy.typing import NDArray
from pydantic import BaseModel

from sleepstager.epochs import (
    EPOCH_SECONDS,
    UNSCORED,
    Labels,
    RecordingError,
    Signal,
    load_epochs,
    load_labels,
)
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


def stage_probabilities(epochs: Signal, model_path: Path) -> NDArray[np.float32]:
    """Run the ONNX model on a full recording. One row per epoch, one column per stage."""
    options = onnxruntime.SessionOptions()
    # Memory reserved for later runs is wasted here, there is only one. Without it a 48-hour
    # recording needs 0.7 GB instead of 1.1 GB, which would be over the limit of the worker.
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    session = onnxruntime.InferenceSession(model_path, options, providers=["CPUExecutionProvider"])
    probabilities: NDArray[np.float32] = session.run(None, {"signal": epochs})[0]
    return probabilities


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

    probabilities = stage_probabilities(epochs, model_path)
    stages = [Stage(label) for label in probabilities.argmax(axis=1)]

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
