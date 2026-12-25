"""Turn EDF recordings into 30-second epochs with sleep stage labels."""

from collections.abc import Iterable
from pathlib import Path

import mne
import numpy as np
from numpy.typing import NDArray

from sleepstager.stages import Stage, parse_annotation

CHANNEL = "EEG Fpz-Cz"
SAMPLE_RATE = 100
EPOCH_SECONDS = 30
EPOCH_SAMPLES = SAMPLE_RATE * EPOCH_SECONDS
UNSCORED = -1
WAKE_MARGIN = 60  # epochs, i.e. 30 minutes

type Signal = NDArray[np.float32]
type Labels = NDArray[np.int8]


def load_epochs(path: Path) -> Signal:
    """Read the EEG channel in microvolts, shaped (epochs, samples)."""
    raw = mne.io.read_raw_edf(path, include=[CHANNEL], verbose="error")
    if CHANNEL not in raw.ch_names:
        raise ValueError(f"Channel {CHANNEL!r} not found in {path.name}")
    if raw.info["sfreq"] != SAMPLE_RATE:
        raise ValueError(f"Expected {SAMPLE_RATE} Hz, got {raw.info['sfreq']} Hz in {path.name}")
    return split_epochs(raw.get_data()[0] * 1e6)


def split_epochs(signal: NDArray[np.floating]) -> Signal:
    """Cut a signal into whole epochs, dropping an incomplete one at the end."""
    count = len(signal) // EPOCH_SAMPLES
    return signal[: count * EPOCH_SAMPLES].reshape(count, EPOCH_SAMPLES).astype(np.float32)


def load_labels(path: Path, count: int) -> Labels:
    annotations = mne.read_annotations(path)
    return label_epochs(
        zip(annotations.onset, annotations.duration, annotations.description, strict=True), count
    )


def label_epochs(annotations: Iterable[tuple[float, float, str]], count: int) -> Labels:
    """Expand (onset, duration, description) annotations to one label per epoch.

    Annotations may reach past the end of the signal; the excess is ignored.
    """
    labels = np.full(count, UNSCORED, dtype=np.int8)
    for onset, duration, description in annotations:
        if onset % EPOCH_SECONDS or duration % EPOCH_SECONDS:
            raise ValueError(f"Annotation at {onset} s is not aligned to {EPOCH_SECONDS} s epochs")
        stage = parse_annotation(str(description))
        if stage is not None:
            start = int(onset) // EPOCH_SECONDS
            labels[start : start + int(duration) // EPOCH_SECONDS] = stage
    return labels


def sleep_window(labels: Labels, margin: int = WAKE_MARGIN) -> slice:
    """The part of the recording from `margin` epochs before sleep to `margin` epochs after it.

    The recordings last about 20 hours, so without this most epochs would be daytime wake.
    """
    asleep = np.flatnonzero((labels != Stage.WAKE) & (labels != UNSCORED))
    if len(asleep) == 0:
        raise ValueError("The recording contains no sleep")
    return slice(max(0, int(asleep[0]) - margin), int(asleep[-1]) + margin + 1)
