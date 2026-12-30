from pathlib import Path

import numpy as np
import pytest
from edfio import Edf, EdfSignal

from sleepstager.epochs import (
    CHANNEL,
    EPOCH_SAMPLES,
    SAMPLE_RATE,
    UNSCORED,
    label_epochs,
    load_epochs,
    sleep_window,
    split_epochs,
)
from sleepstager.stages import Stage


def test_incomplete_last_epoch_is_dropped() -> None:
    signal = np.arange(2 * EPOCH_SAMPLES + 10, dtype=np.float64)
    epochs = split_epochs(signal)
    assert epochs.shape == (2, EPOCH_SAMPLES)
    assert epochs[1, 0] == EPOCH_SAMPLES


@pytest.mark.parametrize(("unit", "per_microvolt"), [("uV", 1), ("mV", 1e-3), ("V", 1e-6)])
def test_signal_is_converted_to_microvolts(tmp_path: Path, unit: str, per_microvolt: float) -> None:
    wave = 10_000 * np.sin(np.arange(2 * EPOCH_SAMPLES) / 50)
    limit = 20_000 * per_microvolt
    signal = EdfSignal(
        wave * per_microvolt,
        SAMPLE_RATE,
        label=CHANNEL,
        physical_dimension=unit,
        physical_range=(-limit, limit),
    )
    Edf([signal]).write(tmp_path / "a.edf")
    assert load_epochs(tmp_path / "a.edf").ravel() == pytest.approx(wave, abs=1)


def test_annotations_are_expanded_to_epochs() -> None:
    annotations = [
        (0.0, 60.0, "Sleep stage W"),
        (60.0, 30.0, "Movement time"),
        (90.0, 30.0, "Sleep stage 4"),
    ]
    labels = label_epochs(annotations, 5)
    assert labels.tolist() == [Stage.WAKE, Stage.WAKE, UNSCORED, Stage.N3, UNSCORED]


def test_annotation_past_the_end_is_cut() -> None:
    assert label_epochs([(30.0, 6900.0, "Sleep stage 2")], 3).tolist() == [
        UNSCORED,
        Stage.N2,
        Stage.N2,
    ]


@pytest.mark.parametrize(("onset", "duration"), [(10.0, 30.0), (0.0, 45.0)])
def test_misaligned_annotations_are_rejected(onset: float, duration: float) -> None:
    with pytest.raises(ValueError, match="not aligned"):
        label_epochs([(onset, duration, "Sleep stage W")], 5)


def test_sleep_window_keeps_a_margin_of_wake() -> None:
    labels = np.array([0, 0, 0, 0, 1, 2, 0, 4, 0, 0, 0], dtype=np.int8)
    assert sleep_window(labels, margin=2) == slice(2, 10)


def test_sleep_window_stops_at_the_start() -> None:
    labels = np.array([0, 2, 0], dtype=np.int8)
    assert labels[sleep_window(labels, margin=5)].tolist() == [0, 2, 0]


def test_recording_without_sleep_is_rejected() -> None:
    with pytest.raises(ValueError, match="no sleep"):
        sleep_window(np.array([0, UNSCORED, 0], dtype=np.int8))
