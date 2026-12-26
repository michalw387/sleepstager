import numpy as np
import pytest

from sleepstager.epochs import EPOCH_SAMPLES, SAMPLE_RATE, UNSCORED
from sleepstager.stages import Stage
from sleepstager.training import (
    Config,
    NightSignal,
    draw_sequences,
    predict,
    stage_weights,
    train,
    trim,
)


def test_sequences_stay_within_one_night() -> None:
    random = np.random.default_rng(0)
    for _ in range(20):
        starts = draw_sequences([25, 7, 40], 10, random)
        nights = [(0, 25), (25, 32), (32, 72)]
        assert all(any(a <= s and s + 10 <= b for a, b in nights) for s in starts)
        assert len(starts) == len(set(starts)) >= 4


def test_single_epochs_are_all_used_once() -> None:
    starts = draw_sequences([5, 3], 1, np.random.default_rng(0))
    assert sorted(starts) == list(range(8))


def test_rare_stages_weigh_more_when_balanced() -> None:
    labels = np.array([0] * 80 + [1] * 5 + [2] * 5 + [3] * 5 + [4] * 5 + [UNSCORED] * 50)
    assert stage_weights(labels.astype(np.int8), 0).tolist() == [1] * 5
    weights = stage_weights(labels.astype(np.int8), 1)
    assert float(weights[1] / weights[0]) == pytest.approx(16)


def toy_night(seed: int) -> NightSignal:
    """Slow waves are N3, fast ones are wake."""
    random = np.random.default_rng(seed)
    labels = np.repeat(random.permutation([0, 3] * 10), 5).astype(np.int8)
    time = np.arange(EPOCH_SAMPLES) / SAMPLE_RATE
    frequency = np.where(labels == Stage.N3, 1, 10)[:, np.newaxis]
    signal = 50 * np.sin(2 * np.pi * frequency * time) + random.normal(0, 10, (100, EPOCH_SAMPLES))
    return NightSignal(seed, signal.astype(np.float32), labels)


def test_trimming_keeps_signal_and_labels_aligned() -> None:
    night = toy_night(0)
    trimmed = trim(night, 0)
    assert len(trimmed.epochs) == len(trimmed.labels) <= 100
    assert trimmed.labels[0] == trimmed.labels[-1] == Stage.N3
    assert trim(night, None) is night


@pytest.mark.parametrize("context", [0, 8])
def test_network_learns_an_obvious_difference(context: int) -> None:
    config = Config(
        channels=4,
        context=context,
        sequence=10 if context else 1,
        batch=4 if context else 32,
        margin=None,
        gain=0.2,
        # In a network this small dropout distorts the averages kept by batch normalisation,
        # and once in a while the trained network then gives every epoch the same stage.
        dropout=0,
        rounds=8,
        learning_rate=1e-2,
    )
    model = train([toy_night(1), toy_night(2)], config, "cpu")
    result = predict(model, toy_night(3), "cpu")
    assert (result.predicted == result.expected).mean() > 0.9
