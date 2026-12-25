import numpy as np

from sleepstager.baseline import NightFeatures, stack
from sleepstager.epochs import UNSCORED, WAKE_MARGIN
from sleepstager.stages import Stage


def night(labels: list[int]) -> NightFeatures:
    features = np.arange(len(labels), dtype=np.float64)[:, np.newaxis]
    return NightFeatures(0, features, np.array(labels, dtype=np.int8))


def test_unscored_epochs_are_left_out() -> None:
    features, labels = stack([night([0, UNSCORED, 2]), night([4])])
    assert labels.tolist() == [0, 2, 4]
    assert features[:, 0].tolist() == [0, 2, 0]


def test_trimming_keeps_features_and_labels_aligned() -> None:
    trimmed = night([0] * 100 + [int(Stage.N2)] + [0] * 100).trimmed()
    assert len(trimmed.labels) == len(trimmed.features) == 2 * WAKE_MARGIN + 1
    assert trimmed.features[trimmed.labels == Stage.N2, 0].tolist() == [100]
