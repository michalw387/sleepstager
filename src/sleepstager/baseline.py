"""Train the baseline model on band powers and score it on the validation subjects."""

import argparse
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier

from sleepstager.dataset import DEFAULT_DIR, Night, local_nights
from sleepstager.epochs import UNSCORED, Labels, load_epochs, load_labels, sleep_window
from sleepstager.evaluation import (
    DEFAULT_RESULTS,
    NightPrediction,
    evaluate,
    format_report,
    save_report,
)
from sleepstager.features import band_powers
from sleepstager.splits import Split, split_of


@dataclass(frozen=True)
class NightFeatures:
    subject: int
    features: NDArray[np.float64]
    labels: Labels

    def trimmed(self) -> NightFeatures:
        """Only the sleep period with a margin of wake around it."""
        window = sleep_window(self.labels)
        return NightFeatures(self.subject, self.features[window], self.labels[window])


def load_night(night: Night) -> NightFeatures:
    epochs = load_epochs(night.psg)
    return NightFeatures(
        night.subject, band_powers(epochs), load_labels(night.hypnogram, len(epochs))
    )


def stack(nights: Sequence[NightFeatures]) -> tuple[NDArray[np.float64], Labels]:
    """Join nights into one training or evaluation set, leaving out unscored epochs."""
    features = np.concatenate([night.features for night in nights])
    labels = np.concatenate([night.labels for night in nights])
    scored = labels != UNSCORED
    return features[scored], labels[scored]


def load_split(directory: Path, split: Split) -> list[NightFeatures]:
    nights = [night for night in local_nights(directory) if split_of(night.subject) is split]
    with ProcessPoolExecutor(max_workers=4) as pool:
        return list(pool.map(load_night, nights))


def fit_baseline(train: Sequence[NightFeatures]) -> HistGradientBoostingClassifier:
    model = HistGradientBoostingClassifier(class_weight="balanced", random_state=0)
    return model.fit(*stack([night.trimmed() for night in train]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()

    # Test subjects are not even loaded here.
    train = load_split(args.dir, Split.TRAIN)
    validation = load_split(args.dir, Split.VALIDATION)
    if not train or not validation:
        parser.error(f"not enough recordings in {args.dir}, download them first")

    print(f"train: {len(train)} nights, validation: {len(validation)} nights")

    trimmed = stack([night.trimmed() for night in train])
    baseline = fit_baseline(train)
    models = {
        "most frequent": DummyClassifier(strategy="most_frequent").fit(*trimmed),
        "band powers": baseline,
        # Trained on daytime wake too, like some of the networks, for a fair comparison.
        "band powers, whole day": clone(baseline).fit(*stack(train)),
    }
    for name, model in models.items():
        report = evaluate(
            [NightPrediction(n.subject, n.labels, model.predict(n.features)) for n in validation]
        )
        print(format_report(name, report))
        save_report(args.results, name, report)


if __name__ == "__main__":
    main()
