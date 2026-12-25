"""Train the baseline model on band powers and score it on the validation subjects."""

import argparse
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier

from sleepstager.analysis import save_model
from sleepstager.dataset import DEFAULT_DIR, Night, local_nights
from sleepstager.epochs import UNSCORED, Labels, load_epochs, load_labels, sleep_window
from sleepstager.evaluation import format_scores, score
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--save", type=Path, help="where to save the trained model")
    args = parser.parse_args()

    # Test subjects are not even loaded here.
    nights = [n for n in local_nights(args.dir) if split_of(n.subject) is not Split.TEST]
    with ProcessPoolExecutor(max_workers=4) as pool:
        loaded = list(pool.map(load_night, nights))
    train = [n for n in loaded if split_of(n.subject) is Split.TRAIN]
    validation = [n for n in loaded if split_of(n.subject) is Split.VALIDATION]
    if not train or not validation:
        parser.error(f"not enough recordings in {args.dir}, download them first")

    features, labels = stack([night.trimmed() for night in train])
    print(f"train: {len(train)} nights, {len(labels)} epochs; validation: {len(validation)} nights")

    baseline = HistGradientBoostingClassifier(class_weight="balanced", random_state=0)
    models = {
        "most frequent": DummyClassifier(strategy="most_frequent"),
        "band powers": baseline,
    }
    evaluation_sets = {
        "sleep period": stack([night.trimmed() for night in validation]),
        "full recording": stack(validation),
    }
    for model_name, model in models.items():
        model.fit(features, labels)
        for set_name, (x, y) in evaluation_sets.items():
            print(format_scores(f"{model_name}, {set_name}", score(y, model.predict(x))))

    print("\nband powers, sleep period, by night:")
    for night in validation:
        x, y = stack([night.trimmed()])
        print(format_scores(f"subject {night.subject}", score(y, baseline.predict(x))))

    if args.save:
        save_model(baseline, args.save)
        print(f"\nsaved to {args.save}")


if __name__ == "__main__":
    main()
