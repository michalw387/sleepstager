"""Score the chosen model on the test subjects. Run once, after all decisions are made."""

import argparse
from pathlib import Path

import numpy as np

from sleepstager.analysis import stage_probabilities
from sleepstager.baseline import fit_baseline
from sleepstager.baseline import load_split as load_features
from sleepstager.dataset import DEFAULT_DIR
from sleepstager.evaluation import NightPrediction, evaluate, format_report, save_report
from sleepstager.settings import Settings
from sleepstager.splits import Split
from sleepstager.training import load_split

RESULTS = Path("results/test.json")


def check_unused(results: Path) -> None:
    """Choosing anything after seeing this score would turn the test set into a validation set."""
    if results.exists():
        raise SystemExit(f"The test set has already been used, the scores are in {results}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args()
    check_unused(RESULTS)

    baseline = fit_baseline(load_features(args.dir, Split.TRAIN))
    model_path = Settings().model_path
    predictions = {
        "band powers": [
            NightPrediction(night.subject, night.labels, baseline.predict(night.features))
            for night in load_features(args.dir, Split.TEST)
        ],
        "network": [
            NightPrediction(
                night.subject,
                night.labels,
                stage_probabilities(night.epochs, model_path).argmax(axis=1).astype(np.int8),
            )
            for night in load_split(args.dir, Split.TEST)
        ],
    }
    for name, nights in predictions.items():
        report = evaluate(nights)
        print(format_report(name, report))
        save_report(RESULTS, name, report)


if __name__ == "__main__":
    main()
