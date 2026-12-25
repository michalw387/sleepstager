from pathlib import Path

import numpy as np
import pytest
from edfio import Edf, EdfSignal
from sklearn.ensemble import HistGradientBoostingClassifier

from sleepstager.analysis import save_model
from sleepstager.epochs import CHANNEL, EPOCH_SAMPLES, SAMPLE_RATE
from sleepstager.features import FEATURE_NAMES
from sleepstager.stages import Stage


def write_edf(
    path: Path, epochs: int = 60, channel: str = CHANNEL, sample_rate: int = SAMPLE_RATE
) -> Path:
    """Write a recording of noise that is long enough to be analysed."""
    samples = epochs * EPOCH_SAMPLES * sample_rate // SAMPLE_RATE
    noise = np.random.default_rng(0).normal(scale=20, size=samples)
    Edf([EdfSignal(noise, sample_rate, label=channel, physical_dimension="uV")]).write(path)
    return path


@pytest.fixture(scope="session")
def model_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A model trained on random numbers: enough to run the application, not to stage sleep."""
    rng = np.random.default_rng(0)
    features = rng.normal(size=(200, len(FEATURE_NAMES)))
    model = HistGradientBoostingClassifier(max_iter=5).fit(features, np.arange(200) % len(Stage))
    path = tmp_path_factory.mktemp("model") / "model.joblib"
    save_model(model, path)
    return path
