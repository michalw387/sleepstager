import numpy as np
import pytest

from sleepstager.epochs import EPOCH_SAMPLES, SAMPLE_RATE
from sleepstager.features import BANDS, FEATURE_NAMES, band_powers


@pytest.mark.parametrize(
    ("frequency", "band"),
    [(2, "delta"), (6, "theta"), (10, "alpha"), (14, "sigma"), (20, "beta")],
)
def test_sine_wave_dominates_its_band(frequency: float, band: str) -> None:
    time = np.arange(EPOCH_SAMPLES) / SAMPLE_RATE
    epoch = np.sin(2 * np.pi * frequency * time)[np.newaxis].astype(np.float32)
    shares = band_powers(epoch)[0, : len(BANDS)]
    assert FEATURE_NAMES[int(shares.argmax())] == band


def test_amplitude_changes_only_the_total_power() -> None:
    epoch = np.random.default_rng(0).normal(size=(1, EPOCH_SAMPLES)).astype(np.float32)
    quiet, loud = band_powers(epoch)[0], band_powers(10 * epoch)[0]
    np.testing.assert_allclose(loud[:-1], quiet[:-1], atol=1e-4)
    assert loud[-1] - quiet[-1] == pytest.approx(np.log(100), abs=1e-4)


def test_flat_signal_gives_finite_features() -> None:
    assert np.isfinite(band_powers(np.zeros((1, EPOCH_SAMPLES), dtype=np.float32))).all()
