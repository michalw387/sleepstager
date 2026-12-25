"""Spectral features of EEG epochs for the baseline model."""

import numpy as np
from numpy.typing import NDArray
from scipy.signal import welch

from sleepstager.epochs import SAMPLE_RATE, Signal

# Frequency bands used in sleep scoring, in Hz.
BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "sigma": (12.0, 16.0),
    "beta": (16.0, 30.0),
}
FEATURE_NAMES = (*BANDS, "total")
WINDOW_SECONDS = 4
_EPSILON = 1e-12  # keeps the logarithm finite for a flat signal


def band_powers(epochs: Signal) -> NDArray[np.float64]:
    """Log share of each band in the 0.5-30 Hz power, plus the log of that power."""
    frequencies, density = welch(epochs, fs=SAMPLE_RATE, nperseg=WINDOW_SECONDS * SAMPLE_RATE)
    powers = np.stack(
        [
            density[:, (frequencies >= low) & (frequencies < high)].sum(axis=1)
            for low, high in BANDS.values()
        ],
        axis=1,
    )
    total = powers.sum(axis=1, keepdims=True)
    features: NDArray[np.float64] = np.log(
        np.hstack([powers / (total + _EPSILON), total]) + _EPSILON
    )
    return features
