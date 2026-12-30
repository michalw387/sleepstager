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
MAX_HOURS = 48  # keeps memory use bounded
# The spellings MNE converts correctly. The two in the middle are "µV" in Latin-1 and Shift JIS.
KNOWN_UNITS = {b"uV", b"\xb5V", b"\x83\xcaV", b"mV", b"V"}

type Signal = NDArray[np.float32]
type Labels = NDArray[np.int8]


class RecordingError(ValueError):
    """The recording cannot be analysed. The message is safe to show to the user."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(code, message)
        self.code = code
        self.message = message

    def __str__(self) -> str:
        return self.message


def read_unit(path: Path) -> bytes:
    """Read the unit of the EEG channel from the EDF header.

    The header has 256 bytes about the file, then one block per field with an entry for every
    channel: 16 bytes for the name, 80 for the sensor, 8 for the unit.
    """
    with path.open("rb") as file:
        channels = int(file.read(256)[252:])
        names = [file.read(16).strip() for _ in range(channels)]
        file.seek(256 + channels * (16 + 80) + names.index(CHANNEL.encode()) * 8)
        return file.read(8).strip()


def load_epochs(path: Path) -> Signal:
    """Read the EEG channel in microvolts, shaped (epochs, samples)."""
    try:
        raw = mne.io.read_raw_edf(path, include=[CHANNEL], verbose="error")
    except Exception as error:  # a damaged header makes MNE fail in many different ways
        raise RecordingError("invalid_file", "The file is not a valid EDF recording") from error
    if CHANNEL not in raw.ch_names:
        raise RecordingError("missing_channel", f"The recording has no {CHANNEL!r} channel")
    rate = raw.info["sfreq"]
    if rate != SAMPLE_RATE:
        raise RecordingError(
            "unsupported_sample_rate",
            f"The {CHANNEL!r} channel must be sampled at {SAMPLE_RATE} Hz, not {rate:g} Hz",
        )
    # MNE takes any other unit for volts, without a warning. The signal would be a million times
    # too strong, and the model would confidently call the whole night wake.
    if read_unit(path) not in KNOWN_UNITS:
        raise RecordingError(
            "unsupported_unit",
            f"The {CHANNEL!r} channel must be in microvolts, millivolts or volts",
        )
    if raw.n_times > MAX_HOURS * 3600 * SAMPLE_RATE:
        raise RecordingError("too_long", f"The recording is longer than {MAX_HOURS} hours")
    try:
        signal = raw.get_data()[0] * 1e6
    except Exception as error:
        raise RecordingError("invalid_file", "The EEG signal cannot be read") from error
    if not np.isfinite(signal).all():
        raise RecordingError("invalid_file", "The EEG signal contains invalid values")
    return split_epochs(signal)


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
