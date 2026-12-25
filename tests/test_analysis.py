from pathlib import Path

import pytest

from conftest import write_edf
from sleepstager.analysis import MIN_EPOCHS, analyse
from sleepstager.epochs import RecordingError
from sleepstager.stages import Stage


def test_every_epoch_gets_a_stage_and_a_confidence(tmp_path: Path, model_path: Path) -> None:
    analysis = analyse(write_edf(tmp_path / "a.edf", epochs=MIN_EPOCHS), model_path)
    assert len(analysis.stages) == len(analysis.confidence) == MIN_EPOCHS
    assert set(analysis.stages) <= {stage.name for stage in Stage}
    assert all(1 / len(Stage) <= value <= 1 for value in analysis.confidence)
    assert analysis.expert is None


def test_corrupted_file_is_rejected(tmp_path: Path, model_path: Path) -> None:
    path = tmp_path / "a.edf"
    path.write_bytes(b"this is not a recording" * 100)
    with pytest.raises(RecordingError) as error:
        analyse(path, model_path)
    assert error.value.code == "invalid_file"


@pytest.mark.parametrize("size", [0, 100, 300])
def test_truncated_header_is_rejected(tmp_path: Path, model_path: Path, size: int) -> None:
    path = write_edf(tmp_path / "a.edf")
    path.write_bytes(path.read_bytes()[:size])
    with pytest.raises(RecordingError) as error:
        analyse(path, model_path)
    assert error.value.code == "invalid_file"


def test_missing_channel_is_rejected(tmp_path: Path, model_path: Path) -> None:
    with pytest.raises(RecordingError, match="EEG Fpz-Cz") as error:
        analyse(write_edf(tmp_path / "a.edf", channel="EOG"), model_path)
    assert error.value.code == "missing_channel"


def test_other_sample_rate_is_rejected(tmp_path: Path, model_path: Path) -> None:
    with pytest.raises(RecordingError, match="200 Hz") as error:
        analyse(write_edf(tmp_path / "a.edf", sample_rate=200), model_path)
    assert error.value.code == "unsupported_sample_rate"


def test_short_recording_is_rejected(tmp_path: Path, model_path: Path) -> None:
    with pytest.raises(RecordingError) as error:
        analyse(write_edf(tmp_path / "a.edf", epochs=MIN_EPOCHS - 1), model_path)
    assert error.value.code == "too_short"
