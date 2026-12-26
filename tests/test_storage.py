from pathlib import Path

from sleepstager.splits import Split, split_of
from sleepstager.storage import SAMPLES, sample_nights


def test_only_chosen_nights_are_samples(tmp_path: Path) -> None:
    for name in ("SC4061", "SC4062", "SC4001", "SC4721"):
        (tmp_path / f"{name}E0-PSG.edf").touch()
        (tmp_path / f"{name}EC-Hypnogram.edf").touch()
    assert list(sample_nights(tmp_path)) == ["SC4061", "SC4721"]


def test_model_was_not_trained_on_the_samples() -> None:
    assert {split_of(int(name[3:5])) for name in SAMPLES} == {Split.VALIDATION}
