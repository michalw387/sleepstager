import pytest

from sleepstager.stages import Stage
from sleepstager.summary import summarise

W, N1, N2, N3, REM = Stage


def test_statistics_of_a_simple_night() -> None:
    night = [W] * 20 + [N1] * 10 + [N2] * 40 + [W] * 10 + [N3] * 20 + [REM] * 20 + [W] * 30
    summary = summarise(night)
    assert (summary.sleep_start, summary.sleep_end) == (20, 120)
    assert summary.total_sleep_minutes == 45
    assert summary.sleep_efficiency == pytest.approx(0.9)
    assert summary.awakenings == 1
    assert summary.stage_shares == pytest.approx(
        {"N1": 10 / 90, "N2": 40 / 90, "N3": 20 / 90, "REM": 20 / 90}
    )


def test_isolated_sleep_epochs_during_the_day_are_ignored() -> None:
    day = [W, N1] * 100
    summary = summarise(day + [N2] * 100 + day)
    # The epoch right before the night belongs to it, the others are noise.
    assert (summary.sleep_start, summary.sleep_end) == (199, 300)
    assert summary.awakenings == 0


def test_nap_far_from_the_night_is_not_part_of_it() -> None:
    summary = summarise([N2] * 20 + [W] * 200 + [N2] * 100)
    assert (summary.sleep_start, summary.sleep_end) == (220, 320)


def test_long_awakening_does_not_split_the_night() -> None:
    summary = summarise([N2] * 100 + [W] * 100 + [N2] * 50)
    assert (summary.sleep_start, summary.sleep_end) == (0, 250)
    assert summary.awakenings == 1


@pytest.mark.parametrize("stages", [[], [W] * 100, [W, N1] * 100])
def test_recording_without_sustained_sleep(stages: list[Stage]) -> None:
    summary = summarise(stages)
    assert summary.sleep_start is None
    assert summary.total_sleep_minutes == 0
    assert summary.sleep_efficiency is None
    assert summary.stage_shares == {}
