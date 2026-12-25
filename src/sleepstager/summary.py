"""Sleep statistics calculated from a sequence of stages."""

from collections import Counter
from collections.abc import Sequence
from itertools import groupby

from pydantic import BaseModel

from sleepstager.epochs import EPOCH_SECONDS
from sleepstager.stages import Stage

# A recording may cover the whole day, and a model sprinkles single epochs of false sleep
# over the waking hours. Only sleep that lasts counts when looking for the night.
SUSTAINED_EPOCHS = 10  # 5 minutes
MAX_GAP_EPOCHS = 120  # an awakening of up to an hour does not end the night


class Summary(BaseModel):
    """Statistics of the main sleep period. Epoch numbers start at 0, the end is exclusive."""

    sleep_start: int | None
    sleep_end: int | None
    total_sleep_minutes: float
    sleep_efficiency: float | None  # time asleep / length of the sleep period
    awakenings: int
    stage_shares: dict[str, float]  # shares of the time asleep


def main_sleep_period(stages: Sequence[Stage]) -> slice | None:
    """Join sustained runs of sleep that are close together and return the longest group."""
    periods: list[slice] = []
    position = 0
    for asleep, group in groupby(stages, key=lambda stage: stage != Stage.WAKE):
        start, position = position, position + len(list(group))
        if not asleep or position - start < SUSTAINED_EPOCHS:
            continue
        if periods and start - periods[-1].stop <= MAX_GAP_EPOCHS:
            periods[-1] = slice(periods[-1].start, position)
        else:
            periods.append(slice(start, position))
    return max(periods, key=lambda period: period.stop - period.start, default=None)


def summarise(stages: Sequence[Stage]) -> Summary:
    period = main_sleep_period(stages)
    if period is None:
        return Summary(
            sleep_start=None,
            sleep_end=None,
            total_sleep_minutes=0,
            sleep_efficiency=None,
            awakenings=0,
            stage_shares={},
        )
    night = stages[period]
    counts = Counter(night)
    asleep = len(night) - counts[Stage.WAKE]
    return Summary(
        sleep_start=period.start,
        sleep_end=period.stop,
        total_sleep_minutes=asleep * EPOCH_SECONDS / 60,
        sleep_efficiency=asleep / len(night),
        awakenings=sum(stage == Stage.WAKE for stage, _ in groupby(night)),
        stage_shares={s.name: counts[s] / asleep for s in Stage if s != Stage.WAKE},
    )
