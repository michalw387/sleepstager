"""Sleep stages and their labels in the Sleep-EDF annotation files."""

from enum import IntEnum


class Stage(IntEnum):
    """AASM sleep stages. The values are the class indices used by the models."""

    WAKE = 0
    N1 = 1
    N2 = 2
    N3 = 3
    REM = 4


# Sleep-EDF uses the older R&K scale, where deep sleep is split into stages 3 and 4.
# None marks epochs without a usable stage; they are left out of training and metrics.
_ANNOTATIONS: dict[str, Stage | None] = {
    "Sleep stage W": Stage.WAKE,
    "Sleep stage 1": Stage.N1,
    "Sleep stage 2": Stage.N2,
    "Sleep stage 3": Stage.N3,
    "Sleep stage 4": Stage.N3,
    "Sleep stage R": Stage.REM,
    "Sleep stage ?": None,
    "Movement time": None,
}


def parse_annotation(description: str) -> Stage | None:
    """Return the stage for a Sleep-EDF annotation, or None if the epoch was not scored."""
    try:
        return _ANNOTATIONS[description]
    except KeyError:
        raise ValueError(f"Unknown sleep annotation: {description!r}") from None
