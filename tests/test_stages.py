import pytest

from sleepstager.stages import Stage, parse_annotation


@pytest.mark.parametrize(
    ("description", "stage"),
    [
        ("Sleep stage W", Stage.WAKE),
        ("Sleep stage 1", Stage.N1),
        ("Sleep stage 2", Stage.N2),
        ("Sleep stage 3", Stage.N3),
        ("Sleep stage 4", Stage.N3),
        ("Sleep stage R", Stage.REM),
    ],
)
def test_scored_annotations_map_to_stages(description: str, stage: Stage) -> None:
    assert parse_annotation(description) is stage


@pytest.mark.parametrize("description", ["Sleep stage ?", "Movement time"])
def test_unscored_annotations_have_no_stage(description: str) -> None:
    assert parse_annotation(description) is None


@pytest.mark.parametrize("description", ["", "Sleep stage 5", "sleep stage w"])
def test_unknown_annotations_are_rejected(description: str) -> None:
    with pytest.raises(ValueError, match="Unknown sleep annotation"):
        parse_annotation(description)
