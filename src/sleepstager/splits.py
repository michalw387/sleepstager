"""Fixed split of the Sleep Cassette subjects into training, validation and test sets.

The split is by subject: both nights of a person always land in the same set. Otherwise
a model would be tested on people it already knows and its score would be too high.

One validation and one test subject were drawn at random from every seven consecutive
subjects. The test set is only for the final evaluation, never for choosing a model.
"""

from enum import StrEnum

VALIDATION_SUBJECTS = frozenset({6, 13, 14, 25, 31, 38, 47, 54, 59, 72, 77})
TEST_SUBJECTS = frozenset({3, 10, 16, 24, 30, 37, 44, 51, 58, 64, 75})

# One night of five validation subjects, from the easiest for the model to the hardest one.
# Training subjects would look too good, because the model has learned them.
SAMPLES = ("SC4061", "SC4131", "SC4311", "SC4471", "SC4721")


class Split(StrEnum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


def split_of(subject: int) -> Split:
    if subject in TEST_SUBJECTS:
        return Split.TEST
    if subject in VALIDATION_SUBJECTS:
        return Split.VALIDATION
    return Split.TRAIN
