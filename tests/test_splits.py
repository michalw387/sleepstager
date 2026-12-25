from collections import Counter

from sleepstager.splits import TEST_SUBJECTS, VALIDATION_SUBJECTS, Split, split_of

# Subjects of the Sleep Cassette study; these five numbers do not exist in the dataset.
SUBJECTS = set(range(83)) - {39, 68, 69, 78, 79}


def test_no_subject_is_in_two_sets() -> None:
    assert VALIDATION_SUBJECTS.isdisjoint(TEST_SUBJECTS)


def test_held_out_subjects_exist_in_the_dataset() -> None:
    assert SUBJECTS >= VALIDATION_SUBJECTS | TEST_SUBJECTS


def test_split_sizes() -> None:
    counts = Counter(split_of(subject) for subject in SUBJECTS)
    assert counts == {Split.TRAIN: 56, Split.VALIDATION: 11, Split.TEST: 11}
