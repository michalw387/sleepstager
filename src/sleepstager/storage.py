"""Where the recordings are: uploaded files and the bundled samples."""

import time
from datetime import timedelta
from pathlib import Path
from uuid import UUID

from sleepstager.dataset import Night, local_nights
from sleepstager.splits import Split, split_of


def upload_path(directory: Path, job_id: UUID) -> Path:
    """The name comes only from our id, never from the user."""
    return directory / f"{job_id}.edf"


def delete_old_uploads(directory: Path, retention: timedelta) -> None:
    """Remove files that were left behind, for example after a crash."""
    limit = time.time() - retention.total_seconds()
    for path in directory.glob("*.edf"):
        try:
            if path.stat().st_mtime < limit:
                path.unlink()
        except FileNotFoundError:
            pass  # finished or deleted in the meantime


def sample_nights(directory: Path) -> dict[str, Night]:
    """Sample recordings by name, e.g. SC4061.

    Only validation subjects: the model has learned the training ones, so its result on them
    would look too good, and the test ones wait for the final evaluation.
    """
    return {
        night.psg.name[:6]: night
        for night in local_nights(directory)
        if split_of(night.subject) is Split.VALIDATION
    }
