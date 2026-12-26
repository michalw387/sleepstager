"""Where the recordings are: uploaded files and the bundled samples."""

import time
from datetime import timedelta
from pathlib import Path
from uuid import UUID

from sleepstager.dataset import Night, local_nights

# One night of five validation subjects, from the easiest for the model to the hardest one.
# Training subjects would look too good, because the model has learned them.
SAMPLES = ("SC4061", "SC4131", "SC4311", "SC4471", "SC4721")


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
    """The downloaded sample recordings by name."""
    return {
        night.psg.name[:6]: night
        for night in local_nights(directory)
        if night.psg.name[:6] in SAMPLES
    }
