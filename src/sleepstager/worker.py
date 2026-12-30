"""Take jobs from the queue and analyse the recordings, one at a time."""

import logging
import signal
import sys
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from datetime import timedelta

from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker

from sleepstager.analysis import Analysis, analyse
from sleepstager.database import Job, connect
from sleepstager.epochs import RecordingError
from sleepstager.jobs import (
    LEASE_MARGIN,
    claim,
    delete_expired,
    fail,
    finish,
    finished_uploads,
    record_heartbeat,
)
from sleepstager.settings import Settings
from sleepstager.storage import delete_old_uploads, sample_nights, upload_path

POLL_SECONDS = 1.0
CLEANUP_SECONDS = 60.0
HEARTBEAT_SECONDS = 10.0

log = logging.getLogger(__name__)


def run_isolated[**P, T](
    timeout: timedelta, function: Callable[P, T], *args: P.args, **kwargs: P.kwargs
) -> T:
    """Call the function in a new process, which can be killed when it takes too long.

    A crash there, such as running out of memory, does not take the worker down.
    """
    pool = ProcessPoolExecutor(max_workers=1)
    try:
        return pool.submit(function, *args, **kwargs).result(timeout.total_seconds())
    finally:
        pool.kill_workers()


def analyse_job(job: Job, settings: Settings) -> Analysis:
    recording, hypnogram = upload_path(settings.upload_dir, job.id), None
    if job.sample is not None:
        night = sample_nights(settings.samples_dir)[job.sample]
        recording, hypnogram = night.psg, night.hypnogram
    return run_isolated(
        settings.analysis_timeout, analyse, recording, settings.model_path, hypnogram
    )


def process(session: Session, job: Job, settings: Settings) -> None:
    """Analyse one recording. Whatever is wrong with it ends up in the job, not here."""
    try:
        analysis = analyse_job(job, settings)
    except RecordingError as error:
        log.info("job %s: rejected, %s", job.id, error.code)
        fail(session, job, error.code, error.message)
    except TimeoutError:
        log.warning("job %s: timed out", job.id)
        fail(session, job, "timeout", "The analysis took too long")
    except BrokenProcessPool:
        log.error("job %s: the analysis process died", job.id)
        fail(session, job, "internal_error", "The analysis failed")
    except Exception:
        log.exception("job %s: unexpected error", job.id)
        fail(session, job, "internal_error", "The analysis failed")
    else:
        saved = finish(session, job, analysis)
        log.info("job %s: %s", job.id, "done" if saved else "no longer wanted")
    if job.sample is None:
        upload_path(settings.upload_dir, job.id).unlink(missing_ok=True)


def run_once(sessions: sessionmaker[Session], settings: Settings) -> bool:
    """Process one job. Return False when the queue is empty."""
    with sessions(expire_on_commit=False) as session:
        job = claim(session, settings.analysis_timeout + LEASE_MARGIN)
        if job is None:
            return False
        log.info("job %s: started, attempt %d", job.id, job.attempts)
        process(session, job, settings)
        return True


def clean_up(sessions: sessionmaker[Session], settings: Settings) -> None:
    with sessions() as session:
        # Usually the file is already gone. It stays when the worker died during the analysis.
        for job_id in finished_uploads(session):
            upload_path(settings.upload_dir, job_id).unlink(missing_ok=True)
        deleted = delete_expired(session, settings.retention)
    delete_old_uploads(settings.upload_dir, settings.retention)
    if deleted:
        log.info("deleted %d expired jobs", deleted)


def beat(sessions: sessionmaker[Session]) -> None:
    """Report that the worker is running, for /health."""
    with sessions() as session:
        record_heartbeat(session)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # how Docker stops a container
    settings = Settings()
    if not settings.model_path.exists():
        sys.exit(f"No model at {settings.model_path}, see the README")
    sessions = sessionmaker(connect(settings.database_url))
    log.info("worker started")
    next_cleanup = next_heartbeat = 0.0
    while True:
        try:
            if time.monotonic() >= next_heartbeat:
                beat(sessions)
                next_heartbeat = time.monotonic() + HEARTBEAT_SECONDS
            if time.monotonic() >= next_cleanup:
                clean_up(sessions, settings)
                next_cleanup = time.monotonic() + CLEANUP_SECONDS
            busy = run_once(sessions, settings)
        except OperationalError:
            log.error("database unavailable, trying again")
            busy = False
        if not busy:
            time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
