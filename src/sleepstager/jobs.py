"""Job queue kept in PostgreSQL."""

from datetime import timedelta
from uuid import UUID

from sqlalchemy import CursorResult, and_, delete, func, or_, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from sleepstager.analysis import Analysis
from sleepstager.database import Heartbeat, Job, Status

MAX_ATTEMPTS = 2
LEASE_MARGIN = timedelta(minutes=1)  # on top of the time limit of an analysis
WORKER = "worker"


def record_heartbeat(session: Session) -> None:
    beat = insert(Heartbeat).values(name=WORKER, seen_at=func.now())
    session.execute(
        beat.on_conflict_do_update(
            index_elements=[Heartbeat.name], set_={"seen_at": beat.excluded.seen_at}
        )
    )
    session.commit()


def worker_alive(session: Session, lease: timedelta) -> bool:
    """Tell if the worker reported within the lease.

    It cannot report during an analysis, so a shorter time would take a busy worker for a dead one.
    """
    query = select(Heartbeat.name).where(
        Heartbeat.name == WORKER, Heartbeat.seen_at >= func.now() - lease
    )
    return session.scalar(query) is not None


def count_queued(session: Session) -> int:
    query = select(func.count()).select_from(Job).where(Job.status == Status.QUEUED)
    return session.scalar(query) or 0


def claim(session: Session, lease: timedelta) -> Job | None:
    """Take the oldest waiting job and mark it as running.

    SKIP LOCKED lets several workers ask at once: each skips rows another one is taking.
    A job that has been running longer than the lease lost its worker, so it is taken again,
    but not forever, because it may be the job that kills the worker.
    """
    waiting = or_(
        Job.status == Status.QUEUED,
        and_(Job.status == Status.RUNNING, Job.started_at < func.now() - lease),
    )
    query = select(Job).where(waiting).order_by(Job.created_at).limit(1)
    while job := session.scalar(query.with_for_update(skip_locked=True)):
        if job.attempts < MAX_ATTEMPTS:
            job.status = Status.RUNNING
            job.started_at = func.now()
            job.attempts += 1
            session.commit()
            return job
        job.status = Status.FAILED
        job.finished_at = func.now()
        job.error_code = "interrupted"
        job.error_message = "The analysis was interrupted, please try again"
        session.commit()
    session.rollback()
    return None


def finish(session: Session, job: Job, analysis: Analysis) -> bool:
    return _close(session, job, status=Status.DONE, result=analysis.model_dump(mode="json"))


def fail(session: Session, job: Job, code: str, message: str) -> bool:
    return _close(session, job, status=Status.FAILED, error_code=code, error_message=message)


def _close(session: Session, job: Job, **values: object) -> bool:
    """Save the outcome, unless the job was deleted or taken over by another worker."""
    result = session.execute(
        update(Job)
        .where(Job.id == job.id, Job.status == Status.RUNNING, Job.attempts == job.attempts)
        .values(finished_at=func.now(), **values)
        .execution_options(synchronize_session=False)
    )
    session.commit()
    assert isinstance(result, CursorResult)
    return result.rowcount == 1


def finished_uploads(session: Session) -> list[UUID]:
    """Uploaded recordings that nobody needs any more."""
    query = select(Job.id).where(Job.status.in_([Status.DONE, Status.FAILED]), Job.sample.is_(None))
    return list(session.scalars(query))


def delete_job(session: Session, job_id: UUID) -> bool:
    result = session.execute(delete(Job).where(Job.id == job_id))
    session.commit()
    assert isinstance(result, CursorResult)
    return result.rowcount == 1


def delete_expired(session: Session, retention: timedelta) -> int:
    result = session.execute(delete(Job).where(Job.created_at < func.now() - retention))
    session.commit()
    assert isinstance(result, CursorResult)
    return result.rowcount
