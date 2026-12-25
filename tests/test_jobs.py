from datetime import timedelta

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session, sessionmaker

from sleepstager.analysis import Analysis
from sleepstager.database import Job, Status
from sleepstager.jobs import MAX_ATTEMPTS, claim, count_queued, delete_expired, delete_job, finish
from sleepstager.summary import summarise

LEASE = timedelta(minutes=3)
ANALYSIS = Analysis(stages=["N2"], confidence=[0.9], summary=summarise([]))


def add_job(session: Session, age: timedelta = timedelta()) -> Job:
    job = Job(created_at=func.now() - age)
    session.add(job)
    session.commit()
    return job


def lose_worker(session: Session, job: Job) -> None:
    """Make the job look as if its worker had stopped long ago."""
    session.execute(update(Job).where(Job.id == job.id).values(started_at=func.now() - 2 * LEASE))
    session.commit()


def test_oldest_job_is_claimed_first(sessions: sessionmaker[Session]) -> None:
    with sessions() as session:
        newer = add_job(session)
        older = add_job(session, age=timedelta(minutes=5))
        assert count_queued(session) == 2
        assert [claim(session, LEASE), claim(session, LEASE)] == [older, newer]
        assert claim(session, LEASE) is None
        assert older.status == Status.RUNNING


def test_job_being_claimed_by_another_worker_is_skipped(sessions: sessionmaker[Session]) -> None:
    with sessions() as first, sessions() as second:
        taken = add_job(first, age=timedelta(minutes=5))
        free = add_job(first).id
        first.scalar(select(Job).where(Job.id == taken.id).with_for_update())
        claimed = claim(second, LEASE)
        assert claimed is not None and claimed.id == free
        assert claim(second, LEASE) is None


def test_lost_job_is_retried_and_then_given_up(sessions: sessionmaker[Session]) -> None:
    with sessions() as session:
        job = add_job(session)
        for attempt in range(1, MAX_ATTEMPTS + 1):
            assert claim(session, LEASE) is job
            assert job.attempts == attempt
            lose_worker(session, job)
        assert claim(session, LEASE) is None
        assert (job.status, job.error_code) == (Status.FAILED, "interrupted")


def test_late_worker_does_not_overwrite_a_retried_job(sessions: sessionmaker[Session]) -> None:
    with sessions(expire_on_commit=False) as slow, sessions(expire_on_commit=False) as fast:
        add_job(slow)
        old = claim(slow, LEASE)
        assert old is not None
        lose_worker(slow, old)
        new = claim(fast, LEASE)
        assert new is not None
        assert not finish(slow, old, ANALYSIS)
        assert finish(fast, new, ANALYSIS)


def test_result_of_a_deleted_job_is_dropped(sessions: sessionmaker[Session]) -> None:
    with sessions(expire_on_commit=False) as worker, sessions() as api:
        add_job(worker)
        job = claim(worker, LEASE)
        assert job is not None
        assert delete_job(api, job.id)
        assert not finish(worker, job, ANALYSIS)


def test_only_old_jobs_expire(sessions: sessionmaker[Session]) -> None:
    with sessions() as session:
        add_job(session, age=timedelta(hours=25))
        kept = add_job(session, age=timedelta(hours=23)).id
        assert delete_expired(session, timedelta(hours=24)) == 1
        assert session.scalars(select(Job.id)).all() == [kept]
