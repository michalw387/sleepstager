import os
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy.orm import Session, sessionmaker

from conftest import write_edf
from sleepstager.database import Job, Status
from sleepstager.jobs import MAX_ATTEMPTS, claim
from sleepstager.settings import Settings
from sleepstager.storage import upload_path
from sleepstager.worker import clean_up, run_isolated, run_once


def upload(sessions: sessionmaker[Session], settings: Settings, content: bytes) -> Job:
    job = Job(id=uuid4())
    upload_path(settings.upload_dir, job.id).write_bytes(content)
    with sessions(expire_on_commit=False) as session:
        session.add(job)
        session.commit()
    return job


def reload(sessions: sessionmaker[Session], job: Job) -> Job:
    with sessions() as session:
        return session.get_one(Job, job.id)


def test_broken_file_fails_and_the_next_one_is_analysed(
    sessions: sessionmaker[Session], settings: Settings, tmp_path: Path
) -> None:
    broken = upload(sessions, settings, b"not an EDF file")
    good = upload(sessions, settings, write_edf(tmp_path / "good.edf").read_bytes())
    assert run_once(sessions, settings)
    assert run_once(sessions, settings)
    assert not run_once(sessions, settings)

    broken, good = reload(sessions, broken), reload(sessions, good)
    assert (broken.status, broken.error_code) == (Status.FAILED, "invalid_file")
    assert good.status == Status.DONE
    assert good.result is not None and len(good.result["stages"]) == 60
    assert list(settings.upload_dir.iterdir()) == []


def test_analysis_over_the_time_limit_fails(
    sessions: sessionmaker[Session], settings: Settings, tmp_path: Path
) -> None:
    job = upload(sessions, settings, write_edf(tmp_path / "a.edf").read_bytes())
    settings.analysis_timeout = timedelta(milliseconds=1)
    run_once(sessions, settings)
    assert reload(sessions, job).error_code == "timeout"
    assert list(settings.upload_dir.iterdir()) == []


def test_unexpected_error_is_hidden_from_the_user(
    sessions: sessionmaker[Session], settings: Settings, tmp_path: Path
) -> None:
    job = upload(sessions, settings, write_edf(tmp_path / "a.edf").read_bytes())
    settings.model_path = tmp_path / "missing.joblib"
    run_once(sessions, settings)
    job = reload(sessions, job)
    assert (job.error_code, job.error_message) == ("internal_error", "The analysis failed")


def test_process_over_the_time_limit_is_killed() -> None:
    start = time.monotonic()
    with pytest.raises(TimeoutError):
        run_isolated(timedelta(seconds=0.5), time.sleep, 30)
    assert time.monotonic() - start < 10


def test_file_of_an_interrupted_analysis_is_deleted(
    sessions: sessionmaker[Session], settings: Settings
) -> None:
    lost = upload(sessions, settings, b"the worker died twice while analysing it")
    waiting = upload(sessions, settings, b"still in the queue")
    with sessions() as session:
        job = session.get_one(Job, lost.id)
        job.status, job.attempts = Status.RUNNING, MAX_ATTEMPTS
        job.started_at = datetime.now(UTC) - timedelta(hours=1)
        session.commit()
        claimed = claim(session, timedelta(minutes=3))
        assert claimed is not None and claimed.id == waiting.id
    clean_up(sessions, settings)
    assert reload(sessions, lost).error_code == "interrupted"
    assert list(settings.upload_dir.iterdir()) == [upload_path(settings.upload_dir, waiting.id)]


def test_cleaning_removes_only_old_files(
    sessions: sessionmaker[Session], settings: Settings
) -> None:
    old, new = settings.upload_dir / "old.edf", settings.upload_dir / "new.edf"
    old.touch()
    new.touch()
    yesterday = time.time() - 25 * 3600
    os.utime(old, (yesterday, yesterday))
    clean_up(sessions, settings)
    assert list(settings.upload_dir.iterdir()) == [new]
