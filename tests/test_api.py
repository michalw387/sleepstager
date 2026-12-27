import asyncio
import errno
from collections.abc import Iterator, MutableMapping
from datetime import timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from edfio import Edf, EdfAnnotation, EdfSignal
from fastapi.testclient import TestClient
from numpy import zeros
from sqlalchemy import func, update
from sqlalchemy.orm import Session, sessionmaker
from starlette.requests import Request

from conftest import write_edf
from sleepstager import api
from sleepstager.api import create_app
from sleepstager.database import Heartbeat
from sleepstager.jobs import count_queued
from sleepstager.settings import Settings
from sleepstager.worker import beat, run_once


@pytest.fixture
def client(sessions: sessionmaker[Session], settings: Settings) -> TestClient:
    return TestClient(create_app(settings))


def test_from_upload_to_result(
    client: TestClient, sessions: sessionmaker[Session], settings: Settings, tmp_path: Path
) -> None:
    recording = write_edf(tmp_path / "a.edf").read_bytes()
    response = client.post("/api/analyses", content=recording)
    assert response.status_code == 202
    assert response.json()["status"] == "queued"
    url = response.headers["Location"]
    assert client.get(f"{url}/export").status_code == 409

    run_once(sessions, settings)
    body = client.get(url).json()
    assert body["status"] == "done"
    assert body["error"] is None
    assert len(body["result"]["stages"]) == 60

    lines = client.get(f"{url}/export?format=csv").text.splitlines()
    assert lines[0] == "epoch,start_seconds,stage,confidence"
    assert len(lines) == 61
    assert lines[2].startswith(f"1,30,{body['result']['stages'][1]},")
    assert client.get(f"{url}/export?format=json").json() == body["result"]
    assert client.get(f"{url}/export?format=xml").status_code == 422


def test_corrupted_file_ends_with_a_readable_error(
    client: TestClient, sessions: sessionmaker[Session], settings: Settings
) -> None:
    url = client.post("/api/analyses", content=b"not an EDF file").headers["Location"]
    run_once(sessions, settings)
    body = client.get(url).json()
    assert body["status"] == "failed"
    assert body["error"] == {
        "code": "invalid_file",
        "message": "The file is not a valid EDF recording",
    }


def test_sample_is_compared_with_the_expert(
    client: TestClient, sessions: sessionmaker[Session], settings: Settings
) -> None:
    write_edf(settings.samples_dir / "SC4061E0-PSG.edf")
    write_edf(settings.samples_dir / "SC4001E0-PSG.edf")
    for name in ("SC4061EC", "SC4001EC"):
        annotations = [
            EdfAnnotation(0, 900, "Sleep stage W"),
            EdfAnnotation(900, 900, "Sleep stage 2"),
        ]
        Edf([EdfSignal(zeros(1800), 1)], annotations=annotations).write(
            settings.samples_dir / f"{name}-Hypnogram.edf"
        )
    assert client.get("/api/samples").json() == [{"name": "SC4061", "subject": 6, "night": 1}]
    assert client.post("/api/analyses/sample/SC4001").status_code == 404  # a training subject
    url = client.post("/api/analyses/sample/SC4061").headers["Location"]
    run_once(sessions, settings)
    result = client.get(url).json()["result"]
    assert result["expert"] == ["WAKE"] * 30 + ["N2"] * 30
    assert result["expert_summary"]["total_sleep_minutes"] == 15
    assert (settings.samples_dir / "SC4061E0-PSG.edf").exists()


def test_deleting_removes_the_result_and_the_file(client: TestClient, settings: Settings) -> None:
    url = client.post("/api/analyses", content=b"recording").headers["Location"]
    assert len(list(settings.upload_dir.iterdir())) == 1
    assert client.delete(url).status_code == 204
    assert list(settings.upload_dir.iterdir()) == []
    assert client.get(url).status_code == client.delete(url).status_code == 404


@pytest.mark.parametrize(("content", "status"), [(b"x" * 11, 413), (b"", 400)])
def test_rejected_upload_leaves_nothing_behind(
    client: TestClient, settings: Settings, content: bytes, status: int
) -> None:
    settings.max_upload_bytes = 10
    assert client.post("/api/analyses", content=content).status_code == status
    assert list(settings.upload_dir.iterdir()) == []


def test_interrupted_upload_is_not_a_server_error(
    sessions: sessionmaker[Session], settings: Settings
) -> None:
    messages: Iterator[dict[str, Any]] = iter(
        [
            {"type": "http.request", "body": b"first part", "more_body": True},
            {"type": "http.disconnect"},
        ]
    )

    async def receive() -> dict[str, Any]:
        return next(messages)

    async def send(message: MutableMapping[str, Any]) -> None:
        pass  # nobody is listening any more

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/analyses",
        "query_string": b"",
        "headers": [],
    }
    asyncio.run(create_app(settings)(scope, receive, send))  # raises if the error is not handled
    assert list(settings.upload_dir.iterdir()) == []
    with sessions() as session:
        assert count_queued(session) == 0


def test_full_queue_accepts_no_more(client: TestClient, settings: Settings) -> None:
    settings.max_queued = 1
    assert client.post("/api/analyses", content=b"first").status_code == 202
    response = client.post("/api/analyses", content=b"second")
    assert response.status_code == 503
    assert response.headers["Retry-After"] == "60"
    assert len(list(settings.upload_dir.iterdir())) == 1


def test_unknown_analysis(client: TestClient) -> None:
    assert client.get(f"/api/analyses/{uuid4()}").status_code == 404
    assert client.get("/api/analyses/not-an-id").status_code == 422


def test_health(client: TestClient, sessions: sessionmaker[Session], settings: Settings) -> None:
    beat(sessions)
    assert client.get("/health").json() == {"status": "ok"}
    settings.database_url = "postgresql+psycopg://nobody@127.0.0.1:1/nothing"
    broken = TestClient(create_app(settings))
    assert broken.get("/health").status_code == 503
    assert broken.get("/health/api").status_code == 503


def test_health_reports_a_worker_that_never_started(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 503
    assert response.json() == {"detail": "The worker is not running"}
    assert client.get("/health/api").json() == {"status": "ok"}


def test_health_reports_a_stopped_worker_until_it_is_back(
    client: TestClient, sessions: sessionmaker[Session], settings: Settings
) -> None:
    def last_seen(ago: timedelta) -> None:
        with sessions() as session:
            session.execute(update(Heartbeat).values(seen_at=func.now() - ago))
            session.commit()

    beat(sessions)
    last_seen(settings.analysis_timeout)  # busy with a long analysis, not dead
    assert client.get("/health").status_code == 200
    last_seen(settings.analysis_timeout + timedelta(minutes=2))
    assert client.get("/health").status_code == 503
    beat(sessions)
    assert client.get("/health").status_code == 200


def test_full_disk_is_explained(
    client: TestClient, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fail(request: Request, path: Path, limit: int) -> None:
        path.write_bytes(b"the part that still fitted")
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(api, "save_body", fail)
    response = client.post("/api/analyses", content=b"recording")
    assert response.status_code == 507
    assert response.json() == {"detail": "The server has no space left for the recording"}
    assert list(settings.upload_dir.iterdir()) == []
