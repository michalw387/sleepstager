"""HTTP API: accept recordings, report progress and results."""

import csv
import errno
import io
import logging
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID, uuid4

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker
from starlette.requests import ClientDisconnect

from sleepstager.analysis import Analysis
from sleepstager.database import Job, Status, connect
from sleepstager.jobs import LEASE_MARGIN, count_queued, delete_job, worker_alive
from sleepstager.settings import Settings
from sleepstager.storage import sample_nights, upload_path

log = logging.getLogger(__name__)

UPLOAD_BODY = {
    "requestBody": {
        "required": True,
        "content": {"application/octet-stream": {"schema": {"type": "string", "format": "binary"}}},
    }
}


class SampleResponse(BaseModel):
    name: str
    subject: int
    night: int


class JobError(BaseModel):
    code: str
    message: str


class JobResponse(BaseModel):
    id: UUID
    status: Status
    sample: str | None
    created_at: datetime
    error: JobError | None
    result: Analysis | None


def list_samples(directory: Path) -> list[SampleResponse]:
    return [
        SampleResponse(name=name, subject=night.subject, night=night.night)
        for name, night in sample_nights(directory).items()
    ]


def to_response(job: Job) -> JobResponse:
    return JobResponse(
        id=job.id,
        status=Status(job.status),
        sample=job.sample,
        created_at=job.created_at,
        error=JobError(code=job.error_code, message=job.error_message or "")
        if job.error_code
        else None,
        result=Analysis.model_validate(job.result) if job.result else None,
    )


def to_csv(analysis: Analysis) -> str:
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["epoch", "start_seconds", "stage", "confidence"])
    for epoch, (stage, confidence) in enumerate(
        zip(analysis.stages, analysis.confidence, strict=True)
    ):
        writer.writerow([epoch, epoch * analysis.epoch_seconds, stage, confidence])
    return output.getvalue()


async def save_body(request: Request, path: Path, limit: int) -> None:
    """Write the request body to a file, giving up as soon as it is over the limit."""
    size = 0
    with path.open("wb") as file:
        async for chunk in request.stream():
            size += len(chunk)
            if size > limit:
                raise HTTPException(413, f"The file is larger than {limit // 1024**2} MB")
            file.write(chunk)
    if size == 0:
        raise HTTPException(400, "The request has no file in its body")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    sessions = sessionmaker(connect(settings.database_url))
    app = FastAPI(title="sleepstager", description="Sleep stages from EEG. Not a medical device.")

    def open_session() -> Iterator[Session]:
        with sessions() as session:
            yield session

    type Db = Annotated[Session, Depends(open_session)]

    def find(session: Session, job_id: UUID) -> Job:
        job = session.get(Job, job_id)
        if job is None:
            raise HTTPException(404, "There is no such analysis, or it has expired")
        return job

    def check_queue(session: Session) -> None:
        if count_queued(session) >= settings.max_queued:
            raise HTTPException(503, "Too many recordings are waiting", {"Retry-After": "60"})

    def add(session: Session, job: Job, response: Response) -> JobResponse:
        session.add(job)
        session.commit()
        response.headers["Location"] = f"/api/analyses/{job.id}"
        return to_response(job)

    @app.exception_handler(OperationalError)
    def database_unavailable(request: Request, error: OperationalError) -> Response:
        return Response('{"detail":"The database is unavailable"}', 503, None, "application/json")

    @app.exception_handler(ClientDisconnect)
    def upload_interrupted(request: Request, error: ClientDisconnect) -> Response:
        return Response(status_code=400)  # nobody receives it, but it keeps the log clean

    # The file is the raw request body rather than a form. This way the size limit works while
    # the file is still arriving, and we never receive its name, which may identify a patient.
    @app.post("/api/analyses", status_code=202, openapi_extra=UPLOAD_BODY)
    async def upload(request: Request, response: Response, session: Db) -> JobResponse:
        await run_in_threadpool(check_queue, session)
        # Do not hold a database connection for as long as a slow client keeps sending.
        await run_in_threadpool(session.rollback)
        job = Job(id=uuid4())
        path = upload_path(settings.upload_dir, job.id)
        try:
            await save_body(request, path, settings.max_upload_bytes)
            return await run_in_threadpool(add, session, job, response)
        except BaseException as error:  # also when the client disconnects
            path.unlink(missing_ok=True)
            if isinstance(error, OSError) and error.errno == errno.ENOSPC:
                log.error("no space left for uploads")
                raise HTTPException(
                    507, "The server has no space left for the recording"
                ) from error
            raise

    @app.get("/api/samples")
    def samples() -> list[SampleResponse]:
        return list_samples(settings.samples_dir)

    @app.post("/api/analyses/sample/{name}", status_code=202)
    def analyse_sample(name: str, response: Response, session: Db) -> JobResponse:
        if name not in sample_nights(settings.samples_dir):
            raise HTTPException(404, "There is no such sample recording")
        check_queue(session)
        return add(session, Job(sample=name), response)

    @app.get("/api/analyses/{job_id}")
    def read(job_id: UUID, session: Db) -> JobResponse:
        return to_response(find(session, job_id))

    @app.get("/api/analyses/{job_id}/export", response_class=Response)
    def export(job_id: UUID, session: Db, format: Literal["csv", "json"] = "csv") -> Response:
        job = find(session, job_id)
        if job.result is None:
            raise HTTPException(409, f"There is nothing to export, the analysis is {job.status}")
        analysis = Analysis.model_validate(job.result)
        if format == "csv":
            content, media_type = to_csv(analysis), "text/csv"
        else:
            content, media_type = analysis.model_dump_json(indent=2), "application/json"
        disposition = f'attachment; filename="sleep-stages.{format}"'
        return Response(content, 200, {"Content-Disposition": disposition}, media_type)

    @app.delete("/api/analyses/{job_id}", status_code=204)
    def remove(job_id: UUID, session: Db) -> None:
        if not delete_job(session, job_id):
            raise HTTPException(404, "There is no such analysis, or it has expired")
        upload_path(settings.upload_dir, job_id).unlink(missing_ok=True)

    @app.get("/health")
    def health(session: Db) -> dict[str, str]:
        """The whole application, for monitoring."""
        if not worker_alive(session, settings.analysis_timeout + LEASE_MARGIN):
            raise HTTPException(503, "The worker is not running")
        return {"status": "ok"}

    # For the container health check. The page must start and stay up without the worker.
    @app.get("/health/api")
    def api_health(session: Db) -> dict[str, str]:
        session.execute(text("SELECT 1"))
        return {"status": "ok"}

    return app
