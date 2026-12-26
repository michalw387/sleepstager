"""Configuration of the API and the worker, read from SLEEPSTAGER_* variables or .env."""

from datetime import timedelta
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SLEEPSTAGER_", env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg://sleepstager:sleepstager@127.0.0.1:5432/sleepstager"
    upload_dir: Path = Path("data/uploads")  # shared by the API and the worker
    samples_dir: Path = Path("data/sleep-edf")
    model_path: Path = Path("models/sleepstager.onnx")
    max_upload_bytes: int = 200 * 1024 * 1024
    max_queued: int = 20
    analysis_timeout: timedelta = timedelta(minutes=2)
    retention: timedelta = timedelta(hours=24)
