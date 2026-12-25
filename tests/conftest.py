import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from alembic import command
from alembic.config import Config
from edfio import Edf, EdfSignal
from sklearn.ensemble import HistGradientBoostingClassifier
from sqlalchemy import Engine, create_engine, make_url, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker

from sleepstager.analysis import save_model
from sleepstager.database import connect
from sleepstager.epochs import CHANNEL, EPOCH_SAMPLES, SAMPLE_RATE
from sleepstager.features import FEATURE_NAMES
from sleepstager.settings import Settings
from sleepstager.stages import Stage


def write_edf(
    path: Path, epochs: int = 60, channel: str = CHANNEL, sample_rate: int = SAMPLE_RATE
) -> Path:
    """Write a recording of noise that is long enough to be analysed."""
    samples = epochs * EPOCH_SAMPLES * sample_rate // SAMPLE_RATE
    noise = np.random.default_rng(0).normal(scale=20, size=samples)
    Edf([EdfSignal(noise, sample_rate, label=channel, physical_dimension="uV")]).write(path)
    return path


@pytest.fixture(scope="session")
def model_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A model trained on random numbers: enough to run the application, not to stage sleep."""
    rng = np.random.default_rng(0)
    features = rng.normal(size=(200, len(FEATURE_NAMES)))
    model = HistGradientBoostingClassifier(max_iter=5).fit(features, np.arange(200) % len(Stage))
    path = tmp_path_factory.mktemp("model") / "model.joblib"
    save_model(model, path)
    return path


@pytest.fixture(scope="session")
def migrated_engine() -> Iterator[Engine]:
    """An empty test database next to the development one, built with the real migrations."""
    url = make_url(Settings().database_url)
    test_url = url.set(database="sleepstager_test").render_as_string(hide_password=False)
    admin = create_engine(url, isolation_level="AUTOCOMMIT", connect_args={"connect_timeout": 3})
    try:
        with admin.connect() as connection:
            connection.execute(text("DROP DATABASE IF EXISTS sleepstager_test WITH (FORCE)"))
            connection.execute(text("CREATE DATABASE sleepstager_test"))
    except OperationalError:
        if os.environ.get("CI"):
            raise
        pytest.skip("PostgreSQL is not running, start it with: docker compose up -d")
    config = Config("alembic.ini")
    config.set_main_option("sqlalchemy.url", test_url.replace("%", "%%"))
    command.upgrade(config, "head")
    command.check(config)  # fails when the models and the migrations differ
    engine = connect(test_url)
    yield engine
    engine.dispose()
    admin.dispose()


@pytest.fixture
def sessions(migrated_engine: Engine) -> sessionmaker[Session]:
    with migrated_engine.begin() as connection:
        connection.execute(text("TRUNCATE jobs"))
    return sessionmaker(migrated_engine)


@pytest.fixture
def settings(tmp_path: Path, model_path: Path, migrated_engine: Engine) -> Settings:
    for name in ("uploads", "samples"):
        (tmp_path / name).mkdir()
    return Settings(
        database_url=migrated_engine.url.render_as_string(hide_password=False),
        upload_dir=tmp_path / "uploads",
        samples_dir=tmp_path / "samples",
        model_path=model_path,
    )
