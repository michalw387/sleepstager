# One image for the API, the worker and the migrations.
FROM python:3.14-slim

WORKDIR /app
COPY pyproject.toml README.md constraints.txt ./
# Dependencies go first, with an empty package, so a change in the code does not reinstall them.
RUN mkdir -p src/sleepstager && touch src/sleepstager/__init__.py \
    && pip install --no-cache-dir . --constraint constraints.txt
COPY src src
RUN pip install --no-cache-dir --no-deps --force-reinstall .
COPY alembic.ini ./
COPY migrations migrations

# A new volume takes over the owner of this directory, so uploads work without root.
RUN useradd --create-home app && mkdir -p data/uploads && chown app data/uploads
USER app
ENV PYTHONUNBUFFERED=1
