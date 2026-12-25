"""Run migrations against the database from the application settings."""

from alembic import context

from sleepstager.database import Base, connect
from sleepstager.settings import Settings

url = context.config.get_main_option("sqlalchemy.url") or Settings().database_url

with connect(url).connect() as connection:
    context.configure(connection=connection, target_metadata=Base.metadata)
    with context.begin_transaction():
        context.run_migrations()
