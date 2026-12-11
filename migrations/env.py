import os
from logging.config import fileConfig
from pathlib import Path

from alembic import context
from sqlalchemy import engine_from_config, pool

from mindtrace.config.settings import Settings
from mindtrace.persistence import experiment_models

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name)
database_url = config.attributes.get("database_url")
if database_url is None and ("MINDTRACE_DATABASE_URL" in os.environ or Path(".env").is_file()):
    database_url = Settings().database_url
if database_url is not None:
    config.set_main_option("sqlalchemy.url", str(database_url).replace("%", "%%"))
target_metadata = experiment_models.Base.metadata


def run_migrations_offline() -> None:
    context.configure(
        url=config.get_main_option("sqlalchemy.url"),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    url = config.get_main_option("sqlalchemy.url")
    if url and url.startswith("sqlite:///"):
        database_path = url.removeprefix("sqlite:///")
        if database_path and database_path != ":memory:":
            Path(database_path).parent.mkdir(parents=True, exist_ok=True)
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
