from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect, text

from mindtrace.persistence.database import Database, PendingMigrationsError


def _upgrade_database(url: str, revision: str = "head") -> None:
    project_root = Path(__file__).resolve().parents[2]
    config = Config(str(project_root / "alembic.ini"))
    config.set_main_option("script_location", str(project_root / "migrations"))
    config.attributes["database_url"] = url
    command.upgrade(config, revision)


def test_fresh_database_requires_and_accepts_explicit_migration(tmp_path: Path) -> None:
    database_url = f"sqlite:///{tmp_path / 'fresh.db'}"

    with pytest.raises(PendingMigrationsError, match="alembic upgrade head"):
        Database(database_url)

    engine = create_engine(database_url)
    assert not inspect(engine).has_table("models")
    engine.dispose()

    _upgrade_database(database_url)
    database = Database(database_url)
    with database.session() as session:
        assert session.execute(text("PRAGMA foreign_keys")).scalar_one() == 1
        assert session.execute(text("SELECT count(*) FROM models")).scalar_one() == 0


def test_database_detects_outdated_migration_revision(tmp_path: Path) -> None:
    database_url = f"sqlite:///{tmp_path / 'outdated.db'}"
    _upgrade_database(database_url)

    engine = create_engine(database_url)
    with engine.begin() as connection:
        connection.execute(text("UPDATE alembic_version SET version_num = 'old-revision'"))
    engine.dispose()

    with pytest.raises(PendingMigrationsError, match="expected .*"):
        Database(database_url)


def test_runtime_request_migration_preserves_existing_configuration_rows(
    tmp_path: Path,
) -> None:
    database_url = f"sqlite:///{tmp_path / 'runtime-config.db'}"
    _upgrade_database(database_url, "8a32e9d4c671")
    engine = create_engine(database_url)
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO runtime_configurations "
                "(server_url, gpu_layers, context_size, created_at) "
                "VALUES ('http://127.0.0.1:8080', 0, 2048, '2026-01-01 00:00:00')"
            )
        )
    engine.dispose()

    _upgrade_database(database_url)

    engine = create_engine(database_url)
    with engine.connect() as connection:
        rows = connection.execute(
            text("SELECT request_id, context_size FROM runtime_configurations")
        ).all()
    engine.dispose()
    assert [(row[0], row[1]) for row in rows] == [(None, 2048)]
