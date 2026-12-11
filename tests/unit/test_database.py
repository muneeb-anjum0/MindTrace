from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect, text

from mindtrace.persistence.database import Database, PendingMigrationsError


def _upgrade_database(url: str) -> None:
    project_root = Path(__file__).resolve().parents[2]
    config = Config(str(project_root / "alembic.ini"))
    config.set_main_option("script_location", str(project_root / "migrations"))
    config.attributes["database_url"] = url
    command.upgrade(config, "head")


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

    with pytest.raises(PendingMigrationsError, match="expected .*8a32e9d4c671"):
        Database(database_url)
