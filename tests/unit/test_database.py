from mindtrace.persistence.database import Database


def test_database_enforces_foreign_keys(tmp_path) -> None:
    database = Database(f"sqlite:///{tmp_path / 'test.db'}")
    with database.session() as session:
        result = session.execute(__import__("sqlalchemy").text("PRAGMA foreign_keys")).scalar()
        assert result == 1
