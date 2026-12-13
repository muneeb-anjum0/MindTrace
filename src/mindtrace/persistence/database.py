from __future__ import annotations

from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    event,
    inspect,
    text,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session


class Base(DeclarativeBase):
    pass


class PendingMigrationsError(RuntimeError):
    pass


class ModelRecord(Base):
    __tablename__ = "models"

    id = Column(String, primary_key=True)
    path = Column(String, nullable=False, unique=True)
    filename = Column(String, nullable=False)
    file_size = Column(Integer, nullable=False)
    architecture = Column(String)
    quantization = Column(String)
    parameter_count = Column(String)
    context_length = Column(Integer)
    chat_template_available = Column(Boolean, nullable=False, default=False)
    compatibility = Column(String, nullable=False)
    fingerprint = Column(String, nullable=False)
    is_multimodal_projector = Column(Boolean, nullable=False, default=False)
    discovered_at = Column(DateTime(timezone=True), nullable=False)


class RuntimeConfiguration(Base):
    __tablename__ = "runtime_configurations"

    id = Column(Integer, primary_key=True, autoincrement=True)
    request_id = Column(
        String,
        ForeignKey("inference_requests.id"),
        nullable=True,
        unique=True,
    )
    server_url = Column(String, nullable=False)
    binary_path = Column(String)
    runtime_version = Column(String)
    gpu_layers = Column(Integer, nullable=False)
    context_size = Column(Integer, nullable=False)
    parallel_slots = Column(Integer, nullable=True)
    server_context_size = Column(Integer, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False)


class InferenceRequest(Base):
    __tablename__ = "inference_requests"

    id = Column(String, primary_key=True)
    model_id = Column(String, ForeignKey("models.id"), nullable=False)
    prompt = Column(Text, nullable=False)
    generation_config = Column(JSON, nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False)


class InferenceResponse(Base):
    __tablename__ = "inference_responses"

    id = Column(Integer, primary_key=True, autoincrement=True)
    request_id = Column(String, ForeignKey("inference_requests.id"), nullable=False)
    content = Column(Text, nullable=False)
    prompt_tokens = Column(Integer)
    completion_tokens = Column(Integer)
    duration_seconds = Column(Float)
    first_token_seconds = Column(Float)
    throughput = Column(Float)
    raw = Column(JSON)
    created_at = Column(DateTime(timezone=True), nullable=False)


class ExecutionTelemetry(Base):
    __tablename__ = "execution_telemetry"

    id = Column(Integer, primary_key=True, autoincrement=True)
    request_id = Column(String, ForeignKey("inference_requests.id"), nullable=False)
    runtime_version = Column(String)
    cpu_fallback = Column(Boolean, nullable=True)
    available_memory_bytes = Column(Integer)
    error_class = Column(String)
    error_message = Column(Text)
    created_at = Column(DateTime(timezone=True), nullable=False)


class ApplicationEvent(Base):
    __tablename__ = "application_events"

    id = Column(Integer, primary_key=True, autoincrement=True)
    event_type = Column(String, nullable=False)
    payload = Column(JSON, nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False)


@event.listens_for(Engine, "connect")
def configure_sqlite(connection: Any, _record: object) -> None:
    cursor = connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.close()


class Database:
    def __init__(self, url: str) -> None:
        if url.startswith("sqlite:///"):
            path = url.removeprefix("sqlite:///")
            if path and path != ":memory:":
                Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(url, future=True)
        try:
            self._verify_schema()
        except PendingMigrationsError:
            self.engine.dispose()
            raise

    @staticmethod
    def _migration_heads() -> set[str]:
        from alembic.config import Config as AlembicConfig
        from alembic.script import ScriptDirectory

        migration_directory = files("mindtrace").joinpath("migrations")
        if not migration_directory.is_dir():
            migration_directory = Path(__file__).resolve().parents[3] / "migrations"
        if not migration_directory.is_dir():
            raise PendingMigrationsError("MindTrace Alembic migration files are unavailable")
        config = AlembicConfig()
        config.set_main_option("script_location", str(migration_directory))
        return set(ScriptDirectory.from_config(config).get_heads())

    def _verify_schema(self) -> None:
        expected_revisions = self._migration_heads()
        with self.engine.connect() as connection:
            if not inspect(connection).has_table("alembic_version"):
                raise PendingMigrationsError(
                    "database schema is not initialized; run `uv run alembic upgrade head`"
                )
            revisions: list[str] = list(
                connection.execute(text("SELECT version_num FROM alembic_version")).scalars()
            )
        if set(revisions) != expected_revisions:
            found = ", ".join(revisions) if revisions else "none"
            expected = ", ".join(sorted(expected_revisions))
            raise PendingMigrationsError(
                f"database schema revision is {found}, expected {expected}; "
                "run `uv run alembic upgrade head`"
            )

    def session(self) -> Session:
        return Session(self.engine, expire_on_commit=False)

    def utcnow(self) -> datetime:
        return datetime.now(UTC)
