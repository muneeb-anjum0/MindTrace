from __future__ import annotations

from datetime import UTC, datetime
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
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session


class Base(DeclarativeBase):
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
    server_url = Column(String, nullable=False)
    binary_path = Column(String)
    runtime_version = Column(String)
    gpu_layers = Column(Integer, nullable=False)
    context_size = Column(Integer, nullable=False)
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
    cpu_fallback = Column(Boolean, nullable=False)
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
        Base.metadata.create_all(self.engine)

    def session(self) -> Session:
        return Session(self.engine, expire_on_commit=False)

    def utcnow(self) -> datetime:
        return datetime.now(UTC)
