from sqlalchemy import select
from sqlalchemy.orm import Session

from mindtrace.domain.models import DiscoveredModel
from mindtrace.persistence.database import (
    ApplicationEvent,
    ModelRecord,
)


class ModelRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def register(self, model: DiscoveredModel) -> None:
        record = self.session.scalar(select(ModelRecord).where(ModelRecord.id == model.model_id))
        values = {
            "path": str(model.path),
            "filename": model.filename,
            "file_size": model.file_size,
            "architecture": model.architecture,
            "quantization": model.quantization,
            "parameter_count": model.parameter_count,
            "context_length": model.context_length,
            "chat_template_available": model.chat_template_available,
            "compatibility": model.compatibility,
            "fingerprint": model.fingerprint,
            "is_multimodal_projector": model.is_multimodal_projector,
            "discovered_at": model.discovered_at,
        }
        if record is None:
            self.session.add(ModelRecord(id=model.model_id, **values))
        else:
            for key, value in values.items():
                setattr(record, key, value)

    def list(self) -> list[ModelRecord]:
        return list(self.session.scalars(select(ModelRecord).order_by(ModelRecord.filename)))

    def get(self, model_id: str) -> ModelRecord | None:
        return self.session.scalar(select(ModelRecord).where(ModelRecord.id == model_id))


class EventRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def add(self, event_type: str, payload: dict[str, object], at: object) -> None:
        self.session.add(ApplicationEvent(event_type=event_type, payload=payload, created_at=at))
