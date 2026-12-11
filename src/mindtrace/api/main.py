from fastapi import FastAPI

from mindtrace.config.settings import get_settings
from mindtrace.inference.discovery import discover_models
from mindtrace.inference.llama import LlamaCppAdapter
from mindtrace.persistence.database import Database
from mindtrace.persistence.repositories import ModelRepository

app = FastAPI(title="MindTrace", version="0.1.0")


@app.get("/health")
def health() -> dict[str, object]:
    settings = get_settings()
    runtime = LlamaCppAdapter(settings.llama_server_url)
    return {"application": "ok", "runtime": runtime.health()}


@app.get("/api/v1/models")
def list_models() -> list[dict[str, object]]:
    settings = get_settings()
    database = Database(settings.database_url)
    with database.session() as session:
        records = ModelRepository(session).list()
        return [
            {
                "id": record.id,
                "filename": record.filename,
                "path": record.path,
                "architecture": record.architecture,
                "quantization": record.quantization,
                "fingerprint": record.fingerprint,
                "compatibility": record.compatibility,
            }
            for record in records
        ]


@app.post("/api/v1/models/discover")
def discover() -> dict[str, object]:
    settings = get_settings()
    database = Database(settings.database_url)
    discovered = discover_models(settings.model_dirs, __import__("pathlib").Path("data/cache"))
    with database.session() as session:
        repository = ModelRepository(session)
        language_models = [model for model in discovered if not model.is_multimodal_projector]
        for model in language_models:
            repository.register(model)
        session.commit()
    return {"count": len(language_models)}
