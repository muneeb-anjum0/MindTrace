from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass(frozen=True)
class DiscoveredModel:
    model_id: str
    path: Path
    filename: str
    file_size: int
    architecture: str | None
    quantization: str | None
    parameter_count: str | None
    context_length: int | None
    chat_template_available: bool
    compatibility: str
    fingerprint: str
    discovered_at: datetime
    is_multimodal_projector: bool = False
