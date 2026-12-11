from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import Depends

from mindtrace.config.settings import Settings, get_settings
from mindtrace.experiments.service import ExperimentService
from mindtrace.persistence.database import Database


@lru_cache(maxsize=4)
def _database_for_url(url: str) -> Database:
    return Database(url)


def get_database(settings: Annotated[Settings, Depends(get_settings)]) -> Database:
    return _database_for_url(settings.database_url)


def get_experiment_service(
    database: Annotated[Database, Depends(get_database)],
) -> ExperimentService:
    return ExperimentService(database, fingerprint_cache_dir=Path("data/cache"))
