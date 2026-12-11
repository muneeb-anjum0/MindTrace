from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mindtrace.cli.main import app
from mindtrace.config.settings import get_settings
from mindtrace.inference.discovery import fingerprint
from mindtrace.persistence.database import Database, ModelRecord


@pytest.fixture(autouse=True)
def clear_settings_cache() -> Iterator[None]:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_cli_migrates_database_and_plans_experiment(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    database_url = f"sqlite:///{tmp_path / 'mindtrace.db'}"
    monkeypatch.setenv("MINDTRACE_DATABASE_URL", database_url)
    runner = CliRunner()

    migration_result = runner.invoke(app, ["db", "upgrade"])
    assert migration_result.exit_code == 0, migration_result.output

    model_path = tmp_path / "fake-model.gguf"
    model_path.write_bytes(b"CLI test fixture")
    cache_dir = tmp_path / "data" / "cache"
    model_hash = fingerprint(model_path, cache_dir)
    database = Database(database_url)
    with database.session() as session:
        session.add(
            ModelRecord(
                id="model-smoke",
                path=str(model_path.resolve()),
                filename=model_path.name,
                file_size=model_path.stat().st_size,
                architecture="test",
                quantization="Q4",
                parameter_count=None,
                context_length=1024,
                chat_template_available=False,
                compatibility="test",
                fingerprint=f"sha256:{model_hash}",
                is_multimodal_projector=False,
                discovered_at=datetime.now(UTC),
            )
        )
        session.commit()

    specification_path = tmp_path / "smoke.json"
    specification_path.write_text(
        json.dumps(
            {
                "spec_version": 1,
                "name": "CLI smoke",
                "dataset_id": "core",
                "dataset_version": "1.0.0",
                "case_ids": ["fact-001"],
                "model_ids": ["model-smoke"],
                "seed": 41,
                "repetitions": 1,
                "max_inference_count": 1,
            }
        ),
        encoding="utf-8",
    )
    plan_result = runner.invoke(
        app,
        ["experiment", "plan", str(specification_path), "--json"],
    )
    assert plan_result.exit_code == 0, plan_result.output
    plan = json.loads(plan_result.output)
    assert plan["planned_inference_count"] == 1
    assert plan["model_ids"] == ["model-smoke"]

    create_result = runner.invoke(
        app,
        ["experiment", "create", str(specification_path)],
    )
    assert create_result.exit_code == 0, create_result.output
    created = json.loads(create_result.output)
    assert created["state"] == "validated"
    assert created["plan"]["planned_inference_count"] == 1

    list_result = runner.invoke(app, ["experiment", "list", "--json"])
    assert list_result.exit_code == 0, list_result.output
    experiments = json.loads(list_result.output)
    assert len(experiments) == 1
    assert experiments[0]["name"] == "CLI smoke"


def test_worker_start_command_is_exposed() -> None:
    result = CliRunner().invoke(app, ["worker", "start", "--help"])

    assert result.exit_code == 0, result.output
    assert "Continuously claim queued experiment tasks" in result.output


def test_worker_start_drains_ready_experiment_and_stops_cleanly(monkeypatch) -> None:
    import mindtrace.cli.main as cli

    calls: list[tuple[str, dict[str, object]]] = []

    class FakeSession:
        def __enter__(self) -> FakeSession:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def scalars(self, _statement: object) -> list[str]:
            return ["experiment-id"]

    class FakeDatabase:
        def session(self) -> FakeSession:
            return FakeSession()

    class FakeWorker:
        RUNNABLE_EXPERIMENT_STATES = {"queued"}

        def __init__(self, _database: object, _settings: object) -> None:
            pass

        def run(self, experiment_id: str, **kwargs: object) -> int:
            calls.append((experiment_id, kwargs))
            return 0

    def interrupt(_seconds: float) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_database", FakeDatabase)
    monkeypatch.setattr(cli, "ExperimentWorker", FakeWorker)
    monkeypatch.setattr(cli.time, "sleep", interrupt)
    result = CliRunner().invoke(app, ["worker", "start"])

    assert result.exit_code == 0, result.output
    assert "Worker stopped." in result.output
    assert calls == [("experiment-id", {"wait": False})]
