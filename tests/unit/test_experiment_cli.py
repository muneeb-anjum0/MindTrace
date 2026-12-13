from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from typer.testing import CliRunner

from mindtrace.api.dependencies import get_database
from mindtrace.api.dependencies import get_settings as get_api_settings
from mindtrace.api.main import create_app
from mindtrace.cli.main import app
from mindtrace.config.settings import Settings, get_settings
from mindtrace.inference.discovery import fingerprint
from mindtrace.persistence.database import Database, ModelRecord, RuntimeConfiguration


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

    experiment_id = experiments[0]["experiment_id"]
    cli_statistics = runner.invoke(
        app,
        ["experiment", "stats", experiment_id, "--json"],
    )
    application = create_app()
    application.dependency_overrides[get_database] = lambda: database
    application.dependency_overrides[get_api_settings] = lambda: Settings(
        database_url=database_url,
    )
    with TestClient(application, base_url="http://127.0.0.1") as client:
        api_statistics = client.get(f"/api/v1/experiments/{experiment_id}/statistics")
    application.dependency_overrides.clear()

    assert cli_statistics.exit_code == 0, cli_statistics.output
    assert api_statistics.status_code == 200
    assert json.loads(cli_statistics.output) == api_statistics.json()


def test_worker_start_command_is_exposed() -> None:
    result = CliRunner().invoke(app, ["worker", "start", "--help"])

    assert result.exit_code == 0, result.output
    assert "Continuously claim queued experiment tasks" in result.output


def test_infer_records_request_configuration_without_claiming_device_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mindtrace.cli.main as cli

    monkeypatch.chdir(tmp_path)
    database_url = f"sqlite:///{tmp_path / 'infer.db'}"
    monkeypatch.setenv("MINDTRACE_DATABASE_URL", database_url)
    monkeypatch.setenv("MINDTRACE_GPU_LAYERS", "-1")
    runner = CliRunner()
    assert runner.invoke(app, ["db", "upgrade"]).exit_code == 0
    database = Database(database_url)
    with database.session() as session:
        session.add(
            ModelRecord(
                id="model",
                path="model.gguf",
                filename="model.gguf",
                file_size=1,
                architecture=None,
                quantization=None,
                parameter_count=None,
                context_length=None,
                chat_template_available=False,
                compatibility="unknown",
                fingerprint="sha256:test",
                is_multimodal_projector=False,
                discovered_at=datetime.now(UTC),
            )
        )
        session.commit()

    class FakeAdapter:
        def __init__(self, *_args):
            pass

        def start(self, _path):
            pass

        def stop(self):
            pass

        def runtime_version(self):
            return None

        def resolve_binary(self):
            return None

        def infer(self, *_args, **_kwargs):
            return SimpleNamespace(
                request_id="request-1",
                content="answer",
                prompt_tokens=1,
                completion_tokens=1,
                duration_seconds=1.0,
                first_token_seconds=None,
                throughput=1.0,
                raw={},
            )

    monkeypatch.setattr(cli, "LlamaCppAdapter", FakeAdapter)
    result = runner.invoke(app, ["infer", "--model", "model", "--prompt", "question"])
    assert result.exit_code == 0, result.output
    with database.session() as session:
        assert session.get(ModelRecord, "model").compatibility == "verified"
        assert session.scalar(select(RuntimeConfiguration)).request_id == "request-1"


def test_dashboard_disables_interactive_prompt_and_usage_telemetry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import mindtrace.cli.main as cli

    calls: list[list[str]] = []
    monkeypatch.setattr(cli.subprocess, "run", lambda command, **_kwargs: calls.append(command))

    result = CliRunner().invoke(app, ["dashboard"])

    assert result.exit_code == 0, result.output
    assert calls
    assert "--server.headless" in calls[0]
    assert "--browser.gatherUsageStats" in calls[0]
    assert calls[0][calls[0].index("--browser.gatherUsageStats") + 1] == "false"
    assert calls[0][calls[0].index("--theme.base") + 1] == "light"
    assert calls[0][calls[0].index("--theme.textColor") + 1] == "#171717"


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


def test_worker_continues_after_incompatible_experiment(monkeypatch) -> None:
    import mindtrace.cli.main as cli

    calls: list[str] = []

    class FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def scalars(self, _statement):
            return ["legacy", "compatible"]

    class FakeDatabase:
        def session(self):
            return FakeSession()

    class FakeWorker:
        RUNNABLE_EXPERIMENT_STATES = {"queued"}

        def __init__(self, *_args):
            pass

        def run(self, experiment_id, **_kwargs):
            calls.append(experiment_id)
            if experiment_id == "legacy":
                raise cli.MethodologyIncompatibleError("unknown provenance")
            return 0

    def interrupt(_seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_database", FakeDatabase)
    monkeypatch.setattr(cli, "ExperimentWorker", FakeWorker)
    monkeypatch.setattr(cli.time, "sleep", interrupt)
    result = CliRunner().invoke(app, ["worker", "start"])
    assert result.exit_code == 0, result.output
    assert calls == ["legacy", "compatible"]
    assert "unknown provenance" in result.output


def test_doctor_reports_unavailable_nvidia_smi(monkeypatch) -> None:
    import mindtrace.cli.main as cli

    class FakeAdapter:
        def __init__(self, *_args):
            pass

        def resolve_binary(self):
            return None

        def runtime_version(self):
            return None

    def missing_smi(*_args, **_kwargs):
        raise FileNotFoundError("nvidia-smi unavailable")

    monkeypatch.setattr(cli, "LlamaCppAdapter", FakeAdapter)
    monkeypatch.setattr(cli.subprocess, "run", missing_smi)
    result = CliRunner().invoke(app, ["doctor", "--json"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["nvidia_smi"] is None
    assert "nvidia-smi unavailable" in report["nvidia_smi_error"]
