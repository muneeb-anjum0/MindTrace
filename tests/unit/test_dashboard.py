from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

import httpx
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[2]
DASHBOARD = ROOT / "src" / "mindtrace" / "dashboard" / "app.py"


def _dashboard_response(
    method: str,
    url: str,
    *,
    fail_models: bool = False,
) -> httpx.Response:
    path = httpx.URL(url).path
    status_code = 200
    if path == "/api/v1/system":
        payload: dict[str, Any] = {
            "database": "available",
            "runtime_version": None,
            "worker_active": False,
        }
    elif path == "/api/v1/experiments" and method == "GET":
        payload = {"items": [], "total": 0}
    elif path == "/api/v1/models" and fail_models:
        status_code = 503
        payload = {"error": {"message": "model registry temporarily unavailable"}}
    elif path == "/api/v1/models":
        payload = {
            "items": [
                {
                    "id": "model-1",
                    "filename": "model.gguf",
                    "architecture": "test",
                    "compatibility": "compatible",
                }
            ],
            "total": 1,
        }
    elif path == "/api/v1/datasets":
        payload = {
            "items": [
                {
                    "dataset_id": "sample",
                    "version": "1.0.0",
                    "case_count": 1,
                    "source": "test",
                }
            ],
            "total": 1,
        }
    elif path == "/api/v1/datasets/sample/1.0.0":
        payload = {"case_count": 1, "cases": [{"case_id": "case-1"}]}
    elif path == "/api/v1/experiments/exp-1":
        payload = {
            "experiment_id": "exp-1",
            "state": "completed",
            "progress": 1.0,
            "task_states": {"succeeded": 1},
        }
    elif path.endswith("/results"):
        payload = {"items": [{"case_id": "case-1"}], "total": 1}
    elif path.endswith("/statistics"):
        payload = {"groups": {}, "paired_comparisons": []}
    elif method == "POST" and path.endswith("/plan"):
        payload = {"planned_inference_count": 1}
    elif method == "POST" and path == "/api/v1/experiments":
        payload = {"experiment_id": "exp-1", "state": "queued", "created": True}
    elif method == "POST" and path.endswith("/replay"):
        payload = {"experiment_id": "exp-2", "state": "queued", "created": True}
    else:
        payload = {}
    request = httpx.Request(method, url)
    return httpx.Response(status_code, json=payload, request=request)


def test_dashboard_shows_api_error_instead_of_empty_model_state(
    monkeypatch: Any,
) -> None:
    monkeypatch.setattr(
        httpx,
        "request",
        lambda method, url, **_kwargs: _dashboard_response(
            method,
            url,
            fail_models=True,
        ),
    )

    app = AppTest.from_file(str(DASHBOARD)).run()
    app.radio[0].set_value("Experiment Studio").run()

    assert not app.exception
    assert any("model registry temporarily unavailable" in item.value for item in app.error)
    assert any("Models could not be loaded" in item.value for item in app.info)
    assert not any("No models are registered" in item.value for item in app.info)


def test_dashboard_surfaces_api_connection_failures(monkeypatch: Any) -> None:
    def request(method: str, url: str, **_kwargs: Any) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=httpx.Request(method, url))

    monkeypatch.setattr(httpx, "request", request)

    app = AppTest.from_file(str(DASHBOARD)).run()
    app.radio[0].set_value("Experiment Studio").run()

    assert not app.exception
    assert any("MindTrace API is unavailable" in item.value for item in app.error)
    assert any("Dataset versions could not be loaded" in item.value for item in app.info)


def test_dashboard_displays_empty_catalogs_as_empty_states(monkeypatch: Any) -> None:
    def request(method: str, url: str, **_kwargs: Any) -> httpx.Response:
        path = httpx.URL(url).path
        if path in {"/api/v1/models", "/api/v1/datasets"}:
            response = httpx.Response(
                200,
                json={"items": [], "total": 0},
                request=httpx.Request(method, url),
            )
            return response
        return _dashboard_response(method, url)

    monkeypatch.setattr(httpx, "request", request)

    app = AppTest.from_file(str(DASHBOARD)).run()
    app.radio[0].set_value("Experiment Studio").run()

    assert not app.exception
    assert any("No dataset is available" in item.value for item in app.info)
    app.radio[0].set_value("Model Lab").run()
    assert any("No models are registered" in item.value for item in app.info)


def test_dashboard_discovers_configured_models(monkeypatch: Any) -> None:
    discovery_calls: list[str] = []

    def request(method: str, url: str, **_kwargs: Any) -> httpx.Response:
        path = httpx.URL(url).path
        if method == "POST" and path == "/api/v1/models/discover":
            discovery_calls.append(path)
            response = httpx.Response(
                200,
                json={"items": [], "total": 0},
                request=httpx.Request(method, url),
            )
            return response
        return _dashboard_response(method, url)

    monkeypatch.setattr(httpx, "request", request)
    app = AppTest.from_file(str(DASHBOARD)).run()
    app.radio[0].set_value("Model Lab").run()

    next(
        button for button in app.button if button.label == "Discover configured model directories"
    ).click().run()

    assert not app.exception
    assert discovery_calls == ["/api/v1/models/discover"]


def test_dashboard_can_plan_submit_and_replay_experiment(monkeypatch: Any) -> None:
    calls: list[tuple[str, str, dict[str, Any]]] = []

    def request(method: str, url: str, **kwargs: Any) -> httpx.Response:
        calls.append((method, httpx.URL(url).path, kwargs))
        return _dashboard_response(method, url)

    monkeypatch.setattr(httpx, "request", request)
    app = AppTest.from_file(str(DASHBOARD)).run()
    app.radio[0].set_value("Experiment Studio").run()

    app.multiselect[0].set_value(["model-1"]).run()
    app.multiselect[1].set_value(["case-1"]).run()
    next(button for button in app.button if button.label == "Plan experiment").click().run()
    assert "experiment_plan" in app.session_state

    next(
        button for button in app.button if button.label == "Submit planned experiment"
    ).click().run()
    assert app.session_state["experiment_id"] == "exp-1"
    assert app.radio[0].value == "Live Runs"
    assert any(method == "POST" and path == "/api/v1/experiments" for method, path, _ in calls)

    app.radio[0].set_value("Exports & Replay").run()
    next(button for button in app.button if button.label == "Replay experiment").click().run()
    assert app.session_state["experiment_id"] == "exp-2"
    replay_request = next(
        kwargs
        for method, path, kwargs in calls
        if method == "POST" and path == "/api/v1/experiments/exp-1/replay"
    )
    assert replay_request["headers"]["Idempotency-Key"]


def test_dashboard_lifecycle_controls_reflect_api_state(monkeypatch: Any) -> None:
    state = {"value": "running"}
    calls: list[str] = []

    def request(method: str, url: str, **_kwargs: Any) -> httpx.Response:
        path = httpx.URL(url).path
        if method == "GET" and path == "/api/v1/experiments/exp-1":
            payload = {
                "experiment_id": "exp-1",
                "state": state["value"],
                "progress": 0.0,
                "task_states": {"pending": 1},
            }
        elif method == "POST" and path.startswith("/api/v1/experiments/exp-1/"):
            action = path.rsplit("/", maxsplit=1)[-1]
            calls.append(action)
            state["value"] = {"pause": "paused", "resume": "running", "cancel": "cancelled"}[action]
            payload = {"experiment_id": "exp-1", "state": state["value"]}
        else:
            return _dashboard_response(method, url)
        return httpx.Response(200, json=payload, request=httpx.Request(method, url))

    monkeypatch.setattr(httpx, "request", request)
    app = AppTest.from_file(str(DASHBOARD)).run()
    app.radio[0].set_value("Live Runs").run()
    app.session_state["experiment_id"] = "exp-1"
    app.run()

    next(button for button in app.button if button.label == "Pause").click().run()
    assert state["value"] == "paused"
    assert any(button.label == "Cancel" for button in app.button)
    next(button for button in app.button if button.label == "Resume").click().run()
    assert state["value"] == "running"
    next(button for button in app.button if button.label == "Cancel").click().run()

    assert state["value"] == "cancelled"
    assert calls == ["pause", "resume", "cancel"]


def test_dashboard_shows_empty_results_and_export_errors(
    monkeypatch: Any,
) -> None:
    export_status = {"value": 200}

    def request(method: str, url: str, **_kwargs: Any) -> httpx.Response:
        path = httpx.URL(url).path
        if path.endswith("/results"):
            return httpx.Response(
                200,
                json={"items": [], "total": 0},
                request=httpx.Request(method, url),
            )
        return _dashboard_response(method, url)

    def get(url: str, **_kwargs: Any) -> httpx.Response:
        return httpx.Response(
            export_status["value"],
            content=b'{"results":[]}',
            headers={"content-type": "application/json"},
            request=httpx.Request("GET", url),
        )

    monkeypatch.setattr(httpx, "request", request)
    monkeypatch.setattr(httpx, "get", get)
    app = AppTest.from_file(str(DASHBOARD)).run()
    app.radio[0].set_value("Exports & Replay").run()

    next(field for field in app.text_input if field.label == "Experiment ID").set_value(
        "exp-1"
    ).run()

    next(button for button in app.button if button.label == "Prepare export").click().run()
    assert [button.label for button in app.download_button] == ["Download export"]

    export_status["value"] = 503
    next(button for button in app.button if button.label == "Prepare export").click().run()
    assert any("Export failed (503)" in item.value for item in app.error)


@pytest.mark.parametrize(
    "page",
    [
        "Overview",
        "Model Lab",
        "Dataset Explorer",
        "Experiment Studio",
        "Live Runs",
        "Analysis",
        "Response Explorer",
        "Exports & Replay",
    ],
)
def test_all_workspace_pages_render(monkeypatch: Any, page: str) -> None:
    monkeypatch.setattr(
        httpx, "request", lambda method, url, **kwargs: _dashboard_response(method, url)
    )
    app = AppTest.from_file(str(DASHBOARD)).run()
    app.session_state["experiment_id"] = "exp-1"
    app.radio[0].set_value(page).run()
    assert not app.exception
    assert app.radio[0].value == page


def test_native_theme_matches_packaged_launcher_theme() -> None:
    from mindtrace.dashboard.presentation import THEME

    config = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text())
    assert config["theme"] == THEME
    assert THEME["base"] == "light"
