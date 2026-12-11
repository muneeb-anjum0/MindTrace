from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

import mindtrace.inference.llama as llama_module
from mindtrace.inference.llama import (
    InferenceError,
    InferenceTimeoutError,
    LlamaCppAdapter,
)


def _model(tmp_path: Path, name: str = "model.gguf") -> Path:
    model_path = tmp_path / name
    model_path.write_bytes(b"GGUF fixture")
    return model_path


def test_missing_binary_is_reported(tmp_path: Path) -> None:
    adapter = LlamaCppAdapter("http://127.0.0.1:8080", tmp_path / "missing-server")
    assert adapter.resolve_binary() is None


def test_health_is_bounded() -> None:
    adapter = LlamaCppAdapter("http://127.0.0.1:1")
    assert adapter.health()["status"] == "unavailable"


def test_reuses_matching_external_server_without_owning_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_path = _model(tmp_path)
    adapter = LlamaCppAdapter("http://127.0.0.1:8080")
    monkeypatch.setattr(adapter, "wait_ready", lambda timeout_seconds: True)
    monkeypatch.setattr(
        adapter,
        "_get_props",
        lambda: {"model_path": str(model_path.resolve())},
    )

    adapter.start(model_path)
    adapter.stop()

    assert adapter.process is None


def test_rejects_wrong_model_on_external_server_without_stopping_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requested = _model(tmp_path, "requested.gguf")
    serving = _model(tmp_path, "serving.gguf")
    adapter = LlamaCppAdapter("http://127.0.0.1:8080")
    monkeypatch.setattr(adapter, "wait_ready", lambda timeout_seconds: True)
    monkeypatch.setattr(
        adapter,
        "_get_props",
        lambda: {"model_path": str(serving.resolve())},
    )

    with pytest.raises(InferenceError, match="is serving"):
        adapter.start(requested)

    assert adapter.process is None


def test_fails_closed_when_external_model_identity_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = LlamaCppAdapter("http://127.0.0.1:8080")
    monkeypatch.setattr(adapter, "wait_ready", lambda timeout_seconds: True)
    monkeypatch.setattr(adapter, "_get_props", lambda: {"build_info": "llama.cpp"})

    with pytest.raises(InferenceError, match="did not report a model path"):
        adapter.start(_model(tmp_path))

    assert adapter.process is None


def test_runtime_version_uses_server_build_information(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = LlamaCppAdapter("http://127.0.0.1:8080")
    monkeypatch.setattr(
        adapter,
        "_get_props",
        lambda: {"build_info": "llama.cpp 1.1.1-dev (build 1, commit abc123)"},
    )

    assert adapter.runtime_version() == "llama.cpp 1.1.1-dev (build 1, commit abc123)"


def test_runtime_version_falls_back_to_binary_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    binary = tmp_path / "llama-server"
    binary.touch()
    adapter = LlamaCppAdapter("http://127.0.0.1:8080", binary=binary)

    def unavailable_props() -> dict[str, object]:
        raise InferenceError("props unavailable")

    monkeypatch.setattr(adapter, "_get_props", unavailable_props)
    monkeypatch.setattr(
        llama_module.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0,
            stdout="version: 1.1.1-dev (build 1, commit abc123)\n",
            stderr="",
        ),
    )

    assert adapter.runtime_version() == "version: 1.1.1-dev (build 1, commit abc123)"


def test_failed_startup_surfaces_bounded_runtime_logs(tmp_path: Path) -> None:
    model_path = _model(tmp_path)
    server = tmp_path / "failing-server"
    server.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "sys.stderr.write('x' * 100000 + 'TAIL_MARKER')\n"
        "raise SystemExit(7)\n"
    )
    server.chmod(0o755)
    adapter = LlamaCppAdapter("http://127.0.0.1:1", binary=server)

    with pytest.raises(InferenceError, match="exit code: 7") as error:
        adapter.start(model_path)

    assert "TAIL_MARKER" in str(error.value)
    assert len(adapter.startup_logs.encode("utf-8")) <= adapter.LOG_TAIL_LIMIT_BYTES
    assert adapter.process is None


def _patch_client(
    monkeypatch: pytest.MonkeyPatch,
    handler: httpx.MockTransport,
) -> None:
    client_type = httpx.Client
    monkeypatch.setattr(
        llama_module.httpx,
        "Client",
        lambda **kwargs: client_type(transport=handler, **kwargs),
    )


def test_infer_classifies_http_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(503, request=request))
    _patch_client(monkeypatch, transport)

    with pytest.raises(InferenceError, match="request failed"):
        LlamaCppAdapter("http://runtime").infer(
            "prompt",
            chat_template_available=False,
        )


def test_infer_rejects_malformed_response(monkeypatch: pytest.MonkeyPatch) -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json={"content": None}, request=request)
    )
    _patch_client(monkeypatch, transport)

    with pytest.raises(InferenceError, match="string content"):
        LlamaCppAdapter("http://runtime").infer(
            "prompt",
            chat_template_available=False,
        )


def test_infer_classifies_timeouts(monkeypatch: pytest.MonkeyPatch) -> None:
    def timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("runtime timed out", request=request)

    _patch_client(monkeypatch, httpx.MockTransport(timeout))

    with pytest.raises(InferenceTimeoutError, match="timed out"):
        LlamaCppAdapter("http://runtime").infer(
            "prompt",
            chat_template_available=False,
        )
