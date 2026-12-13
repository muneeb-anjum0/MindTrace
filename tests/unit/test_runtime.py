import io
import subprocess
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
    adapter.process = SimpleNamespace(poll=lambda: None)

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


def test_infer_completion_records_request_configuration_and_telemetry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "content": "Mars",
                "tokens_evaluated": 5,
                "tokens_predicted": 2,
            },
            request=request,
        )

    _patch_client(monkeypatch, httpx.MockTransport(respond))
    result = LlamaCppAdapter("http://runtime").infer(
        "Which planet?",
        chat_template_available=False,
        max_tokens=8,
        temperature=0.25,
        top_p=0.9,
        seed=17,
        request_id="completion-request",
    )

    assert requests[0].url.path == "/completion"
    assert requests[0].read().decode() == (
        '{"prompt":"Which planet?","n_predict":8,"temperature":0.25,'
        '"top_p":0.9,"stream":false,"seed":17}'
    )
    assert result.request_id == "completion-request"
    assert result.content == "Mars"
    assert result.prompt_tokens == 5
    assert result.completion_tokens == 2
    assert result.throughput is not None
    assert result.first_token_seconds is None


def test_infer_chat_completion_normalizes_optional_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Hello"}}],
                "usage": {"prompt_tokens": 4, "completion_tokens": "unknown"},
            },
            request=request,
        )
    )
    _patch_client(monkeypatch, transport)

    result = LlamaCppAdapter("http://runtime").infer(
        "Say hello",
        chat_template_available=True,
    )

    assert result.content == "Hello"
    assert result.prompt_tokens == 4
    assert result.completion_tokens is None
    assert result.throughput is None


def test_start_rejects_missing_model_and_surfaces_process_creation_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = LlamaCppAdapter("http://127.0.0.1:8080")
    missing = tmp_path / "missing.gguf"
    with pytest.raises(InferenceError, match="requested model path does not exist"):
        adapter.start(missing)
    directory = tmp_path / "directory.gguf"
    directory.mkdir()
    with pytest.raises(InferenceError, match="is not a file"):
        adapter.start(directory)

    model_path = _model(tmp_path)
    server = tmp_path / "llama-server"
    server.touch()
    monkeypatch.setattr(adapter, "wait_ready", lambda timeout_seconds: False)
    monkeypatch.setattr(adapter, "resolve_binary", lambda: server)

    def fail_spawn(*_args: object, **_kwargs: object) -> None:
        raise PermissionError("runtime binary is not executable")

    monkeypatch.setattr(llama_module.subprocess, "Popen", fail_spawn)
    with pytest.raises(InferenceError, match="could not start llama.cpp server"):
        adapter.start(model_path)
    assert adapter.process is None


def test_owned_server_shutdown_escalates_after_graceful_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_path = _model(tmp_path)
    server = tmp_path / "llama-server"
    server.touch()

    class FakeProcess:
        stdout = io.BytesIO()
        return_code: int | None = None
        terminated = False
        killed = False
        wait_calls = 0

        def poll(self) -> int | None:
            return self.return_code

        def terminate(self) -> None:
            self.terminated = True

        def kill(self) -> None:
            self.killed = True
            self.return_code = -9

        def wait(self, *, timeout: float) -> int:
            self.wait_calls += 1
            if self.wait_calls == 1:
                raise subprocess.TimeoutExpired("llama-server", timeout)
            return self.return_code or 0

    process = FakeProcess()
    adapter = LlamaCppAdapter("http://127.0.0.1:8080", binary=server)
    readiness = iter((False, True))
    monkeypatch.setattr(adapter, "wait_ready", lambda timeout_seconds: next(readiness))
    monkeypatch.setattr(adapter, "_verify_model_identity", lambda _path: None)
    monkeypatch.setattr(llama_module.subprocess, "Popen", lambda *_args, **_kwargs: process)

    adapter.start(model_path)
    adapter.stop()

    assert process.terminated
    assert process.killed
    assert process.wait_calls == 2
    assert adapter.process is None


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ([], "invalid inference response"),
        ({"choices": []}, "completion choice"),
        ({"choices": [{"message": {"content": None}}]}, "string content"),
    ],
)
def test_infer_rejects_malformed_runtime_response_shapes(
    monkeypatch: pytest.MonkeyPatch,
    payload: object,
    message: str,
) -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json=payload, request=request)
    )
    _patch_client(monkeypatch, transport)

    with pytest.raises(InferenceError, match=message):
        LlamaCppAdapter("http://runtime").infer(
            "prompt",
            chat_template_available=True,
        )


def test_infer_rejects_invalid_json_and_non_object_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    invalid_json = httpx.MockTransport(
        lambda request: httpx.Response(200, content=b"not-json", request=request)
    )
    with monkeypatch.context() as patch:
        _patch_client(patch, invalid_json)
        with pytest.raises(InferenceError, match="invalid JSON"):
            LlamaCppAdapter("http://runtime").infer(
                "prompt",
                chat_template_available=False,
            )

    non_object = httpx.MockTransport(
        lambda request: httpx.Response(200, json=["not", "an", "object"], request=request)
    )
    with monkeypatch.context() as patch:
        _patch_client(patch, non_object)
        with pytest.raises(InferenceError, match="invalid inference response"):
            LlamaCppAdapter("http://runtime").infer(
                "prompt",
                chat_template_available=False,
            )


def test_model_identity_rejects_relative_and_unresolvable_server_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_path = _model(tmp_path)
    adapter = LlamaCppAdapter("http://127.0.0.1:8080")

    for reported_path, error in (
        ("relative/model.gguf", "unverifiable relative model path"),
        (str(tmp_path / "missing.gguf"), "cannot be resolved"),
    ):
        monkeypatch.setattr(adapter, "_get_props", lambda path=reported_path: {"model_path": path})
        with pytest.raises(InferenceError, match=error):
            adapter._verify_model_identity(model_path.resolve())


def test_owned_server_with_unverified_model_is_stopped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_path = _model(tmp_path)
    server = tmp_path / "llama-server"
    server.touch()

    class FakeProcess:
        stdout = io.BytesIO()
        return_code: int | None = None
        terminated = False

        def poll(self) -> int | None:
            return self.return_code

        def terminate(self) -> None:
            self.terminated = True
            self.return_code = 0

        def wait(self, *, timeout: float) -> int:
            return self.return_code or 0

    process = FakeProcess()
    adapter = LlamaCppAdapter("http://127.0.0.1:8080", binary=server)
    readiness = iter((False, True))
    monkeypatch.setattr(adapter, "wait_ready", lambda timeout_seconds: next(readiness))
    monkeypatch.setattr(adapter, "resolve_binary", lambda: server)

    def reject_identity(_path: Path) -> None:
        raise InferenceError("identity verification failed")

    monkeypatch.setattr(adapter, "_verify_model_identity", reject_identity)
    monkeypatch.setattr(llama_module.subprocess, "Popen", lambda *_args, **_kwargs: process)

    with pytest.raises(InferenceError, match="started server model verification failed"):
        adapter.start(model_path)

    assert process.terminated
    assert adapter.process is None


def test_runtime_version_returns_none_when_no_verified_source_is_available(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = LlamaCppAdapter("http://127.0.0.1:8080")
    monkeypatch.setattr(adapter, "_get_props", lambda: {})
    monkeypatch.setattr(adapter, "resolve_binary", lambda: None)
    assert adapter.runtime_version() is None

    binary = tmp_path / "llama-server"
    binary.touch()
    adapter.binary = binary

    def unavailable_props() -> dict[str, object]:
        raise InferenceError("props unavailable")

    monkeypatch.setattr(adapter, "_get_props", unavailable_props)

    def missing_binary(*_args: object, **_kwargs: object) -> None:
        raise FileNotFoundError("binary disappeared")

    monkeypatch.setattr(llama_module.subprocess, "run", missing_binary)
    assert adapter.runtime_version() is None


def test_external_runtime_without_build_info_is_not_attributed_to_local_binary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    binary = tmp_path / "llama-server"
    binary.touch()
    adapter = LlamaCppAdapter("http://127.0.0.1:8080", binary=binary)
    monkeypatch.setattr(adapter, "_get_props", lambda: {})

    def unexpected(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("local binary must not identify an external server")

    monkeypatch.setattr(llama_module.subprocess, "run", unexpected)
    assert adapter.runtime_version() is None


@pytest.mark.parametrize(
    "props,expected",
    [
        ({"total_slots": 3, "default_generation_settings": {"n_ctx": 2048}}, 3),
        ({"total_slots": 8, "default_generation_settings": {"n_ctx": 4096}}, 5),
        ({"total_slots": 5, "default_generation_settings": {"n_ctx": 512}}, 1),
        ({"total_slots": 5}, 1),
        ({"total_slots": True, "default_generation_settings": {"n_ctx": 4096}}, 1),
    ],
)
def test_external_parallel_capacity_requires_verified_slots_and_context(
    monkeypatch, props, expected
):
    adapter = LlamaCppAdapter("http://127.0.0.1:8080", context_size=2048, parallel_slots=5)
    monkeypatch.setattr(adapter, "_get_props", lambda: props)
    assert adapter.parallel_capacity() == expected
    assert adapter.process is None
