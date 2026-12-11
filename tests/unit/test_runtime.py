from pathlib import Path

from mindtrace.inference.llama import LlamaCppAdapter


def test_missing_binary_is_reported(tmp_path: Path) -> None:
    adapter = LlamaCppAdapter(
        "http://127.0.0.1:8080",
        tmp_path / "missing-server",
    )
    assert adapter.resolve_binary() is None


def test_health_is_bounded() -> None:
    adapter = LlamaCppAdapter("http://127.0.0.1:1")
    status = adapter.health()
    assert status["status"] == "unavailable"
