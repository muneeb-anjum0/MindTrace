import os
from pathlib import Path

import pytest

from mindtrace.inference.discovery import read_gguf_metadata
from mindtrace.inference.llama import LlamaCppAdapter

pytestmark = pytest.mark.integration


def test_real_local_model_inference() -> None:
    model_value = os.environ.get("MINDTRACE_TEST_MODEL")
    if not model_value:
        pytest.skip("set MINDTRACE_TEST_MODEL to run real local inference")
    model_path = Path(model_value).expanduser()
    if not model_path.is_file():
        pytest.fail(f"MINDTRACE_TEST_MODEL is not a file: {model_path}")

    binary_value = os.environ.get("MINDTRACE_LLAMA_SERVER_BINARY")
    binary = Path(binary_value).expanduser() if binary_value else None
    adapter = LlamaCppAdapter(
        os.environ.get("MINDTRACE_TEST_SERVER_URL", "http://127.0.0.1:8098"),
        binary=binary,
        port=8098,
        gpu_layers=int(os.environ.get("MINDTRACE_TEST_GPU_LAYERS", "0")),
        context_size=1024,
        timeout_seconds=300.0,
    )
    metadata = read_gguf_metadata(model_path)
    has_chat_template = any(key.endswith("chat_template") for key in metadata)
    try:
        adapter.start(model_path)
        result = adapter.infer(
            "Explain gravity in one sentence.",
            chat_template_available=has_chat_template,
            max_tokens=32,
            temperature=0.0,
        )
    finally:
        adapter.stop()
    assert result.content.strip()
