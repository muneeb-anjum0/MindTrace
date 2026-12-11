from __future__ import annotations

import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx


class InferenceError(RuntimeError):
    pass


class InferenceTimeoutError(InferenceError):
    pass


@dataclass(frozen=True)
class InferenceResult:
    request_id: str
    content: str
    prompt_tokens: int | None
    completion_tokens: int | None
    duration_seconds: float
    first_token_seconds: float | None
    throughput: float | None
    raw: dict[str, Any]


class LlamaCppAdapter:
    def __init__(
        self,
        server_url: str,
        binary: Path | None = None,
        port: int = 8080,
        gpu_layers: int = -1,
        context_size: int = 4096,
        timeout_seconds: float = 120.0,
    ) -> None:
        self.server_url = server_url.rstrip("/")
        self.binary = binary
        self.port = port
        self.gpu_layers = gpu_layers
        self.context_size = context_size
        self.timeout_seconds = timeout_seconds
        self.process: subprocess.Popen[bytes] | None = None

    def resolve_binary(self) -> Path | None:
        if self.binary is not None:
            return self.binary if self.binary.exists() else None
        for name in ("llama-server", "llama.cpp", "server"):
            found = shutil.which(name)
            if found:
                return Path(found)
        candidates = [
            Path("runtime/llama.cpp/build/bin/llama-server"),
            Path("runtime/llama.cpp-src/build/bin/llama-server"),
            Path("runtime/llama.cpp-cuda/llama-server"),
            Path("runtime/llama.cpp/build/bin/server"),
            Path.home() / ".local/bin/llama-server",
        ]
        return next((path for path in candidates if path.exists()), None)

    def health(self) -> dict[str, Any]:
        try:
            with httpx.Client(timeout=2.0) as client:
                response = client.get(f"{self.server_url}/health")
                response.raise_for_status()
                payload = response.json()
                return payload if isinstance(payload, dict) else {"status": "invalid"}
        except httpx.HTTPError as exc:
            return {"status": "unavailable", "error": str(exc)}

    def wait_ready(self, timeout_seconds: float = 30.0) -> bool:
        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            if self.health().get("status") in ("ok", "healthy"):
                return True
            time.sleep(0.25)
        return False

    def start(self, model_path: Path) -> None:
        binary = self.resolve_binary()
        if binary is None:
            raise InferenceError(
                "llama.cpp server binary not found. Build or install llama.cpp, "
                "or set MINDTRACE_LLAMA_SERVER_BINARY."
            )
        if self.wait_ready(timeout_seconds=1.0):
            return
        command = [
            str(binary),
            "--model",
            str(model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--ctx-size",
            str(self.context_size),
            "--n-gpu-layers",
            str(self.gpu_layers),
        ]
        self.process = subprocess.Popen(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if not self.wait_ready(timeout_seconds=30.0):
            self.stop()
            raise InferenceError(
                "llama.cpp server did not become ready; check model compatibility and runtime logs."
            )

    def stop(self) -> None:
        if self.process is not None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5.0)
            self.process = None

    def infer(
        self,
        prompt: str,
        *,
        chat_template_available: bool,
        max_tokens: int = 256,
        temperature: float = 0.0,
    ) -> InferenceResult:
        request_id = str(uuid.uuid4())
        started = time.monotonic()
        first_token: float | None = None
        if chat_template_available:
            payload: dict[str, Any] = {
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": temperature,
                "stream": False,
            }
            endpoint = "/v1/chat/completions"
        else:
            payload = {
                "prompt": prompt,
                "n_predict": max_tokens,
                "temperature": temperature,
                "stream": False,
            }
            endpoint = "/completion"
        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                response = client.post(f"{self.server_url}{endpoint}", json=payload)
                response.raise_for_status()
                raw = response.json()
        except httpx.TimeoutException as exc:
            raise InferenceTimeoutError("llama.cpp inference request timed out") from exc
        except httpx.HTTPError as exc:
            raise InferenceError(f"llama.cpp request failed: {exc}") from exc
        duration = time.monotonic() - started
        if endpoint == "/v1/chat/completions":
            choices = raw.get("choices", [])
            content = choices[0].get("message", {}).get("content", "") if choices else ""
            usage = raw.get("usage", {})
            prompt_tokens = usage.get("prompt_tokens")
            completion_tokens = usage.get("completion_tokens")
        else:
            content = str(raw.get("content", ""))
            prompt_tokens = raw.get("tokens_evaluated")
            completion_tokens = raw.get("tokens_predicted")
        throughput = (
            completion_tokens / duration
            if isinstance(completion_tokens, (int, float)) and duration > 0
            else None
        )
        return InferenceResult(
            request_id=request_id,
            content=content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            duration_seconds=duration,
            first_token_seconds=first_token,
            throughput=throughput,
            raw=raw,
        )
