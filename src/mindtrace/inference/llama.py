from __future__ import annotations

import shutil
import subprocess
import threading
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
    LOG_TAIL_LIMIT_BYTES = 64 * 1024

    def __init__(
        self,
        server_url: str,
        binary: Path | None = None,
        port: int = 8080,
        gpu_layers: int = -1,
        context_size: int = 4096,
        timeout_seconds: float = 120.0,
        parallel_slots: int = 1,
    ) -> None:
        self.server_url = server_url.rstrip("/")
        self.binary = binary
        self.port = port
        self.gpu_layers = gpu_layers
        self.context_size = context_size
        self.timeout_seconds = timeout_seconds
        if not 1 <= parallel_slots <= 5:
            raise ValueError("parallel_slots must be between one and five")
        self.parallel_slots = parallel_slots
        self.process: subprocess.Popen[bytes] | None = None
        self._owned_model_path: Path | None = None
        self._log_tail = bytearray()
        self._log_lock = threading.Lock()
        self._log_reader: threading.Thread | None = None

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
        except (httpx.HTTPError, ValueError) as exc:
            return {"status": "unavailable", "error": str(exc)}

    @property
    def startup_logs(self) -> str:
        with self._log_lock:
            return self._log_tail.decode("utf-8", errors="replace")

    def _capture_logs(self, process: subprocess.Popen[bytes]) -> None:
        if process.stdout is None:
            return
        while chunk := process.stdout.read(4096):
            with self._log_lock:
                self._log_tail.extend(chunk)
                overflow = len(self._log_tail) - self.LOG_TAIL_LIMIT_BYTES
                if overflow > 0:
                    del self._log_tail[:overflow]

    def _get_props(self) -> dict[str, Any]:
        try:
            with httpx.Client(timeout=3.0) as client:
                response = client.get(f"{self.server_url}/props")
                response.raise_for_status()
                payload = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise InferenceError(
                f"cannot verify llama.cpp loaded model through /props: {exc}"
            ) from exc
        if not isinstance(payload, dict):
            raise InferenceError("llama.cpp /props returned an invalid response")
        return payload

    def _verify_model_identity(self, expected_path: Path) -> None:
        props = self._get_props()
        reported_path = props.get("model_path")
        if not isinstance(reported_path, str) or not reported_path.strip():
            raise InferenceError("llama.cpp /props did not report a model path")
        reported = Path(reported_path).expanduser()
        if not reported.is_absolute():
            raise InferenceError(
                f"llama.cpp /props returned an unverifiable relative model path: {reported_path}"
            )
        try:
            actual_path = reported.resolve(strict=True)
        except OSError as exc:
            raise InferenceError(
                f"llama.cpp reported model path cannot be resolved: {reported_path}"
            ) from exc
        if actual_path != expected_path:
            raise InferenceError(
                f"llama.cpp is serving {actual_path}, but {expected_path} was requested"
            )

    def wait_ready(self, timeout_seconds: float = 30.0) -> bool:
        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            if self.process is not None and self.process.poll() is not None:
                return False
            if self.health().get("status") in ("ok", "healthy"):
                return True
            time.sleep(0.25)
        return False

    def start(self, model_path: Path) -> None:
        try:
            expected_path = model_path.expanduser().resolve(strict=True)
        except OSError as exc:
            raise InferenceError(f"requested model path does not exist: {model_path}") from exc
        if not expected_path.is_file():
            raise InferenceError(f"requested model path is not a file: {expected_path}")
        if self.process is not None and self._owned_model_path != expected_path:
            self.stop()
        if self.wait_ready(timeout_seconds=1.0):
            try:
                self._verify_model_identity(expected_path)
            except InferenceError:
                if self.process is not None:
                    self.stop()
                raise
            return
        if self.process is not None:
            self.stop()
        binary = self.resolve_binary()
        if binary is None:
            raise InferenceError(
                "llama.cpp server binary not found. Build or install llama.cpp, "
                "or set MINDTRACE_LLAMA_SERVER_BINARY."
            )
        command = [
            str(binary),
            "--model",
            str(expected_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--ctx-size",
            str(self.context_size * self.parallel_slots),
            "--parallel",
            str(self.parallel_slots),
            "--n-gpu-layers",
            str(self.gpu_layers),
        ]
        try:
            self.process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                bufsize=0,
            )
        except OSError as exc:
            raise InferenceError(f"could not start llama.cpp server: {exc}") from exc
        self._owned_model_path = expected_path
        with self._log_lock:
            self._log_tail.clear()
        self._log_reader = threading.Thread(
            target=self._capture_logs,
            args=(self.process,),
            name="mindtrace-llama-log-reader",
            daemon=True,
        )
        self._log_reader.start()
        if not self.wait_ready(timeout_seconds=30.0):
            return_code = self.process.poll()
            self.stop()
            logs = self.startup_logs.strip() or "No runtime output was captured."
            raise InferenceError(
                f"llama.cpp server did not become ready (exit code: {return_code}). "
                f"Runtime output: {logs}"
            )
        try:
            self._verify_model_identity(expected_path)
        except InferenceError as exc:
            self.stop()
            logs = self.startup_logs.strip()
            detail = f" Runtime output: {logs}" if logs else ""
            raise InferenceError(
                f"started server model verification failed: {exc}.{detail}"
            ) from exc

    def parallel_capacity(self) -> int:
        if self.process is not None and self.process.poll() is None:
            return self.parallel_slots
        try:
            props = self._get_props()
            slots = props.get("total_slots")
            settings = props.get("default_generation_settings")
            context = settings.get("n_ctx") if isinstance(settings, dict) else None
            if type(slots) is int and type(context) is int and context >= self.context_size:
                return max(1, min(self.parallel_slots, slots))
        except InferenceError:
            pass
        return 1

    def stop(self) -> None:
        process = self.process
        if process is not None:
            try:
                if process.poll() is None:
                    try:
                        process.terminate()
                    except ProcessLookupError:
                        pass
                    try:
                        process.wait(timeout=10.0)
                    except subprocess.TimeoutExpired:
                        try:
                            process.kill()
                        except ProcessLookupError:
                            pass
                        process.wait(timeout=5.0)
            finally:
                if self._log_reader is not None:
                    self._log_reader.join(timeout=1.0)
                if process.stdout is not None:
                    process.stdout.close()
                self._log_reader = None
                self.process = None
                self._owned_model_path = None

    def runtime_version(self) -> str | None:
        try:
            build_info = self._get_props().get("build_info")
        except InferenceError:
            build_info = None
        if isinstance(build_info, str) and build_info.strip():
            return build_info.strip()
        if self.process is None or self.process.poll() is not None:
            return None
        binary = self.resolve_binary()
        if binary is None:
            return None
        try:
            result = subprocess.run(
                [str(binary), "--version"],
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if result.returncode != 0:
            return None
        version_output = (result.stdout or result.stderr).strip()
        return version_output.splitlines()[0][:256] if version_output else None

    def infer(
        self,
        prompt: str,
        *,
        chat_template_available: bool,
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int | None = None,
        request_id: str | None = None,
    ) -> InferenceResult:
        request_id = request_id or str(uuid.uuid4())
        started = time.monotonic()
        first_token: float | None = None
        if chat_template_available:
            payload: dict[str, Any] = {
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "stream": False,
            }
            if seed is not None:
                payload["seed"] = seed
            endpoint = "/v1/chat/completions"
        else:
            payload = {
                "prompt": prompt,
                "n_predict": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "stream": False,
            }
            if seed is not None:
                payload["seed"] = seed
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
        except ValueError as exc:
            raise InferenceError("llama.cpp returned invalid JSON") from exc
        if not isinstance(raw, dict):
            raise InferenceError("llama.cpp returned an invalid inference response")
        duration = time.monotonic() - started
        if endpoint == "/v1/chat/completions":
            choices = raw.get("choices", [])
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                raise InferenceError("llama.cpp chat response did not contain a completion choice")
            message = choices[0].get("message")
            if not isinstance(message, dict) or not isinstance(message.get("content"), str):
                raise InferenceError("llama.cpp chat response did not contain string content")
            content = message["content"]
            usage = raw.get("usage", {})
            if not isinstance(usage, dict):
                usage = {}
            prompt_tokens = usage.get("prompt_tokens")
            completion_tokens = usage.get("completion_tokens")
        else:
            content = raw.get("content")
            if not isinstance(content, str):
                raise InferenceError("llama.cpp completion response did not contain string content")
            prompt_tokens = raw.get("tokens_evaluated")
            completion_tokens = raw.get("tokens_predicted")
        prompt_tokens = prompt_tokens if isinstance(prompt_tokens, int) else None
        completion_tokens = completion_tokens if isinstance(completion_tokens, int) else None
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
