from __future__ import annotations

import ipaddress
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from mindtrace.config.settings import Settings

ROOT = Path(__file__).resolve().parents[1]


def _wait_for_api(process: subprocess.Popen[bytes], health_url: str) -> None:
    deadline = time.monotonic() + 60.0
    last_error: str | None = None
    while time.monotonic() < deadline:
        return_code = process.poll()
        if return_code is not None:
            raise RuntimeError(f"MindTrace API exited before becoming ready ({return_code})")
        try:
            with urlopen(health_url, timeout=1.0) as response:
                if response.status == 200:
                    return
                last_error = f"API health endpoint returned HTTP {response.status}"
        except (OSError, URLError) as exc:
            last_error = str(exc)
        time.sleep(0.25)
    raise TimeoutError(f"MindTrace API did not become ready within 60 seconds: {last_error}")


def _stop(processes: Sequence[subprocess.Popen[bytes]]) -> None:
    for process in reversed(processes):
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            continue
    for process in reversed(processes):
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            process.poll()
            try:
                os.killpg(process.pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.05)
        else:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        try:
            process.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=5.0)
            except subprocess.TimeoutExpired as timeout_exc:
                raise RuntimeError(
                    f"MindTrace child process {process.pid} did not stop after SIGKILL"
                ) from timeout_exc
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            try:
                os.killpg(process.pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.05)
        else:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=5.0)
            except subprocess.TimeoutExpired as timeout_exc:
                raise RuntimeError(
                    f"MindTrace child process {process.pid} did not stop after SIGKILL"
                ) from timeout_exc
            try:
                os.killpg(process.pid, 0)
            except ProcessLookupError:
                continue
            raise RuntimeError(f"MindTrace managed process group {process.pid} did not stop")


def main() -> int:
    uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError("uv was not found on PATH; install uv before starting MindTrace")

    settings = Settings()
    host = settings.host
    try:
        loopback = host.casefold() == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = False
    if not loopback:
        raise RuntimeError("The local launcher requires a loopback MINDTRACE_HOST")
    url_host = f"[{host}]" if ":" in host else host
    api_url = f"http://{url_host}:{settings.port}"
    health_url = os.environ.get("MINDTRACE_API_HEALTH_URL", f"{api_url}/health/live")
    child_env = os.environ.copy()
    child_env.setdefault("MINDTRACE_API_URL", api_url)
    commands = [
        ("API", [uv, "run", "mindtrace", "serve"]),
        ("worker", [uv, "run", "mindtrace", "worker", "start"]),
        ("dashboard", [uv, "run", "mindtrace", "dashboard"]),
    ]
    processes: list[subprocess.Popen[bytes]] = []
    shutdown_requested = False

    def request_shutdown(_signum: int, _frame: object) -> None:
        nonlocal shutdown_requested
        shutdown_requested = True

    previous_handlers = {
        signum: signal.signal(signum, request_shutdown)
        for signum in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        subprocess.run(
            [uv, "run", "mindtrace", "db", "upgrade"],
            cwd=ROOT,
            check=True,
        )
        api_name, api_command = commands[0]
        api = subprocess.Popen(api_command, cwd=ROOT, env=child_env, start_new_session=True)
        processes.append(api)
        _wait_for_api(api, health_url)
        print(f"MindTrace {api_name} is ready at {api_url}")
        for name, command in commands[1:]:
            process = subprocess.Popen(command, cwd=ROOT, env=child_env, start_new_session=True)
            processes.append(process)
            print(f"MindTrace {name} started (PID {process.pid})")
        print(
            f"Dashboard: http://{url_host}:{settings.dashboard_port} — "
            "press Ctrl-C to stop all managed processes."
        )

        while not shutdown_requested:
            for name, process in zip((item[0] for item in commands), processes, strict=True):
                return_code = process.poll()
                if return_code is not None:
                    raise RuntimeError(f"MindTrace {name} exited unexpectedly ({return_code})")
            time.sleep(0.25)
    finally:
        _stop(processes)
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, subprocess.CalledProcessError, TimeoutError) as exc:
        print(f"MindTrace launcher failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
