from __future__ import annotations

import os
import runpy
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
STOP_MANAGED_PROCESSES = runpy.run_path(str(ROOT / "scripts" / "start-local.py"))["_stop"]


def test_launcher_shutdown_terminates_its_process_group(tmp_path: Path) -> None:
    child_pid_file = tmp_path / "child.pid"
    child_script = (
        "import os,time; "
        f"open({str(child_pid_file)!r},'w',encoding='utf-8').write(str(os.getpid())); "
        "time.sleep(60)"
    )
    parent_script = (
        "import subprocess,sys,time; "
        f"subprocess.Popen([sys.executable,'-c',{child_script!r}]); "
        "time.sleep(60)"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", parent_script],
        start_new_session=True,
    )
    deadline = time.monotonic() + 5.0
    while not child_pid_file.exists() and time.monotonic() < deadline:
        if process.poll() is not None:
            pytest.fail("launcher test process exited before starting its child")
        time.sleep(0.05)
    assert child_pid_file.exists()
    child_pid = int(child_pid_file.read_text(encoding="utf-8"))

    STOP_MANAGED_PROCESSES([process])

    assert process.poll() is not None
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        pytest.fail(f"launcher left its managed child process {child_pid} running")
