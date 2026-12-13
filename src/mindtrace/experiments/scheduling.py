from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

_GIB = 1024**3


@dataclass(frozen=True)
class CapacityDecision:
    slots: int
    reason: str
    available_memory_bytes: int | None = None
    available_gpu_memory_bytes: int | None = None


def available_memory() -> int | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        return None
    return None


def gpu_free_memory() -> int | None:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if result.returncode == 0:
            return min(int(line.strip()) for line in result.stdout.splitlines()) * 1024**2
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return None


def choose_capacity(
    model_bytes: int,
    context_size: int,
    *,
    maximum: int = 5,
    gpu_requested: bool = False,
    memory: int | None,
    gpu_memory: int | None = None,
    cpu_count: int = 1,
    load: float = 0.0,
) -> CapacityDecision:
    """Conservative admission estimates, not measured model/KV allocation."""
    limit = min(5, max(1, maximum), max(1, cpu_count // 2))
    reasons = [f"CPU budget: {max(1, cpu_count // 2)}"]
    if memory is None:
        return CapacityDecision(1, "Memory availability unknown; serial fallback")
    # KV requirements differ by architecture. Reserve at least 512 MiB per slot,
    # scale with the requested context, plus weights/headroom before admission.
    per_slot = max(_GIB // 2, context_size * 256 * 1024)
    reserve = int(model_bytes * 1.25)
    ram_limit = max(1, (memory - reserve - 2 * _GIB) // per_slot)
    limit = min(limit, ram_limit)
    reasons.append(f"RAM estimate: {ram_limit}")
    if gpu_requested and gpu_memory is not None:
        gpu_limit = max(1, (gpu_memory - reserve - _GIB) // per_slot)
        limit = min(limit, gpu_limit)
        reasons.append(f"requested-GPU headroom estimate: {gpu_limit}")
    if load > cpu_count * 1.2:
        limit = 1
        reasons.append("high CPU load")
    elif load > cpu_count * 0.85:
        limit = min(limit, 2)
        reasons.append("elevated CPU load")
    return CapacityDecision(int(limit), "; ".join(reasons), memory, gpu_memory)


def system_capacity(
    model_path: Path, context_size: int, maximum: int, gpu_requested: bool
) -> CapacityDecision:
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:
        cpus = os.cpu_count() or 1
    try:
        load = os.getloadavg()[0]
    except OSError:
        load = 0.0
    return choose_capacity(
        model_path.stat().st_size,
        context_size,
        maximum=maximum,
        gpu_requested=gpu_requested,
        memory=available_memory(),
        gpu_memory=gpu_free_memory() if gpu_requested else None,
        cpu_count=cpus,
        load=load,
    )
