# MindTrace

MindTrace is a local-first LLM behavioral experimentation platform. It discovers local GGUF models and provides a foundation for controlled, reproducible behavioral experiments.

## Current Phase

Phase 1 is the implemented foundation: GGUF discovery, model registration,
llama.cpp runtime management, inference persistence and CLI/API foundations.

## Requirements

- Fedora Linux or another supported Linux environment
- Python 3.12
- `uv`
- Optional llama.cpp server for real local inference
- NVIDIA CUDA runtime and compatible llama.cpp build for GPU inference

## Quick start

```bash
./scripts/bootstrap.sh
uv run mindtrace doctor
uv run mindtrace models discover
uv run mindtrace models list
uv run mindtrace runtime status
```

## Environment

Copy `.env.example` to `.env` and configure model directories, the llama.cpp server URL or binary path, GPU offloading and context limits.

## Persistence

MindTrace uses SQLite with foreign-key enforcement and WAL mode. Generated databases are stored under `data/` and are ignored by Git.

```bash
uv run alembic upgrade head
```
