from __future__ import annotations

import hashlib
import json
import re
import struct
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO

from mindtrace.domain.models import DiscoveredModel

GGUF_MAGIC = b"GGUF"
GGUF_TYPES = {
    0: "uint8",
    1: "int8",
    2: "uint16",
    3: "int16",
    4: "uint32",
    5: "int32",
    6: "float32",
    7: "bool",
    8: "string",
    9: "array",
    10: "uint64",
    11: "int64",
    12: "float64",
}


def _read_exact(stream: BinaryIO, size: int) -> bytes:
    value = stream.read(size)
    if len(value) != size:
        raise ValueError("truncated GGUF header")
    return value


def _read_string(stream: BinaryIO) -> str:
    length = struct.unpack("<Q", _read_exact(stream, 8))[0]
    if length > 16 * 1024 * 1024:
        raise ValueError("unreasonable GGUF string length")
    return _read_exact(stream, length).decode("utf-8", errors="replace")


def _skip_value(stream: BinaryIO, value_type: int) -> None:
    fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if value_type in fixed:
        stream.read(fixed[value_type])
    elif value_type == 8:
        _read_string(stream)
    elif value_type == 9:
        element_type = struct.unpack("<I", _read_exact(stream, 4))[0]
        count = struct.unpack("<Q", _read_exact(stream, 8))[0]
        if count > 1_000_000:
            raise ValueError("unreasonable GGUF array length")
        for _ in range(count):
            _skip_value(stream, element_type)
    else:
        raise ValueError(f"unknown GGUF metadata type: {value_type}")


def read_gguf_metadata(path: Path) -> dict[str, object]:
    with path.open("rb") as stream:
        if _read_exact(stream, 4) != GGUF_MAGIC:
            raise ValueError("invalid GGUF magic")
        version = struct.unpack("<I", _read_exact(stream, 4))[0]
        if version not in (2, 3):
            raise ValueError(f"unsupported GGUF version: {version}")
        struct.unpack("<Q", _read_exact(stream, 8))[0]
        metadata_count = struct.unpack("<Q", _read_exact(stream, 8))[0]
        metadata: dict[str, object] = {}
        for _ in range(min(metadata_count, 100_000)):
            key = _read_string(stream)
            value_type = struct.unpack("<I", _read_exact(stream, 4))[0]
            if value_type == 8:
                metadata[key] = _read_string(stream)
            elif value_type == 4:
                metadata[key] = struct.unpack("<I", _read_exact(stream, 4))[0]
            elif value_type == 5:
                metadata[key] = struct.unpack("<i", _read_exact(stream, 4))[0]
            elif value_type in (10,):
                metadata[key] = struct.unpack("<Q", _read_exact(stream, 8))[0]
            elif value_type in (11,):
                metadata[key] = struct.unpack("<q", _read_exact(stream, 8))[0]
            elif value_type == 6:
                metadata[key] = struct.unpack("<f", _read_exact(stream, 4))[0]
            elif value_type == 7:
                metadata[key] = bool(_read_exact(stream, 1)[0])
            else:
                _skip_value(stream, value_type)
        return metadata


def fingerprint(path: Path, cache_dir: Path) -> str:
    cache_dir.mkdir(parents=True, exist_ok=True)
    resolved_path = path.resolve(strict=True)
    cache_identity = hashlib.sha256(str(resolved_path).encode("utf-8")).hexdigest()
    cache_path = cache_dir / f"{cache_identity}.sha256.json"
    stat = resolved_path.stat()
    cache_key = {
        "path": str(resolved_path),
        "mtime_ns": stat.st_mtime_ns,
        "ctime_ns": stat.st_ctime_ns,
        "size": stat.st_size,
        "inode": stat.st_ino,
    }
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text())
            if all(cached.get(key) == value for key, value in cache_key.items()):
                return str(cached["sha256"])
        except (json.JSONDecodeError, OSError, KeyError):
            pass
    digest = hashlib.sha256()
    with resolved_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    value = digest.hexdigest()
    cache_path.write_text(json.dumps({**cache_key, "sha256": value}))
    return value


def quantization_from_name(path: Path) -> str | None:
    match = re.search(r"(?:-|_)((?:Q|IQ)[0-9]+(?:_[A-Z0-9]+)*)", path.name, re.IGNORECASE)
    return match.group(1).upper() if match else None


def discover_models(model_dirs: list[Path], cache_dir: Path) -> list[DiscoveredModel]:
    models: list[DiscoveredModel] = []
    seen: set[Path] = set()
    for root in model_dirs:
        if not root.exists():
            continue
        resolved_root = root.resolve(strict=True)
        for candidate in sorted(root.rglob("*.gguf")):
            try:
                path = candidate.resolve(strict=True)
            except OSError:
                continue
            if not path.is_relative_to(resolved_root) or not path.is_file() or path in seen:
                continue
            seen.add(path)
            now = datetime.now(UTC)
            is_projector = "mmproj" in path.name.lower()
            architecture: str | None = None
            context_length: int | None = None
            parameter_count: str | None = None
            chat_template_available = False
            try:
                metadata = read_gguf_metadata(path)
                architecture = next(
                    (
                        str(value)
                        for key, value in metadata.items()
                        if key.endswith(".architecture")
                    ),
                    None,
                )
                context_length = next(
                    (
                        int(value)
                        for key, value in metadata.items()
                        if key.endswith(".context_length") and isinstance(value, (int, float, str))
                    ),
                    None,
                )
                parameter_count = next(
                    (
                        str(value)
                        for key, value in metadata.items()
                        if key.endswith(".parameter_count") and isinstance(value, (int, float, str))
                    ),
                    None,
                )
                chat_template_available = any(key.endswith("chat_template") for key in metadata)
            except (OSError, ValueError):
                pass
            sha256 = fingerprint(path, cache_dir)
            model_id = sha256[:16]
            models.append(
                DiscoveredModel(
                    model_id=model_id,
                    path=path,
                    filename=path.name,
                    file_size=path.stat().st_size,
                    architecture=architecture,
                    quantization=quantization_from_name(path),
                    parameter_count=parameter_count,
                    context_length=context_length,
                    chat_template_available=chat_template_available,
                    compatibility="projector" if is_projector else "runtime-not-validated",
                    fingerprint=f"sha256:{sha256}",
                    discovered_at=now,
                    is_multimodal_projector=is_projector,
                )
            )
    return models
